//! Common intra-GPU communication link shared across backends.
//!
//! Uses direct GPU-to-GPU transfers where the backend supports them:
//! - CUDA: `cuMemcpyPeerAsync` with cross-context CUDA events.
//! - Vulkan: `VK_KHR_device_group` peer memory (`vkCmdSetDeviceMask` + `vkCmdCopyBuffer`)
//!   when devices share a Vulkan device group, falling back cleanly to host staging otherwise.
use super::{
    device::{Buffer, Device},
    standard::{Engine, Vector},
};
use std::{io, rc::Rc};

/// How two same-backend GPUs transfer tensors between each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerMode {
    /// Direct GPU-to-GPU transfer (`cuMemcpyPeerAsync` on CUDA, `VK_KHR_device_group` on Vulkan).
    Direct,
    /// Host-staged transfer when devices do not share a direct peer fabric.
    Staged,
}

impl std::fmt::Display for PeerMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Direct => f.write_str("direct"),
            Self::Staged => f.write_str("staged"),
        }
    }
}

/// Directed intra-GPU communication channel between a lead GPU and a same-backend peer GPU.
/// Owns the synchronization events and encapsulates all cross-GPU copies and link probing.
pub struct PeerLink<D: Device> {
    /// Signaled by the lead GPU once inputs and output buffers are ready.
    ready: D::Event,
    /// Signaled by the peer GPU once results have been written back to the lead.
    over: D::Event,
    mode: PeerMode,
}

impl<D: Device> PeerLink<D> {
    /// Creates a peer link between `lead` and `peer` and verifies round-trip transfers.
    pub fn open(lead: &Engine<D>, peer: &Engine<D>, ordinal: i32) -> io::Result<Self> {
        let link = Self {
            ready: lead.0.event()?,
            over: peer.0.event()?,
            mode: D::peer_mode(&lead.0, &peer.0),
        };
        link.probe(lead, peer, ordinal)?;
        Ok(link)
    }

    /// Whether this link uses direct GPU-to-GPU transfers or host staging.
    pub fn mode(&self) -> PeerMode {
        self.mode
    }

    /// Lead GPU marks that inputs and result buffers are ready for the peer.
    pub fn signal_ready(&self, lead: &Engine<D>) -> io::Result<()> {
        lead.0.mark(&self.ready)
    }

    /// Peer GPU waits until the lead GPU has signaled `ready`.
    pub fn wait_ready(&self, peer: &Engine<D>) -> io::Result<()> {
        peer.0.after(&self.ready)
    }

    /// Peer GPU marks that its outputs have been copied back to the lead.
    pub fn signal_done(&self, peer: &Engine<D>) -> io::Result<()> {
        peer.0.mark(&self.over)
    }

    /// Lead GPU waits until the peer GPU has signaled `over`.
    pub fn wait_done(&self, lead: &Engine<D>) -> io::Result<()> {
        lead.0.after(&self.over)
    }

    /// Copies `x` (resident on the lead GPU) onto `peer`, reusing a cached mirror when unchanged.
    pub fn send(&self, peer: &Engine<D>, x: &Vector<D>) -> io::Result<Vector<D>> {
        let d = &peer.0;
        let copy = || {
            let b = Rc::new(d.allocate(x.0.size(), true)?);
            d.copy_between(&b, &x.0)?;
            Ok(b)
        };
        x.0.mirror(d, copy).map(Vector)
    }

    /// Copies `src_on_peer` back into `dst_on_lead` using the peer's stream/queue.
    pub fn recv(&self, peer: &Engine<D>, dst_on_lead: &Vector<D>, src_on_peer: &Vector<D>) -> io::Result<()> {
        peer.0.copy_between(&dst_on_lead.0, &src_on_peer.0)
    }

    /// Verifies that round-trip copies between `lead` and `peer` preserve data bit-for-bit.
    fn probe(&self, lead: &Engine<D>, peer: &Engine<D>, ordinal: i32) -> io::Result<()> {
        let x: Vec<f32> = (0..5000).map(|i| i as f32).collect();
        let (there, back, d) = (lead.upload(&x)?, lead.output(x.len())?, &peer.0);
        let work = || {
            self.signal_ready(lead)?;
            self.wait_ready(peer)?;
            let near = d.allocate(there.0.size(), true)?;
            d.copy_between(&near, &there.0)?;
            d.copy_between(&back.0, &near)?;
            d.sync()?;
            lead.download(&back)
        };
        let got = work();
        if got.is_err() {
            let _ = d.sync();
        }
        if got? == x {
            Ok(())
        } else {
            Err(io::Error::other(format!(
                "copies between the GPUs and GPU {ordinal} ({}) fail",
                self.mode
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peer_mode_display() {
        assert_eq!(PeerMode::Direct.to_string(), "direct");
        assert_eq!(PeerMode::Staged.to_string(), "staged");
    }

    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires GPU"]
    fn cuda_peer_link_roundtrip() {
        let devs = crate::gpu::cuda::Device::open_group(&[0, 0]).unwrap();
        let (lead, peer) = (Engine(devs[0].clone()), Engine(devs[1].clone()));
        let link = PeerLink::open(&lead, &peer, 0).unwrap();
        assert_eq!(link.mode(), PeerMode::Direct);
        let data: Vec<f32> = (0..1024).map(|i| i as f32 * 0.25 - 10.0).collect();
        let x = lead.upload(&data).unwrap();
        let out = lead.output(data.len()).unwrap();
        link.signal_ready(&lead).unwrap();
        link.wait_ready(&peer).unwrap();
        let on_peer = link.send(&peer, &x).unwrap();
        link.recv(&peer, &out, &on_peer).unwrap();
        link.signal_done(&peer).unwrap();
        link.wait_done(&lead).unwrap();
        assert_eq!(lead.download(&out).unwrap(), data);
    }

    #[cfg(backend = "vulkan")]
    #[test]
    #[ignore = "requires GPU"]
    fn vulkan_peer_link_roundtrip() {
        let devs = crate::gpu::vulkan::Device::open_group(&[0, 0]).unwrap();
        let (lead, peer) = (Engine(devs[0].clone()), Engine(devs[1].clone()));
        let link = PeerLink::open(&lead, &peer, 0).unwrap();
        let data: Vec<f32> = (0..1024).map(|i| i as f32 * 0.25 - 10.0).collect();
        let x = lead.upload(&data).unwrap();
        let out = lead.output(data.len()).unwrap();
        link.signal_ready(&lead).unwrap();
        link.wait_ready(&peer).unwrap();
        let on_peer = link.send(&peer, &x).unwrap();
        link.recv(&peer, &out, &on_peer).unwrap();
        link.signal_done(&peer).unwrap();
        link.wait_done(&lead).unwrap();
        assert_eq!(lead.download(&out).unwrap(), data);
    }
}
