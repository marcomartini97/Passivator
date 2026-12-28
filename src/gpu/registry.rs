//! Startup device enumeration, capability discovery, and the extensible backend
//! registry for sharing a model between backends (e.g. CUDA + Vulkan).
#[cfg(any(backend = "cuda", backend = "vulkan"))]
use super::{
    device::Device,
    layers::Linear,
    standard::{Engine, Layer},
};
#[cfg(any(backend = "cuda", backend = "vulkan"))]
use crate::experts::stores::ExpertStore;
use crate::{engine::compute::Raw, profile::Spent};
use std::{
    fmt,
    io::{self, Result},
    rc::Rc,
    str::FromStr,
};

/// A compiled GPU compute backend. New backends (e.g. Metal, ROCm, WebGPU) add a variant
/// here and register a [`BackendDriver`] in [`Registry::discover`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendKind {
    Cuda,
    Vulkan,
}
impl BackendKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
        }
    }
}
impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
impl FromStr for BackendKind {
    type Err = io::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cuda" => Ok(Self::Cuda),
            "vulkan" | "vk" => Ok(Self::Vulkan),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unknown GPU backend {other:?} (expected cuda or vulkan)"),
            )),
        }
    }
}

/// Capabilities advertised by a device at startup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capabilities {
    /// Total device-local VRAM in bytes (0 if unknown).
    pub total_bytes: u64,
    /// Native matrix/tensor-core acceleration.
    pub tensor_cores: bool,
    /// Native FP8 execution support.
    pub fp8: bool,
    /// Hardware timestamp profiling support.
    pub timed: bool,
    /// EXL3 quantized matrix kernel support.
    pub exl3: bool,
    /// Direct same-backend peer-to-peer GPU copies.
    pub peer_copy: bool,
}
impl fmt::Display for Capabilities {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut flags = Vec::new();
        if self.tensor_cores { flags.push("tensor-cores"); }
        if self.fp8 { flags.push("fp8"); }
        if self.timed { flags.push("timed"); }
        if self.exl3 { flags.push("exl3"); }
        if self.peer_copy { flags.push("peer-copy"); }
        write!(f, "{} MiB", self.total_bytes >> 20)?;
        if !flags.is_empty() {
            write!(f, ", {}", flags.join(", "))?;
        }
        Ok(())
    }
}

/// One device discovered across all registered backends.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    /// Global sequential index across all discovered devices.
    pub id: usize,
    pub backend: BackendKind,
    /// Backend-local device ordinal.
    pub ordinal: i32,
    pub name: String,
    pub caps: Capabilities,
}
impl fmt::Display for DeviceInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{} {} ({})",
            self.ordinal, self.backend, self.name, self.caps
        )
    }
}

/// A device selector from CLI flags: a plain ordinal (`0`), whose backend [`Registry::choose`] finds, or one
/// with its backend (`0:cuda`, `1:vulkan`, or the other way around). Backends can differ within a split. The most MiB of VRAM to
/// use there may follow, as in `0:cuda=6000`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceSpec {
    pub backend: Option<BackendKind>,
    pub ordinal: i32,
    /// The most bytes of VRAM to use.
    pub limit: Option<u64>,
}
impl fmt::Display for DeviceSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.ordinal)?;
        self.backend.map_or(Ok(()), |b| write!(f, ":{b}"))
    }
}
impl FromStr for DeviceSpec {
    type Err = io::Error;
    fn from_str(s: &str) -> Result<Self> {
        let s = s.trim();
        let bad = || io::Error::new(io::ErrorKind::InvalidInput, format!("invalid GPU selector {s:?}"));
        if let Some((gpu, most)) = s.split_once('=') {
            let mib = most.trim().parse::<u64>().ok().filter(|&n| n > 0).and_then(|n| n.checked_mul(1 << 20));
            let limit = mib.ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("{s:?} needs the most MiB of VRAM after =, such as 0:cuda=6000"))
            })?;
            return Ok(Self { limit: Some(limit), ..gpu.parse()? });
        }
        if let Some((a, b)) = s.split_once(':') {
            let (ord, b) = if a.trim().parse::<i32>().is_ok() { (a, b) } else { (b, a) };
            let backend = b.parse::<BackendKind>()?;
            let ordinal = ord.trim().parse::<i32>().map_err(|_| bad())?;
            if ordinal < 0 {
                return Err(bad());
            }
            Ok(Self { backend: Some(backend), ordinal, limit: None })
        } else {
            let ordinal = s.parse::<i32>().map_err(|_| bad())?;
            if ordinal < 0 {
                return Err(bad());
            }
            Ok(Self { backend: None, ordinal, limit: None })
        }
    }
}

/// A row-sliced matrix resident on a remote (possibly different-backend) device.
pub trait ShardWeight {
    fn input_width(&self) -> usize;
    fn output_width(&self) -> usize;
    /// Runs the matrix product on the remote device for host-provided input rows.
    fn forward_host(&self, x: &[f32]) -> Result<Vec<f32>>;
}

/// A device of any backend that has a share of the matrices or experts of a model.
pub trait ShardDevice {
    fn backend(&self) -> BackendKind;
    fn ordinal(&self) -> i32;
    fn load_matrix(&self, raw: Raw) -> Result<Box<dyn ShardWeight>>;
    fn available_bytes(&self) -> Result<u64>;
    fn live_bytes(&self) -> usize;
    fn synchronize(&self) -> Result<()>;
    /// `Device::limit`
    fn limit(&self, _bytes: u64) {}
    /// `Engine::timeline`
    fn timeline(&self, _on: bool) -> Result<Vec<Spent>> {
        Ok(vec![])
    }
    /// A store for at most `limit` bytes of experts. None if it has no kernels for them.
    #[cfg(any(backend = "cuda", backend = "vulkan"))]
    fn experts(&self, _limit: usize) -> Option<Rc<dyn ExpertStore>> {
        None
    }
}

#[cfg(any(backend = "cuda", backend = "vulkan"))]
/// Generic [`ShardWeight`] backed by any [`Device`].
struct EngineWeight<D: Device> {
    engine: Engine<D>,
    linear: Linear<D>,
}
#[cfg(any(backend = "cuda", backend = "vulkan"))]
impl<D: Device> ShardWeight for EngineWeight<D> {
    fn input_width(&self) -> usize {
        self.linear.input_width()
    }
    fn output_width(&self) -> usize {
        self.linear.output_width()
    }
    fn forward_host(&self, x: &[f32]) -> Result<Vec<f32>> {
        let v = self.engine.upload(x)?;
        let y = self.linear.forward(&self.engine, &v)?;
        self.engine.download(&y)
    }
}

#[cfg(any(backend = "cuda", backend = "vulkan"))]
/// Generic [`ShardDevice`] backed by any [`Device`].
struct EngineShard<D: Device> {
    backend: BackendKind,
    ordinal: i32,
    engine: Engine<D>,
}
#[cfg(any(backend = "cuda", backend = "vulkan"))]
impl<D: Device + 'static> ShardDevice for EngineShard<D> {
    fn backend(&self) -> BackendKind {
        self.backend
    }
    fn ordinal(&self) -> i32 {
        self.ordinal
    }
    fn load_matrix(&self, raw: Raw) -> Result<Box<dyn ShardWeight>> {
        let raw = if D::readable(raw.kind) || crate::quant::exl3::k2_from_type_id(raw.kind).is_some() {
            raw
        } else {
            let native = raw.native()?;
            if D::readable(native.kind) {
                native
            } else {
                Raw::of_floats(&native.floats()?, native.dims)
            }
        };
        let w = D::matrix(&self.engine, raw.kind, raw.dims, raw.data)?;
        let linear = Linear::new(w)?;
        Ok(Box::new(EngineWeight { engine: self.engine.clone(), linear }))
    }
    fn available_bytes(&self) -> Result<u64> {
        self.engine.available_bytes()
    }
    fn live_bytes(&self) -> usize {
        self.engine.stats().live_bytes
    }
    fn synchronize(&self) -> Result<()> {
        self.engine.synchronize()
    }
    fn limit(&self, bytes: u64) {
        self.engine.0.limit(bytes);
    }
    fn timeline(&self, on: bool) -> Result<Vec<Spent>> {
        self.engine.0.timeline(on)
    }
    fn experts(&self, limit: usize) -> Option<Rc<dyn ExpertStore>> {
        Some(D::experts(&self.engine, limit))
    }
}

/// Extensible backend driver interface. Each compiled GPU backend implements this
/// to advertise its devices and open cross-backend tensor-split shards.
pub trait BackendDriver {
    fn kind(&self) -> BackendKind;
    fn probe(&self) -> Vec<DeviceInfo>;
    fn open_shard(&self, ordinal: i32) -> Result<Rc<dyn ShardDevice>>;
}

#[cfg(backend = "cuda")]
struct CudaDriver;
#[cfg(backend = "cuda")]
impl BackendDriver for CudaDriver {
    fn kind(&self) -> BackendKind {
        BackendKind::Cuda
    }
    fn probe(&self) -> Vec<DeviceInfo> {
        super::cuda::probe()
    }
    fn open_shard(&self, ordinal: i32) -> Result<Rc<dyn ShardDevice>> {
        let engine = Engine::<super::cuda::Device>::new(ordinal)?;
        Ok(Rc::new(EngineShard { backend: BackendKind::Cuda, ordinal, engine }))
    }
}

#[cfg(backend = "vulkan")]
struct VulkanDriver;
#[cfg(backend = "vulkan")]
impl BackendDriver for VulkanDriver {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }
    fn probe(&self) -> Vec<DeviceInfo> {
        super::vulkan::probe()
    }
    fn open_shard(&self, ordinal: i32) -> Result<Rc<dyn ShardDevice>> {
        let engine = Engine::<super::vulkan::Device>::new(ordinal)?;
        Ok(Rc::new(EngineShard { backend: BackendKind::Vulkan, ordinal, engine }))
    }
}

/// Registry of all compiled GPU backends and their discovered devices.
pub struct Registry {
    drivers: Vec<Box<dyn BackendDriver>>,
    devices: Vec<DeviceInfo>,
}
impl Registry {
    /// Creates an empty registry (useful for registering custom or mock backends).
    pub fn empty() -> Self {
        Self { drivers: vec![], devices: vec![] }
    }
    /// Registers a backend driver and appends its discovered devices with sequential global IDs.
    pub fn register(&mut self, driver: Box<dyn BackendDriver>) {
        for mut info in driver.probe() {
            info.id = self.devices.len();
            self.devices.push(info);
        }
        self.drivers.push(driver);
    }
    /// Probes all compiled backends (CUDA, Vulkan, and future backends) at startup.
    #[cfg_attr(not(any(backend = "cuda", backend = "vulkan")), allow(unused_mut))]
    pub fn discover() -> Self {
        let mut reg = Self::empty();
        #[cfg(backend = "cuda")]
        reg.register(Box::new(CudaDriver));
        #[cfg(backend = "vulkan")]
        reg.register(Box::new(VulkanDriver));
        reg
    }
    pub fn devices(&self) -> &[DeviceInfo] {
        &self.devices
    }
    /// The backend of the first of `specs`, which leads the others: the one it names, or else the first that found a
    /// device, so CUDA where there is one. A later plain number means that backend too. Fails if a device is not there.
    pub fn choose(&self, specs: &[DeviceSpec]) -> Result<BackendKind> {
        let missing = |why: String| io::Error::new(io::ErrorKind::NotFound, why);
        for backend in specs.iter().filter_map(|s| s.backend) {
            if !self.drivers.iter().any(|d| d.kind() == backend) {
                return Err(missing(format!("this program was built without the {backend} backend")));
            }
        }
        let named = specs.first().and_then(|s| s.backend);
        let lead = named.or(self.devices.first().map(|d| d.backend)).ok_or_else(|| missing("no GPU was found".into()))?;
        for s in specs {
            let want = DeviceSpec { backend: s.backend.or(Some(lead)), ..*s };
            if !self.devices.iter().any(|d| (Some(d.backend), d.ordinal) == (want.backend, want.ordinal)) {
                let all: Vec<_> = self.devices.iter().map(|d| format!("{}:{}", d.ordinal, d.backend)).collect();
                let all = if all.is_empty() { "none".into() } else { all.join(", ") };
                return Err(missing(format!("there is no GPU {want}. Found: {all}")));
            }
        }
        Ok(lead)
    }
    /// Opens a tensor-split shard on any registered backend.
    pub fn open_shard(&self, backend: BackendKind, ordinal: i32) -> Result<Rc<dyn ShardDevice>> {
        let driver = self
            .drivers
            .iter()
            .find(|d| d.kind() == backend)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("backend {backend} is not built in this binary"),
                )
            })?;
        driver.open_shard(ordinal)
    }
}

/// Enumerates all GPU devices and capabilities across every compiled backend.
pub fn enumerate() -> Vec<DeviceInfo> {
    Registry::discover().devices().to_vec()
}

/// Opens a remote tensor-split shard on `backend:ordinal`.
#[cfg_attr(not(any(backend = "cuda", backend = "vulkan")), allow(unused_mut))]
pub fn open_shard(backend: BackendKind, ordinal: i32) -> Result<Rc<dyn ShardDevice>> {
    let mut reg = Registry::empty();
    #[cfg(backend = "cuda")]
    reg.drivers.push(Box::new(CudaDriver));
    #[cfg(backend = "vulkan")]
    reg.drivers.push(Box::new(VulkanDriver));
    reg.open_shard(backend, ordinal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plain_and_backend_qualified_specs() {
        assert_eq!("0".parse::<DeviceSpec>().unwrap(), DeviceSpec { backend: None, ordinal: 0, limit: None });
        assert_eq!("cuda:1".parse::<DeviceSpec>().unwrap(), DeviceSpec { backend: Some(BackendKind::Cuda), ordinal: 1, limit: None });
        assert_eq!("vulkan:0".parse::<DeviceSpec>().unwrap(), DeviceSpec { backend: Some(BackendKind::Vulkan), ordinal: 0, limit: None });
        assert_eq!("0:cuda".parse::<DeviceSpec>().unwrap(), "cuda:0".parse().unwrap());
        assert_eq!("1:vulkan".parse::<DeviceSpec>().unwrap(), "vulkan:1".parse().unwrap());
        assert_eq!("1:vulkan".parse::<DeviceSpec>().unwrap().to_string(), "1:vulkan");
        assert!(["0:0", "cuda:cuda", "0:", ":0", "0:metal", "-1:cuda", "0:cuda:1"].iter().all(|s| s.parse::<DeviceSpec>().is_err()));
        assert_eq!("vk:2".parse::<DeviceSpec>().unwrap(), DeviceSpec { backend: Some(BackendKind::Vulkan), ordinal: 2, limit: None });
        let limited = "1:vulkan=6000".parse::<DeviceSpec>().unwrap();
        assert_eq!(limited, DeviceSpec { limit: Some(6000 << 20), .."vulkan:1".parse().unwrap() });
        assert_eq!("0 = 512".parse::<DeviceSpec>().unwrap().limit, Some(512 << 20));
        assert!(["0=", "0=0", "0=x", "=5", "0=1=2", "0=-3", "0=99999999999999999"].iter().all(|s| s.parse::<DeviceSpec>().is_err()));
        assert!("-1".parse::<DeviceSpec>().is_err());
        assert!("metal:0".parse::<DeviceSpec>().is_err());
    }

    struct MockDriver(BackendKind, &'static str, u64);
    struct MockShard(BackendKind, i32);
    struct MockWeight { cols: usize, rows: usize, data: Vec<f32> }
    impl ShardWeight for MockWeight {
        fn input_width(&self) -> usize { self.cols }
        fn output_width(&self) -> usize { self.rows }
        fn forward_host(&self, x: &[f32]) -> Result<Vec<f32>> {
            let batch = x.len() / self.cols;
            let mut out = vec![0.0; batch * self.rows];
            for b in 0..batch {
                for r in 0..self.rows {
                    out[b * self.rows + r] = x[b * self.cols..(b + 1) * self.cols]
                        .iter()
                        .zip(&self.data[r * self.cols..(r + 1) * self.cols])
                        .map(|(a, w)| a * w)
                        .sum();
                }
            }
            Ok(out)
        }
    }
    impl ShardDevice for MockShard {
        fn backend(&self) -> BackendKind { self.0 }
        fn ordinal(&self) -> i32 { self.1 }
        fn load_matrix(&self, raw: Raw) -> Result<Box<dyn ShardWeight>> {
            Ok(Box::new(MockWeight {
                cols: raw.dims[0] as usize,
                rows: raw.dims[1] as usize,
                data: raw.floats()?,
            }))
        }
        fn available_bytes(&self) -> Result<u64> { Ok(4 << 30) }
        fn live_bytes(&self) -> usize { 0 }
        fn synchronize(&self) -> Result<()> { Ok(()) }
    }
    impl BackendDriver for MockDriver {
        fn kind(&self) -> BackendKind { self.0 }
        fn probe(&self) -> Vec<DeviceInfo> {
            vec![DeviceInfo {
                id: 0,
                backend: self.0,
                ordinal: 0,
                name: self.1.into(),
                caps: Capabilities { total_bytes: self.2, tensor_cores: self.0 == BackendKind::Cuda, ..Default::default() },
            }]
        }
        fn open_shard(&self, ordinal: i32) -> Result<Rc<dyn ShardDevice>> {
            Ok(Rc::new(MockShard(self.0, ordinal)))
        }
    }

    #[test]
    fn registry_enumerates_heterogeneous_backends_and_runs_shard_matvec() {
        let mut reg = Registry::empty();
        reg.register(Box::new(MockDriver(BackendKind::Cuda, "Mock NVIDIA", 16 << 30)));
        reg.register(Box::new(MockDriver(BackendKind::Vulkan, "Mock AMD", 8 << 30)));
        assert_eq!(reg.devices().len(), 2);
        assert_eq!(reg.devices()[0].id, 0);
        assert_eq!(reg.devices()[0].backend, BackendKind::Cuda);
        assert!(reg.devices()[0].caps.tensor_cores);
        assert_eq!(reg.devices()[1].id, 1);
        assert_eq!(reg.devices()[1].backend, BackendKind::Vulkan);
        assert!(!reg.devices()[1].caps.tensor_cores);

        let chosen = |reg: &Registry, gpus: &str| {
            let specs: Vec<DeviceSpec> = gpus.split(',').map(|s| s.parse().unwrap()).collect();
            reg.choose(&specs).map_err(|e| e.to_string())
        };
        for gpus in ["0", "0:cuda", "0,0", "0:cuda,0:vulkan"] {
            assert_eq!(chosen(&reg, gpus), Ok(BackendKind::Cuda), "{gpus}");
        }
        for gpus in ["0:vulkan", "0:vulkan,0", "0:vulkan,0:cuda"] {
            assert_eq!(chosen(&reg, gpus), Ok(BackendKind::Vulkan), "{gpus}");
        }
        assert_eq!(chosen(&reg, "0,1:vulkan").unwrap_err(), "there is no GPU 1:vulkan. Found: 0:cuda, 0:vulkan");
        // Without a CUDA card a plain number means Vulkan.
        let mut other = Registry::empty();
        assert!(chosen(&other, "0").is_err());
        other.register(Box::new(MockDriver(BackendKind::Vulkan, "Mock AMD", 8 << 30)));
        assert_eq!(chosen(&other, "0"), Ok(BackendKind::Vulkan));
        assert!(chosen(&other, "0:cuda").unwrap_err().contains("built without the cuda backend"));

        let shard = reg.open_shard(BackendKind::Vulkan, 0).unwrap();
        let w = shard.load_matrix(Raw::of_floats(&[1., 2., 3., 4.], vec![2, 2])).unwrap();
        assert_eq!(w.forward_host(&[10., 1.]).unwrap(), vec![12., 34.]);
    }
}
