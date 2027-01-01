//! Single-queue Vulkan compute. Rust owns every allocation and command buffer.
//! Only the public transfer boundaries touch mapped memory.
#[path = "ffi.rs"]
mod ffi;
use ffi::*;
use crate::profile::{Spent, Work};
use crate::gpu::arena::Arena;
use super::{Dispatch, Stats, shader::{self, HIGH, Kernel, Plan}, spirv::{BINDINGS, PARAMS}};
use std::{
    cell::{Cell, RefCell},
    collections::{HashMap, VecDeque},
    io::{self, Read},
    ptr::{null, null_mut},
    rc::Rc,
    sync::{Mutex, atomic::AtomicPtr},
};

const COMPUTE: u32 = 0x20; // VK_SHADER_STAGE_COMPUTE_BIT
const STORAGE_BUFFER: u32 = 7; // VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
const PUSH_BYTES: u32 = PARAMS as u32 * 4;
// Split large grids at the portable Vulkan 1.0 X dimension.
const MAX_GROUPS: u32 = 65535;
const BATCH: u32 = 512;
const UPLOAD_CHUNK: usize = 4 << 20;
const STAGING_BYTES: usize = 32 << 20;
/// Most bytes of blocks that wait for their next use. They count as free, and the driver gets them back when it has no others.
const POOL: usize = 1 << 30;
/// Device memory that stays free for the driver and other programs.
const HEADROOM: usize = 128 << 20;
/// Buffers of passes from this size on share slabs, which have this size if there is room.
const LARGE: usize = 1 << 20;
const SLAB: usize = 192 << 20;
/// Smaller ones have their own, as some of them stay long. A pass has hundreds, too many for the driver to allocate each.
const SMALL_SLAB: usize = 32 << 20;
/// After so many batches, a kernel gets a new copy of its pipeline on NVIDIA. There (driver 620), the code of an old one runs up to a
/// hundred times slower for a while now and then, whatever the data, while a new copy of it does not. Matrix products have the
/// largest code and suffer most. A copy takes less than 0.1 ms, but others are many.
const RENEW: u64 = 4;
const RENEW_OTHERS: u64 = 512;
/// Bytes of uploads on their way.
const STAGING_AHEAD: usize = 128 << 20;
const SPIN: std::time::Duration = std::time::Duration::from_millis(2);
const SHADER_STAGE: u32 = 0x800;
const TRANSFER_STAGE: u32 = 0x1000;
const HOST_STAGE: u32 = 0x4000;
const SHADER_READ: u32 = 0x20;
const SHADER_WRITE: u32 = 0x40;
const TRANSFER_READ: u32 = 0x800;
const TRANSFER_WRITE: u32 = 0x1000;
const HOST_READ: u32 = 0x2000;

fn check(status: i32) -> io::Result<()> {
    match status {
        0 => Ok(()),
        -1 | -2 => Err(io::Error::new(io::ErrorKind::OutOfMemory, format!("Vulkan out of memory ({status})"))),
        -4 => Err(io::Error::other("Vulkan device lost")),
        -9 => Err(io::Error::new(io::ErrorKind::NotFound, "no compatible Vulkan driver")),
        _ => Err(io::Error::other(format!("Vulkan driver error {status}"))),
    }
}

/// Only take ownership of an output handle if the call succeeded.
fn create(call: impl FnOnce(&mut Handle) -> i32) -> io::Result<Handle> {
    let mut handle = null_mut();
    check(call(&mut handle))?;
    Ok(handle)
}

/// Keep the loader and its drivers resident for the process. Repeatedly unloading
/// and reloading some drivers exhausts the space for static thread-local data.
/// Physical device queries can share an instance. Each engine still owns a
/// separate logical device, queue, descriptor sets and memory.
fn instance() -> io::Result<Handle> {
    static INSTANCE: Mutex<AtomicPtr<std::ffi::c_void>> = Mutex::new(AtomicPtr::new(null_mut()));
    let mut slot = INSTANCE.lock().unwrap_or_else(|e| e.into_inner());
    let handle = slot.get_mut();
    if handle.is_null() {
        let app = Application { api: (1 << 22) | (3 << 12), ..Application::new() };
        let info = InstanceInfo { application: std::ptr::from_ref(&app).cast(), ..InstanceInfo::new() };
        // SAFETY: no extensions, layers or callbacks. This instance stays alive
        // for every physical and logical device created through it.
        *handle = unsafe { create(|p| vkCreateInstance(&info, null(), p))? };
    }
    Ok(*handle)
}

/// A queue of the device.
#[derive(Clone, Copy, Default)]
struct Lane {
    queue: Handle,
    family: u32,
    /// It only copies, so that there are no stages of shaders to wait for.
    copies: bool,
}

/// Tells the kernels that copies beside them have ended. Signaled by one submission, which one other waits for.
struct Signal {
    context: Rc<Context>,
    semaphore: Handle,
}
impl Signal {
    fn new(context: &Rc<Context>) -> io::Result<Self> {
        // SAFETY: a live device, and a structure without extensions.
        let semaphore = unsafe { create(|p| vkCreateSemaphore(context.device, &SemaphoreInfo::new(), null(), p))? };
        Ok(Self { context: context.clone(), semaphore })
    }
}
impl Drop for Signal {
    fn drop(&mut self) {
        // SAFETY: a queue or batch owns it, and drops it only after the submissions that use it have ended.
        unsafe { vkDestroySemaphore(self.context.device, self.semaphore, null()) };
    }
}

/// Shared logical `VkDevice` and pipeline infrastructure owned by a `VK_KHR_device_group`.
struct SharedDevice {
    device: Handle,
    compiled: Handle,
    layout: Handle,
    set_layout: Handle,
    /// True when the driver advertises direct peer copy across all devices in this group.
    peer_copy: bool,
}
impl Drop for SharedDevice {
    fn drop(&mut self) {
        // SAFETY: every `Context` (and all its pipelines, batches, and buffers) in the group
        // has already dropped before this last `Rc<SharedDevice>`.
        unsafe {
            if !self.device.is_null() {
                vkDestroyPipelineCache(self.device, self.compiled, null());
                vkDestroyPipelineLayout(self.device, self.layout, null());
                vkDestroyDescriptorSetLayout(self.device, self.set_layout, null());
                vkDestroyDevice(self.device, null());
            }
        }
    }
}

#[derive(Default)]
struct Context {
    device: Handle,
    /// Shared logical device when opened as part of a `VK_KHR_device_group`.
    group: Option<Rc<SharedDevice>>,
    /// Index inside the `VK_KHR_device_group` (0 for standalone devices).
    device_index: u32,
    /// Non-zero bitmask `1 << device_index` when part of a `VK_KHR_device_group`; 0 when standalone.
    device_mask: u32,
    lane: Lane,
    /// A queue that only copies, beside the kernels, if the device has one.
    beside: Option<Lane>,
    /// The families of both.
    families: Vec<u32>,
    memory: MemoryProperties,
    shuffle: bool,
    force_wave32: bool,
    dot4: bool,
    coop: bool,
    budget_device: Handle,
    /// vkGetBufferDeviceAddress, if shaders can read buffers by address.
    address_of: Handle,
    timestamp_bits: u32,
    results: RefCell<Vec<Spent>>,
    name: String,
    limits: Limits,
    local_bytes: Cell<u64>,
    /// Those of host memory.
    host_bytes: Cell<u64>,
    /// The most of them since the last look at `paging`.
    host_peak: Cell<u64>,
    #[cfg(windows)]
    paging: Option<(std::sync::Arc<super::paging::Watch>, Cell<super::paging::Fit>)>,
    /// The most that these may be, if somebody said so.
    most: Cell<Option<u64>>,
    allocations: Cell<u32>,
    set_layout: Handle,
    layout: Handle,
    nvidia: bool,
    pipelines: RefCell<HashMap<Kernel, Rc<Pipeline>>>,
    /// What the driver made of the shaders, for pipelines that are made again.
    compiled: Handle,
}

/// Enumerated Vulkan compute device metadata without creating a logical device.
pub(super) struct Probe {
    pub ordinal: i32,
    pub name: String,
    pub total_bytes: u64,
    pub timed: bool,
    /// Whether this device belongs to a multi-GPU `VK_KHR_device_group`.
    pub peer_copy: bool,
}

/// Lists all Vulkan physical device groups (`VK_KHR_device_group` / Vulkan 1.1 core).
fn physical_device_groups(inst: Handle) -> Vec<Vec<Handle>> {
    let mut count = 0u32;
    // SAFETY: `inst` is a live VkInstance; two-call pattern uses the advertised group count.
    unsafe {
        if vkEnumeratePhysicalDeviceGroups(inst, &mut count, null_mut()) != 0 || count == 0 {
            return vec![];
        }
        let mut groups = vec![PhysicalDeviceGroupProperties::new(); count as usize];
        if vkEnumeratePhysicalDeviceGroups(inst, &mut count, groups.as_mut_ptr()) != 0 {
            return vec![];
        }
        groups.truncate(count as usize);
        groups
            .into_iter()
            .map(|g| g.devices[..(g.count as usize).min(g.devices.len())].to_vec())
            .collect()
    }
}

/// Lists all Vulkan devices with a compute queue. Returns empty if no Vulkan loader or device is present.
pub(super) fn enumerate() -> Vec<Probe> {
    let Ok(instance) = instance() else { return vec![] };
    let groups = physical_device_groups(instance);
    let mut count = 0u32;
    // SAFETY: `instance` is valid; two-call pattern uses the advertised device count.
    let list = unsafe {
        if vkEnumeratePhysicalDevices(instance, &mut count, null_mut()) != 0 || count == 0 {
            return vec![];
        }
        let mut list = vec![null_mut(); count as usize];
        if vkEnumeratePhysicalDevices(instance, &mut count, list.as_mut_ptr()) != 0 {
            return vec![];
        }
        list.truncate(count as usize);
        list
    };
    let mut out = Vec::with_capacity(list.len());
    for (index, physical) in list.into_iter().enumerate() {
        // SAFETY: `physical` is a live physical device from `instance`; all output structs are valid.
        unsafe {
            let mut props = Properties::default();
            vkGetPhysicalDeviceProperties(physical, &mut props);
            let mut memory = MemoryProperties::default();
            vkGetPhysicalDeviceMemoryProperties(physical, &mut memory);
            let mut qcount = 0u32;
            vkGetPhysicalDeviceQueueFamilyProperties(physical, &mut qcount, null_mut());
            let mut families = vec![QueueFamily::default(); qcount as usize];
            if qcount > 0 {
                vkGetPhysicalDeviceQueueFamilyProperties(physical, &mut qcount, families.as_mut_ptr());
            }
            let Some(family) = families[..qcount as usize].iter().find(|f| f.flags & 2 != 0 && f.count != 0) else {
                continue;
            };
            let total_bytes = memory.heaps[..memory.heap_count as usize]
                .iter()
                .filter(|h| h.flags & 1 != 0)
                .map(|h| h.size)
                .max()
                .unwrap_or(0);
            let name = props.name.as_flattened().split(|&b| b == 0).next().unwrap_or_default();
            let name = String::from_utf8_lossy(name).trim().to_owned();
            let peer_copy = groups.iter().any(|g| g.len() > 1 && g.contains(&physical));
            out.push(Probe {
                ordinal: index as i32,
                name: if name.is_empty() { format!("Vulkan device {index}") } else { name },
                total_bytes,
                timed: family.timestamp_bits != 0,
                peer_copy,
            });
        }
    }
    out
}

impl Context {
    fn same_group(&self, other: &Self) -> bool {
        matches!((&self.group, &other.group), (Some(a), Some(b)) if Rc::ptr_eq(a, b) && a.peer_copy)
    }

    /// Opens several Vulkan ordinals together, grouping any that share a `VK_KHR_device_group`
    /// into one shared logical `VkDevice` for direct GPU-to-GPU peer copies.
    fn open_group(ordinals: &[i32]) -> io::Result<Vec<Rc<Self>>> {
        if ordinals.len() <= 1 {
            return ordinals.iter().map(|&o| Self::open(o)).collect();
        }
        let inst = instance()?;
        let mut count = 0u32;
        // SAFETY: `inst` is a live VkInstance; two-call pattern enumerates physical devices.
        let list = unsafe {
            check(vkEnumeratePhysicalDevices(inst, &mut count, null_mut()))?;
            let mut list = vec![null_mut(); count as usize];
            check(vkEnumeratePhysicalDevices(inst, &mut count, list.as_mut_ptr()))?;
            list.truncate(count as usize);
            list
        };
        let groups = physical_device_groups(inst);
        let mut result: Vec<Option<Rc<Self>>> = vec![None; ordinals.len()];
        for group in groups.iter().filter(|g| g.len() > 1) {
            let mut members: Vec<(usize, usize, Handle)> = Vec::new();
            for (slot, &ord) in ordinals.iter().enumerate() {
                if let Ok(idx) = usize::try_from(ord)
                    && let Some(&phys) = list.get(idx)
                    && let Some(pos) = group.iter().position(|&p| p == phys)
                    && !members.iter().any(|&(_, gpos, _)| gpos == pos)
                {
                    members.push((slot, pos, phys));
                }
            }
            if members.len() >= 2 {
                let phys_list: Vec<Handle> = members.iter().map(|&(_, _, p)| p).collect();
                if let Ok(ctxs) = Self::open_grouped(&phys_list) {
                    for ((slot, _, _), ctx) in members.into_iter().zip(ctxs) {
                        result[slot] = Some(ctx);
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(ordinals.len());
        for (slot, &ord) in ordinals.iter().enumerate() {
            out.push(match result[slot].take() {
                Some(ctx) => ctx,
                None => Self::open(ord)?,
            });
        }
        Ok(out)
    }

    fn open_grouped(physicals: &[Handle]) -> io::Result<Vec<Rc<Self>>> {
        let mut first = Self::open_physical(physicals[0], Some(physicals))?;
        // Check peer copy support across all pairs on the primary device-local heap.
        let heap = (0..first.memory.heap_count)
            .find(|&h| first.memory.heaps[h as usize].flags & 1 != 0)
            .unwrap_or(0);
        let mut peer_copy = true;
        for a in 0..physicals.len() as u32 {
            for b in 0..physicals.len() as u32 {
                if a == b { continue; }
                let mut features = 0u32;
                // SAFETY: `first.device` is a live device-group logical device; `a`, `b`, `heap` are in range.
                unsafe { vkGetDeviceGroupPeerMemoryFeatures(first.device, heap, a, b, &mut features); }
                // VK_PEER_MEMORY_FEATURE_COPY_SRC_BIT (0x1) | VK_PEER_MEMORY_FEATURE_COPY_DST_BIT (0x2)
                if features & 0x3 != 0x3 {
                    peer_copy = false;
                }
            }
        }
        let shared = Rc::new(SharedDevice {
            device: first.device,
            compiled: first.compiled,
            layout: first.layout,
            set_layout: first.set_layout,
            peer_copy,
        });
        first.group = Some(shared.clone());
        first.device_index = 0;
        first.device_mask = 1;
        let mut out = Vec::with_capacity(physicals.len());
        out.push(Rc::new(first));
        for (idx, &phys) in physicals.iter().enumerate().skip(1) {
            let mut c = Self::default();
            c.device = shared.device;
            c.compiled = shared.compiled;
            c.layout = shared.layout;
            c.set_layout = shared.set_layout;
            c.group = Some(shared.clone());
            c.device_index = idx as u32;
            c.device_mask = 1u32 << idx;
            c.lane = out[0].lane;
            c.beside = out[0].beside;
            c.families = out[0].families.clone();
            c.shuffle = out[0].shuffle;
            c.force_wave32 = out[0].force_wave32;
            c.dot4 = out[0].dot4;
            c.coop = out[0].coop;
            c.address_of = out[0].address_of;
            c.timestamp_bits = out[0].timestamp_bits;
            c.nvidia = out[0].nvidia;
            c.budget_device = if out[0].budget_device.is_null() { null_mut() } else { phys };
            // SAFETY: `phys` is a live physical device belonging to this device group.
            unsafe {
                let mut props = Properties::default();
                vkGetPhysicalDeviceProperties(phys, &mut props);
                let name = props.name.as_flattened().split(|&b| b == 0).next().unwrap_or_default();
                c.name = String::from_utf8_lossy(name).into_owned();
                c.limits = props.limits;
                vkGetPhysicalDeviceMemoryProperties(phys, &mut c.memory);
            }
            out.push(Rc::new(c));
        }
        Ok(out)
    }

    fn open(ordinal: i32) -> io::Result<Rc<Self>> {
        let index = usize::try_from(ordinal).map_err(|_| io::Error::other("negative Vulkan device index"))?;
        let instance = instance()?;
        let mut count = 0;
        // SAFETY: all output handles start null. The two enumeration calls use the
        // advertised capacity, and physical devices stay valid through the instance.
        let physical = unsafe {
            check(vkEnumeratePhysicalDevices(instance, &mut count, null_mut()))?;
            if index >= count as usize {
                return Err(io::Error::new(io::ErrorKind::NotFound, "Vulkan device not found"));
            }
            let mut list = vec![null_mut(); count as usize];
            check(vkEnumeratePhysicalDevices(instance, &mut count, list.as_mut_ptr()))?;
            *list[..count as usize].get(index).ok_or_else(|| io::Error::other("Vulkan device disappeared"))?
        };
        Ok(Rc::new(Self::open_physical(physical, None)?))
    }

    fn open_physical(physical: Handle, group_devices: Option<&[Handle]>) -> io::Result<Self> {
        let instance = instance()?;
        let mut count = 0u32;
        let mut c = Self::default();

        // SAFETY: the family list has room for count entries. We request one queue
        // from an advertised compute family with a live priority and no extensions.
        unsafe {
            let mut props = Properties::default();
            vkGetPhysicalDeviceProperties(physical, &mut props);
            let name = props.name.as_flattened().split(|&b| b == 0).next().unwrap_or_default();
            c.name = String::from_utf8_lossy(name).into_owned();
            c.limits = props.limits;
            c.nvidia = props.version_and_id[2] == 0x10de;
            let separate = props.version_and_id[4] == 2;
            vkGetPhysicalDeviceMemoryProperties(physical, &mut c.memory);
            // The extension list has exactly the capacity passed to the driver.
            if props.version_and_id[0] >= (1 << 22) + (1 << 12) {
                // SAFETY: this 1.1 device supports the properties chain. Both
                // output structures stay live while the driver populates them.
                let mut subgroup = Subgroup::new();
                let mut sg_props = SubgroupSizeProps::new();
                let is_v13 = props.version_and_id[0] >= (1 << 22) + (3 << 12);
                if is_v13 {
                    subgroup.next = std::ptr::from_mut(&mut sg_props).cast();
                }
                let mut identity = Identity { next: std::ptr::from_mut(&mut subgroup).cast(), ..Identity::new() };
                let mut props = Properties2 { next: std::ptr::from_mut(&mut identity).cast(), ..Properties2::new() };
                vkGetPhysicalDeviceProperties2(physical, &mut props);
                #[cfg(windows)]
                if separate && identity.valid != 0 {
                    c.paging = Some((super::paging::Watch::new(identity.luid), Cell::default()));
                }
                let mut n = 0;
                check(vkEnumerateDeviceExtensionProperties(physical, null(), &mut n, null_mut()))?;
                let mut list = vec![Extension::default(); n as usize];
                check(vkEnumerateDeviceExtensionProperties(physical, null(), &mut n, list.as_mut_ptr()))?;
                if list.iter().any(|e| e.name.as_flattened().starts_with(b"VK_EXT_memory_budget\0")) {
                    c.budget_device = physical;
                }
                let base_shuffle = subgroup.stages & COMPUTE != 0 && subgroup.operations & 0x10 != 0;
                let native_wave32 = subgroup.size == super::spirv::LANES;
                let can_force_wave32 = is_v13
                    && !native_wave32
                    && sg_props.min <= super::spirv::LANES
                    && sg_props.max >= super::spirv::LANES
                    && sg_props.stages & COMPUTE != 0;
                if is_v13 {
                    let has_coop_ext = list.iter().any(|e| e.name.as_flattened().starts_with(b"VK_KHR_cooperative_matrix\0"));
                    let mut coop = CoopMatrixFeatures::new();
                    let mut sg_ctrl = SubgroupSizeFeatures { next: std::ptr::from_mut(&mut coop).cast(), ..SubgroupSizeFeatures::new() };
                    let mut mem = MemoryModelFeatures { next: std::ptr::from_mut(&mut sg_ctrl).cast(), ..MemoryModelFeatures::new() };
                    let mut s16 = Storage16Features { next: std::ptr::from_mut(&mut mem).cast(), ..Storage16Features::new() };
                    let mut f16 = Float16Int8Features { next: std::ptr::from_mut(&mut s16).cast(), ..Float16Int8Features::new() };
                    let mut dot = DotProductFeatures { next: std::ptr::from_mut(&mut f16).cast(), ..DotProductFeatures::new() };
                    let mut address = AddressFeatures { next: std::ptr::from_mut(&mut dot).cast(), ..AddressFeatures::new() };
                    let mut feats = Features2 { next: std::ptr::from_mut(&mut address).cast(), ..Features2::new() };
                    vkGetPhysicalDeviceFeatures2(physical, &mut feats);
                    c.force_wave32 = base_shuffle && can_force_wave32 && sg_ctrl.control != 0;
                    c.shuffle = base_shuffle && (native_wave32 || c.force_wave32);
                    c.dot4 = c.shuffle && dot.enabled != 0;
                    if c.shuffle && address.address != 0 {
                        c.address_of = vkGetInstanceProcAddr(instance, c"vkGetBufferDeviceAddress".as_ptr());
                    }
                    if c.shuffle && has_coop_ext && f16.float16 != 0 && s16.storage != 0 && mem.model != 0 && coop.coop != 0 {
                        // Dynamically verify the device supports 16x16x16 F16xF16 -> F32 in Subgroup scope.
                        type GetCoopProps = unsafe extern "system" fn(Handle, *mut u32, *mut CoopMatrixProps) -> i32;
                        let pfn = vkGetInstanceProcAddr(instance, c"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR".as_ptr());
                        if !pfn.is_null() {
                            let get_props: GetCoopProps = std::mem::transmute(pfn);
                            let mut count = 0u32;
                            if get_props(physical, &mut count, null_mut()) == 0 && count > 0 {
                                let mut modes = vec![CoopMatrixProps::new(); count as usize];
                                if get_props(physical, &mut count, modes.as_mut_ptr()) == 0 {
                                    c.coop = modes[..count as usize].iter().any(|p| {
                                        p.m == 16 && p.n == 16 && p.k == 16
                                            && p.a_type == 0 && p.b_type == 0
                                            && p.c_type == 1 && p.result_type == 1
                                            && p.scope == 3
                                    });
                                }
                            }
                        }
                    }
                } else {
                    c.shuffle = base_shuffle && native_wave32;
                }
            }
            vkGetPhysicalDeviceQueueFamilyProperties(physical, &mut count, null_mut());
            let mut families = vec![QueueFamily::default(); count as usize];
            vkGetPhysicalDeviceQueueFamilyProperties(physical, &mut count, families.as_mut_ptr());
            let families = &families[..count as usize];
            c.lane.family = families.iter().position(|f| f.flags & 2 != 0 && f.count != 0)
                .ok_or_else(|| io::Error::other("no Vulkan compute queue"))? as u32;
            c.timestamp_bits = families[c.lane.family as usize].timestamp_bits;
            let priority = 1f32;
            // Neither graphics nor compute, but transfer: the copy engines. Those with other flags decode or encode videos.
            let copies = families.iter().position(|f| f.flags & (1 | 2 | 4 | 0x20 | 0x40) == 4 && f.count != 0);
            // The memory of an integrated GPU is that of the host, so that copies beside the kernels gain little.
            c.beside = copies.filter(|_| separate).map(|i| Lane { family: i as u32, copies: true, ..Lane::default() });
            c.families = [c.lane].iter().chain(&c.beside).map(|l| l.family).collect();
            let queues: Vec<_> = c.families.iter().map(|&family| QueueInfo { family, count: 1, priorities: &priority, ..QueueInfo::new() }).collect();
            // Every device has robustBufferAccess. No index that a shader computes can then reach outside of its descriptors.
            let mut features = [0u32; 55]; // VkPhysicalDeviceFeatures
            features[0] = 1;
            let coop_ext = c"VK_KHR_cooperative_matrix".as_ptr();
            let coop = CoopMatrixFeatures { coop: u32::from(c.coop), ..CoopMatrixFeatures::new() };
            let sg_ctrl = SubgroupSizeFeatures {
                next: if c.coop { std::ptr::from_ref(&coop).cast() } else { null() },
                control: u32::from(c.force_wave32),
                ..SubgroupSizeFeatures::new()
            };
            let mem = MemoryModelFeatures {
                next: if c.force_wave32 {
                    std::ptr::from_ref(&sg_ctrl).cast()
                } else if c.coop {
                    std::ptr::from_ref(&coop).cast()
                } else {
                    null()
                },
                model: u32::from(c.coop),
                ..MemoryModelFeatures::new()
            };
            let s16 = Storage16Features {
                next: if c.coop { std::ptr::from_ref(&mem).cast() } else if c.force_wave32 { std::ptr::from_ref(&sg_ctrl).cast() } else { null() },
                storage: u32::from(c.coop),
                ..Storage16Features::new()
            };
            let f16 = Float16Int8Features {
                next: if c.coop { std::ptr::from_ref(&s16).cast() } else if c.force_wave32 { std::ptr::from_ref(&sg_ctrl).cast() } else { null() },
                float16: u32::from(c.coop),
                ..Float16Int8Features::new()
            };
            let dot = DotProductFeatures {
                next: if c.coop {
                    std::ptr::from_ref(&f16).cast()
                } else if c.force_wave32 {
                    std::ptr::from_ref(&sg_ctrl).cast()
                } else {
                    null()
                },
                enabled: u32::from(c.dot4),
                ..DotProductFeatures::new()
            };
            let next: *const std::ffi::c_void = if c.dot4 {
                std::ptr::from_ref(&dot).cast()
            } else if c.coop {
                std::ptr::from_ref(&f16).cast()
            } else if c.force_wave32 {
                std::ptr::from_ref(&sg_ctrl).cast()
            } else {
                null()
            };
            let address = AddressFeatures { next, address: 1, ..AddressFeatures::new() };
            let next = if c.address_of.is_null() { next } else { std::ptr::from_ref(&address).cast() };
            let group_info = group_devices.map(|devs| DeviceGroupDeviceCreateInfo {
                next,
                count: devs.len() as u32,
                devices: devs.as_ptr(),
                ..DeviceGroupDeviceCreateInfo::new()
            });
            let next = group_info.as_ref().map_or(next, |g| std::ptr::from_ref(g).cast());
            let info = DeviceInfo {
                next,
                count: queues.len() as u32,
                queues: queues.as_ptr(),
                extension_count: u32::from(c.coop),
                extensions: if c.coop { std::ptr::from_ref(&coop_ext).cast() } else { null() },
                features: features.as_ptr().cast(),
                ..DeviceInfo::new()
            };
            c.device = create(|p| vkCreateDevice(physical, &info, null(), p))?;
            for lane in [&mut c.lane].into_iter().chain(&mut c.beside) {
                vkGetDeviceQueue(c.device, lane.family, 0, &mut lane.queue);
            }
        }

        let bindings: [Binding; BINDINGS] = std::array::from_fn(|i| Binding {
            binding: i as u32, kind: STORAGE_BUFFER, count: 1, stages: COMPUTE, samplers: null(),
        });
        let set = SetLayoutInfo { count: BINDINGS as u32, bindings: bindings.as_ptr(), ..SetLayoutInfo::new() };
        let push = PushRange { stages: COMPUTE, offset: 0, size: PUSH_BYTES };
        // SAFETY: the descriptor array and push range match the module interface
        // and fit the minimum Vulkan compute limits. All pointers live across creation.
        unsafe {
            c.compiled = create(|p| vkCreatePipelineCache(c.device, &PipelineCacheInfo::new(), null(), p))?;
            c.set_layout = create(|p| vkCreateDescriptorSetLayout(c.device, &set, null(), p))?;
            let layout = PipelineLayoutInfo {
                set_count: 1, sets: &c.set_layout, range_count: 1, ranges: &push, ..PipelineLayoutInfo::new()
            };
            c.layout = create(|p| vkCreatePipelineLayout(c.device, &layout, null(), p))?;
        }
        Ok(c)
    }

    /// The pipeline of a kernel, for the batch `serial`. The caller keeps it until that batch has ended.
    fn pipeline(self: &Rc<Self>, kernel: Kernel, serial: u64) -> io::Result<Rc<Pipeline>> {
        let mut all = self.pipelines.borrow_mut();
        let old = all.get(&kernel);
        let life = if matches!(kernel, Kernel::PanelProduct { .. }) { RENEW } else { RENEW_OTHERS };
        if let Some(p) = old.filter(|p| !self.nvidia || serial < p.since + life) {
            return Ok(p.clone());
        }
        let code = old.map_or_else(|| kernel.compile(self.shuffle, self.dot4).into(), |p| p.code.clone());
        let new = Rc::new(Pipeline::new(self, code, serial)?);
        all.insert(kernel, new.clone());
        Ok(new)
    }
}

struct Pipeline {
    device: Handle,
    handle: Handle,
    code: Rc<[u32]>,
    /// The first batch that used it.
    since: u64,
}
impl Pipeline {
    fn new(c: &Rc<Context>, code: Rc<[u32]>, since: u64) -> io::Result<Self> {
        let shader = ShaderInfo { bytes: code.len() * 4, code: code.as_ptr(), ..ShaderInfo::new() };
        // SAFETY: only internally generated SPIR-V is accepted. Its main entry point,
        // set and push constants match this device's layout. The shader lives until
        // pipeline creation returns, including on failure.
        let handle = unsafe {
            let module = create(|p| vkCreateShaderModule(c.device, &shader, null(), p))?;
            let req_sg = RequiredSubgroupSize { size: super::spirv::LANES, ..RequiredSubgroupSize::new() };
            let stage = Stage {
                next: if c.force_wave32 { std::ptr::from_ref(&req_sg).cast() } else { null() },
                stage: COMPUTE,
                module,
                name: c"main".as_ptr(),
                ..Stage::new()
            };
            let info = PipelineInfo { stage, layout: c.layout, index: -1, ..PipelineInfo::new() };
            let result = create(|p| vkCreateComputePipelines(c.device, c.compiled, 1, &info, null(), p));
            vkDestroyShaderModule(c.device, module, null());
            result?
        };
        Ok(Self { device: c.device, handle, code, since })
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        // SAFETY: only the context and batches hold it. The context clears its list before it destroys the device. A batch does so
        // once it has ended or in its own drop, and has the context until then.
        unsafe { vkDestroyPipeline(self.device, self.handle, null()) };
    }
}

impl Context {
    /// Bytes that may still come before Windows moves some out to RAM. A limit of `--gpus` stands for itself.
    #[cfg(windows)]
    fn resident(&self, budget: u64) -> u64 {
        use super::paging::RESERVE;
        let Some((watch, fit)) = self.paging.as_ref().filter(|_| self.most.get().is_none()) else { return u64::MAX };
        let local = self.local_bytes.get();
        let mut now = fit.get();
        if let Some(reading) = watch.read() && now.learn(reading, self.host_peak.get(), local) {
            self.host_peak.set(self.host_bytes.get());
            fit.set(now);
        }
        budget.saturating_sub(RESERVE).min(now.limit().unwrap_or(u64::MAX)).saturating_sub(local)
    }
    #[cfg(not(windows))]
    fn resident(&self, _: u64) -> u64 {
        u64::MAX
    }
}

impl Drop for Context {

    fn drop(&mut self) {
        // SAFETY: this is the last owner, after every batch and buffer. A failed
        // constructor only installs successful handles. Vulkan allows null children.
        // When `self.group` is `Some`, `SharedDevice::drop` destroys the shared logical
        // device once every `Context` in the group has cleared its pipelines and dropped.
        unsafe {
            if !self.device.is_null() {
                self.pipelines.get_mut().clear();
                if self.group.is_none() {
                    vkDestroyPipelineCache(self.device, self.compiled, null());
                    vkDestroyPipelineLayout(self.device, self.layout, null());
                    vkDestroyDescriptorSetLayout(self.device, self.set_layout, null());
                    vkDestroyDevice(self.device, null());
                }
            }
        }
    }
}

/// Where a block lies.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Device,
    /// Host memory that the GPU reads.
    Upload,
    /// Host memory that the CPU reads, which has to be in its caches: others take a hundred times as long.
    Readback,
}

/// An allocation of the driver.
struct Memory {
    context: Rc<Context>,
    handle: Handle,
    local: u64,
    host: u64,
}
impl Memory {
    /// `size` bytes of one of the types in the mask `types` that suits `place`.
    fn new(context: &Rc<Context>, size: u64, types: u32, place: Place) -> io::Result<Self> {
        if context.allocations.get() >= context.limits.allocations {
            return Err(io::Error::new(io::ErrorKind::OutOfMemory, "too many Vulkan allocations"));
        }
        // DEVICE_LOCAL, or HOST_VISIBLE | HOST_COHERENT, and HOST_CACHED if there is such memory.
        let wanted: &[u32] = match place {
            Place::Device => &[1],
            Place::Upload => &[2 | 4],
            Place::Readback => &[2 | 4 | 8, 2 | 4],
        };
        let fits = |flags: u32| (0..context.memory.type_count)
            .find(|&i| types & (1 << i) != 0 && context.memory.types[i as usize].flags & flags == flags);
        let index = wanted.iter().find_map(|&flags| fits(flags))
            .ok_or_else(|| io::Error::other("no compatible Vulkan memory type"))?;
        let heap = context.memory.types[index as usize].heap;
        let local = if context.memory.heaps[heap as usize].flags & 1 != 0 { size } else { 0 };
        if local > 0 && context.local_bytes.get().saturating_add(local) > context.most.get().unwrap_or(u64::MAX) {
            return Err(io::Error::new(io::ErrorKind::OutOfMemory, "Vulkan: out of the memory that --gpus allows"));
        }
        // DEVICE_ADDRESS (0x2) when shaders read by address, plus DEVICE_MASK (0x1) inside a VK_KHR_device_group.
        let mut flag_bits = 0u32;
        if place == Place::Device && !context.address_of.is_null() {
            flag_bits |= 2;
        }
        if context.device_mask != 0 {
            flag_bits |= 1;
        }
        let flags = AllocationFlags { flags: flag_bits, devices: context.device_mask, ..AllocationFlags::new() };
        let info = AllocationInfo { size, index, next: if flag_bits != 0 { std::ptr::from_ref(&flags).cast() } else { null() }, ..AllocationInfo::new() };
        // SAFETY: a live device and one of its memory types. The driver refuses sizes that it does not have.
        let handle = unsafe { create(|p| vkAllocateMemory(context.device, &info, null(), p))? };
        context.allocations.set(context.allocations.get() + 1);
        context.local_bytes.set(context.local_bytes.get() + local);
        let host = size - local;
        context.host_bytes.set(context.host_bytes.get() + host);
        context.host_peak.set(context.host_peak.get().max(context.host_bytes.get()));
        Ok(Self { context: context.clone(), handle, local, host })
    }
}
impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: every buffer in it holds an Rc, so all of them are gone. This also ends a mapping.
        unsafe { vkFreeMemory(self.context.device, self.handle, null()) };
        self.context.allocations.set(self.context.allocations.get() - 1);
        self.context.local_bytes.set(self.context.local_bytes.get() - self.local);
        self.context.host_bytes.set(self.context.host_bytes.get() - self.host);
    }
}

/// Device memory for the buffers of passes.
struct Slab {
    memory: Rc<Memory>,
    large: bool,
    parts: RefCell<Arena>,
}

struct Block {
    context: Rc<Context>,
    buffer: Handle,
    /// None only while it is made.
    memory: Option<Rc<Memory>>,
    /// The slab with its memory, and where that starts.
    part: Option<(Rc<Slab>, u64)>,
    mapped: Handle,
    size: usize,
    place: Place,
    /// The last batch of kernels that uses it.
    used: Cell<u64>,
}

impl Block {
    /// A buffer without memory, and what it needs.
    fn bare(context: &Rc<Context>, size: usize, place: Place) -> io::Result<(Self, Requirements)> {
        if size == 0 || size > context.limits.storage_range as usize || !size.is_multiple_of(4) {
            return Err(io::Error::other("unsupported Vulkan buffer size"));
        }
        let mut block = Self { context: context.clone(), buffer: null_mut(), memory: None, part: None, mapped: null_mut(), size, place, used: Cell::new(0) };
        // Transfer source and destination, plus storage on the GPU, with an address where shaders can use it.
        let info = BufferInfo {
            size: size as u64,
            usage: match place {
                Place::Device if context.address_of.is_null() => 3 | 0x20,
                Place::Device => 3 | 0x20 | 0x20000,
                _ => 3,
            },
            // Both queues may use it without a change of owner.
            sharing: u32::from(context.families.len() > 1), count: context.families.len() as u32, families: context.families.as_ptr().cast(),
            ..BufferInfo::new()
        };
        let mut req = Requirements::default();
        // SAFETY: size and usage are nonzero. The buffer belongs to this device,
        // and the driver writes exactly one Requirements structure.
        unsafe {
            block.buffer = create(|p| vkCreateBuffer(context.device, &info, null(), p))?;
            vkGetBufferMemoryRequirements(context.device, block.buffer, &mut req);
        }
        Ok((block, req))
    }
    fn bind(mut self, memory: Rc<Memory>, at: u64) -> io::Result<Rc<Self>> {
        // SAFETY: the callers pass memory of a type that the buffer allows, with its size free from `at` on, which is a multiple
        // of its alignment. The block holds the memory for as long as the buffer lives.
        unsafe { check(vkBindBufferMemory(self.context.device, self.buffer, memory.handle, at))? };
        self.memory = Some(memory);
        Ok(Rc::new(self))
    }
    /// A buffer with memory of its own.
    fn new(context: &Rc<Context>, size: usize, place: Place) -> io::Result<Rc<Self>> {
        let (block, req) = Self::bare(context, size, place)?;
        block.bind(Rc::new(Memory::new(context, req.size, req.types, place)?), 0)
    }
    /// Whether a buffer of `size` bytes with these needs fits a part of a slab, which starts at a multiple of 256.
    fn shares(req: &Requirements, size: usize) -> bool {
        req.size <= size.next_multiple_of(256) as u64 && 256u64.is_multiple_of(req.alignment.max(1))
    }
    /// A buffer in one of the slabs, if one has room.
    fn within(context: &Rc<Context>, slabs: &[Rc<Slab>], size: usize) -> io::Result<Option<Rc<Self>>> {
        for slab in slabs.iter().filter(|s| s.large == (size >= LARGE)) {
            let Some(at) = slab.parts.borrow_mut().take(size) else { continue };
            let made = Self::bare(context, size, Place::Device);
            let Ok((mut block, req)) = made else {
                slab.parts.borrow_mut().give(at, size);
                return made.map(|_| None);
            };
            // Dropped from here on, the block gives the part back.
            block.part = Some((slab.clone(), at));
            // Slabs come from the needs of such a buffer. One that needs more than its size gets memory of its own.
            if !Self::shares(&req, size) {
                return Ok(None);
            }
            return block.bind(slab.memory.clone(), at).map(Some);
        }
        Ok(None)
    }
    /// Where shaders find it: the low and the high word.
    fn address(&self) -> Option<[u32; 2]> {
        if self.context.address_of.is_null() || self.place != Place::Device || self.memory.is_none() {
            return None;
        }
        type AddressOf = unsafe extern "system" fn(Handle, &AddressInfo) -> u64;
        // SAFETY: the driver gave this function under its name, and the device has the feature. The buffer has the usage and
        // memory with the flag, as every one on the device.
        let at = unsafe {
            let of: AddressOf = std::mem::transmute(self.context.address_of);
            of(self.context.device, &AddressInfo { buffer: self.buffer, ..AddressInfo::new() })
        };
        (at != 0).then_some([at as u32, (at >> 32) as u32])
    }
    fn memory(&self) -> Handle {
        self.memory.as_ref().map_or(null_mut(), |m| m.handle)
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: batches retain all referenced blocks until completion. The
        // buffer goes before its memory, also if construction failed while binding.
        unsafe {
            if !self.mapped.is_null() {
                vkUnmapMemory(self.context.device, self.memory());
            }
            vkDestroyBuffer(self.context.device, self.buffer, null());
        }
        if let Some((slab, at)) = &self.part {
            slab.parts.borrow_mut().give(*at, self.size);
        }
    }
}

/// Buffers that a kernel may read by address. Descriptors do not name them, so that the batch has to know.
#[derive(Clone)]
pub(super) struct Reach(Rc<[Rc<Block>]>);
/// Stands for all of them where a batch looks for hazards. No buffer has this handle.
const ANY: Handle = null_mut();

/// Only coherent transfer buffers enter the staging pool. A pending transfer holds
/// a second Rc, so the host cannot obtain a mapping while the queue uses the bytes.
struct Staging(Rc<Block>);

impl Staging {
    // Keep the coherent mapping for the block's lifetime. Only the sole
    // owner can touch it, after the last transfer's fence has signaled.
    fn map(&mut self) -> io::Result<&mut Block> {
        let block = Rc::get_mut(&mut self.0).ok_or_else(|| io::Error::other("transfer still in flight"))?;
        if block.mapped.is_null() {
            // SAFETY: this dedicated, unmapped host-visible allocation covers
            // size bytes. Block::drop unmaps it before releasing the memory.
            block.mapped = unsafe {
                create(|p| vkMapMemory(block.context.device, block.memory(), 0, block.size as u64, 0, p))?
            };
        }
        Ok(block)
    }

    fn fill(&mut self, input: &mut impl Read, len: usize) -> io::Result<()> {
        let block = self.map()?;
        if len > block.size {
            return Err(io::Error::other("staging upload exceeds allocation"));
        }
        // SAFETY: exclusive mapped memory of the driver, where any bytes are valid
        // u8. Staging sizes are multiples of 256, so the padding is inside too.
        let data = unsafe {
            let at = block.mapped.cast::<u8>();
            // Only the padding needs a value of its own. Mapped memory holds valid bytes from the start.
            at.add(len).write_bytes(0, len.next_multiple_of(4) - len);
            std::slice::from_raw_parts_mut(at, len)
        };
        input.read_exact(data)
    }

    /// Copies `parts` to the start, each from a multiple of four on.
    fn fill_parts(&mut self, parts: &[&[u8]]) -> io::Result<()> {
        let block = self.map()?;
        if parts.iter().map(|p| p.len().next_multiple_of(4)).sum::<usize>() > block.size {
            return Err(io::Error::other("staging upload exceeds allocation"));
        }
        // SAFETY: as in `fill`, exclusive mapped memory of `size` bytes.
        let mut left = unsafe { std::slice::from_raw_parts_mut(block.mapped.cast::<u8>(), block.size) };
        let mut pairs = Vec::with_capacity(parts.len());
        for from in parts {
            let (to, rest) = left.split_at_mut(from.len().next_multiple_of(4));
            to[from.len()..].fill(0);
            pairs.push((&mut to[..from.len()], *from));
            left = rest;
        }
        crate::sys::parallel::chunks(&mut pairs, 1, |_, p| p.iter_mut().for_each(|(to, from)| to.copy_from_slice(from)));
        Ok(())
    }

    fn floats(&mut self, len: usize) -> io::Result<Vec<f32>> {
        let map = self.map()?;
        if len > map.size || !len.is_multiple_of(4) {
            return Err(io::Error::other("invalid Vulkan readback size"));
        }
        let mut values = vec![0f32; len / 4];
        // SAFETY: the transfer and host barrier completed before mapping, the
        // ranges are disjoint, and every bit pattern is a valid f32.
        unsafe { std::ptr::copy_nonoverlapping(map.mapped.cast::<u8>(), values.as_mut_ptr().cast(), len) };
        Ok(values)
    }
}

/// A command buffer, its descriptors and the resources it references. No descriptor
/// can be retargeted while any command in this batch is still executing.
struct Batch {
    context: Rc<Context>,
    lane: Lane,
    /// What it waits for before it starts, and what it signals.
    waits: Vec<Signal>,
    signal: Option<Handle>,
    pool: Handle,
    cmd: Handle,
    descriptors: Handle,
    sets: Vec<Handle>,
    used_sets: usize,
    queries: Handle,
    measurements: Vec<Spent>,
    fence: Handle,
    held: Vec<Rc<Block>>,
    reached: Vec<Reach>,
    pipelines: Vec<Rc<Pipeline>>,
    staging: Vec<Staging>,
    written: Vec<Handle>,
    read: Vec<Handle>,
    bytes: usize,
    count: u32,
    /// How many batches came before it.
    serial: u64,
    /// The operations now recorded do not depend on each other, and whether they have their barrier. The query that times them.
    together: bool,
    joined: bool,
    open: Option<u32>,
}

impl Batch {
    fn new(context: &Rc<Context>, lane: Lane) -> io::Result<Self> {
        let mut b = Self {
            context: context.clone(), lane, waits: vec![], signal: None, pool: null_mut(), cmd: null_mut(), descriptors: null_mut(),
            sets: vec![], used_sets: 0, queries: null_mut(), measurements: vec![], fence: null_mut(), held: vec![], reached: vec![], pipelines: vec![], staging: vec![],
            written: vec![], read: vec![], bytes: 0, count: 0, serial: 0, together: false, joined: false, open: None,
        };
        let d = context.device;
        let info = CommandPoolInfo { family: lane.family, ..CommandPoolInfo::new() };
        let size = PoolSize { kind: STORAGE_BUFFER, count: BATCH * BINDINGS as u32 };
        let sets = DescriptorPoolInfo { sets: BATCH, count: 1, sizes: &size, ..DescriptorPoolInfo::new() };
        // SAFETY: the pool belongs to the queue's family. Allocate a
        // single primary command buffer and room for one set per operation.
        unsafe {
            b.pool = create(|p| vkCreateCommandPool(d, &info, null(), p))?;
            let cmd = CommandInfo { pool: b.pool, count: 1, ..CommandInfo::new() };
            b.cmd = create(|p| vkAllocateCommandBuffers(d, &cmd, p))?;
            b.descriptors = create(|p| vkCreateDescriptorPool(d, &sets, null(), p))?;
            b.fence = create(|p| vkCreateFence(d, &FenceInfo::new(), null(), p))?;
        }
        Ok(b)
    }

    fn begin(&mut self) -> io::Result<()> {
        let d = self.context.device;
        let group_begin = DeviceGroupBeginInfo { device_mask: self.context.device_mask, ..DeviceGroupBeginInfo::new() };
        let begin_info = BeginInfo {
            flags: 1,
            next: if self.context.device_mask != 0 { std::ptr::from_ref(&group_begin).cast() } else { null() },
            ..BeginInfo::new()
        };
        // SAFETY: only new or completed batches are idle. Resetting the pool
        // returns the primary buffer to the initial state for another recording.
        unsafe {
            check(vkResetCommandPool(d, self.pool, 0))?;
            check(vkResetFences(d, 1, &self.fence))?;
            check(vkBeginCommandBuffer(self.cmd, &begin_info))?;
        }
        self.count = 0;
        self.used_sets = 0;
        self.bytes = 0;
        self.joined = false;
        self.written.clear();
        self.read.clear();
        Ok(())
    }

    /// The operations that ran together have ended.
    fn close(&mut self) {
        if let Some(query) = self.open.take() {
            // SAFETY: `measure` made this pair for a batch that is still recorded. BOTTOM_OF_PIPE.
            unsafe { vkCmdWriteTimestamp(self.cmd, 0x2000, self.queries, query + 1) };
        }
        self.joined = false;
    }

    fn submit(&mut self) -> io::Result<()> {
        self.close();
        let waits: Vec<Handle> = self.waits.iter().map(|s| s.semaphore).collect();
        let stages = vec![SHADER_STAGE | TRANSFER_STAGE; waits.len()];
        let info = Submit {
            count: 1, commands: &self.cmd,
            wait_count: waits.len() as u32, waits: waits.as_ptr().cast(), wait_stages: stages.as_ptr().cast(),
            signal_count: u32::from(self.signal.is_some()), signals: self.signal.as_ref().map_or(null(), |s| std::ptr::from_ref(s).cast()),
            ..Submit::new()
        };
        // SAFETY: end the sole recording before submitting it once. The queue
        // retains this batch and its unsignaled fence until completion. Each
        // semaphore has one signal, submitted before, and this is its one wait.
        unsafe {
            check(vkEndCommandBuffer(self.cmd))?;
            check(vkQueueSubmit(self.lane.queue, 1, &info, self.fence))
        }
    }

    fn ready(&self) -> io::Result<bool> {
        // SAFETY: this is a submitted batch with an unreset, live fence.
        match unsafe { vkGetFenceStatus(self.context.device, self.fence) } {
            1 => Ok(false), // VK_NOT_READY
            status => check(status).map(|_| true),
        }
    }

    fn barrier(&self, host: bool) {
        // Compute and transfer hazards, including later reuse of a temporary
        // buffer. A download additionally makes transfer writes visible to the host.
        let (src, dst, access) = if host {
            (TRANSFER_STAGE, HOST_STAGE, Barrier { src: TRANSFER_WRITE, dst: HOST_READ, ..Barrier::new() })
        } else {
            let stages = if self.lane.copies { TRANSFER_STAGE } else { SHADER_STAGE | TRANSFER_STAGE };
            let writes = SHADER_WRITE | TRANSFER_WRITE;
            let all = writes | SHADER_READ | TRANSFER_READ;
            let [writes, all] = [writes, all].map(|a| if self.lane.copies { a & (TRANSFER_WRITE | TRANSFER_READ) } else { a });
            (stages, stages, Barrier { src: writes, dst: all, ..Barrier::new() })
        };
        // SAFETY: recording on a compute/transfer queue with compatible access
        // masks. The dependency is global and needs no buffer or image arrays.
        unsafe { vkCmdPipelineBarrier(self.cmd, src, dst, 0, 1, &access, 0, null(), 0, null()) }
    }

    fn measure(&mut self, part: Option<&'static str>, name: &'static str, kind: Work, bytes: usize) -> io::Result<Option<u32>> {
        let Some(part) = part else { return Ok(None) };
        if let (Some(_), Some(all)) = (self.open, self.measurements.last_mut()) {
            all.count += 1;
            all.bytes += bytes;
            return Ok(None);
        }
        let query = self.measurements.len() as u32 * 2;
        let stage = if kind == Work::Copy { TRANSFER_STAGE } else { SHADER_STAGE };
        // SAFETY: only queues with timestamps supply a part. Each of at most
        // BATCH operations owns two indices until its fence signals.
        unsafe {
            if self.queries.is_null() {
                let info = QueryPoolInfo { kind: 2, count: BATCH * 2, ..QueryPoolInfo::new() };
                self.queries = create(|p| vkCreateQueryPool(self.context.device, &info, null(), p))?;
            }
            vkCmdResetQueryPool(self.cmd, self.queries, query, 2);
            vkCmdWriteTimestamp(self.cmd, stage, self.queries, query);
        }
        self.measurements.push(Spent { part, name, kind, count: 1, bytes, seconds: 0. });
        if self.together {
            self.open = Some(query);
            return Ok(None);
        }
        Ok(Some(query))
    }

    fn sync(&mut self, reads: &[Handle], writes: &[Handle], force: bool) {
        let hazard = if self.together { !std::mem::replace(&mut self.joined, true) } else { self.count == 0
            || force
            || reads.iter().any(|h| self.written.contains(h))
            || writes.iter().any(|h| self.written.contains(h) || self.read.contains(h)) };
        if hazard {
            self.barrier(false);
            self.written.clear();
            self.read.clear();
        }
        for &h in reads {
            if !self.read.contains(&h) {
                self.read.push(h);
            }
        }
        for &h in writes {
            if !self.written.contains(&h) {
                self.written.push(h);
            }
        }
    }

    fn copy(&mut self, part: Option<&'static str>, dst: &Rc<Block>, offset: usize, src: &Rc<Block>, from: usize, size: usize) -> io::Result<()> {
        if size == 0 || !size.is_multiple_of(4) || !offset.is_multiple_of(4) || !from.is_multiple_of(4)
            || from > src.size || size > src.size - from || offset > dst.size || size > dst.size - offset
            || (Rc::ptr_eq(dst, src) && from.abs_diff(offset) < size)
            || !Rc::ptr_eq(&self.context, &src.context) || !Rc::ptr_eq(&self.context, &dst.context)
        {
            return Err(io::Error::other("invalid Vulkan copy"));
        }
        // It may go to memory that kernels read by address.
        let writes = [dst.buffer, ANY];
        self.sync(&[src.buffer], &writes[..1 + usize::from(dst.place == Place::Device)], part.is_some());
        let query = self.measure(part, "Copy", Work::Copy, size)?;
        let region = CopyRegion { src: from as u64, dst: offset as u64, size: size as u64 };
        // SAFETY: disjoint, aligned, in-bounds regions of transfer-capable
        // buffers on this device. Both are retained until the fence signals.
        if !self.lane.copies {
            [src, dst].iter().for_each(|b| b.used.set(self.serial));
        }
        self.held.extend([src.clone(), dst.clone()]);
        unsafe {
            vkCmdCopyBuffer(self.cmd, src.buffer, dst.buffer, 1, &region);
            if let Some(query) = query {
                vkCmdWriteTimestamp(self.cmd, 0x2000, self.queries, query + 1);
            }
        }
        self.count += 1;
        Ok(())
    }

    /// Direct GPU-to-GPU copy inside a `VK_KHR_device_group` logical device using `vkCmdSetDeviceMask`.
    fn copy_peer(
        &mut self,
        part: Option<&'static str>,
        dst: &Rc<Block>,
        src: &Rc<Block>,
        size: usize,
        dst_mask: u32,
    ) -> io::Result<()> {
        if size == 0 || size > dst.size || size > src.size || !size.is_multiple_of(4) {
            return Err(io::Error::other("invalid Vulkan peer copy"));
        }
        let writes = [dst.buffer, ANY];
        self.sync(&[src.buffer], &writes[..1 + usize::from(dst.place == Place::Device)], part.is_some());
        let query = self.measure(part, "between GPUs", Work::Copy, size)?;
        let region = CopyRegion { src: 0, dst: 0, size: size as u64 };
        self.held.extend([src.clone(), dst.clone()]);
        let own_mask = self.context.device_mask;
        // SAFETY: `src` and `dst` belong to the same `VK_KHR_device_group` logical device whose
        // peer memory features include COPY_SRC | COPY_DST; both blocks stay alive in `self.held`
        // until the fence signals.
        unsafe {
            vkCmdSetDeviceMask(self.cmd, dst_mask);
            vkCmdCopyBuffer(self.cmd, src.buffer, dst.buffer, 1, &region);
            vkCmdSetDeviceMask(self.cmd, own_mask);
            if let Some(query) = query {
                vkCmdWriteTimestamp(self.cmd, 0x2000, self.queries, query + 1);
            }
        }
        self.count += 1;
        Ok(())
    }

    fn collect(&mut self) -> io::Result<()> {
        if self.measurements.is_empty() {
            return Ok(());
        }
        let c = &self.context;
        let mut ticks = vec![0u64; self.measurements.len() * 2];
        // SAFETY: the batch fence has signaled. Every pair was reset and
        // written in this submission. The slice holds one u64 per query.
        unsafe {
            check(vkGetQueryPoolResults(c.device, self.queries, 0, ticks.len() as u32,
                size_of_val(&ticks[..]), ticks.as_mut_ptr(), 8, 1))?;
        }
        let mask = u64::MAX >> (64 - c.timestamp_bits);
        let period = f32::from_bits(c.limits.timing_and_raster[1]) as f64 * 1e-9;
        let mut results = c.results.borrow_mut();
        for (mut spent, pair) in self.measurements.drain(..).zip(ticks.as_chunks::<2>().0) {
            spent.seconds = (pair[1].wrapping_sub(pair[0]) & mask) as f64 * period;
            spent.record(&mut results);
        }
        Ok(())
    }

    fn dispatch(&mut self, mut plan: Plan<'_>, reach: Option<&Reach>, part: Option<&'static str>) -> io::Result<()> {
        let pipeline = self.context.pipeline(plan.kernel, self.serial)?;
        if self.pipelines.iter().all(|p| !Rc::ptr_eq(p, &pipeline)) {
            self.pipelines.push(pipeline.clone());
        }
        let pipeline = pipeline.handle;
        let c = &self.context;
        let slot = self.used_sets;
        if slot >= self.sets.len() {
            let info = SetInfo { pool: self.descriptors, count: 1, layouts: &c.set_layout, ..SetInfo::new() };
            // SAFETY: at most BATCH dispatches per recording. Copies need no
            // descriptors, and all layouts come from this context.
            self.sets.push(unsafe { create(|p| vkAllocateDescriptorSets(c.device, &info, p))? });
        }
        let set = self.sets[slot];
        self.used_sets += 1;
        let ranges = plan.buffers.map(|b| Range { buffer: b.block.buffer, offset: 0, size: b.size.next_multiple_of(4) as u64 });
        let writes: [Write; BINDINGS] = std::array::from_fn(|i| Write {
            set, binding: i as u32, count: 1, kind: STORAGE_BUFFER, buffers: &ranges[i], ..Write::new()
        });
        plan.buffers.iter().for_each(|b| b.block.used.set(self.serial));
        self.held.extend(plan.buffers.map(|b| b.block.clone()));
        let handles = plan.buffers.map(|b| b.block.buffer);
        let written = if plan.kernel.writes_binding1() { &handles[..2] } else { &handles[..1] };
        if let Some(reach) = reach {
            reach.0.iter().for_each(|b| b.used.set(self.serial));
            self.reached.push(reach.clone());
        }
        let [a, b, c, d] = handles;
        self.sync(&[a, b, c, d, ANY][..BINDINGS + usize::from(reach.is_some())], written, part.is_some());
        let query = self.measure(part, plan.kernel.name(), Work::Kernel, 0)?;
        let c = &self.context;
        // SAFETY: a checked plan uses this device's buffers. Every descriptor
        // covers the logical range rounded up to a word within the allocation.
        // Set, pipeline and push constants use the same layout. The split grids
        // write disjoint output ranges and each fits the Vulkan X dimension.
        unsafe {
            vkUpdateDescriptorSets(c.device, BINDINGS as u32, writes.as_ptr(), 0, null());
            vkCmdBindPipeline(self.cmd, 1, pipeline);
            vkCmdBindDescriptorSets(self.cmd, 1, c.layout, 0, 1, &set, 0, null());
            let mut first = 0;
            while first < plan.groups {
                let groups = (plan.groups - first).min(MAX_GROUPS);
                plan.params[0] = first;
                vkCmdPushConstants(self.cmd, c.layout, COMPUTE, 0, PUSH_BYTES, plan.params.as_ptr().cast());
                vkCmdDispatch(self.cmd, groups, 1, 1);
                first += groups;
            }
            if let Some(query) = query {
                vkCmdWriteTimestamp(self.cmd, 0x2000, self.queries, query + 1); // BOTTOM_OF_PIPE
            }
        }
        self.count += 1;
        Ok(())
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        let d = self.context.device;
        // SAFETY: the queue drains pending batches before dropping them. The
        // two pools own all their command buffers and descriptor sets.
        unsafe {
            vkDestroyCommandPool(d, self.pool, null());
            vkDestroyQueryPool(d, self.queries, null());
            vkDestroyDescriptorPool(d, self.descriptors, null());
            vkDestroyFence(d, self.fence, null());
        }
        // While the context, which has the device, is still there.
        self.pipelines.clear();
    }
}

struct Queue {
    context: Rc<Context>,
    lane: Lane,
    /// What the next batch waits for, and signals to use again.
    awaited: Vec<Signal>,
    signals: Vec<Signal>,
    current: Option<Batch>,
    pending: VecDeque<Batch>,
    idle: Vec<Batch>,
    staging: Vec<Staging>,
    failed: bool,
    together: bool,
    /// Batches submitted so far.
    submitted: u64,
    #[cfg(test)]
    waits: usize,
}

impl Queue {
    fn new(context: Rc<Context>, lane: Lane) -> Self {
        Self {
            context, lane, awaited: vec![], signals: vec![], current: None, pending: VecDeque::new(), idle: vec![], staging: vec![], failed: false, together: false, submitted: 0,
            #[cfg(test)]
            waits: 0,
        }
    }

    fn submit(&mut self) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other("Vulkan queue submission failed"));
        }
        if let Some(mut b) = self.current.take() {
            self.pending.reserve(1);
            self.submitted += 1;
            b.waits = std::mem::take(&mut self.awaited);
            // After a submission failure it would be incorrect to read results
            // or let further commands use data that was never produced.
            self.failed = true;
            b.submit()?;
            self.pending.push_back(b);
            self.failed = false;
        }
        Ok(())
    }

    fn reclaim(&mut self, all: bool) -> io::Result<()> {
        while let Some(b) = self.pending.front() {
            if !all && !b.ready()? {
                break;
            }
            self.reclaim_one()?;
        }
        Ok(())
    }

    /// Takes back what the oldest batch used, which has ended.
    fn reclaim_one(&mut self) -> io::Result<()> {
        if let Some(mut b) = self.pending.pop_front() {
            b.collect()?;
            b.held.clear();
            b.reached.clear();
            b.pipelines.clear();
            b.signal = None;
            self.signals.append(&mut b.waits);
            for s in b.staging.drain(..) {
                self.recycle(s);
            }
            self.idle.push(b);
        }
        Ok(())
    }

    fn record(&mut self) -> io::Result<&mut Batch> {
        if self.failed {
            return Err(io::Error::other("Vulkan queue submission failed"));
        }
        if self.current.as_ref().is_some_and(|b| b.count == BATCH || b.bytes >= STAGING_BYTES) {
            self.submit()?;
        }
        if self.current.is_none() {
            self.reclaim(false)?;
            let mut b = match self.idle.pop() {
                Some(b) => b,
                None => Batch::new(&self.context, self.lane)?,
            };
            b.begin()?;
            b.serial = self.submitted + 1;
            self.current = Some(b);
        }
        let b = self.current.as_mut().unwrap();
        b.together = self.together;
        Ok(b)
    }

    /// Whether the first `serial` batches have ended.
    fn over(&mut self, serial: u64) -> io::Result<bool> {
        self.reclaim(false)?;
        Ok(serial <= self.submitted && self.pending.front().is_none_or(|b| b.serial > serial))
    }

    /// Waits for the first `serial` batches, while later ones go on.
    fn wait(&mut self, serial: u64) -> io::Result<()> {
        let clock = std::time::Instant::now();
        while let Some(b) = self.pending.front().filter(|b| b.serial <= serial) {
            if b.ready()? {
                self.reclaim_one()?;
            } else if clock.elapsed() < SPIN {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(20));
            }
        }
        Ok(())
    }

    fn stage(&mut self, size: usize, place: Place) -> io::Result<Staging> {
        self.reclaim(false)?;
        let size = size.next_multiple_of(256);
        if let Some(i) = self.staging.iter().rposition(|s| s.0.place == place && s.0.size >= size && s.0.size <= size * 2) {
            return Ok(self.staging.swap_remove(i));
        }
        // The host must not run far ahead of the GPU: new host memory is slower than used memory.
        while place == Place::Upload && self.pending.iter().map(|b| b.bytes).sum::<usize>() > STAGING_AHEAD {
            let oldest = self.pending[0].serial;
            self.wait(oldest)?;
        }
        if let Some(i) = self.staging.iter().rposition(|s| s.0.place == place && s.0.size >= size && s.0.size <= size * 2) {
            return Ok(self.staging.swap_remove(i));
        }
        Ok(Staging(Block::new(&self.context, size, place)?))
    }

    fn recycle(&mut self, s: Staging) {
        // Rows that the CPU reads can be long. The next layer reads as many.
        if s.0.size <= if s.0.place == Place::Readback { STAGING_BYTES } else { UPLOAD_CHUNK } {
            let mut cached = self.staging.iter().map(|b| b.0.size).sum::<usize>();
            while self.staging.len() >= 128 || cached + s.0.size > STAGING_AHEAD + 2 * STAGING_BYTES {
                cached -= self.staging.remove(0).0.size;
            }
            self.staging.push(s);
        }
    }

    fn sync(&mut self) -> io::Result<()> {
        self.submit()?;
        if !self.pending.is_empty() {
            #[cfg(test)]
            { self.waits += 1; }
            // To sleep and wake takes longer than most waits between layers.
            let clock = std::time::Instant::now();
            while clock.elapsed() < SPIN {
                if self.pending.back().is_none_or(|b| b.ready().unwrap_or(true)) {
                    break;
                }
                std::hint::spin_loop();
            }
            // SAFETY: Rc and exclusive queue access serialize submissions. The
            // queue stays alive until all of these resources have been reclaimed.
            unsafe { check(vkQueueWaitIdle(self.lane.queue))? };
            self.reclaim(true)?;
        }
        Ok(())
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        if !self.pending.is_empty() {
            // SAFETY: no concurrent submissions, and all resources are still held.
            let status = unsafe { vkQueueWaitIdle(self.lane.queue) };
            if !matches!(status, 0 | -4) {
                // An unsuccessful wait other than device loss cannot establish
                // completion. Retain the pending resources and context in that case.
                std::mem::forget((std::mem::take(&mut self.pending), std::mem::take(&mut self.awaited)));
            }
        }
    }
}

pub struct Device {
    context: Rc<Context>,
    /// Copies beside the kernels. Dropped first, as the other one holds the signals between them.
    copies: Option<RefCell<Queue>>,
    queue: RefCell<Queue>,
    free: RefCell<Vec<Rc<Block>>>,
    slabs: RefCell<Vec<Rc<Slab>>>,
    rounded: RefCell<Option<(Handle, usize, Rc<Block>, usize)>>,
    half_input: RefCell<Option<(Handle, usize, u32, Rc<Block>, usize)>>,
    scratch_w: RefCell<Option<Rc<Block>>>,
    stats: Cell<Stats>,
    pub(super) part: Cell<&'static str>,
    pub(super) timed: Cell<bool>,
}

/// Values on their way to the host.
pub(super) struct Arriving {
    device: Rc<Device>,
    stage: Staging,
    size: usize,
    serial: u64,
}
impl Arriving {
    pub(super) fn wait(mut self) -> io::Result<Vec<f32>> {
        let mut q = self.device.queue.borrow_mut();
        q.wait(self.serial)?;
        let values = self.stage.floats(self.size)?;
        q.recycle(self.stage);
        Ok(values)
    }
}

pub struct Buffer {
    owner: Rc<Device>,
    block: Rc<Block>,
    size: usize,
    recycle: bool,
}

impl Buffer {
    /// Where kernels find it: the low and the high word, if they can.
    pub(super) fn address(&self) -> Option<[u32; 2]> {
        self.block.address()
    }
    pub(super) fn size(&self) -> usize {
        self.size
    }
    pub(super) fn belongs(&self, device: &Rc<Device>) -> bool {
        Rc::ptr_eq(&self.owner, device)
    }
    pub(super) fn owner_read(&self) -> io::Result<Vec<f32>> {
        self.owner.read(self)
    }
    pub(super) fn owner_write(&self, bytes: &[u8]) -> io::Result<()> {
        self.owner.write(self, 0, &mut &bytes[..], bytes.len())
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.owner.invalidate_caches(self.block.buffer);
        let mut stats = self.owner.stats.get();
        stats.live_bytes -= self.block.size;
        // Reuse is safe even with earlier commands pending. Only queue operations
        // access these blocks and the next operation starts with a memory barrier.
        if self.recycle && self.block.size <= POOL {
            let mut free = self.owner.free.borrow_mut();
            // Make room for the current prompt shape even after a shorter pass.
            while stats.cached_bytes + self.block.size > POOL {
                stats.cached_bytes -= free.remove(0).size;
            }
            free.push(self.block.clone());
            stats.cached_bytes += self.block.size;
        }
        self.owner.stats.set(stats);
    }
}

impl Device {
    fn from_context(context: Rc<Context>) -> Rc<Self> {
        Rc::new(Self {
            copies: context.beside.map(|lane| RefCell::new(Queue::new(context.clone(), lane))),
            queue: RefCell::new(Queue::new(context.clone(), context.lane)),
            context,
            free: RefCell::default(),
            slabs: RefCell::default(),
            rounded: RefCell::default(),
            half_input: RefCell::default(),
            scratch_w: RefCell::default(),
            stats: Cell::default(),
            part: Cell::new(""),
            timed: Cell::default(),
        })
    }
    pub(super) fn open(ordinal: i32) -> io::Result<Rc<Self>> {
        Ok(Self::from_context(Context::open(ordinal)?))
    }
    pub(super) fn open_group(ordinals: &[i32]) -> io::Result<Vec<Rc<Self>>> {
        Ok(Context::open_group(ordinals)?.into_iter().map(Self::from_context).collect())
    }
    /// True when `self` and `other` share a `VK_KHR_device_group` logical device with direct peer copy.
    pub(super) fn same_group(&self, other: &Self) -> bool {
        self.context.same_group(&other.context)
    }
    /// Copies `src` into `dst` across devices: uses direct `VK_KHR_device_group` peer copy when
    /// both buffers belong to the same device group, falling back to host staging otherwise.
    pub(super) fn copy_between(&self, dst: &Buffer, src: &Buffer) -> io::Result<()> {
        if dst.size != src.size {
            return Err(io::Error::other("copy between buffers of different sizes"));
        }
        if self.same_group(&dst.owner) && self.same_group(&src.owner) {
            if !std::ptr::eq(&*src.owner, self) {
                src.owner.sync()?;
            }
            dst.owner.invalidate_caches(dst.block.buffer);
            let stamp = self.stamp();
            {
                let mut q = self.queue.borrow_mut();
                let batch = q.record()?;
                batch.copy_peer(stamp, &dst.block, &src.block, src.size, dst.owner.context.device_mask)?;
            }
            if !std::ptr::eq(&*dst.owner, self) {
                self.sync()?;
            }
            return Ok(());
        }
        // Fallback when devices are not in the same Vulkan device group.
        let values = src.owner_read()?;
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        dst.owner_write(&bytes)
    }

    /// Whether lanes of a subgroup of 32 can exchange values.
    pub(super) fn shuffles(&self) -> bool {
        self.context.shuffle
    }
    pub(super) fn dot4(&self) -> bool {
        self.context.dot4
    }

    pub(super) fn coop(&self) -> bool {
        self.context.coop
    }

    fn recycle_block(&self, blk: Rc<Block>) {
        if blk.size <= POOL {
            let mut stats = self.stats.get();
            let mut free = self.free.borrow_mut();
            while stats.cached_bytes + blk.size > POOL {
                stats.cached_bytes -= free.remove(0).size;
            }
            stats.cached_bytes += blk.size;
            free.push(blk);
            self.stats.set(stats);
        }
    }

    fn invalidate_caches(&self, handle: Handle) {
        let old_round = {
            let mut r = self.rounded.borrow_mut();
            if r.as_ref().is_some_and(|(h, _, _, _)| *h == handle) { r.take() } else { None }
        };
        if let Some((_, _, blk, _)) = old_round {
            self.recycle_block(blk);
        }
        let old_half = {
            let mut h = self.half_input.borrow_mut();
            if h.as_ref().is_some_and(|(buf, ..)| *buf == handle) { h.take() } else { None }
        };
        if let Some((_, _, _, blk, _)) = old_half {
            self.recycle_block(blk);
        }
    }

    /// Quantizes `x` (`n` f32s, multiple of 32) into `Q8_1` blocks (9 words per 32 floats),
    /// reusing the last result if `x` has not changed.
    pub(super) fn round(self: &Rc<Self>, x: &Buffer) -> io::Result<Buffer> {
        let blocks = x.size / 4 / 32;
        let bytes = blocks * 9 * 4;
        if let Some((h, sz, blk, out_sz)) = self.rounded.borrow().as_ref()
            && *h == x.block.buffer
            && *sz == x.size
        {
            let mut stats = self.stats.get();
            stats.live_bytes += blk.size;
            self.stats.set(stats);
            return Ok(Buffer { owner: self.clone(), block: blk.clone(), size: *out_sz, recycle: false });
        }
        let mut out = self.allocate(bytes, true)?;
        out.recycle = false;
        let mut params = [0u32; PARAMS];
        params[1] = (blocks * 32) as u32;
        self.run_plan(Plan { kernel: Kernel::Round, buffers: [&out, x, x, x], groups: blocks as u32, params })?;
        let old = self.rounded.borrow_mut().replace((x.block.buffer, x.size, out.block.clone(), out.size));
        if let Some((_, _, blk, _)) = old {
            self.recycle_block(blk);
        }
        Ok(out)
    }

    /// Rows of floats as half floats in panels. The last ones are used again if `x` has not changed.
    fn half_rows(self: &Rc<Self>, x: &Buffer, cols: u32, batch: u32) -> io::Result<Buffer> {
        if let Some((h, sz, c, blk, out_sz)) = self.half_input.borrow().as_ref()
            && *h == x.block.buffer
            && *sz == x.size
            && *c == cols
        {
            let mut stats = self.stats.get();
            stats.live_bytes += blk.size;
            self.stats.set(stats);
            return Ok(Buffer { owner: self.clone(), block: blk.clone(), size: *out_sz, recycle: false });
        }
        let mut out = self.allocate(shader::panel_words(batch, cols) as usize * 4, true)?;
        out.recycle = false;
        self.run_plan(shader::input_panels_plan([&out, x], None, [cols, batch]))?;
        let old = self.half_input.borrow_mut().replace((x.block.buffer, x.size, cols, out.block.clone(), out.size));
        if let Some((_, _, _, blk, _)) = old {
            self.recycle_block(blk);
        }
        Ok(out)
    }

    /// Memory for the panels of a matrix. It stays for the next one, so that every size does not need its own. None if there is
    /// too little: those of the scores of a large vocabulary take more than a pass finds beside the experts.
    fn scratch_w(self: &Rc<Self>, bytes: usize) -> io::Result<Option<Buffer>> {
        let mut slot = self.scratch_w.borrow_mut();
        if !slot.as_ref().is_some_and(|b| b.size >= bytes) {
            if bytes > SLAB && (self.available_bytes()? as usize) < bytes.saturating_add(4 * HEADROOM) {
                return Ok(None);
            }
            *slot = None;
            let mut b = match self.allocate(bytes, true) {
                Err(e) if e.kind() == io::ErrorKind::OutOfMemory => return Ok(None),
                b => b?,
            };
            b.recycle = false;
            *slot = Some(b.block.clone());
        }
        let block = slot.as_ref().ok_or_else(|| io::Error::other("no scratch"))?.clone();
        let mut stats = self.stats.get();
        stats.live_bytes += block.size;
        stats.peak_bytes = stats.live_bytes.max(stats.peak_bytes);
        self.stats.set(stats);
        Ok(Some(Buffer { owner: self.clone(), block, size: bytes, recycle: false }))
    }

    fn stamp(&self) -> Option<&'static str> {
        (self.timed.get() && self.context.timestamp_bits != 0).then(|| self.part.get())
    }

    pub(super) fn results(&self) -> Vec<Spent> {
        self.context.results.take()
    }

    pub(super) fn stats(&self) -> Stats {
        self.stats.get()
    }

    pub(super) fn sync(&self) -> io::Result<()> {
        if let Some(q) = &self.copies {
            q.borrow_mut().sync()?;
        }
        self.queue.borrow_mut().sync()
    }

    /// Hands over what is recorded, so that it runs while the host is at other work.
    pub(super) fn flush(&self) -> io::Result<()> {
        self.queue.borrow_mut().submit()
    }

    /// The peak starts anew from the bytes in use.
    pub(super) fn watch(&self) -> usize {
        let mut stats = self.stats.get();
        stats.peak_bytes = stats.live_bytes;
        self.stats.set(stats);
        stats.live_bytes
    }

    pub(super) fn allocate(self: &Rc<Self>, size: usize, recycle: bool) -> io::Result<Buffer> {
        let limit = self.context.limits.storage_range as usize & !255;
        if size == 0 || size > limit {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("Vulkan buffer size {size} exceeds supported range 1..={limit}")));
        }
        // Small retained vectors (including the rolling rotary cache) turn
        // over on decode. Return their allocations to the pool on last use.
        let recycle = recycle || size <= 4096;
        let capacity = size.next_multiple_of(if recycle { 256 } else { 4 });
        let mut stats = self.stats.get();
        let mut free = self.free.borrow_mut();
        // Large blocks may be a little larger than needed. Otherwise every length of a prompt would leave its own behind.
        let most = if capacity >= 1 << 20 { capacity + capacity / 4 } else { capacity };
        let known = free.iter().enumerate().filter(|(_, b)| (capacity..=most).contains(&b.size));
        let block = if let Some((i, _)) = known.rev().min_by_key(|(_, b)| b.size) {
            stats.reuses += 1;
            let b = free.remove(i);
            stats.cached_bytes -= b.size;
            b
        } else {
            drop(free);
            self.stats.set(stats);
            let b = self.fresh(capacity, recycle)?;
            stats = self.stats.get();
            stats.allocations += 1;
            b
        };
        stats.live_bytes += block.size;
        stats.peak_bytes = stats.live_bytes.max(stats.peak_bytes);
        self.stats.set(stats);
        Ok(Buffer { owner: self.clone(), block, size, recycle })
    }

    /// A block that no list has: in a slab if it is only for a `pass`.
    fn fresh(&self, capacity: usize, pass: bool) -> io::Result<Rc<Block>> {
        let within = || if pass { Block::within(&self.context, &self.slabs.borrow(), capacity) } else { Ok(None) };
        if let Some(b) = within()? {
            return Ok(b);
        }
        let large = capacity >= LARGE;
        let room = || Ok::<_, io::Error>((self.available_bytes()? as usize).saturating_sub(HEADROOM));
        let mut left = if pass { room()? } else { 0 };
        // What passes keep has room for twice as much, or nothing else has any: other blocks give way to this one.
        if pass && large && (self.spare() >= 2 * capacity || left < capacity) {
            self.release()?;
            if let Some(b) = within()? {
                return Ok(b);
            }
            left = room()?;
        }
        if pass && left >= capacity {
            let size = left.min(if large { SLAB } else { SMALL_SLAB }).max(capacity).next_multiple_of(256);
            if self.slab(size, large)? && let Some(b) = within()? {
                return Ok(b);
            }
        }
        match Block::new(&self.context, capacity, Place::Device) {
            Err(e) if e.kind() == io::ErrorKind::OutOfMemory => {
                self.release()?;
                self.slabs.borrow_mut().retain(|s| !s.parts.borrow().idle());
                Block::new(&self.context, capacity, Place::Device)
            }
            other => other,
        }
    }
    /// Makes a slab. Whether the device has the memory, and buffers can share it.
    fn slab(&self, size: usize, large: bool) -> io::Result<bool> {
        let (_, req) = Block::bare(&self.context, LARGE, Place::Device)?;
        if !Block::shares(&req, LARGE) {
            return Ok(false);
        }
        let Ok(memory) = Memory::new(&self.context, size as u64, req.types, Place::Device) else { return Ok(false) };
        self.slabs.borrow_mut().push(Rc::new(Slab { memory: Rc::new(memory), large, parts: RefCell::new(Arena::new(0, size as u64)) }));
        Ok(true)
    }
    /// Puts the large buffers of a pass that needs `size` bytes into one slab if there is room, as each gap between several is
    /// too small for the largest buffers.
    pub(super) fn reserve(&self, size: usize) -> io::Result<()> {
        let size = size.next_multiple_of(256);
        if self.slabs.borrow().iter().any(|s| s.large && s.parts.borrow().size() >= size as u64) {
            return Ok(());
        }
        self.release()?;
        self.slabs.borrow_mut().retain(|s| !s.large || !s.parts.borrow().idle());
        if self.available_bytes()? as usize >= size.saturating_add(HEADROOM) {
            self.slab(size, true)?;
        }
        Ok(())
    }
    /// Drops all blocks that wait for reuse. Batches on their way hold some of them until they end.
    fn release(&self) -> io::Result<()> {
        self.queue.borrow_mut().sync()?;
        self.free.borrow_mut().clear();
        let mut stats = self.stats.get();
        stats.cached_bytes = 0;
        self.stats.set(stats);
        Ok(())
    }
    /// Bytes that passes keep and do not use.
    pub(super) fn spare(&self) -> usize {
        self.stats.get().cached_bytes + self.slabs.borrow().iter().map(|s| s.parts.borrow().left() as usize).sum::<usize>()
    }

    pub(super) fn upload(self: &Rc<Self>, input: &mut impl Read, size: usize, recycle: bool) -> io::Result<Buffer> {
        let b = self.allocate(size, recycle)?;
        self.write(&b, 0, input, size)?;
        Ok(b)
    }

    /// Replaces bytes of a buffer, after all work that is queued so far.
    pub(super) fn write(&self, b: &Buffer, at: usize, input: &mut impl Read, size: usize) -> io::Result<()> {
        if at > b.size || size > b.size - at {
            return Err(io::Error::other("write outside of its buffer"));
        }
        self.invalidate_caches(b.block.buffer);
        // Large weights stream through small staging allocations. Do not hold
        // a queue borrow while an application-supplied reader is executing.
        for offset in (0..size).step_by(UPLOAD_CHUNK) {
            let len = (size - offset).min(UPLOAD_CHUNK);
            let mut stage = self.queue.borrow_mut().stage(len, Place::Upload)?;
            stage.fill(input, len)?;
            let mut q = self.queue.borrow_mut();
            let batch = q.record()?;
            batch.copy(self.stamp(), &b.block, at + offset, &stage.0, 0, len.next_multiple_of(4))?;
            batch.bytes += stage.0.size;
            batch.staging.push(stage);
        }
        let mut stats = self.stats.get();
        stats.uploaded += size as u64;
        self.stats.set(stats);
        Ok(())
    }

    pub(super) fn copy(&self, dst: &Buffer, offset: usize, src: &Buffer) -> io::Result<()> {
        self.copy_part(dst, offset, src, 0, src.size)
    }
    /// The two regions must not overlap.
    pub(super) fn copy_part(&self, dst: &Buffer, to: usize, src: &Buffer, from: usize, size: usize) -> io::Result<()> {
        if to > dst.size || size > dst.size - to || from > src.size || size > src.size - from {
            return Err(io::Error::other("copy outside of its buffers"));
        }
        self.invalidate_caches(dst.block.buffer);
        self.queue.borrow_mut().record()?.copy(self.stamp(), &dst.block, to, &src.block, from, size)
    }

    /// Runs what `work` records without barriers in between.
    ///
    /// The caller makes sure that none of it reads or writes what another part of it writes, also within one buffer.
    pub(super) fn together<T>(&self, work: impl FnOnce() -> io::Result<T>) -> io::Result<T> {
        let set = |on| {
            let mut q = self.queue.borrow_mut();
            q.together = on;
            if let Some(b) = &mut q.current {
                b.close();
                b.together = on;
            }
        };
        set(true);
        let out = work();
        set(false);
        out
    }

    /// Replaces parts of a buffer, which do not overlap.
    pub(super) fn write_parts(&self, b: &Buffer, parts: &[(usize, &[u8])]) -> io::Result<()> {
        self.write_on(&self.queue, b, parts)
    }
    fn write_on(&self, queue: &RefCell<Queue>, b: &Buffer, parts: &[(usize, &[u8])]) -> io::Result<()> {
        let stamp = if std::ptr::eq(queue, &self.queue) { self.stamp() } else { None };
        if parts.iter().any(|(at, x)| *at > b.size || x.len() > b.size - at || !at.is_multiple_of(4)) {
            return Err(io::Error::other("write outside of its buffer"));
        }
        self.invalidate_caches(b.block.buffer);
        const PIECE: usize = 512 << 10;
        let mut pieces = parts.iter().flat_map(|(at, x)| {
            x.chunks(PIECE).enumerate().map(move |(i, x)| (at + i * PIECE, x))
        }).peekable();
        while pieces.peek().is_some() {
            let mut stage = queue.borrow_mut().stage(UPLOAD_CHUNK, Place::Upload)?;
            let (mut some, mut used) = (vec![], 0);
            while let Some((at, x)) = pieces.next_if(|p| used + p.1.len().next_multiple_of(4) <= UPLOAD_CHUNK) {
                some.push((at, used, x));
                used += x.len().next_multiple_of(4);
            }
            stage.fill_parts(&some.iter().map(|p| p.2).collect::<Vec<_>>())?;
            let mut q = queue.borrow_mut();
            let batch = q.record()?;
            for (at, from, x) in &some {
                batch.copy(stamp, &b.block, *at, &stage.0, *from, x.len().next_multiple_of(4))?;
            }
            batch.bytes += stage.0.size;
            batch.staging.push(stage);
            if q.lane.copies {
                q.submit()?;
            }
        }
        let mut stats = self.stats.get();
        stats.uploaded += parts.iter().map(|p| p.1.len() as u64).sum::<u64>();
        self.stats.set(stats);
        Ok(())
    }

    /// Memory that no kernel on its way uses, so that `write_beside` can fill it at once.
    pub(super) fn allocate_unused(self: &Rc<Self>, size: usize) -> io::Result<Buffer> {
        let capacity = size.next_multiple_of(256);
        if self.copies.is_some() {
            let mut queue = self.queue.borrow_mut();
            let mut free = self.free.borrow_mut();
            for i in 0..free.len() {
                if (capacity..=capacity + capacity / 4).contains(&free[i].size) && queue.over(free[i].used.get())? {
                    let block = free.remove(i);
                    let mut stats = self.stats.get();
                    stats.reuses += 1;
                    stats.cached_bytes -= block.size;
                    stats.live_bytes += block.size;
                    stats.peak_bytes = stats.live_bytes.max(stats.peak_bytes);
                    self.stats.set(stats);
                    return Ok(Buffer { owner: self.clone(), block, size, recycle: true });
                }
            }
            drop((queue, free));
            // No part of a slab is in use by a kernel, as batches hold the blocks that they need.
            let made = match Block::within(&self.context, &self.slabs.borrow(), capacity)? {
                None if self.available_bytes()? as usize >= capacity + HEADROOM => Block::new(&self.context, capacity, Place::Device).ok(),
                made => made,
            };
            if let Some(block) = made {
                let mut stats = self.stats.get();
                stats.allocations += 1;
                stats.live_bytes += block.size;
                stats.peak_bytes = stats.live_bytes.max(stats.peak_bytes);
                self.stats.set(stats);
                return Ok(Buffer { owner: self.clone(), block, size, recycle: true });
            }
        }
        self.allocate(size, true)
    }

    /// Like `write_parts`, but beside the kernels if none that is on its way uses the buffer. Later ones wait for it.
    pub(super) fn write_beside(&self, b: &Buffer, parts: &[(usize, &[u8])]) -> io::Result<()> {
        let Some(copies) = &self.copies else { return self.write_parts(b, parts) };
        if !self.queue.borrow_mut().over(b.block.used.get())? {
            return self.write_parts(b, parts);
        }
        // What is recorded so far does not have to wait.
        self.flush()?;
        self.write_on(copies, b, parts)?;
        let mut q = copies.borrow_mut();
        let signal = self.queue.borrow_mut().signals.pop().map_or_else(|| Signal::new(&self.context), Ok)?;
        // The signal also covers the batches before this one.
        q.record()?.signal = Some(signal.semaphore);
        q.submit()?;
        self.queue.borrow_mut().awaited.push(signal);
        Ok(())
    }

    /// Sends these buffers to the host, one after the other, while the GPU goes on with other work.
    pub(super) fn read_later(self: &Rc<Self>, parts: &[&Buffer]) -> io::Result<Arriving> {
        let size = parts.iter().map(|b| b.size).sum::<usize>();
        let mut q = self.queue.borrow_mut();
        let stage = q.stage(size, Place::Readback)?;
        let mut at = 0;
        for b in parts {
            q.record()?.copy(self.stamp(), &stage.0, at, &b.block, 0, b.size)?;
            at += b.size;
        }
        q.record()?.barrier(true);
        q.submit()?;
        let mut stats = self.stats.get();
        stats.downloaded += size as u64;
        self.stats.set(stats);
        Ok(Arriving { device: self.clone(), stage, size, serial: q.submitted })
    }

    pub(super) fn read(&self, b: &Buffer) -> io::Result<Vec<f32>> {
        self.read_part(b, 0, b.size)
    }
    pub(super) fn read_part(&self, b: &Buffer, from: usize, size: usize) -> io::Result<Vec<f32>> {
        if from > b.size || size > b.size - from {
            return Err(io::Error::other("read outside of its buffer"));
        }
        if size == 0 {
            return Ok(vec![]);
        }
        let mut q = self.queue.borrow_mut();
        let mut stage = q.stage(size, Place::Readback)?;
        let batch = q.record()?;
        batch.copy(self.stamp(), &stage.0, 0, &b.block, from, size)?;
        batch.barrier(true);
        q.sync()?;
        let values = stage.floats(size)?;
        q.recycle(stage);
        let mut stats = self.stats.get();
        stats.downloaded += size as u64;
        self.stats.set(stats);
        Ok(values)
    }

    pub(super) fn dispatch(self: &Rc<Self>, dispatch: Dispatch<'_>) -> io::Result<()> {
        self.run(Plan::new(dispatch)?)
    }

    pub(super) fn run(self: &Rc<Self>, plan: Plan<'_>) -> io::Result<()> {
        if plan.buffers.iter().any(|b| !b.belongs(self)) {
            return Err(io::Error::other("foreign Vulkan buffer"));
        }
        if self.dot4()
            && let Kernel::BlockProduct { kind, tokens: 3 | 4, epilogue } = plan.kernel
            && shader::rounds(kind, plan.params[1])
        {
            let q8 = self.round(plan.buffers[2])?;
            // 4 warps (128 lanes) per workgroup, 2 rows per warp (8 rows per workgroup) for max SM occupancy.
            let rows_per_warp = 2;
            let dot_plan = Plan {
                kernel: Kernel::DotProduct { kind, rows_per_group: rows_per_warp, epilogue },
                buffers: [plan.buffers[0], plan.buffers[1], &q8, &q8],
                groups: plan.params[2].div_ceil(4 * rows_per_warp),
                params: plan.params,
            };
            return self.run_plan(dot_plan);
        }
        if let Some((kind, epilogue)) = plan.kernel.product()
            && let [_, cols, rows, base, batch, ..] = plan.params
            && self.coop()
            && batch >= shader::PANELS_FROM
            // Matrices of floats keep all of their precision.
            && kind != 0
            && cols.is_multiple_of(HIGH)
            && cols as usize * (rows as usize).next_multiple_of(HIGH as usize) * 2 <= self.context.limits.storage_range as usize & !255
        {
            // Without memory for its panels a matrix is read as it is.
            let Some(w) = self.scratch_w(shader::panel_words(rows, cols) as usize * 4)? else { return self.run_plan(plan) };
            let x = self.half_rows(plan.buffers[2], cols, batch)?;
            self.run_plan(shader::weight_panels_plan(kind, [&w, plan.buffers[1]], [cols, rows], base, 0))?;
            let at = shader::PanelPlaces { arg: plan.params[5], ..Default::default() };
            return self.run_plan(shader::panel_plan(shader::To::Rows(epilogue), [plan.buffers[0], &w, &x, &x], [cols, rows, batch], at));
        }
        self.run_plan(plan)
    }

    fn run_plan(self: &Rc<Self>, plan: Plan<'_>) -> io::Result<()> {
        self.run_reaching(plan, None)
    }

    /// Whether kernels can read buffers by address.
    pub(super) fn far(&self) -> bool {
        !self.context.address_of.is_null()
    }
    pub(super) fn reach<'b>(self: &Rc<Self>, buffers: impl Iterator<Item = &'b Buffer>) -> io::Result<Reach> {
        let blocks = buffers.map(|b| b.belongs(self).then(|| b.block.clone())).collect::<Option<_>>();
        blocks.map(Reach).ok_or_else(|| io::Error::other("foreign Vulkan buffer"))
    }
    /// A kernel that also reads what `reach` has, by address.
    pub(super) fn run_reaching(self: &Rc<Self>, plan: Plan<'_>, reach: Option<&Reach>) -> io::Result<()> {
        if plan.buffers.iter().any(|b| !b.belongs(self)) {
            return Err(io::Error::other("foreign Vulkan buffer"));
        }
        self.invalidate_caches(plan.buffers[0].block.buffer);
        let stamp = self.stamp();
        let timing = if self.timed.get() && stamp.is_none() {
            self.sync()?;
            Some((plan.kernel.name(), std::time::Instant::now()))
        } else { None };
        let launches = plan.groups.div_ceil(MAX_GROUPS);
        self.queue.borrow_mut().record()?.dispatch(plan, reach, stamp)?;
        let mut stats = self.stats.get();
        if let Some((name, start)) = timing {
            self.sync()?;
            Spent {
                name, part: self.part.get(), kind: Work::Kernel, count: 1, bytes: 0,
                seconds: start.elapsed().as_secs_f64(),
            }.record(&mut self.context.results.borrow_mut());
        }
        stats.launches += u64::from(launches);
        self.stats.set(stats);
        Ok(())
    }
}

impl Device {
    pub(super) fn limit(&self, bytes: u64) {
        self.context.most.set(Some(bytes));
    }
    /// All that this program may use.
    pub(super) fn total_bytes(&self) -> io::Result<u64> {
        Ok(self.heap_bytes()?.min(self.context.most.get().unwrap_or(u64::MAX)))
    }
    /// Largest device-local heap.
    fn heap_bytes(&self) -> io::Result<u64> {
        let memory = &self.context.memory;
        memory.heaps[..memory.heap_count as usize].iter().filter(|h| h.flags & 1 != 0)
            .map(|h| h.size).max().ok_or_else(|| io::Error::other("no Vulkan device-local heap"))
    }

    /// Current driver budget, falling back to local accounting on older devices.
    pub(super) fn available_bytes(&self) -> io::Result<u64> {
        let c = &self.context;
        let total = self.heap_bytes()?;
        let local = total.min(c.most.get().unwrap_or(u64::MAX)).saturating_sub(c.local_bytes.get());
        if !c.budget_device.is_null() {
            let mut budget = Budget::new();
            let mut info = MemoryInfo { next: std::ptr::from_mut(&mut budget).cast(), ..MemoryInfo::new() };
            // SAFETY: the instance retains this 1.1 physical device advertising
            // EXT_memory_budget. Both output structures live through the call.
            unsafe { vkGetPhysicalDeviceMemoryProperties2(c.budget_device, &mut info) };
            if let Some(i) = c.memory.heaps[..c.memory.heap_count as usize].iter()
                .position(|h| h.flags & 1 != 0 && h.size == total)
            {
                let free = local.min(budget.budget[i].saturating_sub(budget.usage[i]));
                return Ok(free.min(c.resident(budget.budget[i])));
            }
        }
        Ok(local)
    }

    pub(super) fn trim(&self) -> io::Result<u64> {
        self.sync()?;
        self.rounded.borrow_mut().take();
        self.half_input.borrow_mut().take();
        self.scratch_w.borrow_mut().take();
        self.free.borrow_mut().clear();
        self.slabs.borrow_mut().retain(|s| !s.parts.borrow().idle());
        let mut stats = self.stats();
        stats.cached_bytes = 0;
        self.stats.set(stats);
        let mut queue = self.queue.borrow_mut();
        queue.staging.clear();
        queue.idle.clear();
        self.available_bytes()
    }
}

impl super::Engine {
    /// Physical device selected by its Vulkan enumeration index.
    pub fn device_name(&self) -> &str {
        &self.0.context.name
    }

    /// The largest individual storage buffer, including padding.
    pub fn max_buffer_bytes(&self) -> usize {
        self.0.context.limits.storage_range as usize & !255
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::vulkan::{Engine, spirv::LANES};

    #[test]
    fn rejects_negative_ordinals_without_a_driver() {
        assert!(Engine::new(-1).is_err());
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn queues_batches_until_readback_and_reuses_pipelines() {
        let engine = Engine::new(0).unwrap();
        assert!(!engine.device_name().is_empty());
        let initial = engine.available_bytes().unwrap();
        assert!(engine.0.allocate(engine.max_buffer_bytes() + 1, true).is_err());
        let x = engine.upload(&[1.; 37]).unwrap();
        let mut y = x.clone();
        let timestamps = engine.0.context.timestamp_bits != 0;
        engine.0.timed.set(timestamps);
        let operations = 3 * BATCH + 9;
        for _ in 0..operations {
            y = engine.add(&x, &y).unwrap();
        }
        let device = &engine.0;
        assert_eq!(device.queue.borrow().waits, 0);
        assert_eq!(device.context.pipelines.borrow().len(), 1);
        assert_eq!(engine.stats().allocations, 3);
        assert_eq!(engine.stats().launches, u64::from(operations));
        assert_eq!(engine.download(&y).unwrap(), [1. + operations as f32; 37]);
        assert_eq!(device.queue.borrow().waits, 1);
        engine.synchronize().unwrap();
        assert_eq!(device.queue.borrow().waits, 1);
        if timestamps {
            let spent = engine.0.results();
            assert_eq!(spent.len(), 2);
            assert!(spent.iter().any(|s| s.name == "Add" && s.count == u64::from(operations) && s.seconds.is_finite()));
            assert!(spent.iter().any(|s| s.name == "Copy" && s.bytes == 37 * 4));
        }
        drop((x, y));
        assert_eq!(engine.stats().live_bytes, 0);
        assert!(engine.stats().cached_bytes > 0);
        let after = engine.trim().unwrap();
        // Another process may have changed the driver budget during this test.
        if device.context.budget_device.is_null() {
            assert_eq!(after, initial);
        }
        assert!(after <= engine.total_bytes().unwrap());
        assert_eq!(engine.stats().cached_bytes, 0);
        assert_eq!(device.context.allocations.get(), 0);
        assert_eq!(device.context.pipelines.borrow().len(), 1);
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn split_grid_keeps_the_tail_and_streams_large_weights() {
        let engine = Engine::new(0).unwrap();
        let count = (MAX_GROUPS * LANES + 17) as usize;
        let values: Vec<_> = (0..count).map(|i| (i % 1009) as f32).collect();
        let x = engine.upload(&values).unwrap();
        {
            let q = engine.0.queue.borrow();
            let batch = q.current.as_ref().unwrap();
            assert_eq!(batch.staging.len(), (count * 4).div_ceil(UPLOAD_CHUNK));
            assert!(batch.staging.iter().all(|s| s.0.size <= UPLOAD_CHUNK));
        }
        let sum = engine.add(&x, &x).unwrap();
        assert_eq!(engine.stats().launches, 2);
        assert_eq!(engine.stats().uploaded, 4 * count as u64);
        assert_eq!(engine.0.queue.borrow().waits, 0);
        let got = engine.download(&sum).unwrap();
        assert_eq!(got.len(), count);
        assert!(got.iter().zip(values).all(|(&a, b)| a == b + b));
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn interrupted_upload_does_not_expose_partial_data() {
        let engine = Engine::new(0).unwrap();
        let mut short = io::repeat(0xff).take(UPLOAD_CHUNK as u64 + 1);
        assert!(engine.0.upload(&mut short, UPLOAD_CHUNK + 4, false).is_err());
        assert_eq!(engine.stats().live_bytes, 0);
        let v = engine.upload(&[1., -2., 4.]).unwrap();
        assert_eq!(engine.download(&v).unwrap(), [1., -2., 4.]);
        drop(v);
        engine.trim().unwrap();
        assert_eq!(engine.0.context.allocations.get(), 0);
    }
}
