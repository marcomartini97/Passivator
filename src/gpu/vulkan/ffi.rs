//! Vulkan compute ABI with Vulkan 1.1 memory queries. Only the driver module calls these functions.
use std::ffi::{c_char, c_void};

#[cfg(not(all(target_pointer_width = "64", target_endian = "little")))]
compile_error!("the Vulkan driver bindings require a little-endian 64-bit target");

pub(super) type Handle = *mut c_void;
type Ptr = *const c_void;

macro_rules! layout {
    ($name:ident { $($field:ident: $ty:ty),* $(,)? }) => {
        #[repr(C)]
        #[derive(Default, Clone, Copy)]
        pub(super) struct $name { $(pub(super) $field: $ty),* }
    };
}

// The Vulkan structure type is part of the ABI. Set it in the constructor so a
// caller cannot miss it when all remaining fields have their default values.
macro_rules! info {
    ($tag:literal, $name:ident { $($field:ident: $ty:ty),* $(,)? }) => {
        layout!($name { tag: u32, next: Ptr, $($field: $ty),* });
        impl $name {
            pub(super) fn new() -> Self {
                Self { tag: $tag, ..Self::default() }
            }
        }
    };
}

info!(0, Application { name: Ptr, version: u32, engine: Ptr, engine_version: u32, api: u32 });
layout!(Extension { name: [[u8; 32]; 8], version: u32 });
info!(1000059000, Features2 { a: [u32; 32], b: [u32; 23] });
info!(1000082000, Float16Int8Features { float16: u32, int8: u32 });
info!(1000083000, Storage16Features { storage: u32, uniform: u32, push: u32, io: u32 });
info!(1000211000, MemoryModelFeatures { model: u32, device_scope: u32, chains: u32 });
info!(1000225000, SubgroupSizeProps { min: u32, max: u32, max_subgroups: u32, stages: u32 });
info!(1000225001, RequiredSubgroupSize { size: u32 });
info!(1000225002, SubgroupSizeFeatures { control: u32, full_subgroups: u32 });
info!(1000257000, AddressFeatures { address: u32, replay: u32, devices: u32 });
info!(1000060000, AllocationFlags { flags: u32, devices: u32 });
info!(1000060003, DeviceGroupBeginInfo { device_mask: u32 });
info!(1000070000, PhysicalDeviceGroupProperties { count: u32, devices: [Handle; 32], subset: u32 });
info!(1000070001, DeviceGroupDeviceCreateInfo { count: u32, devices: *const Handle });
const _: () = {
    assert!(std::mem::offset_of!(PhysicalDeviceGroupProperties, devices) == 24);
    assert!(size_of::<PhysicalDeviceGroupProperties>() == 288);
    assert!(size_of::<DeviceGroupDeviceCreateInfo>() == 32);
    assert!(size_of::<DeviceGroupBeginInfo>() == 24);
};
info!(1000244001, AddressInfo { buffer: Handle });
info!(1000280000, DotProductFeatures { enabled: u32 });
info!(1000506000, CoopMatrixFeatures { coop: u32, robust: u32 });
info!(1000506001, CoopMatrixProps {
    m: u32, n: u32, k: u32, a_type: u32, b_type: u32, c_type: u32, result_type: u32, saturating: u32, scope: u32,
});
info!(1000059001, Properties2 { properties: Properties });
info!(1000071004, Identity { device: [u8; 16], driver: [u8; 16], luid: [u32; 2], nodes: u32, valid: u32 });
info!(1000094000, Subgroup { size: u32, stages: u32, operations: u32, quad: u32 });
info!(1000059006, MemoryInfo { memory: MemoryProperties });
info!(1000237000, Budget { budget: [u64; 16], usage: [u64; 16] });
info!(1, InstanceInfo {
    flags: u32, application: Ptr, layer_count: u32, layers: Ptr, extension_count: u32, extensions: Ptr,
});
// VkPhysicalDeviceProperties and VkPhysicalDeviceLimits. Group unused limits
// of the same ABI width, retaining the natural alignment of VkDeviceSize.
layout!(Limits {
    image_and_buffer: [u32; 7], storage_range: u32, push_bytes: u32, allocations: u32, samplers: u32,
    granularity: u64, sparse_bytes: u64, descriptors: [u32; 16], graphics_and_shared: [u32; 23],
    groups: [u32; 3], local: [u32; 4], viewport: [u32; 13], alignment: [u64; 4],
    offsets_and_samples: [u32; 21], timing_and_raster: [u32; 14], copy_and_atom: [u64; 3],
});
layout!(Properties {
    version_and_id: [u32; 5], name: [[u8; 32]; 8], cache_uuid: [u8; 16], limits: Limits, sparse: [u32; 5],
});
const _: () = {
    assert!(std::mem::offset_of!(Properties, limits) == 296);
    assert!(std::mem::offset_of!(Limits, groups) == 220);
    assert!(size_of::<Properties>() == 824);
};
layout!(QueueFamily { flags: u32, count: u32, timestamp_bits: u32, granularity: [u32; 3] });
info!(2, QueueInfo { flags: u32, family: u32, count: u32, priorities: *const f32 });
info!(3, DeviceInfo {
    flags: u32, count: u32, queues: *const QueueInfo, layer_count: u32, layers: Ptr,
    extension_count: u32, extensions: Ptr, features: Ptr,
});
info!(4, Submit {
    wait_count: u32, waits: Ptr, wait_stages: Ptr, count: u32, commands: *const Handle,
    signal_count: u32, signals: Ptr,
});
layout!(MemoryType { flags: u32, heap: u32 });
layout!(Heap { size: u64, flags: u32 });
layout!(MemoryProperties { type_count: u32, types: [MemoryType; 32], heap_count: u32, heaps: [Heap; 16] });
layout!(Requirements { size: u64, alignment: u64, types: u32 });
info!(5, AllocationInfo { size: u64, index: u32 });
info!(8, FenceInfo { flags: u32 });
info!(9, SemaphoreInfo { flags: u32 });
info!(11, QueryPoolInfo { flags: u32, kind: u32, count: u32, statistics: u32 });
info!(12, BufferInfo { flags: u32, size: u64, usage: u32, sharing: u32, count: u32, families: Ptr });
layout!(CopyRegion { src: u64, dst: u64, size: u64 });
info!(17, PipelineCacheInfo { flags: u32, size: usize, data: Ptr });
info!(16, ShaderInfo { flags: u32, bytes: usize, code: *const u32 });
info!(18, Stage { flags: u32, stage: u32, module: Handle, name: *const c_char, specialization: Ptr });
info!(29, PipelineInfo { flags: u32, stage: Stage, layout: Handle, base: Handle, index: i32 });
layout!(PushRange { stages: u32, offset: u32, size: u32 });
info!(30, PipelineLayoutInfo {
    flags: u32, set_count: u32, sets: *const Handle, range_count: u32, ranges: *const PushRange,
});
layout!(Binding { binding: u32, kind: u32, count: u32, stages: u32, samplers: Ptr });
info!(32, SetLayoutInfo { flags: u32, count: u32, bindings: *const Binding });
layout!(PoolSize { kind: u32, count: u32 });
info!(33, DescriptorPoolInfo { flags: u32, sets: u32, count: u32, sizes: *const PoolSize });
info!(34, SetInfo { pool: Handle, count: u32, layouts: *const Handle });
layout!(Range { buffer: Handle, offset: u64, size: u64 });
info!(35, Write {
    set: Handle, binding: u32, element: u32, count: u32, kind: u32,
    images: Ptr, buffers: *const Range, views: Ptr,
});
info!(39, CommandPoolInfo { flags: u32, family: u32 });
info!(40, CommandInfo { pool: Handle, level: u32, count: u32 });
info!(42, BeginInfo { flags: u32, inheritance: Ptr });
info!(46, Barrier { src: u32, dst: u32 });

#[cfg_attr(windows, link(name = "vulkan-1", kind = "raw-dylib"))]
#[cfg_attr(not(windows), link(name = "vulkan"))]
unsafe extern "system" {
    pub fn vkCreateQueryPool(device: Handle, info: &QueryPoolInfo, allocator: Ptr, pool: &mut Handle) -> i32;
    pub fn vkDestroyQueryPool(device: Handle, pool: Handle, allocator: Ptr);
    pub fn vkCmdResetQueryPool(cmd: Handle, pool: Handle, first: u32, count: u32);
    pub fn vkCmdWriteTimestamp(cmd: Handle, stage: u32, pool: Handle, index: u32);
    pub fn vkGetQueryPoolResults(device: Handle, pool: Handle, first: u32, count: u32, bytes: usize, data: *mut u64, stride: u64, flags: u32) -> i32;
    pub fn vkCreateInstance(info: &InstanceInfo, allocator: Ptr, instance: &mut Handle) -> i32;
    pub fn vkGetInstanceProcAddr(instance: Handle, name: *const c_char) -> Handle;
    pub fn vkEnumeratePhysicalDevices(instance: Handle, count: &mut u32, devices: *mut Handle) -> i32;
    pub fn vkEnumeratePhysicalDeviceGroups(instance: Handle, count: &mut u32, groups: *mut PhysicalDeviceGroupProperties) -> i32;
    pub fn vkGetDeviceGroupPeerMemoryFeatures(device: Handle, heap_index: u32, local_device_index: u32, remote_device_index: u32, features: &mut u32);
    pub fn vkCmdSetDeviceMask(cmd: Handle, device_mask: u32);
    pub fn vkGetPhysicalDeviceFeatures2(physical: Handle, features: *mut Features2);
    pub fn vkGetPhysicalDeviceProperties2(physical: Handle, props: *mut Properties2);
    pub fn vkGetPhysicalDeviceProperties(physical: Handle, props: &mut Properties);
    pub fn vkGetPhysicalDeviceQueueFamilyProperties(physical: Handle, count: &mut u32, props: *mut QueueFamily);
    pub fn vkEnumerateDeviceExtensionProperties(physical: Handle, layer: Ptr, count: *mut u32, list: *mut Extension) -> i32;
    pub fn vkGetPhysicalDeviceMemoryProperties2(physical: Handle, props: *mut MemoryInfo);
    pub fn vkGetPhysicalDeviceMemoryProperties(physical: Handle, props: &mut MemoryProperties);
    pub fn vkCreateDevice(physical: Handle, info: &DeviceInfo, allocator: Ptr, device: &mut Handle) -> i32;
    pub fn vkDestroyDevice(device: Handle, allocator: Ptr);
    pub fn vkGetDeviceQueue(device: Handle, family: u32, index: u32, queue: &mut Handle);
    pub fn vkCreateBuffer(device: Handle, info: &BufferInfo, allocator: Ptr, buffer: &mut Handle) -> i32;
    pub fn vkDestroyBuffer(device: Handle, buffer: Handle, allocator: Ptr);
    pub fn vkGetBufferMemoryRequirements(device: Handle, buffer: Handle, req: &mut Requirements);
    pub fn vkAllocateMemory(device: Handle, info: &AllocationInfo, allocator: Ptr, memory: &mut Handle) -> i32;
    pub fn vkFreeMemory(device: Handle, memory: Handle, allocator: Ptr);
    pub fn vkBindBufferMemory(device: Handle, buffer: Handle, memory: Handle, offset: u64) -> i32;
    pub fn vkMapMemory(device: Handle, memory: Handle, offset: u64, size: u64, flags: u32, data: &mut Handle) -> i32;
    pub fn vkUnmapMemory(device: Handle, memory: Handle);
    pub fn vkCreateShaderModule(device: Handle, info: &ShaderInfo, allocator: Ptr, module: &mut Handle) -> i32;
    pub fn vkDestroyShaderModule(device: Handle, module: Handle, allocator: Ptr);
    pub fn vkCreateDescriptorSetLayout(device: Handle, info: &SetLayoutInfo, allocator: Ptr, layout: &mut Handle) -> i32;
    pub fn vkDestroyDescriptorSetLayout(device: Handle, layout: Handle, allocator: Ptr);
    pub fn vkCreatePipelineLayout(device: Handle, info: &PipelineLayoutInfo, allocator: Ptr, layout: &mut Handle) -> i32;
    pub fn vkDestroyPipelineLayout(device: Handle, layout: Handle, allocator: Ptr);
    pub fn vkCreateComputePipelines(device: Handle, cache: Handle, count: u32, info: &PipelineInfo, allocator: Ptr, pipeline: &mut Handle) -> i32;
    pub fn vkCreatePipelineCache(device: Handle, info: &PipelineCacheInfo, allocator: Ptr, cache: &mut Handle) -> i32;
    pub fn vkDestroyPipelineCache(device: Handle, cache: Handle, allocator: Ptr);
    pub fn vkDestroyPipeline(device: Handle, pipeline: Handle, allocator: Ptr);
    pub fn vkCreateDescriptorPool(device: Handle, info: &DescriptorPoolInfo, allocator: Ptr, pool: &mut Handle) -> i32;
    pub fn vkDestroyDescriptorPool(device: Handle, pool: Handle, allocator: Ptr);
    pub fn vkAllocateDescriptorSets(device: Handle, info: &SetInfo, set: &mut Handle) -> i32;
    pub fn vkUpdateDescriptorSets(device: Handle, count: u32, writes: *const Write, copies: u32, copy: Ptr);
    pub fn vkCreateCommandPool(device: Handle, info: &CommandPoolInfo, allocator: Ptr, pool: &mut Handle) -> i32;
    pub fn vkDestroyCommandPool(device: Handle, pool: Handle, allocator: Ptr);
    pub fn vkResetCommandPool(device: Handle, pool: Handle, flags: u32) -> i32;
    pub fn vkAllocateCommandBuffers(device: Handle, info: &CommandInfo, buffer: &mut Handle) -> i32;
    pub fn vkBeginCommandBuffer(buffer: Handle, info: &BeginInfo) -> i32;
    pub fn vkEndCommandBuffer(buffer: Handle) -> i32;
    pub fn vkCmdPipelineBarrier(buffer: Handle, src: u32, dst: u32, flags: u32, count: u32, barriers: &Barrier,
        buffer_count: u32, buffers: Ptr, image_count: u32, images: Ptr);
    pub fn vkCmdCopyBuffer(cmd: Handle, src: Handle, dst: Handle, count: u32, regions: &CopyRegion);
    pub fn vkCmdBindPipeline(cmd: Handle, bind_point: u32, pipeline: Handle);
    pub fn vkCmdBindDescriptorSets(cmd: Handle, bind_point: u32, layout: Handle, first: u32, count: u32,
        sets: &Handle, offsets: u32, dynamic_offsets: Ptr);
    pub fn vkCmdPushConstants(cmd: Handle, layout: Handle, stages: u32, offset: u32, size: u32, data: Ptr);
    pub fn vkCmdDispatch(cmd: Handle, x: u32, y: u32, z: u32);
    pub fn vkCreateSemaphore(device: Handle, info: &SemaphoreInfo, allocator: Ptr, semaphore: &mut Handle) -> i32;
    pub fn vkDestroySemaphore(device: Handle, semaphore: Handle, allocator: Ptr);
    pub fn vkCreateFence(device: Handle, info: &FenceInfo, allocator: Ptr, fence: &mut Handle) -> i32;
    pub fn vkDestroyFence(device: Handle, fence: Handle, allocator: Ptr);
    pub fn vkResetFences(device: Handle, count: u32, fences: &Handle) -> i32;
    pub fn vkGetFenceStatus(device: Handle, fence: Handle) -> i32;
    pub fn vkQueueSubmit(queue: Handle, count: u32, submits: &Submit, fence: Handle) -> i32;
    pub fn vkQueueWaitIdle(queue: Handle) -> i32;
}
