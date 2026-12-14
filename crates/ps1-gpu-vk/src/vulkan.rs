//! Safe Vulkan 1.1 compute layer for `ps1-gpu-vk`: the only module in this crate
//! containing `unsafe` code.
//!
//! Safety invariants:
//! - Every Vulkan child object (buffers, pipelines, descriptor sets, command pool,
//!   semaphores, fence) is destroyed only after `vkDeviceWaitIdle` or fence wait,
//!   and always before `vkDestroyDevice` and `vkDestroyInstance`.
//! - Host-visible mapped buffers are only accessed through `&[u8]`/`&mut [u8]`
//!   while no GPU command buffer referencing them is in flight.
//! - Compute shaders are embedded SPIR-V binaries validated by `spirv-val` at build time.
#![allow(unsafe_code)]

use std::ffi::{CStr, CString};
#[cfg(unix)]
use std::os::fd::OwnedFd;
use std::slice;

use ash::vk;

/// Physical device category matching Vulkan's `VkPhysicalDeviceType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    /// Dedicated discrete GPU.
    Discrete,
    /// Integrated GPU sharing host memory.
    Integrated,
    /// Virtualized GPU.
    Virtual,
    /// CPU software Vulkan driver (for example, `llvmpipe`).
    Cpu,
    /// Other device type.
    Other,
}

/// Summary of an available Vulkan physical device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    /// Index in Vulkan's enumerated physical device list.
    pub index: usize,
    /// Human-readable device name (`VkPhysicalDeviceProperties::deviceName`).
    pub name: String,
    /// Hardware classification (discrete, integrated, CPU, etc.).
    pub kind: DeviceKind,
    /// Vulkan `VkPhysicalDeviceIDProperties::deviceUUID` (for external-memory matching).
    pub device_uuid: [u8; 16],
    /// Vulkan `VkPhysicalDeviceIDProperties::driverUUID` (for external-memory matching).
    pub driver_uuid: [u8; 16],
}

impl DeviceInfo {
    /// Returns `true` for CPU-emulated Vulkan devices (such as `llvmpipe`).
    #[inline]
    pub const fn is_cpu(&self) -> bool {
        matches!(self.kind, DeviceKind::Cpu)
    }

    /// Priority score for automatic selection (discrete > integrated > virtual > other > CPU).
    #[inline]
    pub const fn auto_priority(&self) -> u8 {
        match self.kind {
            DeviceKind::Discrete => 4,
            DeviceKind::Integrated => 3,
            DeviceKind::Virtual => 2,
            DeviceKind::Other => 1,
            DeviceKind::Cpu => 0,
        }
    }
}

fn load_entry() -> Result<ash::Entry, String> {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let mut candidates: Vec<std::path::PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            #[cfg(target_os = "macos")]
            if let Some(contents) = exe.parent().and_then(std::path::Path::parent) {
                candidates.push(contents.join("Frameworks/libMoltenVK.dylib"));
            }
            #[cfg(target_os = "ios")]
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("Frameworks/MoltenVK.framework/MoltenVK"));
                candidates.push(dir.join("Frameworks/libMoltenVK.dylib"));
            }
        }
        #[cfg(target_os = "macos")]
        candidates.extend(
            [
                "libvulkan.1.dylib",
                "libvulkan.dylib",
                "/opt/homebrew/lib/libvulkan.1.dylib",
                "/opt/homebrew/opt/molten-vk/lib/libMoltenVK.dylib",
                "/usr/local/lib/libvulkan.1.dylib",
                "/usr/local/lib/libMoltenVK.dylib",
            ]
            .map(std::path::PathBuf::from),
        );
        for path in &candidates {
            // SAFETY: loading a platform Vulkan/MoltenVK loader dynamic library.
            if let Ok(entry) = unsafe { ash::Entry::load_from(path) } {
                return Ok(entry);
            }
        }
    }
    // SAFETY: loading the system Vulkan loader library via `ash::Entry::load`.
    unsafe { ash::Entry::load() }.map_err(|e| format!("failed to load Vulkan loader: {e}"))
}

fn create_instance(entry: &ash::Entry) -> Result<ash::Instance, String> {
    let app_name = CString::new("ps1emu").expect("static cstr");
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .engine_name(&app_name)
        .api_version(vk::API_VERSION_1_1);

    #[allow(unused_mut)]
    let mut exts: Vec<*const std::ffi::c_char> = Vec::new();
    #[allow(unused_mut)]
    let mut flags = vk::InstanceCreateFlags::empty();

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        // SAFETY: querying available instance extensions before instance creation.
        if let Ok(avail) = unsafe { entry.enumerate_instance_extension_properties(None) } {
            let port = ash::khr::portability_enumeration::NAME;
            if avail.iter().any(|p| {
                // SAFETY: `extension_name` is a NUL-terminated fixed-size C string from Vulkan.
                let ext = unsafe { CStr::from_ptr(p.extension_name.as_ptr()) };
                ext == port
            }) {
                exts.push(port.as_ptr());
                flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
            }
        }
    }

    let create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(&exts)
        .flags(flags);

    // SAFETY: `create_info` and all referenced pointers stay valid for the duration of the call.
    unsafe { entry.create_instance(&create_info, None) }
        .map_err(|e| format!("vkCreateInstance failed: {e:?}"))
}

fn query_device_info(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    index: usize,
) -> DeviceInfo {
    let mut id_props = vk::PhysicalDeviceIDProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
    // SAFETY: `phys` is a valid physical device owned by `instance` (Vulkan 1.1).
    unsafe { instance.get_physical_device_properties2(phys, &mut props2) };
    let props = props2.properties;
    // SAFETY: `device_name` is a NUL-terminated C string returned by Vulkan.
    let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();
    let kind = match props.device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => DeviceKind::Discrete,
        vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceKind::Integrated,
        vk::PhysicalDeviceType::VIRTUAL_GPU => DeviceKind::Virtual,
        vk::PhysicalDeviceType::CPU => DeviceKind::Cpu,
        _ => DeviceKind::Other,
    };
    DeviceInfo {
        index,
        name,
        kind,
        device_uuid: id_props.device_uuid,
        driver_uuid: id_props.driver_uuid,
    }
}

/// Enumerate all Vulkan physical devices with a compute-capable queue.
pub fn enumerate_devices() -> Result<Vec<DeviceInfo>, String> {
    let entry = load_entry()?;
    let instance = create_instance(&entry)?;
    // SAFETY: `instance` is valid and has not been destroyed.
    let phys_list = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e:?}"))?;

    let mut out = Vec::new();
    for (idx, &phys) in phys_list.iter().enumerate() {
        // SAFETY: `phys` belongs to `instance`.
        let queues = unsafe { instance.get_physical_device_queue_family_properties(phys) };
        if queues.iter().any(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)) {
            out.push(query_device_info(&instance, phys, idx));
        }
    }
    // SAFETY: no logical devices or children exist for this temporary instance.
    unsafe { instance.destroy_instance(None) };
    Ok(out)
}

/// Memory placement hint for [`VkContext::create_buffer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BufferMem {
    /// Device-local VRAM (GPU-only).
    DeviceLocal,
    /// Host-visible write-combined buffer preferring `DEVICE_LOCAL` (ReBAR VRAM) for CPU-write / GPU-read.
    HostUpload,
    /// Host-visible cached buffer preferring `HOST_CACHED` for GPU-write / CPU-read.
    HostReadback,
}

/// Owned Vulkan storage/staging buffer with its backing device memory.
pub(crate) struct Buffer {
    pub handle: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub allocation_size: u64,
    pub dedicated: bool,
    mapped: *mut u8,
}

// SAFETY: `Buffer` is only accessed exclusively through `&mut VkContext` / `&mut VulkanGpu`
// while no GPU commands referencing its mapped range are executing.
unsafe impl Send for Buffer {}

impl Buffer {
    /// Null placeholder used during teardown.
    pub(crate) fn null() -> Self {
        Self {
            handle: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size: 0,
            allocation_size: 0,
            dedicated: false,
            mapped: std::ptr::null_mut(),
        }
    }

    /// Read/write slice into a host-visible mapped buffer.
    pub(crate) fn mapped_mut(&mut self) -> &mut [u8] {
        assert!(!self.mapped.is_null(), "buffer is not host-visible");
        // SAFETY: `self.mapped` points to `self.size` valid mapped bytes for the lifetime of `self`.
        unsafe { slice::from_raw_parts_mut(self.mapped, self.size as usize) }
    }

    /// Read-only slice into a host-visible mapped buffer.
    pub(crate) fn mapped(&self) -> &[u8] {
        assert!(!self.mapped.is_null(), "buffer is not host-visible");
        // SAFETY: `self.mapped` points to `self.size` valid mapped bytes for the lifetime of `self`.
        unsafe { slice::from_raw_parts(self.mapped, self.size as usize) }
    }
}

/// Compiled Vulkan compute pipeline and its descriptor set layout.
pub(crate) struct ComputePipeline {
    pub layout: vk::PipelineLayout,
    pub desc_layout: vk::DescriptorSetLayout,
    pub pipeline: vk::Pipeline,
}

impl ComputePipeline {
    /// Null placeholder used during teardown.
    pub(crate) fn null() -> Self {
        Self {
            layout: vk::PipelineLayout::null(),
            desc_layout: vk::DescriptorSetLayout::null(),
            pipeline: vk::Pipeline::null(),
        }
    }
}

/// Exported Unix external-memory buffer and synchronization semaphores for zero-copy presentation.
#[cfg(unix)]
pub(crate) struct ExportedHandles {
    pub memory_fd: OwnedFd,
    pub ready_sem: vk::Semaphore,
    pub ready_fd: OwnedFd,
    pub released_sem: vk::Semaphore,
    pub released_fd: OwnedFd,
}

/// Logical Vulkan 1.1 compute device, queue, command pool, and descriptor pool.
pub(crate) struct VkContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    queue_family: u32,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    desc_pool: vk::DescriptorPool,
    pub info: DeviceInfo,
    #[cfg(unix)]
    ext_mem_fd: Option<ash::khr::external_memory_fd::Device>,
    #[cfg(unix)]
    ext_sem_fd: Option<ash::khr::external_semaphore_fd::Device>,
}

// SAFETY: `VkContext` is uniquely owned by `VulkanGpu` and never shared concurrently across threads.
unsafe impl Send for VkContext {}

impl VkContext {
    /// Open a Vulkan 1.1 compute context on the selected physical device (`None` picks the best
    /// discrete/integrated GPU available, falling back to any compute device).
    pub(crate) fn open(device_index: Option<usize>) -> Result<Self, String> {
        let entry = load_entry()?;
        let instance = create_instance(&entry)?;
        // SAFETY: `instance` is valid.
        let phys_list = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e:?}"))?;

        let mut candidates: Vec<(vk::PhysicalDevice, DeviceInfo, u32)> = Vec::new();
        for (idx, &phys) in phys_list.iter().enumerate() {
            // SAFETY: `phys` belongs to `instance`.
            let queues = unsafe { instance.get_physical_device_queue_family_properties(phys) };
            if let Some((q_idx, _)) = queues
                .iter()
                .enumerate()
                .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            {
                candidates.push((phys, query_device_info(&instance, phys, idx), q_idx as u32));
            }
        }
        if candidates.is_empty() {
            // SAFETY: no child handles created.
            unsafe { instance.destroy_instance(None) };
            return Err("no Vulkan compute device found".into());
        }

        let (phys, info, queue_family) = match device_index {
            Some(wanted) => candidates
                .into_iter()
                .find(|(_, d, _)| d.index == wanted)
                .ok_or_else(|| format!("Vulkan device index {wanted} not found"))?,
            None => candidates
                .into_iter()
                .max_by_key(|(_, d, _)| d.auto_priority())
                .expect("non-empty candidates"),
        };

        // SAFETY: querying available device extensions on `phys`.
        let avail_exts =
            unsafe { instance.enumerate_device_extension_properties(phys) }.unwrap_or_default();
        let has_ext = |name: &CStr| -> bool {
            avail_exts.iter().any(|p| {
                // SAFETY: `extension_name` is a NUL-terminated C string from Vulkan.
                let ext = unsafe { CStr::from_ptr(p.extension_name.as_ptr()) };
                ext == name
            })
        };

        let mut enabled_exts: Vec<*const std::ffi::c_char> = Vec::new();
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let port_sub = ash::khr::portability_subset::NAME;
            if has_ext(port_sub) {
                enabled_exts.push(port_sub.as_ptr());
            }
        }

        #[cfg(unix)]
        let can_share_fd = has_ext(ash::khr::external_memory_fd::NAME)
            && has_ext(ash::khr::external_semaphore_fd::NAME);
        #[cfg(unix)]
        if can_share_fd {
            enabled_exts.push(ash::khr::external_memory_fd::NAME.as_ptr());
            enabled_exts.push(ash::khr::external_semaphore_fd::NAME.as_ptr());
        }

        let priorities = [1.0f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&enabled_exts);

        // SAFETY: `device_info` and all slices are valid for this call.
        let device = unsafe { instance.create_device(phys, &device_info, None) }
            .map_err(|e| format!("vkCreateDevice failed: {e:?}"))?;
        // SAFETY: `queue_family` has at least one queue created above.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        // SAFETY: `phys` is valid.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(phys) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: `device` is valid.
        let cmd_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| format!("vkCreateCommandPool failed: {e:?}"))?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `cmd_pool` belongs to `device`.
        let cmd_buf = unsafe { device.allocate_command_buffers(&alloc_info) }
            .map_err(|e| format!("vkAllocateCommandBuffers failed: {e:?}"))?[0];

        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: `device` is valid.
        let fence = unsafe { device.create_fence(&fence_info, None) }
            .map_err(|e| format!("vkCreateFence failed: {e:?}"))?;

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(256)];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(64)
            .pool_sizes(&pool_sizes)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);
        // SAFETY: `device` is valid.
        let desc_pool = unsafe { device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| format!("vkCreateDescriptorPool failed: {e:?}"))?;

        #[cfg(unix)]
        let (ext_mem_fd, ext_sem_fd) = if can_share_fd {
            (
                Some(ash::khr::external_memory_fd::Device::new(&instance, &device)),
                Some(ash::khr::external_semaphore_fd::Device::new(&instance, &device)),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            queue_family,
            mem_props,
            cmd_pool,
            cmd_buf,
            fence,
            desc_pool,
            info,
            #[cfg(unix)]
            ext_mem_fd,
            #[cfg(unix)]
            ext_sem_fd,
        })
    }

    /// Returns `true` if Linux/Unix opaque-FD external memory and semaphore sharing is enabled.
    #[cfg(unix)]
    pub(crate) fn supports_external_fd(&self) -> bool {
        self.ext_mem_fd.is_some() && self.ext_sem_fd.is_some()
    }

    fn find_memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Result<u32, String> {
        let count = self.mem_props.memory_type_count as usize;
        for (i, mt) in self.mem_props.memory_types[..count].iter().enumerate() {
            if (type_bits & (1 << i)) != 0 && mt.property_flags.contains(required | preferred) {
                return Ok(i as u32);
            }
        }
        for (i, mt) in self.mem_props.memory_types[..count].iter().enumerate() {
            if (type_bits & (1 << i)) != 0 && mt.property_flags.contains(required) {
                return Ok(i as u32);
            }
        }
        Err("no matching Vulkan memory type found".into())
    }

    /// Create a storage/transfer buffer placed according to `mem`.
    pub(crate) fn create_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        mem: BufferMem,
    ) -> Result<Buffer, String> {
        let size = size.max(16);
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `device` is valid.
        let handle = unsafe { self.device.create_buffer(&buf_info, None) }
            .map_err(|e| format!("vkCreateBuffer({size}) failed: {e:?}"))?;
        // SAFETY: `handle` belongs to `self.device`.
        let req = unsafe { self.device.get_buffer_memory_requirements(handle) };

        let host_visible = mem != BufferMem::DeviceLocal;
        let (required, preferred) = match mem {
            BufferMem::DeviceLocal => {
                (vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty())
            }
            BufferMem::HostUpload => (
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            BufferMem::HostReadback => (
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::HOST_CACHED,
            ),
        };
        let mem_type = self.find_memory_type(req.memory_type_bits, required, preferred)?;
        let alloc_info =
            vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mem_type);
        // SAFETY: `alloc_info` matches `req`.
        let memory = unsafe { self.device.allocate_memory(&alloc_info, None) }.map_err(|e| {
            // SAFETY: clean up buffer on allocation failure.
            unsafe { self.device.destroy_buffer(handle, None) };
            format!("vkAllocateMemory({}) failed: {e:?}", req.size)
        })?;
        // SAFETY: `memory` is newly allocated and satisfies `req`.
        if let Err(e) = unsafe { self.device.bind_buffer_memory(handle, memory, 0) } {
            // SAFETY: clean up buffer and memory on bind failure.
            unsafe {
                self.device.destroy_buffer(handle, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("vkBindBufferMemory failed: {e:?}"));
        }

        let mapped = if host_visible {
            // SAFETY: `memory` is host-visible and stays mapped until `destroy_buffer`.
            match unsafe { self.device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) } {
                Ok(ptr) => ptr.cast::<u8>(),
                Err(e) => {
                    // SAFETY: clean up on map failure.
                    unsafe {
                        self.device.destroy_buffer(handle, None);
                        self.device.free_memory(memory, None);
                    }
                    return Err(format!("vkMapMemory failed: {e:?}"));
                }
            }
        } else {
            std::ptr::null_mut()
        };

        Ok(Buffer { handle, memory, size, allocation_size: req.size, dedicated: false, mapped })
    }

    /// Create a dedicated external-memory-fd exportable device-local storage buffer plus
    /// exported `ready` and `released` binary semaphores for zero-copy `Screen::share`.
    #[cfg(unix)]
    pub(crate) fn create_exportable_buffer(
        &self,
        size: u64,
    ) -> Result<(Buffer, ExportedHandles), String> {
        use std::os::fd::FromRawFd;

        let ext_mem = self
            .ext_mem_fd
            .as_ref()
            .ok_or_else(|| "VK_KHR_external_memory_fd not enabled".to_string())?;
        let ext_sem = self
            .ext_sem_fd
            .as_ref()
            .ok_or_else(|| "VK_KHR_external_semaphore_fd not enabled".to_string())?;

        let size = size.max(256);
        let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_buf);
        // SAFETY: `device` is valid and `ext_buf` outlives the call.
        let handle = unsafe { self.device.create_buffer(&buf_info, None) }
            .map_err(|e| format!("vkCreateBuffer(external) failed: {e:?}"))?;
        // SAFETY: `handle` belongs to `self.device`.
        let req = unsafe { self.device.get_buffer_memory_requirements(handle) };

        let mem_type = self.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )?;
        let mut export_alloc = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(handle);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type)
            .push_next(&mut export_alloc)
            .push_next(&mut dedicated_info);
        // SAFETY: `alloc_info` and chained structs are valid for this call.
        let memory = unsafe { self.device.allocate_memory(&alloc_info, None) }.map_err(|e| {
            // SAFETY: clean up buffer on failure.
            unsafe { self.device.destroy_buffer(handle, None) };
            format!("vkAllocateMemory(external) failed: {e:?}")
        })?;
        // SAFETY: `memory` satisfies `req`.
        if let Err(e) = unsafe { self.device.bind_buffer_memory(handle, memory, 0) } {
            // SAFETY: clean up on failure.
            unsafe {
                self.device.destroy_buffer(handle, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("vkBindBufferMemory(external) failed: {e:?}"));
        }

        let fd_info = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        // SAFETY: `memory` was allocated with `OPAQUE_FD` export support.
        let raw_mem_fd = unsafe { ext_mem.get_memory_fd(&fd_info) }.map_err(|e| {
            // SAFETY: clean up on failure.
            unsafe {
                self.device.destroy_buffer(handle, None);
                self.device.free_memory(memory, None);
            }
            format!("vkGetMemoryFdKHR failed: {e:?}")
        })?;
        // SAFETY: Vulkan transferred ownership of `raw_mem_fd` to this process.
        let memory_fd = unsafe { OwnedFd::from_raw_fd(raw_mem_fd) };

        let make_sem = || -> Result<(vk::Semaphore, OwnedFd), String> {
            let mut export_sem = vk::ExportSemaphoreCreateInfo::default()
                .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
            let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut export_sem);
            // SAFETY: `device` is valid.
            let sem = unsafe { self.device.create_semaphore(&sem_info, None) }
                .map_err(|e| format!("vkCreateSemaphore(external) failed: {e:?}"))?;
            let get_fd = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(sem)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
            // SAFETY: `sem` was created with `OPAQUE_FD` export support.
            let raw_fd = unsafe { ext_sem.get_semaphore_fd(&get_fd) }.map_err(|e| {
                // SAFETY: clean up semaphore on failure.
                unsafe { self.device.destroy_semaphore(sem, None) };
                format!("vkGetSemaphoreFdKHR failed: {e:?}")
            })?;
            // SAFETY: Vulkan transferred ownership of `raw_fd` to this process.
            Ok((sem, unsafe { OwnedFd::from_raw_fd(raw_fd) }))
        };

        let (ready_sem, ready_fd) = match make_sem() {
            Ok(pair) => pair,
            Err(e) => {
                // SAFETY: clean up buffer & memory on semaphore creation failure.
                unsafe {
                    self.device.destroy_buffer(handle, None);
                    self.device.free_memory(memory, None);
                }
                return Err(e);
            }
        };
        let (released_sem, released_fd) = match make_sem() {
            Ok(pair) => pair,
            Err(e) => {
                // SAFETY: clean up on failure.
                unsafe {
                    self.device.destroy_semaphore(ready_sem, None);
                    self.device.destroy_buffer(handle, None);
                    self.device.free_memory(memory, None);
                }
                return Err(e);
            }
        };

        let buffer = Buffer {
            handle,
            memory,
            size,
            allocation_size: req.size,
            dedicated: true,
            mapped: std::ptr::null_mut(),
        };
        let handles = ExportedHandles { memory_fd, ready_sem, ready_fd, released_sem, released_fd };
        Ok((buffer, handles))
    }

    /// Destroy a buffer and free its memory (caller must ensure GPU is idle for this buffer).
    pub(crate) fn destroy_buffer(&self, buf: Buffer) {
        // SAFETY: caller guarantees no in-flight GPU work references `buf`.
        unsafe {
            if !buf.mapped.is_null() {
                self.device.unmap_memory(buf.memory);
            }
            self.device.destroy_buffer(buf.handle, None);
            self.device.free_memory(buf.memory, None);
        }
    }

    /// Destroy a semaphore (caller must ensure GPU is idle for this semaphore).
    #[cfg(unix)]
    pub(crate) fn destroy_semaphore(&self, sem: vk::Semaphore) {
        // SAFETY: caller guarantees no in-flight GPU work references `sem`.
        unsafe { self.device.destroy_semaphore(sem, None) };
    }

    /// Wait until all GPU work on this logical device has finished.
    pub(crate) fn wait_idle(&self) {
        // SAFETY: `device` is valid.
        let _ = unsafe { self.device.device_wait_idle() };
    }

    /// Create a compute pipeline from aligned SPIR-V bytes with `storage_bindings` storage buffer
    /// bindings (`0..storage_bindings`) and `push_bytes` push constants.
    pub(crate) fn create_compute_pipeline(
        &self,
        spv_bytes: &[u8],
        storage_bindings: u32,
        push_bytes: u32,
    ) -> Result<ComputePipeline, String> {
        assert_eq!(spv_bytes.len() % 4, 0, "SPIR-V byte length must be a multiple of 4");
        let words: Vec<u32> =
            spv_bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
        let mod_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: `words` is a valid aligned SPIR-V module.
        let module = unsafe { self.device.create_shader_module(&mod_info, None) }
            .map_err(|e| format!("vkCreateShaderModule failed: {e:?}"))?;

        let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = (0..storage_bindings)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: `device` is valid.
        let desc_layout = unsafe { self.device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| {
                // SAFETY: clean up module on failure.
                unsafe { self.device.destroy_shader_module(module, None) };
                format!("vkCreateDescriptorSetLayout failed: {e:?}")
            })?;

        let push_ranges = if push_bytes > 0 {
            vec![
                vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    .offset(0)
                    .size(push_bytes),
            ]
        } else {
            Vec::new()
        };
        let set_layouts = [desc_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        // SAFETY: `device` and `desc_layout` are valid.
        let layout =
            unsafe { self.device.create_pipeline_layout(&pl_info, None) }.map_err(|e| {
                // SAFETY: clean up module and descriptor set layout on failure.
                unsafe {
                    self.device.destroy_shader_module(module, None);
                    self.device.destroy_descriptor_set_layout(desc_layout, None);
                }
                format!("vkCreatePipelineLayout failed: {e:?}")
            })?;

        let entry_name = CString::new("main").expect("static cstr");
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry_name);
        let cp_info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        // SAFETY: `module` and `layout` are valid; `module` is destroyed immediately after.
        let pipeline = unsafe {
            self.device.create_compute_pipelines(vk::PipelineCache::null(), &cp_info, None)
        }
        .map_err(|(_, e)| format!("vkCreateComputePipelines failed: {e:?}"))?[0];
        // SAFETY: shader module is no longer needed after pipeline creation.
        unsafe { self.device.destroy_shader_module(module, None) };

        Ok(ComputePipeline { layout, desc_layout, pipeline })
    }

    /// Destroy a compute pipeline and its layouts.
    pub(crate) fn destroy_pipeline(&self, p: ComputePipeline) {
        // SAFETY: caller guarantees GPU is idle before destroying pipelines.
        unsafe {
            self.device.destroy_pipeline(p.pipeline, None);
            self.device.destroy_pipeline_layout(p.layout, None);
            self.device.destroy_descriptor_set_layout(p.desc_layout, None);
        }
    }

    /// Allocate a descriptor set for `pipeline` and bind `buffers` to bindings `0..buffers.len()`.
    pub(crate) fn alloc_and_update_descriptor_set(
        &self,
        pipeline: &ComputePipeline,
        buffers: &[&Buffer],
    ) -> Result<vk::DescriptorSet, String> {
        let layouts = [pipeline.desc_layout];
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.desc_pool)
            .set_layouts(&layouts);
        // SAFETY: `desc_pool` and `desc_layout` belong to `self.device`.
        let set = unsafe { self.device.allocate_descriptor_sets(&alloc) }
            .map_err(|e| format!("vkAllocateDescriptorSets failed: {e:?}"))?[0];
        self.update_descriptor_set(set, buffers);
        Ok(set)
    }

    /// Rebind storage buffers on an existing descriptor set (up to 8 bindings, zero heap alloc).
    pub(crate) fn update_descriptor_set(&self, set: vk::DescriptorSet, buffers: &[&Buffer]) {
        assert!(buffers.len() <= 8, "at most 8 storage bindings supported");
        let mut infos = [vk::DescriptorBufferInfo::default(); 8];
        for (slot, b) in infos.iter_mut().zip(buffers.iter()) {
            *slot = vk::DescriptorBufferInfo::default().buffer(b.handle).offset(0).range(b.size);
        }
        let mut writes = [vk::WriteDescriptorSet::default(); 8];
        for (i, w) in writes.iter_mut().take(buffers.len()).enumerate() {
            *w = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(slice::from_ref(&infos[i]));
        }
        // SAFETY: `set` and all buffer handles belong to `self.device` and GPU is idle for `set`.
        unsafe { self.device.update_descriptor_sets(&writes[..buffers.len()], &[]) };
    }

    /// Allocate an additional primary command buffer from the context's command pool.
    pub(crate) fn alloc_command_buffer(&self) -> Result<vk::CommandBuffer, String> {
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `cmd_pool` belongs to `self.device`.
        Ok(unsafe { self.device.allocate_command_buffers(&alloc_info) }
            .map_err(|e| format!("vkAllocateCommandBuffers failed: {e:?}"))?[0])
    }

    /// Create a fence (signaled if `signaled` is true).
    pub(crate) fn create_fence(&self, signaled: bool) -> Result<vk::Fence, String> {
        let flags =
            if signaled { vk::FenceCreateFlags::SIGNALED } else { vk::FenceCreateFlags::empty() };
        let info = vk::FenceCreateInfo::default().flags(flags);
        // SAFETY: `device` is valid.
        unsafe { self.device.create_fence(&info, None) }
            .map_err(|e| format!("vkCreateFence failed: {e:?}"))
    }

    /// Destroy a fence created by [`Self::create_fence`].
    pub(crate) fn destroy_fence(&self, fence: vk::Fence) {
        // SAFETY: caller guarantees GPU is idle for `fence`.
        unsafe { self.device.destroy_fence(fence, None) };
    }

    /// Wait for `fence` to become signaled.
    pub(crate) fn wait_fence(&self, fence: vk::Fence) -> Result<(), String> {
        // SAFETY: `fence` belongs to `self.device`.
        unsafe { self.device.wait_for_fences(&[fence], true, u64::MAX) }
            .map_err(|e| format!("vkWaitForFences failed: {e:?}"))
    }

    /// Record commands into `cmd_buf`, submit with `fence`, and optionally wait synchronously.
    pub(crate) fn submit_on(
        &self,
        cmd_buf: vk::CommandBuffer,
        fence: vk::Fence,
        wait_sem: Option<vk::Semaphore>,
        signal_sem: Option<vk::Semaphore>,
        wait_sync: bool,
        record: impl FnOnce(&CmdRecorder<'_>),
    ) -> Result<(), String> {
        // SAFETY: caller guarantees `cmd_buf` and `fence` are not currently executing on the GPU.
        unsafe {
            self.device
                .reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("vkResetCommandBuffer failed: {e:?}"))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(cmd_buf, &begin)
                .map_err(|e| format!("vkBeginCommandBuffer failed: {e:?}"))?;
        }

        let rec =
            CmdRecorder { device: &self.device, cmd: cmd_buf, queue_family: self.queue_family };
        record(&rec);

        // SAFETY: finishing command buffer, resetting `fence`, and submitting to `self.queue`.
        unsafe {
            self.device
                .end_command_buffer(cmd_buf)
                .map_err(|e| format!("vkEndCommandBuffer failed: {e:?}"))?;
            self.device
                .reset_fences(&[fence])
                .map_err(|e| format!("vkResetFences failed: {e:?}"))?;

            let cmds = [cmd_buf];
            let wait_sems = wait_sem.map(|s| [s]);
            let wait_stages = [vk::PipelineStageFlags::COMPUTE_SHADER];
            let sig_sems = signal_sem.map(|s| [s]);
            let mut sub = vk::SubmitInfo::default().command_buffers(&cmds);
            if let Some(ref ws) = wait_sems {
                sub = sub.wait_semaphores(ws).wait_dst_stage_mask(&wait_stages);
            }
            if let Some(ref ss) = sig_sems {
                sub = sub.signal_semaphores(ss);
            }
            self.device
                .queue_submit(self.queue, &[sub], fence)
                .map_err(|e| format!("vkQueueSubmit failed: {e:?}"))?;
            if wait_sync {
                self.device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| format!("vkWaitForFences failed: {e:?}"))?;
            }
        }
        Ok(())
    }

    /// Free a previously allocated descriptor set.
    pub(crate) fn free_descriptor_set(&self, set: vk::DescriptorSet) {
        // SAFETY: `set` was allocated from `self.desc_pool` with `FREE_DESCRIPTOR_SET`.
        let _ = unsafe { self.device.free_descriptor_sets(self.desc_pool, &[set]) };
    }

    /// Record commands into the context's primary command buffer, submit, and wait on the fence.
    pub(crate) fn submit_sync(
        &self,
        wait_sem: Option<vk::Semaphore>,
        signal_sem: Option<vk::Semaphore>,
        record: impl FnOnce(&CmdRecorder<'_>),
    ) -> Result<(), String> {
        self.submit_on(self.cmd_buf, self.fence, wait_sem, signal_sem, true, record)
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        // SAFETY: `VkContext` is dropped only after all owning buffers/pipelines are destroyed;
        // waiting idle ensures all device work has finished before tearing down pools & device.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Safe command-recording helper bound to an active primary Vulkan command buffer.
pub(crate) struct CmdRecorder<'a> {
    device: &'a ash::Device,
    cmd: vk::CommandBuffer,
    queue_family: u32,
}

impl CmdRecorder<'_> {
    /// Dispatch a compute shader with optional 32-bit push-constant words (stack-allocated, zero heap alloc).
    pub(crate) fn dispatch(
        &self,
        pipeline: &ComputePipeline,
        desc_set: vk::DescriptorSet,
        push_words: &[u32],
        gx: u32,
        gy: u32,
        gz: u32,
    ) {
        let mut push_buf = [0u8; 64];
        let push_len = push_words.len() * 4;
        assert!(push_len <= push_buf.len(), "push constants exceed 64 bytes");
        for (chunk, &w) in push_buf[..push_len].as_chunks_mut::<4>().0.iter_mut().zip(push_words) {
            *chunk = w.to_ne_bytes();
        }
        // SAFETY: `cmd` is in recording state and `pipeline`/`desc_set` belong to `device`.
        unsafe {
            self.device.cmd_bind_pipeline(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.layout,
                0,
                &[desc_set],
                &[],
            );
            if push_len > 0 {
                self.device.cmd_push_constants(
                    self.cmd,
                    pipeline.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push_buf[..push_len],
                );
            }
            self.device.cmd_dispatch(self.cmd, gx, gy, gz);
        }
    }

    /// Global compute-to-compute memory barrier (orders shader writes before subsequent reads/writes).
    pub(crate) fn compute_barrier(&self) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        // SAFETY: `cmd` is in recording state.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
    }

    /// Copy `size` bytes from `src` at `src_off` to `dst` at `dst_off`.
    pub(crate) fn copy_buffer(
        &self,
        src: &Buffer,
        src_off: u64,
        dst: &Buffer,
        dst_off: u64,
        size: u64,
    ) {
        assert!(src_off + size <= src.size && dst_off + size <= dst.size);
        let region = vk::BufferCopy::default().src_offset(src_off).dst_offset(dst_off).size(size);
        // SAFETY: ranges are bounds-checked and `cmd` is recording.
        unsafe { self.device.cmd_copy_buffer(self.cmd, src.handle, dst.handle, &[region]) };
    }

    /// Fill `size` bytes (multiple of 4) of `dst` starting at `dst_off` with 32-bit word `data`.
    pub(crate) fn fill_buffer(&self, dst: &Buffer, dst_off: u64, size: u64, data: u32) {
        assert!(dst_off.is_multiple_of(4) && size.is_multiple_of(4) && dst_off + size <= dst.size);
        // SAFETY: offset and size are 4-byte aligned, bounds-checked, and `cmd` is recording.
        unsafe { self.device.cmd_fill_buffer(self.cmd, dst.handle, dst_off, size, data) };
    }

    /// Acquire a shared external buffer from `VK_QUEUE_FAMILY_EXTERNAL`.
    #[cfg(unix)]
    pub(crate) fn acquire_from_external(&self, handle: vk::Buffer, size: u64) {
        let b = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
            .dst_queue_family_index(self.queue_family)
            .buffer(handle)
            .offset(0)
            .size(size);
        // SAFETY: `cmd` is recording and `handle` was previously released to external.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[b],
                &[],
            );
        }
    }

    /// Release a shared external buffer to `VK_QUEUE_FAMILY_EXTERNAL`.
    #[cfg(unix)]
    pub(crate) fn release_to_external(&self, handle: vk::Buffer, size: u64) {
        let b = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::empty())
            .src_queue_family_index(self.queue_family)
            .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
            .buffer(handle)
            .offset(0)
            .size(size);
        // SAFETY: `cmd` is recording and `handle` is exportable external memory.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[b],
                &[],
            );
        }
    }
}
