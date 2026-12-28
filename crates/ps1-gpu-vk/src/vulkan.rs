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

use std::collections::HashMap;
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
    /// Maximum supported internal integer render scale (`1..=9`) based on Vulkan 2D image
    /// and framebuffer limits (`1024 * scale` x `512 * scale`).
    pub max_scale: u32,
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
    let max_scale = (props.limits.max_image_dimension2_d / 1024)
        .min(props.limits.max_framebuffer_width / 1024)
        .min(props.limits.max_framebuffer_height / 512)
        .clamp(1, 9);
    DeviceInfo {
        index,
        name,
        kind,
        device_uuid: id_props.device_uuid,
        driver_uuid: id_props.driver_uuid,
        max_scale,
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

/// Owned Vulkan 2D image with its image view and backing device-local memory.
pub(crate) struct Image2D {
    pub handle: vk::Image,
    pub view: vk::ImageView,
    pub memory: vk::DeviceMemory,
    pub width: u32,
    pub height: u32,
}

// SAFETY: `Image2D` is only accessed exclusively through `&mut VkContext` / `&mut VulkanGpu`.
unsafe impl Send for Image2D {}

impl Image2D {
    /// Null placeholder used during teardown.
    pub(crate) fn null() -> Self {
        Self {
            handle: vk::Image::null(),
            view: vk::ImageView::null(),
            memory: vk::DeviceMemory::null(),
            width: 0,
            height: 0,
        }
    }
}

/// Descriptor resource binding for mixed storage-buffer / storage-image descriptor sets.
#[derive(Clone, Copy)]
pub(crate) enum DescResource<'a> {
    Buffer(&'a Buffer),
    StorageImage(&'a Image2D),
}

/// Graphics pipeline state key for the hardware upscaled PlayStation rasterizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct HwPipelineKey {
    /// `0` = opaque, `1..=4` = PS1 semi-transparency modes `0..=3`.
    pub blend: u8,
    /// `0` = off, `1` = test+write (reversed-Z GEQ), `2` = test-only (GEQ), `3` = clear-write (ALWAYS).
    pub depth: u8,
    /// `0` = off, `1` = check mask==0 (KEEP), `2` = check mask==0 and set mask=1 (INC_CLAMP).
    pub stencil: u8,
}

/// Hardware graphics rasterizer pipeline cache sharing one descriptor layout, pipeline layout,
/// render pass, and compiled vertex/fragment shader modules.
pub(crate) struct GraphicsPipelineSet {
    pub desc_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    pub render_pass: vk::RenderPass,
    vert_module: vk::ShaderModule,
    frag_module: vk::ShaderModule,
    pipelines: HashMap<HwPipelineKey, vk::Pipeline>,
}

/// Depth/stencil-only fullscreen pass initializing the hardware stencil buffer from `vram_hi.a`.
pub(crate) struct MaskInitPipeline {
    pub desc_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    pub render_pass: vk::RenderPass,
    pub pipeline: vk::Pipeline,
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

/// Logical Vulkan 1.1 graphics/compute device, queue, command pool, and descriptor pool.
pub(crate) struct VkContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    queue_family: u32,
    has_graphics: bool,
    depth_stencil_format: Option<vk::Format>,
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
    #[cfg(unix)]
    can_dmabuf: bool,
    #[cfg(any(target_os = "android", target_os = "macos"))]
    can_show_pictures: bool,
    #[cfg(any(target_os = "android", target_os = "macos"))]
    physical: vk::PhysicalDevice,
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

        let mut candidates: Vec<(vk::PhysicalDevice, DeviceInfo, u32, bool)> = Vec::new();
        for (idx, &phys) in phys_list.iter().enumerate() {
            // SAFETY: `phys` belongs to `instance`.
            let queues = unsafe { instance.get_physical_device_queue_family_properties(phys) };
            let chosen = queues
                .iter()
                .enumerate()
                .find(|(_, q)| {
                    q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                })
                .map(|(q_idx, _)| (q_idx as u32, true))
                .or_else(|| {
                    queues
                        .iter()
                        .enumerate()
                        .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                        .map(|(q_idx, _)| (q_idx as u32, false))
                });
            if let Some((q_idx, gfx)) = chosen {
                candidates.push((phys, query_device_info(&instance, phys, idx), q_idx, gfx));
            }
        }
        if candidates.is_empty() {
            // SAFETY: no child handles created.
            unsafe { instance.destroy_instance(None) };
            return Err("no Vulkan compute device found".into());
        }

        let (phys, info, queue_family, mut has_graphics) = match device_index {
            Some(wanted) => candidates
                .into_iter()
                .find(|(_, d, _, _)| d.index == wanted)
                .ok_or_else(|| format!("Vulkan device index {wanted} not found"))?,
            None => candidates
                .into_iter()
                .max_by_key(|(_, d, _, gfx)| (d.auto_priority(), u8::from(*gfx)))
                .expect("non-empty candidates"),
        };

        let depth_stencil_format = if has_graphics {
            let candidates_ds = [vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D24_UNORM_S8_UINT];
            candidates_ds.into_iter().find(|&fmt| {
                // SAFETY: `phys` belongs to `instance`.
                let props = unsafe { instance.get_physical_device_format_properties(phys, fmt) };
                props
                    .optimal_tiling_features
                    .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
            })
        } else {
            None
        };
        if depth_stencil_format.is_none() {
            has_graphics = false;
        }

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
        let mut can_dmabuf = false;
        #[cfg(unix)]
        if can_share_fd {
            enabled_exts.push(ash::khr::external_memory_fd::NAME.as_ptr());
            enabled_exts.push(ash::khr::external_semaphore_fd::NAME.as_ptr());
            if has_ext(ash::ext::external_memory_dma_buf::NAME) {
                let dma = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
                let dma_info = vk::PhysicalDeviceExternalBufferInfo::default()
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_DST
                            | vk::BufferUsageFlags::TRANSFER_SRC,
                    )
                    .handle_type(dma);
                let mut dma_props = vk::ExternalBufferProperties::default();
                // SAFETY: Vulkan 1.1 physical-device query on `phys`.
                unsafe {
                    instance.get_physical_device_external_buffer_properties(
                        phys,
                        &dma_info,
                        &mut dma_props,
                    );
                }
                let props = dma_props.external_memory_properties;
                if props
                    .external_memory_features
                    .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
                    && props.compatible_handle_types.contains(dma)
                {
                    enabled_exts.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
                    can_dmabuf = true;
                }
            }
        }

        #[cfg(any(target_os = "android", target_os = "macos"))]
        let can_show_pictures = forge_gpu_picture::extensions(has_ext).is_some_and(|needed| {
            let fences = ash::khr::external_semaphore_fd::NAME;
            let others = needed.iter().filter(|&&name| !(can_share_fd && name == fences));
            enabled_exts.extend(others.map(|name| name.as_ptr()));
            true
        });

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

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(256),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(128),
        ];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(128)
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
            has_graphics,
            depth_stencil_format,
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
            #[cfg(unix)]
            can_dmabuf,
            #[cfg(any(target_os = "android", target_os = "macos"))]
            can_show_pictures,
            #[cfg(any(target_os = "android", target_os = "macos"))]
            physical: phys,
        })
    }

    /// The ring of the pictures that the system shows from where they are.
    #[cfg(any(target_os = "android", target_os = "macos"))]
    pub(crate) fn picture_ring(&self) -> Option<forge_gpu_picture::Ring> {
        if !self.can_show_pictures {
            return None;
        }
        // SAFETY: the device has the extensions, and `VulkanGpu` frees the ring before it.
        unsafe { forge_gpu_picture::Ring::new(&self.instance, self.physical, &self.device) }
    }

    /// Returns `true` when this device supports hardware graphics rasterization with depth+stencil.
    #[inline]
    pub(crate) const fn has_graphics(&self) -> bool {
        self.has_graphics
    }

    /// Selected depth+stencil attachment format (`D32_SFLOAT_S8_UINT` or `D24_UNORM_S8_UINT`).
    #[inline]
    pub(crate) const fn depth_stencil_format(&self) -> Option<vk::Format> {
        self.depth_stencil_format
    }

    /// Returns `true` if Linux/Unix opaque-FD external memory and semaphore sharing is enabled.
    #[cfg(unix)]
    pub(crate) fn supports_external_fd(&self) -> bool {
        self.ext_mem_fd.is_some() && self.ext_sem_fd.is_some()
    }

    /// Returns `true` if Linux DRM PRIME DMA-BUF buffer export is supported on this device.
    #[cfg(unix)]
    pub(crate) fn supports_dmabuf(&self) -> bool {
        self.ext_mem_fd.is_some() && self.can_dmabuf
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

    /// Create a dedicated device-local storage buffer exported as a Linux DRM PRIME DMA-BUF
    /// (`DMA_BUF_EXT`) for zero-copy headless streaming hosts.
    #[cfg(unix)]
    pub(crate) fn create_dmabuf_buffer(&self, size: u64) -> Result<(Buffer, OwnedFd), String> {
        use std::os::fd::FromRawFd;

        if !self.can_dmabuf {
            return Err("VK_EXT_external_memory_dma_buf not enabled".to_string());
        }
        let ext_mem = self
            .ext_mem_fd
            .as_ref()
            .ok_or_else(|| "VK_KHR_external_memory_fd not enabled".to_string())?;
        let handle_type = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let size = size.max(256);
        let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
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
            .map_err(|e| format!("vkCreateBuffer(dmabuf) failed: {e:?}"))?;
        // SAFETY: `handle` belongs to `self.device`.
        let req = unsafe { self.device.get_buffer_memory_requirements(handle) };

        let mem_type = self.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )?;
        let mut export_alloc = vk::ExportMemoryAllocateInfo::default().handle_types(handle_type);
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
            format!("vkAllocateMemory(dmabuf) failed: {e:?}")
        })?;
        // SAFETY: `memory` satisfies `req`.
        if let Err(e) = unsafe { self.device.bind_buffer_memory(handle, memory, 0) } {
            // SAFETY: clean up on failure.
            unsafe {
                self.device.destroy_buffer(handle, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("vkBindBufferMemory(dmabuf) failed: {e:?}"));
        }

        let fd_info = vk::MemoryGetFdInfoKHR::default().memory(memory).handle_type(handle_type);
        // SAFETY: `memory` was allocated with `DMA_BUF_EXT` export support.
        let raw_fd = unsafe { ext_mem.get_memory_fd(&fd_info) }.map_err(|e| {
            // SAFETY: clean up on failure.
            unsafe {
                self.device.destroy_buffer(handle, None);
                self.device.free_memory(memory, None);
            }
            format!("vkGetMemoryFdKHR(dmabuf) failed: {e:?}")
        })?;
        // SAFETY: Vulkan transferred ownership of `raw_fd` to this process.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let buffer = Buffer {
            handle,
            memory,
            size,
            allocation_size: req.size,
            dedicated: true,
            mapped: std::ptr::null_mut(),
        };
        Ok((buffer, fd))
    }

    /// Create a device-local 2D image and its default 2D view.
    pub(crate) fn create_image_2d(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Image2D, String> {
        let width = width.max(1);
        let height = height.max(1);
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: `device` is valid.
        let handle = unsafe { self.device.create_image(&img_info, None) }
            .map_err(|e| format!("vkCreateImage({width}x{height}) failed: {e:?}"))?;
        // SAFETY: `handle` belongs to `self.device`.
        let req = unsafe { self.device.get_image_memory_requirements(handle) };
        let mem_type = self.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )?;
        let alloc_info =
            vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mem_type);
        // SAFETY: `alloc_info` satisfies `req`.
        let memory = unsafe { self.device.allocate_memory(&alloc_info, None) }.map_err(|e| {
            // SAFETY: clean up image on allocation failure.
            unsafe { self.device.destroy_image(handle, None) };
            format!("vkAllocateMemory(image) failed: {e:?}")
        })?;
        // SAFETY: `memory` is newly allocated and satisfies `req`.
        if let Err(e) = unsafe { self.device.bind_image_memory(handle, memory, 0) } {
            // SAFETY: clean up image and memory on bind failure.
            unsafe {
                self.device.destroy_image(handle, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("vkBindImageMemory failed: {e:?}"));
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(handle)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        // SAFETY: `handle` is bound to memory and belongs to `self.device`.
        let view = unsafe { self.device.create_image_view(&view_info, None) }.map_err(|e| {
            // SAFETY: clean up image and memory on view creation failure.
            unsafe {
                self.device.destroy_image(handle, None);
                self.device.free_memory(memory, None);
            }
            format!("vkCreateImageView failed: {e:?}")
        })?;
        Ok(Image2D { handle, view, memory, width, height })
    }

    /// Destroy a 2D image, its view, and its backing memory (caller must ensure GPU is idle).
    pub(crate) fn destroy_image_2d(&self, img: Image2D) {
        // SAFETY: caller guarantees no in-flight GPU work references `img`.
        unsafe {
            self.device.destroy_image_view(img.view, None);
            self.device.destroy_image(img.handle, None);
            self.device.free_memory(img.memory, None);
        }
    }

    /// Create a framebuffer from `render_pass` and attachment image views.
    pub(crate) fn create_framebuffer(
        &self,
        render_pass: vk::RenderPass,
        attachments: &[vk::ImageView],
        width: u32,
        height: u32,
    ) -> Result<vk::Framebuffer, String> {
        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(attachments)
            .width(width.max(1))
            .height(height.max(1))
            .layers(1);
        // SAFETY: `render_pass` and all attachment views belong to `self.device`.
        unsafe { self.device.create_framebuffer(&fb_info, None) }
            .map_err(|e| format!("vkCreateFramebuffer failed: {e:?}"))
    }

    /// Destroy a framebuffer (caller must ensure GPU is idle).
    pub(crate) fn destroy_framebuffer(&self, fb: vk::Framebuffer) {
        // SAFETY: caller guarantees no in-flight GPU work references `fb`.
        unsafe { self.device.destroy_framebuffer(fb, None) };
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

    fn create_shader_module(&self, spv_bytes: &[u8]) -> Result<vk::ShaderModule, String> {
        assert_eq!(spv_bytes.len() % 4, 0, "SPIR-V byte length must be a multiple of 4");
        let words: Vec<u32> =
            spv_bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
        let mod_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: `words` is a valid aligned SPIR-V module.
        unsafe { self.device.create_shader_module(&mod_info, None) }
            .map_err(|e| format!("vkCreateShaderModule failed: {e:?}"))
    }

    /// Create a compute pipeline from aligned SPIR-V bytes with `storage_bindings` storage buffer
    /// bindings (`0..storage_bindings`) and `push_bytes` push constants.
    pub(crate) fn create_compute_pipeline(
        &self,
        spv_bytes: &[u8],
        storage_bindings: u32,
        push_bytes: u32,
    ) -> Result<ComputePipeline, String> {
        let types = vec![vk::DescriptorType::STORAGE_BUFFER; storage_bindings as usize];
        self.create_compute_pipeline_mixed(spv_bytes, &types, push_bytes)
    }

    /// Create a compute pipeline with explicit per-binding descriptor types (`STORAGE_BUFFER` / `STORAGE_IMAGE`).
    pub(crate) fn create_compute_pipeline_mixed(
        &self,
        spv_bytes: &[u8],
        binding_types: &[vk::DescriptorType],
        push_bytes: u32,
    ) -> Result<ComputePipeline, String> {
        let module = self.create_shader_module(spv_bytes)?;

        let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = binding_types
            .iter()
            .enumerate()
            .map(|(i, &ty)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(ty)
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

    /// Create the hardware upscaled graphics rasterizer pipeline cache (`R8G8B8A8_UNORM` + depth/stencil).
    pub(crate) fn create_hw_graphics_pipelines(
        &self,
        vert_spv: &[u8],
        frag_spv: &[u8],
        ds_format: vk::Format,
    ) -> Result<GraphicsPipelineSet, String> {
        let vert_module = self.create_shader_module(vert_spv)?;
        let frag_module = match self.create_shader_module(frag_spv) {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: clean up vertex shader module on failure.
                unsafe { self.device.destroy_shader_module(vert_module, None) };
                return Err(e);
            }
        };

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: `device` is valid.
        let desc_layout = unsafe { self.device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| format!("vkCreateDescriptorSetLayout(hw) failed: {e:?}"))?;

        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(20)];
        let set_layouts = [desc_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        // SAFETY: `device` and `desc_layout` are valid.
        let layout = unsafe { self.device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| format!("vkCreatePipelineLayout(hw) failed: {e:?}"))?;

        let attachments = [
            vk::AttachmentDescription::default()
                .format(vk::Format::R8G8B8A8_UNORM)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(ds_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::LOAD)
                .stencil_store_op(vk::AttachmentStoreOp::STORE)
                .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let ds_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&ds_ref)];
        let rp_info =
            vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpass);
        // SAFETY: `device` is valid.
        let render_pass = unsafe { self.device.create_render_pass(&rp_info, None) }
            .map_err(|e| format!("vkCreateRenderPass(hw) failed: {e:?}"))?;

        let mut set = GraphicsPipelineSet {
            desc_layout,
            layout,
            render_pass,
            vert_module,
            frag_module,
            pipelines: HashMap::new(),
        };
        // Pre-warm the 5 base pipelines (opaque + 4 PS1 semi-trans modes, depth/stencil off).
        for blend in 0..=4u8 {
            let key = HwPipelineKey { blend, depth: 0, stencil: 0 };
            let _ = self.get_or_create_hw_pipeline(&mut set, key)?;
        }
        Ok(set)
    }

    /// Look up or lazily compile the hardware graphics pipeline matching `key`.
    pub(crate) fn get_or_create_hw_pipeline(
        &self,
        set: &mut GraphicsPipelineSet,
        key: HwPipelineKey,
    ) -> Result<vk::Pipeline, String> {
        if let Some(&p) = set.pipelines.get(&key) {
            return Ok(p);
        }
        let entry = CString::new("main").expect("static cstr");
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(set.vert_module)
                .name(&entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(set.frag_module)
                .name(&entry),
        ];
        let v_bindings = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(40)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let v_attrs = [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(16),
            vk::VertexInputAttributeDescription::default()
                .location(2)
                .binding(0)
                .format(vk::Format::R32_SFLOAT)
                .offset(32),
            vk::VertexInputAttributeDescription::default()
                .location(3)
                .binding(0)
                .format(vk::Format::R32_UINT)
                .offset(36),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&v_bindings)
            .vertex_attribute_descriptions(&v_attrs);
        let input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state =
            vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);

        let (depth_test, depth_write, depth_op) = match key.depth {
            1 => (true, true, vk::CompareOp::GREATER_OR_EQUAL),
            2 => (true, false, vk::CompareOp::GREATER_OR_EQUAL),
            3 => (true, true, vk::CompareOp::ALWAYS),
            _ => (false, false, vk::CompareOp::ALWAYS),
        };
        let (stencil_test, stencil_pass) = match key.stencil {
            1 => (true, vk::StencilOp::KEEP),
            2 => (true, vk::StencilOp::INCREMENT_AND_CLAMP),
            _ => (false, vk::StencilOp::KEEP),
        };
        let stencil_op = vk::StencilOpState::default()
            .fail_op(vk::StencilOp::KEEP)
            .pass_op(stencil_pass)
            .depth_fail_op(vk::StencilOp::KEEP)
            .compare_op(vk::CompareOp::EQUAL)
            .compare_mask(1)
            .write_mask(1)
            .reference(0);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth_test)
            .depth_write_enable(depth_write)
            .depth_compare_op(depth_op)
            .stencil_test_enable(stencil_test)
            .front(stencil_op)
            .back(stencil_op);

        let (blend_att, blend_consts) = match key.blend {
            1 => (
                // Mode 0: 0.5*B + 0.5*F
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(true)
                    .src_color_blend_factor(vk::BlendFactor::CONSTANT_COLOR)
                    .dst_color_blend_factor(vk::BlendFactor::CONSTANT_COLOR)
                    .color_blend_op(vk::BlendOp::ADD)
                    .src_alpha_blend_factor(vk::BlendFactor::ONE)
                    .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                    .alpha_blend_op(vk::BlendOp::ADD)
                    .color_write_mask(vk::ColorComponentFlags::RGBA),
                [0.5f32, 0.5, 0.5, 1.0],
            ),
            2 => (
                // Mode 1: B + F
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(true)
                    .src_color_blend_factor(vk::BlendFactor::ONE)
                    .dst_color_blend_factor(vk::BlendFactor::ONE)
                    .color_blend_op(vk::BlendOp::ADD)
                    .src_alpha_blend_factor(vk::BlendFactor::ONE)
                    .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                    .alpha_blend_op(vk::BlendOp::ADD)
                    .color_write_mask(vk::ColorComponentFlags::RGBA),
                [0.0f32; 4],
            ),
            3 => (
                // Mode 2: B - F
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(true)
                    .src_color_blend_factor(vk::BlendFactor::ONE)
                    .dst_color_blend_factor(vk::BlendFactor::ONE)
                    .color_blend_op(vk::BlendOp::REVERSE_SUBTRACT)
                    .src_alpha_blend_factor(vk::BlendFactor::ONE)
                    .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                    .alpha_blend_op(vk::BlendOp::ADD)
                    .color_write_mask(vk::ColorComponentFlags::RGBA),
                [0.0f32; 4],
            ),
            4 => (
                // Mode 3: B + 0.25*F
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(true)
                    .src_color_blend_factor(vk::BlendFactor::CONSTANT_COLOR)
                    .dst_color_blend_factor(vk::BlendFactor::ONE)
                    .color_blend_op(vk::BlendOp::ADD)
                    .src_alpha_blend_factor(vk::BlendFactor::ONE)
                    .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                    .alpha_blend_op(vk::BlendOp::ADD)
                    .color_write_mask(vk::ColorComponentFlags::RGBA),
                [0.25f32, 0.25, 0.25, 1.0],
            ),
            _ => (
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(false)
                    .color_write_mask(vk::ColorComponentFlags::RGBA),
                [0.0f32; 4],
            ),
        };
        let blend_atts = [blend_att];
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(&blend_atts)
            .blend_constants(blend_consts);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let gp_info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_asm)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic)
            .layout(set.layout)
            .render_pass(set.render_pass)
            .subpass(0)];
        // SAFETY: all shader modules, layout, and render pass belong to `self.device`.
        let pipeline = unsafe {
            self.device.create_graphics_pipelines(vk::PipelineCache::null(), &gp_info, None)
        }
        .map_err(|(_, e)| format!("vkCreateGraphicsPipelines({key:?}) failed: {e:?}"))?[0];
        set.pipelines.insert(key, pipeline);
        Ok(pipeline)
    }

    /// Destroy all pipelines, modules, render pass, and layouts owned by `set`.
    pub(crate) fn destroy_hw_graphics_pipelines(&self, mut set: GraphicsPipelineSet) {
        // SAFETY: caller guarantees GPU is idle before destroying pipelines.
        unsafe {
            for (_, p) in set.pipelines.drain() {
                self.device.destroy_pipeline(p, None);
            }
            self.device.destroy_shader_module(set.vert_module, None);
            self.device.destroy_shader_module(set.frag_module, None);
            self.device.destroy_render_pass(set.render_pass, None);
            self.device.destroy_pipeline_layout(set.layout, None);
            self.device.destroy_descriptor_set_layout(set.desc_layout, None);
        }
    }

    /// Create the stencil-only fullscreen mask-init pass (copies `vram_hi.a >= 0.5` into stencil=1).
    pub(crate) fn create_mask_init_pipeline(
        &self,
        vert_spv: &[u8],
        frag_spv: &[u8],
        ds_format: vk::Format,
    ) -> Result<MaskInitPipeline, String> {
        let vert_module = self.create_shader_module(vert_spv)?;
        let frag_module = self.create_shader_module(frag_spv)?;

        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: `device` is valid.
        let desc_layout = unsafe { self.device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| format!("vkCreateDescriptorSetLayout(mask_init) failed: {e:?}"))?;

        let set_layouts = [desc_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        // SAFETY: `device` and `desc_layout` are valid.
        let layout = unsafe { self.device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| format!("vkCreatePipelineLayout(mask_init) failed: {e:?}"))?;

        let attachments = [vk::AttachmentDescription::default()
            .format(ds_format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::CLEAR)
            .stencil_store_op(vk::AttachmentStoreOp::STORE)
            .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)];
        let ds_ref = vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .depth_stencil_attachment(&ds_ref)];
        let rp_info =
            vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpass);
        // SAFETY: `device` is valid.
        let render_pass = unsafe { self.device.create_render_pass(&rp_info, None) }
            .map_err(|e| format!("vkCreateRenderPass(mask_init) failed: {e:?}"))?;

        let entry = CString::new("main").expect("static cstr");
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert_module)
                .name(&entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_module)
                .name(&entry),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state =
            vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let stencil_op = vk::StencilOpState::default()
            .fail_op(vk::StencilOp::KEEP)
            .pass_op(vk::StencilOp::REPLACE)
            .depth_fail_op(vk::StencilOp::KEEP)
            .compare_op(vk::CompareOp::ALWAYS)
            .compare_mask(1)
            .write_mask(1)
            .reference(1);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(false)
            .depth_write_enable(false)
            .stencil_test_enable(true)
            .front(stencil_op)
            .back(stencil_op);
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default();
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let gp_info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_asm)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .render_pass(render_pass)
            .subpass(0)];
        // SAFETY: all shader modules, layout, and render pass belong to `self.device`.
        let pipeline = unsafe {
            self.device.create_graphics_pipelines(vk::PipelineCache::null(), &gp_info, None)
        }
        .map_err(|(_, e)| format!("vkCreateGraphicsPipelines(mask_init) failed: {e:?}"))?[0];
        // SAFETY: shader modules are no longer needed after pipeline creation.
        unsafe {
            self.device.destroy_shader_module(vert_module, None);
            self.device.destroy_shader_module(frag_module, None);
        }
        Ok(MaskInitPipeline { desc_layout, layout, render_pass, pipeline })
    }

    /// Destroy a [`MaskInitPipeline`] and its owned render pass and layouts.
    pub(crate) fn destroy_mask_init_pipeline(&self, p: MaskInitPipeline) {
        // SAFETY: caller guarantees GPU is idle.
        unsafe {
            self.device.destroy_pipeline(p.pipeline, None);
            self.device.destroy_render_pass(p.render_pass, None);
            self.device.destroy_pipeline_layout(p.layout, None);
            self.device.destroy_descriptor_set_layout(p.desc_layout, None);
        }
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

    /// Allocate a descriptor set for `desc_layout` and bind mixed buffers / storage images.
    pub(crate) fn alloc_and_update_descriptor_set_mixed(
        &self,
        desc_layout: vk::DescriptorSetLayout,
        resources: &[DescResource<'_>],
    ) -> Result<vk::DescriptorSet, String> {
        let layouts = [desc_layout];
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.desc_pool)
            .set_layouts(&layouts);
        // SAFETY: `desc_pool` and `desc_layout` belong to `self.device`.
        let set = unsafe { self.device.allocate_descriptor_sets(&alloc) }
            .map_err(|e| format!("vkAllocateDescriptorSets failed: {e:?}"))?[0];
        self.update_descriptor_set_mixed(set, resources);
        Ok(set)
    }

    /// Rebind mixed storage buffers / storage images on an existing descriptor set (up to 8 bindings).
    pub(crate) fn update_descriptor_set_mixed(
        &self,
        set: vk::DescriptorSet,
        resources: &[DescResource<'_>],
    ) {
        assert!(resources.len() <= 8, "at most 8 descriptor bindings supported");
        let mut buf_infos = [vk::DescriptorBufferInfo::default(); 8];
        let mut img_infos = [vk::DescriptorImageInfo::default(); 8];
        for (i, r) in resources.iter().enumerate() {
            match *r {
                DescResource::Buffer(b) => {
                    buf_infos[i] = vk::DescriptorBufferInfo::default()
                        .buffer(b.handle)
                        .offset(0)
                        .range(b.size);
                }
                DescResource::StorageImage(img) => {
                    img_infos[i] = vk::DescriptorImageInfo::default()
                        .image_view(img.view)
                        .image_layout(vk::ImageLayout::GENERAL);
                }
            }
        }
        let mut writes = [vk::WriteDescriptorSet::default(); 8];
        for (i, (w, r)) in writes.iter_mut().zip(resources.iter()).enumerate() {
            *w = match *r {
                DescResource::Buffer(_) => vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(slice::from_ref(&buf_infos[i])),
                DescResource::StorageImage(_) => vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(slice::from_ref(&img_infos[i])),
            };
        }
        // SAFETY: `set` and all handles belong to `self.device` and GPU is idle for `set`.
        unsafe { self.device.update_descriptor_sets(&writes[..resources.len()], &[]) };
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
            let wait_stages = [vk::PipelineStageFlags::ALL_COMMANDS];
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
    /// Copies a part of tightly packed RGBA8 pixels, which starts at `offset`, for the system to show.
    #[cfg(any(target_os = "android", target_os = "macos"))]
    pub(crate) fn copy_to_picture(
        &self,
        ring: &forge_gpu_picture::Ring,
        target: &forge_gpu_picture::Target,
        src: vk::Buffer,
        offset: u64,
        stride: u32,
    ) {
        // SAFETY: `self.cmd` is being recorded, and `src` holds the part.
        unsafe { ring.copy_buffer(self.cmd, target, src, offset, stride) };
    }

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

    /// Full graphics+compute+transfer memory barrier.
    pub(crate) fn full_barrier(&self) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE,
            )
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        // SAFETY: `cmd` is in recording state.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
    }

    /// Transition an image layout with explicit stage and access masks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transition_image(
        &self,
        img: &Image2D,
        aspect: vk::ImageAspectFlags,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags,
        dst_stage: vk::PipelineStageFlags,
        src_access: vk::AccessFlags,
        dst_access: vk::AccessFlags,
    ) {
        let b = vk::ImageMemoryBarrier::default()
            .old_layout(old_layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img.handle)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            )
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);
        // SAFETY: `cmd` is in recording state and `img` belongs to `device`.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[b],
            );
        }
    }

    /// Copy full 2D color image `src` (in `TRANSFER_SRC_OPTIMAL`) to `dst` (`TRANSFER_DST_OPTIMAL`).
    pub(crate) fn copy_image_2d_rect(
        &self,
        src: &Image2D,
        dst: &Image2D,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) {
        let max_w = src.width.min(dst.width);
        let max_h = src.height.min(dst.height);
        if x >= max_w || y >= max_h || width == 0 || height == 0 {
            return;
        }
        let w = width.min(max_w - x);
        let h = height.min(max_h - y);
        let sub = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .mip_level(0)
            .base_array_layer(0)
            .layer_count(1);
        let offset = vk::Offset3D { x: x as i32, y: y as i32, z: 0 };
        let region = vk::ImageCopy::default()
            .src_subresource(sub)
            .src_offset(offset)
            .dst_subresource(sub)
            .dst_offset(offset)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 });
        // SAFETY: `cmd` is recording and both images are in transfer layouts.
        unsafe {
            self.device.cmd_copy_image(
                self.cmd,
                src.handle,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst.handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
    }

    /// Clear a depth/stencil image (in `TRANSFER_DST_OPTIMAL`) to `(depth, stencil)`.
    pub(crate) fn clear_depth_stencil_image(&self, img: &Image2D, depth: f32, stencil: u32) {
        let val = vk::ClearDepthStencilValue { depth, stencil };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
            .base_mip_level(0)
            .level_count(1)
            .base_array_layer(0)
            .layer_count(1);
        // SAFETY: `cmd` is recording and `img` is in `TRANSFER_DST_OPTIMAL`.
        unsafe {
            self.device.cmd_clear_depth_stencil_image(
                self.cmd,
                img.handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &val,
                &[range],
            );
        }
    }

    /// Inline command-buffer update for small buffers (<= 65,536 bytes, multiple of 4).
    pub(crate) fn update_buffer(&self, dst: &Buffer, dst_off: u64, data: &[u8]) {
        assert!(
            dst_off.is_multiple_of(4)
                && data.len().is_multiple_of(4)
                && data.len() <= 65_536
                && dst_off + (data.len() as u64) <= dst.size
        );
        // SAFETY: `cmd` is recording and range is aligned and bounds-checked.
        unsafe { self.device.cmd_update_buffer(self.cmd, dst.handle, dst_off, data) };
    }

    /// Begin a Vulkan graphics render pass over `[0..width, 0..height]`.
    pub(crate) fn begin_render_pass(
        &self,
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        width: u32,
        height: u32,
        clear_values: &[vk::ClearValue],
    ) {
        let info = vk::RenderPassBeginInfo::default()
            .render_pass(render_pass)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .clear_values(clear_values);
        // SAFETY: `cmd` is recording and `render_pass`/`framebuffer` belong to `device`.
        unsafe {
            self.device.cmd_begin_render_pass(self.cmd, &info, vk::SubpassContents::INLINE);
        }
    }

    /// End the active Vulkan graphics render pass.
    pub(crate) fn end_render_pass(&self) {
        // SAFETY: `cmd` has an active render pass begun via `begin_render_pass`.
        unsafe { self.device.cmd_end_render_pass(self.cmd) };
    }

    /// Bind a graphics pipeline, its descriptor set, and fragment push constants.
    pub(crate) fn bind_graphics(
        &self,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        desc_set: vk::DescriptorSet,
        push_words: &[u32],
    ) {
        let mut push_buf = [0u8; 64];
        let push_len = push_words.len() * 4;
        assert!(push_len <= push_buf.len(), "push constants exceed 64 bytes");
        for (chunk, &w) in push_buf[..push_len].as_chunks_mut::<4>().0.iter_mut().zip(push_words) {
            *chunk = w.to_ne_bytes();
        }
        // SAFETY: `cmd` is inside an active render pass and handles belong to `device`.
        unsafe {
            self.device.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            self.device.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &[desc_set],
                &[],
            );
            if push_len > 0 {
                self.device.cmd_push_constants(
                    self.cmd,
                    layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    &push_buf[..push_len],
                );
            }
        }
    }

    /// Push updated fragment push constants without rebinding pipeline or descriptor sets.
    pub(crate) fn push_fragment_constants(&self, layout: vk::PipelineLayout, push_words: &[u32]) {
        let mut push_buf = [0u8; 64];
        let push_len = push_words.len() * 4;
        assert!(push_len <= push_buf.len(), "push constants exceed 64 bytes");
        for (chunk, &w) in push_buf[..push_len].as_chunks_mut::<4>().0.iter_mut().zip(push_words) {
            *chunk = w.to_ne_bytes();
        }
        // SAFETY: `cmd` is recording and `layout` belongs to `device`.
        unsafe {
            self.device.cmd_push_constants(
                self.cmd,
                layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                &push_buf[..push_len],
            );
        }
    }

    /// Bind a single vertex buffer at binding 0.
    pub(crate) fn bind_vertex_buffer(&self, buf: &Buffer) {
        // SAFETY: `cmd` is recording and `buf` was created with `VERTEX_BUFFER` usage.
        unsafe { self.device.cmd_bind_vertex_buffers(self.cmd, 0, &[buf.handle], &[0]) };
    }

    /// Set dynamic viewport `(0, 0, vp_w, vp_h)` and dynamic scissor rect.
    pub(crate) fn set_viewport_scissor(
        &self,
        vp_w: u32,
        vp_h: u32,
        sc_x: i32,
        sc_y: i32,
        sc_w: u32,
        sc_h: u32,
    ) {
        let vp = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: vp_w as f32,
            height: vp_h as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let sc = [vk::Rect2D {
            offset: vk::Offset2D { x: sc_x.max(0), y: sc_y.max(0) },
            extent: vk::Extent2D { width: sc_w, height: sc_h },
        }];
        // SAFETY: `cmd` is recording.
        unsafe {
            self.device.cmd_set_viewport(self.cmd, 0, &vp);
            self.device.cmd_set_scissor(self.cmd, 0, &sc);
        }
    }

    /// Update only dynamic scissor rect inside an active render pass.
    pub(crate) fn set_scissor(&self, sc_x: i32, sc_y: i32, sc_w: u32, sc_h: u32) {
        let sc = [vk::Rect2D {
            offset: vk::Offset2D { x: sc_x.max(0), y: sc_y.max(0) },
            extent: vk::Extent2D { width: sc_w, height: sc_h },
        }];
        // SAFETY: `cmd` is recording.
        unsafe { self.device.cmd_set_scissor(self.cmd, 0, &sc) };
    }

    /// Issue a non-indexed hardware draw call.
    pub(crate) fn draw(&self, vertex_count: u32, first_vertex: u32) {
        // SAFETY: `cmd` is inside an active render pass with a bound graphics pipeline.
        unsafe { self.device.cmd_draw(self.cmd, vertex_count, 1, first_vertex, 0) };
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

    /// Copy `size` bytes between raw Vulkan buffer handles (caller guarantees bounds).
    pub(crate) fn copy_buffer_handles(&self, src: vk::Buffer, dst: vk::Buffer, size: u64) {
        let region = vk::BufferCopy::default().src_offset(0).dst_offset(0).size(size);
        // SAFETY: caller ensures both buffers are valid with at least `size` bytes and `cmd` is recording.
        unsafe { self.device.cmd_copy_buffer(self.cmd, src, dst, &[region]) };
    }

    /// Copy `rows` tightly packed rows (`src_stride` bytes each) into `dst` with row stride `dst_stride`.
    #[cfg(unix)]
    pub(crate) fn copy_buffer_strided(
        &self,
        src: vk::Buffer,
        dst: vk::Buffer,
        src_stride: u64,
        dst_stride: u64,
        rows: u32,
    ) {
        if rows == 0 || src_stride == 0 {
            return;
        }
        let regions: Vec<vk::BufferCopy> = (0..u64::from(rows))
            .map(|r| {
                vk::BufferCopy::default()
                    .src_offset(r * src_stride)
                    .dst_offset(r * dst_stride)
                    .size(src_stride)
            })
            .collect();
        // SAFETY: caller ensures both buffers fit all rows and `cmd` is recording.
        unsafe { self.device.cmd_copy_buffer(self.cmd, src, dst, &regions) };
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
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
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
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[b],
                &[],
            );
        }
    }
}
