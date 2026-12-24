//! Zero-copy Vulkan-to-OpenGL external-memory buffer ring for `forge-app`'s
//! `Screen::share` / `Screen::shared` presentation path on Unix.

use std::os::fd::{AsRawFd, OwnedFd, RawFd};

use ash::vk;

use crate::vulkan::{Buffer, ComputePipeline, DescResource, Image2D, VkContext};

/// Number of buffers in the ring: GPU writes one while the front end displays another,
/// and the third is ready for the next frame.
const RING_SLOTS: usize = 3;

/// Exported buffer + semaphores handed once to the front end (`forge-app::screen::SharedBuffer`).
#[derive(Debug)]
pub struct SharedBufferExport {
    /// Unique buffer id referenced by [`SharedFrame::id`].
    pub id: u32,
    /// Dedicated device memory exported as an opaque FD (`VK_KHR_external_memory_fd`).
    pub memory: OwnedFd,
    /// Allocation size in bytes (`glImportMemoryFdEXT`).
    pub allocation: u64,
    /// Buffer size in bytes (`glBufferStorageMemEXT`).
    pub size: u64,
    /// Dedicated allocation flag (`GL_DEDICATED_MEMORY_OBJECT_EXT`).
    pub dedicated: bool,
    /// Signaled by Vulkan when the frame in this buffer is ready to display.
    pub ready: OwnedFd,
    /// Signaled by the front end when it is done displaying this buffer.
    pub released: OwnedFd,
}

/// Picture coordinates inside a previously exported [`SharedBufferExport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedFrame {
    /// Buffer id matching [`SharedBufferExport::id`].
    pub id: u32,
    /// Output width and height in pixels.
    pub size: (u32, u32),
    /// Byte offset of the first row inside the buffer (always 0).
    pub offset: u64,
    /// Row stride in bytes (`width * 4`).
    pub stride: u32,
}

/// Output of one zero-copy Vulkan presentation step.
#[derive(Debug)]
pub struct SharedPresent {
    /// Non-empty when buffers were freshly created or resized: the front end must import
    /// these via `Screen::share` before calling `Screen::shared(frame)`.
    pub new_buffers: Vec<SharedBufferExport>,
    /// The frame just rendered into one of the shared buffers.
    pub frame: SharedFrame,
}

/// Linear RGBA8 picture exported as a Linux DRM PRIME DMA-BUF (`DRM_FORMAT_ABGR8888`,
/// `DRM_FORMAT_MOD_LINEAR`) for zero-copy headless streaming hosts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmabufFrame {
    /// Monotonic non-zero ring slot id (unique across reallocations).
    pub id: u64,
    /// Borrowed Linux DMA-BUF file descriptor valid until the host releases `id` or resizes.
    pub fd: RawFd,
    /// Output width and height in pixels.
    pub size: (u32, u32),
    /// Byte offset of row 0 inside the DMA-BUF (always 0 before overscan crop).
    pub offset: u64,
    /// Row stride in bytes (aligned to 256 bytes for VA-API / NVENC).
    pub stride: u32,
}

struct DmabufSlot {
    id: u64,
    buffer: Buffer,
    fd: OwnedFd,
    display_set: vk::DescriptorSet,
    post2_set: vk::DescriptorSet,
    deint_set: vk::DescriptorSet,
}

#[derive(Clone, Copy)]
pub(crate) struct StartedDmabuf {
    pub(crate) ring_idx: usize,
    pub(crate) frame_idx: usize,
    pub(crate) id: u64,
    pub(crate) size: (u32, u32),
    pub(crate) stride: u32,
}

pub(crate) struct DmabufTarget {
    slots: Vec<DmabufSlot>,
    capacity_bytes: u64,
    next_id: u64,
    cursor: usize,
    started: Option<StartedDmabuf>,
}

impl DmabufTarget {
    pub(crate) fn new() -> Self {
        Self { slots: Vec::new(), capacity_bytes: 0, next_id: 1, cursor: 0, started: None }
    }

    pub(crate) fn destroy_all(&mut self, vk: &VkContext) {
        self.started = None;
        if !self.slots.is_empty() {
            vk.wait_idle();
            for slot in self.slots.drain(..) {
                vk.free_descriptor_set(slot.display_set);
                vk.free_descriptor_set(slot.post2_set);
                vk.free_descriptor_set(slot.deint_set);
                vk.destroy_buffer(slot.buffer);
            }
        }
        self.capacity_bytes = 0;
        self.cursor = 0;
    }

    pub(crate) fn needs_realloc(&self, needed_bytes: u64) -> bool {
        let aligned = needed_bytes.next_multiple_of(4096);
        self.slots.len() < RING_SLOTS || self.capacity_bytes < aligned
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_capacity(
        &mut self,
        vk: &VkContext,
        needed_bytes: u64,
        display_pipe: &ComputePipeline,
        post2_pipe: &ComputePipeline,
        deint_pipe: &ComputePipeline,
        vram_1x: &Buffer,
        vram_hi: &Image2D,
        post_tmp_a: &Buffer,
        deint_hist: &Buffer,
        deint_prev: &Buffer,
    ) -> Result<(), String> {
        let aligned = needed_bytes.next_multiple_of(4096);
        if self.slots.len() >= RING_SLOTS && self.capacity_bytes >= aligned {
            return Ok(());
        }
        self.destroy_all(vk);
        for _ in 0..RING_SLOTS {
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1).max(1);
            let (buffer, fd) = vk.create_dmabuf_buffer(aligned)?;
            let display_set = vk.alloc_and_update_descriptor_set_mixed(
                display_pipe.desc_layout,
                &[
                    DescResource::Buffer(vram_1x),
                    DescResource::StorageImage(vram_hi),
                    DescResource::Buffer(&buffer),
                ],
            )?;
            let post2_set =
                vk.alloc_and_update_descriptor_set(post2_pipe, &[post_tmp_a, &buffer])?;
            let deint_set = vk.alloc_and_update_descriptor_set(
                deint_pipe,
                &[post_tmp_a, &buffer, deint_hist, deint_prev],
            )?;
            self.slots.push(DmabufSlot { id, buffer, fd, display_set, post2_set, deint_set });
        }
        self.capacity_bytes = aligned;
        self.cursor = 0;
        Ok(())
    }

    pub(crate) fn next_slot_id(&self) -> u64 {
        self.slots[self.cursor].id
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn next_slot(
        &mut self,
    ) -> (usize, u64, vk::Buffer, u64, vk::DescriptorSet, vk::DescriptorSet, vk::DescriptorSet)
    {
        let idx = self.cursor;
        self.cursor = (self.cursor + 1) % self.slots.len();
        let slot = &self.slots[idx];
        (
            idx,
            slot.id,
            slot.buffer.handle,
            slot.buffer.size,
            slot.display_set,
            slot.post2_set,
            slot.deint_set,
        )
    }

    pub(crate) fn take_started(&mut self) -> Option<StartedDmabuf> {
        self.started.take()
    }

    pub(crate) fn set_started(&mut self, started: StartedDmabuf) {
        self.started = Some(started);
    }

    pub(crate) fn fd_at(&self, ring_idx: usize) -> RawFd {
        self.slots[ring_idx].fd.as_raw_fd()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rebind_sources(
        &self,
        vk: &VkContext,
        vram_1x: &Buffer,
        vram_hi: &Image2D,
        post_tmp_a: &Buffer,
        deint_hist: &Buffer,
        deint_prev: &Buffer,
    ) {
        for slot in &self.slots {
            vk.update_descriptor_set_mixed(
                slot.display_set,
                &[
                    DescResource::Buffer(vram_1x),
                    DescResource::StorageImage(vram_hi),
                    DescResource::Buffer(&slot.buffer),
                ],
            );
            vk.update_descriptor_set(slot.post2_set, &[post_tmp_a, &slot.buffer]);
            vk.update_descriptor_set(
                slot.deint_set,
                &[post_tmp_a, &slot.buffer, deint_hist, deint_prev],
            );
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotState {
    Fresh,
    Shown,
}

struct SharedSlot {
    id: u32,
    buffer: Buffer,
    ready_sem: vk::Semaphore,
    released_sem: vk::Semaphore,
    display_set: vk::DescriptorSet,
    post2_set: vk::DescriptorSet,
    deint_set: vk::DescriptorSet,
    state: SlotState,
}

pub(crate) struct SharedRing {
    slots: Vec<SharedSlot>,
    capacity_bytes: u64,
    next_id: u32,
    cursor: usize,
}

impl SharedRing {
    pub(crate) fn new() -> Self {
        Self { slots: Vec::new(), capacity_bytes: 0, next_id: 1, cursor: 0 }
    }

    pub(crate) fn destroy_all(&mut self, vk: &VkContext) {
        if self.slots.is_empty() {
            return;
        }
        vk.wait_idle();
        for slot in self.slots.drain(..) {
            vk.free_descriptor_set(slot.display_set);
            vk.free_descriptor_set(slot.post2_set);
            vk.free_descriptor_set(slot.deint_set);
            vk.destroy_semaphore(slot.ready_sem);
            vk.destroy_semaphore(slot.released_sem);
            vk.destroy_buffer(slot.buffer);
        }
        self.capacity_bytes = 0;
        self.cursor = 0;
    }

    pub(crate) fn needs_realloc(&self, needed_bytes: u64) -> bool {
        let aligned = needed_bytes.next_multiple_of(4096);
        self.slots.is_empty() || self.capacity_bytes < aligned
    }

    /// Ensure the ring has 3 exportable buffers of at least `needed_bytes`, returning
    /// any newly created exports for `Screen::share`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_capacity(
        &mut self,
        vk: &VkContext,
        needed_bytes: u64,
        display_pipe: &ComputePipeline,
        post2_pipe: &ComputePipeline,
        deint_pipe: &ComputePipeline,
        vram_1x: &Buffer,
        vram_hi: &Image2D,
        post_tmp_a: &Buffer,
        deint_hist: &Buffer,
        deint_prev: &Buffer,
    ) -> Result<Vec<SharedBufferExport>, String> {
        let aligned = needed_bytes.next_multiple_of(4096);
        if !self.slots.is_empty() && self.capacity_bytes >= aligned {
            return Ok(Vec::new());
        }
        self.destroy_all(vk);

        let mut exports = Vec::with_capacity(RING_SLOTS);
        for _ in 0..RING_SLOTS {
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1).max(1);
            let (buffer, handles) = vk.create_exportable_buffer(aligned)?;
            let display_set = vk.alloc_and_update_descriptor_set_mixed(
                display_pipe.desc_layout,
                &[
                    DescResource::Buffer(vram_1x),
                    DescResource::StorageImage(vram_hi),
                    DescResource::Buffer(&buffer),
                ],
            )?;
            let post2_set =
                vk.alloc_and_update_descriptor_set(post2_pipe, &[post_tmp_a, &buffer])?;
            let deint_set = vk.alloc_and_update_descriptor_set(
                deint_pipe,
                &[post_tmp_a, &buffer, deint_hist, deint_prev],
            )?;

            exports.push(SharedBufferExport {
                id,
                memory: handles.memory_fd,
                allocation: buffer.allocation_size,
                size: buffer.size,
                dedicated: buffer.dedicated,
                ready: handles.ready_fd,
                released: handles.released_fd,
            });
            self.slots.push(SharedSlot {
                id,
                buffer,
                ready_sem: handles.ready_sem,
                released_sem: handles.released_sem,
                display_set,
                post2_set,
                deint_set,
                state: SlotState::Fresh,
            });
        }
        self.capacity_bytes = aligned;
        self.cursor = 0;
        Ok(exports)
    }

    /// Refresh descriptor sets after `vram_hi`, `post_tmp_a`, or deinterlace history buffers resize.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rebind_sources(
        &self,
        vk: &VkContext,
        vram_1x: &Buffer,
        vram_hi: &Image2D,
        post_tmp_a: &Buffer,
        deint_hist: &Buffer,
        deint_prev: &Buffer,
    ) {
        for slot in &self.slots {
            vk.update_descriptor_set_mixed(
                slot.display_set,
                &[
                    DescResource::Buffer(vram_1x),
                    DescResource::StorageImage(vram_hi),
                    DescResource::Buffer(&slot.buffer),
                ],
            );
            vk.update_descriptor_set(slot.post2_set, &[post_tmp_a, &slot.buffer]);
            vk.update_descriptor_set(
                slot.deint_set,
                &[post_tmp_a, &slot.buffer, deint_hist, deint_prev],
            );
        }
    }

    /// Pick the next ring slot and return copyable handles for recording.
    #[allow(clippy::type_complexity)]
    pub(crate) fn next_slot(
        &mut self,
    ) -> (
        u32,
        vk::Buffer,
        u64,
        vk::DescriptorSet,
        vk::DescriptorSet,
        vk::DescriptorSet,
        Option<vk::Semaphore>,
        vk::Semaphore,
        bool,
    ) {
        let idx = self.cursor;
        self.cursor = (self.cursor + 1) % self.slots.len();
        let slot = &mut self.slots[idx];
        let needs_acquire = slot.state == SlotState::Shown;
        let wait_sem = if needs_acquire { Some(slot.released_sem) } else { None };
        slot.state = SlotState::Shown;
        (
            slot.id,
            slot.buffer.handle,
            slot.buffer.size,
            slot.display_set,
            slot.post2_set,
            slot.deint_set,
            wait_sem,
            slot.ready_sem,
            needs_acquire,
        )
    }
}
