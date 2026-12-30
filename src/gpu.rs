use crate::video::{H, Scanout, W};
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, sync_channel};
use wgpu::*;
struct Job {
    epoch: u64,
    pairs: Vec<u32>,
    params: [u32; 4],
    enhanced: Option<crate::raster::Image>,
}
pub struct Frame {
    pub pixels: Vec<u32>,
    pub width: usize,
    pub height: usize,
    pub adapter: String,
    epoch: u64,
}
pub struct Worker {
    pub raster: Receiver<crate::raster::Renderer>,
    tx: Option<SyncSender<Job>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pending: Option<Job>,
    submitted: Option<(std::sync::Arc<()>, [u32; 4])>,
    rx: Receiver<Result<Frame, String>>,
    epoch: u64,
}
impl Drop for Worker {
    fn drop(&mut self) {
        // Release both ends of the pipeline before waiting. A worker can
        // be blocked on a full result channel even after its last job.
        self.tx.take();
        while self.rx.recv().is_ok() {}
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
impl Worker {
    pub fn start(wii: bool) -> Self {
        let (tx, jobs) = sync_channel::<Job>(1);
        let (send, raster) = sync_channel(1);
        let (results, rx) = sync_channel(1);
        let thread = std::thread::spawn(move || {
            let mut gpu = match pollster::block_on(Output::open()) {
                Ok(g) => g,
                Err(e) => {
                    let _ = results.send(Err(e));
                    return;
                }
            };
            let _ = send.send(crate::raster::Renderer::create(
                &gpu.device,
                &gpu.queue,
                wii,
            ));
            for job in jobs {
                if results.send(gpu.draw(job)).is_err() {
                    break;
                }
            }
        });
        Self {
            tx: Some(tx),
            thread: Some(thread),
            raster,
            rx,
            epoch: 0,
            pending: None,
            submitted: None,
        }
    }
    pub fn invalidate(&mut self) {
        self.pending = None;
        self.submitted = None;
        self.epoch = self.epoch.wrapping_add(1)
    }
    pub fn send(
        &mut self,
        v: &Scanout,
        k: u32,
        flags: u32,
        previous: &[u32],
        enhanced: Option<crate::raster::Image>,
    ) {
        let params = [v.width as u32, v.height as u32, k, flags];
        // A VI field may repeat the very same enhanced XFB. Its YUV bytes
        // were already matched by scanout(). Keep polling the previous job
        // instead of reading back millions of identical pixels again.
        if let Some(image) = &enhanced
            && flags & 512 == 0
        {
            if let Some((id, last)) = &self.submitted
                && std::sync::Arc::ptr_eq(id, &image.capture)
                && *last == params
            {
                self.flush();
                return;
            }
            self.submitted = Some((image.capture.clone(), params))
        } else {
            self.submitted = None
        }
        let mut pairs = v.pairs.clone();
        if flags & 512 != 0 {
            pairs.extend_from_slice(previous)
        }
        self.pending = Some(Job {
            epoch: self.epoch,
            pairs,
            enhanced,
            params,
        });
        self.flush();
    }
    fn flush(&mut self) {
        if let Some(job) = self.pending.take()
            && let Err(std::sync::mpsc::TrySendError::Full(job)) =
                self.tx.as_ref().unwrap().try_send(job)
        {
            self.pending = Some(job)
        }
    }
    pub fn poll(&mut self) -> Result<Option<Frame>, String> {
        self.flush();
        let mut latest = None;
        loop {
            match self.rx.try_recv() {
                Ok(r) => {
                    let f = r?;
                    if f.epoch == self.epoch {
                        latest = Some(f)
                    }
                }
                Err(TryRecvError::Empty) => return Ok(latest),
                Err(TryRecvError::Disconnected) => return Err("GPU worker stopped".into()),
            }
        }
    }
}
struct Output {
    device: Device,
    queue: Queue,
    pipeline: ComputePipeline,
    group: BindGroup,
    params: Buffer,
    source: Buffer,
    dest: Buffer,
    staging: Buffer,
    capacity: u64,
    name: String,
}
impl Output {
    async fn open() -> Result<Self, String> {
        let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| e.to_string())?;
        let name = adapter.get_info().name;
        // Ask for the adapter's own limits so high presentation scales fit
        // the scanout and enhanced targets. A device that refuses them falls
        // back to default limits and the rasterizer clamps its enhanced scale.
        let limits = adapter.limits();
        let (device, queue) = match adapter
            .request_device(&DeviceDescriptor {
                required_limits: limits,
                ..Default::default()
            })
            .await
        {
            Ok(pair) => pair,
            Err(_) => adapter
                .request_device(&DeviceDescriptor::default())
                .await
                .map_err(|e| e.to_string())?,
        };
        let module = device.create_shader_module(include_wgsl!("scanout.wgsl"));
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("XFB scanout"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |size: usize, usage| {
            device.create_buffer(&BufferDescriptor {
                label: None,
                size: size as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let params = buffer(32, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let source = buffer(W * H * 4, BufferUsages::STORAGE | BufferUsages::COPY_DST);
        let capacity = (W * H * 64) as u64;
        let dest = buffer(
            capacity as usize,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let staging = buffer(
            capacity as usize,
            BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        );
        let group = Self::group(&device, &pipeline, &params, &source, &dest);
        Ok(Self {
            device,
            queue,
            pipeline,
            group,
            params,
            source,
            dest,
            staging,
            capacity,
            name,
        })
    }
    fn group(
        device: &Device,
        pipeline: &ComputePipeline,
        params: &Buffer,
        source: &Buffer,
        dest: &Buffer,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: source.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: dest.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: source.as_entire_binding(),
                },
            ],
        })
    }
    // Grow the scanout target on demand and report a clear error when the
    // adapter cannot hold a frame of this size.
    fn ensure(&mut self, bytes: u64) -> Result<(), String> {
        if bytes <= self.capacity {
            return Ok(());
        }
        let limits = self.device.limits();
        let binding = u64::from(limits.max_storage_buffer_binding_size);
        if bytes > binding || bytes > limits.max_buffer_size {
            return Err(format!(
                "Scanout frame of {bytes} bytes exceeds the adapter limits \
                 (storage binding {binding} bytes, buffer {} bytes)",
                limits.max_buffer_size
            ));
        }
        let buffer = |usage| {
            self.device.create_buffer(&BufferDescriptor {
                label: None,
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let dest = buffer(BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let staging = buffer(BufferUsages::COPY_DST | BufferUsages::MAP_READ);
        self.group = Self::group(
            &self.device,
            &self.pipeline,
            &self.params,
            &self.source,
            &dest,
        );
        self.dest = dest;
        self.staging = staging;
        self.capacity = bytes;
        Ok(())
    }
    fn draw(&mut self, job: Job) -> Result<Frame, String> {
        let [w, h, k, _] = job.params;
        let size = u64::from(w) * u64::from(h) * u64::from(k) * u64::from(k) * 4;
        self.ensure(size)?;
        if let Some(image) = &job.enhanced
            && image.buffer.size() > u64::from(self.device.limits().max_storage_buffer_binding_size)
        {
            return Err(format!(
                "Enhanced scanout image of {} bytes exceeds the adapter storage binding limit",
                image.buffer.size()
            ));
        }
        let mut params = [0u32; 8];
        params[..4].copy_from_slice(&job.params);
        let enhanced = job.enhanced.as_ref().map(|image| {
            params[4..].copy_from_slice(&image.rect);
            self.device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: self.params.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: self.source.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: self.dest.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: image.buffer.as_entire_binding(),
                    },
                ],
            })
        });
        self.queue
            .write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        self.queue
            .write_buffer(&self.source, 0, bytemuck::cast_slice(&job.pairs));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, enhanced.as_ref().unwrap_or(&self.group), &[]);
            pass.dispatch_workgroups((w * k).div_ceil(8), (h * k).div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&self.dest, 0, &self.staging, 0, size);
        let submission = self.queue.submit([encoder.finish()]);
        drop(job.enhanced);
        let slice = self.staging.slice(..size);
        let (done, rx) = sync_channel(1);
        slice.map_async(MapMode::Read, move |r| {
            let _ = done.send(r);
        });
        self.device
            .poll(PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|e| e.to_string())?;
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let pixels =
            bytemuck::cast_slice(&slice.get_mapped_range().map_err(|e| e.to_string())?).to_vec();
        self.staging.unmap();
        Ok(Frame {
            pixels,
            width: (w * k) as usize,
            height: (h * k) as usize,
            adapter: self.name.clone(),
            epoch: job.epoch,
        })
    }
}
// Keep concurrent native driver initialization out of adapter tests.
/// A device for tests that hold `ADAPTER_TEST`.
#[cfg(test)]
pub(crate) fn device() -> (Device, Queue) {
    let gpu = pollster::block_on(Output::open()).unwrap();
    (gpu.device, gpu.queue)
}
#[cfg(test)]
pub(crate) static ADAPTER_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[test]
#[ignore = "requires a GPU"]
fn gpu_matches_software() {
    let _guard = ADAPTER_TEST.lock().unwrap();
    let mut gpu = pollster::block_on(Output::open()).unwrap();
    let pairs: Vec<_> = (0..W * H / 2)
        .map(|i| (i as u32).wrapping_mul(0x91ce35eb))
        .collect();
    let reference: Vec<_> = pairs
        .iter()
        .copied()
        .flat_map(crate::video::convert)
        .collect();
    for k in 1..=crate::video::MAX_SCALE {
        let f = gpu
            .draw(Job {
                epoch: 0,
                enhanced: None,
                pairs: pairs.clone(),
                params: [W as u32, H as u32, k as u32, 1],
            })
            .unwrap();
        println!("{} {}x{} ({}x)", f.adapter, f.width, f.height, k);
        assert_eq!(f.pixels.len(), W * H * k as usize * k as usize);
        for (i, p) in reference.iter().enumerate() {
            assert_eq!(
                f.pixels[i / W * W * k as usize * k as usize + i % W * k as usize],
                *p
            )
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn all_filters_match_software() {
    let _guard = ADAPTER_TEST.lock().unwrap();
    let mut gpu = pollster::block_on(Output::open()).unwrap();
    let (w, h) = (34, 23);
    let pairs: Vec<_> = (0..w * h)
        .map(|p| (p as u32).wrapping_mul(0x61cd03e7))
        .collect();
    let (new, old) = pairs.split_at(w * h / 2);
    for mode in 0..5 {
        for k in 1..=crate::video::MAX_SCALE {
            let flags = (mode << 5)
                | 512
                | ((k & 1) << 8)
                | ((mode + k) & 1)
                | ((k - 1).min(3) << 2)
                | if k == 2 { 16 } else { 2 };
            let rgb = crate::present::filter(new, old, w, h, flags);
            let scaled = crate::present::resize(&rgb, w, h, k as usize, flags & 1 != 0);
            let frame = gpu
                .draw(Job {
                    epoch: 0,
                    enhanced: None,
                    pairs: pairs.clone(),
                    params: [w as u32, h as u32, k, flags],
                })
                .unwrap();
            assert_eq!(frame.pixels, scaled, "mode {mode} scale {k}");
        }
    }
}

// A host with its own wgpu device can sample this texture in its next
// submission. Only explicit screenshots ever map it back to the CPU.
pub(crate) struct Direct {
    device: Device,
    queue: Queue,
    params: Buffer,
    pairs: Buffer,
    pipeline: ComputePipeline,
    pub texture: Option<Texture>,
    pub generation: u64,
    last: Option<std::sync::Arc<()>>,
    config: [u32; 4],
}
impl Direct {
    pub fn new(device: &Device, queue: &Queue) -> Self {
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("GX host texture"),
            module: &device.create_shader_module(include_wgsl!("scanout.wgsl")),
            layout: None,
            entry_point: Some("direct"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |size, usage| {
            device.create_buffer(&BufferDescriptor {
                label: None,
                size,
                usage: usage | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
            params: buffer(32, BufferUsages::UNIFORM),
            pairs: buffer((W * H * 4) as u64, BufferUsages::STORAGE),
            texture: None,
            generation: 0,
            last: None,
            config: [0; 4],
        }
    }
    /// Largest presentation scale whose output texture fits this device.
    pub fn max_scale(&self, width: u32, height: u32) -> u32 {
        let limit = self.device.limits().max_texture_dimension_2d;
        (1..=crate::video::MAX_SCALE)
            .rev()
            .find(|&k| width * k <= limit && height * k <= limit)
            .unwrap_or(1)
    }
    pub fn draw(
        &mut self,
        v: &Scanout,
        k: u32,
        flags: u32,
        previous: &[u32],
        enhanced: Option<crate::raster::Image>,
    ) {
        let size = Extent3d {
            width: v.width as u32 * k,
            height: v.height as u32 * k,
            depth_or_array_layers: 1,
        };
        let config = [v.width as u32, v.height as u32, k, flags];
        if flags & 512 == 0
            && config == self.config
            && let (Some(a), Some(b)) = (&enhanced, &self.last)
            && std::sync::Arc::ptr_eq(&a.capture, b)
        {
            return;
        }
        self.config = config;
        self.last = enhanced.as_ref().map(|e| e.capture.clone());
        if self.texture.as_ref().is_none_or(|t| t.size() != size) {
            self.texture = Some(self.device.create_texture(&TextureDescriptor {
                label: Some("GX RGBA scanout"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                view_formats: &[],
                usage: TextureUsages::STORAGE_BINDING
                    | TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_SRC,
            }));
        }
        let view = self
            .texture
            .as_ref()
            .unwrap()
            .create_view(&Default::default());
        let mut params = [0; 8];
        params[..4].copy_from_slice(&config);
        if let Some(e) = &enhanced {
            params[4..].copy_from_slice(&e.rect);
        }
        self.queue
            .write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        if enhanced.is_none() {
            self.queue
                .write_buffer(&self.pairs, 0, bytemuck::cast_slice(&v.pairs));
        }
        if flags & 512 != 0 {
            self.queue.write_buffer(
                &self.pairs,
                (v.pairs.len() * 4) as u64,
                bytemuck::cast_slice(previous),
            );
        }
        let image = enhanced.as_ref().map_or(&self.pairs, |e| &*e.buffer);
        let group = self.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.params.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.pairs.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: image.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::TextureView(&view),
                },
            ],
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(size.width.div_ceil(8), size.height.div_ceil(8), 1);
        }
        self.queue.submit([encoder.finish()]);
        self.generation = self.generation.wrapping_add(1);
    }
    pub fn snapshot(&self) -> Result<(Vec<u32>, usize, usize), String> {
        let t = self.texture.as_ref().ok_or("No frame submitted")?;
        let (w, h) = (t.width(), t.height());
        let pitch = (w * 4).next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = self.device.create_buffer(&BufferDescriptor {
            label: None,
            size: u64::from(pitch * h),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            t.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &staging,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: None,
                },
            },
            t.size(),
        );
        let submission = self.queue.submit([encoder.finish()]);
        let (tx, rx) = sync_channel(1);
        let slice = staging.slice(..);
        slice.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|e| e.to_string())?;
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let mut pixels = Vec::with_capacity((w * h) as usize);
        {
            let data = slice.get_mapped_range().map_err(|e| e.to_string())?;
            for row in data.chunks_exact(pitch as usize) {
                pixels.extend(
                    row[..w as usize * 4]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&bytes| u32::from_be_bytes(bytes) >> 8),
                );
            }
        }
        staging.unmap();
        Ok((pixels, w as usize, h as usize))
    }
}

#[test]
#[ignore = "requires a GPU"]
fn direct_texture_matches_filtered_preview_after_resize() {
    let _guard = ADAPTER_TEST.lock().unwrap();
    let gpu = pollster::block_on(Output::open()).unwrap();
    let mut machine = crate::GameCube::new();
    machine.set_gpu_device(&gpu.device, &gpu.queue);
    for (width, height, scale) in [
        (34, 23, 4),
        (64, 32, 1),
        (82, 41, 3),
        (48, 27, 5),
        (34, 23, 6),
        (40, 21, 7),
        (34, 23, 8),
    ] {
        let video = &mut machine.state.video;
        video.width = width;
        video.height = height;
        video.pairs = (0..width * height / 2)
            .map(|p| (p as u32).wrapping_mul(0x61cd03e7))
            .collect();
        machine.set_scale(scale);
        machine.submit();
        let texture = machine.gpu_texture().unwrap();
        assert_eq!(texture.width(), width as u32 * scale);
        assert_eq!(texture.height(), height as u32 * scale);
        let mut direct = Direct::new(&gpu.device, &gpu.queue);
        let flags = 1 | 2 | 16 | 4;
        let v = &machine.state.video;
        direct.draw(v, scale, flags, &[], None);
        let filtered = crate::present::filter(&v.pairs, &[], width, height, flags);
        let expected = crate::present::resize(&filtered, width, height, scale as usize, true);
        assert_eq!(direct.snapshot().unwrap().0, expected);
    }
    machine.set_renderer_gpu(false);
    assert!(machine.gpu_texture().is_none());
}

#[test]
#[ignore = "requires a GPU"]
fn enlarged_picture_reads_the_format_of_its_copy() {
    let _guard = ADAPTER_TEST.lock().unwrap();
    let mut gpu = pollster::block_on(Output::open()).unwrap();
    let (w, h, k) = (32usize, 16, 2usize);
    let (width, rows) = (640 * k, 528 * k);
    let stored: Vec<u32> = (0..width * rows)
        .map(|i| (i as u32).wrapping_mul(0x9e3779b1))
        .collect();
    let buffer = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: stored.len() as u64 * 4,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(&stored));
    let buffer = std::sync::Arc::new(buffer);
    for view in [0, 64, 128] {
        let frame = gpu
            .draw(Job {
                epoch: 0,
                enhanced: Some(crate::raster::Image {
                    buffer: buffer.clone(),
                    capture: Default::default(),
                    rect: [0, 0, 256, view],
                }),
                pairs: vec![0; w * h / 2],
                params: [w as u32, h as u32, k as u32, 0],
            })
            .unwrap();
        for (i, &p) in frame.pixels.iter().enumerate() {
            let c = stored[i / (w * k) * width + i % (w * k)];
            assert_eq!(
                p,
                crate::material::efb_view(c, view) & 0xffffff,
                "{view} {i}"
            );
        }
    }
}
