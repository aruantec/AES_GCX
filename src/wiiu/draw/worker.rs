//! The thread that hands work to the host. The front describes a batch of passes, copies
//! and data, this thread encodes and submits it. Nothing here influences the guest.
use super::{Time, timed};
use crate::wiiu::texture::Description;
use std::{
    borrow::Cow,
    collections::HashSet,
    ops::Range,
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering::Relaxed},
        mpsc::{Receiver, Sender, SyncSender, channel, sync_channel},
    },
    thread::JoinHandle,
};
use wgpu as w;

/// Batches between both threads.
const AHEAD: usize = 4;
/// Bytes of each list that an empty batch keeps.
const KEEP: usize = 8 << 20;
/// Alignment of the parts of a buffer for uploads.
const ALIGN: usize = 512;
/// Uploads that another thread takes, and bytes that are enough for one.
pub(super) const GROUP: usize = 128;
pub(super) const GROUP_BYTES: usize = 4 << 20;
/// Buffers for copies between formats that are kept.
const CASTS: usize = 8;
/// Bytes of a buffer for uploads, unless a single one needs more.
const MOST: usize = 64 << 20;
/// Passes that are worth another thread.
const PASSES: usize = 48;
/// Space for one block of uniforms, a multiple of the alignment every host accepts.
pub(super) const UNIFORM_STRIDE: usize = 1024;
pub(super) const UNIFORM_SPACE: usize = UNIFORM_STRIDE * 4096;

pub(super) fn info(texture: &w::Texture, mip: u32, slice: u32) -> Spot {
    Spot {
        texture: texture.clone(),
        mip,
        slice,
        aspect: if texture.format().has_depth_aspect() {
            w::TextureAspect::DepthOnly
        } else {
            w::TextureAspect::All
        },
    }
}

/// One slice of one level of a texture.
#[derive(Clone)]
pub(super) struct Spot {
    pub texture: w::Texture,
    pub mip: u32,
    pub slice: u32,
    pub aspect: w::TextureAspect,
}
impl Spot {
    fn wgpu(&self) -> w::TexelCopyTextureInfo<'_> {
        w::TexelCopyTextureInfo {
            texture: &self.texture,
            mip_level: self.mip,
            origin: w::Origin3d {
                x: 0,
                y: 0,
                z: self.slice,
            },
            aspect: self.aspect,
        }
    }
    fn whole(&self) -> w::TexelCopyTextureInfo<'_> {
        w::TexelCopyTextureInfo {
            aspect: w::TextureAspect::All,
            ..self.wgpu()
        }
    }
}

pub(super) struct Upload {
    pub to: Spot,
    /// Texels, whole blocks for compressed formats.
    pub size: [u32; 2],
    pub row: u32,
    pub rows: u32,
    pub data: Vec<u8>,
    /// Level and slice of a surface if `data` still is as the title has it in memory.
    pub source: Option<(Description, u32, u32)>,
}
impl Upload {
    fn texels(&self) -> Cow<'_, [u8]> {
        let Some((desc, mip, slice)) = &self.source else {
            return (&self.data[..]).into();
        };
        // The front has checked the size.
        let data = timed(Time::Decode, || desc.decode_copy(&self.data, *mip, *slice));
        data.unwrap_or_default().into()
    }
}

pub(super) struct Attachment {
    pub view: w::TextureView,
    pub depth_slice: Option<u32>,
    pub resolve: Option<w::TextureView>,
    pub clear: Option<[f32; 4]>,
}
pub(super) struct DepthAttachment {
    pub view: w::TextureView,
    pub clear: Option<f32>,
    pub clear_stencil: Option<u32>,
    pub stencil: bool,
    pub read_only: bool,
}
pub(super) struct Pass {
    pub colors: Vec<Option<Attachment>>,
    pub depth: Option<DepthAttachment>,
    /// In the list of the batch.
    pub draws: Range<usize>,
}

pub(super) const NONE: u32 = u32::MAX;

/// A pipeline that another thread may still build.
pub(super) type Pipe = Arc<OnceLock<Option<w::RenderPipeline>>>;

#[derive(Clone)]
pub(super) struct Draw {
    /// The query that counts its samples or `NONE`.
    pub query: u32,
    /// In the list of the batch.
    pub pipeline: u32,
    /// In the list of the batch or `NONE`.
    pub groups: [u32; 3],
    /// Block of uniforms for group 0.
    pub uniform: Option<u32>,
    /// Offsets of the vertex buffers in the list of the batch.
    pub vertices: Range<usize>,
    pub indices: Option<u32>,
    pub count: u32,
    pub instances: Range<u32>,
    pub viewport: [f32; 6],
    pub scissor: [u32; 4],
    pub blend: [f32; 4],
    pub stencil: u32,
    /// Leave it out rather than wait for its pipeline.
    pub optional: bool,
}

pub(super) enum Command {
    Pass(Pass),
    Upload(Upload),
    Copy {
        from: Spot,
        to: Spot,
        size: w::Extent3d,
        /// Depth and stencil together.
        whole: bool,
    },
    /// An area of a color texture.
    Part {
        from: Spot,
        to: Spot,
        start: [u32; 2],
        to_start: [u32; 2],
        size: [u32; 2],
    },
    /// A copy between formats with blocks of the same size.
    Cast {
        from: Spot,
        to: Spot,
        from_size: [u32; 2],
        to_size: [u32; 2],
        row: u32,
        rows: u32,
    },
    /// Rows without padding.
    Read {
        from: Spot,
        size: [u32; 2],
        row: u32,
        rows: u32,
        reply: Sender<Contents>,
    },
}
/// What the host copies for the front. The front waits itself, so that this thread can go
/// on with the next batch.
pub(super) struct Contents {
    buffer: w::Buffer,
    id: w::SubmissionIndex,
    row: u32,
    rows: u32,
}
impl Contents {
    /// Waits for the copy and gives the rows without padding.
    pub fn wait(self, device: &w::Device) -> Vec<u8> {
        self.buffer.slice(..).map_async(w::MapMode::Read, |_| {});
        let _ = device.poll(w::PollType::Wait {
            submission_index: Some(self.id),
            timeout: None,
        });
        let mut out = Vec::with_capacity((self.row * self.rows) as usize);
        if let Ok(bytes) = self.buffer.slice(..).get_mapped_range() {
            for line in bytes.chunks_exact(self.row.next_multiple_of(256) as usize) {
                out.extend_from_slice(&line[..self.row as usize]);
            }
        }
        out
    }
}

#[derive(Default)]
pub(super) struct Batch {
    pub number: u64,
    /// For textures that nothing in this batch has used yet.
    pub early: Vec<Upload>,
    /// Places in the buffer for vertices and indices and their bytes in `data`.
    pub writes: Vec<(u32, Range<usize>)>,
    pub data: Vec<u8>,
    pub uniforms: Vec<u8>,
    pub constants: Vec<u8>,
    pub pipelines: Vec<Pipe>,
    pub groups: Vec<w::BindGroup>,
    pub draws: Vec<Draw>,
    pub offsets: Vec<u32>,
    pub commands: Vec<Command>,
    /// Used queries and where their results go.
    pub queries: u32,
    pub counts: Option<Sender<(w::Buffer, w::SubmissionIndex)>>,
    /// The end of a picture.
    pub swap: bool,
}
impl Batch {
    pub fn empty(&self) -> bool {
        self.commands.is_empty() && self.early.is_empty() && self.writes.is_empty() && !self.swap
    }
    fn clear(&mut self) {
        self.early.clear();
        self.writes.clear();
        for data in [&mut self.data, &mut self.uniforms, &mut self.constants] {
            data.clear();
            // Only the start of a scene needs that much.
            data.shrink_to(KEEP);
        }
        self.pipelines.clear();
        self.groups.clear();
        self.draws.clear();
        self.offsets.clear();
        self.commands.clear();
        self.queries = 0;
        self.counts = None;
        self.swap = false;
    }
}

enum Message {
    Batch(Box<Batch>),
    /// Uploads for the next batch.
    Uploads(Receiver<Option<w::CommandBuffer>>),
    /// The contents of a texture of four bytes for each texel.
    Read(w::Texture, Sender<Vec<u8>>),
}

/// Buffers that every batch uses from their start, but for the one with vertices, whose
/// contents stay.
#[derive(Clone)]
pub(super) struct Buffers {
    pub uniforms: w::Buffer,
    pub constants: w::Buffer,
    pub vertices: w::Buffer,
}

type Done = Arc<(Mutex<u64>, Condvar)>;

pub(super) struct Worker {
    send: Option<SyncSender<Message>>,
    empty: Mutex<Receiver<Box<Batch>>>,
    done: Done,
    lost: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    pub fn new(device: &w::Device, queue: &w::Queue, buffers: &Buffers) -> Self {
        let (send, receive) = sync_channel(AHEAD);
        let (give, empty) = channel();
        let done = Done::default();
        let lost = Arc::new(AtomicBool::new(false));
        let back = Back {
            device: device.clone(),
            queue: queue.clone(),
            buffers: buffers.clone(),
            done: done.clone(),
            lost: lost.clone(),
            errors: HashSet::new(),
            uploads: Vec::new(),
            pictures: Default::default(),
            queries: None,
            casts: Default::default(),
        };
        let thread = std::thread::Builder::new()
            .name("Wii U graphics".into())
            .spawn(move || back.run(receive, give))
            .ok();
        Self {
            send: Some(send),
            empty: Mutex::new(empty),
            done,
            lost,
            thread,
        }
    }
    /// The device of the host is gone.
    pub fn lost(&self) -> bool {
        self.lost.load(Relaxed)
    }
    /// Whether it is gone, also between two pictures.
    pub fn check(&self, device: &w::Device) -> bool {
        if !self.lost() && !alive(device) {
            self.lost.store(true, Relaxed);
        }
        self.lost()
    }
    /// Hands over a batch and returns an empty one.
    pub fn submit(&self, batch: Box<Batch>) -> Box<Batch> {
        self.send(Message::Batch(batch));
        let empty = self.empty.lock().unwrap_or_else(|e| e.into_inner());
        empty.try_recv().unwrap_or_default()
    }
    /// Hands over what comes in front of the next batch.
    pub fn upload(&self, ready: Receiver<Option<w::CommandBuffer>>) {
        self.send(Message::Uploads(ready));
    }
    fn send(&self, message: Message) {
        if let Some(send) = &self.send {
            let _ = send.send(message);
        }
    }
    pub fn read(&self, texture: &w::Texture) -> Vec<u8> {
        let (reply, result) = channel();
        self.send(Message::Read(texture.clone(), reply));
        result.recv().unwrap_or_default()
    }
    /// Waits until the host has got a batch.
    pub fn wait(&self, batch: u64) {
        let (done, signal) = &*self.done;
        let mut last = done.lock().unwrap_or_else(|e| e.into_inner());
        while *last < batch && self.thread.as_ref().is_some_and(|t| !t.is_finished()) {
            let time = std::time::Duration::from_millis(100);
            last = match signal.wait_timeout(last, time) {
                Ok((last, _)) => last,
                Err(e) => e.into_inner().0,
            };
        }
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.send = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Contents for the guest: the buffer, bytes of a row, rows and who waits for them.
type Reading<'a> = (w::Buffer, u32, u32, &'a Sender<Contents>);

struct Back {
    device: w::Device,
    queue: w::Queue,
    buffers: Buffers,
    done: Done,
    lost: Arc<AtomicBool>,
    errors: HashSet<String>,
    /// Commands in front of the next batch.
    uploads: Vec<w::CommandBuffer>,
    /// The last submissions with the end of a picture.
    pictures: std::collections::VecDeque<w::SubmissionIndex>,
    /// Every batch uses these again.
    queries: Option<w::QuerySet>,
    casts: Mutex<Vec<w::Buffer>>,
}

/// A buffer for copies between formats. Titles make the same copies for each picture, and memory
/// for a new buffer took the host half of the time of a picture.
pub(super) fn between(device: &w::Device, kept: &Mutex<Vec<w::Buffer>>, size: u64) -> w::Buffer {
    let mut kept = kept.lock().unwrap_or_else(|e| e.into_inner());
    let buffer = match kept.iter().position(|b| b.size() == size) {
        Some(i) => kept.remove(i),
        None => device.create_buffer(&w::BufferDescriptor {
            label: Some("Wii U copy"),
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::COPY_SRC,
            size,
            mapped_at_creation: false,
        }),
    };
    if kept.len() >= CASTS {
        kept.remove(0);
    }
    // The last one used is at the end.
    kept.push(buffer.clone());
    buffer
}
impl Back {
    fn run(mut self, receive: Receiver<Message>, give: Sender<Box<Batch>>) {
        while let Ok(message) = receive.recv() {
            match message {
                Message::Batch(mut batch) => {
                    if !self.lost.load(Relaxed) && batch.swap && !alive(&self.device) {
                        self.lost.store(true, Relaxed);
                    }
                    let scope = self.device.push_error_scope(w::ErrorFilter::Validation);
                    for draw in batch.draws.iter().filter(|d| !d.optional) {
                        let pipe = &batch.pipelines[draw.pipeline as usize];
                        if pipe.get().is_none() {
                            timed(Time::Stall, || pipe.wait());
                        }
                    }
                    if !self.lost.load(Relaxed) {
                        timed(Time::Submit, || self.batch(&batch));
                    }
                    if let Some(e) = pollster::block_on(scope.pop()) {
                        self.report(e.to_string());
                    }
                    let (done, signal) = &*self.done;
                    *done.lock().unwrap_or_else(|e| e.into_inner()) = batch.number;
                    signal.notify_all();
                    batch.clear();
                    let _ = give.send(batch);
                }
                Message::Uploads(ready) => {
                    let new = timed(Time::Stall, || ready.recv());
                    self.uploads.extend(new.ok().flatten());
                }
                Message::Read(texture, reply) => {
                    let (width, height) = (texture.width(), texture.height());
                    let mut encoder = self.device.create_command_encoder(&Default::default());
                    let size = [width, height];
                    let row = width * 4;
                    let buffer = self.read(&mut encoder, &info(&texture, 0, 0), size, row, height);
                    let contents = Contents {
                        buffer,
                        id: self.queue.submit([encoder.finish()]),
                        row,
                        rows: height,
                    };
                    let _ = reply.send(contents.wait(&self.device));
                }
            }
        }
    }
    fn report(&mut self, text: String) {
        if self.errors.len() < 32 && self.errors.insert(text.clone()) {
            eprintln!("Wii U graphics, host error: {text}");
        }
    }
    fn read(
        &self,
        encoder: &mut w::CommandEncoder,
        from: &Spot,
        size: [u32; 2],
        row: u32,
        rows: u32,
    ) -> w::Buffer {
        let pitch = row.next_multiple_of(256);
        let buffer = self.device.create_buffer(&w::BufferDescriptor {
            label: None,
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
            size: u64::from(pitch) * u64::from(rows),
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(from.wgpu(), layout(&buffer, pitch, rows), extent(size));
        buffer
    }

    fn batch(&mut self, batch: &Batch) {
        if !batch.uniforms.is_empty() {
            self.queue
                .write_buffer(&self.buffers.uniforms, 0, &batch.uniforms);
        }
        if !batch.constants.is_empty() {
            self.queue
                .write_buffer(&self.buffers.constants, 0, &batch.constants);
        }
        if batch.queries != 0 && self.queries.is_none() {
            let set = w::QuerySetDescriptor {
                label: Some("Wii U queries"),
                ty: w::QueryType::Occlusion,
                count: super::queries::PARTS,
            };
            self.queries = Some(self.device.create_query_set(&set));
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        vertices(
            &self.device,
            &mut encoder,
            &self.buffers.vertices,
            &batch.data,
            &batch.writes,
        );
        self.uploads.extend(uploads(&self.device, &batch.early));
        let passes = |c: &&Command| matches!(c, Command::Pass(_));
        let passes = batch.commands.iter().filter(passes).count();
        let threads = (passes / PASSES).clamp(1, 6);
        let mut parts = batch
            .commands
            .chunks(batch.commands.len().div_ceil(threads).max(1));
        let first = parts.next().unwrap_or_default();
        let this = &*self;
        // Hosts take long to begin a pass, and maps for lighting need hundreds.
        let done = std::thread::scope(|scope| {
            let others: Vec<_> = parts
                .map(|part| {
                    scope.spawn(|| {
                        let scope = this.device.push_error_scope(w::ErrorFilter::Validation);
                        let encoder = this.device.create_command_encoder(&Default::default());
                        let done = this.encode(encoder, batch, part);
                        (done, pollster::block_on(scope.pop()))
                    })
                })
                .collect();
            let mut done = vec![(this.encode(encoder, batch, first), None)];
            done.extend(others.into_iter().filter_map(|o| o.join().ok()));
            done
        });
        let mut reads = Vec::new();
        for ((commands, more), error) in done {
            self.uploads.push(commands);
            reads.extend(more);
            if let Some(e) = error {
                self.report(e.to_string());
            }
        }
        let counts = self.queries.as_ref().filter(|_| batch.queries != 0);
        let counts = counts.map(|set| {
            let size = u64::from(batch.queries) * 8;
            let buffer = |usage| {
                self.device.create_buffer(&w::BufferDescriptor {
                    label: Some("Wii U queries"),
                    size,
                    usage: usage | w::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            let all = buffer(w::BufferUsages::QUERY_RESOLVE | w::BufferUsages::COPY_SRC);
            let read = buffer(w::BufferUsages::MAP_READ);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.resolve_query_set(set, 0..batch.queries, &all, 0);
            encoder.copy_buffer_to_buffer(&all, 0, &read, 0, size);
            self.uploads.push(encoder.finish());
            read
        });
        let id = self.queue.submit(self.uploads.drain(..));
        if let (Some(buffer), Some(send)) = (counts, &batch.counts) {
            let _ = send.send((buffer, id.clone()));
        }
        for (buffer, row, rows, reply) in reads {
            let _ = reply.send(Contents {
                buffer,
                id: id.clone(),
                row,
                rows,
            });
        }
        if batch.swap {
            // Never more than two pictures ahead of the host.
            self.pictures.push_back(id);
            if self.pictures.len() > 2 {
                let _ = self.device.poll(w::PollType::Wait {
                    submission_index: self.pictures.pop_front(),
                    timeout: None,
                });
            }
        }
    }

    fn encode<'a>(
        &self,
        mut encoder: w::CommandEncoder,
        batch: &Batch,
        commands: &'a [Command],
    ) -> (w::CommandBuffer, Vec<Reading<'a>>) {
        let mut reads = Vec::new();
        for command in commands {
            match command {
                Command::Pass(pass) => self.pass(&mut encoder, batch, pass),
                Command::Upload(u) => upload(&self.device, &mut encoder, std::slice::from_ref(u)),
                Command::Copy {
                    from,
                    to,
                    size,
                    whole,
                } => {
                    let (from, to) = if *whole {
                        (from.whole(), to.whole())
                    } else {
                        (from.wgpu(), to.wgpu())
                    };
                    encoder.copy_texture_to_texture(from, to, *size);
                }
                Command::Part {
                    from,
                    to,
                    start,
                    to_start,
                    size,
                } => {
                    let place = |spot: &'_ Spot, [x, y]: [u32; 2]| w::Origin3d {
                        x,
                        y,
                        z: spot.slice,
                    };
                    let from = w::TexelCopyTextureInfo {
                        origin: place(from, *start),
                        ..from.wgpu()
                    };
                    let to = w::TexelCopyTextureInfo {
                        origin: place(to, *to_start),
                        ..to.wgpu()
                    };
                    encoder.copy_texture_to_texture(from, to, extent(*size));
                }
                Command::Cast {
                    from,
                    to,
                    from_size,
                    to_size,
                    row,
                    rows,
                } => {
                    let pitch = row.next_multiple_of(256);
                    let size = u64::from(pitch) * u64::from(*rows);
                    let buffer = between(&self.device, &self.casts, size);
                    let place = || layout(&buffer, pitch, *rows);
                    encoder.copy_texture_to_buffer(from.wgpu(), place(), extent(*from_size));
                    encoder.copy_buffer_to_texture(place(), to.wgpu(), extent(*to_size));
                }
                Command::Read {
                    from,
                    size,
                    row,
                    rows,
                    reply,
                } => reads.push((
                    self.read(&mut encoder, from, *size, *row, *rows),
                    *row,
                    *rows,
                    reply,
                )),
            }
        }
        (encoder.finish(), reads)
    }

    fn pass(&self, encoder: &mut w::CommandEncoder, batch: &Batch, p: &Pass) {
        let colors: Vec<_> = p
            .colors
            .iter()
            .map(|c| {
                c.as_ref().map(|c| w::RenderPassColorAttachment {
                    view: &c.view,
                    depth_slice: c.depth_slice,
                    resolve_target: c.resolve.as_ref(),
                    ops: w::Operations {
                        load: c.clear.map_or(w::LoadOp::Load, |c| {
                            let [r, g, b, a] = c.map(f64::from);
                            w::LoadOp::Clear(w::Color { r, g, b, a })
                        }),
                        store: w::StoreOp::Store,
                    },
                })
            })
            .collect();
        let depth = p
            .depth
            .as_ref()
            .map(|d| w::RenderPassDepthStencilAttachment {
                view: &d.view,
                depth_ops: (!d.read_only).then(|| w::Operations {
                    load: d.clear.map_or(w::LoadOp::Load, w::LoadOp::Clear),
                    store: w::StoreOp::Store,
                }),
                stencil_ops: (d.stencil && !d.read_only).then(|| w::Operations {
                    load: d.clear_stencil.map_or(w::LoadOp::Load, w::LoadOp::Clear),
                    store: w::StoreOp::Store,
                }),
            });
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            color_attachments: &colors,
            depth_stencil_attachment: depth,
            occlusion_query_set: self.queries.as_ref().filter(|_| batch.queries != 0),
            ..Default::default()
        });
        let mut last: Option<&Draw> = None;
        let mut buffers = [u32::MAX; 32];
        let mut indexed = false;
        let mut query = NONE;
        for draw in &batch.draws[p.draws.clone()] {
            if draw.query != query {
                if query != NONE {
                    pass.end_occlusion_query();
                }
                query = draw.query;
                if query != NONE {
                    pass.begin_occlusion_query(query);
                }
            }
            let pipe = &batch.pipelines[draw.pipeline as usize];
            let pipe = if draw.optional {
                pipe.get()
            } else {
                Some(pipe.wait())
            };
            let Some(Some(pipeline)) = pipe else {
                continue;
            };
            let group = |i: usize| batch.groups.get(draw.groups[i] as usize);
            let same = |f: fn(&Draw, &Draw) -> bool| last.is_some_and(|last| f(last, draw));
            if !same(|a, b| a.pipeline == b.pipeline) {
                pass.set_pipeline(pipeline);
            }
            if !same(|a, b| a.uniform == b.uniform && a.groups[0] == b.groups[0]) {
                let offset = draw.uniform.map(|u| u * UNIFORM_STRIDE as u32);
                pass.set_bind_group(0, group(0), offset.as_slice());
            }
            if !same(|a, b| a.groups[1] == b.groups[1]) && draw.groups[1] != NONE {
                pass.set_bind_group(1, group(1), &[]);
            }
            if !same(|a, b| a.groups[2] == b.groups[2]) && draw.groups[2] != NONE {
                pass.set_bind_group(2, group(2), &[]);
            }
            if !same(|a, b| a.viewport.map(f32::to_bits) == b.viewport.map(f32::to_bits)) {
                let [x, y, width, height, near, far] = draw.viewport;
                pass.set_viewport(x, y, width, height, near, far);
            }
            if !same(|a, b| a.scissor == b.scissor) {
                let [x, y, width, height] = draw.scissor;
                pass.set_scissor_rect(x, y, width, height);
            }
            if !same(|a, b| a.blend.map(f32::to_bits) == b.blend.map(f32::to_bits)) {
                let [r, g, b, a] = draw.blend.map(f64::from);
                pass.set_blend_constant(w::Color { r, g, b, a });
            }
            if !same(|a, b| a.stencil == b.stencil) {
                pass.set_stencil_reference(draw.stencil);
            }
            let offsets = &batch.offsets[draw.vertices.clone()];
            for (slot, (&at, bound)) in offsets.iter().zip(&mut buffers).enumerate() {
                if at != *bound {
                    *bound = at;
                    let from = self.buffers.vertices.slice(u64::from(at)..);
                    pass.set_vertex_buffer(slot as u32, from);
                }
            }
            if let Some(at) = draw.indices {
                if !indexed {
                    let all = self.buffers.vertices.slice(..);
                    pass.set_index_buffer(all, w::IndexFormat::Uint32);
                    indexed = true;
                }
                let first = at / 4;
                pass.draw_indexed(first..first + draw.count, 0, draw.instances.clone());
            } else {
                pass.draw(0..draw.count, draw.instances.clone());
            }
            last = Some(draw);
        }
        if query != NONE {
            pass.end_occlusion_query();
        }
    }
}

/// A lost device does not report errors, but it has no memory to give.
fn alive(device: &w::Device) -> bool {
    staging(device, ALIGN, |_| {}).is_some()
}

/// A buffer for uploads that `fill` writes to.
fn staging(
    device: &w::Device,
    size: usize,
    fill: impl FnOnce(&mut w::BufferViewMut),
) -> Option<w::Buffer> {
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: Some("Wii U upload"),
        size: size as u64,
        usage: w::BufferUsages::MAP_WRITE | w::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    fill(&mut buffer.slice(..).get_mapped_range_mut().ok()?);
    buffer.unmap();
    Some(buffer)
}

/// Copies to textures, on any thread.
pub(super) fn uploads(device: &w::Device, list: &[Upload]) -> Option<w::CommandBuffer> {
    if list.is_empty() {
        return None;
    }
    commands(device, |encoder| upload(device, encoder, list))
}
/// Work that comes in front of a batch.
pub(super) fn commands(
    device: &w::Device,
    fill: impl FnOnce(&mut w::CommandEncoder),
) -> Option<w::CommandBuffer> {
    let scope = device.push_error_scope(w::ErrorFilter::Validation);
    let mut encoder = device.create_command_encoder(&Default::default());
    fill(&mut encoder);
    let done = encoder.finish();
    let error = pollster::block_on(scope.pop());
    if let Some(e) = &error {
        eprintln!("Wii U graphics, upload: {e}");
    }
    error.is_none().then_some(done)
}
/// Copies new vertices and indices to their places.
pub(super) fn vertices(
    device: &w::Device,
    encoder: &mut w::CommandEncoder,
    to: &w::Buffer,
    data: &[u8],
    writes: &[(u32, Range<usize>)],
) {
    if data.is_empty() {
        return;
    }
    let fill = |to: &mut w::BufferViewMut| to.slice(..data.len()).copy_from_slice(data);
    let Some(buffer) = staging(device, data.len().next_multiple_of(ALIGN), fill) else {
        return;
    };
    for (at, range) in writes {
        let (from, len) = (range.start as u64, range.len() as u64);
        encoder.copy_buffer_to_buffer(&buffer, from, to, u64::from(*at), len);
    }
}
/// All of them go through one buffer, since a host takes long to make hundreds.
fn upload(device: &w::Device, encoder: &mut w::CommandEncoder, list: &[Upload]) {
    let pitch = |u: &Upload| u.row.next_multiple_of(256) as usize;
    let size = |u: &Upload| (pitch(u) * u.rows as usize).next_multiple_of(ALIGN);
    // A buffer has a limit, and large textures come in groups as well.
    if list.len() > 1 && list.iter().map(size).sum::<usize>() > MOST {
        let (first, second) = list.split_at(list.len() / 2);
        upload(device, encoder, first);
        return upload(device, encoder, second);
    }
    let fill = |to: &mut w::BufferViewMut| {
        let mut at = 0;
        for u in list {
            let texels = u.texels();
            let lines = texels.chunks_exact(u.row as usize);
            for (i, line) in lines.take(u.rows as usize).enumerate() {
                let at = at + i * pitch(u);
                to.slice(at..at + line.len()).copy_from_slice(line);
            }
            at += size(u);
        }
    };
    let Some(buffer) = staging(device, list.iter().map(size).sum(), fill) else {
        return;
    };
    let mut at = 0;
    for u in list {
        let mut from = layout(&buffer, pitch(u) as u32, u.rows);
        from.layout.offset = at as u64;
        encoder.copy_buffer_to_texture(from, u.to.wgpu(), extent(u.size));
        at += size(u);
    }
}

fn extent([width, height]: [u32; 2]) -> w::Extent3d {
    w::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}
fn layout(buffer: &w::Buffer, pitch: u32, rows: u32) -> w::TexelCopyBufferInfo<'_> {
    w::TexelCopyBufferInfo {
        buffer,
        layout: w::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(pitch),
            rows_per_image: Some(rows),
        },
    }
}
