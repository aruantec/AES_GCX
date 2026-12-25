//! Stream output: vertex programs that write to memory, run as compute programs.
//!
//! References: the public WUT header `include/gx2/draw.h` and the stream output registers
//! (VGT_STRMOUT) of the AMD Radeon R6xx/R7xx 3D Register Reference Guide.
//!
//! Assumptions:
//! - The vertices of a list follow each other for all instances. Other primitives are
//!   written as the points, lines or triangles they consist of.
//! - The size of a vertex in each buffer comes from the header of the program. The one of the
//!   buffer only counts without it: a title gives 1 there (Tekken Tag Tournament 2).
//! - A buffer without space for the next vertex ends the output to all buffers.
//! - The words are little endian like everything the GPU writes. Three titles read them
//!   back as vertices without a swap.
//!
//! The results reach the memory of the guest when a draw reads them, when the title waits
//! for the GPU, and at the latest with the end of the next picture.
use super::*;
use crate::wiiu::latte;
use std::sync::mpsc::{Receiver, channel};

const ALIGN: usize = 256;
/// Most vertices of an output.
const VERTICES_OUT: usize = 1 << 20;
const DATA: usize = 32 << 20;
/// streamOutStride of GX2VertexShader, in bytes.
const STRIDES: u32 = 0x114;

/// A vertex program that writes to memory.
pub(super) struct Unit {
    info: tr::StreamProgram,
    layout: w::BindGroupLayout,
    /// None for one that the host refuses.
    pipeline: OnceLock<Option<w::ComputePipeline>>,
}

/// Words of a buffer in the memory of the guest and their place in the results.
#[derive(Clone, Copy)]
struct Part {
    at: u32,
    len: u32,
    from: usize,
}
impl Part {
    fn meets(&self, at: u32, len: u32) -> bool {
        self.at < at.saturating_add(len) && at < self.at + self.len
    }
}

/// An output that the host does not have yet, with places in both buffers.
struct Job {
    unit: Arc<Unit>,
    groups: u32,
    uniform: usize,
    stream: usize,
    constants: [usize; 2],
    inputs: [usize; 2],
    outputs: [Option<[usize; 2]>; 4],
}

/// Outputs that the host works on.
struct Pending {
    picture: u64,
    parts: Vec<Part>,
    buffer: w::Buffer,
    id: w::SubmissionIndex,
    ready: Receiver<Result<(), w::BufferAsyncError>>,
}

#[derive(Default)]
pub(super) struct Streams {
    units: HashMap<(u64, u64), Result<Arc<Unit>, String>>,
    jobs: Vec<Job>,
    parts: Vec<Part>,
    /// Everything the jobs read, then everything they write.
    data: Vec<u8>,
    outputs: Vec<u8>,
    pending: VecDeque<Pending>,
}

fn append(to: &mut Vec<u8>, data: &[u8]) -> [usize; 2] {
    let at = to.len();
    to.extend_from_slice(data);
    to.resize((at + data.len().max(16)).next_multiple_of(ALIGN), 0);
    [at, data.len().max(16).next_multiple_of(16)]
}

impl Streams {
    pub fn reset(&mut self) {
        self.jobs.clear();
        self.parts.clear();
        self.data.clear();
        self.outputs.clear();
        self.pending.clear();
    }
    pub fn idle(&self) -> bool {
        self.jobs.is_empty() && self.pending.is_empty()
    }
    /// The place of an output to the same memory that did not start yet. The new one can
    /// go on with it.
    fn queued(&self, at: u32, len: u32) -> Option<usize> {
        let mut hits = self.parts.iter().filter(|p| p.meets(at, len));
        let part = hits.next()?;
        let same = (part.at, part.len) == (at, len) && hits.next().is_none();
        let started = self
            .pending
            .iter()
            .flat_map(|p| &p.parts)
            .any(|p| p.meets(at, len));
        (same && !started).then_some(part.from)
    }
    fn waits(&self, at: u32, len: u32) -> bool {
        let pending = self.pending.iter().flat_map(|p| &p.parts);
        len != 0 && self.parts.iter().chain(pending).any(|p| p.meets(at, len))
    }
}

impl Unit {
    pub fn new(
        device: &w::Device,
        shader: &latte::Shader,
        setup: &tr::Setup,
    ) -> Result<Self, String> {
        let info = tr::translate_stream(shader, setup)?;
        if !info.bindings.is_empty() {
            return Err("textures in a program with stream output".into());
        }
        let entry = |binding, ty| w::BindGroupLayoutEntry {
            binding,
            visibility: w::ShaderStages::COMPUTE,
            ty: w::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let read = w::BufferBindingType::Storage { read_only: true };
        let write = w::BufferBindingType::Storage { read_only: false };
        let mut entries = vec![
            entry(0, w::BufferBindingType::Uniform),
            entry(1, read),
            entry(2, read),
            entry(3, w::BufferBindingType::Uniform),
        ];
        entries.extend(
            (0..4)
                .filter(|i| info.buffers >> i & 1 != 0)
                .map(|i| entry(4 + i, write)),
        );
        let layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("Wii U stream output"),
            entries: &entries,
        });
        Ok(Self {
            info,
            layout,
            pipeline: OnceLock::new(),
        })
    }
    #[cfg(test)]
    pub fn ready(&self) -> bool {
        matches!(self.pipeline.get(), Some(Some(_)))
    }
    /// The pipeline, which another thread usually has built by the time it is needed.
    pub fn finish(&self, device: &w::Device) -> Option<&w::ComputePipeline> {
        let build = || timed(Time::Pipeline, || self.build(device));
        self.pipeline.get_or_init(build).as_ref()
    }
    fn build(&self, device: &w::Device) -> Option<w::ComputePipeline> {
        let scopes = [w::ErrorFilter::Internal, w::ErrorFilter::Validation]
            .map(|filter| device.push_error_scope(filter));
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Wii U stream output"),
            source: w::ShaderSource::Wgsl(self.info.wgsl.as_str().into()),
        });
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&self.layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: Some("Wii U stream output"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("stream"),
            compilation_options: Default::default(),
            cache: None,
        });
        let [internal, validation] = scopes;
        let errors = [validation, internal].map(|scope| pollster::block_on(scope.pop()));
        if let Some(e) = errors.into_iter().flatten().next() {
            let e = shaders::brief(&e.to_string());
            eprintln!("Wii U graphics, stream output: {e}");
            return None;
        }
        Some(pipeline)
    }
}

/// `count` vertices of a draw for a program without vertex buffers, instance by instance.
/// Every attribute is four words, behind the numbers of the vertex.
pub(super) fn pull(
    s: &State,
    d: &Drawing,
    inputs: &Inputs,
    ids: &[u32],
    count: usize,
    vectors: usize,
    m: &Memory,
) -> Result<Vec<[u32; 4]>, String> {
    let mut words = vec![[0u32; 4]; count * vectors];
    if count == 0 {
        return Ok(words);
    }
    let numbers = |n: usize| {
        (
            ids[n % ids.len()].wrapping_add(d.first),
            (n / ids.len()) as u32,
        )
    };
    for (n, vertex) in words.chunks_exact_mut(vectors).enumerate() {
        let (id, instance) = numbers(n);
        vertex[0] = [id, instance, 0, 0];
    }
    for g in &inputs.groups {
        let [size, stride, at] = s.attributes[g.slot];
        if at == 0 {
            continue;
        }
        let index = |n: usize| match numbers(n) {
            (id, _) if g.divisor == 0 => id,
            (_, instance) => d.first_instance.wrapping_add(instance / g.divisor),
        };
        let list: Vec<u32> = (0..count).map(index).collect();
        let (low, high) = list
            .iter()
            .fold((u32::MAX, 0), |(low, high), &i| (low.min(i), high.max(i)));
        // One view for all of them, since a title moves tens of thousands for a picture.
        let count = (high - low).saturating_add(1);
        let part = vertex::window(size, stride, g.extent, low, count);
        if part.have == 0 {
            continue;
        }
        let from = at.wrapping_add(low.wrapping_mul(stride));
        let data = vertex::padded(m.view(from, part.have as usize)?, part.need);
        for (e, a) in g.elements.iter().zip(&g.attributes) {
            let out = words.iter_mut().skip(1 + a.shader_location as usize);
            // Those behind the end of the buffer stay zero.
            let all = list.iter().zip(out.step_by(vectors));
            let all = all.filter(|(i, _)| **i - low < part.count);
            let all = all.map(|(i, out)| ((i - low) as usize * stride as usize, out));
            e.unpack_all(&data, all);
        }
    }
    Ok(words)
}

impl Front {
    /// Writes the vertices of a draw to the stream buffers, as far as they have space.
    pub(super) fn stream(
        &mut self,
        s: &mut State,
        d: &Drawing,
        m: &mut Memory,
    ) -> Result<(), String> {
        if s.vertex_shader == 0 || s.streams.iter().all(|&[size, at, _]| size == 0 || at == 0) {
            return Ok(());
        }
        let vertex = self.shaders.stage(m, s.vertex_shader, false)?;
        let inputs = self.shaders.inputs(m, s.fetch, &vertex)?;
        let key = (vertex.id, inputs.id);
        let unit = match self.streams.units.get(&key) {
            Some(unit) => unit.clone(),
            None => {
                let new = self.unit(&vertex, &inputs);
                self.streams.units.insert(key, new.clone());
                new
            }
        }?;
        let used = || (0..4).filter(|i| unit.info.buffers >> i & 1 != 0);
        let strides: [u32; 4] = std::array::from_fn(|i| {
            match m.word(s.vertex_shader.wrapping_add(STRIDES + 4 * i as u32)) {
                0 => s.streams[i][2],
                stride => stride,
            }
        });
        let streams: [[u32; 3]; 4] =
            std::array::from_fn(|i| [s.streams[i][0], s.streams[i][1], strides[i]]);
        // Vertices that fit in every buffer.
        let space = used()
            .map(|i| match streams[i] {
                [_, 0, _] | [_, _, 0] => 0,
                [size, _, stride] => size.saturating_sub(s.written[i]) / stride,
            })
            .min()
            .unwrap_or(0) as usize;
        if space == 0 {
            return Ok(());
        }
        let ids = self.stream_vertices(s, d, m)?;
        let count = (ids.len() * d.instances as usize).min(space);
        if count > VERTICES_OUT {
            return Err("oversized stream output".into());
        }
        if count == 0 {
            return Ok(());
        }

        if !self.streams.idle() {
            let low = ids.iter().min().copied().unwrap_or(0).wrapping_add(d.first);
            let high = ids.iter().max().copied().unwrap_or(0).wrapping_add(d.first);
            self.settle_inputs(s, d, &inputs, (low, high), m)?;
        }
        let blocks = unit.info.blocks;
        self.settle_blocks(s, 0, blocks, m)?;
        for i in used() {
            let [_, at, stride] = streams[i];
            let (at, len) = (at + s.written[i], count as u32 * stride);
            if self.streams.queued(at, len).is_none() {
                self.settle_range(m, at, len)?;
            }
        }
        if self.streams.data.len() > DATA || self.streams.outputs.len() > DATA {
            self.start_streams();
        }

        let words = pull(s, d, &inputs, &ids, count, unit.info.inputs as usize, m)?;

        let mut draw = tr::Draw {
            loops: [vertex.loops, [0; 32]],
            first_vertex: d.first,
            ..Default::default()
        };
        let mut constants = vec![0; 16];
        for block in (0..17).filter(|b| blocks >> b & 1 != 0) {
            let start = constants.len() as u32 / 16;
            if block == tr::UNIFORM_REGISTERS {
                let count = (s.extent[0] as usize).next_multiple_of(4).min(1024);
                constants.extend_from_slice(bytemuck::cast_slice(&s.registers[0][..count]));
            } else {
                let [size, at] = s.blocks[0][block];
                if size == 0 || at == 0 {
                    continue;
                }
                constants.extend_from_slice(m.view(at, size.min(1 << 16) as usize)?);
                constants.resize(constants.len().next_multiple_of(16), 0);
            }
            draw.ranges[0][block] = [start, constants.len() as u32 / 16 - start];
        }

        let mut stream = tr::Stream {
            vertices: count as u32,
            ..Default::default()
        };
        let mut outputs = [None; 4];
        for i in used() {
            let [_, at, stride] = streams[i];
            let part = (at + s.written[i], count as u32 * stride);
            stream.strides[i] = stride / 4;
            stream.ends[i] = part.1 / 4;
            s.written[i] += part.1;
            if let Some(from) = self.streams.queued(part.0, part.1) {
                outputs[i] = Some([from, part.1.next_multiple_of(16) as usize]);
                continue;
            }
            // What the program leaves out stays as it is.
            let old: Vec<u8> = m
                .view(part.0, part.1 as usize)?
                .chunks_exact(4)
                .flat_map(|c| [c[3], c[2], c[1], c[0]])
                .collect();
            let place = append(&mut self.streams.outputs, &old);
            outputs[i] = Some(place);
            self.streams.parts.push(Part {
                at: part.0,
                len: part.1,
                from: place[0],
            });
        }
        let uniform: Vec<u32> = draw.words().collect();
        let data = &mut self.streams.data;
        let mut uniform = bytemuck::cast_slice(&uniform).to_vec();
        uniform.resize(tr::Draw::SIZE, 0);
        let job = Job {
            groups: stream.groups(),
            uniform: append(data, &uniform)[0],
            stream: append(data, &stream.bytes())[0],
            constants: append(data, &constants),
            inputs: append(data, bytemuck::cast_slice(&words)),
            outputs,
            unit: unit.clone(),
        };
        self.streams.jobs.push(job);
        Ok(())
    }

    /// The numbers of the vertices as points, lines or triangles, for one instance.
    pub(super) fn stream_vertices(
        &mut self,
        s: &State,
        d: &Drawing,
        m: &Memory,
    ) -> Result<Vec<u32>, String> {
        if d.count > 1 << 22 || d.instances > 1 << 16 {
            return Err("oversized draw".into());
        }
        let (ids, restart) = match d.indices {
            None => ((0..d.count).collect(), None),
            Some((kind, at)) => {
                let bytes = vertex::index_bytes(kind);
                let restart = if bytes == 2 {
                    s.restart & 0xffff
                } else {
                    s.restart
                };
                let data = m.view(at, d.count as usize * bytes)?;
                (vertex::read_indices(kind, data), Some(restart))
            }
        };
        if vertex::plain(d.mode) && restart.is_none() {
            return Ok(ids);
        }
        vertex::shape(d.mode).ok_or_else(|| format!("primitive mode {}", d.mode))?;
        Ok(vertex::expand(d.mode, &ids, restart).0)
    }

    /// Gives the outputs so far to the host.
    fn start_streams(&mut self) {
        if self.streams.jobs.is_empty() {
            return;
        }
        let device = &self.device;
        let scope = device.push_error_scope(w::ErrorFilter::Validation);
        let buffer = |contents: &[u8], usage| {
            w::util::DeviceExt::create_buffer_init(
                device,
                &w::util::BufferInitDescriptor {
                    label: Some("Wii U stream output"),
                    contents,
                    usage,
                },
            )
        };
        use w::BufferUsages as U;
        let streams = &mut self.streams;
        let data = buffer(&streams.data, U::STORAGE | U::UNIFORM);
        let outputs = buffer(&streams.outputs, U::STORAGE | U::COPY_SRC);
        let result = device.create_buffer(&w::BufferDescriptor {
            label: Some("Wii U stream output"),
            size: streams.outputs.len() as u64,
            usage: U::COPY_DST | U::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        for job in streams.jobs.drain(..) {
            let Some(pipeline) = job.unit.finish(device) else {
                continue;
            };
            fn entry(
                binding: u32,
                buffer: &w::Buffer,
                [at, len]: [usize; 2],
            ) -> w::BindGroupEntry<'_> {
                w::BindGroupEntry {
                    binding,
                    resource: w::BindingResource::Buffer(w::BufferBinding {
                        buffer,
                        offset: at as u64,
                        size: std::num::NonZeroU64::new(len as u64),
                    }),
                }
            }
            let mut entries = vec![
                entry(0, &data, [job.uniform, tr::Draw::SIZE]),
                entry(1, &data, job.constants),
                entry(2, &data, job.inputs),
                entry(3, &data, [job.stream, tr::Stream::SIZE]),
            ];
            for (i, place) in job.outputs.iter().enumerate() {
                entries.extend(place.map(|place| entry(4 + i as u32, &outputs, place)));
            }
            let group = device.create_bind_group(&w::BindGroupDescriptor {
                label: None,
                layout: &job.unit.layout,
                entries: &entries,
            });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(job.groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&outputs, 0, &result, 0, streams.outputs.len() as u64);
        let id = self.host_queue.submit([encoder.finish()]);
        let (send, ready) = channel();
        result.slice(..).map_async(w::MapMode::Read, move |r| {
            let _ = send.send(r);
        });
        streams.pending.push_back(Pending {
            picture: self.images.picture,
            parts: std::mem::take(&mut streams.parts),
            buffer: result,
            id,
            ready,
        });
        streams.data.clear();
        streams.outputs.clear();
        if let Some(e) = pollster::block_on(scope.pop()) {
            eprintln!("Wii U graphics, stream output: {e}");
        }
    }

    /// Writes the outputs up to a picture to the memory of the guest.
    pub(super) fn settle_streams(&mut self, m: &mut Memory, until: u64) -> Result<(), String> {
        self.start_streams();
        while self
            .streams
            .pending
            .front()
            .is_some_and(|p| p.picture <= until)
        {
            let Some(p) = self.streams.pending.pop_front() else {
                break;
            };
            let _ = self.device.poll(w::PollType::Wait {
                submission_index: Some(p.id),
                timeout: None,
            });
            if !matches!(p.ready.recv(), Ok(Ok(()))) {
                return Err("no stream output from the GPU".into());
            }
            let data = p
                .buffer
                .slice(..)
                .get_mapped_range()
                .map_err(|e| e.to_string())?;
            for part in &p.parts {
                let words: &[u8] = &data[part.from..][..part.len as usize];
                m.put(part.at, words)?;
                m.marks.mark(part.at, words.len());
            }
        }
        Ok(())
    }
    pub(super) fn settle_range(&mut self, m: &mut Memory, at: u32, len: u32) -> Result<(), String> {
        if !self.streams.idle() && self.streams.waits(at, len) {
            self.settle_streams(m, u64::MAX)?;
        }
        Ok(())
    }
    /// The vertices of a draw, or everything if the range is not known.
    pub(super) fn settle_inputs(
        &mut self,
        s: &State,
        d: &Drawing,
        inputs: &Inputs,
        (low, high): (u32, u32),
        m: &mut Memory,
    ) -> Result<(), String> {
        for g in &inputs.groups {
            let [size, stride, at] = s.attributes[g.slot];
            let (first, last) = match g.divisor {
                0 => (low, high),
                n => (
                    d.first_instance,
                    d.first_instance.saturating_add((d.instances - 1) / n),
                ),
            };
            let start = first.saturating_mul(stride).min(size);
            let end = last
                .saturating_mul(stride)
                .saturating_add(g.extent)
                .min(size);
            if last >= first {
                self.settle_range(m, at.wrapping_add(start), end.saturating_sub(start))?;
            }
        }
        Ok(())
    }
    pub(super) fn settle_blocks(
        &mut self,
        s: &State,
        stage: usize,
        used: u32,
        m: &mut Memory,
    ) -> Result<(), String> {
        for block in (0..16).filter(|b| used >> b & 1 != 0) {
            let [size, at] = s.blocks[stage][block];
            self.settle_range(m, at, size)?;
        }
        Ok(())
    }
}
