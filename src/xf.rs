//! XF jobs share the rasterizer's command stream. The host retains conservative
//! triangle bins and the clipper. No result is mapped to host memory.
use wgpu::*;
const CAP: usize = 4 * 1024 * 1024;
const SNAPSHOT: usize = 264 + 104 + 264 + 128 + 84;
const LIGHT_REGS: [(usize, usize); 3] = [(0x400, 0x468), (0x600, 0x680), (0x1000, 0x1012)];
fn changes_light(base: usize, count: usize) -> bool {
    LIGHT_REGS
        .iter()
        .any(|&(first, end)| base < end && base + count > first)
}
#[test]
fn lighting_state_tracks_overlapping_xf_writes() {
    for (first, end) in LIGHT_REGS {
        assert!(!changes_light(first - 4, 4));
        assert!(changes_light(first - 4, 5));
        assert!(changes_light(end - 1, 2));
        assert!(!changes_light(end, 1));
    }
    assert!(!changes_light(0, 264));
    assert!(!changes_light(0x101a, 8));
}

pub(crate) struct Transform {
    pub lighting_only: bool,
    pipeline: ComputePipeline,
    group: BindGroup,
    buffer: Buffer,
    data: Vec<u32>,
    jobs: Vec<[u32; 4]>,
    state: Option<u32>,
    generation: u32,
    pub total: u64,
}
impl Transform {
    pub fn new(device: &Device, scene: &Buffer, lighting_only: bool) -> Self {
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("GX vertex transforms"),
            layout: None,
            module: &device.create_shader_module(include_wgsl!("xf.wgsl")),
            entry_point: Some(if lighting_only { "lighting" } else { "main" }),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("GX input and matrix snapshots"),
            size: (CAP * 4) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: scene.as_entire_binding(),
                },
            ],
        });
        Self {
            lighting_only,
            pipeline,
            group,
            buffer,
            data: vec![0; 2],
            jobs: Vec::new(),
            state: None,
            generation: 1,
            total: 0,
        }
    }
    pub fn reset(&mut self) {
        self.data.truncate(2);
        self.jobs.clear();
        self.generation = self.generation.wrapping_add(1).max(1);
        self.invalidate();
    }
    pub fn written(&mut self, base: usize, count: usize) {
        // The lighting path receives eye space coordinates directly.
        if self.state.is_some() && (!self.lighting_only || changes_light(base, count)) {
            self.invalidate();
        }
    }
    fn invalidate(&mut self) {
        self.state = None;
    }
    pub fn has_room(&self) -> bool {
        self.data.len() + SNAPSHOT + 3 * 18 + 4 * (self.jobs.len() + 1) <= CAP
    }
    pub fn vertex(&mut self, xf: &[u32], token: &mut u64, pack: impl FnOnce() -> [u32; 17]) -> u32 {
        if (*token >> 32) as u32 == self.generation {
            return *token as u32;
        }
        let state = *self.state.get_or_insert_with(|| {
            let at = self.data.len() as u32;
            for (base, len) in [
                (0, 264),
                (0x400, 104),
                (0x500, 264),
                (0x600, 128),
                (0x1000, 84),
            ] {
                self.data.extend_from_slice(&xf[base..base + len]);
            }
            debug_assert_eq!(self.data.len() - at as usize, SNAPSHOT);
            at
        });
        let ptr = self.data.len() as u32;
        self.data.push(state);
        self.data.extend(pack());
        *token = u64::from(self.generation) << 32 | u64::from(ptr);
        ptr
    }
    // The clipping path has already produced the eye-space position.
    // Upload only lighting state and attributes for surviving endpoints.
    pub fn light_vertex(
        &mut self,
        xf: &[u32],
        token: &mut u64,
        eye: [f32; 3],
        normal: [f32; 3],
        matrix: u32,
        color: [f32; 4],
    ) -> u32 {
        if (*token >> 32) as u32 == self.generation {
            return *token as u32;
        }
        let state = *self.state.get_or_insert_with(|| {
            let at = self.data.len() as u32;
            for (first, end) in LIGHT_REGS {
                self.data.extend_from_slice(&xf[first..end]);
            }
            at
        });
        let ptr = self.data.len() as u32;
        // CAP fits in 22 bits. Only the low five matrix bits select a
        // normal matrix. FIFO vertex colors are already byte components.
        self.data.push(state | (matrix & 31) << 24);
        self.data.extend(eye.map(f32::to_bits));
        self.data.extend(normal.map(f32::to_bits));
        self.data.push(u32::from_be_bytes(color.map(|x| x as u8)));
        *token = u64::from(self.generation) << 32 | u64::from(ptr);
        ptr
    }
    pub fn triangle(&mut self, dst: u32, [a, b, c]: [u32; 3]) {
        self.jobs.push([dst, a, b, c]);
    }
    /// Take the queued work, leaving `spare` for the next batch.
    pub fn batch(&mut self, mut spare: Vec<u32>) -> Option<Batch> {
        if self.jobs.is_empty() {
            return None;
        }
        self.data[0] = self.data.len() as u32;
        self.data[1] = self.jobs.len() as u32 * 3;
        self.data.extend_from_slice(self.jobs.as_flattened());
        self.total += self.jobs.len() as u64;
        spare.clear();
        spare.resize(2, 0);
        self.jobs.clear();
        // Nothing may refer to the old list any more.
        self.generation = self.generation.wrapping_add(1).max(1);
        self.invalidate();
        Some(Batch {
            pipeline: self.pipeline.clone(),
            group: self.group.clone(),
            buffer: self.buffer.clone(),
            data: std::mem::replace(&mut self.data, spare),
        })
    }
}
/// Transforms of one batch, ready for submission from any thread.
pub(crate) struct Batch {
    pipeline: ComputePipeline,
    group: BindGroup,
    buffer: Buffer,
    pub data: Vec<u32>,
}
impl Batch {
    pub fn encode(&self, queue: &Queue, encoder: &mut CommandEncoder) {
        queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&self.data));
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(self.data[1].div_ceil(64), 1, 1);
    }
}
