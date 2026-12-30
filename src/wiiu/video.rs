//! Calls of the graphics library: state, display lists, scan buffers and time.
//!
//! References: the public WUT headers `include/gx2/*.h` and `include/coreinit/screen.h`,
//! https://github.com/devkitPro/wut (v1.9.2)
//!
//! Assumptions:
//! - Work is finished as soon as it is submitted as far as programs can tell, so the
//!   retired time stamp is the submitted one.
//! - Occlusion queries report that something was visible. Exact counts would come from
//!   the host at a time that changes from run to run.
//! - Scale and gamma of the scan buffers are kept, but do not change the picture.
//! - The copy to a scan buffer converts between the formats like a draw. So a linear color
//!   buffer gets the sRGB curve when the scan buffer has an sRGB format.
use super::{
    gx2::{self, Call, State, Surf},
    memory::{BLOCK, WINDOWS},
    ops::Op,
    texture::{Description, Format, Kind},
    tiles::Plane,
    *,
};

// Not part of the emulation of draws. The host can present a picture in memory via
// a scaled GPU texture without transferring the enlarged image back to RAM.
#[cfg(feature = "host-gpu")]
pub mod gpu {
    use wgpu::*;
    pub struct Scanout {
        device: Device,
        queue: Queue,
        pipeline: ComputePipeline,
        target: Option<(Texture, BindGroup, Buffer, u32)>,
    }
    impl Scanout {
        pub fn new(device: &Device, queue: &Queue) -> Self {
            let module = device.create_shader_module(ShaderModuleDescriptor {
                label: Some("Wii U screen"),
                source: ShaderSource::Wgsl(
                    r#"
@group(0) @binding(0) var<storage, read> pixels:array<u32>;
@group(0) @binding(1) var out_tex:texture_storage_2d<rgba8unorm,write>;
@group(0) @binding(2) var<uniform> size:vec4<u32>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
 if any(id.xy>=textureDimensions(out_tex)){return;}
 let p=id.xy/size.z;
 let c=pixels[p.y*size.x+p.x];
 textureStore(out_tex,id.xy,vec4<f32>(vec3<f32>(vec3<u32>((c>>16u)&255u,(c>>8u)&255u,c&255u))/255.,1.));
}
"#
                    .into(),
                ),
            });
            let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("Wii U scanout"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            Self {
                device: device.clone(),
                queue: queue.clone(),
                pipeline,
                target: None,
            }
        }
        pub fn max_scale(&self, w: usize, h: usize) -> u32 {
            ((self.device.limits().max_texture_dimension_2d as usize / w.max(h).max(1)).min(8))
                as u32
        }
        pub fn present(
            &mut self,
            (pixels, w, h): (&[u32], usize, usize),
            scale: u32,
        ) -> Option<&Texture> {
            use wgpu::util::DeviceExt;
            if w == 0
                || h == 0
                || w.checked_mul(h)? != pixels.len()
                || scale == 0
                || scale > self.max_scale(w, h)
                || pixels.len() * 4 > self.device.limits().max_storage_buffer_binding_size as usize
            {
                return None;
            }
            let width = w as u32 * scale;
            let height = h as u32 * scale;
            if self.target.as_ref().is_none_or(|(t, _, _, k)| {
                t.width() != width || t.height() != height || *k != scale
            }) {
                let texture = self.device.create_texture(&TextureDescriptor {
                    label: Some("Wii U output"),
                    size: Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsages::STORAGE_BINDING
                        | TextureUsages::COPY_SRC
                        | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                let src = self.device.create_buffer(&BufferDescriptor {
                    label: None,
                    size: (pixels.len() * 4) as u64,
                    usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let size = self.device.create_buffer_init(&util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(&[w as u32, h as u32, scale, 0]),
                    usage: BufferUsages::UNIFORM,
                });
                let group = self.device.create_bind_group(&BindGroupDescriptor {
                    label: None,
                    layout: &self.pipeline.get_bind_group_layout(0),
                    entries: &[
                        BindGroupEntry {
                            binding: 0,
                            resource: src.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::TextureView(
                                &texture.create_view(&Default::default()),
                            ),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: size.as_entire_binding(),
                        },
                    ],
                });
                self.target = Some((texture, group, src, scale));
            }
            let (texture, group, src, _) = self.target.as_ref()?;
            self.queue
                .write_buffer(src, 0, bytemuck::cast_slice(pixels));
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
            }
            self.queue.submit([encoder.finish()]);
            Some(texture)
        }
    }
}

/// Copies of tiled pictures for programs that want them as rows, if there is no space for
/// a window. Free addresses in front of the code of the application.
const APERTURES: (u32, u32) = (0x0110_0000, 0x0200_0000);
/// Offsets in GX2ContextState. The list restores the state of the context.
const CONTEXT_LIST_SIZE: u32 = 0x9804;
const CONTEXT_LIST: u32 = 0x9e00;
const CONTEXT_SIZE: usize = 0xa100;
/// Space for GX2SurfaceFormat structures that only this module sees.
pub(super) const SCRATCH: u32 = 0x0100_7000;

#[derive(Serialize, Deserialize)]
struct Aperture {
    surface: Vec<u8>,
    level: u32,
    slice: u32,
    at: u32,
    len: u32,
}
impl Aperture {
    /// The surface and the bytes of a row. Rows have the pitch of the level like the
    /// tiled ones.
    fn plane(&self) -> Result<(Plane, usize), String> {
        let word = |at: u32| {
            let at = at as usize;
            u32::from_be_bytes(self.surface[at..at + 4].try_into().unwrap())
        };
        if self.surface.len() != 0x74 {
            return Err("invalid linear window".into());
        }
        let image = tiles::Image::parse(word);
        let plane = image.plane(self.level, self.slice)?;
        let size = image.surface.level(self.level)?;
        let pitch = if self.level == 0 {
            word(0x3c)
        } else {
            size.pitch
        };
        Ok((plane, pitch as usize * plane.bytes))
    }
    fn live(&self) -> bool {
        self.at >= WINDOWS.0
    }
}

/// The work of a draw call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Drawing {
    pub mode: u32,
    /// Kind (see `gx2::encode`) and address of the indices.
    pub indices: Option<(u32, u32)>,
    pub count: u32,
    /// First vertex, or the number added to every index.
    pub first: u32,
    pub instances: u32,
    pub first_instance: u32,
}

// OSScreen TV and GamePad use separate double buffers.
#[derive(Default, Serialize, Deserialize)]
pub(super) struct Video {
    #[cfg(feature = "host-gpu")]
    #[serde(skip)]
    pub(super) host: draw::Host,
    /// Reasons for skipped work that were reported.
    #[serde(skip)]
    reported: std::collections::BTreeSet<String>,
    pub(super) tv_buffer: u32,
    tv_format: u32,
    /// Requested and shown pictures.
    swaps: u32,
    flips: u32,
    /// Fields for each picture and since the last one.
    interval: u32,
    waited: u32,
    last_flip: u64,
    last_vsync: u64,
    /// Function and argument by kind of event.
    events: BTreeMap<u32, (u32, u32)>,
    /// Kinds of events of the work of this call. Empty between calls.
    #[serde(skip)]
    pub(super) raised: Vec<u32>,
    recorders: BTreeMap<u32, renderer::Recorder>,
    pub(super) state: Box<State>,
    /// States of the contexts that are not selected.
    contexts: BTreeMap<u32, Box<State>>,
    context: u32,
    /// Time of the last work.
    stamp: u64,
    apertures: BTreeMap<u32, Aperture>,
    /// Of the TV and the GamePad.
    scale: [[f32; 2]; 2],
    gamma: [f32; 2],
    /// Address, mode and format of the scan buffers of both screens.
    scans: [[u32; 3]; 2],
    /// Draws are left out because of a query.
    hidden: bool,
    /// Milliseconds until the GPU counts as stuck, as the title has set it.
    timeout: Option<u32>,
    /// Values of GX2SetMiscParam.
    params: BTreeMap<u32, u32>,
    /// Allocator of the resource functions.
    pub(super) allocator: [u32; 2],
    pub(super) creating: BTreeMap<u32, resources::Creating>,
    screens: [u32; 2],
    buffer: [usize; 2],
    width: usize,
    height: usize,
    pixels: Vec<u32>,
}

/// Whether a copy between formats adds the sRGB curve or removes it. None leaves it alone.
pub(super) fn curve(from: u32, to: u32) -> Option<bool> {
    let srgb = |format: u32| format >> 8 & 7 == 4;
    (to != 0 && srgb(from) != srgb(to)).then_some(srgb(to))
}
fn convert(v: u32, encode: bool) -> u32 {
    let v = v as f32 / 255.;
    let v = match encode {
        true if v <= 0.003_130_8 => 12.92 * v,
        true => 1.055 * v.powf(1. / 2.4) - 0.055,
        false if v <= 0.040_45 => v / 12.92,
        false => ((v + 0.055) / 1.055).powf(2.4),
    };
    (v * 255.).round() as u32
}

/// A counter of a query is written.
const COUNTED: u64 = 1 << 63;
/// Whether a query counts samples. The types of the others are odd.
fn occlusion(kind: u32) -> bool {
    kind & 1 == 0
}
/// Writes the result of a query like the depth units of the GPU.
pub(super) fn write_query(m: &mut Memory, at: u32, count: u64) {
    for unit in 0..4 {
        m.set_long(at + 16 * unit, COUNTED);
        m.set_long(
            at + 16 * unit + 8,
            COUNTED | if unit == 0 { count } else { 0 },
        );
    }
    m.marks.mark(at, 64);
}
/// The result of a query if the GPU has written it.
fn query_result(m: &Memory, at: u32) -> Result<Option<u64>, String> {
    let mut sum = 0u64;
    for unit in m.view(at, 64)?.chunks_exact(16) {
        let [start, end] =
            [0, 8].map(|i| u64::from_be_bytes(unit[i..i + 8].try_into().unwrap_or_default()));
        if start & end & COUNTED == 0 {
            return Ok(None);
        }
        sum = sum.wrapping_add((end & !COUNTED).wrapping_sub(start & !COUNTED));
    }
    Ok(Some(sum))
}

/// The surface of a key with the sizes that the library would compute.
pub(super) fn describe(m: &mut Memory, s: Surf, kind: Kind) -> Result<Description, String> {
    let mut words = [0u32; 0x9c / 4];
    if s.mips() > 2 {
        s.write(m, SCRATCH);
        let args = [SCRATCH, 0, 0, 0, 0, 0, 0, 0];
        surface::call("GX2CalcSurfaceSizeAndAlignment", args, m).unwrap_or(Ok(0))?;
        for (i, w) in words.iter_mut().enumerate().take(0x74 / 4) {
            *w = m.word(SCRATCH + 4 * i as u32);
        }
        m.fill(SCRATCH, 0x74, 0)?;
    }
    let usage = if kind == Kind::Depth { 4 } else { 1 };
    for (at, value) in [
        (0, s.dim()),
        (4, s.width()),
        (8, s.height()),
        (0xc, s.depth()),
        (0x10, s.mips()),
        (0x14, s.format()),
        (0x18, s.aa()),
        (0x1c, usage),
        (0x24, s.image()),
        (0x2c, s.mipmaps()),
        (0x30, s.tile()),
        (0x34, s.swizzle()),
        (0x3c, s.pitch()),
    ] {
        words[at / 4] = value;
    }
    let view = match kind {
        Kind::Texture => [
            s.first_mip(),
            s.view_mips(),
            s.first_slice(),
            s.view_slices(),
            u32::from_be_bytes(s.map()),
        ],
        _ => [s.first_mip(), s.first_slice(), s.view_slices(), 0, 0],
    };
    words[0x74 / 4..0x88 / 4].copy_from_slice(&view);
    Description::parse(kind, |at| words.get(at as usize / 4).copied().unwrap_or(0))
}

/// A number with five bits for the exponent and `bits` for the fraction, below a sign. What
/// is too small becomes zero, and what is too large infinite.
fn small(v: f32, bits: u32) -> u16 {
    let sign = (v.to_bits() >> 31) << (bits + 5);
    let v = (v.abs().to_bits() + (1 << (22 - bits))) >> (23 - bits);
    // The exponents start at -127 and at -15.
    let v = match v.saturating_sub(112 << bits) {
        v if v < 1 << bits => 0,
        v => v.min(31 << bits),
    };
    (sign | v) as u16
}

/// A color as one texel of a format, for work without a GPU.
pub(super) fn texel(format: Format, c: [f32; 4]) -> Option<Vec<u8>> {
    let unit = |v: f32, max: f32| (v.clamp(0., 1.) * max).round() as u32;
    Some(match format {
        Format::Rgba8Unorm => c.map(|v| unit(v, 255.) as u8).to_vec(),
        Format::Rgba8UnormSrgb => {
            let curve = |v: f32| match v {
                v if v <= 0.003_130_8 => 12.92 * v,
                v => 1.055 * v.powf(1. / 2.4) - 0.055,
            };
            let [r, g, b, a] = c;
            [curve(r), curve(g), curve(b), a]
                .map(|v| unit(v, 255.) as u8)
                .to_vec()
        }
        Format::Rgb10a2Unorm => {
            let [r, g, b] = [c[0], c[1], c[2]].map(|v| unit(v, 1023.));
            (r | g << 10 | b << 20 | unit(c[3], 3.) << 30)
                .to_le_bytes()
                .to_vec()
        }
        Format::R8Unorm => vec![unit(c[0], 255.) as u8],
        Format::Rg8Unorm => vec![unit(c[0], 255.) as u8, unit(c[1], 255.) as u8],
        Format::Rgba16Unorm => {
            let words = c.map(|v| (unit(v, 65535.) as u16).to_le_bytes());
            words.concat()
        }
        Format::Rgba16Float => c.map(|v| small(v, 10).to_le_bytes()).concat(),
        Format::Rg11b10Ufloat => {
            let [r, g, b] = [(c[0], 6), (c[1], 6), (c[2], 5)]
                .map(|(v, bits)| u32::from(small(v.max(0.), bits)));
            (r | g << 11 | b << 22).to_le_bytes().to_vec()
        }
        Format::R32Float => c[0].to_le_bytes().to_vec(),
        Format::Rgba32Float => c.iter().flat_map(|v| v.to_le_bytes()).collect(),
        _ => return None,
    })
}

impl Video {
    pub fn valid(&self) -> bool {
        self.width <= 4096
            && self.height <= 2160
            && self.width * self.height == self.pixels.len()
            && self.buffer.iter().all(|i| *i <= 1)
            && self.state.valid()
            && self.contexts.values().all(|s| s.valid())
    }
    /// Whether there was any picture.
    pub fn shown(&self) -> bool {
        #[cfg(feature = "host-gpu")]
        if self.host.texture(0).is_some() {
            return true;
        }
        !self.pixels.is_empty()
    }
    pub fn flips(&self) -> u64 {
        u64::from(self.flips)
    }
    pub fn flip_pending(&self) -> bool {
        self.swaps != self.flips
    }
    /// Whether a new picture has to wait for a free scan buffer.
    pub fn full(&self) -> bool {
        self.swaps.wrapping_sub(self.flips) >= 2
    }
    /// The end of a field. Returns whether a new picture is shown.
    pub fn vsync(&mut self, ticks: u64) -> bool {
        self.last_vsync = ticks;
        self.waited += 1;
        let flip = self.flip_pending() && self.waited >= self.interval;
        if flip {
            self.flips = self.flips.wrapping_add(1);
            self.waited = 0;
            self.last_flip = ticks;
            #[cfg(feature = "host-gpu")]
            self.host.flip();
        }
        flip
    }
    /// Callbacks at the end of a field. WUT gx2/enum.h GX2EventType.
    pub fn event_calls(&self, flip: bool) -> Vec<(u32, [u32; 3])> {
        [(2, true), (3, flip)]
            .into_iter()
            .filter(|(_, on)| *on)
            .filter_map(|(kind, _)| self.event_call(kind))
            .collect()
    }
    /// The callback of a kind of event.
    pub fn event_call(&self, kind: u32) -> Option<(u32, [u32; 3])> {
        let &(f, user) = self.events.get(&kind)?;
        (f != 0).then_some((f, [kind, user, 0]))
    }
    /// The last picture at the size of the console. Reads it from the GPU if necessary.
    pub fn frame(&self) -> (&[u32], usize, usize) {
        #[cfg(feature = "host-gpu")]
        if let Some(frame) = self.host.frame(0) {
            return frame;
        }
        (&self.pixels, self.width, self.height)
    }
    /// Moves everything that only the GPU has to where a saved state finds it.
    pub fn collect(&mut self, m: &mut Memory) -> Result<(), String> {
        m.settle_windows()?;
        #[cfg(feature = "host-gpu")]
        {
            self.host.write_back(m, 0, u32::MAX, true)?;
            if let Some((pixels, w, h)) = self.host.frame(0) {
                self.pixels = pixels.to_vec();
                (self.width, self.height) = (w, h);
            }
        }
        Ok(())
    }
    /// Opens the windows of a saved state.
    pub fn reopen(&self, m: &mut Memory) -> Result<(), String> {
        for window in self.apertures.values().filter(|a| a.live()) {
            let (plane, stride) = window.plane()?;
            m.open_window(window.at, plane, stride)?;
        }
        Ok(())
    }
    /// Takes over the host device of the state that this one replaces.
    pub fn succeed(&mut self, old: &mut Self) {
        #[cfg(feature = "host-gpu")]
        {
            self.host = std::mem::take(&mut old.host);
            self.host.reset();
        }
        self.reported = std::mem::take(&mut old.reported);
    }
    /// Notes work that is left out, once for each reason.
    pub(super) fn report(&mut self, op: Op, reason: String) {
        let text = format!("{}: {reason}", op.name());
        if self.reported.len() < 256 && !self.reported.contains(&text) {
            eprintln!("Wii U graphics, skipped {text}");
            self.reported.insert(text);
        }
    }
    fn copy(
        &mut self,
        m: &Memory,
        src: u32,
        w: usize,
        h: usize,
        pitch: usize,
    ) -> Result<(), String> {
        if w == 0
            || h == 0
            || w > 4096
            || h > 2160
            || pitch < w
            || pitch > 8192
            || !Memory::range(src, pitch * h * 4)
        {
            return Err("invalid TV framebuffer".into());
        }
        self.width = w;
        self.height = h;
        self.pixels.resize(w * h, 0);
        let mut row = vec![0; 4 * w];
        for (i, dst) in self.pixels.chunks_exact_mut(w).enumerate() {
            m.bytes(src + (i * pitch * 4) as u32, &mut row)?;
            for (out, r) in dst.iter_mut().zip(row.chunks_exact(4)) {
                *out = u32::from_be_bytes([0, r[0], r[1], r[2]])
            }
        }
        #[cfg(feature = "host-gpu")]
        self.host.forget_picture();
        Ok(())
    }
    pub fn call_op(
        &mut self,
        op: Op,
        args: [u32; 8],
        m: &mut Memory,
        cpu: &Cpu,
        thread: u32,
    ) -> Result<u32, String> {
        let (op, args) = if op >= Op::GX2RBeginDisplayListEx && op <= Op::GX2RDrawIndexed {
            gx2::plain_form(op, args, m)?
        } else {
            (op, args)
        };
        let call = Call::new(args, cpu);
        let lists = matches!(
            op,
            Op::GX2BeginDisplayListEx
                | Op::GX2EndDisplayList
                | Op::GX2GetDisplayListWriteStatus
                | Op::GX2GetCurrentDisplayList
        );
        if lists || !self.recorders.is_empty() {
            let recorder = self.recorders.entry(thread).or_default();
            let result = recorder.capture(op, &call, m);
            if recorder.idle() {
                self.recorders.remove(&thread);
            }
            match result {
                Ok(Some(result)) => return Ok(result),
                Ok(None) => {}
                Err(reason) if op < Op::GX2BeginDisplayListEx => {
                    self.report(op, reason);
                    return Ok(0);
                }
                Err(e) => return Err(e),
            }
        }
        match op {
            Op::GX2SetVertexUniformReg | Op::GX2SetPixelUniformReg => {
                let [at, count, data, ..] = args;
                if at > 1024 || count > 1024 - at {
                    return Err("invalid shader register range".into());
                }
                let stage = usize::from(op == Op::GX2SetPixelUniformReg);
                match m.view(data, 4 * count as usize) {
                    _ if count == 0 => {}
                    Ok(data) => self.state.set_registers(stage, at, data),
                    Err(reason) => self.report(op, reason),
                }
                Ok(0)
            }
            Op::GX2CallDisplayList | Op::GX2DirectCallDisplayList | Op::GX2CopyDisplayList => {
                let mut budget = 1_000_000;
                renderer::replay(self, m, args[0], args[1], 0, &mut budget)?;
                Ok(0)
            }
            Op::GX2ClearBuffersEx => {
                for packet in renderer::clear_both(&call, m)?.into_iter().flatten() {
                    self.execute(packet.op, packet.slot, &packet.words, m)?;
                }
                Ok(0)
            }
            Op::GX2CopySurfaceEx => {
                match renderer::copy_parts(&call, m) {
                    Ok(packets) => {
                        for packet in packets {
                            self.execute(packet.op, packet.slot, &packet.words, m)?;
                        }
                    }
                    Err(reason) => self.report(op, reason),
                }
                Ok(0)
            }
            _ if op < Op::GX2BeginDisplayListEx => {
                match gx2::encode(op, &call, m) {
                    Ok(packet) => self.execute(packet.op, packet.slot, &packet.words, m)?,
                    // The library does not check what it gets.
                    Err(reason) => self.report(op, reason),
                }
                Ok(0)
            }
            _ => self.system(op, &call, m),
        }
    }
    /// Performs a packet.
    pub(super) fn execute(
        &mut self,
        op: Op,
        slot: u32,
        w: &[u32; 18],
        m: &mut Memory,
    ) -> Result<(), String> {
        if self.state.apply(op, slot, w) {
            return Ok(());
        }
        let surf = |at: usize| Surf(w[at..at + 7].try_into().unwrap());
        let result = match op {
            Op::GX2DrawEx2 | Op::GX2DrawIndexedEx2 => {
                let indexed = op == Op::GX2DrawIndexedEx2;
                let drawing = if indexed {
                    Drawing {
                        mode: slot & 31,
                        indices: Some((slot >> 5, w[1])),
                        count: w[0],
                        first: w[2],
                        instances: w[3],
                        first_instance: w[4],
                    }
                } else {
                    Drawing {
                        mode: slot & 31,
                        indices: None,
                        count: w[0],
                        first: w[1],
                        instances: w[2],
                        first_instance: w[3],
                    }
                };
                if drawing.count == 0 || drawing.instances == 0 || self.hidden {
                    return Ok(());
                }
                self.stamp += 1;
                self.draw(&drawing, m)
            }
            Op::GX2SetContextState => return self.select(w[0]),
            // The offset stands in the first word of the context.
            Op::GX2SetStreamOutContext => {
                let from = if w[0] == 0 { 0 } else { m.word(w[0]) };
                self.state.written[slot as usize & 3] = from;
                Ok(())
            }
            Op::GX2SaveStreamOutContext => {
                if w[0] != 0 {
                    m.set(w[0], self.state.written[slot as usize & 3]);
                }
                Ok(())
            }
            Op::GX2ClearColor => {
                self.stamp += 1;
                self.clear_color(
                    surf(0),
                    std::array::from_fn(|i| f32::from_bits(w[7 + i])),
                    m,
                )
            }
            Op::GX2ClearDepthStencilEx => {
                self.stamp += 1;
                self.clear_depth(surf(0), f32::from_bits(w[7]), w[6] & 255, w[6] >> 8 & 3, m)
            }
            Op::GX2CopySurface if w[15] != 0 => {
                let pair = |i: usize| [w[i] & 0xffff, w[i] >> 16];
                self.copy_part(surf(0), surf(7), [pair(14), pair(16), pair(15)], m)
            }
            Op::GX2CopySurface => self.copy_surface(surf(0), surf(7), m),
            Op::GX2ResolveAAColorBuffer => self.resolve(surf(0), surf(7), m),
            Op::GX2CopyColorBufferToScanBuffer => {
                for (screen, bit) in [1, 4].into_iter().enumerate() {
                    if slot & bit != 0 {
                        self.scan(surf(0), screen, m)?;
                    }
                }
                Ok(())
            }
            // Color and depth are never compressed here.
            Op::GX2ExpandAAColorBuffer | Op::GX2ExpandDepthBuffer => Ok(()),
            Op::GX2QueryBegin => {
                m.view(w[0], 64)?;
                #[cfg(feature = "host-gpu")]
                if occlusion(slot) {
                    self.host.begin_query(w[0]);
                }
                m.fill(w[0], 64, 0)
            }
            Op::GX2QueryEnd => {
                m.view(w[0], 64)?;
                #[cfg(feature = "host-gpu")]
                if occlusion(slot) && self.host.end_query(w[0], m) {
                    return Ok(());
                }
                // Without a renderer everything is visible.
                write_query(m, w[0], 1 << 20);
                Ok(())
            }
            // Draws without waiting for a result that is not there yet.
            Op::GX2QueryBeginConditionalRender => {
                let count = query_result(m, w[0])?;
                self.hidden = count.is_some_and(|n| (n != 0) != (w[2] != 0));
                Ok(())
            }
            Op::GX2QueryEndConditionalRender => {
                self.hidden = false;
                Ok(())
            }
            Op::GX2SubmitUserTimeStamp => {
                m.view(w[0], 8)?;
                m.set(w[0], w[2]);
                m.set(w[0] + 4, w[1]);
                if w[4] != 0 {
                    self.raised.push(w[3].min(1));
                }
                Ok(())
            }
            Op::GX2SampleTopGPUCycle | Op::GX2SampleBottomGPUCycle => {
                m.view(w[0], 8)?;
                let time = m.ticks();
                m.set_long(w[0], time);
                Ok(())
            }
            _ => Err("not a command".into()),
        };
        if let Err(reason) = result {
            self.report(op, reason);
        }
        Ok(())
    }
    fn select(&mut self, context: u32) -> Result<(), String> {
        if context == self.context {
            self.state.dirty = gx2::dirty::ALL;
            return Ok(());
        }
        let next = if context == 0 {
            self.state.clone()
        } else {
            self.contexts
                .remove(&context)
                .ok_or("unknown GX2 context")?
        };
        let last = std::mem::replace(&mut self.state, next);
        if self.context != 0 {
            self.contexts.insert(self.context, last);
        }
        self.state.dirty = gx2::dirty::ALL;
        self.context = context;
        Ok(())
    }

    #[cfg(feature = "host-gpu")]
    fn draw(&mut self, drawing: &Drawing, m: &mut Memory) -> Result<(), String> {
        self.host.draw(&mut self.state, drawing, m)
    }
    #[cfg(not(feature = "host-gpu"))]
    fn draw(&mut self, _: &Drawing, _: &mut Memory) -> Result<(), String> {
        Err("built without a renderer".into())
    }
    fn clear_color(&mut self, to: Surf, color: [f32; 4], m: &mut Memory) -> Result<(), String> {
        #[cfg(feature = "host-gpu")]
        if self.host.ready() {
            return self.host.clear_color(to, color, m);
        }
        if to.none() {
            return Ok(());
        }
        let d = describe(m, to, Kind::Color)?;
        let texel = texel(d.format, color).ok_or("clear of this format without a GPU")?;
        for slice in d.view.first_slice..d.view.first_slice + d.view.slices {
            let mip = d.view.first_mip;
            d.encode(m, mip, slice, &texel.repeat(d.bytes(mip) / texel.len()))?;
        }
        Ok(())
    }
    fn clear_depth(
        &mut self,
        to: Surf,
        depth: f32,
        stencil: u32,
        flags: u32,
        m: &mut Memory,
    ) -> Result<(), String> {
        // The words behind the view have other uses in this packet.
        if to.none() {
            return Ok(());
        }
        #[cfg(feature = "host-gpu")]
        if self.host.ready() {
            return self.host.clear_depth(to, depth, stencil, flags, m);
        }
        let d = describe(m, to, Kind::Depth)?;
        let mip = d.view.first_mip;
        let [w, h, _] = d.size(mip);
        for slice in d.view.first_slice..d.view.first_slice + d.view.slices {
            if flags & 1 != 0 {
                let depth = if depth.is_nan() {
                    0.
                } else {
                    depth.clamp(0., 1.)
                };
                let texel = match d.format.bytes() {
                    2 => ((depth * 65535.).round() as u16).to_le_bytes().to_vec(),
                    _ => depth.to_le_bytes().to_vec(),
                };
                d.encode(m, mip, slice, &texel.repeat((w * h) as usize))?;
            }
            if flags & 2 != 0 && d.has_stencil() {
                d.encode_stencil(m, mip, slice, &vec![stencil as u8; (w * h) as usize])?;
            }
        }
        Ok(())
    }
    fn copy_surface(&mut self, from: Surf, to: Surf, m: &mut Memory) -> Result<(), String> {
        if from.none() || to.none() {
            return Ok(());
        }
        #[cfg(feature = "host-gpu")]
        if self.host.ready() && self.host.copy(from, to, m)? {
            return Ok(());
        }
        let source = describe(m, from, Kind::Surface)?;
        let target = describe(m, to, Kind::Surface)?;
        let level = [(&source, from), (&target, to)].map(|(d, s)| (d, s.first_mip(), s));
        let [(source, mip, s), (target, to_mip, t)] = level;
        if source.format.data() != target.format.data()
            && source.format.bytes() != target.format.bytes()
        {
            return Err(format!(
                "copy from format {:x} to {:x}",
                from.format(),
                to.format()
            ));
        }
        let data = source.decode(m, mip, s.first_slice())?;
        let (row, rows) = (source.row(mip), source.rows(mip));
        let (to_row, to_rows) = (target.row(to_mip), target.rows(to_mip));
        if row == to_row && rows == to_rows {
            return target.encode(m, to_mip, t.first_slice(), &data);
        }
        // Only the area that both have.
        let mut all = target.decode(m, to_mip, t.first_slice())?;
        let len = row.min(to_row);
        for (to, from) in all.chunks_exact_mut(to_row).zip(data.chunks_exact(row)) {
            to[..len].copy_from_slice(&from[..len]);
        }
        target.encode(m, to_mip, t.first_slice(), &all)
    }
    /// Copies an area. `place` has its start in both surfaces and its size in texels.
    fn copy_part(
        &mut self,
        from: Surf,
        to: Surf,
        place: [[u32; 2]; 3],
        m: &mut Memory,
    ) -> Result<(), String> {
        if from.none() || to.none() {
            return Ok(());
        }
        // Often it is the whole picture.
        let level = |s: Surf| [s.width(), s.height()].map(|v| (v >> s.first_mip()).max(1));
        if place[0] == [0, 0] && place[1] == [0, 0] && level(from) == level(to) {
            let size = level(from);
            if place[2][0] >= size[0] && place[2][1] >= size[1] {
                return self.copy_surface(from, to, m);
            }
        }
        #[cfg(feature = "host-gpu")]
        if self.host.ready() && self.host.copy_part(from, to, place, m)? {
            return Ok(());
        }
        let source = describe(m, from, Kind::Surface)?;
        let target = describe(m, to, Kind::Surface)?;
        let (bytes, block) = (source.format.bytes(), source.format.block());
        if bytes != target.format.bytes() || block != target.format.block() {
            return Err(format!(
                "copy of an area from format {:x} to {:x}",
                from.format(),
                to.format()
            ));
        }
        let (mip, to_mip) = (from.first_mip(), to.first_mip());
        let data = source.decode(m, mip, from.first_slice())?;
        let mut all = target.decode(m, to_mip, to.first_slice())?;
        let (row, to_row) = (source.row(mip), target.row(to_mip));
        let [start, to_start, size] = place.map(|v| v.map(|v| v as usize));
        let (x, to_x) = (start[0] / block * bytes, to_start[0] / block * bytes);
        let len = (size[0].div_ceil(block) * bytes)
            .min(row.saturating_sub(x))
            .min(to_row.saturating_sub(to_x));
        for y in 0..size[1].div_ceil(block) {
            let (y, to_y) = (start[1] / block + y, to_start[1] / block + y);
            if y >= source.rows(mip) || to_y >= target.rows(to_mip) {
                break;
            }
            all[to_y * to_row + to_x..][..len].copy_from_slice(&data[y * row + x..][..len]);
        }
        target.encode(m, to_mip, to.first_slice(), &all)
    }
    fn resolve(&mut self, from: Surf, to: Surf, m: &mut Memory) -> Result<(), String> {
        #[cfg(feature = "host-gpu")]
        if self.host.ready() {
            return self.host.resolve(from, to, m);
        }
        self.copy_surface(from, to, m)
    }
    /// Copies a color buffer to a screen, 0 for the TV and 1 for the GamePad.
    fn scan(&mut self, from: Surf, screen: usize, m: &mut Memory) -> Result<(), String> {
        #[cfg(feature = "host-gpu")]
        if self.host.ready() {
            return self.host.scan(from, screen, self.scans[screen][2], m);
        }
        // Without a renderer there is only the TV.
        if screen != 0 {
            return Ok(());
        }
        let d = describe(m, from, Kind::Color)?;
        let (mip, slice) = (d.view.first_mip, d.view.first_slice);
        let [w, h, _] = d.size(mip).map(|v| v as usize);
        if w > 4096 || h > 2160 {
            return Err("oversized color buffer".into());
        }
        let data = d.decode(m, mip, slice)?;
        self.pixels = match d.format {
            Format::Rgba8Unorm | Format::Rgba8UnormSrgb => data
                .chunks_exact(4)
                .map(|c| u32::from_be_bytes([0, c[0], c[1], c[2]]))
                .collect(),
            Format::Rgb10a2Unorm => data
                .chunks_exact(4)
                .map(|c| {
                    let v = u32::from_le_bytes(c.try_into().unwrap());
                    let part = |at: u32| ((v >> at & 1023) * 255 + 511) / 1023;
                    part(0) << 16 | part(10) << 8 | part(20)
                })
                .collect(),
            format => return Err(format!("scan of {format:?} without a GPU")),
        };
        if let Some(encode) = curve(from.format(), self.tv_format) {
            let table: Vec<_> = (0..256u32).map(|v| convert(v, encode)).collect();
            for p in &mut self.pixels {
                let part = |at: u32| table[(*p >> at & 255) as usize] << at;
                *p = part(16) | part(8) | part(0);
            }
        }
        (self.width, self.height) = (w, h);
        Ok(())
    }
    /// Draws a dialog of the system to the color buffer in use.
    pub(super) fn draw_dialog(
        &mut self,
        viewer: &viewer::Viewer,
        m: &mut Memory,
    ) -> Result<(), String> {
        let to = self.state.color[0];
        if to.none() {
            return Ok(());
        }
        let d = describe(m, to, Kind::Color)?;
        for range in d.ranges()? {
            self.read_by_cpu(m, range.start, range.end - range.start)?;
        }
        if let Err(reason) = viewer.draw(to, m) {
            self.report(Op::GX2DrawEx, reason);
        }
        Ok(())
    }
    /// The processor is going to read this area.
    pub(super) fn read_by_cpu(&mut self, m: &mut Memory, at: u32, len: u32) -> Result<(), String> {
        #[cfg(feature = "host-gpu")]
        return self.host.write_back(m, at, len, false);
        #[cfg(not(feature = "host-gpu"))]
        {
            let _ = (m, at, len);
            Ok(())
        }
    }

    fn screen(
        &mut self,
        op: Op,
        [a, b, c, d, ..]: [u32; 8],
        m: &mut Memory,
    ) -> Result<u32, String> {
        if matches!(op, Op::OSScreenInit | Op::OSScreenShutdown) {
            return Ok(0);
        }
        let i = a as usize;
        if i > 1 {
            return Err("invalid display".into());
        }
        let (w, h, pitch) = if i == 0 {
            (1280usize, 720usize, 1280usize)
        } else {
            (854, 480, 896)
        };
        let len = (pitch * h * 4) as u32;
        let base = self.screens[i].wrapping_add(len * self.buffer[i] as u32);
        match op {
            Op::OSScreenGetBufferSizeEx => return Ok(len * 2),
            Op::OSScreenSetBufferEx => {
                if !Memory::range(b, len as usize * 2) {
                    return Err("bad screen buffer".into());
                }
                self.screens[i] = b;
                self.buffer[i] = 0
            }
            Op::OSScreenClearBufferEx => {
                let row = b.to_be_bytes().repeat(pitch);
                for y in 0..h {
                    m.put(base + (y * pitch * 4) as u32, &row)?
                }
            }
            Op::OSScreenPutPixelEx => {
                if (b as usize) < w && (c as usize) < h {
                    m.set(base.wrapping_add((b + c * pitch as u32) * 4), d)
                }
            }
            Op::OSScreenFlipBuffersEx => {
                if i == 0 || self.screens[0] == 0 {
                    self.copy(m, base, w, h, pitch)?;
                    self.swaps = self.swaps.wrapping_add(1);
                }
                self.buffer[i] ^= 1
            }
            _ => {}
        }
        Ok(0)
    }

    /// The first scan buffer of a screen as a GX2ColorBuffer. Assumption: titles that ask for
    /// it draw or copy to it, and GX2MarkScanBufferCopied shows the result.
    fn scan_buffer(&self, target: u32) -> Result<[u32; 0x9c / 4], String> {
        let tv = target & 1 != 0;
        let [at, mode, format] = self.scans[usize::from(!tv)];
        surface::scan_buffer(surface::scan_extent(tv, mode)?, format, at)
    }

    /// The calls that take effect at once and cannot stand in a display list.
    fn system(&mut self, op: Op, call: &Call, m: &mut Memory) -> Result<u32, String> {
        use Op::*;
        let args @ [a, b, c, d, ..] = call.r;
        if op >= OSScreenInit && op <= OSScreenEnableEx {
            return self.screen(op, args, m);
        }
        if gx2::init_register(op, call, m)? {
            return Ok(0);
        }
        let output = |m: &mut Memory, at: u32, v: u32| {
            if at != 0 {
                m.set(at, v)
            }
        };
        Ok(match op {
            GX2Init | GX2Shutdown | GX2SetTVEnable | GX2SetDRCEnable | GX2WaitForFlip
            | GX2ResetGPU => 0,
            GX2Flush => {
                #[cfg(feature = "host-gpu")]
                self.host.flush();
                0
            }
            DCFlushRange | DCStoreRange | DCFlushRangeNoSync | DCStoreRangeNoSync => {
                m.marks.mark(a, b as usize);
                0
            }
            DCInvalidateRange => {
                self.read_by_cpu(m, a, b)?;
                0
            }
            GX2Invalidate => {
                // The caches of the GPU are always coherent here. Only the bit for new
                // data from the processor makes it necessary to look at memory again.
                if a & 0x40 != 0 {
                    if c == u32::MAX || b == 0 && c >= 0x4000_0000 {
                        m.marks.mark_all();
                    } else {
                        m.marks.mark(b, c as usize);
                    }
                }
                0
            }
            GX2GetMainCoreId => 1,
            GX2DrawDone | GX2WaitTimeStamp => {
                #[cfg(feature = "host-gpu")]
                self.host.finish(m)?;
                m.settle_windows()?;
                for (at, len) in m.windows() {
                    self.read_by_cpu(m, at, len as u32)?;
                }
                1
            }
            GX2GetRetiredTimeStamp | GX2GetLastSubmittedTimeStamp => {
                // The second half goes to r4, which calls of this kind leave alone.
                (self.stamp >> 32) as u32
            }
            GX2GetSwapInterval => self.interval.max(1),
            GX2SetSwapInterval => {
                self.interval = a;
                0
            }
            GX2SetEventCallback => {
                self.events.insert(a, (b, c));
                0
            }
            GX2GetEventCallback => {
                let (f, user) = self.events.get(&a).copied().unwrap_or_default();
                output(m, b, f);
                output(m, c, user);
                0
            }
            GX2SetTVBuffer | GX2SetDRCBuffer => {
                let tv = op == GX2SetTVBuffer;
                if tv {
                    self.tv_buffer = a;
                    self.tv_format = d;
                }
                self.scans[usize::from(!tv)] = [a, c, d];
                0
            }
            GX2SetTVScale | GX2SetDRCScale => {
                self.scale[usize::from(op == GX2SetDRCScale)] = [call.f(1), call.f(2)];
                0
            }
            GX2SetTVGamma | GX2SetDRCGamma => {
                self.gamma[usize::from(op == GX2SetDRCGamma)] = call.f(1);
                0
            }
            GX2GetLastFrame => 0,
            GX2GetLastFrameGamma => {
                if b != 0 {
                    m.set(b, self.gamma[usize::from(a == 4)].to_bits());
                }
                0
            }
            GX2SetDRCConnectCallback => 0,
            GX2GetSystemTVScanMode => 7,
            GX2GetSystemTVAspectRatio => 1,
            GX2GetSystemDRCMode => 1,
            GX2GetSystemDRCScanMode => 255,
            GX2TempGetGPUVersion => 2,
            GX2GPUTimeToCPUTime => a,
            GX2SetupContextStateEx => {
                m.fill(a, CONTEXT_SIZE, 0)?;
                // The list of the context selects it.
                m.set(a + CONTEXT_LIST_SIZE, 32);
                let packet = gx2::encode(GX2SetContextState, call, m)?;
                m.set(a + CONTEXT_LIST, packet.head());
                m.set(a + CONTEXT_LIST + 4, a);
                if self.context == a {
                    *self.state = State::default();
                } else {
                    self.contexts.insert(a, Box::default());
                    self.select(a)?;
                }
                0
            }
            GX2GetContextStateDisplayList => {
                if a != self.context && !self.contexts.contains_key(&a) {
                    return Err("unknown GX2 context".into());
                }
                let size = m.word(a + CONTEXT_LIST_SIZE);
                m.set(b, a + CONTEXT_LIST);
                m.set(c, size);
                0
            }
            GX2GetVertexShaderGPRs | GX2GetPixelShaderGPRs | GX2GetGeometryShaderGPRs => {
                m.word(a) & 255
            }
            GX2GetVertexShaderStackEntries
            | GX2GetPixelShaderStackEntries
            | GX2GetGeometryShaderStackEntries => m.word(a) >> 8 & 255,
            // Space for 1024 items of 32-bit words. Nothing uses the rings yet.
            GX2CalcGeometryShaderInputRingBufferSize
            | GX2CalcGeometryShaderOutputRingBufferSize => {
                a.checked_mul(4096).ok_or("geometry ring too large")?
            }
            GX2CalcFetchShaderSizeEx | GX2InitFetchShaderEx => {
                // A description that only this renderer reads. It is in guest memory,
                // so copies and saved states keep it.
                let init = op == GX2InitFetchShaderEx;
                let count = if init { c } else { a };
                let kind = if init { args[4] } else { b };
                if count > 32 || kind != 0 {
                    return Err("unsupported attribute count or tessellation".into());
                }
                // Assumed size of the real program: 16 bytes for control and 16 for each
                // attribute. Titles take the memory from pools that just fit.
                let size = 16 * count + 16;
                if !init {
                    return Ok(size);
                }
                let mut list = vec![0; count as usize * 32];
                if count != 0 {
                    m.bytes(d, &mut list)?
                }
                m.fill(a, 32, 0)?;
                m.fill(b, size as usize, 0)?;
                m.set(a + 8, size);
                m.set(a + 12, b);
                m.set(a + 16, count);
                m.put(b, b"GCXU")?;
                m.set(b + 4, count);
                let mut out = Vec::with_capacity(16 * count as usize);
                for r in list.chunks_exact(32) {
                    let [location, slot, offset, format, rate, divisor, mask, endian] =
                        std::array::from_fn(|i| {
                            u32::from_be_bytes(r[4 * i..4 * i + 4].try_into().unwrap())
                        });
                    let head = location << 24
                        | slot.min(15) << 20
                        | rate.min(1) << 18
                        | (endian & 3) << 16
                        | format & 0xffff;
                    for w in [head, offset, divisor, mask] {
                        out.extend_from_slice(&w.to_be_bytes());
                    }
                }
                m.put(b + 16, &out)?;
                0
            }
            GX2InitSamplerLOD => {
                if !Memory::range(a, 12) {
                    return Err("invalid sampler".into());
                }
                // Assume 6 fractional bits. Bias is signed, bounds are unsigned.
                let fixed = |i: usize| (call.f(i) * 64.).round() as i32;
                let min = fixed(1).clamp(0, 1023) as u32;
                let max = fixed(2).clamp(0, 1023) as u32;
                let bias = fixed(3).clamp(-2048, 2047) as u32;
                m.set(a + 4, min | (max << 10) | (bias << 20));
                0
            }
            GX2SetClearDepth | GX2SetClearStencil | GX2SetClearDepthStencil => {
                if !Memory::range(a, 0xac) {
                    return Err("invalid depth descriptor".into());
                }
                if op != GX2SetClearStencil {
                    m.set(a + 0x88, call.f(1).to_bits())
                }
                if op != GX2SetClearDepth {
                    m.set(a + 0x8c, b & 255)
                }
                0
            }
            GX2SwapScanBuffers => {
                // Without a free buffer the oldest request is dropped.
                if self.swaps.wrapping_sub(self.flips) < 2 {
                    self.swaps = self.swaps.wrapping_add(1);
                }
                m.settle_windows()?;
                #[cfg(feature = "host-gpu")]
                self.host.swap(m);
                0
            }
            GX2GetSwapStatus => {
                output(m, a, self.swaps);
                output(m, b, self.flips);
                if c != 0 {
                    m.set_long(c, self.last_flip)
                }
                if d != 0 {
                    m.set_long(d, self.last_vsync)
                }
                0
            }
            GX2AllocateTilingApertureEx => {
                let mut new = Aperture {
                    surface: m.view(a, 0x74)?.to_vec(),
                    level: b,
                    slice: c,
                    at: 0,
                    len: 0,
                };
                tiles::Image::read(m, a)?;
                let (plane, stride) = new.plane()?;
                self.read_by_cpu(m, plane.base, plane.extent as u32)?;
                let len = stride * plane.height;
                let free = |(from, to): (u32, u32), unit: usize| {
                    let len = u32::try_from(len.next_multiple_of(unit)).ok()?;
                    let mut at = from;
                    for used in self.apertures.range(from..to).map(|a| a.1) {
                        if at.checked_add(len)? <= used.at {
                            break;
                        }
                        at = used.at + used.len;
                    }
                    (at.checked_add(len)? <= to).then_some((at, len))
                };
                let live = free((WINDOWS.0, WINDOWS.end()), BLOCK)
                    .filter(|(at, _)| m.open_window(*at, plane, stride).is_ok());
                if let Some(place) = live {
                    (new.at, new.len) = place;
                } else {
                    let place = free(APERTURES, 256).ok_or("no space for a linear window")?;
                    (new.at, new.len) = place;
                    let mut data = vec![0; len];
                    plane.load(m, 0, &mut data, stride)?;
                    m.put(new.at, &data)?;
                }
                let at = new.at;
                self.apertures.insert(at, new);
                output(m, args[4], at);
                output(m, args[5], at);
                0
            }
            GX2FreeTilingAperture => {
                let old = self.apertures.remove(&a).ok_or("unknown linear window")?;
                if !m.close_window(old.at)? {
                    let (plane, stride) = old.plane()?;
                    let data = m.view(old.at, stride * plane.height)?.to_vec();
                    plane.store(m, 0, &data, stride, (plane.width, plane.height))?;
                    m.marks.mark(plane.base, plane.extent);
                }
                0
            }
            GX2PatchDisplayList => {
                if let Err(reason) = renderer::patch(m, args) {
                    self.report(op, reason);
                }
                0
            }
            GX2SetGPUTimeout => {
                self.timeout = Some(a);
                0
            }
            GX2GetGPUTimeout => self.timeout.unwrap_or(10_000),
            GX2SetMiscParam => {
                self.params.insert(a, b);
                0
            }
            GX2GetMiscParam => self.params.get(&a).copied().unwrap_or_default(),
            GX2GetCurrentScanBuffer => {
                let words = self.scan_buffer(a)?;
                m.view(b, 4 * words.len())?;
                for (i, w) in words.iter().enumerate() {
                    m.set(b + 4 * i as u32, *w);
                }
                0
            }
            GX2MarkScanBufferCopied => {
                for (screen, bit) in [1, 4].into_iter().enumerate() {
                    if a & bit == 0 {
                        continue;
                    }
                    let words = self.scan_buffer(bit)?;
                    for (i, w) in words.iter().enumerate() {
                        m.set(SCRATCH + 4 * i as u32, *w);
                    }
                    let from = Surf::target(m, SCRATCH)?;
                    m.fill(SCRATCH, 4 * words.len(), 0)?;
                    if let Err(reason) = self.scan(from, screen, m) {
                        self.report(op, reason);
                    }
                }
                0
            }
            // Checks and messages for developers, and settings without an influence here.
            GX2RSetDebugOptions
            | GX2SetDefaultAllocator
            | GX2SetDebugMode
            | GX2SetVerifyLevel
            | GX2SetVerifyCallback
            | GX2SetAAMode
            | GX2SetHiStencilInfo
            | GX2DebugTagUserString
            | GX2DebugTagUserStringVA
            | GX2PrintGPUStatus
            | GX2WaitForFreeScanBuffer => 0,
            // Compute programs are not supported, so there is nothing that could use it.
            GX2SetComputeShader => 0,
            GX2QueryGetOcclusionResult => {
                #[cfg(feature = "host-gpu")]
                self.host.ask_query(a, m)?;
                let count = query_result(m, a)?;
                if let Some(count) = count
                    && b != 0
                {
                    m.view(b, 8)?;
                    m.set_long(b, count);
                }
                count.is_some().into()
            }
            _ => match surface::call(op.name(), args, m) {
                Some(Ok(result)) => result,
                // Titles also pass structures that they have not filled in.
                Some(Err(e)) => {
                    self.report(op, e);
                    0
                }
                None => return Err("GX2 operation not implemented".into()),
            },
        })
    }
    /// The low half of a 64-bit result.
    pub(super) fn low_result(&self, op: Op) -> Option<u32> {
        matches!(
            op,
            Op::GX2GetRetiredTimeStamp | Op::GX2GetLastSubmittedTimeStamp
        )
        .then_some(self.stamp as u32)
    }
}
