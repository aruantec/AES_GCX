//! Synthetic programs and buffers in guest memory, drawn through the calls of the library.
use crate::wiiu::{WiiU, tests as guest};
use std::sync::{Arc, MutexGuard, OnceLock};

const RGBA8: u32 = 0x1a;
const SRGB8: u32 = 0x41a;
const R32F: u32 = 0x80e;
const D32F: u32 = 0x80e;
const D24S8: u32 = 0x11;
/// Swizzle for all four components of a program.
const XYZW: u32 = 0o3210;
const QUADS: u32 = 19;
const RED: [f32; 4] = [1., 0., 0., 1.];
const GREEN: [f32; 4] = [0., 1., 0., 1.];

fn device() -> &'static (wgpu::Device, wgpu::Queue) {
    static DEVICE: OnceLock<(wgpu::Device, wgpu::Queue)> = OnceLock::new();
    DEVICE.get_or_init(|| {
        let device = another_device();
        device
            .0
            .on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| {
                panic!("host error: {e}");
            }));
        device
    })
}
fn another_device() -> (wgpu::Device, wgpu::Queue) {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .unwrap();
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: super::gpu_features(&adapter),
        required_limits: super::gpu_limits(&adapter),
        ..Default::default()
    }))
    .unwrap()
}

/// Control flow words and clauses, as the hardware has them.
#[derive(Default)]
struct Code {
    flow: Vec<[u32; 2]>,
    clauses: Vec<(usize, Vec<[u32; 2]>)>,
}
impl Code {
    /// Runs the fetch program.
    fn fetch(mut self) -> Self {
        self.flow.push([0, 19 << 23]);
        self
    }
    /// Samples into register 1 at the place in register 0. 16 is plain, 24 compares.
    fn sample(mut self, op: u32, unit: u32) -> Self {
        let words = [op | unit << 8, 1 | XYZW << 9 | 0xf << 28];
        let clause = vec![words, [unit << 15 | XYZW << 20, 0]];
        self.clauses.push((self.flow.len(), clause));
        self.flow.push([0, 1 << 23]);
        self
    }
    /// Copies the first uniform vector of a stage to register 1, from registers or block 2.
    fn uniform(mut self, block: bool) -> Self {
        let from = if block { 128 } else { 256 };
        let slots = (0..4).map(|i| {
            let last = u32::from(i == 3) << 31;
            [from | i << 10 | last, 1 << 4 | 25 << 7 | 1 << 21 | i << 29]
        });
        self.clauses.push((self.flow.len(), slots.collect()));
        let cache = if block { 2 << 22 | 2 << 30 } else { 0 };
        self.flow.push([cache, 3 << 18 | 8 << 26]);
        self
    }
    /// 0 is a color, 1 a position, 2 a parameter.
    fn export(mut self, target: u32, base: u32, gpr: u32) -> Self {
        self.flow
            .push([base | target << 13 | gpr << 15, XYZW | 40 << 23]);
        self
    }
    /// Writes a register to a stream buffer.
    fn stream(mut self, buffer: u32, gpr: u32) -> Self {
        self.flow
            .push([gpr << 15, 7 | 0xf << 12 | (32 + buffer) << 23]);
        self
    }
    /// Writes a register to the ring behind the program, `base` words into the item.
    fn ring(mut self, base: u32, gpr: u32) -> Self {
        self.flow.push([base | gpr << 15, 7 | 0xf << 12 | 38 << 23]);
        self
    }
    /// Reads a vector from the ring in front of the program. A component of register 0 has
    /// the place of the item, and `offset` counts bytes.
    fn from_ring(mut self, to: u32, component: u32, offset: u32) -> Self {
        let fetch = [2 << 5 | 5 << 8 | component << 24, to | XYZW << 9 | 1 << 21];
        self.clauses
            .push((self.flow.len(), vec![fetch, [offset, 0]]));
        self.flow.push([0, 2 << 23]);
        self
    }
    fn emit(mut self) -> Self {
        self.flow.push([0, 21 << 23]);
        self
    }
    fn bytes(mut self) -> Vec<u8> {
        self.flow.push([0, 1 << 21]);
        let mut all = self.flow;
        for (at, slots) in self.clauses {
            if all.len() % 2 != 0 {
                all.push([0; 2]);
            }
            all[at][0] |= all.len() as u32;
            all.extend(slots);
        }
        all.into_iter()
            .flatten()
            .flat_map(u32::to_le_bytes)
            .collect()
    }
}

struct Scene {
    app: WiiU,
    next: u32,
    _guard: MutexGuard<'static, ()>,
}

impl Scene {
    fn new() -> Self {
        let guard = crate::gpu::ADAPTER_TEST
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut app = guest::sample();
        let (device, queue) = device();
        app.set_gpu(device, queue);
        let mut new = Self {
            app,
            next: 0x1400_0000,
            _guard: guard,
        };
        new.app.process.cpu.gpr[1] = 0x1300_0000;
        new.call("GX2SetDefaultState", &[]);
        let vertex = Code::default().fetch().export(1, 60, 1).export(2, 0, 2);
        let at = new.vertex_program(vertex);
        new.call("GX2SetVertexShader", &[at]);
        new.pixels(Code::default().export(0, 0, 0));
        new.streams(&[[0, 0, 0, 0x813, 0, 0], [1, 0, 16, 0x813, 0, 0]]);
        new
    }
    fn alloc(&mut self, len: u32) -> u32 {
        let at = self.next.next_multiple_of(8192);
        self.next = at + len;
        at
    }
    fn words(&mut self, words: &[u32]) -> u32 {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
        self.data(&bytes)
    }
    fn data(&mut self, bytes: &[u8]) -> u32 {
        let at = self.alloc(bytes.len() as u32);
        self.app.process.mem.put(at, bytes).unwrap();
        self.app.process.mem.marks.mark(at, bytes.len());
        at
    }
    fn call(&mut self, name: &str, args: &[u32]) -> u32 {
        for (i, &v) in args.iter().enumerate().skip(8) {
            self.app
                .process
                .mem
                .set(0x1300_0008 + (i as u32 - 8) * 4, v);
        }
        guest::hle(&mut self.app, name, &args[..args.len().min(8)])
    }
    fn float(&mut self, name: &str, args: &[u32], f: &[f32]) -> u32 {
        for (i, &v) in f.iter().enumerate() {
            self.app.process.cpu.fpr[i + 1][0] = f64::from(v).to_bits();
        }
        self.call(name, args)
    }
    fn vertex_program(&mut self, code: Code) -> u32 {
        let code = code.bytes();
        let mut words = [0; 0x134 / 4];
        // One parameter with the name 0, two attributes at the locations 0 and 1.
        words[3] = 1;
        words[0x40 / 4] = 2;
        words[0x48 / 4] = 1;
        words[0xd0 / 4] = code.len() as u32;
        words[0xd4 / 4] = self.data(&code);
        self.words(&words)
    }
    fn pixels(&mut self, code: Code) {
        self.pixels_for(code, 1);
    }
    /// A bit for each target that the program writes.
    fn pixels_for(&mut self, code: Code, targets: u32) {
        let mask = (0..8)
            .filter(|i| targets >> i & 1 != 0)
            .fold(0, |m, i| m | 0xf << (4 * i));
        self.pixels_with(code, mask, targets);
    }
    /// The values for CB_SHADER_MASK and CB_SHADER_CONTROL.
    fn pixels_with(&mut self, code: Code, mask: u32, control: u32) {
        let code = code.bytes();
        let mut words = [0; 0xe8 / 4];
        words[4] = 1;
        words[37] = mask;
        words[38] = control;
        words[0xa4 / 4] = code.len() as u32;
        words[0xa8 / 4] = self.data(&code);
        let at = self.words(&words);
        self.call("GX2SetPixelShader", &[at]);
    }
    /// Location, buffer, offset, format, rate and divisor of attributes.
    /// Bit 8 of the last value of an attribute turns the byte swap off.
    fn streams(&mut self, list: &[[u32; 6]]) {
        let words: Vec<u32> = list
            .iter()
            .flat_map(|&[a, b, c, d, e, f]| {
                let swap = if f & 0x100 == 0 { 3 } else { 0 };
                [a, b, c, d, e, f & 0xff, 0x0001_0203, swap]
            })
            .collect();
        let count = list.len() as u32;
        let from = self.words(&words);
        let size = self.call("GX2CalcFetchShaderSizeEx", &[count, 0, 0]);
        let (at, code) = (self.alloc(32), self.alloc(size));
        self.call("GX2InitFetchShaderEx", &[at, code, count, from, 0, 0]);
        self.call("GX2SetFetchShader", &[at]);
    }
    /// A color or depth buffer, whose first part is a surface.
    fn surface(&mut self, format: u32, [w, h]: [u32; 2], slices: u32, aa: u32, tile: u32) -> u32 {
        let depth = matches!(format, D24S8) || tile & 0x100 != 0;
        let mut words = [0; 0xb0 / 4];
        let dim = if slices > 1 { 5 } else { 1 };
        let usage = if depth { 4 } else { 3 };
        words[..13].copy_from_slice(&[
            dim,
            w,
            h,
            slices,
            1,
            format,
            aa,
            usage,
            0,
            0,
            0,
            0,
            tile & 0xff,
        ]);
        // View of the first slice.
        words[0x7c / 4] = 1;
        let at = self.words(&words);
        self.call("GX2CalcSurfaceSizeAndAlignment", &[at]);
        let size = self.app.process.mem.word(at + 0x20);
        let image = self.alloc(size);
        self.app.process.mem.set(at + 0x24, image);
        at
    }
    /// Changes a word of the pixel program that is set.
    fn pixel_register(&mut self, at: u32, value: u32) {
        let at = self.app.process.video.state.pixel_shader + at;
        self.app.process.mem.set(at, value);
        self.app.process.mem.marks.mark(at, 4);
    }
    fn color(&mut self, size: [u32; 2]) -> u32 {
        self.surface(RGBA8, size, 1, 0, 4)
    }
    fn target(&mut self, color: u32, depth: u32, [w, h]: [u32; 2]) {
        self.call("GX2SetColorBuffer", &[color, 0]);
        if depth != 0 {
            self.call("GX2SetDepthBuffer", &[depth]);
        }
        self.float("GX2SetViewport", &[], &[0., 0., w as f32, h as f32, 0., 1.]);
        self.call("GX2SetScissor", &[0, 0, w, h]);
        self.call("GX2SetDepthOnlyControl", &[u32::from(depth != 0), 1, 3]);
    }
    /// Uses a color or depth buffer as the texture of unit 0.
    fn texture(&mut self, surface: u32, slices: u32, linear: bool) {
        let mut words = [0; 0x9c / 4];
        for (i, w) in words.iter_mut().enumerate().take(0x74 / 4) {
            *w = self.app.process.mem.word(surface + 4 * i as u32);
        }
        words[0x78 / 4] = 1;
        words[0x80 / 4] = slices;
        words[0x84 / 4] = 0x0001_0203;
        let at = self.words(&words);
        self.call("GX2InitTextureRegs", &[at]);
        self.call("GX2SetPixelTexture", &[at, 0]);
        let sampler = self.alloc(12);
        self.call("GX2InitSampler", &[sampler, 2, u32::from(linear)]);
        self.call("GX2SetPixelSampler", &[sampler, 0]);
    }
    fn clear(&mut self, color: u32, c: [f32; 4]) {
        self.float("GX2ClearColor", &[color], &c);
    }
    fn vertices(&mut self, list: &[([f32; 4], [f32; 4])]) {
        let words: Vec<u32> = list
            .iter()
            .flat_map(|(a, b)| a.iter().chain(b))
            .map(|v| v.to_bits())
            .collect();
        let at = self.words(&words);
        self.call("GX2SetAttribBuffer", &[0, 4 * words.len() as u32, 32, at]);
    }
    /// A rectangle in clip space.
    fn quad(&mut self, [x0, y0, x1, y1]: [f32; 4], z: f32, c: [f32; 4]) {
        self.vertices(&[
            ([x0, y0, z, 1.], c),
            ([x1, y0, z, 1.], c),
            ([x1, y1, z, 1.], c),
            ([x0, y1, z, 1.], c),
        ]);
        self.call("GX2DrawEx", &[QUADS, 4, 0, 1]);
    }
    /// The whole target with coordinates for a texture.
    fn textured(&mut self) {
        let v = |x: f32, y: f32| ([x * 2. - 1., 1. - y * 2., 0., 1.], [x, y, 0., 1.]);
        self.vertices(&[v(0., 0.), v(1., 0.), v(1., 1.), v(0., 1.)]);
        self.call("GX2DrawEx", &[QUADS, 4, 0, 1]);
    }
    /// The texels of a slice after a copy to a linear surface.
    fn read(&mut self, surface: u32, slice: u32) -> Vec<[u8; 4]> {
        let m = &mut self.app.process.mem;
        let [w, h, format] = [4, 8, 0x14].map(|at| m.word(surface + at));
        let linear = self.surface(format, [w, h], 1, 0, 1);
        self.call("GX2CopySurface", &[surface, 0, slice, linear, 0, 0]);
        self.call("GX2DrawDone", &[]);
        self.linear(linear)
    }
    fn linear(&mut self, linear: u32) -> Vec<[u8; 4]> {
        let m = &mut self.app.process.mem;
        let [w, h, size, image, pitch] = [4, 8, 0x20, 0x24, 0x3c].map(|at| m.word(linear + at));
        self.call("DCInvalidateRange", &[image, size]);
        let m = &self.app.process.mem;
        (0..h)
            .flat_map(|y| {
                m.view(image + y * pitch * 4, 4 * w as usize)
                    .unwrap()
                    .to_vec()
            })
            .collect::<Vec<_>>()
            .chunks_exact(4)
            .map(|c| c.try_into().unwrap())
            .collect()
    }
}

#[track_caller]
fn near(a: [u8; 4], b: [u8; 4]) {
    let far = a.iter().zip(b).any(|(a, b)| a.abs_diff(b) > 1);
    assert!(!far, "{a:?} instead of {b:?}");
}

#[test]
#[ignore = "requires a GPU"]
fn blends_and_masks_channels() {
    let mut s = Scene::new();
    let size = [40, 24];
    let color = s.color(size);
    s.target(color, 0, size);
    s.clear(color, [0., 0., 1., 1.]);
    let half = [1., 0., 0., 0.5];
    s.call("GX2SetColorControl", &[0xcc, 1, 0, 1]);
    s.call("GX2SetBlendControl", &[0, 4, 5, 0, 1, 1, 0, 0]);
    s.quad([-1., -1., 0., 1.], 0., half);
    // The factor is the constant alpha for all channels.
    s.float("GX2SetBlendConstantColor", &[], &[0.9, 0.9, 0.9, 0.25]);
    s.call("GX2SetBlendControl", &[0, 19, 20, 0, 0, 1, 0, 0]);
    s.quad([0., 0., 1., 1.], 0., GREEN);
    s.call("GX2SetColorControl", &[0xcc, 0, 0, 1]);
    s.call("GX2SetTargetChannelMasks", &[1, 0, 0, 0, 0, 0, 0, 0]);
    s.quad([0., -1., 1., 0.], 0., [1.; 4]);
    let out = s.read(color, 0);
    near(out[5 * 40 + 5], [128, 0, 128, 128]);
    near(out[5 * 40 + 30], [0, 64, 191, 255]);
    near(out[20 * 40 + 30], [255, 0, 255, 255]);
}

#[test]
#[ignore = "requires a GPU"]
fn runs_programs_in_their_own_buffers() {
    let mut s = Scene::new();
    let size = [16, 16];
    let color = s.color(size);
    s.target(color, 0, size);
    s.clear(color, [0., 0., 1., 1.]);
    // The same programs, but with the address at the end of the structures.
    let vertex = Code::default().fetch().export(1, 60, 1).export(2, 0, 2);
    let at = s.vertex_program(vertex);
    s.pixels(Code::default().export(0, 0, 0));
    let pixel = s.next - 0xe8;
    for (at, code, buffer) in [(at, 0xd4, 0x130), (pixel, 0xa8, 0xe4)] {
        let m = &mut s.app.process.mem;
        let program = m.word(at + code);
        m.set(at + code, 0);
        m.set(at + buffer, program);
        m.marks.mark(at, buffer as usize + 4);
    }
    s.call("GX2SetVertexShader", &[at]);
    s.call("GX2SetPixelShader", &[pixel]);
    s.quad([-1., -1., 1., 1.], 0., GREEN);
    let out = s.read(color, 0);
    assert!(out.iter().all(|c| *c == [0, 255, 0, 255]), "{:?}", out[0]);
}

#[test]
#[ignore = "requires a GPU"]
fn tests_depth_and_stencil() {
    let mut s = Scene::new();
    let size = [64, 32];
    let color = s.color(size);
    let depth = s.surface(D24S8, size, 1, 0, 4);
    s.target(color, depth, size);
    s.clear(color, [0., 0., 0., 1.]);
    s.float("GX2ClearDepthStencilEx", &[depth, 0, 3], &[1.]);
    s.quad([-1., -1., 0., 1.], -0.5, GREEN);
    s.quad([-1., -1., 1., 1.], 0.5, RED);
    let out = s.read(color, 0);
    assert_eq!([out[10], out[50]], [[0, 255, 0, 255], [255, 0, 0, 255]]);
    // Writes 7 to the stencil on the right and draws where it is.
    s.call("GX2SetStencilMask", &[255, 255, 7, 255, 255, 7]);
    s.call("GX2SetDepthStencilControl", &stencil(1, 0, 7, 7, 2));
    s.quad([0., -1., 1., 1.], 0., RED);
    s.call("GX2SetDepthStencilControl", &stencil(0, 0, 7, 2, 0));
    s.quad([-1., -1., 1., 1.], 0., [0., 0., 1., 1.]);
    let out = s.read(color, 0);
    assert_eq!([out[10], out[50]], [[0, 255, 0, 255], [0, 0, 255, 255]]);
}
/// Arguments of GX2SetDepthStencilControl with the stencil test on.
fn stencil(test: u32, write: u32, depth: u32, stencil: u32, pass: u32) -> [u32; 13] {
    [
        test, write, depth, 1, 0, stencil, pass, 0, 0, stencil, pass, 0, 0,
    ]
}

#[test]
#[ignore = "requires a GPU"]
fn draws_instances_with_divisors() {
    let mut s = Scene::new();
    let size = [16, 16];
    let color = s.color(size);
    s.target(color, 0, size);
    s.streams(&[[0, 0, 0, 0x813, 0, 0], [1, 1, 0, 0x0a, 1, 2]]);
    s.call("GX2SetColorControl", &[0xcc, 1, 0, 1]);
    s.call("GX2SetBlendControl", &[0, 1, 1, 0, 0, 1, 1, 0]);
    let colors = s.data(&[10, 0, 0, 1, 0, 20, 0, 1, 0, 0, 30, 1]);
    s.call("GX2SetAttribBuffer", &[1, 12, 4, colors]);
    s.clear(color, [0.; 4]);
    s.quad([0.; 4], 0., [0.; 4]);
    let c = [0.; 4];
    s.vertices(&[
        ([-1., -1., 0., 1.], c),
        ([1., -1., 0., 1.], c),
        ([1., 1., 0., 1.], c),
        ([-1., 1., 0., 1.], c),
    ]);
    s.call("GX2DrawEx", &[QUADS, 4, 0, 5]);
    assert_eq!(s.read(color, 0)[40], [20, 40, 30, 5]);
    s.clear(color, [0.; 4]);
    // The first instance is an element, the divisor counts from there.
    s.call("GX2DrawEx2", &[QUADS, 4, 0, 3, 1]);
    assert_eq!(s.read(color, 0)[40], [0, 40, 30, 3]);
}

/// Models bring fetch programs for the hardware along.
#[test]
#[ignore = "requires a GPU"]
fn runs_fetch_programs_of_the_hardware() {
    let mut s = Scene::new();
    let size = [16, 16];
    let color = s.color(size);
    s.target(color, 0, size);
    let fetch = |id: u32, slot: u32, component: u32, offset: u32, format: u32, swap: u32| {
        [
            1 | (component.min(1)) << 5 | (160 + slot) << 8 | component << 24,
            id | XYZW << 9 | format << 22,
            offset | swap << 16 | 1 << 19,
            0,
        ]
    };
    let mut code = vec![2, 3 << 23 | 1 << 10, 0, 20 << 23 | 1 << 21];
    // Four floats by vertex, four bytes for each two instances.
    code.extend(fetch(0, 0, 0, 0, 0x23 | 2 << 6, 2));
    code.extend(fetch(1, 1, 1, 0, 0x1a, 0));
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = s.data(&bytes);
    let at = s.words(&[0, 0, bytes.len() as u32, program, 2, 1, 2, 0]);
    s.call("GX2SetFetchShader", &[at]);
    s.call("GX2SetColorControl", &[0xcc, 1, 0, 1]);
    s.call("GX2SetBlendControl", &[0, 1, 1, 0, 0, 1, 1, 0]);
    let colors = s.data(&[10, 0, 0, 1, 0, 20, 0, 1, 0, 0, 30, 1]);
    s.call("GX2SetAttribBuffer", &[1, 12, 4, colors]);
    s.clear(color, [0.; 4]);
    let v = |x: f32, y: f32| ([x, y, 0., 1.], [0.; 4]);
    s.vertices(&[v(-1., -1.), v(1., -1.), v(1., 1.), v(-1., 1.)]);
    s.call("GX2DrawEx", &[QUADS, 4, 0, 5]);
    assert_eq!(s.read(color, 0)[40], [20, 40, 30, 5]);
}

#[test]
#[ignore = "requires a GPU"]
fn draws_every_kind_of_index_and_primitive() {
    let mut s = Scene::new();
    let size = [32, 32];
    let color = s.color(size);
    s.target(color, 0, size);
    let v = |x: f32, y: f32| ([x, y, 0., 1.], GREEN);
    // Vertex 0 and 1 are not part of the rectangle.
    let quad = [
        v(5., 5.),
        v(5., 5.),
        v(-1., -1.),
        v(1., -1.),
        v(1., 1.),
        v(-1., 1.),
    ];
    s.vertices(&quad);
    let strip = [0u32, 1, 3, 2];
    let fan = [0u32, 1, 2, 3];
    for (mode, list) in [(QUADS, fan), (5, fan), (6, strip)] {
        for kind in [0, 1, 4, 9] {
            let bytes: Vec<u8> = match kind {
                0 => list
                    .iter()
                    .flat_map(|&i| (i as u16).to_le_bytes())
                    .collect(),
                1 => list.iter().flat_map(|i| i.to_le_bytes()).collect(),
                4 => list
                    .iter()
                    .flat_map(|&i| (i as u16).to_be_bytes())
                    .collect(),
                _ => list.iter().flat_map(|i| i.to_be_bytes()).collect(),
            };
            let at = s.data(&bytes);
            s.clear(color, [0.; 4]);
            s.call("GX2DrawIndexedEx", &[mode, 4, kind, at, 2, 1]);
            let out = s.read(color, 0);
            assert!(out.iter().all(|c| *c == [0, 255, 0, 255]), "{mode} {kind}");
        }
    }
    // The smallest index is not the first vertex.
    let at = s.data(&[2u16, 3, 4, 5].map(u16::to_be_bytes).concat());
    s.clear(color, [0.; 4]);
    s.call("GX2DrawIndexedEx", &[QUADS, 4, 4, at, 0, 1]);
    let out = s.read(color, 0);
    assert!(out.iter().all(|c| *c == [0, 255, 0, 255]));
    // A restart keeps both strips apart.
    let v = |x: f32, y: f32| ([x, y, 0., 1.], RED);
    s.vertices(&[
        v(-1., -1.),
        v(-1., 1.),
        v(-0.5, -1.),
        v(0.5, 1.),
        v(1., -1.),
        v(1., 1.),
    ]);
    let list = [0u16, 1, 2, 0xffff, 3, 4, 5].map(u16::to_be_bytes).concat();
    let at = s.data(&list);
    s.clear(color, [0.; 4]);
    s.call("GX2DrawIndexedEx", &[6, 7, 4, at, 0, 1]);
    let out = s.read(color, 0);
    assert_eq!(
        [out[16 * 32], out[16 * 32 + 16], out[16 * 32 + 30]].map(|c| c[0]),
        [255, 0, 255]
    );
}

#[test]
#[ignore = "requires a GPU"]
fn samples_what_was_drawn_and_what_memory_has() {
    let mut s = Scene::new();
    let size = [32, 32];
    let (a, b) = (s.color(size), s.color(size));
    s.target(a, 0, size);
    s.clear(a, RED);
    s.quad([-1., 0., 1., 1.], 0., GREEN);
    s.pixels(Code::default().sample(16, 0).export(0, 0, 1));
    s.texture(a, 1, false);
    s.target(b, 0, size);
    s.textured();
    let out = s.read(b, 0);
    assert_eq!([out[3], out[31 * 32]], [[0, 255, 0, 255], [255, 0, 0, 255]]);

    // Data of the processor in a linear texture.
    let linear = s.surface(RGBA8, size, 1, 0, 1);
    let [image, len] = [0x24, 0x20].map(|at| s.app.process.mem.word(linear + at));
    s.texture(linear, 1, false);
    for value in [0x1122_3344u32, 0x5566_7788] {
        let data = value.to_be_bytes().repeat(len as usize / 4);
        for (i, w) in data.chunks_exact(4).enumerate() {
            let word = u32::from_be_bytes(w.try_into().unwrap());
            s.app.process.mem.set(image + 4 * i as u32, word);
        }
        s.call("DCFlushRange", &[image, len]);
        s.textured();
        assert_eq!(s.read(b, 0)[77], value.to_be_bytes());
    }

    // The target itself as a texture shows the contents so far.
    s.target(a, 0, size);
    s.texture(a, 1, false);
    s.call("GX2SetColorControl", &[0xcc, 1, 0, 1]);
    s.call("GX2SetBlendControl", &[0, 1, 1, 0, 0, 1, 1, 0]);
    s.clear(a, [0.25, 0., 0., 0.]);
    s.textured();
    near(s.read(a, 0)[5], [128, 0, 0, 0]);
}

/// A small pass without depth has the size of the console at each scale, and reads the average
/// of a larger scene. One texel for each pixel would miss or repeat thin lines.
#[test]
#[ignore = "requires a GPU"]
fn effects_read_the_average_of_a_larger_scene() {
    let mut s = Scene::new();
    let size = [32, 32];
    s.app.set_scale(4);
    let (scene, effect) = (s.color(size), s.color(size));
    let depth = s.surface(D24S8, size, 1, 0, 4);
    s.target(scene, depth, size);
    s.clear(scene, [0., 0., 0., 1.]);
    s.float("GX2ClearDepthStencilEx", &[depth, 0, 3], &[1.]);
    // The left half of column 16 and one quarter of column 20.
    s.quad([0., -1., 1. / 32., 1.], 0., RED);
    s.quad([0.25, -1., 0.25 + 1. / 64., 1.], 0., RED);
    s.pixels(Code::default().sample(16, 0).export(0, 0, 1));
    s.texture(scene, 1, false);
    s.target(effect, 0, size);
    s.textured();
    let out = s.read(effect, 0);
    for (x, red) in [(15, 0), (16, 128), (17, 0), (20, 64), (21, 0)] {
        near(out[5 * 32 + x], [red, 0, 0, 255]);
    }
}

#[test]
#[ignore = "requires a GPU"]
fn samples_depth_and_slices() {
    let mut s = Scene::new();
    let size = [32, 32];
    let color = s.color(size);
    let depth = s.surface(D32F, size, 4, 0, 0x104);
    // Slice 2 of a depth buffer, as for shadows.
    s.app.process.mem.set(depth + 0x78, 2);
    s.target(color, depth, size);
    s.float("GX2ClearDepthStencilEx", &[depth, 0, 3], &[1.]);
    s.quad([-1., -1., 0., 1.], -0.5, RED);
    s.call("GX2SetDepthOnlyControl", &[0, 0, 7]);
    s.pixels(Code::default().sample(16, 0).export(0, 0, 1));
    s.texture(depth, 4, false);
    let v = |x: f32, y: f32| ([x * 2. - 1., 1. - y * 2., 0., 1.], [x, y, 2., 1.]);
    s.vertices(&[v(0., 0.), v(1., 0.), v(1., 1.), v(0., 1.)]);
    s.call("GX2DrawEx", &[QUADS, 4, 0, 1]);
    let out = s.read(color, 0);
    near([out[5][0]; 4], [64; 4]);
    near([out[25][0]; 4], [255; 4]);
}

#[test]
#[ignore = "requires a GPU"]
fn special_linear_copies_are_in_memory_at_once() {
    let mut s = Scene::new();
    let mut last = 0;
    // The second one replaces a larger one in the same memory.
    for (size, c) in [([64, 48], RED), ([32, 24], GREEN)] {
        let color = s.color(size);
        s.clear(color, c);
        let linear = s.surface(RGBA8, size, 1, 0, 16);
        let m = &mut s.app.process.mem;
        if last != 0 {
            m.set(linear + 0x24, last);
        }
        last = m.word(linear + 0x24);
        s.call("GX2CopySurface", &[color, 0, 0, linear, 0, 0]);
        let want = c.map(|v| (v * 255.) as u8);
        assert!(s.linear(linear).iter().all(|o| *o == want));
    }
}

#[test]
#[ignore = "requires a GPU"]
fn copies_between_views_of_the_same_memory() {
    let mut s = Scene::new();
    let size = [32, 32];
    let float = s.surface(R32F, size, 1, 0, 4);
    s.target(float, 0, size);
    s.clear(float, [0.; 4]);
    s.quad([-1., -1., 1., 1.], 0., [1.5, 0., 0., 0.]);
    // The same memory as four bytes.
    let words: Vec<u32> = (0..0xb0 / 4)
        .map(|i| s.app.process.mem.word(float + 4 * i))
        .collect();
    let bytes = s.words(&words);
    s.app.process.mem.set(bytes + 0x14, RGBA8);
    s.pixels(Code::default().sample(16, 0).export(0, 0, 1));
    s.texture(bytes, 1, false);
    let color = s.color(size);
    s.target(color, 0, size);
    s.textured();
    assert_eq!(s.read(color, 0)[99], 1.5f32.to_le_bytes());
    // A surface that covers the same memory in another way.
    let half = s.words(&words);
    for (at, v) in [(4, 16), (8, 16), (0x14, SRGB8)] {
        s.app.process.mem.set(half + at, v);
    }
    s.call("GX2CalcSurfaceSizeAndAlignment", &[half]);
    s.texture(half, 1, false);
    s.textured();
    let out = s.read(color, 0);
    assert_eq!(out[99][0..2], [0, 0]);
    assert_eq!(out[99][3], 63);
}

/// Writing back older contents must not replace later ones in the same memory.
#[test]
#[ignore = "requires a GPU"]
fn keeps_later_contents_of_shared_memory() {
    let mut s = Scene::new();
    let old = s.color([128, 128]);
    s.target(old, 0, [128, 128]);
    s.clear(old, RED);
    s.quad([-1., -1., 1., 1.], 0., RED);
    let image = s.app.process.mem.word(old + 0x24);
    let at = |s: &mut Scene, size: [u32; 2], offset: u32| {
        let new = s.color(size);
        s.app.process.mem.set(new + 0x24, image + offset);
        new
    };
    let new = at(&mut s, [32, 32], 0);
    s.target(new, 0, [32, 32]);
    s.clear(new, GREEN);
    s.quad([-1., -1., 1., 1.], 0., GREEN);
    // This one shares memory with the old one only.
    let other = at(&mut s, [32, 32], 0x8000);
    let color = s.color([32, 32]);
    s.pixels(Code::default().sample(16, 0).export(0, 0, 1));
    s.target(color, 0, [32, 32]);
    s.texture(other, 1, false);
    s.textured();
    assert_eq!(s.read(color, 0)[40], [255, 0, 0, 255]);
    s.texture(new, 1, false);
    s.textured();
    assert_eq!(s.read(color, 0)[40], [0, 255, 0, 255]);
}

#[test]
#[ignore = "requires a GPU"]
fn resolves_samples() {
    let mut s = Scene::new();
    let size = [32, 32];
    let fine = s.surface(RGBA8, size, 1, 2, 4);
    let color = s.color(size);
    s.target(fine, 0, size);
    s.clear(fine, [0.; 4]);
    let v = |x: f32, y: f32| ([x, y, 0., 1.], [1.; 4]);
    s.vertices(&[v(-1., -1.), v(1., 1.), v(-1., 1.)]);
    s.call("GX2DrawEx", &[4, 3, 0, 1]);
    s.call("GX2ResolveAAColorBuffer", &[fine, color, 0, 0]);
    let out = s.read(color, 0);
    assert_eq!([out[0], out[32 * 32 - 1]], [[255; 4], [0; 4]]);
    // The edge goes from the lower left to the upper right.
    let edge = (0..32).map(|i| out[i * 32 + 31 - i][0]);
    assert!(edge.filter(|c| (20..235).contains(c)).count() > 20);
}

#[test]
#[ignore = "requires a GPU"]
fn reads_uniform_blocks_and_registers() {
    let mut s = Scene::new();
    let size = [16, 16];
    let color = s.color(size);
    s.target(color, 0, size);
    let vector = |v: [f32; 4]| v.map(f32::to_bits);
    s.call("GX2SetShaderModeEx", &[1, 48, 64, 0, 0, 200, 192]);
    s.pixels(Code::default().uniform(true).export(0, 0, 1));
    // Blocks are little endian as programs swap them.
    let words = vector([0.2, 0.4, 0.6, 1.]).map(u32::swap_bytes);
    let block = s.words(&words);
    s.call("GX2SetPixelUniformBlock", &[2, 16, block]);
    s.textured();
    assert_eq!(s.read(color, 0)[0], [51, 102, 153, 255]);
    let red = 1f32.to_bits().swap_bytes();
    s.app.process.mem.set(block, red);
    s.call("GX2Invalidate", &[0x44, block, 16]);
    s.textured();
    assert_eq!(s.read(color, 0)[0], [255, 102, 153, 255]);
    s.call("GX2SetShaderModeEx", &[0, 48, 64, 0, 0, 200, 192]);
    s.pixels(Code::default().uniform(false).export(0, 0, 1));
    for v in [[0.2, 0., 0., 1.], [0., 0.2, 0., 1.]] {
        let at = s.words(&vector(v));
        s.call("GX2SetPixelUniformReg", &[0, 4, at]);
        s.textured();
        near(s.read(color, 0)[0], v.map(|v| (v * 255.) as u8));
    }
}

/// Surfaces in slots that the program does not write do not limit a draw.
#[test]
#[ignore = "requires a GPU"]
fn unwritten_targets_do_not_matter() {
    let mut s = Scene::new();
    let (color, old) = (s.color([64, 64]), s.color([8, 8]));
    s.target(color, 0, [64, 64]);
    s.clear(color, [0.; 4]);
    s.clear(old, GREEN);
    s.call("GX2SetColorBuffer", &[old, 1]);
    s.call("GX2SetTargetChannelMasks", &[15; 8]);
    s.quad([-1., -1., 1., 1.], 0., RED);
    let out = s.read(color, 0);
    assert_eq!([out[0], out[64 * 64 - 1]], [[255, 0, 0, 255]; 2]);
    assert_eq!(s.read(old, 0)[0], [0, 255, 0, 255]);
}

#[test]
#[ignore = "requires a GPU"]
fn scan_buffers_convert_between_linear_and_srgb() {
    let mut s = Scene::new();
    let size = [64, 32];
    for (from, to, shown) in [
        (RGBA8, RGBA8, 0x804020),
        (RGBA8, SRGB8, 0xbc8963),
        (0x19, SRGB8, 0xbc8963),
        // Clears write the curve to the color buffer already.
        (SRGB8, SRGB8, 0xbc8963),
        (SRGB8, RGBA8, 0x804020),
    ] {
        let color = s.surface(from, size, 1, 0, 4);
        s.target(color, 0, size);
        s.clear(color, [128. / 255., 64. / 255., 32. / 255., 1.]);
        s.call("GX2SetTVBuffer", &[0x4d00_0000, 0x70_8000, 3, to, 2]);
        s.call("GX2CopyColorBufferToScanBuffer", &[color, 1]);
        s.call("GX2SwapScanBuffers", &[]);
        assert!(s.app.process.video.vsync(0));
        let pixel = s.app.frame().0[0];
        let parts = |v: u32| [v >> 16 & 255, v >> 8 & 255, v & 255, 255].map(|v| v as u8);
        near(parts(pixel), parts(shown));
    }
}

/// Titles leave any alpha in the picture. An application that blends it would show what is
/// behind.
#[test]
#[ignore = "requires a GPU"]
fn pictures_have_no_transparent_places() {
    let mut s = Scene::new();
    let size = [1280, 720];
    let color = s.color(size);
    s.target(color, 0, size);
    s.clear(color, [0., 0., 1., 0.]);
    s.quad([-1., 0., 0., 1.], 0., [1., 0., 0., 0.5]);
    s.call("GX2CopyColorBufferToScanBuffer", &[color, 1]);
    s.call("GX2SwapScanBuffers", &[]);
    assert!(s.app.process.video.vsync(0));
    let texture = s.app.texture().unwrap().clone();
    let front = s.app.process.video.host.front.as_ref().unwrap();
    let shown = front.worker.read(&texture);
    assert_eq!(shown[..4], [255, 0, 0, 255]);
    assert_eq!(shown[shown.len() - 4..], [0, 0, 255, 255]);
    // The title still finds its own alpha.
    let own = s.read(color, 0);
    assert_eq!(own[own.len() - 1], [0, 0, 255, 0]);
}

#[test]
#[ignore = "requires a GPU"]
fn shows_pictures_without_the_processor() {
    let mut s = Scene::new();
    let size = [1280, 720];
    for scale in [1, 2] {
        s.app.set_scale(scale);
        let color = s.color(size);
        s.target(color, 0, size);
        s.clear(color, [0., 0., 1., 1.]);
        s.quad([-1., 0., 0., 1.], 0., RED);
        s.call("GX2CopyColorBufferToScanBuffer", &[color, 1]);
        s.call("GX2SwapScanBuffers", &[]);
        assert!(s.app.process.video.vsync(0));
        let texture = s.app.texture().unwrap();
        assert_eq!([texture.width(), texture.height()], size.map(|v| v * scale));
        assert_eq!(texture.format(), wgpu::TextureFormat::Rgba8Unorm);
        assert_eq!(s.app.picture_size(), Some(size));
        let (pixels, w, h) = s.app.frame();
        assert_eq!([w, h], [1280, 720]);
        assert_eq!(
            [pixels[0], pixels[1279], pixels[719 * 1280]],
            [0xff0000, 0xff, 0xff]
        );
        // Only the texture has this until something needs it in memory.
        let image = s.app.process.mem.word(color + 0x24);
        assert_eq!(s.app.process.mem.word(image), 0);
        s.quad([-1., -1., 1., 1.], 0., GREEN);
        let state = s.app.save_state().unwrap();
        s.clear(color, [0.; 4]);
        s.app.load_state(&state).unwrap();
        assert_eq!(s.read(color, 0)[5], [0, 255, 0, 255]);
        assert_eq!(s.app.frame().0[0], 0xff0000);
    }
}

#[test]
#[ignore = "requires a GPU"]
fn the_processor_reads_targets_through_a_window() {
    let mut s = Scene::new();
    let size = [64, 32];
    let out = s.alloc(8);
    for scale in [1, 2] {
        s.app.set_scale(scale);
        let (color, other) = (s.color(size), s.color(size));
        for i in 0..8u8 {
            s.target(color, 0, size);
            s.clear(color, [0.; 4]);
            s.quad([-1., -1., 1., 1.], 0., [f32::from(i) / 255., 0., 0., 1.]);
            s.target(other, 0, size);
            s.clear(other, [0.; 4]);
            s.quad([-1., -1., 1., 1.], 0., RED);
            s.quad([-1., -1., 1., 1.], 0., GREEN);
            // The host copies the contents before if the last pictures needed them. It
            // starts again after a state.
            let front = s.app.process.video.host.front.as_ref().unwrap();
            assert_eq!(front.images.ahead(), usize::from(i % 7 != 0), "{i}");
            let mut right = [i, 0, 0, 255];
            if i == 5 {
                // These are not the last ones here.
                s.target(color, 0, size);
                s.quad([0., -1., 1., 1.], 0., GREEN);
                right = [0, 255, 0, 255];
            }
            s.call(
                "GX2AllocateTilingApertureEx",
                &[color, 0, 0, 0, out, out + 4],
            );
            let read = |s: &mut Scene, at: u32, x: u32, y: u32| {
                let pitch = s.app.process.mem.word(color + 0x3c);
                s.app
                    .process
                    .mem
                    .word(at + 4 * (y * pitch + x))
                    .to_be_bytes()
            };
            let at = s.app.process.mem.word(out);
            assert_eq!(read(&mut s, at, 3, 3), [i, 0, 0, 255], "{i}");
            assert_eq!(read(&mut s, at, 60, 30), right, "{i}");
            if i == 6 {
                // A state has the window, too.
                s.app.process.mem.set(at, 0x0102_0304);
                let state = s.app.save_state().unwrap();
                s.app.load_state(&state).unwrap();
                assert_eq!(read(&mut s, at, 60, 30), right);
                assert_eq!(read(&mut s, at, 0, 0), [1, 2, 3, 4]);
            }
            s.call("GX2FreeTilingAperture", &[at]);
            s.call("GX2SwapScanBuffers", &[]);
            assert_eq!(s.app.process.mem.fault, None);
        }
        assert_eq!(s.read(color, 0)[5], [7, 0, 0, 255]);
    }
}

#[test]
#[ignore = "requires a GPU"]
fn draws_points_with_a_size_and_repeats_color_zero() {
    let mut s = Scene::new();
    let size = [32, 32];
    let (a, b) = (s.color(size), s.color(size));
    s.target(a, 0, size);
    s.call("GX2SetColorBuffer", &[b, 1]);
    s.clear(a, [0.; 4]);
    s.clear(b, [0.; 4]);
    // Every target gets the first color.
    s.call("GX2SetColorControl", &[0xcc, 0, 1, 1]);
    s.float("GX2SetPointSize", &[], &[8., 8.]);
    s.vertices(&[([-0.5, 0.5, 0., 1.], RED), ([0.5, -0.5, 0., 1.], GREEN)]);
    s.call("GX2DrawEx", &[1, 2, 0, 1]);
    for target in [a, b] {
        let out = s.read(target, 0);
        let count = |c: [u8; 4]| out.iter().filter(|o| **o == c).count();
        assert_eq!([count([255, 0, 0, 255]), count([0, 255, 0, 255])], [64, 64]);
        assert_eq!(
            [out[4 * 32 + 4], out[3 * 32 + 4]],
            [[255, 0, 0, 255], [0; 4]]
        );
    }
}

/// The last vertex has three of four values in the buffer.
#[test]
#[ignore = "requires a GPU"]
fn fetches_vertices_that_end_with_the_buffer() {
    let mut s = Scene::new();
    let color = s.color([32, 32]);
    s.target(color, 0, [32, 32]);
    s.clear(color, [0.; 4]);
    s.streams(&[[0, 0, 0, 0x813, 0, 0], [1, 1, 0, 0x813, 0, 0]]);
    let places = [[-1., 1.], [-1., -1.], [1., -1.], [1., 1.0f32]];
    let words = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let places = places.map(|[x, y]| [x, y, 0., 1.]).concat();
    let colors = [[1., 0., 1.]; 4].concat();
    let (places, colors) = (s.words(&words(&places)), s.words(&words(&colors)));
    s.call("GX2SetAttribBuffer", &[0, 64, 16, places]);
    s.call("GX2SetAttribBuffer", &[1, 48, 12, colors]);
    s.call("GX2DrawEx", &[QUADS, 4, 0, 1]);
    let out = s.read(color, 0);
    for corner in [0, 31, 31 * 32, 31 * 33] {
        near([out[corner][0], 0, out[corner][2], 0], [255, 0, 255, 0]);
    }
}

#[test]
#[ignore = "requires a GPU"]
fn draws_points_with_indices_and_instances() {
    let mut s = Scene::new();
    let color = s.color([32, 32]);
    s.target(color, 0, [32, 32]);
    s.float("GX2SetPointSize", &[], &[8., 8.]);
    // The place by vertex, the color by instance.
    s.streams(&[[0, 0, 0, 0x813, 0, 0], [1, 1, 0, 0x813, 1, 1]]);
    let blue = [0., 0., 1., 1.];
    let corners = [[-0.5, 0.5], [0.5, 0.5], [-0.5, -0.5], [0.5, -0.5f32]];
    let places: Vec<u32> = corners
        .iter()
        .flat_map(|&[x, y]| [x, y, 0., 1.].map(f32::to_bits))
        .collect();
    let colors: Vec<u32> = [RED, GREEN, blue]
        .iter()
        .flat_map(|c| c.map(f32::to_bits))
        .collect();
    let (places, colors) = (s.words(&places), s.words(&colors));
    s.call("GX2SetAttribBuffer", &[0, 64, 16, places]);
    s.call("GX2SetAttribBuffer", &[1, 48, 16, colors]);
    // Colors of the instances add up.
    s.call("GX2SetColorControl", &[0xcc, 1, 0, 1]);
    s.call("GX2SetBlendControl", &[0, 1, 1, 0, 0, 1, 1, 0]);
    let list = s.data(&[2u16, 0].map(u16::to_be_bytes).concat());
    let check = |s: &mut Scene, name: &str, args: &[u32], want: [[u8; 4]; 4]| {
        s.clear(color, [0.; 4]);
        s.call(name, args);
        let out = s.read(color, 0);
        assert_eq!(
            [8 * 32 + 8, 8 * 32 + 24, 24 * 32 + 8, 24 * 32 + 24].map(|i: usize| out[i]),
            want,
            "{name} {args:?}"
        );
        let drawn = out.iter().filter(|o| **o != [0; 4]).count();
        assert_eq!(drawn, 64 * want.iter().filter(|w| **w != [0; 4]).count());
    };
    let (none, red) = ([0; 4], [255, 0, 0, 255]);
    let yellow = [255, 255, 0, 255];
    let indexed = "GX2DrawIndexedEx";
    check(&mut s, "GX2DrawEx", &[1, 3, 1, 1], [none, red, red, red]);
    check(
        &mut s,
        "GX2DrawEx",
        &[1, 2, 1, 2],
        [none, yellow, yellow, none],
    );
    check(
        &mut s,
        indexed,
        &[1, 2, 4, list, 0, 1],
        [red, none, red, none],
    );
    // The first vertex moves the indices.
    check(
        &mut s,
        indexed,
        &[1, 2, 4, list, 1, 3],
        [none, [255; 4], none, [255; 4]],
    );
    // A triangle of the same vertices does not use the copies for the points.
    s.clear(color, [0.; 4]);
    s.call("GX2DrawEx", &[4, 3, 0, 1]);
    let out = s.read(color, 0);
    assert_eq!([out[10 * 32 + 10], out[22 * 32 + 22]], [red, none]);
}

#[test]
#[ignore = "requires a GPU"]
fn draws_whole_rectangles_from_three_vertices() {
    let mut s = Scene::new();
    let size = [32, 32];
    let color = s.color(size);
    s.target(color, 0, size);
    s.clear(color, [0.; 4]);
    // The color says where in the rectangle a pixel is.
    let v = |x: f32, y: f32, u: f32, v: f32| ([x, y, 0., 1.], [u, v, 0., 1.]);
    let corners = |left: f32, bottom: f32| {
        [[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
            .map(|[x, y]| v(left + x * 0.5, bottom + y * 0.5, x, y))
    };
    // Any corner can be the missing one.
    let mut list = vec![];
    let places = [[-1., -1.], [0., -1.], [-1., 0.], [0., 0.]];
    for (missing, [x, y]) in places.into_iter().enumerate() {
        let all = corners(x, y);
        list.extend((1..4).map(|i| all[(missing + i) % 4]));
    }
    s.vertices(&list);
    s.call("GX2DrawEx", &[17, 12, 0, 1]);
    let out = s.read(color, 0);
    let mut filled = 0;
    for (i, c) in out.iter().enumerate() {
        let (x, y) = (i % 32, 31 - i / 32);
        if x % 16 < 8 && y % 16 < 8 {
            let part = |v: usize| ((v % 16) as f32 + 0.5) / 8. * 255.;
            near(*c, [part(x) as u8, part(y) as u8, 0, 255]);
            filled += 1;
        } else {
            assert_eq!(*c, [0; 4]);
        }
    }
    assert_eq!(filled, 256);
    // The first vertex counts, too.
    s.clear(color, [0.; 4]);
    s.call("GX2DrawEx", &[17, 3, 3, 1]);
    let out = s.read(color, 0);
    let filled = |c: &[u8; 4]| *c != [0; 4];
    assert_eq!(out.iter().filter(|c| filled(c)).count(), 64);
    assert!(filled(&out[31 * 32 + 16]));
    // The number of the first instance selects the data of instances.
    s.streams(&[[0, 0, 0, 0x813, 0, 0], [1, 1, 0, 0x0a, 1, 1]]);
    let colors = s.data(&[255, 0, 0, 255, 0, 255, 0, 255]);
    s.call("GX2SetAttribBuffer", &[1, 8, 4, colors]);
    for (first, color_of) in [(0, [255, 0, 0, 255]), (1, [0, 255, 0, 255])] {
        s.clear(color, [0.; 4]);
        s.call("GX2DrawEx2", &[17, 3, 0, 1, first]);
        let out = s.read(color, 0);
        let count = out.iter().filter(|c| **c == color_of).count();
        assert!(count > 20, "{count} pixels from instance {first}");
    }
}

/// Export n goes to the n-th target that has bits in CB_SHADER_MASK.
#[test]
#[ignore = "requires a GPU"]
fn puts_color_exports_where_the_shader_mask_has_bits() {
    let mut s = Scene::new();
    let size = [16, 16];
    let targets = [0; 4].map(|_: i32| s.color(size));
    s.target(targets[0], 0, size);
    for (i, &t) in targets.iter().enumerate() {
        s.call("GX2SetColorBuffer", &[t, i as u32]);
    }
    let second = s.words(&[0.2f32, 0.4, 0.6, 0.8].map(f32::to_bits));
    s.call("GX2SetPixelUniformReg", &[0, 4, second]);
    let a = [255, 0, 0, 51];
    let b = [51, 102, 153, 204];
    let old = [0, 0, 255, 255];
    for (mask, expected) in [
        (0x00ff, [a, b, old, old]),
        (0x0f0f, [a, old, b, old]),
        (0xf0f0, [old, a, old, b]),
        // One target too few, and none at all.
        (0x0f00, [old, old, a, old]),
        (0, [old; 4]),
        // Components without a bit are 0, or 1 for alpha.
        (0x7001, [[255, 0, 0, 255], old, old, [51, 102, 153, 255]]),
        (0x00a8, [[0, 0, 0, 51], [0, 102, 0, 204], old, old]),
    ] {
        for &t in &targets {
            s.clear(t, [0., 0., 1., 1.]);
        }
        let code = Code::default().uniform(false);
        s.pixels_with(code.export(0, 0, 0).export(0, 1, 1), mask, 0);
        s.quad([-1., -1., 1., 1.], 0., [1., 0., 0., 0.2]);
        assert_eq!(targets.map(|t| s.read(t, 0)[100]), expected, "{mask:x}");
    }
}

#[test]
#[ignore = "requires a GPU"]
fn skips_what_it_cannot_draw() {
    let mut s = Scene::new();
    let size = [16, 16];
    let color = s.color(size);
    s.target(color, 0, size);
    s.clear(color, GREEN);
    // A clause of vertex fetches in a pixel program is not known.
    let mut code = Code::default();
    code.flow.push([0, 63 << 23]);
    s.pixels(code);
    s.textured();
    s.pixels(Code::default().export(0, 0, 0));
    s.call("GX2SetScissor", &[8, 0, 8, 16]);
    s.quad([-1., -1., 1., 1.], 0., RED);
    let out = s.read(color, 0);
    assert_eq!([out[0], out[9]], [[0, 255, 0, 255], [255, 0, 0, 255]]);
}

#[test]
#[ignore = "requires a GPU"]
fn draws_with_a_geometry_program() {
    let mut s = Scene::new();
    let size = [40, 24];
    let color = s.color(size);
    s.target(color, 0, size);
    s.clear(color, [0., 0., 0., 1.]);
    let plain = s.app.process.video.state.vertex_shader;
    let vertex = s.vertex_program(Code::default().fetch().ring(0, 1).ring(4, 2));
    s.app.process.mem.set(vertex + 0x10c, 8);
    // Each corner of a triangle gets the color of the next one.
    let mut program = Code::default();
    for (i, component) in [0, 1, 3].into_iter().enumerate() {
        let next = [1, 3, 0][i];
        program = program.from_ring(3, component, 0).from_ring(4, next, 16);
        program = program.ring(8 * i as u32, 3).ring(8 * i as u32 + 4, 4);
        program = program.emit();
    }
    let copy = Code::default().from_ring(1, 0, 0).from_ring(2, 0, 16);
    let copy = copy.export(1, 60, 1).export(2, 0, 2);
    let mut words = [0; 0xc0 / 4];
    (words[1], words[5], words[7], words[0x88 / 4]) = (2, 8, 1, 24);
    for (at, code) in [(0x4c / 4, program), (0x54 / 4, copy)] {
        let code = code.bytes();
        words[at] = code.len() as u32;
        words[at + 1] = s.data(&code);
    }
    let geometry = s.words(&words);
    s.call("GX2SetVertexShader", &[vertex]);
    s.call("GX2SetGeometryShader", &[geometry]);
    s.call("GX2SetShaderModeEx", &[2, 48, 64, 64, 32, 48, 48]);
    // The color of the middle of a triangle does not tell whose it is, that of a corner does.
    let v = |x, y, c| ([x, y, 0., 1.], c);
    let blue = [0., 0., 1., 1.];
    s.vertices(&[
        v(-1., 1., RED),
        v(1., 1., GREEN),
        v(-1., -1., blue),
        v(-1., -1., [1.; 4]),
        v(1., 1., [1.; 4]),
        v(1., -1., [1.; 4]),
    ]);
    s.call("GX2DrawEx", &[4, 3, 0, 1]);
    // The second triangle through its first vertex.
    s.call("GX2DrawEx", &[4, 3, 3, 1]);
    // Programs without one still find their vertices.
    s.call("GX2SetShaderModeEx", &[1, 48, 64, 0, 0, 200, 192]);
    s.call("GX2SetVertexShader", &[plain]);
    s.quad([-0.1, -0.1, 0.1, 0.1], 0., RED);
    let out = s.read(color, 0);
    let at = |x: usize, y: usize| out[y * 40 + x];
    let most = |c: [u8; 4]| (0..3).max_by_key(|&i| c[i]).unwrap();
    assert_eq!(most(at(1, 0)), 1, "{:?}", at(1, 0));
    assert_eq!(most(at(37, 0)), 2, "{:?}", at(37, 0));
    assert_eq!(most(at(0, 21)), 0, "{:?}", at(0, 21));
    assert_eq!(at(38, 22), [255; 4]);
    assert_eq!(at(20, 12), [255, 0, 0, 255]);
}

#[test]
#[ignore = "requires a GPU"]
fn objects_may_come_later_than_their_pipeline() {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    let mut s = Scene::new();
    let size = [64, 64];
    let (color, depth) = (s.color(size), s.surface(D24S8, size, 1, 0, 4));
    s.app.set_smooth(true);
    // The whole picture, and an object with depth test and a color mask of its own.
    let picture = |s: &mut Scene, mask: u32| {
        s.target(color, depth, size);
        s.clear(color, [0., 0., 1., 1.]);
        s.float("GX2ClearDepthStencilEx", &[depth, 0, 3], &[1.]);
        s.call("GX2SetTargetChannelMasks", &[mask, 0, 0, 0, 0, 0, 0, 0]);
        s.quad([-1., -1., 1., 1.], 0.5, [1.; 4]);
        s.call("GX2CopyColorBufferToScanBuffer", &[color, 1]);
        s.call("GX2SwapScanBuffers", &[]);
        assert!(s.app.process.video.vsync(0));
        s.app.frame().0[0]
    };
    for _ in 0..40 {
        assert_eq!(picture(&mut s, 15), 0xff_ffff);
    }
    // No thread is free for another pipeline.
    let free = Arc::new(AtomicBool::new(false));
    let pool = s
        .app
        .process
        .video
        .host
        .front
        .as_ref()
        .unwrap()
        .shaders
        .pool
        .clone();
    for _ in 0..64 {
        let free = free.clone();
        pool.urgent(move || {
            while !free.load(Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        });
    }
    assert_eq!(picture(&mut s, 1), 0xff);
    assert_eq!(picture(&mut s, 15), 0xff_ffff);
    free.store(true, Relaxed);
    let start = std::time::Instant::now();
    while picture(&mut s, 1) != 0xff_00ff {
        assert!(start.elapsed().as_secs() < 20);
    }
    // Without the option every object is there at once.
    s.app.set_smooth(false);
    assert_eq!(picture(&mut s, 3), 0xff_ffff);
}

#[test]
#[ignore = "requires a GPU"]
fn the_gamepad_has_its_own_picture() {
    let mut s = Scene::new();
    let (tv, pad) = ([1280, 720], [854, 480]);
    let colors = [(tv, RED, 1), (pad, GREEN, 4)].map(|(size, c, target)| {
        let color = s.color(size);
        s.target(color, 0, size);
        s.clear(color, c);
        (color, target)
    });
    let show = |s: &mut Scene, list: &[(u32, u32)]| {
        for &(color, target) in list {
            s.call("GX2CopyColorBufferToScanBuffer", &[color, target]);
        }
        s.call("GX2SwapScanBuffers", &[]);
        assert!(s.app.process.video.vsync(0));
    };
    show(&mut s, &colors);
    assert!(s.app.gamepad_frame().is_none());
    s.app.show_gamepad(true);
    show(&mut s, &colors);
    let (pixels, w, h) = s.app.gamepad_frame().unwrap();
    assert_eq!((pixels[5], [w as u32, h as u32]), (0xff00, pad));
    // Each screen keeps its picture until it gets another one.
    s.clear(colors[0].0, [0., 0., 1., 1.]);
    show(&mut s, &colors[..1]);
    assert_eq!(s.app.frame().0[0], 0xff);
    assert_eq!(s.app.gamepad_frame().unwrap().0[0], 0xff00);
    show(&mut s, &colors[1..]);
    assert_eq!(s.app.frame().0[0], 0xff);

    // Both in one picture, on the device and in memory.
    use crate::wiiu::screens::{Composer, compose};
    let (device, queue) = device();
    let mut composer = Composer::new(device, queue);
    let places = [([0, 0, 640, 360], 1.), ([320, 180, 200, 100], 0.5)];
    let (a, b) = (s.app.texture().unwrap(), s.app.gamepad_texture().unwrap());
    let pictures = [(a, places[0].0, places[0].1), (b, places[1].0, places[1].1)];
    let one = composer.compose([640, 400], &pictures).unwrap();
    let data = s
        .app
        .process
        .video
        .host
        .front
        .as_ref()
        .unwrap()
        .worker
        .read(one);
    let ((a, w, h), (b, x, y)) = (s.app.frame(), s.app.gamepad_frame().unwrap());
    let same = compose(
        [640, 400],
        &[(a, w, h, places[0].0, 1.), (b, x, y, places[1].0, 0.5)],
    );
    for at in [0, 200 * 640 + 330, 300 * 640 + 600, 390 * 640] {
        let p = same[at];
        let c = &data[4 * at..][..3];
        for (i, &c) in c.iter().enumerate() {
            let other = (p >> (16 - 8 * i) & 255) as u8;
            assert!(c.abs_diff(other) <= 2, "{at}: {c} and {other}");
        }
    }
    s.app.show_gamepad(false);
    assert!(s.app.gamepad_frame().is_none());
}

#[test]
#[ignore = "requires a GPU"]
fn draws_with_positions_in_pixels() {
    let mut s = Scene::new();
    let size = [40, 24];
    for scale in [1, 2] {
        s.app.set_scale(scale);
        let color = s.color(size);
        let depth = s.surface(D24S8, size, 1, 0, 4);
        s.target(color, depth, size);
        s.clear(color, [0., 0., 0., 1.]);
        s.float("GX2ClearDepthStencilEx", &[depth, 0, 3], &[1.]);
        // The viewport does not count, and the depth is what comes out.
        s.float("GX2SetViewport", &[], &[0., 0., 7., 5., 0., 0.1]);
        s.call("GX2SetSpecialState", &[0, 1]);
        s.quad([10., 4., 30., 20.], 0.5, RED);
        s.call("GX2SetSpecialState", &[0, 0]);
        s.float("GX2SetViewport", &[], &[0., 0., 40., 24., 0., 1.]);
        // 0.75 in the clip space is a depth of 0.875.
        s.quad([-1., -1., 1., 1.], 0.75, GREEN);
        let out = s.read(color, 0);
        for (y, row) in out.chunks_exact(40).enumerate() {
            for (x, pixel) in row.iter().enumerate() {
                let inside = (10..30).contains(&x) && (4..20).contains(&y);
                let expected = if inside { RED } else { GREEN };
                assert_eq!(pixel.map(|v| f32::from(v) / 255.), expected, "{x} {y}");
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn draws_to_the_scan_buffer() {
    let mut s = Scene::new();
    s.call("GX2SetTVBuffer", &[0x1800_0000, 0x70_8000, 3, RGBA8, 2]);
    let place = s.alloc(0x9c);
    s.call("GX2GetCurrentScanBuffer", &[1, place]);
    // A title makes its own structure for the same memory.
    let own = s.surface(RGBA8, [1280, 720], 1, 0, 4);
    let m = &mut s.app.process.mem;
    for at in [0, 4, 8, 0xc, 0x10, 0x14, 0x20, 0x30, 0x34, 0x38, 0x3c] {
        assert_eq!(m.word(place + at), m.word(own + at), "{at:x}");
    }
    m.set(own + 0x24, 0x1800_0000);
    s.target(own, 0, [1280, 720]);
    s.clear(own, [0., 0., 1., 1.]);
    s.quad([-1., 0., 0., 1.], 0., RED);
    s.call("GX2MarkScanBufferCopied", &[1]);
    s.call("GX2SwapScanBuffers", &[]);
    assert!(s.app.process.video.vsync(0));
    let (pixels, w, h) = s.app.frame();
    assert_eq!([w, h], [1280, 720]);
    let at = |x: usize, y: usize| pixels[y * 1280 + x];
    assert_eq!(
        [at(0, 0), at(639, 359), at(640, 0), at(0, 360)],
        [0xff0000, 0xff0000, 0xff, 0xff]
    );
}

#[test]
#[ignore = "requires a GPU"]
fn writes_and_reads_stream_buffers() {
    let mut s = Scene::new();
    let size = [40, 24];
    let color = s.color(size);
    s.target(color, 0, size);
    s.clear(color, [0., 0., 0., 1.]);
    // Two attributes for each instance, which change places in the streams.
    let instance = |a, b| [[0, a, 0, 0x813, 1, 1], [1, b, 16, 0x813, 1, 1]];
    s.streams(&instance(0, 0));
    let code = Code::default().fetch().stream(0, 2).stream(1, 1);
    let program = s.vertex_program(code.export(1, 60, 1).export(2, 0, 2));
    s.call("GX2SetVertexShader", &[program]);
    // The size of a vertex counts from the program, and from the buffer only without it.
    s.app.process.mem.set(program + 0x114, 16);
    let row = |i: usize| ([i as f32, 2., 3., 4.], [0.25 * i as f32, 1., 0., 1.]);
    s.vertices(&[row(0), row(1), row(2)]);
    // The first buffer has space for two of the three.
    let memory = [32, 64].map(|len| s.data(&vec![0x55; len]));
    for (i, (&at, size)) in memory.iter().zip([32, 64]).enumerate() {
        let context = s.alloc(4);
        let buffer = s.words(&[size, at, [1, 16][i], 0, 0, 0, 0, context]);
        s.call("GX2SetStreamOutBuffer", &[i as u32, buffer]);
        s.call("GX2SetStreamOutContext", &[i as u32, buffer, 0]);
    }
    s.call("GX2SetStreamOutEnable", &[1]);
    s.call("GX2SetRasterizerClipControl", &[0, 1]);
    s.call("GX2DrawEx", &[1, 1, 0, 3]);
    // No space is left.
    s.call("GX2DrawEx", &[1, 1, 0, 2]);
    s.call("GX2SetStreamOutEnable", &[0]);
    s.call("GX2SetRasterizerClipControl", &[1, 1]);

    // A rectangle whose color is the second element of the first stream.
    let plain = s.vertex_program(Code::default().fetch().export(1, 60, 1).export(2, 0, 2));
    s.call("GX2SetVertexShader", &[plain]);
    s.streams(&[[0, 0, 0, 0x813, 0, 0], [1, 1, 16, 0x813, 1, 0x101]]);
    s.call("GX2SetAttribBuffer", &[1, 32, 16, memory[0]]);
    s.quad([-1., -1., 1., 1.], 0., RED);
    let out = s.read(color, 0);
    near(out[12 * 40 + 20], [64, 255, 0, 255]);

    let m = &mut s.app.process.mem;
    let mut floats = |at: u32, count: u32| -> Vec<f32> {
        (0..count)
            .map(|i| f32::from_bits(m.word(at + 4 * i).swap_bytes()))
            .collect()
    };
    assert_eq!(floats(memory[0], 8), [0., 1., 0., 1., 0.25, 1., 0., 1.]);
    assert_eq!(floats(memory[1], 8), [0., 2., 3., 4., 1., 2., 3., 4.]);
    assert_eq!(m.word(memory[1] + 32), 0x5555_5555);
}

#[test]
#[ignore = "requires a GPU"]
fn draws_with_stream_output_that_writes_nothing() {
    let mut s = Scene::new();
    let size = [40, 24];
    let color = s.color(size);
    s.target(color, 0, size);
    let at = s.alloc(64);
    let buffer = s.words(&[64, at, 16, 0, 0, 0, 0, 0]);
    s.call("GX2SetStreamOutBuffer", &[0, buffer]);
    s.call("GX2SetStreamOutEnable", &[1]);
    s.quad([-1., -1., 1., 1.], 0., GREEN);
    near(s.read(color, 0)[50], [0, 255, 0, 255]);
}

#[test]
fn writes_uniforms_like_the_translator() {
    let mut draw = crate::wiiu::translate::Draw::default();
    for (i, r) in draw.ranges.as_flattened_mut().iter_mut().enumerate() {
        *r = [i as u32, 100 + i as u32];
    }
    for (i, l) in draw.loops.as_flattened_mut().iter_mut().enumerate() {
        *l = 200 + i as u32;
    }
    for i in 0..4 {
        (draw.scale[i], draw.offset[i], draw.point[i]) = (i as f32, 10. + i as f32, 20. + i as f32);
    }
    (draw.booleans, draw.alpha_reference, draw.pixel) = ([7, 8], 0.25, 0.5);
    draw.geometry_ranges[3] = [1, 2];
    draw.geometry_loops[5] = 9;
    (draw.geometry_booleans, draw.first_vertex) = (11, 12);
    let bytes = draw.bytes();
    let mut out = vec![0; bytes.len()];
    super::write_uniforms(&draw, &mut out);
    assert_eq!(out, bytes);
}

#[test]
#[ignore = "measures the time of state calls"]
fn measures_state_calls() {
    use crate::wiiu::ops::Op;
    let mut s = Scene::new();
    let blocks = s.alloc(0x1000);
    let color = s.color([64, 64]);
    let list = [
        (Op::GX2SetBlendControl, [0, 4, 5, 0, 1, 4, 5, 0]),
        (Op::GX2SetDepthOnlyControl, [1, 1, 3, 0, 0, 0, 0, 0]),
        (Op::GX2SetPixelUniformBlock, [1, 256, blocks, 0, 0, 0, 0, 0]),
        (Op::GX2SetAttribBuffer, [0, 4096, 32, blocks, 0, 0, 0, 0]),
        (Op::GX2SetVertexUniformReg, [0, 16, blocks, 0, 0, 0, 0, 0]),
        (Op::GX2SetColorBuffer, [color, 0, 0, 0, 0, 0, 0, 0]),
    ];
    for (op, args) in list {
        let start = std::time::Instant::now();
        for i in 0..1_000_000u32 {
            s.app.process.cpu.gpr[3..11].copy_from_slice(&args);
            // The values change like those of a title.
            s.app.process.cpu.gpr[4] ^= u32::from(op == Op::GX2SetBlendControl) & i;
            s.app.process.graphics(op).unwrap();
        }
        println!(
            "{}: {:.1} ns",
            op.name(),
            start.elapsed().as_nanos() as f64 / 1e6
        );
    }
}

#[test]
#[ignore = "requires a GPU"]
fn moves_the_level_of_detail_by_the_bias() {
    let mut s = Scene::new();
    let size = [64, 64];
    // Red in the first level, green in the second one.
    let levels = s.color(size);
    s.app.process.mem.set(levels + 0x10, 2);
    s.call("GX2CalcSurfaceSizeAndAlignment", &[levels]);
    let [len, mips] = [0x20, 0x28].map(|at| s.app.process.mem.word(levels + at));
    let (image, more) = (s.alloc(len), s.alloc(mips));
    s.app.process.mem.set(levels + 0x24, image);
    s.app.process.mem.set(levels + 0x2c, more);
    for (level, c) in [(0, RED), (1, GREEN)] {
        s.app.process.mem.set(levels + 0x74, level);
        s.clear(levels, c);
    }
    let color = s.color(size);
    s.target(color, 0, size);
    let mut words = [0; 0x9c / 4];
    for (i, w) in words.iter_mut().enumerate().take(0x74 / 4) {
        *w = s.app.process.mem.word(levels + 4 * i as u32);
    }
    (words[0x78 / 4], words[0x80 / 4], words[0x84 / 4]) = (2, 1, 0x0001_0203);
    let texture = s.words(&words);
    s.call("GX2InitTextureRegs", &[texture]);
    s.call("GX2SetPixelTexture", &[texture, 0]);
    s.pixels(Code::default().sample(16, 0).export(0, 0, 1));
    for (bias, expected) in [
        (0., [255, 0, 0, 255]),
        (1., [0, 255, 0, 255]),
        (-1., [255, 0, 0, 255]),
    ] {
        let sampler = s.alloc(12);
        s.call("GX2InitSampler", &[sampler, 2, 0]);
        s.call("GX2InitSamplerZMFilter", &[sampler, 0, 1]);
        s.float("GX2InitSamplerLOD", &[sampler], &[0., 4., bias]);
        s.call("GX2SetPixelSampler", &[sampler, 0]);
        s.textured();
        assert_eq!(s.read(color, 0)[20 * 64 + 20], expected, "bias {bias}");
    }
}

#[test]
#[ignore = "requires a GPU"]
fn clears_with_the_curve_of_the_surface() {
    let mut s = Scene::new();
    let size = [32, 32];
    let color = s.surface(SRGB8, size, 1, 0, 4);
    let half = [0.5, 0., 1., 0.5];
    let stored = [188, 0, 255, 128];
    // Once on its own and once at the start of a pass.
    s.clear(color, half);
    near(s.read(color, 0)[5], stored);
    s.target(color, 0, size);
    s.clear(color, [0.; 4]);
    s.clear(color, half);
    s.quad([0., -1., 1., 1.], 0., half);
    let out = s.read(color, 0);
    near(out[5], stored);
    near(out[25], stored);
    // The plain view of the same memory has no curve.
    s.app.process.mem.set(color + 0x14, RGBA8);
    s.clear(color, half);
    s.app.process.mem.set(color + 0x14, SRGB8);
    s.target(color, 0, size);
    s.quad([0., -1., 1., 1.], 0., half);
    let out = s.read(color, 0);
    near(out[5], [128, 0, 255, 128]);
    near(out[25], stored);
}

#[test]
#[ignore = "requires a GPU"]
fn uses_the_state_of_the_back_face_when_front_is_culled() {
    let mut s = Scene::new();
    let size = [32, 32];
    let color = s.color(size);
    let depth = s.surface(D24S8, size, 1, 0, 4);
    s.target(color, depth, size);
    s.clear(color, [0.; 4]);
    s.float("GX2ClearDepthStencilEx", &[depth, 9, 3], &[0.75]);
    s.call("GX2SetDepthOnlyControl", &[1, 1, 1]);
    // The same depth passes only with an offset. The front has the opposite one.
    s.float("GX2SetPolygonOffset", &[], &[4e4, 0., -4e4, 0., 0.]);
    let control = |front, back| [0, front, back, 0, 2, 2, 1, 1, 0];
    let left = [-1., -1., 0., 1.];
    // Quads with exchanged sides show their back.
    let right = [1., -1., 0., 1.];
    s.call("GX2SetPolygonControl", &control(1, 0));
    s.quad(left, 0.5, RED);
    s.quad(right, 0.5, GREEN);
    let out = s.read(color, 0);
    assert_eq!([out[5], out[25]], [[0; 4], [0, 255, 0, 255]]);
    s.call("GX2SetPolygonControl", &control(0, 1));
    s.quad(left, 0.5, RED);
    assert_eq!(s.read(color, 0)[5], [0; 4]);

    // Reference 9 and the masks of the back.
    s.call("GX2SetPolygonControl", &control(1, 0));
    s.call("GX2SetStencilMask", &[255, 255, 1, 255, 255, 9]);
    let mut both = stencil(0, 0, 7, 2, 0);
    both[4] = 1;
    s.call("GX2SetDepthStencilControl", &both);
    s.quad(right, 0.5, RED);
    assert_eq!(s.read(color, 0)[25], [255, 0, 0, 255]);
}

#[test]
#[ignore = "requires a GPU"]
fn draws_points_while_both_faces_are_culled() {
    let mut s = Scene::new();
    let size = [16, 16];
    let color = s.color(size);
    s.target(color, 0, size);
    s.clear(color, [0.; 4]);
    s.call("GX2SetCullOnlyControl", &[0, 1, 1]);
    s.quad([-1., -1., 1., 1.], 0., RED);
    assert_eq!(s.read(color, 0)[0], [0; 4]);
    s.float("GX2SetPointSize", &[], &[32., 32.]);
    s.vertices(&[([0., 0., 0., 1.], GREEN)]);
    s.call("GX2DrawEx", &[1, 1, 0, 1]);
    assert_eq!(s.read(color, 0)[0], [0, 255, 0, 255]);
}

#[test]
#[ignore = "requires a GPU"]
fn takes_flat_values_from_the_first_vertex() {
    let mut s = Scene::new();
    let size = [32, 32];
    let color = s.color(size);
    s.target(color, 0, size);
    // FLAT_SHADE of the first input.
    s.pixel_register(0x14, 1 << 10);
    let blue = [0., 0., 1., 1.];
    let list = [
        ([-1., -1., 0., 1.], RED),
        ([1., -1., 0., 1.], GREEN),
        ([-1., 1., 0., 1.], blue),
        ([1., 1., 0., 1.], [1.; 4]),
    ];
    s.vertices(&list);
    s.call("GX2DrawEx", &[6, 4, 0, 1]);
    let out = s.read(color, 0);
    let corners = [31 * 32, 31];
    assert_eq!(
        corners.map(|i| out[i]),
        [[255, 0, 0, 255], [0, 255, 0, 255]]
    );
    // The same corners as a fan.
    s.vertices(&[list[1], list[3], list[2], list[0]]);
    s.call("GX2DrawEx", &[5, 4, 0, 1]);
    let out = s.read(color, 0);
    assert_eq!(corners.map(|i| out[i]), [[0, 0, 255, 255], [255; 4]]);
}

#[test]
#[ignore = "requires a GPU"]
fn replaces_components_that_a_program_does_not_write() {
    let mut s = Scene::new();
    let size = [16, 16];
    let (a, b) = (s.color(size), s.color(size));
    s.target(a, 0, size);
    s.call("GX2SetColorBuffer", &[b, 1]);
    s.clear(a, [0.; 4]);
    s.clear(b, [0.; 4]);
    let two = || Code::default().export(0, 0, 0).export(0, 1, 0);
    s.pixels_for(two(), 0b11);
    // CB_SHADER_MASK: red and blue of the first target, nothing of the second one.
    s.pixel_register(0x94, 0b0101);
    s.quad([-1., -1., 1., 1.], 0., [0.2, 0.4, 0.6, 0.8]);
    assert_eq!(s.read(a, 0)[20], [51, 0, 153, 255]);
    assert_eq!(s.read(b, 0)[20], [0; 4]);
}

#[test]
#[ignore = "requires a GPU"]
fn blends_with_the_rare_factors() {
    let mut s = Scene::new();
    let size = [16, 16];
    let color = s.color(size);
    s.target(color, 0, size);
    let all = [-1., -1., 1., 1.];
    let source = [1., 0.4, 0., 0.25];
    s.call("GX2SetColorControl", &[0xcc, 1, 0, 1]);
    // Source and target factor, combination, result over [0, 0, 1, 1].
    let list = [
        ([0, 0, 0], [0, 0, 0, 0]),
        ([11, 1, 0], [64, 26, 191, 207]),
        ([12, 1, 0], [191, 77, 64, 112]),
        ([10, 0, 0], [0, 0, 0, 64]),
        ([1, 1, 1], [255, 102, 0, 0]),
        ([1, 1, 4], [0, 0, 255, 191]),
        ([0, 0, 2], [0, 0, 0, 64]),
        ([0, 0, 3], [255, 102, 255, 255]),
        ([6, 7, 0], [255, 102, 0, 64]),
        ([9, 8, 0], [255, 102, 255, 255]),
    ];
    for ([source_factor, target_factor, combine], expected) in list {
        s.clear(color, [0., 0., 1., 1.]);
        s.call(
            "GX2SetBlendControl",
            &[0, source_factor, target_factor, combine, 0, 0, 0, 0],
        );
        s.quad(all, 0., source);
        let out = s.read(color, 0)[20];
        assert!(
            out.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1),
            "{source_factor} {target_factor} {combine}: {out:?}"
        );
    }
}

#[test]
#[ignore = "requires a GPU"]
fn converts_to_the_format_of_the_scan_buffer() {
    let mut s = Scene::new();
    let size = [1280, 720];
    // Color buffer, scan buffer and the picture of half intensity.
    let list = [
        (RGBA8, 0x1a, 0x80),
        (RGBA8, 0x41a, 0xbc),
        (0x19, 0x41a, 0xbc),
        (SRGB8, 0x41a, 0xbc),
        (SRGB8, 0x1a, 0x80),
    ];
    for (format, scan, expected) in list {
        let color = s.surface(format, size, 1, 0, 4);
        s.target(color, 0, size);
        s.clear(color, [0.5, 0., 1., 1.]);
        s.call("GX2SetTVBuffer", &[0x4d00_0000, 0x70_8000, 3, scan, 2]);
        s.call("GX2CopyColorBufferToScanBuffer", &[color, 1]);
        s.call("GX2SwapScanBuffers", &[]);
        assert!(s.app.process.video.vsync(0));
        let pixel = s.app.frame().0[700];
        assert!(
            (pixel >> 16).abs_diff(expected) <= 1 && pixel & 0xffff == 0xff,
            "{format:x} {scan:x}: {pixel:x}"
        );
    }
}

/// A program may use the memory of a surface again without flushing the cache.
#[test]
#[ignore = "requires a GPU"]
fn saved_states_keep_reused_memory() {
    let mut s = Scene::new();
    let size = [64, 64];
    let (old, live) = (s.color(size), s.color(size));
    for color in [old, live] {
        s.target(color, 0, size);
        s.clear(color, [0.; 4]);
        s.quad([-1., -1., 1., 1.], 0., RED);
    }
    let [reused, stored] = [old, live].map(|c| s.app.process.mem.word(c + 0x24));
    s.app.process.mem.set(reused + 0x100, 0x1234_5678);
    let state = s.app.save_state().unwrap();
    for loaded in [false, true] {
        if loaded {
            s.app.load_state(&state).unwrap();
        }
        let m = &mut s.app.process.mem;
        assert_eq!(m.word(reused + 0x100), 0x1234_5678);
        assert_eq!(m.word(reused), 0);
        assert_eq!(m.word(stored), 0xff00_00ff);
    }
}

/// New data in the memory of a surface replaces what was drawn before for good.
#[test]
#[ignore = "requires a GPU"]
fn does_not_write_replaced_contents_back() {
    let mut s = Scene::new();
    let size = [64, 64];
    let color = s.color(size);
    s.target(color, 0, size);
    s.clear(color, [0.; 4]);
    s.quad([-1., -1., 1., 1.], 0., RED);
    let image = s.app.process.mem.word(color + 0x24);
    let m = &mut s.app.process.mem;
    m.put(image, &[1, 2, 3, 4].repeat(64 * 64)).unwrap();
    m.marks.mark(image, 4 * 64 * 64);
    for _ in 0..3 {
        s.app.save_state().unwrap();
        let m = &mut s.app.process.mem;
        assert_eq!([m.word(image), m.word(image + 0x2000)], [0x0102_0304; 2]);
    }
    assert_eq!(s.read(color, 0)[100], [1, 2, 3, 4]);
}

/// A clear of memory that the open pass draws to belongs between two draws.
#[test]
#[ignore = "requires a GPU"]
fn orders_clears_and_draws_in_shared_memory() {
    let mut s = Scene::new();
    let size = [32, 32];
    let color = s.color(size);
    let float = s.surface(R32F, size, 1, 0, 4);
    let image = s.app.process.mem.word(color + 0x24);
    s.app.process.mem.set(float + 0x24, image);
    s.clear(float, [0.; 4]);
    s.read(float, 0);
    s.target(color, 0, size);
    s.quad([-1., -1., 1., 1.], 0., RED);
    s.clear(float, [0.; 4]);
    s.quad([0., -1., 1., 1.], 0., GREEN);
    let out = s.read(color, 0);
    assert_eq!([out[5], out[25]], [[0; 4], [0, 255, 0, 255]]);
}

/// Programs with a stream buffer, a texture and plain colors, `shift` bytes further in
/// memory, and pictures of all three. Returns how many programs were missing and pipelines
/// were ready in front of the first draw and at the end.
fn session(dir: &std::path::Path, shift: u32, ahead: usize) -> ([[usize; 2]; 2], Vec<[u8; 4]>) {
    let mut s = Scene::new();
    s.app.set_cache_dir(dir.into()).unwrap();
    let size = [40, 24];
    s.next += shift;
    let code = Code::default().fetch().stream(0, 2);
    let stream = s.vertex_program(code.export(1, 60, 1).export(2, 0, 2));
    let plain = s.vertex_program(Code::default().fetch().export(1, 60, 1).export(2, 0, 2));
    let look = |s: &mut Scene| {
        let p = &mut s.app.process;
        p.video.host.seek(&p.mem);
        p.video.host.front.as_ref().unwrap().shaders.prepared()
    };
    s.pixels(Code::default().sample(16, 0).export(0, 0, 1));
    let start = std::time::Instant::now();
    let mut before = look(&mut s);
    while before[1] < ahead && start.elapsed().as_secs() < 20 {
        std::thread::sleep(std::time::Duration::from_millis(5));
        before = look(&mut s);
    }
    let from = s.color(size);
    s.target(from, 0, size);
    s.clear(from, GREEN);
    let color = s.color(size);
    s.target(color, 0, size);
    s.clear(color, RED);
    s.texture(from, 1, false);
    s.call("GX2SetVertexShader", &[plain]);
    s.quad([-1., -1., 0., 1.], 0., RED);
    let at = s.alloc(64);
    let buffer = s.words(&[64, at, 16, 0, 0, 0, 0, 0]);
    s.call("GX2SetStreamOutBuffer", &[0, buffer]);
    s.call("GX2SetVertexShader", &[stream]);
    s.call("GX2SetStreamOutEnable", &[1]);
    s.call("GX2SetRasterizerClipControl", &[0, 1]);
    s.call("GX2DrawEx", &[1, 4, 0, 1]);
    s.call("GX2SetStreamOutEnable", &[0]);
    let mut out = s.read(color, 0);
    out.push(s.app.process.mem.word(at).to_be_bytes());
    ([before, look(&mut s)], out)
}

#[test]
#[ignore = "requires a GPU"]
fn builds_the_pipelines_of_earlier_sessions_ahead() {
    let dir = std::env::temp_dir().join(format!("gcxu-library-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (counts, first) = session(&dir, 0, 0);
    let all = counts[1][1];
    assert_eq!(counts[0], [0, 0]);
    // One for the rectangle, one for the stream.
    assert!(all >= 2, "{all}");
    assert_eq!([first[0], first[39]], [[0, 255, 0, 255], [255, 0, 0, 255]]);
    // The same places, others and a file that is no use.
    for shift in [0, 0x30_0000] {
        let (counts, out) = session(&dir, shift, all);
        assert_eq!(counts, [[0, all]; 2], "{shift:x}");
        assert_eq!(out, first);
    }
    let files = || std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path());
    let list = files()
        .find(|f| f.extension().unwrap() == "pipelines")
        .unwrap();
    let good = std::fs::read(&list).unwrap();
    std::fs::write(&list, &good[..good.len() / 2]).unwrap();
    let (counts, out) = session(&dir, 0, 0);
    assert_eq!((counts, out), ([[0, 0], [0, all]], first));
    assert!(std::fs::read(&list).unwrap().len() > good.len() / 2);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[ignore = "requires a GPU"]
fn a_lost_device_is_an_error_until_there_is_another_one() {
    let mut s = Scene::new();
    let (device, queue) = another_device();
    s.app.set_gpu(&device, &queue);
    let size = [40, 24];
    let color = s.color(size);
    s.target(color, 0, size);
    s.clear(color, RED);
    assert_eq!(s.read(color, 0)[0], [255, 0, 0, 255]);
    device.destroy();
    let mut result = Ok(false);
    for _ in 0..20 {
        s.quad([-1., -1., 1., 1.], 0., GREEN);
        s.call("GX2CopyColorBufferToScanBuffer", &[color, 1]);
        s.call("GX2SwapScanBuffers", &[]);
        s.app.process.video.vsync(0);
        std::thread::sleep(std::time::Duration::from_millis(20));
        result = s.app.run_slice(10_000);
        if result.is_err() {
            break;
        }
    }
    let error = "The graphics device of the host was lost";
    assert_eq!(result, Err(error.into()));
    assert_eq!(s.app.run_slice(10_000), Err(error.into()));
    let (device, queue) = another_device();
    s.app.set_gpu(&device, &queue);
    s.app.run_slice(10_000).unwrap();
    s.clear(color, RED);
    s.quad([-1., -1., 0., 1.], 0., GREEN);
    let out = s.read(color, 0);
    assert_eq!([out[0], out[39]], [[0, 255, 0, 255], [255, 0, 0, 255]]);
    // An error can come in front of the next picture.
    device.destroy();
    let host = &s.app.process.video.host;
    assert!(!host.lost() && host.check() && host.lost());
}

#[test]
#[ignore = "requires a GPU"]
fn messages_of_the_host_do_not_quote_the_program() {
    let (device, _) = device();
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let text = "@fragment fn f() -> @location(0) f32 {\nlet secret = 1u;\nreturn secret; }";
    let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(text.into()),
    });
    let e = pollster::block_on(scope.pop()).unwrap().to_string();
    // The host does it, which is why it is taken out.
    assert!(e.contains("secret"));
    let e = super::shaders::brief(&e);
    assert!(!e.contains("secret") && e.contains("Error"), "{e}");
}

#[test]
#[ignore = "requires a GPU"]
fn loads_large_textures_at_once() {
    // More than one buffer for uploads takes.
    let mut s = Scene::new();
    let sources: Vec<u32> = (1..=5u8)
        .map(|i| {
            let from = s.surface(RGBA8, [2048, 2048], 1, 0, 1);
            let m = &mut s.app.process.mem;
            let [len, image] = [0x20, 0x24].map(|at| m.word(from + at));
            m.put(image, &[i, 7, i, 255].repeat(len as usize / 4))
                .unwrap();
            m.marks.mark(image, len as usize);
            from
        })
        .collect();
    let size = [16, 16];
    let targets: Vec<u32> = sources.iter().map(|_| s.color(size)).collect();
    s.pixels(Code::default().sample(16, 0).export(0, 0, 1));
    for (&from, &to) in sources.iter().zip(&targets) {
        s.target(to, 0, size);
        s.texture(from, 1, false);
        s.textured();
    }
    for (i, &to) in (1..=5).zip(&targets) {
        assert!(s.read(to, 0).iter().all(|c| *c == [i, 7, i, 255]), "{i}");
    }
}

#[test]
#[ignore = "requires a GPU"]
fn keeps_the_order_of_many_textures_and_passes() {
    // More than one group of uploads and enough passes for several threads.
    const COUNT: u32 = 300;
    let mut s = Scene::new();
    let size = [16, 16];
    let targets: Vec<u32> = (0..COUNT).map(|_| s.color(size)).collect();
    let sources: Vec<u32> = (0..COUNT)
        .map(|i| {
            let from = s.surface(RGBA8, size, 1, 0, 1);
            let m = &mut s.app.process.mem;
            let [len, image] = [0x20, 0x24].map(|at| m.word(from + at));
            let texel = [i as u8, (i >> 8) as u8, 7, 255];
            m.put(image, &texel.repeat(len as usize / 4)).unwrap();
            m.marks.mark(image, len as usize);
            from
        })
        .collect();
    s.pixels(Code::default().sample(16, 0).export(0, 0, 1));
    for (&from, &to) in sources.iter().zip(&targets) {
        s.target(to, 0, size);
        s.texture(from, 1, false);
        s.textured();
    }
    // Each target goes on to the next one, which needs all passes in their order.
    let last = s.color(size);
    for &from in &targets {
        s.target(last, 0, size);
        s.texture(from, 1, false);
        s.textured();
    }
    let end = COUNT - 1;
    assert_eq!(s.read(last, 0)[37], [end as u8, (end >> 8) as u8, 7, 255]);
    for (i, &to) in targets.iter().enumerate() {
        assert_eq!(s.read(to, 0)[37], [i as u8, (i >> 8) as u8, 7, 255], "{i}");
    }
}

#[test]
#[ignore = "requires a GPU"]
fn draws_from_megabytes_of_vertices() {
    let mut s = Scene::new();
    let size = [40, 24];
    let color = s.color(size);
    s.target(color, 0, size);
    s.clear(color, RED);
    let v = |x: f32, y: f32, c: [f32; 4]| ([x, y, 0., 1.], c);
    // Nothing but the last rectangle has an area.
    let mut list = vec![v(0., 0., RED); 200_000];
    list.extend([[-1., -1.], [0., -1.], [0., 1.], [-1., 1.]].map(|[x, y]| v(x, y, GREEN)));
    for i in 0..2 {
        s.vertices(&list);
        s.call("GX2DrawEx", &[QUADS, list.len() as u32, 0, 1]);
        // The next one is on the other side.
        let count = list.len();
        for (p, _) in &mut list[count - 4..] {
            p[0] += 1. - 2. * i as f32;
        }
    }
    let out = s.read(color, 0);
    assert_eq!([out[0], out[39]], [[0, 255, 0, 255]; 2]);
}

/// What an application does after each `run_slice`: it copies the picture to a texture of
/// its own and has a queue of its own work on the same device.
#[test]
#[ignore = "requires a GPU"]
fn shares_the_device_while_the_scale_changes() {
    let mut s = Scene::new();
    let (device, queue) = device();
    let size = [1280, 720];
    let color = s.color(size);
    let copy = |from: &wgpu::Texture| {
        let shared = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: from.size(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: from.format(),
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_texture(from.as_image_copy(), shared.as_image_copy(), from.size());
        queue.submit([encoder.finish()]);
        shared
    };
    let texel = |from: &wgpu::Texture, x: u32, y: u32| -> [u8; 4] {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut place = from.as_image_copy();
        place.origin = wgpu::Origin3d { x, y, z: 0 };
        encoder.copy_texture_to_buffer(
            place,
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: Default::default(),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bytes = buffer.slice(..).get_mapped_range().unwrap();
        bytes[..4].try_into().unwrap()
    };
    let mut kept = Vec::new();
    for (i, scale) in [1, 2, 3, 4, 5, 6, 1, 6, 2, 2].into_iter().enumerate() {
        s.app.set_scale(scale);
        let shade = i as f32 * 20. / 255.;
        s.target(color, 0, size);
        s.clear(color, [0., 0., 1., 1.]);
        s.quad([-1., 0., 0., 1.], 0., [1., shade, 0., 1.]);
        s.call("GX2CopyColorBufferToScanBuffer", &[color, 1]);
        s.call("GX2SwapScanBuffers", &[]);
        assert!(s.app.process.video.vsync(0));
        s.app.run_slice(1000).unwrap();
        let texture = s.app.texture().unwrap();
        assert_eq!([texture.width(), texture.height()], size.map(|v| v * scale));
        kept.push((copy(texture), scale, i as u8 * 20));
    }
    // Later pictures have not changed the copies.
    for (shared, scale, shade) in kept {
        near(
            texel(&shared, 100 * scale, 100 * scale),
            [255, shade, 0, 255],
        );
        near(texel(&shared, 1000 * scale, 600 * scale), [0, 0, 255, 255]);
    }
}

#[test]
#[ignore = "requires a GPU"]
fn old_targets_do_not_overwrite_reused_memory() {
    let mut s = Scene::new();
    let size = [40, 24];
    let color = s.color(size);
    s.target(color, 0, size);
    s.clear(color, RED);
    s.quad([-1., -1., 1., 1.], 0.5, GREEN);
    let image = s.app.process.mem.word(color + 0x24);
    // The target of the last pictures gets into the state.
    s.app.save_state().unwrap();
    assert_eq!(s.app.process.mem.view(image, 4).unwrap(), [0, 255, 0, 255]);
    s.quad([-1., -1., 1., 1.], 0.5, RED);
    for _ in 0..4 {
        s.call("GX2SwapScanBuffers", &[]);
    }
    // The heap of the program has something else there now, and nobody tells the GPU.
    s.app.process.mem.put(image, &[1, 2, 3, 4]).unwrap();
    for _ in 0..2 {
        s.app.save_state().unwrap();
        assert_eq!(s.app.process.mem.view(image, 4).unwrap(), [1, 2, 3, 4]);
    }
    // The same place becomes a target again. What was there before does not matter then.
    s.app.process.mem.put(image, &[5, 6, 7, 8]).unwrap();
    s.quad([-1., -1., 1., 1.], 0.5, GREEN);
    for _ in 0..4 {
        s.call("GX2SwapScanBuffers", &[]);
    }
    s.app.save_state().unwrap();
    assert_eq!(s.app.process.mem.view(image, 4).unwrap(), [0, 255, 0, 255]);
}

#[test]
#[ignore = "requires a GPU"]
fn copies_between_formats_keep_their_buffers() {
    let _scene = Scene::new();
    let (device, _) = device();
    let kept = Default::default();
    let first = super::worker::between(device, &kept, 4096);
    let other = super::worker::between(device, &kept, 8192);
    assert!(first == super::worker::between(device, &kept, 4096));
    assert!(other != first && other.size() == 8192);
    for i in 1..40 {
        super::worker::between(device, &kept, 8192 + i * 256);
    }
    assert!(kept.lock().unwrap().len() <= 8);
}
