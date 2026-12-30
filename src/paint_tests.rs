//! The GPU's own vertices, tests and copies against the software reference.
use crate::{GameCube, material, raster::Renderer, raster::paint::Painter};

/// A command stream.
#[derive(Default)]
struct Stream(Vec<u8>);
impl Stream {
    fn cp(&mut self, reg: u8, v: u32) {
        self.0.extend([8, reg]);
        self.0.extend(v.to_be_bytes());
    }
    fn bp(&mut self, reg: u32, v: u32) {
        self.0.push(0x61);
        self.0.extend((reg << 24 | v & 0xffffff).to_be_bytes());
    }
    fn xf(&mut self, at: u32, words: &[u32]) {
        for (i, part) in words.chunks(16).enumerate() {
            self.0.push(0x10);
            let head = (part.len() as u32 - 1) << 16 | (at + 16 * i as u32);
            self.0.extend(head.to_be_bytes());
            self.0.extend(part.iter().flat_map(|w| w.to_be_bytes()));
        }
    }
    fn floats(&mut self, at: u32, v: &[f32]) {
        self.xf(at, &v.iter().map(|f| f.to_bits()).collect::<Vec<_>>());
    }
}
struct Random(u32);
impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 >> 3
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    fn pick<T: Copy>(&mut self, list: &[T]) -> T {
        list[self.below(list.len() as u32) as usize]
    }
}

fn feed(m: &mut GameCube, s: &Stream) {
    for &b in &s.0 {
        m.state.bus.write(0xcc008000, 1, b.into());
    }
    m.state.bus.drain();
}

/// The same machine twice, once with the GPU.
struct Pair {
    exact: GameCube,
    gpu: GameCube,
    free: usize,
}
const PLAIN: [(u32, u32); 12] = [
    (0x00, 0),
    (0x20, 342 << 12 | 342),
    (0x21, (342 + 639) << 12 | (342 + 527)),
    (0x59, 171 << 10 | 171),
    (0x40, 0),
    (0x41, 0x18),
    (0x42, 0),
    (0x43, 0),
    (0x28, 0),
    (0xc0, 0),
    (0xc1, 0),
    (0xf3, 0x3f0000),
];
impl Pair {
    fn new(scale: u32, tracked: bool) -> Self {
        let (device, queue) = crate::gpu::device();
        let [exact, mut gpu] = [GameCube::new(), GameCube::new()];
        if tracked {
            assert!(gpu.state.bus.join());
        }
        let mut painter = Painter::create(&device, &queue, false);
        painter.attach(gpu.state.bus.space.as_ref());
        let gx = &mut gpu.state.bus.gx;
        gx.attach(Renderer::Painter(Box::new(painter)), scale);
        let mut pair = Self {
            exact,
            gpu,
            free: 0x100000,
        };
        let mut s = Stream::default();
        for (reg, v) in PLAIN {
            s.bp(reg, v);
        }
        s.bp(0xfe, 0xffffff);
        // Coordinates are pixels, and depth counts in steps of 65536.
        s.floats(0x101a, &[1., 1., 65536., 342., 342., 0.]);
        s.floats(0x1020, &[1., 0., 1., 0., 1., 0.]);
        s.xf(0x1026, &[1]);
        pair.identity(&mut s, 0, [0.; 3]);
        s.xf(0x1018, &[0, 0]);
        pair.send(&s);
        pair
    }
    fn identity(&self, s: &mut Stream, matrix: u32, [x, y, z]: [f32; 3]) {
        s.floats(matrix * 4, &[1., 0., 0., x, 0., 1., 0., y, 0., 0., 1., z]);
    }
    fn machines(&mut self) -> [&mut GameCube; 2] {
        [&mut self.exact, &mut self.gpu]
    }
    fn send(&mut self, s: &Stream) {
        for m in self.machines() {
            feed(m, s)
        }
    }
    /// The guest asks for the end of all drawing. Without the tracking of memory the
    /// copies arrive only then.
    fn finish(&mut self) {
        for m in self.machines() {
            m.state.bus.read(0xcc000000, 2);
        }
    }
    fn store(&mut self, at: usize, bytes: &[u8]) {
        for m in self.machines() {
            for (i, &b) in bytes.iter().enumerate() {
                m.state.bus.write(0x80000000 | (at + i) as u32, 1, b.into());
            }
        }
    }
    fn place(&mut self, bytes: &[u8]) -> usize {
        let at = self.free;
        self.store(at, bytes);
        self.free = (at + bytes.len()).next_multiple_of(32);
        assert!(self.free < 0x800000);
        at
    }
    /// The share of samples that differ by more than `slack`, for both planes.
    fn differs(&mut self, slack: u32) -> [f32; 2] {
        for m in self.machines() {
            m.collect();
            m.state.bus.gx.resume();
        }
        let share = |a: &[u32], b: &[u32], far: &dyn Fn(u32, u32) -> bool| {
            let n = a.iter().zip(b).filter(|(a, b)| far(**a, **b)).count();
            n as f32 / a.len() as f32
        };
        let color = |a: u32, b: u32| {
            let (a, b) = (a.to_be_bytes(), b.to_be_bytes());
            a.iter()
                .zip(b)
                .any(|(a, b)| u32::from(a.abs_diff(b)) > slack)
        };
        let depth = |a: u32, b: u32| a.abs_diff(b) > 4096;
        let [a, b] = [&self.exact.state.bus.gx, &self.gpu.state.bus.gx];
        // Each engine has its own time to convert the samples to another format.
        let [x, y] = [a, b].map(|g| {
            // Without stored alpha its bits mean nothing.
            let mask = if g.bp[0x43] & 7 == 1 { !0 } else { 0xffffff };
            let view = |&c: &u32| material::efb_view(c, material::efb_alias(g)) & mask;
            g.efb.iter().map(view).collect::<Vec<_>>()
        });
        [share(&x, &y, &color), share(&a.depth, &b.depth, &depth)]
    }
    fn dump(&self, name: &str) {
        let Some(dir) = std::env::var_os("GCX_TEST_DUMP") else {
            return;
        };
        for (m, kind) in [(&self.exact, "exact"), (&self.gpu, "gpu")] {
            let path = std::path::Path::new(&dir).join(format!("{name}-{kind}.png"));
            let _ = std::fs::remove_file(&path);
            crate::state::image(&path, &m.state.bus.gx.efb, 640, 528).unwrap();
        }
    }
}

/// One attribute of random vertices: its bits in the descriptor and the format, and the
/// bytes of each vertex.
struct Attribute {
    mode: u32,
    spec: u32,
    shift: u32,
    values: Vec<Vec<u8>>,
}
fn number(ty: u32, shift: u32, v: f32) -> Vec<u8> {
    let n = (v * (1 << shift) as f32).round();
    match ty {
        0 => vec![n as u8],
        1 => vec![n as i8 as u8],
        2 => (n as u16).to_be_bytes().into(),
        3 => (n as i16).to_be_bytes().into(),
        _ => v.to_be_bytes().into(),
    }
}
/// The largest value a type can hold with this shift.
fn most(ty: u32, shift: u32) -> f32 {
    [255., 127., 65535., 32767., 1e6][ty as usize] / (1 << shift) as f32
}
fn draw(p: &mut Pair, r: &mut Random, text: &mut String) {
    let mut s = Stream::default();
    let format = r.below(8);
    let kind = r.pick(&[0x80u32, 0x90, 0x98, 0xa0]);
    let count = r.pick(&[4, 6, 9, 12, 24]) as usize;
    let mode = |r: &mut Random| 1 + r.below(3);

    // Positions on the grid of pixels, so that both engines agree about the edges.
    let ty = r.pick(&[2, 3, 4, 4, 0, 1]);
    let shift = if ty < 2 { 0 } else { r.below(4) };
    let deep = r.below(2) != 0;
    let limit = most(ty, shift);
    let values = (0..count)
        .map(|_| {
            let mut at = |n: u32| r.below(n.min(limit as u32)) as f32;
            let mut v = number(ty, shift, at(640));
            v.extend(number(ty, shift, at(528)));
            if deep {
                v.extend(number(ty, shift, at(120)));
            }
            v
        })
        .collect();
    let position = Attribute {
        mode: mode(r),
        spec: ty << 1 | u32::from(deep),
        shift,
        values,
    };
    let lit = r.below(2) != 0;
    let normal = lit.then(|| {
        let ty = r.pick(&[1, 3, 4]);
        let shift = [0, 6, 0, 14, 0][ty as usize];
        let mut part = || number(ty, shift, r.below(200) as f32 / 100. - 1.);
        Attribute {
            values: (0..count)
                .map(|_| (0..3).flat_map(|_| part()).collect())
                .collect(),
            mode: mode(r),
            spec: ty << 1,
            shift,
        }
    });
    let mut tint = || {
        (r.below(4) != 0).then(|| {
            let ty = r.below(6);
            let size = [2, 3, 4, 2, 3, 4][ty as usize];
            let bytes = |r: &mut Random| (0..size).map(|_| r.next() as u8).collect();
            Attribute {
                values: (0..count).map(|_| bytes(r)).collect(),
                mode: mode(r),
                spec: ty << 1,
                shift: 0,
            }
        })
    };
    let (color0, color1) = (tint(), tint());
    let textured = r.below(2) != 0;
    let mut coords = || {
        let ty = r.below(5);
        let shift = [6, 5, 12, 11, 0][ty as usize];
        let mut part = || number(ty, shift, r.below(190) as f32 / 100.);
        Attribute {
            values: (0..count).map(|_| [part(), part()].concat()).collect(),
            mode: mode(r),
            spec: ty << 1 | 1,
            shift,
        }
    };
    let (tex0, tex1) = (textured.then(&mut coords), textured.then(&mut coords));

    // Numbers of matrices per vertex.
    let own = r.below(4) == 0;
    for i in 0..4 {
        let step = |r: &mut Random| r.below(5) as f32 * 8.;
        let to = [step(r), step(r), 0.];
        p.identity(&mut s, 3 * i, to);
        // A normal matrix that mirrors some axes.
        let sign = |r: &mut Random| if r.below(2) == 0 { 1. } else { -1. };
        let m = [sign(r), 0., 0., 0., sign(r), 0., 0., 0., sign(r)];
        s.floats(0x400 + 9 * i, &m);
    }
    let shared = 3 * r.below(4);
    s.xf(0x1018, &[shared | shared << 6 | shared << 12, 0]);
    let mut heads: Vec<Vec<u8>> = vec![Vec::new(); count];
    if own {
        heads.iter_mut().for_each(|h| h.push(3 * r.below(4) as u8));
    }

    // The descriptor, the format, and the arrays.
    let mut bytes = heads;
    let (mut low, mut high) = (u32::from(own), 0);
    let (mut a, mut b) = (0, 0);
    let list = [Some(position), normal, color0, color1, tex0, tex1];
    for (i, attribute) in list.into_iter().enumerate() {
        let Some(x) = attribute else { continue };
        *text += &format!(" {i}:{}/{:x}/{}", x.mode, x.spec, x.shift);
        match i {
            0..4 => low |= x.mode << (9 + 2 * i),
            _ => high |= x.mode << (2 * i - 8),
        }
        match i {
            0 => a |= x.spec | x.shift << 4,
            1 => a |= x.spec << 9,
            2 => a |= x.spec << 13,
            3 => a |= x.spec << 17,
            4 => a |= x.spec << 21 | x.shift << 25,
            _ => b |= x.spec | x.shift << 4,
        }
        let size = x.values[0].len();
        if x.mode == 1 {
            for (to, v) in bytes.iter_mut().zip(&x.values) {
                to.extend(v);
            }
            continue;
        }
        // Not all of the array is in use, and its order is another one.
        let stride = size + r.below(5) as usize;
        let gap = r.below(3) as usize;
        let mut array = vec![0xee; (count + gap) * stride];
        for (j, v) in x.values.iter().enumerate() {
            let slot = (j * 5 + 3) % (count + gap);
            let slot = if count.is_multiple_of(5) || (count + gap).is_multiple_of(5) {
                j + gap
            } else {
                slot
            };
            array[slot * stride..][..size].copy_from_slice(v);
            if x.mode == 2 {
                bytes[j].push(slot as u8);
            } else {
                bytes[j].extend((slot as u16).to_be_bytes());
            }
        }
        let at = p.place(&array);
        s.cp(0xa0 + i as u8, at as u32);
        s.cp(0xb0 + i as u8, stride as u32);
    }
    s.cp(0x50, low);
    s.cp(0x60, high);
    s.cp(0x70 + format as u8, a);
    s.cp(0x80 + format as u8, b);

    // Lights.
    let channels = r.below(3);
    let control = |r: &mut Random| {
        if !lit {
            return r.below(2);
        }
        let bits = r.next();
        bits & 0x7f | (bits >> 7 & 0xf) << 11 | r.below(3) << 7 | r.pick(&[0, 0x200, 0x600])
    };
    let controls = [control(r), control(r), control(r), control(r)];
    s.xf(0x1009, &[channels]);
    let color = |r: &mut Random| r.next() << 3 | 0x7f;
    let words = [color(r), color(r), color(r), color(r)];
    s.xf(0x100a, &words);
    s.xf(0x100e, &controls);
    for i in 0..8 {
        s.xf(0x603 + 16 * i, &[color(r)]);
        let f = |r: &mut Random, n: u32| r.below(n) as f32;
        let words = [
            1.,
            f(r, 3) / 4.,
            0.,
            1.,
            f(r, 3) / 200.,
            f(r, 2) / 40000.,
            f(r, 640),
            f(r, 528),
            -200. - f(r, 300),
            0.,
            0.6,
            -0.8,
        ];
        s.floats(0x604 + 16 * i, &words);
    }
    *text += &format!(" channels {channels} {controls:x?}");

    // Coordinates and the texture.
    let mut general = channels << 4 | r.below(3) << 14;
    if textured {
        let source = r.pick(&[5, 5, 6, 0]);
        let scale = if source == 0 { 1. / 256. } else { 1. };
        let projected = r.below(3) == 0;
        let last = if projected { 0.25 } else { 0. };
        s.floats(
            30 * 4,
            &[scale, 0., 0., 0.1, 0., scale, 0., 0., 0., 0., last, 1.],
        );
        s.xf(0x1018, &[shared | 30 << 6, 0]);
        s.xf(0x103f, &[1]);
        let config = source << 7 | u32::from(projected) << 1 | u32::from(source == 0) << 2;
        s.xf(0x1040, &[config]);
        let dual = r.below(3) == 0;
        s.xf(0x1012, &[dual.into()]);
        s.floats(0x500, &[0.5, 0., 0., 0., 0., 0.5, 0., 0.25, 0., 0., 1., 0.]);
        s.xf(0x1050, &[0]);
        general |= 1;
        // Soft colors, so that a small error stays small.
        let texels: Vec<u8> = (0..64u32)
            .flat_map(|tile| {
                (0..16).flat_map(move |i| {
                    let (x, y) = (tile % 8 * 4 + i % 4, tile / 8 * 4 + i / 4);
                    (x << 11 | (x + y) << 5 | y).to_be_bytes()[2..].to_vec()
                })
            })
            .collect::<Vec<u8>>();
        let at = p.place(&texels) as u32;
        s.bp(0x80, 5 | 1 << 4 | 4 << 5);
        s.bp(0x88, 31 | 31 << 10 | 4 << 20);
        s.bp(0x94, at / 32);
        s.bp(0x30, 31);
        s.bp(0x31, 31);
        s.bp(0x28, 64);
        // The texture alone, or with the color of the vertices.
        let (c, a) = r.pick(&[(0x88fff, 0x8ffc0), (0x8f8af, 0x8f2f0)]);
        s.bp(0xc0, c);
        s.bp(0xc1, a);
        *text += &format!(" texture {source} projected {projected} dual {dual} {c:x}");
    } else {
        s.xf(0x103f, &[0]);
        s.bp(0x28, 0);
        s.bp(0xc0, 0);
        s.bp(0xc1, 0);
    }
    s.bp(0, general);

    // What happens to the pixels.
    let blend = r.pick(&[
        0,
        1 | 4 << 8 | 5 << 5,
        1 | 1 << 8 | 1 << 5,
        1 | 6 << 8 | 7 << 5,
        1 | 4 << 8 | 7 << 5,
        1 | 2 << 8 | 3 << 5,
        0x801,
        2 | 6 << 12,
        2 | 12 << 12,
    ]);
    let masks = r.pick(&[0x18, 0x18, 0x18, 8, 16]);
    s.bp(0x41, blend | masks);
    let constant = if r.below(3) == 0 {
        256 | r.below(256)
    } else {
        0
    };
    s.bp(0x42, constant);
    let six = r.pick(&[0, 0, 0, 1]);
    s.bp(0x43, six);
    *text += &format!(" format {six}");
    let z = if r.below(3) == 0 {
        0
    } else {
        1 | r.below(8) << 1 | r.below(2) << 4
    };
    s.bp(0x40, z);
    let edge = |r: &mut Random, low: u32| 342 + low + r.below(100);
    let (left, top) = (edge(r, 0), edge(r, 0));
    let (right, bottom) = (edge(r, 500), edge(r, 400));
    s.bp(0x20, left << 12 | top);
    s.bp(0x21, right << 12 | bottom);
    *text += &format!(" blend {blend:x}/{masks:x} const {constant:x} z {z:x} general {general:x}");

    // Through the FIFO, or as a display list.
    let mut commands = vec![(kind | format) as u8, 0, count as u8];
    commands.extend(bytes.into_iter().flatten());
    if r.below(2) == 0 {
        commands.resize(commands.len().next_multiple_of(32), 0);
        let at = p.place(&commands);
        s.0.push(0x40);
        s.0.extend((at as u32).to_be_bytes());
        s.0.extend((commands.len() as u32).to_be_bytes());
        *text += " listed";
    } else {
        s.0.extend(commands);
    }
    *text += &format!(" kind {kind:x} count {count}\n");
    p.send(&s);
}

#[test]
#[ignore = "requires a GPU"]
fn random_scenes_match_the_software() {
    let _guard = crate::gpu::ADAPTER_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let first = std::env::var("GCX_TEST_SEED").ok();
    let mut worst: Vec<(f32, String)> = Vec::new();
    for (scale, tracked, special) in [(1, true, false), (1, false, true), (3, true, true)] {
        let mut p = Pair::new(scale, tracked);
        let painter = p.gpu.state.bus.gx.painter.as_ref().unwrap();
        painter.specialize(special);
        for seed in 0..120 {
            if first.as_ref().is_some_and(|f| *f != seed.to_string()) {
                continue;
            }
            let mut r = Random(0x9e3779b9u32.wrapping_mul(seed + 1) | 1);
            // Another background, which the copy unit clears.
            let mut s = Stream::default();
            s.bp(0x43, 0);
            s.bp(0x40, 0x1f);
            s.bp(0x49, 0);
            s.bp(0x4a, 639 | 527 << 10);
            s.bp(0x4b, 0x700000 >> 5);
            s.bp(0x4d, 40);
            s.bp(0x4f, r.next());
            s.bp(0x50, r.next());
            s.bp(0x51, 0x400000);
            s.bp(0x41, 0x18);
            s.bp(0x52, 0x840);
            p.send(&s);
            p.free = 0x100000;
            let mut text = String::new();
            for _ in 0..if seed < 80 { 1 } else { 4 } {
                draw(&mut p, &mut r, &mut text);
            }
            let [color, depth] = p.differs(12);
            if color.max(depth) > 0.004 {
                p.dump(&format!("{scale}-{seed}"));
                let line =
                    format!("scale {scale} seed {seed}: color {color} depth {depth}\n{text}");
                worst.push((color.max(depth), line));
            }
        }
    }
    // The simple ones first.
    worst.sort_by_key(|w| w.1.lines().count());
    for (_, line) in worst.iter().take(30) {
        println!("{line}");
    }
    assert!(worst.is_empty(), "{} scenes differ", worst.len());
}

/// Rectangles, each in one color.
fn patches(p: &mut Pair, r: &mut Random, count: u32) {
    let mut s = Stream::default();
    s.cp(0x50, 0x2200);
    s.cp(0x60, 0);
    s.cp(0x70, 5 << 14 | 1 << 13 | 4 << 1);
    s.xf(0x1009, &[0]);
    s.xf(0x103f, &[0]);
    s.xf(0x1018, &[0, 0]);
    for (reg, v) in PLAIN {
        s.bp(reg, v);
    }
    s.bp(0, 0);
    for _ in 0..count {
        let (x, y) = (r.below(100) as f32, r.below(100) as f32);
        let (w, h) = (1. + r.below(100) as f32, 1. + r.below(100) as f32);
        rectangle(&mut s, [x, x + w], [y, y + h], r.next() << 3);
    }
    p.send(&s);
}
fn rectangle(s: &mut Stream, [x0, x1]: [f32; 2], [y0, y1]: [f32; 2], color: u32) {
    s.0.extend([0x80, 0, 4]);
    for at in [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] {
        s.0.extend(at.iter().flat_map(|v| v.to_be_bytes()));
        s.0.extend(color.to_be_bytes());
    }
}
struct Target {
    dest: usize,
    stride: usize,
    command: u32,
}
fn copy(p: &mut Pair, [x, y, w, h]: [u32; 4], c: &Target) {
    let mut s = Stream::default();
    s.bp(0x49, x | y << 10);
    s.bp(0x4a, w - 1 | (h - 1) << 10);
    s.bp(0x4b, c.dest as u32 >> 5);
    s.bp(0x4d, c.stride as u32 >> 5);
    s.bp(0x4e, 256);
    s.bp(0x52, c.command);
    p.send(&s);
}
fn words(m: &mut GameCube, at: usize, count: usize) -> Vec<u32> {
    let bus = &mut m.state.bus;
    (0..count)
        .map(|i| bus.read(0x80000000 | (at + 4 * i) as u32, 4))
        .collect()
}

#[test]
#[ignore = "requires a GPU"]
fn copies_reach_the_memory_when_somebody_reads() {
    let _guard = crate::gpu::ADAPTER_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    const AT: usize = 0x200040;
    for tracked in [true, false] {
        let mut p = Pair::new(1, tracked);
        let mut r = Random(77);
        for (i, format) in (0..11).chain([0x18, 0x1d, 0x2]).enumerate() {
            for half in [0, 0x200] {
                patches(&mut p, &mut r, 5);
                p.store(AT, &[0x5a; 0x4000]);
                let command = (format & 7) << 4 | format & 8 | (format & 0x10) << 11 | half;
                let c = Target {
                    dest: AT,
                    // Room behind each row in some of them.
                    stride: 64 / if half != 0 { 2 } else { 1 } * 8 + 32 * (i % 3) * 8,
                    command,
                };
                copy(&mut p, [2 * i as u32, 4, 64, 32], &c);
                if tracked {
                    assert!(
                        p.gpu.state.bus.ram[AT..AT + 0x4000]
                            .iter()
                            .all(|&b| b == 0x5a)
                    );
                }
                // A write in between counts more than the copy.
                if !tracked {
                    p.finish()
                }
                p.store(AT + 72, &[1, 2, 3]);
                let [a, b] = p.machines().map(|m| words(m, AT - 64, 0x1000));
                assert!(a == b, "format {format:x} half {half:x} tracked {tracked}");
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn a_texture_follows_copies_and_writes() {
    let _guard = crate::gpu::ADAPTER_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    const AT: usize = 0x200040 & !31;
    for tracked in [true, false] {
        let mut p = Pair::new(1, tracked);
        let mut r = Random(5);
        let show = |p: &mut Pair, x: f32| {
            let mut s = Stream::default();
            s.bp(0x66, 0x001000);
            s.bp(0x80, 0);
            s.bp(0x88, 63 | 31 << 10 | 4 << 20);
            s.bp(0x94, AT as u32 / 32);
            s.bp(0x30, 63);
            s.bp(0x31, 31);
            s.bp(0x28, 64);
            s.bp(0xc0, 0x88fff);
            s.bp(0xc1, 0x8ffc0);
            s.bp(0, 1);
            s.floats(
                30 * 4,
                &[1. / 64., 0., 0., -x / 64., 0., 1. / 32., 0., -200. / 32.],
            );
            s.floats(32 * 4, &[0., 0., 0., 1.]);
            s.xf(0x1018, &[30 << 6, 0]);
            s.xf(0x103f, &[1]);
            s.xf(0x1040, &[4]);
            s.xf(0x1012, &[0]);
            rectangle(&mut s, [x, x + 64.], [200., 232.], 0);
            p.send(&s);
        };
        let c = Target {
            dest: AT,
            stride: 64 * 8,
            command: 4 << 4,
        };
        for i in 0..6 {
            patches(&mut p, &mut r, 5);
            copy(&mut p, [0, 0, 64, 32], &c);
            // Straight from the copy, and with some texels of the CPU.
            show(&mut p, 64. * i as f32);
            if !tracked {
                p.finish()
            }
            p.store(AT + 256 * i, &[0xf8; 200]);
            show(&mut p, 64. * i as f32 + 32.);
            assert_eq!(p.differs(4), [0.; 2], "{i} {tracked}");
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn a_state_in_the_middle_of_a_draw_goes_on() {
    let _guard = crate::gpu::ADAPTER_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (kind, count) in [(0x80u8, 12u8), (0x90, 12), (0x98, 11), (0xa0, 11)] {
        for cut in [0, 5, 12 * 3 + 7, 12 * 6, 12 * 7 + 1, 12 * 9 + 5] {
            let mut p = Pair::new(1, true);
            let mut r = Random(3 + cut as u32);
            patches(&mut p, &mut r, 3);
            let mut bytes = vec![kind, 0, count];
            for i in 0..u32::from(count) {
                let at = [40 + 40 * (i / 2), 60 + 80 * (i % 2) + r.below(30)];
                bytes.extend(at.iter().flat_map(|&v| (v as f32).to_be_bytes()));
                bytes.extend((r.next() << 3).to_be_bytes());
            }
            let rest = Stream(bytes.split_off(3 + cut));
            p.send(&Stream(bytes));
            let state = p.gpu.save_state();
            // The software continues from the state of the GPU, which goes on as well.
            p.exact.load_state(&state).unwrap();
            p.send(&rest);
            let differs = p.differs(12);
            assert!(
                differs[0] < 0.001 && differs[1] == 0.,
                "{kind:x} {cut}: {differs:?}"
            );
            // The next draw is complete again after the state was loaded there.
            for m in p.machines() {
                m.load_state(&state).unwrap();
            }
            assert!(p.gpu.state.bus.join());
            p.send(&rest);
            let mut s = Stream::default();
            rectangle(&mut s, [0., 640.], [0., 528.], 0x336699ff);
            p.send(&s);
            assert_eq!(p.differs(0), [0.; 2], "{kind:x} {cut}");
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn the_game_takes_the_gpu_over_from_the_boot_rom() {
    let _guard = crate::gpu::ADAPTER_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut p = Pair::new(1, true);
    let mut r = Random(4);
    patches(&mut p, &mut r, 5);
    p.gpu.state.bus.ipl = Some(vec![0; 2 << 20].into());
    let mut game = Pair::new(1, true);
    game.gpu.state.bus.gx.painter = None;
    p.gpu.finish_ipl(game.gpu);
    p.exact = game.exact;
    assert!(p.gpu.state.bus.gx.painter.is_some());
    for m in p.machines() {
        // Enough for the painter to meet its new memory.
        m.state.cpu.pc = 0x80003100;
        m.state.bus.write(0x80003100, 4, 0x48000000);
        m.run_cycles(1000).unwrap();
    }
    patches(&mut p, &mut r, 5);
    assert_eq!(p.differs(0), [0.; 2]);
}

#[test]
#[ignore = "requires a GPU"]
fn copies_and_menu_seams_keep_their_detail_when_enlarged() {
    let _guard = crate::gpu::ADAPTER_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut p = Pair::new(4, true);
    let mut r = Random(1);
    patches(&mut p, &mut r, 0);
    let painter = |p: &mut Pair| p.gpu.state.bus.gx.painter.take().unwrap();
    // Two panels with a gap between the pixel centres 80.5 and 79.5.
    let mut s = Stream::default();
    rectangle(&mut s, [0., 640.], [0., 528.], 0xff);
    rectangle(&mut s, [64., 80.3], [0., 20.], 0xffffffff);
    rectangle(&mut s, [80.45, 100.], [0., 20.], 0xffffffff);
    p.send(&s);
    let mut gpu = painter(&mut p);
    for x in 4 * 79..4 * 82 {
        assert_eq!(gpu.sample(x, 21) & 0xffffff, 0xffffff, "{x}");
    }
    p.gpu.state.bus.gx.painter = Some(gpu);
    // A slope, copied and shown again at its own size.
    let mut s = Stream::default();
    rectangle(&mut s, [0., 640.], [0., 528.], 0xff);
    s.0.extend([0x90, 0, 3]);
    for at in [[0f32, 0.], [32., 0.], [0., 32.]] {
        s.0.extend(at.iter().flat_map(|v| v.to_be_bytes()));
        s.0.extend([255; 4]);
    }
    p.send(&s);
    // The texture has the size of the copy, a partial tile, or more columns or rows.
    for (landed, wide, tall) in [
        (false, 32, 32),
        (true, 32, 32),
        (true, 30, 32),
        (true, 64, 32),
        (true, 32, 64),
    ] {
        let c = Target {
            dest: 0x200000,
            stride: 32 * (wide as usize).div_ceil(4),
            command: 4 << 4,
        };
        copy(&mut p, [0, 0, 32, 32], &c);
        if landed {
            words(&mut p.gpu, c.dest, 8);
        }
        let mut s = Stream::default();
        s.bp(0x66, 0x001000);
        s.bp(0x80, 0);
        s.bp(0x88, (wide - 1) | (tall - 1) << 10 | 4 << 20);
        s.bp(0x94, c.dest as u32 / 32);
        s.bp(0x30, wide - 1);
        s.bp(0x31, tall - 1);
        s.bp(0x28, 64);
        s.bp(0xc0, 0x88fff);
        s.bp(0xc1, 0x8ffc0);
        s.bp(0, 1);
        let [u, v] = [1. / wide as f32, 1. / tall as f32];
        s.floats(30 * 4, &[u, 0., 0., -64. * u, 0., v, 0., 0.]);
        s.floats(32 * 4, &[0., 0., 0., 1.]);
        s.xf(0x1018, &[30 << 6, 0]);
        s.xf(0x103f, &[1]);
        s.xf(0x1040, &[4]);
        s.xf(0x1012, &[0]);
        rectangle(&mut s, [64., 96.], [0., 32.], 0);
        // One sample of this native pixel lies inside, the opposite one outside. A plain
        // shader fills in until the one for enlarged copies is there.
        let (x, y) = (4 * (64 + 15), 4 * 16);
        let start = std::time::Instant::now();
        let mut gpu = loop {
            p.send(&s);
            let mut gpu = painter(&mut p);
            if gpu.sample(x, y) & 0xffffff == 0xffffff {
                break gpu;
            }
            p.gpu.state.bus.gx.painter = Some(gpu);
            assert!(start.elapsed().as_secs() < 60, "{landed} {wide}x{tall}");
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        assert_eq!(
            gpu.sample(x + 3, y + 3) & 0xffffff,
            0,
            "{landed} {wide}x{tall}"
        );
        p.gpu.state.bus.gx.painter = Some(gpu);
    }
}

#[test]
#[ignore = "requires a GPU"]
fn a_picture_stays_on_the_gpu_until_somebody_changes_it() {
    let _guard = crate::gpu::ADAPTER_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut p = Pair::new(2, true);
    let mut r = Random(9);
    for m in p.machines() {
        // An endless loop, and a picture at 0x100000.
        m.state.cpu.pc = 0x80003100;
        let bus = &mut m.state.bus;
        bus.write(0x80003100, 4, 0x48000000);
        bus.write(0xcc002000, 2, 240 << 4 | 1);
        bus.write(0xcc002002, 2, 1);
        bus.write(0xcc00201c, 4, 0x100000);
        bus.write(0xcc002048, 2, 0x2828);
    }
    let c = Target {
        dest: 0x100000,
        stride: 640 * 2,
        command: 0x4000,
    };
    for i in 0..4 {
        let mut s = Stream::default();
        patches(&mut p, &mut r, 0);
        rectangle(&mut s, [0., 640.], [0., 480.], 0xc0c0c0ff);
        p.send(&s);
        patches(&mut p, &mut r, 5);
        copy(&mut p, [0, 0, 640, 480], &c);
        for m in p.machines() {
            m.run_frame().unwrap();
        }
        // The host has to see the first one.
        assert_eq!(p.gpu.state.video.skipped, i > 0, "{i}");
        let gx = &p.gpu.state.bus.gx;
        assert!(gx.scanout(&p.gpu.state.video).is_some());
        p.gpu.collect();
        assert!(!p.gpu.state.video.skipped);
        assert!(p.gpu.state.video.pairs == p.exact.state.video.pairs, "{i}");
        let gx = &p.gpu.state.bus.gx;
        assert!(gx.scanout(&p.gpu.state.video).is_some());
    }
    // A changed byte is only in the native picture.
    p.gpu.state.bus.write(0x80100000, 4, 0x12345678);
    p.gpu.run_frame().unwrap();
    let gx = &p.gpu.state.bus.gx;
    assert!(gx.scanout(&p.gpu.state.video).is_none());
    assert_eq!(p.gpu.state.video.pairs[0], 0x12345678);
}
