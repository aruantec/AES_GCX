//! Tests of the translation, some of them on the GPU.

use super::*;
use crate::wiiu::latte;

const PLAIN: u32 = 8;
const PUSH_BEFORE: u32 = 9;
const POP_AFTER: u32 = 10;
const BREAK: u32 = 14;
const LAST: u32 = 1 << 31;
const LITERAL: u32 = 253;
const PV: u32 = 254;
const XYZW: u32 = 0o3210;

/// Control flow words and the clauses that belong to them.
#[derive(Default)]
struct Assembler {
    flow: Vec<[u32; 2]>,
    clauses: Vec<(usize, Vec<[u32; 2]>)>,
}

impl Assembler {
    fn alu(mut self, mode: u32, slots: &[[u32; 2]]) -> Self {
        self.clauses.push((self.flow.len(), slots.to_vec()));
        let count = slots.len() as u32 - 1;
        self.flow.push([0, count << 18 | mode << 26]);
        self
    }

    /// ALU clause with the first 32 vectors of a uniform block at selector 128.
    fn block(mut self, block: u32, slots: &[[u32; 2]]) -> Self {
        self = self.alu(PLAIN, slots);
        self.flow.last_mut().unwrap()[0] |= block << 22 | 2 << 30;
        self
    }

    fn texture(mut self, fetch: [u32; 3]) -> Self {
        let words = vec![[fetch[0], fetch[1]], [fetch[2], 0]];
        self.clauses.push((self.flow.len(), words));
        self.flow.push([0, 1 << 23]);
        self
    }

    fn vertex_fetch(mut self, fetch: [u32; 3]) -> Self {
        self = self.texture(fetch);
        self.flow.last_mut().unwrap()[1] = 2 << 23;
        self
    }

    /// Memory write. `kind` 1 adds the first component of register `index`.
    fn memory(mut self, code: u32, base: u32, gpr: u32, mask: u32, index: Option<u32>) -> Self {
        let place = index.map_or(0, |index| 1 << 13 | index << 23);
        let words = if code == 36 { 3 } else { 0 };
        self.flow.push([
            base | place | gpr << 15 | words << 30,
            7 | mask << 12 | code << 23,
        ]);
        self
    }

    fn control(mut self, code: u32, target: u32, pop: u32) -> Self {
        self.flow.push([target, code << 23 | pop]);
        self
    }

    /// `condition` is 2 for a set boolean and 3 for a clear one.
    fn boolean(mut self, code: u32, target: u32, condition: u32, constant: u32) -> Self {
        let high = code << 23 | condition << 8 | constant << 3;
        self.flow.push([target, high]);
        self
    }

    /// `target`: 0 color, 1 position, 2 parameter.
    fn export(mut self, target: u32, base: u32, gpr: u32) -> Self {
        self.flow
            .push([base | target << 13 | gpr << 15, XYZW | 40 << 23]);
        self
    }

    fn shader(mut self) -> Shader {
        self.flow.push([0, 1 << 21]);
        let mut all = self.flow.clone();
        for (at, slots) in self.clauses {
            if all.len() % 2 != 0 {
                all.push([0; 2]);
            }
            all[at][0] |= all.len() as u32;
            all.extend(slots);
        }
        let words = all.into_iter().flatten();
        let bytes: Vec<u8> = words.flat_map(u32::to_le_bytes).collect();
        latte::decode(&bytes, true).unwrap()
    }
}

/// Selector of a register component.
fn r(gpr: u32, component: u32) -> u32 {
    gpr | component << 10
}

/// Selector of a uniform register component.
fn c(index: u32, component: u32) -> u32 {
    256 + index | component << 10
}

/// An instruction that writes a component of a register. Codes from 256 on have three
/// operands.
fn op(code: u32, to: (u32, u32), a: u32, b: u32, c: u32) -> [u32; 2] {
    let destination = to.0 << 21 | to.1 << 29;
    let high = match code {
        256.. => c | (code - 256) << 13,
        _ => 1 << 4 | code << 7,
    };
    [a | b << 13, high | destination]
}

fn last([low, high]: [u32; 2]) -> [u32; 2] {
    [low | LAST, high]
}

/// Group with one instruction.
fn one(code: u32, to: (u32, u32), a: u32, b: u32) -> [u32; 2] {
    last(op(code, to, a, b, 0))
}

/// Predicate that sets the active pixels. The register is not written.
fn test(code: u32, a: u32, b: u32) -> [u32; 2] {
    let [low, high] = one(code, (127, 0), a, b);
    [low, high & !(1 << 4) | 0b1100]
}

fn literal(x: f32, y: f32) -> [u32; 2] {
    [x.to_bits(), y.to_bits()]
}

const L0: u32 = LITERAL;
const L1: u32 = LITERAL | 1 << 10;
const ADD: u32 = 0;
const MUL: u32 = 1;
const MOV: u32 = 25;
const PRED_GT: u32 = 33;
const PRED_NE: u32 = 35;
const JUMP: u32 = 10;
const ELSE: u32 = 13;
const POP: u32 = 14;

/// Copies the attributes in registers 1 and 2 to the position and parameter 0.
fn vertex() -> Shader {
    Assembler::default()
        .control(19, 0, 0)
        .export(1, 60, 1)
        .export(2, 0, 2)
        .shader()
}

fn setup() -> Setup {
    let attribute = |location, gpr| Attribute {
        location,
        gpr,
        kind: Number::Float,
    };
    let mut colors = [Number::Float; 8];
    colors[0] = Number::Uint;
    Setup {
        attributes: vec![attribute(0, 1), attribute(1, 2)],
        inputs: vec![Input {
            gpr: 0,
            parameter: Some(0),
            default: 0,
            interpolation: Interpolation::Linear,
            centroid: false,
            sprite: false,
        }],
        colors,
        ..Default::default()
    }
}

fn error(fragment: Assembler) -> String {
    translate(&vertex(), &fragment.shader(), &setup())
        .map(|p| p.wgsl)
        .unwrap_err()
}

#[test]
fn links_semantics_to_registers() {
    let inputs = link(
        &[7 | 1 << 11, 9 | 1 << 8 | 1 << 10, 5 | 3 << 8, 3 | 1 << 12],
        &[3 | 9 << 8 | 7 << 16 | 8 << 24, 5],
        4,
    );
    let parameters: Vec<_> = inputs.iter().map(|i| (i.gpr, i.parameter)).collect();
    // The fifth identifier is not exported.
    assert_eq!(
        parameters,
        [(0, Some(2)), (1, Some(1)), (2, None), (3, Some(0))]
    );
    use Interpolation::*;
    let kinds: Vec<_> = inputs.iter().map(|i| i.interpolation).collect();
    assert_eq!(kinds, [Perspective, Flat, Perspective, Linear]);
    assert_eq!(inputs[2].default, 3);
    assert!(inputs[0].centroid && !inputs[1].centroid);
}

#[test]
fn lays_out_the_uniform_buffer() {
    let mut draw = Draw::default();
    draw.ranges[1][16] = [5, 6];
    draw.loops[1][31] = 7;
    draw.booleans = [8, 9];
    draw.alpha_reference = 0.5;
    let bytes = draw.bytes();
    assert_eq!(bytes.len(), Draw::SIZE);
    assert_eq!(Stream::default().bytes().len(), Stream::SIZE);
    let word = |at: usize| u32::from_ne_bytes(bytes[4 * at..][..4].try_into().unwrap());
    assert_eq!([word(66), word(67)], [5, 6]);
    assert_eq!(word(68 + 63), 7);
    assert_eq!(word(132), 1f32.to_bits());
    assert_eq!([word(140), word(141), word(142)], [8, 9, 0.5f32.to_bits()]);
    draw.point[3] = 3.0;
    draw.geometry_ranges[16] = [10, 11];
    draw.geometry_booleans = 12;
    draw.geometry_loops[31] = 13;
    let bytes = draw.bytes();
    let word = |at: usize| u32::from_ne_bytes(bytes[4 * at..][..4].try_into().unwrap());
    assert_eq!(word(147), 3f32.to_bits());
    assert_eq!([word(180), word(181), word(182)], [10, 11, 12]);
    assert_eq!(word(215), 13);
}

#[test]
fn reports_what_it_cannot_translate() {
    let program = Assembler::default;
    let predicate = test(PRED_GT, r(0, 0), r(0, 1));
    let write = |mut program: Assembler, code: u32| {
        program.flow.push([0, 0xf << 12 | code << 23]);
        program
    };
    for (fragment, message) in [
        (program().control(POP, 0, 1), "more values popped"),
        (program().control(ELSE, 1, 0), "more values popped"),
        (program().control(9, 1, 0), "no loop"),
        (program().alu(BREAK, &[predicate]), "no loop"),
        (program().control(6, 1, 0), "ends in a loop"),
        (program().control(5, 0, 0), "LOOP_END without a loop"),
        (
            program().control(ELSE + 2, 1, 0).boolean(JUMP, 0, 2, 0),
            "jump back",
        ),
        (program().export(1, 60, 0), "Position export"),
        (program().control(21, 0, 0), "outside of a geometry program"),
        (write(program(), 38), "without a geometry program"),
        (
            program().vertex_fetch([5 << 8, 1 | XYZW << 9 | 1 << 21, 0]),
            "vertex fetch from buffer 5",
        ),
        // The jump arrives with an entry that the other way has popped.
        (
            program()
                .alu(PUSH_BEFORE, &[predicate])
                .control(JUMP, 3, 0)
                .control(POP, 0, 1),
            "stack differs",
        ),
    ] {
        let error = error(fragment);
        assert!(error.contains(message), "{error} instead of {message}");
        assert!(error.starts_with("fragment shader address "), "{error}");
    }
}

#[test]
fn lists_what_the_programs_use() {
    let fragment = Assembler::default()
        .block(3, &[one(MOV, (1, 0), 128, 0)])
        .alu(PLAIN, &[one(MOV, (1, 1), c(4, 0), 0)])
        .texture([16 | 5 << 8, 1 | XYZW << 9 | 0xf << 28, 6 << 15 | XYZW << 20])
        .export(0, 2, 1)
        .shader();
    let mut setup = setup();
    setup.textures[1].push(texture_2d(5));
    let program = translate(&vertex(), &fragment, &setup).unwrap();
    assert_eq!(program.blocks, [0, 1 << 3 | 1 << 16]);
    assert_eq!((program.colors, program.depth), (4, false));
    let bindings: Vec<_> = program
        .bindings
        .iter()
        .map(|b| (b.kind, b.group(), b.binding()))
        .collect();
    assert_eq!(
        bindings,
        [(BindingKind::Texture, 1, 5), (BindingKind::Sampler, 1, 38)]
    );
}

fn texture_2d(unit: u32) -> Texture {
    Texture {
        unit,
        dimension: Dimension::D2,
        kind: TextureKind::Float,
        swizzle: [0, 1, 2, 3],
    }
}

#[test]
fn keeps_simple_programs_simple() {
    // Two products and a sum, a branch and a texture.
    let setup = Setup {
        textures: [vec![], vec![texture_2d(0)]],
        ..setup()
    };
    let fragment = Assembler::default()
        .alu(
            PUSH_BEFORE,
            &[
                op(MUL, (1, 0), r(0, 0), c(1, 0), 0),
                last(op(272, (1, 1), r(0, 1), c(1, 1), c(1, 2))),
                test(PRED_GT, r(1, 0), 248),
            ],
        )
        .control(JUMP, 3, 1)
        .alu(POP_AFTER, &[one(ADD, (0, 0), r(1, 1), r(1, 0))])
        .texture([19, 2 | XYZW << 9 | 0xf << 28, XYZW << 20])
        .export(0, 0, 2)
        .shader();
    let text = translate(&vertex(), &fragment, &setup).unwrap().wgsl;
    let main = &text[text.find("@fragment").unwrap()..];
    let expected = [
        "r0x = link.value0.x;",
        "let k1 = vector(b33, 1i);",
        "r1x = (r0x * k1.x);",
        "r1y = ((r0y * k1.y) + k1.z);",
        "let c2 = (r1x > 0.0f);",
        "if c2 {",
        "r0x = (r1y + r1x);",
        "= textureSampleLevel(f_texture0, f_sampler0, vec2<f32>(r0x, r0y), 0.0f);",
    ];
    let mut rest = main;
    for line in expected {
        let at = rest.find(line);
        rest = &rest[at.unwrap_or_else(|| panic!("{line} in {main}"))..];
    }
    assert!(!main.contains("loop") && !main.contains("array"), "{main}");
    // Only functions that are called.
    assert_eq!(text.matches("\nfn ").count(), 1, "{text}");
}

#[test]
fn takes_care_of_values_that_are_not_finite() {
    let text = |slots: &[[u32; 2]], exact: bool| {
        let fragment = Assembler::default().alu(PLAIN, slots).export(0, 0, 1);
        let setup = Setup { exact, ..setup() };
        translate(&vertex(), &fragment.shader(), &setup)
            .unwrap()
            .wgsl
    };
    let square = one(MUL, (1, 0), r(0, 0), r(0, 1));
    assert!(text(&[square], false).contains("r1x = (r0x * r0y);"));
    assert!(text(&[square], true).contains("r1x = mul(r0x, r0y);"));
    // The infinite length of a vector of zeros, through a copy. A clamp ends it.
    let root = one(105, (0, 1), r(0, 2), 0);
    let copy = one(MOV, (0, 0), r(0, 1), 0);
    assert!(text(&[root, copy, square], false).contains("r1x = mul(r0x, r0y);"));
    let clamp = |[low, high]: [u32; 2]| [low, high | 1 << 31];
    assert!(text(&[clamp(root), copy, square], false).contains("r1x = (r0x * r0y);"));
}

#[test]
fn exports_what_the_control_registers_allow() {
    let fragment = Assembler::default()
        .export(0, 0, 0)
        .export(0, 61, 1)
        .shader();
    let vertex = Assembler::default()
        .control(19, 0, 0)
        .export(1, 60, 1)
        .export(1, 61, 2)
        .export(1, 62, 2)
        .shader();
    let run = |depth_control, output_control, clip_distances| {
        let setup = Setup {
            depth_control,
            output_control,
            clip_distances,
            multiwrite: 0b110,
            ..setup()
        };
        let program = translate(&vertex, &fragment, &setup).unwrap();
        #[cfg(feature = "host-gpu")]
        validate(&program.wgsl).unwrap();
        program
    };
    let program = run(None, 0, false);
    assert!(program.depth && !program.sample_mask && !program.stencil);
    assert_eq!((program.colors, program.unused_positions), (0b111, 0b110));
    let program = run(Some(0x102), 0b1001, true);
    assert!(!program.depth && program.sample_mask && program.stencil);
    assert!(program.clip_distances);
    assert_eq!(program.unused_positions, 0b010);
    assert!(program.wgsl.contains("clip: array<f32, 4>"));
    // Without the feature of the device.
    let program = run(Some(1), 0b1001, false);
    assert!(program.depth && !program.sample_mask && !program.clip_distances);
}

#[test]
fn lists_textures_before_the_translation() {
    let fetch = |code: u32, unit: u32| [code | unit << 8, XYZW << 9, 2 << 15 | XYZW << 20];
    let fragment = Assembler::default()
        .texture(fetch(16, 3))
        .texture(fetch(16, 3))
        .texture(fetch(24, 4))
        .texture(fetch(3, 5))
        .texture(fetch(7, 6))
        .export(0, 0, 0)
        .shader();
    let of = |unit, compared, loaded| TextureUse {
        unit,
        sampler: 2,
        compared,
        loaded,
    };
    assert_eq!(
        texture_uses(&fragment),
        [of(3, false, false), of(4, true, false), of(5, false, true)]
    );
    let program = translate(&vertex(), &fragment, &setup()).unwrap();
    assert_eq!(program.missing_textures, [0, 0b111000]);
}

/// Random programs that are valid.
struct Random {
    seed: u32,
    /// Registers and constants are selected by index.
    relative: bool,
    fragment: bool,
    /// Without what the host leaves open: textures and results that are not finite.
    exact: bool,
}

impl Random {
    fn below(&mut self, end: u32) -> u32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        (self.seed >> 3) % end
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u32) as usize]
    }

    /// `known` are the units with a result.
    fn source(&mut self, known: &[bool; 5]) -> u32 {
        let component = self.below(4) << 10;
        let negate = u32::from(self.below(4) == 0) << 12;
        let relative = u32::from(self.relative && self.below(4) == 0) << 9;
        let select = match self.below(9) {
            0 | 1 => 256 + self.below(8) | relative,
            2 => 128 + self.below(32) | relative,
            3 => 248 + self.below(5),
            4 => LITERAL,
            5 if known[4] => 255,
            6 if known[(component >> 10) as usize] => PV,
            _ => self.below(6) | relative,
        };
        select | component | negate
    }

    fn group(&mut self, known: &mut [bool; 5], mask: Option<bool>) -> Vec<[u32; 2]> {
        const VECTOR: [u32; 46] = [
            0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 25, 25, 25, 48,
            49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 61, 112, 113, 114, 272, 273, 276, 279, 280,
            282, 284, 286,
        ];
        const TRANS: [u32; 31] = [
            97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 115, 116, 117,
            118, 119, 120, 121, 268, 269, 270, 271, 0, 1, 25, 52, 272,
        ];
        let mut slots = vec![];
        let mut units = [false; 5];
        let push = |random: &mut Self, slots: &mut Vec<_>, code: u32, component: u32| {
            let to = (random.below(6), component);
            let [a, b, c] = std::array::from_fn(|_| random.source(known));
            let [mut low, mut high] = op(code, to, a, b, c);
            low |= random.pick(&[0, 4]) << 26;
            if random.below(6) == 0 {
                low |= random.pick(&[2, 3]) << 29;
            }
            if code < 256 {
                high |= random.below(4) & random.below(4);
                if random.below(6) == 0 {
                    high &= !(1 << 4);
                }
                if result_class(AluOp::from_code(code).unwrap()) == Class::Float {
                    high |= (random.below(4) & random.below(4)) << 5;
                }
            }
            high |= u32::from(random.below(6) == 0) << 31;
            high |= u32::from(random.relative && random.below(8) == 0) << 28;
            slots.push([low, high]);
        };
        if let Some(mask) = mask {
            let code = self.pick(&[32, 33, 34, 35, 30, 66, 67, 69, 40, 41, 74, 36, 37]);
            let [low, high] = op(code, (3, 0), self.source(known), self.source(known), 0);
            slots.push([low, high | u32::from(mask) << 2 | 1 << 3]);
            units[0] = true;
        } else if self.below(6) == 0 {
            let code = self.pick(&[80, 81, 82, 83]);
            for component in 0..4 {
                push(self, &mut slots, code, component);
                units[component as usize] = true;
            }
        } else {
            for component in 0..4 {
                if self.below(2) == 0 {
                    let codes: &[u32] = match self.below(8) {
                        0 if self.fragment => &[44, 45, 47, 64, 70],
                        1 => &[21, 22, 24],
                        _ => &VECTOR,
                    };
                    let code = self.pick(codes);
                    push(self, &mut slots, code, component);
                    units[component as usize] = true;
                }
            }
        }
        if slots.is_empty() || self.below(3) == 0 {
            let code = self.pick(&TRANS);
            let component = self.below(4);
            if units[component as usize] || code > 96 && code < 122 || (268..272).contains(&code) {
                push(self, &mut slots, code, component);
                units[4] = true;
            } else if slots.is_empty() {
                push(self, &mut slots, 25, component);
                units[component as usize] = true;
            }
        }
        *slots.last_mut().unwrap() = last(*slots.last().unwrap());
        *known = units;
        // Pairs of literals up to the highest one.
        let fields = slots.iter().flat_map(|[low, high]| {
            let three = high >> 15 & 7 != 0;
            let op = AluOp::from_code(high >> 7 & 0x7ff);
            let count = if three {
                3
            } else {
                op.map_or(2, AluOp::operands)
            };
            [low & 0x1fff, low >> 13 & 0x1fff, high & 0x1fff]
                .into_iter()
                .take(count)
        });
        let literals = fields.filter(|f| f & 0x1ff == LITERAL);
        let pairs = literals.map(|f| (f >> 11 & 1) + 1).max().unwrap_or(0);
        for _ in 0..pairs {
            let values = [0.0, 1.5, -2.0, 3.0, 0.25].map(f32::to_bits);
            let special = [7, 0x8000_0000, 0xffff_ffff, 0x7f80_0000, 0x7f7f_ffff, 33];
            slots.push(std::array::from_fn(|_| {
                if self.exact || self.below(3) != 0 {
                    self.pick(&values)
                } else {
                    self.pick(&special)
                }
            }));
        }
        slots
    }

    fn clause(&mut self, program: &mut Assembler, mode: u32, mask: bool, set: bool) {
        let mut slots = vec![];
        let mut known = [false; 5];
        for _ in 0..self.below(4) {
            slots.extend(self.group(&mut known, None));
        }
        if mask || self.below(4) == 0 {
            slots.extend(self.group(&mut known, Some(set)));
        }
        for _ in 0..self.below(3) {
            slots.extend(self.group(&mut known, None));
        }
        if slots.is_empty() {
            slots.push(one(MOV, (0, 0), 249, 0));
        }
        if slots.len() > 128 {
            return self.clause(program, mode, mask, set);
        }
        let whole = u32::from(!self.exact && self.below(5) == 0) << 30;
        program.clauses.push((program.flow.len(), slots.clone()));
        // The first 32 vectors of a block, or lines behind the loop index.
        let lock = if self.relative && self.below(3) == 0 {
            3
        } else {
            2
        };
        program.flow.push([
            self.below(3) << 22 | lock << 30,
            (slots.len() as u32 - 1) << 18 | mode << 26 | whole,
        ]);
    }

    fn fetch(&mut self) -> [u32; 3] {
        let code = 3 + self.below(29);
        let mut select = || {
            (0..4).fold(0, |all, i| {
                all | self.pick(&[0, 1, 2, 3, 4, 5, 7]) << (3 * i)
            })
        };
        let (from, to) = (select(), select());
        [
            code | self.below(8) << 8 | self.below(6) << 16,
            self.below(6) | to << 9 | self.pick(&[0, 8, 0x7c]) << 21 | self.pick(&[0, 0xf]) << 28,
            from << 20 | self.below(4) << 15 | self.pick(&[0, 0, 2, 0x1f, 3 << 5, 0x41]),
        ]
    }

    /// Instructions with nested branches and loops.
    fn body(&mut self, program: &mut Assembler, depth: u32, inside: bool) {
        for _ in 0..1 + self.below(3) {
            let start = program.flow.len();
            let choice = if depth > 3 {
                self.below(3)
            } else {
                self.below(9)
            };
            match choice {
                // if, with a jump that pops or a clause that does.
                3 | 4 => {
                    self.clause(program, PUSH_BEFORE, true, true);
                    let jump = program.flow.len();
                    program.flow.push([0, JUMP << 23 | 1]);
                    self.body(program, depth + 1, inside);
                    if choice == 3 {
                        self.clause(program, POP_AFTER, false, false);
                        program.flow[jump][0] = program.flow.len() as u32;
                        continue;
                    }
                    program.flow[jump] = [program.flow.len() as u32, JUMP << 23];
                    let other = program.flow.len();
                    program.flow.push([0, ELSE << 23 | 1]);
                    self.body(program, depth + 1, inside);
                    program.flow.push([0, POP << 23 | 1]);
                    program.flow[other][0] = program.flow.len() as u32;
                }
                5 => {
                    let condition = 2 + self.below(2);
                    program
                        .flow
                        .push([0, JUMP << 23 | condition << 8 | self.below(32) << 3]);
                    self.body(program, depth + 1, inside);
                    program.flow[start][0] = program.flow.len() as u32;
                }
                6 | 7 if depth < 3 => {
                    program
                        .flow
                        .push([0, self.pick(&[4, 7]) << 23 | self.below(4) << 3]);
                    self.body(program, depth + 1, true);
                    program.flow.push([start as u32 + 1, 5 << 23]);
                    program.flow[start][0] = program.flow.len() as u32;
                }
                8 if inside => {
                    let mode = self.pick(&[BREAK, 13]);
                    self.clause(program, mode, true, true);
                }
                0 if !self.exact => {
                    let words = self.fetch();
                    *program = std::mem::take(program).texture(words);
                }
                _ => self.clause(program, PLAIN, false, false),
            }
        }
    }

    fn program(&mut self) -> Shader {
        let mut program = Assembler::default();
        if !self.fragment {
            program = program.control(19, 0, 0);
        }
        self.body(&mut program, 0, false);
        if self.fragment {
            program.export(0, 0, 2).shader()
        } else {
            program.export(1, 60, 1).export(2, 0, 2).shader()
        }
    }

    fn setup(&mut self) -> Setup {
        let mut setup = setup();
        use Dimension::*;
        let dimensions = [D1, D1Array, D2, D2Array, D3, Cube, CubeArray];
        let kinds = [TextureKind::Float, TextureKind::Float, TextureKind::Depth];
        for stage in 0..2 {
            for unit in 0..7 {
                let dimension = self.pick(&dimensions);
                setup.textures[stage].push(Texture {
                    unit,
                    dimension,
                    kind: if unit == 6 && !dimension.is_cube() {
                        TextureKind::Uint
                    } else if dimension == D3 {
                        TextureKind::Float
                    } else {
                        self.pick(&kinds)
                    },
                    swizzle: std::array::from_fn(|_| self.pick(&[0, 1, 2, 3, 4, 5, 49])),
                });
            }
        }
        setup.exact = self.below(2) == 0;
        setup.points = self.below(4) == 0;
        setup.colors[0] = self.pick(&[Number::Float, Number::Uint, Number::Sint]);
        setup.alpha_test = self.pick(&[None, Some(Compare::Greater), Some(Compare::Never)]);
        setup.multiwrite = self.pick(&[0, 6]);
        setup.position = self.pick(&[None, Some(3)]);
        setup.inputs[0].interpolation = self.pick(&[Interpolation::Flat, Interpolation::Linear]);
        setup
    }
}

/// Checks a module like the device does.
#[cfg(feature = "host-gpu")]
fn validate(wgsl: &str) -> Result<(), String> {
    use wgpu::naga::{front::wgsl, valid};
    let module = wgsl::parse_str(wgsl).map_err(|e| e.emit_to_string(wgsl))?;
    valid::Validator::new(Default::default(), valid::Capabilities::all())
        .validate(&module)
        .map(|_| ())
        .map_err(|e| e.emit_to_string(wgsl))
}

#[test]
#[cfg(feature = "host-gpu")]
fn random_programs_give_valid_modules() {
    let mut accepted = 0;
    let mut errors = std::collections::BTreeMap::<String, u32>::new();
    for seed in 1..=600u32 {
        let mut random = Random {
            seed: seed.wrapping_mul(0x9e37_79b9),
            relative: seed % 4 == 0,
            fragment: false,
            exact: false,
        };
        let vertex = random.program();
        random.fragment = true;
        let fragment = random.program();
        let setup = random.setup();
        match translate(&vertex, &fragment, &setup) {
            Ok(program) => {
                accepted += 1;
                let stream = translate_stream(&vertex, &setup).unwrap();
                UNNESTED.set(true);
                let unnested = translate(&vertex, &fragment, &setup).unwrap();
                UNNESTED.set(false);
                for text in [&program.wgsl, &stream.wgsl, &unnested.wgsl] {
                    if let Err(error) = validate(text) {
                        panic!("seed {seed}: {error}");
                    }
                }
            }
            Err(error) => {
                let text = error.split(": ").last().unwrap_or_default().to_owned();
                *errors.entry(text).or_default() += 1;
            }
        }
    }
    println!("{accepted} translated, others {errors:?}");
    assert!(accepted > 400, "{accepted} translated, others {errors:?}");
}

#[cfg(feature = "host-gpu")]
mod gpu {
    use super::{FrontFace, Texture, *};
    use wgpu::{util::DeviceExt, *};

    const SIZE: u32 = 64;

    struct Host {
        device: Device,
        queue: Queue,
    }

    /// What a draw binds.
    struct Scene {
        setup: Setup,
        draw: Draw,
        constants: Vec<[u32; 4]>,
        views: Vec<TextureView>,
        /// Vertices of a geometry program.
        inputs: Vec<[u32; 4]>,
        /// Vertices of an input primitive.
        primitive: u32,
    }

    impl Default for Scene {
        fn default() -> Self {
            Self {
                setup: setup(),
                draw: Draw::default(),
                constants: vec![[0; 4]],
                views: vec![],
                inputs: vec![],
                primitive: 1,
            }
        }
    }

    impl Host {
        /// All backends of the machine, as they compile the text differently.
        fn all() -> Vec<Self> {
            let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
            let adapters = pollster::block_on(instance.enumerate_adapters(Backends::PRIMARY));
            let mut known = vec![];
            let hosts: Vec<_> = adapters
                .into_iter()
                .filter(|a| {
                    let info = a.get_info();
                    let id = (info.backend, info.vendor, info.device);
                    // Some adapters are listed more than once.
                    let new = !known.contains(&id);
                    known.push(id);
                    new && info.device_type != DeviceType::Cpu
                })
                .map(|adapter| {
                    println!("{:?}", adapter.get_info());
                    let (device, queue) =
                        pollster::block_on(adapter.request_device(&Default::default())).unwrap();
                    Self { device, queue }
                })
                .collect();
            assert!(!hosts.is_empty());
            hosts
        }

        /// Draws a square over a target of `SIZE` pixels. Parameter 0 counts pixels.
        fn run(&self, vertex: &Shader, fragment: &Shader, scene: &Scene) -> Vec<[u32; 4]> {
            let program = translate(vertex, fragment, &scene.setup).unwrap();
            self.draw(&program, scene)
        }

        fn draw(&self, program: &Program, scene: &Scene) -> Vec<[u32; 4]> {
            let device = &self.device;
            let pulled = program.inputs != 0;
            let layout = [Some(VertexBufferLayout {
                array_stride: 32,
                step_mode: VertexStepMode::Vertex,
                attributes: &vertex_attr_array![0 => Float32x4, 1 => Float32x4],
            })];
            let module = device.create_shader_module(ShaderModuleDescriptor {
                label: None,
                source: ShaderSource::Wgsl(program.wgsl.as_str().into()),
            });
            let target = TextureFormat::Rgba32Uint;
            let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
                label: None,
                layout: None,
                vertex: VertexState {
                    module: &module,
                    entry_point: Some("vertex"),
                    buffers: if pulled { &[] } else { &layout },
                    compilation_options: Default::default(),
                },
                fragment: Some(FragmentState {
                    module: &module,
                    entry_point: Some("fragment"),
                    targets: &[Some(target.into())],
                    compilation_options: Default::default(),
                }),
                primitive: PrimitiveState {
                    topology: if pulled || scene.setup.points {
                        PrimitiveTopology::TriangleList
                    } else {
                        PrimitiveTopology::TriangleStrip
                    },
                    ..Default::default()
                },
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
                depth_stencil: None,
            });
            let buffer = |contents: &[u8], usage| {
                device.create_buffer_init(&util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage,
                })
            };
            let size = SIZE as f32;
            let mut corners = vec![];
            for (x, y) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0f32)] {
                let place = [x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0];
                // Whole numbers at the centers.
                let count = [x * size - 0.5, y * size - 0.5, 0.0, 1.0];
                for _ in 0..if scene.setup.points { 4 } else { 1 } {
                    corners.extend(place.iter().chain(&count).flat_map(|f| f.to_ne_bytes()));
                }
            }
            let list = [0u32, 1, 2, 2, 1, 3].map(u32::to_ne_bytes).concat();
            let list = buffer(&list, BufferUsages::INDEX);
            let corners = buffer(&corners, BufferUsages::VERTEX);
            // Vertices of a geometry program follow the constants.
            let mut setup = scene.draw;
            if pulled {
                setup.first_vertex = scene.constants.len() as u32;
            }
            let draw = buffer(&setup.bytes(), BufferUsages::UNIFORM);
            let words = scene.constants.iter().chain(&scene.inputs).flatten();
            let constants: Vec<u8> = words.flat_map(|w| w.to_ne_bytes()).collect();
            let constants = buffer(&constants, BufferUsages::STORAGE);
            let samplers = [None, Some(CompareFunction::LessEqual)].map(|compare| {
                device.create_sampler(&SamplerDescriptor {
                    compare,
                    ..Default::default()
                })
            });

            let mut entries = vec![(0, 0, draw.as_entire_binding())];
            if pulled || program.wgsl.contains("vector(b") {
                entries.push((0, 1, constants.as_entire_binding()));
            }
            for binding in &program.bindings {
                let resource = match binding.kind {
                    BindingKind::Texture => {
                        BindingResource::TextureView(&scene.views[binding.unit as usize])
                    }
                    BindingKind::Sampler => BindingResource::Sampler(&samplers[0]),
                    BindingKind::Comparison => BindingResource::Sampler(&samplers[1]),
                };
                entries.push((binding.group(), binding.binding(), resource));
            }

            let output = device.create_texture(&TextureDescriptor {
                label: None,
                size: extent(SIZE, SIZE, 1),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: target,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let row = SIZE * 16;
            let result = device.create_buffer(&BufferDescriptor {
                label: None,
                size: u64::from(row * SIZE),
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let view = output.create_view(&Default::default());
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations::default(),
                    })],
                    ..Default::default()
                });
                pass.set_pipeline(&pipeline);
                pass.set_vertex_buffer(0, corners.slice(..));
                for group in 0..3 {
                    let entries: Vec<_> = entries
                        .iter()
                        .filter(|(g, ..)| *g == group)
                        .map(|(_, binding, resource)| BindGroupEntry {
                            binding: *binding,
                            resource: resource.clone(),
                        })
                        .collect();
                    if !entries.is_empty() {
                        let group_entries = device.create_bind_group(&BindGroupDescriptor {
                            label: None,
                            layout: &pipeline.get_bind_group_layout(group),
                            entries: &entries,
                        });
                        pass.set_bind_group(group, &group_entries, &[]);
                    }
                }
                if pulled {
                    let vertices = scene.inputs.len() as u32 / program.inputs;
                    let primitives = vertices / scene.primitive;
                    pass.draw(0..primitives * program.geometry_vertices, 0..1);
                } else if scene.setup.points {
                    pass.set_index_buffer(list.slice(..), IndexFormat::Uint32);
                    pass.draw_indexed(0..6, 0, 0..1);
                } else {
                    pass.draw(0..4, 0..1);
                }
            }
            encoder.copy_texture_to_buffer(
                output.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &result,
                    layout: TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row),
                        rows_per_image: None,
                    },
                },
                output.size(),
            );
            let id = self.queue.submit([encoder.finish()]);
            result.slice(..).map_async(MapMode::Read, |r| r.unwrap());
            device
                .poll(PollType::Wait {
                    submission_index: Some(id),
                    timeout: None,
                })
                .unwrap();
            let bytes = result.slice(..).get_mapped_range().unwrap();
            bytes
                .chunks_exact(16)
                .map(|pixel| {
                    std::array::from_fn(|i| {
                        u32::from_ne_bytes(pixel[4 * i..][..4].try_into().unwrap())
                    })
                })
                .collect()
        }

        /// A texture with levels of floats.
        fn texture(
            &self,
            (width, height, layers): (u32, u32, u32),
            dimension: wgpu::TextureDimension,
            levels: u32,
            texel: impl Fn(u32, u32, u32, u32) -> [f32; 4],
        ) -> wgpu::Texture {
            let mut data = vec![];
            let volume = dimension == wgpu::TextureDimension::D3;
            // Layer by layer, each with its levels.
            for layer in 0..if volume { 1 } else { layers } {
                for level in 0..levels {
                    let depth = if volume { layers >> level } else { 1 };
                    for z in 0..depth {
                        for y in 0..height >> level {
                            for x in 0..width >> level {
                                let color = texel(x, y, layer + z, level);
                                data.extend(color.map(|f| (f * 255.0).round() as u8));
                            }
                        }
                    }
                }
            }
            self.device.create_texture_with_data(
                &self.queue,
                &TextureDescriptor {
                    label: None,
                    size: extent(width, height, layers),
                    mip_level_count: levels,
                    sample_count: 1,
                    dimension,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                util::TextureDataOrder::LayerMajor,
                &data,
            )
        }
    }

    fn extent(width: u32, height: u32, depth_or_array_layers: u32) -> Extent3d {
        Extent3d {
            width,
            height,
            depth_or_array_layers,
        }
    }

    fn floats(pixel: [u32; 4]) -> [f32; 4] {
        pixel.map(f32::from_bits)
    }

    /// Exact bits, or a float within a relative error.
    enum Expected {
        Bits(u32),
        Near(f32),
    }

    /// Operations with operands and results from the manual, calculated on the host.
    fn arithmetic() -> Vec<(u32, [u32; 3], Expected)> {
        let mut all = vec![];
        let inf = f32::INFINITY;
        let floats = [
            0.0, -0.0, 1.0, -1.0, 0.5, 1.5, 2.5, -2.5, 3.75, -3.75, 255.0, 1e-3, 3e9, 1e30, inf,
            -inf,
        ];
        let mut exact = |code: u32, inputs: [f32; 3], result: f32| {
            all.push((
                code,
                inputs.map(f32::to_bits),
                Expected::Bits(result.to_bits()),
            ));
        };
        let mul = |a: f32, b: f32| if a == 0.0 || b == 0.0 { 0.0 } else { a * b };
        let truth = |t: bool| f32::from(u8::from(t));
        for (i, a) in floats.into_iter().enumerate() {
            let (b, c) = (floats[(i * 5 + 3) % 16], floats[(i * 7 + 2) % 14]);
            let all = [a, b, c];
            if (a + b).is_finite() {
                exact(0, all, a + b);
            }
            if !(a * b).is_nan() {
                exact(2, all, a * b);
            }
            exact(1, all, mul(a, b));
            exact(3, all, if a >= b { a } else { b });
            exact(4, all, if a < b { a } else { b });
            exact(8, all, truth(a == b));
            exact(8, [a, a, c], 1.0);
            exact(9, all, truth(a > b));
            exact(10, all, truth(a >= b));
            exact(11, all, truth(a != b));
            if a.is_finite() {
                exact(16, all, a - a.floor());
                exact(17, all, a.trunc());
                exact(18, all, a.ceil());
                exact(19, all, a.round_ties_even());
                exact(20, all, a.floor());
            }
            exact(25, all, a);
            exact(280, all, if a == 0.0 { b } else { c });
            exact(281, all, if a > 0.0 { b } else { c });
            exact(282, all, if a >= 0.0 { b } else { c });
            // Predicates count levels.
            exact(32, all, 1.0 - truth(a == b));
            exact(33, all, 1.0 - truth(a > b));
            if a.is_finite() {
                let (t, zero) = (b == 0.0, a == 0.0);
                exact(40, all, if t && zero { 0.0 } else { a + 1.0 });
                let inverse = if a == 1.0 { 0.0 } else { a };
                exact(36, all, if zero { 1.0 } else { inverse });
                exact(39, all, if zero { 0.0 } else { a });
                if b.is_finite() {
                    exact(37, all, if a <= b { 0.0 } else { a - b });
                }
            }
        }
        exact(38, [0.0; 3], f32::MAX);
        exact(100, [0.0; 3], f32::MAX);
        exact(100, [-0.0, 0.0, 0.0], -f32::MAX);
        exact(101, [0.0; 3], 0.0);
        exact(101, [-0.0, 0.0, 0.0], -0.0);
        exact(102, [0.0; 3], inf);
        exact(103, [0.0; 3], f32::MAX);
        exact(104, [0.0; 3], 0.0);
        exact(98, [0.0; 3], -f32::MAX);
        exact(99, [0.0; 3], -inf);
        // Specular power of a light: 0, unless the last factor is positive.
        exact(268, [2.0, 3.0, 1.0], 6.0);
        exact(268, [2.0, 3.0, 0.0], -f32::MAX);
        exact(268, [2.0, -inf, 1.0], -f32::MAX);
        exact(270, [2.0, 3.0, 1.0], 24.0);
        exact(271, [2.0, 3.0, 1.0], 3.0);
        for (code, factor) in [(272, 1.0), (273, 2.0), (274, 4.0), (275, 0.5)] {
            exact(code, [1.5, 2.0, 0.25], 3.25 * factor);
            exact(code, [inf, 0.0, 0.25], 0.25 * factor);
            exact(code + 4, [1.5, 2.0, 0.25], 3.25 * factor);
        }
        let mut near = |code: u32, a: f32, result: f32| {
            all.push((code, [a.to_bits(), 0, 0], Expected::Near(result)));
        };
        for a in [0.25f32, 1.0, 2.0, 3.0, 0.7, 10.0] {
            near(97, a, a.exp2());
            near(98, a, a.log2());
            near(99, a, a.log2());
            near(100, a, 1.0 / a);
            near(101, a, 1.0 / a);
            near(102, -a, -1.0 / a);
            near(103, a, 1.0 / a.sqrt());
            near(104, a, 1.0 / a.sqrt());
            near(105, a, 1.0 / a.sqrt());
            near(106, a, a.sqrt());
            // In turns, up to half of one.
            let part = (a - 3.0) / 14.0;
            near(110, part, (part * std::f32::consts::TAU).sin());
            near(111, part, (part * std::f32::consts::TAU).cos());
        }

        let mut int = |code: u32, a: u32, b: u32, result: u32| {
            all.push((code, [a, b, 0x55], Expected::Bits(result)));
        };
        let ints = [
            0, 1, 2, 3, 7, 31, 32, 33, 0xffff, 0x10000, 0x12345678, 0x7fffffff, 0x80000000,
            0x80000001, 0xfffffffe, 0xffffffff,
        ];
        let mask = |t: bool| if t { u32::MAX } else { 0 };
        let truth = |t: bool| if t { 1f32.to_bits() } else { 0 };
        for (i, a) in ints.into_iter().enumerate() {
            for b in [ints[(i * 3 + 1) % 16], ints[(i * 7 + 6) % 16], a] {
                let (x, y) = (a as i32, b as i32);
                int(48, a, b, a & b);
                int(49, a, b, a | b);
                int(50, a, b, a ^ b);
                int(51, a, b, !a);
                int(52, a, b, a.wrapping_add(b));
                int(53, a, b, a.wrapping_sub(b));
                int(54, a, b, x.max(y) as u32);
                int(55, a, b, x.min(y) as u32);
                int(56, a, b, a.max(b));
                int(57, a, b, a.min(b));
                int(58, a, b, mask(a == b));
                int(59, a, b, mask(x > y));
                int(60, a, b, mask(x >= y));
                int(61, a, b, mask(a != b));
                int(62, a, b, mask(a > b));
                int(63, a, b, mask(a >= b));
                int(30, a, b, truth(a <= b));
                int(67, a, b, truth(x <= y));
                int(112, a, b, (x >> b.min(31)) as u32);
                int(113, a, b, a.checked_shr(b).unwrap_or(0));
                int(114, a, b, a.checked_shl(b).unwrap_or(0));
                int(115, a, b, a.wrapping_mul(b));
                int(117, a, b, a.wrapping_mul(b));
                let high = i64::from(x) * i64::from(y) >> 32;
                int(116, a, b, high as u32);
                int(118, a, b, (u64::from(a) * u64::from(b) >> 32) as u32);
                int(284, a, b, if a == 0 { b } else { 0x55 });
                int(285, a, b, if x > 0 { b } else { 0x55 });
                int(286, a, b, if x >= 0 { b } else { 0x55 });
            }
            if a > 1 {
                int(120, a, 0, ((1u64 << 32) / u64::from(a)) as u32);
            }
            int(108, a, 0, (a as i32 as f32).to_bits());
            int(109, a, 0, (a as f32).to_bits());
        }
        for a in [0.0f32, 1.0, 1.9, 1000.5] {
            int(107, a.to_bits(), 0, a as u32);
            int(107, (-a).to_bits(), 0, -a as i32 as u32);
            int(121, a.to_bits(), 0, a as u32);
            int(12, a.to_bits(), 1f32.to_bits(), mask(a == 1.0));
            int(13, a.to_bits(), 1f32.to_bits(), mask(a > 1.0));
        }
        all
    }

    /// Fragment (x, 0) shows component x % 4 of result register x / 4. This selects
    /// registers with the address register.
    fn show_registers(program: Assembler) -> Shader {
        let relative = |component| {
            let [low, high] = op(MOV, (2, component), r(8, component), 0, 0);
            [low | 1 << 9, high]
        };
        program
            .alu(
                PLAIN,
                &[
                    one(22, (127, 0), r(0, 0), 0),
                    relative(0),
                    relative(1),
                    relative(2),
                    last(relative(3)),
                ],
            )
            .export(0, 0, 2)
            .shader()
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn computes_like_the_manual() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        let cases = arithmetic();
        println!("{} operations", cases.len());
        let start = std::time::Instant::now();
        for host in Host::all() {
            println!("{:?}", start.elapsed());
            for cases in cases.chunks(64) {
                let mut scene = Scene::default();
                scene.setup.exact = true;
                scene.constants = cases
                    .iter()
                    .map(|(_, inputs, _)| [inputs[0], inputs[1], inputs[2], 0])
                    .collect();
                scene.draw.ranges[1][16] = [0, cases.len() as u32];
                // Operands come from registers, as only 128 constants fit a clause.
                let mut program = Assembler::default();
                for (i, chunk) in cases.chunks(16).enumerate() {
                    let mut slots = vec![];
                    for (j, (code, ..)) in chunk.iter().enumerate() {
                        let case = (i * 16 + j) as u32;
                        let to = (8 + case / 4, case % 4);
                        slots.push(last(op(*code, to, c(case, 0), c(case, 1), r(4, 2))));
                        // The third operand cannot be in the same word.
                        slots.insert(slots.len() - 1, one(MOV, (4, 2), c(case, 2), 0));
                    }
                    program = program.alu(PLAIN, &slots);
                }
                let pixels = host.run(&vertex(), &show_registers(program), &scene);
                for (i, (code, inputs, expected)) in cases.iter().enumerate() {
                    let bits = pixels[i / 4][i % 4];
                    let ok = match expected {
                        Expected::Bits(e) => {
                            // Hosts may drop the sign of a zero that is computed.
                            bits == *e
                                || (*code < 48 || (97..=106).contains(code) || *code > 255)
                                    && (bits | e) << 1 == 0
                        }
                        Expected::Near(e) => {
                            let value = f32::from_bits(bits);
                            (value - e).abs() <= e.abs().max(0.1) * 2e-6
                        }
                    };
                    let shown = match expected {
                        Expected::Bits(e) => *e,
                        Expected::Near(e) => e.to_bits(),
                    };
                    assert!(ok, "operation {code} {inputs:x?}: {bits:x} for {shown:x}");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn draws_a_transformed_pair() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        // Four products with the rows of a matrix in uniform block 2.
        let mut slots = vec![];
        for row in 0..4 {
            for i in 0..4 {
                let mut dot = op(80, (3, i), r(1, i), 128 + row | i << 10, 0);
                if i != row {
                    dot[1] &= !(1 << 4);
                }
                slots.push(dot);
            }
            slots.last_mut().unwrap()[0] |= LAST;
        }
        let vertex = Assembler::default()
            .control(19, 0, 0)
            .block(2, &slots)
            .export(1, 60, 3)
            .export(1, 61, 3)
            .export(2, 1, 2)
            .shader();
        // The color is x + 1, x * 2 at half range, a literal and the previous result.
        // The parameter without a match has the default (0, 0, 0, 1).
        let halved = {
            let [low, high] = op(MUL, (4, 1), r(0, 0), L0, 0);
            [low, high | 3 << 5]
        };
        let fragment = Assembler::default()
            .alu(
                PLAIN,
                &[
                    op(ADD, (4, 0), r(0, 0), r(1, 3), 0),
                    last(halved),
                    literal(2.0, 0.0),
                    op(MOV, (4, 2), L1, 0, 0),
                    one(MOV, (4, 3), PV, 0),
                    literal(0.0, -7.0),
                ],
            )
            .export(0, 0, 4)
            .shader();
        let mut scene = Scene::default();
        scene.setup.inputs[0].parameter = Some(1);
        scene.setup.inputs.push(Input {
            gpr: 1,
            parameter: None,
            default: 1,
            interpolation: Interpolation::Perspective,
            centroid: false,
            sprite: false,
        });
        // Half the size, moved to the right by half a unit, then turned over by the
        // scale of the draw.
        let rows = [
            [0.5, 0.0, 0.0, 0.5f32],
            [0.0, 0.5, 0.0, 0.5],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        scene.constants = [[[9; 4]; 3].as_slice(), &rows.map(|r| r.map(f32::to_bits))].concat();
        scene.draw.ranges[0][2] = [3, 4];
        scene.draw.scale = [1.0, -1.0, 0.5, 1.0];
        scene.draw.offset = [0.0, 0.0, 0.5, 0.0];
        let program = translate(&vertex, &fragment, &scene.setup).unwrap();

        assert_eq!(program.unused_positions, 2);
        for host in Host::all() {
            let pixels = host.run(&vertex, &fragment, &scene);
            for (i, pixel) in pixels.into_iter().enumerate() {
                let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
                if x < 32 || y < 32 {
                    assert_eq!(pixel, [0; 4], "{x} {y}");
                    continue;
                }
                let value = (x - 32) as f32 * 2.0 + 0.5;
                let pixel = floats(pixel);
                assert!((pixel[0] - value - 1.0).abs() < 1e-3, "{x} {y}: {pixel:?}");
                assert!((pixel[1] - value).abs() < 1e-3, "{x} {y}: {pixel:?}");
                assert_eq!(pixel[2], -7.0);
                assert_eq!(pixel[3], pixel[0]);
            }
        }
    }

    /// Rounds the counters in r0.xy to r1.xy.
    fn counters(program: Assembler) -> Assembler {
        let round = |i| op(19, (1, i), r(0, i), 0, 0);
        program.alu(PLAIN, &[round(0), last(round(1))])
    }

    fn check(program: Assembler, scene: &Scene, expected: impl Fn(u32, u32) -> [f32; 4]) {
        let shader = program.export(0, 0, 2).shader();
        for host in Host::all() {
            for unnested in [false, true] {
                UNNESTED.set(unnested);
                let pixels = host.run(&vertex(), &shader, scene);
                UNNESTED.set(false);
                for (i, pixel) in pixels.into_iter().enumerate() {
                    let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
                    assert_eq!(floats(pixel), expected(x, y), "pixel {x} {y} {unnested}");
                }
            }
        }
    }

    /// One Vulkan driver never left the loop over the blocks of these programs.
    #[test]
    #[ignore = "requires a GPU"]
    fn leaves_programs_without_nesting() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        let mut scene = Scene::default();
        scene.setup.exact = true;
        scene.constants = (0..100)
            .map(|i| [i as f32 * 0.5, 1.0, 40.0 - i as f32, 2.0].map(f32::to_bits))
            .collect();
        for i in 0..17 {
            scene.draw.ranges[1][i] = [i as u32 * 3, 40];
        }
        scene.draw.loops[1] = std::array::from_fn(|i| i as u32 % 5 | 1 << 12 | 1 << 24);
        scene.draw.booleans[1] = 0x5a3c_96a5;
        for host in Host::all() {
            for seed in [5540u32, 6902] {
                let mut random = Random {
                    seed: seed.wrapping_mul(0x9e37_79b9),
                    relative: seed % 4 == 0,
                    fragment: true,
                    exact: true,
                };
                UNNESTED.set(true);
                let program = translate(&vertex(), &random.program(), &scene.setup).unwrap();
                UNNESTED.set(false);
                assert!(program.wgsl.contains("var node"));
                assert_eq!(host.draw(&program, &scene).len(), (SIZE * SIZE) as usize);
            }
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn follows_branches() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        let add = |component, value| {
            [
                one(ADD, (2, component), r(2, component), L0),
                literal(value, 0.0),
            ]
        };
        let more = |component, value| [test(PRED_GT, r(1, component), L0), literal(value, 0.0)];
        // if x > 20 { if y > 30 { +1 } else { +2 } } else { +4 }, then +8 for all. The
        // stack is popped when the jump of ELSE is taken.
        let nested = counters(Assembler::default())
            .alu(PUSH_BEFORE, &more(0, 20.0))
            .control(JUMP, 8, 0)
            .alu(PUSH_BEFORE, &more(1, 30.0))
            .control(JUMP, 6, 0)
            .alu(PLAIN, &add(0, 1.0))
            .control(ELSE, 8, 1)
            .alu(POP_AFTER, &add(0, 2.0))
            .control(ELSE, 10, 1)
            .alu(POP_AFTER, &add(0, 4.0))
            .alu(PLAIN, &add(0, 8.0));
        check(nested, &Scene::default(), |x, y| {
            let value = match (x > 20, y > 30) {
                (true, true) => 1.0,
                (true, false) => 2.0,
                _ => 4.0,
            };
            [value + 8.0, 0.0, 0.0, 0.0]
        });

        // A jump that pops: if x > 40 { +1 }. Then a boolean that selects +2 or +4.
        for boolean in [false, true] {
            let mut scene = Scene::default();
            scene.draw.booleans[1] = u32::from(boolean) << 5;
            let program = counters(Assembler::default())
                .alu(PUSH_BEFORE, &more(0, 40.0))
                .control(JUMP, 4, 1)
                .alu(POP_AFTER, &add(0, 1.0))
                .boolean(JUMP, 6, 2, 5)
                .alu(PLAIN, &add(1, 2.0))
                .boolean(JUMP, 8, 3, 5)
                .alu(PLAIN, &add(1, 4.0))
                .alu(PLAIN, &add(2, 1.0));
            check(program, &scene, |x, _| {
                let first = if x > 40 { 1.0 } else { 0.0 };
                [first, if boolean { 2.0 } else { 4.0 }, 1.0, 0.0]
            });
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn follows_loops() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        let add = |component, value| {
            [
                one(ADD, (2, component), r(2, component), L0),
                literal(value, 0.0),
            ]
        };
        // loop { if r2.x == x { break } r2.x += 1; if r2.x <= 9 { continue } r2.y += 1 }
        // The break is inside of a branch, whose end must not revive the pixel.
        let program = counters(Assembler::default())
            .control(6, 10, 0)
            .alu(PUSH_BEFORE, &[test(PRED_NE, 249, 248)])
            .control(JUMP, 6, 1)
            .alu(BREAK, &[test(PRED_NE, r(2, 0), r(1, 0))])
            .control(POP, 0, 1)
            .alu(PLAIN, &add(0, 1.0))
            .alu(13, &[test(PRED_GT, r(2, 0), L0), literal(9.0, 0.0)])
            .alu(PLAIN, &add(1, 1.0))
            .control(5, 2, 0)
            .alu(PLAIN, &add(2, 3.0));
        check(program, &Scene::default(), |x, _| {
            let x = x as f32;
            [x, (x - 9.0).max(0.0), 3.0, 0.0]
        });

        // Three rounds from index 2 in steps of 2 and inside of each two without an
        // index: the sum of the uniform registers 2, 4 and 6, twice.
        let mut scene = Scene::default();
        scene.constants = (0..8)
            .map(|i| [(1 << i) as f32; 4].map(f32::to_bits))
            .collect();
        scene.draw.ranges[1][16] = [0, 6];
        scene.draw.loops[1][9] = 3 | 2 << 12 | 2 << 24;
        scene.draw.loops[1][10] = 2;
        let sum = one(ADD, (2, 0), r(2, 0), 256 | 1 << 9);
        let program = Assembler::default()
            .boolean(4, 6, 0, 9)
            .boolean(7, 4, 0, 10)
            .alu(PLAIN, &[[sum[0] | 4 << 26, sum[1]]])
            .control(5, 2, 0)
            .alu(PLAIN, &add(1, 1.0))
            .control(5, 1, 0);
        // Register 6 is behind the end.
        check(program, &scene, |_, _| [40.0, 3.0, 0.0, 0.0]);
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn kills_and_tests_alpha() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        let program = |scene: &mut Scene| {
            scene.setup.colors[0] = Number::Uint;
            counters(Assembler::default()).alu(
                PLAIN,
                &[
                    one(MOV, (2, 0), 249, 0),
                    one(45, (3, 0), r(1, 0), L0),
                    literal(10.0, 0.0),
                ],
            )
        };
        let mut scene = Scene::default();
        let shader = program(&mut scene);
        check(shader, &scene, |x, _| {
            [if x > 10 { 0.0 } else { 1.0 }, 0.0, 0.0, 0.0]
        });
        scene.setup.alpha_test = Some(Compare::GreaterEqual);
        scene.setup.colors[0] = Number::Float;
        scene.setup.front_face = Some(FrontFace {
            gpr: 0,
            component: 2,
            integer: false,
        });
        scene.setup.position = Some(5);
        let fragment = Assembler::default()
            .alu(PLAIN, &[one(MOV, (2, 3), r(5, 0), 0)])
            .export(0, 0, 2)
            .shader();
        let program = translate(&vertex(), &fragment, &scene.setup).unwrap();
        for host in Host::all() {
            let _module = host.device.create_shader_module(ShaderModuleDescriptor {
                label: None,
                source: ShaderSource::Wgsl(program.wgsl.as_str().into()),
            });
        }
        assert!(program.wgsl.contains(">= draw.alpha_reference"));
    }

    /// Words of a fetch from r1 to r2 with sampler 0.
    fn fetch(code: u32, unit: u32) -> [u32; 3] {
        [
            code | unit << 8 | 1 << 16,
            2 | XYZW << 9 | 0xf << 28,
            XYZW << 20,
        ]
    }

    /// Directions of s, t and the center for the sides of a cube.
    const SIDES: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]),
        ([0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]),
        ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]),
        ([1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]),
    ];

    #[test]
    #[ignore = "requires a GPU"]
    fn samples_textures() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        let color = |x: u32, y: u32, z: u32, level: u32| {
            [x, y, z * 16, level * 32].map(|v| v as f32 / 255.0)
        };
        // r1 = (x, y, x / 4, 1) in texels, and scaled to the size of 64.
        let place = |scale: f32| {
            counters(Assembler::default()).alu(
                PLAIN,
                &[
                    one(MUL, (1, 2), r(1, 0), L0),
                    literal(0.25, 0.0),
                    one(20, (1, 2), r(1, 2), 0),
                    op(ADD, (1, 0), r(1, 0), L0, 0),
                    last(op(ADD, (1, 1), r(1, 1), L0, 0)),
                    literal(0.5, 0.0),
                    op(MUL, (1, 0), r(1, 0), L0, 0),
                    op(MUL, (1, 1), r(1, 1), L0, 0),
                    one(MOV, (1, 3), 249, 0),
                    literal(scale, 0.0),
                ],
            )
        };
        let scaled = 1.0 / SIZE as f32;
        for host in Host::all() {
            let flat = wgpu::TextureDimension::D2;
            let size = (SIZE, SIZE, 1);
            let plain = host.texture(size, flat, 2, color);
            let array = host.texture((SIZE, SIZE, 16), flat, 1, color);
            let volume = host.texture((SIZE, SIZE, 16), wgpu::TextureDimension::D3, 1, color);
            let sides = host.texture((SIZE, SIZE, 6), flat, 1, color);
            let mut scene = Scene::default();
            scene.views = vec![
                plain.create_view(&Default::default()),
                array.create_view(&Default::default()),
                volume.create_view(&Default::default()),
                sides.create_view(&TextureViewDescriptor {
                    dimension: Some(TextureViewDimension::Cube),
                    ..Default::default()
                }),
            ];
            for (unit, dimension) in [
                Dimension::D2,
                Dimension::D2Array,
                Dimension::D3,
                Dimension::Cube,
            ]
            .into_iter()
            .enumerate()
            {
                scene.setup.textures[1].push(Texture {
                    dimension,
                    ..texture_2d(unit as u32)
                });
            }
            let near =
                |program: Assembler, scene: &Scene, expected: &dyn Fn(u32, u32) -> [f32; 4]| {
                    let shader = program.export(0, 0, 2).shader();
                    let pixels = host.run(&vertex(), &shader, scene);
                    for (i, pixel) in pixels.into_iter().enumerate() {
                        let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
                        let (pixel, expected) = (floats(pixel), expected(x, y));
                        let mut pairs = pixel.iter().zip(expected);
                        let close = pairs.all(|(a, b)| b.is_nan() || (a - b).abs() < 1e-3);
                        assert!(close, "pixel {x} {y}: {pixel:?} for {expected:?}");
                    }
                };
            // The first level by gradients, the second one by number, with bias 16/16
            // and in texels.
            near(place(scaled).texture(fetch(16, 0)), &scene, &|x, y| {
                color(x, y, 0, 0)
            });
            near(place(scaled).texture(fetch(19, 0)), &scene, &|x, y| {
                color(x, y, 0, 0)
            });
            near(place(scaled).texture(fetch(17, 0)), &scene, &|x, y| {
                color(x / 2, y / 2, 0, 1)
            });
            let mut words = fetch(18, 0);
            words[1] |= 16 << 21;
            near(place(scaled).texture(words), &scene, &|x, y| {
                color(x / 2, y / 2, 0, 1)
            });
            let mut words = fetch(19, 0);
            words[1] &= !(3 << 28);
            near(place(1.0).texture(words), &scene, &|x, y| color(x, y, 0, 0));
            // The layer of an array.
            near(place(scaled).texture(fetch(16, 1)), &scene, &|x, y| {
                color(x, y, x / 4, 0)
            });
            // Integers from r1, one texel to the right with zero for w.
            let integers = |last_component: u32| {
                let to_int = |i| one(107, (1, i), r(1, i), 0);
                let [low, high, coordinates] = fetch(3, last_component);
                place(1.0)
                    .alu(PLAIN, &[to_int(0), to_int(1), to_int(2)])
                    .texture([low, high, coordinates & !(7 << 29) | 4 << 29 | 2])
            };
            for unit in [1, 2] {
                near(integers(unit), &scene, &|x, y| {
                    if x + 1 < SIZE {
                        color(x + 1, y, x / 4, 0)
                    } else {
                        // Outside of the texture the host decides.
                        [f32::NAN; 4]
                    }
                });
            }
            // Size and levels as integers.
            let to_float = |i| one(109, (2, i), r(2, i), 0);
            let info = place(0.0)
                .texture(fetch(4, 0))
                .alu(PLAIN, &[to_float(0), to_float(1), to_float(2), to_float(3)]);
            near(info, &scene, &|_, _| [64.0, 64.0, 1.0, 2.0]);

            // Cube: directions through the texels of each side, by the conversion that
            // programs use.
            for side in 0..6 {
                let (s, t, axis) = SIDES[side];
                let step = 2.0 / SIZE as f32;
                // Sizes other than 1 test the division.
                let base =
                    std::array::from_fn(|i| 3.0 * (axis[i] - (s[i] + t[i]) * (1.0 - step / 2.0)));
                let words = |v: [f32; 3], w| [v[0], v[1], v[2], w].map(f32::to_bits);
                scene.constants = vec![
                    words(base, 1.5),
                    words(s.map(|v| v * step * 3.0), 0.0),
                    words(t.map(|v| v * step * 3.0), 0.0),
                ];
                scene.draw.ranges[1][16] = [0, 3];
                let mut slots = vec![];
                for i in 0..3 {
                    slots.push(last(op(272, (3, i), r(1, 0), c(1, i), c(0, i))));
                    slots.push(last(op(272, (3, i), r(1, 1), c(2, i), PV | i << 10)));
                }
                for (i, (a, b)) in [(2, 1), (2, 0), (0, 2), (1, 2)].into_iter().enumerate() {
                    slots.push(op(82, (4, i as u32), r(3, a), r(3, b), 0));
                }
                slots.last_mut().unwrap()[0] |= LAST;
                // The reciprocal of the absolute size.
                let [low, high] = one(102, (4, 2), r(4, 2), 0);
                slots.push([low, high | 1]);
                slots.push(op(272, (1, 0), r(4, 1), 255, c(0, 3)));
                slots.push(op(272, (1, 1), r(4, 0), 255, c(0, 3)));
                slots.push(one(MOV, (1, 2), r(4, 3), 0));
                let program = counters(Assembler::default())
                    .alu(PLAIN, &slots)
                    .texture(fetch(19, 3));
                near(program, &scene, &|x, y| color(x, y, side as u32, 0));
            }

            // Depth: comparison of the reference in w, which is 1, with the texture.
            let depth = host.device.create_texture(&TextureDescriptor {
                label: None,
                size: extent(4, 4, 1),
                mip_level_count: 1,
                sample_count: 1,
                dimension: flat,
                format: TextureFormat::Depth32Float,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            scene.views[0] = depth.create_view(&Default::default());
            scene.setup.textures[1][0].kind = TextureKind::Depth;
            for (value, expected) in [(1.0, 1.0), (0.25, 0.0)] {
                let mut encoder = host.device.create_command_encoder(&Default::default());
                encoder.begin_render_pass(&RenderPassDescriptor {
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &scene.views[0],
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(value),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                host.queue.submit([encoder.finish()]);
                for code in [24, 27] {
                    near(place(scaled).texture(fetch(code, 0)), &scene, &|_, _| {
                        [expected, 0.0, 0.0, 1.0]
                    });
                }
                near(place(scaled).texture(fetch(16, 0)), &scene, &|_, _| {
                    [value, 0.0, 0.0, 1.0]
                });
            }
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn follows_subroutines() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        let add = |component, value| {
            [
                one(ADD, (2, component), r(2, component), L0),
                literal(value, 0.0),
            ]
        };
        let mut scene = Scene::default();
        scene.draw.loops[1][0] = 3;
        // Three rounds that call: if x > 20 { return } r2.x += 1. The subroutine is behind
        // a jump that all pixels take.
        let program = counters(Assembler::default())
            .control(4, 4, 0)
            .control(18, 5, 0)
            .control(5, 2, 0)
            .boolean(JUMP, 10, 1, 0)
            .alu(
                PUSH_BEFORE,
                &[test(PRED_GT, r(1, 0), L0), literal(20.0, 0.0)],
            )
            .control(JUMP, 8, 1)
            .control(20, 0, 0)
            .alu(PLAIN, &add(0, 1.0))
            .control(20, 0, 0)
            .alu(PLAIN, &add(1, 1.0));
        check(program, &scene, |x, _| {
            [if x > 20 { 0.0 } else { 3.0 }, 1.0, 0.0, 0.0]
        });

        // A return inside of a loop: loop { r2.x += 1; if r2.x >= x { return } }. This does
        // not nest.
        let program = || {
            counters(Assembler::default())
                .control(18, 4, 0)
                .control(18, 4, 0)
                .boolean(JUMP, 11, 1, 0)
                .control(6, 10, 0)
                .alu(PLAIN, &add(0, 1.0))
                .alu(PUSH_BEFORE, &[test(34, r(2, 0), r(1, 0))])
                .control(JUMP, 9, 1)
                .control(20, 0, 0)
                .control(5, 5, 0)
                .control(20, 0, 0)
                .alu(PLAIN, &add(1, 1.0))
        };
        let shader = program().export(0, 0, 2).shader();
        let text = translate(&vertex(), &shader, &scene.setup).unwrap().wgsl;
        assert!(text.contains("node = "), "{text}");
        check(program(), &scene, |x, _| {
            // The second call adds one more.
            [(x as f32).max(1.0) + 1.0, 1.0, 0.0, 0.0]
        });
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn follows_the_other_branch_first() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        let add = |component, value| {
            [
                one(ADD, (2, component), r(2, component), L0),
                literal(value, 0.0),
            ]
        };
        for boolean in [false, true] {
            let mut scene = Scene::default();
            scene.draw.booleans[1] = u32::from(boolean) << 7;
            // The clause leaves the pixels that fail the test: x <= 20 { +1 }. Then two
            // pushes with a boolean, the second for the opposite.
            let program = counters(Assembler::default())
                .alu(15, &[test(PRED_GT, r(1, 0), L0), literal(20.0, 0.0)])
                .alu(POP_AFTER, &add(0, 1.0))
                .boolean(11, 5, 2, 7)
                .alu(POP_AFTER, &add(1, 2.0))
                .boolean(12, 7, 2, 7)
                .alu(PLAIN, &add(2, 4.0))
                .control(POP, 0, 1)
                .alu(PLAIN, &add(3, 1.0));
            check(program, &scene, |x, _| {
                let first = if x > 20 { 0.0 } else { 1.0 };
                let (second, third) = if boolean { (2.0, 0.0) } else { (0.0, 4.0) };
                [first, second, third, 1.0]
            });
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn selects_registers_and_constants() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        let relative = 1 << 9;
        let by = |[low, high]: [u32; 2], index: u32| [low | index << 26, high];
        // Registers 8 to 11 get 10 to 13. The address is x / 8 - 1 and y / 8, so that the
        // first and the last ones are outside.
        let mut slots = vec![];
        for i in 0..4 {
            slots.push(one(MOV, (8 + i, 0), L0, 0));
            slots.push(literal(10.0 + i as f32, 0.0));
        }
        slots.extend([
            op(MUL, (3, 0), r(1, 0), L0, 0),
            last(op(MUL, (3, 1), r(1, 1), L0, 0)),
            literal(0.125, 0.0),
            op(22, (3, 2), r(3, 0), 0, 0),
            last(op(22, (3, 1), r(3, 1), 0, 0)),
            by(one(MOV, (2, 0), r(8, 0) | relative, 0), 0),
            by(one(MOV, (2, 1), c(1, 1) | relative, 0), 1),
        ]);
        // The address of the registers is in X.
        let at = slots.len() - 4;
        slots[at][1] = slots[at][1] & !(3 << 29);
        let mut scene = Scene::default();
        scene.constants = (0..16)
            .map(|i| [0.0, i as f32, 0.0, 0.0].map(f32::to_bits))
            .collect();
        scene.draw.ranges[1][16] = [0, 7];
        scene.draw.ranges[1][3] = [0, 16];
        for registers in [0, 12] {
            scene.setup.registers[1] = registers;
            let program = counters(Assembler::default()).alu(PLAIN, &slots);
            check(program, &scene, |x, y| {
                let register = match x / 8 {
                    i @ 0..4 => 10.0 + i as f32,
                    _ => f32::NAN,
                };
                let constant = if y / 8 < 6 { (y / 8 + 1) as f32 } else { 0.0 };
                // Other registers are empty, or read register 0 if they do not exist.
                let register = if register.is_nan() {
                    if registers == 0 { 0.0 } else { x as f32 }
                } else {
                    register
                };
                [register, constant, 0.0, 0.0]
            });
        }
        // Cache lines behind the loop index, which is 5 and then 21 here.
        let [low, high] = one(ADD, (2, 0), r(2, 0), (128 + 2) | 1 << 10);
        let mut program = Assembler::default()
            .control(4, 3, 0)
            .alu(PLAIN, &[[low, high]])
            .control(5, 1, 0);
        program.flow[1][0] |= 3 << 22 | 3 << 30;
        scene.constants = (0..64)
            .map(|i| [0.0, i as f32, 0.0, 0.0].map(f32::to_bits))
            .collect();
        scene.draw.ranges[1][3] = [0, 64];
        scene.draw.loops[1][0] = 2 | 5 << 12 | 16 << 24;
        check(program, &scene, |_, _| [2.0 + 18.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn fetches_from_blocks_and_scratch() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        let to_int = one(107, (1, 0), r(1, 0), 0);
        let mut scene = Scene::default();
        scene.constants = (0..80u32)
            .map(|i| [(i as f32).to_bits(), i | 0x8000 | 255 << 16, 0x4000_3c00, i])
            .collect();
        scene.draw.ranges[1][3] = [10, 70];
        // Vector x + 1 of block 3 in the format of the block.
        let plain = [2 << 5 | 131 << 8 | 1 << 16, 2 | 0o4740 << 9 | 1 << 21, 16];
        // Bytes of the second word as fractions, halves of the third one as floats.
        let bytes = [2 << 5 | 131 << 8 | 1 << 16, 2 | 0o2777 << 9 | 26 << 22, 4];
        let halves = [2 << 5 | 131 << 8 | 1 << 16, 2 | 0o7717 << 9 | 16 << 22, 8];
        let program = counters(Assembler::default())
            .alu(PLAIN, &[to_int])
            .vertex_fetch(plain)
            .vertex_fetch(bytes)
            .vertex_fetch(halves);
        check(program, &scene, |x, _| [x as f32 + 11.0, 2.0, 0.0, 1.0]);

        // Scratch vector x & 3 gets (x, y), then vectors x & 3 and 7 - x & 3 are read.
        let and = |to, a: u32, b: u32| one(48, to, a, b);
        let read = |index: u32, to: u32, select: u32| {
            [
                2 | 3 << 5 | 1 << 12 | index << 16,
                to | select << 9,
                4 | 3 << 20,
            ]
        };
        let program = counters(Assembler::default())
            .alu(
                PLAIN,
                &[
                    one(107, (3, 0), r(1, 0), 0),
                    and((3, 0), r(3, 0), L0),
                    [3, 0],
                    one(53, (4, 0), L0, r(3, 0)),
                    [7, 0],
                ],
            )
            .memory(36, 4, 1, 0b11, Some(3))
            .texture(read(3, 2, 0o7710))
            .texture(read(4, 2, 0o1077));
        check(program, &scene, |x, y| [x as f32, y as f32, 0.0, 0.0]);
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn samples_like_the_hardware() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        let color = |x: u32, y: u32, z: u32, level: u32| {
            [x, y, z * 16, level * 32].map(|v| v as f32 / 255.0)
        };
        // r1 = (x + move, y + move) * scale / 64.
        let place = |by: f32, scale: f32| {
            counters(Assembler::default()).alu(
                PLAIN,
                &[
                    op(ADD, (1, 0), r(1, 0), L0, 0),
                    last(op(ADD, (1, 1), r(1, 1), L0, 0)),
                    literal(by, 0.0),
                    op(MUL, (1, 0), r(1, 0), L0, 0),
                    last(op(MUL, (1, 1), r(1, 1), L0, 0)),
                    literal(scale / SIZE as f32, 0.0),
                ],
            )
        };
        let gradients = |x: f32| {
            let set = |code: u32| [code | 3 << 16, 0o7777 << 9 | 0xf << 28, XYZW << 20];
            place(0.5, 1.0)
                .alu(
                    PLAIN,
                    &[
                        op(MOV, (3, 0), L0, 0, 0),
                        last(op(MOV, (3, 1), L1, 0, 0)),
                        literal(x / SIZE as f32, 0.0),
                    ],
                )
                .texture(set(11))
                .texture(set(12))
        };
        let flat = wgpu::TextureDimension::D2;
        for host in Host::all() {
            let plain = host.texture((SIZE, SIZE, 1), flat, 2, color);
            let cubes = host.texture((SIZE, SIZE, 12), flat, 1, color);
            let mut scene = Scene::default();
            scene.views = vec![
                plain.create_view(&Default::default()),
                plain.create_view(&TextureViewDescriptor {
                    dimension: Some(TextureViewDimension::D2Array),
                    ..Default::default()
                }),
                cubes.create_view(&TextureViewDescriptor {
                    dimension: Some(TextureViewDimension::CubeArray),
                    ..Default::default()
                }),
            ];
            for (unit, dimension) in [Dimension::D2, Dimension::D2Array, Dimension::CubeArray]
                .into_iter()
                .enumerate()
            {
                scene.setup.textures[1].push(Texture {
                    dimension,
                    ..texture_2d(unit as u32)
                });
            }
            let near =
                |program: Assembler, scene: &Scene, expected: &dyn Fn(u32, u32) -> [f32; 4]| {
                    let shader = program.export(0, 0, 2).shader();
                    let pixels = host.run(&vertex(), &shader, scene);
                    for (i, pixel) in pixels.into_iter().enumerate() {
                        let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
                        if x + 2 > SIZE || y + 2 > SIZE {
                            continue;
                        }
                        let (pixel, expected) = (floats(pixel), expected(x, y));
                        let close = pixel
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| (a - b).abs() < 1e-2);
                        assert!(close, "pixel {x} {y}: {pixel:?} for {expected:?}");
                    }
                };

            // Four texels around a corner, of the first and of the second component.
            near(place(1.0, 1.0).texture(fetch(15, 0)), &scene, &|x, y| {
                [
                    color(x + 1, y, 0, 0)[0],
                    color(x, y + 1, 0, 0)[0],
                    color(x + 1, y + 1, 0, 0)[0],
                    color(x, y, 0, 0)[0],
                ]
            });
            scene.setup.textures[1][1].swizzle = [1, 1, 1, 1];
            near(place(1.0, 1.0).texture(fetch(15, 1)), &scene, &|x, y| {
                [
                    color(x + 1, y, 0, 0)[1],
                    color(x, y + 1, 0, 0)[1],
                    color(x + 1, y + 1, 0, 0)[1],
                    color(x, y, 0, 0)[1],
                ]
            });

            // Offsets of 3 and 2 halves, a quarter of a texel left of the center.
            let mut words = fetch(19, 0);
            words[2] |= 3 | 2 << 5;
            near(place(0.25, 1.0).texture(words), &scene, &|x, y| {
                color(x + 1, y + 1, 0, 0)
            });

            // Slopes of one and two texels.
            near(gradients(1.0).texture(fetch(20, 0)), &scene, &|x, y| {
                color(x, y, 0, 0)
            });
            near(gradients(2.0).texture(fetch(20, 0)), &scene, &|x, y| {
                color(x / 2, y / 2, 0, 1)
            });
            // Slopes of the coordinates, in both directions.
            for (code, expected) in [(7, [1.0, 0.0]), (8, [0.0, 1.0])] {
                let slopes = place(0.5, 1.0).texture(fetch(code, 0)).alu(
                    PLAIN,
                    &[
                        op(MUL, (2, 0), r(2, 0), L0, 0),
                        last(op(MUL, (2, 1), r(2, 1), L0, 0)),
                        literal(SIZE as f32, 0.0),
                    ],
                );
                near(slopes, &scene, &|_, _| [expected[0], expected[1], 0.0, 0.0]);
            }
            // The level for eight texels per pixel, clamped to the last one and not.
            near(place(0.5, 8.0).texture(fetch(6, 0)), &scene, &|_, _| {
                [1.0, 3.0, 0.0, 0.0]
            });

            // A fetch in a branch. The neighbors that do not take it have coordinates in
            // their registers that give the first level.
            let branch = place(0.5, 1.0)
                .alu(
                    PUSH_BEFORE,
                    &[
                        one(MUL, (3, 0), r(0, 0), L0),
                        literal(0.5, 0.0),
                        one(16, (3, 0), r(3, 0), 0),
                        test(PRED_GT, r(3, 0), L0),
                        literal(0.4, 0.0),
                    ],
                )
                .control(JUMP, 6, 1)
                .texture(fetch(16, 0))
                .alu(POP_AFTER, &[one(ADD, (2, 1), r(2, 1), 249)]);
            near(branch, &scene, &|x, y| {
                if x % 2 == 0 {
                    return [0.0; 4];
                }
                let [a, b, c, d] = color(x, y, 0, 0);
                [a, b + 1.0, c, d]
            });

            // Side 4 of the second cube. The coordinates have 1.5 added to them, where 1
            // is the width of a side.
            let cube = place(0.5, 1.0)
                .alu(
                    PLAIN,
                    &[
                        op(ADD, (1, 0), r(1, 0), 249, 0),
                        op(ADD, (1, 1), r(1, 1), 249, 0),
                        op(MOV, (1, 2), L0, 0, 0),
                        last(op(MOV, (3, 3), 249, 0, 0)),
                        literal(4.0, 0.0),
                    ],
                )
                .texture([14 | 3 << 16, 0o7777 << 9, 0o3333 << 20])
                .texture(fetch(19, 2));
            near(cube, &scene, &|x, y| color(x, y, 10, 0));

            // Comparison of a value that is not bound as depth: 0 < x and x < 0.
            for (compare, expected) in [(Compare::Less, 1.0), (Compare::Greater, 0.0)] {
                scene.setup.comparisons[1] = vec![(0, compare)];
                let mut words = fetch(27, 0);
                words[2] = words[2] & !(7 << 29) | 4 << 29;
                near(place(0.5, 1.0).texture(words), &scene, &|x, _| {
                    [if x == 0 { 0.0 } else { expected }, 0.0, 0.0, 1.0]
                });
            }
        }
    }

    /// Input primitives of a geometry program or of the stream output: a vertex number, an
    /// instance number and two attributes for each vertex.
    fn pulled(vertices: &[[[f32; 4]; 2]]) -> Vec<[u32; 4]> {
        let mut all = vec![];
        for (i, vertex) in vertices.iter().enumerate() {
            all.push([i as u32, 7, 0, 0]);
            all.extend(vertex.map(|v| v.map(f32::to_bits)));
        }
        all
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn runs_a_geometry_program() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        // The vertex program writes both attributes to the ring.
        let export = Assembler::default()
            .control(19, 0, 0)
            .memory(38, 0, 1, 0xf, None)
            .memory(38, 4, 2, 0xf, None)
            .shader();
        // For each line: a strip of four corners between its ends, whose color is that of
        // the first vertex plus the primitive number, and then a triangle that is cut.
        let ring = |to: u32, component: u32, offset: u32| {
            [
                2 << 5 | 5 << 8 | component << 24,
                to | XYZW << 9 | 1 << 21,
                offset,
            ]
        };
        let mut geometry = Assembler::default()
            .vertex_fetch(ring(3, 0, 0))
            .vertex_fetch(ring(4, 1, 0))
            .vertex_fetch(ring(5, 0, 16))
            .alu(
                PLAIN,
                &[
                    one(109, (6, 0), r(0, 2), 0),
                    one(ADD, (5, 1), r(5, 1), r(6, 0)),
                    op(MOV, (6, 2), 248, 0, 0),
                    last(op(MOV, (6, 3), 249, 0, 0)),
                ],
            );
        for corner in 0..4 {
            let (x, y) = (3 + corner % 2, 3 + corner / 2);
            geometry = geometry
                .alu(
                    PLAIN,
                    &[
                        op(MOV, (6, 0), r(x, 0), 0, 0),
                        last(op(MOV, (6, 1), r(y, 1), 0, 0)),
                    ],
                )
                .memory(38, 8 * corner, 6, 0xf, None)
                .memory(38, 8 * corner + 4, 5, 0xf, None)
                .control(21, 0, 0);
        }
        let geometry = geometry
            .control(23, 0, 0)
            .memory(38, 32, 3, 0xf, None)
            .control(22, 0, 0)
            .shader();
        let copy = Assembler::default()
            .vertex_fetch(ring(1, 0, 0))
            .vertex_fetch(ring(2, 0, 16))
            .export(1, 60, 1)
            .export(2, 0, 2)
            .shader();
        let fragment = Assembler::default().export(0, 0, 0).shader();
        let sizes = Geometry {
            input_vertices: 2,
            input_words: 8,
            output_words: 8,
            max_vertices: 6,
            output: OutputPrimitive::TriangleStrip,
        };
        let mut scene = Scene::default();
        // Two squares with half the width of the picture, upper left and lower right.
        let corner = |x, y, color| [[x, y, 0.0, 1.0], [color, 0.5, 0.0, 1.0]];
        scene.primitive = 2;
        scene.inputs = pulled(&[
            corner(-1.0, 1.0, 3.0),
            corner(0.0, 0.0, 9.0),
            corner(0.0, 0.0, 5.0),
            corner(1.0, -1.0, 9.0),
        ]);
        let program =
            translate_geometry(&export, &geometry, &copy, &fragment, &sizes, &scene.setup).unwrap();
        assert_eq!((program.inputs, program.geometry_vertices), (3, 12));
        validate(&program.wgsl).unwrap();
        for host in Host::all() {
            let pixels = host.draw(&program, &scene);
            for (i, pixel) in pixels.into_iter().enumerate() {
                let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
                let expected = match (x < 32, y < 32) {
                    (true, true) => [3.0, 0.5, 0.0, 1.0],
                    (false, false) => [5.0, 1.5, 0.0, 1.0],
                    _ => [0.0; 4],
                };
                assert_eq!(floats(pixel), expected, "{x} {y}");
            }
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn draws_points_as_squares() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        // The size is in the first component of the second attribute.
        let vertex = Assembler::default()
            .control(19, 0, 0)
            .export(1, 60, 1)
            .export(1, 61, 2)
            .export(2, 0, 2)
            .shader();
        let fragment = Assembler::default().export(0, 0, 0).shader();
        let mut scene = Scene::default();
        scene.setup.points = true;
        scene.setup.inputs[0].sprite = true;
        scene.draw.point = [2.0 / SIZE as f32, 2.0 / SIZE as f32, 32.0, 100.0];
        for host in Host::all() {
            // The corners of `draw` are the points here. The first is the upper left one,
            // whose own size is negative and not used without the control bit.
            for control in [0, 1 << 16] {
                scene.setup.output_control = control;
                let pixels = host.run(&vertex, &fragment, &scene);
                for (i, pixel) in pixels.into_iter().enumerate() {
                    let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
                    let pixel = floats(pixel);
                    if control != 0 || x >= 16 || y >= 16 {
                        assert_eq!(pixel, [0.0; 4], "{x} {y}");
                        continue;
                    }
                    // The place in the point.
                    let place = [x, y].map(|v| (v as f32 + 16.5) / 32.0);
                    assert!((pixel[0] - place[0]).abs() < 1e-3, "{x} {y} {pixel:?}");
                    assert!((pixel[1] - place[1]).abs() < 1e-3, "{x} {y} {pixel:?}");
                    assert_eq!(pixel[3], 1.0);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn writes_streams() {
        let _guard = crate::gpu::ADAPTER_TEST.lock().unwrap();
        // Buffer 0 gets two words of the first attribute behind one word that stays, buffer
        // 2 the vertex number and the second attribute.
        let vertex = Assembler::default()
            .control(19, 0, 0)
            .memory(32, 1, 1, 0b0011, None)
            .memory(34, 0, 0, 0b0001, None)
            .memory(34, 1, 2, 0b1111, None)
            .export(1, 60, 1)
            .shader();
        let program = translate_stream(&vertex, &setup()).unwrap();
        assert_eq!((program.buffers, program.inputs), (0b101, 3));
        validate(&program.wgsl).unwrap();
        let vertices: Vec<_> = (0..70)
            .map(|i| [[i as f32, 0.5, 0.0, 1.0], [2.0, i as f32, 3.0, 4.0]])
            .collect();
        let inputs: Vec<u8> = pulled(&vertices)
            .iter()
            .flatten()
            .flat_map(|w| w.to_ne_bytes())
            .collect();
        let stream = Stream {
            offsets: [3, 0, 0, 0],
            strides: [4, 0, 5, 0],
            // The last vertex does not fit in the first buffer.
            ends: [3 + 69 * 4 + 3, 0, 350, 0],
            vertices: 70,
        };
        for host in Host::all() {
            let device = &host.device;
            let module = device.create_shader_module(ShaderModuleDescriptor {
                label: None,
                source: ShaderSource::Wgsl(program.wgsl.as_str().into()),
            });
            let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("stream"),
                compilation_options: Default::default(),
                cache: None,
            });
            let buffer = |contents: &[u8], usage| {
                device.create_buffer_init(&util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage,
                })
            };
            let inputs = buffer(&inputs, BufferUsages::STORAGE);
            let uniform = buffer(&stream.bytes(), BufferUsages::UNIFORM);
            let storage = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
            let outputs = [0, 1].map(|_| buffer(&[0xff; 1400], storage));
            fn entry(binding: u32, of: &wgpu::Buffer) -> BindGroupEntry<'_> {
                BindGroupEntry {
                    binding,
                    resource: of.as_entire_binding(),
                }
            }
            let group = device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    entry(2, &inputs),
                    entry(3, &uniform),
                    entry(4, &outputs[0]),
                    entry(6, &outputs[1]),
                ],
            });
            let results = device.create_buffer(&BufferDescriptor {
                label: None,
                size: 2800,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(stream.groups(), 1, 1);
            }
            encoder.copy_buffer_to_buffer(&outputs[0], 0, &results, 0, 1400);
            encoder.copy_buffer_to_buffer(&outputs[1], 0, &results, 1400, 1400);
            let id = host.queue.submit([encoder.finish()]);
            results.slice(..).map_async(MapMode::Read, |r| r.unwrap());
            device
                .poll(PollType::Wait {
                    submission_index: Some(id),
                    timeout: None,
                })
                .unwrap();
            let bytes = results.slice(..).get_mapped_range().unwrap();
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|w| u32::from_ne_bytes(w.try_into().unwrap()))
                .collect();
            let (first, third) = words.split_at(350);
            for i in 0..70 {
                let value = (i as f32).to_bits();
                let expected = if i < 69 {
                    [value, 0.5f32.to_bits()]
                } else {
                    [u32::MAX; 2]
                };
                assert_eq!(first[3 + 4 * i + 1..][..2], expected, "vertex {i}");
                assert_eq!(first[3 + 4 * i], u32::MAX);
                let expected = [2f32.to_bits(), value, 3f32.to_bits(), 4f32.to_bits()];
                assert_eq!(third[5 * i], i as u32);
                assert_eq!(third[5 * i + 1..][..4], expected);
            }
        }
    }
}
