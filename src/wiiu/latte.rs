//! Decoder for shader programs of the Wii U graphics processor.
//!
//! References:
//! - Word formats and opcodes: chapter 5, "R7xx Shader Instructions", of the AMD Radeon
//!   R6xx/R7xx 3D Register Reference Guide, 2009,
//!   https://www.x.org/docs/AMD/old/R6xx_3D_Registers.pdf
//! - Clauses, instruction groups, literals and units: AMD R700-Family Instruction Set
//!   Architecture, 2009,
//!   https://www.x.org/docs/AMD/old/R700-Family_Instruction_Set_Architecture.pdf
//! - The processor belongs to the R7xx family: https://wiiubrew.org/wiki/Hardware/Latte
//!
//! The control flow opcodes in the R600 manual of 2007 differ and are not used.
//!
//! Assumptions: programs are stored as little-endian words, the layout in the manual.
//! Operands an instruction does not use are ignored, also when counting literals.
//! In a clause whose constant cache lines are selected by the loop index, a relative
//! operand counts from the locked line, any other from the line of the loop index.
//! Four texels of a gather come in the order that makes the two destination orders seen in
//! programs meaningful, see the translator.
//! Not supported and reported as errors: 64-bit operations, data share access in fetch
//! clauses, scatter writes.

// The renderer does not use all of the decoded fields.
#![allow(dead_code)]

/// Defines an enumeration with the numbers of the hardware.
macro_rules! codes {
    ($(#[$meta:meta])* $name:ident { $($variant:ident = $code:literal,)* }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(super) enum $name { $($variant = $code,)* }

        impl $name {
            pub(super) fn from_code(code: u32) -> Result<Self, String> {
                match code {
                    $($code => Ok(Self::$variant),)*
                    _ => Err(format!("unsupported {} {code}", stringify!($name))),
                }
            }
        }
    };
}

/// Instructions by address. An address is the number of a 64-bit word.
#[derive(Debug, PartialEq)]
pub(super) struct Shader {
    pub(super) flow: Vec<Flow>,
}

#[derive(Debug, PartialEq)]
pub(super) struct Flow {
    pub(super) op: FlowOp,
    pub(super) end_of_program: bool,
    pub(super) valid_pixels: bool,
    pub(super) whole_quad: bool,
    pub(super) barrier: bool,
}

#[derive(Debug, PartialEq)]
pub(super) enum FlowOp {
    Alu {
        mode: AluMode,
        /// Constants come from the shader stage before this one.
        alternate: bool,
        groups: Vec<Vec<Alu>>,
    },
    Fetch(Vec<Fetch>),
    Control(Control),
    Export(Export),
    Memory(Memory),
}

codes! {
    /// What happens before and after a clause, and what predicates do in it.
    AluMode {
        Plain = 8,
        PushBefore = 9,
        PopAfter = 10,
        Pop2After = 11,
        Continue = 13,
        Break = 14,
        ElseAfter = 15,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Control {
    pub(super) op: ControlOp,
    /// Address in `Shader::flow`. Only some of the operations use it.
    pub(super) target: u32,
    pub(super) pop: u32,
    pub(super) condition: Condition,
    /// Number of the boolean for conditions, of the integer vector for loops.
    pub(super) constant: u32,
    pub(super) call_count: u32,
}

codes! {
    ControlOp {
        Nop = 0,
        LoopStart = 4,
        LoopEnd = 5,
        LoopStartDx10 = 6,
        LoopStartNoIndex = 7,
        LoopContinue = 8,
        LoopBreak = 9,
        Jump = 10,
        Push = 11,
        PushElse = 12,
        Else = 13,
        Pop = 14,
        PopJump = 15,
        PopPush = 16,
        PopPushElse = 17,
        Call = 18,
        CallFetchShader = 19,
        Return = 20,
        EmitVertex = 21,
        EmitCutVertex = 22,
        CutVertex = 23,
        Kill = 24,
        WaitAck = 26,
    }
}

codes! {
    Condition {
        Active = 0,
        Never = 1,
        Boolean = 2,
        NotBoolean = 3,
    }
}

codes! {
    /// Source of a component. `Mask` leaves the destination alone.
    Select {
        X = 0,
        Y = 1,
        Z = 2,
        W = 3,
        Zero = 4,
        One = 5,
        Mask = 7,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Gpr {
    pub(super) index: u32,
    /// Adds the loop index, or in ALU instructions `Alu::index`.
    pub(super) relative: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Target {
    Color,
    Depth,
    Position,
    Parameter,
}

/// Writes `count` registers from `gpr` on to consecutive outputs from `first` on.
#[derive(Debug, PartialEq)]
pub(super) struct Export {
    pub(super) target: Target,
    pub(super) first: u32,
    pub(super) count: u32,
    pub(super) gpr: Gpr,
    pub(super) select: [Select; 4],
    /// The last export of this kind.
    pub(super) done: bool,
}

codes! {
    Buffer {
        Stream0 = 32,
        Stream1 = 33,
        Stream2 = 34,
        Stream3 = 35,
        Scratch = 36,
        Reduction = 37,
        Ring = 38,
    }
}

/// A write to memory. Base and size are in elements.
#[derive(Debug, PartialEq)]
pub(super) struct Memory {
    pub(super) buffer: Buffer,
    pub(super) base: u32,
    pub(super) size: u32,
    pub(super) count: u32,
    pub(super) gpr: Gpr,
    /// Register whose first component is added to the base.
    pub(super) index: Option<u32>,
    pub(super) element_words: u32,
    /// Also add the loop index to the base.
    pub(super) loop_index: bool,
    /// Bit 0 is the first component.
    pub(super) mask: u32,
    pub(super) acknowledge: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Unit {
    X,
    Y,
    Z,
    W,
    Trans,
}

#[derive(Debug, PartialEq)]
pub(super) struct Alu {
    pub(super) unit: Unit,
    pub(super) op: AluOp,
    pub(super) sources: Vec<Operand>,
    /// Index for all relative registers and constants of the instruction.
    pub(super) index: Index,
    /// Execute only with this predicate.
    pub(super) predicate: Option<bool>,
    pub(super) gpr: Gpr,
    pub(super) component: u32,
    /// The register is written. The previous result always is.
    pub(super) write: bool,
    pub(super) scale: Scale,
    pub(super) clamp: bool,
    pub(super) update_mask: bool,
    pub(super) update_predicate: bool,
}

/// The absolute value is taken before the negation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Operand {
    pub(super) source: Source,
    pub(super) absolute: bool,
    pub(super) negate: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Source {
    Gpr {
        gpr: Gpr,
        component: u32,
    },
    /// Vector `index` of a uniform block.
    Block {
        block: u32,
        index: u32,
        relative: bool,
        /// Adds the loop index without its lowest four bits.
        loop_line: bool,
        component: u32,
    },
    /// Vector `index` of the uniform registers.
    Uniform {
        index: u32,
        relative: bool,
        component: u32,
    },
    /// Inline constants and literals.
    Value(u32),
    /// Results of the group before this one.
    Previous(Unit),
}

codes! {
    /// Address register components apply to constants. Registers use the first.
    Index {
        AddressX = 0,
        AddressY = 1,
        AddressZ = 2,
        AddressW = 3,
        Loop = 4,
    }
}

codes! {
    Scale {
        One = 0,
        Double = 1,
        Quadruple = 2,
        Half = 3,
    }
}

codes! {
    /// Operations with three operands have 256 added to the number.
    AluOp {
        Add = 0,
        Mul = 1,
        MulIeee = 2,
        Max = 3,
        Min = 4,
        MaxDx10 = 5,
        MinDx10 = 6,
        SetE = 8,
        SetGt = 9,
        SetGe = 10,
        SetNe = 11,
        SetEDx10 = 12,
        SetGtDx10 = 13,
        SetGeDx10 = 14,
        SetNeDx10 = 15,
        Fract = 16,
        Trunc = 17,
        Ceil = 18,
        RoundEven = 19,
        Floor = 20,
        MovA = 21,
        MovAFloor = 22,
        MovAInt = 24,
        Mov = 25,
        Nop = 26,
        PredSetGtUint = 30,
        PredSetGeUint = 31,
        PredSetE = 32,
        PredSetGt = 33,
        PredSetGe = 34,
        PredSetNe = 35,
        PredSetInv = 36,
        PredSetPop = 37,
        PredSetClr = 38,
        PredSetRestore = 39,
        PredSetEPush = 40,
        PredSetGtPush = 41,
        PredSetGePush = 42,
        PredSetNePush = 43,
        KillE = 44,
        KillGt = 45,
        KillGe = 46,
        KillNe = 47,
        AndInt = 48,
        OrInt = 49,
        XorInt = 50,
        NotInt = 51,
        AddInt = 52,
        SubInt = 53,
        MaxInt = 54,
        MinInt = 55,
        MaxUint = 56,
        MinUint = 57,
        SetEInt = 58,
        SetGtInt = 59,
        SetGeInt = 60,
        SetNeInt = 61,
        SetGtUint = 62,
        SetGeUint = 63,
        KillGtUint = 64,
        KillGeUint = 65,
        PredSetEInt = 66,
        PredSetGtInt = 67,
        PredSetGeInt = 68,
        PredSetNeInt = 69,
        KillEInt = 70,
        KillGtInt = 71,
        KillGeInt = 72,
        KillNeInt = 73,
        PredSetEPushInt = 74,
        PredSetGtPushInt = 75,
        PredSetGePushInt = 76,
        PredSetNePushInt = 77,
        PredSetLtPushInt = 78,
        PredSetLePushInt = 79,
        Dot4 = 80,
        Dot4Ieee = 81,
        Cube = 82,
        Max4 = 83,
        MovaGprInt = 96,
        ExpIeee = 97,
        LogClamped = 98,
        LogIeee = 99,
        RecipClamped = 100,
        RecipFf = 101,
        RecipIeee = 102,
        RecipSqrtClamped = 103,
        RecipSqrtFf = 104,
        RecipSqrtIeee = 105,
        SqrtIeee = 106,
        FloatToInt = 107,
        IntToFloat = 108,
        UintToFloat = 109,
        Sin = 110,
        Cos = 111,
        AshrInt = 112,
        LshrInt = 113,
        LshlInt = 114,
        MulLoInt = 115,
        MulHiInt = 116,
        MulLoUint = 117,
        MulHiUint = 118,
        RecipInt = 119,
        RecipUint = 120,
        FloatToUint = 121,
        MulLit = 268,
        MulLitM2 = 269,
        MulLitM4 = 270,
        MulLitD2 = 271,
        MulAdd = 272,
        MulAddM2 = 273,
        MulAddM4 = 274,
        MulAddD2 = 275,
        MulAddIeee = 276,
        MulAddIeeeM2 = 277,
        MulAddIeeeM4 = 278,
        MulAddIeeeD2 = 279,
        CndE = 280,
        CndGt = 281,
        CndGe = 282,
        CndEInt = 284,
        CndGtInt = 285,
        CndGeInt = 286,
    }
}

impl AluOp {
    pub(super) fn operands(self) -> usize {
        match self as u32 {
            26 | 38 => 0,
            16..=25 | 36 | 39 | 51 | 96..=111 | 119..=121 => 1,
            code => 2 + usize::from(code >= 256),
        }
    }

    /// All four units compute one common result.
    pub(super) fn is_reduction(self) -> bool {
        (80..=83).contains(&(self as u32))
    }

    fn vector_only(self) -> bool {
        self.is_reduction() || matches!(self, Self::MovA | Self::MovAFloor | Self::MovAInt)
    }

    fn trans_only(self) -> bool {
        matches!(self as u32, 97..=111 | 115..=121 | 268..=271)
    }
}

#[derive(Debug, PartialEq)]
pub(super) enum Fetch {
    Vertex(VertexFetch),
    Texture(TextureFetch),
    Memory(MemoryRead),
}

/// A read from the scratch or reduction buffer or from memory. Base and size are in
/// elements.
#[derive(Debug, PartialEq)]
pub(super) struct MemoryRead {
    /// 0 scratch, 1 reduction, 2 scatter.
    pub(super) op: u32,
    pub(super) base: u32,
    pub(super) size: u32,
    pub(super) count: u32,
    pub(super) element_words: u32,
    /// Register and component that is added to the base.
    pub(super) index: Option<(Gpr, u32)>,
    pub(super) destination: Gpr,
    pub(super) select: [Select; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Destination {
    Gpr(Gpr),
    /// The register is looked up in the semantic table.
    Semantic(u32),
}

codes! {
    /// Offset that is added to the fetch index.
    IndexOffset {
        Vertex = 0,
        Instance = 1,
        None = 2,
    }
}

codes! {
    NumberFormat {
        Normalized = 0,
        Integer = 1,
        Scaled = 2,
    }
}

codes! {
    Endian {
        None = 0,
        Swap8In16 = 1,
        Swap8In32 = 2,
    }
}

#[derive(Debug, PartialEq)]
pub(super) struct VertexFormat {
    /// Data format number, the same as in textures.
    pub(super) data: u32,
    pub(super) number: NumberFormat,
    pub(super) signed: bool,
    /// Signed normalized numbers cannot represent zero.
    pub(super) no_zero: bool,
    pub(super) endian: Endian,
}

#[derive(Debug, PartialEq)]
pub(super) struct VertexFetch {
    pub(super) buffer: u32,
    pub(super) index_offset: IndexOffset,
    pub(super) source: Gpr,
    pub(super) source_component: u32,
    pub(super) destination: Destination,
    pub(super) select: [Select; 4],
    /// `None` takes the format from the buffer description.
    pub(super) format: Option<VertexFormat>,
    /// In bytes.
    pub(super) offset: u32,
    pub(super) no_stride: bool,
    pub(super) mega_fetch: bool,
    pub(super) mega_fetch_bytes: u32,
    pub(super) whole_quad: bool,
    pub(super) alternate: bool,
}

codes! {
    TextureOp {
        Load = 3,
        GetInfo = 4,
        GetSampleCount = 5,
        GetLod = 6,
        GetGradientsH = 7,
        GetGradientsV = 8,
        GetLerp = 9,
        KeepGradients = 10,
        SetGradientsH = 11,
        SetGradientsV = 12,
        Pass = 13,
        SetCubeIndex = 14,
        Gather = 15,
        Sample = 16,
        SampleL = 17,
        SampleLb = 18,
        SampleLz = 19,
        SampleG = 20,
        SampleGL = 21,
        SampleGLb = 22,
        SampleGLz = 23,
        SampleC = 24,
        SampleCL = 25,
        SampleCLb = 26,
        SampleCLz = 27,
        SampleCG = 28,
        SampleCGL = 29,
        SampleCGLb = 30,
        SampleCGLz = 31,
    }
}

#[derive(Debug, PartialEq)]
pub(super) struct TextureFetch {
    pub(super) op: TextureOp,
    pub(super) texture: u32,
    pub(super) sampler: u32,
    pub(super) source: Gpr,
    pub(super) source_select: [Select; 4],
    pub(super) destination: Gpr,
    pub(super) select: [Select; 4],
    /// In sixteenths.
    pub(super) lod_bias: i32,
    /// In halves of a texel.
    pub(super) offset: [i32; 3],
    /// Coordinates that range from 0 to 1.
    pub(super) normalized: [bool; 4],
    pub(super) border_fraction: bool,
    pub(super) whole_quad: bool,
    pub(super) alternate: bool,
}

/// Decodes a vertex, pixel, geometry or fetch shader.
///
/// `prefer_vector` is SQ_CONFIG.ALU_INST_PREFER_VECTOR. The last instruction of a group
/// that suits both kinds of units goes to the vector unit with it, else to the scalar
/// unit. This decides where the next group finds the result. Reading the result of a
/// unit without an instruction is an error, so that a wrong setting does not go
/// unnoticed.
pub(super) fn decode(program: &[u8], prefer_vector: bool) -> Result<Shader, String> {
    let code = Code {
        words: program
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect(),
        prefer_vector,
    };
    let mut flow = vec![];
    // Subroutines may follow the end of the program.
    let mut furthest = 0;
    loop {
        let address = flow.len() as u32;
        let next = code
            .flow(address)
            .map_err(|e| format!("shader address {address}: {e}"))?;
        let mut last = next.end_of_program;
        if let FlowOp::Control(control) = &next.op {
            last |= control.op == ControlOp::Return;
            if control.has_target() {
                if control.target as usize >= code.words.len() / 2 {
                    return Err(format!(
                        "shader address {address}: target {} is outside the program",
                        control.target
                    ));
                }
                furthest = furthest.max(control.target);
            }
        }
        flow.push(next);
        if last && furthest <= address {
            return Ok(Shader { flow });
        }
    }
}

impl Control {
    pub(super) fn has_target(&self) -> bool {
        matches!(self.op as u32, 4..=13 | 15..=18)
    }
}

fn bits(word: u32, first: u32, count: u32) -> u32 {
    word >> first & ((1 << count) - 1)
}

fn bit(word: u32, at: u32) -> bool {
    word >> at & 1 != 0
}

fn signed(word: u32, first: u32, count: u32) -> i32 {
    (word << (32 - first - count)) as i32 >> (32 - count)
}

fn selects(word: u32, first: u32) -> Result<[Select; 4], String> {
    let mut all = [Select::X; 4];
    for (i, select) in all.iter_mut().enumerate() {
        *select = Select::from_code(bits(word, first + 3 * i as u32, 3))?;
    }
    Ok(all)
}

/// Uniform block and range of vectors behind the 32 selectors of a cache bank.
#[derive(Clone, Copy)]
struct Bank {
    block: u32,
    first: u32,
    len: u32,
    loop_line: bool,
}

/// Units with an instruction, by `Unit`.
type Used = [bool; 5];

struct Code {
    words: Vec<u32>,
    prefer_vector: bool,
}

impl Code {
    fn pair(&self, address: u32) -> Result<[u32; 2], String> {
        let at = address as usize * 2;
        match self.words.get(at..at + 2) {
            Some(pair) => Ok([pair[0], pair[1]]),
            None => Err("program ends too early".into()),
        }
    }

    fn flow(&self, address: u32) -> Result<Flow, String> {
        let words = self.pair(address)?;
        let [low, high] = words;
        let code = bits(high, 23, 7);
        let op = match code {
            64.. => self.alu_clause(words)?,
            1..=3 => self.fetch_clause(words, code == 1)?,
            0..=24 | 26 => FlowOp::Control(Control {
                op: ControlOp::from_code(code)?,
                target: low,
                pop: bits(high, 0, 3),
                condition: Condition::from_code(bits(high, 8, 2))?,
                constant: bits(high, 3, 5),
                call_count: bits(high, 13, 6),
            }),
            39 | 40 => FlowOp::Export(export(words, code == 40)?),
            _ => FlowOp::Memory(memory(words, code)?),
        };
        let clause = matches!(op, FlowOp::Alu { .. });
        Ok(Flow {
            op,
            // ALU clauses have other fields here.
            end_of_program: !clause && bit(high, 21),
            valid_pixels: !clause && bit(high, 22),
            whole_quad: bit(high, 30),
            barrier: bit(high, 31),
        })
    }

    fn alu_clause(&self, [low, high]: [u32; 2]) -> Result<FlowOp, String> {
        let bank = |mode, block, line| {
            // Mode 3 locks two lines behind the loop index.
            let lines: u32 = if mode == 3 { 2 } else { mode };
            Bank {
                block,
                first: line * 16,
                len: lines * 16,
                loop_line: mode == 3,
            }
        };
        let banks = [
            bank(bits(low, 30, 2), bits(low, 22, 4), bits(high, 2, 8)),
            bank(bits(high, 0, 2), bits(low, 26, 4), bits(high, 10, 8)),
        ];
        let mut address = bits(low, 0, 22);
        let end = address + bits(high, 18, 7) + 1;
        let mut groups = vec![];
        let mut previous = [false; 5];
        while address < end {
            let (group, len) = self
                .group(address, end, &banks, &previous)
                .map_err(|e| format!("instruction group at {address}: {e}"))?;
            previous = [false; 5];
            for alu in &group {
                previous[alu.unit as usize] = true;
            }
            groups.push(group);
            address += len;
        }
        Ok(FlowOp::Alu {
            mode: AluMode::from_code(bits(high, 26, 4))?,
            alternate: bit(high, 25),
            groups,
        })
    }

    /// Up to five instructions and their literals. Returns the length too.
    fn group(
        &self,
        address: u32,
        end: u32,
        banks: &[Bank; 2],
        previous: &Used,
    ) -> Result<(Vec<Alu>, u32), String> {
        let mut words = vec![];
        loop {
            let at = address + words.len() as u32;
            if at >= end || words.len() == 5 {
                return Err("no last instruction".into());
            }
            words.push(self.pair(at)?);
            if bit(words[words.len() - 1][0], 31) {
                break;
            }
        }
        let count = words.len();
        let ops = words
            .iter()
            .map(|&[_, high]| {
                // Instructions with three operands have one of the top three bits set.
                AluOp::from_code(match bits(high, 13, 5) {
                    code @ 4.. => 256 + code,
                    _ => bits(high, 7, 11),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let literal_words = words
            .iter()
            .zip(&ops)
            .flat_map(|(&pair, op)| (0..op.operands()).map(move |i| field(pair, i)))
            .filter(|&source| bits(source, 0, 9) == 253)
            .map(|source| bits(source, 10, 2) / 2 + 1)
            .max()
            .unwrap_or(0);
        let mut literals = [0; 4];
        for i in 0..literal_words {
            let at = address + count as u32 + i;
            if at >= end {
                return Err("literals outside the clause".into());
            }
            literals[i as usize * 2..][..2].copy_from_slice(&self.pair(at)?);
        }

        let mut group = vec![];
        let mut used = [false; 5];
        for (i, (&pair, &op)) in words.iter().zip(&ops).enumerate() {
            let [low, high] = pair;
            let component = bits(high, 29, 2);
            let vector = component as usize;
            let last = i + 1 == count;
            let trans = op.trans_only()
                || !op.vector_only() && (used[vector] || last && !self.prefer_vector);
            let unit = if trans {
                Unit::Trans
            } else {
                [Unit::X, Unit::Y, Unit::Z, Unit::W][vector]
            };
            if trans && !last || std::mem::replace(&mut used[unit as usize], true) {
                return Err(format!("no unit for {op:?} in slot {i}"));
            }
            let sources = (0..op.operands())
                .map(|n| {
                    let absolute = op.operands() < 3 && bit(high, n as u32);
                    operand(field(pair, n), absolute, banks, &literals, previous)
                })
                .collect::<Result<_, _>>()?;
            let three = op.operands() == 3;
            group.push(Alu {
                unit,
                op,
                sources,
                index: Index::from_code(bits(low, 26, 3))?,
                predicate: match bits(low, 29, 2) {
                    0 => None,
                    2 => Some(false),
                    3 => Some(true),
                    _ => return Err("reserved predicate selection".into()),
                },
                gpr: Gpr {
                    index: bits(high, 21, 7),
                    relative: bit(high, 28),
                },
                component,
                write: three || bit(high, 4),
                scale: if three {
                    Scale::One
                } else {
                    Scale::from_code(bits(high, 5, 2))?
                },
                clamp: bit(high, 31),
                update_mask: !three && bit(high, 2),
                update_predicate: !three && bit(high, 3),
            });
        }
        if group.iter().any(|alu| alu.op.is_reduction()) {
            let op = group[0].op;
            if count < 4 || group[..4].iter().any(|alu| alu.op != op) {
                return Err(format!("{op:?} needs all four vector units"));
            }
        }
        Ok((group, count as u32 + literal_words))
    }

    fn fetch_clause(&self, [low, high]: [u32; 2], texture: bool) -> Result<FlowOp, String> {
        let count = (bits(high, 10, 3) | bits(high, 19, 1) << 3) + 1;
        if low % 2 != 0 {
            return Err(format!("fetch clause at odd address {low}"));
        }
        let mut all = vec![];
        for i in 0..count {
            let at = low.checked_add(2 * i).ok_or("invalid clause address")?;
            let words = [self.pair(at)?, self.pair(at.saturating_add(1))?].concat();
            let words = [words[0], words[1], words[2]];
            // Vertex fetches may be mixed into texture clauses.
            let code = bits(words[0], 0, 5);
            all.push(if code == 2 {
                Fetch::Memory(memory_read(words)?)
            } else if texture && code > 1 {
                Fetch::Texture(texture_fetch(words)?)
            } else {
                Fetch::Vertex(vertex_fetch(words)?)
            });
        }
        Ok(FlowOp::Fetch(all))
    }
}

/// Bits of a source operand in common order: selector, relative, component, negate.
fn field([low, high]: [u32; 2], operand: usize) -> u32 {
    match operand {
        0 => bits(low, 0, 13),
        1 => bits(low, 13, 13),
        _ => bits(high, 0, 13),
    }
}

fn operand(
    field: u32,
    absolute: bool,
    banks: &[Bank; 2],
    literals: &[u32; 4],
    previous: &Used,
) -> Result<Operand, String> {
    let select = bits(field, 0, 9);
    let relative = bit(field, 9);
    let component = bits(field, 10, 2);
    let source = match select {
        0..=127 => Source::Gpr {
            gpr: Gpr {
                index: select,
                relative,
            },
            component,
        },
        128..=191 => {
            let bank = banks[(select as usize - 128) / 32];
            let index = select % 32;
            if index >= bank.len {
                return Err(format!("constant {select} is not in the cache"));
            }
            Source::Block {
                block: bank.block,
                index: bank.first + index,
                relative,
                loop_line: bank.loop_line && !relative,
                component,
            }
        }
        248 => Source::Value(0),
        249 => Source::Value(1f32.to_bits()),
        250 => Source::Value(1),
        251 => Source::Value(u32::MAX),
        252 => Source::Value(0.5f32.to_bits()),
        253 => Source::Value(literals[component as usize]),
        254 | 255 => {
            let unit = if select == 255 {
                Unit::Trans
            } else {
                [Unit::X, Unit::Y, Unit::Z, Unit::W][component as usize]
            };
            if !previous[unit as usize] {
                return Err(format!("no previous result of unit {unit:?}"));
            }
            Source::Previous(unit)
        }
        256.. => Source::Uniform {
            index: select - 256,
            relative,
            component,
        },
        _ => return Err(format!("reserved source {select}")),
    };
    Ok(Operand {
        source,
        absolute,
        negate: bit(field, 12),
    })
}

fn export([low, high]: [u32; 2], done: bool) -> Result<Export, String> {
    let base = bits(low, 0, 13);
    let count = bits(high, 17, 4) + 1;
    let (target, first, limit) = match (bits(low, 13, 2), base) {
        (0, 61) => (Target::Depth, 0, 1),
        (0, _) => (Target::Color, base, 8),
        (1, 60..) => (Target::Position, base - 60, 4),
        (2, _) => (Target::Parameter, base, 32),
        (kind, _) => return Err(format!("invalid export type {kind} base {base}")),
    };
    if first + count > limit {
        return Err(format!("export of {count} {target:?} values from {first}"));
    }
    Ok(Export {
        target,
        first,
        count,
        gpr: Gpr {
            index: bits(low, 15, 7),
            relative: bit(low, 22),
        },
        select: selects(high, 0)?,
        done,
    })
}

fn memory([low, high]: [u32; 2], code: u32) -> Result<Memory, String> {
    let kind = bits(low, 13, 2);
    Ok(Memory {
        buffer: Buffer::from_code(code)?,
        base: bits(low, 0, 13),
        size: bits(high, 0, 12) + 1,
        count: bits(high, 17, 4) + 1,
        gpr: Gpr {
            index: bits(low, 15, 7),
            relative: bit(low, 22),
        },
        index: (kind & 1 != 0).then_some(bits(low, 23, 7)),
        element_words: bits(low, 30, 2) + 1,
        loop_index: bit(high, 16),
        mask: bits(high, 12, 4),
        acknowledge: kind & 2 != 0,
    })
}

fn memory_read([word0, word1, word2]: [u32; 3]) -> Result<MemoryRead, String> {
    let op = bits(word0, 8, 3);
    if op > 2 {
        return Err(format!("unsupported memory read {op}"));
    }
    Ok(MemoryRead {
        op,
        base: bits(word2, 0, 13),
        size: bits(word2, 20, 12) + 1,
        count: bits(word0, 26, 4) + 1,
        element_words: bits(word0, 5, 2) + 1,
        index: bit(word0, 12).then_some((
            Gpr {
                index: bits(word0, 16, 7),
                relative: bit(word0, 23),
            },
            bits(word0, 24, 2),
        )),
        destination: Gpr {
            index: bits(word1, 0, 7),
            relative: bit(word1, 7),
        },
        select: selects(word1, 9)?,
    })
}

fn vertex_fetch([word0, word1, word2]: [u32; 3]) -> Result<VertexFetch, String> {
    let destination = match bits(word0, 0, 5) {
        0 => Destination::Gpr(Gpr {
            index: bits(word1, 0, 7),
            relative: bit(word1, 7),
        }),
        1 => Destination::Semantic(bits(word1, 0, 8)),
        code => return Err(format!("unsupported vertex fetch {code}")),
    };
    let format = if bit(word1, 21) {
        None
    } else {
        Some(VertexFormat {
            data: bits(word1, 22, 6),
            number: NumberFormat::from_code(bits(word1, 28, 2))?,
            signed: bit(word1, 30),
            no_zero: bit(word1, 31),
            endian: Endian::from_code(bits(word2, 16, 2))?,
        })
    };
    Ok(VertexFetch {
        buffer: bits(word0, 8, 8),
        index_offset: IndexOffset::from_code(bits(word0, 5, 2))?,
        source: Gpr {
            index: bits(word0, 16, 7),
            relative: bit(word0, 23),
        },
        source_component: bits(word0, 24, 2),
        destination,
        select: selects(word1, 9)?,
        format,
        offset: bits(word2, 0, 16),
        no_stride: bit(word2, 18),
        mega_fetch: bit(word2, 19),
        mega_fetch_bytes: bits(word0, 26, 6) + 1,
        whole_quad: bit(word0, 7),
        alternate: bit(word2, 20),
    })
}

fn texture_fetch([word0, word1, word2]: [u32; 3]) -> Result<TextureFetch, String> {
    Ok(TextureFetch {
        op: TextureOp::from_code(bits(word0, 0, 5))?,
        texture: bits(word0, 8, 8),
        sampler: bits(word2, 15, 5),
        source: Gpr {
            index: bits(word0, 16, 7),
            relative: bit(word0, 23),
        },
        source_select: selects(word2, 20)?,
        destination: Gpr {
            index: bits(word1, 0, 7),
            relative: bit(word1, 7),
        },
        select: selects(word1, 9)?,
        lod_bias: signed(word1, 21, 7),
        offset: [0, 5, 10].map(|first| signed(word2, first, 5)),
        normalized: [28, 29, 30, 31].map(|at| bit(word1, at)),
        border_fraction: bit(word0, 5),
        whole_quad: bit(word0, 7),
        alternate: bit(word0, 24),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: u32 = 1 << 21;
    const LAST: u32 = 1 << 31;
    const LITERAL: u32 = 253;
    const PV: u32 = 254;
    const PS: u32 = 255;

    fn control(code: u32) -> u32 {
        code << 23
    }

    /// Word pairs to a program in memory.
    fn run(pairs: &[[u32; 2]], prefer_vector: bool) -> Result<Vec<Flow>, String> {
        let bytes: Vec<u8> = pairs
            .iter()
            .flatten()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        decode(&bytes, prefer_vector).map(|shader| shader.flow)
    }

    /// A clause at address 2 behind the end of the program.
    fn clause(slots: &[[u32; 2]], prefer_vector: bool) -> Result<Vec<Vec<Alu>>, String> {
        // Bank 0 has line 3 of block 5, bank 1 lines 1 and 2 of block 9.
        let low = 2 | 5 << 22 | 9 << 26 | 1 << 30;
        let high = 2 | 3 << 2 | 1 << 10 | (slots.len() as u32 - 1) << 18 | 8 << 26;
        let mut all = vec![[low, high], [0, END]];
        all.extend(slots);
        match run(&all, prefer_vector)?.swap_remove(0).op {
            FlowOp::Alu { groups, .. } => Ok(groups),
            other => panic!("{other:?}"),
        }
    }

    /// An instruction with two operands that writes a component of register 1.
    fn op2(code: u32, source0: u32, source1: u32, component: u32) -> [u32; 2] {
        [
            source0 | source1 << 13,
            1 << 4 | code << 7 | 1 << 21 | component << 29,
        ]
    }

    fn last([low, high]: [u32; 2]) -> [u32; 2] {
        [low | LAST, high]
    }

    #[test]
    fn decodes_control_flow() {
        let flow = run(
            &[
                [0, control(19) | 1 << 31],
                [5, control(10) | 2 | 7 << 3 | 2 << 8 | 1 << 30],
                [4, control(4) | 31 << 3],
                [3, control(5)],
                [7, control(18) | 9 << 13],
                [0, END | 1 << 22],
                [0, control(24)],
                [0, control(20)],
            ],
            true,
        )
        .unwrap();
        // The subroutine is behind the end of the program.
        assert_eq!(flow.len(), 8);
        assert!(flow[0].barrier && !flow[0].whole_quad && flow[1].whole_quad);
        assert!(flow[5].end_of_program && flow[5].valid_pixels);
        let ops: Vec<_> = flow
            .iter()
            .map(|f| match &f.op {
                FlowOp::Control(c) => c.op,
                other => panic!("{other:?}"),
            })
            .collect();
        use ControlOp::*;
        assert_eq!(
            ops,
            [
                CallFetchShader,
                Jump,
                LoopStart,
                LoopEnd,
                Call,
                Nop,
                Kill,
                Return
            ]
        );
        let FlowOp::Control(jump) = &flow[1].op else {
            panic!()
        };
        assert_eq!((jump.target, jump.pop, jump.constant), (5, 2, 7));
        assert_eq!(jump.condition, Condition::Boolean);
        let FlowOp::Control(call) = &flow[4].op else {
            panic!()
        };
        assert_eq!((call.target, call.call_count), (7, 9));
    }

    #[test]
    fn decodes_exports_and_memory_writes() {
        let flow = run(
            &[
                // Two colors from register 3, components z, y, 1 and masked.
                [
                    3 << 15,
                    2 | 1 << 3 | 5 << 6 | 7 << 9 | 1 << 17 | control(39),
                ],
                [61 | 4 << 15, 0o3210 | control(40)],
                [60 | 1 << 13, 0o3210 | control(40)],
                [31 | 2 << 13 | 1 << 22, 0o3210 | control(39)],
                [
                    100 | 1 << 13 | 6 << 15 | 9 << 23 | 3 << 30,
                    63 | 0b0101 << 12 | 1 << 16 | 2 << 17 | control(36),
                ],
                [2 << 13, 0xf << 12 | control(38) | END],
            ],
            true,
        )
        .unwrap();
        let exports: Vec<_> = flow
            .iter()
            .filter_map(|f| match &f.op {
                FlowOp::Export(e) => Some((e.target, e.first, e.count, e.gpr.index, e.done)),
                _ => None,
            })
            .collect();
        assert_eq!(
            exports,
            [
                (Target::Color, 0, 2, 3, false),
                (Target::Depth, 0, 1, 4, true),
                (Target::Position, 0, 1, 0, true),
                (Target::Parameter, 31, 1, 0, false),
            ]
        );
        let FlowOp::Export(export) = &flow[0].op else {
            panic!()
        };
        assert_eq!(
            export.select,
            [Select::Z, Select::Y, Select::One, Select::Mask]
        );
        let FlowOp::Memory(scratch) = &flow[4].op else {
            panic!()
        };
        assert_eq!(
            *scratch,
            Memory {
                buffer: Buffer::Scratch,
                base: 100,
                size: 64,
                count: 3,
                gpr: Gpr {
                    index: 6,
                    relative: false
                },
                index: Some(9),
                element_words: 4,
                loop_index: true,
                mask: 0b0101,
                acknowledge: false,
            }
        );
        let FlowOp::Memory(ring) = &flow[5].op else {
            panic!()
        };
        assert_eq!(
            (ring.buffer, ring.index, ring.acknowledge),
            (Buffer::Ring, None, true)
        );
    }

    #[test]
    fn decodes_operands_and_modifiers() {
        // r1.y = clamp(-|r5[al].z| * 4 * c[258 - 256]), if the predicate is zero.
        let groups = clause(
            &[[
                5 | 1 << 9 | 2 << 10 | 1 << 12 | 258 << 13 | 4 << 26 | 2 << 29 | LAST,
                1 | 1 << 2 | 1 << 3 | 2 << 5 | 1 << 7 | 1 << 21 | 1 << 28 | 1 << 29 | 1 << 31,
            ]],
            true,
        )
        .unwrap();
        assert_eq!(
            groups[0][0],
            Alu {
                unit: Unit::Y,
                op: AluOp::Mul,
                sources: vec![
                    Operand {
                        source: Source::Gpr {
                            gpr: Gpr {
                                index: 5,
                                relative: true
                            },
                            component: 2
                        },
                        absolute: true,
                        negate: true,
                    },
                    Operand {
                        source: Source::Uniform {
                            index: 2,
                            relative: false,
                            component: 0
                        },
                        absolute: false,
                        negate: false,
                    },
                ],
                index: Index::Loop,
                predicate: Some(false),
                gpr: Gpr {
                    index: 1,
                    relative: true
                },
                component: 1,
                write: false,
                scale: Scale::Quadruple,
                clamp: true,
                update_mask: true,
                update_predicate: true,
            }
        );

        // MULADD: the third operand is in the second word.
        let groups = clause(
            &[[
                1 | 2 << 13 | LAST,
                3 | 3 << 10 | 1 << 12 | 16 << 13 | 7 << 21,
            ]],
            true,
        )
        .unwrap();
        let mad = &groups[0][0];
        assert_eq!((mad.op, mad.write, mad.gpr.index), (AluOp::MulAdd, true, 7));
        assert!(!mad.update_mask && !mad.update_predicate && mad.scale == Scale::One);
        assert_eq!(
            mad.sources[2],
            Operand {
                source: Source::Gpr {
                    gpr: Gpr {
                        index: 3,
                        relative: false
                    },
                    component: 3
                },
                absolute: false,
                negate: true,
            }
        );
        assert!(!mad.sources[0].absolute && !mad.sources[1].absolute);
    }

    #[test]
    fn resolves_constants() {
        let source = |select| {
            clause(&[last(op2(25, select, 0, 0))], true).map(|g| g[0][0].sources[0].source)
        };
        let block = |block, index| Source::Block {
            block,
            index,
            relative: false,
            loop_line: false,
            component: 0,
        };
        assert_eq!(source(128 + 15), Ok(block(5, 63)));
        assert!(source(128 + 16).is_err(), "one line is locked");
        assert_eq!(source(160 + 31), Ok(block(9, 47)));
        for (select, value) in [
            (248, 0),
            (249, 0x3f80_0000),
            (250, 1),
            (251, 0xffff_ffff),
            (252, 0x3f00_0000),
        ] {
            assert_eq!(source(select), Ok(Source::Value(value)));
        }
        assert!(source(192).is_err());
    }

    #[test]
    fn selects_cache_lines_by_the_loop_index() {
        // Lines 3 and 4 of block 5 behind the loop index.
        let flow = run(
            &[
                [2 | 5 << 22 | 3 << 30, 8 << 26 | 3 << 2 | 1 << 18],
                [0, END],
                last(op2(25, 128 + 17, 0, 0)),
                last(op2(25, (128 + 17) | 1 << 9, 0, 0)),
            ],
            true,
        )
        .unwrap();
        let FlowOp::Alu { groups, .. } = &flow[0].op else {
            panic!()
        };
        for (group, relative) in groups.iter().zip([false, true]) {
            assert_eq!(
                group[0].sources[0].source,
                Source::Block {
                    block: 5,
                    index: 3 * 16 + 17,
                    relative,
                    loop_line: !relative,
                    component: 0
                }
            );
        }
    }

    #[test]
    fn decodes_memory_reads() {
        let read = [
            2 | 3 << 5 | 1 << 12 | 9 << 16 | 2 << 24 | 1 << 26,
            4 | 0o3210 << 9,
        ];
        let flow = run(&[[2, control(1)], [0, END], read, [7 | 15 << 20, 0]], true).unwrap();
        let FlowOp::Fetch(all) = &flow[0].op else {
            panic!()
        };
        let gpr = |index| Gpr {
            index,
            relative: false,
        };
        assert_eq!(
            all[..],
            [Fetch::Memory(MemoryRead {
                op: 0,
                base: 7,
                size: 16,
                count: 2,
                element_words: 4,
                index: Some((gpr(9), 2)),
                destination: gpr(4),
                select: [Select::X, Select::Y, Select::Z, Select::W],
            })]
        );
    }

    #[test]
    fn literals_follow_their_group() {
        let z = LITERAL | 2 << 10;
        let groups = clause(
            &[
                op2(0, LITERAL, z, 0),
                last(op2(25, 3, 0, 1)),
                [10, 11],
                [12, 13],
                last(op2(25, LITERAL | 1 << 10, 0, 0)),
                [20, 21],
                // MOV has one operand, so the second one is no literal.
                last(op2(25, 4, z, 0)),
                last(op2(26, z, z, 0)),
            ],
            true,
        )
        .unwrap();
        assert_eq!(
            groups.iter().map(Vec::len).collect::<Vec<_>>(),
            [2, 1, 1, 1]
        );
        let value = |group: usize, n: usize| groups[group][0].sources[n].source;
        assert_eq!(value(0, 0), Source::Value(10));
        assert_eq!(value(0, 1), Source::Value(12));
        assert_eq!(value(1, 0), Source::Value(21));
        assert!(groups[3][0].sources.is_empty());
        assert!(
            clause(&[last(op2(25, LITERAL, 0, 0))], true).is_err(),
            "no literal"
        );
        assert!(
            clause(&[last(op2(25, z, 0, 0)), [1, 2]], true).is_err(),
            "only one half"
        );
    }

    #[test]
    fn assigns_units() {
        let units = |slots: &[[u32; 2]], prefer| {
            clause(slots, prefer).map(|g| g[0].iter().map(|a| a.unit).collect::<Vec<_>>())
        };
        let (add, recip, dot, mova) = (0, 102, 80, 21);
        let one = [last(op2(add, 0, 0, 2))];
        assert_eq!(units(&one, true), Ok(vec![Unit::Z]));
        assert_eq!(units(&one, false), Ok(vec![Unit::Trans]));
        // The same component twice.
        let twice = [op2(add, 0, 0, 1), last(op2(add, 0, 0, 1))];
        assert_eq!(units(&twice, true), Ok(vec![Unit::Y, Unit::Trans]));
        assert_eq!(
            units(&[last(op2(recip, 0, 0, 0))], true),
            Ok(vec![Unit::Trans])
        );
        assert_eq!(units(&[last(op2(mova, 0, 0, 3))], false), Ok(vec![Unit::W]));
        let mut four = [0, 1, 2, 3].map(|c| op2(dot, 0, 0, c));
        four[3] = last(four[3]);
        assert_eq!(
            units(&four, false),
            Ok(vec![Unit::X, Unit::Y, Unit::Z, Unit::W])
        );
        for bad in [
            vec![op2(recip, 0, 0, 0), last(op2(add, 0, 0, 1))],
            vec![op2(mova, 0, 0, 0), last(op2(mova, 0, 0, 0))],
            vec![op2(dot, 0, 0, 0), last(op2(dot, 0, 0, 1))],
            vec![op2(add, 0, 0, 0); 5],
            vec![op2(add, 0, 0, 0)],
        ] {
            assert!(units(&bad, true).is_err(), "{bad:x?}");
        }
    }

    #[test]
    fn reads_only_results_that_exist() {
        let program = |select| [last(op2(0, 0, 0, 1)), last(op2(25, select, 0, 0))];
        let source =
            |select, prefer| clause(&program(select), prefer).map(|g| g[1][0].sources[0].source);
        let y = PV | 1 << 10;
        assert_eq!(source(y, true), Ok(Source::Previous(Unit::Y)));
        assert_eq!(source(PS, false), Ok(Source::Previous(Unit::Trans)));
        // The wrong preference or component.
        assert!(source(y, false).is_err() && source(PS, true).is_err());
        assert!(source(PV, true).is_err());
        assert!(
            clause(&[last(op2(25, PS, 0, 0))], true).is_err(),
            "first group"
        );
    }

    #[test]
    fn decodes_fetch_clauses() {
        let sample = [
            24 | 1 << 5 | 1 << 7 | 17 << 8 | 3 << 16 | 1 << 23 | 1 << 24,
            2 | 1 << 7 | 0o7510 << 9 | 0x78 << 21 | 0b0011 << 28,
        ];
        let sample2 = [0x1f | 7 << 5 | 0x10 << 10 | 5 << 15 | 0o4210 << 20, 0];
        let vertex = [
            1 | 1 << 5 | 160 << 8 | 2 << 16 | 3 << 24 | 15 << 26,
            200 | 0o3210 << 9 | 48 << 22 | 2 << 28 | 1 << 30,
        ];
        let vertex2 = [12 | 2 << 16 | 1 << 19, 0];
        let flow = run(
            &[
                [2, control(1) | 1 << 10],
                [0, END],
                sample,
                sample2,
                vertex,
                vertex2,
            ],
            true,
        )
        .unwrap();
        let FlowOp::Fetch(all) = &flow[0].op else {
            panic!()
        };
        use Select::*;
        assert_eq!(
            all[..],
            [
                Fetch::Texture(TextureFetch {
                    op: TextureOp::SampleC,
                    texture: 17,
                    sampler: 5,
                    source: Gpr {
                        index: 3,
                        relative: true
                    },
                    source_select: [X, Y, Z, Zero],
                    destination: Gpr {
                        index: 2,
                        relative: true
                    },
                    select: [X, Y, One, Mask],
                    lod_bias: -8,
                    offset: [-1, 7, -16],
                    normalized: [true, true, false, false],
                    border_fraction: true,
                    whole_quad: true,
                    alternate: true,
                }),
                Fetch::Vertex(VertexFetch {
                    buffer: 160,
                    index_offset: IndexOffset::Instance,
                    source: Gpr {
                        index: 2,
                        relative: false
                    },
                    source_component: 3,
                    destination: Destination::Semantic(200),
                    select: [X, Y, Z, W],
                    format: Some(VertexFormat {
                        data: 48,
                        number: NumberFormat::Scaled,
                        signed: true,
                        no_zero: false,
                        endian: Endian::Swap8In32,
                    }),
                    offset: 12,
                    no_stride: false,
                    mega_fetch: true,
                    mega_fetch_bytes: 16,
                    whole_quad: false,
                    alternate: false,
                }),
            ]
        );

        // The fourth bit of the count is separate. Sixteen fetches with the format of
        // the buffer, in a fetch shader.
        let mut program = vec![[2, control(2) | 7 << 10 | 1 << 19], [0, control(20)]];
        for i in 0..16 {
            program.extend([[0, i | 0o3210 << 9 | 1 << 21], [0, 0]]);
        }
        let flow = run(&program, true).unwrap();
        let FlowOp::Fetch(all) = &flow[0].op else {
            panic!()
        };
        assert_eq!(all.len(), 16);
        let Fetch::Vertex(fetch) = &all[15] else {
            panic!()
        };
        assert_eq!(
            fetch.destination,
            Destination::Gpr(Gpr {
                index: 15,
                relative: false
            })
        );
        assert_eq!(fetch.format, None);
    }

    #[test]
    fn rejects_invalid_programs() {
        for bad in [
            vec![],
            vec![[0, 0]],
            // Reserved operations of all kinds.
            vec![[0, control(25) | END]],
            vec![[0, control(41) | END]],
            vec![[2, 12 << 26], [0, END], last(op2(25, 0, 0, 0))],
            vec![[2, 8 << 26], [0, END], last(op2(7, 0, 0, 0))],
            // Targets and clauses outside the program.
            vec![[9, control(10)], [0, END]],
            vec![[u32::MAX, control(18)], [0, END]],
            vec![[u32::MAX - 1, control(1)], [0, END]],
            vec![[3, control(1)], [0, END], [0, 0], [16, 0], [0, 0], [0, 0]],
            vec![[0x3f_ffff, 8 << 26], [0, END]],
            // Exports outside their range.
            vec![[7, 1 << 17 | control(39) | END]],
            vec![[16, control(39) | END]],
            vec![[59 | 1 << 13, control(39) | END]],
            vec![[3 << 13, control(39) | END]],
            vec![[0, 6 | control(39) | END]],
        ] {
            assert!(run(&bad, true).is_err(), "{bad:x?}");
        }
        // Any input ends with a result.
        let mut seed = 1u32;
        for _ in 0..20_000 {
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed
            };
            let program: Vec<_> = (0..16).map(|_| [next() & 0xc3ff_ffff, next()]).collect();
            let _ = run(&program, true);
            let near: Vec<_> = program.iter().map(|p| [p[0] & 0x8000_000f, p[1]]).collect();
            let _ = run(&near, false);
        }
    }
}
