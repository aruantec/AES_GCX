//! Translation of decoded shader programs to WGSL.
//!
//! References:
//! - Instruction results, instruction groups and control flow: AMD R700-Family Instruction
//!   Set Architecture, 2009, chapters 3, 4 and 9,
//!   https://www.x.org/docs/AMD/old/R700-Family_Instruction_Set_Architecture.pdf
//! - Links between stages, loop constants, front face, export controls, item sizes of the
//!   geometry rings: AMD Radeon R6xx/R7xx 3D Register Reference Guide, 2009,
//!   https://www.x.org/docs/AMD/old/R6xx_3D_Registers.pdf
//! - Cube coordinates in textures, 1.5 added to the scaled coordinates:
//!   https://gpuopen.com/learn/fetching-from-cubes-and-octahedrons/
//! - Order of the texels of `textureGather` and rules for derivatives: the WGSL
//!   specification, https://www.w3.org/TR/WGSL/
//!
//! Each invocation follows the program on its own, see `graph`. Branches and loops become
//! those of WGSL. Programs that do not nest properly become a list of blocks in a loop. Registers
//! are scalar variables, integers if an instruction uses them as such, or one array if a
//! program selects them by index.
//!
//! Texture coordinates need derivatives also of pixels that do not take a branch. A branch
//! with such a fetch computes the fetch for all pixels and drops the results of the others.
//!
//! Assumptions:
//! - The vertex number is in X and the instance number in W of register 0. The manuals name
//!   the vector but not the components.
//! - SIN and COS take turns, a full circle is 1. The manual of 2009 only names a domain
//!   from -PI to PI. That for the next family says at the same opcodes that the input is
//!   divided by 2 PI, although its table still has the old domain,
//!   https://www.x.org/docs/AMD/old/AMD_Evergreen-Family_Instruction_Set_Architecture.pdf.
//!   Pictures agree: with radians confetti and splinters hardly turn.
//! - The color exports of a program belong in order to the fields of CB_SHADER_MASK that
//!   are not zero, see `Setup::color_mask`.
//! - The predicate of an instruction applies to its register, not to the previous result.
//! - The last predicate that changes the active pixels in a clause counts.
//! - Loops without a count stop after `LOOP_LIMIT` rounds.
//! - Texture information is delivered as integers, comparison results as (x, 0, 0, 1).
//! - The product of zero and a value that is not finite is zero for some multiplications.
//!   Constants, attributes and textures are taken as finite, only results of
//!   reciprocals, logarithms and roots are checked. `Setup::exact` checks everything.
//! - A gather returns the texels (1,0), (0,1), (1,1), (0,0). The manuals do not give the
//!   order. With this one the destinations seen in programs are the order of GLSL and the
//!   order of rows.
//! - The layer of an array is in Z, for one dimension in Y. That of a cube array comes from
//!   the instruction that sets the cube index.
//! - Buffers 128 to 143 of vertex fetches are the uniform blocks, with a stride of 16 bytes
//!   and the byte order that the arithmetic instructions see.
//! - Comparisons with a level or gradients use the first level of the texture.
//! - RECIP_INT gives 2^31 / |x| with the sign of x.
//! - A geometry program finds the ring offsets of its vertices in R0.x, R0.y, R0.w, R1.x,
//!   R1.y and R1.z and the primitive number in R0.z. The manuals do not name them.
//! - It writes the vertex number n from word n times SQ_GS_VERT_ITEMSIZE of its item on, by
//!   itself. A title writes to words behind the first vertex before it has emitted one, and
//!   its item for the ring has the size of all vertices together.
//!
//! Not supported and reported as errors: textures and constants of the previous stage in
//! geometry programs, integer loads from cubes, scatter access, vertex fetches from other
//! buffers. Layer and viewport numbers are only reported in `Program::unused_positions`.

// The renderer does not use all of this yet.
#![allow(dead_code)]

use super::latte::{
    Alu, AluOp, Buffer, Control, ControlOp, Endian, Export, Fetch, FlowOp, Gpr, Index, Memory,
    MemoryRead, NumberFormat, Operand, Scale, Select, Shader, Source, Target, TextureFetch,
    TextureOp, Unit, VertexFetch, VertexFormat,
};
use graph::{Graph, Next, Test};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt::Write};

mod graph;
#[cfg(test)]
mod tests;

const LOOP_LIMIT: u32 = 1 << 16;
/// Registers of a program that selects them by index.
const REGISTERS: u32 = 128;
/// Number of the uniform registers behind the 16 uniform blocks.
pub(super) const UNIFORM_REGISTERS: usize = 16;
/// Vector components, one bit each.
type Mask = u8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) enum Number {
    #[default]
    Float,
    Uint,
    Sint,
}

impl Number {
    fn vector(self) -> &'static str {
        match self {
            Self::Float => "vec4<f32>",
            Self::Uint => "vec4<u32>",
            Self::Sint => "vec4<i32>",
        }
    }
}

/// A vertex attribute and the register the fetch shader puts it in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) struct Attribute {
    /// `shader_location` in the vertex buffer layout.
    pub(super) location: u32,
    /// One more than the position of the semantic in SQ_VTX_SEMANTIC.
    pub(super) gpr: u32,
    pub(super) kind: Number,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) enum Interpolation {
    #[default]
    Perspective,
    Linear,
    Flat,
}

/// A register of the fragment program that is set before it starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) struct Input {
    pub(super) gpr: u32,
    /// Parameter export of the vertex program, `None` for the default value.
    pub(super) parameter: Option<u32>,
    /// SPI_PS_INPUT_CNTL.DEFAULT_VAL.
    pub(super) default: u32,
    pub(super) interpolation: Interpolation,
    pub(super) centroid: bool,
    /// Replaced by the place in the point with `Setup::points`.
    pub(super) sprite: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) struct FrontFace {
    pub(super) gpr: u32,
    pub(super) component: u32,
    /// 1 or 0 as an integer, else 1.0 or -1.0.
    pub(super) integer: bool,
}

/// One-dimensional textures are views of two dimensions with a height of 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) enum Dimension {
    D1,
    D1Array,
    D2,
    D2Array,
    D3,
    Cube,
    CubeArray,
}

impl Dimension {
    fn is_cube(self) -> bool {
        matches!(self, Self::Cube | Self::CubeArray)
    }

    fn is_array(self) -> bool {
        matches!(self, Self::D1Array | Self::D2Array | Self::CubeArray)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) enum TextureKind {
    Float,
    /// Needed for comparisons by the sampler, see `texture_uses`.
    Depth,
    Uint,
    Sint,
}

/// A bound texture. Units the programs do not use are ignored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) struct Texture {
    pub(super) unit: u32,
    pub(super) dimension: Dimension,
    pub(super) kind: TextureKind,
    /// Component of the texture (0 to 3), 0 (4) or 1 (5) for each component read.
    pub(super) swizzle: [u8; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) enum Compare {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

impl Compare {
    /// `None` for constant results.
    fn operator(self) -> Option<&'static str> {
        Some(match self {
            Self::Never | Self::Always => return None,
            Self::Less => "<",
            Self::Equal => "==",
            Self::LessEqual => "<=",
            Self::Greater => ">",
            Self::NotEqual => "!=",
            Self::GreaterEqual => ">=",
        })
    }

    fn text(self, a: &str, b: &str) -> String {
        match self.operator() {
            Some(operator) => format!("({a} {operator} {b})"),
            None => format!("{}", self == Self::Always),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum OutputPrimitive {
    Points,
    LineStrip,
    TriangleStrip,
}

/// Sizes for `translate_geometry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Geometry {
    /// Vertices of an input primitive, 1 to 6.
    pub(super) input_vertices: u32,
    /// 32-bit words the export program writes for a vertex.
    pub(super) input_words: u32,
    /// SQ_GS_VERT_ITEMSIZE, in words.
    pub(super) output_words: u32,
    /// The most vertices of one invocation.
    pub(super) max_vertices: u32,
    pub(super) output: OutputPrimitive,
}

impl Geometry {
    /// Vertices the renderer draws for each input primitive. The topology is a list.
    pub(super) fn vertices(&self) -> u32 {
        match self.output {
            OutputPrimitive::Points => self.max_vertices,
            OutputPrimitive::LineStrip => self.max_vertices.saturating_sub(1) * 2,
            OutputPrimitive::TriangleStrip => self.max_vertices.saturating_sub(2) * 3,
        }
    }
}

/// All state that changes the program text.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) struct Setup {
    pub(super) attributes: Vec<Attribute>,
    pub(super) inputs: Vec<Input>,
    /// Register that gets the position of the fragment.
    pub(super) position: Option<u32>,
    pub(super) front_face: Option<FrontFace>,
    /// Of the vertex and the fragment stage.
    pub(super) textures: [Vec<Texture>; 2],
    pub(super) colors: [Number; 8],
    /// Keeps fragments whose alpha of color 0 compares with the reference.
    pub(super) alpha_test: Option<Compare>,
    /// More color targets that get color 0, one bit each.
    pub(super) multiwrite: u32,
    /// Number of registers by stage, 0 if not known. Only for programs that select them
    /// by index, where less registers make the program faster.
    pub(super) registers: [u32; 2],
    /// PA_CL_VS_OUT_CNTL. The point size and the clip distances are used.
    pub(super) output_control: u32,
    /// The device has the feature CLIP_DISTANCES.
    pub(super) clip_distances: bool,
    /// DB_SHADER_CONTROL. Without it a depth export is only the depth.
    pub(super) depth_control: Option<u32>,
    /// CB_SHADER_MASK, four bits for the components of each target. An export instruction
    /// has the index of an export, 0 to 7, SQ_PGM_EXPORTS_PS their number. According to the
    /// guide for the next family, 8.1.1, a program with N exports has N fields here that
    /// are not zero, and these can be any. So export n is taken for the n-th such field.
    /// The manuals do not say that in so many words, but if the index were the number of the
    /// target, skies and glow of two titles would be wrong. A component without its bit
    /// becomes 0, or 1 for alpha. Without this value the index is the number of the target.
    /// https://www.x.org/docs/AMD/old/evergreen_cayman_programming_guide.pdf
    pub(super) color_mask: Option<u32>,
    /// Draws each point as two triangles. Each vertex has to be there four times, one for
    /// each corner in the order of a strip. `Draw::point` gives the size.
    pub(super) points: bool,
    /// Draws each rectangle of three vertices as a triangle strip of four and one instance.
    /// The attributes advance by instance. Those of the second and the third vertex are
    /// `locations` and twice as many locations behind those of the first.
    pub(super) rectangles: bool,
    /// Comparison of the samplers by stage, for textures of kind `Float` that are
    /// compared. The default is `LessEqual`.
    pub(super) comparisons: [Vec<(u32, Compare)>; 2],
    /// Bias of the samplers for the level of detail in 1/64 by stage, if it is not 0.
    /// Samplers of the host have none.
    pub(super) lod_bias: [Vec<(u32, i32)>; 2],
    /// 0 times infinity is 0 also where infinity is not expected.
    pub(super) exact: bool,
}
/// Number of attribute locations for one vertex.
pub(super) fn locations(attributes: &[Attribute]) -> u32 {
    attributes.iter().map(|a| a.location + 1).max().unwrap_or(0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum BindingKind {
    Texture,
    Sampler,
    Comparison,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct Binding {
    pub(super) fragment: bool,
    pub(super) kind: BindingKind,
    pub(super) unit: u32,
}

impl Binding {
    pub(super) fn group(self) -> u32 {
        if self.fragment { 1 } else { 2 }
    }

    pub(super) fn binding(self) -> u32 {
        self.unit + 32 * self.kind as u32
    }

    fn name(self) -> String {
        let stage = if self.fragment { "f" } else { "v" };
        let kind = ["texture", "sampler", "comparison"][self.kind as usize];
        format!("{stage}_{kind}{}", self.unit)
    }
}

/// A module with the entry points `vertex` and `fragment`.
///
/// Group 0 has the uniform buffer `Draw` at binding 0 and at binding 1 a read-only storage
/// buffer with vectors of 32-bit words, in the byte order of the host. Textures and
/// samplers are in group 1 for fragments and 2 for vertices.
///
/// With a geometry program there are no vertex buffers. From `Draw::first_vertex` on the
/// constants have `inputs` vectors for each vertex of the input primitives in order:
/// the vertex number and the instance number, then the attributes in the order of the
/// setup, converted to 32 bits per component. The draw has `geometry_vertices` vertices
/// for each primitive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Program {
    pub(super) wgsl: String,
    pub(super) bindings: Vec<Binding>,
    /// Uniform blocks in use by stage, one bit each. Bit 16 are the uniform registers.
    pub(super) blocks: [u32; 2],
    /// The same of the geometry program.
    pub(super) geometry_blocks: u32,
    /// Color targets the fragment program writes, one bit each.
    pub(super) colors: u32,
    pub(super) depth: bool,
    /// The fragment program writes a sample mask.
    pub(super) sample_mask: bool,
    /// The fragment program exports a stencil reference, which is ignored.
    pub(super) stencil: bool,
    /// Position exports that are ignored: 1 is point size, layer and viewport, 2 and 3 are
    /// clip distances.
    pub(super) unused_positions: u32,
    /// The device needs the feature CLIP_DISTANCES.
    pub(super) clip_distances: bool,
    /// Texture units without a texture in the setup, by stage. They read as 0.
    pub(super) missing_textures: [u32; 2],
    /// The vertex program also writes to these stream buffers, see `translate_stream`.
    pub(super) streams: u32,
    pub(super) inputs: u32,
    pub(super) geometry_vertices: u32,
}

/// A module with the compute entry point `stream`, which runs a vertex program for its
/// stream output.
///
/// Group 0 has `Draw` and the constants as in `Program`, at binding 2 the inputs as with a
/// geometry program, at binding 3 the uniform buffer `Stream` and from binding 4 on the
/// stream buffers in `buffers`, storage buffers with words in the byte order of the host.
/// `Stream::groups` tells the number of workgroups.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct StreamProgram {
    pub(super) wgsl: String,
    pub(super) bindings: Vec<Binding>,
    pub(super) blocks: u32,
    /// One bit for each stream buffer.
    pub(super) buffers: u32,
    pub(super) inputs: u32,
}

/// Uniform buffer of a `StreamProgram`. All sizes are in 32-bit words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stream {
    /// Where the first vertex goes.
    pub(super) offsets: [u32; 4],
    pub(super) strides: [u32; 4],
    /// End of each buffer. Vertices that do not fit are not written.
    pub(super) ends: [u32; 4],
    pub(super) vertices: u32,
}

impl Stream {
    pub(super) const SIZE: usize = 64;

    pub(super) fn bytes(&self) -> Vec<u8> {
        [
            self.offsets,
            self.strides,
            self.ends,
            [self.vertices, 0, 0, 0],
        ]
        .into_iter()
        .flatten()
        .flat_map(u32::to_ne_bytes)
        .collect()
    }

    pub(super) fn groups(&self) -> u32 {
        self.vertices.div_ceil(64)
    }
}

/// Contents of the uniform buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Draw {
    /// First vector and number of vectors in the storage buffer, by stage and block.
    /// Reads behind the end give 0.
    pub(super) ranges: [[[u32; 2]; 17]; 2],
    /// SQ_LOOP_CONST by stage.
    pub(super) loops: [[u32; 32]; 2],
    /// SQ_BOOL_CONST by stage.
    pub(super) booleans: [u32; 2],
    /// The final position is `position * scale + offset * position.w`.
    pub(super) scale: [f32; 4],
    pub(super) offset: [f32; 4],
    pub(super) alpha_reference: f32,
    /// Of `Setup::points`: width and height of a pixel in units of the final position
    /// (two by the size of the viewport), the size in pixels without an export, and the
    /// largest size.
    pub(super) point: [f32; 4],
    /// Of the geometry program.
    pub(super) geometry_ranges: [[u32; 2]; 17],
    pub(super) geometry_loops: [u32; 32],
    pub(super) geometry_booleans: u32,
    /// Pixels of the console for each pixel of the target.
    pub(super) pixel: f32,
    /// Vertex number of the first vertex in the buffers.
    pub(super) first_vertex: u32,
}

impl Default for Draw {
    fn default() -> Self {
        Self {
            ranges: [[[0; 2]; 17]; 2],
            loops: [[0; 32]; 2],
            booleans: [0; 2],
            scale: [1.0; 4],
            offset: [0.0; 4],
            alpha_reference: 0.0,
            point: [0.0, 0.0, 1.0, 8192.0],
            geometry_ranges: [[0; 2]; 17],
            geometry_loops: [0; 32],
            geometry_booleans: 0,
            pixel: 1.0,
            first_vertex: 0,
        }
    }
}

impl Draw {
    pub(super) const SIZE: usize = 864;

    pub(super) fn bytes(&self) -> Vec<u8> {
        self.words().flat_map(u32::to_ne_bytes).collect()
    }

    pub(super) fn words(&self) -> impl Iterator<Item = u32> {
        let ranges = self.ranges.iter().flatten().flatten().copied();
        let loops = self.loops.iter().flatten().copied();
        let floats = self.scale.iter().chain(&self.offset).map(|f| f.to_bits());
        let last = [self.alpha_reference.to_bits(), self.pixel.to_bits()];
        ranges
            .chain(loops)
            .chain(floats)
            .chain(self.booleans)
            .chain(last)
            .chain(self.point.map(f32::to_bits))
            .chain(self.geometry_ranges.iter().flatten().copied())
            .chain([self.geometry_booleans, self.first_vertex])
            .chain(self.geometry_loops)
    }
}

/// Inputs from the words of SPI_PS_INPUT_CNTL and SPI_VS_OUT_ID. `parameters` is the number
/// of vectors the vertex program exports.
pub(super) fn link(input_control: &[u32], out_ids: &[u32], parameters: u32) -> Vec<Input> {
    let semantic = |parameter: u32| {
        let word = out_ids.get(parameter as usize / 4)?;
        Some(word >> (8 * (parameter % 4)) & 0xff)
    };
    input_control
        .iter()
        .enumerate()
        .map(|(gpr, &word)| Input {
            gpr: gpr as u32,
            parameter: (0..parameters).find(|&p| semantic(p) == Some(word & 0xff)),
            default: word >> 8 & 3,
            interpolation: match (word >> 10 & 1, word >> 12 & 1) {
                (1, _) => Interpolation::Flat,
                (_, 1) => Interpolation::Linear,
                _ => Interpolation::Perspective,
            },
            centroid: word >> 11 & 1 != 0,
            sprite: word >> 17 & 1 != 0,
        })
        .collect()
}

/// What a program does with a texture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TextureUse {
    pub(super) unit: u32,
    pub(super) sampler: u32,
    /// Compared with a reference. The texture should have the kind `Depth`.
    pub(super) compared: bool,
    /// Read without a sampler.
    pub(super) loaded: bool,
}

/// The textures of a program in the order of their use, without repetition.
pub(super) fn texture_uses(shader: &Shader) -> Vec<TextureUse> {
    let mut uses = vec![];
    for flow in &shader.flow {
        let FlowOp::Fetch(fetches) = &flow.op else {
            continue;
        };
        for fetch in fetches {
            if let Fetch::Texture(fetch) = fetch
                && reads_texture(fetch.op)
            {
                let new = TextureUse {
                    unit: fetch.texture,
                    sampler: fetch.sampler,
                    compared: fetch.op as u32 >= TextureOp::SampleC as u32,
                    loaded: matches!(fetch.op, TextureOp::Load | TextureOp::GetInfo),
                };
                if !uses.contains(&new) {
                    uses.push(new);
                }
            }
        }
    }
    uses
}

fn reads_texture(op: TextureOp) -> bool {
    use TextureOp::*;
    !matches!(
        op,
        GetSampleCount
            | GetGradientsH
            | GetGradientsV
            | KeepGradients
            | SetGradientsH
            | SetGradientsV
            | Pass
            | SetCubeIndex
    )
}

/// Translates the programs of a draw. Errors name the stage and the address.
pub(super) fn translate(
    vertex: &Shader,
    fragment: &Shader,
    setup: &Setup,
) -> Result<Program, String> {
    let fragment = fragment_stage(fragment, setup)?;
    let links = links(setup, &fragment);
    let vertex = Stage::translate(vertex, setup, Role::Vertex, None, Some(&links))
        .map_err(|e| format!("vertex shader {e}"))?;
    let read = |a: &&Attribute| vertex.registers.reads(a.gpr) != 0;
    let mut body = String::from(if setup.rectangles {
        "fn corner(vertex_number: u32, instance_number: u32"
    } else {
        "@vertex fn vertex(@builtin(vertex_index) vertex_number: u32, \
         @builtin(instance_index) instance_number: u32"
    });
    for a in setup.attributes.iter().filter(read) {
        let (location, kind) = (a.location, a.kind.vector());
        let place = if setup.rectangles {
            String::new()
        } else {
            format!("@location({location}) ")
        };
        let _ = write!(body, ", {place}attribute{location}: {kind}");
    }
    body += ") -> Output {\n";
    body += &vertex.variables();
    // Four vertices belong to a point.
    body += &if setup.points {
        vertex.numbers(
            "((vertex_number >> 2u) + draw.geometry_ranges[8].w)",
            "instance_number",
        )
    } else {
        vertex.numbers(
            "(vertex_number + draw.geometry_ranges[8].w)",
            "instance_number",
        )
    };
    body += &vertex.text;
    body += &vertex.outputs(&links);
    body += "}\n";
    if setup.rectangles {
        let read = setup.attributes.iter().filter(read);
        body += &rectangle(
            read.collect(),
            locations(&setup.attributes),
            &links,
            &vertex,
        );
    }
    Ok(assemble(&[&vertex], &fragment, &links, body, setup, None)?)
}

/// The entry point for `Setup::rectangles`. The hardware gets three corners. The fourth is
/// opposite to the one with the right angle, and all outputs continue in the plane.
fn rectangle(read: Vec<&Attribute>, step: u32, links: &[Input], vertex: &Stage) -> String {
    let mut out = String::from(
        "@vertex fn vertex(@builtin(vertex_index) number: u32, \
         @builtin(instance_index) rectangle: u32",
    );
    for i in 0..3 {
        for a in &read {
            let (location, kind) = (a.location + i * step, a.kind.vector());
            let _ = write!(out, ", @location({location}) attribute{location}: {kind}");
        }
    }
    out += ") -> Output {\nvar corners: array<Output, 3>;\n";
    for i in 0..3 {
        let _ = write!(out, "corners[{i}] = corner(3u * rectangle + {i}u, 0u");
        for a in &read {
            let _ = write!(out, ", attribute{}", a.location + i * step);
        }
        out += ");\n";
    }
    out += "var places: array<vec2<f32>, 3>;\nvar right = 0u;\nvar least = 2.0;\n\
            for (var i = 0u; i < 3u; i++) {\n\
            places[i] = corners[i].position.xy / corners[i].position.w;\n}\n\
            for (var i = 0u; i < 3u; i++) {\n\
            let a = places[(i + 1u) % 3u] - places[i];\n\
            let b = places[(i + 2u) % 3u] - places[i];\n\
            let size = length(a) * length(b);\n\
            let angle = select(2.0, abs(dot(a, b)) / size, size > 0.0);\n\
            if angle < least {\nleast = angle;\nright = i;\n}\n}\n\
            if number < 3u {\nvar output = corners[(right + number) % 3u];\n";
    let flat = |input: &Input| input.interpolation == Interpolation::Flat;
    for (i, _) in links.iter().enumerate().filter(|(_, input)| flat(input)) {
        let _ = writeln!(out, "output.value{i} = corners[0].value{i};");
    }
    out += "return output;\n}\nlet a = corners[right];\nlet b = corners[(right + 1u) % 3u];\n\
            let c = corners[(right + 2u) % 3u];\nvar output = corners[0];\n\
            output.position = b.position + c.position - a.position;\n";
    for (i, _) in links.iter().enumerate().filter(|(_, input)| !flat(input)) {
        let _ = writeln!(
            out,
            "output.value{i} = b.value{i} + c.value{i} - a.value{i};"
        );
    }
    let clip = vertex.clip_distances();
    for i in (0..8).filter(|i| clip >> i & 1 != 0) {
        let _ = writeln!(
            out,
            "output.clip[{i}] = b.clip[{i}] + c.clip[{i}] - a.clip[{i}];"
        );
    }
    out + "return output;\n}\n"
}

/// Translates a draw with a geometry program. `export` is the vertex program, which writes
/// to a ring for the geometry program. `copy` moves the vertices from the ring of that to
/// the position and the parameters.
///
/// The programs run again for each vertex that is drawn, so that small outputs are best.
pub(super) fn translate_geometry(
    export: &Shader,
    geometry: &Shader,
    copy: &Shader,
    fragment: &Shader,
    sizes: &Geometry,
    setup: &Setup,
) -> Result<Program, String> {
    let (n, max) = (sizes.input_vertices, sizes.max_vertices);
    let (input, output) = (sizes.input_words, sizes.output_words);
    if !(1..=6).contains(&n) || !(1..=1024).contains(&max) || sizes.vertices() == 0 {
        return Err(format!("geometry program with {n} to {max} vertices"));
    }
    if input > 1024 || output > 1024 || max * output > 1 << 14 || input * output == 0 {
        return Err(format!("ring items of {input} and {output} words"));
    }
    let fragment = fragment_stage(fragment, setup)?;
    let links = links(setup, &fragment);
    let stage = |shader, role, links, name: &str| {
        Stage::translate(shader, setup, role, Some(sizes), links)
            .map_err(|e| format!("{name} shader {e}"))
    };
    let export = stage(export, Role::Export, None, "vertex")?;
    let geometry = stage(geometry, Role::Geometry, None, "geometry")?;
    let copy = stage(copy, Role::Copy, Some(&links), "copy")?;

    let mut body = format!(
        "var<private> export_ring: array<u32, {}>;\n\
         var<private> vertex_ring: array<u32, {}>;\n\
         var<private> strips: array<u32, {max}>;\n\
         var<private> strip: u32;\nvar<private> emitted: u32;\n",
        n * input,
        max * output
    );
    body += "fn export_program(at: u32, item: u32) {\n";
    body += &export.variables();
    body += &export.numbers("constants[at].x", "constants[at].y");
    body += &export.text;
    body += "}\nfn geometry_program(primitive: u32) {\n";
    body += &geometry.variables();
    // Offsets of the vertices in the ring of the export program.
    for (i, (gpr, component)) in [(0, 0), (0, 1), (0, 3), (1, 0), (1, 1), (1, 2)]
        .into_iter()
        .take(n as usize)
        .enumerate()
    {
        body += &geometry.initial(gpr, component, &Val::word(i as u32 * input));
    }
    body += &geometry.initial(0, 2, &Val::new(Kind::Uint, "primitive".into()));
    body += &geometry.text;
    let per = sizes.vertices();
    let _ = write!(
        body,
        "}}\n@vertex fn vertex(@builtin(vertex_index) number: u32) -> Output {{\n\
         let primitive = number / {per}u;\nlet corner = number % {per}u;\n"
    );
    let vectors = 1 + setup.attributes.len() as u32;
    for i in 0..n {
        let _ = writeln!(
            body,
            "export_program(draw.geometry_ranges[8].w + (primitive * {n}u + {i}u) * {vectors}u, {}u);",
            i * input
        );
    }
    body += "geometry_program(primitive);\n";
    body += match sizes.output {
        OutputPrimitive::Points => "let slot = corner;\nlet last = slot;\nlet first = slot;\n",
        OutputPrimitive::LineStrip => {
            "let first = corner / 2u;\nlet last = first + 1u;\nlet slot = first + corner % 2u;\n"
        }
        // Every other triangle of a strip is turned over.
        OutputPrimitive::TriangleStrip => {
            "let first = corner / 3u;\nlet last = first + 2u;\nvar slot = first + corner % 3u;\n\
             if ((first - strips[first]) & 1u) == 1u && slot != first {\n\
             slot = first + 3u - corner % 3u;\n}\n"
        }
    };
    // A strip is known by its first vertex.
    body += "if last >= emitted || strips[first] != strips[last] {\nvar output: Output;\n\
             output.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);\nreturn output;\n}\n";
    body += &copy.variables();
    body += &copy.initial(0, 0, &Val::new(Kind::Uint, format!("(slot * {output}u)")));
    body += &copy.text;
    body += &copy.outputs(&links);
    body += "}\n";
    let stages = [&export, &geometry, &copy];
    let mut program = assemble(&stages, &fragment, &links, body, setup, Some(sizes))?;
    program.inputs = vectors;
    program.geometry_vertices = per;
    Ok(program)
}

/// Translates a vertex program for its stream output alone.
pub(super) fn translate_stream(vertex: &Shader, setup: &Setup) -> Result<StreamProgram, String> {
    let stage = Stage::translate(vertex, setup, Role::Stream, None, None)
        .map_err(|e| format!("vertex shader {e}"))?;
    let mut out = String::from(
        "struct Stream {\noffsets: vec4<u32>,\nstrides: vec4<u32>,\nends: vec4<u32>,\n\
            vertices: u32,\n}\n\
            @group(0) @binding(2) var<storage, read> inputs: array<vec4<u32>>;\n\
            @group(0) @binding(3) var<uniform> streams: Stream;\n",
    );
    for i in (0..4).filter(|i| stage.streams >> i & 1 != 0) {
        let _ = writeln!(
            out,
            "@group(0) @binding({}) var<storage, read_write> stream{i}: array<u32>;",
            4 + i
        );
    }
    out += &declarations(&stage.bindings);
    let vectors = 1 + setup.attributes.len();
    let _ = write!(
        out,
        "@compute @workgroup_size(64) fn stream(@builtin(global_invocation_id) id: vec3<u32>) {{\n\
         let number = id.x;\nif number >= streams.vertices {{ return; }}\n\
         let at = number * {vectors}u;\n"
    );
    out += &stage.variables();
    out += &stage.numbers("inputs[at].x", "inputs[at].y");
    out += &stage.text;
    out += "}\n";
    Ok(StreamProgram {
        wgsl: prelude(&out) + &out,
        bindings: stage.bindings.keys().copied().collect(),
        blocks: stage.blocks[0],
        buffers: stage.streams,
        inputs: vectors as u32,
    })
}

fn fragment_stage<'a>(fragment: &'a Shader, setup: &'a Setup) -> Result<Stage<'a>, String> {
    if let Some(input) = setup.inputs.iter().find(|input| input.gpr >= REGISTERS) {
        return Err(format!("fragment input in register {}", input.gpr));
    }
    Stage::translate(fragment, setup, Role::Fragment, None, None)
        .map_err(|e| format!("fragment shader {e}"))
}

/// Inputs that come from the vertex program and that the fragment program reads.
fn links(setup: &Setup, fragment: &Stage) -> Vec<Input> {
    let inputs = setup.inputs.iter().enumerate().filter(|(i, input)| {
        let from_vertex = input.parameter.is_some() || input.sprite && setup.points;
        // The last value for a register counts.
        let replaced = setup.inputs[i + 1..].iter().any(|b| b.gpr == input.gpr);
        from_vertex && !replaced && fragment.registers.reads(input.gpr) != 0
    });
    inputs.map(|(_, &input)| input).collect()
}

fn declarations(bindings: &BTreeMap<Binding, String>) -> String {
    let mut out = String::new();
    for (binding, declaration) in bindings {
        let (group, slot) = (binding.group(), binding.binding());
        let name = binding.name();
        let _ = writeln!(
            out,
            "@group({group}) @binding({slot}) var {name}: {declaration};"
        );
    }
    out
}

fn assemble(
    stages: &[&Stage],
    fragment: &Stage,
    links: &[Input],
    vertex_text: String,
    setup: &Setup,
    geometry: Option<&Geometry>,
) -> Result<Program, String> {
    let last = stages[stages.len() - 1];
    let clip = last.clip_distances();
    let mut out = String::with_capacity(vertex_text.len() + fragment.text.len() + 4096);
    let mut bindings = fragment.bindings.clone();
    let mut blocks = fragment.blocks;
    let mut missing = [0, fragment.missing];
    for stage in stages {
        bindings.extend(stage.bindings.iter().map(|(b, text)| (*b, text.clone())));
        missing[0] |= stage.missing;
        for (all, new) in blocks.iter_mut().zip(stage.blocks) {
            *all |= new;
        }
    }
    out += &declarations(&bindings);
    let mut link = String::from("@invariant @builtin(position) position: vec4<f32>,\n");
    for (i, input) in links.iter().enumerate() {
        let kind = match input.interpolation {
            Interpolation::Perspective => "perspective",
            Interpolation::Linear => "linear",
            Interpolation::Flat => "flat",
        };
        let flat = input.interpolation == Interpolation::Flat;
        let sampling = if input.centroid && !flat {
            ", centroid"
        } else {
            ""
        };
        let vector = if flat { "vec4<u32>" } else { "vec4<f32>" };
        let _ = writeln!(
            link,
            "@location({i}) @interpolate({kind}{sampling}) value{i}: {vector},"
        );
    }
    let _ = write!(out, "struct Link {{\n{link}}}\n");
    if clip != 0 {
        let count = 32 - clip.leading_zeros();
        let _ = write!(
            out,
            "struct Output {{\n@builtin(clip_distances) clip: array<f32, {count}>,\n{link}}}\n"
        );
    } else {
        out += "alias Output = Link;\n";
    }
    out += &vertex_text;
    let outputs = fragment_entry(&mut out, fragment, links, setup)?;
    let mut unused = last.positions & !1;
    if clip != 0 {
        unused &= !(2 << 1 | 2 << 2);
    }
    if setup.points {
        unused &= !2;
    }
    let mut wgsl = String::new();
    if clip != 0 {
        wgsl += "enable clip_distances;\n";
    }
    wgsl += &prelude(&out);
    wgsl += &out;
    Ok(Program {
        wgsl,
        bindings: bindings.into_keys().collect(),
        blocks: [blocks[0], blocks[1]],
        geometry_blocks: blocks[2],
        colors: outputs.colors,
        depth: outputs.depth,
        sample_mask: outputs.mask,
        stencil: outputs.stencil,
        unused_positions: unused,
        clip_distances: clip != 0,
        missing_textures: missing,
        streams: last.streams,
        inputs: 0,
        geometry_vertices: geometry.map_or(0, Geometry::vertices),
    })
}

struct Outputs {
    colors: u32,
    depth: bool,
    mask: bool,
    stencil: bool,
}

fn fragment_entry(
    out: &mut String,
    stage: &Stage,
    links: &[Input],
    setup: &Setup,
) -> Result<Outputs, String> {
    let exports = |bit: u32| setup.depth_control.is_some_and(|word| word >> bit & 1 != 0);
    // Targets that get color 0 without an own mask have that of color 0.
    let mask = |i: u32| {
        let all = setup.color_mask.unwrap_or(u32::MAX);
        match all >> (4 * i) & 15 {
            0 if setup.multiwrite >> i & 1 != 0 => all & 15,
            mask => mask,
        }
    };
    let written = match stage.colors & 1 {
        0 => stage.colors,
        _ => stage.colors | setup.multiwrite & 0xff,
    };
    let outputs = Outputs {
        colors: (0..8)
            .filter(|&i| mask(i) != 0)
            .fold(0, |all, i| all | written & 1 << i),
        depth: stage.depth && setup.depth_control.is_none_or(|word| word & 1 != 0),
        mask: stage.depth && exports(8),
        stencil: stage.depth && exports(1),
    };
    let any = outputs.colors != 0 || outputs.depth || outputs.mask;
    let targets = (0..8).filter(|i| outputs.colors >> i & 1 != 0);
    if any {
        *out += "struct Colors {\n";
        for i in targets.clone() {
            let kind = setup.colors[i as usize].vector();
            let _ = writeln!(out, "@location({i}) color{i}: {kind},");
        }
        if outputs.depth {
            *out += "@builtin(frag_depth) depth: f32,\n";
        }
        if outputs.mask {
            *out += "@builtin(sample_mask) mask: u32,\n";
        }
        *out += "}\n";
    }
    *out += "@fragment fn fragment(link: Link, @builtin(front_facing) front: bool)";
    *out += if any { " -> Colors {\n" } else { " {\n" };
    *out += &stage.variables();
    for input in &setup.inputs {
        let link = links.iter().position(|link| link.gpr == input.gpr);
        for (component, name) in COMPONENTS.iter().enumerate() {
            let value = match link {
                Some(i) if links[i].interpolation == Interpolation::Flat => {
                    Val::new(Kind::Uint, format!("link.value{i}.{name}"))
                }
                Some(i) => Val::new(Kind::Float, format!("link.value{i}.{name}")),
                None => {
                    let one = if component < 3 { 2 } else { 1 };
                    Val::float(f32::from(u8::from(input.default & one != 0)))
                }
            };
            *out += &stage.initial(input.gpr, component as u32, &value);
        }
    }
    // Position and front face replace interpolated values.
    if let Some(gpr) = setup.position {
        for (component, name) in COMPONENTS.iter().enumerate() {
            let scale = if component < 2 { " * draw.pixel" } else { "" };
            let value = Val::new(Kind::Float, format!("(link.position.{name}{scale})"));
            *out += &stage.initial(gpr, component as u32, &value);
        }
    }
    if let Some(face) = setup.front_face {
        if face.component > 3 {
            return Err("invalid front face component".into());
        }
        let value = if face.integer {
            Val::new(Kind::Uint, "select(0u, 1u, front)".into())
        } else {
            Val::new(Kind::Float, "select(-1.0f, 1.0f, front)".into())
        };
        *out += &stage.initial(face.gpr, face.component, &value);
    }
    *out += &stage.text;
    let alpha = setup
        .alpha_test
        .filter(|_| stage.colors & 1 != 0 && setup.colors[0] == Number::Float);
    let alpha = match alpha {
        Some(Compare::Always) | None => None,
        Some(Compare::Never) => Some("true".to_owned()),
        Some(compare) => Some(format!(
            "!{}",
            compare.text("color0.w", "draw.alpha_reference")
        )),
    };
    let drop = match (stage.kills, alpha) {
        (true, Some(alpha)) => Some(format!("killed || {alpha}")),
        (true, None) => Some("killed".into()),
        (false, alpha) => alpha,
    };
    if let Some(drop) = drop {
        let _ = writeln!(out, "if {drop} {{ discard; }}");
    }
    if any {
        *out += "var colors: Colors;\n";
        for i in targets {
            let from = if stage.colors >> i & 1 != 0 { i } else { 0 };
            let (to, of) = (setup.colors[i as usize], setup.colors[from as usize]);
            let _ = match to {
                // Integers are kept as bits.
                Number::Float if of == Number::Float => {
                    writeln!(out, "colors.color{i} = color{from};")
                }
                Number::Uint if of != Number::Float => {
                    writeln!(out, "colors.color{i} = color{from};")
                }
                _ => writeln!(
                    out,
                    "colors.color{i} = bitcast<{}>(color{from});",
                    to.vector()
                ),
            };
            for (component, name) in COMPONENTS.iter().enumerate() {
                if mask(i) >> component & 1 == 0 {
                    let value = match (to, component) {
                        (Number::Float, 3) => "1.0",
                        (Number::Float, _) => "0.0",
                        (_, 3) => "1",
                        _ => "0",
                    };
                    let _ = writeln!(out, "colors.color{i}.{name} = {value};");
                }
            }
        }
        if outputs.depth {
            *out += "colors.depth = depth.x;\n";
        }
        if outputs.mask {
            *out += "colors.mask = bitcast<u32>(depth.z);\n";
        }
        *out += "return colors;\n";
    }
    *out += "}\n";
    Ok(outputs)
}

const COMPONENTS: [&str; 4] = ["x", "y", "z", "w"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Vertex,
    Fragment,
    /// A vertex program run for its stream output.
    Stream,
    /// A vertex program in front of a geometry program.
    Export,
    Geometry,
    /// Moves the results of a geometry program to the outputs.
    Copy,
}

impl Role {
    /// Index of the constants in `Draw`.
    fn constants(self) -> usize {
        match self {
            Self::Vertex | Self::Stream | Self::Export | Self::Copy => 0,
            Self::Fragment => 1,
            Self::Geometry => 2,
        }
    }
}

/// How an operation reads its operands and what it returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Float,
    Bits,
    /// Any of the two, unchanged.
    Copy,
}

fn result_class(op: AluOp) -> Class {
    match op as u32 {
        25 | 280..=286 => Class::Copy,
        12..=15 | 21..=24 | 48..=63 | 96 | 107 | 112..=121 => Class::Bits,
        _ => Class::Float,
    }
}

fn operand_class(op: AluOp, operand: usize) -> Class {
    match op as u32 {
        25 => Class::Copy,
        280..=282 if operand > 0 => Class::Copy,
        284..=286 if operand > 0 => Class::Copy,
        74..=79 if operand == 0 => Class::Float,
        24 | 30 | 31 | 48..=79 | 96 | 108 | 109 | 112..=120 | 284..=286 => Class::Bits,
        _ => Class::Float,
    }
}

/// Bits that are more likely an integer than a float.
fn looks_like_bits(bits: u32) -> bool {
    bits != 0 && matches!(bits >> 23 & 0xff, 0 | 0xff)
}

/// What all instructions together do with the registers.
struct Registers {
    /// They are selected by index.
    relative: bool,
    count: u32,
    read: [Mask; REGISTERS as usize],
    /// Components kept as integers.
    bits: [Mask; REGISTERS as usize],
    /// Components that may be infinite or not a number.
    wild: [Mask; REGISTERS as usize],
    /// The loop index is used.
    index: bool,
    kills: bool,
}

/// Type and range of a value.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Trait {
    bits: bool,
    wild: bool,
}

impl Registers {
    fn new(shader: &Shader, setup: &Setup, role: Role) -> Self {
        let mut all = Self {
            relative: false,
            count: REGISTERS,
            read: [0; REGISTERS as usize],
            bits: [0; REGISTERS as usize],
            wild: [0; REGISTERS as usize],
            index: false,
            kills: false,
        };
        // The numbers of the vertex, primitive and instance.
        all.bits[0] = match role {
            Role::Fragment => 0,
            Role::Geometry => 0b1111,
            _ => 0b1001,
        };
        match role {
            Role::Geometry => all.bits[1] = 0b0111,
            Role::Fragment => {
                if let Some(face) = setup.front_face
                    && face.integer
                    && face.component < 4
                    && face.gpr < REGISTERS
                {
                    all.bits[face.gpr as usize] |= 1 << face.component;
                }
            }
            _ => {
                for a in &setup.attributes {
                    if a.kind != Number::Float && a.gpr < REGISTERS {
                        all.bits[a.gpr as usize] = 0b1111;
                    }
                }
            }
        }
        for (i, flow) in shader.flow.iter().enumerate() {
            all.scan(&flow.op, setup, role, i);
        }
        if all.relative {
            // The array has one type.
            all.read = [0b1111; REGISTERS as usize];
            all.bits = [0b1111; REGISTERS as usize];
            all.wild = [0b1111; REGISTERS as usize];
            let declared = match role {
                Role::Vertex | Role::Stream | Role::Export => setup.registers[0],
                Role::Fragment => setup.registers[1],
                Role::Geometry | Role::Copy => 0,
            };
            if (1..=REGISTERS).contains(&declared) {
                all.count = declared.max(all.highest(shader) + 1).min(REGISTERS);
            }
            return all;
        }
        // Copies carry the type and range from register to register.
        for _ in 0..16 {
            let before = (all.bits, all.wild);
            for flow in &shader.flow {
                if let FlowOp::Alu { groups, .. } = &flow.op {
                    all.follow(groups);
                }
            }
            if before == (all.bits, all.wild) {
                return all;
            }
        }
        all.wild = [0b1111; REGISTERS as usize];
        all
    }

    fn reads(&self, gpr: u32) -> Mask {
        self.read.get(gpr as usize).copied().unwrap_or(0)
    }

    /// The highest register that an instruction names.
    fn highest(&self, shader: &Shader) -> u32 {
        let mut highest = 0;
        let mut see = |gpr: Gpr| highest = highest.max(gpr.index);
        for flow in &shader.flow {
            match &flow.op {
                FlowOp::Alu { groups, .. } => {
                    for alu in groups.iter().flatten() {
                        see(alu.gpr);
                        for source in &alu.sources {
                            if let Source::Gpr { gpr, .. } = source.source {
                                see(gpr);
                            }
                        }
                    }
                }
                FlowOp::Fetch(fetches) => {
                    for fetch in fetches {
                        match fetch {
                            Fetch::Texture(t) => {
                                see(t.source);
                                see(t.destination);
                            }
                            Fetch::Vertex(v) => {
                                see(v.source);
                                if let super::latte::Destination::Gpr(gpr) = v.destination {
                                    see(gpr);
                                }
                            }
                            Fetch::Memory(m) => see(Gpr {
                                index: m.destination.index + m.count,
                                relative: false,
                            }),
                        }
                    }
                }
                FlowOp::Export(e) => see(Gpr {
                    index: e.gpr.index + e.count,
                    relative: false,
                }),
                FlowOp::Memory(m) => see(Gpr {
                    index: m.gpr.index + m.count,
                    relative: false,
                }),
                FlowOp::Control(_) => {}
            }
        }
        highest
    }

    fn mark(table: &mut [Mask], gpr: Gpr, components: Mask) {
        if let Some(mask) = table.get_mut(gpr.index as usize) {
            *mask |= components;
        }
    }

    /// Reads, integers and relative access of one instruction.
    fn scan(&mut self, op: &FlowOp, setup: &Setup, role: Role, _address: usize) {
        let chosen = |select: &[Select; 4]| {
            let known = select.iter().filter(|s| (**s as u32) < 4);
            known.fold(0, |mask, s| mask | 1 << *s as u32)
        };
        let written = |select: &[Select; 4]| {
            let known = select.iter().enumerate();
            known.fold(0, |mask, (i, s)| mask | u8::from(*s != Select::Mask) << i)
        };
        match op {
            FlowOp::Alu { groups, .. } => {
                for alu in groups.iter().flatten() {
                    self.kills |= role == Role::Fragment && is_kill(alu.op);
                    let mut relative = alu.gpr.relative;
                    self.relative |= alu.gpr.relative;
                    for (i, operand) in alu.sources.iter().enumerate() {
                        match operand.source {
                            Source::Gpr { gpr, component } => {
                                self.relative |= gpr.relative;
                                relative |= gpr.relative;
                                Self::mark(&mut self.read, gpr, 1 << component);
                                if operand_class(alu.op, i) == Class::Bits {
                                    Self::mark(&mut self.bits, gpr, 1 << component);
                                }
                            }
                            Source::Block {
                                relative: r,
                                loop_line,
                                ..
                            } => {
                                relative |= r;
                                self.index |= loop_line;
                            }
                            Source::Uniform { relative: r, .. } => relative |= r,
                            Source::Value(_) | Source::Previous(_) => {}
                        }
                    }
                    self.index |= relative && alu.index == Index::Loop;
                }
            }
            FlowOp::Fetch(fetches) => {
                for fetch in fetches {
                    match fetch {
                        Fetch::Texture(t) => {
                            let relative = t.source.relative || t.destination.relative;
                            self.relative |= relative;
                            self.index |= relative;
                            let components = chosen(&t.source_select);
                            Self::mark(&mut self.read, t.source, components);
                            if matches!(t.op, TextureOp::Load | TextureOp::GetInfo) {
                                Self::mark(&mut self.bits, t.source, components);
                            }
                            let textures = &setup.textures[usize::from(role == Role::Fragment)];
                            let integer = textures.iter().any(|x| {
                                x.unit == t.texture
                                    && matches!(x.kind, TextureKind::Uint | TextureKind::Sint)
                            });
                            if t.op == TextureOp::GetInfo
                                || t.op == TextureOp::GetSampleCount
                                || integer && reads_texture(t.op)
                            {
                                let components = written(&t.select);
                                Self::mark(&mut self.bits, t.destination, components);
                            }
                        }
                        Fetch::Vertex(v) => {
                            self.relative |= v.source.relative;
                            self.index |= v.source.relative;
                            let component = 1 << v.source_component;
                            Self::mark(&mut self.read, v.source, component);
                            Self::mark(&mut self.bits, v.source, component);
                            if let super::latte::Destination::Gpr(gpr) = v.destination {
                                self.relative |= gpr.relative;
                                self.index |= gpr.relative;
                                let integer = v.format.as_ref().is_some_and(|f| {
                                    f.number == NumberFormat::Integer && !is_float(f.data)
                                });
                                // Words of a ring may be anything.
                                if integer || matches!(role, Role::Geometry | Role::Copy) {
                                    Self::mark(&mut self.bits, gpr, written(&v.select));
                                }
                            }
                        }
                        Fetch::Memory(m) => {
                            self.relative |= m.destination.relative;
                            self.index |= m.destination.relative;
                            if let Some((gpr, component)) = m.index {
                                self.relative |= gpr.relative;
                                self.index |= gpr.relative;
                                Self::mark(&mut self.read, gpr, 1 << component);
                                Self::mark(&mut self.bits, gpr, 1 << component);
                            }
                            for i in 0..m.count {
                                let gpr = Gpr {
                                    index: m.destination.index + i,
                                    relative: false,
                                };
                                Self::mark(&mut self.bits, gpr, written(&m.select));
                            }
                        }
                    }
                }
            }
            FlowOp::Export(e) => {
                self.relative |= e.gpr.relative;
                self.index |= e.gpr.relative;
                for i in 0..e.count {
                    let gpr = Gpr {
                        index: e.gpr.index + i,
                        relative: false,
                    };
                    Self::mark(&mut self.read, gpr, chosen(&e.select));
                }
            }
            FlowOp::Memory(m) => {
                self.relative |= m.gpr.relative;
                self.index |= m.gpr.relative || m.loop_index;
                for i in 0..m.count {
                    let gpr = Gpr {
                        index: m.gpr.index + i,
                        relative: false,
                    };
                    Self::mark(&mut self.read, gpr, m.mask as Mask);
                }
                if let Some(index) = m.index {
                    let gpr = Gpr {
                        index,
                        relative: false,
                    };
                    Self::mark(&mut self.read, gpr, 1);
                    Self::mark(&mut self.bits, gpr, 1);
                }
            }
            FlowOp::Control(control) => {
                self.kills |= role == Role::Fragment && control.op == ControlOp::Kill;
            }
        }
    }

    fn follow(&mut self, groups: &[Vec<Alu>]) {
        let mut previous = [Trait::default(); 5];
        for group in groups {
            let mut results = previous;
            for alu in group {
                let mut result = Trait::default();
                for (i, operand) in alu.sources.iter().enumerate() {
                    let of = match operand.source {
                        Source::Gpr { gpr, component } => {
                            let test = |table: &[Mask]| table[gpr.index as usize] >> component & 1;
                            Trait {
                                bits: test(&self.bits) != 0,
                                wild: test(&self.wild) != 0,
                            }
                        }
                        Source::Value(bits) => Trait {
                            bits: looks_like_bits(bits),
                            wild: bits >> 23 & 0xff == 0xff,
                        },
                        Source::Previous(unit) => previous[unit as usize],
                        Source::Block { .. } | Source::Uniform { .. } => Trait::default(),
                    };
                    match operand_class(alu.op, i) {
                        Class::Copy => {
                            result.bits |= of.bits;
                            result.wild |= of.wild;
                        }
                        Class::Float => result.wild |= of.wild,
                        Class::Bits => {}
                    }
                }
                result = result_trait(alu, result);
                results[alu.unit as usize] = result;
                if alu.write {
                    let mask = 1 << (alu.component & 3);
                    if result.bits {
                        Self::mark(&mut self.bits, alu.gpr, mask);
                    }
                    if result.wild {
                        Self::mark(&mut self.wild, alu.gpr, mask);
                    }
                }
            }
            if let Some(op) = group.iter().map(|alu| alu.op).find(|op| op.is_reduction()) {
                let all = group.iter().filter(|alu| alu.op == op);
                let wild = all.fold(false, |w, alu| w | results[alu.unit as usize].wild);
                for alu in group.iter().filter(|alu| alu.op == op) {
                    results[alu.unit as usize].wild = wild;
                    if wild && alu.write {
                        Self::mark(&mut self.wild, alu.gpr, 1 << (alu.component & 3));
                    }
                }
            }
            previous = results;
        }
    }
}

/// The result of an operation whose operands together are `of`.
fn result_trait(alu: &Alu, of: Trait) -> Trait {
    use AluOp::*;
    let bits = match result_class(alu.op) {
        Class::Float => false,
        Class::Bits => true,
        Class::Copy => of.bits,
    };
    let wild = match alu.op {
        RecipIeee | RecipSqrtIeee | LogIeee | SqrtIeee => true,
        RecipClamped | RecipFf | RecipSqrtClamped | RecipSqrtFf | LogClamped => false,
        IntToFloat | UintToFloat => false,
        op if comparison(op).is_some() && !is_push(op) => false,
        _ if result_class(alu.op) == Class::Bits => false,
        _ => of.wild,
    };
    let modified = alu.clamp || alu.scale != Scale::One;
    Trait {
        bits: bits && !modified,
        wild: wild && !alu.clamp,
    }
}

/// Condition for the results of an instruction. Without a predicate in the clause it is set.
fn predicated(alu: &Alu, predicate: Option<&str>) -> Option<String> {
    match (alu.predicate, predicate) {
        (None, _) | (Some(true), None) => None,
        (Some(false), None) => Some("false".into()),
        (Some(true), Some(name)) => Some(name.into()),
        (Some(false), Some(name)) => Some(format!("!{name}")),
    }
}

fn is_kill(op: AluOp) -> bool {
    matches!(op as u32, 44..=47 | 64..=65 | 70..=73)
}

/// Predicates that count levels in a register.
fn is_push(op: AluOp) -> bool {
    matches!(op as u32, 40..=43 | 74..=79)
}

fn is_predicate(op: AluOp) -> bool {
    matches!(op as u32, 30..=43 | 66..=69 | 74..=79)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Float,
    Uint,
    Sint,
}

/// An expression that needs no brackets.
#[derive(Clone, Debug)]
struct Val {
    kind: Kind,
    text: String,
    /// Known bits instead of the text.
    known: Option<u32>,
    wild: bool,
}

impl Val {
    fn new(kind: Kind, text: String) -> Self {
        Self {
            kind,
            text,
            known: None,
            wild: false,
        }
    }

    fn word(bits: u32) -> Self {
        Self {
            kind: Kind::Uint,
            text: String::new(),
            known: Some(bits),
            wild: bits >> 23 & 0xff == 0xff,
        }
    }

    fn float(value: f32) -> Self {
        Self::word(value.to_bits())
    }

    fn f(&self) -> String {
        match (self.known, self.kind) {
            (Some(bits), _) => {
                let value = f32::from_bits(bits);
                if looks_like_bits(bits) {
                    // Not allowed in a constant expression.
                    format!("raw({bits:#x}u)")
                } else if value.is_sign_negative() {
                    format!("({value:?}f)")
                } else {
                    format!("{value:?}f")
                }
            }
            (_, Kind::Float) => self.text.clone(),
            _ => format!("bitcast<f32>({})", self.text),
        }
    }

    fn u(&self) -> String {
        match (self.known, self.kind) {
            (Some(bits), _) if bits < 0x10000 => format!("{bits}u"),
            (Some(bits), _) => format!("{bits:#x}u"),
            (_, Kind::Uint) => self.text.clone(),
            _ => format!("bitcast<u32>({})", self.text),
        }
    }

    fn i(&self) -> String {
        match (self.known, self.kind) {
            (Some(0x8000_0000), _) => "bitcast<i32>(0x80000000u)".into(),
            (Some(bits), _) if (bits as i32) < 0 => format!("({}i)", bits as i32),
            (Some(bits), _) => format!("{bits}i"),
            (_, Kind::Sint) => self.text.clone(),
            _ => format!("bitcast<i32>({})", self.text),
        }
    }

    fn typed(&self, number: Number) -> String {
        match number {
            Number::Float => self.f(),
            Number::Uint => self.u(),
            Number::Sint => self.i(),
        }
    }

    fn absolute(self) -> Self {
        match (self.known, self.kind) {
            (Some(bits), _) => Self::word(bits & 0x7fff_ffff),
            (_, Kind::Float) => Self {
                text: format!("abs({})", self.text),
                ..self
            },
            _ => Self {
                text: format!("({} & 0x7fffffffu)", self.u()),
                kind: Kind::Uint,
                ..self
            },
        }
    }

    fn negated(self) -> Self {
        match (self.known, self.kind) {
            (Some(bits), _) => Self::word(bits ^ 0x8000_0000),
            (_, Kind::Float) => Self {
                text: format!("(-{})", self.text),
                ..self
            },
            _ => Self {
                text: format!("({} ^ 0x80000000u)", self.u()),
                kind: Kind::Uint,
                ..self
            },
        }
    }

    /// Hides a constant, as an expression of constants must not overflow.
    fn opaque(self) -> Self {
        match self.known {
            Some(bits) => Self {
                text: format!("word({bits:#x}u)"),
                known: None,
                ..self
            },
            None => self,
        }
    }

    /// For a finite value other than 0 the sum of products needs no care.
    fn is_plain_factor(&self) -> bool {
        self.known
            .is_some_and(|bits| matches!(bits >> 23 & 0xff, 1..=0xfe))
    }
}

/// A program that cannot be written with nested blocks.
const NOT_NESTED: &str = "not nested";

#[cfg(test)]
thread_local! {
    /// Lets a test write every program without nesting.
    static UNNESTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Targets of `continue` and `break`.
#[derive(Clone, Copy)]
struct Inner {
    end: Option<usize>,
    leave: Option<usize>,
}

/// A value for a register that is written after all reads of the group.
struct RegisterWrite {
    gpr: Gpr,
    index: Index,
    component: u32,
    value: Val,
}

struct Stage<'a> {
    shader: &'a Shader,
    setup: &'a Setup,
    role: Role,
    sizes: Option<&'a Geometry>,
    links: Option<&'a [Input]>,
    graph: Graph,
    registers: Registers,
    text: String,
    address: u32,
    /// Nodes that may still be written.
    budget: usize,
    /// Registers in the text.
    used: [Mask; REGISTERS as usize],
    parameters: u32,
    bindings: BTreeMap<Binding, String>,
    /// By `Role::constants`.
    blocks: [u32; 3],
    colors: u32,
    positions: u32,
    depth: bool,
    kills: bool,
    missing: u32,
    streams: u32,
    /// Loops in the text by their first node.
    loops: Vec<usize>,
    gradients: bool,
    cube_index: bool,
    /// Vectors of the scratch and the reduction buffer.
    memory: [u32; 2],
    names: u32,
    /// Vectors of constants with a name in the current block.
    constants: Vec<((usize, u32), u32)>,
    /// Condition for effects when code runs for all pixels.
    guard: Option<String>,
    // State within an ALU clause.
    previous: [Option<Val>; 5],
    predicate: Option<String>,
    mask: Option<String>,
    offsets: [Option<String>; 4],
    gpr_offset: Option<String>,
}

macro_rules! line {
    ($stage:expr, $($text:tt)*) => {{
        let _ = writeln!($stage.text, $($text)*);
    }};
}

impl<'a> Stage<'a> {
    fn translate(
        shader: &'a Shader,
        setup: &'a Setup,
        role: Role,
        sizes: Option<&'a Geometry>,
        links: Option<&'a [Input]>,
    ) -> Result<Self, String> {
        let graph = graph::build(shader, role == Role::Fragment)?;
        let registers = Registers::new(shader, setup, role);
        let mut stage = Self {
            shader,
            setup,
            role,
            sizes,
            links,
            kills: registers.kills,
            graph,
            registers,
            text: String::with_capacity(16 << 10),
            address: 0,
            budget: 0,
            used: [0; REGISTERS as usize],
            parameters: 0,
            bindings: BTreeMap::new(),
            blocks: [0; 3],
            colors: 0,
            positions: 0,
            depth: false,
            missing: 0,
            streams: 0,
            loops: vec![],
            gradients: false,
            cube_index: false,
            memory: [0; 2],
            names: 0,
            constants: vec![],
            guard: None,
            previous: Default::default(),
            predicate: None,
            mask: None,
            offsets: Default::default(),
            gpr_offset: None,
        };
        stage.budget = stage.graph.nodes.len() * 3 + 64;
        let mut result = stage.region(stage.graph.entry, None, None, 0);
        #[cfg(test)]
        if UNNESTED.get() {
            result = Err(NOT_NESTED.into());
        }
        if result.as_ref().is_err_and(|e| e == NOT_NESTED) {
            stage.text.clear();
            stage.loops.clear();
            stage.constants.clear();
            stage.guard = None;
            result = stage.machine();
        }
        result.map_err(|e| format!("address {}: {e}", stage.address))?;
        Ok(stage)
    }

    fn name(&mut self) -> u32 {
        self.names += 1;
        self.names
    }

    fn fragment(&self) -> bool {
        self.role == Role::Fragment
    }

    // Declarations and values around the text.

    fn variables(&self) -> String {
        let mut out = String::new();
        for slot in 0..3 {
            for block in (0..17).filter(|block| self.blocks[slot] >> block & 1 != 0) {
                let at = slot * 17 + block;
                let part = if at % 2 == 0 { "xy" } else { "zw" };
                let _ = match slot {
                    2 => writeln!(
                        out,
                        "let b{at} = draw.geometry_ranges[{}].{};",
                        block / 2,
                        if block % 2 == 0 { "xy" } else { "zw" }
                    ),
                    _ => writeln!(out, "let b{at} = draw.ranges[{}].{part};", at / 2),
                };
            }
        }
        if self.registers.relative {
            let _ = writeln!(out, "var r: array<vec4<u32>, {}>;", self.registers.count);
        } else {
            for (gpr, mask) in self.used.iter().enumerate() {
                for (i, component) in COMPONENTS.iter().enumerate() {
                    if mask >> i & 1 != 0 {
                        let bits = self.registers.bits[gpr] >> i & 1 != 0;
                        let kind = if bits { "u32" } else { "f32" };
                        let _ = writeln!(out, "var r{gpr}{component}: {kind};");
                    }
                }
            }
        }
        if self.registers.index {
            out += "var index: i32;\n";
        }
        for id in &self.loops {
            let _ = writeln!(
                out,
                "var outer{id}: i32;\nvar step{id}: i32;\nvar rounds{id}: u32;\nvar round{id}: u32;"
            );
        }
        if self.gradients {
            out += "var gradient_h: vec4<f32>;\nvar gradient_v: vec4<f32>;\n";
        }
        if self.cube_index {
            out += "var cube_index: f32;\n";
        }
        for (name, size) in ["scratch", "reduction"].iter().zip(self.memory) {
            if size != 0 {
                let _ = writeln!(out, "var {name}: array<vec4<u32>, {size}>;");
            }
        }
        if self.fragment() {
            if self.kills {
                out += "var killed = false;\n";
            }
            if self.depth {
                out += "var depth: vec4<f32>;\n";
            }
            for i in (0..8).filter(|i| self.colors >> i & 1 != 0) {
                let kind = match self.setup.colors[i as usize] {
                    Number::Float => "vec4<f32>",
                    _ => "vec4<u32>",
                };
                let _ = writeln!(out, "var color{i}: {kind};");
            }
        } else if self.links.is_some() {
            out += "var position: vec4<f32>;\n";
            for i in 1..4 {
                if self.positions >> i & 1 != 0 && self.uses_position(i) {
                    let _ = writeln!(out, "var position{i}: vec4<f32>;");
                }
            }
            for i in (0..32).filter(|i| self.parameters >> i & 1 != 0) {
                let _ = writeln!(out, "var parameter{i}: vec4<f32>;");
            }
        }
        out
    }

    /// Sets a register before the program, if that reads it.
    fn initial(&self, gpr: u32, component: u32, value: &Val) -> String {
        let used = self.used.get(gpr as usize).copied().unwrap_or(0);
        if self.registers.relative {
            if gpr >= self.registers.count {
                return String::new();
            }
        } else if (used & self.registers.reads(gpr)) >> component & 1 == 0 {
            return String::new();
        }
        self.assign(gpr, component, value)
    }

    fn assign(&self, gpr: u32, component: u32, value: &Val) -> String {
        let name = COMPONENTS[component as usize & 3];
        if self.registers.relative {
            format!("r[{gpr}].{name} = {};\n", value.u())
        } else if self.registers.bits[gpr as usize] >> component & 1 != 0 {
            format!("r{gpr}{name} = {};\n", value.u())
        } else {
            format!("r{gpr}{name} = {};\n", value.f())
        }
    }

    fn numbers(&self, vertex: &str, instance: &str) -> String {
        self.initial(0, 0, &Val::new(Kind::Uint, vertex.into()))
            + &self.initial(0, 3, &Val::new(Kind::Uint, instance.into()))
    }

    fn uses_position(&self, i: u32) -> bool {
        match i {
            0 => true,
            1 => self.setup.points && self.setup.output_control >> 16 & 1 != 0,
            _ => self.clip_distances() >> (4 * (i - 2)) & 0xf != 0,
        }
    }

    /// Clip distances that are used, one bit each.
    fn clip_distances(&self) -> u32 {
        if !self.setup.clip_distances || self.links.is_none() {
            return 0;
        }
        let exported = (self.positions >> 2 & 1) * 0xf | (self.positions >> 3 & 1) * 0xf0;
        self.setup.output_control & exported
    }

    /// Moves the exports of the last stage before the fragments to the output.
    fn outputs(&self, links: &[Input]) -> String {
        let mut out = String::from(
            "var output: Output;\n\
             output.position = position * draw.scale + draw.offset * position.w;\n",
        );
        let clip = self.clip_distances();
        for i in (0..8).filter(|i| clip >> i & 1 != 0) {
            let _ = writeln!(
                out,
                "output.clip[{i}] = position{}.{};",
                2 + i / 4,
                COMPONENTS[i % 4]
            );
        }
        if self.setup.points {
            let size = if self.positions & 2 != 0 && self.uses_position(1) {
                "position1.x"
            } else {
                "draw.point.z"
            };
            let _ = write!(
                out,
                "let corner = vec2<f32>(f32(vertex_number & 1u), f32((vertex_number >> 1u) & 1u));\n\
                 let size = clamp({size}, 0.0, draw.point.w);\n\
                 output.position += vec4<f32>((corner - 0.5) * vec2<f32>(1.0, -1.0) * size \
                 * draw.point.xy * position.w, 0.0, 0.0);\n"
            );
        }
        for (i, input) in links.iter().enumerate() {
            let flat = input.interpolation == Interpolation::Flat;
            let parameter = input.parameter.unwrap_or(32);
            let value = if input.sprite && self.setup.points {
                "vec4<f32>(corner, 0.0, 1.0)".into()
            } else if parameter < 32 && self.parameters >> parameter & 1 != 0 {
                format!("parameter{parameter}")
            } else {
                continue;
            };
            let _ = if flat {
                writeln!(out, "output.value{i} = bitcast<vec4<u32>>({value});")
            } else {
                writeln!(out, "output.value{i} = {value};")
            };
        }
        out + "return output;\n"
    }

    // Control flow.

    fn spend(&mut self) -> Result<(), String> {
        self.budget = self.budget.checked_sub(1).ok_or(NOT_NESTED)?;
        Ok(())
    }

    /// Code in brackets. Names of constants end with it.
    fn block(
        &mut self,
        head: &str,
        inside: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        line!(self, "{head} {{");
        let known = self.constants.len();
        inside(self)?;
        self.constants.truncate(known);
        line!(self, "}}");
        Ok(())
    }

    /// Writes the nodes from `node` on up to `stop`.
    fn region(
        &mut self,
        mut node: usize,
        stop: Option<usize>,
        inner: Option<Inner>,
        depth: u32,
    ) -> Result<(), String> {
        if depth > 48 {
            return Err(NOT_NESTED.into());
        }
        let way_out = |node: usize| match inner {
            Some(inner) if inner.end == Some(node) => Some("continue;"),
            Some(inner) if inner.leave == Some(node) => Some("break;"),
            _ => None,
        };
        loop {
            if Some(node) == stop {
                return Ok(());
            }
            if let Some(jump) = way_out(node) {
                line!(self, "{jump}");
                return Ok(());
            }
            if node == graph::END {
                // Only the end of the text leads to the end of the program.
                return match inner {
                    None => Ok(()),
                    Some(_) => Err(NOT_NESTED.into()),
                };
            }
            self.spend()?;
            let mask = self.effect(node)?;
            let next = self.graph.nodes[node].next;
            let (condition, yes, no) = match next {
                Next::End => return Ok(()),
                Next::Go(next) => {
                    node = next;
                    continue;
                }
                Next::Mask(yes, no) => (mask.unwrap_or_else(|| "true".into()), yes, no),
                Next::Test(test, yes, no) => (self.test(test), yes, no),
                Next::Loop(_, body, exit) => {
                    let known = self.graph.loops.get(&node).copied().unwrap_or_default();
                    let body_ends = Inner {
                        end: known.0,
                        leave: known.1,
                    };
                    self.block(&format!("if enter{node}"), |stage| {
                        stage.block("loop", |stage| {
                            stage.region(body, None, Some(body_ends), depth + 1)?;
                            stage.block("continuing", |stage| {
                                stage.round(node);
                                line!(stage, "break if round{node} >= rounds{node};");
                                Ok(())
                            })
                        })?;
                        stage.restore(node);
                        Ok(())
                    })?;
                    node = exit;
                    continue;
                }
                Next::Again(..) => return Err(NOT_NESTED.into()),
            };
            // Pixels that go different ways still need the derivatives of the others.
            let varies = !matches!(next, Next::Test(Test { valid: false, .. }, ..));
            let join = self.graph.nodes[node]
                .join
                .filter(|&join| way_out(join).is_none() && (inner.is_none() || join != graph::END));
            if let Some(join) = join
                && varies
                && self.fragment()
                && self.needs_all_pixels(yes, no, join)
            {
                let name = self.name();
                line!(self, "let g{name} = {condition};");
                self.level(yes, join, format!("g{name}"))?;
                self.level(no, join, format!("!g{name}"))?;
                self.guard = None;
                node = join;
                continue;
            }
            if let Some(jump) = way_out(yes) {
                line!(self, "if {condition} {{ {jump} }}");
                node = no;
                continue;
            }
            if let Some(jump) = way_out(no) {
                line!(self, "if !{condition} {{ {jump} }}");
                node = yes;
                continue;
            }
            // The way out of the outer branch needs no code either.
            let reached = |node: usize| Some(node) == join || join.is_none() && Some(node) == stop;
            let deeper = join.or(stop);
            if !reached(yes) {
                self.block(&format!("if {condition}"), |stage| {
                    stage.region(yes, deeper, inner, depth + 1)
                })?;
                if !reached(no) {
                    // The last bracket goes on with the other way.
                    self.text.truncate(self.text.len() - 1);
                    self.block(" else", |stage| stage.region(no, deeper, inner, depth + 1))?;
                }
            } else if !reached(no) {
                self.block(&format!("if !{condition}"), |stage| {
                    stage.region(no, deeper, inner, depth + 1)
                })?;
            }
            match join {
                Some(join) => node = join,
                None => return Ok(()),
            }
        }
    }

    /// The nodes up to `join` have no loop, but a fetch with derivatives.
    fn needs_all_pixels(&self, yes: usize, no: usize, join: usize) -> bool {
        let mut todo = vec![yes, no];
        let mut seen = vec![];
        let mut found = false;
        while let Some(node) = todo.pop() {
            if node == join || seen.contains(&node) {
                continue;
            }
            let of = &self.graph.nodes[node];
            let looping = of.leaves.is_some() || of.ends.is_some();
            if node == graph::END || looping || seen.len() > 64 {
                return false;
            }
            if matches!(of.next, Next::Loop(..)) {
                return false;
            }
            if let FlowOp::Fetch(fetches) = &self.shader.flow[of.address as usize].op {
                found |= fetches
                    .iter()
                    .any(|f| matches!(f, Fetch::Texture(t) if has_derivatives(t.op)));
            }
            seen.push(node);
            todo.extend(of.next.targets().into_iter().flatten());
        }
        found
    }

    /// Writes nodes for all pixels. Only those that meet the guard keep the results.
    fn level(&mut self, mut node: usize, stop: usize, guard: String) -> Result<(), String> {
        while node != stop {
            self.spend()?;
            self.guard = Some(guard.clone());
            let mask = self.effect(node)?;
            let next = self.graph.nodes[node].next;
            let (condition, yes, no) = match next {
                Next::Go(next) => {
                    node = next;
                    continue;
                }
                Next::Mask(yes, no) => (mask.unwrap_or_else(|| "true".into()), yes, no),
                Next::Test(test, yes, no) => (self.test(test), yes, no),
                _ => return Err(NOT_NESTED.into()),
            };
            let join = self.graph.nodes[node].join.ok_or(NOT_NESTED)?;
            let name = self.name();
            line!(
                self,
                "let g{name} = {guard} && {condition};\nlet h{name} = {guard} && !{condition};"
            );
            self.level(yes, join, format!("g{name}"))?;
            self.level(no, join, format!("h{name}"))?;
            node = join;
        }
        Ok(())
    }

    /// Any control flow as a loop over blocks. Each block tells the next one, which often
    /// follows in the same round.
    fn machine(&mut self) -> Result<(), String> {
        let order = self.graph.order();
        let mut number = vec![0; self.graph.nodes.len()];
        let mut before = vec![0; self.graph.nodes.len()];
        before[self.graph.entry] = 2;
        for (i, &node) in order.iter().enumerate() {
            number[node] = i + 1;
            for next in self.graph.nodes[node].next.targets().into_iter().flatten() {
                before[next] += 1;
            }
        }
        line!(self, "var node = {}u;\nloop {{", number[self.graph.entry]);
        for &first in &order {
            // Nodes with one way to them belong to the block of the node before.
            if before[first] == 1 && self.follows(first) {
                continue;
            }
            self.block(&format!("if node == {}u", number[first]), |stage| {
                let mut node = first;
                loop {
                    let mask = stage.effect(node)?;
                    let (condition, yes, no) = match stage.graph.nodes[node].next {
                        Next::End => ("true".into(), graph::END, graph::END),
                        Next::Go(next) if before[next] == 1 && next != graph::END => {
                            node = next;
                            continue;
                        }
                        Next::Go(next) => ("true".into(), next, next),
                        Next::Mask(yes, no) => (mask.unwrap_or_else(|| "true".into()), yes, no),
                        Next::Test(test, yes, no) => (stage.test(test), yes, no),
                        Next::Loop(_, body, exit) => (format!("enter{node}"), body, exit),
                        Next::Again(again, leave) => {
                            let id = stage.graph.nodes[node].ends.ok_or("unknown loop")?;
                            stage.round(id);
                            (format!("(round{id} < rounds{id})"), again, leave)
                        }
                    };
                    let (yes, no) = (number[yes], number[no]);
                    if yes == no {
                        line!(stage, "node = {yes}u;");
                    } else {
                        // A selection of the number makes one Vulkan driver loop forever.
                        line!(
                            stage,
                            "if {condition} {{ node = {yes}u; }} else {{ node = {no}u; }}"
                        );
                    }
                    return Ok(());
                }
            })?;
        }
        line!(self, "if node == 0u {{ break; }}\n}}");
        Ok(())
    }

    /// The node before goes to this one in all cases.
    fn follows(&self, node: usize) -> bool {
        self.graph.nodes.iter().any(|n| n.next == Next::Go(node))
    }

    fn test(&self, test: Test) -> String {
        let mut all = vec![];
        if let Some((constant, set)) = test.boolean {
            let word = match self.role.constants() {
                2 => "geometry_ranges[8].z".to_owned(),
                stage => format!("state.{}", COMPONENTS[stage]),
            };
            let operator = if set { "!=" } else { "==" };
            all.push(format!("((draw.{word} >> {constant}u) & 1u) {operator} 0u"));
        }
        if test.valid && self.kills {
            all.push("!killed".into());
        }
        if all.is_empty() {
            "true".into()
        } else {
            format!("({})", all.join(" && "))
        }
    }

    /// Counts the round of the loop that starts at a node.
    fn round(&mut self, id: usize) {
        if self.registers.index {
            line!(self, "index += step{id};");
        }
        line!(self, "round{id} += 1u;");
    }

    fn restore(&mut self, id: usize) {
        if self.registers.index {
            line!(self, "index = outer{id};");
        }
    }

    fn loop_start(&mut self, node: usize, control: &Control, test: Option<Test>) {
        if !self.loops.contains(&node) {
            self.loops.push(node);
        }
        let index = self.registers.index;
        if control.op == ControlOp::LoopStartDx10 {
            line!(self, "rounds{node} = {LOOP_LIMIT}u;");
            line!(self, "step{node} = 0i;");
        } else {
            let at = control.constant;
            let component = COMPONENTS[at as usize % 4];
            let word = match self.role.constants() {
                2 => format!("draw.geometry_loops[{}].{component}", at / 4),
                stage => format!("draw.loops[{}].{component}", stage as u32 * 8 + at / 4),
            };
            line!(
                self,
                "let loop{node} = {word};\nrounds{node} = loop{node} & 0xfffu;"
            );
            if control.op == ControlOp::LoopStart {
                line!(self, "step{node} = bitcast<i32>(loop{node}) >> 24u;");
            } else {
                line!(self, "step{node} = 0i;");
            }
        }
        let test = test.map(|test| self.test(test));
        let and = test.map(|test| format!(" && {test}")).unwrap_or_default();
        line!(
            self,
            "let enter{node} = rounds{node} != 0u{and};\nround{node} = 0u;"
        );
        if index {
            line!(self, "outer{node} = index;");
            if control.op == ControlOp::LoopStart {
                line!(
                    self,
                    "if enter{node} {{ index = i32((loop{node} >> 12u) & 0xfffu); }}"
                );
            }
        }
    }

    /// Runs code for the pixels that meet the guard.
    fn guarded(
        &mut self,
        inside: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        match self.guard.take() {
            Some(guard) => {
                let result = self.block(&format!("if {guard}"), inside);
                self.guard = Some(guard);
                result
            }
            None => inside(self),
        }
    }

    /// The instruction of a node, without the flow. Returns the mask that a clause leaves.
    fn effect(&mut self, node: usize) -> Result<Option<String>, String> {
        let shader = self.shader;
        let Graph { nodes, .. } = &self.graph;
        self.address = nodes[node].address;
        if let Some(id) = nodes[node].leaves {
            self.restore(id);
            return Ok(None);
        }
        let next = nodes[node].next;
        let flow = shader
            .flow
            .get(self.address as usize)
            .ok_or("the program has no end")?;
        match &flow.op {
            FlowOp::Alu {
                alternate, groups, ..
            } => return self.clause(*alternate, flow.whole_quad, groups),
            FlowOp::Fetch(fetches) => {
                for fetch in fetches {
                    match fetch {
                        Fetch::Texture(fetch) => self.texture(fetch)?,
                        Fetch::Vertex(fetch) => {
                            self.guarded(|stage| stage.vertex_fetch(fetch))?;
                        }
                        Fetch::Memory(read) => self.guarded(|stage| stage.memory_read(read))?,
                    }
                }
            }
            FlowOp::Export(export) => self.guarded(|stage| stage.export(export))?,
            FlowOp::Memory(memory) => self.guarded(|stage| stage.memory_write(memory))?,
            FlowOp::Control(control) => match control.op {
                ControlOp::LoopStart | ControlOp::LoopStartNoIndex | ControlOp::LoopStartDx10 => {
                    if let Next::Loop(test, ..) = next {
                        self.loop_start(node, control, test);
                    }
                }
                ControlOp::Kill if self.fragment() => {
                    let test = self.boolean(control);
                    let mut all: Vec<_> = self.guard.iter().cloned().collect();
                    all.extend(test);
                    if all.is_empty() {
                        line!(self, "killed = true;");
                    } else {
                        line!(self, "if {} {{ killed = true; }}", all.join(" && "));
                    }
                }
                ControlOp::CallFetchShader => {
                    let test = self.boolean(control);
                    self.guarded(|stage| match test {
                        Some(test) => {
                            stage.block(&format!("if {test}"), |stage| stage.attributes())
                        }
                        None => stage.attributes(),
                    })?;
                }
                ControlOp::EmitVertex | ControlOp::EmitCutVertex | ControlOp::CutVertex => {
                    if self.role != Role::Geometry {
                        return Err(format!("{:?} outside of a geometry program", control.op));
                    }
                    if self.boolean(control).is_some() {
                        return Err(format!("{:?} with a condition", control.op));
                    }
                    let max = self.sizes.map_or(0, |sizes| sizes.max_vertices);
                    if control.op != ControlOp::CutVertex {
                        line!(
                            self,
                            "if emitted < {max}u {{ strips[emitted] = strip; emitted += 1u; }}"
                        );
                    }
                    if control.op != ControlOp::EmitVertex {
                        line!(self, "strip = emitted;");
                    }
                }
                _ => {}
            },
        }
        Ok(None)
    }

    /// The condition of an instruction that does not change the flow.
    fn boolean(&self, control: &Control) -> Option<String> {
        use super::latte::Condition;
        let set = match control.condition {
            Condition::Active => return None,
            Condition::Never => return Some("false".into()),
            condition => condition == Condition::Boolean,
        };
        Some(self.test(Test {
            boolean: Some((control.constant, set)),
            valid: false,
        }))
    }

    fn attributes(&mut self) -> Result<(), String> {
        for i in 0..self.setup.attributes.len() {
            let a = self.setup.attributes[i];
            if a.gpr >= REGISTERS {
                return Err(format!("attribute in register {}", a.gpr));
            }
            let reads = self.registers.reads(a.gpr);
            for (component, name) in COMPONENTS.iter().enumerate() {
                if reads >> component & 1 == 0 {
                    continue;
                }
                let value = match (self.role, a.kind) {
                    (Role::Vertex, kind) => {
                        let kind = match kind {
                            Number::Float => Kind::Float,
                            Number::Uint => Kind::Uint,
                            Number::Sint => Kind::Sint,
                        };
                        Val::new(kind, format!("attribute{}.{name}", a.location))
                    }
                    (Role::Stream | Role::Export, _) => {
                        let from = match self.role {
                            Role::Stream => "inputs",
                            _ => "constants",
                        };
                        Val::new(Kind::Uint, format!("{from}[at + {}u].{name}", i + 1))
                    }
                    _ => return Err("attributes in this stage".into()),
                };
                self.write_component(a.gpr, component as u32, &value);
            }
        }
        Ok(())
    }

    // Registers and constants.

    fn write_component(&mut self, gpr: u32, component: u32, value: &Val) {
        if let Some(mask) = self.used.get_mut(gpr as usize) {
            *mask |= 1 << component;
        }
        let text = self.assign(gpr, component, value);
        self.text += &text;
    }

    /// The register after the one of an instruction with the loop index.
    fn check(&self, gpr: Gpr, after: u32) -> Result<Gpr, String> {
        let index = gpr.index + after;
        if index >= self.registers.count {
            return Err(format!("register {index}"));
        }
        Ok(Gpr { index, ..gpr })
    }

    /// Prepares a register that is selected by the loop index. `Err` is a fixed register.
    fn select(&mut self, gpr: Gpr) -> Result<String, u32> {
        if !gpr.relative {
            return Err(gpr.index);
        }
        let name = self.name();
        line!(self, "let n{name} = {}i + index;", gpr.index);
        Ok(format!("n{name}"))
    }

    fn read(&mut self, gpr: u32, component: u32) -> Val {
        let name = COMPONENTS[component as usize & 3];
        if self.registers.relative {
            let mut value = Val::new(Kind::Uint, format!("r[{gpr}].{name}"));
            value.wild = true;
            return value;
        }
        let at = gpr as usize;
        self.used[at] |= 1 << component;
        let kind = if self.registers.bits[at] >> component & 1 != 0 {
            Kind::Uint
        } else {
            Kind::Float
        };
        Val {
            wild: self.registers.wild[at] >> component & 1 != 0,
            ..Val::new(kind, format!("r{gpr}{name}"))
        }
    }

    /// Reads a register that may be selected by a name from `select`. Registers that do
    /// not exist read register 0.
    fn read_at(&mut self, place: &Result<String, u32>, component: u32) -> Val {
        match place {
            Err(gpr) => self.read(*gpr, component),
            Ok(name) => {
                let (count, component) = (self.registers.count, COMPONENTS[component as usize & 3]);
                Val {
                    wild: true,
                    ..Val::new(
                        Kind::Uint,
                        format!(
                            "r[select(0i, {name}, {name} >= 0i && {name} < {count}i)].{component}"
                        ),
                    )
                }
            }
        }
    }

    fn write_at(&mut self, place: &Result<String, u32>, component: u32, value: &Val) {
        match place {
            Err(gpr) => self.write_component(*gpr, component, value),
            Ok(name) => {
                let (count, component) = (self.registers.count, COMPONENTS[component as usize & 3]);
                let value = value.u();
                line!(
                    self,
                    "if {name} >= 0i && {name} < {count}i {{ r[{name}].{component} = {value}; }}"
                );
            }
        }
    }

    /// Name of the range of a uniform block.
    fn range(&mut self, stage: usize, block: u32) -> usize {
        self.blocks[stage] |= 1 << block;
        stage * 17 + block as usize
    }

    /// Name of a vector in a uniform block.
    fn constant(&mut self, stage: usize, block: u32, at: u32) -> u32 {
        let range = self.range(stage, block);
        if let Some((_, name)) = self.constants.iter().find(|(key, _)| *key == (range, at)) {
            return *name;
        }
        let name = self.name();
        line!(self, "let k{name} = vector(b{range}, {at}i);");
        self.constants.push(((range, at), name));
        name
    }

    // Arithmetic.

    fn clause(
        &mut self,
        alternate: bool,
        whole_quad: bool,
        groups: &[Vec<Alu>],
    ) -> Result<Option<String>, String> {
        self.previous = Default::default();
        self.predicate = None;
        self.mask = None;
        self.offsets = Default::default();
        self.gpr_offset = None;
        let masks = groups.iter().flatten().any(|alu| alu.update_mask);
        // Inactive pixels of a quad compute values for gradients.
        if self.guard.is_none() || whole_quad && self.fragment() {
            self.groups(alternate, groups)?;
            return Ok(self.mask.take());
        }
        let name = self.name();
        if masks {
            line!(self, "var m{name} = false;");
        }
        self.guarded(|stage| {
            stage.groups(alternate, groups)?;
            if masks {
                let mask = stage.mask.take().unwrap_or_else(|| "true".into());
                line!(stage, "m{name} = {mask};");
            }
            Ok(())
        })?;
        Ok(masks.then(|| format!("m{name}")))
    }

    fn groups(&mut self, alternate: bool, groups: &[Vec<Alu>]) -> Result<(), String> {
        for (i, group) in groups.iter().enumerate() {
            let mut needed = [false; 5];
            for alu in groups.get(i + 1).into_iter().flatten() {
                for operand in &alu.sources {
                    if let Source::Previous(unit) = operand.source {
                        needed[unit as usize] = true;
                    }
                }
            }
            self.group(alternate, group, needed)?;
        }
        Ok(())
    }

    /// All instructions read before one of them writes.
    fn group(&mut self, alternate: bool, group: &[Alu], needed: [bool; 5]) -> Result<(), String> {
        let mut results: [Option<Val>; 5] = Default::default();
        let mut writes: Vec<RegisterWrite> = vec![];
        let mut guards: Vec<Option<String>> = vec![];
        // Conditions, addresses and kills take effect behind the group.
        let mut effects: Vec<(usize, String)> = vec![];
        let reduced = match group.iter().find(|alu| alu.op.is_reduction()) {
            Some(alu) => Some(self.reduce(alternate, alu.op, group)?),
            None => None,
        };
        for (i, alu) in group.iter().enumerate() {
            if alu.op == AluOp::Nop {
                continue;
            }
            let wanted = alu.write || needed[alu.unit as usize];
            let value = match &reduced {
                Some(values) if alu.op.is_reduction() => {
                    Some(values[alu.unit as usize & 3].clone())
                }
                _ => self.compute(alternate, alu, i, wanted, &mut effects)?,
            };
            let Some(value) = value.filter(|_| wanted) else {
                continue;
            };
            let mut value = self.modify(alu, value);
            let guard = predicated(alu, self.predicate.as_deref());
            // A result that only goes to its register needs no name.
            let read_later = group[i + 1..].iter().any(|later| {
                later.sources.iter().any(|operand| match operand.source {
                    Source::Gpr { gpr, component } => {
                        self.registers.relative
                            || gpr.index == alu.gpr.index && component == alu.component
                    }
                    _ => false,
                })
            });
            let waiting = writes
                .iter()
                .any(|w| w.gpr.index == alu.gpr.index && w.component == alu.component);
            let direct = !needed[alu.unit as usize]
                && !read_later
                && !waiting
                && guard.is_none()
                && !alu.gpr.relative
                && !self.registers.relative;
            if direct {
                self.write_component(alu.gpr.index, alu.component, &value);
                continue;
            }
            if value.known.is_none() {
                let name = self.name();
                line!(self, "let d{name} = {};", value.text);
                value.text = format!("d{name}");
            }
            if alu.write {
                self.check(alu.gpr, 0)?;
                writes.push(RegisterWrite {
                    gpr: alu.gpr,
                    index: alu.index,
                    component: alu.component,
                    value: value.clone(),
                });
                guards.push(guard);
            }
            results[alu.unit as usize] = Some(value);
        }
        for (write, guard) in writes.iter().zip(guards) {
            if let Some(guard) = &guard {
                line!(self, "if {guard} {{");
            }
            let place = match self.offset(write.gpr, write.index) {
                Some(name) => Ok(name),
                None => Err(write.gpr.index),
            };
            self.write_at(&place, write.component, &write.value);
            if guard.is_some() {
                line!(self, "}}");
            }
        }
        for (i, result) in results.into_iter().enumerate() {
            if group.iter().any(|alu| alu.unit as usize == i) {
                self.previous[i] = result;
            }
        }
        // The first is the condition of the old predicate.
        let old = self.predicate.clone();
        for (i, name) in effects {
            let alu = &group[i];
            let guard = predicated(alu, old.as_deref());
            self.take_effect(alu, &name, guard);
        }
        Ok(())
    }

    /// Kills, sets the predicate, the mask or an address. `name` has the condition or the
    /// address.
    fn take_effect(&mut self, alu: &Alu, name: &str, guard: Option<String>) {
        if is_kill(alu.op) {
            let mut all: Vec<_> = self.guard.iter().cloned().collect();
            all.extend(guard);
            all.push(name.into());
            line!(self, "killed = killed || ({});", all.join(" && "));
            return;
        }
        if is_predicate(alu.op) {
            let update = |stage: &mut Self, old: Option<String>| match &guard {
                None => name.to_owned(),
                Some(guard) => {
                    let new = stage.name();
                    let old = old.unwrap_or_else(|| "true".into());
                    line!(stage, "let p{new} = select({old}, {name}, {guard});");
                    format!("p{new}")
                }
            };
            if alu.update_mask {
                let old = self.mask.clone();
                self.mask = Some(update(self, old));
            }
            if alu.update_predicate {
                let old = self.predicate.clone();
                self.predicate = Some(update(self, old));
            }
            return;
        }
        let slot = alu.unit as usize & 3;
        let old = if alu.op == AluOp::MovaGprInt {
            self.gpr_offset.clone()
        } else {
            self.offsets[slot].clone()
        };
        let new = match guard {
            None => name.to_owned(),
            Some(guard) => {
                let new = self.name();
                let old = old.unwrap_or_else(|| "0i".into());
                line!(self, "let a{new} = select({old}, {name}, {guard});");
                format!("a{new}")
            }
        };
        if alu.op == AluOp::MovaGprInt {
            self.gpr_offset = Some(new);
        } else {
            self.offsets[slot] = Some(new);
        }
    }

    fn modify(&mut self, alu: &Alu, value: Val) -> Val {
        let modified = alu.clamp || alu.scale != Scale::One;
        // The face number of a cube is not modified.
        if !modified || alu.op == AluOp::Cube && alu.unit == Unit::W {
            return value;
        }
        let mut text = value.opaque().f();
        if alu.scale != Scale::One {
            text = format!(
                "({text} * {}f)",
                ["1.0", "2.0", "4.0", "0.5"][alu.scale as usize]
            );
        }
        if alu.clamp {
            text = format!("saturate({text})");
        }
        Val {
            wild: !alu.clamp,
            ..Val::new(Kind::Float, text)
        }
    }

    /// Name of the number of a register that is selected by index.
    fn offset(&mut self, gpr: Gpr, index: Index) -> Option<String> {
        if !gpr.relative {
            return None;
        }
        // Registers have one index, constants four.
        let offset = match index {
            Index::Loop => Some("index".into()),
            _ => self.gpr_offset.clone().or_else(|| self.offsets[0].clone()),
        };
        let name = self.name();
        let offset = offset.unwrap_or_else(|| "0i".into());
        line!(self, "let n{name} = {}i + {offset};", gpr.index);
        Some(format!("n{name}"))
    }

    fn operand(&mut self, alternate: bool, operand: &Operand, index: Index) -> Result<Val, String> {
        let vector = |stage: &mut Self, block: u32, at: u32, relative: bool, line: bool| {
            let slot = match stage.role {
                Role::Fragment | Role::Geometry if alternate => 0,
                role => role.constants(),
            };
            if !relative && !line {
                return format!("k{}", stage.constant(slot, block, at));
            }
            let offset = match index {
                _ if line => "(index & -16i)".into(),
                Index::Loop => "index".into(),
                index => stage.offsets[index as usize]
                    .clone()
                    .unwrap_or_else(|| "0i".into()),
            };
            let range = stage.range(slot, block);
            format!("vector(b{range}, {at}i + {offset})")
        };
        let component = |component: u32| COMPONENTS[component as usize & 3];
        let mut value = match operand.source {
            Source::Gpr { gpr, component } => {
                self.check(gpr, 0)?;
                let place = self.offset(gpr, index).ok_or(gpr.index);
                self.read_at(&place, component)
            }
            Source::Block { block: 16.., .. } => return Err("invalid uniform block".into()),
            Source::Block {
                block,
                index,
                relative,
                loop_line,
                component: c,
            } => {
                let vector = vector(self, block, index, relative, loop_line);
                Val::new(Kind::Float, format!("{vector}.{}", component(c)))
            }
            Source::Uniform {
                index,
                relative,
                component: c,
            } => {
                let vector = vector(self, UNIFORM_REGISTERS as u32, index, relative, false);
                Val::new(Kind::Float, format!("{vector}.{}", component(c)))
            }
            Source::Value(bits) => Val::word(bits),
            Source::Previous(unit) => self.previous[unit as usize]
                .clone()
                .ok_or_else(|| format!("no previous result of unit {unit:?}"))?,
        };
        if operand.absolute {
            value = value.absolute();
        }
        if operand.negate {
            value = value.negated();
        }
        Ok(value)
    }

    /// Text of a product where 0 times infinity is 0.
    fn product(&self, a: &Val, b: &Val) -> String {
        let careful = |a: &Val, b: &Val| (self.setup.exact || a.wild) && !b.is_plain_factor();
        if careful(a, b) || careful(b, a) {
            format!("mul({}, {})", a.f(), b.f())
        } else {
            format!("({} * {})", a.f(), b.f())
        }
    }

    /// The results of the four units that work together.
    fn reduce(&mut self, alternate: bool, op: AluOp, group: &[Alu]) -> Result<[Val; 4], String> {
        let mut sides: [Vec<Val>; 2] = Default::default();
        for unit in 0..4 {
            let alu = group
                .iter()
                .find(|alu| alu.op == op && alu.unit as usize == unit)
                .ok_or_else(|| format!("{op:?} without all four units"))?;
            for (side, operand) in sides.iter_mut().zip(&alu.sources) {
                side.push(self.operand(alternate, operand, alu.index)?);
            }
        }
        let both = |(a, b): (&Val, &Val)| a.known.is_some() && b.known.is_some();
        if sides[0].iter().zip(&sides[1]).any(both) {
            sides = sides.map(|side| side.into_iter().map(Val::opaque).collect());
        }
        let vector = |side: &[Val]| {
            // All components of one vector.
            let base = side[0].text.strip_suffix(".x").filter(|base| {
                side.iter().zip(COMPONENTS).all(|(value, component)| {
                    value.known.is_none()
                        && value.kind == Kind::Float
                        && value.text.strip_suffix(component)
                            == Some(&side[0].text[..base.len() + 1])
                })
            });
            match base {
                Some(base) => base.to_owned(),
                None => {
                    let parts: Vec<_> = side.iter().map(Val::f).collect();
                    format!("vec4<f32>({})", parts.join(", "))
                }
            }
        };
        let [a, b] = &sides;
        let wild = a.iter().chain(b).any(|value| value.wild);
        let value = match op {
            AluOp::Dot4 if wild || self.setup.exact => {
                let products: Vec<_> = a.iter().zip(b).map(|(a, b)| self.product(a, b)).collect();
                products.join(" + ")
            }
            AluOp::Dot4 | AluOp::Dot4Ieee => format!("dot({}, {})", vector(a), vector(b)),
            AluOp::Max4 => format!(
                "max(max({}, {}), max({}, {}))",
                a[0].f(),
                a[1].f(),
                a[2].f(),
                a[3].f()
            ),
            // The operands are zzxy and yxzz.
            _ => format!("cube(vec3<f32>({}, {}, {}))", a[2].f(), a[3].f(), a[0].f()),
        };
        let name = self.name();
        line!(self, "let v{name} = {value};");
        Ok(std::array::from_fn(|i| Val {
            wild,
            ..Val::new(
                Kind::Float,
                match op {
                    AluOp::Cube => format!("v{name}.{}", COMPONENTS[i]),
                    _ => format!("v{name}"),
                },
            )
        }))
    }

    /// The result of any other instruction, `None` if it is not wanted.
    fn compute(
        &mut self,
        alternate: bool,
        alu: &Alu,
        slot: usize,
        wanted: bool,
        effects: &mut Vec<(usize, String)>,
    ) -> Result<Option<Val>, String> {
        use AluOp::*;
        let has_effect = is_kill(alu.op) && self.fragment()
            || is_predicate(alu.op) && (alu.update_mask || alu.update_predicate)
            || matches!(alu.op, MovA | MovAFloor | MovAInt | MovaGprInt);
        if !wanted && !has_effect {
            return Ok(None);
        }
        let mut values = vec![];
        for operand in &alu.sources {
            values.push(self.operand(alternate, operand, alu.index)?);
        }
        let known = values.iter().filter(|v| v.known.is_some()).count();
        let copies = result_class(alu.op) == Class::Copy;
        if !copies && known != 0 && (known > 1 || values.len() == 1) {
            values = values.into_iter().map(Val::opaque).collect();
        }
        let of = values
            .iter()
            .zip(0..)
            .fold(Trait::default(), |all, (v, i)| Trait {
                bits: all.bits
                    || operand_class(alu.op, i) == Class::Copy
                        && match v.known {
                            Some(bits) => looks_like_bits(bits),
                            None => v.kind != Kind::Float,
                        },
                wild: all.wild || v.wild && operand_class(alu.op, i) != Class::Bits,
            });
        let result = result_trait(alu, of);
        let done = |kind: Kind, text: String| {
            Ok(Some(Val {
                wild: result.wild,
                ..Val::new(kind, text)
            }))
        };
        let float = |text: String| done(Kind::Float, text);
        let word = |text: String| done(Kind::Uint, text);
        let int = |text: String| done(Kind::Sint, text);
        let (f, u, s) = (
            |i: usize| values[i].f(),
            |i: usize| values[i].u(),
            |i: usize| values[i].i(),
        );

        if let Some((operator, kind)) = comparison(alu.op) {
            let zero = if kind == Number::Float { "0.0f" } else { "0i" };
            let condition = if is_push(alu.op) {
                format!(
                    "({} {operator} {zero} && {} == 0.0f)",
                    values[1].typed(kind),
                    f(0)
                )
            } else {
                format!(
                    "({} {operator} {})",
                    values[0].typed(kind),
                    values[1].typed(kind)
                )
            };
            let mut condition = condition;
            if has_effect {
                let name = self.name();
                line!(self, "let c{name} = {condition};");
                condition = format!("c{name}");
                effects.push((slot, condition.clone()));
            }
            return match alu.op {
                op if is_push(op) => float(format!("select({} + 1.0f, 0.0f, {condition})", f(0))),
                op if is_predicate(op) => float(format!("select(1.0f, 0.0f, {condition})")),
                op if result_class(op) == Class::Bits => {
                    word(format!("select(0u, 0xffffffffu, {condition})"))
                }
                _ => float(format!("select(0.0f, 1.0f, {condition})")),
            };
        }
        let choose = |condition: String| {
            let (yes, no) = (&values[1], &values[2]);
            if of.bits {
                word(format!("select({}, {}, {condition})", no.u(), yes.u()))
            } else {
                float(format!("select({}, {}, {condition})", no.f(), yes.f()))
            }
        };
        let careful = self.setup.exact || of.wild;
        let sum = |ieee: bool| {
            let product = if ieee {
                format!("({} * {})", f(0), f(1))
            } else {
                self.product(&values[0], &values[1])
            };
            format!("({product} + {})", f(2))
        };
        let lit = || format!("mul_lit({}, {}, {})", f(0), f(1), f(2));
        match alu.op {
            Add => float(format!("({} + {})", f(0), f(1))),
            Mul => float(self.product(&values[0], &values[1])),
            MulIeee => float(format!("({} * {})", f(0), f(1))),
            Max if careful => float(format!("select({1}, {0}, {0} >= {1})", f(0), f(1))),
            Min if careful => float(format!("select({1}, {0}, {0} < {1})", f(0), f(1))),
            MaxDx10 if careful => float(format!("max_number({}, {})", f(0), f(1))),
            MinDx10 if careful => float(format!("min_number({}, {})", f(0), f(1))),
            Max | MaxDx10 => float(format!("max({}, {})", f(0), f(1))),
            Min | MinDx10 => float(format!("min({}, {})", f(0), f(1))),
            Fract => float(format!("({0} - floor({0}))", f(0))),
            Trunc => float(format!("trunc({})", f(0))),
            Ceil => float(format!("ceil({})", f(0))),
            RoundEven => float(format!("round({})", f(0))),
            Floor => float(format!("floor({})", f(0))),
            Mov => Ok(values.pop()),
            MovA | MovAFloor | MovAInt | MovaGprInt => {
                let value = match alu.op {
                    MovA => format!("address_value(floor({} + 0.5f))", f(0)),
                    MovAFloor => format!("address_value(floor({}))", f(0)),
                    MovAInt => format!("address_value(f32({}))", s(0)),
                    _ => s(0),
                };
                let name = self.name();
                line!(self, "let a{name} = {value};");
                effects.push((slot, format!("a{name}")));
                int(format!("a{name}"))
            }
            AndInt => word(format!("({} & {})", u(0), u(1))),
            OrInt => word(format!("({} | {})", u(0), u(1))),
            XorInt => word(format!("({} ^ {})", u(0), u(1))),
            NotInt => word(format!("(~{})", u(0))),
            AddInt => word(format!("({} + {})", u(0), u(1))),
            SubInt => word(format!("({} - {})", u(0), u(1))),
            MulLoInt | MulLoUint => word(format!("({} * {})", u(0), u(1))),
            MaxInt => int(format!("max({}, {})", s(0), s(1))),
            MinInt => int(format!("min({}, {})", s(0), s(1))),
            MaxUint => word(format!("max({}, {})", u(0), u(1))),
            MinUint => word(format!("min({}, {})", u(0), u(1))),
            AshrInt | LshrInt | LshlInt => {
                let by = &values[1];
                let count = match by.known {
                    Some(count) => format!("{}u", count.min(31)),
                    None => format!("min({}, 31u)", by.u()),
                };
                let all = match by.known {
                    Some(count) if count < 32 => None,
                    _ => Some(format!("{} > 31u", u(1))),
                };
                let shifted = match alu.op {
                    AshrInt => return int(format!("({} >> {count})", s(0))),
                    LshrInt => format!("({} >> {count})", u(0)),
                    _ => format!("({} << {count})", u(0)),
                };
                word(match all {
                    None => shifted,
                    Some(all) => format!("select({shifted}, 0u, {all})"),
                })
            }
            MulHiUint => word(format!("mul_high({}, {})", u(0), u(1))),
            MulHiInt => word(format!("mul_high_signed({}, {})", u(0), u(1))),
            RecipInt => int(format!("reciprocal_int({})", s(0))),
            RecipUint => word(format!("reciprocal_uint({})", u(0))),
            ExpIeee => float(format!("exp2({})", f(0))),
            LogClamped => float(format!("clamp_max(logarithm({}))", f(0))),
            LogIeee => float(format!("logarithm({})", f(0))),
            RecipClamped => float(format!("clamp_max(reciprocal({}))", f(0))),
            RecipFf => float(format!("clamp_zero(reciprocal({}))", f(0))),
            RecipIeee => float(format!("reciprocal({})", f(0))),
            RecipSqrtClamped => float(format!("clamp_max(reciprocal_root({}))", f(0))),
            RecipSqrtFf => float(format!("clamp_zero(reciprocal_root({}))", f(0))),
            RecipSqrtIeee => float(format!("reciprocal_root({})", f(0))),
            SqrtIeee => float(format!("sqrt({})", f(0))),
            FloatToInt => int(format!("i32({})", f(0))),
            FloatToUint => word(format!("u32({})", f(0))),
            IntToFloat => float(format!("f32({})", s(0))),
            UintToFloat => float(format!("f32({})", u(0))),
            Sin => float(format!("sin(6.2831855 * {})", f(0))),
            Cos => float(format!("cos(6.2831855 * {})", f(0))),
            MulLit => float(lit()),
            MulLitM2 => float(format!("({} * 2.0f)", lit())),
            MulLitM4 => float(format!("({} * 4.0f)", lit())),
            MulLitD2 => float(format!("({} * 0.5f)", lit())),
            MulAdd => float(sum(false)),
            MulAddM2 => float(format!("({} * 2.0f)", sum(false))),
            MulAddM4 => float(format!("({} * 4.0f)", sum(false))),
            MulAddD2 => float(format!("({} * 0.5f)", sum(false))),
            MulAddIeee => float(sum(true)),
            MulAddIeeeM2 => float(format!("({} * 2.0f)", sum(true))),
            MulAddIeeeM4 => float(format!("({} * 4.0f)", sum(true))),
            MulAddIeeeD2 => float(format!("({} * 0.5f)", sum(true))),
            CndE => choose(format!("({} == 0.0f)", f(0))),
            CndGt => choose(format!("({} > 0.0f)", f(0))),
            CndGe => choose(format!("({} >= 0.0f)", f(0))),
            CndEInt => choose(format!("({} == 0i)", s(0))),
            CndGtInt => choose(format!("({} > 0i)", s(0))),
            CndGeInt => choose(format!("({} >= 0i)", s(0))),
            PredSetInv | PredSetPop | PredSetClr | PredSetRestore => {
                let (condition, value) = match alu.op {
                    PredSetInv => (
                        format!("({} == 1.0f)", f(0)),
                        format!("select({0}, 1.0f, {0} == 0.0f)", f(0)),
                    ),
                    PredSetPop => (
                        format!("({} <= {})", f(0), f(1)),
                        format!("({} - {})", f(0), f(1)),
                    ),
                    PredSetClr => ("false".into(), "MAXIMUM".into()),
                    _ => (format!("({} == 0.0f)", f(0)), f(0)),
                };
                let name = self.name();
                line!(self, "let c{name} = {condition};");
                effects.push((slot, format!("c{name}")));
                float(format!("select({value}, 0.0f, c{name})"))
            }
            op => Err(format!("unsupported {op:?}")),
        }
    }

    // Exports and memory.

    /// A component of an instruction that selects them.
    fn chosen(&mut self, place: &Result<String, u32>, select: Select, one: u32) -> Val {
        match select {
            Select::Zero | Select::Mask => Val::word(0),
            Select::One => Val::word(one),
            select => self.read_at(place, select as u32),
        }
    }

    fn export(&mut self, export: &Export) -> Result<(), String> {
        for i in 0..export.count {
            let gpr = self.check(export.gpr, i)?;
            let to = export.first + i;
            let (target, bits) = match (export.target, self.role) {
                (Target::Color, Role::Fragment) => {
                    let to = match self.setup.color_mask {
                        Some(mask) => {
                            let mut fields = (0..8).filter(|i| mask >> (4 * i) & 15 != 0);
                            match fields.nth(to as usize) {
                                Some(field) => field,
                                // The program exports more than the color block takes.
                                None => continue,
                            }
                        }
                        None => to,
                    };
                    self.colors |= 1 << to;
                    let kind = self.setup.colors[to as usize & 7];
                    (format!("color{to}"), kind != Number::Float)
                }
                (Target::Depth, Role::Fragment) => {
                    self.depth = true;
                    ("depth".into(), false)
                }
                (Target::Position, Role::Vertex | Role::Copy) => {
                    self.positions |= 1 << to;
                    if !self.uses_position(to) {
                        continue;
                    }
                    let number = if to == 0 {
                        String::new()
                    } else {
                        to.to_string()
                    };
                    (format!("position{number}"), false)
                }
                (Target::Parameter, Role::Vertex | Role::Copy) => {
                    let links = self.links.unwrap_or_default();
                    if !links.iter().any(|link| link.parameter == Some(to)) {
                        continue;
                    }
                    self.parameters |= 1 << to;
                    (format!("parameter{to}"), false)
                }
                // Only the memory writes of these count.
                (Target::Position | Target::Parameter, Role::Stream | Role::Export) => continue,
                (target, _) => return Err(format!("{target:?} export in this stage")),
            };
            let place = self.select(gpr);
            let mut parts = vec![];
            for select in export.select {
                let value = self.chosen(&place, select, 1f32.to_bits());
                parts.push(if bits { value.u() } else { value.f() });
            }
            if export.select.contains(&Select::Mask) {
                for ((component, select), part) in COMPONENTS.iter().zip(export.select).zip(parts) {
                    if select != Select::Mask {
                        line!(self, "{target}.{component} = {part};");
                    }
                }
            } else {
                let vector = if bits { "vec4<u32>" } else { "vec4<f32>" };
                line!(self, "{target} = {vector}({});", parts.join(", "));
            }
        }
        Ok(())
    }

    /// Number of vectors to keep for the scratch or reduction buffer.
    fn memory_size(
        &mut self,
        which: usize,
        base: u32,
        size: u32,
        count: u32,
    ) -> Result<(), String> {
        let end = base + size.max(count);
        if end > 1024 {
            return Err(format!("scratch buffer of {end} vectors"));
        }
        self.memory[which] = self.memory[which].max(end);
        Ok(())
    }

    fn memory_write(&mut self, write: &Memory) -> Result<(), String> {
        let mut offset = match write.index {
            Some(index) => {
                let value = self.read(index, 0).u();
                format!(" + {value}")
            }
            None => String::new(),
        };
        if write.loop_index {
            offset += " + bitcast<u32>(index)";
        }
        let mask = write.mask & 0xf;
        let last = 32 - mask.leading_zeros();
        // Vectors may have elements of one word.
        let words = write.element_words.max(last);
        let target = match write.buffer {
            Buffer::Scratch | Buffer::Reduction => {
                let which = usize::from(write.buffer == Buffer::Reduction);
                let size = if write.index.is_some() || write.loop_index {
                    write.size
                } else {
                    write.count
                };
                self.memory_size(which, write.base, size, write.count)?;
                let name = ["scratch", "reduction"][which];
                for i in 0..write.count {
                    let gpr = self.check(write.gpr, i)?;
                    let place = self.select(gpr);
                    let at = write.base + i;
                    for (c, component) in COMPONENTS.iter().enumerate() {
                        if mask >> c & 1 != 0 {
                            let value = self.read_at(&place, c as u32).u();
                            line!(self, "{name}[{at}u{offset}].{component} = {value};");
                        }
                    }
                }
                return Ok(());
            }
            Buffer::Ring => match self.role {
                Role::Export => "export_ring",
                Role::Geometry => "vertex_ring",
                _ => return Err("ring write without a geometry program".into()),
            },
            stream => {
                let stream = stream as u32 - Buffer::Stream0 as u32;
                self.streams |= 1 << stream;
                if self.role != Role::Stream {
                    return Ok(());
                }
                let name = self.name();
                line!(
                    self,
                    "let o{name} = streams.offsets.{c} + number * streams.strides.{c};\n\
                     if o{name} + streams.strides.{c} <= streams.ends.{c} {{",
                    c = COMPONENTS[stream as usize & 3]
                );
                self.memory_words(write, &format!("stream{stream}"), words, |at| {
                    format!("o{name} + {at}u{offset}")
                })?;
                line!(self, "}}");
                return Ok(());
            }
        };
        let elements = match offset.as_str() {
            "" => String::new(),
            offset if write.element_words == 1 => offset.to_owned(),
            offset => format!(" + (0u{offset}) * {}u", write.element_words),
        };
        let (start, item) = match (self.role, self.sizes) {
            (Role::Export, Some(sizes)) => ("item + ".to_owned(), sizes.input_words),
            // The program itself puts its vertices behind each other. To emit one only
            // counts it.
            (_, Some(sizes)) => (String::new(), sizes.max_vertices * sizes.output_words),
            _ => return Err("ring write without a geometry program".into()),
        };
        let end = write.base + (write.count - 1) * words + last;
        if end > item && offset.is_empty() {
            return Err(format!("ring write to word {end} of {item}"));
        }
        self.memory_words(write, target, words, |at| format!("{start}{at}u{elements}"))
    }

    /// Writes single words.
    fn memory_words(
        &mut self,
        write: &Memory,
        target: &str,
        words: u32,
        at: impl Fn(u32) -> String,
    ) -> Result<(), String> {
        for i in 0..write.count {
            let gpr = self.check(write.gpr, i)?;
            let place = self.select(gpr);
            for component in (0..4).filter(|c| write.mask >> c & 1 != 0) {
                let value = self.read_at(&place, component).u();
                let at = at(write.base + i * words + component);
                line!(self, "{target}[{at}] = {value};");
            }
        }
        Ok(())
    }

    fn memory_read(&mut self, read: &MemoryRead) -> Result<(), String> {
        if read.op > 1 {
            return Err("scatter read".into());
        }
        let which = read.op as usize;
        let offset = match read.index {
            Some((gpr, component)) => {
                let gpr = self.check(gpr, 0)?;
                let place = self.select(gpr);
                format!(" + {}", self.read_at(&place, component).u())
            }
            None => String::new(),
        };
        let size = if read.index.is_some() {
            read.size
        } else {
            read.count
        };
        self.memory_size(which, read.base, size, read.count)?;
        for i in 0..read.count {
            let gpr = self.check(read.destination, i)?;
            let name = self.name();
            line!(
                self,
                "let t{name} = {}[{}u{offset}];",
                ["scratch", "reduction"][which],
                read.base + i
            );
            let values = COMPONENTS.map(|c| Val::new(Kind::Uint, format!("t{name}.{c}")));
            self.deliver(gpr, read.select, &values, 1f32.to_bits());
        }
        Ok(())
    }

    /// Writes the result of a fetch.
    fn deliver(&mut self, gpr: Gpr, select: [Select; 4], values: &[Val; 4], one: u32) {
        let place = self.select(gpr);
        for (component, select) in select.into_iter().enumerate() {
            let value = match select {
                Select::Mask => continue,
                Select::Zero => Val::word(0),
                Select::One => Val::word(one),
                select => values[select as usize & 3].clone(),
            };
            self.write_at(&place, component as u32, &value);
        }
    }

    fn vertex_fetch(&mut self, fetch: &VertexFetch) -> Result<(), String> {
        let super::latte::Destination::Gpr(destination) = fetch.destination else {
            return Err("semantic fetch in the program".into());
        };
        self.check(destination, 0)?;
        let source = self.check(fetch.source, 0)?;
        let place = self.select(source);
        let index = self.read_at(&place, fetch.source_component).u();
        let is_block = (128..144).contains(&fetch.buffer);
        let ring = match self.role {
            Role::Geometry if !is_block => Some("export_ring"),
            Role::Copy => Some("vertex_ring"),
            _ if is_block => None,
            _ => return Err(format!("vertex fetch from buffer {}", fetch.buffer)),
        };
        let name = self.name();
        let vector = [Kind::Float; 4];
        let values: [Val; 4] = if let Some(ring) = ring {
            // The register has the offset of the item in words.
            line!(self, "let t{name} = {index} + {}u;", fetch.offset / 4);
            std::array::from_fn(|i| Val::new(Kind::Uint, format!("{ring}[t{name} + {i}u]")))
        } else {
            let range = self.range(self.role.constants(), fetch.buffer - 128);
            let stride = if fetch.no_stride { 0 } else { 16 };
            match &fetch.format {
                None if fetch.offset % 16 == 0 => {
                    line!(
                        self,
                        "let t{name} = vector(b{range}, bitcast<i32>({index}{} + {}u));",
                        if stride == 0 { " * 0u" } else { "" },
                        fetch.offset / 16
                    );
                    let mut kinds = vector.into_iter();
                    COMPONENTS.map(|c| {
                        Val::new(kinds.next().unwrap_or(Kind::Float), format!("t{name}.{c}"))
                    })
                }
                format => {
                    let plain = VertexFormat {
                        data: 35,
                        number: NumberFormat::Scaled,
                        signed: true,
                        no_zero: false,
                        endian: Endian::None,
                    };
                    let format = format.as_ref().unwrap_or(&plain);
                    line!(
                        self,
                        "let t{name} = {index} * {stride}u + {}u;",
                        fetch.offset
                    );
                    self.unpack(name, range, format)?
                }
            }
        };
        let one = match &fetch.format {
            Some(f) if f.number == NumberFormat::Integer && !is_float(f.data) => 1,
            _ => 1f32.to_bits(),
        };
        self.deliver(destination, fetch.select, &values, one);
        Ok(())
    }

    /// Components of a vertex format from the byte address `t{name}`.
    fn unpack(
        &mut self,
        name: u32,
        range: usize,
        format: &VertexFormat,
    ) -> Result<[Val; 4], String> {
        let sizes: &[u32] = match format.data {
            1 => &[8],
            2 => &[4, 4],
            5 | 6 => &[16],
            7 => &[8, 8],
            8 => &[5, 6, 5],
            10 => &[4, 4, 4, 4],
            13 | 14 => &[32],
            15 | 16 => &[16, 16],
            25 => &[10, 10, 10, 2],
            26 => &[8, 8, 8, 8],
            27 => &[2, 10, 10, 10],
            29 | 30 => &[32, 32],
            31 | 32 => &[16, 16, 16, 16],
            34 | 35 => &[32, 32, 32, 32],
            47 | 48 => &[32, 32, 32],
            data => return Err(format!("vertex format {data}")),
        };
        let words = sizes.iter().sum::<u32>().div_ceil(32);
        for i in 0..words {
            let swap = match format.endian {
                Endian::None => "word_none",
                Endian::Swap8In16 => "swap_halves",
                Endian::Swap8In32 => "swap_word",
            };
            line!(
                self,
                "let w{name}_{i} = {swap}(fetch_word(b{range}, t{name} + {}u));",
                4 * i
            );
        }
        let mut values = std::array::from_fn(|_| Val::word(0));
        let mut at = 0;
        for (value, &size) in values.iter_mut().zip(sizes) {
            let word = format!("w{name}_{}", at / 32);
            let first = at % 32;
            at += size;
            if is_float(format.data) {
                *value = if size == 32 {
                    Val::new(Kind::Uint, word)
                } else {
                    let part = ["x", "y"][first as usize / 16];
                    Val::new(Kind::Float, format!("unpack2x16float({word}).{part}"))
                };
                continue;
            }
            let part = |word: String| {
                if size == 32 {
                    word
                } else {
                    format!("extractBits({word}, {first}u, {size}u)")
                }
            };
            let text = if format.signed {
                part(format!("bitcast<i32>({word})"))
            } else {
                part(word)
            };
            let largest = if format.signed {
                (1u64 << (size - 1)) - 1
            } else {
                (1u64 << size) - 1
            } as f32;
            *value = match format.number {
                NumberFormat::Integer if format.signed => Val::new(Kind::Sint, text),
                NumberFormat::Integer => Val::new(Kind::Uint, text),
                NumberFormat::Scaled => Val::new(Kind::Float, format!("f32({text})")),
                NumberFormat::Normalized if format.signed && format.no_zero => Val::new(
                    Kind::Float,
                    format!("((f32({text}) * 2.0f + 1.0f) / {:?}f)", largest * 2.0 + 1.0),
                ),
                NumberFormat::Normalized => Val::new(
                    Kind::Float,
                    format!("max(f32({text}) / {largest:?}f, -1.0f)"),
                ),
            };
        }
        Ok(values)
    }

    // Textures.

    fn texture(&mut self, fetch: &TextureFetch) -> Result<(), String> {
        use TextureOp::*;
        if fetch.alternate {
            return Err("texture of the previous stage".into());
        }
        if fetch.select == [Select::Mask; 4]
            && !matches!(
                fetch.op,
                SetGradientsH | SetGradientsV | KeepGradients | SetCubeIndex
            )
        {
            return Ok(());
        }
        // Gradients come from the registers of all pixels of a quad, active or not.
        if self.guard.is_none() || !has_derivatives(fetch.op) {
            return self.guarded(|stage| {
                let values = stage.texture_values(fetch)?;
                stage.texture_results(fetch, values)
            });
        }
        let values = self.texture_values(fetch)?;
        self.guarded(|stage| stage.texture_results(fetch, values))
    }

    fn texture_results(
        &mut self,
        fetch: &TextureFetch,
        values: Option<([Val; 4], u32)>,
    ) -> Result<(), String> {
        let Some((values, one)) = values else {
            return Ok(());
        };
        let gpr = self.check(fetch.destination, 0)?;
        self.deliver(gpr, fetch.select, &values, one);
        Ok(())
    }

    /// The components after the swizzle of the texture, and the bits of 1.
    fn texture_values(&mut self, fetch: &TextureFetch) -> Result<Option<([Val; 4], u32)>, String> {
        use TextureOp::*;
        const ONE: u32 = 1f32.to_bits();
        let source = self.check(fetch.source, 0)?;
        let place = self.select(source);
        let integer = matches!(fetch.op, Load | GetInfo);
        let one = if integer { 1 } else { ONE };
        let at: [Val; 4] =
            std::array::from_fn(|i| self.chosen(&place, fetch.source_select[i], one));
        let name = self.name();
        let vector = |kind| COMPONENTS.map(|c| Val::new(kind, format!("t{name}.{c}")));
        let all = |values: &[Val; 4]| {
            let parts: Vec<_> = values.iter().map(Val::f).collect();
            format!("vec4<f32>({})", parts.join(", "))
        };
        match fetch.op {
            GetSampleCount => return Ok(Some((std::array::from_fn(|_| Val::word(1)), 1))),
            Pass => return Ok(Some((at, ONE))),
            SetCubeIndex => {
                self.cube_index = true;
                line!(self, "cube_index = {};", at[2].f());
                return Ok(None);
            }
            SetGradientsH | SetGradientsV => {
                self.gradients = true;
                let axis = if fetch.op == SetGradientsH { "h" } else { "v" };
                line!(self, "gradient_{axis} = {};", all(&at));
                return Ok(None);
            }
            GetGradientsH | GetGradientsV | KeepGradients if !self.fragment() => {
                return Ok(Some((std::array::from_fn(|_| Val::word(0)), ONE)));
            }
            GetGradientsH | GetGradientsV => {
                let function = if fetch.op == GetGradientsH {
                    "dpdx"
                } else {
                    "dpdy"
                };
                line!(self, "let t{name} = {function}({});", all(&at));
                return Ok(Some((vector(Kind::Float), ONE)));
            }
            KeepGradients => {
                self.gradients = true;
                let coordinates = all(&at);
                line!(self, "let t{name} = {coordinates};");
                line!(
                    self,
                    "let q{name} = dpdx(t{name});\nlet y{name} = dpdy(t{name});"
                );
                let guard = self.guard.clone().unwrap_or_else(|| "true".into());
                line!(
                    self,
                    "if {guard} {{ gradient_h = q{name}; gradient_v = y{name}; }}"
                );
                return Ok(Some((vector(Kind::Float), ONE)));
            }
            _ => {}
        }
        let textures = &self.setup.textures[usize::from(self.fragment())];
        let texture = match self.role {
            Role::Geometry | Role::Copy => return Err("texture in a geometry program".into()),
            _ => textures.iter().find(|t| t.unit == fetch.texture).copied(),
        };
        let Some(texture) = texture else {
            self.missing |= 1u32.checked_shl(fetch.texture).unwrap_or(0);
            return Ok(Some((std::array::from_fn(|_| Val::word(0)), ONE)));
        };
        let code = self.sample(name, fetch, texture, &at)?;
        let bits = matches!(texture.kind, TextureKind::Uint | TextureKind::Sint);
        let kind = match texture.kind {
            TextureKind::Uint => Kind::Uint,
            TextureKind::Sint => Kind::Sint,
            _ => Kind::Float,
        };
        let compare = fetch.op as u32 >= SampleC as u32;
        let (values, one) = match fetch.op {
            GetInfo => {
                line!(self, "let t{name} = {code};");
                return Ok(Some((vector(Kind::Uint), 1)));
            }
            GetLod | GetLerp => {
                line!(self, "let t{name} = {code};");
                return Ok(Some((vector(Kind::Float), ONE)));
            }
            Gather => {
                line!(self, "let t{name} = {code};");
                let [x, y, z, w] = vector(kind);
                return Ok(Some(([z, x, y, w], if bits { 1 } else { ONE })));
            }
            _ if compare || texture.kind == TextureKind::Depth => {
                line!(self, "let t{name} = {code};");
                let value = Val::new(Kind::Float, format!("t{name}"));
                ([value, Val::word(0), Val::word(0), Val::word(ONE)], ONE)
            }
            _ => {
                line!(self, "let t{name} = {code};");
                (vector(kind), if bits { 1 } else { ONE })
            }
        };
        // Other numbers than those of the manual read as 0.
        let swizzled = texture.swizzle.map(|part| match part & 7 {
            part @ 0..=3 => values[usize::from(part)].clone(),
            5 => Val::word(one),
            _ => Val::word(0),
        });
        Ok(Some((swizzled, one)))
    }

    /// An expression with four components, or one of a depth texture or comparison.
    fn sample(
        &mut self,
        name: u32,
        fetch: &TextureFetch,
        texture: Texture,
        at: &[Val; 4],
    ) -> Result<String, String> {
        use TextureOp::*;
        let binding = |kind, unit| Binding {
            fragment: self.role == Role::Fragment,
            kind,
            unit,
        };
        if texture.unit > 31 || fetch.sampler > 31 {
            return Err(format!(
                "texture unit {} with sampler {}",
                texture.unit, fetch.sampler
            ));
        }
        let bound = binding(BindingKind::Texture, texture.unit);
        let compare = fetch.op as u32 >= SampleC as u32;
        let depth = texture.kind == TextureKind::Depth;
        let dimension = texture.dimension;
        let shape = match dimension {
            Dimension::D1 | Dimension::D2 => "2d",
            Dimension::D1Array | Dimension::D2Array => "2d_array",
            Dimension::D3 => "3d",
            Dimension::Cube => "cube",
            Dimension::CubeArray => "cube_array",
        };
        let declaration = match texture.kind {
            TextureKind::Depth if dimension == Dimension::D3 => {
                return Err("depth texture with three dimensions".into());
            }
            TextureKind::Depth => format!("texture_depth_{shape}"),
            TextureKind::Float => format!("texture_{shape}<f32>"),
            TextureKind::Uint => format!("texture_{shape}<u32>"),
            TextureKind::Sint => format!("texture_{shape}<i32>"),
        };
        if fetch.op == Load && dimension.is_cube() {
            return Err("LD of a cube".into());
        }
        self.bindings.insert(bound, declaration);
        let t = bound.name();
        let volume = dimension == Dimension::D3;
        let flat = matches!(dimension, Dimension::D1 | Dimension::D1Array);
        let levels = format!("textureNumLevels({t})");
        if fetch.op == GetInfo {
            let level = format!("min({}, {levels} - 1u)", at[0].u());
            line!(self, "let e{name} = textureDimensions({t}, {level});");
            let last = if dimension.is_array() {
                format!("textureNumLayers({t})")
            } else if volume {
                format!("e{name}.z")
            } else {
                "1u".into()
            };
            return Ok(format!("vec4<u32>(e{name}.xy, {last}, {levels})"));
        }
        let layer_of = if flat { &at[1] } else { &at[2] };
        // Pairs of half texels are whole texels.
        let offsets = match dimension {
            _ if dimension.is_cube() => [0; 3],
            Dimension::D1 | Dimension::D1Array => [fetch.offset[0], 0, 0],
            Dimension::D3 => fetch.offset,
            _ => [fetch.offset[0], fetch.offset[1], 0],
        };
        let whole = offsets.iter().all(|o| o % 2 == 0);
        let offset = (whole && offsets != [0; 3]).then(|| {
            let [x, y, z] = offsets.map(|o| o / 2);
            if volume {
                format!("vec3<i32>({x}, {y}, {z})")
            } else {
                format!("vec2<i32>({x}, {y})")
            }
        });
        if fetch.op == Load {
            let place = match dimension {
                Dimension::D1 | Dimension::D1Array => format!("vec2<i32>({}, 0)", at[0].i()),
                Dimension::D3 => {
                    format!("vec3<i32>({}, {}, {})", at[0].i(), at[1].i(), at[2].i())
                }
                _ => format!("vec2<i32>({}, {})", at[0].i(), at[1].i()),
            };
            let offset = offset.map(|o| format!(" + {o}")).unwrap_or_default();
            let layer = if dimension.is_array() {
                format!("{}, ", layer_of.i())
            } else {
                String::new()
            };
            return Ok(format!(
                "textureLoad({t}, {place}{offset}, {layer}{})",
                at[3].i()
            ));
        }

        // Coordinates in texels are scaled to the size.
        let axes = match dimension {
            Dimension::D1 | Dimension::D1Array => 1,
            Dimension::D3 => 3,
            _ => 2,
        };
        let is_scaled = !dimension.is_cube() && fetch.normalized[..axes].contains(&false);
        let is_moved = !whole;
        let integer = matches!(texture.kind, TextureKind::Uint | TextureKind::Sint);
        let needs_size = is_scaled || is_moved || matches!(fetch.op, GetLod | GetLerp);
        let size = format!("e{name}");
        if needs_size || integer {
            let vector = if volume { "vec3<f32>" } else { "vec2<f32>" };
            line!(self, "let {size} = {vector}(textureDimensions({t}));");
        }
        let coordinate = |i: usize| {
            if flat && i == 1 {
                return "0.5f".to_owned();
            }
            let component = COMPONENTS[i];
            let mut text = at[i].f();
            if !fetch.normalized[i] {
                text = format!("{text} / {size}.{component}");
            }
            if is_moved && offsets[i] != 0 {
                text = format!(
                    "{text} + {:?}f / {size}.{component}",
                    offsets[i] as f32 / 2.0
                );
            }
            text
        };
        let place = if dimension.is_cube() {
            let place = format!("vec3<f32>({}, {}, {})", at[0].f(), at[1].f(), at[2].f());
            line!(self, "let j{name} = {place};");
            format!("cube_direction(j{name})")
        } else if volume {
            format!(
                "vec3<f32>({}, {}, {})",
                coordinate(0),
                coordinate(1),
                coordinate(2)
            )
        } else {
            format!("vec2<f32>({}, {})", coordinate(0), coordinate(1))
        };
        let layer = match dimension {
            Dimension::CubeArray => {
                self.cube_index = true;
                ", i32(floor(cube_index + 0.5f))".into()
            }
            _ if dimension.is_array() => match layer_of.known {
                Some(_) => format!(", i32({})", layer_of.clone().opaque().f()),
                None => format!(", i32(floor({} + 0.5f))", layer_of.f()),
            },
            _ => String::new(),
        };
        let offset = offset.map(|o| format!(", {o}")).unwrap_or_default();

        if fetch.op == GetLod {
            if !self.fragment() {
                return Ok("vec4<f32>()".into());
            }
            let edge = if dimension.is_cube() {
                // A side of the cube is two units wide.
                format!("({place} * 0.5f * {size}.x)")
            } else {
                format!("({place} * {size})")
            };
            line!(
                self,
                "let x{name} = dpdx({edge});\nlet y{name} = dpdy({edge});\n\
                 let l{name} = 0.5f * log2(max(max(dot(x{name}, x{name}), dot(y{name}, y{name})), 1e-20f));"
            );
            return Ok(format!(
                "vec4<f32>(clamp(l{name}, 0.0f, f32({levels} - 1u)), l{name}, 0.0f, 0.0f)"
            ));
        }
        if fetch.op == GetLerp {
            if dimension.is_cube() {
                return Ok("vec4<f32>()".into());
            }
            let rest = if volume { "0.0f" } else { "0.0f, 0.0f" };
            return Ok(format!("vec4<f32>(fract({place} * {size} - 0.5f), {rest})"));
        }
        if integer && fetch.op != Gather {
            // There is no filter for integers.
            if dimension.is_cube() {
                return Err("integer texture as a cube".into());
            }
            let vector = if volume { "vec3<i32>" } else { "vec2<i32>" };
            let level = match fetch.op {
                SampleL => format!("i32({} + 0.5f)", at[3].clone().opaque().f()),
                _ => "0i".into(),
            };
            let offset = offset.replacen(", ", " + ", 1);
            let layer = layer.replacen(", ", "", 1);
            let layer = if layer.is_empty() {
                layer
            } else {
                layer + ", "
            };
            let value = format!(
                "textureLoad({t}, clamp({vector}(floor({place} * {size})){offset}, {vector}(), \
                 {vector}({size}) - 1i), {layer}{level})"
            );
            if !compare {
                return Ok(value);
            }
            return Ok(self.compare(name, fetch, &format!("f32({value}.x)"), &at[3].f()));
        }

        let by_sampler = compare && depth;
        let sampler = binding(
            if by_sampler {
                BindingKind::Comparison
            } else {
                BindingKind::Sampler
            },
            fetch.sampler,
        );
        let kind = if by_sampler {
            "sampler_comparison"
        } else {
            "sampler"
        };
        self.bindings.insert(sampler, kind.into());
        let s = sampler.name();
        let start = format!("{t}, {s}, {place}{layer}");
        if fetch.op == Gather {
            if volume {
                return Ok(match texture.kind {
                    TextureKind::Uint => "vec4<u32>()".into(),
                    TextureKind::Sint => "vec4<i32>()".into(),
                    _ => "vec4<f32>()".into(),
                });
            }
            let component = texture.swizzle[0] & 7;
            let vector = match texture.kind {
                TextureKind::Uint => "vec4<u32>",
                TextureKind::Sint => "vec4<i32>",
                _ => "vec4<f32>",
            };
            return Ok(match component {
                0..=3 if !depth => format!("textureGather({component}, {start}{offset})"),
                0 => format!("textureGather({start}{offset})"),
                5 => format!("{vector}(1)"),
                _ => format!("{vector}()"),
            });
        }
        // The variants have the same order with and without comparison.
        let variant = fetch.op as u32 & 7;
        let sampler_bias = self.setup.lod_bias[usize::from(self.fragment())]
            .iter()
            .find(|(unit, _)| *unit == fetch.sampler)
            .map_or(0, |(_, bias)| *bias);
        let bias = fetch.lod_bias as f32 / 16.0 + sampler_bias as f32 / 64.0;
        // Only fragments have derivatives.
        let automatic = matches!(variant, 0 | 2) && self.fragment();
        let reference = at[3].f();
        if by_sampler {
            return Ok(if automatic {
                format!("textureSampleCompare({start}, {reference}{offset})")
            } else {
                format!("textureSampleCompareLevel({start}, {reference}{offset})")
            });
        }
        let gradients = matches!(variant, 4 | 6);
        let value = if automatic && bias != 0.0 && !depth {
            format!("textureSampleBias({start}, {bias:?}f{offset})")
        } else if automatic {
            format!("textureSample({start}{offset})")
        } else if gradients && !depth && self.fragment() || gradients && !depth && self.gradients {
            self.gradients = true;
            let factor = if bias == 0.0 {
                String::new()
            } else {
                format!(" * {:?}f", bias.exp2())
            };
            let slopes = ["h", "v"].map(|axis| {
                if dimension.is_cube() {
                    // Differences on the side of the cube.
                    format!(
                        "(cube_direction(j{name} + vec3<f32>(gradient_{axis}.xy, 0.0f)) - {place}){factor}"
                    )
                } else {
                    let parts = if volume { "xyz" } else { "xy" };
                    let scale = if is_scaled {
                        format!(" / {size}")
                    } else {
                        String::new()
                    };
                    format!("gradient_{axis}.{parts}{scale}{factor}")
                }
            });
            format!(
                "textureSampleGrad({start}, {}, {}{offset})",
                slopes[0], slopes[1]
            )
        } else {
            // The reference takes the place of the level in comparisons.
            let level = match variant {
                1 | 5 if !compare && depth => {
                    format!("i32({} + 0.5f)", at[3].clone().opaque().f())
                }
                1 | 5 if !compare && bias != 0.0 => format!("{reference} + {bias:?}f"),
                1 | 5 if !compare => reference.clone(),
                _ if depth => "0i".into(),
                _ => "0.0f".into(),
            };
            format!("textureSampleLevel({start}, {level}{offset})")
        };
        if !compare {
            return Ok(value);
        }
        Ok(self.compare(name, fetch, &format!("{value}.x"), &reference))
    }

    /// Compares a value like the sampler does with a depth texture.
    fn compare(&mut self, name: u32, fetch: &TextureFetch, value: &str, with: &str) -> String {
        let stage = usize::from(self.fragment());
        let function = self.setup.comparisons[stage]
            .iter()
            .find(|(unit, _)| *unit == fetch.sampler)
            .map_or(Compare::LessEqual, |(_, function)| *function);
        line!(self, "let z{name} = {value};");
        let test = function.text(with, &format!("z{name}"));
        format!("select(0.0f, 1.0f, {test})")
    }
}

fn is_float(data: u32) -> bool {
    matches!(data, 6 | 14 | 16 | 30 | 32 | 35 | 48)
}

/// The result depends on the coordinates of the neighbors.
fn has_derivatives(op: TextureOp) -> bool {
    use TextureOp::*;
    matches!(
        op,
        Sample
            | SampleLb
            | SampleC
            | SampleCLb
            | GetLod
            | GetGradientsH
            | GetGradientsV
            | KeepGradients
    )
}

/// Operator and type of the operands.
fn comparison(op: AluOp) -> Option<(&'static str, Number)> {
    use AluOp::*;
    use Number::*;
    Some(match op {
        SetE | SetEDx10 | PredSetE | PredSetEPush | KillE => ("==", Float),
        SetGt | SetGtDx10 | PredSetGt | PredSetGtPush | KillGt => (">", Float),
        SetGe | SetGeDx10 | PredSetGe | PredSetGePush | KillGe => (">=", Float),
        SetNe | SetNeDx10 | PredSetNe | PredSetNePush | KillNe => ("!=", Float),
        SetEInt | PredSetEInt | PredSetEPushInt | KillEInt => ("==", Sint),
        SetGtInt | PredSetGtInt | PredSetGtPushInt | KillGtInt => (">", Sint),
        SetGeInt | PredSetGeInt | PredSetGePushInt | KillGeInt => (">=", Sint),
        SetNeInt | PredSetNeInt | PredSetNePushInt | KillNeInt => ("!=", Sint),
        PredSetLtPushInt => ("<", Sint),
        PredSetLePushInt => ("<=", Sint),
        SetGtUint | PredSetGtUint | KillGtUint => (">", Uint),
        SetGeUint | PredSetGeUint | KillGeUint => (">=", Uint),
        _ => return None,
    })
}

const PRELUDE: &str = r"diagnostic(off, derivative_uniformity);
struct Draw {
    ranges: array<vec4<u32>, 17>,
    loops: array<vec4<u32>, 16>,
    scale: vec4<f32>,
    offset: vec4<f32>,
    state: vec2<u32>,
    alpha_reference: f32,
    pixel: f32,
    point: vec4<f32>,
    geometry_ranges: array<vec4<u32>, 9>,
    geometry_loops: array<vec4<u32>, 8>,
}
@group(0) @binding(0) var<uniform> draw: Draw;
@group(0) @binding(1) var<storage, read> constants: array<vec4<u32>>;

const MAXIMUM = 3.40282346638528859812e38f;
";

/// A function for the modules: name, functions it uses, and text.
type Helper = (&'static str, &'static [&'static str], &'static str);

const HELPERS: [Helper; 24] = [
    (
        "vector",
        &[],
        r"fn vector(range: vec2<u32>, at: i32) -> vec4<f32> {
    let place = bitcast<u32>(at);
    return bitcast<vec4<f32>>(select(vec4<u32>(), constants[range.x + place], place < range.y));
}
",
    ),
    (
        "fetch_word",
        &["vector"],
        r"fn fetch_word(range: vec2<u32>, at: u32) -> u32 {
    return bitcast<u32>(vector(range, i32(at >> 4u))[(at >> 2u) & 3u]);
}
",
    ),
    (
        "word_none",
        &[],
        r"fn word_none(value: u32) -> u32 { return value; }
",
    ),
    (
        "swap_word",
        &[],
        r"fn swap_word(value: u32) -> u32 {
    return ((value & 0xff00ff00u) >> 8u | (value & 0xff00ffu) << 8u) >> 16u
        | ((value & 0xff00ff00u) >> 8u | (value & 0xff00ffu) << 8u) << 16u;
}
",
    ),
    (
        "swap_halves",
        &[],
        r"fn swap_halves(value: u32) -> u32 {
    return (value & 0xff00ff00u) >> 8u | (value & 0xff00ffu) << 8u;
}
",
    ),
    (
        "word",
        &[],
        r"fn word(bits: u32) -> u32 { return bits; }
",
    ),
    (
        "raw",
        &[],
        r"fn raw(bits: u32) -> f32 { return bitcast<f32>(bits); }
",
    ),
    (
        "mul",
        &[],
        r"fn mul(a: f32, b: f32) -> f32 {
    return select(a * b, 0.0, a == 0.0 || b == 0.0);
}
",
    ),
    (
        "mul_lit",
        &["mul"],
        r"fn mul_lit(a: f32, b: f32, c: f32) -> f32 {
    if b > -MAXIMUM && c > 0.0 { return mul(a, b); }
    return -MAXIMUM;
}
",
    ),
    (
        "max_number",
        &[],
        r"fn max_number(a: f32, b: f32) -> f32 {
    return select(select(b, a, a >= b), a, b != b);
}
",
    ),
    (
        "min_number",
        &[],
        r"fn min_number(a: f32, b: f32) -> f32 {
    return select(select(b, a, a < b), a, b != b);
}
",
    ),
    (
        "infinity",
        &[],
        r"fn infinity(sign: f32) -> f32 {
    return bitcast<f32>((bitcast<u32>(sign) & 0x80000000u) | 0x7f800000u);
}
",
    ),
    (
        "reciprocal",
        &["infinity"],
        r"fn reciprocal(value: f32) -> f32 {
    if value == 0.0 { return infinity(value); }
    return 1.0 / value;
}
",
    ),
    (
        "reciprocal_root",
        &["infinity"],
        r"fn reciprocal_root(value: f32) -> f32 {
    if value == 0.0 { return infinity(value); }
    return inverseSqrt(value);
}
",
    ),
    (
        "logarithm",
        &["infinity"],
        r"fn logarithm(value: f32) -> f32 {
    if value == 0.0 { return infinity(-1.0); }
    return log2(value);
}
",
    ),
    (
        "clamp_max",
        &[],
        r"fn clamp_max(value: f32) -> f32 {
    let bits = bitcast<u32>(value);
    if (bits & 0x7fffffffu) == 0x7f800000u { return bitcast<f32>(bits - 1u); }
    return value;
}
",
    ),
    (
        "clamp_zero",
        &[],
        r"fn clamp_zero(value: f32) -> f32 {
    let bits = bitcast<u32>(value);
    if (bits & 0x7fffffffu) == 0x7f800000u { return bitcast<f32>(bits & 0x80000000u); }
    return value;
}
",
    ),
    (
        "address_value",
        &[],
        r"fn address_value(value: f32) -> i32 {
    return i32(select(-256.0, value, value >= -256.0 && value <= 255.0));
}
",
    ),
    (
        "mul_high",
        &[],
        r"fn mul_high(a: u32, b: u32) -> u32 {
    let low = (a & 0xffffu) * (b & 0xffffu);
    let left = (a >> 16u) * (b & 0xffffu) + (low >> 16u);
    let right = (a & 0xffffu) * (b >> 16u) + (left & 0xffffu);
    return (a >> 16u) * (b >> 16u) + (left >> 16u) + (right >> 16u);
}
",
    ),
    (
        "mul_high_signed",
        &["mul_high"],
        r"fn mul_high_signed(a: u32, b: u32) -> u32 {
    let high = mul_high(a, b);
    return high - select(0u, b, (a >> 31u) == 1u) - select(0u, a, (b >> 31u) == 1u);
}
",
    ),
    (
        "reciprocal_uint",
        &[],
        r"fn reciprocal_uint(value: u32) -> u32 {
    if value < 2u { return 0xffffffffu; }
    let result = 0xffffffffu / value;
    return result + select(0u, 1u, 0xffffffffu - result * value == value - 1u);
}
",
    ),
    (
        "reciprocal_int",
        &[],
        r"fn reciprocal_int(value: i32) -> i32 {
    let size = abs(value);
    if value == 0i || size == 1i { return select(0x7fffffffi, -0x7fffffffi, value < 0i); }
    let result = bitcast<i32>(0x80000000u / bitcast<u32>(size));
    return select(result, -result, value < 0i);
}
",
    ),
    (
        "cube",
        &[],
        r"fn cube(v: vec3<f32>) -> vec4<f32> {
    let size = abs(v);
    if size.z >= size.x && size.z >= size.y {
        if v.z < 0.0 { return vec4<f32>(-v.y, -v.x, 2.0 * v.z, 5.0); }
        return vec4<f32>(-v.y, v.x, 2.0 * v.z, 4.0);
    }
    if size.y >= size.x {
        if v.y < 0.0 { return vec4<f32>(-v.z, v.x, 2.0 * v.y, 3.0); }
        return vec4<f32>(v.z, v.x, 2.0 * v.y, 2.0);
    }
    if v.x < 0.0 { return vec4<f32>(-v.y, v.z, 2.0 * v.x, 1.0); }
    return vec4<f32>(-v.y, -v.z, 2.0 * v.x, 0.0);
}
",
    ),
    (
        "cube_direction",
        &[],
        r"fn cube_direction(place: vec3<f32>) -> vec3<f32> {
    let s = (place.x - 1.5) * 2.0;
    let t = (place.y - 1.5) * 2.0;
    switch i32(floor(place.z + 0.5)) {
        case 0: { return vec3<f32>(1.0, -t, -s); }
        case 1: { return vec3<f32>(-1.0, -t, s); }
        case 2: { return vec3<f32>(s, 1.0, t); }
        case 3: { return vec3<f32>(s, -1.0, -t); }
        case 4: { return vec3<f32>(s, -t, 1.0); }
        default: { return vec3<f32>(-s, -t, -1.0); }
    }
}
",
    ),
];

/// Declarations for a text and the functions it calls.
fn prelude(text: &str) -> String {
    let mut needed = [false; HELPERS.len()];
    let bytes = text.as_bytes();
    for (at, _) in text.match_indices('(') {
        let start = bytes[..at]
            .iter()
            .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
            .map_or(0, |i| i + 1);
        let name = &text[start..at];
        if let Some(i) = HELPERS.iter().position(|(helper, ..)| *helper == name) {
            needed[i] = true;
        }
    }
    let mut out = String::from(PRELUDE);
    for (i, (name, ..)) in HELPERS.iter().enumerate() {
        let used = |(j, needed): (usize, &bool)| *needed && HELPERS[j].1.contains(name);
        if needed[i] || needed.iter().enumerate().any(used) {
            out += HELPERS[i].2;
        }
    }
    out
}
