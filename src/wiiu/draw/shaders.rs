//! Programs, vertex layouts and pipelines. Everything is found by its contents, so a new
//! address does not translate a program again. Other threads build the pipelines.
use super::{
    Front, HashMap, Listed, Time, blit,
    cache::{Code, Entry, Library, Made, Maker, Pool, Promise, Rate, Recipe},
    stream::Unit,
    timed,
    worker::Pipe,
};
use crate::wiiu::{
    Memory,
    gx2::{State, UNITS},
    latte::{self, Condition, Control, ControlOp, Destination, Fetch, Flow, FlowOp},
    marks::digest,
    renderer, translate as tr,
    vertex::{self, Element, Host, Shape},
};
use std::{path::PathBuf, sync::Arc};
use wgpu as w;

/// A program with the registers that belong to it.
pub(super) struct Stage {
    /// Number of the contents.
    pub id: u64,
    seen: u32,
    digest: u64,
    code: (u32, u32),
    name: Code,
    pub words: Vec<u32>,
    pub shader: Result<latte::Shader, String>,
    pub uses: Vec<tr::TextureUse>,
    pub loops: [u32; 32],
}

/// A geometry program with the program that copies its results, and their registers.
/// `include/gx2/shaders.h` of WUT has the structure.
pub(super) struct Geometry {
    id: u64,
    seen: u32,
    digest: u64,
    code: [(u32, u32); 2],
    words: Vec<u32>,
    shaders: Result<[latte::Shader; 2], String>,
    pub loops: [u32; 32],
}
impl Geometry {
    const SIZE: usize = 0xc0;
    /// VGT_GS_OUT_PRIM_TYPE.
    fn output(&self) -> Result<tr::OutputPrimitive, String> {
        Ok(match self.words[1] & 63 {
            0 => tr::OutputPrimitive::Points,
            1 => tr::OutputPrimitive::LineStrip,
            2 => tr::OutputPrimitive::TriangleStrip,
            n => return Err(format!("output {n} of a geometry program")),
        })
    }
    pub fn shape(&self) -> Result<Shape, String> {
        Ok(match self.output()? {
            tr::OutputPrimitive::Points => Shape::Points,
            tr::OutputPrimitive::LineStrip => Shape::Lines,
            tr::OutputPrimitive::TriangleStrip => Shape::Triangles,
        })
    }
    /// The most vertices of one primitive: what fits in an item of the ring, or fewer if
    /// the program has fewer places that make one and no loop.
    fn vertices(&self, program: &latte::Shader) -> u32 {
        use ControlOp as C;
        let (mut places, mut again) = (0, false);
        for flow in &program.flow {
            if let FlowOp::Control(control) = &flow.op {
                places += u32::from(matches!(control.op, C::EmitVertex | C::EmitCutVertex));
                again |= matches!(
                    control.op,
                    C::LoopStart | C::LoopStartNoIndex | C::LoopStartDx10 | C::Call
                );
            }
        }
        let room = self.words[0x88 / 4].checked_div(self.words[5]).unwrap_or(0);
        match (room, again) {
            (0, _) => places,
            (_, true) => room,
            (_, false) => room.min(places),
        }
    }
    fn sizes(
        &self,
        vertex: &Stage,
        program: &latte::Shader,
        corners: u32,
    ) -> Result<tr::Geometry, String> {
        Ok(tr::Geometry {
            input_vertices: corners,
            input_words: vertex.words[0x10c / 4],
            output_words: self.words[5],
            max_vertices: self.vertices(program),
            output: self.output()?,
        })
    }
}

/// Vertex buffers with the same rate.
pub(super) struct Group {
    pub slot: usize,
    /// Instances for each element, 0 for elements by vertex.
    pub divisor: u32,
    pub elements: Vec<Element>,
    pub size: u32,
    /// Bytes of a vertex of the program that are read.
    pub extent: u32,
    pub key: u64,
    pub attributes: Vec<w::VertexAttribute>,
}
pub(super) struct Inputs {
    pub id: u64,
    pub groups: Vec<Group>,
    pub attributes: Vec<tr::Attribute>,
}
impl Inputs {
    /// Number of attribute locations for one vertex.
    pub(super) fn locations(&self) -> u32 {
        tr::locations(&self.attributes)
    }
}

pub(super) struct Program {
    pub id: u64,
    pub info: Arc<tr::Program>,
    pub inputs: Arc<Inputs>,
    pub vertex: Arc<Stage>,
    pub fragment: Arc<Stage>,
    /// Layouts of the groups 1 and 2 with their numbers.
    pub layouts: [Option<(u64, w::BindGroupLayout)>; 2],
    entry: Arc<Entry>,
    made: Arc<Made>,
}

/// All state that a pipeline contains, with irrelevant parts set to zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct PipelineKey {
    /// `Program::id`.
    pub program: u64,
    pub colors: [Option<w::TextureFormat>; 8],
    pub depth: Option<w::TextureFormat>,
    pub samples: u32,
    pub shape: Shape,
    pub blend: [u32; 8],
    pub mask: u32,
    pub depth_control: u32,
    pub stencil: u32,
    pub polygon: u32,
    pub offset: [u32; 3],
    pub clip: bool,
    pub coverage: bool,
    pub sample_mask: u32,
    /// Points are rectangles.
    pub points: bool,
    /// Each instance is a rectangle of three vertices.
    pub rectangles: bool,
}

pub(super) struct Shaders {
    stages: HashMap<(u32, bool), Arc<Stage>>,
    geometries: HashMap<u32, Arc<Geometry>>,
    fetches: HashMap<[u32; 5], (u32, u64)>,
    inputs: HashMap<(u64, u64), Result<Arc<Inputs>, String>>,
    programs: HashMap<Vec<u64>, Result<Arc<Program>, String>>,
    pipelines: HashMap<PipelineKey, Listed<Pipe>>,
    ids: u64,
    empty: Arc<Stage>,
    maker: Arc<Maker>,
    pub pool: Arc<Pool>,
    library: Library,
}
impl Drop for Shaders {
    fn drop(&mut self) {
        self.pool.close();
        if let Some(save) = self.library.save(true) {
            save();
        }
    }
}

fn word(data: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(data[at..at + 4].try_into().unwrap())
}

/// Address of a program in its structure. Without one the program is in the GX2RBuffer at the
/// end, whose last word is the address of its memory.
fn program(data: &[u8], at: usize) -> u32 {
    match word(data, at) {
        0 => word(data, data.len() - 4),
        address => address,
    }
}

/// The structure of a program whose registers a list has set. They start at the packet with
/// the address of the program and end in front of the next program. Loop constants are
/// packets between them, their values stand behind the structure here.
fn from_registers(m: &Memory, mut at: u32, fragment: bool, len: usize) -> Vec<u8> {
    let mut out = vec![0; len + 4 * 32];
    let mut set = |at: usize, value: u32| out[at..at + 4].copy_from_slice(&value.to_be_bytes());
    let mut started = false;
    loop {
        if let Some((first, values, count)) = renderer::loop_packet(m, at) {
            // 32 for each stage, pixel programs first.
            let base = if fragment { 0 } else { 32 };
            for i in 0..count {
                if let Some(n) = (first + i).checked_sub(base).filter(|&n| n < 32) {
                    set(len + 4 * n as usize, renderer::word(m, values + 4 * i));
                }
            }
            at = values + 4 * count;
            continue;
        }
        let Some((first, values, count)) = renderer::register_packet(m, at) else {
            break;
        };
        let program = renderer::PROGRAMS
            .iter()
            .any(|p| (first..first + count).contains(p));
        if program && started {
            break;
        }
        started = true;
        for i in 0..count {
            let (register, value) = (first + i, renderer::word(m, values + 4 * i));
            let place = match (fragment, register) {
                (false, 0x216) => {
                    set(0xd4, value << 8);
                    continue;
                }
                (false, 0x217) => {
                    set(0xd0, value << 3);
                    continue;
                }
                (true, 0x210) => {
                    set(0xa8, value << 8);
                    continue;
                }
                (true, 0x211) => {
                    set(0xa4, value << 3);
                    continue;
                }
                (false, 0x21a) => 0,
                (false, 0x2a1) => 4,
                (false, 0x1b1) => 8,
                (false, 0x185..=0x18e) => {
                    set(0xc, count);
                    0x10 + 4 * (register - 0x185)
                }
                (false, 0x207) => 0x38,
                (false, 0x238) => 0x3c,
                (false, 0xe0..=0xff) => {
                    set(0x40, count);
                    0x44 + 4 * (register - 0xe0)
                }
                (false, 0x2c8) => 0xc4,
                (true, 0x214) => 0,
                (true, 0x215) => 4,
                (true, 0x1b3 | 0x1b4) => 8 + 4 * (register - 0x1b3),
                (true, 0x191..=0x1b0) => {
                    set(0x10, count);
                    0x14 + 4 * (register - 0x191)
                }
                (true, 0x8f) => 0x94,
                (true, 0x1e8) => 0x98,
                (true, 0x203) => 0x9c,
                (true, 0x1b6) => 0xa0,
                _ => continue,
            };
            set(place as usize, value);
        }
        at = values + 4 * count;
    }
    out
}

/// A list of numbers and values of loop constants.
fn loop_constants(m: &Memory, count: u32, list: u32) -> Result<[u32; 32], String> {
    let mut constants = [0; 32];
    if count != 0 && count <= 32 {
        for v in m.view(list, 8 * count as usize)?.chunks_exact(8) {
            if let Some(c) = constants.get_mut(word(v, 0) as usize) {
                *c = word(v, 4);
            }
        }
    }
    Ok(constants)
}

fn geometry(m: &Memory, at: u32, id: u64) -> Result<Geometry, String> {
    if renderer::hardware_packet(renderer::word(m, at)).is_some() {
        return Err("geometry program in a list of registers".into());
    }
    let data = m.view(at, Geometry::SIZE)?;
    let code = [
        (program(data, 0x50), word(data, 0x4c)),
        (word(data, 0x58), word(data, 0x54)),
    ];
    let mut sum = digest(&data[..0x4c], u64::from(word(data, 0x88)));
    for (start, size) in code {
        if size > 1 << 20 || !Memory::range(start, size as usize) {
            return Err("invalid range of a geometry program".into());
        }
        sum = digest(m.view(start, size as usize)?, sum);
    }
    let decode = |(start, size): (u32, u32)| latte::decode(m.view(start, size as usize)?, true);
    let shaders = decode(code[0]).and_then(|a| Ok([a, decode(code[1])?]));
    Ok(Geometry {
        id,
        seen: m.marks.now(),
        digest: sum,
        code,
        words: data.chunks_exact(4).map(|w| word(w, 0)).collect(),
        shaders,
        loops: loop_constants(m, word(data, 0x78), word(data, 0x7c))?,
    })
}

/// Reads a program and its registers. `len` is the size of the structure.
fn stage(m: &Memory, at: u32, fragment: bool, id: u64) -> Result<Stage, String> {
    let (len, code, loops) = if fragment {
        (0xe8, 0xa4, 0xc8)
    } else {
        (0x134, 0xd0, 0xf4)
    };
    let mut listed = Vec::new();
    let data = if renderer::hardware_packet(renderer::word(m, at)).is_some() {
        listed = from_registers(m, at, fragment, len);
        &listed[..]
    } else {
        m.view(at, len)?
    };
    let (size, start) = (word(data, code), program(&data[..len], code + 4));
    if size > 1 << 20 || !Memory::range(start, size as usize) {
        return Err("invalid range of a program".into());
    }
    let program = m.view(start, size as usize)?;
    let shader = latte::decode(program, true);
    let uses = shader.as_ref().map(tr::texture_uses).unwrap_or_default();
    let mut constants = loop_constants(m, word(data, loops), word(data, loops + 4))?;
    if let Some(loops) = listed.get(len..) {
        constants = std::array::from_fn(|i| word(loops, 4 * i));
    }
    Ok(Stage {
        id,
        seen: m.marks.now(),
        // The registers. Behind the place of the program are other addresses.
        digest: digest(&data[..code], digest(program, 0)),
        code: (start, size),
        name: Code::new(program),
        words: data.chunks_exact(4).map(|w| word(w, 0)).collect(),
        shader,
        uses,
        loops: constants,
    })
}

fn vertex_format(host: Host) -> w::VertexFormat {
    use w::VertexFormat as V;
    match host {
        Host::Unorm8x4 => V::Unorm8x4,
        Host::Snorm8x4 => V::Snorm8x4,
        Host::Uint8x4 => V::Uint8x4,
        Host::Sint8x4 => V::Sint8x4,
        Host::Unorm8x2 => V::Unorm8x2,
        Host::Snorm8x2 => V::Snorm8x2,
        Host::Uint8x2 => V::Uint8x2,
        Host::Sint8x2 => V::Sint8x2,
        Host::Unorm16x2 => V::Unorm16x2,
        Host::Snorm16x2 => V::Snorm16x2,
        Host::Uint16x2 => V::Uint16x2,
        Host::Sint16x2 => V::Sint16x2,
        Host::Float16x2 => V::Float16x2,
        Host::Unorm16x4 => V::Unorm16x4,
        Host::Snorm16x4 => V::Snorm16x4,
        Host::Uint16x4 => V::Uint16x4,
        Host::Sint16x4 => V::Sint16x4,
        Host::Float16x4 => V::Float16x4,
        Host::Float(1) => V::Float32,
        Host::Float(2) => V::Float32x2,
        Host::Float(3) => V::Float32x3,
        Host::Float(_) => V::Float32x4,
        Host::Uint(1) => V::Uint32,
        Host::Uint(2) => V::Uint32x2,
        Host::Uint(3) => V::Uint32x3,
        Host::Uint(_) => V::Uint32x4,
        Host::Sint(1) => V::Sint32,
        Host::Sint(2) => V::Sint32x2,
        Host::Sint(3) => V::Sint32x3,
        Host::Sint(_) => V::Sint32x4,
        Host::Unorm10x3 => V::Unorm10_10_10_2,
    }
}

/// An attribute as the fetch program has it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fetched {
    place: Place,
    slot: u32,
    offset: u32,
    /// GX2AttribFormat.
    format: u32,
    /// Instances for each element, 0 for elements by vertex.
    divisor: u32,
    mask: u32,
    endian: u32,
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Place {
    Semantic(u32),
    Gpr(u32),
}

/// The attributes of a program that GX2InitFetchShaderEx has made.
fn records(data: &[u8]) -> Result<Vec<Fetched>, String> {
    data.chunks_exact(16)
        .map(|r| {
            let [head, offset, divisor, mask] = std::array::from_fn(|i| word(r, 4 * i));
            let (location, slot, rate) = (head >> 24, head >> 20 & 15, head >> 18 & 1);
            let (endian, format) = (head >> 16 & 3, head & 0xffff);
            if offset > 1 << 16 {
                return Err("invalid vertex attribute".into());
            }
            Ok(Fetched {
                place: Place::Semantic(location),
                slot,
                offset,
                format,
                divisor: if rate == 0 { 0 } else { divisor.max(1) },
                mask,
                endian,
            })
        })
        .collect()
}

/// Data formats of the hardware as those of GX2AttribFormat.
fn attribute_format(data: u32) -> Option<u32> {
    Some(match data {
        0x01 => 0x00,
        0x02 => 0x01,
        0x05 => 0x02,
        0x06 => 0x03,
        0x07 => 0x04,
        0x0d => 0x05,
        0x0e => 0x06,
        0x0f => 0x07,
        0x10 => 0x08,
        0x16 => 0x09,
        0x1a => 0x0a,
        0x19 => 0x0b,
        0x1d => 0x0c,
        0x1e => 0x0d,
        0x1f => 0x0e,
        0x20 => 0x0f,
        0x2f => 0x10,
        0x30 => 0x11,
        0x22 => 0x12,
        0x23 => 0x13,
        _ => return None,
    })
}

/// The attributes of a fetch program for the hardware, which models may bring along.
/// Register 0 has the number of the vertex, that of the instance by both divisors and
/// that of the instance. The buffers of a vertex program start at resource 160.
fn native(program: &[u8], divisors: [u32; 2]) -> Result<Vec<Fetched>, String> {
    let shader = latte::decode(program, true)?;
    let mut out = Vec::new();
    for flow in &shader.flow {
        let FlowOp::Fetch(fetches) = &flow.op else {
            continue;
        };
        for fetch in fetches {
            let Fetch::Vertex(v) = fetch else {
                return Err("texture instruction in a fetch program".into());
            };
            let format = v.format.as_ref().ok_or("format from a resource")?;
            let data = attribute_format(format.data)
                .ok_or_else(|| format!("vertex format {:x}", format.data))?;
            let float = matches!(data, 3 | 6 | 8 | 9 | 0xd | 0xf | 0x11 | 0x13);
            let number = match format.number {
                _ if float => 0x800,
                latte::NumberFormat::Normalized => 0,
                latte::NumberFormat::Integer => 0x100,
                latte::NumberFormat::Scaled => 0x800,
            };
            let signed = if format.signed && !float { 0x200 } else { 0 };
            if !(160..176).contains(&v.buffer) || v.source.index != 0 {
                return Err(format!("vertex buffer {}", v.buffer));
            }
            out.push(Fetched {
                place: match &v.destination {
                    Destination::Semantic(id) => Place::Semantic(*id),
                    Destination::Gpr(gpr) => Place::Gpr(gpr.index),
                },
                slot: v.buffer - 160,
                offset: v.offset,
                format: data | number | signed,
                divisor: match v.source_component {
                    0 => 0,
                    3 => 1,
                    i => divisors[i as usize - 1].max(1),
                },
                mask: v.select.iter().fold(0, |m, s| m << 8 | *s as u32),
                endian: format.endian as u32,
            });
        }
    }
    Ok(out)
}

/// The attributes that a vertex program takes, by buffer.
fn inputs(list: &[Fetched], vertex: &Stage, id: u64) -> Result<Inputs, String> {
    let mut out = Inputs {
        id,
        groups: Vec::new(),
        attributes: Vec::new(),
    };
    let count = vertex.words[0x40 / 4].min(32) as usize;
    let semantics = &vertex.words[0x44 / 4..][..count];
    for &f in list {
        let Fetched {
            slot,
            offset,
            format,
            divisor,
            mask,
            endian,
            ..
        } = f;
        let gpr = match f.place {
            Place::Gpr(gpr) => gpr,
            Place::Semantic(id) => match semantics.iter().position(|s| s & 255 == id) {
                Some(index) => 1 + index as u32,
                None => continue,
            },
        };
        let group = match out
            .groups
            .iter_mut()
            .position(|g| (g.slot, g.divisor) == (slot as usize, divisor))
        {
            Some(i) => &mut out.groups[i],
            None => {
                out.groups.push(Group {
                    slot: slot as usize,
                    divisor,
                    elements: Vec::new(),
                    size: 0,
                    extent: 0,
                    key: 0,
                    attributes: Vec::new(),
                });
                out.groups.last_mut().unwrap()
            }
        };
        let e = Element::new(format, endian, mask, offset, group.size)?;
        // Locations are numbered anew, as hosts have fewer than 32.
        let place = out.attributes.len() as u32;
        group.attributes.push(w::VertexAttribute {
            format: vertex_format(e.host),
            offset: group.size.into(),
            shader_location: place,
        });
        group.size += e.bytes();
        group.extent = group.extent.max(offset + e.size);
        group.elements.push(e);
        out.attributes.push(tr::Attribute {
            location: place,
            gpr,
            kind: match e.number {
                vertex::Number::Float => tr::Number::Float,
                vertex::Number::Uint => tr::Number::Uint,
                vertex::Number::Sint => tr::Number::Sint,
            },
        });
    }
    for g in &mut out.groups {
        let text = format!("{:?} {}", g.elements, g.divisor);
        g.key = digest(text.as_bytes(), 0);
    }
    Ok(out)
}

impl Shaders {
    pub fn new(device: &w::Device, line: bool, clip: bool) -> Self {
        let both = w::ShaderStages::VERTEX_FRAGMENT;
        let uniforms = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("Wii U uniforms"),
            entries: &[
                w::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: both,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(tr::Draw::SIZE as u64),
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: both,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        Self {
            stages: HashMap::default(),
            geometries: HashMap::default(),
            fetches: HashMap::default(),
            inputs: HashMap::default(),
            programs: HashMap::default(),
            pipelines: HashMap::default(),
            ids: 1,
            empty: Arc::new(Stage {
                id: 1,
                seen: 0,
                digest: 0,
                code: (0, 0),
                name: Code::default(),
                words: vec![0; 0xe8 / 4],
                shader: Ok(nothing()),
                uses: vec![],
                loops: [0; 32],
            }),
            maker: Arc::new(Maker::new(device, uniforms, line, clip)),
            pool: Pool::new(),
            library: Library::default(),
        }
    }
    pub fn uniform_layout(&self) -> &w::BindGroupLayout {
        &self.maker.uniforms
    }
    /// Forgets addresses, for another state of the memory.
    pub fn reset(&mut self) {
        self.stages.clear();
        self.geometries.clear();
        self.fetches.clear();
        self.library.restart();
    }
    /// Uses the file of a title with what it needed before.
    pub fn open_library(&mut self, path: PathBuf) -> Vec<blit::Key> {
        self.library.open(&self.maker, path)
    }
    /// Builds the pipeline for a copy that the renderer makes itself.
    pub fn build_copy(
        &mut self,
        key: blit::Key,
        build: impl FnOnce() -> w::RenderPipeline + Send + 'static,
    ) -> Pipe {
        self.library.copied(key);
        let pipe = Pipe::default();
        let promise = Promise(pipe.clone());
        self.pool.urgent(move || {
            let _ = promise.0.set(Some(timed(Time::Pipeline, build)));
        });
        pipe
    }
    /// Prepares pipelines for programs that the title has loaded.
    pub fn seek(&mut self, m: &Memory) {
        self.library.seek(m, &self.pool, &self.maker);
    }
    /// Programs of the file that were not found yet, and pipelines that are ready.
    #[cfg(test)]
    pub fn prepared(&self) -> [usize; 2] {
        self.library.prepared()
    }
    /// Writes the file in the background if there is something new.
    pub fn save_library(&mut self) {
        if let Some(save) = self.library.save(false) {
            self.pool.ahead(save);
        }
    }

    /// The program at an address. No program stands for one without results.
    pub fn stage(&mut self, m: &Memory, at: u32, fragment: bool) -> Result<Arc<Stage>, String> {
        if at == 0 && fragment {
            return Ok(self.empty.clone());
        }
        let len = if fragment { 0xe8 } else { 0x134 };
        if let Some(old) = self.stages.get(&(at, fragment)) {
            let (start, size) = old.code;
            if !m.marks.since(at, len, old.seen) && !m.marks.since(start, size as usize, old.seen) {
                return Ok(old.clone());
            }
        }
        self.ids += 1;
        let mut new = stage(m, at, fragment, self.ids)?;
        // The same contents, maybe at another address.
        if let Some(old) = self.stages.values().find(|s| {
            s.digest == new.digest
                && s.name == new.name
                && s.words.len() == new.words.len()
                && s.loops == new.loops
        }) {
            new.id = old.id;
        }
        let (pool, maker) = (&self.pool, &self.maker);
        self.library.placed(new.name, new.code.0, m, pool, maker);
        let new = Arc::new(new);
        self.stages.insert((at, fragment), new.clone());
        Ok(new)
    }

    /// The geometry program at an address.
    pub fn geometry(&mut self, m: &Memory, at: u32) -> Result<Arc<Geometry>, String> {
        if let Some(old) = self.geometries.get(&at)
            && !m.marks.since(at, Geometry::SIZE, old.seen)
            && old
                .code
                .iter()
                .all(|&(start, size)| !m.marks.since(start, size as usize, old.seen))
        {
            return Ok(old.clone());
        }
        self.ids += 1;
        let mut new = geometry(m, at, self.ids)?;
        let same = |g: &&Arc<Geometry>| g.digest == new.digest && g.loops == new.loops;
        if let Some(old) = self.geometries.values().find(same) {
            new.id = old.id;
        }
        let new = Arc::new(new);
        self.geometries.insert(at, new.clone());
        Ok(new)
    }

    pub fn inputs(
        &mut self,
        m: &Memory,
        fetch: [u32; 5],
        vertex: &Stage,
    ) -> Result<Arc<Inputs>, String> {
        let [at, len, count, divisors @ ..] = fetch;
        if count > 32 || len > 1 << 16 {
            return Err("too many vertex attributes".into());
        }
        let len = if at == 0 { 0 } else { len as usize };
        let sum = match self.fetches.get(&fetch) {
            Some(&(seen, sum)) if !m.marks.since(at, len, seen) => sum,
            _ if len == 0 => 0,
            _ => {
                let seed = u64::from(divisors[0]) << 32 | u64::from(divisors[1]);
                let sum = digest(m.view(at, len)?, seed);
                self.fetches.insert(fetch, (m.marks.now(), sum));
                sum
            }
        };
        let key = (vertex.id, sum);
        if let Some(old) = self.inputs.get(&key) {
            return old.clone();
        }
        self.ids += 1;
        let list = if len == 0 {
            Ok(Vec::new())
        } else {
            let data = m.view(at, len)?;
            match data.strip_prefix(b"GCXU") {
                Some(rest) => records(&rest[12..][..16 * count as usize]),
                None => native(data, divisors).map_err(|e| format!("fetch program: {e}")),
            }
        };
        let new = list
            .and_then(|l| inputs(&l, vertex, self.ids))
            .map(Arc::new);
        self.inputs.insert(key, new.clone());
        new
    }
}

/// More state that changes a program.
#[derive(Clone)]
pub(super) struct Options {
    /// Targets that get color 0, too.
    pub multiwrite: u32,
    /// Draws points as rectangles.
    pub points: bool,
    /// Draws rectangles of three vertices.
    pub rectangles: bool,
    /// With the number of vertices of the primitives that it reads.
    pub geometry: Option<(Arc<Geometry>, u32)>,
}

/// A bound texture as the translator and the layout need it.
#[derive(Clone, Copy)]
pub(super) struct Bound {
    pub texture: tr::Texture,
    pub filterable: bool,
}

impl Front {
    /// The program for the current state. `textures` has those that the stages use.
    pub(super) fn program(
        &mut self,
        s: &State,
        stages: [Arc<Stage>; 2],
        inputs: Arc<Inputs>,
        textures: [&[Bound]; 2],
        colors: [tr::Number; 8],
        options: Options,
    ) -> Result<Arc<Program>, String> {
        let alpha = if s.alpha_test[0] & 8 != 0 {
            s.alpha_test[0] & 7
        } else {
            7
        };
        let mut key = std::mem::take(&mut self.scratch);
        key.clear();
        let kinds = colors.iter().fold(0u64, |k, &c| k << 2 | c as u64);
        let more = u64::from(options.multiwrite)
            | u64::from(options.points) << 8
            | u64::from(options.rectangles) << 9;
        key.extend([
            stages[0].id,
            stages[1].id,
            inputs.id,
            u64::from(alpha) << 32 | more << 40 | kinds,
        ]);
        if let Some((geometry, corners)) = &options.geometry {
            key.push(1 << 62 | geometry.id << 3 | u64::from(*corners));
        }
        for (stage, list) in textures.iter().enumerate() {
            for b in *list {
                let t = b.texture;
                key.push(
                    stage as u64
                        | u64::from(t.unit) << 1
                        | (t.dimension as u64) << 8
                        | (t.kind as u64) << 12
                        | u64::from(b.filterable) << 16
                        | u64::from(u32::from_le_bytes(t.swizzle)) << 20,
                );
            }
        }
        let mut lod_bias: [Vec<(u32, i32)>; 2] = Default::default();
        for (i, list) in lod_bias.iter_mut().enumerate() {
            for u in stages[i].uses.iter().filter(|u| !u.loaded) {
                let [a, b, _] = s.samplers[i][u.sampler as usize % UNITS];
                // Only samplers with a filter for levels use the bias.
                let bias = if a >> 17 & 3 == 0 { 0 } else { b as i32 >> 20 };
                if bias != 0 && !list.iter().any(|l| l.0 == u.sampler) {
                    list.push((u.sampler, bias));
                    key.push(
                        1 << 63
                            | (i as u64) << 40
                            | u64::from(u.sampler) << 32
                            | u64::from(bias as u32),
                    );
                }
            }
        }
        if let Some(old) = self.shaders.programs.get(&key[..]) {
            let old = old.clone();
            self.scratch = key;
            return old;
        }
        let name = key.clone();
        self.scratch = key;
        let new = self
            .translate(options, stages, inputs, textures, colors, alpha, lod_bias)
            .map(Arc::new);
        self.shaders.programs.insert(name, new.clone());
        new
    }

    #[allow(clippy::too_many_arguments)]
    fn translate(
        &mut self,
        options: Options,
        [vertex, fragment]: [Arc<Stage>; 2],
        inputs: Arc<Inputs>,
        textures: [&[Bound]; 2],
        colors: [tr::Number; 8],
        alpha: u32,
        lod_bias: [Vec<(u32, i32)>; 2],
    ) -> Result<Program, String> {
        let (vs, ps) = (&vertex.words, &fragment.words);
        let count = ps[0x10 / 4].min(32) as usize;
        // The registers of the last stage in front of the rasterizer: names of the
        // parameters, their number and the control of the outputs.
        let (names, config, output_control) = match &options.geometry {
            Some((g, _)) => (&g.words[0x1c / 4..0x48 / 4], g.words[6], g.words[3]),
            None => (&vs[0x0c / 4..0x38 / 4], vs[2], vs[14]),
        };
        let names = &names[1..][..names[0].min(10) as usize];
        let parameters = 1 + (config >> 1 & 31);
        let [control, more] = [ps[2], ps[3]];
        use tr::Compare as C;
        let compare = [
            C::Never,
            C::Less,
            C::Equal,
            C::LessEqual,
            C::Greater,
            C::NotEqual,
            C::GreaterEqual,
        ];
        let setup = tr::Setup {
            attributes: inputs.attributes.clone(),
            inputs: tr::link(&ps[5..5 + count], names, parameters),
            position: (control >> 8 & 1 != 0).then_some(control >> 10 & 31),
            front_face: (more >> 8 & 1 != 0).then_some(tr::FrontFace {
                gpr: more >> 12 & 31,
                component: more >> 9 & 3,
                integer: more >> 11 & 1 != 0,
            }),
            textures: textures.map(|list| list.iter().map(|b| b.texture).collect()),
            colors,
            alpha_test: compare.get(alpha as usize).copied(),
            multiwrite: options.multiwrite,
            registers: [vs[0] & 255, ps[0] & 255],
            output_control,
            clip_distances: self.caps.distances,
            depth_control: Some(ps[39]),
            color_mask: Some(ps[37]),
            points: options.points,
            rectangles: options.rectangles,
            lod_bias,
            ..Default::default()
        };
        let name = |stage: &str| {
            let stage = stage.to_owned();
            move |e: &String| format!("{stage} program: {e}")
        };
        let vs = vertex.shader.as_ref().map_err(name("vertex"))?;
        let ps = fragment.shader.as_ref().map_err(name("pixel"))?;
        let rates = inputs.groups.iter().map(|g| Rate {
            divisor: g.divisor,
            size: g.size,
            attributes: g
                .elements
                .iter()
                .zip(&g.attributes)
                .map(|(e, a)| (e.host, a.offset as u32, a.shader_location))
                .collect(),
        });
        let recipe = Recipe {
            codes: [vertex.name, fragment.name],
            setup,
            filterable: textures.map(|list| {
                let bits = list.iter().enumerate();
                bits.fold(0, |m, (i, b)| m | u32::from(b.filterable) << (i & 31))
            }),
            rates: match options.geometry {
                Some(_) => Vec::new(),
                None => rates.collect(),
            },
            stream: false,
        };
        let maker = self.shaders.maker.clone();
        let (entry, made) = match &options.geometry {
            Some((geometry, corners)) => {
                let shaders = geometry.shaders.as_ref();
                let [program, copy] = shaders.map_err(name("geometry"))?;
                let sizes = geometry.sizes(&vertex, program, *corners)?;
                let info = tr::translate_geometry(vs, program, copy, ps, &sizes, &recipe.setup)?;
                Entry::lone(&maker, recipe, info, [vs, ps])?
            }
            None => {
                let entry = self.shaders.library.entry(recipe);
                self.shaders.library.used(&entry);
                let made = entry.made(&maker, || Ok([vs, ps]))?;
                (entry, made)
            }
        };
        let info = made.info.clone();
        if info.unused_positions & 2 != 0 {
            self.note("layer from a vertex program");
        }
        if info.stencil {
            self.note("stencil reference from a pixel program");
        }
        let module = made.clone();
        self.shaders.pool.urgent(move || {
            module.module(&maker.device);
        });
        Ok(Program {
            id: made.id,
            info,
            inputs,
            vertex,
            fragment,
            layouts: made.layouts.clone(),
            entry,
            made,
        })
    }

    /// The program that writes the stream output of a vertex program.
    pub(super) fn unit(&mut self, vertex: &Stage, inputs: &Inputs) -> Result<Arc<Unit>, String> {
        let shader = vertex.shader.as_ref();
        let shader = shader.map_err(|e| format!("vertex program: {e}"))?;
        let entry = self.shaders.library.entry(Recipe {
            codes: [vertex.name, Code::default()],
            setup: tr::Setup {
                attributes: inputs.attributes.clone(),
                registers: [vertex.words[0] & 255, 0],
                output_control: vertex.words[14],
                ..Default::default()
            },
            filterable: [0; 2],
            rates: Vec::new(),
            stream: true,
        });
        self.shaders.library.used(&entry);
        let maker = self.shaders.maker.clone();
        let unit = entry.unit(&maker, shader)?;
        let new = unit.clone();
        self.shaders.pool.urgent(move || {
            new.finish(&maker.device);
        });
        Ok(unit)
    }

    /// The number of the pipeline in the batch.
    pub(super) fn pipeline(&mut self, key: PipelineKey, program: &Arc<Program>) -> u32 {
        let number = self.batch.number;
        if let Some(old) = self.shaders.pipelines.get_mut(&key) {
            return old.place(number, &mut self.batch.pipelines);
        }
        let Shaders {
            library,
            pool,
            maker,
            pipelines,
            ..
        } = &mut self.shaders;
        let pipe = library.pipe(pool, maker, &program.entry, &program.made, key);
        let mut listed = Listed::new(pipe);
        let place = listed.place(number, &mut self.batch.pipelines);
        pipelines.insert(key, listed);
        place
    }
}

/// A program that does nothing.
pub(super) fn nothing() -> latte::Shader {
    let nothing = Flow {
        op: FlowOp::Control(Control {
            op: ControlOp::Nop,
            target: 0,
            pop: 0,
            condition: Condition::Active,
            constant: 0,
            call_count: 0,
        }),
        end_of_program: true,
        valid_pixels: false,
        whole_quad: false,
        barrier: false,
    };
    latte::Shader {
        flow: vec![nothing],
    }
}

/// The message of an error without the lines of the program that hosts add to it.
pub(super) fn brief(text: &str) -> String {
    let mut quoted = false;
    let mut out = String::new();
    for line in text.lines() {
        // Compilers name a place, then follow lines of the program.
        let place = [": error", ": warning", ": note"]
            .iter()
            .any(|s| line.contains(s));
        quoted = !place && quoted;
        if !quoted && !line.contains(['│', '┌', '└', '╭', '╰', '^']) {
            out += line;
            out.push('\n');
        }
        quoted |= place;
    }
    out.truncate(out.trim_end().len());
    out
}

pub(super) fn shader(device: &w::Device, text: String) -> w::ShaderModule {
    let scope = device.push_error_scope(w::ErrorFilter::Validation);
    let module = device.create_shader_module(w::ShaderModuleDescriptor {
        label: Some("Wii U program"),
        source: w::ShaderSource::Wgsl(text.into()),
    });
    if let Some(e) = pollster::block_on(scope.pop()) {
        eprintln!("Wii U graphics, program: {}", brief(&e.to_string()));
    }
    module
}

/// Whether a sampler is used for filtering and only with textures that allow it.
pub(super) fn filters(uses: &[tr::TextureUse], sampler: u32, textures: &[Bound]) -> bool {
    uses.iter()
        .filter(|u| u.sampler == sampler && !u.loaded && !u.compared)
        .all(|u| {
            let bound = textures.iter().find(|b| b.texture.unit == u.unit);
            bound.is_none_or(|b| b.filterable)
        })
}

pub(super) fn texture_layout(b: &Bound) -> w::BindingType {
    w::BindingType::Texture {
        sample_type: match b.texture.kind {
            tr::TextureKind::Float => w::TextureSampleType::Float {
                filterable: b.filterable,
            },
            tr::TextureKind::Depth => w::TextureSampleType::Depth,
            tr::TextureKind::Uint => w::TextureSampleType::Uint,
            tr::TextureKind::Sint => w::TextureSampleType::Sint,
        },
        view_dimension: view_dimension(b.texture.dimension),
        multisampled: false,
    }
}
pub(super) fn view_dimension(d: tr::Dimension) -> w::TextureViewDimension {
    match d {
        tr::Dimension::D1 | tr::Dimension::D2 => w::TextureViewDimension::D2,
        tr::Dimension::D1Array | tr::Dimension::D2Array => w::TextureViewDimension::D2Array,
        tr::Dimension::D3 => w::TextureViewDimension::D3,
        tr::Dimension::Cube => w::TextureViewDimension::Cube,
        tr::Dimension::CubeArray => w::TextureViewDimension::CubeArray,
    }
}
pub(super) fn layout_code(ty: &w::BindingType) -> u32 {
    match ty {
        w::BindingType::Texture {
            sample_type,
            view_dimension,
            ..
        } => {
            let kind = match sample_type {
                w::TextureSampleType::Float { filterable: true } => 0,
                w::TextureSampleType::Float { filterable: false } => 1,
                w::TextureSampleType::Depth => 2,
                w::TextureSampleType::Uint => 3,
                w::TextureSampleType::Sint => 4,
            };
            kind | (*view_dimension as u32) << 4
        }
        w::BindingType::Sampler(kind) => 0x100 + *kind as u32,
        _ => 0x200,
    }
}

pub(super) fn compare(v: u32) -> w::CompareFunction {
    use w::CompareFunction as C;
    [
        C::Never,
        C::Less,
        C::Equal,
        C::LessEqual,
        C::Greater,
        C::NotEqual,
        C::GreaterEqual,
        C::Always,
    ][(v & 7) as usize]
}

/// Set in the blend register of a target that blends, a bit without a use.
pub(super) const BLENDS: u32 = 1 << 31;

fn factor(v: u32) -> w::BlendFactor {
    use w::BlendFactor as F;
    match v {
        0 => F::Zero,
        1 => F::One,
        2 => F::Src,
        3 => F::OneMinusSrc,
        4 => F::SrcAlpha,
        5 => F::OneMinusSrcAlpha,
        6 => F::DstAlpha,
        7 => F::OneMinusDstAlpha,
        8 => F::Dst,
        9 => F::OneMinusDst,
        10 => F::SrcAlphaSaturated,
        // The color of the second source is that of the first one.
        15 => F::Src,
        16 => F::OneMinusSrc,
        17 => F::SrcAlpha,
        18 => F::OneMinusSrcAlpha,
        13 | 19 => F::Constant,
        14 | 20 => F::OneMinusConstant,
        _ => F::One,
    }
}
fn component(source: u32, combine: u32, target: u32) -> w::BlendComponent {
    use w::BlendOperation as O;
    let operation = match combine {
        1 => O::Subtract,
        2 => O::Min,
        3 => O::Max,
        4 => O::ReverseSubtract,
        _ => O::Add,
    };
    // Source factors that set both.
    let (source, target) = match source {
        11 => (4, 5),
        12 => (5, 4),
        _ => (source, target),
    };
    let plain = matches!(operation, O::Min | O::Max);
    w::BlendComponent {
        src_factor: if plain {
            w::BlendFactor::One
        } else {
            factor(source)
        },
        dst_factor: if plain {
            w::BlendFactor::One
        } else {
            factor(target)
        },
        operation,
    }
}
/// CB_BLEND_CONTROL.
fn blend(v: u32) -> w::BlendState {
    let color = component(v & 31, v >> 5 & 7, v >> 8 & 31);
    let alpha = if v >> 29 & 1 != 0 {
        component(v >> 16 & 31, v >> 21 & 7, v >> 24 & 31)
    } else {
        // Factors with colors take the alpha in this place.
        component(v & 31, v >> 5 & 7, v >> 8 & 31)
    };
    w::BlendState { color, alpha }
}

fn stencil_face(v: u32) -> w::StencilFaceState {
    use w::StencilOperation as S;
    let op = |v: u32| {
        [
            S::Keep,
            S::Zero,
            S::Replace,
            S::IncrementClamp,
            S::DecrementClamp,
            S::Invert,
            S::IncrementWrap,
            S::DecrementWrap,
        ][(v & 7) as usize]
    };
    w::StencilFaceState {
        compare: compare(v),
        fail_op: op(v >> 3),
        pass_op: op(v >> 6),
        depth_fail_op: op(v >> 9),
    }
}

pub(super) fn build(
    device: &w::Device,
    key: &PipelineKey,
    rates: &[Rate],
    layout: &w::PipelineLayout,
    module: &w::ShaderModule,
    line: bool,
    clip: bool,
) -> w::RenderPipeline {
    // All corners of a rectangle are attributes of one instance.
    let corners = if key.rectangles { 3 } else { 1 };
    let used = rates.iter().flat_map(|g| &g.attributes);
    let step = used.map(|a| a.2 + 1).max().unwrap_or(0);
    let attributes: Vec<Vec<_>> = rates
        .iter()
        .map(|g| {
            let size = if g.divisor == 0 { g.size } else { 0 };
            let corner = |i: u32| {
                let new = move |&(format, offset, shader_location)| w::VertexAttribute {
                    format: vertex_format(format),
                    offset: u64::from(offset) + u64::from(i) * u64::from(size),
                    shader_location: shader_location + i * step,
                };
                g.attributes.iter().map(new)
            };
            (0..corners).flat_map(corner).collect()
        })
        .collect();
    let buffers: Vec<_> = rates
        .iter()
        .zip(&attributes)
        .map(|(g, attributes)| {
            Some(w::VertexBufferLayout {
                // There is one instance of the program if rectangles are those of the host.
                array_stride: if key.rectangles && g.divisor != 0 {
                    0
                } else {
                    u64::from(g.size * corners)
                },
                step_mode: if g.divisor == 0 && !key.rectangles {
                    w::VertexStepMode::Vertex
                } else {
                    w::VertexStepMode::Instance
                },
                attributes,
            })
        })
        .collect();
    let mut targets: Vec<_> = key
        .colors
        .iter()
        .enumerate()
        .map(|(i, format)| {
            let mask = key.mask >> (4 * i) & 15;
            format.map(|format| w::ColorTargetState {
                format,
                blend: (key.blend[i] & BLENDS != 0 && mask != 0).then(|| blend(key.blend[i])),
                write_mask: w::ColorWrites::from_bits_truncate(mask),
            })
        })
        .collect();
    while targets.last().is_some_and(|t| t.is_none()) {
        targets.pop();
    }
    let control = key.depth_control;
    let triangles = key.shape == Shape::Triangles;
    let depth_stencil = key.depth.map(|format| {
        let test = control & 2 != 0;
        let stencil = if control & 1 != 0 && format.has_stencil_aspect() {
            let front = stencil_face(control >> 8);
            w::StencilState {
                front,
                back: if control & 0x80 != 0 {
                    stencil_face(control >> 20)
                } else {
                    front
                },
                read_mask: key.stencil >> 8 & 255,
                write_mask: key.stencil >> 16 & 255,
            }
        } else {
            Default::default()
        };
        w::DepthStencilState {
            format,
            depth_write_enabled: Some(test && control & 4 != 0),
            depth_compare: Some(if test {
                compare(control >> 4)
            } else {
                w::CompareFunction::Always
            }),
            stencil,
            bias: if triangles {
                w::DepthBiasState {
                    constant: f32::from_bits(key.offset[1]).round() as i32,
                    slope_scale: f32::from_bits(key.offset[0]) / 16.,
                    clamp: f32::from_bits(key.offset[2]),
                }
            } else {
                Default::default()
            },
        }
    });
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some("Wii U draw"),
        layout: Some(layout),
        vertex: w::VertexState {
            module,
            entry_point: Some("vertex"),
            compilation_options: Default::default(),
            buffers: &buffers,
        },
        primitive: w::PrimitiveState {
            topology: match key.shape {
                Shape::Points if key.points => w::PrimitiveTopology::TriangleList,
                Shape::Points => w::PrimitiveTopology::PointList,
                Shape::Lines => w::PrimitiveTopology::LineList,
                Shape::Triangles if key.rectangles => w::PrimitiveTopology::TriangleStrip,
                Shape::Triangles => w::PrimitiveTopology::TriangleList,
            },
            strip_index_format: None,
            front_face: if key.polygon & 4 != 0 {
                w::FrontFace::Cw
            } else {
                w::FrontFace::Ccw
            },
            cull_mode: match key.polygon & 3 {
                1 if triangles => Some(w::Face::Front),
                2 if triangles => Some(w::Face::Back),
                _ => None,
            },
            unclipped_depth: !key.clip && clip,
            polygon_mode: if line && triangles && key.polygon & 8 != 0 && key.polygon >> 5 & 7 == 1
            {
                w::PolygonMode::Line
            } else {
                w::PolygonMode::Fill
            },
            conservative: false,
        },
        depth_stencil,
        multisample: w::MultisampleState {
            count: key.samples,
            mask: u64::from(key.sample_mask),
            alpha_to_coverage_enabled: key.coverage,
        },
        fragment: Some(w::FragmentState {
            module,
            entry_point: Some("fragment"),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}
