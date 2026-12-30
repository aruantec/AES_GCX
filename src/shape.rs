//! Specialized shaders for the enhanced picture. The structure of a draw
//! program (stages, combiners, texture formats, tests) becomes constants in
//! the shader. Addresses, sizes, colors and references stay in the scene, so
//! few shaders cover a game. The general shader draws until one is ready.
use crate::material::{self, FOG, HEADER, NEEDS_LOD, STAGE, SWAP, UPPER};
use std::{
    collections::HashMap,
    fmt::Write,
    sync::{Arc, Mutex},
};

/// The constant bits of a program: a mask and a value for each word.
pub(super) type Shape = [(u32, u32)];

/// Visit the words with bits which select code rather than data, together
/// with a mask of these bits.
#[inline(always)]
fn visit(m: &[u32], mut word: impl FnMut(usize, u32)) {
    // The pipeline state covers the depth test.
    word(5, !31);
    // References only matter with a test. No test at all is a zero word.
    word(6, if m[6] == 0 { !0 } else { !0xffff });
    word(7, !0);
    let count = m[7] as usize;
    let mut swaps = 0;
    for stage in 0..count {
        let d = HEADER + stage * STAGE;
        swaps |= m[d] & SWAP;
        word(d, !0);
        word(d + 1, !0);
        // Above the size are the format and the inputs, below the palette
        // address the wrap modes and the palette format.
        word(d + 3, !0xfffff);
        word(d + 4, 63);
        if m[d + 5] == u32::MAX {
            word(d + 5, !0);
        }
    }
    if swaps != 0 {
        word(13, !0);
    }
    if m[5] & FOG != 0 {
        word(HEADER + count * STAGE + 3, !0xfffff);
    }
    let tail = material::direct_words(m);
    for d in (tail..material::program_words(m)).step_by(STAGE) {
        word(d, !0xffffff);
        word(d + 3, !0xfffff);
        word(d + 4, 63);
        word(d + 7, !0);
    }
}
pub(super) fn outline(m: &[u32]) -> Vec<(u32, u32)> {
    let mut shape = vec![(0, 0); material::program_words(m)];
    visit(m, |i, mask| shape[i] = (mask, m[i] & mask));
    shape
}
/// Draw programs change thousands of times in a field, so they are told
/// apart by 64 bits instead of comparing them.
fn digest(m: &[u32]) -> u64 {
    let mut h = 0u64;
    visit(m, |i, mask| {
        let v = u64::from(mask) << 40 ^ u64::from(m[i] & mask) << 8 ^ i as u64;
        h = (h.rotate_left(23) ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    });
    h ^ h >> 32
}

fn format(desc: u32) -> &'static str {
    match desc >> 20 & 15 {
        0 => "format0",
        1 => "format1",
        2 => "format2",
        3 => "format3",
        4 => "format4",
        5 => "format5",
        6 => "format6",
        8..=10 => "palette",
        14 => "format14",
        _ => "",
    }
}

/// Lines of `shader` outside the tagged parts, and inside those listed. The
/// compiler would drop the others too, but takes ten times as long to do so.
fn prune<'a>(shader: impl Iterator<Item = &'a str>, parts: &[&str]) -> String {
    let mut out = String::new();
    let mut hidden = None;
    for line in shader {
        if let Some(tag) = line.trim().strip_prefix("//<") {
            let tag = tag.trim_end_matches('>');
            match tag.strip_prefix('/') {
                Some(end) if hidden == Some(end) => hidden = None,
                None if hidden.is_none() && !parts.contains(&tag) => hidden = Some(tag),
                _ => {}
            }
        } else if hidden.is_none() {
            out.push_str(line);
            out.push('\n');
        }
    }
    debug_assert!(hidden.is_none());
    out
}

const TAPS: &str = "\
fn taps(base:u32,desc:u32,mode:u32,width:u32,x:vec2u,y:vec2u,frac:vec2i)->vec4i {
    let near=vec2i(128)-frac;
    return sampleTexel(base,desc,mode,width,x.x,y.x)*(near.x*near.y)
        +sampleTexel(base,desc,mode,width,x.y,y.x)*(frac.x*near.y)
        +sampleTexel(base,desc,mode,width,x.x,y.y)*(near.x*frac.y)
        +sampleTexel(base,desc,mode,width,x.y,y.y)*(frac.x*frac.y);
}
";
const NO_TEXTURE: &str = "\
fn sampleStage(m:u32,o:u32,uv:vec2f,t:u32,q:vec3f,projective:bool)->vec4i {return vec4i(255);}
";

/// Give the functions of one stage names of their own.
fn rename(text: &str, stage: usize) -> String {
    ["texel(", "taps(", "sampleTexel(", "sampleStage(", "stage("]
        .iter()
        .fold(text.into(), |text: String, name| {
            text.replace(name, &format!("{}{stage}(", &name[..name.len() - 1]))
        })
}

/// `shader` without the parts under these tags. Others stay with their tags.
pub(super) fn without(shader: &str, parts: &[&str]) -> String {
    let mut out = String::new();
    let mut hidden = None;
    for line in shader.lines() {
        let tag = line
            .trim()
            .strip_prefix("//<")
            .map(|t| t.trim_end_matches('>'));
        match tag {
            Some(t) if hidden.is_none() && parts.contains(&t) => hidden = Some(t),
            Some(t) if hidden.is_some_and(|h| t.strip_prefix('/') == Some(h)) => hidden = None,
            _ if hidden.is_none() => {
                out.push_str(line);
                out.push('\n');
            }
            _ => {}
        }
    }
    debug_assert!(hidden.is_none());
    out
}
/// The texture coordinates that a program samples with, for paint.wgsl.
fn coordinates(shape: &Shape) -> String {
    let word = |i: usize| shape[i].1;
    let count = word(7) as usize;
    let mut used = [(false, false); 8];
    let first = shape.len() - STAGE * (word(5) >> 16 & 7) as usize;
    let stages = (HEADER..HEADER + STAGE * count).step_by(STAGE);
    for d in stages.filter(|d| word(d + 5) != u32::MAX) {
        let k = (word(d + 3) >> 24 & 3) as usize + if word(d) & UPPER != 0 { 4 } else { 0 };
        used[k].0 = true;
        used[k].1 |= word(d) & NEEDS_LOD != 0;
    }
    for d in (first..shape.len()).step_by(STAGE) {
        let k = (word(d + 3) >> 24 & 3) as usize + if word(d) & UPPER != 0 { 4 } else { 0 };
        used[k].0 = true;
    }
    let mut s = String::from("fn prepare(v:Varying) {\n");
    for (k, (sampled, sized)) in used.into_iter().enumerate() {
        if sampled {
            let _ = writeln!(s, "st[{k}]=v.c{k}.xy/v.c{k}.z;");
        }
        if sized {
            let _ = writeln!(s, "across[{k}]=dpdx(st[{k}]);down[{k}]=dpdy(st[{k}]);");
        }
    }
    s.push_str("}\n");
    s
}

/// A shader without general.wgsl for programs of one structure.
pub(super) fn source(shader: &str, shape: &Shape) -> String {
    let word = |i: usize| shape[i].1;
    let count = word(7) as usize;
    let mut parts = vec!["exact"];
    if word(5) & FOG != 0 {
        parts.push("fog");
    }
    let depth = word(5) & 0xc00 != 0 && count != 0;
    if depth {
        parts.push("depth");
    }
    let mut s = prune(shader.lines(), &parts);
    if s.contains("prepare(v);") {
        s.push_str(&coordinates(shape));
    }
    if depth {
        s = s.replace("sampleStage(", &format!("sampleStage{}(", count - 1));
    }
    s.push_str("fn code(m:u32,w:u32)->u32 {\nswitch w {\n");
    for (i, &(mask, value)) in shape.iter().enumerate() {
        let _ = match mask {
            0 => Ok(()),
            u32::MAX => writeln!(s, "case {i}u:{{return {value}u;}}"),
            _ => writeln!(
                s,
                "case {i}u:{{return (scene[m+{i}u]&{}u)|{value}u;}}",
                !mask
            ),
        };
    }
    s.push_str("default:{return scene[m+w];}\n}\n}\n");
    let mut calls = String::new();
    let bindings = shape.len() - STAGE * (word(5) >> 16 & 7) as usize..shape.len();
    for i in 0..count {
        let d = HEADER + i * STAGE;
        let mut parts = vec![format(word(d + 3))];
        if word(d) & NEEDS_LOD != 0 {
            parts.push("lod");
        }
        if word(d + 1) >> 24 != 0 {
            // Offsets can also come from the bindings of earlier stages.
            parts.push("indirect");
            parts.extend(bindings.clone().step_by(STAGE).map(|b| format(word(b + 3))));
        }
        let mut inside = false;
        let mut skip = false;
        let textured = word(d + 5) != u32::MAX;
        let lines = shader.lines().filter(|line| {
            match *line {
                "//<stage>" => (inside, skip) = (true, false),
                "//</stage>" => inside = false,
                _ => {
                    // The first function decides what a part is about.
                    if !textured && line.starts_with("fn ") {
                        skip = !line.starts_with("fn stage(");
                    }
                    return inside && !skip;
                }
            }
            false
        });
        let mut text = prune(lines, &parts);
        text.push_str(if textured { TAPS } else { NO_TEXTURE });
        s.push_str(&rename(&text, i));
        let _ = writeln!(calls, "stage{i}(m,{i}u,p,s);");
    }
    let _ = writeln!(
        s,
        "fn stages(m:u32,p:ptr<function,Tev>,s:Sample) {{\n{calls}}}"
    );
    s
}

/// Shapes by number, shared with the shader workers. Zero is no shape.
pub(super) type Known = Arc<Mutex<Vec<Arc<Shape>>>>;
#[derive(Default)]
pub(super) struct Shapes {
    numbers: HashMap<u64, u32>,
    last: (u64, u32),
    pub known: Known,
}
impl Shapes {
    /// More than any scene needs. Further ones use the general shader.
    const MOST: usize = 4096;
    /// The number of a shape from a file, unless no program has such a shape.
    pub fn restore(&mut self, shape: &Shape) -> Option<u32> {
        let mut m: Vec<u32> = shape.iter().map(|&(_, value)| value).collect();
        if m.len() <= HEADER || m[7] > 16 || m.len() != material::program_words(&m) {
            return None;
        }
        // References alone make another shape than no test, see `visit`.
        m[6] |= u32::from(shape[6].0 != !0);
        (outline(&m) == shape)
            .then(|| self.number(&m))
            .filter(|&n| n != 0)
    }
    pub fn number(&mut self, m: &[u32]) -> u32 {
        let id = digest(m);
        if self.last.0 == id {
            return self.last.1;
        }
        let known = self.numbers.get(&id).copied();
        let n = known.unwrap_or_else(|| {
            let mut known = self.known.lock().unwrap();
            if known.len() == Self::MOST {
                return 0;
            }
            known.push(outline(m).into());
            self.numbers.insert(id, known.len() as u32);
            known.len() as u32
        });
        self.last = (id, n);
        n
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    pub fn program() -> Vec<u32> {
        let mut m = vec![0; material::WORDS];
        m[5] = 7;
        m[6] = 0x3f0000;
        m[7] = 1;
        m[HEADER] = 0x908248f;
        m[HEADER + 1] = 0x8e670;
        m[HEADER + 3] = 1 << 20 | 63 << 10 | 63;
        m[HEADER + 4] = 5;
        m
    }
    #[test]
    fn data_keeps_a_shape_and_structure_changes_it() {
        let mut shapes = Shapes::default();
        let m = program();
        let first = shapes.number(&m);
        assert_eq!(first, 1);
        let mut with = |word: usize, bits: u32| {
            let mut m = m.clone();
            m[word] ^= bits;
            shapes.number(&m)
        };
        // Registers, blending, depth test, reference, konst color, size,
        // palette address, texture address and unused swap tables.
        for (word, bits) in [
            (0, !0),
            (4, !0),
            (5, 6),
            (6, 0x80),
            (HEADER + 2, !0),
            (HEADER + 3, 0x3ff),
            (HEADER + 4, 64),
            (HEADER + 5, 0x1000),
            (13, !0),
        ] {
            assert_eq!(with(word, bits), first, "word {word}");
        }
        for (word, bits) in [
            (5, 32),
            (6, 1 << 16),
            (7, 3),
            (HEADER, 1),
            (HEADER, 1 << 24),
            (HEADER, SWAP),
            (HEADER + 1, 16),
            (HEADER + 3, 1 << 21),
            (HEADER + 4, 1),
            (HEADER + 5, !0),
        ] {
            assert_ne!(with(word, bits), first, "word {word}");
        }
    }
    #[test]
    fn a_shape_from_a_file_has_the_number_of_its_program() {
        let mut m = program();
        let mut shapes = Shapes::default();
        for (word, bits) in [
            (0, 0),
            (6, 0x3f0000 ^ 1),
            (6, 1),
            (5, FOG),
            (5, 2 << 16),
            (HEADER, SWAP),
            (HEADER + 5, !0),
            (7, 2),
        ] {
            m[word] ^= bits;
            let shape = outline(&m);
            let n = shapes.restore(&shape);
            assert!(n.is_some(), "word {word}");
            assert_eq!(n, Some(shapes.number(&m)), "word {word}");
            // Anything else is refused and never read out of its bounds.
            for i in 0..shape.len() {
                for bit in 0..32 {
                    let mut other = shape.clone();
                    other[i].1 ^= 1 << bit;
                    if let Some(n) = shapes.restore(&other) {
                        assert_eq!(shapes.known.lock().unwrap()[n as usize - 1][..], other[..]);
                    }
                    other[i].0 ^= 1 << bit;
                    shapes.restore(&other);
                }
                assert_eq!(shapes.restore(&shape[..i]), None);
            }
        }
        assert_eq!(shapes.numbers.len(), shapes.known.lock().unwrap().len());
    }
    #[test]
    fn constants_keep_the_variable_bits() {
        let text = source("", &outline(&program()));
        assert!(text.contains("case 6u:{return (scene[m+6u]&65535u)|4128768u;}"));
        assert!(text.contains("case 7u:{return 1u;}"));
        assert!(!text.contains("case 0u:"));
        assert_eq!(text.matches("stage0(m,").count(), 1);
    }
    #[test]
    fn unused_parts_are_left_out() {
        let shader = concat!(include_str!("raster.wgsl"), include_str!("enhanced.wgsl"));
        let mut m = program();
        let text = |m: &[u32]| source(shader, &outline(m));
        let plain = text(&m);
        assert!(plain.contains("case 1u: { return vec4i(i32(byteAt(tile+i))); }"));
        assert!(!plain.contains("//<"));
        for (part, word, bits) in [
            ("case 8u,9u,10u:", HEADER + 3, 9 << 20 ^ 1 << 20),
            ("let lod=detail(", HEADER, NEEDS_LOD),
            ("let fogColor=", 5, FOG),
            ("z=textureDepth(", 5, 0x400),
        ] {
            assert!(!plain.contains(part), "{part}");
            m[word] ^= bits;
            assert!(text(&m).contains(part), "{part}");
            m[word] ^= bits;
        }
    }
}
