//! Surfaces of the guest as textures of the host.
//!
//! A surface belongs to its place in memory, its size and its format. Each slice of each
//! level knows when it got its contents. The newest contents may be in memory, in this
//! texture or in another one for the same memory:
//! - Data from memory is loaded when the area was marked and its checksum changed.
//! - Contents that were drawn go from texture to texture if both have the same layout.
//! - Contents with another layout go through memory, but only for reading. A target takes
//!   nothing from such surfaces, as programs use one area for several targets in turn.
//! - Contents that were drawn are written to memory only if something reads them there.
use super::{Front, HashMap, Targets, Time, blit, level, timed, worker::*};
use crate::wiiu::{
    Memory,
    gx2::Surf,
    marks::digest,
    texture::{Description, Kind},
    tiles, video,
};
use std::sync::mpsc::{Receiver, channel};
use wgpu as w;

/// Pictures for which a target surely keeps its memory.
const RECENT: u64 = 2;
/// Pictures without a request until the processor does not count as interested in a part.
const ASKED: u64 = 4;
/// Pictures after which an unused texture goes away.
const AGE: u64 = 900;

#[derive(Clone, Copy, Default)]
pub(super) struct Clear {
    pub color: Option<[f32; 4]>,
    pub depth: Option<f32>,
    pub stencil: Option<u32>,
}
impl Clear {
    pub fn any(&self) -> bool {
        self.color.is_some() || self.depth.is_some() || self.stencil.is_some()
    }
}

/// Colors as an sRGB surface stores them, and back.
pub(super) fn encoded(c: [f32; 4]) -> [f32; 4] {
    let curve = |v: f32| match v.clamp(0., 1.) {
        v if v <= 0.003_130_8 => 12.92 * v,
        v => 1.055 * v.powf(1. / 2.4) - 0.055,
    };
    [curve(c[0]), curve(c[1]), curve(c[2]), c[3]]
}
fn decoded(c: [f32; 4]) -> [f32; 4] {
    let curve = |v: f32| match v {
        v if v <= 0.040_45 => v / 12.92,
        v => ((v + 0.055) / 1.055).powf(2.4),
    };
    [curve(c[0]), curve(c[1]), curve(c[2]), c[3]]
}

/// One slice of one level.
#[derive(Clone, Copy, Default)]
pub(super) struct Part {
    /// Order of the last change of the contents.
    pub order: u64,
    digest: u64,
    /// The mark up to which the checksum is known.
    seen: u32,
    /// The checksum is known and the contents are valid.
    loaded: bool,
    /// The contents were drawn and memory does not have them.
    pub drawn: bool,
    /// The picture that was drawn last.
    picture: u64,
    /// How often that was done for it so far.
    times: u32,
    /// The picture in which the processor asked for the contents and `times` for them.
    asked: Option<(u64, u32)>,
    /// The first picture since when it has been drawn again and again.
    since: u64,
    /// Not performed yet.
    pub clear: Clear,
}

/// Memory of a part.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Area {
    start: u32,
    len: u32,
    /// In elements. Parts with the same values except for the size have the same layout.
    pitch: u32,
    bytes: u32,
    samples: u32,
    tile: u32,
    size: [u32; 2],
}
impl Area {
    fn meets(&self, start: u32, end: u32) -> bool {
        self.start < end && start < self.start + self.len
    }
}

struct Overlap {
    other: u32,
    /// Parts of this one and the other one with the same layout and place.
    pairs: Vec<(u32, u32)>,
    /// Some memory is shared in another way.
    mixed: bool,
}

pub(super) struct Image {
    pub desc: Description,
    pub format: w::TextureFormat,
    /// The data of the texture is that of the description.
    exact: bool,
    /// Texels for each one of the console.
    pub scale: u32,
    usage: Use,
    pub samples: u32,
    pub texture: w::Texture,
    pub parts: Vec<Part>,
    areas: Vec<Area>,
    start: u32,
    end: u32,
    overlaps: Vec<Overlap>,
    /// Mark, epoch and view of the last complete check.
    pub(super) checked: (u32, u64, [u32; 2]),
    views: HashMap<ViewKey, (u64, w::TextureView)>,
    /// The batch that used the texture last.
    pub batch: u64,
    picture: u64,
    /// One sample of a multisample texture, and a copy for drawing with the own contents.
    single: Option<(w::Texture, u64)>,
    /// The average in the size of the console, which effects read.
    small: Option<(w::Texture, u64)>,
    shadow: Option<w::Texture>,
    /// Order of the contents that the copy has.
    shadowed: u64,
    number: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ViewKey {
    pub dimension: Option<w::TextureViewDimension>,
    pub srgb: bool,
    pub mips: [u32; 2],
    pub slices: [u32; 2],
    /// The texture with one sample, the copy or the average.
    pub other: u8,
}

impl Image {
    /// Whether memory has the contents of the last comparison, whatever the marks say.
    fn matches(&self, part: usize, m: &Memory) -> bool {
        let (p, a) = (&self.parts[part], &self.areas[part]);
        m.view(a.start, a.len as usize)
            .is_ok_and(|data| digest(data, 0) == p.digest)
    }
    /// Whether another texture has some of the same memory.
    pub fn shares(&self, other: u32) -> bool {
        self.overlaps.iter().any(|o| o.other == other)
    }
    pub fn part(&self, mip: u32, slice: u32) -> usize {
        let layers = self.areas.len() as u32 / self.desc.mips;
        (mip * layers + slice) as usize
    }
    fn place(&self, part: usize) -> (u32, u32) {
        let layers = self.areas.len() / self.desc.mips as usize;
        ((part / layers) as u32, (part % layers) as u32)
    }
    /// Size of a level in texels of the host.
    pub fn size(&self, mip: u32) -> [u32; 2] {
        let [w, h, _] = self.desc.size(mip);
        [w * self.scale, h * self.scale]
    }
    /// The same for copies, which take whole blocks.
    fn physical(&self, mip: u32) -> [u32; 2] {
        let block = self.desc.format.block() as u32;
        self.size(mip).map(|v| v.next_multiple_of(block))
    }
    pub fn view(&mut self, front_ids: &mut u64, key: ViewKey) -> &(u64, w::TextureView) {
        let texture = match key.other {
            0 => &self.texture,
            1 => self.single.as_ref().map_or(&self.texture, |s| &s.0),
            SMALL => self.small.as_ref().map_or(&self.texture, |s| &s.0),
            _ => self.shadow.as_ref().unwrap_or(&self.texture),
        };
        let depth = self.format.is_depth_stencil_format();
        let make = || {
            *front_ids += 1;
            let format = if depth {
                self.format
            } else if key.srgb {
                self.format.add_srgb_suffix()
            } else {
                self.format.remove_srgb_suffix()
            };
            let view = texture.create_view(&w::TextureViewDescriptor {
                format: (!depth).then_some(format),
                dimension: key.dimension,
                aspect: if depth && key.dimension.is_some() && key.mips[1] != 0 {
                    w::TextureAspect::DepthOnly
                } else {
                    w::TextureAspect::All
                },
                base_mip_level: key.mips[0],
                mip_level_count: Some(key.mips[1].max(1)),
                base_array_layer: key.slices[0],
                array_layer_count: Some(key.slices[1]),
                ..Default::default()
            });
            (*front_ids, view)
        };
        self.views.entry(key).or_insert_with(make)
    }
}

#[derive(Default)]
pub(super) struct Images {
    pub list: Vec<Option<Image>>,
    names: HashMap<(Surf, bool), u32>,
    order: u64,
    /// Changes when a texture that shares memory gets new contents.
    pub epoch: u64,
    numbers: u64,
    pub views: u64,
    pub picture: u64,
    /// Linear parts that the processor may read after the next synchronization.
    wanted: Vec<(u32, usize)>,
    /// Parts that the processor is going to ask for, as it did in the last pictures.
    pub due: Vec<(u32, usize)>,
    /// Those that the host copies already.
    early: Vec<Early>,
}
struct Early {
    /// Of the texture.
    number: u64,
    part: usize,
    order: u64,
    contents: Receiver<Contents>,
}

impl std::ops::Index<u32> for Images {
    type Output = Image;
    fn index(&self, id: u32) -> &Image {
        self.list[id as usize].as_ref().expect("a live texture")
    }
}
impl std::ops::IndexMut<u32> for Images {
    fn index_mut(&mut self, id: u32) -> &mut Image {
        self.list[id as usize].as_mut().expect("a live texture")
    }
}

impl Images {
    /// Copies for the processor that it has not asked for yet.
    #[cfg(test)]
    pub fn ahead(&self) -> usize {
        self.early.len()
    }
    /// Identity of a texture, which a reused place in the list does not have.
    pub fn number(&self, id: u32) -> Option<u64> {
        Some(self.list.get(id as usize)?.as_ref()?.number)
    }
    /// Forgets all textures. Numbers go on, since groups of bindings use them.
    pub fn reset(&mut self) {
        *self = Self {
            views: self.views,
            picture: self.picture,
            numbers: self.numbers,
            ..Default::default()
        };
    }
    /// Counts the textures so far.
    pub fn created(&self) -> u64 {
        self.numbers
    }
    /// Whether there is a texture for a surface.
    pub fn known(&self, surf: Surf, depth: bool) -> bool {
        self.names.contains_key(&(surf.storage(), depth))
    }
    pub fn named(&self, storage: Surf, depth: bool) -> Option<u32> {
        self.names.get(&(storage, depth)).copied()
    }
    fn newest(&self, id: u32) -> u64 {
        self[id].parts.iter().map(|p| p.order).max().unwrap_or(0)
    }
    /// Whether the copy was made for the pass that is open.
    pub fn shadowed(&self, id: u32) -> bool {
        self[id].shadow.is_some() && self[id].shadowed == self.newest(id)
    }
    /// Notes that the next pass draws on after the copy.
    pub fn set_shadowed(&mut self, id: u32) {
        self[id].shadowed = u64::MAX;
    }
    /// The GPU changes a part.
    fn drawn(&mut self, id: u32, part: usize) {
        self.order += 1;
        let (order, picture) = (self.order, self.picture);
        let image = &mut self[id];
        if image.shadowed == u64::MAX {
            image.shadowed = order;
        }
        let p = &mut image.parts[part];
        if picture - p.picture > RECENT {
            p.since = picture;
        }
        p.times = if p.picture == picture { p.times + 1 } else { 1 };
        p.order = order;
        p.picture = picture;
        p.drawn = true;
        p.loaded = true;
        let due = p
            .asked
            .is_some_and(|(last, times)| last + ASKED >= picture && times == p.times);
        if !image.overlaps.is_empty() {
            self.epoch += 1;
        }
        if due {
            self.due.push((id, part));
        }
    }
}

/// What a title draws to a target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Use {
    /// Nothing so far.
    #[default]
    Open,
    /// Glow, blur and the like: small, only colors, and always in the size of the console.
    /// Such programs read their source at fixed distances. In a larger target there are
    /// gaps between them, which are visible as a grid.
    Effect,
    /// Everything else. A surface that had a depth buffer once stays one.
    Scene,
}
/// Effects have fewer pixels than the smaller one of the two screens.
const EFFECT: u32 = 854 * 480;
/// The `other` of a view that shows the average.
pub(super) const SMALL: u8 = 3;

/// So many pictures make a target one that every picture draws again.
const STEADY: u64 = 30;
impl Images {
    /// Whether the title draws this part for each picture, so that nothing stays wrong.
    pub fn steady(&self, id: u32, part: usize) -> bool {
        let p = &self[id].parts[part];
        self.picture - p.picture <= RECENT && p.picture >= p.since + STEADY
    }
}

fn areas(d: &Description, m: &mut Memory, key: Surf) -> Result<Vec<Area>, String> {
    // The rows of a level follow from the surface that the library would compute.
    let mut out = Vec::new();
    let image = {
        let at = video::SCRATCH;
        key.write(m, at);
        m.set(at + 0x3c, key.pitch());
        let image = tiles::Image::read(m, at);
        m.fill(at, 0x74, 0)?;
        image?
    };
    for mip in 0..d.mips {
        let level = image.surface.level(mip)?;
        for slice in 0..d.slices(mip) {
            let range = d.slice_range(mip, slice)?;
            out.push(Area {
                start: range.start,
                len: range.end - range.start,
                pitch: if mip == 0 { key.pitch() } else { level.pitch },
                bytes: level.bytes,
                samples: level.samples,
                tile: level.tile,
                size: [level.width, level.height],
            });
        }
        // Volumes have fewer slices in the small levels. Keep the same number.
        let layers = d.slices(0);
        while out.len() < (layers * (mip + 1)) as usize {
            out.push(Area {
                start: 0,
                len: 0,
                pitch: 0,
                bytes: 0,
                samples: 0,
                tile: 0,
                size: [0; 2],
            });
        }
    }
    Ok(out)
}

impl Front {
    /// What a pass with these targets draws. They need one scale, so a scene among them
    /// decides for all.
    pub(super) fn usage(&self, t: &Targets) -> Use {
        let mut colors = t.color.iter().filter(|c| !c.none());
        let effect = |c: &Surf| {
            let [w, h] = level(c);
            let old = self.images.names.get(&(c.storage(), false));
            w * h < EFFECT && old.is_none_or(|&id| self.images[id].usage != Use::Scene)
        };
        if t.depth.none() && colors.all(effect) {
            Use::Effect
        } else {
            Use::Scene
        }
    }
    /// The texture for a surface. `target` asks for one that can be drawn to.
    pub(super) fn image(
        &mut self,
        surf: Surf,
        kind: Kind,
        m: &mut Memory,
        target: bool,
    ) -> Result<u32, String> {
        let depth = kind == Kind::Depth;
        let key = (surf.storage(), depth);
        let old = self.images.names.get(&key).copied();
        let usage = match old.map(|id| self.images[id].usage) {
            Some(Use::Scene) => Use::Scene,
            Some(last) if self.usage == Use::Open => last,
            _ => self.usage,
        };
        let small = surf.width().min(surf.height()) <= 8;
        let scale = if target && !small && usage != Use::Effect {
            self.scale
        } else {
            1
        };
        if let Some(id) = old {
            let picture = self.images.picture;
            let image = &mut self.images[id];
            image.picture = picture;
            image.usage = usage;
            if target && !self.caps.target(image.format) {
                return Err(format!("target of format {:?}", image.format));
            }
            if target && image.scale != scale {
                self.rescale(id, scale)?;
            }
            return Ok(id);
        }
        let mut desc = video::describe(m, key.0, kind)?.whole();
        if !self.caps.bc {
            desc = desc.decompressed();
        }
        if !self.caps.norm16 {
            desc = desc.without_norm16();
        }
        let areas = areas(&desc, m, key.0)?;
        let (format, exact) = self.caps.format(&desc, target);
        let samples = match desc.samples {
            1 => 1,
            _ if self.caps.multisample(format) => 4,
            _ => 1,
        };
        let texture = self.create(&desc, format, samples, scale)?;
        let used = || areas.iter().filter(|a| a.len != 0);
        let start = used().map(|a| a.start).min().unwrap_or(0);
        let end = used().map(|a| a.start + a.len).max().unwrap_or(0);
        self.images.numbers += 1;
        let mut image = Image {
            desc,
            format,
            exact,
            scale,
            usage,
            samples,
            texture,
            parts: vec![Part::default(); areas.len()],
            areas,
            start,
            end,
            overlaps: Vec::new(),
            checked: (0, u64::MAX, [0; 2]),
            views: HashMap::default(),
            batch: 0,
            picture: self.images.picture,
            single: None,
            small: None,
            shadow: None,
            shadowed: 0,
            number: self.images.numbers,
        };
        let free = self.images.list.iter().position(|i| i.is_none());
        let id = free.unwrap_or(self.images.list.len()) as u32;
        for (other, old) in self.images.list.iter_mut().enumerate() {
            let Some(old) = old else { continue };
            if old.start >= end || start >= old.end {
                continue;
            }
            let mut pairs = Vec::new();
            let mut mixed = false;
            for (i, a) in image.areas.iter().enumerate().filter(|(_, a)| a.len != 0) {
                for (j, b) in old.areas.iter().enumerate() {
                    if b.len == 0 || !b.meets(a.start, a.start + a.len) {
                        continue;
                    }
                    let layout = |a: &Area| (a.start, a.pitch, a.bytes, a.samples, a.tile);
                    if layout(a) == layout(b) {
                        pairs.push((i as u32, j as u32));
                    } else {
                        mixed = true;
                    }
                }
            }
            if pairs.is_empty() && !mixed {
                continue;
            }
            old.overlaps.push(Overlap {
                other: id,
                pairs: pairs.iter().map(|&(a, b)| (b, a)).collect(),
                mixed,
            });
            old.checked.1 = u64::MAX;
            image.overlaps.push(Overlap {
                other: other as u32,
                pairs,
                mixed,
            });
        }
        if free.is_some() {
            self.images.list[id as usize] = Some(image);
        } else {
            self.images.list.push(Some(image));
        }
        self.images.names.insert(key, id);
        self.images.epoch += 1;
        Ok(id)
    }

    fn create(
        &self,
        d: &Description,
        format: w::TextureFormat,
        samples: u32,
        scale: u32,
    ) -> Result<w::Texture, String> {
        let mut usage = w::TextureUsages::TEXTURE_BINDING
            | w::TextureUsages::COPY_SRC
            | w::TextureUsages::COPY_DST;
        if self.caps.target(format) {
            usage |= w::TextureUsages::RENDER_ATTACHMENT;
        }
        let mut size = d.extent();
        size.width *= scale;
        size.height *= scale;
        let mips = if samples > 1 { 1 } else { d.mips };
        let views = [format.add_srgb_suffix(), format.remove_srgb_suffix()];
        // The host may have no memory left.
        let memory = self.device.push_error_scope(w::ErrorFilter::OutOfMemory);
        let valid = self.device.push_error_scope(w::ErrorFilter::Validation);
        let create = || {
            self.device.create_texture(&w::TextureDescriptor {
                label: None,
                size,
                mip_level_count: mips,
                sample_count: samples,
                dimension: d.texture_dimension(),
                format,
                usage,
                view_formats: if views[0] != views[1] { &views } else { &[] },
            })
        };
        let texture = timed(Time::Create, create);
        let errors = [valid, memory].map(|scope| pollster::block_on(scope.pop()));
        match errors.into_iter().flatten().next() {
            Some(e) => Err(format!("texture: {e}")),
            None => Ok(texture),
        }
    }

    /// Gives a texture that has become a target another size.
    fn rescale(&mut self, id: u32, scale: u32) -> Result<(), String> {
        let image = &self.images[id];
        if image.desc.format.block() > 1 || !self.caps.target(image.format) {
            return Ok(());
        }
        self.end_pass();
        for part in 0..self.images[id].parts.len() {
            self.settle(id, part);
        }
        let image = &self.images[id];
        let new = self.create(&image.desc, image.format, image.samples, scale)?;
        self.images.numbers += 1;
        let number = self.images.numbers;
        let image = &mut self.images[id];
        let old = std::mem::replace(&mut image.texture, new.clone());
        let last = std::mem::replace(&mut image.scale, scale);
        image.views.clear();
        image.single = None;
        image.small = None;
        image.shadow = None;
        image.number = number;
        image.batch = self.batch.number;
        let volume = new.dimension() == w::TextureDimension::D3;
        for part in 0..self.images[id].parts.len() {
            let image = &self.images[id];
            let (mip, slice) = image.place(part);
            if image.parts[part].order == 0 || image.areas[part].len == 0 {
                continue;
            }
            let [width, height, _] = image.desc.size(mip);
            let from = info(&old, mip, slice);
            let to = info(&new, mip, slice);
            let ratio = scale as f32 / last as f32;
            let size = [width * last, height * last].map(|v| v as f32 * ratio);
            let area = [width * scale, height * scale];
            if volume {
                // Only slices of arrays can be scaled. Memory still has loaded ones.
                self.images[id].parts[part] = Part::default();
                continue;
            }
            blit::blit(self, &from, &to, size, area);
        }
        self.images.epoch += 1;
        Ok(())
    }

    /// Notes that the current batch uses a texture.
    pub(super) fn use_image(&mut self, id: u32) {
        let (number, picture) = (self.batch.number, self.images.picture);
        let image = &mut self.images[id];
        image.batch = number;
        image.picture = picture;
    }

    /// Performs a clear that waits for a pass.
    pub(super) fn settle(&mut self, id: u32, part: usize) {
        let clear = std::mem::take(&mut self.images[id].parts[part].clear);
        if !clear.any() {
            return;
        }
        self.end_pass();
        let (mip, slice) = self.images[id].place(part);
        let (color, depth) = self.attachments(id, mip, slice, false, false, clear);
        self.use_image(id);
        let at = self.batch.draws.len();
        self.batch.commands.push(Command::Pass(Pass {
            colors: color.into_iter().map(Some).collect(),
            depth,
            draws: at..at,
        }));
    }

    /// A part as something to draw to.
    pub(super) fn attachments(
        &mut self,
        id: u32,
        mip: u32,
        slice: u32,
        srgb: bool,
        read_only: bool,
        clear: Clear,
    ) -> (Option<Attachment>, Option<DepthAttachment>) {
        let images = &mut self.images;
        let volume = images[id].texture.dimension() == w::TextureDimension::D3;
        let stencil = images[id].format.has_stencil_aspect();
        let depth = images[id].format.is_depth_stencil_format();
        let key = ViewKey {
            dimension: Some(if volume {
                w::TextureViewDimension::D3
            } else {
                w::TextureViewDimension::D2
            }),
            srgb,
            // No count tells `view` that depth and stencil are used together.
            mips: [mip, u32::from(!depth)],
            slices: if volume { [0, 1] } else { [slice, 1] },
            other: 0,
        };
        let mut views = images.views;
        let view = images[id].view(&mut views, key).1.clone();
        images.views = views;
        if depth {
            let depth = DepthAttachment {
                view,
                clear: clear.depth,
                clear_stencil: clear.stencil,
                stencil,
                read_only,
            };
            (None, Some(depth))
        } else {
            let color = Attachment {
                view,
                depth_slice: volume.then_some(slice),
                resolve: None,
                clear: clear.color.map(|c| if srgb { decoded(c) } else { c }),
            };
            (Some(color), None)
        }
    }

    /// Compares memory with the checksum. Returns whether it has other contents than the
    /// texture had when they were the same.
    fn compare(&mut self, id: u32, part: usize, m: &Memory) -> bool {
        let image = &mut self.images[id];
        let (p, a) = (&mut image.parts[part], &image.areas[part]);
        if a.len == 0 {
            return false;
        }
        if p.loaded && !m.marks.since(a.start, a.len as usize, p.seen) {
            p.seen = m.marks.now();
            return false;
        }
        let Ok(data) = m.view(a.start, a.len as usize) else {
            return false;
        };
        let sum = timed(Time::Check, || digest(data, 0));
        p.seen = m.marks.now();
        let changed = !p.loaded || p.digest != sum;
        p.digest = sum;
        changed
    }

    /// Loads a part if memory has newer contents.
    fn load(&mut self, id: u32, part: usize, m: &Memory) -> Result<(), String> {
        if self.compare(id, part, m) {
            self.replace(id, part, m)?;
        }
        Ok(())
    }
    /// Loads a part after a comparison has found newer contents.
    fn replace(&mut self, id: u32, part: usize, m: &Memory) -> Result<(), String> {
        self.images.order += 1;
        let order = self.images.order;
        let image = &mut self.images[id];
        let first = !image.parts[part].loaded;
        // Nothing in this batch can depend on what was there before.
        let fresh = image.parts[part].order == 0;
        let p = &mut image.parts[part];
        p.loaded = true;
        p.drawn = false;
        p.order = order;
        p.clear = Clear::default();
        // Assumption: programs fill multisample and depth surfaces with the GPU.
        if image.samples > 1 || !image.exact || first && image.desc.is_depth() {
            return Ok(());
        }
        let (mip, slice) = image.place(part);
        let area = image.areas[part];
        let [width, height, _] = image.desc.size(mip);
        let block = image.desc.format.block() as u32;
        let plain = image.scale == 1 && !image.desc.is_depth();
        let through = image.desc.format.data().wgpu();
        if !plain && !self.caps.texture(through) {
            return Ok(());
        }
        let upload = Upload {
            to: info(&image.texture, mip, slice),
            size: [width, height].map(|v| v.next_multiple_of(block)),
            row: image.desc.row(mip) as u32,
            rows: image.desc.rows(mip) as u32,
            data: m.view(area.start, area.len as usize)?.to_vec(),
            source: Some((image.desc, mip, slice)),
        };
        if plain {
            if image.batch == self.batch.number && !fresh {
                self.end_pass();
                self.batch.commands.push(Command::Upload(upload));
            } else {
                self.early(upload);
            }
            return Ok(());
        }
        // Through a plain texture of the size of the console.
        let texture = self.device.create_texture(&w::TextureDescriptor {
            label: None,
            size: w::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: through,
            usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let to = info(&image.texture, mip, slice);
        let size = image.size(mip);
        let from = info(&texture, 0, 0);
        self.early(Upload {
            to: from.clone(),
            ..upload
        });
        self.end_pass();
        self.use_image(id);
        blit::blit(self, &from, &to, size.map(|v| v as f32), size);
        Ok(())
    }

    /// Contents for a texture in front of the batch. When a scene starts there are
    /// thousands, so other threads take care of them in groups.
    fn early(&mut self, upload: Upload) {
        let list = &mut self.batch.early;
        list.push(upload);
        let bytes = |list: &[Upload]| list.iter().map(|u| u.data.len()).sum::<usize>();
        if list.len() < GROUP && (list.len() % 8 != 0 || bytes(list) < GROUP_BYTES) {
            return;
        }
        let list = std::mem::take(list);
        self.ahead(move |device| uploads(device, &list));
    }

    /// Notes that a part is about to be replaced as a whole.
    pub(super) fn cover(&mut self, id: u32, part: usize, m: &Memory) {
        self.compare(id, part, m);
    }

    /// Makes parts valid for reading, or for drawing if `target`.
    pub(super) fn sync(
        &mut self,
        id: u32,
        mips: [u32; 2],
        slices: [u32; 2],
        m: &mut Memory,
        target: bool,
    ) -> Result<(), String> {
        let view = [mips[0] | mips[1] << 16, slices[0] | slices[1] << 16];
        let image = &self.images[id];
        // Without shared memory it does not matter what happens to other textures.
        let alone = image.overlaps.is_empty();
        let epoch = if alone { 0 } else { self.images.epoch };
        let now = (m.marks.now(), epoch, view);
        if image.checked == now {
            return Ok(());
        }
        if image.checked.1 == epoch
            && image.checked.2 == view
            && !m.marks.since(
                image.start,
                (image.end - image.start) as usize,
                image.checked.0,
            )
        {
            self.images[id].checked.0 = now.0;
            return Ok(());
        }
        for mip in mips[0]..mips[0] + mips[1] {
            for slice in slices[0]..slices[0] + slices[1] {
                let part = self.images[id].part(mip, slice);
                if self.images[id].areas.get(part).is_none_or(|a| a.len == 0) {
                    continue;
                }
                self.sync_part(id, part, m, target)?;
                if !target {
                    self.settle(id, part);
                }
            }
        }
        // Writing back or loading may have changed both numbers.
        let mut epoch = if alone { 0 } else { self.images.epoch };
        // A clear that waits for a draw is not done yet.
        if target && self.images[id].parts.iter().any(|p| p.clear.any()) {
            epoch = u64::MAX;
        }
        self.images[id].checked = (m.marks.now(), epoch, view);
        Ok(())
    }
    fn sync_part(
        &mut self,
        id: u32,
        part: usize,
        m: &mut Memory,
        target: bool,
    ) -> Result<(), String> {
        // The newest contents that another texture has.
        let mut newest: Option<(u64, u32, usize)> = None;
        for i in 0..self.images[id].overlaps.len() {
            let o = &self.images[id].overlaps[i];
            let other = o.other;
            let pair = o.pairs.iter().find(|p| p.0 as usize == part);
            if let Some(&(_, theirs)) = pair {
                let p = self.images[other].parts[theirs as usize];
                if p.drawn
                    && p.order > self.images[id].parts[part].order
                    && newest.is_none_or(|n| n.0 < p.order)
                {
                    newest = Some((p.order, other, theirs as usize));
                }
            }
            // What was drawn here before another layout replaced it is of no use anymore, so
            // programs do not read it. Levels they bind without need are like that.
            if !o.mixed || target || self.images[id].parts[part].drawn {
                continue;
            }
            let own = self.images[id].areas[part];
            for theirs in 0..self.images[other].parts.len() {
                let image = &self.images[other];
                let (p, a) = (image.parts[theirs], image.areas[theirs]);
                if p.drawn
                    && p.order > self.images[id].parts[part].order
                    && a.len != 0
                    && a.meets(own.start, own.start + own.len)
                    && !self.images[id].overlaps[i]
                        .pairs
                        .contains(&(part as u32, theirs as u32))
                {
                    self.store(other, theirs, false, m)?;
                }
            }
        }
        if let Some((_, other, theirs)) = newest {
            if self.compare(other, theirs, m) {
                // Memory is newer than both.
                self.replace(other, theirs, m)?;
            } else if self.transfer(other, theirs, id, part) {
                let order = self.images[other].parts[theirs].order;
                self.compare(id, part, m);
                let p = &mut self.images[id].parts[part];
                p.loaded = true;
                p.order = order;
                p.drawn = false;
                return Ok(());
            } else if !target {
                self.store(other, theirs, false, m)?;
            }
        }
        self.load(id, part, m)
    }

    /// Copies a part to one of another texture. False if there is no way to do that.
    pub(super) fn transfer(&mut self, from: u32, a: usize, to: u32, b: usize) -> bool {
        if from == to && a == b {
            return true;
        }
        self.settle(from, a);
        let (source, target) = (&self.images[from], &self.images[to]);
        let (mip, slice) = source.place(a);
        let (to_mip, to_slice) = target.place(b);
        let spots = (
            info(&source.texture, mip, slice),
            info(&target.texture, to_mip, to_slice),
        );
        let formats = [source.format, target.format].map(|f| f.remove_srgb_suffix());
        let depth = formats.map(|f| f.is_depth_stencil_format());
        let sizes = [source.physical(mip), target.physical(to_mip)];
        let common = [0, 1].map(|i| sizes[0][i].min(sizes[1][i]));
        let same = source.scale == target.scale && source.samples == target.samples;
        let exact = source.exact && target.exact;
        let volume = [source, target].map(|i| i.texture.dimension() == w::TextureDimension::D3);
        let clear = target.parts[b].clear.any() && common != target.physical(to_mip);
        if clear {
            self.settle(to, b);
        } else {
            self.images[to].parts[b].clear = Clear::default();
        }
        let (source, target) = (&self.images[from], &self.images[to]);
        // The host copies depth and several samples only as a whole.
        let parts = !depth[0] && source.samples == 1;
        let command = if same && formats[0] == formats[1] && (parts || sizes[0] == sizes[1]) {
            let [width, height] = common;
            Command::Copy {
                from: spots.0,
                to: spots.1,
                size: w::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                whole: !parts,
            }
        } else if same
            && exact
            && source.samples == 1
            && source.scale == 1
            && !depth[1]
            && source.desc.format.bytes() == target.desc.format.bytes()
            && (!depth[0] || sizes[0] == common)
        {
            let blocks = [source, target].map(|i| i.desc.format.block() as u32);
            let area = [0, 1].map(|i| (sizes[0][i] / blocks[0]).min(sizes[1][i] / blocks[1]));
            Command::Cast {
                from: spots.0,
                to: spots.1,
                from_size: area.map(|v| v * blocks[0]),
                to_size: area.map(|v| v * blocks[1]),
                row: area[0] * source.desc.format.bytes() as u32,
                rows: area[1],
            }
        } else if source.desc.guest_format & 0x3f == target.desc.guest_format & 0x3f
            && !volume[0]
            && target.samples == 1
            && self.caps.target(target.format)
            && blit::possible(source.format, target.format)
        {
            let ratio = target.scale as f32 / source.scale as f32;
            let size = sizes[0].map(|v| v as f32 * ratio);
            let limit = target.size(to_mip);
            let area = [0, 1].map(|i| limit[i].min(size[i].ceil() as u32));
            self.end_pass();
            self.use_image(from);
            self.use_image(to);
            blit::blit(self, &spots.0, &spots.1, size, area);
            return true;
        } else {
            return false;
        };
        self.end_pass();
        self.use_image(from);
        self.use_image(to);
        // The host does not copy between levels of the same slice.
        match command {
            Command::Copy {
                from: first,
                to: last,
                size,
                whole,
            } if from == to => {
                let image = &self.images[from];
                let Ok(texture) =
                    self.create(&image.desc, image.format, image.samples, image.scale)
                else {
                    return false;
                };
                let between = info(&texture, first.mip, first.slice);
                let (a, b) = (between.clone(), between);
                for (from, to) in [(first, a), (b, last)] {
                    self.batch.commands.push(Command::Copy {
                        from,
                        to,
                        size,
                        whole,
                    });
                }
            }
            command => self.batch.commands.push(command),
        }
        true
    }

    /// The GPU changes a part. What memory had before that does not matter to `store`, also
    /// if nobody has told about it.
    pub(super) fn drawn(&mut self, id: u32, part: usize, m: &Memory) {
        let now = self.images.picture;
        let image = &mut self.images[id];
        let (p, a) = (&mut image.parts[part], &image.areas[part]);
        if now - p.picture > RECENT
            && let Ok(data) = m.view(a.start, a.len as usize)
        {
            p.digest = digest(data, 0);
        }
        self.images.drawn(id, part);
    }

    /// Writes contents that were drawn to memory, unless a program has put something
    /// else there in the meantime.
    ///
    /// Programs that use the memory of an old surface for themselves do not have to flush
    /// it, so there is no mark. `careful` looks at the memory in any case, and a surface
    /// that was not used lately never replaces such data.
    pub(super) fn store(
        &mut self,
        id: u32,
        part: usize,
        careful: bool,
        m: &mut Memory,
    ) -> Result<(), String> {
        if !self.images[id].parts[part].drawn {
            return Ok(());
        }
        if self.compare(id, part, m) {
            return self.replace(id, part, m);
        }
        let picture = self.images.picture;
        let image = &self.images[id];
        if !image.exact || image.samples > 1 {
            return Ok(());
        }
        if careful || picture > image.picture + 1 {
            if !image.matches(part, m) {
                return Ok(());
            }
        }
        let (number, order) = (image.number, image.parts[part].order);
        let same = |e: &Early| (e.number, e.part, e.order) == (number, part, order);
        let early = self.images.early.iter().position(same);
        let contents = if let Some(i) = early {
            self.images.early.swap_remove(i).contents
        } else {
            self.settle(id, part);
            let Some(contents) = self.request(id, part) else {
                return Ok(());
            };
            self.submit(false);
            contents
        };
        let device = &self.device;
        let data = timed(Time::Read, || contents.recv().map(|c| c.wait(device)));
        let data = data.map_err(|_| "no data from the GPU")?;
        let image = &mut self.images[id];
        let desc = image.desc;
        let (mip, slice) = image.place(part);
        if data.len() != desc.bytes(mip) {
            return Err("incomplete data from the GPU".into());
        }
        if !careful {
            image.parts[part].asked = Some((picture, image.parts[part].times));
        }
        let area = image.areas[part];
        // Later contents of the same memory stay the valid ones, unless a program has
        // replaced them already.
        let mut later = Vec::new();
        for o in &self.images[id].overlaps {
            let image = &self.images[o.other];
            for (theirs, (p, a)) in image.parts.iter().zip(&image.areas).enumerate() {
                if p.loaded
                    && p.order > order
                    && a.meets(area.start, area.start + area.len)
                    && (!careful || image.matches(theirs, m))
                {
                    later.push((o.other, theirs));
                }
            }
        }
        desc.encode(m, mip, slice, &data)?;
        m.marks.mark(area.start, area.len as usize);
        self.images[id].parts[part].drawn = false;
        self.images[id].parts[part].loaded = true;
        self.compare(id, part, m);
        for (other, theirs) in later {
            self.compare(other, theirs, m);
        }
        Ok(())
    }

    /// Lets the host copy the parts that the processor is going to ask for, once nothing
    /// draws to them any more. Between draws only.
    pub(super) fn read_due(&mut self) {
        let mut any = false;
        for (id, part) in std::mem::take(&mut self.images.due) {
            let Some(number) = self.images.number(id) else {
                continue;
            };
            if self.uses(id, part) {
                self.images.due.push((id, part));
                continue;
            }
            let image = &self.images[id];
            let Part {
                drawn,
                clear,
                order,
                ..
            } = image.parts[part];
            if !drawn || clear.any() || !image.exact || image.samples > 1 {
                continue;
            }
            if let Some(contents) = self.request(id, part) {
                let early = &mut self.images.early;
                early.retain(|e| (e.number, e.part) != (number, part));
                early.push(Early {
                    number,
                    part,
                    order,
                    contents,
                });
                any = true;
            }
        }
        if any {
            self.submit(false);
        }
    }

    /// Adds a copy of a part for the processor to the batch.
    fn request(&mut self, id: u32, part: usize) -> Option<Receiver<Contents>> {
        self.end_pass();
        self.use_image(id);
        let image = &self.images[id];
        let (mip, slice) = image.place(part);
        let mut from = info(&image.texture, mip, slice);
        let [width, height, _] = image.desc.size(mip);
        if image.scale > 1 {
            let format = image.desc.format.data().wgpu();
            if !self.caps.target(format) {
                return None;
            }
            let texture = self.device.create_texture(&w::TextureDescriptor {
                label: None,
                size: w::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: w::TextureDimension::D2,
                format,
                usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let to = info(&texture, 0, 0);
            let area = [width, height];
            blit::blit(self, &from, &to, area.map(|v| v as f32), area);
            from = to;
        }
        let desc = self.images[id].desc;
        let block = desc.format.block() as u32;
        let (reply, contents) = channel();
        self.batch.commands.push(Command::Read {
            from,
            size: [width, height].map(|v| v.next_multiple_of(block)),
            row: desc.row(mip) as u32,
            rows: desc.rows(mip) as u32,
            reply,
        });
        Some(contents)
    }

    /// Writes drawn contents of an area back. Not everything, if `all` is not set: only
    /// linear surfaces and those that are the area.
    pub(super) fn store_range(
        &mut self,
        m: &mut Memory,
        at: u32,
        len: u32,
        all: bool,
    ) -> Result<(), String> {
        let end = at.saturating_add(len);
        let mut list = Vec::new();
        for (id, image) in self.images.list.iter().enumerate() {
            let Some(image) = image else { continue };
            if image.start >= end || at >= image.end {
                continue;
            }
            for (part, (p, a)) in image.parts.iter().zip(&image.areas).enumerate() {
                let wanted = all
                    || matches!(a.tile, 0 | 1 | 16)
                    || at == image.start && end >= a.start + a.len;
                if p.drawn && wanted && a.len != 0 && a.meets(at, end) {
                    list.push((p.order, id as u32, part));
                }
            }
        }
        // Later contents replace earlier ones in shared memory.
        list.sort_unstable();
        for (_, id, part) in list {
            self.store(id, part, all, m)?;
        }
        Ok(())
    }
    /// The processor may read the part after the GPU has finished.
    pub(super) fn want(&mut self, id: u32, part: usize) {
        if matches!(self.images[id].areas[part].tile, 0 | 1 | 16) {
            self.images.wanted.push((id, part));
        }
    }
    pub(super) fn store_wanted(&mut self, m: &mut Memory) -> Result<(), String> {
        for (id, part) in std::mem::take(&mut self.images.wanted) {
            if self.images.number(id).is_some() {
                self.store(id, part, false, m)?;
            }
        }
        Ok(())
    }

    /// Whether an effect reads the average instead of the larger texture. Its programs take a
    /// few texels at fixed distances and would miss what is between them.
    pub(super) fn averaged(&self, id: u32, mips: [u32; 2]) -> bool {
        let image = &self.images[id];
        let float = matches!(
            image.format.sample_type(None, None),
            Some(w::TextureSampleType::Float { .. })
        );
        let flat = image.texture.dimension() == w::TextureDimension::D2;
        image.scale > 1 && float && flat && mips == [0, 1] && self.caps.target(image.format)
    }
    /// A copy with one sample, in the size of the console if it is `small`.
    pub(super) fn single(&mut self, id: u32, small: bool) {
        let image = &self.images[id];
        let order = image.parts.iter().map(|p| p.order).max().unwrap_or(0);
        let last = if small { &image.small } else { &image.single };
        if last.as_ref().is_some_and(|s| s.1 == order) {
            return;
        }
        let (scale, average) = if small {
            (1, image.scale)
        } else {
            (image.scale, 1)
        };
        let texture = match last {
            Some((texture, _)) => texture.clone(),
            None => match self.create(&image.desc, image.format, 1, scale) {
                Ok(texture) => texture,
                Err(_) => return self.note("copy of a texture without memory for it"),
            },
        };
        self.end_pass();
        for part in 0..self.images[id].parts.len() {
            let image = &self.images[id];
            let (mip, slice) = image.place(part);
            if mip != 0 || image.areas[part].len == 0 {
                continue;
            }
            let size = image.size(0).map(|v| v / average);
            let (from, to) = (info(&image.texture, 0, slice), info(&texture, 0, slice));
            let whole = size.map(|v| v as f32);
            blit::convert(self, &from, &to, [false; 2], average, whole, size);
        }
        self.use_image(id);
        let image = &mut self.images[id];
        *if small {
            &mut image.small
        } else {
            &mut image.single
        } = Some((texture, order));
    }
    /// A copy of the contents so far, to read while the texture is drawn to.
    pub(super) fn shadow(&mut self, id: u32) {
        self.end_pass();
        self.use_image(id);
        let image = &self.images[id];
        let texture = match &image.shadow {
            Some(texture) => texture.clone(),
            None => match self.create(&image.desc, image.format, image.samples, image.scale) {
                Ok(texture) => texture,
                Err(_) => return self.note("copy of a texture without memory for it"),
            },
        };
        for mip in 0..texture.mip_level_count() {
            let mut size = texture.size().mip_level_size(mip, texture.dimension());
            if texture.dimension() == w::TextureDimension::D2 {
                size.depth_or_array_layers = texture.depth_or_array_layers();
            }
            self.batch.commands.push(Command::Copy {
                from: info(&self.images[id].texture, mip, 0),
                to: info(&texture, mip, 0),
                size,
                whole: self.images[id].format.is_depth_stencil_format(),
            });
        }
        self.images[id].shadow = Some(texture);
    }

    /// Drops textures that were not used for a long time.
    pub(super) fn age(&mut self, m: Option<&mut Memory>) {
        let now = self.images.picture;
        let old = |i: &Image| now - i.picture > AGE;
        let Some(id) = self
            .images
            .list
            .iter()
            .position(|i| i.as_ref().is_some_and(old))
        else {
            return;
        };
        let id = id as u32;
        let drawn = self.images[id].parts.iter().any(|p| p.drawn);
        if drawn && let Some(m) = m {
            for part in 0..self.images[id].parts.len() {
                let _ = self.store(id, part, true, m);
            }
        }
        let gone = self.images.list[id as usize].take();
        if let Some(gone) = &gone {
            self.images.early.retain(|e| e.number != gone.number);
        }
        for o in gone.iter().flat_map(|i| &i.overlaps) {
            if let Some(Some(other)) = self.images.list.get_mut(o.other as usize) {
                other.overlaps.retain(|o| o.other != id);
            }
        }
        self.images.names.retain(|_, v| *v != id);
        self.images.wanted.retain(|w| w.0 != id);
        self.images.epoch += 1;
        // Bindings look for their textures again.
        self.images.numbers += 1;
    }
}
