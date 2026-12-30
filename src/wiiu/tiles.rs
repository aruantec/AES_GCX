//! Access to the elements of GX2 surfaces in memory, and surface copies.
//!
//! Sizes, pitches and level offsets follow surface.rs. The order of elements inside a
//! tiled surface is not in the public register guide. It was measured on textures of
//! owner media: with a wrong order the edges of neighboring elements do not match, so
//! all candidate orders were rated by the difference between neighbors.
//!
//! - All 720 orders of the six coordinate bits in an 8x8 tile, per element size. See
//!   ORDER. Two textures each with 1 and 2 bytes, 22 to 40 with 4, 8 and 16.
//! - 256-byte groups are spread over 2 pipes and 4 banks. All 168 invertible mappings
//!   of a macro tile were tried for 4, 8 and 16 bytes, then all dependencies on the
//!   position of the macro tile. See `Plane::offset`. The result was compared with
//!   variants on whole images of all sizes. A single 2-byte texture was available.
//! - The swizzle in the structure is applied with XOR to pipe and bank. Values 0 to 5
//!   occur.
//! - Each slice moves the banks by one. Measured on cube maps without a swizzle.
//!   Assumed for arrays and volumes. No textures were found that have slices and an
//!   odd bank in the swizzle, so it is assumed that all of it is combined with XOR.
//! - Mip levels use the same equations.
//!
//! Only the 1D and 2D THIN1 modes occur in 20000 texture headers of owner media. The
//! rest is assumed. It is consistent in itself, and so correct for what programs
//! write and read with GX2, but not compared with hardware:
//! - THIN2 and THIN4 use the equations of THIN1. These place one tile in each channel
//!   for the other two shapes of macro tiles as well.
//! - 2B modes are like 2D modes, 3B like 3D. The latter also move the pipes by slice.
//! - Thick tiles hold four tiles of the thin order, one for each slice.
//! - Multisample tiles hold one tile of the thin order for each sample. Linear ones
//!   hold the samples of an element next to each other.
//!
//! Depth buffers are assumed to use the order of textures. This matters only to
//! programs that access their memory with the CPU.
//!
//! Depth clears write the CPU-visible elements of level 0 in the guest's
//! big-endian order: D32 (`GX2_SURFACE_FORMAT_FLOAT_R32`) is a single,
//! D24S8 (`GX2_SURFACE_FORMAT_FLOAT_D24_S8`) keeps the 24-bit depth in the
//! high bits and the stencil in the low byte, UNORM_R24_X8 has the depth in
//! the high 24 bits with the low byte zero, and D16 (UNORM_R16) is a
//! 16-bit UNORM. These encodings follow the public format names and are
//! assumptions, not measurements of hardware.

use super::Memory;
use super::surface::{Mode, Surface, TILE_1D, TILE_DEFAULT, mode};

/// Coordinate bit for each bit of the element number in an 8x8 tile, by the binary
/// logarithm of the element size. 0 to 2 are x, 3 to 5 are y.
const ORDER: [[u32; 6]; 5] = [
    [0, 1, 2, 4, 3, 5],
    [0, 1, 2, 3, 4, 5],
    [0, 1, 3, 2, 4, 5],
    [0, 3, 1, 2, 4, 5],
    [3, 0, 1, 2, 4, 5],
];

/// Element number in a tile by y * 8 + x, for each element size.
const NUMBER: [[u8; 64]; 5] = {
    let mut all = [[0; 64]; 5];
    let mut size = 0;
    while size < 5 {
        let mut index = 0;
        while index < 64 {
            let (mut at, mut bit) = (0, 0);
            while bit < 6 {
                at |= (index >> bit & 1) << ORDER[size][bit];
                bit += 1;
            }
            all[size][at] = index as u8;
            index += 1;
        }
        size += 1;
    }
    all
};

const TILE: usize = 8;
/// Bytes of a memory interleave group, and of one group for each of the 8 channels.
const GROUP: usize = 256;
const STRIPE: usize = GROUP * 8;

/// What a surface structure says about its place in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Image {
    pub(super) surface: Surface,
    pub(super) image: u32,
    pub(super) mipmaps: u32,
    /// In elements.
    pitch: u32,
    /// Levels 2 and up relative to the mipmaps. Zero for absent levels.
    offsets: [u32; 12],
}

impl Image {
    pub(super) fn read(m: &mut Memory, addr: u32) -> Result<Self, String> {
        // Checks the address.
        Surface::read(m, addr)?;
        Ok(Self::parse(|offset| m.word(addr + offset)))
    }

    /// Takes the words of a GX2Surface by their offset.
    pub(super) fn parse(mut word: impl FnMut(u32) -> u32) -> Self {
        let mut surface = Surface::parse(&mut word);
        let pitch = word(0x3c);
        // A stored base pitch smaller than one macro tile cannot have
        // the eight-channel layout. Recompute the padded height too.
        if let Some(mode) = mode(surface.tile)
            && mode.macro_tiled
            && (pitch as usize) < mode.columns * TILE
        {
            surface.tile = if mode.thickness > 1 { 3 } else { TILE_1D };
        }
        let levels = surface.levels.min(14);
        let mut offsets = [0; 12];
        for level in 2..levels {
            offsets[level as usize - 2] = word(0x40 + (level - 1) * 4);
        }
        Self {
            surface,
            image: word(0x24),
            mipmaps: if levels > 1 { word(0x2c) } else { 0 },
            pitch,
            offsets,
        }
    }

    /// Where a slice of a level is. Fails if it is outside the memory of programs.
    pub(super) fn plane(&self, level: u32, slice: u32) -> Result<Plane, String> {
        let surface = &self.surface;
        if surface.tile == TILE_DEFAULT {
            return Err("surface has no tile mode yet".into());
        }
        let size = surface.level(level)?;
        if slice >= size.slices {
            return Err(format!("surface has no slice {slice} in level {level}"));
        }
        let mode = mode(size.tile).ok_or("unknown tile mode")?;
        // The first level may have any pitch. Only its structure has it.
        let (start, offset, pitch) = match level {
            0 => (self.image, 0, self.pitch as usize),
            1 => (self.mipmaps, 0, size.pitch as usize),
            _ => (
                self.mipmaps,
                self.offsets[level as usize - 2] as usize,
                size.pitch as usize,
            ),
        };
        let (width, height) = (size.width as usize, size.height as usize);
        let multiple = match mode {
            Mode {
                macro_tiled: true,
                columns,
                ..
            } => columns * TILE,
            Mode { tiled: true, .. } => TILE,
            _ => 1,
        };
        if pitch < width || pitch > 8192 || pitch % multiple != 0 {
            return Err(format!("invalid surface pitch {pitch} for width {width}"));
        }
        let (bytes, samples) = (size.bytes as usize, size.samples as usize);
        let stride = pitch * size.lines as usize * bytes * samples * mode.thickness;
        let slab = slice as usize / mode.thickness;
        let used = offset + stride * (size.slices as usize).div_ceil(mode.thickness);
        let extent = if mode.macro_tiled {
            stride.next_multiple_of(STRIPE)
        } else {
            stride
        };
        let begin = start as usize + offset + stride * slab;
        let base = u32::try_from(begin).map_err(|_| "surface address overflow")?;
        if !Memory::range(start, used) || !Memory::range(base, extent) {
            return Err(format!(
                "surface level {level} at {start:08x} is outside the memory"
            ));
        }
        let mut channel = 0;
        if mode.macro_tiled {
            if begin % STRIPE != 0 {
                return Err(format!("tiled surface at unaligned address {base:08x}"));
            }
            let turn = if mode.volume {
                slab & 7
            } else {
                (slab & 3) << 1
            };
            channel = (surface.swizzle >> 8 & 7) as usize ^ turn;
        }
        Ok(Plane {
            #[cfg(test)]
            tile: size.tile,
            mode,
            bytes,
            samples,
            width,
            height,
            pitch,
            base,
            extent,
            used,
            layer: slice as usize % mode.thickness,
            channel,
        })
    }
}

/// One slice of one mip level. A compressed block is one element.
#[derive(Clone, Copy, Debug)]
pub(super) struct Plane {
    #[cfg(test)]
    tile: u32,
    mode: Mode,
    /// Size of an element of one sample.
    pub(super) bytes: usize,
    pub(super) samples: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pitch: usize,
    pub(super) base: u32,
    /// Memory from the base that the slice is in. Thick tiles share it by four.
    pub(super) extent: usize,
    /// Memory of the whole level from the image or mipmap address.
    used: usize,
    /// Position in a thick tile.
    layer: usize,
    /// Swizzle and slice, applied to pipe and bank.
    channel: usize,
}

/// Memory of a plane that several threads write at different places.
#[derive(Clone, Copy)]
struct Target(*mut u8);
// SAFETY: every thread gets other rows of tiles, which share no bytes.
unsafe impl Sync for Target {}
unsafe impl Send for Target {}

/// Below this size the start of a thread takes longer than the transfer.
const SPLIT: usize = 4 << 20;

/// Number of threads for a transfer of this size.
fn workers(bytes: usize) -> usize {
    static COUNT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if bytes < SPLIT {
        return 1;
    }
    let most = *COUNT.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get() / 2)
            .clamp(1, 4)
    });
    most.min(bytes / (SPLIT / 2))
}

/// Runs `work` for all bands of `lines` lines in `data`, on some threads if `bytes`,
/// the size of the transfer, is large. The results do not depend on their number.
pub(super) fn bands<'a>(
    bytes: usize,
    data: &'a mut [u8],
    stride: usize,
    lines: usize,
    work: impl Fn(usize, &'a mut [u8]) + Sync,
) {
    let band = stride * lines;
    let count = data.len().div_ceil(band);
    let threads = workers(bytes).min(count).max(1);
    let share = count.div_ceil(threads).max(1);
    let run = |first: usize, part: &'a mut [u8]| {
        for (i, rows) in part.chunks_mut(band).enumerate() {
            work(first + i, rows);
        }
    };
    if threads == 1 {
        return run(0, data);
    }
    std::thread::scope(|scope| {
        let mut parts = data.chunks_mut(share * band).enumerate();
        let own = parts.next();
        for (i, part) in parts {
            let run = &run;
            scope.spawn(move || run(i * share, part));
        }
        if let Some((_, part)) = own {
            run(0, part);
        }
    });
}

/// Same as `bands` for data that is only read.
pub(super) fn bands_of(
    bytes: usize,
    data: &[u8],
    stride: usize,
    lines: usize,
    work: impl Fn(usize, &[u8]) + Sync,
) {
    let band = stride * lines;
    let count = data.len().div_ceil(band);
    let threads = workers(bytes).min(count).max(1);
    let share = count.div_ceil(threads).max(1);
    let run = |first: usize, part: &[u8]| {
        for (i, rows) in part.chunks(band).enumerate() {
            work(first + i, rows);
        }
    };
    if threads == 1 {
        return run(0, data);
    }
    std::thread::scope(|scope| {
        let mut parts = data.chunks(share * band).enumerate();
        let own = parts.next();
        for (i, part) in parts {
            let run = &run;
            scope.spawn(move || run(i * share, part));
        }
        if let Some((_, part)) = own {
            run(0, part);
        }
    });
}

/// Moves `N` bytes, a single load and store.
///
/// # Safety
/// Both places have to be valid for `N` bytes.
#[inline(always)]
unsafe fn step<const N: usize>(from: *const u8, to: *mut u8) {
    unsafe {
        to.cast::<[u8; N]>()
            .write_unaligned(from.cast::<[u8; N]>().read_unaligned())
    }
}

/// Moves one 8x8 tile of elements of `B` bytes. `gap` is the distance from one group
/// of the tile to the next. The runs follow ORDER, see the test of it.
///
/// # Safety
/// `guest` has to be valid for the groups of a tile and `rows` for 8 rows with
/// `stride` bytes from one to the next.
#[inline(always)]
unsafe fn tile<const B: usize, const STORE: bool>(
    guest: *mut u8,
    gap: usize,
    rows: *mut u8,
    stride: usize,
) {
    // Bytes in one run, except for the short rows of single bytes.
    const RUN: usize = 16;
    let columns = (TILE * B).div_ceil(RUN);
    let mut y = 0;
    while y < TILE {
        let mut run = 0;
        while run < columns {
            // Offset in the tile of the element at x = run * RUN / B.
            let at = match B {
                1 => (y & 1) << 4 | (y & 2) << 2 | (y & 4) << 3,
                2 => y * 16,
                4 => ((y & 1) << 2 | run << 3 | (y >> 1) << 4) * 4,
                8 => ((y & 1) << 1 | run << 2 | (y >> 1) << 4) * 8,
                _ => (y & 1 | run << 1 | (y >> 1) << 4) * 16,
            };
            // SAFETY: `at` is inside the tile and the run inside the row.
            unsafe {
                let guest = guest.add(at / GROUP * gap + at % GROUP);
                let row = rows.add(y * stride + run * RUN);
                let (from, to) = if STORE { (row, guest) } else { (guest, row) };
                if B == 1 {
                    step::<8>(from, to);
                } else {
                    step::<RUN>(from, to);
                }
            }
            run += 1;
        }
        y += 1;
    }
}

impl Plane {
    /// The structure at `addr` also has to give the memory of the level enough bytes.
    fn read(m: &mut Memory, addr: u32, level: u32, slice: u32) -> Result<Self, String> {
        let plane = Image::read(m, addr)?.plane(level, slice)?;
        let len = m.word(addr + if level == 0 { 0x20 } else { 0x28 });
        if plane.used > len as usize {
            return Err(format!(
                "surface level {level} at {:08x} exceeds its {len} bytes",
                plane.base
            ));
        }
        Ok(plane)
    }

    /// Bytes of a tile with all samples and slices.
    fn tile_bytes(&self) -> usize {
        TILE * TILE * self.bytes * self.samples * self.mode.thickness
    }

    /// Offset of a byte in an 8x8 tile.
    #[inline(always)]
    fn offset(&self, x: usize, y: usize, byte: usize) -> usize {
        let tile = self.tile_bytes();
        if !self.mode.macro_tiled {
            return (y * (self.pitch / TILE) + x) * tile + byte;
        }
        // Every macro tile has one tile in each of the 8 channels. That holds for all
        // three shapes of macro tiles: 4x2, 2x4 and 1x8 tiles.
        let pipe = (x ^ y) & 1;
        let bank = (x ^ y >> 2) & 1 | (x ^ y) & 2;
        let channel = (pipe | bank << 1) ^ self.channel;
        let Mode { columns, rows, .. } = self.mode;
        // Powers of two.
        let (columns, rows) = (columns.trailing_zeros(), rows.trailing_zeros());
        let across = self.pitch / TILE >> columns;
        let byte = ((y >> rows) * across + (x >> columns)) * tile + byte;
        byte % GROUP | channel << 8 | byte / GROUP * STRIPE
    }

    /// Address of an element of a sample, one by one. The slow way that the others are
    /// compared with.
    pub(super) fn place(&self, x: usize, y: usize, sample: usize) -> u32 {
        let offset = if self.mode.tiled {
            let number = NUMBER[self.bytes.ilog2() as usize][y % 8 * 8 + x % 8] as usize;
            // Assumption: a tile holds its samples one after another, and a thick tile
            // its slices.
            let part = (sample + self.layer) * 64;
            self.offset(x / 8, y / 8, (part + number) * self.bytes)
        } else {
            ((y * self.pitch + x) * self.samples + sample) * self.bytes
        };
        self.base + offset as u32
    }

    #[cfg(test)]
    fn address(&self, x: usize, y: usize) -> u32 {
        self.place(x, y, 0)
    }

    /// Moves `rows` of at most 8 rows from row `band` * 8.
    ///
    /// # Safety
    /// `guest` has to be valid for `extent` bytes and `data` for the rows of `width`
    /// elements, `stride` bytes from one to the next. For stores nobody else may use
    /// this band, for loads nobody may write to it. `data` is only written by loads.
    unsafe fn band<const STORE: bool>(
        &self,
        guest: *mut u8,
        (band, sample): (usize, usize),
        data: *mut u8,
        stride: usize,
        (width, rows): (usize, usize),
    ) {
        assert!(rows <= TILE && width <= self.pitch && sample < self.samples);
        unsafe {
            if !self.mode.tiled {
                for y in 0..rows {
                    let row = self.place(0, band * TILE + y, sample) - self.base;
                    let guest = guest.add(row as usize);
                    let data = data.add(y * stride);
                    // One run, or single elements between other samples.
                    let (count, len) = match self.samples {
                        1 => (1, width * self.bytes),
                        _ => (width, self.bytes),
                    };
                    for x in 0..count {
                        let guest = guest.add(x * len * self.samples);
                        let data = data.add(x * len);
                        let (from, to) = if STORE { (data, guest) } else { (guest, data) };
                        from.copy_to_nonoverlapping(to, len);
                    }
                }
                return;
            }
            let area = (width, rows);
            match self.bytes {
                1 => self.tiles::<1, STORE>(guest, (band, sample), data, stride, area),
                2 => self.tiles::<2, STORE>(guest, (band, sample), data, stride, area),
                4 => self.tiles::<4, STORE>(guest, (band, sample), data, stride, area),
                8 => self.tiles::<8, STORE>(guest, (band, sample), data, stride, area),
                _ => self.tiles::<16, STORE>(guest, (band, sample), data, stride, area),
            }
        }
    }

    /// # Safety
    /// See `band`.
    unsafe fn tiles<const B: usize, const STORE: bool>(
        &self,
        guest: *mut u8,
        (band, sample): (usize, usize),
        data: *mut u8,
        stride: usize,
        (width, rows): (usize, usize),
    ) {
        let part = (sample + self.layer) * TILE * TILE * B;
        let gap = if self.mode.macro_tiled { STRIPE } else { GROUP };
        let whole = if rows == TILE { width / TILE } else { 0 };
        for x in 0..whole {
            // SAFETY: the tile is inside the padded size of the plane.
            unsafe {
                let guest = guest.add(self.offset(x, band, part));
                tile::<B, STORE>(guest, gap, data.add(x * TILE * B), stride);
            }
        }
        // Tiles with elements outside of the picture, which keep their contents.
        let mut spare = [0u8; TILE * TILE * 16];
        let spare = spare.as_mut_ptr();
        for x in whole..width.div_ceil(TILE) {
            let len = (width - x * TILE).min(TILE) * B;
            // SAFETY: as above, and `spare` holds a tile of the largest elements.
            unsafe {
                let guest = guest.add(self.offset(x, band, part));
                tile::<B, false>(guest, gap, spare, TILE * B);
                for y in 0..rows {
                    let (inner, outer) =
                        (spare.add(y * TILE * B), data.add(y * stride + x * TILE * B));
                    if STORE {
                        outer.copy_to_nonoverlapping(inner, len);
                    } else {
                        inner.copy_to_nonoverlapping(outer, len);
                    }
                }
                if STORE {
                    tile::<B, true>(guest, gap, spare, TILE * B);
                }
            }
        }
    }

    /// Bytes of a row of elements without padding.
    pub(super) fn row(&self) -> usize {
        self.width * self.bytes
    }

    /// The memory for `load_band`.
    pub(super) fn view<'a>(&self, m: &'a Memory) -> Result<&'a [u8], String> {
        m.view(self.base, self.extent)
    }

    /// Reads the rows from `band` * 8 on, at most 8. `out` gets a row every `stride`
    /// bytes.
    pub(super) fn load_band(
        &self,
        guest: &[u8],
        band: usize,
        sample: usize,
        out: &mut [u8],
        stride: usize,
    ) {
        let rows = (self.height - band * TILE).min(TILE);
        assert!(guest.len() >= self.extent && stride >= self.row());
        assert!(out.len() >= (rows - 1) * stride + self.row());
        // SAFETY: checked above. A load does not write to `guest`.
        unsafe {
            self.band::<false>(
                guest.as_ptr().cast_mut(),
                (band, sample),
                out.as_mut_ptr(),
                stride,
                (self.width, rows),
            );
        }
    }

    /// Reads one sample. `out` gets a row every `stride` bytes.
    pub(super) fn load(
        &self,
        m: &Memory,
        sample: usize,
        out: &mut [u8],
        stride: usize,
    ) -> Result<(), String> {
        self.load_from(self.view(m)?, sample, out, stride)
    }
    /// The same from a copy of the memory of the plane.
    pub(super) fn load_from(
        &self,
        guest: &[u8],
        sample: usize,
        out: &mut [u8],
        stride: usize,
    ) -> Result<(), String> {
        let len = (self.height - 1) * stride + self.row();
        let short = out.len() < len || guest.len() < self.extent;
        if stride < self.row() || short || sample >= self.samples {
            return Err("invalid size of a surface transfer".into());
        }
        bands(
            self.row() * self.height,
            &mut out[..len],
            stride,
            TILE,
            |band, out| self.load_band(guest, band, sample, out, stride),
        );
        Ok(())
    }

    /// Writes an area at the origin of one sample. The rest keeps its contents.
    pub(super) fn store(
        &self,
        m: &mut Memory,
        sample: usize,
        data: &[u8],
        stride: usize,
        (width, height): (usize, usize),
    ) -> Result<(), String> {
        let row = width * self.bytes;
        let fits = width <= self.width && height <= self.height && sample < self.samples;
        if width == 0 || height == 0 || !fits || stride < row {
            return Err("invalid size of a surface transfer".into());
        }
        let len = (height - 1) * stride + row;
        let data = data.get(..len).ok_or("too little data for a surface")?;
        let guest = Target(m.view_mut(self.base, self.extent)?.as_mut_ptr());
        bands_of(row * height, data, stride, TILE, |band, data| {
            // All of it, not only the pointer in it.
            let target: &Target = &guest;
            let rows = (height - band * TILE).min(TILE);
            // SAFETY: the area is inside the plane, the memory belongs to this call
            // and the bands are in different places. A store only reads `data`.
            unsafe {
                self.band::<true>(
                    target.0,
                    (band, sample),
                    data.as_ptr().cast_mut(),
                    stride,
                    (width, rows),
                );
            }
        });
        Ok(())
    }
}

/// The first level and slice of a color surface of one 32-bit element per
/// pixel: RGBA8 (0x1a, 0x41a), UNORM_R10_G10_B10_A2 (0x19) or
/// UNORM_A2_B10_G10_R10 (0x1b). The channel packing of the last two is
/// described in texture.rs.
pub(super) struct Color {
    pub(super) width: usize,
    pub(super) height: usize,
    plane: Plane,
}

impl Color {
    pub(super) fn store(&self, m: &mut Memory, packed: &[u8]) -> Result<(), String> {
        if packed.len() != self.width * self.height * 4 {
            return Err("invalid color transfer size".into());
        }
        self.plane
            .store(m, 0, packed, self.width * 4, (self.width, self.height))
    }
    pub(super) fn read(m: &mut Memory, addr: u32) -> Result<Self, String> {
        let plane = Plane::read(m, addr, 0, 0)?;
        let format = m.word(addr + 0x14);
        if !matches!(format, 0x19 | 0x1a | 0x1b | 0x41a) {
            return Err(format!("unsupported color surface format {format:x}"));
        }
        Ok(Self {
            width: plane.width,
            height: plane.height,
            plane,
        })
    }

    #[cfg(test)]
    pub(super) fn address(&self, x: usize, y: usize) -> u32 {
        self.plane.address(x, y)
    }
}

/// Size in elements and contents of a level's slice, row by row without padding.
pub(super) struct Linear {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) data: Vec<u8>,
}

pub(super) fn load(m: &mut Memory, addr: u32, level: u32, slice: u32) -> Result<Linear, String> {
    let plane = Plane::read(m, addr, level, slice)?;
    let mut data = vec![0; plane.row() * plane.height];
    plane.load(m, 0, &mut data, plane.row())?;
    Ok(Linear {
        width: plane.width,
        height: plane.height,
        data,
    })
}

/// GX2CopySurface: source, level, slice, then the same for the destination. Copies the
/// area both have. Assumption: number types may differ and the bits are kept. All
/// other conversions are rejected.
#[cfg(test)]
pub(super) fn copy(m: &mut Memory, args: [u32; 8]) -> Result<(), String> {
    let [from, from_level, from_slice, to, to_level, to_slice, ..] = args;
    let target = Plane::read(m, to, to_level, to_slice)?;
    let source = Plane::read(m, from, from_level, from_slice)?;
    let formats = [from, to].map(|addr| m.word(addr + 0x14));
    if (formats[0] ^ formats[1]) & 0x3f != 0 {
        return Err(format!(
            "copy from format {:x} to {:x}",
            formats[0], formats[1]
        ));
    }
    if source.samples != target.samples {
        return Err(format!(
            "copy from {} to {} samples",
            source.samples, target.samples
        ));
    }
    let area = (
        source.width.min(target.width),
        source.height.min(target.height),
    );
    let mut data = vec![0; source.row() * source.height];
    for sample in 0..source.samples {
        source.load(m, sample, &mut data, source.row())?;
        target.store(m, sample, &data, source.row(), area)?;
    }
    Ok(())
}

/// `GX2ClearFlags` bits (gx2/enum.h).
#[cfg(test)]
const CLEAR_DEPTH: u32 = 1;
#[cfg(test)]
const CLEAR_STENCIL: u32 = 2;

/// Depth-capable `GX2SurfaceFormat` values (gx2/enum.h).
#[cfg(test)]
const FORMAT_D32: u32 = 0x80e;
#[cfg(test)]
const FORMAT_D24S8: u32 = 0x811;
#[cfg(test)]
const FORMAT_R24X8: u32 = 0x011;
#[cfg(test)]
const FORMAT_D16: u32 = 0x05;

/// `GX2ClearDepthStencilEx` and the depth part of `GX2ClearBuffersEx`: clear
/// the first level and slice of the depth buffer at `addr`. `flags` selects
/// depth, stencil or both. The depth value is clamped to 0..=1 and NaN
/// clears to zero. A stencil clear on a format without stencil bits leaves
/// the surface as it is; zero flags clear nothing.
#[cfg(test)]
pub(super) fn clear_depth(
    m: &mut Memory,
    addr: u32,
    depth: f32,
    stencil: u32,
    flags: u32,
) -> Result<(), String> {
    if flags & !(CLEAR_DEPTH | CLEAR_STENCIL) != 0 {
        return Err(format!("unsupported clear flags {flags}"));
    }
    let plane = Plane::read(m, addr, 0, 0)?;
    let format = m.word(addr + 0x14);
    let bytes = match format {
        FORMAT_D32 | FORMAT_D24S8 | FORMAT_R24X8 => 4,
        FORMAT_D16 => 2,
        _ => return Err(format!("unsupported depth surface format {format:x}")),
    };
    if plane.bytes != bytes {
        return Err(format!("depth surface element size {}", plane.bytes));
    }
    let has_stencil = format == FORMAT_D24S8;
    let flags = if has_stencil {
        flags
    } else {
        flags & CLEAR_DEPTH
    };
    if flags == 0 {
        return Ok(());
    }
    let value = if depth.is_nan() {
        0.0
    } else {
        depth.clamp(0.0, 1.0)
    };
    let row = plane.width * bytes;
    let mut data = vec![0u8; row * plane.height];
    // A clear of one field of a format with two fields keeps the other one,
    // so the elements are read first. Everything else writes whole elements.
    if has_stencil && flags != CLEAR_DEPTH | CLEAR_STENCIL {
        plane.load(m, 0, &mut data, row)?;
    }
    let single = value.to_bits().to_be_bytes();
    let half = ((value * 65535.0).round() as u16).to_be_bytes();
    let depth24 = ((value * 16777215.0).round() as u32) << 8;
    let stencil = stencil & 0xff;
    for line in data.chunks_exact_mut(row) {
        for element in line.chunks_exact_mut(bytes) {
            match format {
                FORMAT_D32 => element.copy_from_slice(&single),
                FORMAT_D16 => element.copy_from_slice(&half),
                _ => {
                    let kept = u32::from_be_bytes(element[..4].try_into().unwrap());
                    let mut word = kept;
                    if flags & CLEAR_DEPTH != 0 {
                        word = depth24 | if has_stencil { kept & 0xff } else { 0 };
                    }
                    if flags & CLEAR_STENCIL != 0 {
                        word = word & !0xff | stencil;
                    }
                    element.copy_from_slice(&word.to_be_bytes());
                }
            }
        }
    }
    for sample in 0..plane.samples {
        plane.store(m, sample, &data, row, (plane.width, plane.height))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    const AT: u32 = 0x1000_0000;
    use crate::wiiu::surface::TILE_2D;
    const RGBA8: u32 = 0x1a;
    const BC1: u32 = 0x31;
    const IMAGE: u32 = 0x1100_0000;
    /// One format per element size.
    const FORMATS: [(u32, usize); 5] = [(1, 1), (7, 2), (RGBA8, 4), (0x1f, 8), (0x22, 16)];

    /// Dimension, width, height, depth, levels.
    fn create(m: &mut Memory, at: u32, size: [u32; 5], format: u32, tile: u32, swizzle: u32) {
        m.fill(at, 0x74, 0).unwrap();
        for (index, value) in size.into_iter().enumerate() {
            m.set(at + index as u32 * 4, value);
        }
        for (offset, value) in [
            (0x14, format),
            (0x1c, 1),
            (0x30, tile),
            (0x34, swizzle << 8),
        ] {
            m.set(at + offset, value);
        }
        let args = [at, 0, 0, 0, 0, 0, 0, 0];
        super::super::surface::call("GX2CalcSurfaceSizeAndAlignment", args, m)
            .unwrap()
            .unwrap();
        let image = IMAGE + (at - AT) * 0x1000;
        m.set(at + 0x24, image);
        let mips = (image + m.word(at + 0x20)).next_multiple_of(8192);
        m.set(at + 0x2c, mips);
    }

    /// Writes a value that depends on the position to every element.
    fn paint(m: &mut Memory, at: u32, level: u32, slice: u32) -> Vec<u8> {
        let plane = Plane::read(m, at, level, slice).unwrap();
        let mut all = vec![];
        for y in 0..plane.height {
            for x in 0..plane.width {
                let seed = (y * 8192 + x) as u32 * 8 + slice + level * 0x2000_0000;
                let value: Vec<u8> = (0..4u32)
                    .flat_map(|i| (seed + 1 + i).wrapping_mul(0x9e37_79b1).to_be_bytes())
                    .take(plane.bytes)
                    .collect();
                m.put(plane.address(x, y), &value).unwrap();
                all.extend(value);
            }
        }
        all
    }

    #[test]
    fn follows_the_measured_order() {
        let mut m = Memory::new();
        // Bytes to the elements at x = 1, 2, 4 and y = 1, 2, 4.
        for ((format, _), expected) in FORMATS.into_iter().zip([
            [1, 2, 4, 16, 8, 32],
            [2, 4, 8, 16, 32, 64],
            [4, 8, 32, 16, 64, 128],
            [8, 32, 64, 16, 128, 256],
            [32, 64, 128, 16, 256, 512],
        ]) {
            create(&mut m, AT, [1, 64, 64, 1, 1], format, TILE_1D, 0);
            let plane = Plane::read(&mut m, AT, 0, 0).unwrap();
            let at = |x, y| plane.address(x, y) - IMAGE;
            let found = [at(1, 0), at(2, 0), at(4, 0), at(0, 1), at(0, 2), at(0, 4)];
            assert_eq!(found, expected, "format {format:x}");
        }

        create(&mut m, AT, [1, 128, 128, 1, 1], RGBA8, TILE_2D, 0);
        let color = Color::read(&mut m, AT).unwrap();
        assert_eq!((color.width, color.height), (128, 128));
        let at = |x, y| color.address(x, y) - IMAGE;
        // Pipes at 0x100, banks at 0x200 and 0x400.
        assert_eq!([at(8, 0), at(16, 0), at(24, 0)], [0x300, 0x400, 0x700]);
        assert_eq!([at(0, 8), at(0, 16), at(8, 8)], [0x100, 0x2400, 0x200]);
        // The next macro tiles.
        assert_eq!([at(32, 0), at(0, 32), at(0, 64)], [0x800, 0x4200, 0x8000]);
        assert_eq!(at(127, 127), 0xf8fc);
    }

    #[test]
    fn gives_every_element_its_own_place() {
        let mut m = Memory::new();
        for (format, bytes) in FORMATS {
            for tile in [1, TILE_1D, TILE_2D, 16] {
                for swizzle in [0, 1, 4, 5] {
                    create(&mut m, AT, [5, 256, 64, 4, 1], format, tile, swizzle);
                    let mut seen = HashSet::new();
                    for slice in 0..4 {
                        let plane = Plane::read(&mut m, AT, 0, slice).unwrap();
                        for y in 0..64 {
                            for x in 0..256 {
                                let offset = plane.address(x, y) - IMAGE;
                                assert_eq!(offset as usize % bytes, 0);
                                assert!(offset < m.word(AT + 0x20));
                                assert!(seen.insert(offset));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn swizzle_and_slice_select_the_channel() {
        let mut m = Memory::new();
        let mut first = |swizzle, slice| {
            create(&mut m, AT, [5, 32, 32, 6, 1], RGBA8, TILE_2D, swizzle);
            Plane::read(&mut m, AT, 0, slice).map(|p| (p.address(0, 0) - IMAGE) % 0x1000)
        };
        for swizzle in 0..8 {
            assert_eq!(first(swizzle, 0), Ok(swizzle * 0x100));
        }
        for slice in 0..6 {
            assert_eq!(first(0, slice), Ok(slice % 4 * 0x200));
        }
        assert_eq!(first(5, 1), Ok(0x700));
        assert_eq!(first(2, 2), Ok(0x600));
        assert_eq!(first(2, 1), Ok(0));
    }

    #[test]
    fn loads_what_the_addresses_describe() {
        let mut m = Memory::new();
        for (format, _) in FORMATS.into_iter().chain([(BC1, 8), (0x35, 16)]) {
            for tile in [TILE_1D, TILE_2D, 16] {
                create(&mut m, AT, [3, 150, 150, 6, 8], format, tile, 4);
                let mut expected = vec![];
                for level in 0..8 {
                    for slice in 0..6 {
                        expected.push((level, slice, paint(&mut m, AT, level, slice)));
                    }
                }
                // No level overwrites another one.
                for (level, slice, data) in expected {
                    let linear = load(&mut m, AT, level, slice).unwrap();
                    assert!(linear.data == data, "{format:x} {tile} {level} {slice}");
                }
            }
        }
    }

    #[test]
    fn windows_show_the_surface_itself() {
        use crate::cpu::CpuBus;
        use crate::wiiu::memory::{BLOCK, WINDOWS};
        let mut m = Memory::new();
        for (format, _) in FORMATS.into_iter().chain([(BC1, 8)]) {
            for (tile, level) in [(1, 0), (TILE_1D, 1), (TILE_2D, 0), (TILE_2D, 1)] {
                create(&mut m, AT, [5, 100, 40, 3, 2], format, tile, 2);
                let mut data = paint(&mut m, AT, level, 1);
                let plane = Plane::read(&mut m, AT, level, 1).unwrap();
                let (row, stride) = (plane.row(), plane.row() + 24);
                let at = WINDOWS.0 + BLOCK as u32;
                m.open_window(at, plane, stride).unwrap();
                assert!(m.open_window(at, plane, stride).is_err());
                let place = |x: usize, y: usize| at + (y * stride + x) as u32;
                for i in 0..300 {
                    for n in [1, 2, 4] {
                        let (x, y) = (i * 13 % (row - n), i * 7 % plane.height);
                        let bytes = data[y * row + x..][..n].iter();
                        let expected = bytes.fold(0, |v, b| v << 8 | u32::from(*b));
                        assert_eq!(
                            m.read(place(x, y), n),
                            expected,
                            "{format:x} {tile} {i} {n}"
                        );
                    }
                }
                assert_eq!(m.word(place(row, 0)), 0);
                // A write is in the surface at once and leaves the rest alone.
                m.write(place(3, 1), 4, 0x1234_5678);
                data[row + 3..][..4].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
                assert!(load(&mut m, AT, level, 1).unwrap().data == data);
                // The system and many accesses get a copy, which goes back later.
                if tile == 1 {
                    for _ in 0..5000 {
                        assert_eq!(m.word(place(3, 1)), 0x1234_5678);
                    }
                }
                let all = m.view(at, stride * plane.height).unwrap();
                for (a, b) in all.chunks_exact(stride).zip(data.chunks_exact(row)) {
                    assert!(a[..row] == *b);
                }
                m.write(place(5, 2), 1, 0xab);
                data[2 * row + 5] = 0xab;
                assert_eq!(m.read(place(5, 2), 1), 0xab);
                m.settle_windows().unwrap();
                assert!(load(&mut m, AT, level, 1).unwrap().data == data);
                m.put(place(0, 3), &[7; 4]).unwrap();
                data[3 * row..][..4].fill(7);
                assert_eq!(m.fault, None);
                assert_eq!(m.close_window(at), Ok(true));
                assert_eq!(m.close_window(at), Ok(false));
                assert!(load(&mut m, AT, level, 1).unwrap().data == data);
                m.word(at);
                assert_eq!(m.fault.take(), Some(at));
                assert!(m.view(at, 4).is_err());
            }
        }
    }

    #[test]
    fn copies_levels_and_slices() {
        let mut m = Memory::new();
        let to = AT + 0x100;
        create(&mut m, AT, [5, 100, 60, 3, 3], BC1, TILE_2D, 1);
        create(&mut m, to, [1, 50, 30, 1, 1], BC1 | 0x400, 16, 0);
        let data = paint(&mut m, AT, 1, 2);
        copy(&mut m, [AT, 1, 2, to, 0, 0, 0, 0]).unwrap();
        let linear = load(&mut m, to, 0, 0).unwrap();
        assert_eq!((linear.width, linear.height), (13, 8));
        assert!(linear.data == data);

        // Back to another slice. The other ones stay as they are.
        let other = paint(&mut m, AT, 1, 1);
        copy(&mut m, [to, 0, 0, AT, 1, 0, 0, 0]).unwrap();
        for (slice, expected) in [(0, &data), (1, &other), (2, &data)] {
            assert!(load(&mut m, AT, 1, slice).unwrap().data == *expected);
        }
        assert_eq!(m.fault, None);
    }

    #[test]
    fn copies_the_common_area_and_keeps_the_rest() {
        let mut m = Memory::new();
        let to = AT + 0x100;
        create(&mut m, AT, [1, 40, 20, 1, 1], RGBA8, TILE_1D, 0);
        create(&mut m, to, [1, 33, 50, 1, 1], RGBA8, TILE_2D, 3);
        let data = paint(&mut m, AT, 0, 0);
        let (base, len) = (m.word(to + 0x24), m.word(to + 0x20));
        m.fill(base, len as usize, 0xaa).unwrap();
        copy(&mut m, [AT, 0, 0, to, 0, 0, 0, 0]).unwrap();
        let plane = Plane::read(&mut m, to, 0, 0).unwrap();
        for y in 0..64 {
            for x in 0..64 {
                let expected = if x < 33 && y < 20 {
                    u32::from_be_bytes(data[(y * 40 + x) * 4..][..4].try_into().unwrap())
                } else {
                    0xaaaa_aaaa
                };
                assert_eq!(m.word(plane.address(x, y)), expected, "{x} {y}");
            }
        }
    }

    #[test]
    fn rejects_invalid_surfaces() {
        let to = AT + 0x100;
        let fresh = || {
            let mut m = Memory::new();
            create(&mut m, AT, [1, 64, 64, 1, 2], RGBA8, TILE_2D, 0);
            create(&mut m, to, [1, 64, 64, 1, 1], RGBA8, TILE_2D, 0);
            m
        };
        let run = |m: &mut Memory, level, slice| copy(m, [AT, level, slice, to, 0, 0, 0, 0]);
        assert_eq!(run(&mut fresh(), 1, 0), Ok(()));
        assert!(run(&mut fresh(), 2, 0).is_err());
        assert!(run(&mut fresh(), u32::MAX, 0).is_err());
        assert!(run(&mut fresh(), 0, 1).is_err());
        for (offset, value) in [
            (0x04, 0),
            (0x14, 0x19),
            (0x14, BC1),
            (0x18, 1),
            (0x20, 0x3fff),
            (0x24, 0),
            (0x24, IMAGE + 0x100),
            (0x24, 0x4fff_f800),
            (0x30, 0),
            (0x30, 7),
            (0x3c, 32),
            (0x3c, 72),
            (0x3c, 0x4000_0000),
        ] {
            let mut m = fresh();
            m.set(AT + offset, value);
            assert!(run(&mut m, 0, 0).is_err(), "{offset:x} {value:x}");
            assert_eq!(m.fault, None);
        }
        for (offset, value) in [(0x28, 0xfff), (0x2c, 0)] {
            let mut m = fresh();
            m.set(AT + offset, value);
            assert!(run(&mut m, 1, 0).is_err(), "{offset:x} {value:x}");
        }
        assert!(Color::read(&mut Memory::new(), 2).is_err());
    }

    #[test]
    fn clears_depth_and_stencil_fields() {
        let mut m = Memory::new();
        // D24S8, linear: depth in the high 24 bits, stencil in the low byte.
        create(&mut m, AT, [1, 4, 2, 1, 1], 0x811, 16, 0);
        clear_depth(&mut m, AT, 0.5, 0x3c, 3).unwrap();
        let plane = Plane::read(&mut m, AT, 0, 0).unwrap();
        for y in 0..2 {
            for x in 0..4 {
                assert_eq!(m.word(plane.address(x, y)), 0x8000_0000 | 0x3c);
            }
        }
        // Depth alone keeps the stencil bytes, stencil alone keeps the depth.
        clear_depth(&mut m, AT, 1.0, 0, 1).unwrap();
        for y in 0..2 {
            for x in 0..4 {
                assert_eq!(m.word(plane.address(x, y)), 0xffffff00 | 0x3c);
            }
        }
        clear_depth(&mut m, AT, 0.0, 0xa5, 2).unwrap();
        for y in 0..2 {
            for x in 0..4 {
                assert_eq!(m.word(plane.address(x, y)), 0xffffff00 | 0xa5);
            }
        }
        // D32 is a big-endian single.
        create(&mut m, AT, [1, 2, 1, 1, 1], 0x80e, 16, 0);
        clear_depth(&mut m, AT, 0.25, 0x77, 3).unwrap();
        let plane = Plane::read(&mut m, AT, 0, 0).unwrap();
        assert_eq!(m.word(plane.address(1, 0)), 0.25f32.to_bits());
        // D16 is a 16-bit UNORM. A stencil clear changes nothing.
        create(&mut m, AT, [1, 2, 1, 1, 1], 0x05, 16, 0);
        clear_depth(&mut m, AT, 0.5, 1, 2).unwrap();
        let plane = Plane::read(&mut m, AT, 0, 0).unwrap();
        let mut cell = [0u8; 2];
        m.bytes(plane.address(1, 0), &mut cell).unwrap();
        assert_eq!(cell, [0, 0]);
        clear_depth(&mut m, AT, 0.5, 0, 1).unwrap();
        m.bytes(plane.address(1, 0), &mut cell).unwrap();
        assert_eq!(u16::from_be_bytes(cell), 0x8000);
        // R24_X8 holds the depth in the high bits and clears the low byte.
        create(&mut m, AT, [1, 2, 1, 1, 1], 0x011, 16, 0);
        let plane = Plane::read(&mut m, AT, 0, 0).unwrap();
        m.set(plane.address(1, 0), 0xffff_ffff);
        clear_depth(&mut m, AT, 0.5, 0x55, 3).unwrap();
        assert_eq!(m.word(plane.address(1, 0)), 0x8000_0000);
        // A tiled 2D surface takes the same value on every element; the
        // depth clamps into 0..=1 and NaN clears to zero.
        create(&mut m, AT, [1, 64, 32, 1, 1], 0x811, TILE_2D, 2);
        let plane = Plane::read(&mut m, AT, 0, 0).unwrap();
        clear_depth(&mut m, AT, 2.0, 7, 3).unwrap();
        for y in 0..32 {
            for x in 0..64 {
                assert_eq!(m.word(plane.address(x, y)), 0xffffff07, "{x} {y}");
            }
        }
        clear_depth(&mut m, AT, f32::NAN, 0, 1).unwrap();
        assert_eq!(m.word(plane.address(3, 5)), 0x0000_0007);
    }

    #[test]
    fn depth_clear_rejects_unsupported_input() {
        let mut m = Memory::new();
        create(&mut m, AT, [1, 4, 2, 1, 1], 0x811, 16, 0);
        // Only the two GX2ClearFlags bits exist.
        assert!(clear_depth(&mut m, AT, 0.5, 0, 4).is_err());
        // Zero flags clear nothing.
        let plane = Plane::read(&mut m, AT, 0, 0).unwrap();
        m.set(plane.address(0, 0), 0x1234_5678);
        clear_depth(&mut m, AT, 0.5, 9, 0).unwrap();
        assert_eq!(m.word(plane.address(0, 0)), 0x1234_5678);
        // A color format is not a depth surface.
        create(&mut m, AT + 0x100, [1, 4, 2, 1, 1], RGBA8, 16, 0);
        assert!(clear_depth(&mut m, AT + 0x100, 0.5, 0, 1).is_err());
        // A stencil clear on D32 writes nothing.
        create(&mut m, AT + 0x100, [1, 2, 1, 1, 1], 0x80e, 16, 0);
        let plane = Plane::read(&mut m, AT + 0x100, 0, 0).unwrap();
        m.set(plane.address(0, 0), 0x3f00_0000);
        clear_depth(&mut m, AT + 0x100, 0.5, 9, 2).unwrap();
        assert_eq!(m.word(plane.address(0, 0)), 0x3f00_0000);
        // An address that is no surface at all.
        assert!(clear_depth(&mut m, 2, 0.5, 0, 1).is_err());
    }

    /// Not a good generator, but enough for sizes and patterns.
    fn random(seed: &mut u32, range: std::ops::RangeInclusive<u32>) -> u32 {
        *seed = seed.wrapping_mul(0x915f_77f5).wrapping_add(0x3c6e_f35f);
        range.start() + (*seed >> 8) % (range.end() - range.start() + 1)
    }

    #[test]
    fn fast_transfers_agree_with_single_addresses() {
        let mut m = Memory::new();
        let mut seed = 7;
        let mut checked = 0;
        for (format, bytes) in FORMATS {
            for tile in 1..=16 {
                for aa in 0..4 {
                    if aa > 0 && mode(tile).unwrap().thickness > 1 {
                        continue;
                    }
                    let sizes = [
                        [1, 1],
                        [8, 8],
                        [9, 7],
                        [random(&mut seed, 1..=300), random(&mut seed, 1..=90)],
                    ];
                    for [width, height] in sizes {
                        let slices = random(&mut seed, 1..=7);
                        let swizzle = random(&mut seed, 0..=7);
                        // The structure is made for one sample and then changed.
                        m.fill(AT, 0x74, 0).unwrap();
                        let words = [5, width, height, slices, 1, format, aa, 1];
                        for (i, value) in words.into_iter().enumerate() {
                            m.set(AT + i as u32 * 4, value);
                        }
                        m.set(AT + 0x30, tile);
                        m.set(AT + 0x34, swizzle << 8);
                        let name = "GX2CalcSurfaceSizeAndAlignment";
                        crate::wiiu::surface::call(name, [AT, 0, 0, 0, 0, 0, 0, 0], &mut m)
                            .unwrap()
                            .unwrap();
                        m.set(AT + 0x24, IMAGE);
                        let what = format!(
                            "{format:x} mode {tile} aa {aa} {width}x{height}x{slices} {swizzle}"
                        );
                        let slice = random(&mut seed, 0..=slices - 1);
                        let plane = Plane::read(&mut m, AT, 0, slice).unwrap();
                        let sample = random(&mut seed, 0..=(1 << aa) - 1) as usize;
                        let len = m.word(AT + 0x20) as usize;
                        let mut noise = vec![0; len];
                        for word in noise.chunks_mut(3) {
                            let value = random(&mut seed, 0..=0xff_ffff).to_le_bytes();
                            word.copy_from_slice(&value[..word.len()]);
                        }
                        m.put(IMAGE, &noise).unwrap();
                        // Both directions, with space between the rows.
                        let stride = plane.row() + random(&mut seed, 0..=40) as usize;
                        let mut data = vec![0xaa; stride * plane.height];
                        plane.load(&m, sample, &mut data, stride).unwrap();
                        for y in 0..plane.height {
                            let (row, rest) = data[y * stride..][..stride].split_at(plane.row());
                            assert!(rest.iter().all(|&b| b == 0xaa));
                            for (x, element) in row.chunks_exact(bytes).enumerate() {
                                let at = (plane.place(x, y, sample) - IMAGE) as usize;
                                assert_eq!(element, &noise[at..at + bytes], "{what} {x} {y}");
                            }
                        }
                        for byte in &mut data {
                            *byte = byte.wrapping_mul(29).wrapping_add(83);
                        }
                        let area = (
                            random(&mut seed, 1..=plane.width as u32) as usize,
                            random(&mut seed, 1..=plane.height as u32) as usize,
                        );
                        plane.store(&mut m, sample, &data, stride, area).unwrap();
                        for y in 0..area.1 {
                            for x in 0..area.0 {
                                let at = (plane.place(x, y, sample) - IMAGE) as usize;
                                noise[at..at + bytes]
                                    .copy_from_slice(&data[y * stride + x * bytes..][..bytes]);
                            }
                        }
                        assert!(m.view(IMAGE, len).unwrap() == noise, "{what}");
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 5 * 4 * (11 * 4 + 5));
    }

    #[test]
    fn all_modes_give_every_element_its_own_place() {
        let mut m = Memory::new();
        for (format, bytes) in FORMATS {
            for tile in 3..=15 {
                for aa in [0, 2] {
                    if aa > 0 && mode(tile).unwrap().thickness > 1 {
                        continue;
                    }
                    create(&mut m, AT, [5, 128, 64, 9, 1], format, tile, 3);
                    m.set(AT + 0x18, aa);
                    crate::wiiu::surface::call(
                        "GX2CalcSurfaceSizeAndAlignment",
                        [AT, 0, 0, 0, 0, 0, 0, 0],
                        &mut m,
                    )
                    .unwrap()
                    .unwrap();
                    let len = m.word(AT + 0x20) as usize;
                    let mut seen = vec![false; len / bytes];
                    for slice in 0..9 {
                        let plane = Plane::read(&mut m, AT, 0, slice).unwrap();
                        for at in 0..128 * 64 << aa {
                            let (x, y) = (at % 128, at / 128 % 64);
                            let offset = (plane.place(x, y, at >> 13) - IMAGE) as usize;
                            assert_eq!(offset % bytes, 0);
                            assert!(!seen[offset / bytes], "{format:x} {tile} {aa}");
                            seen[offset / bytes] = true;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn large_transfers_do_not_depend_on_the_threads() {
        let mut m = Memory::new();
        create(&mut m, AT, [1, 1921, 1083, 1, 1], RGBA8, TILE_2D, 5);
        let plane = Plane::read(&mut m, AT, 0, 0).unwrap();
        let data: Vec<u8> = (0..plane.row() * plane.height)
            .map(|i| (i * 7 + i / 251) as u8)
            .collect();
        let size = (plane.width, plane.height);
        plane.store(&mut m, 0, &data, plane.row(), size).unwrap();
        for (x, y) in [(0, 0), (1920, 0), (77, 600), (0, 1082), (1920, 1082)] {
            let mut element = [0; 4];
            m.bytes(plane.address(x, y), &mut element).unwrap();
            assert_eq!(element, data[y * plane.row() + x * 4..][..4]);
        }
        assert!(load(&mut m, AT, 0, 0).unwrap().data == data);
    }

    #[test]
    fn copies_all_samples() {
        let mut m = Memory::new();
        let to = AT + 0x100;
        for at in [AT, to] {
            create(&mut m, at, [6, 30, 20, 1, 1], RGBA8, TILE_2D, 0);
            m.set(at + 0x18, 1);
            let args = [at, 0, 0, 0, 0, 0, 0, 0];
            crate::wiiu::surface::call("GX2CalcSurfaceSizeAndAlignment", args, &mut m)
                .unwrap()
                .unwrap();
        }
        let [from_plane, to_plane] = [AT, to].map(|at| Plane::read(&mut m, at, 0, 0).unwrap());
        m.set(from_plane.place(29, 19, 1), 0x1234_5678);
        copy(&mut m, [AT, 0, 0, to, 0, 0, 0, 0]).unwrap();
        assert_eq!(m.word(to_plane.place(29, 19, 1)), 0x1234_5678);
    }

    fn rate(name: &str, bytes: usize, mut work: impl FnMut()) {
        work();
        let start = std::time::Instant::now();
        let mut count = 0;
        while start.elapsed().as_millis() < 150 {
            work();
            count += 1;
        }
        let time = start.elapsed().as_secs_f64() / f64::from(count);
        println!(
            "{name:36} {:7.1} us {:6.2} GB/s",
            time * 1e6,
            bytes as f64 / time / 1e9
        );
    }

    #[test]
    #[ignore = "speed measurement"]
    fn transfer_speed() {
        let mut m = Memory::new();
        for (format, bytes) in [(1, 1), (7, 2), (RGBA8, 4), (BC1, 8), (0x33, 16)] {
            for (width, height) in [(1024, 1024), (1280, 720)] {
                for (tile, name) in [(TILE_1D, "micro"), (TILE_2D, "macro")] {
                    create(&mut m, AT, [1, width, height, 1, 1], format, tile, 1);
                    let plane = Plane::read(&mut m, AT, 0, 0).unwrap();
                    let len = plane.row() * plane.height;
                    let mut data = vec![1; len];
                    let what = format!("{bytes:2} bytes {width}x{height} {name}");
                    let guest = plane.view(&m).unwrap();
                    // One thread.
                    rate(&format!("{what} load"), len, || {
                        let rows = data.chunks_mut(plane.row() * TILE).enumerate();
                        for (band, out) in rows {
                            plane.load_band(guest, band, 0, out, plane.row());
                        }
                    });
                    let guest = Target(m.view_mut(plane.base, plane.extent).unwrap().as_mut_ptr());
                    rate(&format!("{what} store"), len, || {
                        for (band, out) in data.chunks_mut(plane.row() * TILE).enumerate() {
                            let rows = out.len() / plane.row();
                            let area = (plane.width, rows);
                            // SAFETY: the whole plane, one band after the other.
                            unsafe {
                                plane.band::<true>(
                                    guest.0,
                                    (band, 0),
                                    out.as_mut_ptr(),
                                    plane.row(),
                                    area,
                                );
                            }
                        }
                    });
                }
            }
        }
        for (width, height) in [(1280, 720), (1920, 1080), (2048, 2048)] {
            create(&mut m, AT, [1, width, height, 1, 1], RGBA8, TILE_2D, 1);
            let plane = Plane::read(&mut m, AT, 0, 0).unwrap();
            let len = plane.row() * plane.height;
            let mut data = vec![1; len];
            rate(&format!("{width}x{height} threads load"), len, || {
                plane.load(&m, 0, &mut data, plane.row()).unwrap()
            });
            let area = (plane.width, plane.height);
            rate(&format!("{width}x{height} threads store"), len, || {
                plane.store(&mut m, 0, &data, plane.row(), area).unwrap()
            });
        }
    }

    #[test]
    fn narrow_base_pitch_can_only_use_a_microtile() {
        let mut m = Memory::new();
        create(&mut m, AT, [1, 8, 8, 1, 1], RGBA8, TILE_1D, 0);
        m.set(AT + 0x30, TILE_2D);
        m.set(AT + 0x3c, 8);
        m.set(AT + 0x20, 256);
        let plane = Plane::read(&mut m, AT, 0, 0).unwrap();
        assert_eq!(plane.tile, TILE_1D);
        assert_eq!(plane.address(7, 7), IMAGE + 252);
        m.set(AT + 0x20, 255);
        assert!(Plane::read(&mut m, AT, 0, 0).is_err());
    }

    #[test]
    fn color_also_takes_the_ten_bit_packed_formats() {
        let mut m = Memory::new();
        for format in [0x19, 0x41a, 0x1b] {
            for tile in [16, TILE_2D] {
                create(&mut m, AT, [1, 32, 16, 1, 1], format, tile, 0);
                let color = Color::read(&mut m, AT).unwrap();
                assert_eq!((color.width, color.height), (32, 16), "{format:x} {tile}");
                assert_eq!(color.address(31, 15) % 4, 0, "{format:x} {tile}");
            }
        }
        // Still not a color format.
        create(&mut m, AT, [1, 32, 16, 1, 1], 0x01, 16, 0);
        assert!(Color::read(&mut m, AT).is_err());
    }
}
