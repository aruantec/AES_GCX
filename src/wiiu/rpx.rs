//! Loader and static linker for Wii U RPX executables and RPL libraries.
//!
//! References:
//! - Section compression, missing program headers, import and export tables:
//!   https://wiiubrew.org/wiki/RPL
//! - Application code up to 0x10000000, data from there:
//!   https://wiiubrew.org/wiki/Cafe_OS
//! - ELF header, section, symbol and RELA layouts: System V ABI, chapters 4 and 5.
//! - PowerPC relocations and the halfword operators: System V ABI PowerPC
//!   processor supplement, chapter 4.
//!
//! Confirmed by reading the headers of owner files, no public source found:
//! - Section type 0x80000003 holds one big-endian CRC-32 per section, taken over the
//!   uncompressed contents. Empty, .bss and the table's own entry are zero.
//! - Import entries are 8 bytes each and follow the 8-byte import header. Symbols
//!   point at them.
//! - Optional functions that were not linked refer to one undefined symbol,
//!   `$UNDEF`, or to one without a name.
//!
//! Imports are placed by this loader. The addresses in the file start at 0xC0000000,
//! out of reach of a 24-bit branch from application code. Function imports get a trap
//! address after the code, data imports a slot after the data. Both are zero filled.
//! A zero word is an illegal instruction, so an unhandled import cannot return.
//!
//! Libraries are linked for the same addresses as the program and move behind it.

use std::collections::BTreeMap;
use std::io::Read;

const ELF_HEADER_LEN: usize = 52;
const SECTION_HEADER_LEN: usize = 40;
const SYMBOL_LEN: usize = 16;
const RELA_LEN: usize = 12;

const TYPE_CAFE: u16 = 0xfe01;
const MACHINE_PPC: u16 = 20;

const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_REL: u32 = 9;
const SHT_EXPORTS: u32 = 0x8000_0001;
const SHT_IMPORTS: u32 = 0x8000_0002;
const SHT_CRCS: u32 = 0x8000_0003;

const SHF_ALLOC: u32 = 2;
const SHF_EXEC: u32 = 4;
const SHF_TLS: u32 = 0x400;
const SHF_DEFLATED: u32 = 0x0800_0000;

const SHN_UNDEF: u16 = 0;
const SHN_ABS: u16 = 0xfff1;
const STB_WEAK: u8 = 2;

const R_PPC_NONE: u8 = 0;
const R_PPC_ADDR32: u8 = 1;
const R_PPC_ADDR16_LO: u8 = 4;
const R_PPC_ADDR16_HI: u8 = 5;
const R_PPC_ADDR16_HA: u8 = 6;
const R_PPC_REL24: u8 = 10;

const CODE_START: u64 = 0x0200_0000;
pub(super) const DATA_START: u64 = 0x1000_0000;
/// Applications get at most 1 GiB of data memory.
const DATA_END: u64 = 0x5000_0000;

const IMPORT_HEADER_LEN: usize = 8;
const TRAP_LEN: u32 = 8;
/// Files do not record the size of imported variables. `_iob` is an array.
const DATA_SLOT_LEN: u32 = 0x100;
const PLACE_ALIGN: u64 = 0x100;
const LIBRARY_ALIGN: u64 = 0x1000;

/// A linked executable, ready to be copied into guest memory.
#[derive(Debug)]
pub(super) struct Image {
    pub entry: u32,
    /// Guest address and contents, including .bss and the space for imports.
    pub sections: Vec<(u32, Vec<u8>)>,
    /// Trap address, module and name of every function the code refers to.
    pub imports: Vec<(u32, String, String)>,
    /// Address, module and name of every imported variable. The library that owns
    /// a variable is responsible for its value. Some hold function pointers.
    pub data_imports: Vec<(u32, String, String)>,
    /// Name and entry point of each linked library, dependencies first. They run in
    /// this order before the entry of the program.
    pub libraries: Vec<(String, u32)>,
    /// `__preinit_user` of the program: creates its base heaps before anything else runs.
    pub prepare: Option<u32>,
    /// All libraries of the title.
    pub modules: Vec<super::rpl::Module>,
    data_uses: Vec<DataUse>,
}

/// A field that holds an address inside an imported variable.
#[derive(Debug)]
struct DataUse {
    place: u32,
    kind: u8,
    slot: u32,
    addend: u32,
}

impl Image {
    /// First address behind the sections that lie between `start` and `end`.
    fn free(&self, start: u64, end: u64) -> u64 {
        self.sections
            .iter()
            .filter(|(addr, _)| (start..end).contains(&u64::from(*addr)))
            .map(|(addr, data)| u64::from(*addr) + data.len() as u64)
            .max()
            .unwrap_or(start)
    }

    fn field(&mut self, addr: u32, len: usize) -> Option<&mut [u8]> {
        self.sections.iter_mut().find_map(|(base, data)| {
            let at = addr.checked_sub(*base)? as usize;
            data.get_mut(at..at.checked_add(len)?)
        })
    }

    /// Makes the trap of an imported function continue at `target`.
    pub(super) fn redirect_function(&mut self, trap: u32, target: u32) -> Result<(), String> {
        let word = branch(0x4800_0000, trap, target)?;
        let field = self.field(trap, 4).ok_or("RPX trap is not mapped")?;
        field.copy_from_slice(&word.to_be_bytes());
        Ok(())
    }

    /// Replaces the slot of an imported variable by the variable at `target`.
    pub(super) fn redirect_data(&mut self, slot: u32, target: u32) -> Result<(), String> {
        let uses = std::mem::take(&mut self.data_uses);
        let (moved, kept) = uses.into_iter().partition(|u| u.slot == slot);
        self.data_uses = kept;
        for DataUse {
            place,
            kind,
            addend,
            ..
        } in moved
        {
            let field = self
                .field(place, field_len(kind)?)
                .ok_or("RPX variable use is not mapped")?;
            store_address(kind, field, target.wrapping_add(addend));
        }
        Ok(())
    }

    /// Adds the memory, imports and variable uses of a library.
    pub(super) fn append(&mut self, library: Image) {
        self.sections.extend(library.sections);
        self.imports.extend(library.imports);
        self.data_imports.extend(library.data_imports);
        self.data_uses.extend(library.data_uses);
    }
}

/// Guest addresses a library offers to other modules, by name.
#[derive(Clone, Debug, Default)]
pub(super) struct Exports {
    pub functions: BTreeMap<String, u32>,
    pub data: BTreeMap<String, u32>,
}

/// Decompresses, checks, places and relocates an RPX file.
pub(super) fn load(bytes: &[u8]) -> Result<Image, String> {
    let (mut image, exports) = link(bytes, CODE_START, DATA_START)?;
    image.prepare = exports.functions.get("__preinit_user").copied();
    Ok(image)
}

/// Does the same for an RPL file, using the memory behind `program`.
pub(super) fn load_library(bytes: &[u8], program: &Image) -> Result<(Image, Exports), String> {
    let code = program.free(CODE_START, DATA_START);
    let data = program.free(DATA_START, DATA_END);
    link(
        bytes,
        code.next_multiple_of(LIBRARY_ALIGN),
        data.next_multiple_of(LIBRARY_ALIGN),
    )
}

/// Links a file with its code moved to `code` and its data to `data`.
fn link(bytes: &[u8], code: u64, data: u64) -> Result<(Image, Exports), String> {
    let entry = check_header(bytes)?;
    let mut sections = read_sections(bytes)?;
    check_crcs(&sections)?;
    check_layout(&sections)?;
    move_sections(&mut sections, code - CODE_START, data - DATA_START)?;
    let start = sections
        .iter()
        .find(|s| s.loaded() && s.flags & SHF_EXEC != 0 && s.holds(entry, 4))
        .ok_or_else(|| format!("RPX entry {entry:08x} is outside the code"))?;
    if entry % 4 != 0 || start.kind != SHT_PROGBITS {
        return Err(format!("RPX entry {entry:08x} is not an instruction"));
    }
    let entry = start.moved(entry);

    let symbols = Symbols::read(&sections)?;
    let placed = place_imports(&sections, &symbols)?;
    let mut contents: Vec<Option<Vec<u8>>> = sections
        .iter()
        .map(|s| (s.loaded() || s.kind == SHT_EXPORTS).then(|| s.data.clone()))
        .collect();
    let mut data_uses = Vec::new();
    for section in sections.iter().filter(|s| s.kind == SHT_RELA) {
        let target = section.info as usize;
        let data = contents
            .get_mut(target)
            .and_then(Option::as_mut)
            .filter(|_| sections[target].kind != SHT_NOBITS)
            .ok_or_else(|| format!("RPX relocates section {target}, which has no contents"))?;
        relocate(
            section,
            &sections[target],
            data,
            &sections,
            &symbols,
            &placed.slots,
            &mut data_uses,
        )?;
    }

    let mut loaded = Vec::new();
    let mut tables = Vec::new();
    for (section, data) in sections.iter().zip(contents) {
        match data.filter(|d| !d.is_empty()) {
            Some(data) if section.kind == SHT_EXPORTS => tables.push((section.flags, data)),
            Some(data) => loaded.push((section.place, data)),
            None => {}
        }
    }
    loaded.extend(placed.blocks);
    let image = Image {
        entry,
        sections: loaded,
        imports: placed.functions,
        data_imports: placed.data,
        libraries: Vec::new(),
        prepare: None,
        modules: Vec::new(),
        data_uses,
    };
    let exports = read_exports(&tables, &image)?;
    Ok((image, exports))
}

/// Reads relocated export tables. Function tables are marked executable.
fn read_exports(tables: &[(u32, Vec<u8>)], image: &Image) -> Result<Exports, String> {
    let mut exports = Exports::default();
    for (flags, table) in tables {
        let function = flags & SHF_EXEC != 0;
        let entries = slice(table, 0, 4)
            .and_then(|_| slice(table, 8, (be32(table, 0) as usize).checked_mul(8)?))
            .ok_or("RPX export table is cut off")?;
        for entry in entries.chunks_exact(8) {
            let addr = be32(entry, 0);
            // Optional functions that were not linked.
            if addr == 0 {
                continue;
            }
            let name =
                text(table, be32(entry, 4) as usize).ok_or("RPX export has an invalid name")?;
            let mapped = image
                .sections
                .iter()
                .any(|(base, data)| addr >= *base && ((addr - base) as usize) < data.len());
            if !mapped || function && (addr % 4 != 0 || u64::from(addr) >= DATA_START) {
                return Err(format!("RPX export {name} has invalid address {addr:08x}"));
            }
            let list = if function {
                &mut exports.functions
            } else {
                &mut exports.data
            };
            list.insert(name, addr);
        }
    }
    Ok(exports)
}

struct Section {
    kind: u32,
    flags: u32,
    /// Address the file is linked for.
    addr: u32,
    /// Guest address.
    place: u32,
    align: u32,
    link: u32,
    info: u32,
    /// Uncompressed contents, zeros for .bss.
    data: Vec<u8>,
}

impl Section {
    /// Whether the section is part of the running program.
    fn loaded(&self) -> bool {
        self.flags & SHF_ALLOC != 0 && matches!(self.kind, SHT_PROGBITS | SHT_NOBITS)
    }

    fn end(&self) -> u64 {
        u64::from(self.addr) + self.data.len() as u64
    }

    fn holds(&self, addr: u32, len: u64) -> bool {
        addr >= self.addr && u64::from(addr) + len <= self.end()
    }

    /// Guest address of an address in the file.
    fn moved(&self, addr: u32) -> u32 {
        addr.wrapping_sub(self.addr).wrapping_add(self.place)
    }
}

fn be16(bytes: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([bytes[at], bytes[at + 1]])
}

fn be32(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Validates the ELF header and returns the entry point.
fn check_header(bytes: &[u8]) -> Result<u32, String> {
    if bytes.len() < ELF_HEADER_LEN || !bytes.starts_with(b"\x7fELF") {
        return Err("not an RPX file".into());
    }
    // 32-bit, big-endian, ELF version 1, then the Cafe OS ABI and its version.
    if bytes[4..9] != [1, 2, 1, 0xca, 0xfe]
        || be16(bytes, 16) != TYPE_CAFE
        || be16(bytes, 18) != MACHINE_PPC
    {
        return Err("not a Wii U executable".into());
    }
    if usize::from(be16(bytes, 46)) != SECTION_HEADER_LEN {
        return Err("RPX section headers have an unknown size".into());
    }
    Ok(be32(bytes, 24))
}

fn read_sections(bytes: &[u8]) -> Result<Vec<Section>, String> {
    let start = be32(bytes, 32) as usize;
    let count = usize::from(be16(bytes, 48));
    let table = slice(bytes, start, count * SECTION_HEADER_LEN)
        .filter(|t| !t.is_empty())
        .ok_or("RPX section table is missing or cut off")?;
    let mut total = 0;
    let mut sections = Vec::with_capacity(count);
    for (index, header) in table.chunks_exact(SECTION_HEADER_LEN).enumerate() {
        let kind = be32(header, 4);
        let flags = be32(header, 8);
        if kind == SHT_REL {
            return Err(format!("RPX section {index} has an unsupported type"));
        }
        let data = section_data(bytes, header, &mut total)
            .map_err(|e| format!("RPX section {index}: {e}"))?;
        let section = Section {
            kind,
            flags,
            addr: be32(header, 12),
            place: be32(header, 12),
            align: be32(header, 32),
            link: be32(header, 24),
            info: be32(header, 28),
            data,
        };
        if section.loaded() && flags & SHF_TLS != 0 {
            return Err("RPX thread-local storage is not supported".into());
        }
        let loader_only = matches!(
            kind,
            SHT_NULL | SHT_SYMTAB | SHT_STRTAB | SHT_RELA | SHT_EXPORTS | SHT_IMPORTS
        );
        if flags & SHF_ALLOC != 0 && !section.loaded() && !loader_only {
            return Err(format!("RPX section {index} has unknown type {kind:x}"));
        }
        sections.push(section);
    }
    Ok(sections)
}

/// Returns the contents of a section, counting them towards a limit for the file.
fn section_data(bytes: &[u8], header: &[u8], total: &mut u64) -> Result<Vec<u8>, String> {
    let kind = be32(header, 4);
    let offset = be32(header, 16) as usize;
    let size = be32(header, 20);
    let mut reserve = |len: u32| {
        *total += u64::from(len);
        if *total > DATA_END - DATA_START {
            return Err("too large for application memory".to_string());
        }
        Ok(len as usize)
    };
    if kind == SHT_NULL || size == 0 {
        return Ok(Vec::new());
    }
    if kind == SHT_NOBITS {
        return Ok(vec![0; reserve(size)?]);
    }
    let stored = slice(bytes, offset, size as usize).ok_or("cut off")?;
    if be32(header, 8) & SHF_DEFLATED == 0 {
        reserve(size)?;
        return Ok(stored.to_vec());
    }
    if stored.len() < 4 {
        return Err("no uncompressed size".into());
    }
    let len = reserve(be32(stored, 0))?;
    let mut data = Vec::new();
    // One byte more than announced shows a stream that is too long.
    flate2::read::ZlibDecoder::new(&stored[4..])
        .take(len as u64 + 1)
        .read_to_end(&mut data)
        .map_err(|e| format!("bad compressed data ({e})"))?;
    if data.len() != len {
        return Err("uncompressed size does not match".into());
    }
    Ok(data)
}

fn slice(bytes: &[u8], start: usize, len: usize) -> Option<&[u8]> {
    bytes.get(start..start.checked_add(len)?)
}

fn check_crcs(sections: &[Section]) -> Result<(), String> {
    let Some(table) = sections.iter().find(|s| s.kind == SHT_CRCS) else {
        return Ok(());
    };
    if table.data.len() != sections.len() * 4 {
        return Err("RPX checksum table has the wrong size".into());
    }
    for (index, section) in sections.iter().enumerate() {
        if matches!(section.kind, SHT_NULL | SHT_NOBITS | SHT_CRCS) {
            continue;
        }
        if crc32fast::hash(&section.data) != be32(&table.data, index * 4) {
            return Err(format!("RPX section {index} is damaged (checksum)"));
        }
    }
    Ok(())
}

/// Checks that loaded sections lie in application memory without overlapping.
fn check_layout(sections: &[Section]) -> Result<(), String> {
    let mut loaded: Vec<_> = sections
        .iter()
        .filter(|s| s.loaded() && !s.data.is_empty())
        .collect();
    loaded.sort_by_key(|s| s.addr);
    for section in &loaded {
        let (start, end) = region(section);
        if u64::from(section.addr) < start || section.end() > end {
            return Err(format!(
                "RPX section at {:08x} is outside application memory",
                section.addr
            ));
        }
    }
    match loaded
        .windows(2)
        .find(|p| p[0].end() > u64::from(p[1].addr))
    {
        Some(pair) => Err(format!("RPX sections overlap at {:08x}", pair[1].addr)),
        None => Ok(()),
    }
}

fn region(section: &Section) -> (u64, u64) {
    if section.flags & SHF_EXEC != 0 {
        (CODE_START, DATA_START)
    } else {
        (DATA_START, DATA_END)
    }
}

/// Moves code and data by the given distances.
fn move_sections(sections: &mut [Section], code: u64, data: u64) -> Result<(), String> {
    for section in sections.iter_mut().filter(|s| s.loaded()) {
        let (start, limit) = region(section);
        let distance = if start == CODE_START { code } else { data };
        if distance % u64::from(section.align.max(1)) != 0 {
            return Err(format!(
                "RPX section at {:08x} needs alignment {:x}",
                section.addr, section.align
            ));
        }
        if distance != 0 && section.end() + distance > limit {
            return Err("RPX does not fit into the remaining memory".into());
        }
        section.place = section.addr.wrapping_add(distance as u32);
    }
    Ok(())
}

struct Symbol {
    name: u32,
    value: u32,
    binding: u8,
    section: u16,
}

struct Symbols<'a> {
    /// Section index of the table. Relocation sections name the table they use.
    table: u32,
    list: Vec<Symbol>,
    names: &'a [u8],
}

impl<'a> Symbols<'a> {
    fn read(sections: &'a [Section]) -> Result<Self, String> {
        let mut tables = sections
            .iter()
            .enumerate()
            .filter(|(_, s)| s.kind == SHT_SYMTAB);
        let (index, table) = tables.next().ok_or("RPX has no symbols")?;
        if tables.next().is_some() {
            return Err("RPX has more than one symbol table".into());
        }
        let names = sections
            .get(table.link as usize)
            .filter(|s| s.kind == SHT_STRTAB)
            .ok_or("RPX symbols have no names")?;
        if table.data.len() % SYMBOL_LEN != 0 {
            return Err("RPX symbol table is cut off".into());
        }
        let list = table
            .data
            .chunks_exact(SYMBOL_LEN)
            .map(|s| Symbol {
                name: be32(s, 0),
                value: be32(s, 4),
                binding: s[12] >> 4,
                section: be16(s, 14),
            })
            .collect();
        Ok(Self {
            table: index as u32,
            list,
            names: &names.data,
        })
    }

    fn get(&self, index: u32) -> Result<&Symbol, String> {
        self.list
            .get(index as usize)
            .ok_or_else(|| format!("RPX has no symbol {index}"))
    }

    fn name(&self, symbol: &Symbol) -> Result<String, String> {
        text(self.names, symbol.name as usize).ok_or_else(|| "RPX symbol name is invalid".into())
    }
}

/// Reads a zero-terminated string.
fn text(bytes: &[u8], start: usize) -> Option<String> {
    let rest = bytes.get(start..)?;
    let len = rest.iter().position(|&b| b == 0)?;
    std::str::from_utf8(&rest[..len]).ok().map(str::to_owned)
}

struct Rela {
    offset: u32,
    symbol: u32,
    kind: u8,
    addend: u32,
}

fn relocations(section: &Section) -> impl Iterator<Item = Rela> + '_ {
    section.data.chunks_exact(RELA_LEN).map(|r| Rela {
        offset: be32(r, 0),
        symbol: be32(r, 4) >> 8,
        kind: r[7],
        addend: be32(r, 8),
    })
}

/// Address given to an imported symbol and the number of bytes it may use.
struct Slot {
    addr: u32,
    len: u32,
}

struct Placed {
    /// By symbol index.
    slots: BTreeMap<u32, Slot>,
    blocks: Vec<(u32, Vec<u8>)>,
    functions: Vec<(u32, String, String)>,
    data: Vec<(u32, String, String)>,
}

/// Gives every imported symbol in use an address in application memory.
fn place_imports(sections: &[Section], symbols: &Symbols) -> Result<Placed, String> {
    let mut placed = Placed {
        slots: BTreeMap::new(),
        blocks: Vec::new(),
        functions: Vec::new(),
        data: Vec::new(),
    };
    // Symbol index, section and entry of each import in use, functions apart.
    let mut used = [BTreeMap::new(), BTreeMap::new()];
    for section in sections.iter().filter(|s| s.kind == SHT_RELA) {
        if section.link != symbols.table || section.data.len() % RELA_LEN != 0 {
            return Err("RPX relocation section is invalid".into());
        }
        for index in relocations(section).map(|r| r.symbol) {
            let symbol = symbols.get(index)?;
            let Some(import) = sections
                .get(usize::from(symbol.section))
                .filter(|s| s.kind == SHT_IMPORTS)
            else {
                continue;
            };
            let entry = u64::from(symbol.value)
                .checked_sub(u64::from(import.addr) + IMPORT_HEADER_LEN as u64);
            if entry.is_none_or(|e| e % 8 != 0) || !import.holds(symbol.value, 8) {
                return Err(format!("RPX import symbol {index} is not an import entry"));
            }
            let data = import.flags & SHF_EXEC == 0;
            used[usize::from(data)].insert(index, import);
        }
    }
    for (data, used) in [false, true].into_iter().zip(used) {
        if used.is_empty() {
            continue;
        }
        let (step, list) = if data {
            (DATA_SLOT_LEN, &mut placed.data)
        } else {
            (TRAP_LEN, &mut placed.functions)
        };
        let (start, limit) = if data {
            (DATA_START, DATA_END)
        } else {
            (CODE_START, DATA_START)
        };
        let end = sections
            .iter()
            .filter(|s| s.loaded() && !s.data.is_empty() && region(s).0 == start)
            .map(|s| u64::from(s.place) + s.data.len() as u64)
            .max()
            .unwrap_or(start);
        let base = end.next_multiple_of(PLACE_ALIGN);
        let len = used.len() as u64 * u64::from(step);
        if base + len > limit {
            return Err("RPX leaves no room for its imports".into());
        }
        // Two symbols for one entry share its address.
        let mut entries = BTreeMap::new();
        for (index, import) in used {
            let entry = symbols.get(index)?;
            let next = base as u32 + entries.len() as u32 * step;
            let mut added = Ok(());
            let addr = *entries.entry(entry.value).or_insert_with(|| {
                added = symbols.name(entry).and_then(|name| {
                    list.push((next, module(import)?, name));
                    Ok(())
                });
                next
            });
            added?;
            placed.slots.insert(index, Slot { addr, len: step });
        }
        placed.blocks.push((base as u32, vec![0; len as usize]));
    }
    if placed
        .functions
        .iter()
        .chain(&placed.data)
        .any(|(_, module, name)| module.is_empty() || name.is_empty())
    {
        return Err("RPX uses an import without a name".into());
    }
    Ok(placed)
}

/// Library an import section belongs to. Files write some names with an extension.
fn module(import: &Section) -> Result<String, String> {
    let name = text(&import.data, IMPORT_HEADER_LEN).ok_or("RPX import has no library name")?;
    Ok(name.strip_suffix(".rpl").unwrap_or(&name).to_owned())
}

enum Target {
    Address(u32),
    /// An optional function that was not linked. Programs test for address zero.
    Missing,
}

fn resolve(
    rela: &Rela,
    sections: &[Section],
    symbols: &Symbols,
    slots: &BTreeMap<u32, Slot>,
) -> Result<Target, String> {
    if let Some(slot) = slots.get(&rela.symbol) {
        let limit = if slot.len == TRAP_LEN { 1 } else { slot.len };
        if rela.addend >= limit {
            return Err(format!(
                "RPX uses offset {:x} into an import",
                rela.addend as i32
            ));
        }
        return Ok(Target::Address(slot.addr + rela.addend));
    }
    let symbol = symbols.get(rela.symbol)?;
    match symbol.section {
        SHN_ABS => {}
        SHN_UNDEF => {
            let name = symbols.name(symbol)?;
            let optional = matches!(name.as_str(), "" | "$UNDEF") || symbol.binding == STB_WEAK;
            if !optional || symbol.value != 0 || rela.addend != 0 {
                return Err(format!("RPX symbol {name:?} is undefined"));
            }
            return Ok(Target::Missing);
        }
        index => {
            // The end address itself is a valid value.
            let section = sections
                .get(usize::from(index))
                .filter(|s| s.loaded() && s.holds(symbol.value, 0))
                .ok_or_else(|| format!("RPX symbol {} is outside its section", rela.symbol))?;
            let value = section.moved(symbol.value);
            return Ok(Target::Address(value.wrapping_add(rela.addend)));
        }
    }
    Ok(Target::Address(symbol.value.wrapping_add(rela.addend)))
}

/// Number of bytes a relocation changes.
fn field_len(kind: u8) -> Result<usize, String> {
    match kind {
        R_PPC_ADDR16_LO | R_PPC_ADDR16_HI | R_PPC_ADDR16_HA => Ok(2),
        R_PPC_ADDR32 | R_PPC_REL24 => Ok(4),
        _ => Err(format!("RPX relocation type {kind} is not supported")),
    }
}

/// Writes an absolute address in the form the relocation type asks for.
fn store_address(kind: u8, field: &mut [u8], addr: u32) {
    let half = match kind {
        R_PPC_ADDR16_LO => addr as u16,
        R_PPC_ADDR16_HI => (addr >> 16) as u16,
        // The low half is added as a signed value.
        R_PPC_ADDR16_HA => (addr.wrapping_add(0x8000) >> 16) as u16,
        _ => return field.copy_from_slice(&addr.to_be_bytes()),
    };
    field.copy_from_slice(&half.to_be_bytes());
}

/// Points the relative branch `word` at `place` to `target`.
fn branch(word: u32, place: u32, target: u32) -> Result<u32, String> {
    // Primary opcode 18 without the absolute bit: b and bl.
    if place % 4 != 0 || word >> 26 != 18 || word & 2 != 0 {
        return Err(format!("RPX has no relative branch at {place:08x}"));
    }
    let distance = i64::from(target) - i64::from(place);
    if distance % 4 != 0 || !(-0x200_0000..0x200_0000).contains(&distance) {
        return Err(format!(
            "RPX branch at {place:08x} cannot reach {target:08x}"
        ));
    }
    Ok(word & 0xfc00_0003 | distance as u32 & 0x03ff_fffc)
}

/// Applies one relocation section to `data`, the contents of `target`.
fn relocate(
    section: &Section,
    target: &Section,
    data: &mut [u8],
    sections: &[Section],
    symbols: &Symbols,
    slots: &BTreeMap<u32, Slot>,
    data_uses: &mut Vec<DataUse>,
) -> Result<(), String> {
    for rela in relocations(section).filter(|r| r.kind != R_PPC_NONE) {
        let offset = rela.offset;
        let len = field_len(rela.kind)?;
        let field = offset
            .checked_sub(target.addr)
            .and_then(|at| data.get_mut(at as usize..)?.get_mut(..len))
            .ok_or_else(|| format!("RPX relocation at {offset:08x} is outside its section"))?;
        let place = target.moved(offset);
        let value = resolve(&rela, sections, symbols, slots)
            .map_err(|e| format!("{e} (used at {offset:08x})"))?;
        if rela.kind == R_PPC_REL24 {
            let word = match value {
                Target::Address(addr) => branch(be32(field, 0), place, addr)?,
                // Skipped by the program's own test. Illegal if it is reached.
                Target::Missing => 0,
            };
            field.copy_from_slice(&word.to_be_bytes());
            continue;
        }
        let addr = match value {
            Target::Address(addr) => addr,
            Target::Missing => 0,
        };
        store_address(rela.kind, field, addr);
        if let Some(slot) = slots.get(&rela.symbol).filter(|s| s.len == DATA_SLOT_LEN) {
            if !target.loaded() {
                return Err("RPX exports a variable of another library".into());
            }
            data_uses.push(DataUse {
                place,
                kind: rela.kind,
                slot: slot.addr,
                addend: rela.addend,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::io::Write;

    type Bytes = Vec<u8>;

    pub(in crate::wiiu) const TEXT: u32 = 0x0200_0000;
    pub(in crate::wiiu) const DATA: u32 = 0x1000_0000;
    pub(in crate::wiiu) const BL: u32 = 0x4800_0001;

    struct Part {
        kind: u32,
        flags: u32,
        addr: u32,
        link: u32,
        info: u32,
        data: Vec<u8>,
        /// Size of a section without contents.
        size: u32,
    }

    fn part(kind: u32, flags: u32, addr: u32, data: Vec<u8>) -> Part {
        Part {
            kind,
            flags,
            addr,
            link: 0,
            info: 0,
            size: data.len() as u32,
            data,
        }
    }

    fn words(list: &[u32]) -> Vec<u8> {
        list.iter().flat_map(|w| w.to_be_bytes()).collect()
    }

    fn deflate(data: &[u8]) -> Vec<u8> {
        let mut out = (data.len() as u32).to_be_bytes().to_vec();
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(data).unwrap();
        out.extend(encoder.finish().unwrap());
        out
    }

    fn import(name: &str, entries: usize) -> Vec<u8> {
        let mut data = words(&[entries as u32, 0]);
        data.extend(name.as_bytes());
        data.push(0);
        data.resize(data.len().max(8 + entries * 8), 0);
        data
    }

    /// Writes an RPX file. `crcs` adds the checksum table as the last section.
    fn file(entry: u32, parts: &[Part], crcs: bool) -> Vec<u8> {
        let count = parts.len() + usize::from(crcs);
        let mut sums: Vec<u32> = parts.iter().map(|p| crc32fast::hash(&p.data)).collect();
        sums.push(0);
        let sums = words(&sums);
        let mut out = b"\x7fELF\x01\x02\x01\xca\xfe".to_vec();
        out.resize(16, 0);
        out.extend(TYPE_CAFE.to_be_bytes());
        out.extend(MACHINE_PPC.to_be_bytes());
        out.extend(words(&[1, entry, 0, 0x40, 0]));
        for half in [52, 0, 0, 40, count as u16, 0] {
            out.extend(half.to_be_bytes());
        }
        out.resize(0x40, 0);
        let mut body = Vec::new();
        let start = 0x40 + count * SECTION_HEADER_LEN;
        for p in parts {
            let stored = if p.flags & SHF_DEFLATED != 0 {
                deflate(&p.data)
            } else {
                p.data.clone()
            };
            let size = if p.kind == SHT_NOBITS {
                p.size
            } else {
                stored.len() as u32
            };
            let offset = (start + body.len()) as u32;
            out.extend(words(&[
                0, p.kind, p.flags, p.addr, offset, size, p.link, p.info, 4, 0,
            ]));
            body.extend(stored);
        }
        if crcs {
            let offset = (start + body.len()) as u32;
            let size = sums.len() as u32;
            out.extend(words(&[0, SHT_CRCS, 0, 0, offset, size, 0, 0, 4, 4]));
            body.extend(sums);
        }
        out.extend(body);
        out
    }

    pub(in crate::wiiu) struct Program {
        parts: Vec<Part>,
        symbols: Vec<u8>,
        names: Vec<u8>,
        text_relocations: Vec<u8>,
        data_relocations: Vec<u8>,
        /// Name, symbol index and whether it is a variable.
        exports: Vec<(String, u32, bool)>,
    }

    pub(in crate::wiiu) const TEXT_AT: u32 = 1;
    pub(in crate::wiiu) const DATA_AT: u32 = 2;
    const SYMBOLS_AT: u32 = 4;
    pub(in crate::wiiu) const FUNCTIONS_AT: u32 = 8;
    pub(in crate::wiiu) const VARIABLES_AT: u32 = 9;

    impl Program {
        pub(in crate::wiiu) fn new(text: &[u32], data: &[u32]) -> Self {
            let bss = Part {
                size: 0x30,
                ..part(SHT_NOBITS, 3, DATA + 0x1000, Vec::new())
            };
            Self {
                parts: vec![
                    part(SHT_NULL, 0, 0, Vec::new()),
                    part(SHT_PROGBITS, 6 | SHF_DEFLATED, TEXT, words(text)),
                    part(SHT_PROGBITS, 3, DATA, words(data)),
                    bss,
                    part(SHT_SYMTAB, 2, 0xc000_0000, Vec::new()),
                    part(SHT_STRTAB, 2, 0xc000_1000, Vec::new()),
                    part(SHT_RELA, SHF_DEFLATED, 0, Vec::new()),
                    part(SHT_RELA, 0, 0, Vec::new()),
                    part(SHT_IMPORTS, 6, 0xc000_2000, import("nn_test.rpl", 3)),
                    part(SHT_IMPORTS, 2, 0xc000_3000, import("coreinit", 2)),
                ],
                symbols: vec![0; SYMBOL_LEN],
                names: vec![0],
                text_relocations: Vec::new(),
                data_relocations: Vec::new(),
                exports: Vec::new(),
            }
        }

        pub(in crate::wiiu) fn symbol(&mut self, name: &str, value: u32, section: u16) -> u32 {
            let index = (self.symbols.len() / SYMBOL_LEN) as u32;
            let at = if name.is_empty() { 0 } else { self.names.len() };
            if !name.is_empty() {
                self.names.extend(name.as_bytes());
                self.names.push(0);
            }
            self.symbols.extend(words(&[at as u32, value, 0]));
            self.symbols.extend([0x12, 0]);
            self.symbols.extend(section.to_be_bytes());
            index
        }

        pub(in crate::wiiu) fn text_rela(
            &mut self,
            offset: u32,
            symbol: u32,
            kind: u8,
            addend: u32,
        ) {
            let entry = words(&[TEXT + offset, symbol << 8 | u32::from(kind), addend]);
            self.text_relocations.extend(entry);
        }

        pub(in crate::wiiu) fn data_rela(&mut self, offset: u32, symbol: u32, addend: u32) {
            let entry = words(&[DATA + offset, symbol << 8 | 1, addend]);
            self.data_relocations.extend(entry);
        }

        /// Names the libraries of the two import sections.
        pub(in crate::wiiu) fn imports_from(&mut self, functions: &str, variables: &str) {
            self.parts[8].data = import(functions, 3);
            self.parts[9].data = import(variables, 2);
        }

        pub(in crate::wiiu) fn export(&mut self, name: &str, symbol: u32, variable: bool) {
            self.exports.push((name.into(), symbol, variable));
        }

        fn export_tables(&mut self) {
            for (variable, flags, addr) in [(false, 6, 0xc000_4000), (true, 2, 0xc000_5000)] {
                let list: Vec<_> = self.exports.iter().filter(|e| e.2 == variable).collect();
                if list.is_empty() {
                    continue;
                }
                let mut table = words(&[list.len() as u32, 0]);
                let mut names = Bytes::new();
                let mut relocations = Bytes::new();
                for (at, (name, symbol, _)) in list.iter().enumerate() {
                    let offset = 16 + list.len() * 8 + names.len();
                    table.extend(words(&[0xffff_ffff, offset as u32]));
                    names.extend(name.as_bytes());
                    names.push(0);
                    let place = addr + 8 + at as u32 * 8;
                    relocations.extend(words(&[place, symbol << 8 | 1, 0]));
                }
                table.extend([0; 8]);
                table.extend(names);
                let info = self.parts.len() as u32;
                self.parts
                    .push(part(SHT_EXPORTS, flags | SHF_DEFLATED, addr, table));
                self.parts.push(Part {
                    link: SYMBOLS_AT,
                    info,
                    ..part(SHT_RELA, 0, 0, relocations)
                });
            }
        }

        pub(in crate::wiiu) fn build(mut self) -> Vec<u8> {
            self.export_tables();
            self.parts[4].data = self.symbols;
            self.parts[4].link = 5;
            self.parts[5].data = self.names;
            for (at, data, target) in [
                (6, self.text_relocations, TEXT_AT),
                (7, self.data_relocations, DATA_AT),
            ] {
                self.parts[at].data = data;
                self.parts[at].link = SYMBOLS_AT;
                self.parts[at].info = target;
            }
            file(TEXT, &self.parts, true)
        }
    }

    pub(in crate::wiiu) fn word(image: &Image, addr: u32) -> u32 {
        let (base, data) = image
            .sections
            .iter()
            .find(|(base, data)| (*base..*base + data.len() as u32).contains(&addr))
            .unwrap_or_else(|| panic!("{addr:08x} is not mapped"));
        be32(data, (addr - base) as usize)
    }

    pub(in crate::wiiu) fn branch_target(image: &Image, addr: u32) -> u32 {
        let word = word(image, addr);
        assert_eq!(word & 0xfc00_0002, 0x4800_0000, "no branch: {word:08x}");
        let offset = ((word & 0x03ff_fffc) << 6) as i32 >> 6;
        addr.wrapping_add_signed(offset)
    }

    fn fails(program: Program, message: &str) {
        let error = load(&program.build()).unwrap_err();
        assert!(error.contains(message), "{error}");
    }

    #[test]
    fn relocates_addresses_inside_the_program() {
        // lis, addi, lis, bl, nop
        let mut p = Program::new(
            &[0x3c60_0000, 0x3863_0000, 0x3c80_0000, BL, 0x6000_0000],
            &[0xffff_ffff; 4],
        );
        let data = p.symbol("", DATA, DATA_AT as u16);
        let text = p.symbol("", TEXT, TEXT_AT as u16);
        let bss = p.symbol("", DATA + 0x1000, 3);
        // The low half has its top bit set, which HA has to make up for.
        p.text_rela(2, data, R_PPC_ADDR16_HA, 0x1_9234);
        p.text_rela(6, data, R_PPC_ADDR16_LO, 0x1_9234);
        p.text_rela(10, data, R_PPC_ADDR16_HI, 0x1_9234);
        p.text_rela(12, text, R_PPC_REL24, 4);
        p.data_rela(0, text, 0x10);
        p.data_rela(4, bss, 0x20);
        p.data_rela(8, bss, -4i32 as u32);
        let image = load(&p.build()).unwrap();
        assert_eq!(image.entry, TEXT);
        assert_eq!(word(&image, TEXT), 0x3c60_1002);
        assert_eq!(word(&image, TEXT + 4), 0x3863_9234);
        assert_eq!(word(&image, TEXT + 8), 0x3c80_1001);
        assert_eq!(branch_target(&image, TEXT + 12), TEXT + 4);
        assert_eq!(word(&image, TEXT + 16), 0x6000_0000);
        assert_eq!(word(&image, DATA), TEXT + 0x10);
        assert_eq!(word(&image, DATA + 4), DATA + 0x1020);
        assert_eq!(word(&image, DATA + 8), DATA + 0xffc);
        assert_eq!(word(&image, DATA + 12), 0xffff_ffff);
        assert_eq!(word(&image, DATA + 0x102c), 0);
        assert!(image.imports.is_empty() && image.data_imports.is_empty());
        assert_eq!(image.sections.len(), 3);
    }

    #[test]
    fn gives_imports_reachable_addresses() {
        let mut p = Program::new(&[BL, BL, 0x3c60_0000, 0x3863_0000], &[0; 4]);
        let first = p.symbol("Open", 0xc000_2008, FUNCTIONS_AT as u16);
        let unused = p.symbol("Unused", 0xc000_2010, FUNCTIONS_AT as u16);
        let second = p.symbol("Close", 0xc000_2018, FUNCTIONS_AT as u16);
        let streams = p.symbol("_iob", 0xc000_3010, VARIABLES_AT as u16);
        assert_eq!(unused, 2);
        p.text_rela(0, second, R_PPC_REL24, 0);
        p.text_rela(4, first, R_PPC_REL24, 0);
        p.text_rela(10, streams, R_PPC_ADDR16_HA, 16);
        p.text_rela(14, streams, R_PPC_ADDR16_LO, 16);
        p.data_rela(0, first, 0);
        let image = load(&p.build()).unwrap();
        let [(open, ..), (close, ..)] = image.imports[..] else {
            panic!("{:?}", image.imports);
        };
        let named = |addr, module: &str, name: &str| (addr, module.into(), name.into());
        // The extension is dropped, unused imports are left out.
        assert_eq!(
            image.imports,
            [
                named(open, "nn_test", "Open"),
                named(close, "nn_test", "Close")
            ]
        );
        assert_eq!(branch_target(&image, TEXT), close);
        assert_eq!(branch_target(&image, TEXT + 4), open);
        assert_eq!(word(&image, DATA), open);
        assert_eq!((word(&image, open), word(&image, open + 4)), (0, 0));
        assert!(close >= open + TRAP_LEN && open >= TEXT + 16 && close < DATA);

        let (iob, ..) = image.data_imports[0];
        assert_eq!(image.data_imports, [named(iob, "coreinit", "_iob")]);
        assert!(iob >= DATA + 0x1030);
        assert_eq!(word(&image, iob + 16), 0);
        assert_eq!(
            word(&image, TEXT + 12) & 0xffff,
            (iob + 16) & 0xffff,
            "low half"
        );
    }

    #[test]
    fn unlinked_optional_functions_have_address_zero() {
        for name in ["$UNDEF", ""] {
            let mut p = Program::new(&[0x3c60_1234, 0x3863_1234, BL], &[7]);
            let missing = p.symbol(name, 0, SHN_UNDEF);
            p.text_rela(2, missing, R_PPC_ADDR16_HA, 0);
            p.text_rela(6, missing, R_PPC_ADDR16_LO, 0);
            p.text_rela(8, missing, R_PPC_REL24, 0);
            p.data_rela(0, missing, 0);
            let image = load(&p.build()).unwrap();
            assert_eq!(word(&image, TEXT), 0x3c60_0000);
            assert_eq!(word(&image, TEXT + 4), 0x3863_0000);
            assert_eq!(word(&image, TEXT + 8), 0);
            assert_eq!(word(&image, DATA), 0);
        }
        let mut p = Program::new(&[BL], &[0]);
        let missing = p.symbol("Required", 0, SHN_UNDEF);
        p.text_rela(0, missing, R_PPC_REL24, 0);
        fails(p, "\"Required\" is undefined");
    }

    #[test]
    fn rejects_relocations_it_cannot_apply() {
        let program = |offset, kind, addend| {
            let mut p = Program::new(&[BL, 0x6000_0000], &[0]);
            let text = p.symbol("", TEXT, TEXT_AT as u16);
            p.text_rela(offset, text, kind, addend);
            p
        };
        fails(program(0, 109, 0), "type 109 is not supported");
        fails(program(8, R_PPC_REL24, 0), "outside its section");
        fails(program(6, R_PPC_ADDR32, 0), "outside its section");
        fails(program(4, R_PPC_REL24, 0), "no relative branch");
        fails(program(0, R_PPC_REL24, 0x200_0000), "cannot reach");
        fails(program(0, R_PPC_REL24, 2), "cannot reach");

        let mut p = Program::new(&[BL], &[0]);
        p.text_rela(0, 9, R_PPC_REL24, 0);
        fails(p, "no symbol 9");

        let mut p = Program::new(&[BL], &[0]);
        let stray = p.symbol("", TEXT + 0x100, TEXT_AT as u16);
        p.text_rela(0, stray, R_PPC_REL24, 0);
        fails(p, "outside its section");

        let mut p = Program::new(&[BL], &[0]);
        let header = p.symbol("Header", 0xc000_2000, FUNCTIONS_AT as u16);
        p.text_rela(0, header, R_PPC_REL24, 0);
        fails(p, "not an import entry");

        for (section, value, addend) in [
            (FUNCTIONS_AT, 0xc000_2008, 4),
            (VARIABLES_AT, 0xc000_3008, DATA_SLOT_LEN),
        ] {
            let mut p = Program::new(&[BL], &[0]);
            let import = p.symbol("Import", value, section as u16);
            p.data_rela(0, import, addend);
            fails(p, "into an import");
        }
    }

    #[test]
    fn moves_libraries_behind_the_program() {
        let program = load(&Program::new(&[BL; 4], &[0; 4]).build()).unwrap();
        let mut p = Program::new(&[BL, BL, 0x3c60_0000, 0x3863_0000], &[0; 4]);
        let text = p.symbol("", TEXT, TEXT_AT as u16);
        let bss = p.symbol("", DATA + 0x1000, 3);
        let open = p.symbol("Open", 0xc000_2008, FUNCTIONS_AT as u16);
        p.text_rela(0, text, R_PPC_REL24, 8);
        p.text_rela(4, open, R_PPC_REL24, 0);
        p.text_rela(10, bss, R_PPC_ADDR16_HA, 0x9004);
        p.text_rela(14, bss, R_PPC_ADDR16_LO, 0x9004);
        p.data_rela(0, text, 4);
        p.export("Run", text, false);
        p.export("Value", bss, true);
        let bytes = p.build();
        let (library, exports) = load_library(&bytes, &program).unwrap();
        // The program ends at 02000010 and 10001030.
        let (code, data) = (TEXT + 0x1000, DATA + 0x2000);
        assert_eq!(library.entry, code);
        assert_eq!(branch_target(&library, code), code + 8);
        assert_eq!(branch_target(&library, code + 4), library.imports[0].0);
        assert!(library.imports[0].0 > code);
        let low = word(&library, code + 12) as u16 as i16;
        let address = (word(&library, code + 8) << 16).wrapping_add_signed(low.into());
        assert_eq!(address, data + 0x1000 + 0x9004);
        assert_eq!(word(&library, data), code + 4);
        assert_eq!(word(&library, data + 0x102c), 0);
        assert_eq!(exports.functions, BTreeMap::from([("Run".into(), code)]));
        assert_eq!(
            exports.data,
            BTreeMap::from([("Value".into(), data + 0x1000)])
        );

        // Section alignment has to survive the move.
        let mut sections = read_sections(&bytes).unwrap();
        sections[1].align = 0x2000;
        assert!(move_sections(&mut sections, 0x1000, 0).is_err());
        assert!(move_sections(&mut sections, 0x2000, 0).is_ok());
        assert!(move_sections(&mut sections, 0xe00_0000, 0).is_err());
    }

    #[test]
    fn rejects_exports_without_contents() {
        let export = |value, section, variable| {
            let mut p = Program::new(&[BL], &[0]);
            let symbol = p.symbol("$UNDEF", value, section);
            p.export("Name", symbol, variable);
            link(&p.build(), 0x0200_0000, 0x1000_0000).map(|l| l.1)
        };
        assert!(export(TEXT + 4, TEXT_AT as u16, false).is_err());
        assert!(export(DATA, DATA_AT as u16, false).is_err());
        assert!(export(DATA, DATA_AT as u16, true).is_ok());
        assert!(export(0, SHN_UNDEF, false).unwrap().functions.is_empty());
        let variable = export(0xc000_3008, VARIABLES_AT as u16, true).unwrap_err();
        assert!(variable.contains("another library"), "{variable}");
    }

    #[test]
    fn rejects_bad_layouts() {
        let mut p = Program::new(&[BL], &[0; 4]);
        p.parts[3].addr = DATA + 8;
        fails(p, "overlap");
        let mut p = Program::new(&[BL], &[0; 4]);
        p.parts[2].addr = 0x0300_0000;
        fails(p, "outside application memory");
        let mut p = Program::new(&[BL], &[0; 4]);
        p.parts[3].size = 0x4000_0000;
        fails(p, "too large");
        let mut p = Program::new(&[BL], &[0; 4]);
        p.parts[2].flags |= SHF_TLS;
        fails(p, "thread-local");
    }

    #[test]
    fn rejects_damaged_files() {
        let good = Program::new(&[BL, BL, BL], &[1, 2, 3]).build();
        assert!(load(&good).is_ok());
        for len in 0..good.len() {
            assert!(load(&good[..len]).is_err(), "cut to {len}");
        }
        // No damaged byte may panic. Contents are covered by the checksums.
        for at in 0..good.len() {
            for bits in [1, 0x80, 0xff] {
                let mut bad = good.clone();
                bad[at] ^= bits;
                let _ = load(&bad);
            }
        }
        let data = good
            .windows(12)
            .position(|w| w == words(&[1, 2, 3]))
            .unwrap();
        let mut bad = good.clone();
        bad[data] ^= 1;
        assert!(load(&bad).unwrap_err().contains("checksum"));
        let mut bad = good;
        bad[24..28].copy_from_slice(&DATA.to_be_bytes());
        assert!(load(&bad).unwrap_err().contains("entry"));
    }

    #[test]
    fn rejects_wrong_uncompressed_sizes() {
        for change in [-1i32, 1] {
            let mut stored = deflate(&[5; 64]);
            stored[..4].copy_from_slice(&64u32.wrapping_add_signed(change).to_be_bytes());
            let size = stored.len() as u32;
            let header = words(&[0, SHT_PROGBITS, SHF_DEFLATED, 0, 0, size, 0, 0, 0, 0]);
            let error = section_data(&stored, &header, &mut 0).unwrap_err();
            assert!(error.contains("size does not match"), "{error}");
        }
    }

    /// GCX_WIIU_RPL lists libraries, separated like PATH. They are only read.
    #[test]
    #[ignore = "set GCX_WIIU_RPL to extracted RPL files"]
    fn moves_owner_libraries() {
        let list = std::env::var_os("GCX_WIIU_RPL").expect("GCX_WIIU_RPL required");
        let program = load(&Program::new(&[BL; 4], &[0; 4]).build()).unwrap();
        for path in std::env::split_paths(&list) {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let bytes = std::fs::read(&path).unwrap();
            let unmoved = load(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
            let (image, exports) =
                load_library(&bytes, &program).unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut sections = read_sections(&bytes).unwrap();
            move_sections(&mut sections, 0x1000, 0x2000).unwrap();
            let symbols = Symbols::read(&sections).unwrap();
            let mut checked = 0;
            for section in sections.iter().filter(|s| s.kind == SHT_RELA) {
                let target = &sections[section.info as usize];
                for rela in relocations(section).filter(|_| target.loaded()) {
                    let symbol = symbols.get(rela.symbol).unwrap();
                    let Some(from) = sections
                        .get(usize::from(symbol.section))
                        .filter(|s| s.loaded())
                    else {
                        continue;
                    };
                    let distance = from.place - from.addr;
                    let at = rela.offset & !3;
                    let (old, new) = (word(&unmoved, at), word(&image, target.moved(at)));
                    let linked = symbol.value.wrapping_add(rela.addend);
                    let half = |addr: u32| addr.wrapping_add(0x8000) >> 16;
                    let expected = match rela.kind {
                        R_PPC_ADDR32 => old + distance,
                        R_PPC_ADDR16_LO => old & 0xffff_0000 | (old + distance) & 0xffff,
                        R_PPC_ADDR16_HA => old + half(linked + distance) - half(linked),
                        R_PPC_ADDR16_HI => old + ((linked + distance) >> 16) - (linked >> 16),
                        _ => old,
                    };
                    assert_eq!(new, expected, "{name} at {at:08x}, type {}", rela.kind);
                    checked += 1;
                }
            }
            println!(
                "{name}: {checked} moved fields agree, exports {} functions, {} variables",
                exports.functions.len(),
                exports.data.len()
            );
        }
    }

    /// GCX_WIIU_RPX lists executables, separated like PATH. They are only read.
    #[test]
    #[ignore = "set GCX_WIIU_RPX to extracted RPX files"]
    fn loads_owner_executables() {
        let list = std::env::var_os("GCX_WIIU_RPX").expect("GCX_WIIU_RPX required");
        for path in std::env::split_paths(&list) {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let bytes = std::fs::read(&path).unwrap();
            let started = std::time::Instant::now();
            let image = load(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
            let time = started.elapsed();
            println!(
                "{name}: entry {:08x}, {} functions, {} variables, {time:.0?}",
                image.entry,
                image.imports.len(),
                image.data_imports.len()
            );
            // Files are linked for the addresses they state, so applying a relocation
            // to anything but an import must reproduce the bytes already there.
            let sections = read_sections(&bytes).unwrap();
            let symbols = Symbols::read(&sections).unwrap();
            let (mut same, mut changed) = (0, 0);
            for section in sections.iter().filter(|s| s.kind == SHT_RELA) {
                let target = &sections[section.info as usize];
                for rela in relocations(section).filter(|_| target.loaded()) {
                    let from = usize::from(symbols.get(rela.symbol).unwrap().section);
                    if !sections.get(from).is_some_and(Section::loaded) {
                        continue;
                    }
                    let at = rela.offset & !3;
                    if word(&image, at) == be32(&target.data, (at - target.addr) as usize) {
                        same += 1;
                    } else {
                        changed += 1;
                    }
                }
            }
            println!("  {same} internal relocations agree");
            assert_eq!(changed, 0, "{name}: relocated fields differ from the file");
            for (addr, data) in &image.sections {
                println!("  {addr:08x}..{:08x}", *addr as usize + data.len());
            }
            let mut modules: Vec<_> = image.imports.iter().map(|i| i.1.as_str()).collect();
            modules.sort_unstable();
            modules.dedup();
            println!("  {}", modules.join(" "));
            for (addr, module, name) in &image.data_imports {
                println!("  {addr:08x} {module} {name}");
            }
        }
    }
}
