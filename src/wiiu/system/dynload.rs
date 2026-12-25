//! Modules that an application looks up or loads at run time.
//!
//! Reference: WUT header coreinit/dynload.h for the calls, errors and structures.
//!
//! `exports.txt` lists the functions of the system modules that we have. A pointer to one
//! of them leads to a trap that is made on demand. The application may also have
//! libraries in its code folder that it does not import. They are linked and placed when
//! the title is opened, so no code changes later. The first OSDynLoad_Acquire starts one
//! and the last OSDynLoad_Release stops it. Another start begins with fresh variables.
//!
//! Assumptions:
//! - A module we do not know and an export that is missing give the same error.
//! - Names do not distinguish the case, and `.rpl` at their end does not count.
//! - The result of rpl_entry is ignored. Callbacks hear of the application's own
//!   libraries only, after the entry point has run.
//! - OSDynLoad_GetModuleName gives the name without an extension.
//! - The own allocator of an application is kept but not used, since there is nothing to
//!   allocate for a library.
use super::rpl::Module;
use super::*;
use std::sync::OnceLock;

/// Traps of functions, handles and variables that were made on demand.
const TRAPS: u32 = 0x0103_0000;
const HANDLES: u32 = 0x0103_c000;
const VARIABLES: u32 = 0x0103_e000;
const LIMIT: usize = 0x800;
const ALLOCATORS: u32 = 0x0100_4100;

const OUT_OF_MEMORY: u32 = 0xbad1_0002;
const INVALID_NOTIFY: u32 = 0xbad1_000e;
const INVALID_NAME_PTR: u32 = 0xbad1_000f;
const INVALID_NAME: u32 = 0xbad1_0010;
const INVALID_ACQUIRE_PTR: u32 = 0xbad1_0011;
const EMPTY_NAME: u32 = 0xbad1_0012;
const INVALID_ALLOCATOR: u32 = 0xbad1_0017;
const NOT_FOUND: u32 = 0xffff_fffa;

/// Variables of coreinit that hold the address of a function.
const POINTERS: [&str; 3] = [
    "MEMAllocFromDefaultHeap",
    "MEMAllocFromDefaultHeapEx",
    "MEMFreeToDefaultHeap",
];

#[derive(Default, Serialize, Deserialize)]
pub(super) struct State {
    /// The number of a module here gives its handle.
    modules: Vec<Used>,
    traps: Vec<(String, String)>,
    variables: Vec<String>,
    listeners: Vec<(u32, u32)>,
}
#[derive(Serialize, Deserialize)]
struct Used {
    name: String,
    count: u32,
    /// Its variables are those of an earlier start.
    stale: bool,
    /// Memory for its OSDynLoad_NotifyData, 0 before the first one.
    info: u32,
}

type Modules = BTreeMap<&'static str, BTreeSet<&'static str>>;
/// The functions of each system module.
pub(super) fn exports() -> &'static Modules {
    static ALL: OnceLock<Modules> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut all = Modules::new();
        let mut module = "";
        for word in include_str!("exports.txt")
            .lines()
            .filter(|l| !l.starts_with('#'))
            .flat_map(str::split_whitespace)
        {
            match word.strip_suffix(':') {
                Some(name) => module = name,
                None => {
                    all.entry(module).or_default().insert(word);
                }
            }
        }
        all
    })
}
fn key(name: &str) -> String {
    let name = name.to_ascii_lowercase();
    name.strip_suffix(".rpl").unwrap_or(&name).to_owned()
}

impl Process {
    /// The function behind a trap that was made on demand.
    pub(in super::super) fn dynamic_import(&self, index: usize) -> Option<&(String, String)> {
        self.system.dynload.traps.get(index)
    }
    fn own(&self, name: &str) -> Option<&Module> {
        self.libraries.modules.iter().find(|m| m.name == name)
    }
    fn module(&mut self, name: &str) -> usize {
        let modules = &mut self.system.dynload.modules;
        let found = modules.iter().position(|m| m.name == name);
        found.unwrap_or_else(|| {
            modules.push(Used {
                name: name.to_owned(),
                count: 0,
                stale: false,
                info: 0,
            });
            modules.len() - 1
        })
    }
    /// The module of a handle.
    fn by_handle(&self, handle: u32) -> Option<usize> {
        let at = handle.checked_sub(HANDLES)?;
        let i = (at / 16) as usize;
        (at % 16 == 0 && i < self.system.dynload.modules.len()).then_some(i)
    }
    /// True for a module that is in memory without being acquired.
    fn resident(&self, name: &str, imports: &Imports) -> bool {
        match self.own(name) {
            Some(module) => !module.optional,
            None => name == "coreinit" || imports.values().any(|(m, _)| key(m) == name),
        }
    }

    pub(in super::super) fn dynload_call(
        &mut self,
        name: &str,
        [a, b, c, d, ..]: [u32; 8],
        title: &content::Title,
        imports: &Imports,
    ) -> Result<Option<Outcome>, String> {
        let result = match name {
            "OSDynLoad_Acquire" | "OSDynLoad_IsModuleLoaded" => {
                let load = name == "OSDynLoad_Acquire";
                if a == 0 {
                    return Ok(Some(Outcome::Value(INVALID_NAME_PTR)));
                }
                if !Memory::range(b, 4) && (load || b != 0) {
                    return Ok(Some(Outcome::Value(INVALID_ACQUIRE_PTR)));
                }
                if b != 0 {
                    self.mem.set(b, 0);
                }
                let Ok(module) = self.mem.string(a) else {
                    return Ok(Some(Outcome::Value(INVALID_NAME)));
                };
                let module = key(&module);
                if module.is_empty() {
                    return Ok(Some(Outcome::Value(EMPTY_NAME)));
                }
                let known = self.own(&module).is_some() || exports().contains_key(&*module);
                let used = &self.system.dynload.modules;
                let active = used.iter().any(|m| m.name == module && m.count > 0)
                    || self.resident(&module, imports);
                if !known || (!load && !active) {
                    return Ok(Some(Outcome::Value(NOT_FOUND)));
                }
                let mut calls = Vec::new();
                let i = if load {
                    self.acquire_module(&module, &mut calls)?
                } else {
                    self.module(&module)
                };
                if b != 0 {
                    self.mem.set(b, HANDLES + i as u32 * 16);
                }
                calls.reverse();
                return Ok(Some(self.run_calls(calls, 0)));
            }
            "OSDynLoad_Release" => {
                let mut calls = Vec::new();
                if let Some(i) = self.by_handle(a) {
                    self.release_module(i, &mut calls);
                }
                calls.reverse();
                return Ok(Some(self.run_calls(calls, 0)));
            }
            "OSDynLoad_FindExport" => {
                // The module, 1 for a variable, the name and the result.
                let symbol = self.mem.string(c).unwrap_or_default();
                let module = self.by_handle(a);
                let module = module.map(|i| self.system.dynload.modules[i].name.clone());
                let found = module.and_then(|m| self.find_export(&m, b == 1, &symbol, imports));
                if Memory::range(d, 4) {
                    self.mem.set(d, found.unwrap_or_default());
                }
                found.map_or(NOT_FOUND, |_| 0)
            }
            "OSDynLoad_SetAllocator" | "OSDynLoad_SetTLSAllocator" => {
                if a == 0 || b == 0 {
                    INVALID_ALLOCATOR
                } else {
                    let at = ALLOCATORS + if name.contains("TLS") { 8 } else { 0 };
                    self.mem.set(at, a);
                    self.mem.set(at + 4, b);
                    0
                }
            }
            "OSDynLoad_GetAllocator" | "OSDynLoad_GetTLSAllocator" => {
                let at = ALLOCATORS + if name.contains("TLS") { 8 } else { 0 };
                for (p, at) in [(a, at), (b, at + 4)] {
                    let v = self.mem.word(at);
                    if p != 0 {
                        self.mem.set(p, v);
                    }
                }
                0
            }
            "OSDynLoad_GetLoaderHeapStatistics" => {
                self.mem.fill(a, 0x18, 0).map_or(NOT_FOUND, |_| 0)
            }
            "OSDynLoad_GetModuleName" => {
                let name = match self.by_handle(a) {
                    Some(i) => self.system.dynload.modules[i].name.clone(),
                    None if a == u32::MAX => {
                        let name = title.executable().unwrap_or_default();
                        let end = name.rfind('.').unwrap_or(name.len());
                        name[..end].to_owned()
                    }
                    None => return Ok(Some(Outcome::Value(NOT_FOUND))),
                };
                if !Memory::range(c, 4) {
                    return Ok(Some(Outcome::Value(INVALID_NAME_PTR)));
                }
                let space = self.mem.word(c) as usize;
                self.mem.set(c, name.len() as u32 + 1);
                if name.len() < space && self.mem.put(b, &[name.as_bytes(), b"\0"].concat()).is_ok()
                {
                    0
                } else {
                    OUT_OF_MEMORY
                }
            }
            "OSDynLoad_AddNotifyCallback" if a == 0 => INVALID_NOTIFY,
            "OSDynLoad_AddNotifyCallback" => {
                let listeners = &mut self.system.dynload.listeners;
                if listeners.len() < LIMIT && !listeners.contains(&(a, b)) {
                    listeners.push((a, b));
                }
                0
            }
            "OSDynLoad_DelNotifyCallback" => {
                self.system.dynload.listeners.retain(|l| *l != (a, b));
                0
            }
            _ => return Ok(None),
        };
        Ok(Some(Outcome::Value(result)))
    }

    /// Counts a reference. The functions to call for it are added to `calls`.
    fn acquire_module(
        &mut self,
        name: &str,
        calls: &mut Vec<(u32, [u32; 4])>,
    ) -> Result<usize, String> {
        let i = self.module(name);
        let used = &mut self.system.dynload.modules[i];
        used.count = used.count.saturating_add(1);
        let first = used.count == 1;
        let stale = used.stale;
        let Some(module) = self.own(name).filter(|m| m.optional && first) else {
            return Ok(i);
        };
        let module = module.clone();
        for other in &module.needs {
            if self.own(other).is_some_and(|m| m.optional) {
                self.acquire_module(other, calls)?;
            }
        }
        if stale {
            for (at, data) in module.data.iter() {
                self.mem.put(*at, data)?;
            }
        }
        self.system.dynload.modules[i].stale = true;
        self.announce(i, &module, true, calls);
        Ok(i)
    }
    fn release_module(&mut self, i: usize, calls: &mut Vec<(u32, [u32; 4])>) {
        let used = &mut self.system.dynload.modules[i];
        let last = used.count == 1;
        used.count = used.count.saturating_sub(1);
        let name = used.name.clone();
        let Some(module) = self.own(&name).filter(|m| m.optional && last) else {
            return;
        };
        let module = module.clone();
        self.announce(i, &module, false, calls);
        for other in &module.needs {
            if self.own(other).is_some_and(|m| m.optional) {
                let i = self.module(other);
                self.release_module(i, calls);
            }
        }
    }
    /// The calls for a start (reason 1) or an end (reason 2) of an own library.
    fn announce(
        &mut self,
        i: usize,
        module: &Module,
        start: bool,
        calls: &mut Vec<(u32, [u32; 4])>,
    ) {
        let handle = HANDLES + i as u32 * 16;
        if module.entry != 0 {
            calls.push((module.entry, [handle, if start { 1 } else { 2 }, 0, 0]));
        }
        if self.system.dynload.listeners.is_empty() {
            return;
        }
        // OSDynLoad_NotifyData with the name behind it.
        let mut info = self.system.dynload.modules[i].info;
        if info == 0 {
            info = self.keep(0x28 + module.name.len() as u32 + 1);
            self.system.dynload.modules[i].info = info;
        }
        let words = [
            info + 0x28,
            module.code.0,
            0,
            module.code.1,
            module.data.first().map_or(0, |d| d.0),
            0,
            module.data.iter().map(|d| d.1.len() as u32).sum(),
        ];
        if info == 0 || self.mem.fill(info, 0x28, 0).is_err() {
            return;
        }
        for (n, v) in words.into_iter().enumerate() {
            self.mem.set(info + n as u32 * 4, v);
        }
        let _ = self
            .mem
            .put(info + 0x28, &[module.name.as_bytes(), b"\0"].concat());
        for (function, context) in &self.system.dynload.listeners {
            calls.push((*function, [handle, *context, start.into(), info]));
        }
    }
    /// Calls these functions one after the other, the last one first.
    pub(super) fn run_calls(&mut self, mut rest: Vec<(u32, [u32; 4])>, value: u32) -> Outcome {
        match rest.pop() {
            Some((function, args)) => self.call_then(function, &args, Then::Calls { rest, value }),
            None => Outcome::Value(value),
        }
    }

    fn find_export(
        &mut self,
        module: &str,
        variable: bool,
        symbol: &str,
        imports: &Imports,
    ) -> Option<u32> {
        if let Some(own) = self.own(module) {
            let exports = &own.exports;
            let list = if variable {
                &exports.data
            } else {
                &exports.functions
            };
            return list.get(symbol).copied();
        }
        if variable {
            return self.find_variable(module, symbol, imports);
        }
        // The C++ names of these two modules end with their parameters.
        let symbol = match symbol.split_once("__3RplF") {
            Some((base, _)) if matches!(module, "erreula" | "swkbd") => base,
            _ => symbol,
        };
        self.find_function(module, symbol, imports)
    }
    fn find_function(&mut self, module: &str, symbol: &str, imports: &Imports) -> Option<u32> {
        let mut linked = imports.iter();
        if let Some((pc, _)) = linked.find(|(_, (m, n))| n == symbol && key(m) == module) {
            return Some(*pc);
        }
        let name = *exports().get(module)?.get(symbol)?;
        let entry = (module.to_owned(), name.to_owned());
        let traps = &mut self.system.dynload.traps;
        let i = match traps.iter().position(|t| *t == entry) {
            Some(i) => i,
            None if traps.len() >= LIMIT * 4 => return None,
            None => {
                traps.push(entry);
                traps.len() - 1
            }
        };
        let pc = TRAPS + i as u32 * 4;
        self.mem.set(pc, (imports.len() + i) as u32 + 1);
        Some(pc)
    }
    fn find_variable(&mut self, module: &str, symbol: &str, imports: &Imports) -> Option<u32> {
        let mut linked = self.libraries.variables.iter();
        if let Some((at, ..)) = linked.find(|(_, m, n)| n == symbol && key(m) == module) {
            return Some(*at);
        }
        if module != "coreinit" || !POINTERS.contains(&symbol) {
            return None;
        }
        let variables = &mut self.system.dynload.variables;
        if let Some(i) = variables.iter().position(|v| v == symbol) {
            return Some(VARIABLES + i as u32 * 4);
        }
        variables.push(symbol.to_owned());
        let at = VARIABLES + (variables.len() as u32 - 1) * 4;
        let pc = self.find_function(module, symbol, imports)?;
        self.mem.set(at, pc);
        Some(at)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::{hle, sample};
    use super::*;
    use crate::wiiu::rpx::tests::{DATA, DATA_AT, Program, TEXT, TEXT_AT};

    const P: u32 = 0x1100_0000;
    const NAME: u32 = P + 0x100;

    fn text(app: &mut WiiU, at: u32, s: &str) -> u32 {
        let s = [s.as_bytes(), b"\0"].concat();
        app.process.mem.put(at, &s).unwrap();
        at
    }
    fn acquire(app: &mut WiiU, name: &str) -> (u32, u32) {
        let name = text(app, NAME, name);
        let result = hle(app, "OSDynLoad_Acquire", &[name, P]);
        (result, app.process.mem.word(P))
    }
    fn find(app: &mut WiiU, handle: u32, kind: u32, name: &str) -> (u32, u32) {
        let name = text(app, NAME, name);
        let result = hle(app, "OSDynLoad_FindExport", &[handle, kind, name, P]);
        (result, app.process.mem.word(P))
    }

    /// Every function in the list has to do something.
    #[test]
    fn all_listed_functions_exist() {
        let mut unknown = Vec::new();
        for (module, names) in exports() {
            let mut app = sample();
            for name in names {
                let s = &mut app.process;
                let (pc, sp) = (s.cpu.pc, s.cpu.gpr[1]);
                s.cpu.gpr[3..11].fill(0);
                s.cpu.lr = pc;
                if let Err(error) = s.call(name, &app.content, &app.imports)
                    && error.contains("implemented")
                {
                    unknown.push(format!("{module}.{name}: {error}"));
                }
                if name.starts_with("OS") {
                    app = sample();
                }
                app.process.cpu.pc = pc;
                app.process.cpu.gpr[1] = sp;
                app.process.mem.fault = None;
            }
        }
        assert!(unknown.is_empty(), "{unknown:#?}");
    }

    #[test]
    fn system_functions_are_found_by_name() {
        let mut app = sample();
        assert_eq!(acquire(&mut app, "none.rpl"), (NOT_FOUND, 0));
        assert_eq!(acquire(&mut app, ""), (EMPTY_NAME, 0));
        assert_eq!(
            hle(&mut app, "OSDynLoad_Acquire", &[0, P]),
            INVALID_NAME_PTR
        );
        assert_eq!(
            hle(&mut app, "OSDynLoad_Acquire", &[NAME, 0]),
            INVALID_ACQUIRE_PTR
        );
        let name = text(&mut app, NAME, "nn_act");
        assert_eq!(
            hle(&mut app, "OSDynLoad_IsModuleLoaded", &[name, P]),
            NOT_FOUND
        );
        let (result, act) = acquire(&mut app, "nn_act.rpl");
        assert_eq!(result, 0);
        assert_eq!(acquire(&mut app, "NN_ACT"), (0, act));
        let name = text(&mut app, NAME, "nn_act");
        assert_eq!(hle(&mut app, "OSDynLoad_IsModuleLoaded", &[name, P]), 0);
        assert_eq!(app.process.mem.word(P), act);

        let (_, core) = acquire(&mut app, "coreinit");
        assert_ne!(core, act);
        assert_eq!(find(&mut app, act, 0, "OSGetCoreId"), (NOT_FOUND, 0));
        assert_eq!(find(&mut app, core, 1, "OSGetCoreId"), (NOT_FOUND, 0));
        assert_eq!(find(&mut app, 77, 0, "OSGetCoreId"), (NOT_FOUND, 0));
        let (result, pc) = find(&mut app, core, 0, "OSGetCoreId");
        assert_eq!(result, 0);
        assert_eq!(find(&mut app, core, 0, "OSGetCoreId"), (0, pc));
        // The variable has the address of the function that a call through it reaches.
        let (result, at) = find(&mut app, core, 1, "MEMAllocFromDefaultHeap");
        assert_eq!(result, 0);
        let state = app.save_state().unwrap();
        app.load_state(&state).unwrap();
        for (target, args, result) in [
            (pc, [0, 0], 1),
            (app.process.mem.word(at), [64, 0], 0x1100_0000),
        ] {
            let back = app.pc();
            let s = &mut app.process;
            s.cpu.gpr[3..5].copy_from_slice(&args);
            (s.cpu.pc, s.cpu.lr) = (target, back);
            app.step().unwrap();
            let value = app.process.cpu.gpr[3];
            assert_eq!(
                (app.pc(), value & 0xffff_0000),
                (back, result & 0xffff_0000)
            );
            assert_eq!(value & 0xffff == 1, result == 1);
        }
        let size = P + 8;
        app.process.mem.set(size, 4);
        assert_eq!(
            hle(&mut app, "OSDynLoad_GetModuleName", &[act, NAME, size]),
            OUT_OF_MEMORY
        );
        assert_eq!(app.process.mem.word(size), 7);
        assert_eq!(
            hle(&mut app, "OSDynLoad_GetModuleName", &[act, NAME, size]),
            0
        );
        assert_eq!(app.process.mem.string(NAME).unwrap(), "nn_act");
    }

    /// A library with a counter. The entry point adds `reason` to it and `Get` returns it.
    fn counter() -> Vec<u8> {
        let code = [
            0x3ca0_0000, // lis r5, counter@ha
            0x80c5_0000, // lwz r6, counter@l(r5)
            0x7cc6_2214, // add r6, r6, r4
            0x90c5_0000, // stw r6, counter@l(r5)
            0x4e80_0020, // blr
            0x3ca0_0000,
            0x8065_0000, // lwz r3, counter@l(r5)
            0x4e80_0020,
        ];
        let mut p = Program::new(&code, &[100, 0, 0, 0]);
        let value = p.symbol("", DATA, DATA_AT as u16);
        for (at, kind) in [(2, 6), (6, 4), (14, 4), (22, 6), (26, 4)] {
            p.text_rela(at, value, kind, 0);
        }
        let get = p.symbol("", TEXT + 20, TEXT_AT as u16);
        p.export("Get", get, false);
        p.export("Counter", value, true);
        p.build()
    }

    #[test]
    fn own_libraries_start_when_they_are_acquired() {
        let dir = std::env::temp_dir().join(format!("gcxu-dynload-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("code")).unwrap();
        let program = Program::new(&[0x4800_0000, 0x4e80_0020], &[0; 4]).build();
        std::fs::write(dir.join("code/app.rpx"), program).unwrap();
        std::fs::write(dir.join("code/Extra.rpl"), counter()).unwrap();
        std::fs::write(dir.join("code/broken.rpl"), b"no library").unwrap();
        let app = WiiU::open(&dir);
        let mut other = WiiU::open(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let mut app = app.unwrap();
        // The program itself spins.
        for _ in 0..4 {
            app.step().unwrap();
        }
        let run = |app: &mut WiiU, limit: usize| {
            for _ in 0..limit {
                if app.pc() == TEXT {
                    return;
                }
                app.step().unwrap();
            }
            panic!("{:08x}", app.pc());
        };
        assert_eq!(acquire(&mut app, "broken").0, NOT_FOUND);
        let name = text(&mut app, NAME, "extra");
        assert_eq!(
            hle(&mut app, "OSDynLoad_IsModuleLoaded", &[name, P]),
            NOT_FOUND
        );
        // Another function of the title listens and adds 1 as well.
        let mut counts = Vec::new();
        let mut handle = 0;
        for _ in 0..2 {
            for _ in 0..2 {
                handle = acquire(&mut app, "extra.rpl").1;
                run(&mut app, 20);
                assert_eq!(app.process.cpu.gpr[3], 0);
            }
            let (result, get) = find(&mut app, handle, 0, "Get");
            assert_eq!(result, 0);
            let (result, counter) = find(&mut app, handle, 1, "Counter");
            assert_eq!(result, 0);
            let back = app.pc();
            (app.process.cpu.pc, app.process.cpu.lr) = (get, back);
            run(&mut app, 20);
            counts.push(app.process.cpu.gpr[3]);
            assert_eq!(app.process.mem.word(counter), app.process.cpu.gpr[3]);
            for _ in 0..2 {
                hle(&mut app, "OSDynLoad_Release", &[handle]);
                run(&mut app, 20);
            }
            counts.push(app.process.mem.word(counter));
        }
        assert_eq!(counts, [101, 103, 101, 103]);

        // The state knows that the library runs.
        acquire(&mut app, "extra");
        run(&mut app, 20);
        let state = app.save_state().unwrap();
        other.load_state(&state).unwrap();
        assert_eq!(acquire(&mut other, "extra"), (0, handle));
        assert_eq!(other.pc(), TEXT);
        assert_eq!(find(&mut other, handle, 1, "Counter").0, 0);

        // Callbacks hear of the end: the function is the entry point, which adds the
        // second argument, 40.
        let entry = other.process.libraries.modules[0].entry;
        assert_eq!(
            hle(&mut other, "OSDynLoad_AddNotifyCallback", &[entry, 40]),
            0
        );
        for _ in 0..2 {
            hle(&mut other, "OSDynLoad_Release", &[handle]);
            run(&mut other, 40);
        }
        let (_, at) = find(&mut other, handle, 1, "Counter");
        assert_eq!(other.process.mem.word(at), 101 + 2 + 40);
        // Another start and end need no more memory.
        let store = |app: &WiiU| app.process.system.store.as_ref().unwrap().live.len();
        let before = store(&other);
        for name in ["OSDynLoad_Acquire", "OSDynLoad_Release"] {
            let name_at = text(&mut other, NAME, "extra");
            let first = if name.ends_with("Release") {
                handle
            } else {
                name_at
            };
            hle(&mut other, name, &[first, P]);
            run(&mut other, 40);
        }
        assert_eq!(store(&other), before);
    }
}
