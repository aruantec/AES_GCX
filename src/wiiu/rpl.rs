//! Links the libraries that come with an application.
//!
//! An RPL file next to the executable provides the imports that carry its name.
//! Everything else belongs to a system library and stays an import of the image.
//! Libraries in the folder that nothing imports are linked as well, for an application
//! that loads them at run time. If one of them is damaged it is left out, and what it
//! does not find in another library fails when it is used.
//! Entry points: `rpl_entry(module, reason)` with reason 1 after loading, from the
//! public homebrew header
//! https://github.com/devkitPro/wut/blob/master/include/coreinit/dynload.h

use super::content::Title;
use super::rpx::{self, Exports, Image};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const FILE_LIMIT: u64 = 256 << 20;

/// Loads the libraries `image` needs from the code directory and links them to it.
pub(super) fn link(image: &mut Image, title: &Title) -> Result<(), String> {
    let files = library_files(title)?;
    let all: Vec<_> = files.keys().cloned().collect();
    link_with(image, &all, |name| {
        files
            .get(name)
            .map(|file| title.read_all(&format!("code/{file}"), FILE_LIMIT))
            .transpose()
    })
}

/// A library of the title.
#[derive(Clone, Debug)]
pub(super) struct Module {
    pub name: String,
    pub entry: u32,
    pub exports: Exports,
    /// Modules it imports from.
    pub needs: Vec<String>,
    /// Nothing imports it. It starts when it is loaded.
    pub optional: bool,
    /// Address and size of its code.
    pub code: (u32, u32),
    /// Its variables before the start, if it is optional.
    pub data: std::sync::Arc<Vec<(u32, Vec<u8>)>>,
}
/// What the title has besides the program, for calls that look something up.
#[derive(Default)]
pub(super) struct Libraries {
    pub modules: Vec<Module>,
    /// Address, module and name of imported system variables.
    pub variables: Vec<(u32, String, String)>,
}

/// Library files in the code directory by module name. Names in a program are only
/// compared with this list, never used as a path.
fn library_files(title: &Title) -> Result<BTreeMap<String, String>, String> {
    let list = title
        .list("code")
        .ok_or("Cannot read the Wii U code folder")?;
    let library = |(file, info): (String, super::content::Info)| {
        let (name, extension) = file.rsplit_once('.')?;
        (!info.dir && extension.eq_ignore_ascii_case("rpl")).then(|| (key(name), file.clone()))
    };
    Ok(list.into_iter().filter_map(library).collect())
}

fn key(module: &str) -> String {
    module.to_ascii_lowercase()
}

/// Modules an image imports from, in the order of their first use.
fn needs(image: &Image) -> Vec<String> {
    let mut seen = BTreeSet::new();
    image
        .imports
        .iter()
        .chain(&image.data_imports)
        .map(|(_, module, _)| key(module))
        .filter(|module| seen.insert(module.clone()))
        .collect()
}

struct Library {
    entry: u32,
    exports: Exports,
    needs: Vec<String>,
    /// Its part of the sections of the image.
    sections: std::ops::Range<usize>,
}

/// Links what `image` needs and then the rest of `all`.
fn link_with(
    image: &mut Image,
    all: &[String],
    find: impl Fn(&str) -> Result<Option<Vec<u8>>, String>,
) -> Result<(), String> {
    let roots = needs(image);
    let mut libraries: BTreeMap<String, Library> = BTreeMap::new();
    let mut system = BTreeSet::new();
    let mut open = VecDeque::from(roots.clone());
    let mut more = all.iter();
    // Traps and variables of the libraries that have to work.
    let mut needed: Option<BTreeSet<u32>> = None;
    loop {
        let Some(name) = open.pop_front() else {
            needed.get_or_insert_with(|| {
                let traps = image.imports.iter().map(|i| i.0);
                traps
                    .chain(image.data_imports.iter().map(|i| i.0))
                    .collect()
            });
            match more.next() {
                Some(name) => open.push_back(name.clone()),
                None => break,
            }
            continue;
        };
        if libraries.contains_key(&name) || system.contains(&name) {
            continue;
        }
        let failed = |e| format!("Library {name}: {e}");
        let loaded = find(&name).and_then(|bytes| {
            let library = |bytes: Vec<u8>| rpx::load_library(&bytes, image);
            bytes.map(library).transpose()
        });
        let (library, exports) = match loaded.map_err(failed) {
            Ok(Some(loaded)) => loaded,
            Err(e) if needed.is_none() => return Err(e),
            _ => {
                system.insert(name);
                continue;
            }
        };
        let needs = needs(&library);
        open.extend(needs.iter().cloned());
        let entry = library.entry;
        let first = image.sections.len();
        image.append(library);
        libraries.insert(
            name,
            Library {
                entry,
                exports,
                needs,
                sections: first..image.sections.len(),
            },
        );
    }
    let needed = needed.unwrap_or_default();

    // Every library is in place now, so they may also refer to each other.
    let missing = |module: &str, name: &str| format!("Library {module} does not export {name}");
    for (trap, module, name) in std::mem::take(&mut image.imports) {
        match libraries.get(&key(&module)) {
            Some(library) => match library.exports.functions.get(&name) {
                Some(target) => match image.redirect_function(trap, *target) {
                    Err(e) if needed.contains(&trap) => return Err(e),
                    // It may be too far away from a library that nobody needs.
                    Err(_) => image.imports.push((trap, module, name)),
                    Ok(()) => {}
                },
                None if needed.contains(&trap) => return Err(missing(&module, &name)),
                None => image.imports.push((trap, module, name)),
            },
            None => image.imports.push((trap, module, name)),
        }
    }
    // A system variable exists once, however many modules import it.
    let mut shared = BTreeMap::new();
    for (slot, module, name) in std::mem::take(&mut image.data_imports) {
        match libraries.get(&key(&module)) {
            Some(library) => match library.exports.data.get(&name) {
                Some(target) => image.redirect_data(slot, *target)?,
                None if needed.contains(&slot) => return Err(missing(&module, &name)),
                None => image.data_imports.push((slot, module, name)),
            },
            None => {
                let first = *shared.entry((key(&module), name.clone())).or_insert(slot);
                if first == slot {
                    image.data_imports.push((slot, module, name));
                } else {
                    image.redirect_data(slot, first)?;
                }
            }
        }
    }

    let mut started = BTreeSet::new();
    for name in &roots {
        start(name, &libraries, &mut started, &mut image.libraries);
    }
    for (name, library) in libraries {
        let sections = &image.sections[library.sections];
        let (code, data): (Vec<_>, Vec<_>) = sections
            .iter()
            .partition(|s| u64::from(s.0) < rpx::DATA_START);
        let optional = !started.contains(&name);
        let start = code.iter().map(|s| s.0).min().unwrap_or_default();
        let end = code.iter().map(|s| s.0 + s.1.len() as u32).max();
        image.modules.push(Module {
            name,
            entry: library.entry,
            exports: library.exports,
            needs: library.needs,
            optional,
            code: (start, end.unwrap_or_default() - start),
            data: std::sync::Arc::new(if optional {
                data.into_iter().cloned().collect()
            } else {
                Vec::new()
            }),
        });
    }
    Ok(())
}

/// Lists a library after the ones it needs. In a cycle the first one met waits.
fn start(
    name: &str,
    libraries: &BTreeMap<String, Library>,
    started: &mut BTreeSet<String>,
    order: &mut Vec<(String, u32)>,
) {
    let Some(library) = libraries.get(name) else {
        return;
    };
    if !started.insert(name.to_owned()) {
        return;
    }
    for other in &library.needs {
        start(other, libraries, started, order);
    }
    order.push((name.to_owned(), library.entry));
}

#[cfg(test)]
mod tests {
    use super::*;
    use rpx::tests::{
        BL, DATA, DATA_AT, FUNCTIONS_AT, Program, TEXT, TEXT_AT, VARIABLES_AT, branch_target, word,
    };

    const ADDR16_LO: u8 = 4;
    const ADDR16_HA: u8 = 6;
    const REL24: u8 = 10;

    /// Calls `function` and loads the address of `variable` + 4, both imported.
    fn caller(modules: [&str; 2], function: &str, variable: &str) -> Program {
        let mut p = Program::new(&[BL, 0x3c60_0000, 0x3863_0000, 0x6000_0000], &[0; 4]);
        p.imports_from(modules[0], modules[1]);
        let function = p.symbol(function, 0xc000_2008, FUNCTIONS_AT as u16);
        let variable = p.symbol(variable, 0xc000_3008, VARIABLES_AT as u16);
        p.text_rela(0, function, REL24, 0);
        p.text_rela(6, variable, ADDR16_HA, 4);
        p.text_rela(10, variable, ADDR16_LO, 4);
        p.data_rela(0, function, 0);
        p.data_rela(4, variable, 8);
        p
    }

    /// Adds the exports `Run` at text + 12 and `Value` at data + 8.
    fn exporting(mut p: Program) -> Vec<u8> {
        let run = p.symbol("", TEXT + 12, TEXT_AT as u16);
        let value = p.symbol("", DATA + 8, DATA_AT as u16);
        p.export("Run", run, false);
        p.export("Value", value, true);
        p.build()
    }

    fn link_files(program: Program, files: &[(&str, Vec<u8>)]) -> Result<Image, String> {
        let mut image = rpx::load(&program.build()).unwrap();
        let all: Vec<_> = files.iter().map(|f| f.0.to_owned()).collect();
        link_with(&mut image, &all, |name| {
            Ok(files.iter().find(|f| f.0 == name).map(|f| f.1.clone()))
        })?;
        Ok(image)
    }

    fn loaded_address(image: &Image, at: u32) -> u32 {
        let low = word(image, at + 4) as u16 as i16;
        (word(image, at) << 16).wrapping_add_signed(low.into())
    }

    #[test]
    fn connects_functions_and_variables() {
        let library = exporting(caller(["coreinit", "coreinit"], "Alloc", "Heap"));
        let program = caller(["Movie.rpl", "Movie"], "Run", "Value");
        let image = link_files(program, &[("movie", library)]).unwrap();
        let (_, entry) = image.libraries[0];
        assert_eq!(image.libraries, [("movie".to_string(), entry)]);
        assert!(entry > TEXT && entry < DATA);

        // The call and the function pointer go through the former trap.
        let trap = branch_target(&image, TEXT);
        assert_eq!(word(&image, DATA), trap);
        assert_eq!(branch_target(&image, trap), entry + 12);
        assert_eq!(word(&image, trap) & 1, 0, "the link register must survive");

        // The variable is the one inside the library.
        let value = word(&image, DATA + 4) - 8;
        assert_eq!(loaded_address(&image, TEXT + 4), value + 4);
        assert!(value > DATA + 0x1030 && value % 0x1000 == 8);

        // Imports of the library from the system remain.
        let system = |addr, name: &str| (addr, "coreinit".to_string(), name.to_string());
        let trap = branch_target(&image, entry);
        assert_eq!(image.imports, [system(trap, "Alloc")]);
        assert_eq!(word(&image, trap), 0);
        let heap = loaded_address(&image, entry + 4) - 4;
        assert_eq!(image.data_imports, [system(heap, "Heap")]);

        let mut ranges: Vec<_> = image
            .sections
            .iter()
            .map(|(addr, data)| (*addr, *addr + data.len() as u32))
            .collect();
        ranges.sort_unstable();
        assert!(ranges.windows(2).all(|r| r[0].1 <= r[1].0), "{ranges:x?}");
    }

    #[test]
    fn links_libraries_to_each_other() {
        // The program needs a, a needs b, b needs a.
        let a = exporting(caller(["b", "b"], "Run", "Value"));
        let b = exporting(caller(["a", "a"], "Run", "Value"));
        let program = caller(["a", "a"], "Run", "Value");
        let image = link_files(program, &[("a", a), ("b", b)]).unwrap();
        assert!(image.imports.is_empty() && image.data_imports.is_empty());
        let [(first, b), (second, a)] = &image.libraries[..] else {
            panic!("{:?}", image.libraries);
        };
        assert_eq!((first.as_str(), second.as_str()), ("b", "a"));
        for (from, to) in [(TEXT, *a), (*a, *b), (*b, *a)] {
            let trap = branch_target(&image, from);
            assert_eq!(branch_target(&image, trap), to + 12);
        }
    }

    #[test]
    fn modules_share_system_variables() {
        let library = exporting(caller(["coreinit", "coreinit"], "Alloc", "Heap"));
        let program = caller(["a", "coreinit"], "Run", "Heap");
        let image = link_files(program, &[("a", library)]).unwrap();
        let [(slot, _, name)] = &image.data_imports[..] else {
            panic!("{:?}", image.data_imports);
        };
        assert_eq!(name, "Heap");
        let (_, entry) = image.libraries[0];
        assert_eq!(loaded_address(&image, TEXT + 4), slot + 4);
        assert_eq!(loaded_address(&image, entry + 4), slot + 4);
    }

    #[test]
    fn leaves_system_libraries_alone() {
        let program = || caller(["gx2", "coreinit"], "Run", "Value");
        let before = rpx::load(&program().build()).unwrap();
        let after = link_files(program(), &[]).unwrap();
        assert_eq!(before.sections, after.sections);
        assert_eq!(before.imports, after.imports);
        assert_eq!(before.data_imports, after.data_imports);
        assert!(after.libraries.is_empty());
    }

    #[test]
    fn reports_missing_exports_and_bad_files() {
        let library = || exporting(Program::new(&[BL; 4], &[0; 4]));
        for (function, variable) in [("Other", "Value"), ("Run", "Other"), ("Value", "Value")] {
            let program = caller(["a", "a"], function, variable);
            let error = link_files(program, &[("a", library())]).unwrap_err();
            assert!(error.contains("a does not export"), "{error}");
        }
        let program = caller(["a", "a"], "Run", "Value");
        let error = link_files(program, &[("a", vec![0; 64])]).unwrap_err();
        assert!(error.starts_with("Library a: "), "{error}");
    }

    #[test]
    fn a_library_nobody_needs_cannot_stop_the_title() {
        let library = || exporting(Program::new(&[BL; 4], &[0; 4]));
        // The code of b is larger than the range of a branch, and c is behind it.
        let far = exporting(Program::new(&vec![BL; 9 << 20], &[0; 4]));
        let last = || exporting(caller(["a", "a"], "Run", "Value"));
        let program = |module| caller([module, module], "Run", "Value");
        let files = [("a", library()), ("b", far), ("c", last())];
        let image = link_files(program("a"), &files).unwrap();
        let open: Vec<_> = image.imports.iter().map(|i| (&*i.1, &*i.2)).collect();
        assert_eq!(open, [("a", "Run")]);
        assert_eq!(image.modules.iter().filter(|m| m.optional).count(), 2);
        // Without the large one between them the two are connected.
        let image = link_files(program("a"), &[("a", library()), ("c", last())]).unwrap();
        assert!(image.imports.is_empty());
    }

    #[test]
    fn finds_library_files_by_name() {
        let dir = std::env::temp_dir().join(format!("gcx-rpl-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("folder.rpl")).unwrap();
        let library = exporting(Program::new(&[BL; 4], &[0; 4]));
        std::fs::write(dir.join("Movie.RPL"), &library).unwrap();
        std::fs::write(dir.join("notes.txt"), b"").unwrap();
        let title = Title::open(&dir, &[]).unwrap();
        let files = library_files(&title);
        let mut image = rpx::load(&caller(["movie", "movie"], "Run", "Value").build()).unwrap();
        let linked = link(&mut image, &title);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(files.unwrap().into_keys().collect::<Vec<_>>(), ["movie"]);
        linked.unwrap();
        assert_eq!(image.libraries.len(), 1);
        assert!(link(&mut image, &title).is_err());
    }

    /// GCX_WIIU_RPX lists executables, separated like PATH. They are only read.
    #[test]
    #[ignore = "set GCX_WIIU_RPX to extracted RPX files"]
    fn links_owner_libraries() {
        let list = std::env::var_os("GCX_WIIU_RPX").expect("GCX_WIIU_RPX required");
        for path in std::env::split_paths(&list) {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let mut image = rpx::load(&std::fs::read(&path).unwrap()).unwrap();
            let (functions, variables) = (image.imports.clone(), image.data_imports.clone());
            let started = std::time::Instant::now();
            link(&mut image, &Title::open(&path, &[]).unwrap())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            println!(
                "{name}: {:x?}, {:.0?}, imports {} to {}, variables {} to {}",
                image.libraries,
                started.elapsed(),
                functions.len(),
                image.imports.len(),
                variables.len(),
                image.data_imports.len()
            );
            // Traps are either still imports or lead into a library.
            let open: BTreeSet<_> = image.imports.iter().map(|i| i.0).collect();
            for (trap, ..) in functions {
                if open.contains(&trap) {
                    assert_eq!(word(&image, trap), 0);
                } else {
                    word(&image, branch_target(&image, trap));
                }
            }
            println!("  {}", needs(&image).join(" "));
        }
    }
}
