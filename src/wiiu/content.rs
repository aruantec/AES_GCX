//! The files of a title: code, content and meta, from an extracted folder or from an
//! encrypted disc image or package. Everything is read-only.
//!
//! Names use `/`, are relative to the title (`content/a/b.bin`) and do not
//! distinguish the case of ASCII letters.
use super::disc::{self, Volume};
use super::mii;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Info {
    pub dir: bool,
    pub size: u64,
}

/// An open file. Only the title that opened it can read it.
pub(super) enum File {
    Host(Arc<fs::File>, PathBuf),
    Volume(u32),
    /// Shared data of the console.
    Shared(Arc<[u8]>),
}

/// Reads a part of a file completely.
pub(super) type Job = Box<dyn FnOnce() -> Result<Vec<u8>, String> + Send>;

/// The files of the title and the Mii data of the console.
pub(super) struct Title(Source, mii::Files);
enum Source {
    /// Directories of code, content and meta.
    Folder([PathBuf; 3]),
    Volume(Arc<Volume>),
}

const PARTS: [&str; 3] = ["code", "content", "meta"];

fn has_extension(path: &Path, wanted: &str) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(wanted))
}

/// Resolves `.` and `..` without looking at the host. None if the name leaves its root
/// or could mean something else to the host.
pub(super) fn clean(path: &str) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            _ if part.contains(['\\', ':', '\0']) || part.len() > 255 => return None,
            _ => parts.push(part),
        }
    }
    Some(parts.join("/"))
}

impl Title {
    fn new(source: Source) -> Self {
        Self(source, mii::Files::default())
    }
    /// Uses the Mii data of a folder instead of the empty data of the core.
    pub fn set_mii(&mut self, dir: &Path) {
        self.1 = mii::Files::from(dir);
    }

    /// Opens a title folder, its code folder, an RPX file, a disc image or an encrypted
    /// package. `keys` is the text or the raw key of the owner and only used for the
    /// last two.
    pub fn open(path: &Path, keys: &[u8]) -> Result<Self, String> {
        let folder = |code: &Path| {
            let parent = code.parent().unwrap_or(code);
            let [_, content, meta] = PARTS.map(|p| parent.join(p));
            Ok(Self::new(Source::Folder([code.to_owned(), content, meta])))
        };
        if path.is_file() {
            if has_extension(path, "rpx") {
                return folder(path.parent().ok_or("Missing Wii U code directory")?);
            }
            return Ok(Self::new(Source::Volume(Arc::new(disc::open_image(
                path, keys,
            )?))));
        }
        if path.is_dir() {
            if path.join("code").is_dir() {
                return folder(&path.join("code"));
            }
            if path.join("title.tmd").is_file() {
                return Ok(Self::new(Source::Volume(Arc::new(disc::open_package(
                    path, keys,
                )?))));
            }
            let split = path.join("game_part1.wud");
            if split.is_file() {
                return Ok(Self::new(Source::Volume(Arc::new(disc::open_image(
                    &split, keys,
                )?))));
            }
            return folder(path);
        }
        Err("The Wii U title does not exist".into())
    }

    /// The same title for another thread, if it is a folder.
    pub fn folder(&self) -> Option<Self> {
        match &self.0 {
            Source::Folder(dirs) => Some(Self::new(Source::Folder(dirs.clone()))),
            Source::Volume(_) => None,
        }
    }

    /// The path of a file below its canonical directory. Links that lead out of it are
    /// refused.
    pub fn host(&self, path: &str) -> Option<PathBuf> {
        let Source::Folder(dirs) = &self.0 else {
            return None;
        };
        let path = clean(path)?;
        let (part, rest) = path.split_once('/').unwrap_or((&path, ""));
        let i = PARTS.iter().position(|p| p.eq_ignore_ascii_case(part))?;
        let root = dirs[i].canonicalize().ok()?;
        if rest.is_empty() {
            return Some(root);
        }
        let found = match root.join(rest).canonicalize() {
            Ok(found) => found,
            #[cfg(windows)]
            Err(_) => return None,
            #[cfg(not(windows))]
            Err(_) => any_case(&root, rest)?.canonicalize().ok()?,
        };
        found.starts_with(&root).then_some(found)
    }

    pub fn info(&self, path: &str) -> Option<Info> {
        if let Some(data) = self.1.find(path) {
            return Some(Info {
                dir: false,
                size: data.len() as u64,
            });
        }
        match &self.0 {
            Source::Folder(_) => {
                let meta = self.host(path)?.metadata().ok()?;
                Some(Info {
                    dir: meta.is_dir(),
                    size: if meta.is_dir() { 0 } else { meta.len() },
                })
            }
            Source::Volume(v) => v.info(v.find(&clean(path)?)?),
        }
    }

    /// Entries of a directory by name.
    pub fn list(&self, path: &str) -> Option<Vec<(String, Info)>> {
        let mut list = Vec::new();
        match &self.0 {
            Source::Folder(_) => {
                for item in self.host(path)?.read_dir().ok()?.flatten() {
                    let Ok(name) = item.file_name().into_string() else {
                        continue;
                    };
                    // Only links need another look.
                    let info = match item.metadata() {
                        Ok(m) if m.is_dir() || m.is_file() => Some(Info {
                            dir: m.is_dir(),
                            size: if m.is_dir() { 0 } else { m.len() },
                        }),
                        _ => self.info(&format!("{path}/{name}")),
                    };
                    if let Some(info) = info
                        && name.len() <= 255
                    {
                        list.push((name, info));
                    }
                }
            }
            Source::Volume(v) => {
                let dir = v.find(&clean(path)?)?;
                for &child in v.children(dir)? {
                    if let Some(info) = v.info(child) {
                        list.push((v.name(child).to_owned(), info));
                    }
                }
            }
        }
        list.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        Some(list)
    }

    pub fn open_file(&self, path: &str) -> Option<File> {
        if let Some(data) = self.1.find(path) {
            return Some(File::Shared(data));
        }
        match &self.0 {
            Source::Folder(_) => {
                let path = self.host(path)?;
                if !path.is_file() {
                    return None;
                }
                let file = fs::File::open(&path).ok()?;
                Some(File::Host(Arc::new(file), path))
            }
            Source::Volume(v) => {
                let node = v.find(&clean(path)?)?;
                (!v.info(node)?.dir).then_some(File::Volume(node))
            }
        }
    }

    pub fn size(&self, file: &File) -> Result<u64, String> {
        match (file, &self.0) {
            (File::Shared(data), _) => Ok(data.len() as u64),
            (File::Host(f, _), _) => Ok(f.metadata().map_err(|e| e.to_string())?.len()),
            (File::Volume(node), Source::Volume(v)) => Ok(v.info(*node).map_or(0, |i| i.size)),
            _ => Err("file of another title".into()),
        }
    }

    /// Fills `out` from `at` on, less at the end of the file.
    pub fn read(&self, file: &File, at: u64, out: &mut [u8]) -> Result<usize, String> {
        match (file, &self.0) {
            (File::Shared(data), _) => {
                let from = at.min(data.len() as u64) as usize;
                let n = (data.len() - from).min(out.len());
                out[..n].copy_from_slice(&data[from..from + n]);
                Ok(n)
            }
            (File::Host(f, _), _) => read_at(f, at, out).map_err(|e| e.to_string()),
            (File::Volume(node), Source::Volume(v)) => v.read(*node, at, out),
            _ => Err("file of another title".into()),
        }
    }

    /// The same read for another thread. None if the data is in memory already.
    pub fn job(&self, file: &File, at: u64, len: usize) -> Option<Job> {
        let read = move |read: &dyn Fn(&mut [u8]) -> Result<usize, String>| {
            let mut data = vec![0; len];
            match read(&mut data)? {
                n if n == len => Ok(data),
                n => Err(format!(
                    "a file of the title ends {} bytes too early",
                    len - n
                )),
            }
        };
        match (file, &self.0) {
            (File::Host(f, _), _) => {
                let f = f.clone();
                Some(Box::new(move || {
                    read(&|out| read_at(&f, at, out).map_err(|e| e.to_string()))
                }))
            }
            (File::Volume(node), Source::Volume(v)) => {
                let (v, node) = (v.clone(), *node);
                Some(Box::new(move || read(&|out| v.read(node, at, out))))
            }
            _ => None,
        }
    }

    pub fn read_all(&self, path: &str, limit: u64) -> Result<Vec<u8>, String> {
        let file = self.open_file(path).ok_or("file not found")?;
        let size = self.size(&file)?;
        if size > limit {
            return Err("file exceeds its size limit".into());
        }
        let mut data = vec![0; size as usize];
        let n = self.read(&file, 0, &mut data)?;
        data.truncate(n);
        Ok(data)
    }

    pub fn text(&self, path: &str) -> String {
        self.read_all(path, 4 << 20)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default()
    }

    /// Name of the only executable in the code directory.
    pub fn executable(&self) -> Result<String, String> {
        let list = self.list("code").unwrap_or_default();
        let mut found = list
            .into_iter()
            .filter(|(name, info)| !info.dir && has_extension(Path::new(name), "rpx"));
        match (found.next(), found.next()) {
            (Some((name, _)), None) => Ok(name),
            _ => Err("Wii U needs one code/*.rpx and its content folder".into()),
        }
    }

    /// True for a host directory inside this title.
    pub fn contains(&self, dir: &Path) -> bool {
        let Source::Folder(dirs) = &self.0 else {
            return false;
        };
        let Ok(dir) = dir.canonicalize() else {
            return false;
        };
        let root = dirs[0].parent().filter(|_| dirs[0].ends_with("code"));
        dirs.iter()
            .map(PathBuf::as_path)
            .chain(root)
            .filter_map(|d| d.canonicalize().ok())
            .any(|d| dir.starts_with(d))
    }
}

/// Finds a file whose name differs in the case of its letters.
#[cfg(not(windows))]
fn any_case(root: &Path, path: &str) -> Option<PathBuf> {
    let mut at = root.to_owned();
    for part in path.split('/') {
        let exact = at.join(part);
        at = if exact.exists() {
            exact
        } else {
            at.read_dir().ok()?.flatten().find_map(|e| {
                let name = e.file_name();
                name.to_str()?.eq_ignore_ascii_case(part).then(|| e.path())
            })?
        };
    }
    Some(at)
}

/// Reads at a position without moving a shared one.
pub(super) fn read_at(file: &fs::File, mut at: u64, mut out: &mut [u8]) -> std::io::Result<usize> {
    let mut done = 0;
    while !out.is_empty() {
        #[cfg(windows)]
        let result = std::os::windows::fs::FileExt::seek_read(file, out, at);
        #[cfg(unix)]
        let result = std::os::unix::fs::FileExt::read_at(file, out, at);
        match result {
            Ok(0) => break,
            Ok(n) => {
                done += n;
                at += n as u64;
                out = &mut out[n..];
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(done)
}

/// Text of the first element with this name, with the predefined entities replaced.
pub(super) fn element(xml: &str, name: &str) -> Option<String> {
    let open = format!("<{name}");
    let mut rest = xml;
    loop {
        rest = &rest[rest.find(&open)? + open.len()..];
        if rest.starts_with(|c: char| c == '>' || c.is_whitespace()) {
            break;
        }
    }
    let (head, body) = rest.split_once('>')?;
    if head.ends_with('/') {
        return Some(String::new());
    }
    let text = body.split_once('<')?.0.trim();
    Some(
        text.replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&apos;", "'")
            .replace("&amp;", "&"),
    )
}

/// Whether the element drc_use of a meta.xml says that a title needs the GamePad.
/// WiiUBrew ("Meta.xml") lists the element without its values. Of 13 titles the four that
/// cannot be played without the GamePad have 2, the others 1.
pub(super) fn needs_gamepad(meta: &str) -> bool {
    super::system::number(meta, "drc_use") == Some(2)
}

/// What a library of titles shows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TitleInfo {
    pub title_id: u64,
    /// The English name, or the first one the title has, in one line.
    pub name: String,
    /// 0 Japan, 1 USA, 2 Europe and so on, as in the system settings.
    pub region: u32,
    /// The icon as the TGA file of the title, empty without one.
    pub icon: Vec<u8>,
}

/// Describes a title without starting it. `keys` as in `WiiU::open_with_keys`.
pub fn title_info(path: &Path, keys: &[u8]) -> Result<TitleInfo, String> {
    let title = Title::open(path, keys)?;
    title.executable()?;
    let meta = title.text("meta/meta.xml");
    let mut name = String::new();
    for language in [
        "en", "ja", "fr", "de", "it", "es", "zhs", "ko", "nl", "pt", "ru", "zht",
    ] {
        let text = element(&meta, &format!("longname_{language}")).unwrap_or_default();
        name = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if !name.is_empty() {
            break;
        }
    }
    Ok(TitleInfo {
        title_id: title_id(&title, &meta),
        name,
        region: super::config::region(&meta),
        icon: title
            .read_all("meta/iconTex.tga", 4 << 20)
            .unwrap_or_default(),
    })
}

pub(super) fn title_id(title: &Title, meta: &str) -> u64 {
    let id = |xml: &str| u64::from_str_radix(&element(xml, "title_id")?, 16).ok();
    id(&title.text("code/app.xml"))
        .or_else(|| id(meta))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn some_titles_need_the_gamepad() {
        for (value, needed) in [("0", false), ("1", false), ("2", true), ("", false)] {
            let xml = format!("<drc_use type=\"unsignedInt\" length=\"4\">{value}</drc_use>");
            assert_eq!(needs_gamepad(&xml), needed, "{value}");
        }
        assert!(!needs_gamepad("<menu/>"));
    }

    #[test]
    fn names_stay_inside_the_title() {
        assert_eq!(
            clean("/content//a/./b/../c/").as_deref(),
            Some("content/a/c")
        );
        for bad in ["..", "content/../../a", "content/a\\b", "content/c:", "a\0"] {
            assert_eq!(clean(bad), None, "{bad:?}");
        }
        let dir = std::env::temp_dir().join(format!("gcxu-title-{}", std::process::id()));
        for part in PARTS {
            fs::create_dir_all(dir.join(part)).unwrap();
        }
        fs::write(dir.join("code/a.rpx"), b"x").unwrap();
        fs::write(dir.join("content/File.bin"), b"0123456789").unwrap();
        fs::write(dir.join("secret.bin"), b"no").unwrap();
        fs::write(
            dir.join("meta/meta.xml"),
            "<menu><title_id type=\"hexBinary\">0005000012345678</title_id>\
             <longname_en>Fish &amp;\nChips</longname_en><region>00000004</region></menu>",
        )
        .unwrap();
        fs::write(dir.join("meta/iconTex.tga"), b"icon").unwrap();
        let title = Title::open(&dir, &[]).unwrap();
        let info = title_info(&dir, &[]);
        let outside = ["secret.bin", "content/../secret.bin", "content/../../x"]
            .map(|p| title.info(p).is_none());
        let file = title.open_file("content/file.BIN").unwrap();
        let mut out = [0; 8];
        let n = title.read(&file, 5, &mut out).unwrap();
        let list = title.list("content").unwrap();
        let inside = title.contains(&dir.join("content"));
        drop(file);
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(outside, [true; 3]);
        assert_eq!((n, &out[..5]), (5, &b"56789"[..]));
        let info10 = Info {
            dir: false,
            size: 10,
        };
        assert_eq!(list, [("File.bin".to_owned(), info10)]);
        assert!(inside);
        let info = info.unwrap();
        assert_eq!(info.name, "Fish & Chips");
        assert_eq!(info.title_id, 0x0005_0000_1234_5678);
        assert_eq!(info.icon, b"icon");
    }
}
