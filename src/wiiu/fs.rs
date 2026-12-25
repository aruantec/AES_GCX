//! Calls for files: FS of coreinit, SAVE of nn_save and TEMP of nn_temp.
//!
//! References: WUT headers coreinit/filesystem.h, coreinit/messagequeue.h,
//! nn/save/save.h and nn/temp/temp.h for the calls, structures and values,
//! https://wut.devkitpro.org, and the results that each command lists at
//! https://wiiubrew.org/wiki/Coreinit.rpl
//!
//! Assumptions:
//! - A command has its effect when it is called. Its completion follows after the time a
//!   drive with RATE and SEEK would need. The numbers are better than those of a real drive,
//!   for short loading times, but such that the drive of a host can keep up. Commands of all
//!   clients queue at one drive. A command overtakes those of its client that wait with a
//!   lower priority.
//! - Data of the title arrives in memory with the completion. Until then the host reads it
//!   on another thread. A saved state has all of it already.
//! - The completion of an asynchronous command goes to the message queue of FSAsyncData.
//!   Without a queue the callback runs on the system thread of the calling core. A
//!   command that is cancelled completes as usual.
//! - WUT omits the path of SAVEGetStat. It comes before the result.
//! - FSTruncateFile cuts at the current position. FSAppendFile (client, block, size,
//!   count, file, errors) reserves space behind a file, does not change its size, and
//!   returns the count.
//! - FSReadFileWithPos moves the current position behind the data.
//! - A handle without the right for a command gives an access error. So does the removal
//!   of a directory with contents: it is the only fitting result FSRemove lists.
//! - A file that is open can neither be removed nor renamed. A quota with a file that is
//!   open for writing has no rollback.
//! - FSTime counts microseconds since 1980, the start WUT names. The content of the title
//!   has no times.
//! - FSGetCwd ends with a slash: a title puts a relative path right behind it.
//! - The first current directory is the root. A retail title opens "vol/content/..." without
//!   a directory of its own.
//! - Other titles have no saves.
//! - FSGetMountSource finds the SD card if there is one, and FSGetMountSourceNext no further
//!   one. FSMount writes the place of the card, `/vol/external01`, to its target, a buffer
//!   with the given size. The opaque FSMountSource is not touched: a title gives it less
//!   room on its stack than the 0x300 bytes of WUT. The card can also be used without the
//!   mount, and an unmount changes nothing.
use super::ahead::{Ahead, Fetch};
use super::card::{self, Card};
use super::content::{File, Info, Title, clean};
use super::kernel::{Outcome, Wait};
use super::save::{Detail, Refused, Saves};
use super::*;
use std::collections::BTreeSet;

// FSError. The calls return the FSStatus that `status` gives for it.
const OK: i32 = 0;
const END_OF_DIR: i32 = -0x30004;
const END_OF_FILE: i32 = -0x30005;
const MAX_FILES: i32 = -0x30013;
const MAX_DIRS: i32 = -0x30014;
const ALREADY_OPEN: i32 = -0x30015;
const EXISTS: i32 = -0x30016;
const NOT_FOUND: i32 = -0x30017;
const NOT_EMPTY: i32 = -0x30018;
const ACCESS: i32 = -0x30019;
const PERMISSION: i32 = -0x3001a;
const FULL: i32 = -0x3001c;
const UNSUPPORTED: i32 = -0x30020;
const INVALID: i32 = -0x30021;
const INVALID_BUFFER: i32 = -0x30023;
const INVALID_FILE: i32 = -0x30026;
const INVALID_DIR: i32 = -0x30027;
const NOT_FILE: i32 = -0x30028;
const NOT_DIR: i32 = -0x30029;
const MEDIA: i32 = -0x30041;

fn status(error: i32) -> i32 {
    match error {
        0.. => error,
        END_OF_DIR | END_OF_FILE => -2,
        MAX_FILES | MAX_DIRS => -3,
        ALREADY_OPEN => -4,
        EXISTS => -5,
        NOT_FOUND => -6,
        NOT_FILE => -7,
        NOT_DIR => -8,
        ACCESS | NOT_EMPTY => -9,
        PERMISSION => -10,
        FULL => -12,
        UNSUPPORTED => -14,
        MEDIA => -17,
        _ => -0x400,
    }
}

/// FSPriority: 0 is the highest, 31 the lowest.
const PRIORITY: u8 = 16;
/// Seconds from 1980 to 2000, the start of the clock of the console.
pub(super) const DECADES: u64 = 631_152_000;
const HANDLES: u32 = 128;
const DIRS: u32 = 64;
/// Core cycles for each byte, about 60 MB/s.
const RATE: u64 = 20;
/// Time to get to another place, 8 milliseconds. It counts for the first of at least FAR
/// bytes in a file and for places that the title names in the call.
const SEEK: u64 = 9_945_000;
const FAR: usize = 64 << 10;
/// Shortest time to the completion of an asynchronous command, 50 microseconds.
const LATENCY: u64 = 62_156;
/// Shorter waits of synchronous commands are left out, 10 microseconds.
const SHORT: u64 = 12_431;
/// Time until a message is tried again when its queue was full, 100 microseconds.
const RETRY: u64 = 124_312;
/// OS_FUNCTION_TYPE_FS_CMD_ASYNC
const MESSAGE: u32 = 8;
/// FSAsyncResult in the aligned body of a command block.
const RESULT: u32 = 0x96c;

#[derive(Serialize, Deserialize)]
struct Handle {
    /// Absolute path in the guest.
    path: String,
    pos: u64,
    size: u64,
    save: bool,
    read: bool,
    write: bool,
    append: bool,
    /// The application may still be in the middle of the file.
    dirty: bool,
}

#[derive(Serialize, Deserialize)]
struct Completion {
    /// When the drive starts with the command, and when it has finished.
    start: u64,
    when: u64,
    priority: u8,
    callback: u32,
    param: u32,
    queue: u32,
    client: u32,
    block: u32,
    status: u32,
    core: u8,
    #[serde(skip)]
    load: Option<Load>,
}

/// Data of the title on its way to memory.
struct Load {
    to: u32,
    seek: bool,
    data: Fetch,
}
impl Load {
    fn finish(self, m: &mut Memory) -> Result<(), String> {
        m.put(self.to, &self.data.wait()?)
    }
}

// Never persist host paths or file handles in snapshots.
#[derive(Default, Serialize, Deserialize)]
pub(super) struct Files {
    last_error: BTreeMap<u32, i32>,
    /// Current directories that are not the default one.
    current: BTreeMap<u32, String>,
    pub saves: Saves,
    handles: BTreeMap<u32, Handle>,
    dirs: BTreeMap<u32, (Vec<(String, Detail)>, u32)>,
    clients: BTreeSet<u32>,
    /// User data and priority of command blocks that do not have the default ones.
    blocks: BTreeMap<u32, (u32, u8)>,
    /// In the order of the drive.
    pending: Vec<Completion>,
    /// When the drive has finished its commands.
    busy: u64,
    /// Files of the title that are open on the host. Opened again when needed.
    #[serde(skip)]
    open: BTreeMap<u32, File>,
    /// From the current command.
    #[serde(skip)]
    load: Option<Load>,
    /// For threads that wait until the given time.
    #[serde(skip)]
    loads: Vec<(u64, Load)>,
    #[serde(skip)]
    pub ahead: Ahead,
    #[serde(skip)]
    pub card: Card,
}

/// What a path of the guest leads to, relative to the title or the save volume.
enum Place {
    Title(String),
    Save(String),
    Card(String),
    Nothing,
}

fn place(path: &str) -> Place {
    let below = |volume: &str| {
        let rest = path.strip_prefix(volume)?;
        (rest.is_empty() || rest.starts_with('/')).then(|| rest.trim_start_matches('/'))
    };
    if below("/vol/content").is_some() || below("/vol/shared").is_some() {
        Place::Title(path["/vol/".len()..].to_owned())
    } else if let Some(rest) = below("/vol/save") {
        Place::Save(rest.to_owned())
    } else if let Some(rest) = card::below(path) {
        Place::Card(rest.to_owned())
    } else {
        Place::Nothing
    }
}

/// Directory in the volume for an account slot of nn_save. There is one account, in
/// slot 1.
fn slot(number: u32) -> String {
    match number & 0xff {
        0xff => "common".to_owned(),
        0xfe => "80000001".to_owned(),
        n => format!("{:08x}", 0x8000_0000 + n),
    }
}
/// A command block without its alignment.
fn body(block: u32) -> u32 {
    block.wrapping_add(0x3f) & !0x3f
}

fn write_stat(m: &mut Memory, at: u32, info: &Detail) -> Result<(), String> {
    m.fill(at, 0x64, 0)?;
    let kind: u32 = if info.dir { 0x8000_0000 } else { 0x0100_0000 };
    let quota = if info.quota.is_some() { 0x6000_0000 } else { 0 };
    m.set(at, kind | quota);
    m.set(at + 4, info.mode);
    let number = |v: u64| v.min(u32::MAX.into()) as u32;
    m.set(at + 0x10, number(info.size));
    m.set(at + 0x14, number(info.space));
    m.put(at + 0x18, &info.quota.unwrap_or_default().to_be_bytes())?;
    m.put(at + 0x24, &info.created.to_be_bytes())?;
    m.put(at + 0x2c, &info.modified.to_be_bytes())
}

fn refused(r: Result<(), Refused>) -> i32 {
    match r {
        Ok(()) => OK,
        Err(Refused::Exists) => EXISTS,
        Err(Refused::Missing) => NOT_FOUND,
        Err(Refused::NotEmpty) => NOT_EMPTY,
        Err(Refused::NotDirectory) => NOT_DIR,
        Err(Refused::Full) => FULL,
    }
}

/// Any call that starts with FS or SAVE, and those of TEMP with a client.
pub(super) fn known(name: &str) -> bool {
    let base = name.strip_suffix("Async").unwrap_or(name);
    name.starts_with("FS")
        || name.starts_with("SAVE")
        || base == "TEMPOpenNewFile"
        || (base.starts_with("TEMP") && async_argument(base).is_some())
}

/// Splits the name of a call for the saves of another application: the call without this
/// part, the upper half of the title ID for a unique ID, and the argument with the slot.
fn other(name: &str) -> Option<(&str, Option<u32>, usize)> {
    let (base, rest) = name.split_once("Other")?;
    Some(match rest {
        "Application" => (base, None, 4),
        "NormalApplication" => (base, Some(0x0005_0000), 3),
        "NormalApplicationVariation" => (base, Some(0x0005_0000), 4),
        "DemoApplication" => (base, Some(0x0005_0002), 3),
        "DemoApplicationVariation" => (base, Some(0x0005_0002), 4),
        _ => return None,
    })
}

/// Number of the argument with FSAsyncData for the asynchronous form of a call.
fn async_argument(name: &str) -> Option<usize> {
    if let Some((base, _, slot)) = other(name) {
        return Some(async_argument(base)? + slot - 2);
    }
    if let Some(name) = name.strip_prefix("SAVE") {
        return match name {
            "FlushQuota" | "RollbackQuota" => Some(4),
            "GetFreeSpaceSize" => Some(5),
            "ChangeGroupMode" | "ChangeGroupAndOthersMode" => Some(6),
            _ => Some(async_argument(&format!("FS{name}"))? + 1),
        };
    }
    if let Some(name) = name.strip_prefix("TEMP") {
        return match name {
            "GetFreeSpaceSize" => Some(6),
            "ChangeOthersMode" => Some(7),
            _ => Some(async_argument(&format!("FS{name}"))? + 2),
        };
    }
    Some(match name {
        "FSChangeDir" | "FSRemove" | "FSCloseFile" | "FSMakeDir" | "FSRewindDir" | "FSCloseDir"
        | "FSFlushFile" | "FSTruncateFile" | "FSFlushQuota" | "FSRollbackQuota" | "FSUnmount"
        | "FSBindUnmount" | "FSIsEof" => 4,
        "FSGetStat"
        | "FSOpenDir"
        | "FSReadDir"
        | "FSGetVolumeInfo"
        | "FSGetFreeSpaceSize"
        | "FSGetStatFile"
        | "FSGetPosFile"
        | "FSSetPosFile"
        | "FSRename"
        | "FSGetCwd"
        | "FSGetMountSource"
        | "FSGetMountSourceNext"
        | "FSBindMount" => 5,
        "FSOpenFile" | "FSChangeMode" | "FSAppendFile" | "FSMount" => 6,
        "FSReadFile" | "FSWriteFile" => 8,
        "FSOpenFileEx" | "FSReadFileWithPos" | "FSWriteFileWithPos" => 9,
        _ => return None,
    })
}

impl Process {
    /// Microseconds since 1980 on the clock of the console.
    pub(super) fn file_time(&self) -> u64 {
        let seconds = self.clock.saturating_add(DECADES);
        let micros = u128::from(self.mem.cycles) * 1000 / 1_243_125;
        seconds
            .saturating_mul(1_000_000)
            .saturating_add(micros as u64)
    }
    /// A call for which `known` is true.
    pub(super) fn file_call(
        &mut self,
        name: &str,
        registers: [u32; 8],
        title: &Title,
    ) -> Result<Outcome, String> {
        let mut args = [0; 12];
        args[..8].copy_from_slice(&registers);
        // The ninth argument is above the back chain and the link register.
        let stack = self.cpu.gpr[1].wrapping_add(8);
        if Memory::range(stack, 16) {
            for i in 0..4 {
                args[8 + i as usize] = self.mem.word(stack + i * 4);
            }
        }
        let base = name.strip_suffix("Async").unwrap_or(name);
        let data = match base != name && base != "TEMPOpenNewFile" {
            true => {
                let at = async_argument(base).and_then(|at| args.get(at));
                Some(*at.ok_or("unknown asynchronous command")?)
            }
            false => None,
        };
        let mut bytes = 0;
        self.files.saves.time = self.file_time();
        let status = self
            .files
            .call(base, &args, &mut self.mem, title, self.title, &mut bytes)?;
        let load = self.files.load.take();
        let now = self.mem.cycles;
        let seek = load.as_ref().is_some_and(|l| l.seek);
        let cost = u64::from(bytes) * RATE + if seek { SEEK } else { 0 };
        let start = self.files.busy.max(now);
        if bytes != 0 {
            self.files.busy = start.saturating_add(cost);
        }
        let Some(data) = data else {
            let done = start.saturating_add(cost);
            if bytes != 0 && done > now + SHORT {
                self.cpu.gpr[3] = status as u32;
                if let Some(load) = load {
                    self.files.loads.push((done, load));
                    self.kernel.finish_file_at(done);
                }
                return Ok(self.block(Wait::Sleep, None, done));
            }
            if let Some(load) = load {
                load.finish(&mut self.mem)?;
            }
            return Ok(Outcome::Value(status as u32));
        };
        if data != 0 {
            let [callback, param, queue] = [0, 4, 8].map(|i| self.mem.word(data.wrapping_add(i)));
            self.anchors = [self.cpu.gpr[2], self.cpu.gpr[13]];
            let when = self.files.queue(
                Completion {
                    start,
                    when: start.saturating_add(cost).max(now + LATENCY),
                    priority: self.files.priority(args[1]),
                    callback,
                    param,
                    queue,
                    client: args[0],
                    block: args[1],
                    status: status as u32,
                    core: self.kernel.core() as u8,
                    load,
                },
                now,
                cost,
            );
            self.kernel.finish_file_at(when);
        } else if let Some(load) = load {
            load.finish(&mut self.mem)?;
        }
        Ok(Outcome::Value(OK as u32))
    }

    /// Reports the commands that are complete. Returns the time of the next one.
    pub(super) fn finish_files(&mut self, now: u64) -> Result<Option<u64>, String> {
        for (_, load) in self.files.loads.extract_if(.., |l| l.0 <= now) {
            load.finish(&mut self.mem)?;
        }
        let mut left: Vec<Completion> = Vec::new();
        for mut c in std::mem::take(&mut self.files.pending) {
            // Messages stay in the order of their commands when one waits for space.
            let behind = |o: &Completion| c.queue != 0 && o.queue == c.queue;
            if let Some(first) = left.iter().rfind(|o| behind(o)) {
                c.when = c.when.max(first.when);
            }
            if c.when > now {
                left.push(c);
                continue;
            }
            if let Some(load) = c.load.take() {
                load.finish(&mut self.mem)?;
            }
            let at = body(c.block).wrapping_add(RESULT);
            let message = [at, 0, 0, MESSAGE];
            if Memory::range(at, 0x28) {
                let words = [c.callback, c.param, c.queue];
                let words = words.into_iter().chain(message);
                for (i, v) in words.chain([c.client, c.block, c.status]).enumerate() {
                    self.mem.set(at + i as u32 * 4, v);
                }
            }
            if c.queue != 0 {
                if !self.post(c.queue, message)? {
                    c.when = now + RETRY;
                    left.push(c);
                }
            } else if c.callback != 0 {
                let args = [c.client, c.block, c.status, c.param];
                self.call_system(c.core, c.callback, args);
            }
        }
        self.files.pending = left;
        let pending = self.files.pending.iter().map(|c| c.when);
        Ok(pending.chain(self.files.loads.iter().map(|l| l.0)).min())
    }
}

impl Files {
    /// Puts everything in memory that is still on its way, for a saved state.
    pub fn arrive(&mut self, m: &mut Memory) -> Result<(), String> {
        let loads = std::mem::take(&mut self.loads).into_iter().map(|l| l.1);
        let pending = self.pending.iter_mut().filter_map(|c| c.load.take());
        loads.chain(pending).try_for_each(|load| load.finish(m))
    }
    pub fn call(
        &mut self,
        name: &str,
        args: &[u32; 12],
        m: &mut Memory,
        title: &Title,
        id: u64,
        bytes: &mut u32,
    ) -> Result<i32, String> {
        let client = args[0];
        if name.starts_with("SAVEInit") {
            return Ok(OK);
        }
        match name {
            "FSGetLastError" => {
                return Ok(self.last_error.get(&client).copied().unwrap_or_default());
            }
            // Assumption: a number to show exists only for errors of the device. Titles show
            // it, or ask for it although the volume is ready.
            "FSGetLastErrorCodeForViewer" | "FSGetErrorCodeForViewer" => return Ok(0),
            // The volume is always ready, so its state never changes.
            "FSGetVolumeState" => return Ok(1),
            "FSGetAsyncResult" => return Ok(m.word(client) as i32),
            "FSInit"
            | "FSShutdown"
            | "FSSetStateChangeNotification"
            | "FSCancelCommand"
            | "FSCancelAllCommands"
            | "SAVEShutdown"
            | "SAVEUpdateSaveDir"
            // There is no other device, so nothing is missing on it.
            | "SAVEGetFreeSpaceSizeOfDevice" => return Ok(OK),
            "SAVECheckSaveDirRequiredUpdate" => {
                for (at, size) in [(args[0], 4), (args[1], 8)] {
                    if at != 0 {
                        m.fill(at, size, 0)?;
                    }
                }
                return Ok(OK);
            }
            "SAVEGetNoDeleteGroupSaveDirPath" => {
                if args[1] > 0 {
                    m.write(args[0], 1, 0);
                }
                return Ok(status(NOT_FOUND));
            }
            "FSAddClient" | "FSAddClientEx" => {
                self.clients.insert(client);
                return Ok(OK);
            }
            "FSGetClientNum" => return Ok(self.clients.len() as i32),
            "FSInitCmdBlock" => {
                self.blocks.remove(&body(client));
                return Ok(OK);
            }
            "FSSetCmdPriority" => {
                if args[1] > 31 {
                    return Ok(status(INVALID));
                }
                let block = self.blocks.entry(body(client)).or_insert((0, PRIORITY));
                block.1 = args[1] as u8;
                return Ok(OK);
            }
            "FSGetCmdPriority" => return Ok(self.priority(client).into()),
            "FSSetUserData" => {
                let block = self.blocks.entry(body(client)).or_insert((0, PRIORITY));
                block.0 = args[1];
                return Ok(OK);
            }
            "FSGetUserData" => {
                return Ok(self.blocks.get(&body(client)).map_or(0, |b| b.0 as i32));
            }
            "FSGetCurrentCmdBlock" => {
                let active = |c: &&Completion| (c.start..c.when).contains(&m.cycles);
                let mut own = self.pending.iter().filter(|c| c.client == client);
                return Ok(own.find(active).map_or(0, |c| c.block as i32));
            }
            "FSDelClient" => {
                self.clients.remove(&client);
                self.last_error.remove(&client);
                self.current.remove(&client);
                return Ok(OK);
            }
            _ => {}
        }
        let result = self.command(name, args, m, title, id, bytes)?;
        self.last_error.insert(client, result.min(0));
        Ok(status(result))
    }
    fn priority(&self, block: u32) -> u8 {
        self.blocks.get(&body(block)).map_or(PRIORITY, |b| b.1)
    }
    /// Adds a command that costs this time. Returns when it is complete.
    fn queue(&mut self, mut new: Completion, now: u64, cost: u64) -> u64 {
        let later =
            |c: &Completion| c.start > now && c.client == new.client && c.priority > new.priority;
        let at = self.pending.iter().position(later);
        if let Some(i) = at {
            new.start = self.pending[i].start;
            new.when = new.start.saturating_add(cost).max(now + LATENCY);
            for c in &mut self.pending[i..] {
                c.start = c.start.saturating_add(cost);
                c.when = c.when.saturating_add(cost);
            }
        }
        let when = new.when;
        self.pending.insert(at.unwrap_or(self.pending.len()), new);
        when
    }

    fn absolute(&self, client: u32, path: &str) -> Option<String> {
        let path = if path.starts_with('/') {
            clean(path)?
        } else {
            let current = self.current.get(&client);
            clean(&format!("{}/{path}", current.map_or("", |c| c.as_str())))?
        };
        Some(format!("/{path}"))
    }
    fn info(&self, path: &str, title: &Title) -> Option<Detail> {
        match place(path) {
            Place::Title(p) => title.info(&p).map(Info::into),
            Place::Save(p) => self.saves.detail(&p),
            Place::Card(p) => self.card.detail(&p),
            Place::Nothing => None,
        }
    }
    /// True if a file is open at this path of the volume or below it.
    fn is_open(&self, path: &str, wanted: impl Fn(&Handle) -> bool) -> bool {
        let mut open = self.handles.values().filter(|h| h.save && wanted(h));
        open.any(|h| {
            let own = &h.path["/vol/save/".len()..];
            own.get(..path.len())
                .is_some_and(|front| front.eq_ignore_ascii_case(path))
                && matches!(own.as_bytes().get(path.len()), None | Some(b'/'))
        })
    }
    /// The same for an absolute path on the SD card.
    fn is_open_on_card(&self, path: &str) -> bool {
        self.handles.values().any(|h| {
            card::below(&h.path).is_some()
                && (h.path.get(..path.len())).is_some_and(|f| f.eq_ignore_ascii_case(path))
                && matches!(h.path.as_bytes().get(path.len()), None | Some(b'/'))
        })
    }
    /// Quotas with a file that is only half written.
    fn busy(&self) -> BTreeSet<String> {
        let dirty = self.handles.values().filter(|h| h.dirty);
        dirty
            .filter_map(|h| {
                Some(save::root(h.path.strip_prefix("/vol/save/")?).to_ascii_lowercase())
            })
            .collect()
    }
    /// Removes a temporary directory with its files.
    pub fn drop_temporary(&mut self, id: u64) -> bool {
        let root = save::temporary(id);
        self.handles.retain(|_, h| {
            let path = h.path.strip_prefix("/vol/save/").unwrap_or_default();
            !save::root(path).eq_ignore_ascii_case(&root)
        });
        self.saves.drop_temporary(id)
    }
    /// Gives saves to the host that are complete although no quota was flushed.
    pub fn settle(&mut self, time: u64) {
        self.saves.time = time;
        self.saves.settle(&self.busy());
    }
    /// The same at the end of the session.
    pub fn finish(&mut self) {
        self.saves.finish(&self.busy());
    }

    /// `create` has the mode and the reserved space of a new file.
    fn open_file(
        &mut self,
        path: &str,
        mode: &str,
        create: (u32, u64),
        now: u64,
        title: &Title,
    ) -> Result<u32, i32> {
        let mode = mode.replace('b', "");
        let (read, write) = match mode.as_str() {
            "r" => (true, false),
            "w" | "a" => (false, true),
            "r+" | "w+" | "a+" => (true, true),
            _ => return Err(INVALID),
        };
        let id = (1..=HANDLES)
            .find(|i| !self.handles.contains_key(i))
            .ok_or(MAX_FILES)?;
        let mut size = 0;
        let mut dirty = false;
        let save = match place(path) {
            Place::Title(_) if write => return Err(PERMISSION),
            Place::Title(p) => {
                let Some(file) = title.open_file(&p) else {
                    let dir = title.info(&p).is_some_and(|i| i.dir);
                    return Err(if dir { NOT_FILE } else { NOT_FOUND });
                };
                size = title.size(&file).map_err(|_| MEDIA)?;
                if let File::Host(_, path) = &file {
                    self.ahead.open(id, &p, path, size, now, title);
                }
                self.open.insert(id, file);
                false
            }
            Place::Save(p) => {
                let old = self.saves.info(&p);
                match old {
                    Some(info) if info.dir => return Err(NOT_FILE),
                    None if mode.starts_with('r') => return Err(NOT_FOUND),
                    Some(_) if !mode.starts_with('w') => {}
                    _ => {
                        let own = self.saves.detail(&p).map_or(0, |d| d.space);
                        if create.1 > self.saves.free(&p).saturating_add(own) {
                            return Err(FULL);
                        }
                        let result = self.saves.create(&p).and_then(|()| {
                            if old.is_none() {
                                self.saves.set_mode(&p, create.0, u32::MAX);
                            }
                            match create.1 {
                                0 => Ok(()),
                                space => self.saves.reserve(&p, space),
                            }
                        });
                        if result.is_err() {
                            return Err(refused(result));
                        }
                        dirty = true;
                    }
                }
                true
            }
            Place::Card(p) => {
                match self.card.detail(&p) {
                    Some(info) if info.dir => return Err(NOT_FILE),
                    None if mode.starts_with('r') => return Err(NOT_FOUND),
                    Some(_) if !mode.starts_with('w') => {}
                    _ => match refused(self.card.create(&p)) {
                        OK => {}
                        error => return Err(error),
                    },
                }
                false
            }
            Place::Nothing => return Err(NOT_FOUND),
        };
        let handle = Handle {
            path: path.to_owned(),
            pos: 0,
            size,
            save,
            read,
            write,
            append: mode.starts_with('a'),
            dirty,
        };
        self.handles.insert(id, handle);
        Ok(id)
    }

    fn open_dir(&mut self, path: &str, title: &Title) -> Result<u32, i32> {
        let list = match place(path) {
            Place::Title(p) => title.list(&p).map(|list| {
                let list = list.into_iter();
                list.map(|(n, i)| (n, i.into())).collect::<Vec<_>>()
            }),
            Place::Save(p) => self.saves.list(&p),
            Place::Card(p) => self.card.list(&p),
            Place::Nothing => None,
        };
        let Some(list) = list else {
            let file = self.info(path, title).is_some();
            return Err(if file { NOT_DIR } else { NOT_FOUND });
        };
        let id = (1..=DIRS)
            .find(|i| !self.dirs.contains_key(i))
            .ok_or(MAX_DIRS)?;
        self.dirs.insert(id, (list, 0));
        Ok(id)
    }

    /// `at` replaces the current position.
    fn read(
        &mut self,
        id: u32,
        [to, size, count]: [u32; 3],
        at: Option<u32>,
        m: &mut Memory,
        title: &Title,
        bytes: &mut u32,
    ) -> Result<i32, String> {
        let (Some(h), Some(len)) = (self.handles.get_mut(&id), size.checked_mul(count)) else {
            return Ok(INVALID_FILE);
        };
        if !h.read {
            return Ok(ACCESS);
        }
        if len == 0 {
            return Ok(0);
        }
        if !Memory::range(to, len as usize) {
            return Ok(INVALID_BUFFER);
        }
        let elsewhere = at.is_some_and(|at| u64::from(at) != h.pos);
        let at = at.map_or(h.pos, u64::from);
        let done = if h.save {
            let Some(data) = self.saves.data(&h.path["/vol/save/".len()..]) else {
                return Ok(NOT_FOUND);
            };
            let from = at.min(data.len() as u64) as usize;
            let n = (data.len() - from).min(len as usize);
            m.put(to, &data[from..from + n])?;
            n
        } else if let Some(path) = card::below(&h.path) {
            match self.card.read(id, path, at, m.view_mut(to, len as usize)?) {
                Ok(n) => n,
                Err(e) => return Ok(refused(Err(e))),
            }
        } else {
            let n = h.size.saturating_sub(at).min(len.into()) as usize;
            let file = match self.open.entry(id) {
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                // After a state was restored.
                std::collections::btree_map::Entry::Vacant(e) => {
                    let name = &h.path["/vol/".len()..];
                    let Some(file) = title.open_file(name) else {
                        return Ok(NOT_FOUND);
                    };
                    if let File::Host(_, path) = &file {
                        self.ahead.open(id, name, path, h.size, m.cycles, title);
                    }
                    e.insert(file)
                }
            };
            // The rest of the element is not touched at the end of a file.
            match title.job(file, at, n) {
                Some(job) if n != 0 => {
                    // Refuses a bad address now and not later.
                    m.view(to, n)?;
                    let seek = n >= FAR && (at == 0 || elsewhere);
                    let data = self.ahead.fetch(job);
                    self.load = Some(Load { to, seek, data });
                }
                _ => _ = title.read(file, at, m.view_mut(to, n)?)?,
            }
            self.ahead.moved(id, at + n as u64, m.cycles, title);
            n
        };
        h.pos = at + done as u64;
        *bytes = done as u32;
        Ok((done as u32 / size) as i32)
    }

    fn write(
        &mut self,
        id: u32,
        [from, size, count]: [u32; 3],
        at: Option<u32>,
        m: &Memory,
        bytes: &mut u32,
    ) -> Result<i32, String> {
        let (Some(h), Some(len)) = (self.handles.get_mut(&id), size.checked_mul(count)) else {
            return Ok(INVALID_FILE);
        };
        if !h.write {
            return Ok(ACCESS);
        }
        if len == 0 {
            return Ok(0);
        }
        if !Memory::range(from, len as usize) {
            return Ok(INVALID_BUFFER);
        }
        if let Some(path) = card::below(&h.path) {
            let at = match at {
                _ if h.append => self.card.length(id, path),
                Some(at) => at.into(),
                None => h.pos,
            };
            let mut data = vec![0; len as usize];
            m.bytes(from, &mut data)?;
            let result = self.card.write(id, path, at, &data);
            if result.is_err() {
                return Ok(refused(result));
            }
            h.pos = at + u64::from(len);
            *bytes = len;
            return Ok(count as i32);
        }
        let path = &h.path["/vol/save/".len()..];
        let at = match at {
            _ if h.append => self.saves.data(path).map_or(0, |d| d.len() as u64),
            Some(at) => at.into(),
            None => h.pos,
        };
        match self.saves.range(path, at, len as usize) {
            Ok(out) => m.bytes(from, out)?,
            Err(e) => return Ok(refused(Err(e))),
        }
        h.pos = at + u64::from(len);
        h.dirty = true;
        *bytes = len;
        Ok(count as i32)
    }

    fn command(
        &mut self,
        name: &str,
        args: &[u32; 12],
        m: &mut Memory,
        title: &Title,
        title_id: u64,
        bytes: &mut u32,
    ) -> Result<i32, String> {
        let client = args[0];
        // Calls of nn_save become those of coreinit with the path in the save volume.
        let (name, args, quota) = match name {
            _ if other(name).is_some() => {
                let (base, kind, at) = other(name).ok_or("unknown application")?;
                let id = match kind {
                    None => u64::from(args[2]) << 32 | u64::from(args[3]),
                    Some(kind) => {
                        let variation = if at == 4 { args[3] & 0xff } else { 0 };
                        let low = 0x1000_0000 | (args[2] & 0xf_ffff) << 8 | variation;
                        u64::from(kind) << 32 | u64::from(low)
                    }
                };
                if id != title_id {
                    return Ok(NOT_FOUND);
                }
                let name = match base {
                    "SAVEGetStat" => "FSGetStat",
                    "SAVEOpenDir" => "FSOpenDir",
                    "SAVEOpenFile" => "FSOpenFile",
                    _ => return Err("filesystem command not implemented".into()),
                };
                let mut own = *args;
                own.copy_within(at + 1.., 2);
                (name, own, Some(slot(args[at])))
            }
            "SAVEFlushQuota" => ("FSFlushQuota", *args, Some(slot(args[2]))),
            "SAVERollbackQuota" => ("FSRollbackQuota", *args, Some(slot(args[2]))),
            // The number of the directory has 64 bits.
            "TEMPOpenNewFile" => return Ok(UNSUPPORTED),
            _ if name.starts_with("SAVE") || name.starts_with("TEMP") => {
                let (quota, rest) = if name.starts_with("SAVE") {
                    (slot(args[2]), 3)
                } else {
                    let id = u64::from(args[2]) << 32 | u64::from(args[3]);
                    if !self.saves.has_temporary(id) {
                        return Ok(NOT_FOUND);
                    }
                    (save::temporary(id), 4)
                };
                let mut own = *args;
                own.copy_within(rest.., 2);
                let name = match &name[4..] {
                    "ChangeDir" => "FSChangeDir",
                    "GetStat" => "FSGetStat",
                    "MakeDir" => "FSMakeDir",
                    "OpenDir" => "FSOpenDir",
                    "OpenFile" => "FSOpenFile",
                    "Remove" => "FSRemove",
                    "Rename" => "FSRename",
                    // The mode comes after the path, and the bits that change are fixed.
                    "ChangeGroupMode" => {
                        own[4] = 0x0f0;
                        "FSChangeMode"
                    }
                    "ChangeGroupAndOthersMode" => {
                        own[4] = 0x0ff;
                        "FSChangeMode"
                    }
                    "ChangeOthersMode" => {
                        own[4] = 0x00f;
                        "FSChangeMode"
                    }
                    "GetFreeSpaceSize" => {
                        m.put(own[2], &self.saves.free(&quota).to_be_bytes())?;
                        return Ok(OK);
                    }
                    _ => return Err("filesystem command not implemented".into()),
                };
                (name, own, Some(quota))
            }
            _ => (name, *args, None),
        };
        let [_, _, c, d, e, f, g, ..] = args;
        let locate = |files: &Self, m: &Memory, p: u32| -> Result<Option<String>, String> {
            let Some(quota) = &quota else {
                return Ok(files.absolute(client, &m.string(p)?));
            };
            // Without a path it is the directory of the account.
            let path = if p == 0 { String::new() } else { m.string(p)? };
            let path = clean(&path).map(|p| format!("/vol/save/{quota}/{p}"));
            Ok(path.map(|p| p.trim_end_matches('/').to_owned()))
        };
        Ok(match name {
            "FSGetCwd" => {
                let path = self.current.get(&client).map_or("", |c| c.as_str());
                let path = format!("{path}/");
                if d as usize <= path.len() {
                    return Ok(INVALID_BUFFER);
                }
                m.put(c, path.as_bytes())?;
                m.write(c + path.len() as u32, 1, 0);
                OK
            }
            "FSChangeDir" => {
                let Some(path) = locate(self, m, c)? else {
                    return Ok(NOT_FOUND);
                };
                match self.info(&path, title) {
                    Some(info) if info.dir => {
                        self.current.insert(client, path);
                        OK
                    }
                    Some(_) => NOT_DIR,
                    None => NOT_FOUND,
                }
            }
            "FSOpenFile" | "FSOpenFileEx" => {
                let mode = m.string(d)?;
                let Some(path) = locate(self, m, c)? else {
                    return Ok(NOT_FOUND);
                };
                let extended = name == "FSOpenFileEx";
                let create = match extended {
                    // FS_OPEN_FLAG_PREALLOC_SIZE
                    true => (e, if f & 2 != 0 { g.into() } else { 0 }),
                    false => (save::MODE, 0),
                };
                match self.open_file(&path, &mode, create, m.cycles, title) {
                    Ok(id) => {
                        m.set(if extended { args[7] } else { e }, id);
                        OK
                    }
                    Err(status) => status,
                }
            }
            "FSCloseFile" => {
                self.open.remove(&c);
                self.ahead.close(c);
                self.card.close(c);
                match self.handles.remove(&c) {
                    Some(_) => OK,
                    None => INVALID_FILE,
                }
            }
            "FSOpenDir" => {
                let Some(path) = locate(self, m, c)? else {
                    return Ok(NOT_FOUND);
                };
                match self.open_dir(&path, title) {
                    Ok(id) => {
                        m.set(d, id);
                        OK
                    }
                    Err(status) => status,
                }
            }
            "FSReadDir" => {
                let Some((list, next)) = self.dirs.get_mut(&c) else {
                    return Ok(INVALID_DIR);
                };
                let Some((name, info)) = list.get(*next as usize) else {
                    return Ok(END_OF_DIR);
                };
                m.fill(d, 0x164, 0)?;
                write_stat(m, d, info)?;
                m.put(d + 0x64, name.as_bytes())?;
                *next += 1;
                OK
            }
            "FSRewindDir" => match self.dirs.get_mut(&c) {
                Some((_, next)) => {
                    *next = 0;
                    OK
                }
                None => INVALID_DIR,
            },
            "FSCloseDir" => match self.dirs.remove(&c) {
                Some(_) => OK,
                None => INVALID_DIR,
            },
            "FSGetStat" => {
                let Some(path) = locate(self, m, c)? else {
                    return Ok(NOT_FOUND);
                };
                let Some(info) = self.info(&path, title) else {
                    return Ok(NOT_FOUND);
                };
                write_stat(m, d, &info)?;
                OK
            }
            "FSGetStatFile" => {
                let Some(h) = self.handles.get(&c) else {
                    return Ok(INVALID_FILE);
                };
                let info = if h.save || card::below(&h.path).is_some() {
                    self.info(&h.path, title)
                } else {
                    let info = Info {
                        dir: false,
                        size: h.size,
                    };
                    Some(info.into())
                };
                let Some(info) = info else {
                    return Ok(NOT_FOUND);
                };
                write_stat(m, d, &info)?;
                OK
            }
            "FSReadFile" => self.read(f, [c, d, e], None, m, title, bytes)?,
            "FSReadFileWithPos" => self.read(g, [c, d, e], Some(f), m, title, bytes)?,
            "FSWriteFile" => self.write(f, [c, d, e], None, m, bytes)?,
            "FSWriteFileWithPos" => self.write(g, [c, d, e], Some(f), m, bytes)?,
            "FSSetPosFile" => match self.handles.get_mut(&c) {
                Some(h) => {
                    h.pos = d.into();
                    OK
                }
                None => INVALID_FILE,
            },
            "FSGetPosFile" => match self.handles.get(&c) {
                Some(h) => {
                    m.set(d, h.pos.min(u32::MAX.into()) as u32);
                    OK
                }
                None => INVALID_FILE,
            },
            "FSIsEof" => match self.handles.get(&c) {
                Some(h) => match card::below(&h.path) {
                    Some(path) if h.pos >= self.card.length(c, path) => END_OF_FILE,
                    None if h.pos >= self.length(h) => END_OF_FILE,
                    _ => OK,
                },
                None => INVALID_FILE,
            },
            "FSTruncateFile" | "FSAppendFile" => {
                let append = name == "FSAppendFile";
                let Some(h) = self.handles.get_mut(&if append { e } else { c }) else {
                    return Ok(INVALID_FILE);
                };
                if !h.write {
                    return Ok(ACCESS);
                }
                if let Some(path) = card::below(&h.path) {
                    // A card has no space that is only reserved.
                    return Ok(match append {
                        true => d as i32,
                        false => refused(self.card.truncate(c, path, h.pos)),
                    });
                }
                h.dirty = true;
                let path = &h.path["/vol/save/".len()..];
                if append {
                    let more = u64::from(c) * u64::from(d);
                    match refused(self.saves.reserve(path, more)) {
                        OK => d as i32,
                        error => error,
                    }
                } else {
                    refused(self.saves.truncate(path, h.pos))
                }
            }
            "FSFlushFile" => match self.handles.get_mut(&c) {
                Some(h) => {
                    h.dirty = false;
                    OK
                }
                None => INVALID_FILE,
            },
            "FSFlushQuota" | "FSRollbackQuota" => {
                let path = match &quota {
                    Some(quota) => Some(format!("/vol/save/{quota}")),
                    None => locate(self, m, c)?,
                };
                let Some(path) = path else {
                    return Ok(NOT_FOUND);
                };
                let own = match place(&path) {
                    Place::Save(p) if self.saves.info(&p).is_some() => {
                        save::root(&p).to_ascii_lowercase()
                    }
                    Place::Title(_) | Place::Card(_) => return Ok(UNSUPPORTED),
                    _ => return Ok(NOT_FOUND),
                };
                if name == "FSFlushQuota" {
                    // The application says that its files are complete.
                    for h in self.handles.values_mut() {
                        let path = h.path.strip_prefix("/vol/save/").unwrap_or_default();
                        if own.is_empty() || save::root(path).eq_ignore_ascii_case(&own) {
                            h.dirty = false;
                        }
                    }
                    self.saves.flush_quota((!own.is_empty()).then_some(&own));
                    OK
                } else if own.is_empty() || save::volatile(&own) {
                    UNSUPPORTED
                } else if self.is_open(&own, |h| h.write) {
                    ALREADY_OPEN
                } else {
                    self.saves.roll_back(&own);
                    OK
                }
            }
            "FSRemove" | "FSMakeDir" => {
                let Some(path) = locate(self, m, c)? else {
                    return Ok(NOT_FOUND);
                };
                match place(&path) {
                    Place::Save(p) if name == "FSMakeDir" => refused(self.saves.make_dir(&p)),
                    Place::Save(p) if self.is_open(&p, |_| true) => ALREADY_OPEN,
                    Place::Save(p) => refused(self.saves.remove(&p)),
                    Place::Title(_) => PERMISSION,
                    Place::Card(p) if name == "FSMakeDir" => refused(self.card.make_dir(&p)),
                    Place::Card(_) if self.is_open_on_card(&path) => ALREADY_OPEN,
                    Place::Card(p) => refused(self.card.remove(&p)),
                    Place::Nothing => NOT_FOUND,
                }
            }
            "FSRename" => {
                let (Some(from), Some(to)) = (locate(self, m, c)?, locate(self, m, d)?) else {
                    return Ok(NOT_FOUND);
                };
                match (place(&from), place(&to)) {
                    (Place::Save(from), Place::Save(_)) if self.is_open(&from, |_| true) => {
                        ALREADY_OPEN
                    }
                    (Place::Save(from), Place::Save(to)) => refused(self.saves.rename(&from, &to)),
                    (Place::Card(_), Place::Card(_)) if self.is_open_on_card(&from) => ALREADY_OPEN,
                    (Place::Card(a), Place::Card(b)) => refused(self.card.rename(&a, &b)),
                    (Place::Nothing, _) => NOT_FOUND,
                    _ => PERMISSION,
                }
            }
            "FSChangeMode" => {
                let Some(path) = locate(self, m, c)? else {
                    return Ok(NOT_FOUND);
                };
                match place(&path) {
                    Place::Save(p) if self.saves.set_mode(&p, d, e) => OK,
                    Place::Title(p) if title.info(&p).is_some() => PERMISSION,
                    // A FAT volume has no rights.
                    Place::Card(p) if self.card.detail(&p).is_some() => OK,
                    _ => NOT_FOUND,
                }
            }
            "FSGetFreeSpaceSize" => {
                let Some(path) = locate(self, m, c)? else {
                    return Ok(NOT_FOUND);
                };
                let free = match place(&path) {
                    Place::Save(p) => self.saves.free(&p),
                    Place::Title(_) => 0,
                    Place::Card(_) if self.card.present() => card::SPACE,
                    Place::Card(_) => return Ok(NOT_FOUND),
                    Place::Nothing => return Ok(NOT_FOUND),
                };
                m.put(d, &free.to_be_bytes())?;
                OK
            }
            "FSGetVolumeInfo" => {
                let Some(path) = locate(self, m, c)? else {
                    return Ok(NOT_FOUND);
                };
                let mount = match place(&path) {
                    Place::Save(_) => "/vol/save",
                    Place::Title(_) => "/vol/content",
                    Place::Card(_) if self.card.present() => card::MOUNT,
                    Place::Card(_) => return Ok(NOT_FOUND),
                    Place::Nothing => return Ok(NOT_FOUND),
                };
                m.fill(d, 444, 0)?;
                m.put(d + 0x13c, mount.as_bytes())?;
                OK
            }
            // FS_MOUNT_SOURCE_SD
            "FSGetMountSource" if c == 0 && self.card.present() => OK,
            "FSGetMountSource" | "FSGetMountSourceNext" => END_OF_DIR,
            "FSMount" if self.card.present() => {
                if e as usize <= card::MOUNT.len() {
                    return Ok(INVALID_BUFFER);
                }
                m.put(d, card::MOUNT.as_bytes())?;
                m.write(d + card::MOUNT.len() as u32, 1, 0);
                OK
            }
            "FSUnmount" if self.card.present() => OK,
            "FSMount" | "FSUnmount" | "FSBindMount" | "FSBindUnmount" => NOT_FOUND,
            _ => return Err("filesystem command not implemented".into()),
        })
    }

    fn length(&self, h: &Handle) -> u64 {
        if h.save {
            let data = self.saves.data(&h.path["/vol/save/".len()..]);
            data.map_or(0, |d| d.len() as u64)
        } else {
            h.size
        }
    }

    pub fn valid(&self) -> bool {
        self.saves.valid()
            && self
                .pending
                .iter()
                .all(|c| usize::from(c.core) < kernel::CORES)
            && self.handles.values().all(|h| {
                clean(&h.path).is_some_and(|p| h.path == format!("/{p}"))
                    && match place(&h.path) {
                        // Handles are for files, which are below an account.
                        Place::Save(p) => h.save && p.contains('/'),
                        Place::Title(_) => !h.save && !h.write,
                        Place::Card(p) => !h.save && !p.is_empty(),
                        Place::Nothing => false,
                    }
            })
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{hle, sample, until};
    use super::*;

    const FATAL: i32 = -0x400;
    const END: i32 = -2;
    const P: u32 = 0x1100_0000;
    const OUT: u32 = P + 0x100;
    const BUF: u32 = P + 0x1000;
    const CLIENT: u32 = P + 0x10000;
    const BLOCK: u32 = P + 0x20010;

    struct Temp(PathBuf);
    impl Temp {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("gcxu-fs-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(dir.join("code")).unwrap();
            std::fs::create_dir_all(dir.join("content/Sub")).unwrap();
            Self(dir)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn text(app: &mut WiiU, at: u32, s: &str) -> u32 {
        app.process.mem.put(at, s.as_bytes()).unwrap();
        app.process.mem.write(at + s.len() as u32, 1, 0);
        at
    }
    fn call(app: &mut WiiU, name: &str, args: &[u32]) -> i32 {
        let all = [&[CLIENT, BLOCK], args].concat();
        let registers = all.len().min(8);
        for (i, v) in all[registers..].iter().enumerate() {
            let at = app.process.cpu.gpr[1] + 8 + i as u32 * 4;
            app.process.mem.set(at, *v);
        }
        hle(app, name, &all[..registers]) as i32
    }
    fn open(app: &mut WiiU, path: &str, mode: &str) -> Result<u32, i32> {
        let (path, mode) = (text(app, P, path), text(app, P + 0x80, mode));
        match call(app, "FSOpenFile", &[path, mode, OUT, 0]) {
            0 => Ok(app.process.mem.word(OUT)),
            e => Err(e),
        }
    }
    fn titled(dir: &Temp) -> WiiU {
        let mut app = sample();
        std::fs::write(dir.0.join("content/Sub/a.bin"), b"0123456789").unwrap();
        app.content = Title::open(&dir.0, &[]).unwrap();
        app
    }

    #[test]
    fn current_directory_positions_and_directories() {
        let dir = Temp::new("sync");
        let mut app = titled(&dir);
        let path = text(&mut app, P, "/vol/content/Sub/");
        assert_eq!(call(&mut app, "FSChangeDir", &[path, 0]), 0);
        assert_eq!(call(&mut app, "FSGetCwd", &[BUF, 64, 0]), 0);
        assert_eq!(app.process.mem.string(BUF).unwrap(), "/vol/content/Sub/");
        assert_eq!(call(&mut app, "FSGetCwd", &[BUF, 16, 0]), FATAL);
        let file = open(&mut app, "./A.BIN", "rb").unwrap();
        let args = [BUF, 2, 3, 7, file, 0, 0];
        assert_eq!(call(&mut app, "FSReadFileWithPos", &args), 1);
        assert_eq!(app.process.mem.view(BUF, 4).unwrap(), b"789l");
        assert_eq!(call(&mut app, "FSIsEof", &[file, 0]), END);
        assert_eq!(call(&mut app, "FSSetPosFile", &[file, 4, 0]), 0);
        // The host file is opened again after a state.
        let state = app.save_state().unwrap();
        app.load_state(&state).unwrap();
        assert!(app.process.files.open.is_empty());
        let args = [BUF, 1, 4, file, 0, 0];
        assert_eq!(call(&mut app, "FSReadFile", &args), 4);
        assert_eq!(app.process.mem.view(BUF, 4).unwrap(), b"4567");
        assert_eq!(call(&mut app, "FSGetPosFile", &[file, OUT, 0]), 0);
        assert_eq!(app.process.mem.word(OUT), 8);
        assert_eq!(call(&mut app, "FSGetStatFile", &[file, BUF, 0]), 0);
        assert_eq!(app.process.mem.word(BUF), 0x0100_0000);
        assert_eq!(app.process.mem.word(BUF + 0x10), 10);
        assert_eq!(call(&mut app, "FSCloseFile", &[file, 0]), 0);
        assert_eq!(call(&mut app, "FSCloseFile", &[file, 0]), FATAL);

        assert_eq!(open(&mut app, "a.bin", "w"), Err(-10));
        assert_eq!(open(&mut app, "/vol/content/Sub", "r"), Err(-7));
        assert_eq!(open(&mut app, "../../../x", "r"), Err(-6));
        assert_eq!(hle(&mut app, "FSGetLastError", &[CLIENT]) as i32, -0x30017);

        let path = text(&mut app, P, "..");
        assert_eq!(call(&mut app, "FSOpenDir", &[path, OUT, 0]), 0);
        let list = app.process.mem.word(OUT);
        for _ in 0..2 {
            assert_eq!(call(&mut app, "FSReadDir", &[list, BUF, 0]), 0);
            assert_eq!(app.process.mem.word(BUF), 0x8000_0000);
            assert_eq!(app.process.mem.string(BUF + 0x64).unwrap(), "Sub");
            assert_eq!(call(&mut app, "FSReadDir", &[list, BUF, 0]), END);
            assert_eq!(call(&mut app, "FSRewindDir", &[list, 0]), 0);
        }
        assert_eq!(call(&mut app, "FSCloseDir", &[list, 0]), 0);
        let args = [0, OUT, 0];
        assert_eq!(call(&mut app, "FSGetMountSource", &args), END);
    }

    #[test]
    fn an_sd_card_is_a_folder_of_the_host() {
        let (dir, host) = (Temp::new("card"), Temp::new("card-host"));
        let card = host.0.join("card");
        let mut app = titled(&dir);
        let find = |app: &mut WiiU| call(app, "FSGetMountSource", &[0, BUF, 0]);
        assert_eq!(find(&mut app), END);
        assert_eq!(open(&mut app, "/vol/external01/a", "w"), Err(-6));
        assert!(app.set_sd_dir(dir.0.join("content/card")).is_err());
        app.set_sd_dir(card.clone()).unwrap();
        app.process.mem.fill(BUF, 0x300, 7).unwrap();
        assert_eq!(find(&mut app), 0);
        // A title has less room for it than the header says.
        assert_eq!(app.process.mem.view(BUF, 0x300).unwrap(), [7; 0x300]);
        assert_eq!(call(&mut app, "FSMount", &[BUF, OUT, 64, 0]), 0);
        assert_eq!(app.process.mem.string(OUT).unwrap(), "/vol/external01");

        let path = text(&mut app, P, "/vol/external01/Shots");
        assert_eq!(call(&mut app, "FSMakeDir", &[path, 0]), 0);
        let file = open(&mut app, "/vol/external01/shots/a.jpg", "w+").unwrap();
        app.process.mem.put(BUF, b"picture").unwrap();
        assert_eq!(call(&mut app, "FSWriteFile", &[BUF, 1, 7, file, 0, 0]), 7);
        assert_eq!(std::fs::read(card.join("Shots/a.jpg")).unwrap(), b"picture");
        // The file is opened again after a state.
        let state = app.save_state().unwrap();
        app.load_state(&state).unwrap();
        let args = [BUF, 1, 9, 3, file, 0, 0];
        assert_eq!(call(&mut app, "FSReadFileWithPos", &args), 4);
        assert_eq!(app.process.mem.view(BUF, 4).unwrap(), b"ture");
        assert_eq!(call(&mut app, "FSIsEof", &[file, 0]), END);
        let path = text(&mut app, P, "/vol/external01/SHOTS/A.jpg");
        assert_eq!(call(&mut app, "FSRemove", &[path, 0]), -4);
        assert_eq!(call(&mut app, "FSCloseFile", &[file, 0]), 0);

        let path = text(&mut app, P, "/vol/external01/shots");
        assert_eq!(call(&mut app, "FSOpenDir", &[path, OUT, 0]), 0);
        let list = app.process.mem.word(OUT);
        assert_eq!(call(&mut app, "FSReadDir", &[list, BUF, 0]), 0);
        assert_eq!(app.process.mem.string(BUF + 0x64).unwrap(), "a.jpg");
        assert_eq!(app.process.mem.word(BUF + 0x10), 7);
        assert_eq!(call(&mut app, "FSReadDir", &[list, BUF, 0]), END);
        assert_eq!(call(&mut app, "FSRemove", &[path, 0]), -9, "not empty");
        // Nothing outside of the folder and no device of the host.
        for name in ["../x", "a:b", "nul", "com1.txt", "a\\b", "x."] {
            let path = format!("/vol/external01/{name}");
            assert_eq!(open(&mut app, &path, "w"), Err(-6), "{name}");
        }
        assert_eq!(std::fs::read_dir(&host.0).unwrap().count(), 3);
    }

    #[test]
    fn completions_arrive_in_queues_and_callbacks() {
        let dir = Temp::new("async");
        let mut app = titled(&dir);
        let file = open(&mut app, "/vol/content/Sub/a.bin", "r").unwrap();
        let (queue, slots, data) = (P + 0x400, P + 0x500, P + 0x600);
        hle(&mut app, "OSInitMessageQueue", &[queue, slots, 1]);
        for (i, v) in [0, 77, queue].into_iter().enumerate() {
            app.process.mem.set(data + i as u32 * 4, v);
        }
        // The descriptor is the tenth argument, on the stack.
        let args = [BUF, 1, 10, 3, file, 0, 0, data];
        assert_eq!(call(&mut app, "FSReadFileWithPosAsync", &args), 0);
        assert_eq!(call(&mut app, "FSReadFileWithPosAsync", &args), 0);
        assert_eq!(hle(&mut app, "OSReceiveMessage", &[queue, P + 0x700, 0]), 0);
        // The call survives a state and wakes a thread that waits.
        let state = app.save_state().unwrap();
        app.load_state(&state).unwrap();
        for _ in 0..2 {
            hle(&mut app, "OSReceiveMessage", &[queue, P + 0x700, 1]);
            until(&mut app, THREAD);
            // The call is repeated after the wait.
            let received = hle(&mut app, "OSReceiveMessage", &[queue, P + 0x700, 1]);
            assert_eq!(received, 1);
            assert_eq!(app.process.mem.word(P + 0x70c), MESSAGE);
            let result = hle(&mut app, "FSGetAsyncResult", &[P + 0x700]);
            assert_eq!(result, ((BLOCK + 63) & !63) + RESULT);
            let m = &mut app.process.mem;
            let words = [0, 4, 8, 0x1c, 0x20, 0x24].map(|i| m.word(result + i));
            assert_eq!(words, [0, 77, queue, CLIENT, BLOCK, 7]);
            assert_eq!(m.view(BUF, 7).unwrap(), b"3456789");
        }

        // Without a queue the system calls the function.
        let code = P + 0x800;
        for (i, op) in [
            0x3c80_1100u32, // lis r4, 0x1100, replaces the block
            0x9064_0900,    // stw r3, 0x900(r4)
            0x90a4_0904,    // stw r5, 0x904(r4)
            0x90c4_0908,    // stw r6, 0x908(r4)
            0x4e80_0020,    // blr
        ]
        .into_iter()
        .enumerate()
        {
            app.process.mem.set(code + i as u32 * 4, op);
        }
        app.process.mem.set(data, code);
        app.process.mem.set(data + 8, 0);
        let path = text(&mut app, P, "none");
        let args = [path, BUF, 0, data];
        assert_eq!(call(&mut app, "FSGetStatAsync", &args), 0);
        assert_eq!(app.process.mem.word(P + 0x900), 0, "not before the return");
        for _ in 0..200 {
            app.run_slice(100_000).unwrap();
        }
        let m = &mut app.process.mem;
        let words = [0, 4, 8].map(|i| m.word(P + 0x900 + i));
        assert_eq!(words, [CLIENT, -6i32 as u32, 77]);
    }

    #[test]
    fn large_reads_take_time() {
        let dir = Temp::new("time");
        let mut app = titled(&dir);
        std::fs::write(dir.0.join("content/big"), vec![7; 1 << 20]).unwrap();
        let file = open(&mut app, "/vol/content/big", "r").unwrap();
        let start = app.cycles();
        let args = [BUF, 1, 2 << 20, file, 0, 0];
        assert_eq!(call(&mut app, "FSReadFile", &args), 1 << 20);
        until(&mut app, THREAD);
        assert!(app.cycles() - start >= SEEK + (RATE << 20));
        assert_eq!(app.process.cpu.gpr[3], 1 << 20);
        assert_eq!(app.process.mem.word(BUF + (1 << 20) - 4), 0x0707_0707);
    }

    #[test]
    fn data_arrives_with_the_completion() {
        let dir = Temp::new("arrival");
        let mut app = titled(&dir);
        std::fs::write(dir.0.join("content/big"), vec![7; 1 << 20]).unwrap();
        let file = open(&mut app, "/vol/content/big", "r").unwrap();
        let (wait, go) = std::sync::mpsc::channel::<()>();
        // The drive of the host is busy with something else.
        let slow = move || {
            let _ = go.recv();
            Ok(Vec::new())
        };
        let _other = app.process.files.ahead.fetch(Box::new(slow));
        let data = P + 0x600;
        for (i, v) in [0, 0, P + 0x400].into_iter().enumerate() {
            app.process.mem.set(data + i as u32 * 4, v);
        }
        hle(&mut app, "OSInitMessageQueue", &[P + 0x400, P + 0x500, 8]);
        let read = |app: &mut WiiU| {
            for (i, v) in [data, 0].into_iter().enumerate() {
                let at = app.process.cpu.gpr[1] + 8 + i as u32 * 4;
                app.process.mem.set(at, v);
            }
            let args = [CLIENT, BLOCK, BUF, 1, 1 << 20, file, 0, 0];
            hle(app, "FSReadFileAsync", &args)
        };
        app.process.mem.set(BUF, 1);
        assert_eq!(read(&mut app), 0);
        // The title goes on although nothing was read.
        let when = app.process.files.pending[0].when;
        assert_eq!(app.process.finish_files(when - 1).unwrap(), Some(when));
        assert_eq!(app.process.mem.word(BUF), 1);
        wait.send(()).unwrap();
        // A state does not depend on files that are on their way.
        let state = app.save_state().unwrap();
        app.process.mem.set(BUF, 1);
        app.load_state(&state).unwrap();
        assert_eq!(app.process.mem.word(BUF), 0x0707_0707);
        assert_eq!(app.process.finish_files(when).unwrap(), None);
        let args = [P + 0x400, P + 0x700, 0];
        assert_eq!(hle(&mut app, "OSReceiveMessage", &args), 1);
        let result = app.process.mem.word(P + 0x700);
        assert_eq!(app.process.mem.word(result + 0x24), 1 << 20);
    }

    #[test]
    fn a_cache_folder_changes_nothing_for_the_title() {
        let dir = Temp::new("cached");
        let cache = Temp::new("cache-host");
        let session = |on: bool| {
            let mut app = titled(&dir);
            app.set_clock(86_400);
            std::fs::write(dir.0.join("content/big"), vec![7; 1 << 20]).unwrap();
            if on {
                assert!(app.set_cache_dir(dir.0.join("content/cache")).is_err());
                app.set_cache_dir(cache.0.join("new")).unwrap();
            }
            let file = open(&mut app, "/vol/content/big", "r").unwrap();
            let args = [BUF, 1, 600_000, file, 0, 0];
            assert_eq!(call(&mut app, "FSReadFile", &args), 600_000);
            until(&mut app, THREAD);
            // The host file is opened again after a state, now in the middle.
            let state = app.save_state().unwrap();
            app.load_state(&state).unwrap();
            assert_eq!(call(&mut app, "FSReadFile", &args), (1 << 20) - 600_000);
            until(&mut app, THREAD);
            assert_eq!(call(&mut app, "FSCloseFile", &[file, 0]), 0);
            (app.cycles(), app.digest())
        };
        let without = session(false);
        // The second session with it has the list of the first one.
        for _ in 0..2 {
            assert_eq!(session(true), without);
        }
        assert!(!dir.0.join("content/cache").exists());
        assert_ne!(std::fs::read_dir(cache.0.join("new")).unwrap().count(), 0);
    }

    #[test]
    fn saves_reach_the_host_folder() {
        let dir = Temp::new("saves");
        let mut app = titled(&dir);
        assert!(app.set_save_dir(dir.0.join("content/save")).is_err());
        assert!(app.set_save_dir(dir.0.join("save")).is_err());
        let host = Temp::new("host");
        let folder = host.0.join("save");
        app.set_save_dir(folder.clone()).unwrap();
        assert!(!folder.exists());

        text(&mut app, BUF, "payload");
        let (name, mode) = (text(&mut app, P, "dir"), text(&mut app, P + 0x80, "w+"));
        assert_eq!(call(&mut app, "SAVEMakeDir", &[1, name, 0]), 0);
        assert_eq!(call(&mut app, "SAVEMakeDir", &[1, name, 0]), -5);
        let name = text(&mut app, P, "dir/x.bin");
        assert_eq!(
            call(&mut app, "SAVEOpenFile", &[0xfe, name, mode, OUT, 0]),
            0
        );
        let file = app.process.mem.word(OUT);
        let args = [BUF, 1, 7, file, 0, 0];
        assert_eq!(call(&mut app, "FSWriteFile", &args), 7);
        let args = [BUF, 1, 2, 9, file, 0, 0];
        assert_eq!(call(&mut app, "FSWriteFileWithPos", &args), 2);
        let x = folder.join("80000001/dir/x.bin");
        assert!(!x.exists());
        assert_eq!(call(&mut app, "SAVEFlushQuota", &[1, 0]), 0);
        assert_eq!(std::fs::read(&x).unwrap(), b"payload\0\0pa");
        assert_eq!(call(&mut app, "FSSetPosFile", &[file, 3, 0]), 0);
        assert_eq!(call(&mut app, "FSTruncateFile", &[file, 0]), 0);
        assert_eq!(call(&mut app, "FSCloseFile", &[file, 0]), 0);
        // The application flushes its quota when the save is complete.
        app.flush_saves().unwrap();
        assert_eq!(std::fs::read(&x).unwrap(), b"payload\0\0pa");
        assert_eq!(call(&mut app, "SAVEFlushQuota", &[1, 0]), 0);
        assert_eq!(std::fs::read(&x).unwrap(), b"pay");
        assert_eq!(app.save_error(), None);
        let state = app.save_state().unwrap();

        // Through the path of the volume, with another name.
        let to = text(&mut app, P + 0x40, "/vol/save/80000001/y.bin");
        let from = text(&mut app, P, "/vol/save/80000001/dir/x.bin");
        assert_eq!(call(&mut app, "FSRename", &[from, to, 0]), 0);
        let path = text(&mut app, P, "/vol/save/80000001/dir");
        assert_eq!(call(&mut app, "FSFlushQuota", &[path, 0]), 0);
        assert!(!x.exists() && folder.join("80000001/y.bin").exists());

        // Another start sees the files. A state brings its own.
        let mut app = titled(&dir);
        app.set_save_dir(folder.clone()).unwrap();
        assert!(open(&mut app, "/vol/save/80000001/y.bin", "r").is_ok());
        app.load_state(&state).unwrap();
        assert!(open(&mut app, "/vol/save/80000001/y.bin", "r").is_err());
        app.flush_saves().unwrap();
        assert!(!x.exists());
        assert_eq!(call(&mut app, "SAVEFlushQuota", &[1, 0]), 0);
        assert!(x.exists() && !folder.join("80000001/y.bin").exists());
        let own = app.process.title;
        let name = text(&mut app, P, "dir/x.bin");
        let mode = text(&mut app, P + 0x80, "r");
        for (id, status) in [(own, 0), (own + 1, -6)] {
            let args = [(id >> 32) as u32, id as u32, 1, name, mode, OUT, 0];
            assert_eq!(
                call(&mut app, "SAVEOpenFileOtherApplication", &args),
                status
            );
        }
    }

    #[test]
    fn messages_keep_the_order_of_their_commands() {
        let dir = Temp::new("sequence");
        let mut app = titled(&dir);
        let file = open(&mut app, "/vol/content/Sub/a.bin", "r").unwrap();
        let (queue, data) = (P + 0x400, P + 0x600);
        hle(&mut app, "OSInitMessageQueue", &[queue, P + 0x500, 1]);
        for (i, v) in [0, 0, queue].into_iter().enumerate() {
            app.process.mem.set(data + i as u32 * 4, v);
        }
        // Each command returns another number of bytes.
        let command = |app: &mut WiiU, n: u32| {
            for (i, v) in [0, data].into_iter().enumerate() {
                let at = app.process.cpu.gpr[1] + 8 + i as u32 * 4;
                app.process.mem.set(at, v);
            }
            let args = [CLIENT, BLOCK + n * 0x1000, BUF, 1, n, 0, file, 0];
            assert_eq!(hle(app, "FSReadFileWithPosAsync", &args), 0);
        };
        // The number of bytes that the next message reports.
        let received = |app: &mut WiiU| {
            if hle(app, "OSReceiveMessage", &[queue, P + 0x700, 0]) == 0 {
                return None;
            }
            let result = app.process.mem.word(P + 0x700);
            Some(app.process.mem.word(result + 0x24))
        };
        for n in 1..=3 {
            command(&mut app, n);
        }
        // The queue has space for one message. The second one finds it full.
        let due = app.process.files.pending[2].when;
        let next = app.process.finish_files(due).unwrap().unwrap();
        assert!(next > due);
        assert_eq!(app.process.files.pending.len(), 2);
        assert_eq!(received(&mut app), Some(1));
        // A later command that is due before the next try has to wait as well.
        app.process.files.pending[1].when = due;
        let state = app.save_state().unwrap();
        app.process.finish_files(next - 1).unwrap();
        assert_eq!(received(&mut app), None);
        app.load_state(&state).unwrap();
        let last = app.process.finish_files(next).unwrap().unwrap();
        assert_eq!(received(&mut app), Some(2));
        assert_eq!(app.process.finish_files(last).unwrap(), None);
        assert_eq!(received(&mut app), Some(3));
    }

    #[test]
    fn unfinished_files_do_not_replace_saves() {
        let dir = Temp::new("unfinished");
        let host = Temp::new("unfinished-host");
        let mut app = titled(&dir);
        app.set_save_dir(host.0.clone()).unwrap();
        let write = |app: &mut WiiU, file: u32, data: &str| {
            text(app, BUF, data);
            let args = [BUF, 1, data.len() as u32, file, 0, 0];
            assert_eq!(call(app, "FSWriteFile", &args), data.len() as i32);
        };
        let stored = |name: &str| std::fs::read(host.0.join("common").join(name)).ok();
        let rest = |app: &mut WiiU| {
            let time = app.process.file_time();
            app.process.files.settle(time + 3_000_000);
        };
        let a = open(&mut app, "/vol/save/common/a", "w").unwrap();
        write(&mut app, a, "complete");
        rest(&mut app);
        assert_eq!(stored("a"), None);
        assert_eq!(call(&mut app, "FSCloseFile", &[a, 0]), 0);
        rest(&mut app);
        assert_eq!(stored("a").unwrap(), b"complete");
        // The emulator closes in the middle of the next save.
        let a = open(&mut app, "/vol/save/common/a", "w").unwrap();
        write(&mut app, a, "ha");
        let b = open(&mut app, "/vol/save/common/b", "w").unwrap();
        write(&mut app, b, "b");
        assert_eq!(call(&mut app, "FSFlushFile", &[b, 0]), 0);
        app.flush_saves().unwrap();
        assert_eq!(
            (stored("a").unwrap(), stored("b")),
            (b"complete".into(), None)
        );
        write(&mut app, a, "lf");
        let path = text(&mut app, P, "/vol/save/common");
        assert_eq!(call(&mut app, "FSRollbackQuota", &[path, 0]), -4);
        assert_eq!(call(&mut app, "FSFlushQuota", &[path, 0]), 0);
        assert_eq!(stored("a").unwrap(), b"half");
        assert_eq!(stored("b").unwrap(), b"b");
        // A rollback, also with the undo data from a state.
        write(&mut app, a, "way");
        for file in [a, b] {
            assert_eq!(call(&mut app, "FSCloseFile", &[file, 0]), 0);
        }
        let state = app.save_state().unwrap();
        app.load_state(&state).unwrap();
        app.flush_saves().unwrap();
        assert_eq!(call(&mut app, "SAVERollbackQuota", &[0xff, 0]), 0);
        assert_eq!(stored("a").unwrap(), b"half");
        let a = open(&mut app, "/vol/save/common/a", "r").unwrap();
        let args = [BUF, 1, 16, a, 0, 0];
        assert_eq!(call(&mut app, "FSReadFile", &args), 4);
        let path = text(&mut app, P, "/vol/content");
        assert_eq!(call(&mut app, "FSFlushQuota", &[path, 0]), -14);
        let path = text(&mut app, P, "/vol/none");
        assert_eq!(call(&mut app, "FSFlushQuota", &[path, 0]), -6);
    }

    #[test]
    fn each_error_has_its_code() {
        let dir = Temp::new("errors");
        let mut app = titled(&dir);
        let last = |app: &mut WiiU| hle(app, "FSGetLastError", &[CLIENT]) as i32;
        let r = open(&mut app, "/vol/content/Sub/a.bin", "r").unwrap();
        let w = open(&mut app, "/vol/save/common/w", "w").unwrap();
        for (name, args) in [
            ("FSWriteFile", vec![BUF, 1, 1, r, 0, 0]),
            ("FSReadFile", vec![BUF, 1, 1, w, 0, 0]),
            ("FSAppendFile", vec![1, 1, r, 0]),
            ("FSTruncateFile", vec![r, 0]),
        ] {
            assert_eq!(call(&mut app, name, &args), -9, "{name}");
            assert_eq!(last(&mut app), ACCESS);
        }
        assert_eq!(call(&mut app, "FSCloseFile", &[99, 0]), FATAL);
        assert_eq!(last(&mut app), INVALID_FILE);
        assert_eq!(call(&mut app, "FSCloseDir", &[99, 0]), FATAL);
        assert_eq!(last(&mut app), INVALID_DIR);
        let args = [BUF, 1, 20, r, 0, 0];
        assert_eq!(call(&mut app, "FSReadFile", &args), 10);
        assert_eq!(last(&mut app), OK);
        assert_eq!(call(&mut app, "FSIsEof", &[r, 0]), END);
        assert_eq!(last(&mut app), END_OF_FILE);
        let path = text(&mut app, P, "/vol/save/common/w");
        assert_eq!(call(&mut app, "FSRemove", &[path, 0]), -4);
        assert_eq!(call(&mut app, "FSRename", &[path, path, 0]), -4);
        let path = text(&mut app, P, "/vol/save/common/d");
        assert_eq!(call(&mut app, "FSMakeDir", &[path, 0]), 0);
        let inner = text(&mut app, P + 0x40, "/vol/save/common/d/e");
        assert_eq!(call(&mut app, "FSMakeDir", &[inner, 0]), 0);
        assert_eq!(call(&mut app, "FSRemove", &[path, 0]), -9);
        assert_eq!(last(&mut app), NOT_EMPTY);
        let inner = text(&mut app, P + 0x40, "/vol/save/common/w/e");
        assert_eq!(call(&mut app, "FSMakeDir", &[inner, 0]), -8);
        // All files, then all directories.
        let mut result = Ok(0);
        while result.is_ok() {
            result = open(&mut app, "/vol/content/Sub/a.bin", "r");
        }
        assert_eq!((result, last(&mut app)), (Err(-3), MAX_FILES));
        let path = text(&mut app, P, "/vol/save/common/d");
        while call(&mut app, "FSOpenDir", &[path, OUT, 0]) == 0 {}
        assert_eq!(last(&mut app), MAX_DIRS);
    }

    #[test]
    fn files_have_space_modes_and_times() {
        let dir = Temp::new("stat");
        let mut app = titled(&dir);
        app.process.files.saves.limit([Some(1000), Some(5000)]);
        app.set_clock(86_400);
        let (path, mode) = (text(&mut app, P, "/vol/save/common/x"), P + 0x80);
        text(&mut app, mode, "w");
        let long = |app: &mut WiiU, at: u32| app.process.mem.long(at);
        let args = [path, mode, 0x600, 2, 1001, OUT, 0];
        assert_eq!(call(&mut app, "FSOpenFileEx", &args), -12);
        let args = [path, mode, 0x600, 2, 300, OUT, 0];
        assert_eq!(call(&mut app, "FSOpenFileEx", &args), 0);
        let file = app.process.mem.word(OUT);
        assert_eq!(call(&mut app, "FSAppendFile", &[10, 20, file, 0]), 20);
        let write = [BUF, 1, 100, file, 0, 0];
        assert_eq!(call(&mut app, "FSWriteFile", &write), 100);
        let words = |app: &mut WiiU| {
            assert_eq!(call(app, "FSGetStatFile", &[file, BUF, 0]), 0);
            [0, 4, 0x10, 0x14].map(|i| app.process.mem.word(BUF + i))
        };
        assert_eq!(words(&mut app), [0x0100_0000, 0x600, 100, 500]);
        assert_eq!(call(&mut app, "SAVEGetFreeSpaceSize", &[0xff, OUT, 0]), 0);
        assert_eq!(long(&mut app, OUT), 500);
        assert_eq!(call(&mut app, "FSChangeMode", &[path, 0x066, 0x0f0, 0]), 0);
        let args = [0xff, P + 0x40, 0x004, 0];
        text(&mut app, P + 0x40, "x");
        assert_eq!(call(&mut app, "SAVEChangeGroupAndOthersMode", &args), 0);
        assert_eq!(call(&mut app, "FSTruncateFile", &[file, 0]), 0);
        assert_eq!(words(&mut app), [0x0100_0000, 0x604, 100, 100]);
        // One day after 2000-01-01.
        let time = long(&mut app, BUF + 0x2c);
        assert_eq!(time / 1_000_000, DECADES + 86_400);
        let args = [(time >> 32) as u32, time as u32, OUT];
        hle(&mut app, "FSTimeToCalendarTime", &args);
        let date = [12, 16, 20].map(|i| app.process.mem.word(OUT + i));
        assert_eq!(date, [2, 0, 2000]);
        hle(&mut app, "FSTimeToCalendarTime", &[0, 0, OUT]);
        assert_eq!(app.process.mem.word(OUT + 20), 1980);
        // The directory shows the same as the file, and the quota itself its size.
        let list = text(&mut app, P + 0x40, "/vol/save/common");
        assert_eq!(call(&mut app, "FSOpenDir", &[list, OUT, 0]), 0);
        let handle = app.process.mem.word(OUT);
        let entry = BUF + 0x400;
        assert_eq!(call(&mut app, "FSReadDir", &[handle, entry, 0]), 0);
        let m = &app.process.mem;
        assert_eq!(m.view(BUF, 0x64).unwrap(), m.view(entry, 0x64).unwrap());
        assert_eq!(call(&mut app, "FSGetStat", &[list, BUF, 0]), 0);
        assert_eq!(app.process.mem.word(BUF), 0xe000_0000);
        assert_eq!(long(&mut app, BUF + 0x18), 1000);
        let path = text(&mut app, P + 0x40, "/vol/save/80000001");
        assert_eq!(call(&mut app, "FSGetFreeSpaceSize", &[path, OUT, 0]), 0);
        assert_eq!(long(&mut app, OUT), 5000);
    }

    #[test]
    fn command_blocks_have_data_and_a_priority() {
        let dir = Temp::new("blocks");
        let mut app = titled(&dir);
        assert_eq!(hle(&mut app, "FSGetClientNum", &[]), 0);
        for client in [CLIENT, CLIENT + 0x2000, CLIENT] {
            hle(&mut app, "FSAddClient", &[client, 0]);
        }
        assert_eq!(hle(&mut app, "FSGetClientNum", &[]), 2);
        hle(&mut app, "FSDelClient", &[CLIENT + 0x2000, 0]);
        assert_eq!(hle(&mut app, "FSGetClientNum", &[]), 1);

        hle(&mut app, "FSInitCmdBlock", &[BLOCK]);
        assert_eq!(hle(&mut app, "FSGetCmdPriority", &[BLOCK]), 16);
        assert_eq!(hle(&mut app, "FSGetUserData", &[BLOCK]), 0);
        hle(&mut app, "FSSetUserData", &[BLOCK, 0x1234]);
        assert_eq!(
            hle(&mut app, "FSSetCmdPriority", &[BLOCK, 32]) as i32,
            FATAL
        );
        hle(&mut app, "FSSetCmdPriority", &[BLOCK, 3]);
        let state = app.save_state().unwrap();
        app.load_state(&state).unwrap();
        assert_eq!(hle(&mut app, "FSGetCmdPriority", &[BLOCK]), 3);
        assert_eq!(hle(&mut app, "FSGetUserData", &[BLOCK]), 0x1234);
        hle(&mut app, "FSInitCmdBlock", &[BLOCK]);
        assert_eq!(hle(&mut app, "FSGetCmdPriority", &[BLOCK]), 16);

        // Four reads of a megabyte. The third has a higher priority, the last one
        // belongs to another client.
        std::fs::write(dir.0.join("content/big"), vec![7; 1 << 20]).unwrap();
        let file = open(&mut app, "/vol/content/big", "r").unwrap();
        let (queue, data) = (P + 0x400, P + 0x600);
        hle(&mut app, "OSInitMessageQueue", &[queue, P + 0x500, 8]);
        for (i, v) in [0, 0, queue].into_iter().enumerate() {
            app.process.mem.set(data + i as u32 * 4, v);
        }
        let blocks = [0, 1, 2, 3].map(|n| BLOCK + n * 0x1000);
        hle(&mut app, "FSSetCmdPriority", &[blocks[2], 1]);
        for (i, block) in blocks.into_iter().enumerate() {
            for (i, v) in [0, data].into_iter().enumerate() {
                let at = app.process.cpu.gpr[1] + 8 + i as u32 * 4;
                app.process.mem.set(at, v);
            }
            let client = CLIENT + if i == 3 { 0x2000 } else { 0 };
            let args = [client, block, BUF, 1, 1 << 20, 0, file, 0];
            assert_eq!(hle(&mut app, "FSReadFileWithPosAsync", &args), 0);
        }
        app.process.mem.cycles += 1000;
        assert_eq!(hle(&mut app, "FSGetCurrentCmdBlock", &[CLIENT]), blocks[0]);
        assert_eq!(hle(&mut app, "FSGetCurrentCmdBlock", &[CLIENT + 0x2000]), 0);
        let mut order = Vec::new();
        let mut last = app.cycles();
        while let Some(when) = app.process.files.pending.iter().map(|c| c.when).min() {
            assert!(when - last >= (RATE << 20) - 2000);
            last = when;
            app.process.finish_files(when).unwrap();
            while hle(&mut app, "OSReceiveMessage", &[queue, P + 0x700, 0]) != 0 {
                let result = app.process.mem.word(P + 0x700);
                order.push(app.process.mem.word(result + 0x20));
            }
        }
        assert_eq!(order, [0, 2, 1, 3].map(|i| blocks[i]));
    }

    #[test]
    fn descriptors_come_after_the_arguments() {
        for (name, at) in [
            ("SAVEGetStat", 6),
            ("SAVEOpenFile", 7),
            ("SAVEFlushQuota", 4),
            ("SAVERollbackQuota", 4),
            ("SAVEGetFreeSpaceSize", 5),
            ("SAVEChangeGroupAndOthersMode", 6),
            ("SAVEGetStatOtherApplication", 8),
            ("SAVEOpenFileOtherApplication", 9),
            ("SAVEOpenFileOtherNormalApplication", 8),
            ("SAVEOpenFileOtherDemoApplicationVariation", 9),
            ("TEMPOpenFile", 8),
            ("TEMPRemove", 6),
            ("TEMPRename", 7),
            ("TEMPGetFreeSpaceSize", 6),
            ("TEMPChangeOthersMode", 7),
        ] {
            assert_eq!(async_argument(name), Some(at), "{name}");
            assert!(known(name) && known(&format!("{name}Async")));
        }
        // No such call exists, and it would have too many arguments.
        let dir = Temp::new("descriptors");
        let mut app = titled(&dir);
        let WiiU {
            process,
            content,
            imports,
            ..
        } = &mut app;
        let name = "SAVEOpenFileExOtherApplicationAsync";
        assert!(process.call(name, content, imports).is_err());
        assert!(!known("TEMPInit") && !known("TEMPShutdownTempDir"));
    }

    #[test]
    fn temporary_directories_are_separate() {
        let dir = Temp::new("temporary");
        let mut app = titled(&dir);
        let ids = [100, 50].map(|size| {
            hle(&mut app, "TEMPCreateAndInitTempDir", &[size, 0, OUT]);
            [0, 4].map(|i| app.process.mem.word(OUT + i))
        });
        let ([a, b], name) = ((ids[0], ids[1]).into(), text(&mut app, P, "f"));
        let mode = text(&mut app, P + 0x80, "w+");
        for id in [a, b] {
            let args: [u32; 6] = [id[0], id[1], name, mode, OUT, 0];
            assert_eq!(call(&mut app, "TEMPOpenFile", &args), 0);
            let file = app.process.mem.word(OUT);
            let args = [BUF, 1, 60, file, 0, 0];
            let expected = if id == a { 60 } else { -12 };
            assert_eq!(call(&mut app, "FSWriteFile", &args), expected);
        }
        assert_eq!(
            call(&mut app, "TEMPGetFreeSpaceSize", &[a[0], a[1], OUT, 0]),
            0
        );
        assert_eq!(app.process.mem.word(OUT + 4), 40);
        let sub = text(&mut app, P + 0x20, "sub");
        assert_eq!(call(&mut app, "TEMPMakeDir", &[a[0], a[1], sub, 0]), 0);
        assert_eq!(call(&mut app, "TEMPChangeDir", &[a[0], a[1], sub, 0]), 0);
        assert_eq!(call(&mut app, "TEMPChangeDir", &[b[0], b[1], sub, 0]), -6);
        let data = P + 0x600;
        app.process.mem.fill(data, 12, 0).unwrap();
        let args = [a[0], a[1], sub, 0, data];
        assert_eq!(call(&mut app, "TEMPRemoveAsync", &args), 0);
        assert_eq!(app.process.files.pending[0].status, 0);
        assert_eq!(call(&mut app, "TEMPOpenNewFile", &[]), -14);
        assert_eq!(hle(&mut app, "TEMPGetDirPath", &[b[0], b[1], BUF, 64]), 0);
        let path = app.process.mem.string(BUF).unwrap();
        assert!(open(&mut app, &format!("{path}/f"), "r").is_ok());
        assert_eq!(hle(&mut app, "TEMPShutdownTempDir", &b), 0);
        assert_eq!(hle(&mut app, "TEMPShutdownTempDir", &b) as i32, -6);
        assert_eq!(open(&mut app, &format!("{path}/f"), "r"), Err(-6));
        let name = text(&mut app, P, "f");
        let args = [a[0], a[1], name, BUF, 0];
        assert_eq!(call(&mut app, "TEMPGetStat", &args), 0);
        assert_eq!(app.process.mem.word(BUF + 0x10), 60);
    }

    #[test]
    fn saves_of_other_applications_have_numbers() {
        let dir = Temp::new("other");
        let mut app = titled(&dir);
        let old = app.process.title;
        let name = text(&mut app, P, "/");
        for (id, call_name, args, status) in [
            (
                0x0005_0000_1012_3402,
                "NormalApplicationVariation",
                vec![0x1234, 2, 1],
                0,
            ),
            (
                0x0005_0000_1012_3400,
                "NormalApplication",
                vec![0x1234, 1],
                0,
            ),
            (
                0x0005_0000_1012_3400,
                "DemoApplication",
                vec![0x1234, 1],
                -6,
            ),
            (0x0005_0002_1012_3400, "DemoApplication", vec![0x1234, 1], 0),
            (
                old,
                "Application",
                vec![(old >> 32) as u32, old as u32, 1],
                0,
            ),
        ] {
            app.process.title = id;
            let args = [args, vec![name, BUF, 0]].concat();
            let call_name = format!("SAVEGetStatOther{call_name}");
            assert_eq!(call(&mut app, &call_name, &args), status, "{call_name}");
        }
    }

    #[test]
    fn states_with_bad_handles_are_refused() {
        let dir = Temp::new("handles");
        let mut app = titled(&dir);
        let good = app.save_state().unwrap();
        for (path, save) in [
            ("/vol/save", true),
            ("/vol/save/common", true),
            ("/vol/save/../content/x", true),
            ("/vol/content/a", true),
            ("/vol/save/common/a", false),
            ("/dev/x", false),
        ] {
            let handle = Handle {
                path: path.to_owned(),
                pos: u64::MAX,
                size: 0,
                save,
                read: true,
                write: false,
                append: false,
                dirty: false,
            };
            app.process.files.handles.insert(1, handle);
            let state = app.save_state().unwrap();
            assert!(app.load_state(&state).is_err(), "{path}");
            app.load_state(&good).unwrap();
        }
    }
}
