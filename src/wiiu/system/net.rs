//! An offline network: curl transfers that find no host, and the parts of the socket
//! library that need no connection. Nothing here ever touches the network of the host.
//!
//! References: the public interface of libcurl (curl.h, multi.h), the POSIX socket
//! interface and the WUT headers nsysnet/_socket.h and _netdb.h.
//!
//! Assumptions:
//! - A transfer ends at its first turn with CURLE_COULDNT_RESOLVE_HOST. No callback runs.
//! - `inet_ntoa` gets its structure by address.
use super::*;

const NO_HOST: u32 = 6;
const BAD_ARGUMENT: u32 = 43;
const UNKNOWN_OPTION: u32 = 48;
/// Limit of libcurl for the length of a text.
const LONGEST_TEXT: u32 = 8_000_000;
/// CURLOPT_PRIVATE.
const PRIVATE: u32 = 10103;
/// Kinds of information by the type in its upper bits.
const INFO_TEXT: u32 = 0x10_0000;
const INFO_DOUBLE: u32 = 0x30_0000;
const INFO_TYPE: u32 = 0xf0_0000;
const INFO_PRIVATE: u32 = INFO_TEXT + 21;

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Net {
    /// Easy handles with their private pointer.
    easy: BTreeMap<u32, u32>,
    /// Multi handles.
    multi: BTreeMap<u32, Multi>,
    text: u32,
}
#[derive(Default, Serialize, Deserialize)]
struct Multi {
    /// Transfers and whether they have ended.
    transfers: BTreeMap<u32, bool>,
    messages: std::collections::VecDeque<u32>,
}

impl Process {
    pub(super) fn net_call(
        &mut self,
        name: &str,
        [a, b, c, d, e, ..]: [u32; 8],
    ) -> Result<Option<Outcome>, String> {
        let value = match name {
            "curl_easy_init" | "mw_curl_easy_init" => {
                let p = self.keep(32);
                if p != 0 {
                    self.system.net.easy.insert(p, 0);
                }
                p
            }
            "curl_easy_duphandle" => {
                let Some(&private) = self.system.net.easy.get(&a) else {
                    return Ok(Some(Outcome::Value(0)));
                };
                let p = self.keep(32);
                if p != 0 {
                    self.system.net.easy.insert(p, private);
                }
                p
            }
            "curl_easy_cleanup" => {
                for multi in self.system.net.multi.values_mut() {
                    multi.remove(a);
                }
                if self.system.net.easy.remove(&a).is_some() {
                    self.drop_kept(a);
                }
                0
            }
            "curl_easy_reset" => {
                if let Some(private) = self.system.net.easy.get_mut(&a) {
                    *private = 0;
                }
                0
            }
            "curl_easy_setopt" => match self.system.net.easy.get_mut(&a) {
                Some(private) => {
                    if b == PRIVATE {
                        *private = c;
                    }
                    0
                }
                None => BAD_ARGUMENT,
            },
            "curl_easy_perform" => {
                if self.system.net.easy.contains_key(&a) {
                    NO_HOST
                } else {
                    BAD_ARGUMENT
                }
            }
            "curl_easy_getinfo" => {
                let Some(&private) = self.system.net.easy.get(&a) else {
                    return Ok(Some(Outcome::Value(BAD_ARGUMENT)));
                };
                // Texts and lists are missing, and all numbers are 0.
                let mut data = [0; 8];
                if b == INFO_PRIVATE {
                    data[..4].copy_from_slice(&private.to_be_bytes());
                }
                let len = match b & INFO_TYPE {
                    INFO_DOUBLE => 8,
                    0 => return Ok(Some(Outcome::Value(UNKNOWN_OPTION))),
                    _ => 4,
                };
                if c != 0 && self.give(c, &data[..len]) {
                    0
                } else {
                    BAD_ARGUMENT
                }
            }
            "curl_easy_strerror" | "curl_multi_strerror" | "curl_share_strerror" => text_at(3),
            "curl_easy_escape" | "curl_escape" => {
                let (from, len) = if name == "curl_escape" {
                    (a, b)
                } else {
                    (b, c)
                };
                let mut text = self.mem.string(from).unwrap_or_default().into_bytes();
                if len > LONGEST_TEXT {
                    return Ok(Some(Outcome::Value(0)));
                }
                if len != 0 {
                    text = self.mem.view(from, len as usize)?.to_vec();
                }
                let mut out = Vec::with_capacity(text.len() * 3 + 1);
                for v in text {
                    if v.is_ascii_alphanumeric() || b"-._~".contains(&v) {
                        out.push(v);
                    } else {
                        let digit = |v: u8| b"0123456789ABCDEF"[usize::from(v & 15)];
                        out.extend([b'%', digit(v >> 4), digit(v)]);
                    }
                }
                out.push(0);
                let p = self.keep(out.len() as u32);
                if p != 0 {
                    self.mem.put(p, &out)?;
                }
                p
            }
            "curl_free" => {
                self.drop_kept(a);
                0
            }
            "curl_slist_append" => {
                let mut text = self.mem.string(b)?.into_bytes();
                text.push(0);
                let node = self.keep(8 + text.len() as u32);
                if node == 0 {
                    return Ok(Some(Outcome::Value(0)));
                }
                self.mem.set(node, node + 8);
                self.mem.set(node + 4, 0);
                self.mem.put(node + 8, &text)?;
                let last = self.list(a).pop();
                if let Some(last) = last {
                    self.mem.set(last + 4, node);
                    a
                } else {
                    node
                }
            }
            "curl_slist_free_all" => {
                for node in self.list(a) {
                    self.drop_kept(node);
                }
                0
            }
            // Curl shares nothing here, so the handle is only an address.
            "curl_share_init" => self.keep(32),

            "curl_multi_init" => {
                // The message for the application is in the block.
                let p = self.keep(32);
                if p != 0 {
                    self.system.net.multi.insert(p, Multi::default());
                }
                p
            }
            _ if name.starts_with("curl_multi_") => {
                return Ok(self.multi_call(name, [a, b, c, d, e]));
            }

            "select" => {
                if c == 0 && b == 0 && d == 0 && e == 0 {
                    return Ok(Some(Outcome::Value(u32::MAX)));
                }
                // No socket exists, so none is ready.
                let bytes = (a as usize).min(1024).div_ceil(32) * 4;
                for set in [b, c, d] {
                    if set != 0 {
                        self.mem.fill(set, bytes, 0)?;
                    }
                }
                if e == 0 {
                    return Ok(Some(Outcome::Value(u32::MAX)));
                }
                let (secs, us) = (self.mem.word(e), self.mem.word(e.wrapping_add(4)));
                let us = u64::from(secs.min(1 << 20)) * 1_000_000 + u64::from(us.min(1 << 30));
                let end = self.mem.cycles + us * 62_156_250 / 1_000_000 * memory::TICK;
                self.cpu.gpr[3] = 0;
                return Ok(Some(self.block(Wait::Sleep, None, end)));
            }
            "inet_ntoa" | "inet_ntoa_r" | "inet_ntop" => {
                let from = if name == "inet_ntop" { b } else { a };
                let mut raw = from.to_be_bytes();
                let _ = self.mem.bytes(from, &mut raw);
                let [w, x, y, z] = raw;
                let text = format!("{w}.{x}.{y}.{z}\0");
                let to = match name {
                    "inet_ntoa_r" => b,
                    "inet_ntop" if a != 2 || (d as usize) < text.len() => {
                        return Ok(Some(Outcome::Value(0)));
                    }
                    "inet_ntop" => c,
                    _ => {
                        if self.system.net.text == 0 {
                            self.system.net.text = self.keep(32);
                        }
                        self.system.net.text
                    }
                };
                self.mem.put(to, text.as_bytes())?;
                to
            }
            "inet_pton" | "inet_aton" | "inet_addr" => {
                let from = if name == "inet_pton" { b } else { a };
                let text = self.mem.string(from).unwrap_or_default();
                let address = text.parse::<std::net::Ipv4Addr>().ok();
                match (name, address) {
                    ("inet_pton", _) if a != 2 => u32::MAX,
                    ("inet_addr", address) => address.map_or(u32::MAX, u32::from),
                    (_, None) => 0,
                    (_, Some(address)) => {
                        let to = if name == "inet_pton" { c } else { b };
                        self.mem.put(to, &address.octets())?;
                        1
                    }
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(Outcome::Value(value)))
    }
    /// Nodes of a list. It ends early if it is broken.
    pub(super) fn list(&mut self, mut node: u32) -> Vec<u32> {
        let mut nodes = Vec::new();
        while Memory::range(node, 8) && nodes.len() < 4096 {
            nodes.push(node);
            node = self.mem.word(node + 4);
        }
        nodes
    }
    fn multi_call(&mut self, name: &str, [a, b, c, d, e]: [u32; 5]) -> Option<Outcome> {
        const BAD_HANDLE: u32 = 1;
        const BAD_EASY: u32 = 2;
        const DONE: u32 = 1;
        if name == "curl_multi_cleanup" {
            return Some(Outcome::Value(
                if self.system.net.multi.remove(&a).is_some() {
                    self.drop_kept(a);
                    0
                } else {
                    BAD_HANDLE
                },
            ));
        }
        let known = self.system.net.easy.contains_key(&b);
        let Some(multi) = self.system.net.multi.get_mut(&a) else {
            let none = name == "curl_multi_info_read";
            return Some(Outcome::Value(if none { 0 } else { BAD_HANDLE }));
        };
        let value = match name {
            "curl_multi_add_handle" => {
                if known && !multi.transfers.contains_key(&b) {
                    multi.transfers.insert(b, false);
                    0
                } else {
                    BAD_EASY
                }
            }
            "curl_multi_remove_handle" => {
                multi.remove(b);
                if known { 0 } else { BAD_EASY }
            }
            "curl_multi_perform" => {
                for (easy, ended) in &mut multi.transfers {
                    if !std::mem::replace(ended, true) {
                        multi.messages.push_back(*easy);
                    }
                }
                self.mem.set(b, 0);
                0
            }
            "curl_multi_info_read" => {
                let easy = multi.messages.pop_front();
                let left = multi.messages.len() as u32;
                if b != 0 {
                    self.mem.set(b, left);
                }
                let Some(easy) = easy else {
                    return Some(Outcome::Value(0));
                };
                for (i, v) in [DONE, easy, NO_HOST].into_iter().enumerate() {
                    self.mem.set(a + i as u32 * 4, v);
                }
                a
            }
            // No descriptors are in use, and there is no reason to wait.
            "curl_multi_fdset" => {
                self.mem.set(e, u32::MAX);
                0
            }
            "curl_multi_timeout" => {
                let waiting = multi.transfers.values().any(|ended| !ended);
                self.mem.set(b, if waiting { 0 } else { u32::MAX });
                0
            }
            "curl_multi_wait" | "curl_multi_poll" => {
                let _ = (c, d);
                if e != 0 {
                    self.mem.set(e, 0);
                }
                0
            }
            _ => return None,
        };
        Some(Outcome::Value(value))
    }
}
impl Multi {
    fn remove(&mut self, easy: u32) {
        self.transfers.remove(&easy);
        self.messages.retain(|e| *e != easy);
    }
}
