//! Synthetic Cafe system configuration behind `UCOpen`, `UCReadSysConfig` and
//! `UCClose`. ABI: the public WUT header `include/coreinit/userconfig.h`
//! (v1.9.2, December 2026). Packed `UCSysConfig` (0x54 bytes): name[64] at
//! 0x00, access 0x40, dataType 0x44, error 0x48, dataSize 0x4C, data pointer
//! 0x50. UCDataType and UCErrors are the header's enums.
//!
//! Reported values use public enums of other WUT headers: language from
//! `nn::sl::Language` (include/nn/sl/sl_cpp.h), region from `nn::sl::Region`,
//! TV aspect and video region from `AVMTvAspectRatio` / `AVMTvVideoRegion`
//! and resolution from `AVMTvResolution` (include/avm/tv.h).
//!
//! Assumptions of this synthetic database, not measurements of hardware:
//! - `cafe.language` is the name that applications were seen to ask for. The country
//!   is assumed to be next to it, with the country codes of the Wii (WiiBrew). The other
//!   key names are this core's own. A name outside the table
//!   answers UC_ERROR_KEY_NOT_FOUND in its own entry and the other entries of
//!   the call are still answered.
//! - `parent.` and `p_acct1.` to `p_acct12.` are the restrictions of the console and of its
//!   accounts. Titles were seen to ask for them. All are off: 0 in the size that the
//!   title asks for.
//! - Choose the system region from title metadata, defaulting to Europe.
//!   Use a 16:9 1080p TV. Writes and deletes answer
//!   UC_ERROR_UNSUPPORTED and change nothing.
//! - UCOpen hands out the fixed handle 1 and UCClose only checks it; nothing
//!   is kept outside the process, so save states need no extra fields.
//! - Guest pointers are checked: a list, entry data or value outside
//!   application memory answers UC_ERROR_INVALID_PARAM rather than stopping
//!   the application or guessing.
use super::Memory;

/// Bytes of one `UCSysConfig` entry.
const SIZE: usize = 0x54;
const NAME: usize = 64;
const DATA_TYPE: usize = 0x44;
const ERROR: usize = 0x48;
const DATA_SIZE: usize = 0x4c;
const DATA: usize = 0x50;

/// The handle UCOpen returns.
const HANDLE: u32 = 1;

/// UCDataType values this module reads and reports.
const UNSIGNED_BYTE: u32 = 1;
const UNSIGNED_SHORT: u32 = 2;
const UNSIGNED_INT: u32 = 3;
const SIGNED_INT: u32 = 4;
/// A caller may ask without naming the type, or with the invalid marker.
const UNDEFINED: u32 = 0;
const INVALID: u32 = 0xff;

/// UCErrors values.
const UC_ERROR_OK: u32 = 0;
const UC_ERROR_INVALID_PARAM: u32 = (-0x200005i32) as u32;
const UC_ERROR_INVALID_TYPE: u32 = (-0x200006i32) as u32;
const UC_ERROR_UNSUPPORTED: u32 = (-0x200007i32) as u32;
const UC_ERROR_KEY_NOT_FOUND: u32 = (-0x200009i32) as u32;

/// Setting values, each from the public enum named beside it.
const LANGUAGE_ENGLISH: u32 = 1; // nn::sl::Language::English
const REGION_EUROPE: u32 = 2; // nn::sl::Region::REGION_EUR
const TV_ASPECT_16_9: u32 = 1; // AVM_TV_ASPECT_RATIO_16_9
const TV_RESOLUTION_1080P: u32 = 7; // AVM_TV_RESOLUTION_1080P
const TV_VIDEO_REGION_PAL: u32 = 2; // AVM_TV_VIDEO_REGION_PAL

const COUNTRY_JAPAN: u32 = 1;
const COUNTRY_UNITED_STATES: u32 = 49;
const COUNTRY_UNITED_KINGDOM: u32 = 110;

/// One unsigned integer setting the database answers.
struct Setting {
    key: &'static str,
    value: u32,
}

const SETTINGS: &[Setting] = &[
    Setting {
        key: "cafe.language",
        value: LANGUAGE_ENGLISH,
    },
    Setting {
        key: "cafe.cntry_reg",
        value: COUNTRY_UNITED_KINGDOM,
    },
    Setting {
        key: "language",
        value: LANGUAGE_ENGLISH,
    },
    Setting {
        key: "region",
        value: REGION_EUROPE,
    },
    Setting {
        key: "tv.aspect",
        value: TV_ASPECT_16_9,
    },
    Setting {
        key: "tv.resolution",
        value: TV_RESOLUTION_1080P,
    },
    Setting {
        key: "tv.region",
        value: TV_VIDEO_REGION_PAL,
    },
];

/// One import of the user config family; `None` for any other name.
pub(super) fn region(xml: &str) -> u32 {
    let mask = xml
        .split_once("<region")
        .and_then(|(_, s)| s.split_once('>'))
        .and_then(|(_, s)| s.split_once('<'))
        .and_then(|(v, _)| u32::from_str_radix(v.trim(), 16).ok());
    match mask {
        Some(1) => 0,
        Some(2) => 1,
        _ => REGION_EUROPE,
    }
}
#[cfg(test)]
fn call(name: &str, args: [u32; 8], m: &mut Memory) -> Option<Result<u32, String>> {
    call_in_region(name, args, m, REGION_EUROPE)
}
pub(super) fn call_in_region(
    name: &str,
    args: [u32; 8],
    m: &mut super::Memory,
    region: u32,
) -> Option<Result<u32, String>> {
    let [handle, count, settings, ..] = args;
    Some(match name {
        "UCOpen" => Ok(HANDLE),
        "UCClose" => Ok(if handle == HANDLE {
            UC_ERROR_OK
        } else {
            UC_ERROR_INVALID_PARAM
        }),
        "UCReadSysConfig" => read(handle, count, settings, m, region),
        // The synthetic database is constant: refuse changes without
        // stopping the caller.
        "UCWriteSysConfig" | "UCDeleteSysConfig" => Ok(if handle == HANDLE {
            UC_ERROR_UNSUPPORTED
        } else {
            UC_ERROR_INVALID_PARAM
        }),
        _ => return None,
    })
}

/// UCReadSysConfig: answer every entry from the table. The call reports the
/// first error of any entry, or UC_ERROR_OK when all were answered.
fn read(
    handle: u32,
    count: u32,
    settings: u32,
    m: &mut Memory,
    region: u32,
) -> Result<u32, String> {
    let entries = count as usize;
    let listed = entries != 0
        && entries
            .checked_mul(SIZE)
            .is_some_and(|total| Memory::range(settings, total));
    if handle != HANDLE || !listed {
        return Ok(UC_ERROR_INVALID_PARAM);
    }
    let mut result = UC_ERROR_OK;
    let mut entry = [0u8; SIZE];
    for i in 0..entries {
        let at = settings + (i * SIZE) as u32;
        m.bytes(at, &mut entry)?;
        let error = fill(&mut entry, m, region)?;
        entry[ERROR..ERROR + 4].copy_from_slice(&error.to_be_bytes());
        m.put(at, &entry)?;
        if error != UC_ERROR_OK && result == UC_ERROR_OK {
            result = error;
        }
    }
    Ok(result)
}

/// Answer one entry of the list: write the setting into the caller's buffer
/// and update the entry's type and size. Returns the entry's UCError.
fn fill(entry: &mut [u8; SIZE], m: &mut Memory, region: u32) -> Result<u32, String> {
    let end = entry[..NAME].iter().position(|&b| b == 0).unwrap_or(NAME);
    let word = |at: usize| u32::from_be_bytes(entry[at..at + 4].try_into().unwrap());
    let key = std::str::from_utf8(&entry[..end]).unwrap_or_default();
    if restriction(key) {
        // No restriction, as wide as the caller wants it.
        let width = match word(DATA_TYPE) {
            UNSIGNED_BYTE => 1,
            UNSIGNED_SHORT => 2,
            UNSIGNED_INT | SIGNED_INT => 4,
            _ => return Ok(UC_ERROR_INVALID_TYPE),
        };
        let data = word(DATA);
        if (word(DATA_SIZE) as usize) < width || !Memory::range(data, width) {
            return Ok(UC_ERROR_INVALID_PARAM);
        }
        m.fill(data, width, 0)?;
        entry[DATA_SIZE..DATA_SIZE + 4].copy_from_slice(&(width as u32).to_be_bytes());
        return Ok(UC_ERROR_OK);
    }
    let Some(setting) = lookup(key) else {
        return Ok(UC_ERROR_KEY_NOT_FOUND);
    };
    // An unnamed type is filled in; a different named type is not converted.
    if !matches!(word(DATA_TYPE), UNSIGNED_INT | UNDEFINED | INVALID) {
        return Ok(UC_ERROR_INVALID_TYPE);
    }
    let data = word(DATA);
    if word(DATA_SIZE) < 4 || !Memory::range(data, 4) {
        return Ok(UC_ERROR_INVALID_PARAM);
    }
    let value = match setting.key {
        "region" => region,
        "tv.region" if region != REGION_EUROPE => 1,
        "language" | "cafe.language" if region == 0 => 0,
        "cafe.cntry_reg" if region == 0 => COUNTRY_JAPAN,
        "cafe.cntry_reg" if region == 1 => COUNTRY_UNITED_STATES,
        _ => setting.value,
    };
    m.put(data, &value.to_be_bytes())?;
    entry[DATA_TYPE..DATA_TYPE + 4].copy_from_slice(&UNSIGNED_INT.to_be_bytes());
    entry[DATA_SIZE..DATA_SIZE + 4].copy_from_slice(&4u32.to_be_bytes());
    Ok(UC_ERROR_OK)
}

/// True for the parental controls of the console, `parent.`, and for those of one of the
/// twelve accounts, `p_acct1.` and so on.
fn restriction(key: &str) -> bool {
    if key.strip_prefix("parent.").is_some_and(|k| !k.is_empty()) {
        return true;
    }
    let number = key
        .strip_prefix("p_acct")
        .and_then(|k| k.split_once('.'))
        .filter(|(_, name)| !name.is_empty())
        .and_then(|(n, _)| n.parse().ok());
    matches!(number, Some(1..=12u32))
}

fn lookup(key: &str) -> Option<&'static Setting> {
    SETTINGS.iter().find(|setting| setting.key == key)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guest address of the UCSysConfig list and of the value buffers.
    const LIST: u32 = 0x0010_0000;
    const VALUE: u32 = 0x0010_2000;

    /// One UCSysConfig entry as the guest lays it out.
    fn entry(name: &str, kind: u32, size: u32, data: u32) -> [u8; SIZE] {
        let mut e = [0u8; SIZE];
        e[..name.len()].copy_from_slice(name.as_bytes());
        e[DATA_TYPE..DATA_TYPE + 4].copy_from_slice(&kind.to_be_bytes());
        e[DATA_SIZE..DATA_SIZE + 4].copy_from_slice(&size.to_be_bytes());
        e[DATA..DATA + 4].copy_from_slice(&data.to_be_bytes());
        e
    }

    fn word(bytes: &[u8], at: usize) -> u32 {
        u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap())
    }

    /// Put `entries` at LIST, then open and run one UCReadSysConfig over them.
    /// Returns the call's result and the entries as the guest reads them back.
    fn read_all(m: &mut Memory, entries: &[[u8; SIZE]]) -> (u32, Vec<[u8; SIZE]>) {
        for (i, e) in entries.iter().enumerate() {
            m.put(LIST + (i * SIZE) as u32, e).unwrap();
        }
        let handle = call("UCOpen", [0; 8], m).unwrap().unwrap();
        let result = call(
            "UCReadSysConfig",
            [handle, entries.len() as u32, LIST, 0, 0, 0, 0, 0],
            m,
        )
        .unwrap()
        .unwrap();
        let mut out = Vec::new();
        for i in 0..entries.len() {
            let mut e = [0u8; SIZE];
            m.bytes(LIST + (i * SIZE) as u32, &mut e).unwrap();
            out.push(e);
        }
        (result, out)
    }

    #[test]
    fn the_language_has_the_name_that_applications_use() {
        for (region, language, country) in [(0, 0, 1), (1, 1, 49), (2, 1, 110)] {
            let mut m = Memory::new();
            for (name, value) in [("cafe.language", language), ("cafe.cntry_reg", country)] {
                m.put(LIST, &entry(name, UNSIGNED_INT, 4, VALUE)).unwrap();
                let args = [HANDLE, 1, LIST, 0, 0, 0, 0, 0];
                let result = call_in_region("UCReadSysConfig", args, &mut m, region);
                assert_eq!(result, Some(Ok(UC_ERROR_OK)));
                assert_eq!(m.word(VALUE), value);
            }
        }
    }

    #[test]
    fn restrictions_are_off_in_every_size() {
        let mut m = Memory::new();
        m.set(VALUE, u32::MAX);
        let list = [
            entry("parent.enable", UNSIGNED_BYTE, 1, VALUE),
            entry("p_acct1.network_launcher", UNSIGNED_BYTE, 1, VALUE + 1),
            entry("p_acct12.game_rating", UNSIGNED_INT, 4, VALUE + 4),
            entry("p_acct13.network_launcher", UNSIGNED_BYTE, 1, VALUE + 2),
            entry("parent.", UNSIGNED_BYTE, 1, VALUE + 2),
        ];
        let (_, out) = read_all(&mut m, &list);
        let errors: Vec<_> = out.iter().map(|e| word(e, ERROR)).collect();
        let none = UC_ERROR_KEY_NOT_FOUND;
        assert_eq!(errors, [UC_ERROR_OK, UC_ERROR_OK, UC_ERROR_OK, none, none]);
        assert_eq!([m.word(VALUE), m.word(VALUE + 4)], [0xffff, 0]);
    }

    #[test]
    fn one_fixed_handle_opens_and_closes_the_database() {
        let mut m = Memory::new();
        let handle = call("UCOpen", [0; 8], &mut m).unwrap().unwrap();
        assert_eq!(handle, HANDLE);
        let close = |args, m: &mut Memory| call("UCClose", args, m).unwrap().unwrap();
        assert_eq!(close([handle, 0, 0, 0, 0, 0, 0, 0], &mut m), UC_ERROR_OK);
        assert_eq!(
            close([handle + 1, 0, 0, 0, 0, 0, 0, 0], &mut m),
            UC_ERROR_INVALID_PARAM
        );
        // Every other import name is not ours.
        assert!(call("OSGetTick", [0; 8], &mut m).is_none());
        assert!(call("UCReadSysConfigAsync", [0; 8], &mut m).is_none());
        // Opening again hands out the same handle.
        assert_eq!(call("UCOpen", [0; 8], &mut m).unwrap().unwrap(), handle);
    }

    #[test]
    fn every_setting_answers_with_its_public_encoding() {
        let mut m = Memory::new();
        let expected = [
            ("cafe.language", LANGUAGE_ENGLISH),
            ("cafe.cntry_reg", COUNTRY_UNITED_KINGDOM),
            ("language", LANGUAGE_ENGLISH),
            ("region", REGION_EUROPE),
            ("tv.aspect", TV_ASPECT_16_9),
            ("tv.resolution", TV_RESOLUTION_1080P),
            ("tv.region", TV_VIDEO_REGION_PAL),
        ];
        assert_eq!(
            expected.len(),
            SETTINGS.len(),
            "read every table entry here"
        );
        for (i, (key, value)) in expected.iter().enumerate() {
            let at = VALUE + i as u32 * 8;
            let (result, out) = read_all(&mut m, &[entry(key, UNSIGNED_INT, 4, at)]);
            assert_eq!(result, UC_ERROR_OK, "{key}");
            assert_eq!(word(&out[0], ERROR), UC_ERROR_OK, "{key}");
            assert_eq!(word(&out[0], DATA_TYPE), UNSIGNED_INT, "{key}");
            assert_eq!(word(&out[0], DATA_SIZE), 4, "{key}");
            // The name the guest wrote stays untouched.
            assert_eq!(&out[0][..key.len()], key.as_bytes(), "{key}");
            let mut buf = [0u8; 4];
            m.bytes(at, &mut buf).unwrap();
            assert_eq!(u32::from_be_bytes(buf), *value, "{key}");
        }
    }

    #[test]
    fn a_caller_that_names_no_type_is_told_the_real_one() {
        let mut m = Memory::new();
        for kind in [UNDEFINED, INVALID] {
            let (result, out) = read_all(&mut m, &[entry("language", kind, 4, VALUE)]);
            assert_eq!(result, UC_ERROR_OK);
            assert_eq!(word(&out[0], DATA_TYPE), UNSIGNED_INT);
            assert_eq!(word(&out[0], DATA_SIZE), 4);
            let mut buf = [0u8; 4];
            m.bytes(VALUE, &mut buf).unwrap();
            assert_eq!(u32::from_be_bytes(buf), LANGUAGE_ENGLISH);
        }
    }

    #[test]
    fn unknown_keys_types_and_buffers_are_reported_in_their_own_entry() {
        let mut m = Memory::new();
        let type_at = VALUE + 0x10;
        let small_at = VALUE + 0x20;
        let refused_at = VALUE + 0x30;
        let entries = [
            entry("no.such.key", UNSIGNED_INT, 4, refused_at),
            // 2 is UC_DATATYPE_UNSIGNED_SHORT, not the type the table holds.
            entry("language", 2, 4, type_at),
            entry("region", UNSIGNED_INT, 2, small_at),
            entry("tv.aspect", UNSIGNED_INT, 4, VALUE),
        ];
        // Mark the buffers a failing entry must leave alone.
        for at in [type_at, small_at, refused_at] {
            m.put(at, &[0xff; 4]).unwrap();
        }
        let (result, out) = read_all(&mut m, &entries);
        // The call reports the first failing entry; the rest still ran.
        assert_eq!(result, UC_ERROR_KEY_NOT_FOUND);
        assert_eq!(word(&out[0], ERROR), UC_ERROR_KEY_NOT_FOUND);
        assert_eq!(word(&out[1], ERROR), UC_ERROR_INVALID_TYPE);
        assert_eq!(word(&out[2], ERROR), UC_ERROR_INVALID_PARAM);
        assert_eq!(word(&out[3], ERROR), UC_ERROR_OK);
        // Only the answered entry wrote its buffer.
        for (name, at) in [
            ("refused", refused_at),
            ("type", type_at),
            ("small", small_at),
        ] {
            let mut kept = [0xffu8; 4];
            m.bytes(at, &mut kept).unwrap();
            assert_eq!(kept, [0xff; 4], "{name} buffer was written");
        }
        let mut buf = [0u8; 4];
        m.bytes(VALUE, &mut buf).unwrap();
        assert_eq!(u32::from_be_bytes(buf), TV_ASPECT_16_9);
    }

    #[test]
    fn bad_handles_counts_and_pointers_answer_with_an_error_code() {
        let mut m = Memory::new();
        let run =
            |args: [u32; 8], m: &mut Memory| call("UCReadSysConfig", args, m).unwrap().unwrap();
        // A wrong handle, an empty list and a count that cannot fit.
        assert_eq!(
            run([HANDLE + 1, 1, LIST, 0, 0, 0, 0, 0], &mut m),
            UC_ERROR_INVALID_PARAM
        );
        assert_eq!(
            run([HANDLE, 0, LIST, 0, 0, 0, 0, 0], &mut m),
            UC_ERROR_INVALID_PARAM
        );
        assert_eq!(
            run([HANDLE, 0x4000_0000, LIST, 0, 0, 0, 0, 0], &mut m),
            UC_ERROR_INVALID_PARAM
        );
        // A list outside application memory leaves memory untouched.
        assert_eq!(
            run([HANDLE, 1, 0x5000_0000, 0, 0, 0, 0, 0], &mut m),
            UC_ERROR_INVALID_PARAM
        );
        // A value pointer outside memory fails only its own entry.
        let (result, out) = read_all(
            &mut m,
            &[
                entry("language", UNSIGNED_INT, 4, 0x10),
                entry("region", UNSIGNED_INT, 4, VALUE),
            ],
        );
        assert_eq!(result, UC_ERROR_INVALID_PARAM);
        assert_eq!(word(&out[0], ERROR), UC_ERROR_INVALID_PARAM);
        assert_eq!(word(&out[1], ERROR), UC_ERROR_OK);
    }

    #[test]
    fn writes_and_deletes_are_refused_and_change_nothing() {
        let mut m = Memory::new();
        for name in ["UCWriteSysConfig", "UCDeleteSysConfig"] {
            let written = call(name, [HANDLE, 1, LIST, 0, 0, 0, 0, 0], &mut m)
                .unwrap()
                .unwrap();
            assert_eq!(written, UC_ERROR_UNSUPPORTED, "{name}");
            let closed = call(name, [HANDLE + 1, 1, LIST, 0, 0, 0, 0, 0], &mut m)
                .unwrap()
                .unwrap();
            assert_eq!(closed, UC_ERROR_INVALID_PARAM, "{name}");
        }
        // The table still answers the same value afterwards.
        let (result, out) = read_all(&mut m, &[entry("language", UNSIGNED_INT, 4, VALUE)]);
        assert_eq!(result, UC_ERROR_OK);
        assert_eq!(word(&out[0], ERROR), UC_ERROR_OK);
        let mut buf = [0u8; 4];
        m.bytes(VALUE, &mut buf).unwrap();
        assert_eq!(u32::from_be_bytes(buf), LANGUAGE_ENGLISH);
    }
}
