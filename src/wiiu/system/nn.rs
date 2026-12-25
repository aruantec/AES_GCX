//! The nn libraries that keep something: objects, the state of the tag reader, the
//! temporary directory and the local user. `table.rs` has all others.
//!
//! References: WUT headers nn/act, nn/acp/title.h, nn/nfp, nn/temp/temp.h and nn/result.h.
//!
//! Assumptions:
//! - Names are mangled as in the C++ ABI of the compiler of the console. A constructor
//!   returns its object and allocates it if the address is 0. The lowest bit of the second
//!   argument of a destructor asks to free the object.
//! - Objects of boss begin with their value: a task ID or a data name is a text of up to
//!   8 characters, a title ID has 64 bits, a task result is an nn::Result.
//! - What a constructor does to objects of unknown size cannot be seen. They stay as they
//!   are, because all functions that read them have fixed answers.
//! - A temporary directory is a quota of its own in the save volume, see `save.rs`.
use super::table::*;
use super::*;

/// FS_STATUS_NOT_FOUND
const MISSING: u32 = (-6i32) as u32;
/// FS_STATUS_STORAGE_FULL
const FULL: u32 = (-12i32) as u32;
const OBJECT: u32 = 0x400;
/// Numbers in front of the error codes of a library, as shown to a user.
const CODES: [(&str, u32); 4] = [("3act", 102), ("2fp", 101), ("3olv", 115), ("3nfp", 168)];

#[derive(Default, Serialize, Deserialize)]
pub(super) struct State {
    /// NfpState: 0 not initialized, 1 initialized, 2 searching.
    reader: u32,
    /// Someone uses the library for the network daemons.
    daemons: bool,
}

/// Slot 1 or the slot of the current user.
fn own_slot(slot: u32) -> bool {
    matches!(slot, 1 | 0xfe)
}
/// The ID of the local user, a different one for each kind that a title asks for.
fn uuid(kind: u32) -> [u8; 16] {
    let mut id = *b"GCXU-OFFLINE-001";
    for (byte, k) in id[..4].iter_mut().zip(kind.to_be_bytes()) {
        *byte ^= k;
    }
    id
}

impl Process {
    pub(super) fn nn_call(
        &mut self,
        name: &str,
        args @ [a, b, c, d, ..]: [u32; 8],
        title: &content::Title,
    ) -> Result<Option<Outcome>, String> {
        let status = |ok| if ok { 0 } else { u32::MAX };
        let value = match name {
            _ if name.starts_with("__ct__") => self.construct(name, args),
            _ if name.starts_with("__dt__") => {
                if b & 1 != 0 {
                    self.drop_kept(a);
                }
                a
            }
            "__eq__Q3_2nn4boss6TaskIDCFPCc" => {
                let text = self.mem.string(b).unwrap_or_default();
                let mut own = [0; 8];
                let _ = self.mem.bytes(a, &mut own);
                let len = own.iter().position(|c| *c == 0).unwrap_or(8);
                (own[..len] == *text.as_bytes()).into()
            }
            "__as__Q3_2nn4boss10TaskResultFQ3_2nn4boss10TaskResult" => {
                let value = self.mem.word(b);
                self.mem.set(a, value);
                a
            }
            "GetValue__Q3_2nn4boss10TaskResultCFv" => self.mem.word(a),
            "IsSuccess__Q3_2nn4boss10TaskResultCFv" => (self.mem.word(a) >> 31 == 0).into(),
            "ErrorCode__Q3_2nn4boss10TaskResultCFv" => self.error_code(a, 103),
            _ if name.starts_with("GetErrorCode") || name.starts_with("ResultToErrorCode") => {
                let code = CODES.iter().find(|(library, _)| name.contains(library));
                self.error_code(a, code.map_or(100, |(_, n)| *n))
            }

            "Initialize__Q2_2nn3nfpFv" => {
                self.system.nn.reader = 1;
                0
            }
            "Finalize__Q2_2nn3nfpFv" => {
                self.system.nn.reader = 0;
                0
            }
            "StartDetection__Q2_2nn3nfpFv" | "StopDetection__Q2_2nn3nfpFv" => {
                if self.system.nn.reader == 0 {
                    NO_TAG
                } else {
                    self.system.nn.reader = if name.starts_with("Start") { 2 } else { 1 };
                    0
                }
            }
            "Initialize__Q2_2nn3ndmFv" | "Finalize__Q2_2nn3ndmFv" => {
                self.system.nn.daemons = name.starts_with("Init");
                0
            }
            "IsInitialized__Q2_2nn3ndmFv" => self.system.nn.daemons.into(),
            "GetNfpState__Q2_2nn3nfpFv" => self.system.nn.reader,

            "GetTimeZoneId__Q2_2nn3actFPc" | "GetTimeZoneIdEx__Q2_2nn3actFPcUc" => {
                status(self.give(a, b"UTC\0"))
            }
            "GetCountry__Q2_2nn3actFPc" => {
                let country = [b"JP\0", b"US\0", b"GB\0"][self.region.min(2) as usize];
                status(self.give(a, country))
            }
            // The local user in slot 1 has no network account, no birthday and no password.
            "GetDefaultAccount__Q2_2nn3actFv" => 1,
            "IsCommitted__Q2_2nn3actFv" => 1,
            "IsCommittedEx__Q2_2nn3actFUc" => own_slot(a).into(),
            "GetParentalControlSlotNo__Q2_2nn3actFv"
            | "IsPasswordCacheEnabled__Q2_2nn3actFv"
            | "IsPasswordCacheEnabledEx__Q2_2nn3actFUc"
            | "IsServerAccountActive__Q2_2nn3actFv"
            | "IsServerAccountActiveEx__Q2_2nn3actFUc"
            | "IsServerAccountDeleted__Q2_2nn3actFv"
            | "IsServerAccountDeletedEx__Q2_2nn3actFUc" => 0,
            "LoadConsoleAccount__Q2_2nn3actFUc13ACTLoadOptionPCcb" if own_slot(a) => 0,
            "GetAccountIdEx__Q2_2nn3actFPcUc" => {
                // Empty like that of the current profile.
                status(self.give(a, &[0]))
            }
            "GetNfsPassword__Q2_2nn3actFPc" => failure(ACT),
            "GetBirthday__Q2_2nn3actFPUsPUcT2" | "GetBirthdayEx__Q2_2nn3actFPUsPUcT2Uc" => {
                // 2000-01-01 stands for an unknown day.
                let year = 2000u16.to_be_bytes();
                status(self.give(a, &year) && self.give(b, &[1]) && self.give(c, &[1]))
            }
            // It does not come from any console.
            "GetDeviceHash__Q2_2nn3actFPUL" => status(self.give(a, b"GCXU-DEV")),
            "GetMiiNameEx__Q2_2nn3actFPwUc" if own_slot(b) => {
                let mut name = [0; 22];
                for (at, c) in name.chunks_exact_mut(2).zip("Player".encode_utf16()) {
                    at.copy_from_slice(&c.to_be_bytes());
                }
                status(self.give(a, &name))
            }
            "GetUuid__Q2_2nn3actFP7ACTUuidUi" => status(self.give(a, &uuid(b))),
            "GetUuidEx__Q2_2nn3actFP7ACTUuidUcUi" if own_slot(b) => status(self.give(a, &uuid(c))),
            // There is no picture of the Mii, and slots without a user have nothing.
            "GetMiiImageEx__Q2_2nn3actFPUiPvUi15ACTMiiImageTypeUc" => {
                self.give(a, &[0; 4]);
                failure(ACT)
            }
            "GetMiiNameEx__Q2_2nn3actFPwUc"
            | "GetUuidEx__Q2_2nn3actFP7ACTUuidUcUi"
            | "LoadConsoleAccount__Q2_2nn3actFUc13ACTLoadOptionPCcb" => failure(ACT),
            "GetMyScreenName__Q2_2nn2fpFPw" => {
                let text: Vec<u8> = "Player\0"
                    .encode_utf16()
                    .flat_map(u16::to_be_bytes)
                    .collect();
                status(self.give(a, &text))
            }
            "GetMyMii__Q2_2nn2fpFP12FFLStoreData" => {
                status(self.give(a, &services::offline_profile()))
            }

            "ACPGetTitleIdOfMainApplication" => {
                let id = self.title.to_be_bytes();
                status(self.give(a, &id))
            }
            "ACPGetTitleMetaXml" | "ACPGetTitleSaveMetaXml" => {
                // The title ID is in r3 and r4.
                if (u64::from(a) << 32 | u64::from(b)) != self.title {
                    failure(ACP)
                } else {
                    let mut data = meta::build(&title.text("meta/meta.xml"));
                    // These two are known even if meta.xml is missing.
                    data[..8].copy_from_slice(&self.title.to_be_bytes());
                    let region = 1u32 << self.region.min(2);
                    if data[0xfc..0x100] == [0; 4] {
                        data[0xfc..0x100].copy_from_slice(&region.to_be_bytes());
                    }
                    status(self.give(c, &data))
                }
            }
            "ACPGetNetworkTime" | "ACPConvertNetworkTimeToOSCalendarTime" => failure(ACP),

            "TEMPCreateAndInitTempDir" => match self.files.saves.add_temporary(a.into()) {
                Some(id) => status(self.give(c, &id.to_be_bytes())),
                None => FULL,
            },
            "TEMPShutdownTempDir" => {
                // The directory is a 64-bit number in r3 and r4.
                let id = u64::from(a) << 32 | u64::from(b);
                if self.files.drop_temporary(id) {
                    0
                } else {
                    MISSING
                }
            }
            "TEMPGetDirPath" | "TEMPGetDirGlobalPath" => {
                let id = u64::from(a) << 32 | u64::from(b);
                let path = format!("/vol/save/{}\0", save::temporary(id));
                if !self.files.saves.has_temporary(id) || (d as usize) < path.len() {
                    MISSING
                } else {
                    status(self.give(c, path.as_bytes()))
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(Outcome::Value(value)))
    }
    fn construct(&mut self, name: &str, [this, b, c, d, ..]: [u32; 8]) -> u32 {
        let this = if this == 0 { self.keep(OBJECT) } else { this };
        if this == 0 {
            return 0;
        }
        let kind = |text: &str| name.contains(text);
        let data: &[u8] = if kind("10TaskResultFQ2") {
            // The structure is passed by its address.
            &self.mem.word(b).to_be_bytes()
        } else if kind("10TaskResultFv") {
            &[0; 4]
        } else if kind("7TitleIDFUL") {
            &(u64::from(c) << 32 | u64::from(d)).to_be_bytes()
        } else if ["6TaskIDFv", "7TitleIDFv", "8DataNameFv"]
            .iter()
            .any(|k| kind(k))
        {
            &[0; 8]
        } else {
            &[]
        };
        if self.give(this, data) { this } else { 0 }
    }
    /// A code as in "115-9999" for an nn::Result at this address.
    fn error_code(&mut self, result: u32, library: u32) -> u32 {
        if self.mem.word(result) >> 31 == 0 {
            0
        } else {
            library * 10000 + 9999
        }
    }
}
