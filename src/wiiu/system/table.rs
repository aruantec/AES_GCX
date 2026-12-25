//! Calls with a fixed answer.
//!
//! The console is offline: it has one local user, no friends, no stored downloads, no
//! device other than the GamePad and no other application. Errors have the documented form
//! of nn::Result: level -3 (status), the module and a description. The description 0x80
//! is our own choice. An entry with a note is a guess about a call that no public
//! document describes, and the note is its assumption.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) enum Do {
    Ret(u32),
    Long(u64),
    /// The first argument: an object, or a number in network order.
    This,
    /// An empty text or structure.
    Empty,
    /// An error of an nn module.
    Fail(u32),
    /// In f1.
    Float(f64),
    /// Clears an output: argument, size, result.
    Zero(usize, usize, u32),
    /// Stores a value through a pointer: argument, value, result.
    Set(usize, u32, u32),
    Byte(usize, u8, u32),
    Set64(usize, u64),
}
use Do::*;

pub(super) const COMMON: u32 = 0;
pub(super) const BOSS: u32 = 2;
pub(super) const ACP: u32 = 3;
pub(super) const ACT: u32 = 7;
pub(super) const FP: u32 = 12;
pub(super) const AC: u32 = 13;
pub(super) const OLV: u32 = 17;
/// Module 27 and the documented description for a call in the wrong state.
pub(super) const NO_TAG: u32 = 0xa1b0_6400;
pub(super) const fn failure(module: u32) -> u32 {
    0xa000_0000 | module << 20 | 0x80
}

/// Zeros behind the fixed texts.
pub(super) const EMPTY: u32 = TEXTS + 0x100;

/// Nominal size of work memory.
const WORK: u32 = 0x1000;

type Entry = (Do, &'static str, &'static [&'static str]);
#[rustfmt::skip]
const CALLS: &[Entry] = &[
    (Ret(0), "", &[
        "COSWarn", "COSError", "COSInfo", "COSVerbose", "COSVReport", "OSReportWarn",
        "OSReportInfo", "OSReportVerbose", "__OSConsoleWrite", "OSSetPanicCallback",
        "OSReleaseForeground",
        "DMAESetTimeout", "IM_Close",
    ]),
    (Ret(0), "threads always end with the application", &[
        "OSBlockThreadsOnExit",
    ]),
    (Ret(0), "the state of input devices has no effect on power saving", &[
        "IM_SetDeviceState", "IM_SetDeviceStateEx", "IM_SetParameter", "IM_SetRuntimeParameter",
        "IMStartAPDVideoMode", "IMSetDimEnableDRC", "IMSetDimEnableTV",
    ]),
    (Ret(0), "linked libraries are not listed", &[
        "OSDynLoad_GetNumberOfRPLs", "OSDynLoad_GetRPLInfo",
    ]),
    (Ret(1), "", &[
        "DMAEWaitDone", "ProcUIInForeground",
    ]),
    (Ret(5), "", &[
        "DMAEGetTimeout",
    ]),
    (Ret(0), "called in place of the messages while the application goes on", &[
        "ProcUISubProcessMessages",
    ]),
    (Ret(0), "the arguments of an encoder of samples are unknown", &[
        "AXGetAdpcmData", "AXGetDeviceFinalOutput",
    ]),
    (Ret(WORK), "the arguments of an encoder of samples are unknown", &[
        "AXGetAdpcmOutputSize", "AXGetAdpcmWorkSize",
    ]),
    (Ret(0), "the sound for headphones of the GamePad is not processed", &[
        "DRCVS_Process",
    ]),
    (Ret(0), "the arguments are unknown, so nothing is decoded", &[
        "AXDecodeAdpcmData",
    ]),
    (Ret(96), "the largest number of voices", &[
        "AXGetNumVoices",
    ]),
    (Ret(0), "the application never leaves the foreground", &[
        "ProcUIDrawDoneRelease", "ProcUISetSaveCallback", "ProcUIRegisterBackgroundCallback",
        "ProcUISetMemoryPool", "ProcUISetCallbackStackSize",
        "ProcUISetBucketStorage", "ProcUISetMEM1Storage",
    ]),
    (Ret(0), "no other application can start", &[
        "SYSLaunchMiiStudio", "SYSLaunchTitle", "SYSLaunchMenu", "_SYSLaunchSettings",
        "_SYSLaunchParental", "_SYSLaunchNotifications", "SYSLaunchAccount", "SYSLaunchSettings",
        "SYSRelaunchTitle", "_SYSLaunchTitleWithMiiverseData",
    ]),
    (Ret(u32::MAX), "no other application can take the foreground", &[
        "SYSSwitchTo", "SYSSwitchToBrowser", "SYSSwitchToBrowserForCallbackURL",
        "SYSSwitchToEShopTicketList", "SYSSwitchToBrowserForViewer", "SYSSwitchToEManual",
        "SYSSwitchToEShop", "SYSSwitchToEShopAocList", "SYSSwitchToSyncControllerOnHBM",
        "_SYSDirectlyReturnToCaller", "_SYSDirectlySwitchTo", "_SYSSwitchTo", "_SYSSwitchToEManual",
        "_SYSSwitchToMainApp",
    ]),
    (Ret(0), "there are no arguments from another application", &[
        "SYSClearSysArgs", "SYSDeserializeSysArgs", "SYSDeserializeSysArgsFromBlock",
        "_SYSDeserializeStandardArg", "SYSPreloadMiniMiiverse", "SYSCheckTitleExists",
    ]),
    (Zero(0, 16, 0), "", &[
        "SYSGetStandardArgs",
    ]),
    (Ret(u32::MAX), "no other application receives arguments", &[
        "SYSPackArgs", "SYSSerializeSysArgs", "SYSSerializeSysArgsToBuffer",
        "_SYSSerializeStandardArgsIn",
    ]),
    (Ret(0), "", &[
        "curl_global_init", "curl_global_init_mem", "curl_global_cleanup", "curl_share_setopt",
        "curl_multi_setopt", "curl_easy_pause", "curl_formfree", "curl_share_cleanup",
    ]),
    (Ret(0), "a form is never sent", &[
        "curl_formadd",
    ]),
    (Ret(0), "", &[
        "NSSLInit", "NSSLFinish", "NSSLDestroyContext", "NSSLDestroyConnection",
    ]),
    (Ret(1), "a context needs no connection", &[
        "NSSLCreateContext",
    ]),
    (Ret(0), "certificates are accepted and never used", &[
        "NSSLAddServerPKI", "NSSLAddServerPKIGroups", "NSSLAddServerPKIExternal",
        "NSSLSetClientPKI",
    ]),
    (Ret(0xffd7_fffc), "", &[
        "NSSLCreateConnection", "NSSLRead", "NSSLWrite",
    ]),
    (Ret(u32::MAX), "", &[
        "accept", "bind", "connect", "getpeername", "getsockname", "getsockopt", "listen", "recv",
        "recvfrom", "recvfrom_ex", "recvfrom_multi", "send", "sendto", "sendto_multi", "setsockopt",
        "shutdown",
    ]),
    (This, "", &[
        "htonl", "htons", "ntohl", "ntohs",
    ]),
    (Ret(0), "", &[
        "gethostbyname", "gethostbyaddr", "freeaddrinfo", "clear_resolver_cache",
        "set_multicast_state",
    ]),
    (Ret(8), "the name service answers that a host is unknown", &[
        "getaddrinfo", "getnameinfo",
    ]),
    (Ret(0), "", &[
        "KBDInit", "KBDInitRegionJP", "KBDSetup", "KBDTeardown", "KBDSetCountry",
    ]),
    (Ret(0), "no keyboard: all channels are empty", &[
        "KBDGetChannelStatus", "KBDGetKey", "KBDGetModState", "KBDSetLedsRetry",
    ]),
    (Ret(u32::MAX), "", &[
        "WPADSetDataFormat", "WPADGetInfo", "WPADSendStreamDataEx", "WPADControlLed",
        "WPADControlExtGimmick",
    ]),
    (Ret(0), "", &[
        "WPADGetDataFormat", "WPADGetBatteryLevel", "WPADGetLatestIndexInBuf", "WPADGetDpdFormat",
        "WPADIsSpeakerEnabled", "WPADIsDpdEnabled", "WPADIsMplsIntegrated",
        "WPADGetAutoSleepTimeCount", "WPADShutdown", "WPADSetAutoSleepTime",
        "WPADResetAutoSleepTimeCount", "WPADEnableWiiRemote", "WPADEnableWBC",
        "WPADSetAutoSamplingBuf", "WPADClampStick", "WPADClampTrigger", "WPADClampAcc",
        "WPADSetSpeakerVolume", "WPADEnableMotor", "WPADSetPowerSaveMode", "WPADStartSyncDevice",
        "WPADSetSensorBar", "WPADSetDpdSensitivity", "KPADShutdown", "KPADReset", "KPADResetMpls",
        "KPADInit", "KPADSetMaxControllers", "KPADGetMplsStatus", "KPADResetWbcZeroPoint",
        "KPADResetWbcTgcWeight", "WBCSetupCalibration", "WBCGetCalibrationStatus", "HPADInit",
        "HPADShutdown",
    ]),
    (Ret(1), "", &[
        "WPADIsMotorEnabled", "WPADIsUsedCallbackByKPAD",
    ]),
    (Ret(1), "a truth value: the library is ready, also without a controller", &[
        "WPADGetStatus",
    ]),
    (Ret(4), "", &[
        "KPADGetMaxControllers", "KPADGetGameMaxControllers",
    ]),
    (Ret(0), "", &[
        "KPADDisableStickCrossClamp", "KPADSetSensorHeight", "KPADSetReviseMode",
        "KPADSetObjInterval", "KPADSetMplsMagnification", "KPADSetMplsAngle",
        "KPADEnableStickCrossClamp", "KPADSetBtnRepeat", "KPADSetFSStickClamp",
        "KPADSetMplsDirReviseBase", "KPADSetMplsDirection",
    ]),
    (Ret(0), "", &[
        "VPADSetGyroMagnification", "VPADInit", "VPADShutdown", "VPADSetStickCrossClamp",
        "VPADSetStickOrigin", "VPADControlMotor", "VPADStopMotor", "VPADResetAccToDefault",
        "VPADStartAccCalibration", "VPADWriteTPCalibrationValueToEEPROM", "VPADBASEInit",
        "VPADBASEShutdown", "VPADBASEGetMotorOnRemainingCount",
        "VPADBASESetMotorOnRemainingCount", "VPADBASESetSensorBarSetting",
        "VPADBASEGetHeadphoneStatus", "VPADBASESetPowerButtonPressStatus",
        "VPADBASESetPowerButtonDisableMode", "VPADBASEClearIRCEvent", "VPADBASEGetIRCStatus",
        "KPADStartMplsCalibration", "KPADStopMplsCalibration", "KPADSetMplsDirectionMag",
        "KPADReviseAcc", "VPADSetGyroDirectionMag", "VPADDisableStickCrossClamp",
        "VPADDisableLStickZeroClamp", "VPADDisableRStickZeroClamp", "VPADEnableLStickZeroClamp",
        "VPADEnableRStickZeroClamp", "VPADSetTVMenuInvalid", "VPADDisablePowerButton",
        "VPADEnablePowerButton", "VPADSetSensorBar", "VPADSetAudioVolumeOverride",
        "VPADEnableStickCrossClamp", "VPADGetTVMenuStatus", "VPADSetGyroDirReviseBase",
    ]),
    (Float(0.0), "", &[
        "KPADGetReviseAngle", "KPADGetSensorHeight",
    ]),
    (Ret(u32::MAX), "there is no pad adapter", &[
        "HPADControlMotor", "HPADRecalibrate", "HPADResetDevice",
    ]),
    (Ret(u32::MAX), "the camera and the tag reader are missing", &[
        "CAMInit", "CAMOpen", "CAMClose", "CAMExit", "CAMSubmitTargetSurface", "CAMGetMemReq",
        "CAMCheckMemSegmentation", "NFCInit", "NFCProc", "NFCIsInit", "NFCDetectStart",
        "NFCDetectStop", "NTAGInit", "NTAGProc", "NTAGIsInit", "NTAGDetectStart", "NTAGDetectStop",
    ]),
    (Ret(u32::MAX), "no USB device is attached", &[
        "HIDSetup", "HIDTeardown", "HIDAddClient", "HIDDelClient", "UhsClientOpen",
        "UhsClientClose", "UACInit", "UACOpen", "UACClose", "UACUninit", "UVDInit", "UVDUninit",
    ]),
    (Ret(0), "", &[
        "Finalize__Q2_2nn2acFv", "ConnectAsync__Q2_2nn2acFv", "CloseAll__Q2_2nn2acFv",
    ]),
    (Set(0, u32::MAX, 0), "a connection has failed as soon as it is asked for", &[
        "GetConnectStatus__Q2_2nn2acFPQ3_2nn2ac6Status", "GetStatus__Q2_2nn2acFPQ3_2nn2ac6Status",
    ]),
    (Set(0, 0, 0), "", &[
        "GetCloseStatus__Q2_2nn2acFPQ3_2nn2ac6Status",
    ]),
    (Set(0, failure(AC), 0), "", &[
        "GetConnectResult__Q2_2nn2acFPQ2_2nn6Result",
    ]),
    (Byte(0, 0, 0), "", &[
        "IsAnyKeepingConnect__Q2_2nn2acFPb", "IsKeepingConnect__Q2_2nn2acFPb",
        "IsReadyToConnect__Q2_2nn2acFPb",
    ]),
    (Fail(AC), "", &[
        "Connect__Q2_2nn2acFQ3_2nn2ac11ConfigIdNum",
        "ConnectAsync__Q2_2nn2acFQ3_2nn2ac11ConfigIdNum", "ConnectWithRetry__Q2_2nn2acFv",
        "ACConnect", "ACConnectAsync",
    ]),
    (Ret(0), "", &[
        "ACInitialize", "ACFinalize", "ACClose",
    ]),
    (Ret(0), "", &[
        "ACPInitialize", "ACPFinalize",
    ]),
    (Set(0, 0, 0), "a title without an access key", &[
        "ACPGetOlvAccesskey",
    ]),
    (Fail(ACP), "the key that protects a Mii in a picture is not available", &[
        "ACPMiiWrap", "ACPMiiUnwrap",
    ]),
    (Fail(ACT), "", &[
        "AcquireIndependentServiceToken__Q2_2nn3actFPcPCc",
        "AcquireIndependentServiceToken__Q2_2nn3actFPcPCcUibT4",
        "AcquireNexServiceToken__Q2_2nn3actFP26ACTNexAuthenticationResultUi",
        "GetHostServerSettings__Q2_2nn3actFP11ACTNnasTypeP10ACTNfsTypePUcUc",
        "GetHostServerSettings__Q2_2nn3actFPcT1Uc", "GetNfsPasswordEx__Q2_2nn3actFPcUc",
    ]),
    (Ret(0), "", &[
        "Cancel__Q2_2nn3actFv",
    ]),
    (Set64(0, 0), "", &[
        "GetUtcOffsetEx__Q2_2nn3actFPLUc",
    ]),
    (Ret(0x8000_0001), "", &[
        "GetPersistentId__Q2_2nn3actFv",
    ]),
    (Ret(0), "", &[
        "AOC_Initialize", "AOC_Finalize", "AOC_CloseTitle",
    ]),
    (Ret(0x1000), "an empty list needs little work memory", &[
        "AOC_CalculateWorkBufferSize",
    ]),
    (Set(0, 0, 0), "no additional content is installed", &[
        "AOC_ListTitle",
    ]),
    (Ret(u32::MAX), "no additional content is installed", &[
        "AOC_OpenTitle", "AOC_GetPurchaseInfo",
    ]),
    (Ret(0), "", &[
        "Finalize__Q2_2nn4bossFv",
    ]),
    (Ret(0), "a stored setting has no effect", &[
        "AddInternalCaCert__Q3_2nn4boss14NetTaskSettingFSc",
        "AddLargeHttpHeader__Q3_2nn4boss16RawUlTaskSettingFPCcT1",
        "Initialize__Q3_2nn4boss15NbdlTaskSettingFPCcLT1",
        "Initialize__Q3_2nn4boss16RawUlTaskSettingFPCcPCUcL", "Initialize__Q3_2nn4boss4TaskFPCc",
        "Initialize__Q3_2nn4boss6NsDataFRCQ3_2nn4boss7StoragePCc",
        "Initialize__Q3_2nn4boss7StorageFPCcQ3_2nn4boss11StorageKind",
        "Initialize__Q3_2nn4boss7StorageFPCcUiQ3_2nn4boss11StorageKind",
        "SetInternalClientCert__Q3_2nn4boss14NetTaskSettingFSc",
        "SetNewArrivalFlagOff__Q3_2nn4boss5TitleFv", "SetOptoutFlag__Q3_2nn4boss5TitleFb",
        "StopScheduling__Q3_2nn4boss4TaskFv", "Unregister__Q3_2nn4boss4TaskFv",
        "UpdateIntervalSec__Q3_2nn4boss4TaskFUi", "UpdateLifeTimeSec__Q3_2nn4boss4TaskFL",
    ]),
    (Fail(BOSS), "nothing was ever downloaded", &[
        "GetServiceStatus__Q3_2nn4boss4TaskCFv", "Read__Q3_2nn4boss6NsDataFPLPvUi",
        "Read__Q3_2nn4boss6NsDataFPvUi",
        "RegisterForImmediateRun__Q3_2nn4boss4TaskFRCQ3_2nn4boss11TaskSetting",
        "Run__Q3_2nn4boss4TaskFb",
    ]),
    (Ret(0), "nothing was ever downloaded", &[
        "Exist__Q3_2nn4boss6NsDataCFv", "Exist__Q3_2nn4boss7StorageCFv",
        "GetDeleteProtectionFlag__Q3_2nn4boss6NsDataCFv", "GetMemo__Q3_2nn4boss6NsDataCFv",
        "GetOptoutFlag__Q3_2nn4boss5TitleCFv", "GetReadFlag__Q3_2nn4boss6NsDataCFv",
        "GetSize__Q3_2nn4boss6NsDataCFv", "SetReadFlag__Q3_2nn4boss6NsDataFb",
    ]),
    (Long(0), "nothing was ever downloaded", &[
        "GetCreatedTime__Q3_2nn4boss6NsDataCFv",
    ]),
    (Long(0), "the position is a 64-bit integer", &[
        "GetPosition__Q3_2nn4boss6NsDataCFv",
    ]),
    (Set(3, 0, 0), "the third parameter is the count", &[
        "GetDataList__Q3_2nn4boss7StorageCFPQ3_2nn4boss8DataNameUiPUiT2",
    ]),
    (Set(2, 0, 0), "the number of tasks follows the size of the list", &[
        "GetTaskIdList__Q2_2nn4bossFPQ3_2nn4boss6TaskIDUiPUiN22",
    ]),
    (Set(1, 0, 0), "a task is at rest", &[
        "GetContentLength__Q3_2nn4boss4TaskCFPUi", "GetHttpStatusCode__Q3_2nn4boss4TaskCFPUi",
        "GetProcessedLength__Q3_2nn4boss4TaskCFPUi", "GetResult__Q3_2nn4boss4TaskCFPUi",
        "GetTurnState__Q3_2nn4boss4TaskCFPUi",
    ]),
    (Ret(1), "a task is at rest, so a wait ends at once", &[
        "Wait__Q3_2nn4boss4TaskFQ3_2nn4boss13TaskWaitState",
        "Wait__Q3_2nn4boss4TaskFUiQ3_2nn4boss13TaskWaitState",
    ]),
    (This, "the text is at the start of the object", &[
        "__opPCc__Q3_2nn4boss6TaskIDCFv", "__opPCc__Q3_2nn4boss8DataNameCFv",
    ]),
    (Ret(0), "", &[
        "Finalize__Q2_2nn2fpFv", "HasLoggedIn__Q2_2nn2fpFv",
    ]),
    (Ret(0), "own settings stay on the console", &[
        "AddRecentPlayRecord__Q2_2nn2fpFPCQ3_2nn2fp16RecentPlayRecordUi",
        "UpdateGameModeDescription__Q2_2nn2fpFPCw",
        "UpdateGameMode__Q2_2nn2fpFPCQ3_2nn2fp8GameModePCwUi",
    ]),
    (Fail(FP), "", &[
        "LoginAsync", "AddBlackListAsync__Q2_2nn2fpFUiPFQ2_2nn6ResultPv_vPv",
        "AddFriendRequestAsync__Q2_2nn2fpFUiUcPCwT2T3PFQ2_2nn6ResultPv_vPv",
        "GetFriendAccountId__Q2_2nn2fpFPA17_cPCUiUi",
        "GetFriendApprovalTime__Q2_2nn2fpFPQ3_2nn2fp8DateTimePCUiUi",
        "GetFriendMii__Q2_2nn2fpFP12FFLStoreDataPCUiUi",
        "GetFriendPresence__Q2_2nn2fpFPQ3_2nn2fp14FriendPresencePCUiUi",
        "GetFriendProfile__Q2_2nn2fpFPQ3_2nn2fp7ProfilePCUiUi",
        "GetFriendRelationship__Q2_2nn2fpFPUcPCUiUi",
        "GetFriendRequestAccountId__Q2_2nn2fpFPA17_cPCUiUi",
        "GetFriendScreenName__Q2_2nn2fpFPA11_wPCUiUibPUc",
    ]),
    (Set(1, 0, 0), "", &[
        "GetBlackList__Q2_2nn2fpFPUiT1UiT3", "GetFriendRequestList__Q2_2nn2fpFPUiT1UiT3",
    ]),
    (Zero(0, 17, 0), "", &[
        "GetMyAccountId__Q2_2nn2fpFPc",
    ]),
    (Zero(0, 4, 0), "the default is off for everything", &[
        "GetMyPreference__Q2_2nn2fpFPQ3_2nn2fp10Preference",
        "GetMyProfile__Q2_2nn2fpFPQ3_2nn2fp7Profile",
    ]),
    (Zero(0, 0xb0, 0), "", &[
        "GetMyPresence__Q2_2nn2fpFPQ3_2nn2fp10MyPresence",
    ]),
    (Ret(0), "", &[
        "IsJoinable__Q2_2nn2fpFPCQ3_2nn2fp14FriendPresenceUL", "IsPreferenceValid__Q2_2nn2fpFv",
    ]),
    (Ret(0), "", &[
        "EnableHomeButtonMenuAndBgProcess__Q2_2nn3ndmFi",
        "ResumeDaemons__Q2_2nn3ndmFUi", "SuspendDaemons__Q2_2nn3ndmFUi",
    ]),
    (Zero(0, 0x3c, 0), "", &[
        "InitializeCreateInfo__Q2_2nn3nfpFPQ3_2nn3nfp25ApplicationAreaCreateInfo",
    ]),
    (Zero(0, 0xa4, 0), "", &[
        "InitializeRegisterInfoSet__Q2_2nn3nfpFPQ3_2nn3nfp15RegisterInfoSet",
    ]),
    (Zero(0, 0x164, 0), "", &[
        "InitializeAmiiboSettingsArgsIn__Q2_2nn3nfpFPQ3_2nn3nfp20AmiiboSettingsArgsIn",
    ]),
    (Ret(NO_TAG), "no figure is ever found", &[
        "AntennaCheck__Q2_2nn3nfpFv", "MountReadOnly__Q2_2nn3nfpFv",
        "DeleteNfpRegisterInfo__Q2_2nn3nfpFv",
        "CreateApplicationArea__Q2_2nn3nfpFRCQ3_2nn3nfp25ApplicationAreaCreateInfo",
        "DeleteApplicationArea__Q2_2nn3nfpFv", "Flush__Q2_2nn3nfpFv", "Format__Q2_2nn3nfpFPCUci",
        "GetAmiiboSettingsResult__Q2_2nn3nfpFPQ3_2nn3nfp20AmiiboSettingsResultRC15SysArgDataBlock",
        "GetNfpCommonInfo__Q2_2nn3nfpFPQ3_2nn3nfp10CommonInfo",
        "GetNfpReadOnlyInfo__Q2_2nn3nfpFPQ3_2nn3nfp12ReadOnlyInfo",
        "GetNfpRegisterInfo__Q2_2nn3nfpFPQ3_2nn3nfp12RegisterInfo",
        "GetNfpRomInfo__Q2_2nn3nfpFPQ3_2nn3nfp7RomInfo",
        "GetTagInfo__Q2_2nn3nfpFPQ3_2nn3nfp7TagInfo", "MountRom__Q2_2nn3nfpFv",
        "Mount__Q2_2nn3nfpFv", "OpenApplicationArea__Q2_2nn3nfpFUi",
        "ReadApplicationArea__Q2_2nn3nfpFPvUi", "Restore__Q2_2nn3nfpFv",
        "SetNfpRegisterInfo__Q2_2nn3nfpFRCQ3_2nn3nfp15RegisterInfoSet",
        "SwitchToAmiiboSettings__Q2_2nn3nfpFRCQ3_2nn3nfp20AmiiboSettingsArgsInPCcUi",
        "Unmount__Q2_2nn3nfpFv", "WriteApplicationArea__Q2_2nn3nfpFPCvUiRCQ3_2nn3nfp5TagId",
    ]),
    (Ret(0), "", &[
        "IsExistApplicationArea__Q2_2nn3nfpFv",
    ]),
    (Ret(0), "the events are never signaled", &[
        "SetActivateEvent__Q2_2nn3nfpFP7OSEvent", "SetDeactivateEvent__Q2_2nn3nfpFP7OSEvent",
    ]),
    (Fail(OLV), "", &[
        "UploadDirectMessageDataByPostApp__Q2_2nn3olv",
        "DownloadCommentDataList__Q2_2nn3olvFPQ3_2nn3olv21DownloadedCommentDataPUiUiPCQ3_2nn3olv28DownloadCommentDataListParam",
        "DownloadCommunityDataList__Q2_2nn3olvFPQ3_2nn3olv23DownloadedCommunityDataPUiUiPCQ3_2nn3olv30DownloadCommunityDataListParam",
        "DownloadPostDataList__Q2_2nn3olvFPQ3_2nn3olv19DownloadedTopicDataPQ3_2nn3olv18DownloadedPostDataPUiUiPCQ3_2nn3olv25DownloadPostDataListParam",
        "PreloadPostApp__Q2_2nn3olvFv",
        "StartPortalApp__Q2_2nn3olvFPCQ3_2nn3olv19StartPortalAppParam",
        "SwitchToOnlineMode__Q2_2nn3olvFv",
        "UploadCommentDataByPostApp__Q2_2nn3olvFPCQ3_2nn3olv31UploadCommentDataByPostAppParam",
        "UploadCommentData__Q2_2nn3olvFPQ3_2nn3olv19UploadedCommentDataPCQ3_2nn3olv22UploadCommentDataParam",
        "UploadCommunityData__Q2_2nn3olvFPQ3_2nn3olv21UploadedCommunityDataPCQ3_2nn3olv24UploadCommunityDataParam",
        "UploadDirectMessageDataByPostApp__Q2_2nn3olvFPCQ3_2nn3olv37UploadDirectMessageDataByPostAppParam",
        "UploadEmpathyToPostData__Q2_2nn3olvFPCQ3_2nn3olv28UploadEmpathyToPostDataParam",
        "UploadFavoriteToCommunityData__Q2_2nn3olvFPCQ3_2nn3olv34UploadFavoriteToCommunityDataParam",
        "UploadFollowToUserData__Q2_2nn3olvFPCQ3_2nn3olv27UploadFollowToUserDataParam",
        "UploadPostDataByPostApp__Q2_2nn3olvFPCQ3_2nn3olv28UploadPostDataByPostAppParam",
        "UploadPostData__Q2_2nn3olvFPQ3_2nn3olv16UploadedPostDataPCQ3_2nn3olv19UploadPostDataParam",
    ]),
    (Ret(0), "", &[
        "Cancel__Q2_2nn3olvFv",
    ]),
    (Ret(0), "parameters of requests that always fail", &[
        "AddCommonData__Q3_2nn3olv15UploadParamBaseFUiPCUcT1",
        "AddStampData__Q3_2nn3olv28UploadPostDataByPostAppParamFPCUcUi",
        "AddStampData__Q3_2nn3olv31UploadCommentDataByPostAppParamFPCUcUi",
        "SetAppData__Q3_2nn3olv15UploadParamBaseFPCUcUi",
        "SetAppData__Q3_2nn3olv24UploadCommunityDataParamFPCUcUi",
        "SetBodyMemo__Q3_2nn3olv15UploadParamBaseFPCUcUi",
        "SetBodyTextMaxLength__Q3_2nn3olv28UploadPostDataByPostAppParamFUi",
        "SetBodyText__Q3_2nn3olv15UploadParamBaseFPCw",
        "SetCommentDataMaxNum__Q3_2nn3olv28DownloadCommentDataListParamFUi",
        "SetCommunityDataMaxNum__Q3_2nn3olv30DownloadCommunityDataListParamFUi",
        "SetCommunityId__Q3_2nn3olv19StartPortalAppParamFUi",
        "SetCommunityId__Q3_2nn3olv19UploadPostDataParamFUi",
        "SetCommunityId__Q3_2nn3olv24UploadCommunityDataParamFUi",
        "SetCommunityId__Q3_2nn3olv25DownloadPostDataListParamFUi",
        "SetCommunityId__Q3_2nn3olv30DownloadCommunityDataListParamFUi",
        "SetCommunityId__Q3_2nn3olv34UploadFavoriteToCommunityDataParamFUi",
        "SetDescriptionText__Q3_2nn3olv24UploadCommunityDataParamFPCw",
        "SetExternalImageData__Q3_2nn3olv15UploadParamBaseFPCUcUi",
        "SetFeeling__Q3_2nn3olv15UploadParamBaseFQ3_2nn3olv7Feeling",
        "SetFlags__Q3_2nn3olv15InitializeParamFUi", "SetFlags__Q3_2nn3olv19UploadPostDataParamFUi",
        "SetFlags__Q3_2nn3olv22UploadCommentDataParamFUi",
        "SetFlags__Q3_2nn3olv24UploadCommunityDataParamFUi",
        "SetFlags__Q3_2nn3olv25DownloadPostDataListParamFUi",
        "SetFlags__Q3_2nn3olv28DownloadCommentDataListParamFUi",
        "SetFlags__Q3_2nn3olv28UploadEmpathyToPostDataParamFUi",
        "SetFlags__Q3_2nn3olv28UploadPostDataByPostAppParamFUi",
        "SetFlags__Q3_2nn3olv30DownloadCommunityDataListParamFUi",
        "SetFlags__Q3_2nn3olv34UploadFavoriteToCommunityDataParamFUi",
        "SetIconData__Q3_2nn3olv24UploadCommunityDataParamFPCUcUi",
        "SetLanguageId__Q3_2nn3olv25DownloadPostDataListParamFUc",
        "SetLanguageId__Q3_2nn3olv28DownloadCommentDataListParamFUc",
        "SetPostDataMaxNum__Q3_2nn3olv25DownloadPostDataListParamFUi",
        "SetPostId__Q3_2nn3olv19StartPortalAppParamFPCc",
        "SetPostId__Q3_2nn3olv22UploadCommentDataParamFPCc",
        "SetPostId__Q3_2nn3olv25DownloadPostDataListParamFPCcUi",
        "SetPostId__Q3_2nn3olv28DownloadCommentDataListParamFPCc",
        "SetPostId__Q3_2nn3olv28UploadEmpathyToPostDataParamFPCc",
        "SetReportTypes__Q3_2nn3olv6ReportFUi", "SetSearchKey__Q3_2nn3olv15UploadParamBaseFPCwUc",
        "SetSearchKey__Q3_2nn3olv19UploadPostDataParamFPCwUc",
        "SetSearchKey__Q3_2nn3olv25DownloadPostDataListParamFPCw",
        "SetSearchKey__Q3_2nn3olv25DownloadPostDataListParamFPCwUc",
        "SetSearchPid__Q3_2nn3olv25DownloadPostDataListParamFUi",
        "SetTitleText__Q3_2nn3olv24UploadCommunityDataParamFPCw",
        "SetTopicTag__Q3_2nn3olv15UploadParamBaseFPCw",
        "SetTopicTag__Q3_2nn3olv19UploadPostDataParamFPCw",
        "SetUserPid__Q3_2nn3olv19StartPortalAppParamFUi",
        "SetUserPid__Q3_2nn3olv27UploadFollowToUserDataParamFUi",
        "SetUserPid__Q3_2nn3olv37UploadDirectMessageDataByPostAppParamFUi",
        "SetWork__Q3_2nn3olv28UploadPostDataByPostAppParamFPUcUi",
        "SetWork__Q3_2nn3olv31UploadCommentDataByPostAppParamFPUcUi",
    ]),
    (Empty, "received data is empty", &[
        "GetCommentId__Q3_2nn3olv21DownloadedCommentDataCFv",
        "GetMiiData__Q3_2nn3olv18DownloadedDataBaseCFv",
        "GetMiiNickname__Q3_2nn3olv18DownloadedDataBaseCFv",
        "GetPostId__Q3_2nn3olv16UploadedPostDataCFv",
        "GetPostId__Q3_2nn3olv18DownloadedPostDataCFv",
        "GetTopicTag__Q3_2nn3olv18DownloadedDataBaseCFv",
    ]),
    (Long(0), "received data is empty", &[
        "GetPostDate__Q3_2nn3olv18DownloadedDataBaseCFv",
    ]),
    (Ret(0), "received data is empty", &[
        "GetAppDataSize__Q3_2nn3olv18DownloadedDataBaseCFv",
        "GetAppDataSize__Q3_2nn3olv23DownloadedCommunityDataCFv",
        "GetCommentCount__Q3_2nn3olv18DownloadedPostDataCFv",
        "GetCommunityId__Q3_2nn3olv18DownloadedPostDataCFv",
        "GetCommunityId__Q3_2nn3olv21UploadedCommunityDataCFv",
        "GetCommunityId__Q3_2nn3olv23DownloadedCommunityDataCFv",
        "GetCountryId__Q3_2nn3olv18DownloadedDataBaseCFv",
        "GetDataTypeNum__Q3_2nn3olv15UploadParamBaseCFUi",
        "GetEmpathyCount__Q3_2nn3olv18DownloadedPostDataCFv",
        "GetFeeling__Q3_2nn3olv18DownloadedDataBaseCFv",
        "GetLanguageId__Q3_2nn3olv18DownloadedDataBaseCFv", "GetReportTypes__Q3_2nn3olv6ReportFv",
        "GetUserPid__Q3_2nn3olv18DownloadedDataBaseCFv",
        "TestFlags__Q3_2nn3olv16UploadedPostDataCFUi",
    ]),
    (Fail(OLV), "received data is empty", &[
        "GetAppData__Q3_2nn3olv16UploadedPostDataCFPUcPUiUi",
        "GetAppData__Q3_2nn3olv18DownloadedDataBaseCFPUcPUiUi",
        "GetAppData__Q3_2nn3olv23DownloadedCommunityDataCFPUcPUiUi",
        "GetBodyMemo__Q3_2nn3olv16UploadedPostDataCFPUcPUiUi",
        "GetBodyMemo__Q3_2nn3olv18DownloadedDataBaseCFPUcPUiUi",
        "GetBodyText__Q3_2nn3olv18DownloadedDataBaseCFPwUi",
        "GetCommunityCode__Q3_2nn3olv21UploadedCommunityDataCFPcUi",
        "GetMiiData__Q3_2nn3olv18DownloadedDataBaseCFP12FFLStoreData",
    ]),
    (Ret(0), "the library starts but finds no radio", &[
        "__sti___11_uds_Api_cpp_f5d9abb2",
        "DestroyEndpoint__Q3_2nn3uds4CafeFPQ4_2nn3uds4Cafe18EndpointDescriptor",
        "DestroyNetwork__Q3_2nn3uds4CafeFv", "DisallowToConnect__Q3_2nn3uds4CafeFb",
        "Finalize__Q3_2nn3uds4CafeFv", "Initialize__Q3_2nn3uds4CafeFPvUi",
    ]),
    (Zero(0, 0x30, 0), "the library starts but finds no radio", &[
        "GetConnectionStatus__Q3_2nn3uds4CafeFPQ4_2nn3uds4Cafe16ConnectionStatus",
    ]),
    (Ret(0), "the identifier is only used with a radio", &[
        "CreateLocalCommunicationId__Q3_2nn3uds4CafeFUib",
    ]),
    (Fail(COMMON), "the library starts but finds no radio", &[
        "AllowToSpectate__Q3_2nn3uds4CafeFv", "EjectSpectator__Q3_2nn3uds4CafeFv",
        "AllowToConnect__Q3_2nn3uds4CafeFv",
        "Attach__Q3_2nn3uds4CafeFPQ4_2nn3uds4Cafe18EndpointDescriptorUsUcUi",
        "CreateEndpoint__Q3_2nn3uds4CafeFPQ4_2nn3uds4Cafe18EndpointDescriptor",
        "CreateNetwork__Q3_2nn3uds4CafeFUcT1UiPCcT3T1PCvT3",
        "GetNodeInformation__Q3_2nn3uds4CafeFPQ4_2nn3uds4Cafe15NodeInformationUs",
        "PollStateChange__Q3_2nn3uds4CafeFUc",
        "ReceiveFrom__Q3_2nn3uds4CafeFRCQ4_2nn3uds4Cafe18EndpointDescriptorPvPUiPUsUiUc",
        "SendTo__Q3_2nn3uds4CafeFRCQ4_2nn3uds4Cafe18EndpointDescriptorPCvUiUsUcT5",
    ]),
    (Ret(0), "", &[
        "TEMPInit", "TEMPShutdown", "TEMPMountTempDir", "TEMPUnmountTempDir",
    ]),
    (Ret(0), "", &[
        "MIXQuit",
    ]),
    (Ret(0), "", &[
        "AXARTInit", "AXARTQuit",
    ]),
    (Ret(0), "the sound processor is never overloaded", &[
        "AXRegisterExceedCallback", "AXGetDroppedVoiceCount",
    ]),
    (Ret(0), "surround for headphones of the GamePad is off", &[
        "AXGetMode", "DRCVS_SetOutputMode", "AXSetDeviceRemixMatrix",
    ]),
    (Float(5.0), "a load in percent", &[
        "AXGetDspLoad",
    ]),
    (Set(0, 0, 0), "", &[
        "AXGetDRCVSMode",
    ]),
    (Ret(0), "there is no transfer buffer to look at", &[
        "AI2GetDMALength", "AI2GetDMAStartAddr", "AIGetDMALength", "AIGetDMAStartAddr",
    ]),
];
fn find(name: &str) -> Option<&'static (Do, &'static str, &'static str)> {
    type Map = std::collections::HashMap<&'static str, (Do, &'static str, &'static str)>;
    static MAP: std::sync::OnceLock<Map> = std::sync::OnceLock::new();
    let map = MAP.get_or_init(|| {
        let names =
            |&(what, note, names): &Entry| names.iter().map(move |n| (*n, (what, note, *n)));
        CALLS.iter().flat_map(names).collect()
    });
    map.get(name)
}

impl Process {
    /// Answers a call from the table.
    pub(super) fn table_call(&mut self, name: &str, args: [u32; 8]) -> Option<Outcome> {
        let &(what, note, name) = find(name)?;
        if !note.is_empty() {
            self.guess(name, note);
        }
        let mut store = |at: usize, data: &[u8], result: u32| {
            if self.give(args[at], data) {
                result
            } else {
                u32::MAX
            }
        };
        Some(Outcome::Value(match what {
            Ret(value) => value,
            Long(value) => return Some(self.long(value)),
            This => args[0],
            Empty => EMPTY,
            Fail(module) => failure(module),
            Float(value) => {
                self.cpu.fpr[1] = [value.to_bits(); 2];
                0
            }
            Zero(at, size, result) => store(at, &[0; 0x200][..size], result),
            Set(at, value, result) => store(at, &value.to_be_bytes(), result),
            Byte(at, value, result) => store(at, &[value], result),
            Set64(at, value) => store(at, &value.to_be_bytes(), 0),
        }))
    }
    /// Reports the first use of a call whose behavior is a guess.
    pub(super) fn guess(&mut self, name: &'static str, note: &str) {
        if traced() && self.system.reported.insert(name) {
            eprintln!("guessed call {name}: {note}");
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn names_are_unique() {
        let mut seen = BTreeSet::new();
        for name in CALLS.iter().flat_map(|(.., names)| names.iter()) {
            assert!(seen.insert(name), "{name}");
        }
    }
}
