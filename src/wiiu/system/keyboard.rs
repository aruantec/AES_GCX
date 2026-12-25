//! The software keyboard. Nothing is drawn and the user cancels every input at once.
//!
//! Reference: WUT header nn/swkbd/swkbd_cpp.h.
use super::*;

pub(in super::super) const KEYBOARD: [&str; 37] = [
    "SwkbdCreate",
    "SwkbdDestroy",
    "SwkbdAppearInputForm",
    "SwkbdAppearKeyboard",
    "SwkbdCalc",
    "SwkbdCalcSubThreadFont",
    "SwkbdCalcSubThreadPredict",
    "SwkbdConfirmUnfixAll",
    "SwkbdDisappearInputForm",
    "SwkbdDisappearKeyboard",
    "SwkbdDrawDRC",
    "SwkbdDrawTV",
    "SwkbdGetDrawStringInfo",
    "SwkbdGetInputFormString",
    "SwkbdGetKeyboardCondition",
    "SwkbdGetStateInputForm",
    "SwkbdGetStateKeyboard",
    "SwkbdGetWorkMemorySize",
    "SwkbdInactivateSelectCursor",
    "SwkbdInitLearnDic",
    "SwkbdIsCoveredWithSubWindow",
    "SwkbdIsDecideCancelButton",
    "SwkbdIsDecideOkButton",
    "SwkbdIsKeyboardTarget",
    "SwkbdIsNeedCalcSubThreadFont",
    "SwkbdIsNeedCalcSubThreadPredict",
    "SwkbdIsSelectCursorActive",
    "SwkbdMuteAllSound",
    "SwkbdSetControllerRemo",
    "SwkbdSetCursorPos",
    "SwkbdSetEnableOkButton",
    "SwkbdSetInputFormString",
    "SwkbdSetReceiver",
    "SwkbdSetSelectFrom",
    "SwkbdSetUserControllerEventObj",
    "SwkbdSetUserSoundObj",
    "SwkbdSetVersion",
];
const WORK: u32 = 256 << 10;
/// Of AppearArg.
const INITIAL_TEXT: u32 = 0xc8;

#[derive(Default, Serialize, Deserialize)]
pub(super) struct State {
    /// The input form and the bare keyboard.
    visible: [bool; 2],
    text: u32,
}

impl Process {
    pub(super) fn keyboard_call(&mut self, name: &str, a: u32) -> Option<Outcome> {
        let state = &mut self.system.keyboard;
        let which = usize::from(name.ends_with("Keyboard"));
        Some(Outcome::Value(match name {
            "SwkbdCreate" | "SwkbdDestroy" => {
                *state = State::default();
                1
            }
            "SwkbdAppearInputForm" | "SwkbdAppearKeyboard" => {
                state.visible[which] = true;
                if which == 0 {
                    state.text = self.mem.word(a.wrapping_add(INITIAL_TEXT));
                }
                1
            }
            "SwkbdDisappearInputForm" | "SwkbdDisappearKeyboard" => {
                state.visible[which] = false;
                1
            }
            "SwkbdGetStateInputForm" | "SwkbdGetStateKeyboard" => {
                if state.visible[which] {
                    2
                } else {
                    0
                }
            }
            "SwkbdSetInputFormString" => {
                state.text = a;
                0
            }
            "SwkbdGetInputFormString" if state.text != 0 => state.text,
            "SwkbdGetInputFormString" => table::EMPTY,
            "SwkbdIsDecideCancelButton" | "SwkbdIsDecideOkButton" => {
                let pressed = name.contains("Cancel") && state.visible != [false; 2];
                self.give(a, &[0]);
                pressed.into()
            }
            "SwkbdGetKeyboardCondition" => {
                self.give(a, &[0; 8]);
                0
            }
            "SwkbdGetDrawStringInfo" => {
                self.give(a, &[0; 0x1c]);
                0
            }
            "SwkbdGetWorkMemorySize" => WORK,
            "SwkbdInitLearnDic" => 1,
            _ if KEYBOARD.contains(&name) => 0,
            _ => return None,
        }))
    }
}
