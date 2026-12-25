//! The error viewer of the system: a dialog of the application with a message or a number.
//!
//! Reference: the public WUT header `include/nn/erreula/erreula_cpp.h`,
//! https://github.com/devkitPro/wut (v1.9.2)
//!
//! Assumptions:
//! - The viewer appears and disappears within a few calls of Calc, which the application
//!   makes once for each picture.
//! - A decides, left and right change the selected button. The decision stays until the
//!   viewer disappears.
//! - The number of the selected button counts from 1, and is 0 without a decision. One title
//!   asks for nothing else.
//! - The look is our own. A number is shown as three and four digits.
use super::{Memory, gx2::Surf, texture::Kind, video::describe};
use serde::{Deserialize, Serialize};

/// Calls of Calc for each animation.
const FADE: u32 = 12;
/// VPADButtons.
const A: u32 = 0x8000;
const LEFT: u32 = 0x0800;
const RIGHT: u32 = 0x0400;

#[derive(Clone, Copy, Default, Debug, PartialEq, Serialize, Deserialize)]
enum Phase {
    #[default]
    Hidden,
    FadeIn,
    Visible,
    FadeOut,
}

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Viewer {
    phase: Phase,
    time: u32,
    /// nn::erreula::RenderTarget.
    screens: u32,
    text: String,
    buttons: Vec<String>,
    selected: u32,
    decided: bool,
    sign: bool,
    code: u32,
}

/// UTF-16 text of the application.
fn text(m: &mut Memory, at: u32) -> String {
    let units = (0..1024).map(|i| m.word((at + 2 * i) & !3) >> (16 - (at + 2 * i & 2) * 8));
    let units: Vec<u16> = units.map(|u| u as u16).take_while(|&u| u != 0).collect();
    String::from_utf16_lossy(&units)
}

/// Lines with at most so many characters.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let mut current = String::new();
        for word in line.split_whitespace() {
            if !current.is_empty() && current.chars().count() + word.chars().count() >= width {
                out.push(std::mem::take(&mut current));
            }
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(word);
        }
        out.push(current);
    }
    out
}

impl Viewer {
    /// A call of the library by its name without the types of the arguments.
    pub fn call(&mut self, name: &str, a: u32, m: &mut Memory) -> u32 {
        match name {
            "ErrEulaCreate" => {
                *self = Self::default();
                1
            }
            "ErrEulaDestroy" => {
                *self = Self::default();
                0
            }
            "ErrEulaAppearError" => {
                let kind = m.word(a);
                self.screens = m.word(a + 4);
                self.code = m.word(a + 0x10);
                let mut label = |at: u32, none: &str| match m.word(a + at) {
                    0 => none.to_owned(),
                    at => text(m, at),
                };
                self.buttons = match kind {
                    2 => vec![label(0x1c, "OK")],
                    3 => vec![label(0x1c, "1"), label(0x20, "2")],
                    _ => vec!["OK".to_owned()],
                };
                let message = label(0x18, "");
                self.text = if kind == 0 {
                    let code = self.code as i32;
                    match u32::try_from(code) {
                        Ok(code) => format!("{:03}-{:04}", code / 10_000, code % 10_000),
                        Err(_) => code.to_string(),
                    }
                } else {
                    message
                };
                eprintln!("Wii U message: {}", self.text.replace('\n', " "));
                (self.phase, self.time) = (Phase::FadeIn, 0);
                (self.selected, self.decided) = (0, false);
                0
            }
            "ErrEulaDisappearError" => {
                if self.phase != Phase::Hidden {
                    (self.phase, self.time) = (Phase::FadeOut, 0);
                }
                0
            }
            "ErrEulaCalc" => {
                self.time += 1;
                match self.phase {
                    Phase::FadeIn if self.time >= FADE => self.phase = Phase::Visible,
                    Phase::FadeOut if self.time >= FADE => self.phase = Phase::Hidden,
                    Phase::Visible if !self.decided => {
                        let pad = m.word(a);
                        let pressed = if pad == 0 { 0 } else { m.word(pad + 4) };
                        if pressed & LEFT != 0 {
                            self.selected = 0;
                        } else if pressed & RIGHT != 0 {
                            self.selected = self.buttons.len() as u32 - 1;
                        }
                        self.decided = pressed & A != 0;
                    }
                    _ => {}
                }
                0
            }
            "ErrEulaGetStateErrorViewer" => self.phase as u32,
            "ErrEulaIsDecideSelectButtonError" => self.decided.into(),
            "ErrEulaIsDecideSelectLeftButtonError" => (self.decided && self.selected == 0).into(),
            "ErrEulaIsDecideSelectRightButtonError" => {
                (self.decided && self.buttons.len() > 1 && self.selected == 1).into()
            }
            "ErrEulaGetSelectButtonNumError" if self.decided => self.selected + 1,
            "ErrEulaIsSelectCursorActive" => (self.phase == Phase::Visible).into(),
            "ErrEulaGetResultType" => self.decided.into(),
            "ErrEulaAppearHomeNixSign" => {
                self.sign = true;
                0
            }
            "ErrEulaDisappearHomeNixSign" => {
                self.sign = false;
                0
            }
            "ErrEulaIsAppearHomeNixSign" => self.sign.into(),
            _ => 0,
        }
    }
    /// Whether a call to draw on the TV or the GamePad has something to do.
    pub fn draws(&self, gamepad: bool) -> bool {
        let shown = self.phase != Phase::Hidden;
        shown && self.screens != u32::from(!gamepad)
    }

    /// Draws the dialog to a color buffer in memory.
    pub fn draw(&self, to: Surf, m: &mut Memory) -> Result<(), String> {
        if to.none() {
            return Ok(());
        }
        let d = describe(m, to, Kind::Color)?;
        let (mip, slice) = (d.view.first_mip, d.view.first_slice);
        let [width, height, _] = d.size(mip).map(|v| v as usize);
        let mut data = d.decode(m, mip, slice)?;
        let row = d.row(mip);
        let texel = |v: f32| super::video::texel(d.format, [v, v, v, 1.]).ok_or("dialog format");
        let [back, light, bright] = [texel(0.12)?, texel(0.4)?, texel(1.)?];
        let size = (width / 480).max(1);
        let mut fill = |x: usize, y: usize, w: usize, h: usize, color: &[u8]| {
            for line in data.chunks_exact_mut(row).skip(y).take(h) {
                let end = ((x + w) * color.len()).min(line.len());
                for texel in line[(x * color.len()).min(end)..end].chunks_exact_mut(color.len()) {
                    texel.copy_from_slice(color);
                }
            }
        };
        let mut lines = wrap(&self.text, 56);
        lines.truncate(14);
        let (w, h) = (400 * size, (lines.len() * 12 + 60) * size);
        let (x, y) = (width.saturating_sub(w) / 2, height.saturating_sub(h) / 2);
        fill(x, y, w, h, &back);
        let mut write = |text: &str, x: usize, y: usize| {
            for (i, c) in text.chars().enumerate() {
                let glyph = crate::font::glyph(u8::try_from(u32::from(c)).unwrap_or(b'?'));
                for (dy, bits) in glyph.into_iter().enumerate() {
                    for dx in (0..5).filter(|dx| bits >> (4 - dx) & 1 != 0) {
                        fill(x + (6 * i + dx) * size, y + dy * size, size, size, &bright);
                    }
                }
            }
        };
        let middle = |text: &str, at: usize| (at).saturating_sub(text.chars().count() * 3 * size);
        for (i, line) in lines.iter().enumerate() {
            write(line, middle(line, width / 2), y + (16 + 12 * i) * size);
        }
        let bottom = y + h - 24 * size;
        for (i, label) in self.buttons.iter().enumerate() {
            let at = x + w * (2 * i + 1) / (2 * self.buttons.len());
            write(label, middle(label, at), bottom);
        }
        let at = x + w * (2 * self.selected as usize + 1) / (2 * self.buttons.len().max(1));
        fill(at - 40 * size, bottom + 10 * size, 80 * size, size, &light);
        d.encode(m, mip, slice, &data)
    }
}

#[test]
fn dialog_appears_waits_for_a_button_and_is_drawn() {
    let mut m = Memory::new();
    let mut v = Viewer::default();
    let (at, pad, info) = (0x1100_0000, 0x1100_0100, 0x1100_0200);
    let text: Vec<u8> = "Continue?"
        .encode_utf16()
        .flat_map(u16::to_be_bytes)
        .collect();
    m.put(0x1100_0302, &text).unwrap();
    for (o, w) in [(0, 3), (4, 2), (0x18, 0x1100_0302)] {
        m.set(at + o, w);
    }
    m.set(info, pad);
    v.call("ErrEulaCreate", 0, &mut m);
    assert!(!v.draws(false));
    v.call("ErrEulaAppearError", at, &mut m);
    assert_eq!(v.text, "Continue?");
    let state = |v: &mut Viewer, m: &mut Memory| v.call("ErrEulaGetStateErrorViewer", 0, m);
    assert_eq!(state(&mut v, &mut m), 1);
    m.set(pad + 4, A);
    for _ in 0..FADE {
        v.call("ErrEulaCalc", info, &mut m);
    }
    // A press during the animation does not count.
    assert_eq!(state(&mut v, &mut m), 2);
    assert_eq!(v.call("ErrEulaIsDecideSelectButtonError", 0, &mut m), 0);
    m.set(pad + 4, A | RIGHT);
    v.call("ErrEulaCalc", info, &mut m);
    assert_eq!(v.call("ErrEulaIsDecideSelectButtonError", 0, &mut m), 1);
    assert_eq!(v.call("ErrEulaIsDecideSelectLeftButtonError", 0, &mut m), 0);
    assert_eq!(v.call("ErrEulaGetSelectButtonNumError", 0, &mut m), 2);

    let buffer = 0x1100_1000;
    for (o, w) in [
        (0, 1),
        (4, 640),
        (8, 480),
        (0xc, 1),
        (0x10, 1),
        (0x14, 0x1a),
        (0x1c, 2),
    ] {
        m.set(buffer + o, w);
    }
    for (o, w) in [(0x24, 0x1200_0000), (0x30, 1), (0x3c, 640), (0x7c, 1)] {
        m.set(buffer + o, w);
    }
    let surf = Surf::target(&m, buffer).unwrap();
    v.draw(surf, &mut m).unwrap();
    let count = |m: &mut Memory, color: u32| {
        (0..640 * 480)
            .filter(|i| m.word(0x1200_0000 + 4 * i) == color)
            .count()
    };
    assert!(count(&mut m, 0x1f1f_1fff) > 20_000);
    assert!((100..2000).contains(&count(&mut m, u32::MAX)));
    v.call("ErrEulaDisappearError", 0, &mut m);
    for _ in 0..FADE {
        v.call("ErrEulaCalc", info, &mut m);
    }
    assert!(!v.draws(true));
}

#[test]
fn dialog_colors_fit_the_usual_targets() {
    use super::texture::Format;
    let texel = |format, c| super::video::texel(format, c).unwrap();
    let c = [1., 0.5, 0.25, 1.];
    let half: Vec<u8> = [0x3c00u16, 0x3800, 0x3400, 0x3c00]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(texel(Format::Rgba16Float, c), half);
    let packed = 0x3c0 | 0x380 << 11 | 0x1a0u32 << 22;
    assert_eq!(texel(Format::Rg11b10Ufloat, c), packed.to_le_bytes());
    assert_eq!(texel(Format::Rgba16Unorm, [1.; 4]), [255; 8]);
    let odd = texel(Format::Rgba16Float, [-2., 1e9, 1e-9, 0.]);
    assert_eq!(odd, [0, 0xc0, 0, 0x7c, 0, 0, 0, 0]);
}
