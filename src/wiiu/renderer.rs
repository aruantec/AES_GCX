//! Recording and replay of GX2 display lists. This is a private command format, not the
//! packets of the hardware. Lists live in guest buffers, so a byte copy or a restored state
//! keeps the recorded work. WUT gx2/displaylist.h.
//!
//! Models can have lists of their own with the registers of their programs. They consist of
//! packets of type 3 as in the AMD R6xx/R7xx 3D guide: two bits with 3, 14 with the number
//! of words less one, 8 for the operation.
use super::{
    Memory,
    gx2::{Call, Packet, Surf, encode},
    ops::Op,
    video::Video,
};
use serde::{Deserialize, Serialize};

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Recorder {
    /// Address, capacity and bytes in use.
    active: Option<(u32, u32, u32)>,
}

impl Recorder {
    pub fn idle(&self) -> bool {
        self.active.is_none()
    }
    /// Handles the calls about lists and those that go to the open list.
    pub fn capture(&mut self, op: Op, call: &Call, m: &mut Memory) -> Result<Option<u32>, String> {
        let [a, b, ..] = call.r;
        match op {
            Op::GX2BeginDisplayListEx => {
                if self.active.is_some() || a % 4 != 0 || b < 4 || !Memory::range(a, b as usize) {
                    return Err(format!(
                        "invalid recording at {a:08x}, size {b:x}, previous {:x?}",
                        self.active
                    ));
                }
                self.active = Some((a, b, 0));
                return Ok(Some(0));
            }
            Op::GX2EndDisplayList => {
                let (ptr, cap, len) = self.active.ok_or("no recording")?;
                if ptr != a {
                    return Err("wrong recording buffer".into());
                }
                let end = len.next_multiple_of(32).min(cap & !3);
                m.fill(ptr + len, (end - len) as usize, 0)?;
                self.active = None;
                return Ok(Some(end));
            }
            Op::GX2GetDisplayListWriteStatus => return Ok(Some(self.active.is_some() as u32)),
            Op::GX2GetCurrentDisplayList => {
                let Some((ptr, cap, _)) = self.active else {
                    return Ok(Some(0));
                };
                if a != 0 {
                    m.set(a, ptr)
                }
                if b != 0 {
                    m.set(b, cap)
                }
                return Ok(Some(1));
            }
            _ => {}
        }
        if self.active.is_none() {
            return Ok(None);
        }
        match op {
            Op::GX2CopyDisplayList => {
                if b % 4 != 0 || b > 16 << 20 {
                    return Err("invalid list copy".into());
                }
                let at = self.space(op, b)?;
                m.copy(at, a, b as usize)?;
            }
            Op::GX2SetVertexUniformReg | Op::GX2SetPixelUniformReg => {
                let packet = encode(op, call, m)?;
                let count = call.r[1];
                let at = self.space(op, 8 + 4 * count)?;
                m.set(at, packet.head());
                m.set(at + 4, packet.words[0]);
                m.copy(at + 8, call.r[2], 4 * count as usize)?;
            }
            Op::GX2ClearBuffersEx => {
                for packet in clear_both(call, m)?.into_iter().flatten() {
                    self.append(&packet, m)?;
                }
            }
            Op::GX2CopySurface | Op::GX2CopySurfaceEx if by_cpu(call, m) => return Ok(None),
            Op::GX2CopySurfaceEx => {
                for packet in copy_parts(call, m)? {
                    self.append(&packet, m)?;
                }
            }
            _ if op.recorded() || op < Op::GX2BeginDisplayListEx => {
                let packet = encode(op, call, m)?;
                self.append(&packet, m)?;
            }
            _ => return Ok(None),
        }
        Ok(Some(0))
    }
    fn space(&mut self, op: Op, bytes: u32) -> Result<u32, String> {
        let (ptr, cap, len) = self.active.as_mut().ok_or("no recording")?;
        if bytes > *cap - *len {
            return Err(format!(
                "display list overflow at {}, {len}/{cap} bytes",
                op.name()
            ));
        }
        let at = *ptr + *len;
        *len += bytes;
        Ok(at)
    }
    fn append(&mut self, packet: &Packet, m: &mut Memory) -> Result<(), String> {
        let mut at = self.space(packet.op, 4 + 4 * packet.len as u32)?;
        m.set(at, packet.head());
        for &w in &packet.words[..packet.len] {
            at += 4;
            m.set(at, w);
        }
        Ok(())
    }
}

/// Whether a copy does not go to the GPU. Assumption: it cannot use linear special surfaces,
/// so the library copies them at once. A title that loads its textures while it records
/// a list uses the memory of the source again right after the call.
fn by_cpu(call: &Call, m: &mut Memory) -> bool {
    encode(Op::GX2CopySurface, call, m).is_ok_and(|packet| {
        [0, 7].iter().any(|&at| {
            let surface = Surf(packet.words[at..at + 7].try_into().unwrap());
            !surface.none() && surface.tile() == 16
        })
    })
}

/// GX2ClearBuffersEx as two clears.
pub(super) fn clear_both(call: &Call, m: &mut Memory) -> Result<[Option<Packet>; 2], String> {
    let [color, depth, stencil, flags, ..] = call.r;
    let mut out = [None; 2];
    if color != 0 {
        out[0] = Some(encode(Op::GX2ClearColor, call, m)?);
    }
    if depth != 0 {
        let mut second = Call::new([0; 8], call.cpu);
        second.r[..3].copy_from_slice(&[depth, stencil, flags]);
        let mut packet = encode(Op::GX2ClearDepthStencilEx, &second, m)?;
        packet.words[7] = call.f(5).to_bits();
        out[1] = Some(packet);
    }
    Ok(out)
}

/// GX2CopySurfaceEx as a copy for each rectangle. It stands behind both surfaces.
pub(super) fn copy_parts(call: &Call, m: &mut Memory) -> Result<Vec<Packet>, String> {
    let count = call.r[6];
    let (rects, points) = (call.r[7], call.arg(m, 8));
    let mut packet = encode(Op::GX2CopySurface, call, m)?;
    if count > 256 {
        return Err("too many rectangles".into());
    }
    let mut out = Vec::new();
    for i in 0..count {
        let mut side = |at: u32| m.word(at).min(8192);
        let [left, top, right, bottom] = [0, 4, 8, 12].map(|o| side(rects + 16 * i + o));
        let [x, y] = [0, 4].map(|o| side(points + 8 * i + o));
        if right > left && bottom > top {
            packet.len = 17;
            packet.words[14..17].copy_from_slice(&[
                left | top << 16,
                (right - left) | (bottom - top) << 16,
                x | y << 16,
            ]);
            out.push(packet);
        }
    }
    Ok(out)
}

/// A word of a list, 0 outside of the memory.
pub(super) fn word(m: &Memory, at: u32) -> u32 {
    m.view(at, 4)
        .map_or(0, |b| u32::from_be_bytes(b.try_into().unwrap()))
}

/// Register numbers of the start of a vertex and a pixel program.
pub(super) const PROGRAMS: [u32; 2] = [0x216, 0x210];
const SET_CONTEXT_REG: u32 = 0x69;
const SET_LOOP_CONST: u32 = 0x6c;

/// Operation and number of words of a packet of type 3.
pub(super) fn hardware_packet(head: u32) -> Option<(u32, u32)> {
    (head >> 30 == 3).then_some((head >> 8 & 255, (head >> 16 & 0x3fff) + 1))
}
/// First register, address and number of the values of a packet that sets registers.
pub(super) fn register_packet(m: &Memory, at: u32) -> Option<(u32, u32, u32)> {
    values(m, at, SET_CONTEXT_REG)
}
/// The same of a packet with loop constants.
pub(super) fn loop_packet(m: &Memory, at: u32) -> Option<(u32, u32, u32)> {
    values(m, at, SET_LOOP_CONST)
}
fn values(m: &Memory, at: u32, kind: u32) -> Option<(u32, u32, u32)> {
    let (op, count) = hardware_packet(word(m, at))?;
    (op == kind && Memory::range(at, 4 + 4 * count as usize))
        .then(|| (word(m, at + 4) & 0xffff, at + 8, count - 1))
}

/// GX2PatchDisplayList: puts the address of a program in a list that sets its registers.
/// Seen with 2 for a vertex and 5 for a pixel program, and the start of the packets.
pub(super) fn patch(
    m: &mut Memory,
    [list, kind, offset, shader, ..]: [u32; 8],
) -> Result<(), String> {
    let (register, code, buffer) = match kind {
        2 => (PROGRAMS[0], 0xd4, 0x130),
        5 => (PROGRAMS[1], 0xa8, 0xe4),
        _ => return Err(format!("patch of kind {kind}")),
    };
    let program = match m.word(shader + code) {
        0 => m.word(shader + buffer),
        program => program,
    };
    let mut at = list.wrapping_add(offset);
    for _ in 0..64 {
        let (first, values, count) =
            register_packet(m, at).ok_or("no program registers in the list")?;
        if (first..first + count).contains(&register) {
            m.view(values, 4 * count as usize)?;
            m.set(values + 4 * (register - first), program >> 8);
            return Ok(());
        }
        at = values + 4 * count;
    }
    Err("no program registers in the list".into())
}

/// Performs a packet of the hardware at this place.
fn hardware(video: &mut Video, m: &Memory, at: u32) -> Result<(), String> {
    if loop_packet(m, at).is_some() {
        // They belong to the program as well.
        return Ok(());
    }
    let Some((first, values, count)) = register_packet(m, at) else {
        return Err(format!("hardware packet {:08x}", word(m, at)));
    };
    for i in 0..count {
        let register = first + i;
        let state = &mut video.state;
        if register == PROGRAMS[0] || register == PROGRAMS[1] {
            // The registers behind it belong to the program, see `draw::shaders`.
            let op = if register == PROGRAMS[0] {
                Op::GX2SetVertexShader
            } else {
                Op::GX2SetPixelShader
            };
            let mut words = [0; 18];
            words[0] = at;
            state.apply(op, 0, &words);
        } else {
            state.apply_register(register, word(m, values + 4 * i));
        }
    }
    Ok(())
}

pub(super) fn replay(
    video: &mut Video,
    m: &mut Memory,
    ptr: u32,
    len: u32,
    depth: u8,
    remaining: &mut usize,
) -> Result<(), String> {
    if len == 0 {
        return Ok(());
    }
    if depth >= 12 || len % 4 != 0 || !Memory::range(ptr, len as usize) {
        return Err("invalid or cyclic display list".into());
    }
    let mut pc = ptr;
    let end = ptr + len;
    while pc < end {
        let head = m.word(pc);
        pc += 4;
        // Packets of type 2 have no contents.
        if head == 0 || head == 0x8000_0000 {
            continue;
        }
        *remaining = remaining
            .checked_sub(1)
            .ok_or("display list budget exceeded")?;
        if let Some((_, count)) = hardware_packet(head) {
            if (end - pc) < 4 * count {
                return Err("short display list packet".into());
            }
            if let Err(reason) = hardware(video, m, pc - 4) {
                video.report(Op::GX2CallDisplayList, reason);
            }
            pc += 4 * count;
            continue;
        }
        let (op, slot, count) = Packet::parse(head).ok_or("unknown display list encoding")?;
        if (end - pc) < 4 * count as u32 {
            return Err("short display list packet".into());
        }
        let mut words = [0; 18];
        for (w, b) in words.iter_mut().zip(m.view(pc, 4 * count)?.chunks_exact(4)) {
            *w = u32::from_be_bytes(b.try_into().unwrap());
        }
        pc += 4 * count as u32;
        match op {
            Op::GX2SetVertexUniformReg | Op::GX2SetPixelUniformReg => {
                let bytes = 4 * (words[0] & 0xffff);
                if bytes > end - pc {
                    return Err("truncated uniform upload".into());
                }
                let stage = usize::from(op == Op::GX2SetPixelUniformReg);
                let data = m.view(pc, bytes as usize)?;
                video.state.set_registers(stage, words[0] >> 16, data);
                pc += bytes;
            }
            Op::GX2CallDisplayList => {
                replay(video, m, words[0], words[1], depth + 1, remaining)?;
            }
            _ => video
                .execute(op, slot, &words, m)
                .map_err(|e| format!("recorded {}: {e}", op.name()))?,
        }
    }
    Ok(())
}
