//! Chooses the instructions that are translated together.
//!
//! A trace follows the direction that conditional branches took while the code was
//! interpreted, and calls together with their returns.
//!
//! Reference: PowerPC Microprocessor Family, The Programming Environments for 32-Bit
//! Microprocessors (instruction formats).

pub const MAX: usize = 128;

#[derive(Clone, Copy, Debug)]
pub struct Ins {
    pub pc: u32,
    pub w: u32,
    /// A conditional branch is expected to be taken.
    pub taken: bool,
    /// Where the trace goes on.
    pub next: u32,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum End {
    /// Back to the first instruction.
    Loop,
    Jump(u32),
    /// To the link or count register. The branch is the last instruction.
    Lr,
    Ctr,
    /// The interpreter or the system has to execute the instruction there.
    Step(u32),
}
pub struct Trace {
    pub ins: Vec<Ins>,
    pub end: End,
}

pub fn branch_target(pc: u32, w: u32) -> u32 {
    let disp = if w >> 26 == 16 {
        w as i16 as i32 as u32 & !3
    } else {
        ((w << 6) as i32 >> 6) as u32 & !3
    };
    if w & 2 != 0 {
        disp
    } else {
        pc.wrapping_add(disp)
    }
}
/// The instruction may continue at another address than the next one.
pub fn is_branch(w: u32) -> bool {
    matches!(w >> 26, 16..=18) || w >> 26 == 19 && matches!(w >> 1 & 1023, 16 | 528 | 50)
}

/// `word` returns None outside of code. `bias` is positive for branches that were
/// taken more often than not. `is_loop` tells the heads of translated loops.
pub fn discover(
    head: u32,
    max: usize,
    mut word: impl FnMut(u32) -> Option<u32>,
    bias: impl Fn(u32) -> i8,
    is_loop: impl Fn(u32) -> bool,
) -> Trace {
    let mut ins: Vec<Ins> = Vec::with_capacity(max);
    let mut calls: Vec<u32> = Vec::new();
    let mut seen: Vec<(u32, u32)> = Vec::with_capacity(max);
    let mut pc = head;
    let end = loop {
        if !ins.is_empty() && pc == head {
            break if calls.is_empty() {
                End::Loop
            } else {
                End::Jump(pc)
            };
        }
        let place = (pc, calls.last().copied().unwrap_or(0));
        if ins.len() >= max || seen.contains(&place) || !ins.is_empty() && is_loop(pc) {
            break End::Jump(pc);
        }
        let Some(w) = word(pc) else {
            break End::Step(pc);
        };
        if w >> 26 == 0 {
            break End::Step(pc);
        }
        seen.push(place);
        let after = pc.wrapping_add(4);
        let bo = w >> 21 & 31;
        let (link, x) = (w & 1 != 0, w >> 1 & 1023);
        let mut step = Ins {
            pc,
            w,
            taken: true,
            next: after,
        };
        let choose = |back: bool| match bias(pc) {
            0 => back,
            n => n > 0,
        };
        match w >> 26 {
            18 => {
                step.next = branch_target(pc, w);
                if link {
                    calls.push(after)
                }
            }
            16 => {
                let target = branch_target(pc, w);
                if bo & 0x14 == 0 {
                    break End::Step(pc);
                }
                step.taken = bo & 0x14 == 0x14 || choose(target <= pc);
                if step.taken {
                    step.next = target;
                    if link {
                        calls.push(after)
                    }
                }
            }
            19 if x == 16 => {
                if bo & 4 == 0 || link && bo & 16 == 0 {
                    break End::Step(pc);
                }
                step.taken = bo & 16 != 0 || choose(false);
                if step.taken {
                    let back = if link { None } else { calls.pop() };
                    match back {
                        Some(back) => step.next = back,
                        None => {
                            ins.push(step);
                            break End::Lr;
                        }
                    }
                }
            }
            19 if x == 528 => {
                if bo & 0x14 != 0x14 {
                    break End::Step(pc);
                }
                ins.push(step);
                break End::Ctr;
            }
            17 => break End::Step(pc),
            _ => {}
        }
        ins.push(step);
        pc = step.next;
    };
    Trace { ins, end }
}

/// Registers that an instruction reads and writes, for the choice of host registers
/// and the size of address checks. Mistakes here cost speed only.
pub struct Uses {
    pub reads: u64,
    pub writes: u64,
    pub floats: u32,
}
pub fn uses(w: u32) -> Uses {
    let (d, a, b, c) = (w >> 21 & 31, w >> 16 & 31, w >> 11 & 31, w >> 6 & 31);
    let (di, ai, bi) = (1u64 << d, 1u64 << a, 1u64 << b);
    let base = if a == 0 { 0 } else { ai };
    let x = w >> 1 & 1023;
    let mut u = Uses {
        reads: 0,
        writes: 0,
        floats: 0,
    };
    let (fd, fa, fb, fc) = (1u32 << d, 1u32 << a, 1u32 << b, 1u32 << c);
    match w >> 26 {
        7 | 8 | 12 | 13 => (u.reads, u.writes) = (ai, di),
        14 | 15 => (u.reads, u.writes) = (base, di),
        10 | 11 => u.reads = ai,
        20 => (u.reads, u.writes) = (di | ai, ai),
        21 | 24..=29 => (u.reads, u.writes) = (di, ai),
        23 => (u.reads, u.writes) = (di | bi, ai),
        16 | 18 | 19 => {
            if w >> 26 == 19 && x == 16 {
                u.reads |= 1 << 32
            }
            if w >> 26 == 19 && x == 528 || w >> 26 == 16 && d & 4 == 0 {
                u.reads |= 1 << 33
            }
            if w & 1 != 0 && (w >> 26 != 19 || x == 16 || x == 528) {
                u.writes |= 1 << 32
            }
        }
        op @ 32..=45 => {
            let store = matches!(op & !1, 36 | 38 | 44);
            u.reads = base | if store { di } else { 0 };
            u.writes = if store { 0 } else { di } | if op & 1 != 0 { ai } else { 0 };
        }
        46 => (u.reads, u.writes) = (base, !0 << d & 0xffff_ffff),
        47 => u.reads = base | !0 << d & 0xffff_ffff,
        op @ (48..=57 | 60 | 61) => {
            u.reads = base;
            u.writes = if op & 1 != 0 { ai } else { 0 };
            if matches!(op, 52..=55 | 60 | 61) {
                u.floats = fd
            }
        }
        4 if matches!(x & 31, 6 | 7) => {
            (u.reads, u.writes) = (base | bi, if x & 32 != 0 { ai } else { 0 });
            if x & 1 != 0 {
                u.floats = fd
            }
        }
        4 | 59 | 63 => u.floats = fa | fb | fc,
        31 => match x {
            0 | 32 => u.reads = ai | bi,
            24 | 28 | 60 | 124 | 284 | 316 | 412 | 444 | 476 | 536 | 792 => {
                (u.reads, u.writes) = (di | bi, ai)
            }
            26 | 824 | 922 | 954 => (u.reads, u.writes) = (di, ai),
            83 => u.writes = di,
            144 | 146 => u.reads = di,
            467 => {
                u.reads = di;
                match a {
                    8 => u.writes = 1 << 32,
                    9 => u.writes = 1 << 33,
                    _ => {}
                }
            }
            339 | 371 | 19 => {
                u.writes = di;
                match a {
                    8 if x == 339 => u.reads = 1 << 32,
                    9 if x == 339 => u.reads = 1 << 33,
                    _ => {}
                }
            }
            20 | 23 | 87 | 279 | 343 | 534 | 790 => (u.reads, u.writes) = (base | bi, di),
            55 | 119 | 311 | 375 => (u.reads, u.writes) = (base | bi, di | ai),
            150 | 151 | 215 | 407 | 662 | 918 => u.reads = base | bi | di,
            183 | 247 | 439 => (u.reads, u.writes) = (base | bi | di, ai),
            535 | 599 => u.reads = base | bi,
            567 | 631 => (u.reads, u.writes) = (base | bi, ai),
            663 | 727 | 983 => (u.reads, u.floats) = (base | bi, fd),
            695 | 759 => (u.reads, u.writes, u.floats) = (base | bi, ai, fd),
            1014 => u.reads = base | bi,
            54 | 86 | 246 | 278 | 306 | 370 | 470 | 566 | 598 | 854 | 982 => {}
            _ => (u.reads, u.writes) = (ai | bi, di),
        },
        _ => {}
    }
    u
}
