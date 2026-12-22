//! Hot straight-line Gekko blocks. Win64 leaf ABI on all x86-64 hosts.
//! RCX = CPU, RDX = MEM1, R8D = budget, R9D = retired instructions.
//! RAX, R10, R11 and XMM0..2 are scratch. Argument five is a read-only slot table.
use crate::{Cpu, RAM, cpu::mask};
use dynasmrt::{
    AssemblyOffset, DynamicLabel, DynasmApi, DynasmLabelApi, ExecutableBuffer, dynasm,
    mmap::MutableBuffer,
};
use std::{mem::offset_of, sync::Arc};
type Assembler = dynasmrt::VecAssembler<dynasmrt::x64::X64Relocation>;
const PC: i32 = offset_of!(Cpu, pc) as i32;
const CR: i32 = offset_of!(Cpu, cr) as i32;
const CTR: i32 = offset_of!(Cpu, ctr) as i32;
const LR: i32 = offset_of!(Cpu, lr) as i32;
const XER: i32 = offset_of!(Cpu, xer) as i32;
const FPR: i32 = offset_of!(Cpu, fpr) as i32;
const TB_BASE: i32 = offset_of!(Cpu, tb_base) as i32;
const NATIVE_ENTRY: i32 = offset_of!(Cpu, native_entry) as i32;
const MEM2_DELTA: i32 = offset_of!(Cpu, mem2_delta) as i32;
const LOCKED_DELTA: i32 = offset_of!(Cpu, locked_delta) as i32;
const MEM2_SIZE: i32 = offset_of!(Cpu, mem2_size) as i32;
const GATHER_BLOCK: i32 = offset_of!(Cpu, gather_block) as i32;

/// GCX_NATIVE_GATHER_OFF: leave gather-pipe stores to the dispatcher (A/B).
fn gather_native() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GCX_NATIVE_GATHER_OFF").is_none())
}

/// Execute a run of `count` D-form stores (stw, stb, sth, stfs, psq_st)
/// starting at `pc` whose head addresses the write-gather pipe, exactly as
/// the dispatcher's store loop would: same instruction words from RAM, same
/// bus cycle count for each store, and a stop after any store that reaches
/// the native cycle limit or the bus deadline, or leaves an enabled
/// interrupt pending. A member outside the gather pipe is not executed.
/// Returns the stores executed, with bit 8 set when native code must exit.
unsafe extern "win64" fn gather_run(cpu: *mut Cpu, pc: u32, count: u32, retired: u32) -> u32 {
    // SAFETY: the dispatcher set bus_ptr to its live bus for this native
    // run and native code holds no other reference across the call.
    let cpu = unsafe { &mut *cpu };
    // Without a live native call there is no bus: exit before the store.
    if cpu.bus_ptr == 0 {
        return 1 << 8;
    }
    let bus = unsafe { &mut *(cpu.bus_ptr as *mut crate::bus::Bus) };
    let saved = bus.cycles;
    // GX copies and a PI FIFO buffer overlapping this block can rewrite its
    // code. Stop after such a store so the dispatcher revalidates it.
    let block = cpu.gather_block as usize;
    let fifo = (bus.reg(0x300c) & 0x3ffffe0) as usize..(bus.reg(0x3010) & 0x3ffffe0) as usize + 32;
    let overlap = fifo.start < block + 128 && block < fifo.end;
    let copies = bus.gx.copies;
    let mut done = 0;
    let mut stop = false;
    while done < count {
        let at = (pc.wrapping_add(4 * done) & 0x3fffffff) as usize;
        let w = u32::from_be_bytes(bus.ram[at..at + 4].try_into().unwrap());
        let op = w >> 26;
        let a = (w >> 16 & 31) as usize;
        let base = if a == 0 { 0 } else { cpu.gpr[a] };
        let displacement = if op == 60 {
            (w << 20) as i32 >> 20
        } else {
            w as i16 as i32
        };
        let addr = base.wrapping_add_signed(displacement);
        if addr & 0x3fffffe0 != 0xc008000 {
            stop = true;
            break;
        }
        bus.cycles = cpu.native_entry + u64::from(retired + done);
        cpu.pc = pc.wrapping_add(4 * done + 4);
        if op == 60 {
            cpu.quantized(w, addr, bus);
        } else {
            cpu.transfer(op, (w >> 21 & 31) as usize, a, addr, bus);
        }
        cpu.gather_stores += 1;
        done += 1;
        if bus.cycles + 1 >= cpu.native_until.min(bus.deadline)
            || bus.irq && cpu.msr & 0x8000 != 0
            || overlap
            || bus.gx.copies != copies
        {
            stop = true;
            break;
        }
    }
    bus.cycles = saved;
    done | u32::from(stop) << 8
}
const SLOTS: usize = 1 << 19;
const HIGH_MIX: i32 = 0x51637;
type Entry = unsafe extern "win64" fn(*mut Cpu, *mut u8, u32, u32, *const Slot, *const u32) -> u32;
#[repr(C)]
#[derive(Default)]
struct Slot {
    entry: Option<Entry>,
    tag: u32,
    hits: u16,
    misses: u8,
    flags: u8,
}
// A failed MEM1 guard exits before the access. The caller must execute
// that instruction on the bus before looking up another block.
pub const BUS_EXIT: u32 = 1 << 16;
const STABLE: u8 = 64;
pub struct Cache {
    slots: Vec<Slot>,
    pages: Vec<Option<Arc<ExecutableBuffer>>>,
    count: usize,
    fresh: Vec<(usize, AssemblyOffset)>,
    pending: Vec<u8>,
    pub enabled: bool,
    pub skipped: u64,
}
impl Cache {
    pub fn new() -> Self {
        Self {
            slots: (0..SLOTS).map(|_| Slot::default()).collect(),
            pages: vec![None; SLOTS],
            count: 0,
            fresh: Vec::new(),
            pending: Vec::new(),
            enabled: true,
            skipped: 0,
        }
    }
    // No executable pointer is published before its backing allocation
    // is sealed. Each slot holds a strong reference in the parallel array.
    pub fn pack(&mut self) {
        if self.fresh.is_empty() {
            return;
        }
        let len = self.pending.len();
        let code = MutableBuffer::new(len).ok().and_then(|mut page| {
            page.set_len(len);
            page.copy_from_slice(&self.pending);
            page.make_exec().ok().map(Arc::new)
        });
        for (key, at) in self.fresh.drain(..) {
            let s = &mut self.slots[key];
            if let Some(page) = &code {
                self.pages[key] = Some(page.clone());
                // SAFETY: at is the start of a complete leaf function using Entry's ABI.
                s.entry = Some(unsafe { std::mem::transmute::<*const u8, Entry>(page.ptr(at)) });
            } else {
                s.flags = 0;
                s.hits = 0;
                self.count -= 1
            }
        }
        self.pending.clear()
    }
    #[cold]
    fn translate(&mut self, pc: u32, key: usize, source: &[u8], gqr: &[u32]) {
        self.slots[key].hits = u16::MAX;
        let Some((flags, bytes)) = compile(pc, source, gqr) else {
            return;
        };
        let at = self.pending.len().next_multiple_of(16);
        self.pending.resize(at, 0xcc);
        self.pending.extend_from_slice(&bytes);
        for i in 1..(flags & 63) as usize {
            let p = (pc as usize & 0x3fff_ffff) + i * 4;
            let s = &mut self.slots[index(p)];
            if s.flags == 0 && s.hits != u16::MAX {
                s.hits /= 2
            }
        }
        self.slots[key].flags = flags;
        self.count += 1;
        self.fresh.push((key, AssemblyOffset(at)));
        if self.fresh.len() >= 64 {
            self.pack()
        }
    }
    #[inline(always)]
    /// Run native code at `p` (physical) for at most `budget` instructions.
    /// The bus is borrowed exclusively for the whole call: native code and
    /// gather_run reach it and its RAM only through pointers derived from
    /// this one borrow, and no other reference to it is live meanwhile.
    pub fn run(&mut self, cpu: &mut Cpu, bus: &mut crate::bus::Bus, p: usize, budget: u32) -> u32 {
        if !self.enabled || budget < 2 {
            return 0;
        }

        let pc = cpu.pc;
        let key = index(p);
        let slot = &mut self.slots[key];
        if slot.tag != pc {
            if slot.flags != 0 {
                // Never replace a pending slot. Its page has not been published.
                if slot.entry.is_none() || slot.misses < 255 {
                    slot.misses = slot.misses.saturating_add(1);
                    return 0;
                }
                slot.entry = None;
                self.pages[key] = None;
                self.count -= 1;
            }
            *slot = Slot {
                tag: pc,
                ..Default::default()
            };
            return 0;
        }
        let Some(entry) = slot.entry else {
            if slot.flags != 0 {
                slot.hits -= 1;
                if slot.hits <= u16::MAX - 6 {
                    self.pack()
                }
            } else if slot.hits < u16::MAX {
                slot.hits += 1;
                let threshold = 8 + ((self.count >> 12) as u16).pow(2);
                if slot.hits >= threshold && self.count < 65536 {
                    self.translate(pc, key, &bus.ram[p..], &cpu.spr[912..920])
                }
            }
            return 0;
        };
        slot.misses = 0;
        let flags = slot.flags;
        if (flags & 63) as u32 > budget {
            return 0;
        }
        // SAFETY: slots and their backing pages are immutable during execution.
        // Addresses in MEM1 are guarded by the emitter. The entry guard validates
        // all instruction bytes against the current RAM before retiring anything.
        let bus: *mut crate::bus::Bus = bus;
        // SAFETY: derived from the exclusive bus borrow; `bus` is not used
        // through any other path until the native call returns.
        let ram = unsafe { (*bus).ram.as_mut_ptr() };
        cpu.bus_ptr = bus as usize;
        let retired = unsafe {
            entry(
                cpu,
                ram,
                budget,
                0,
                self.slots.as_ptr(),
                cpu.spr[912..=920].as_ptr(),
            )
        };
        cpu.bus_ptr = 0;
        if retired == u32::MAX {
            self.slots[key] = Slot::default();
            self.pages[key] = None;
            self.count -= 1;
            return 0;
        }
        if flags & STABLE != 0 && retired != 0 && retired < BUS_EXIT && cpu.pc == pc {
            let skip = (budget - retired) / retired * retired;
            self.skipped += skip as u64;
            return retired + skip;
        }
        retired
    }
}
#[inline]
fn index(p: usize) -> usize {
    ((p >> 2) ^ ((p >> 21) * HIGH_MIX as usize)) & (SLOTS - 1)
}
// A direct branch may tail-jump only to a sealed, validated entry in this
// machine. Stable polls return to the dispatcher. The callee
// checks its own source bytes before executing, even on a chained edge.
fn link(a: &mut Assembler, dest: u32) {
    let idx = (index((dest & 0x3fff_ffff) as usize) * size_of::<Slot>()) as i32;
    let tag = idx + offset_of!(Slot, tag) as i32;
    let flags = idx + offset_of!(Slot, flags) as i32;
    // Chained blocks read their own constant PC. Publish it only at a
    // side exit, including a failed callee guard. Keep these local jumps
    // short since direct links also occur on untaken conditional paths.
    dynasm!(a;mov r11,[rsp+40];cmp DWORD [r11+tag],dest as i32;jne BYTE >leave
        ;movzx eax,BYTE [r11+flags];test al,-64i8;jnz BYTE >leave
        ;add eax,r9d;cmp eax,r8d;ja BYTE >leave
        ;mov r10,[r11+idx];test r10,r10;jz BYTE >leave;jmp r10
        ;leave:;mov DWORD [rcx+PC],dest as i32;mov eax,r9d;ret);
}
fn compare(a: &mut Assembler, field: u32, signed: bool) {
    // MOV and CMOV preserve the original comparison flags. Select the
    // shifted condition field directly, then merge XER.SO.
    let s = 28 - 4 * field;
    dynasm!(a;mov eax,4i32<<s;mov r10d,8i32<<s;mov r11d,2i32<<s);
    if signed {
        dynasm!(a;cmovl eax,r10d)
    } else {
        dynasm!(a;cmovb eax,r10d)
    }
    dynasm!(a;cmove eax,r11d;mov r10d,[rcx+XER];shr r10d,31);
    if s != 0 {
        dynasm!(a;shl r10d,s as i8)
    }
    dynasm!(a;or eax,r10d;mov r11d,[rcx+CR];and r11d,!(15i32<<s);or eax,r11d;mov [rcx+CR],eax)
}
fn compile(start: u32, source: &[u8], gqr: &[u32]) -> Option<(u8, Vec<u8>)> {
    let mut a = Assembler::new(0);
    let mut exits = Vec::new();
    let mut shuffle_words = false;
    let ssse3 = std::is_x86_feature_detected!("ssse3");
    let sse41 = std::is_x86_feature_detected!("sse4.1");
    dynasm!(a;begin:);
    let mut len = 0;
    let mut ended = false;
    let (mut inputs, mut outputs) = (0u32, 0u32);
    let mut pure = true;
    let mut stable = false;
    let mut quantizers = 0u32;
    // Register descriptors are local to the straight path. Spill on
    // every definition so exits and loop entry always see an exact CPU.
    let mut xmm0_pair = None;
    let mut eax_value = None;
    let mut comparison = false;
    let mut checked_until = 0;
    let mut previous_offset = 0;
    let movbe = std::is_x86_feature_detected!("movbe");
    // After a gather-pipe run handled by gather_run: resume here, at this
    // instruction index, with no register forwarding.
    let mut pending_skip: Option<(DynamicLabel, u32)> = None;
    let fma = std::is_x86_feature_detected!("fma");
    for bytes in source.as_chunks::<4>().0.iter().take(32) {
        if let Some((label, at)) = pending_skip
            && at == len
        {
            dynasm!(a;=>label);
            pending_skip = None;
            xmm0_pair = None;
            eax_value = None;
            comparison = false;
        }
        let w = u32::from_be_bytes(*bytes);
        if Cpu::illegal_fp(w) {
            break;
        }
        let op = w >> 26;
        let x = w >> 1 & 1023;
        let d = (w >> 21 & 31) as i32 * 4;
        let l = (w >> 16 & 31) as i32 * 4;
        let r = (w >> 11 & 31) as i32 * 4;
        let imm = w as i16 as i32;
        let fd = FPR + d * 4;
        let fa = FPR + l * 4;
        let fb = FPR + r * 4;
        let fc = FPR + ((w >> 6 & 31) * 16) as i32;
        let pc = start.wrapping_add(len * 4);
        let next = pc.wrapping_add(4);
        let rc = w & 1 != 0;
        // A loop whose outputs never influence its live inputs reaches
        // a fixed point in one iteration. CR is only consumed by b(c).
        let bit = |r: i32| 1u32 << (r / 4);
        let base = if l == 0 { 0 } else { bit(l) };
        let (reads, writes) = match op {
            7 => (bit(l), bit(d)),
            10 | 11 => (bit(l), 0),
            14 | 15 => (base, bit(d)),
            20 => (bit(d) | bit(l), bit(l)),
            21 | 24..=29 => (bit(d), bit(l)),
            31 if x == 0 || x == 32 => (bit(l) | bit(r), 0),
            32 | 34 | 40 | 42 => (base, bit(d)),
            16 if (d / 4) & 4 != 0 => (0, 0),
            18 => (0, 0),
            _ => {
                pure = false;
                (0, 0)
            }
        };
        inputs |= reads & !outputs;
        outputs |= writes;
        let fp = xmm0_pair.take();
        // These integer forms leave XMM0 and all FPRs untouched. Keep
        // forwarding the pair across address arithmetic and integer loads.
        if matches!(op, 7 | 8 | 10..=15 | 20..=29 | 32..=45) {
            xmm0_pair = fp;
        }
        let reg = eax_value.take();
        let cr_in_eax = std::mem::take(&mut comparison);
        match op {
            8 | 12 | 13 => {
                if op == 8 {
                    dynasm!(a;mov eax,imm;sub eax,[rcx+l];setae r10b)
                } else {
                    dynasm!(a;mov eax,[rcx+l];add eax,imm;setb r10b)
                }
                dynasm!(a;mov [rcx+d],eax;movzx r10d,r10b;shl r10d,29;and DWORD [rcx+XER],!(1i32<<29);or [rcx+XER],r10d);
                if op == 13 {
                    dynasm!(a;test eax,eax);
                    compare(&mut a, 0, true)
                }
            }
            7 => dynasm!(a;imul eax,[rcx+l],imm;mov [rcx+d],eax),
            10 | 11 => {
                let k = if op == 11 { imm } else { w as u16 as i32 };
                if reg == Some(l) {
                    dynasm!(a;cmp eax,k)
                } else {
                    dynasm!(a;cmp DWORD [rcx+l],k)
                }
                comparison = true;
                compare(&mut a, w >> 23 & 7, op == 11)
            }
            14 | 15 => {
                let k = if op == 14 { imm } else { imm << 16 };
                if l == 0 {
                    dynasm!(a;mov eax,k;mov [rcx+d],eax);
                    eax_value = Some(d);
                } else if reg == Some(l) {
                    dynasm!(a;add eax,k;mov [rcx+d],eax);
                    eax_value = Some(d);
                } else if l == d {
                    dynasm!(a;add DWORD [rcx+d],k)
                } else {
                    dynasm!(a;mov eax,[rcx+l];add eax,k;mov [rcx+d],eax);
                    eax_value = Some(d);
                }
            }
            20 | 21 | 23 => {
                let m = mask(w) as i32;
                if reg != Some(d) {
                    dynasm!(a;mov eax,[rcx+d])
                }
                if op == 23 {
                    // CL supplies the variable shift. Keep the CPU pointer
                    // live across the rotate, including when RA aliases RB.
                    dynasm!(a;mov r10,rcx;mov ecx,[rcx+r];rol eax,cl;mov rcx,r10)
                } else if r != 0 {
                    dynasm!(a;rol eax,(r/4) as i8)
                }
                dynasm!(a;and eax,m);
                if !rc {
                    eax_value = Some(l);
                }
                if op == 20 {
                    dynasm!(a;mov r10d,[rcx+l];and r10d,!m;or eax,r10d)
                }
                dynasm!(a;mov [rcx+l],eax);
                if rc {
                    dynasm!(a;test eax,eax);
                    compare(&mut a, 0, true)
                }
            }
            24..=29 => {
                let k = ((w & 65535) << ((op & 1) * 16)) as i32;
                if reg != Some(d) {
                    dynasm!(a;mov eax,[rcx+d])
                }
                if op < 28 {
                    eax_value = Some(l);
                }
                match op {
                    24 | 25 => dynasm!(a;or eax,k),
                    26 | 27 => dynasm!(a;xor eax,k),
                    _ => dynasm!(a;and eax,k),
                }
                dynasm!(a;mov [rcx+l],eax);
                if op >= 28 {
                    dynasm!(a;test eax,eax);
                    compare(&mut a, 0, true)
                }
            }
            31 if x == 0 || x == 32 => {
                dynasm!(a;mov eax,[rcx+l];cmp eax,[rcx+r]);
                comparison = true;
                compare(&mut a, w >> 23 & 7, x == 0)
            }
            31 if matches!(x, 24 | 26 | 536 | 824) => {
                dynasm!(a;mov eax,[rcx+d]);
                match x {
                    26 => {
                        // BSR leaves its destination undefined on zero.
                        dynasm!(a;mov r10d,63;bsr eax,eax;cmovz eax,r10d;xor eax,31)
                    }
                    824 => {
                        let shift = (r / 4) as u8;
                        let bits = (1i32 << shift).wrapping_sub(1);
                        dynasm!(a;mov r10d,eax;sar r10d,31;and r10d,eax;test r10d,bits;setnz r10b;
                            movzx r10d,r10b;shl r10d,29;and DWORD [rcx+XER],!(1i32<<29);or [rcx+XER],r10d;sar eax,shift as i8)
                    }
                    _ => {
                        // The count uses six bits. SSE2 zeros 32-bit lanes
                        // for shifts 32..63 instead of wrapping the count.
                        dynasm!(a;mov r10d,[rcx+r];and r10d,63;movd xmm1,r10d;movd xmm0,eax);
                        if x == 24 {
                            dynasm!(a;pslld xmm0,xmm1)
                        } else {
                            dynasm!(a;psrld xmm0,xmm1)
                        }
                        dynasm!(a;movd eax,xmm0)
                    }
                }
                dynasm!(a;mov [rcx+l],eax);
                if rc {
                    dynasm!(a;test eax,eax);
                    compare(&mut a, 0, true)
                }
            }
            31 if matches!(x, 8 | 10 | 136 | 138 | 200 | 202 | 232 | 234) => {
                dynasm!(a;mov eax,[rcx+l]);
                if x & 2 == 0 {
                    dynasm!(a;not eax)
                }
                if x < 16 {
                    if x == 8 {
                        dynasm!(a;stc)
                    } else {
                        dynasm!(a;clc)
                    }
                } else {
                    dynasm!(a;bt DWORD [rcx+XER],29)
                }
                match x {
                    200 | 202 => dynasm!(a;adc eax,0),
                    232 | 234 => dynasm!(a;adc eax,-1),
                    _ => dynasm!(a;adc eax,[rcx+r]),
                }
                dynasm!(a;setb r10b;mov [rcx+d],eax;movzx r10d,r10b;shl r10d,29;
                    and DWORD [rcx+XER],!(1i32<<29);or [rcx+XER],r10d);
                if rc {
                    dynasm!(a;test eax,eax);
                    compare(&mut a, 0, true)
                }
            }
            19 if matches!(x, 449 | 193 | 257) => {
                let dst = 31 - d / 4;
                dynasm!(a;mov eax,[rcx+CR];mov r10d,eax;mov r11d,eax;
                    shr r10d,(31-l/4)as i8;shr r11d,(31-r/4)as i8);
                match x {
                    449 => dynasm!(a;or r10d,r11d),
                    193 => dynasm!(a;xor r10d,r11d),
                    _ => dynasm!(a;and r10d,r11d),
                }
                dynasm!(a;and r10d,1;shl r10d,dst as i8;and eax,!(1i32<<dst);or eax,r10d;mov [rcx+CR],eax)
            }
            63 if !rc && x == 15 => {
                // Rust's saturating f64 -> i32 conversion maps NaN to zero.
                dynasm!(a;movsd xmm0,[rcx+fb];cvttsd2si eax,xmm0;cmp eax,i32::MIN;jne >converted;
                    xorpd xmm1,xmm1;ucomisd xmm0,xmm1;mov r10d,i32::MAX;mov r11d,0;
                    cmova eax,r10d;cmovp eax,r11d;converted:;
                    mov r10,QWORD 0xfff8000000000000u64 as i64;or rax,r10;mov [rcx+fd],rax)
            }
            4 if matches!(x & 31, 10 | 11) && !rc => {
                xmm0_pair = Some(fd);
                dynasm!(a;movsd xmm0,[rcx+fa];addsd xmm0,[rcx+fb+8]);
                if x & 1 == 0 {
                    dynasm!(a;movhpd xmm0,[rcx+fc+8])
                } else {
                    dynasm!(a;unpcklpd xmm0,xmm0;movlpd xmm0,[rcx+fc])
                }
                dynasm!(a;cvtpd2ps xmm0,xmm0;cvtps2pd xmm0,xmm0;movupd [rcx+fd],xmm0)
            }
            31 if matches!(
                x,
                266 | 40 | 235 | 28 | 316 | 444 | 124 | 922 | 954 | 284 | 412
            ) =>
            {
                let (s, t) = if matches!(x, 266 | 40 | 235) {
                    (l, d)
                } else {
                    (d, l)
                };
                dynasm!(a;mov eax,[rcx+s]);
                match x {
                    266 => dynasm!(a;add eax,[rcx+r]),
                    40 => dynasm!(a;neg eax;add eax,[rcx+r]),
                    235 => dynasm!(a;imul eax,[rcx+r]),
                    28 => dynasm!(a;and eax,[rcx+r]),
                    316 => dynasm!(a;xor eax,[rcx+r]),
                    444 => dynasm!(a;or eax,[rcx+r]),
                    124 => dynasm!(a;or eax,[rcx+r];not eax),
                    // eqv: NOT (rS XOR rB). orc: rS OR NOT rB.
                    284 => dynasm!(a;xor eax,[rcx+r];not eax),
                    412 => dynasm!(a;mov r10d,[rcx+r];not r10d;or eax,r10d),
                    922 => dynasm!(a;movsx eax,ax),
                    _ => dynasm!(a;movsx eax,al),
                }
                dynasm!(a;mov [rcx+t],eax);
                if !rc {
                    eax_value = Some(t);
                }
                if rc {
                    dynasm!(a;test eax,eax);
                    compare(&mut a, 0, true)
                }
            }
            31 if matches!(
                x,
                54 | 86 | 246 | 278 | 306 | 370 | 470 | 566 | 598 | 854 | 982
            ) => {}
            31 if matches!(x, 104 | 60 | 476) => {
                if x == 104 {
                    dynasm!(a;mov eax,[rcx+l];neg eax;mov [rcx+d],eax);
                } else {
                    dynasm!(a;mov eax,[rcx+r]);
                    if x == 60 {
                        dynasm!(a;not eax;and eax,[rcx+d])
                    } else {
                        dynasm!(a;and eax,[rcx+d];not eax)
                    }
                    dynasm!(a;mov [rcx+l],eax);
                }
                if rc {
                    dynasm!(a;test eax,eax);
                    compare(&mut a, 0, true)
                }
            }
            31 if matches!(x, 459 | 491) => {
                // Use a widened signed divide so MIN / -1 wraps to the
                // reference low word. Keep the RAM pointer across IDIV.
                dynasm!(a;mov r11,rdx;xor eax,eax;movsxd r10,DWORD [rcx+r];test r10,r10;jz >quotient);
                if x == 491 {
                    dynasm!(a;movsxd rax,DWORD [rcx+l];cqo;idiv r10)
                } else {
                    dynasm!(a;mov eax,[rcx+l];xor edx,edx;div r10d)
                }
                dynasm!(a;quotient:;mov rdx,r11;mov [rcx+d],eax);
                if rc {
                    dynasm!(a;test eax,eax);
                    compare(&mut a, 0, true)
                }
            }
            19 if x == 150 => {}
            31 if matches!(x, 19 | 83) => {
                let src = if x == 19 {
                    CR
                } else {
                    offset_of!(Cpu, msr) as i32
                };
                dynasm!(a;mov eax,[rcx+src];mov [rcx+d],eax)
            }
            19 if matches!(x, 16 | 528) && (d / 4) & 4 != 0 => {
                let src = if x == 16 { LR } else { CTR };
                len += 1;
                dynasm!(a;mov eax,[rcx+src];and eax,-4);
                if (d / 4) & 16 == 0 {
                    dynasm!(a;mov r10d,next as i32;test DWORD [rcx+CR],1i32<<(31-l/4));
                    if (d / 4) & 8 != 0 {
                        dynasm!(a;cmovz eax,r10d)
                    } else {
                        dynasm!(a;cmovnz eax,r10d)
                    }
                }
                dynasm!(a;mov [rcx+PC],eax);
                if rc {
                    dynasm!(a;mov DWORD [rcx+LR],next as i32)
                }
                // The register target is guest controlled. Bound the hash
                // before accessing the table, and compare the entire PC tag.
                const _: () = assert!(
                    size_of::<Slot>() == 16
                        && offset_of!(Slot, tag) == 8
                        && offset_of!(Slot, flags) == 15
                );
                dynasm!(a;add r9d,len as i32;mov r10d,eax;and r10d,0x3fffffff
                    ;shr r10d,21;imul r10d,r10d,HIGH_MIX;mov r11d,eax;shr r11d,2
                    ;xor r10d,r11d;and r10d,(SLOTS-1)as i32;shl r10d,4
                    ;add r10,[rsp+40];cmp [r10+8],eax;jne >leave
                    ;movzx eax,BYTE [r10+15];add eax,r9d;cmp eax,r8d;ja >leave
                    ;test BYTE [r10+15],-64;jnz >leave
                    ;mov r10,[r10];test r10,r10;jz >leave;jmp r10
                    ;leave:;mov eax,r9d;ret);
                ended = true;
                break;
            }
            31 if matches!(x, 11 | 75) => {
                // The high word of the 64-bit product. MUL clobbers RDX,
                // which holds the RAM pointer.
                dynasm!(a;mov r11,rdx;mov eax,[rcx+l]);
                if x == 11 {
                    dynasm!(a;mul DWORD [rcx+r])
                } else {
                    dynasm!(a;imul DWORD [rcx+r])
                }
                dynasm!(a;mov eax,edx;mov rdx,r11;mov [rcx+d],eax);
                if rc {
                    dynasm!(a;test eax,eax);
                    compare(&mut a, 0, true)
                }
            }
            // dcbz: zero the aligned 32-byte line in MEM1 or Wii MEM2. A
            // line overlapping this block, or any other address, takes the bus.
            31 if x == 1014 => {
                let miss = a.new_dynamic_label();
                let mem2 = a.new_dynamic_label();
                let ready = a.new_dynamic_label();
                exits.push((miss, pc, len));
                dynasm!(a;mov eax,[rcx+r]);
                if l != 0 {
                    dynasm!(a;add eax,[rcx+l])
                }
                let first = (start & 0x3fffffff).wrapping_sub(31);
                dynasm!(a;lea r10d,[rax-0x40000000];cmp r10d,0x40000000;jb =>miss
                    ;and eax,0x3fffffe0;cmp eax,RAM as i32-32;ja =>mem2
                    ;lea r10d,[rax-first as i32];cmp r10d,128+31;jb =>miss;jmp =>ready
                    ;=>mem2;lea r10d,[rax-0x10000000];cmp r10d,[rcx+MEM2_SIZE];jae =>miss
                    ;mov eax,r10d;add rax,[rcx+MEM2_DELTA]
                    ;=>ready;xor r10d,r10d
                    ;mov [rdx+rax],r10;mov [rdx+rax+8],r10;mov [rdx+rax+16],r10;mov [rdx+rax+24],r10);
            }
            // mfspr/mftb TBL (268) and TBU (269): the interpreter's time base
            // at this instruction, tb_base + cycles / 12, where the cycle
            // count is the entry count plus the instructions retired so far.
            31 if matches!(x, 339 | 371) && r == 32 && matches!(l, 48 | 52) => {
                dynasm!(a;mov r11,rdx;mov rax,[rcx+NATIVE_ENTRY];add rax,r9;add rax,len as i32
                    ;xor edx,edx;mov r10d,12;div r10;add rax,[rcx+TB_BASE];mov rdx,r11);
                if l == 52 {
                    dynasm!(a;shr rax,32);
                }
                dynasm!(a;mov [rcx+d],eax)
            }
            31 if matches!(x, 339 | 467) && r == 0 && matches!(l, 4 | 32 | 36) => {
                let spr = match l {
                    4 => XER,
                    32 => LR,
                    _ => CTR,
                };
                let (src, dst) = if x == 339 { (spr, d) } else { (d, spr) };
                dynasm!(a;mov eax,[rcx+src];mov [rcx+dst],eax)
            }
            4 | 63 if matches!(x, 0 | 32) || op == 4 && matches!(x, 64 | 96) => {
                let lane = (x >> 6) as i32 * 8;
                let shift = 28 - (w >> 23 & 7) * 4;
                let fpscr = offset_of!(Cpu, fpscr) as i32;
                // Unordered sets CF, ZF and PF. Select it last.
                dynasm!(a;movsd xmm0,[rcx+fa+lane];ucomisd xmm0,[rcx+fb+lane]
                    ;mov eax,4;mov r10d,8;mov r11d,2;cmovb eax,r10d;cmove eax,r11d
                    ;mov r10d,1;cmovp eax,r10d
                    ;mov r10d,eax;shl r10d,12;and DWORD [rcx+fpscr],!0xf000i32;or [rcx+fpscr],r10d
                    ;shl eax,shift as i8;and DWORD [rcx+CR],!(15i32<<shift);or [rcx+CR],eax)
            }
            63 if !rc && matches!(x, 12 | 40 | 72 | 136 | 264) => {
                if x == 12 {
                    dynasm!(a;cvtsd2ss xmm0,[rcx+fb];cvtss2sd xmm0,xmm0;unpcklpd xmm0,xmm0;movupd [rcx+fd],xmm0)
                } else {
                    dynasm!(a;mov rax,[rcx+fb]);
                    match x {
                        40 => dynasm!(a;btc rax,63),
                        136 => dynasm!(a;bts rax,63),
                        264 => dynasm!(a;btr rax,63),
                        _ => {}
                    }
                    dynasm!(a;mov [rcx+fd],rax)
                }
            }
            4 if matches!(x, 528 | 560 | 592 | 624) && !rc => {
                xmm0_pair = Some(fd);
                let p = fa + (x >> 6 & 1) as i32 * 8;
                let q = fb + (x >> 5 & 1) as i32 * 8;
                dynasm!(a;movsd xmm0,[rcx+p];movhpd xmm0,[rcx+q];movupd [rcx+fd],xmm0)
            }
            4 if !rc
                && (matches!(x & 31, 12 | 13 | 18 | 20 | 21 | 25)
                    || fma && matches!(x & 31, 14 | 15 | 28..=31)) =>
            {
                if !matches!(x & 31, 18 | 20 | 21) {
                    if fp == Some(fc) {
                        dynasm!(a;movapd xmm1,xmm0)
                    } else {
                        dynasm!(a;movupd xmm1,[rcx+fc])
                    }
                }
                if !matches!(x & 31, 12 | 13 | 25) {
                    if fp == Some(fb) {
                        dynasm!(a;movapd xmm2,xmm0)
                    } else {
                        dynasm!(a;movupd xmm2,[rcx+fb])
                    }
                }
                if fp != Some(fa) {
                    dynasm!(a;movupd xmm0,[rcx+fa])
                }
                xmm0_pair = Some(fd);
                match x & 31 {
                    12 | 14 => dynasm!(a;unpcklpd xmm1,xmm1),
                    13 | 15 => dynasm!(a;unpckhpd xmm1,xmm1),
                    _ => {}
                }
                match x & 31 {
                    18 => dynasm!(a;divpd xmm0,xmm2),
                    20 => dynasm!(a;subpd xmm0,xmm2),
                    21 => dynasm!(a;addpd xmm0,xmm2),
                    // dynasm 5.1 encodes the packed double mnemonics as
                    // packed singles. Set VEX.W=1 for the double lanes.
                    // vfmsub213pd / vfmadd213pd xmm0,xmm1,xmm2
                    28 | 30 => a.extend([0xc4u8, 0xe2, 0xf1, 0xaa, 0xc2]),
                    14 | 15 | 29 | 31 => a.extend([0xc4u8, 0xe2, 0xf1, 0xa8, 0xc2]),
                    _ => dynasm!(a;mulpd xmm0,xmm1),
                }
                if x & 31 >= 30 {
                    dynasm!(a;pcmpeqd xmm1,xmm1;psllq xmm1,63;xorpd xmm0,xmm1);
                }
                dynasm!(a;cvtpd2ps xmm0,xmm0;cvtps2pd xmm0,xmm0;movupd [rcx+fd],xmm0);
            }
            59 | 63
                if !rc
                    && (matches!(x & 31, 18 | 20 | 21 | 25)
                        || fma && matches!(x & 31, 28..=31)) =>
            {
                let forward = fp == Some(fb) && matches!(x & 31, 28..=31);
                if forward {
                    dynasm!(a;movapd xmm2,xmm0)
                }
                if fp != Some(fa) {
                    dynasm!(a;movsd xmm0,[rcx+fa])
                }
                if op == 59 {
                    xmm0_pair = Some(fd);
                }
                match x & 31 {
                    28 | 30 if forward => dynasm!(a;movsd xmm1,[rcx+fc];vfmsub213sd xmm0,xmm1,xmm2),
                    29 | 31 if forward => dynasm!(a;movsd xmm1,[rcx+fc];vfmadd213sd xmm0,xmm1,xmm2),
                    18 => dynasm!(a;divsd xmm0,[rcx+fb]),
                    20 => dynasm!(a;subsd xmm0,[rcx+fb]),
                    21 => dynasm!(a;addsd xmm0,[rcx+fb]),
                    28 | 30 => dynasm!(a;movsd xmm1,[rcx+fc];vfmsub213sd xmm0,xmm1,[rcx+fb]),
                    29 | 31 => dynasm!(a;movsd xmm1,[rcx+fc];vfmadd213sd xmm0,xmm1,[rcx+fb]),
                    _ => dynasm!(a;mulsd xmm0,[rcx+fc]),
                }
                if x & 31 >= 30 {
                    dynasm!(a;movq rax,xmm0;btc rax,63;movq xmm0,rax)
                }
                if op == 59 {
                    dynasm!(a;cvtsd2ss xmm0,xmm0;cvtss2sd xmm0,xmm0;unpcklpd xmm0,xmm0;movupd [rcx+fd],xmm0)
                } else {
                    dynasm!(a;movsd [rcx+fd],xmm0)
                }
            }
            46 | 47 => {
                // Check the whole span before the first transfer. LMW can
                // overwrite the address register, so latch the address once.
                let miss = a.new_dynamic_label();
                exits.push((miss, pc, len));
                let span = 128 - d;
                if l == 0 {
                    dynasm!(a;mov eax,imm)
                } else {
                    dynasm!(a;mov eax,[rcx+l];add eax,imm)
                }
                dynasm!(a;lea r10d,[rax-0x40000000];cmp r10d,0x40000000;jb =>miss
                    ;and eax,0x3fffffff;cmp eax,RAM as i32-span;ja =>miss);
                let mut i = 0;
                if ssse3 && span >= 16 {
                    shuffle_words = true;
                    dynasm!(a;movdqu xmm2,[>shuffle]);
                    while i + 16 <= span {
                        if op == 46 {
                            dynasm!(a;movdqu xmm0,[rdx+rax+i];pshufb xmm0,xmm2;movdqu [rcx+d+i],xmm0)
                        } else {
                            dynasm!(a;movdqu xmm0,[rcx+d+i];pshufb xmm0,xmm2;movdqu [rdx+rax+i],xmm0)
                        }
                        i += 16;
                    }
                }
                while i < span {
                    if op == 46 {
                        dynasm!(a;mov r10d,[rdx+rax+i];bswap r10d;mov [rcx+d+i],r10d)
                    } else {
                        dynasm!(a;mov r10d,[rcx+d+i];bswap r10d;mov [rdx+rax+i],r10d)
                    }
                    i += 4;
                }
                if op == 47 {
                    let first = (start & 0x3fffffff).wrapping_sub(span as u32 - 1);
                    dynasm!(a;sub eax,first as i32;cmp eax,127+span;jae >safe
                        ;mov DWORD [rcx+PC],next as i32;lea eax,[r9+len as i32+1];ret;safe:);
                }
            }
            31..=45 | 48..=57 | 60..=61 => {
                let indexed = op == 31;
                if indexed
                    && !matches!(
                        x,
                        23 | 55
                            | 87
                            | 119
                            | 151
                            | 183
                            | 215
                            | 247
                            | 279
                            | 311
                            | 343
                            | 375
                            | 407
                            | 439
                            | 535
                            | 567
                            | 599
                            | 631
                            | 663
                            | 695
                            | 727
                            | 759
                            | 983
                    )
                {
                    break;
                }
                let op = if indexed { 32 + x / 32 } else { op };
                let mut imm = imm;
                let mut quant = 0;
                if (56..=61).contains(&op) {
                    let i = (w >> 12 & 7) as usize;
                    quantizers |= 1 << i;
                    quant = if op < 60 {
                        gqr[i] >> 16
                    } else {
                        gqr[i] & 65535
                    };
                    imm = (imm << 20) >> 20;
                }
                let single = w & 0x8000 != 0;
                let size = match op {
                    32 | 33 | 36 | 37 | 48 | 49 | 52 | 53 | 62 => 4,
                    50 | 51 | 54 | 55 => 8,
                    56..=61 => {
                        let unit = match quant & 7 {
                            4 | 6 => 1,
                            5 | 7 => 2,
                            _ => 4,
                        };
                        if single { unit } else { 2 * unit }
                    }
                    34 | 35 | 38 | 39 => 1,
                    _ => 2,
                };
                // A run of immediate transfers can share a MEM1 guard.
                // EAX retains the last physical offset. A base-register
                // load terminates the run and stores still exit at the
                // exact instruction if they alias this block.
                if len < checked_until {
                    // RAX may hold a 64-bit MEM2 offset from the MEM1 base.
                    let delta = imm - previous_offset;
                    if delta != 0 {
                        dynasm!(a;add rax,delta)
                    }
                } else {
                    let mut span = size;
                    let mut has_store = matches!(op, 36..=39 | 44 | 45 | 52..=55 | 60..=62);
                    if !indexed
                        && matches!(
                            op,
                            32 | 34 | 36 | 38 | 40 | 42 | 44 | 48 | 50 | 52 | 54 | 56 | 60
                        )
                        && !(matches!(op, 32 | 34 | 40 | 42) && l != 0 && d == l)
                    {
                        let words = source.as_chunks::<4>().0;
                        for j in len + 1..(len + 8).min(32).min(words.len() as u32) {
                            let w2 = u32::from_be_bytes(words[j as usize]);
                            if (w2 >> 16 & 31) as i32 * 4 != l {
                                break;
                            }
                            let next_op = w2 >> 26;
                            let (off, width) = match next_op {
                                32 | 36 | 48 | 52 => (w2 as i16 as i32, 4),
                                34 | 38 => (w2 as i16 as i32, 1),
                                40 | 42 | 44 => (w2 as i16 as i32, 2),
                                50 | 54 => (w2 as i16 as i32, 8),
                                // Conservatively cover either GQR width.
                                56 | 60 => ((w2 << 20) as i32 >> 20, 8),
                                _ => break,
                            };
                            let delta = off - imm;
                            if !(0..256).contains(&delta) {
                                break;
                            }
                            has_store |= matches!(next_op, 36 | 38 | 44 | 52 | 54 | 60);
                            span = span.max(delta + width);
                            checked_until = j + 1;
                            if matches!(next_op, 32 | 34 | 40 | 42)
                                && l != 0
                                && (w2 >> 21 & 31) as i32 * 4 == l
                            {
                                break;
                            }
                        }
                    }
                    if indexed {
                        dynasm!(a;mov eax,[rcx+r]);
                        if l != 0 {
                            dynasm!(a;add eax,[rcx+l])
                        }
                    } else if l == 0 {
                        dynasm!(a;mov eax,imm)
                    } else {
                        if reg != Some(l) {
                            dynasm!(a;mov eax,[rcx+l])
                        }
                        if imm != 0 {
                            dynasm!(a;add eax,imm)
                        }
                    }
                    // Keep the successful transfer on a straight path and place
                    // the bus side exits behind the block's normal return.
                    let miss = a.new_dynamic_label();
                    exits.push((miss, pc, len));
                    if op & 1 != 0 {
                        dynasm!(a;mov r11d,eax)
                    }
                    let mem2 = a.new_dynamic_label();
                    let ready = a.new_dynamic_label();
                    // Check the effective address before masking RAM aliases.
                    // Only the E0000000 window maps the locked cache. DMA
                    // accesses the same allocation between native runs.
                    let locked = a.new_dynamic_label();
                    dynasm!(a;cmp eax,0xe0000000u32 as i32;jae =>locked
                    ;lea r10d,[rax-0x40000000];cmp r10d,0x40000000;jb =>miss
                    ;and eax,0x3fffffff;cmp eax,RAM as i32-span;ja =>mem2);
                    // The same bounded range covers every store in this run.
                    // On overlap with the possible 32-word block, execute
                    // the first transfer on the bus and refetch from RAM.
                    // Blocks only come from MEM1, so MEM2 stores never alias.
                    if has_store {
                        let first = (start & 0x3fffffff).wrapping_sub(span as u32 - 1);
                        dynasm!(a;lea r10d,[rax-first as i32];cmp r10d,127+span;jb =>miss);
                    }
                    dynasm!(a;jmp =>ready;=>locked
                        ;sub eax,0xe0000000u32 as i32;cmp eax,16384-span;ja =>miss
                        ;add rax,[rcx+LOCKED_DELTA];jmp =>ready;=>mem2);
                    // A run of plain stores whose head addresses the gather
                    // pipe executes in gather_run, then resumes after the run.
                    let words = source.as_chunks::<4>().0;
                    let end = checked_until.max(len + 1).min(words.len() as u32);
                    let plain = |j: u32| {
                        matches!(
                            u32::from_be_bytes(words[j as usize]) >> 26,
                            36 | 38 | 44 | 52 | 60
                        )
                    };
                    if gather_native()
                        && !indexed
                        && pending_skip.is_none()
                        && (len..end).all(plain)
                    {
                        let other = a.new_dynamic_label();
                        let skip = a.new_dynamic_label();
                        let count = end - len;
                        dynasm!(a;mov r10d,eax;and r10d,0x3fffffe0;cmp r10d,0x0c008000;jne =>other
                            ;mov DWORD [rcx+GATHER_BLOCK],(start & 0x3fffffff) as i32
                            ;sub rsp,0x58;mov [rsp+0x20],rcx;mov [rsp+0x28],rdx;mov [rsp+0x30],r8;mov [rsp+0x38],r9
                            ;mov edx,pc as i32;mov r8d,count as i32;lea r9d,[r9+len as i32]
                            ;mov rax,QWORD gather_run as *const () as i64;call rax
                            ;mov rcx,[rsp+0x20];mov rdx,[rsp+0x28];mov r8,[rsp+0x30];mov r9,[rsp+0x38];add rsp,0x58
                            ;test eax,0x100;jz =>skip
                            ;movzx r10d,al;lea eax,[r9+r10+len as i32];shl r10d,2;add r10d,pc as i32
                            ;mov [rcx+PC],r10d;ret
                            ;=>other);
                        pending_skip = Some((skip, end));
                    }
                    // Wii MEM2 (physical 0x10000000): the whole span must lie
                    // inside it. RAX becomes the offset from the MEM1 base.
                    dynasm!(a
                        ;lea r10d,[rax-0x10000000];cmp r10d,0x04000000;jae =>miss
                        ;add r10d,span;cmp r10d,[rcx+MEM2_SIZE];ja =>miss
                        ;sub r10d,span;mov eax,r10d;add rax,[rcx+MEM2_DELTA];=>ready);
                }
                match op {
                    32 | 33 if movbe => dynasm!(a;movbe r10d,[rdx+rax];mov [rcx+d],r10d),
                    36 | 37 if movbe => dynasm!(a;mov r10d,[rcx+d];movbe [rdx+rax],r10d),
                    40 | 41 if movbe => {
                        dynasm!(a;xor r10d,r10d;movbe r10w,[rdx+rax];mov [rcx+d],r10d)
                    }
                    44 | 45 if movbe => dynasm!(a;mov r10d,[rcx+d];movbe [rdx+rax],r10w),
                    32 | 33 => dynasm!(a;mov r10d,[rdx+rax];bswap r10d;mov [rcx+d],r10d),
                    34 | 35 => dynasm!(a;movzx r10d,BYTE [rdx+rax];mov [rcx+d],r10d),
                    36 | 37 => dynasm!(a;mov r10d,[rcx+d];bswap r10d;mov [rdx+rax],r10d),
                    38 | 39 => dynasm!(a;mov r10d,[rcx+d];mov [rdx+rax],r10b),
                    40 | 41 => dynasm!(a;movzx r10d,WORD [rdx+rax];ror r10w,8;mov [rcx+d],r10d),
                    42 | 43 => {
                        dynasm!(a;movzx r10d,WORD [rdx+rax];ror r10w,8;movsx r10d,r10w;mov [rcx+d],r10d)
                    }
                    48 | 49 => {
                        xmm0_pair = Some(fd);
                        dynasm!(a;mov r10d,[rdx+rax];bswap r10d;movd xmm0,r10d;cvtss2sd xmm0,xmm0;unpcklpd xmm0,xmm0;movupd [rcx+fd],xmm0)
                    }
                    50 | 51 => dynasm!(a;mov r10,[rdx+rax];bswap r10;mov [rcx+fd],r10),
                    52 | 53 => {
                        dynasm!(a;cvtsd2ss xmm0,[rcx+fd];movd r10d,xmm0;bswap r10d;mov [rdx+rax],r10d)
                    }
                    62 => dynasm!(a;mov r10d,[rcx+fd];bswap r10d;mov [rdx+rax],r10d),
                    54 | 55 => dynasm!(a;mov r10,[rcx+fd];bswap r10;mov [rdx+rax],r10),
                    56 | 57 if !single && quant & 4 != 0 && sse41 => {
                        // Read exactly the guarded two or four bytes. Widen
                        // both lanes together before applying the GQR scale.
                        if quant & 1 == 0 {
                            dynasm!(a;movzx r10d,WORD [rdx+rax];movd xmm0,r10d);
                            if quant & 2 == 0 {
                                dynasm!(a;pmovzxbd xmm0,xmm0);
                            } else {
                                dynasm!(a;pmovsxbd xmm0,xmm0);
                            }
                        } else {
                            dynasm!(a;mov r10d,[rdx+rax];bswap r10d;rol r10d,16;movd xmm0,r10d);
                            if quant & 2 == 0 {
                                dynasm!(a;pmovzxwd xmm0,xmm0);
                            } else {
                                dynasm!(a;pmovsxwd xmm0,xmm0);
                            }
                        }
                        dynasm!(a;cvtdq2pd xmm0,xmm0);
                        let exponent = (quant << 18) as i32 >> 26;
                        if exponent != 0 {
                            let factor = ((1023 - exponent) as i64) << 52;
                            dynasm!(a;mov r10,QWORD factor;movq xmm2,r10;unpcklpd xmm2,xmm2;mulpd xmm0,xmm2);
                        }
                        dynasm!(a;movupd [rcx+fd],xmm0);
                        xmm0_pair = Some(fd);
                    }
                    56..=61 if quant & 4 != 0 => {
                        let unit = if quant & 1 != 0 { 2 } else { 1 };
                        let signed = quant & 2 != 0;
                        let exponent = (quant << 18) as i32 >> 26;
                        let power = if op < 60 { -exponent } else { exponent };
                        let factor = ((1023 + power) as i64) << 52;
                        if power != 0 {
                            dynasm!(a;mov r10,QWORD factor;movq xmm2,r10)
                        }
                        for lane in 0..if single { 1 } else { 2 } {
                            let off = unit * lane;
                            let f = fd + lane * 8;
                            if op < 60 {
                                match (unit, signed) {
                                    (1, true) => dynasm!(a;movsx r10d,BYTE [rdx+rax+off]),
                                    (1, false) => dynasm!(a;movzx r10d,BYTE [rdx+rax+off]),
                                    _ => {
                                        dynasm!(a;movzx r10d,WORD [rdx+rax+off];ror r10w,8);
                                        if signed {
                                            dynasm!(a;movsx r10d,r10w)
                                        }
                                    }
                                }
                                dynasm!(a;cvtsi2sd xmm0,r10d);
                                if power != 0 {
                                    dynasm!(a;mulsd xmm0,xmm2)
                                }
                                dynasm!(a;movsd [rcx+f],xmm0);
                            } else {
                                // Saturate before truncation, including infinities.
                                // Mask unordered values to match Rust's NaN -> 0.
                                let bits = unit * 8 - i32::from(signed);
                                let lo = if signed { -(1 << bits) } else { 0 };
                                let hi = (1 << bits) - 1;
                                dynasm!(a;movsd xmm0,[rcx+f]);
                                if power != 0 {
                                    dynasm!(a;mulsd xmm0,xmm2)
                                }
                                dynasm!(a;movapd xmm1,xmm0;cmpsd xmm1,xmm0,7;andpd xmm0,xmm1
                                    ;mov r10d,lo;cvtsi2sd xmm1,r10d;maxsd xmm0,xmm1
                                    ;mov r10d,hi;cvtsi2sd xmm1,r10d;minsd xmm0,xmm1
                                    ;cvttsd2si r10d,xmm0);
                                if unit == 1 {
                                    dynasm!(a;mov [rdx+rax+off],r10b)
                                } else {
                                    dynasm!(a;ror r10w,8;mov [rdx+rax+off],r10w)
                                }
                            }
                        }
                        if single && op < 60 {
                            dynasm!(a;mov r10,QWORD 1f64.to_bits()as i64;mov [rcx+fd+8],r10)
                        }
                    }
                    56 | 57 if single => {
                        dynasm!(a;mov r10d,[rdx+rax];bswap r10d;movd xmm0,r10d;cvtss2sd xmm0,xmm0;movsd [rcx+fd],xmm0;mov r10,QWORD 1f64.to_bits()as i64;mov [rcx+fd+8],r10)
                    }
                    56 | 57 => {
                        xmm0_pair = Some(fd);
                        dynasm!(a;mov r10,[rdx+rax];bswap r10;rol r10,32;movq xmm0,r10;cvtps2pd xmm0,xmm0;movupd [rcx+fd],xmm0)
                    }
                    60 | 61 if single => {
                        dynasm!(a;cvtsd2ss xmm0,[rcx+fd];movd r10d,xmm0;bswap r10d;mov [rdx+rax],r10d)
                    }
                    60 | 61 => {
                        dynasm!(a;movupd xmm0,[rcx+fd];cvtpd2ps xmm0,xmm0;movq r10,xmm0;rol r10,32;bswap r10;mov [rdx+rax],r10)
                    }
                    _ => dynasm!(a;mov r10d,[rcx+d];ror r10w,8;mov [rdx+rax],r10w),
                }
                if op & 1 != 0 {
                    dynasm!(a;mov [rcx+l],r11d)
                }
                previous_offset = imm;
            }
            16 | 18 => {
                let disp = if op == 16 {
                    imm & !3
                } else {
                    (w << 6) as i32 >> 6 & !3
                };
                let dest = if w & 2 != 0 {
                    disp as u32
                } else {
                    pc.wrapping_add_signed(disp)
                };
                len += 1;
                let through = op == 16 && dest != start;
                if !through {
                    dynasm!(a;add r9d,len as i32);
                }
                if rc {
                    dynasm!(a;mov DWORD [rcx+LR],next as i32)
                }
                if op == 16 {
                    let bo = d / 4;
                    if bo & 4 == 0 {
                        dynasm!(a;dec DWORD [rcx+CTR]);
                        if bo & 2 != 0 {
                            dynasm!(a;jnz >fall)
                        } else {
                            dynasm!(a;jz >fall)
                        }
                    }
                    if bo & 16 == 0 {
                        // compare leaves the complete merged CR in EAX.
                        if cr_in_eax {
                            dynasm!(a;test eax,1i32<<(31-l/4));
                        } else {
                            dynasm!(a;test DWORD [rcx+CR],1i32<<(31-l/4));
                        }
                        if bo & 8 != 0 {
                            dynasm!(a;jz >fall)
                        } else {
                            dynasm!(a;jnz >fall)
                        }
                    }
                }
                if through {
                    // Emit a side exit for the taken edge and keep translating
                    // the contiguous path. Budget validation covers both.
                    dynasm!(a;add r9d,len as i32);
                    link(&mut a, dest);
                    dynasm!(a;fall:);
                    pure = false;
                    continue;
                }
                stable = dest == start && pure && inputs & outputs == 0;
                if dest == start && !stable {
                    dynasm!(a;lea eax,[r9+len as i32];cmp eax,r8d;jbe <begin);
                }
                if dest == start {
                    dynasm!(a;mov DWORD [rcx+PC],dest as i32;mov eax,r9d;ret
                        ;fall:);
                    if stable {
                        dynasm!(a;mov DWORD [rcx+PC],next as i32;mov eax,r9d;ret);
                    } else {
                        link(&mut a, next);
                    }
                } else {
                    link(&mut a, dest)
                }
                ended = true;
                break;
            }
            _ => break,
        }
        len += 1;
    }
    if len == 0 {
        return None;
    }
    if let Some((label, _)) = pending_skip {
        dynasm!(a;=>label);
    }
    if !ended && len == 32 {
        dynasm!(a;add r9d,32);
        link(&mut a, start.wrapping_add(128));
    } else if !ended {
        dynasm!(a;mov DWORD [rcx+PC],start.wrapping_add(len*4)as i32;lea eax,[r9+len as i32];ret)
    }
    // Resolve only block-local, PC-relative branches before mapping any
    // executable memory. Unsupported opcodes need no page allocation.
    for (label, pc, n) in exits {
        dynasm!(a;=>label;mov DWORD [rcx+PC],pc as i32;lea eax,[r9+(n+BUS_EXIT)as i32];ret);
    }
    if shuffle_words {
        dynasm!(a;shuffle:);
        a.extend([3u8, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12]);
    }
    let body = a.finalize().ok()?;
    let mut guard = Assembler::new(0);
    // Compare the entire block including immediate operands. RAM aliases,
    // device writes and self-modification need no separate invalidation log.
    let at = (start & 0x3fff_ffff) as i32;
    let n = len as usize * 4;
    // A chain can reach this block after a context switch with MSR[FP]
    // clear. Leave the block cached and let the interpreter fault precisely.
    let words = source[..n]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_be_bytes(*b));
    let required = words.clone().map(Cpu::required_hid2).fold(0, |a, b| a | b) as i32;
    if required != 0 {
        // HID2 follows the eight GQRs in the sixth argument. A guest mtspr
        // terminates its block, so one check covers the entire block.
        dynasm!(guard;mov r10,[rsp+48];mov eax,DWORD [r10+32];and eax,required;cmp eax,required;je BYTE >enabled;mov DWORD [rcx+PC],start as i32;mov eax,r9d;ret;enabled:);
    }
    if words.clone().any(Cpu::uses_fpu) {
        let msr = offset_of!(Cpu, msr) as i32;
        dynasm!(guard;test DWORD [rcx+msr],0x2000;jnz BYTE >ready;mov DWORD [rcx+PC],start as i32;mov eax,r9d;ret;ready:);
    }
    // The sixth argument addresses the eight GQRs. No native instruction
    // changes them. Recompile a stale entry on its next direct dispatch.
    if quantizers != 0 {
        dynasm!(guard;mov r10,[rsp+48]);
        while quantizers != 0 {
            let i = quantizers.trailing_zeros() as usize;
            quantizers &= quantizers - 1;
            dynasm!(guard;cmp DWORD [r10+i as i32*4],gqr[i] as i32;jne >changed);
        }
    }
    // Read exactly the translated range. A final overlapping vector
    // handles tails without looking past the last word of MEM1.
    let vector = n >= 24 && std::is_x86_feature_detected!("avx");
    // Fold pairs of 16-byte source checks when supported. Clear the
    // upper halves before entering the legacy SSE body on either path.
    if vector && n >= 32 && std::is_x86_feature_detected!("avx2") {
        for i in 0..n.div_ceil(32) {
            let k = (i * 32).min(n - 32) as i32;
            if i == 0 {
                dynasm!(guard;vmovdqu ymm0,[rdx+at];vpxor ymm0,ymm0,[>image]);
            } else {
                dynasm!(guard;vmovdqu ymm1,[rdx+at+k];vpxor ymm1,ymm1,[>image + k as isize];vpor ymm0,ymm0,ymm1);
            }
        }
        dynasm!(guard;vptest ymm0,ymm0;vzeroupper;jne >changed);
    } else if vector {
        for i in 0..n.div_ceil(16) {
            let k = (i * 16).min(n - 16) as i32;
            dynasm!(guard;vmovdqu xmm1,[rdx+at+k];vpxor xmm1,xmm1,[>image + k as isize]);
            if i == 0 {
                dynasm!(guard;vmovdqa xmm0,xmm1)
            } else {
                dynasm!(guard;vpor xmm0,xmm0,xmm1)
            }
        }
        dynasm!(guard;vptest xmm0,xmm0;jne >changed);
    } else {
        for (i, &word) in source[..n].as_chunks::<8>().0.iter().enumerate() {
            let bits = i64::from_le_bytes(word);
            dynasm!(guard;mov r10,QWORD bits;cmp [rdx+at+i as i32*8],r10;jne >changed);
        }
        if !n.is_multiple_of(8) {
            let bits = i32::from_le_bytes(source[n - 4..n].try_into().unwrap());
            dynasm!(guard;cmp DWORD [rdx+at+n as i32-4],bits;jne >changed)
        }
    }
    guard.extend(body);
    dynasm!(guard;changed:;mov DWORD [rcx+PC],start as i32;mov eax,r9d;test eax,eax;jnz BYTE >exit;dec eax;exit:;ret);
    if vector {
        dynasm!(guard;image:);
        guard.extend(source[..n].iter().copied());
    }
    let flags = len as u8 | if stable { STABLE } else { 0 };
    Some((flags, guard.finalize().ok()?))
}

#[cfg(test)]
mod tests {
    use crate::GameCube;

    fn machine(words: &[u32]) -> GameCube {
        let mut m = GameCube::new();
        m.state.cpu.pc = 0x80003100;
        for (i, &w) in words.iter().enumerate() {
            m.state.bus.put(0x3100 + i * 4, w)
        }
        m
    }

    #[test]
    fn native_eqv_and_orc_match_interpreter() {
        // X-form logical ops with and without Rc, including RA aliasing RS
        // and RA aliasing RB, against the interpreter.
        let x = |s: u32, a: u32, b: u32, xo: u32, rc: u32| {
            (31 << 26) | (s << 21) | (a << 16) | (b << 11) | (xo << 1) | rc
        };
        let code = [
            0x38631235,
            0x64848021,
            x(3, 5, 4, 284, 0),
            x(4, 4, 5, 284, 1),
            x(5, 6, 3, 412, 0),
            x(6, 5, 5, 412, 1),
            0x4bffffe8,
        ];
        let mut m = machine(&code);
        let mut reference = machine(&code);
        reference.set_dynarec(false);
        for cycles in [40001, 1003, 997] {
            m.run_cycles(cycles).unwrap();
            reference.run_cycles(cycles).unwrap();
            assert!(m.save_state() == reference.save_state());
        }
        assert!(m.take_profile().native_instructions > 40000);
    }
}
