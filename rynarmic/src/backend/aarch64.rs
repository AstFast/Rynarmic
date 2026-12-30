//! The AArch64 backend.
//!
//! ARM64 host counterpart of the x64 backend: same IR, same block-cache driver, A64 machine code.
//!
//! Flags are published in the CPSR word in `w21`; eligible blocks may temporarily keep NZCV
//! in PSTATE until a leaving edge materializes it (see `EXIT_LAZY`). On AArch64 the
//! PSTATE NZCV bits sit at exactly the same positions as the CPSR's (31..28) and mean the same
//! thing, including "C = carry out" for `ADDS/SUBS`, so there is no x86-style inversion anywhere.
//! That avoids x64's lazy-descriptor representation: `ADC/SBC` and `Bcc` restore PSTATE from
//! the CPSR word whenever PSTATE does not already contain the guest flags.
//!
//! This version is deliberately conservative: any operation it cannot emit exactly keeps the
//! whole block on the interpreter (`is_supported`). Compatible blocks link through their body
//! entries while sharing the register cache; unlinked exits return the next PC in `w0`.

use crate::backend::code_arena::CodeArena;
use crate::block::BasicBlock;
use crate::ir::{Address, AluOp, IrOp, MemSize, SatOp, ShiftType, Shifter, Value};
use crate::memory::{FastWindow, MAX_WINDOWS, Memory};
use crate::state::ArmState;
use dynasmrt::{DynasmApi, DynasmLabelApi, VecAssembler, dynasm};
use std::cell::{Cell, RefCell};
use std::mem::offset_of;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const STATE: u8 = 19;
const MEM: u8 = 20;
const CPSR: u8 = 21;
const BUDGET: u8 = 22;
/// The address cursor of LDM/STM, which must survive one callback per register.
const CURSOR: u8 = 23;
const T0: u8 = 0;
const T1: u8 = 1;
const T2: u8 = 2;
const T16: u8 = 16;
const T17: u8 = 17;
/// Callee-saved scratch, used where a value has to survive a callback (LDRD/STRD pair staging).
const SLOT0: u8 = 24;
const SLOT1: u8 = 25;
const SLOT2: u8 = 26;
/// Switch for the budget test: `true` keeps the permanently-zero `w27` and compares against it,
/// `false` encodes `SUBS WZR, Wn, #0` directly and drops the prologue's `movz`. Both leave the same
/// flags for the `b.le`/`b.gt` that follows, so this is a pure instruction-count trade.
///
/// Measured both ways (only this flag flipped, bench best of 3, `taskset 80`): the one saved
/// instruction is invisible, but moving the block entry by 4 bytes cost `bench_arm_exchange` its
/// 640-647 MIPS (fell to 270/393/405) and the unfused jump-through its 2961 (fell to 2638-2643).
/// Kept `true`.
const BUDGET_ZERO_REG: bool = true;

/// The budget test every exit makes: "no budget left ⇒ leave". `subs wzr, w22, #0` is `cmp w22, #0`.
fn cmp_budget_zero(ops: &mut Asm, budget: u8) {
    materialize_nzcv(ops);
    if BUDGET_ZERO_REG {
        dynasm!(ops ;
 .arch aarch64 ;
 cmp W(budget), W(ZERO));
    } else {
        let word = enc_add_sub_imm(false, true, true, 31, budget, 0)
            .expect("`SUBS WZR, Wn, #0` is always encodable");
        dynasm!(ops ;
 .arch aarch64 ;
 .u32 word);
    }
}
/// The same test, minus the flags: the budget only ever decreases, so "it went negative" says the
/// same thing as `cmp w22, #0; b.le` one part later. One instruction instead of two, **and PSTATE
/// survives** — and it read as a real gain on the shape with three part boundaries per round
/// (call loop 4128 → 4268, +3.4%).
///
/// **Off anyway**: the tests compare a fused trace against the unfused reference at every budget
/// (`jit.rs:916`, `:1281`, `:1517`), so a fused trace may *not* overshoot where the reference stops
/// exactly. Running one part past zero broke eight of them — `call_loop_budget_limit` 8 vs 3
/// executed, the three `..._partial_budget_handoffs` with `jit_budget` left at `0xFFFFFFFE`,
/// `jump_through` and `fused_fallthrough` off by a part. The overshoot the blocks-level contract
/// allows (`executed <= budget + 32`) is not the contract the trace tests hold us to. Kept as a
/// switch so the reading stays reproducible.
const BUDGET_SIGN_TEST: bool = false;

/// Keep the budget as `2·remaining − 1` inside a block, which makes the "≤ 0" test an exact
/// single-instruction sign test that does not touch PSTATE (see [`budget_gone`]). Prologue doubles
/// and clamps, epilogue halves back, every charge doubles; a budget above 2^30 is capped (the block
/// then runs fewer instructions than allowed, which is legal for every caller).
const BUDGET_DOUBLED: bool = true;

fn budget_gone(ops: &mut Asm, gone: dynasmrt::DynamicLabel) {
    if BUDGET_DOUBLED {
        // Exact, flag-free: `w22` holds `2·remaining − 1`, which is odd, so "remaining ≤ 0" and
        // "remaining < 0" are the same sign test here — no overshoot, no flags.
        dynasm!(ops ;
 .arch aarch64 ;
 tbnz W(BUDGET), #31, => gone);
    } else if BUDGET_SIGN_TEST {
        dynasm!(ops ;
 .arch aarch64 ;
 tbnz W(BUDGET), #31, => gone);
    } else {
        cmp_budget_zero(ops, BUDGET);
        dynasm!(ops ;
 .arch aarch64 ;
 b.le => gone);
    }
}

/// Charge a part's instruction count. With the doubled form the charge is doubled too, so the
/// odd invariant `2·remaining − 1` holds at every point the test is made.
fn charge_budget(ops: &mut Asm, count: u32) {
    let count = if BUDGET_DOUBLED { count * 2 } else { count };
    add_const(ops, BUDGET, BUDGET, count, true);
}
/// A permanently zero `w` register, so every link exit can test the budget with one `cmp`.
const ZERO: u8 = 27;
/// Window segment 0's host base; the pinned copy makes a fast-memory hit cost one bounds check only.
const WINDOW: u8 = 28;
/// Window segment 1's host base, pinned for the same reason as [`WINDOW`]. Segment 1 is where the
/// second hot region of a real guest lands (image + heap, or heap + stack), and materialising its
/// base at every hit site cost `movz` + `movk` on every access.
///
/// **It has to be a callee-saved register**: the four Rust callbacks enter through `blr x16`, and
/// `x12` — the obvious free register — is caller-saved in AAPCS64, so a window miss earlier in the
/// block would silently clobber the pinned base (`multiwindow`'s miss-then-hit test caught exactly
/// that with a segfault). `x29` is callee-saved and unused here; the frame already has a slot pair
/// for it next to `x30`.
///
/// `false` restores the materialised form (the A/B switch for this item).
const SECOND_WINDOW: bool = true;
const WINDOW1: u8 = 29;
/// Guest `r0..r3` live in host `w8..w11` for the whole block, including across links: a link lands
/// on the target's `body` label, which is *after* the cold entry's fill, so chained blocks neither
/// reload nor store them. Every path out of the block funnels through the epilogue, which stores them
/// once; the only places the invariant breaks are the four Rust callbacks, which spill and reload.
///
/// Measured: caching `r4..r7` as well (8 registers, `w12..w15`) is **slower** in every short-block
/// scenario, and re-measuring after the exchange inline cache landed did not change that verdict:
/// only the call/return loop turned positive (+2.7%), the four-instruction blocks lost 12%.
/// Readings in `docs/AARCH64.md` §4.

/// Takes CPSR's T bit from the exchange target's bit 0 with a single `bfi` instead of five
/// instructions (`ubfx`+`lsl`+`movz #0x20`+`bic`+`orr`). Both forms leave identical CPSR, so this is a
/// pure instruction-count trade; `false` is the five-instruction reference for A/B.
const EXCHANGE_T_BIT_BFI: bool = true;
/// The exchange inline cache: an exit into a register (`bx lr`, `pop {pc}`) jumps straight into the
/// target block's body once the driver has resolved that target. With it off, every exchange exit
/// returns to the driver — the shape the `docs/AARCH64.md` numbers are compared against.
const EXCHANGE_CACHE: bool = true;
/// Packs the exchange slot's `(pc, thumb)` into one word (`pc | thumb`, the aligned pc has bit 0
/// free) so the fast path compares once instead of twice: `ldr` + `cmp` + `b.ne` replaces
/// `ldr`+`cmp`+`b.ne` + `ldr`+`ubfx`+`cmp`+`b.ne`, and `clear_low` moves to the miss path. With it
/// off the slot keeps its two halves, which is what §8.20 measured against.
///
/// The guest side of the compare is the *raw* target register, whose bit 0 is exactly the T bit, so
/// the packed word matches only when both halves agree — which is the property the two-compare form
/// was written for. A target with bit 1 set cannot match the packed word and takes the miss path,
/// which is the old behaviour (pc is `value & !1`).
const EXCHANGE_PACK: bool = true;

const CACHE_REGS: u8 = 4;
const CACHE_BASE: u8 = 8;

/// Guest `sp` in host `w15` for the whole block. Every `push`/`pop` pair otherwise costs two
/// addresses into the same `ArmState.sp` slot (`ldr`/`sub`/`str` then `ldr`/`add`/`str`), and §8.19
/// showed that the store→load forward on that slot *is* the dependency chain of the
/// `push {r4,lr}` … `pop {r4,pc}` ring: the exchange ring sat at 653 MIPS, 14 cycles per round.
/// Keeping it in a register makes each update one `add` and every stack-relative address a `mov`.
///
/// `w15` is the only free home — `w8`–`w11` hold `r0`–`r3`, `w12`–`w14` are `LIMIT_REGS`. The
/// invariant is the same one the other cached registers have: `body` labels are only ever entered
/// through the cold entry (which loads it) or through a link from another block compiled with this
/// switch (which keeps it current), and every exit to the driver goes through the epilogue, which
/// stores it back.
const CACHE_SP: bool = true;
const SP_HOME: u8 = 15;

/// Every block builds the same frame (`stp x19,x20,[sp,#-112]!` … `x29,x30`, restored by every
/// epilogue), whether or not its guest code touches memory. The x64-era rule "only blocks with the
/// same `needs_memory` may link" is a *frame* constraint there because only memory-using blocks load
/// RBP and adjust the stack; here it would refuse a valid edge (a branch-only block into a
/// load/store block), send each round back to the driver, and make the epilogue spill the
/// guest-register cache that a link would have kept live. Report one class for all blocks instead.
/// `false` restores the x64-style class, which is the A/B arm for this item.
const UNIFORM_FRAME: bool = true;

const CPSR_OFF: i32 = offset_of!(ArmState, cpsr) as i32;
const SPSR_OFF: i32 = offset_of!(ArmState, spsr) as i32;
const BUDGET_OFF: i32 = offset_of!(ArmState, jit_budget) as i32;
const FAULT_OFF: i32 = offset_of!(ArmState, fault) as i32;
const EXC_OFF: i32 = offset_of!(ArmState, pending_exception) as i32;

const fn reg_off(index: u8) -> i32 {
    offset_of!(ArmState, r) as i32 + index as i32 * 4
}

pub type JitFn = unsafe extern "C" fn(*mut ArmState, *mut u8) -> u32;

unsafe extern "C" fn jit_read_u8<M: Memory>(memory: *mut u8, addr: u32) -> u32 {
    unsafe { (*(memory as *mut M)).read_u8(addr) as u32 }
}
unsafe extern "C" fn jit_read_u16<M: Memory>(memory: *mut u8, addr: u32) -> u32 {
    unsafe { (*(memory as *mut M)).read_u16(addr) as u32 }
}
unsafe extern "C" fn jit_read_u32<M: Memory>(memory: *mut u8, addr: u32) -> u32 {
    unsafe { (*(memory as *mut M)).read_u32(addr) }
}
unsafe extern "C" fn jit_write_u8<M: Memory>(memory: *mut u8, addr: u32, value: u32) {
    unsafe { (*(memory as *mut M)).write_u8(addr, value as u8) }
}
unsafe extern "C" fn jit_write_u16<M: Memory>(memory: *mut u8, addr: u32, value: u32) {
    unsafe { (*(memory as *mut M)).write_u16(addr, value as u16) }
}
unsafe extern "C" fn jit_write_u32<M: Memory>(memory: *mut u8, addr: u32, value: u32) {
    unsafe { (*(memory as *mut M)).write_u32(addr, value) }
}

/// Saturating arithmetic for v5TE (QADD/QSUB/QDADD/QDSUB): returns `value | saturated << 32`.
/// It reuses the interpreter's helpers so the two paths cannot drift apart.
unsafe extern "C" fn sat_bridge(rm: u32, rn: u32, op: u32) -> u64 {
    let (rm, rn) = (rm as i32, rn as i32);
    let (result, overflow) = match op {
        0 => crate::executor::saturating_add(rm, rn),
        1 => crate::executor::saturating_sub(rm, rn),
        2 => {
            let (doubled, first) = crate::executor::saturating_double(rn);
            let (result, second) = crate::executor::saturating_add(rm, doubled);
            (result, first || second)
        }
        _ => {
            let (doubled, first) = crate::executor::saturating_double(rn);
            let (result, second) = crate::executor::saturating_sub(rm, doubled);
            (result, first || second)
        }
    };
    u64::from(result as u32) | (u64::from(overflow) << 32)
}

type ReadFn = unsafe extern "C" fn(*mut u8, u32) -> u32;
type WriteFn = unsafe extern "C" fn(*mut u8, u32, u32);

/// One ABI transition for a callback-only register list. Keep each Memory access
/// separate and stop at its first fault, before committing a failed load.
unsafe extern "C" fn list_bridge<M: Memory>(
    state: *mut ArmState,
    memory: *mut u8,
    mut addr: u32,
    mask: u32,
    store: u32,
) -> u32 {
    // Do not borrow the whole state: Memory may write its raw fault slot during
    // a callback. Only the register array is accessed through this pointer.
    let regs = unsafe { std::ptr::addr_of_mut!((*state).r).cast::<u32>() };
    let fault = unsafe { std::ptr::addr_of!((*state).fault) };
    let mem = unsafe { &mut *memory.cast::<M>() };
    let mut remaining = mask & 0xffff;
    while remaining != 0 {
        let index = remaining.trailing_zeros() as usize;
        remaining &= remaining - 1;
        let slot = unsafe { regs.add(index) };
        if store != 0 {
            mem.write_u32(addr, unsafe { slot.read() });
            if unsafe { fault.read_volatile() } != 0 {
                return addr;
            }
        } else {
            let value = mem.read_u32(addr);
            if unsafe { fault.read_volatile() } != 0 {
                return addr;
            }
            unsafe { slot.write(value) };
        }
        addr = addr.wrapping_add(4);
    }
    addr
}

#[derive(Clone, Copy)]
struct MemFuncs {
    read: [usize; 3],
    write: [usize; 3],
    list: usize,
    /// The inlinable windows; `[0]` is the primary one, whose base is pinned in [`WINDOW`].
    windows: [Option<FastWindow>; MAX_WINDOWS],
    /// Per access size, the host register that holds window 0's limit (see [`WINDOW_LIMIT_REG`]) —
    /// `None` when the block never accesses that size, or when the limit fits a bare `cmp`.
    limit_host: [Option<u8>; 3],
    /// Window 0's limit pinned in a callee-saved register (see [`LIMIT_PIN_SLOT2`]), together with
    /// the one access size it is valid for.
    limit_pin: Option<(u8, MemSize)>,
}

fn mem_funcs<M: Memory>(windows: [Option<FastWindow>; MAX_WINDOWS]) -> MemFuncs {
    let read: [ReadFn; 3] = [jit_read_u8::<M>, jit_read_u16::<M>, jit_read_u32::<M>];
    let write: [WriteFn; 3] = [jit_write_u8::<M>, jit_write_u16::<M>, jit_write_u32::<M>];
    MemFuncs {
        read: read.map(|f| f as usize),
        write: write.map(|f| f as usize),
        list: list_bridge::<M> as *const () as usize,
        windows,
        limit_host: [None; 3],
        limit_pin: None,
    }
}

/// A static branch link, patched by the driver after the target body is compiled.
pub struct LinkSlot {
    pub target: AtomicU64,
    pub stub: u64,
    pub target_pc: u32,
    pub thumb: bool,
}

impl LinkSlot {
    pub fn cell_ptr(&self) -> *const AtomicU64 {
        &self.target
    }
}

/// The exchange inline cache: one slot per block whose exit is a register exchange (`bx`/`pop pc`).
///
/// The driver holds the contract (see `cpu.rs`): after a block returns, if `exchange_ptr` is non-null
/// it remembers the slot, looks the target block up, and calls `store(pc, thumb, body)` — a later
/// execution of the same exit compares against those and jumps straight to the target's body.
/// Nothing is emitted into it yet (the exit still returns to the driver every round).
pub struct ExchangeSlot {
    target: AtomicU64,
    pc: AtomicU32,
    thumb: AtomicU32,
    /// `pc | thumb`, for the one-compare fast path ([`EXCHANGE_PACK`]); `pc`/`thumb` stay for the
    /// two-compare reference and for the driver's own bookkeeping.
    tag: AtomicU32,
}

impl Default for ExchangeSlot {
    fn default() -> Self {
        Self {
            target: AtomicU64::new(0),
            pc: AtomicU32::new(0),
            thumb: AtomicU32::new(0),
            tag: AtomicU32::new(0),
        }
    }
}

impl ExchangeSlot {
    fn pc_off() -> u32 {
        offset_of!(ExchangeSlot, pc) as u32
    }
    fn thumb_off() -> u32 {
        offset_of!(ExchangeSlot, thumb) as u32
    }
    fn target_off() -> u32 {
        offset_of!(ExchangeSlot, target) as u32
    }
    fn tag_off() -> u32 {
        offset_of!(ExchangeSlot, tag) as u32
    }
    pub fn store(&self, pc: u32, thumb: bool, entry: *const u8) {
        self.pc.store(pc, Ordering::Relaxed);
        self.thumb.store(u32::from(thumb), Ordering::Relaxed);
        self.tag.store(pc | u32::from(thumb), Ordering::Relaxed);
        self.target.store(entry as u64, Ordering::Relaxed);
    }
}

type Asm = VecAssembler<dynasmrt::aarch64::Aarch64Relocation>;

pub struct JitBlock {
    len: usize,
    entry: JitFn,
    body: *const u8,
    start_pc: u32,
    thumb: bool,
    needs_memory: bool,
    count: u32,
    /// Link slots owned by this block: the driver patches them once their target is compiled.
    slots: Box<[Box<LinkSlot>]>,
    /// Present only when the block ends in a register exchange (nothing is emitted into it yet).
    exchange: Option<Box<ExchangeSlot>>,
}

impl JitBlock {
    pub fn code_len(&self) -> usize {
        self.len
    }
    pub fn exchange_ptr(&self) -> *const ExchangeSlot {
        match &self.exchange {
            Some(slot) => &**slot as *const ExchangeSlot,
            None => std::ptr::null(),
        }
    }
    pub fn entry_ptr(&self) -> *const u8 {
        self.entry as *const u8
    }
    pub fn body_ptr(&self) -> *const u8 {
        self.body
    }
    pub fn start_pc(&self) -> u32 {
        self.start_pc
    }
    pub fn thumb(&self) -> bool {
        self.thumb
    }
    /// The frame layout class the driver uses to decide which edges may link. Unlike x64, every
    /// AArch64 block saves the same registers and builds the same frame, so one class covers all of
    /// them (see [`UNIFORM_FRAME`]); `needs_memory` stays as the diagnostic `STAT mem=` field.
    pub fn frame_class(&self) -> bool {
        if UNIFORM_FRAME {
            true
        } else {
            self.needs_memory
        }
    }
    pub fn slots(&self) -> impl Iterator<Item = &LinkSlot> {
        self.slots.iter().map(|slot| slot.as_ref())
    }
    /// # Safety
    ///
    /// `state` and `memory` have to come from the `Cpu<M>` this block was compiled for.
    #[inline]
    pub unsafe fn run<M>(&self, state: *mut ArmState, memory: *mut M) -> u32 {
        unsafe { (*state).materialize_lazy_flags() };
        unsafe { (*state).jit_budget = self.count };
        let pc = unsafe { (self.entry)(state, memory as *mut u8) };
        unsafe { (*state).materialize_lazy_flags() };
        pc
    }
}

// ---- Emission helpers ----

fn mrs_nzcv(ops: &mut Asm, rt: u8) {
    // MRS Xt, NZCV
    ops.push_u32(0xD53B_4200 | u32::from(rt));
}
/// Switch for [`SKIP_NZCV_MSR`]-style elision: when the operation right before a conditional point
/// set the flags with a non-logical `adds`/`subs`, PSTATE already holds the guest NZCV, so the
/// `msr nzcv, CPSR` (and the `ubfx`-free re-read of `w21`) is dead weight. `false` restores it.
const SKIP_NZCV_MSR: bool = true;
/// Experiment only: when the `msr` is elided, leave a `nop` in its place, so the *code size* stays
/// the same and only the instruction differs. It separates "the shorter block landed badly" from
/// "`b.cond` reading PSTATE straight out of `subs` stalls".
const NZCV_NOP_INSTEAD: bool = false;
/// Pad every block's unreachable tail so the next block's entry lands on an `ALIGN_BLOCKS` boundary.
const ALIGN_BLOCKS: u32 = 0;
/// Register-register ALU where `dst`, `a` and `b` are all cached: the generic path moves both
/// operands into `T0`/`T1`, computes in `T2` and moves the result back — four host instructions
/// for `add r1, r2, r3`. A64 takes three dynamic registers in one instruction, so it becomes
/// `add w9, w10, w11`. Test forms (`cmp`/`cmn`) have no destination register and use `wzr`.
const ALU_REG_REG: bool = true;
/// The generic path loads `a` into `T0` before the specialised shapes get a look at it, and both
/// of them read the operands straight from their home registers — so that load was dead work on
/// every fast-path hit. `false` puts it back where it was, which is the A/B control.
const ALU_LATE_LOAD: bool = true;
/// `add/sub rX, rY, #imm` with a cached destination: the generic immediate form computes into `T2`
/// and then moves it home, so writing `Rd = home` directly saves that `mov`. See
/// `ALU_DST_HOME_IMM`. Cached sources are also read directly, which is why this only
/// shows up for the `dst != a` shape.
const ALU_DST_HOME_IMM: bool = true;
/// Every inlined memory access currently *jumps over* its own callback fall-back: `cmp`/`b.ls => hit`
/// puts the hit path after the ~12-word cold path and then branches back to `done`, so a hit costs
/// **two taken branches per access** (and a store-heavy block pays one per store). `true` moves the
/// fall-back out of line — after the block's `ret`, like `cold_lists` — and inverts the test to
/// `b.hi => miss`, so the hit path falls through with no taken branch at all. See §5 item 13 for the
/// reading that motivated it: a loop's per-round edge is ~1.5 cycles, and branches are what cost.
const FASTMEM_COLD_OUTL: bool = true;
/// `ldr rt, [rn]` / `str rt, [rn]` with both registers cached: the generic path copies `rn` into
/// `T0`, and after the access copies the value into the destination's home (loads) or out of the
/// source's home into `T2` (stores) — one dead `mov` at each end. `true` runs the check and the
/// access on the cached registers themselves: `cmp w10, #0x3ffc` / `b.hi miss` / `ldr w9, [x28, x10]`.
/// `false` restores the copies and is the A/B control.
const MEM_HOME: bool = true;
/// A compile-time constant address covered by window 0 was loaded into `T17` and then used as a
/// register offset. `true` folds the offset into the access itself (`ldr w0, [x28, #0x1040]`) when
/// it is aligned and fits scaled `imm12`; the `mov` disappears and the address arithmetic is free.
/// Off is the A/B control and keeps the `load_const32` + register form for every constant access.
const MEM_SCALED_IMM12: bool = true;
/// A window limit like `0x3FFC` (`len - 4`) is *not* encodable as `cmp #imm12` — only multiples of
/// 4096 above 4095 are — so every inlined access used to pay `movz w16, #0x3FFC` + `cmp`. `true`
/// hoists it into `w12` once per block and compares against the register; the ~3 words it costs
/// live in the prologue and on the cold paths that call into Rust (which clobbers `w12`), never on
/// the hit path. Register-shift blocks are conservatively left unpinned with saturation calls, which
/// helpers are reached mid-body and would need the same restatement for no gain.
const WINDOW_LIMIT_REG: bool = false;
/// The registers [`WINDOW_LIMIT_REG`] may claim, one per access size.
const LIMIT_REGS: [u8; 3] = [12, 13, 14];
/// Pin window 0's limit in a **callee-saved** register (`SLOT2`) instead of the caller-saved
/// `w12`/`w13`/`w14` that [`WINDOW_LIMIT_REG`] used. That experiment measured negative (2099.6 off
/// vs 2057-2071 on) because the pin had to be re-materialised after every Rust call and because a
/// short body paid a `movz` at every entry for two saved words in the loop. `x26` is AAPCS
/// callee-saved, so a cold-path `blr` cannot clobber it, nothing needs restating, and the one
/// `movz` at the body marker is paid once per block entry (a linked loop enters once). `SLOT2` is
/// only used by the double and list shapes, so blocks containing those are left alone.
const LIMIT_PIN_SLOT2: bool = true;
/// The single register [`LIMIT_PIN_SLOT2`] may claim.
const LIMIT_PIN_REG: u8 = SLOT2;

/// True when `cmp Wn, #value` can encode `value` in its 12-bit field (optionally shifted by 12).
fn cmp_imm_encodable(value: u32) -> bool {
    value < 4096 || (value & 0xFFF == 0 && value >> 12 < 4096)
}

/// Re-materialise the pinned window limits after a Rust call, which is free to clobber them.
fn remat_limits(ops: &mut Asm, funcs: &MemFuncs) {
    let Some(window) = funcs.windows[0] else {
        return;
    };
    for (size, slot) in funcs.limit_host.iter().enumerate() {
        let Some(reg) = *slot else { continue };
        let size = match size {
            0 => MemSize::U8,
            1 => MemSize::U16,
            _ => MemSize::U32,
        };
        if let Some(limit) = window_limit(window, size) {
            load_const32(ops, reg, limit);
        }
    }
}

/// The single-instruction compare for a window check, using the pinned limit register when there is
/// one for this size and window.
fn window_check(
    ops: &mut Asm,
    funcs: &MemFuncs,
    index: usize,
    size: MemSize,
    offset: u8,
    limit: u32,
) {
    // The check itself is a flag-setting `cmp`, so a lazy flag write has to land in `w21` before it
    // wipes PSTATE.
    materialize_nzcv(ops);
    if index == 0 {
        if let Some(reg) = funcs.limit_host[size as usize] {
            dynasm!(ops ; .arch aarch64 ; cmp W(offset), W(reg));
            return;
        }
        if let Some((reg, pinned)) = funcs.limit_pin
            && pinned == size
        {
            dynasm!(ops ; .arch aarch64 ; cmp W(offset), W(reg));
            return;
        }
    }
    if !cmp_window_limit(ops, offset, limit) {
        load_const32(ops, T16, limit);
        dynasm!(ops ; .arch aarch64 ; cmp W(offset), W(T16));
    }
}

/// The cached home of the base register for a plain `[rn]` access, i.e. the shapes where no
/// address arithmetic is needed at all and the check can run on the base register itself.
fn plain_base_reg(address: Address, writeback: bool) -> Option<u8> {
    if !MEM_HOME || writeback {
        return None;
    }
    match address {
        Address::Register { base, offset, .. } if matches!(offset, Value::Imm(0)) => {
            cached_host(base)
        }
        _ => None,
    }
}
/// `LDM`/`STM` pay one window check per element today. A span of `4 * (count - 1)` bytes is
/// contiguous, so a single unsigned compare against `limit - span` proves every element is in the
/// same window; the elements then run as bare `ldr`/`str` off one offset. `false` keeps the
/// per-element checks.
const LISTS_WINDOW: bool = true;
/// Shortest list the span check is worth it for. Measured: a four-element list (eight accesses per
/// round, the bench's `push {r4-r7}` / `pop {r4-r7}` loop) came out **4% slower** with it on
/// (825–829 vs 856–860 MIPS), because the block grows by 36 words and the hot path jumps over the
/// now-cold per-element tail. Eight-element lists are where it should pay; see §4.
const LISTS_MIN: u32 = 3;
/// Fuse a recorded call-return trace (`mov lr, #ret; b callee` … `bx lr`) into one body, so a call
/// and its return cost no link-site round trip. See [`compile_call_return`].
const CALL_RETURN_FUSION: bool = true;
/// How many times a tight self-loop body is emitted inside one entry (1 disables). See the note in
/// [`compile_body`]: the per-round cost of a small loop is the backedge and the budget test.
const SELF_UNROLL: u8 = 1;
/// The inlined instruction ceiling for `SELF_UNROLL`: two copies of this many guest instructions is
/// as much straight-line code as a 32-instruction block holds anyway, so the I-cache cost stays put.
const SELF_UNROLL_MAX_INSNS: u32 = 16;
fn msr_nzcv(ops: &mut Asm, rt: u8) {
    // Reading CPSR's flags means they must be current: with the stash on they live in `SLOT1`,
    // whose bits 31:28 are the same layout `MSR NZCV` expects — so copy from there directly instead
    // of materialising them into `w21` first. Three instructions become one on every `msr` point
    // (the conditional-execution shapes are exactly this).
    if NZCV_STASH && rt == CPSR {
        ops.push_u32(0xD51B_4200 | u32::from(NZCV_STASH_REG));
        return;
    }
    // MSR NZCV, Xt
    ops.push_u32(0xD51B_4200 | u32::from(rt));
}

fn load_const32(ops: &mut Asm, dst: u8, value: u32) {
    let parts = [value & 0xffff, value >> 16];
    let invert =
        parts.iter().filter(|&&p| p == 0xffff).count() > parts.iter().filter(|&&p| p == 0).count();
    let fill = if invert { 0xffff } else { 0 };
    if parts.iter().filter(|&&part| part != fill).count() > 1
        && let Some(word) = enc_logical_imm(AluOp::Orr, dst, 31, value)
    {
        ops.push_u32(word);
        return;
    }
    let first = parts.iter().position(|&p| p != fill).unwrap_or(0);
    let shift = (first * 16) as u32;
    let seed = parts[first] ^ fill;
    if invert {
        dynasm!(ops ; .arch aarch64 ; movn W(dst), #seed, lsl #shift);
    } else {
        dynasm!(ops ; .arch aarch64 ; movz W(dst), #seed, lsl #shift);
    }
    for (i, &part) in parts.iter().enumerate() {
        if i != first && part != fill {
            let shift = (i * 16) as u32;
            dynasm!(ops ; .arch aarch64 ; movk W(dst), #part, lsl #shift);
        }
    }
}

fn load_const64(ops: &mut Asm, dst: u8, value: u64) {
    let parts = [0, 16, 32, 48].map(|s| ((value >> s) & 0xffff) as u32);
    let invert =
        parts.iter().filter(|&&p| p == 0xffff).count() > parts.iter().filter(|&&p| p == 0).count();
    let fill = if invert { 0xffff } else { 0 };
    let first = parts.iter().position(|&p| p != fill).unwrap_or(0);
    let shift = (first * 16) as u32;
    let seed = parts[first] ^ fill;
    if invert {
        dynasm!(ops ; .arch aarch64 ; movn X(dst), #seed, lsl #shift);
    } else {
        dynasm!(ops ; .arch aarch64 ; movz X(dst), #seed, lsl #shift);
    }
    for (i, &part) in parts.iter().enumerate() {
        if i != first && part != fill {
            let shift = (i * 16) as u32;
            dynasm!(ops ; .arch aarch64 ; movk X(dst), #part, lsl #shift);
        }
    }
}

#[cfg(test)]
mod constant_tests {
    use super::*;

    #[test]
    fn move_wide_sequences_execute_and_zero_extend() {
        let values = [
            0,
            1,
            0xffff,
            0x12340000,
            0xffff1234,
            0x1234ffff,
            0x00100010,
            0x00ff00ff,
            0x33333333,
            0xffffffff,
            0x123400000000,
            0xffff1234ffffffff,
            0x123456789abcdef0,
            u64::MAX,
            0xffffffffffff0000,
        ];
        for value in values {
            for wide in [false, true] {
                let mut arena = CodeArena::new(0x10000);
                let mut asm = Asm::new(arena.next_address());
                if wide {
                    load_const64(&mut asm, 0, value);
                } else {
                    // Dirty the upper half first: a W result must zero-extend.
                    dynasm!(asm ; .arch aarch64 ; movn x0, #0);
                    load_const32(&mut asm, 0, value as u32);
                }
                dynasm!(asm ; .arch aarch64 ; ret);
                let code = asm.finalize().unwrap();
                let entry = arena.commit(&code).unwrap();
                let f: unsafe extern "C" fn() -> u64 = unsafe { std::mem::transmute(entry) };
                assert_eq!(
                    unsafe { f() },
                    if wide { value } else { value as u32 as u64 }
                );
            }
        }
    }
}

/// Encodes `dst = src ± imm` (the A64 "add/subtract immediate" form).
///
/// dynasm-rs has no add-immediate operand for a dynamic register (`add W(a), W(b), #imm` is rejected
/// outright), so this word is assembled by hand: `sf op S 10001 sh imm12 Rn Rd`. The formula is
/// checked against the device by `a64probe enc` (`tmp/a64probe`), which runs every combination through
/// a real CPU and compares with Rust's arithmetic — 212 cases, including the NZCV of `cmp`.
fn enc_add_sub_imm(
    sf: bool,
    sub: bool,
    set_flags: bool,
    dst: u8,
    src: u8,
    imm: u32,
) -> Option<u32> {
    let (imm12, shift) = if imm < 4096 {
        (imm, false)
    } else if imm % 4096 == 0 && imm / 4096 < 4096 {
        (imm / 4096, true)
    } else {
        return None;
    };
    let mut word = 0x1100_0000u32;
    if sf {
        word |= 1 << 31;
    }
    if sub {
        word |= 1 << 30;
    }
    if set_flags {
        word |= 1 << 29;
    }
    if shift {
        word |= 1 << 22;
    }
    word |= imm12 << 10;
    word |= u32::from(src) << 5;
    word |= u32::from(dst);
    Some(word)
}

/// `rd = rn <op> rm` with `LSL #0`, the 32-bit shifted-register form. `wzr` (`31`) is legal for
/// `rd`, which is how the test forms get their flags without a destination.
///
/// `None` for the shapes this pattern does not cover: `mov`/`mvn` (one operand), the carry-consuming
/// `adc`/`sbc`/`rsc`, and anything with a shift.
fn enc_alu_reg(op: AluOp, set_flags: bool, rd: u8, rn: u8, rm: u8) -> Option<u32> {
    // bit 31 = 0 (32-bit), bit 30 = op (0 add / 1 sub, or the logical opc), bit 29 = S.
    let base = match op {
        AluOp::Add | AluOp::Cmn => 0x0B00_0000u32,
        AluOp::Sub | AluOp::Cmp => 0x4B00_0000,
        AluOp::And | AluOp::Tst => 0x0A00_0000,
        AluOp::Orr => 0x2A00_0000,
        AluOp::Eor | AluOp::Teq => 0x4A00_0000,
        AluOp::Bic => 0x0A00_0000 | (1 << 21),
        _ => return None,
    };
    let mut word = base;
    if set_flags {
        word |= 1 << 29;
    }
    word |= u32::from(rm) << 16;
    word |= u32::from(rn) << 5;
    word |= u32::from(rd);
    Some(word)
}

/// `dst = src ± imm` in one instruction when the immediate fits, one `movz` plus a register op
/// otherwise. Returns whether the immediate form was used.
///
/// `T16` is the fall-back's scratch and therefore has to be free at the call site.
fn add_sub_imm(ops: &mut Asm, dst: u8, src: u8, imm: u32, sub: bool) -> bool {
    match enc_add_sub_imm(false, sub, false, dst, src, imm) {
        Some(word) => {
            dynasm!(ops ; .arch aarch64 ; .u32 word);
            true
        }
        None => {
            load_const32(ops, T16, imm);
            if sub {
                dynasm!(ops ; .arch aarch64 ; sub W(dst), W(src), W(T16));
            } else {
                dynasm!(ops ; .arch aarch64 ; add W(dst), W(src), W(T16));
            }
            false
        }
    }
}

/// Recomputes N/Z from `result` and keeps C/V as they were, which is what the ARM multiplies do.
fn nz_only_flags(ops: &mut Asm, result: u8) {
    // Reads C out of the CPSR word, so the word has to be current before `ands` wrecks PSTATE.
    materialize_nzcv(ops);
    dynasm!(ops ; .arch aarch64 ; ands wzr, W(result), W(result));
    merge_nz_flags(ops);
}

/// Merge only N/Z from PSTATE, preserving C/V, Q and all control bits.
fn merge_nz_flags(ops: &mut Asm) {
    mrs_nzcv(ops, T16);
    let flags = if NZCV_STASH { NZCV_STASH_REG } else { CPSR };
    dynasm!(ops ; .arch aarch64 ; lsr W(T16), W(T16), #30);
    dynasm!(ops ; .arch aarch64 ; bfi W(flags), W(T16), #30, #2);
}

/// Sets CPSR.Q from the A64 overflow flag, which v5TE uses to report accumulated saturation.
fn set_q_from_overflow(ops: &mut Asm) {
    mrs_nzcv(ops, T16);
    let v = 28u32;
    dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(T16), #v, #1);
    let q = 27u32;
    dynasm!(ops ; .arch aarch64 ; lsl W(T17), W(T17), #q);
    dynasm!(ops ; .arch aarch64 ; orr W(CPSR), W(CPSR), W(T17));
}

/// The host register a guest register lives in, if it is one of the cached ones.
#[inline]
fn cached_host(guest: u8) -> Option<u8> {
    if CACHE_SP && guest == 13 {
        return Some(SP_HOME);
    }
    (guest < CACHE_REGS).then_some(CACHE_BASE + guest)
}

fn ld_reg(ops: &mut Asm, out: u8, guest: u8) {
    match cached_host(guest) {
        Some(host) => dynasm!(ops ; .arch aarch64 ; mov W(out), W(host)),
        None => {
            let off = reg_off(guest) as u32;
            dynasm!(ops ; .arch aarch64 ; ldr W(out), [x19, #off]);
        }
    }
}

fn st_reg(ops: &mut Asm, guest: u8, src: u8) {
    match cached_host(guest) {
        Some(host) => dynasm!(ops ; .arch aarch64 ; mov W(host), W(src)),
        None => {
            let off = reg_off(guest) as u32;
            dynasm!(ops ; .arch aarch64 ; str W(src), [x19, #off]);
        }
    }
}

/// Spills the cached guest registers into `ArmState` before a Rust call, which is free to clobber them.
fn spill_cache(ops: &mut Asm) {
    let base = reg_off(0);
    for pair in 0..(CACHE_REGS / 2) {
        let off = base + 8 * pair as i32;
        match pair {
            0 => dynasm!(ops ; .arch aarch64 ; stp w8, w9, [x19, #off]),
            1 => dynasm!(ops ; .arch aarch64 ; stp w10, w11, [x19, #off]),
            2 => dynasm!(ops ; .arch aarch64 ; stp w12, w13, [x19, #off]),
            _ => dynasm!(ops ; .arch aarch64 ; stp w14, w15, [x19, #off]),
        }
    }
    if CACHE_SP {
        let off = reg_off(13) as u32;
        dynasm!(ops ; .arch aarch64 ; str W(SP_HOME), [x19, #off]);
    }
}

/// Reads the cached guest registers back from `ArmState` after the call, restoring the invariant.
fn reload_cache(ops: &mut Asm) {
    let base = reg_off(0);
    for pair in 0..(CACHE_REGS / 2) {
        let off = base + 8 * pair as i32;
        match pair {
            0 => dynasm!(ops ; .arch aarch64 ; ldp w8, w9, [x19, #off]),
            1 => dynasm!(ops ; .arch aarch64 ; ldp w10, w11, [x19, #off]),
            2 => dynasm!(ops ; .arch aarch64 ; ldp w12, w13, [x19, #off]),
            _ => dynasm!(ops ; .arch aarch64 ; ldp w14, w15, [x19, #off]),
        }
    }
    if CACHE_SP {
        let off = reg_off(13) as u32;
        dynasm!(ops ; .arch aarch64 ; ldr W(SP_HOME), [x19, #off]);
    }
}

/// Keeps the guest's NZCV in [`NZCV_STASH_REG`] between flag setters, and writes `w21`'s bits 31:28
/// only where something actually reads them: the epilogue (every exit, including fault landings),
/// `ReadStatus`, an `msr` from CPSR, and the two `WriteStatus` merges.
///
/// The old shape paid `mrs` + `lsr` + `bfi` after *every* flag-setting operation even though the
/// only readers inside a block are the conditional branches, which use the host flags the setter
/// just wrote. That is three instructions per operation in the window ring, where one `subs` costs
/// three instructions on a fifteen-instruction loop.
///
/// Invariant: bits 31:28 of `NZCV_STASH_REG` always equal the guest NZCV. It is seeded from `w21`
/// at the prologue, rewritten by every setter, and re-seeded after anything that assigns `w21`
/// wholesale (`WriteStatus`). `w21`'s own 31:28 may be stale between those points, which is why
/// every reader above flushes first. The register is `SLOT1` — callee-saved, so a tail call, a
/// memory callback or the divide helper cannot clobber it; the only in-block writers of `SLOT1`
/// are the double-word accesses, which flush before and re-seed after.
const NZCV_STASH: bool = false;
const NZCV_STASH_REG: u8 = SLOT1;
/// The register that holds the guest's current NZCV. Every *read* of a flag bit has to go through
/// this, not through `w21`, whose flag bits are only written lazily.
fn flag_reg() -> u8 {
    if NZCV_STASH { NZCV_STASH_REG } else { CPSR }
}
fn flush_nzcv(ops: &mut Asm) {
    if !NZCV_STASH {
        return;
    }
    dynasm!(ops ; .arch aarch64 ; lsr W(T16), W(NZCV_STASH_REG), #28);
    dynasm!(ops ; .arch aarch64 ; bfi W(CPSR), W(T16), #28, #4);
}
fn seed_nzcv(ops: &mut Asm) {
    if !NZCV_STASH {
        return;
    }
    // and W25, W21, #0xF0000000 — the stash lives in the same bits as CPSR's.
    let word = enc_and_imm(NZCV_STASH_REG, CPSR, 0xF000_0000)
        .expect("0xF0000000 is a 32-bit bitmask immediate");
    ops.push_u32(word);
}

fn capture_nzcv(ops: &mut Asm) {
    CAPTURES.with(|cell| cell.set(cell.get() + 1));
    // Whichever copy it reads, this is the point where `w21`'s flags become current again.
    clear_nzcv_stale();
    if NZCV_STASH {
        mrs_nzcv(ops, NZCV_STASH_REG);
        return;
    }
    mrs_nzcv(ops, T16);
    // `MRS Xt, NZCV` returns the flags in bits 31:28 — the same bits they occupy in CPSR — but `bfi`
    // inserts the *low* bits of its source, so they must be moved down to 3:0 first. Tried deleting
    // that `lsr` as "a shift a same-position insert would not need": `bfi #28, #4` then inserted four
    // zero bits, and on the device `jit` (32/45), `blocks` (25/38), `selfloop_flags` (0/2) went red.
    // Three instructions is what this shape costs; the alternative is `and`+`orr` with a mask, also 3.
    let shift = 28u32;
    dynasm!(ops ; .arch aarch64 ; lsr W(T16), W(T16), #shift);
    dynasm!(ops ; .arch aarch64 ; bfi W(CPSR), W(T16), #28, #4);
}

/// Flag laziness, the useful half of it. The `ADDS`/`SUBS` of `add/sub/cmn/cmp/rsb/adc/sbc` produce
/// PSTATE NZCV that *is* ARM's NZCV, so those setters stop writing `w21` at all and leave the flags
/// in PSTATE; the word's 31:28 stays stale until something actually reads it. Before this, every
/// setter paid `mrs` + `lsr` + `bfi` (three instructions) even though the only in-block readers are
/// conditional points, which use the host flags directly.
///
/// [`NZCV_STASH`] tried the other half (a callee-saved home for the flags, one `mrs` per setter) and
/// lost twice: call loop 4271 → 4153 (−2.8%), jt 4832 → 4641 (−3.5%), both with the budget test
/// already flag-free. The cost was the dependency edge between `msr nzcv, x25` and the ALU that
/// produced `x25`, not the flag write itself. Leaving the flags where the ALU put them costs no
/// copy at all.
///
/// The invariant: `w21` is the only copy anything outside the block can see, so every point that
/// reads the word (`msr nzcv, x21` ahead of a `b.cond`) or that destroys PSTATE (a bounds `cmp`, an
/// address `adds`, a `tst`, a divide/memory callback) must materialise first. Every such point in
/// this file now calls [`materialize_nzcv`], and the guards are kept even with the switch off: they
/// are the audit, and flipping the switch is the only way to re-check them.
///
/// **Off**, on two counts.
///
/// *Correctness*: the linear walk below keeps one "which copy is authoritative" flag, which cannot
/// represent a join. `IrOp::Cond` was excluded for that reason, but a conditional branch has the
/// same shape and it cost eight tests: the taken edge of a `b.ne` inherited the *fallthrough*
/// capture's cleared state and left the block with a stale word
/// (`alu_register_operand_variants_match`, `call_loop_budget_limit...`, `call_loop_leaf...`, three
/// `fused_*_partial_budget_handoffs`, `dispatch_table_preserves_every_case...`,
/// `random_programs_match...`, and a SIGSEGV in `differential`). Two more shapes were plain bugs
/// worth remembering: `capture_nzcv` writes `T16`, so a guard placed *after* a `load_const64(T16,
/// <bridge>)` turned a `blr` into a jump into the flags (`rrx_carry_read_keeps_earlier_flag_write
/// _alive`, `rrx_load_offset_keeps_carry_alive`).
///
/// *Speed*: even with the hot path accidentally ideal — the loop's taken backedge carried no
/// capture at all — it measured **call loop 2413 → 2416 MIPS (±1%) and jump-through fused
/// 4844 → 4713 (−2.3%)**, i.e. no gain, matching §8.16's finding that these rings are not
/// instruction-count bound. A correct implementation would have to pay one `capture_nzcv` per
/// conditional point (three instructions on both edges) to restore the word before the branch, which
/// is the eager cost this was supposed to remove. See §8.18 in `docs/AARCH64.md`.
const LAZY_NZCV: bool = false;
/// The same laziness, but with the capture moved to the *edges* instead of the setters — every exit
/// that leaves the block through `ArmState` (or hands the flags to another compile) materialises
/// `w21` inline on that edge, and the straight-line body pays nothing. This is the half §9.7's probe
/// said is worth having: dropping the three-instruction `mrs`/`lsr`/`bfi` from the 11-instruction
/// ring moved it from 4837.9 to 8349.5 MIPS, because `mrs` reads NZCV that the `subs` two
/// instructions earlier had just written — a stall on every round, not a throughput cost.
///
/// It is *not* `LAZY_NZCV` with the switch flipped. That one also excluded blocks with `IrOp::Cond`
/// and left the joins to the epilogue's single `materialize_nzcv`, which reads the linear state as
/// it stands when the epilogue is emitted — the source of its eight red tests. Here:
///
/// * every leaving edge carries its own inline `materialize_nzcv` (so the edge that jumps is the
///   edge that pays, and the epilogue's own call is only for paths that already captured);
/// * `Cond` / `BranchConditional` mark the flags stale on both sides of the branch, so nothing
///   downstream can believe a capture it did not see.
///
/// Cost of a capture on an edge that never captures today: three instructions on a path that is
/// taken once per block exit, i.e. nothing. Cost of over-marking: one redundant capture.
///
/// **The invariant, and what it costs to keep it.** A pad that captures reads PSTATE, so PSTATE has
/// to *be* the guest's flags when the pad runs. Three things had to change for that to hold:
///
/// 1. the `msr nzcv, w21` on the body entry (at `body`, which both the prologue — whose budget
///    clamp is a host `cmp` — and a linked arrival pass through), with a `loop_entry` label one
///    instruction past it for the self-loop backedge, where PSTATE already holds the loop's own
///    flags while `w21` is the stale copy;
/// 2. laziness restricted to blocks nothing else clobbers PSTATE in (see
///    [`block_clobbers_pstate`]: bounds checks, register-shift comparisons, logical flag writes,
///    `Cond`, status ops);
/// 3. `BUDGET_DOUBLED`, because the doubling is what makes the budget charge a plain `sub` — the
///    exit pads sit right below the budget test and rely on it leaving PSTATE alone.
///
/// The two bugs that made the first version fail, both worth keeping in the file's memory: the
/// immediate-ALU fast path captured with a bare `capture_nzcv` instead of going through
/// [`write_alu_flags`], so the ring this exists for kept its three instructions; and the exit pads
/// are *shared* code emitted after the walk is over, so asking the live compile-time state there
/// describes one pad and lies about every other one — the state has to be recorded per exit (the
/// third field of `cold_exits`).
///
/// **On**: 15 device suites 199/199 (`jit` 46/46, including the fused call/return and random-program
/// cases that were red before), host 231/231. One binary, three runs each, `taskset 80`:
/// PC-relative ring **4817.0 → 8297.6 MIPS (+72.25%)**, every other bench row within ±0.8% (noise).
const EXIT_LAZY: bool = true;
/// Whether a block with `IrOp::Cond` may still keep the flags in PSTATE. Before this, `Cond` made
/// the whole block eager for two reasons, only one of which was real: the guard's label *is* a join
/// over two paths, but if the guarded region cannot write PSTATE then both paths leave the guest
/// flags untouched, so the join is as honest as any other. The cost of getting that wrong was the
/// `msr nzcv, w21` in front of every `b.cond` plus three instructions after every setter — on A32
/// code, which uses conditional execution to remove short branches, that is most of the block.
const COND_LAZY: bool = false;
thread_local! {
    /// Whether this compile left the flags in PSTATE at all. Set once per [`compile_body`]: false for
    /// every block that cannot keep PSTATE honest — see [`block_clobbers_pstate`].
    static LAZY_ACTIVE: Cell<bool> = const { Cell::new(false) };
    /// Compile-time state: `w21`'s 31:28 no longer match the guest flags, which live in PSTATE.
    /// Per thread because a compile is a single walk over one block's ops.
    static NZCV_STALE: Cell<bool> = const { Cell::new(false) };
    /// The body entry a *self-loop backedge* re-enters: the body proper, one `msr` past the label a
    /// prologue or a link lands on. `None` when the compile is not lazy, and then backs edges use
    /// `body` itself.
    static LOOP_ENTRY: RefCell<Option<dynasmrt::DynamicLabel>> = const { RefCell::new(None) };
    /// How many `mrs nzcv` captures this compile emitted; reported by `RYN_BLOCK_STATS`.
    static CAPTURES: Cell<u32> = const { Cell::new(0) };
}
fn lazy_active() -> bool {
    // `BUDGET_DOUBLED` is part of the condition, not an aside: it is what makes `charge_budget` a
    // plain `sub`, and every exit pad relies on the budget test leaving PSTATE alone.
    (LAZY_NZCV || EXIT_LAZY) && BUDGET_DOUBLED && LAZY_ACTIVE.with(|cell| cell.get())
}
fn nzcv_stale() -> bool {
    lazy_active() && NZCV_STALE.with(|cell| cell.get())
}
/// Declares that from here on the linear walk cannot be trusted about which copy is live: any point
/// that needs the word pays a capture instead of assuming it is current. Over-marking is safe.
fn mark_stale() {
    if lazy_active() {
        NZCV_STALE.with(|cell| cell.set(true));
    }
}
fn clear_nzcv_stale() {
    NZCV_STALE.with(|cell| cell.set(false));
}
/// Copies PSTATE's flags into `w21` when a lazy setter left the word stale.
fn materialize_nzcv(ops: &mut Asm) {
    if nzcv_stale() {
        capture_nzcv(ops);
    }
}
/// The flag write of an ALU whose `ADDS`/`SUBS` flags are exactly the guest's: leave them in PSTATE.
fn write_alu_flags(ops: &mut Asm) {
    if lazy_active() {
        NZCV_STALE.with(|cell| cell.set(true));
    } else {
        capture_nzcv(ops);
    }
}
/// Puts the guest flags back into PSTATE ahead of a conditional read. Under lazy they are already
/// there; otherwise the old `SKIP_NZCV_MSR` rule still applies (a flag-setting ALU leaves PSTATE
/// holding the guest flags verbatim, so `subs; bne` needs no `msr`).
fn sync_pstate(ops: &mut Asm, flags_live: bool) {
    if nzcv_stale() {
        return;
    }
    if SKIP_NZCV_MSR && flags_live {
        if NZCV_NOP_INSTEAD {
            dynasm!(ops ; .arch aarch64 ; nop);
        }
        return;
    }
    msr_nzcv(ops, CPSR);
}

enum Carry {
    Keep,
    Const(bool),
    Reg(u8),
}

fn logical_flags(ops: &mut Asm, result: u8, carry: Carry) {
    // Same reason as `nz_only_flags`: this keeps C (or merges it) out of the CPSR word, which a
    // lazy setter may have left stale.
    materialize_nzcv(ops);
    dynasm!(ops ; .arch aarch64 ; ands wzr, W(result), W(result));
    mrs_nzcv(ops, T16);
    // Where the old flags are read from and written to: `w21`, or the stash when it owns them.
    let flags = if NZCV_STASH { NZCV_STASH_REG } else { CPSR };
    // Replace N/Z only: V and every control/status bit remain in their original
    // slots. C is a separate one-bit insert, so no extract/shift/OR reconstruction.
    dynasm!(ops ; .arch aarch64 ; lsr W(T16), W(T16), #30);
    dynasm!(ops ; .arch aarch64 ; bfi W(flags), W(T16), #30, #2);
    match carry {
        Carry::Keep => {}
        Carry::Const(true) => {
            load_const32(ops, T17, 1);
            dynasm!(ops ; .arch aarch64 ; bfi W(flags), W(T17), #29, #1);
        }
        Carry::Const(false) => {
            dynasm!(ops ; .arch aarch64 ; bfi W(flags), wzr, #29, #1);
        }
        Carry::Reg(r) => {
            dynasm!(ops ; .arch aarch64 ; bfi W(flags), W(r), #29, #1);
        }
    }
}

/// Loads `value` into `out`, applying an immediate shift in place.
fn emit_value(ops: &mut Asm, out: u8, value: Value) {
    match value {
        Value::Reg(index) => ld_reg(ops, out, index),
        Value::Imm(value) | Value::ImmC { value, .. } => load_const32(ops, out, value),
        Value::Shifted { reg, shift, by } => {
            if let Shifter::Reg(rs) = by {
                emit_register_shift(ops, out, None, reg, rs, shift);
                return;
            }
            let Shifter::Imm(amount) = by else {
                return;
            };
            // RRX reads C out of the *word*, not out of PSTATE, so a lazy setter's flag has to have
            // landed here — this is one of the read points the laziness audit means.
            if matches!(shift, ShiftType::Rrx) {
                materialize_nzcv(ops);
            }
            ld_reg(ops, out, reg);
            let amt = u32::from(amount);
            match shift {
                ShiftType::Lsl => {
                    if amount >= 32 {
                        dynasm!(ops ; .arch aarch64 ; mov W(out), wzr);
                    } else if amount != 0 {
                        dynasm!(ops ; .arch aarch64 ; lsl W(out), W(out), #amt);
                    }
                }
                ShiftType::Lsr => {
                    if amount >= 32 {
                        dynasm!(ops ; .arch aarch64 ; mov W(out), wzr);
                    } else if amount != 0 {
                        dynasm!(ops ; .arch aarch64 ; lsr W(out), W(out), #amt);
                    }
                }
                ShiftType::Asr => {
                    if amount >= 32 {
                        dynasm!(ops ; .arch aarch64 ; asr W(out), W(out), #31);
                    } else if amount != 0 {
                        dynasm!(ops ; .arch aarch64 ; asr W(out), W(out), #amt);
                    }
                }
                ShiftType::Ror => {
                    // Encoded ROR #0 is decoded to Rrx; raw IR rotation counts
                    // use modulo 32, including zero and amounts above 32.
                    let amt = amt & 31;
                    if amt != 0 {
                        dynasm!(ops ; .arch aarch64 ; ror W(out), W(out), #amt);
                    }
                }
                ShiftType::Rrx => {
                    dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(flag_reg()), #29, #1);
                    dynasm!(ops ; .arch aarch64 ; lsl W(T17), W(T17), #31);
                    dynasm!(ops ; .arch aarch64 ; lsr W(out), W(out), #1);
                    dynasm!(ops ; .arch aarch64 ; orr W(out), W(out), W(T17));
                }
            }
        }
    }
}

/// Computes the shifter carry into `T17` (0/1).
fn shift_carry(ops: &mut Asm, src: u8, shift: ShiftType, amount: u8) {
    // LSL #0 and RRX read the incoming C out of the word rather than out of PSTATE.
    if matches!(shift, ShiftType::Rrx) || amount == 0 {
        materialize_nzcv(ops);
    }
    if amount == 0 && !matches!(shift, ShiftType::Rrx) {
        dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(flag_reg()), #29, #1);
        return;
    }
    match shift {
        ShiftType::Lsl => {
            if amount == 0 {
                dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(flag_reg()), #29, #1);
            } else if amount > 32 {
                load_const32(ops, T17, 0);
            } else if amount == 32 {
                dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(src), #0, #1);
            } else {
                let amt = 32 - u32::from(amount);
                dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(src), #amt, #1);
            }
        }
        ShiftType::Lsr => {
            if amount > 32 {
                load_const32(ops, T17, 0);
            } else if amount == 32 {
                dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(src), #31, #1);
            } else {
                let amt = u32::from(amount) - 1;
                dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(src), #amt, #1);
            }
        }
        ShiftType::Asr => {
            if amount == 0 || amount >= 32 {
                dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(src), #31, #1);
            } else {
                let amt = u32::from(amount) - 1;
                dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(src), #amt, #1);
            }
        }
        ShiftType::Ror => {
            let index = (u32::from(amount) - 1) & 31;
            dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(src), #index, #1);
        }
        ShiftType::Rrx => {
            dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(src), #0, #1);
        }
    }
}

/// Register shifts use eight count bits; A64 variable shifts use five. T2,
/// T16 and T17 are scratch. Keep the other operand intact for shifted addresses.
fn emit_register_shift(
    ops: &mut Asm,
    out: u8,
    carry_out: Option<u8>,
    src_guest: u8,
    rs_guest: u8,
    shift: ShiftType,
) {
    debug_assert!(out == T0 || out == T1);
    debug_assert!(carry_out.is_none() || carry_out == Some(T17));
    materialize_nzcv(ops);
    ld_reg(ops, T16, src_guest);
    ld_reg(ops, T2, rs_guest);
    dynasm!(ops ; .arch aarch64 ; ubfx W(T2), W(T2), #0, #8);
    let zero = ops.new_dynamic_label();
    let done = ops.new_dynamic_label();
    dynasm!(ops ; .arch aarch64 ; cbz W(T2), => zero);
    let carry = carry_out.is_some();
    match shift {
        ShiftType::Lsl | ShiftType::Lsr => {
            if carry {
                if matches!(shift, ShiftType::Lsl) {
                    load_const32(ops, T17, 32);
                    dynasm!(ops ; .arch aarch64 ; sub W(T17), W(T17), W(T2));
                } else {
                    add_sub_imm(ops, T17, T2, 1, true);
                }
                dynasm!(ops ; .arch aarch64 ; lsr W(T17), W(T16), W(T17) ; ubfx W(T17), W(T17), #0, #1);
            }
            ops.push_u32(enc_add_sub_imm(false, true, true, 31, T2, 32).unwrap());
            if matches!(shift, ShiftType::Lsl) {
                dynasm!(ops ; .arch aarch64 ; lsl W(out), W(T16), W(T2));
            } else {
                dynasm!(ops ; .arch aarch64 ; lsr W(out), W(T16), W(T2));
            }
            dynasm!(ops ; .arch aarch64 ; csel W(out), W(out), wzr, lo);
            if carry {
                dynasm!(ops ; .arch aarch64 ; csel W(T17), W(T17), wzr, ls);
            }
        }
        ShiftType::Asr => {
            if carry {
                add_sub_imm(ops, T17, T2, 1, true);
                dynasm!(ops ; .arch aarch64 ; lsr W(T17), W(T16), W(T17) ; ubfx W(T17), W(T17), #0, #1);
            }
            ops.push_u32(enc_add_sub_imm(false, true, true, 31, T2, 32).unwrap());
            if carry {
                dynasm!(ops ; .arch aarch64 ; lsr W(out), W(T16), #31 ; csel W(T17), W(T17), W(out), lo);
            }
            load_const32(ops, out, 31);
            dynasm!(ops ; .arch aarch64 ; csel W(T2), W(T2), W(out), lo ; asr W(out), W(T16), W(T2));
        }
        ShiftType::Ror => {
            dynasm!(ops ; .arch aarch64 ; ror W(out), W(T16), W(T2));
            if carry {
                dynasm!(ops ; .arch aarch64 ; lsr W(T17), W(out), #31);
            }
        }
        ShiftType::Rrx => {
            dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(flag_reg()), #29, #1 ; lsl W(out), W(T17), #31 ; orr W(out), W(out), W(T16), lsr #1);
            if carry {
                dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(T16), #0, #1);
            }
        }
    }
    dynasm!(ops ; .arch aarch64 ; b => done ; => zero ; mov W(out), W(T16));
    if carry {
        dynasm!(ops ; .arch aarch64 ; ubfx W(T17), W(flag_reg()), #29, #1);
    }
    dynasm!(ops ; .arch aarch64 ; => done);
}

fn add_const(ops: &mut Asm, dst: u8, src: u8, value: u32, subtract: bool) {
    if value == 0 {
        if dst != src {
            dynasm!(ops ; .arch aarch64 ; mov W(dst), W(src));
        }
        return;
    }
    if let Some(word) = enc_add_sub_imm(false, subtract, false, dst, src, value) {
        ops.push_u32(word);
        return;
    }
    let holder = if dst != T16 && src != T16 { T16 } else { T17 };
    load_const32(ops, holder, value);
    if subtract {
        dynasm!(ops ; .arch aarch64 ; sub W(dst), W(src), W(holder));
    } else {
        dynasm!(ops ; .arch aarch64 ; add W(dst), W(src), W(holder));
    }
}

#[cfg(test)]
mod mask_tests {
    use super::*;
    use std::collections::BTreeMap;

    fn masks() -> BTreeMap<u32, (u32, u32)> {
        let mut result = BTreeMap::new();
        for size in [2u32, 4, 8, 16, 32] {
            let width_mask = (u32::MAX >> (32 - size)) as u64;
            for ones in 1..size {
                for rotation in 0..size {
                    let run = (1u64 << ones) - 1;
                    let element = ((run >> rotation) | (run << (size - rotation))) & width_mask;
                    let mut mask = 0;
                    for offset in (0..32).step_by(size as usize) {
                        mask |= (element as u32) << offset;
                    }
                    result.insert(mask, (rotation, ((!((size << 1) - 1)) & 63) | (ones - 1)));
                }
            }
        }
        result
    }

    #[test]
    fn every_logical_immediate_executes_the_expected_mask() {
        let masks = masks();
        assert_eq!(masks.len(), 1302);
        let mut arena = CodeArena::new(1 << 20);
        for (&mask, &(immr, imms)) in &masks {
            assert_eq!(logical_immediate_fields(mask), Some((immr, imms)));
            for op in [AluOp::And, AluOp::Orr, AluOp::Eor, AluOp::Bic] {
                let word =
                    enc_logical_imm(op, 0, 0, mask).unwrap_or_else(|| panic!("mask={mask:#x}"));
                let mut asm = Asm::new(arena.next_address());
                asm.push_u32(word);
                dynasm!(asm ; .arch aarch64 ; ret);
                let addr = arena.commit(&asm.finalize().unwrap()).unwrap();
                let f: unsafe extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(addr) };
                for input in [0, u64::MAX, 0xdeadbeef12345678, 0x80000001] {
                    let x = input as u32;
                    let expected = match op {
                        AluOp::And => x & mask,
                        AluOp::Orr => x | mask,
                        AluOp::Eor => x ^ mask,
                        _ => x & !mask,
                    };
                    assert_eq!(
                        unsafe { f(input) },
                        expected as u64,
                        "mask={mask:#x} op={op:?}"
                    );
                }
                let mut asm = Asm::new(arena.next_address());
                asm.push_u32(0xD51B_4201); // MSR NZCV, X1
                asm.push_u32(word);
                asm.push_u32(0xD53B_4200); // MRS X0, NZCV
                dynasm!(asm ; .arch aarch64 ; ret);
                let addr = arena.commit(&asm.finalize().unwrap()).unwrap();
                let f: unsafe extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(addr) };
                for flags in [0, 0xf0000000, 0x30000000] {
                    assert_eq!(unsafe { f(u64::MAX, flags) }, flags);
                }
            }
        }
        for mask in [0, u32::MAX] {
            assert_eq!(logical_immediate_fields(mask), None);
        }
        let mut random = 0x76543210u32;
        for _ in 0..65536 {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            assert_eq!(
                logical_immediate_fields(random).is_some(),
                masks.contains_key(&random),
                "mask={random:#x}"
            );
        }
    }

    #[test]
    fn clear_low_handles_zero_word_width_and_larger_counts() {
        let mut arena = CodeArena::new(1 << 16);
        for bits in [0, 1, 2, 16, 31, 32, 33, 255] {
            let mut asm = Asm::new(arena.next_address());
            clear_low(&mut asm, 0, bits);
            dynasm!(asm ; .arch aarch64 ; ret);
            let addr = arena.commit(&asm.finalize().unwrap()).unwrap();
            let f: unsafe extern "C" fn(u32) -> u32 = unsafe { std::mem::transmute(addr) };
            for value in [0u32, 0x80001234, u32::MAX] {
                assert_eq!(
                    unsafe { f(value) },
                    if bits >= 32 {
                        0
                    } else {
                        value & (u32::MAX << bits)
                    }
                );
            }
        }
    }

    #[test]
    fn add_const_large_immediates_and_scratch_aliases_execute_once() {
        let mut arena = CodeArena::new(1 << 20);
        for value in [0, 1, 4095, 4096, 4097, 0x12345, u32::MAX] {
            for sub in [false, true] {
                for (dst, src) in [(T0, T0), (T1, T0), (T16, T0), (T0, T16), (T16, T16)] {
                    let mut asm = Asm::new(arena.next_address());
                    if src != T0 {
                        dynasm!(asm ; .arch aarch64 ; mov W(src), w0);
                    }
                    add_const(&mut asm, dst, src, value, sub);
                    if dst != T0 {
                        dynasm!(asm ; .arch aarch64 ; mov w0, W(dst));
                    }
                    dynasm!(asm ; .arch aarch64 ; ret);
                    let addr = arena.commit(&asm.finalize().unwrap()).unwrap();
                    let f: unsafe extern "C" fn(u32) -> u32 = unsafe { std::mem::transmute(addr) };
                    for input in [0u32, 1, 0x80000000, u32::MAX] {
                        assert_eq!(
                            unsafe { f(input) },
                            if sub {
                                input.wrapping_sub(value)
                            } else {
                                input.wrapping_add(value)
                            },
                            "value={value:#x} dst={dst} src={src} sub={sub}"
                        );
                    }
                }
            }
        }
    }
}

/// Invert the W-form logical-immediate encoding. A representable mask is a
/// repeated power-of-two element containing one circular run of ones. N is zero
/// for the 32-bit form; zero and all-ones have no logical-immediate encoding.
fn logical_immediate_fields(mask: u32) -> Option<(u32, u32)> {
    if mask == 0 || mask == u32::MAX {
        return None;
    }
    let size = [2u32, 4, 8, 16]
        .into_iter()
        .find(|&size| mask.rotate_right(size) == mask)
        .unwrap_or(32);
    let element_mask = u32::MAX >> (32 - size);
    let starts = (mask & !mask.rotate_left(1)) & element_mask;
    if !starts.is_power_of_two() {
        return None;
    }
    let ones = (mask & element_mask).count_ones();
    let immr = (size - starts.trailing_zeros()) & (size - 1);
    let imms = ((!((size << 1) - 1)) & 63) | (ones - 1);
    Some((immr, imms))
}

/// Logical immediates deliberately do not set host flags: ARM logical S forms
/// preserve V and use the decoded shifter carry, merged by logical_flags.
fn enc_logical_imm(op: AluOp, dst: u8, src: u8, mask: u32) -> Option<u32> {
    let (base, mask) = match op {
        AluOp::And | AluOp::Tst => (0x1200_0000, mask),
        AluOp::Bic => (0x1200_0000, !mask),
        AluOp::Orr => (0x3200_0000, mask),
        AluOp::Eor | AluOp::Teq => (0x5200_0000, mask),
        _ => return None,
    };
    let (immr, imms) = logical_immediate_fields(mask)?;
    Some(base | (immr << 16) | (imms << 10) | (u32::from(src) << 5) | u32::from(dst))
}

fn enc_and_imm(dst: u8, src: u8, mask: u32) -> Option<u32> {
    enc_logical_imm(AluOp::And, dst, src, mask)
}
/// Clears the low `bits` bits of `reg` in one `and` when the mask is an encodable immediate, and with
/// the `lsr`+`lsl` pair otherwise.
fn clear_low(ops: &mut Asm, reg: u8, bits: u32) {
    if bits == 0 {
        return;
    }
    if bits >= 32 {
        dynasm!(ops ; .arch aarch64 ; mov W(reg), wzr);
        return;
    }
    let mask = if bits >= 32 { 0 } else { !((1u32 << bits) - 1) };
    if let Some(word) = enc_and_imm(reg, reg, mask) {
        dynasm!(ops ;
 .arch aarch64 ;
 .u32 word);
        return;
    }
    dynasm!(ops ; .arch aarch64 ; lsr W(reg), W(reg), #bits);
    dynasm!(ops ; .arch aarch64 ; lsl W(reg), W(reg), #bits);
}

// ---- Support gate ----

fn value_supported(value: Value) -> bool {
    match value {
        // r15 is addressed like any other register slot; a block only ever reads it after the
        // instruction that wrote it (a PC write) and the matching `Jump` ends the block.
        Value::Reg(_) | Value::Imm(_) | Value::ImmC { .. } => true,
        Value::Shifted { .. } => true,
    }
}

fn address_supported(address: Address) -> bool {
    match address {
        Address::Absolute(_) => true,
        Address::Register { base, offset, .. } => base != 15 && value_supported(offset),
    }
}

fn is_supported(op: &IrOp) -> bool {
    match *op {
        IrOp::Nop => true,
        // A data-processing write to r15 is a branch: it stores into r15 and the decoder's
        // following `Jump { Reg(15) }` leaves the block, masking bit 0/1 without interworking.
        IrOp::Alu { a, b, .. } => value_supported(a) && b.is_none_or(value_supported),
        IrOp::Mul {
            dst,
            a,
            b,
            accumulate,
            ..
        } => dst != 15 && a != 15 && b != 15 && accumulate.is_none_or(|r| r != 15),
        IrOp::MulLong { lo, hi, a, b, .. } => lo != 15 && hi != 15 && a != 15 && b != 15,
        IrOp::MulHalf {
            dst,
            addend,
            a,
            b,
            long,
            ..
        } => {
            dst != 15
                && (long && dst + 1 != 15 || !long)
                && addend.is_none_or(|r| r != 15)
                && a != 15
                && b != 15
        }
        IrOp::MulWordHalf {
            dst, addend, a, b, ..
        } => dst != 15 && addend.is_none_or(|r| r != 15) && a != 15 && b != 15,
        IrOp::Saturating { dst, a, b, .. } => dst != 15 && a != 15 && b != 15,
        IrOp::Clz { dst, src } => dst != 15 && src != 15,
        IrOp::Swap {
            dst, src, address, ..
        } => dst != 15 && src != 15 && address_supported(address),
        IrOp::LoadDouble { rt, address, .. } => {
            rt != 15 && rt + 1 != 15 && address_supported(address)
        }
        IrOp::StoreDouble { rt, address, .. } => {
            rt != 15 && rt + 1 != 15 && address_supported(address)
        }
        IrOp::Load { dst, address, .. } => dst != 15 && address_supported(address),
        IrOp::Store { src, address, .. } => src != 15 && address_supported(address),
        // A list that loads r15 is fine: the decoder follows it with `JumpExchange`, which ends the
        // block through the normal interworking path. A store list containing r15 never reaches here
        // anyway — `block.rs` single-steps any instruction that reads PC as data, because r15 does
        // not advance inside a block — so the guard is belt and braces, same as on the x64 side.
        IrOp::LoadMultiple { base, .. } => base != 15,
        IrOp::StoreMultiple { base, regs, .. } => base != 15 && regs & (1 << 15) == 0,
        IrOp::Cond { cond, .. } => cond < 14,
        IrOp::Jump { target } | IrOp::BranchConditional { target, .. } => value_supported(target),
        // `JumpExchange` is how a list that just wrote r15 leaves the block, so reading r15 here is
        // expected and legal.
        IrOp::JumpExchange { target } => {
            matches!(target, Value::Reg(15)) || value_supported(target)
        }
        IrOp::ReadStatus { dst, .. } => dst != 15,
        // A CPSR control write can switch ISA. Static link slots are keyed with
        // the ISA used to compile this block, so they cannot select a successor
        // after a dynamic T-bit change. Interpret this rare block and let the
        // driver look up the successor using the updated CPSR. Flag-only MSR
        // and SPSR writes remain native.
        IrOp::WriteStatus { src, mask, spsr } => value_supported(src) && (spsr || mask & 0x20 == 0),
        // SVC/BKPT raise a marker in the state and leave with this instruction's address, which is
        // the same contract the x64 backend uses.
        IrOp::Swi { .. } | IrOp::Breakpoint { .. } => true,
        _ => false,
    }
}

fn uses_memory(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Load { .. }
            | IrOp::Store { .. }
            | IrOp::LoadMultiple { .. }
            | IrOp::StoreMultiple { .. }
            | IrOp::Swap { .. }
            | IrOp::LoadDouble { .. }
            | IrOp::StoreDouble { .. }
    )
}

// ---- Compilation ----

/// The `mov lr, return_pc` + `b <helper>` tail that a native unsigned division can replace.
///
/// The shape is the one `translate_native_div_trace` recognizes: the call site is a static call into
/// the host's division helper, and the return PC is the block's own `next_pc`.
fn native_div_call(
    block: &BasicBlock,
    thumb: bool,
    options: super::X64Options,
) -> Option<(u32, u32)> {
    if thumb
        || !options.native_x64_div
        || options.x64_div_helper == 0
        || options.x64_div_charge == 0
    {
        return None;
    }
    let len = block.ops.len();
    let (
        Some(IrOp::Alu {
            op: AluOp::Mov,
            dst: Some(14),
            a: Value::Imm(return_pc),
            b: None,
            set_flags: false,
        }),
        Some(IrOp::Jump {
            target: Value::Imm(helper),
        }),
    ) = (block.ops.get(len.checked_sub(2)?), block.ops.last())
    else {
        return None;
    };
    if *helper != options.x64_div_helper || *return_pc != block.next_pc {
        return None;
    }
    Some((*helper, options.x64_div_charge))
}

/// Whether emitting this block can leave host `PSTATE` holding anything but the guest's flags.
///
/// [`EXIT_LAZY`] keeps the setters' flags in PSTATE and captures only on the way out, so an exit
/// pad's capture is only right if PSTATE is the *guest's* when the pad runs. That is guaranteed
/// here by (a) the `msr` at the body entry — the prologue's budget clamp is a host `cmp`, and a
/// linked arrival comes from another compile — and (b) refusing laziness for blocks that clobber
/// PSTATE in the body: the bounds `cmp` of a checked access, register-shift count comparisons, the
/// `ands`/`mrs` of a logical flag write, and the ops that own the word outright (`Cond`, status
/// reads/writes). A block that passes this is one where `adds`/`subs` are the only flag writers,
/// which is exactly the shape the deferral is for.
fn block_clobbers_pstate(
    parts: &[&BasicBlock],
    windows: [Option<FastWindow>; MAX_WINDOWS],
) -> bool {
    let absolute = |address: Address, size: MemSize| match (address, windows[0]) {
        (Address::Absolute(addr), Some(window)) => absolute_offset(window, addr, size).is_some(),
        _ => false,
    };
    let flat: Vec<&IrOp> = parts.iter().flat_map(|part| part.ops.iter()).collect();
    let mut index = 0;
    while index < flat.len() {
        if let IrOp::Cond { skip, .. } = *flat[index] {
            if !COND_LAZY {
                return true;
            }
            // The guarded region runs on one side of a host branch only, but it is allowed to stay
            // inside a lazy block exactly when it cannot write PSTATE: then both sides leave the
            // guest flags where the setter before the guard put them, and the join is honest. Ops
            // that bound-check, compare register-shift counts, or write the word with `ands` are the
            // ones that make the two sides disagree, and they are rejected here.
            let end = (index + 1 + usize::from(skip)).min(flat.len());
            if let Some(bad) = flat[index + 1..end]
                .iter()
                .copied()
                .find(|op| op_clobbers_pstate(op, &absolute))
            {
                if std::env::var("RYN_LAZY_DEBUG").is_ok() {
                    println!("LAZY guard {:?} covers {bad:?}", flat[index]);
                }
                return true;
            }
            index = end;
            continue;
        }
        if op_clobbers_pstate(flat[index], &absolute) {
            if std::env::var("RYN_LAZY_DEBUG").is_ok() {
                println!("LAZY op {:?}", flat[index]);
            }
            return true;
        }
        index += 1;
    }
    false
}

/// Whether one op can leave PSTATE holding something other than the guest's flags. `Cond` counts as
/// one even though its own code writes nothing: a nested guard is the join this cannot reason about.
fn op_clobbers_pstate(op: &IrOp, absolute: &dyn Fn(Address, MemSize) -> bool) -> bool {
    match op {
        IrOp::Cond { .. } | IrOp::ReadStatus { .. } | IrOp::WriteStatus { .. } => true,
        // MUL(S)/MULL(S) merge N/Z into the CPSR word while preserving C/V.
        // Their host TST does not preserve those bits in PSTATE. DSP accumulates
        // similarly use ADDS only to compute Q, leaving NZCV in the word. In
        // either case a lazy self-loop/exit capture would overwrite guest flags.
        IrOp::Mul { set_flags, .. } | IrOp::MulLong { set_flags, .. } => *set_flags,
        IrOp::MulHalf {
            addend,
            long,
            set_flags,
            ..
        } => *set_flags || (!*long && addend.is_some()),
        IrOp::MulWordHalf {
            addend, set_flags, ..
        } => *set_flags || addend.is_some(),
        // A logical ALU's flag write ends with `ands wzr` + `bfi` into the word: the word comes out
        // right but PSTATE holds the `ands`, and the setters after it would inherit that.
        IrOp::Alu {
            op,
            a,
            b,
            set_flags,
            ..
        } => {
            let bridges = matches!(
                a,
                Value::Shifted {
                    by: Shifter::Reg(_),
                    ..
                }
            ) || matches!(
                b,
                Some(Value::Shifted {
                    by: Shifter::Reg(_),
                    ..
                })
            );
            bridges
                || (*set_flags
                    && !matches!(
                        op,
                        AluOp::Add
                            | AluOp::Sub
                            | AluOp::Cmp
                            | AluOp::Cmn
                            | AluOp::Rsb
                            | AluOp::Adc
                            | AluOp::Sbc
                            | AluOp::Rsc
                    ))
        }
        IrOp::Load { address, size, .. } | IrOp::Store { address, size, .. } => {
            !absolute(*address, *size)
        }
        // Two words at once, `Swap` through the callback, and the list traffic all bounds-check.
        IrOp::LoadDouble { .. }
        | IrOp::StoreDouble { .. }
        | IrOp::Swap { .. }
        | IrOp::LoadMultiple { .. }
        | IrOp::StoreMultiple { .. }
        | IrOp::Saturating { .. } => true,
        _ => false,
    }
}

fn compile_body<M: Memory>(
    parts: &[&BasicBlock],
    thumb: bool,
    windows: [Option<FastWindow>; MAX_WINDOWS],
    arena: &mut CodeArena,
    options: super::X64Options,
    dispatch: Option<(u8, &[super::X64DispatchTarget])>,
) -> Option<JitBlock> {
    // A compile is one walk with its own flag authority: the entry reloads `w21` from the state
    // (the prologue `ldr`), so nothing is stale until this block's first setter runs. Reset here
    // rather than trusting the previous compile's exit. Blocks with `IrOp::Cond` keep the eager
    // copy: their labels are joins, where the linear "which copy is live" state cannot be trusted.
    clear_nzcv_stale();
    CAPTURES.with(|cell| cell.set(0));
    LAZY_ACTIVE.with(|cell| {
        // Every exit pad captures from PSTATE, so a block only qualifies when nothing in it can
        // overwrite PSTATE behind the lazy setters' backs — see [`block_clobbers_pstate`]. `Cond`
        // falls under that too: its label is a join over two different PSTATEs.
        cell.set(!block_clobbers_pstate(parts, windows));
    });
    let block = *parts.first()?;
    let block_lazy = LAZY_ACTIVE.with(|cell| cell.get());
    // The body's own entry pc: a part that jumps back to the head re-enters this fused body, so the
    // backedge has to be recognised as the self-loop it is (that is what makes it `cmp; b.le; b body`
    // instead of a link-slot hop).
    let entry_pc = block.start_pc;
    if parts
        .iter()
        .any(|part| part.ops.iter().any(|op| !is_supported(op)))
    {
        return None;
    }
    // A tight self loop (`subs; bne` and the like) runs its body more than once per entry: what a
    // small loop pays per round is the backedge plus the budget test, not the instructions in it,
    // so emitting the body twice halves that overhead. The second copy is reached through the
    // ordinary part fallthrough, which charges its own instructions and stops once the budget is
    // gone — exactly the arithmetic an unfused round would have done.
    let unrolled: Vec<&BasicBlock>;
    let parts: &[&BasicBlock] = if SELF_UNROLL > 1
        && parts.len() == 1
        && parts[0].instruction_count * SELF_UNROLL as u32 <= SELF_UNROLL_MAX_INSNS
        && matches!(
            parts[0].ops.last(),
            Some(IrOp::Jump { target: Value::Imm(pc) }) if *pc == parts[0].start_pc
        ) {
        unrolled = vec![parts[0]; SELF_UNROLL as usize];
        &unrolled
    } else {
        parts
    };
    // A fused trace runs its parts inside the head's frame, so every part shares the register
    // conventions above. A jump table is a single-block shape; the two never combine.
    let fused = parts.len() > 1;
    if fused && dispatch.is_some() {
        return None;
    }
    let needs_memory = parts.iter().any(|part| part.ops.iter().any(uses_memory));
    // A native division replaces the *final* part's tail call, which only exists when the trace ends
    // there: an intermediate part continues into the next part instead of leaving.
    let native_div = if fused {
        None
    } else {
        native_div_call(block, thumb, options)
    };
    let base = arena.next_address();
    let mut ops = Asm::new(base);
    let epilogue = ops.new_dynamic_label();
    let mut body = ops.new_dynamic_label();
    let funcs = {
        let mut funcs = mem_funcs::<M>(windows);
        // Pin window 0's limit once per block where the bare `cmp #imm` cannot encode it (see
        // `WINDOW_LIMIT_REG`), for the access sizes this block actually uses. Blocks that call the
        // saturation calls are skipped; register shifts are conservatively excluded as well.
        let bridge = parts.iter().any(|part| {
            part.ops.iter().any(|op| match op {
                IrOp::Saturating { .. } => true,
                IrOp::Alu { a, b, .. } => [Some(*a), *b].into_iter().flatten().any(|value| {
                    matches!(
                        value,
                        Value::Shifted {
                            by: Shifter::Reg(_),
                            ..
                        }
                    )
                }),
                _ => false,
            })
        });
        if WINDOW_LIMIT_REG
            && !bridge
            && let Some(window) = windows[0]
        {
            let mut used = [false; 3];
            for part in parts {
                for op in &part.ops {
                    match op {
                        IrOp::Load { size, .. } | IrOp::Store { size, .. } => {
                            used[*size as usize] = true;
                        }
                        IrOp::Swap { .. }
                        | IrOp::LoadDouble { .. }
                        | IrOp::StoreDouble { .. }
                        | IrOp::LoadMultiple { .. }
                        | IrOp::StoreMultiple { .. } => used[MemSize::U32 as usize] = true,
                        _ => {}
                    }
                }
            }
            for (size, used) in used.iter().enumerate() {
                if !*used {
                    continue;
                }
                let size = match size {
                    0 => MemSize::U8,
                    1 => MemSize::U16,
                    _ => MemSize::U32,
                };
                let Some(limit) = window_limit(window, size) else {
                    continue;
                };
                if cmp_imm_encodable(limit) {
                    continue;
                }
                funcs.limit_host[size as usize] = Some(LIMIT_REGS[size as usize]);
            }
        }
        // Window 0's limit in a callee-saved register: only worth a `movz` when the block reaches that
        // window at least twice, and never in a block whose other shapes already own `SLOT2`.
        if LIMIT_PIN_SLOT2 && let Some(window) = windows[0] {
            let mut count = [0u32; 3];
            let mut slot2_busy = false;
            for part in parts {
                for op in &part.ops {
                    match op {
                        IrOp::Load { size, .. } | IrOp::Store { size, .. } => {
                            count[*size as usize] += 1;
                        }
                        IrOp::Swap { .. }
                        | IrOp::LoadDouble { .. }
                        | IrOp::StoreDouble { .. }
                        | IrOp::LoadMultiple { .. }
                        | IrOp::StoreMultiple { .. } => slot2_busy = true,
                        _ => {}
                    }
                }
            }
            // The largest size wins when two shapes are equally frequent: it is the widest access.
            let picked = (0..3)
                .filter(|size| count[*size] >= 2)
                .max_by_key(|size| (count[*size], *size));
            if !slot2_busy && let Some(size) = picked {
                let size = match size {
                    0 => MemSize::U8,
                    1 => MemSize::U16,
                    _ => MemSize::U32,
                };
                if let Some(limit) = window_limit(window, size)
                    && !cmp_imm_encodable(limit)
                {
                    funcs.limit_pin = Some((LIMIT_PIN_REG, size));
                }
            }
        }
        funcs
    };
    let mut slots: Vec<Box<LinkSlot>> = Vec::new();
    // An exchange exit (`bx lr`, `pop {pc}`) targets a guest *register*, so nothing can be linked at
    // compile time and every round would have to come back to the driver. The driver fills this slot
    // the first time it has looked that target up (see `ExchangeSlot`); from then on the exit jumps
    // straight into the target's body, which is the same place a link site lands — the register
    // cache is already live there and the target charges its own budget.
    let exchange = if EXCHANGE_CACHE {
        match parts.last().and_then(|part| part.ops.last()) {
            Some(IrOp::JumpExchange { .. }) => Some(Box::new(ExchangeSlot::default())),
            _ => None,
        }
    } else {
        None
    };
    let exchange_ptr = exchange
        .as_ref()
        .map_or(std::ptr::null::<ExchangeSlot>(), |slot| {
            &**slot as *const ExchangeSlot
        });
    // Each part owns its fault landing: a fault reports *that part's* start PC, so the driver
    // re-enters at the block that actually touched the page, not at the trace head.
    let mut faults: Vec<(dynasmrt::DynamicLabel, u32)> = Vec::new();
    // A fused trace's part boundaries land here when the budget is gone: `load pc` + `b epilogue`
    // costs five words and would otherwise sit *inside* the body, forcing the live path to jump over
    // it every round. Emitted after `ret` instead, so the hot side is one not-taken `b.le`.
    // `(label, pc, stale)`: whether `w21` was behind when this exit was emitted. Each pad is reached
    // from exactly one place, but the walk that emitted it is over by the time the pads are written,
    // so the compile-time staleness has to be recorded per exit. Asking the live state here (what the
    // first version did) describes one of the pads and lies about the rest — that is what cost seven
    // `jit` tests on the run that first turned this on.
    let mut cold_exits: Vec<(dynasmrt::DynamicLabel, u32, bool)> = Vec::new();
    let mut conds: Vec<(usize, dynasmrt::DynamicLabel)> = Vec::new();
    // A `push` whose stores were elided under `LIST_FUSE_STORES` and whose frame nothing can read
    // inside this block: the stores are emitted on the way out instead (see [`frame_unread`]).
    let mut pending_frame: Option<(u8, u16)> = None;
    // The PC the deferred frame's own `push` is reported at. Blocks keep no per-instruction PC
    // (`faults` reports each part's start), so this is the start of the part the `push` lives in --
    // the same number the inline store path would have reported for it.
    let mut pending_frame_pc: Option<u32> = None;
    // The deferred frame's `fault` landing, emitted after the block's `ret`.
    let mut flush_fault_stub: Option<dynasmrt::DynamicLabel> = None;
    // `LDM`/`STM` span checks land here when the whole list does *not* fit one window. Emitting that
    // path inline put ~36 dead words in the middle of the block and cost a four-element list 4%,
    // so it is collected here and emitted after `ret`, where nothing falls into it.
    let mut cold_lists: Vec<(
        dynasmrt::DynamicLabel,
        dynasmrt::DynamicLabel,
        dynasmrt::DynamicLabel,
        u16,
        bool,
    )> = Vec::new();
    // The inlined accesses' fall-backs (`cold_mem`), same treatment: a hit must not branch over its
    // own callback, so the callback waits after `ret` and the body falls through on a hit.
    let mut cold_mem: Vec<ColdMem> = Vec::new();
    // A deferred `push` whose frame turned out to be outside every window: its stores have to run
    // through the callbacks after all, with the base update the interpreter performs even when a
    // store faults. Held apart from `cold_lists` because that writeback is part of the fallback.
    let mut deferred_lists: Vec<(
        dynasmrt::DynamicLabel,
        dynasmrt::DynamicLabel,
        dynasmrt::DynamicLabel,
        u8,
        u16,
    )> = Vec::new();
    let cpsr_off = CPSR_OFF as u32;
    let budget_off = BUDGET_OFF as u32;
    let window_base_value = windows[0].map_or(0, |window| window.ptr as u64);
    let z = window_base_value;
    dynasm!(ops
        ; .arch aarch64
        ;
 stp x19, x20, [sp, #-112]!
        ; stp x21, x22, [sp, #16]
        ; stp x23, x24, [sp, #32]
        ; stp x25, x26, [sp, #48]
        ; stp x27, x28, [sp, #64]
        ;
 stp x29, x30, [sp, #80]
        ; mov X(STATE), x0
        ; mov X(MEM), x1
        ;
 ldr W(CPSR), [x19, #cpsr_off]        ;
 ldr W(BUDGET), [x19, #budget_off]    );
    if BUDGET_DOUBLED {
        // `w22 = 2·remaining − 1`, with remaining capped so the doubling cannot wrap.
        let cap = T16;
        load_const32(&mut ops, cap, 0x4000_0000);
        dynasm!(ops ; .arch aarch64 ; cmp W(BUDGET), W(cap));
        dynasm!(ops ; .arch aarch64 ; csel W(BUDGET), W(BUDGET), W(cap), lo);
        dynasm!(ops ; .arch aarch64 ; lsl W(BUDGET), W(BUDGET), #1);
        add_sub_imm(&mut ops, BUDGET, BUDGET, 1, true);
    }
    // Seed the flag stash from the CPSR just loaded. A link enters at `body` with a predecessor's
    // frame, where the stash is already current, so this belongs in the prologue and nowhere else.
    seed_nzcv(&mut ops);
    // The `w27` zero is only what `cmp w22, w27` compares against; the doubled encoding tests the
    // sign bit instead, so the register is not even materialised there.
    if BUDGET_ZERO_REG && !BUDGET_DOUBLED {
        dynasm!(ops ;
         .arch aarch64
                ; movz W(ZERO), #0
        );
    }
    load_const64(&mut ops, WINDOW, z);
    if SECOND_WINDOW {
        if let Some(window) = windows[1] {
            load_const64(&mut ops, WINDOW1, window.ptr as u64);
        }
    }
    // A linked jump lands here with the frame already built and the cached registers already live,
    // so this has to be exactly "fill the cache, then charge the budget, then the body": every block
    // charges its own instructions once, whether it was entered from the driver or through a link.
    reload_cache(&mut ops);
    dynasm!(ops ; .arch aarch64 ; => body);
    let body_off = ops.offset().0;
    // The pinned limits live in caller-saved registers and a link enters at `body` with the
    // predecessor's frame, so they are (re)established on every entry, not just in the prologue.
    remat_limits(&mut ops, &funcs);
    // The callee-saved pin (see `LIMIT_PIN_SLOT2`) is established here, once per entry, for the same
    // reason: a link lands at `body`, not in the prologue.
    if let Some((reg, size)) = funcs.limit_pin
        && let Some(window) = windows[0]
        && let Some(limit) = window_limit(window, size)
    {
        load_const32(&mut ops, reg, limit);
        // The pin is a block-entry invariant: the register is callee-saved, so a tail call cannot
        // clobber it and the block never rewrites it. A hot chain that loops back to this block's
        // own start may therefore re-enter *after* the setup — that is what `body_hot` is for, and
        // the difference between paying one `movz` per entry and one per iteration.
        let body_hot = ops.new_dynamic_label();
        dynasm!(ops ; .arch aarch64 ; => body_hot);
        body = body_hot;
    }
    // `EXIT_LAZY` captures on the way out, from PSTATE — so PSTATE has to *be* the guest's flags
    // everywhere in the body. Two entries can arrive with it holding something else: the prologue,
    // whose budget clamp is a host `cmp`, and a linked arrival, which inherits whatever PSTATE the
    // predecessor's compile left behind (its `w21` is materialised, PSTATE is not). One `msr` here
    // fixes both, and the self-loop's backedge — where PSTATE already holds the loop's own flags —
    // jumps past it to the `loop_entry` label below, so the ring pays nothing per round.
    let mut loop_entry = body;
    if lazy_active() {
        msr_nzcv(&mut ops, CPSR);
        let label = ops.new_dynamic_label();
        dynasm!(ops ; .arch aarch64 ; => label);
        loop_entry = label;
    }
    LOOP_ENTRY.with(|cell| *cell.borrow_mut() = (loop_entry != body).then_some(loop_entry));
    // `frame_unread` needs the set of PCs the trace may jump back to: any part start is a re-entry
    // whose instructions were all scanned, so a branch to one of them cannot observe the frame.
    let trace_entries: Vec<u32> = parts.iter().map(|part| part.start_pc).collect();
    for (part_index, part) in parts.iter().enumerate() {
        // Every part is a whole block: it charges its own instructions, keeps its own fault PC, and
        // defines its own condition labels. Only the last part owns the trace's exit.
        let block = *part;
        let last_part = part_index + 1 == parts.len();
        let fault = ops.new_dynamic_label();
        faults.push((fault, block.start_pc));
        let count = block.instruction_count;
        // A jump table has two ways in. When the budget can pay for the whole case (the dispatcher's own
        // instructions plus the case's path), the block runs as the table. Otherwise it runs as the plain
        // block, bounds branch included — exactly what the interpreter would have done — because charging
        // a case path that is then abandoned would report instructions that never executed.
        let plain = ops.new_dynamic_label();
        let passes = if dispatch.is_some() { 2 } else { 1 };
        if let Some((_, targets)) = dispatch {
            let required = count
                + targets
                    .iter()
                    .map(|target| target.charge)
                    .max()
                    .unwrap_or(0);
            // Under the doubled encoding `w22` is `2·remaining − 1`, so the threshold is doubled too
            // and `b.le` keeps meaning "remaining <= required".
            let required = if BUDGET_DOUBLED {
                2 * required - 1
            } else {
                required
            };
            load_const32(&mut ops, T16, required);
            dynasm!(ops ; .arch aarch64 ; cmp W(BUDGET), W(T16));
            dynasm!(ops ; .arch aarch64 ; b.le => plain);
        }
        // With a native division the final `b <helper>` is replaced by the division itself, so the tail
        // operation is emitted by the sequence below instead. A recognised dispatch drops the bounds
        // `BranchConditional` for the same reason: its target list replaces the branch. In a fused
        // fallthrough trace the intermediate part's `BranchConditional` is likewise emitted by the
        // part-exit sequence, together with the budget check its successor needs.
        let fused_branch = !last_part
            && matches!(block.ops.last(), Some(IrOp::BranchConditional { .. }))
            && (native_div.is_none() && dispatch.is_none());
        let emitted_ops = if native_div.is_some() || dispatch.is_some() || fused_branch {
            block.ops.len() - 1
        } else {
            block.ops.len()
        };
        for pass in 0..passes {
            if pass == 1 {
                dynasm!(ops ; .arch aarch64 ; => plain);
            }
            let take = if pass == 0 {
                emitted_ops
            } else {
                block.ops.len()
            };
            charge_budget(&mut ops, count as u32);
            // Whether PSTATE's NZCV currently equals the guest flags. `subs`/`adds` leave the guest        // flags in PSTATE verbatim (same bits, same meaning), so a `b.cond` that comes straight        // after a flag-setting ALU needs neither `capture_nzcv`'s `mrs`/`lsr`/`bfi` nor the        // `msr nzcv` — which is exactly the `subs; bne` loop shape. Anything else (a memory access,        // a plain `add`/`sub` without `S`, a logical op whose flags are computed by hand) resets it.
            let mut flags_live = false;
            // Which `push`/`pop` pairs collapse into a single slot range (see `LIST_BYPASS`).
            let fused_lists = if LIST_BYPASS {
                fused_list_pairs(&block.ops[..take], LIST_FUSE)
            } else {
                Vec::new()
            };
            let fused_push = |i: usize| fused_lists.iter().any(|&(push, _, _)| push == i);
            let fused_pop = |i: usize| {
                fused_lists
                    .iter()
                    .find(|&&(_, pop, _)| pop == i)
                    .map(|&(_, _, pc_pair)| pc_pair)
            };
            conds.clear();
            for (i, op) in block.ops.iter().enumerate().take(take) {
                // Normal translated blocks retain the instruction address for each
                // IR operation. Report that address on a data fault; a trace head
                // or block start can be an unrelated BX and mislead diagnostics.
                let fault = if uses_memory(op) {
                    let label = ops.new_dynamic_label();
                    faults.push((label, block.op_pc.get(i).copied().unwrap_or(block.start_pc)));
                    label
                } else {
                    fault
                };
                // Define condition labels that land on this operation.
                for (target, label) in &conds {
                    if *target == i {
                        dynasm!(ops ; .arch aarch64 ; => *label);
                    }
                }
                match *op {
                    IrOp::Nop => {}
                    IrOp::Alu {
                        op: alu,
                        dst,
                        a,
                        b,
                        set_flags,
                    } => emit_alu(&mut ops, alu, dst, a, b, set_flags),
                    IrOp::Mul {
                        dst,
                        a,
                        b,
                        accumulate,
                        set_flags,
                    } => {
                        let ra = cached_host(a).unwrap_or(T0);
                        let rb = cached_host(b).unwrap_or(T1);
                        let home = cached_host(dst);
                        let rd = home.unwrap_or(T0);
                        if ra == T0 {
                            ld_reg(&mut ops, T0, a);
                        }
                        if rb == T1 {
                            ld_reg(&mut ops, T1, b);
                        }
                        if let Some(acc) = accumulate {
                            let rc = cached_host(acc).unwrap_or(T2);
                            if rc == T2 {
                                ld_reg(&mut ops, T2, acc);
                            }
                            dynasm!(ops ; .arch aarch64 ; madd W(rd), W(ra), W(rb), W(rc));
                        } else {
                            dynasm!(ops ; .arch aarch64 ; mul W(rd), W(ra), W(rb));
                        }
                        if home.is_none() {
                            st_reg(&mut ops, dst, rd);
                        }
                        if set_flags {
                            nz_only_flags(&mut ops, rd);
                        }
                    }
                    IrOp::Clz { dst, src } => {
                        let rn = cached_host(src).unwrap_or(T0);
                        let home = cached_host(dst);
                        let rd = home.unwrap_or(T2);
                        if rn == T0 {
                            ld_reg(&mut ops, T0, src);
                        }
                        dynasm!(ops ; .arch aarch64 ; clz W(rd), W(rn));
                        if home.is_none() {
                            st_reg(&mut ops, dst, rd);
                        }
                    }
                    IrOp::Saturating { op, dst, a, b } => {
                        // In the encoding Rn is bits 19:16 and Rm bits 3:0, and the result is Rm ± Rn.
                        ld_reg(&mut ops, T0, b);
                        ld_reg(&mut ops, T1, a);
                        let code = match op {
                            SatOp::Add => 0u32,
                            SatOp::Sub => 1,
                            SatOp::DoubleAdd => 2,
                            SatOp::DoubleSub => 3,
                        };
                        load_const32(&mut ops, T2, code);
                        // The bridge is Rust: PSTATE is not ours while it runs, and the materialise
                        // clobbers T16, so it goes before the bridge address is loaded.
                        materialize_nzcv(&mut ops);
                        load_const64(&mut ops, T16, sat_bridge as usize as u64);
                        spill_cache(&mut ops);
                        dynasm!(ops ; .arch aarch64 ; blr x16);
                        reload_cache(&mut ops);
                        remat_limits(&mut ops, &funcs);
                        st_reg(&mut ops, dst, T0);
                        // Q is set-only: a saturation anywhere leaves it asserted.
                        let bit = 32u32;
                        dynasm!(ops ; .arch aarch64 ; lsr X(T17), X(0), #bit);
                        let q = 27u32;
                        dynasm!(ops ; .arch aarch64 ; lsl W(T17), W(T17), #q);
                        dynasm!(ops ; .arch aarch64 ; orr W(CPSR), W(CPSR), W(T17));
                    }
                    IrOp::Swap {
                        dst,
                        src,
                        address,
                        byte,
                    } => {
                        // Keep the original source when SWP exchanges a register in place.
                        // Both staging slots survive callbacks; SLOT2 is not a limit pin
                        // in blocks containing SWP. Commit Rd only after a successful store.
                        ld_reg(&mut ops, SLOT0, src);
                        emit_address(&mut ops, address, true, false, None);
                        dynasm!(ops ; .arch aarch64 ; mov W(CURSOR), W(T0));
                        emit_read_value(
                            &mut ops,
                            &funcs,
                            fault,
                            if byte { MemSize::U8 } else { MemSize::U32 },
                            false,
                            T0,
                            T0,
                            &mut cold_mem,
                        );
                        dynasm!(ops ; .arch aarch64 ; mov W(SLOT2), W(T0));
                        dynasm!(ops ; .arch aarch64 ; mov W(T0), W(CURSOR));
                        emit_write(
                            &mut ops,
                            &funcs,
                            fault,
                            if byte { MemSize::U8 } else { MemSize::U32 },
                            T0,
                            SLOT0,
                            &mut cold_mem,
                        );
                        st_reg(&mut ops, dst, SLOT2);
                    }
                    IrOp::LoadDouble {
                        rt,
                        address,
                        pre_index,
                        writeback,
                    } => {
                        // Mirrors the interpreter's order exactly: read both words, then the writeback, then
                        // the destination registers — which decides the result when they overlap.
                        // `SLOT1` is the flag stash here, so put the flags where they belong first and
                        // re-seed afterwards.
                        flush_nzcv(&mut ops);
                        emit_double_address(&mut ops, address, pre_index, writeback);
                        dynasm!(ops ; .arch aarch64 ; mov W(T0), W(CURSOR));
                        emit_read_value(
                            &mut ops,
                            &funcs,
                            fault,
                            MemSize::U32,
                            false,
                            T0,
                            T0,
                            &mut cold_mem,
                        );
                        dynasm!(ops ; .arch aarch64 ; mov W(SLOT0), W(T0));
                        load_const32(&mut ops, T17, 4);
                        dynasm!(ops ; .arch aarch64 ; add W(CURSOR), W(CURSOR), W(T17));
                        dynasm!(ops ; .arch aarch64 ; mov W(T0), W(CURSOR));
                        emit_read_value(
                            &mut ops,
                            &funcs,
                            fault,
                            MemSize::U32,
                            false,
                            T0,
                            T0,
                            &mut cold_mem,
                        );
                        dynasm!(ops ; .arch aarch64 ; mov W(SLOT1), W(T0));
                        if writeback {
                            if let Address::Register { base, .. } = address {
                                st_reg(&mut ops, base, SLOT2);
                            }
                        }
                        st_reg(&mut ops, rt, SLOT0);
                        st_reg(&mut ops, rt + 1, SLOT1);
                        seed_nzcv(&mut ops);
                    }
                    IrOp::StoreDouble {
                        rt,
                        address,
                        pre_index,
                        writeback,
                    } => {
                        // The pair is read before the address is formed, so a base that overlaps the pair
                        // still stores its original value. `SLOT1` doubles as the flag stash, hence the
                        // flush before and the re-seed after.
                        flush_nzcv(&mut ops);
                        ld_reg(&mut ops, SLOT0, rt);
                        ld_reg(&mut ops, SLOT1, rt + 1);
                        emit_double_address(&mut ops, address, pre_index, writeback);
                        dynasm!(ops ; .arch aarch64 ; mov W(T0), W(CURSOR));
                        dynasm!(ops ; .arch aarch64 ; mov W(T2), W(SLOT0));
                        emit_write(&mut ops, &funcs, fault, MemSize::U32, T0, T2, &mut cold_mem);
                        load_const32(&mut ops, T17, 4);
                        dynasm!(ops ; .arch aarch64 ; add W(CURSOR), W(CURSOR), W(T17));
                        dynasm!(ops ; .arch aarch64 ; mov W(T0), W(CURSOR));
                        dynasm!(ops ; .arch aarch64 ; mov W(T2), W(SLOT1));
                        emit_write(&mut ops, &funcs, fault, MemSize::U32, T0, T2, &mut cold_mem);
                        if writeback {
                            if let Address::Register { base, .. } = address {
                                st_reg(&mut ops, base, SLOT2);
                            }
                        }
                        seed_nzcv(&mut ops);
                    }
                    IrOp::MulHalf {
                        dst,
                        addend,
                        a,
                        b,
                        a_high,
                        b_high,
                        long,
                        set_flags,
                    } => {
                        ld_reg(&mut ops, T0, a);
                        ld_reg(&mut ops, T1, b);
                        if a_high {
                            dynasm!(ops ; .arch aarch64 ; asr W(T0), W(T0), #16);
                        } else {
                            dynasm!(ops ; .arch aarch64 ; sxth W(T0), W(T0));
                        }
                        if b_high {
                            dynasm!(ops ; .arch aarch64 ; asr W(T1), W(T1), #16);
                        } else {
                            dynasm!(ops ; .arch aarch64 ; sxth W(T1), W(T1));
                        }
                        if long {
                            dynasm!(ops ; .arch aarch64 ; smull X(T2), W(T0), W(T1));
                            ld_reg(&mut ops, T0, dst);
                            ld_reg(&mut ops, T1, dst + 1);
                            dynasm!(ops ; .arch aarch64 ; orr X(T0), X(T0), X(T1), lsl #32);
                            dynasm!(ops ; .arch aarch64 ; add X(T2), X(T2), X(T0));
                            st_reg(&mut ops, dst, T2);
                            dynasm!(ops ; .arch aarch64 ; lsr X(T1), X(T2), #32);
                            st_reg(&mut ops, dst + 1, T1);
                        } else {
                            dynasm!(ops ; .arch aarch64 ; mul W(T2), W(T0), W(T1));
                            if let Some(acc) = addend {
                                ld_reg(&mut ops, T0, acc);
                                // The product is at most 30 bits wide, so an A64 signed overflow here is
                                // exactly the accumulation overflow that sets Q. The `adds` wipes
                                // PSTATE, which is where a lazy flag write keeps its only live copy.
                                materialize_nzcv(&mut ops);
                                dynasm!(ops ; .arch aarch64 ; adds W(T2), W(T0), W(T2));
                                set_q_from_overflow(&mut ops);
                            }
                            st_reg(&mut ops, dst, T2);
                            if set_flags {
                                nz_only_flags(&mut ops, T2);
                            }
                        }
                    }
                    IrOp::MulWordHalf {
                        dst,
                        addend,
                        a,
                        b,
                        b_high,
                        set_flags,
                    } => {
                        ld_reg(&mut ops, T0, a);
                        ld_reg(&mut ops, T1, b);
                        if b_high {
                            dynasm!(ops ; .arch aarch64 ; asr W(T1), W(T1), #16);
                        } else {
                            dynasm!(ops ; .arch aarch64 ; sxth W(T1), W(T1));
                        }
                        dynasm!(ops ; .arch aarch64 ; smull X(T2), W(T0), W(T1));
                        let shift = 16u32;
                        dynasm!(ops ; .arch aarch64 ; asr X(T2), X(T2), #shift);
                        if let Some(acc) = addend {
                            ld_reg(&mut ops, T0, acc);
                            materialize_nzcv(&mut ops);
                            dynasm!(ops ; .arch aarch64 ; adds W(T2), W(T0), W(T2));
                            set_q_from_overflow(&mut ops);
                        }
                        st_reg(&mut ops, dst, T2);
                        if set_flags {
                            nz_only_flags(&mut ops, T2);
                        }
                    }
                    IrOp::MulLong {
                        lo,
                        hi,
                        a,
                        b,
                        signed,
                        accumulate,
                        set_flags,
                    } => {
                        let ra = cached_host(a).unwrap_or(T0);
                        let rb = cached_host(b).unwrap_or(T1);
                        if ra == T0 {
                            ld_reg(&mut ops, T0, a);
                        }
                        if rb == T1 {
                            ld_reg(&mut ops, T1, b);
                        }
                        if signed {
                            dynasm!(ops ; .arch aarch64 ; smull X(T0), W(ra), W(rb));
                        } else {
                            dynasm!(ops ; .arch aarch64 ; umull X(T0), W(ra), W(rb));
                        }
                        if accumulate {
                            ld_reg(&mut ops, T1, lo);
                            ld_reg(&mut ops, T2, hi);
                            dynasm!(ops ; .arch aarch64 ; orr X(T1), X(T1), X(T2), lsl #32);
                            dynasm!(ops ; .arch aarch64 ; add X(T0), X(T0), X(T1));
                        }
                        st_reg(&mut ops, lo, T0);
                        dynasm!(ops ; .arch aarch64 ; lsr X(T1), X(T0), #32);
                        st_reg(&mut ops, hi, T1);
                        if set_flags {
                            // The interpreter takes N and Z from the whole 64-bit product; C and V survive.
                            materialize_nzcv(&mut ops);
                            dynasm!(ops ; .arch aarch64 ; tst X(T0), X(T0));
                            merge_nz_flags(&mut ops);
                        }
                    }
                    IrOp::Load {
                        dst,
                        address,
                        size,
                        signed,
                        pre_index,
                        writeback,
                    } => {
                        // A constant address (folded out of PC-relative addressing) needs no bounds check
                        // when window 0 covers it whole: whether it does is known at compile time.
                        // Loading straight into the destination's home instead of `T0` was measured
                        // (§9.7): 3413.1 vs 3413.6 MIPS on the conditional ring, 4837.9 vs 4821.6 on the
                        // PC-relative ring — the one `mov` it saves is inside the noise, so the ring is
                        // not limited by instruction count and the `st_reg` stays.
                        if let (Address::Absolute(addr), Some(window)) = (address, funcs.windows[0])
                            && let Some(offset) = absolute_offset(window, addr, size)
                        {
                            // The offset is a compile-time number here, so when it is aligned and
                            // fits `imm12` the `mov` that carried it into `T17` is not needed at
                            // all: the access takes it directly (`ldr w0, [x28, #0x1040]`).
                            let direct = if MEM_SCALED_IMM12 {
                                enc_ldst_imm(size, signed, false, WINDOW, offset, T0)
                            } else {
                                None
                            };
                            if let Some(word) = direct {
                                dynasm!(ops ; .arch aarch64 ; .u32 word);
                            } else {
                                load_const32(&mut ops, T17, offset);
                                match (size, signed) {
                                    (MemSize::U8, true) => {
                                        dynasm!(ops ; .arch aarch64 ; ldrsb W(T0), [x28, X(T17)])
                                    }
                                    (MemSize::U16, true) => {
                                        dynasm!(ops ; .arch aarch64 ; ldrsh W(T0), [x28, X(T17)])
                                    }
                                    (MemSize::U8, false) => {
                                        dynasm!(ops ; .arch aarch64 ; ldrb W(T0), [x28, X(T17)])
                                    }
                                    (MemSize::U16, false) => {
                                        dynasm!(ops ; .arch aarch64 ; ldrh W(T0), [x28, X(T17)])
                                    }
                                    _ => dynasm!(ops ; .arch aarch64 ; ldr W(T0), [x28, X(T17)]),
                                }
                            }
                            st_reg(&mut ops, dst, T0);
                        } else if let Some(addr) = plain_base_reg(address, writeback) {
                            // `ldr rt, [rn]` with both ends cached: no copy into `T0`, and the
                            // loaded word lands straight in `rt`'s home.
                            let out = if MEM_HOME {
                                cached_host(dst).unwrap_or(T0)
                            } else {
                                T0
                            };
                            emit_read_value(
                                &mut ops,
                                &funcs,
                                fault,
                                size,
                                signed,
                                addr,
                                out,
                                &mut cold_mem,
                            );
                            if out == T0 {
                                st_reg(&mut ops, dst, T0);
                            }
                        } else {
                            emit_address(&mut ops, address, pre_index, writeback, Some(dst));
                            emit_read(&mut ops, &funcs, fault, size, signed, dst, &mut cold_mem);
                        }
                    }
                    IrOp::Store {
                        src,
                        address,
                        size,
                        pre_index,
                        writeback,
                    } => {
                        if let (Address::Absolute(addr), Some(window)) = (address, funcs.windows[0])
                            && let Some(offset) = absolute_offset(window, addr, size)
                        {
                            ld_reg(&mut ops, T2, src);
                            let direct = if MEM_SCALED_IMM12 {
                                enc_ldst_imm(size, false, true, WINDOW, offset, T2)
                            } else {
                                None
                            };
                            if let Some(word) = direct {
                                dynasm!(ops ; .arch aarch64 ; .u32 word);
                            } else {
                                load_const32(&mut ops, T17, offset);
                                match size {
                                    MemSize::U8 => {
                                        dynasm!(ops ; .arch aarch64 ; strb W(T2), [x28, X(T17)])
                                    }
                                    MemSize::U16 => {
                                        dynasm!(ops ; .arch aarch64 ; strh W(T2), [x28, X(T17)])
                                    }
                                    MemSize::U32 => {
                                        dynasm!(ops ; .arch aarch64 ; str W(T2), [x28, X(T17)])
                                    }
                                }
                            }
                        } else if let Some(addr) = plain_base_reg(address, writeback) {
                            // `str rt, [rn]` with both ends cached: the value is read straight off
                            // `rt`'s home, so a store costs address-check + one `str`.
                            let value = match MEM_HOME.then(|| cached_host(src)).flatten() {
                                Some(home) => home,
                                None => {
                                    ld_reg(&mut ops, T2, src);
                                    T2
                                }
                            };
                            emit_write(&mut ops, &funcs, fault, size, addr, value, &mut cold_mem);
                        } else {
                            // STR reads its source before updating the address base. When
                            // they alias, emit_address would otherwise replace the value we
                            // are about to store. SLOT0 also survives any address callback.
                            let source_aliases_writeback = writeback
                                && matches!(address, Address::Register { base, .. } if base == src);
                            if source_aliases_writeback {
                                ld_reg(&mut ops, SLOT0, src);
                            }
                            emit_address(&mut ops, address, pre_index, writeback, None);
                            // The *value* end needs no `T2` staging even when the base is not
                            // cached: `str rt,[rn]` reads `rt` straight off its home. Only a
                            // writeback base can change `src` under us, so it keeps the copy.
                            let value = if source_aliases_writeback {
                                SLOT0
                            } else if MEM_HOME && !writeback {
                                cached_host(src).unwrap_or_else(|| {
                                    ld_reg(&mut ops, T2, src);
                                    T2
                                })
                            } else {
                                ld_reg(&mut ops, T2, src);
                                T2
                            };
                            emit_write(&mut ops, &funcs, fault, size, T0, value, &mut cold_mem);
                        }
                    }
                    IrOp::LoadMultiple {
                        base: list_base,
                        regs,
                        add,
                        pre_index,
                        writeback,
                    } => {
                        if let Some(pc_pair) = fused_pop(i).filter(|_| LIST_BYPASS) {
                            // Nothing wrote the listed registers between the two, so the load would
                            // fetch back exactly the values the push stored, into exactly the slots
                            // it read them from: the whole load is dead. Under `LIST_FUSE` the push's
                            // writeback went too, so the base never moved and there is nothing left
                            // to emit.
                            //
                            // A `pop {.., pc}` is the return half of a frame: the element the pop
                            // would load for `pc` is the one the push stored from `lr`, and nothing
                            // has written `lr` since, so the target register already holds it.
                            if pc_pair {
                                ld_reg(&mut ops, T0, 14);
                                st_reg(&mut ops, 15, T0);
                            }
                            if LIST_FUSE {
                            } else if writeback {
                                writeback_lists(&mut ops, list_base, regs, add);
                            }
                        } else {
                            emit_multiple_start(&mut ops, list_base, regs, add, pre_index);
                            let miss = ops.new_dynamic_label();
                            if let Some(done) =
                                emit_lists_window(&mut ops, &funcs, regs, false, miss)
                            {
                                cold_lists.push((miss, done, fault, regs, false));
                            } else {
                                emit_lists_generic(
                                    &mut ops,
                                    &funcs,
                                    fault,
                                    regs,
                                    false,
                                    &mut cold_mem,
                                );
                            }
                            if writeback {
                                writeback_lists(&mut ops, list_base, regs, add);
                            }
                        }
                    }
                    IrOp::StoreMultiple {
                        base: list_base,
                        regs,
                        add,
                        pre_index,
                        writeback,
                    } => {
                        // `LIST_FUSE_STORES`: the matching pop reads nothing back, so the stores have
                        // no reader at all -- see the constant's comment. Nothing is emitted for the
                        // push either, which also makes the pair's base change zero by construction.
                        //
                        // Deferring them is only sound when *every* path to the epilogue has executed
                        // the push: one part (so no predecessor's budget exit can jump straight there),
                        // no dispatch table (its bounds branch leaves before the body), nothing before
                        // the pair that can leave or fault, and nothing after it that can read the
                        // frame or change what it holds.
                        let pair_pop = fused_lists
                            .iter()
                            .find(|&&(push, _, _)| push == i)
                            .map(|&(_, pop, _)| pop);
                        let mut elided = LIST_FUSE_STORES
                            && LIST_FUSE
                            && part_index == 0
                            && dispatch.is_none()
                            && pending_frame.is_none_or(|pending| pending == (list_base, regs))
                            && !add
                            && pre_index
                            && LIST_BYPASS
                            && pair_pop.is_some_and(|pop| {
                                no_exit_before(
                                    &block.ops[..i],
                                    list_base,
                                    regs,
                                    block.start_pc,
                                    block.next_pc,
                                ) && frame_unread(
                                    &block.ops[pop + 1..take],
                                    list_base,
                                    regs,
                                    &trace_entries,
                                ) && parts[1..].iter().all(|part| {
                                    frame_unread(&part.ops[..], list_base, regs, &trace_entries)
                                })
                            });
                        if elided && LIST_FUSE_STORES_CHECK {
                            // Deferring moves a store-side fault from the `push` to the block's exit,
                            // after instructions the interpreter never reached would have run. Take
                            // the trade only where it cannot bite: the frame's whole span inside a
                            // fastmem window is mapped host memory, so its stores cannot fault. The
                            // check is `emit_lists_window`'s, on the frame `emit_multiple_start`
                            // addresses; a miss falls back to the per-element callback path, which
                            // faults at this `push` with the state intact.
                            match lists_window_candidate(&funcs, regs) {
                                Some((window, tail)) => {
                                    emit_multiple_start(&mut ops, list_base, regs, add, pre_index);
                                    let miss = ops.new_dynamic_label();
                                    let done = ops.new_dynamic_label();
                                    emit_lists_window_check(&mut ops, window, tail, miss);
                                    // The span check's `sub`/`cmp` own PSTATE; hand it back.
                                    sync_pstate(&mut ops, false);
                                    deferred_lists.push((miss, done, fault, list_base, regs));
                                    dynasm!(ops ; .arch aarch64 ; => done);
                                }
                                // No window at all (a callback-only memory): nothing to prove, so
                                // nothing to defer.
                                None => elided = false,
                            }
                        }
                        if elided {
                            // The stores move to the block's exit rather than vanishing: the frame
                            // bytes are observable (`tests::jit`'s `digest` hashes them), so they
                            // must be in memory by the time anything outside this block can look.
                            pending_frame = pending_frame.or(Some((list_base, regs)));
                            pending_frame_pc = pending_frame_pc.or(Some(block.start_pc));
                        }
                        if !elided {
                            emit_multiple_start(&mut ops, list_base, regs, add, pre_index);
                            let miss = ops.new_dynamic_label();
                            if let Some(done) =
                                emit_lists_window(&mut ops, &funcs, regs, true, miss)
                            {
                                cold_lists.push((miss, done, fault, regs, true));
                            } else {
                                emit_lists_generic(
                                    &mut ops,
                                    &funcs,
                                    fault,
                                    regs,
                                    true,
                                    &mut cold_mem,
                                );
                            }
                            // Under `LIST_FUSE` the matching pop no longer moves the base, so this
                            // decrement would go un-undoed: the pair's net base change is zero.
                            if writeback && !(LIST_FUSE && fused_push(i)) {
                                writeback_lists(&mut ops, list_base, regs, add);
                            }
                        }
                    }
                    IrOp::Cond { cond, skip } => {
                        let label = ops.new_dynamic_label();
                        conds.push((i + 1 + usize::from(skip), label));
                        // Under lazy flags this is already what PSTATE holds, so the `msr` drops out.
                        sync_pstate(&mut ops, flags_live);
                        branch_cond(&mut ops, inverse_cond(cond), label);
                        // The ops between here and `label` sit on one side of the branch only, so the
                        // walk cannot say whether `w21` is current after it.
                        mark_stale();
                    }
                    IrOp::Jump { target } => match target {
                        Value::Imm(pc) => {
                            emit_chain_to(&mut ops, epilogue, body, pc, thumb, entry_pc, &mut slots)
                        }
                        _ => {
                            emit_value(&mut ops, T0, target);
                            // ALU writes to PC preserve the current ISA. Thumb
                            // targets may have bit 1 set (e.g. halfword switch
                            // tables); ARM targets require word alignment.
                            clear_low(&mut ops, T0, if thumb { 1 } else { 2 });
                            // [`EXIT_LAZY`]: the word leaves the block through `ArmState`, and the
                            // guest's flags are still in PSTATE here, so the capture is exactly this.
                            materialize_nzcv(&mut ops);
                            dynasm!(ops ; .arch aarch64 ; b => epilogue);
                        }
                    },
                    IrOp::BranchConditional { cond, target } => {
                        let taken = ops.new_dynamic_label();
                        // Under lazy flags this is already what PSTATE holds, so the `msr` drops out.
                        sync_pstate(&mut ops, flags_live);
                        if cond == 14 {
                            dynasm!(ops ; .arch aarch64 ; b => taken);
                        } else if cond < 14 {
                            branch_cond(&mut ops, cond, taken);
                        }
                        emit_chain_to(
                            &mut ops,
                            epilogue,
                            body,
                            block.next_pc,
                            thumb,
                            entry_pc,
                            &mut slots,
                        );
                        dynasm!(ops ; .arch aarch64 ; => taken);
                        // The fallthrough edge above may have captured, but this edge's path never ran
                        // that code: from here the walk has to assume the word is stale again.
                        mark_stale();
                        match target {
                            Value::Imm(pc) => emit_chain_to(
                                &mut ops, epilogue, body, pc, thumb, entry_pc, &mut slots,
                            ),
                            _ => {
                                emit_value(&mut ops, T0, target);
                                if thumb {
                                    clear_low(&mut ops, T0, 1);
                                } else {
                                    clear_low(&mut ops, T0, 2);
                                }
                                materialize_nzcv(&mut ops);
                                dynasm!(ops ; .arch aarch64 ; b => epilogue);
                            }
                        }
                    }
                    IrOp::JumpExchange { target } => {
                        emit_value(&mut ops, T0, target);
                        if EXCHANGE_T_BIT_BFI {
                            // CPSR bit 5 is the guest T bit and the target's bit 0 carries it, so one `bfi`                    // replaces `ubfx`+`lsl`+`movz #0x20`+`bic`+`orr`.
                            dynasm!(ops ;
 .arch aarch64 ;
 bfi W(CPSR), W(T0), #5, #1);
                        } else {
                            dynasm!(ops ; .arch aarch64 ; ubfx W(T16), W(T0), #0, #1);
                            dynasm!(ops ; .arch aarch64 ; lsl W(T16), W(T16), #5);
                            load_const32(&mut ops, T17, 0x20);
                            dynasm!(ops ; .arch aarch64 ; bic W(CPSR), W(CPSR), W(T17));
                            dynasm!(ops ; .arch aarch64 ; orr W(CPSR), W(CPSR), W(T16));
                        }
                        // The inline cache, if the driver has already resolved this exchange: both halves
                        // have to match, since a slot holding an ARM body must not be entered with the
                        // Thumb bit set (the bodies of ARM and Thumb blocks are not interchangeable).
                        // [`EXCHANGE_PACK`] folds that into one compare, against the *raw* target whose
                        // bit 0 is the T bit, and pushes `clear_low` onto the miss path.
                        if !exchange_ptr.is_null() {
                            let miss = ops.new_dynamic_label();
                            let target_off = ExchangeSlot::target_off();
                            // The two-compare reference masks the target before comparing, exactly as it
                            // did before [`EXCHANGE_PACK`] existed.
                            if !EXCHANGE_PACK {
                                clear_low(&mut ops, T0, 1);
                            }
                            // Leaving through a link slot lands in another block's `body`, which reads
                            // the flags out of `w21`: the word has to be current before the compares
                            // below hand PSTATE over to the host. materialize_nzcv clobbers T16, so
                            // it runs before the slot address is loaded.
                            materialize_nzcv(&mut ops);
                            load_const64(&mut ops, T16, exchange_ptr as u64);
                            if EXCHANGE_PACK {
                                let tag_off = ExchangeSlot::tag_off();
                                dynasm!(ops ; .arch aarch64 ; ldr w2, [x16, #tag_off] ; cmp w0, w2 ; b.ne => miss);
                            } else {
                                let pc_off = ExchangeSlot::pc_off();
                                let thumb_off = ExchangeSlot::thumb_off();
                                dynasm!(ops ; .arch aarch64 ; ldr w17, [x16, #pc_off] ; cmp w0, w17 ; b.ne => miss);
                                dynasm!(ops ; .arch aarch64 ; ldr w17, [x16, #thumb_off]);
                                dynasm!(ops ; .arch aarch64 ; ubfx w2, w21, #5, #1 ; cmp w2, w17 ; b.ne => miss);
                            }
                            // The target charges its own instruction count, so the budget has to still be
                            // positive before entering it; otherwise fall through and let the driver stop.
                            if BUDGET_DOUBLED {
                                // `remaining <= 0` is the sign of the odd `2·remaining − 1`.
                                dynasm!(ops ; .arch aarch64 ; tbnz w22, #31, => miss);
                            } else {
                                dynasm!(ops ; .arch aarch64 ; cmp w22, w27 ; b.le => miss);
                            }
                            // An empty slot has a zero tag, which is also the valid key
                            // for ARM guest address zero. A tag match alone must never
                            // branch through its still-null native body pointer.
                            dynasm!(ops ; .arch aarch64 ; ldr x17, [x16, #target_off] ; cbz x17, => miss ; br x17);
                            dynasm!(ops ; .arch aarch64 ; => miss);
                            if EXCHANGE_PACK {
                                // Only the miss path hands the pc to the driver, so the masking that used
                                // to precede the compare now costs nothing on a hit.
                                clear_low(&mut ops, T0, 1);
                            }
                        } else {
                            clear_low(&mut ops, T0, 1);
                        }
                        dynasm!(ops ; .arch aarch64 ; b => epilogue);
                    }
                    IrOp::Swi { imm } | IrOp::Breakpoint { imm } => {
                        let exc_off = EXC_OFF as u32;
                        let marker = (1u32 << 31)
                            | (u32::from(matches!(op, IrOp::Breakpoint { .. })) << 30)
                            | (imm & 0x00FF_FFFF);
                        load_const32(&mut ops, T0, marker);
                        dynasm!(ops ; .arch aarch64 ; str W(T0), [x19, #exc_off]);
                        load_const32(&mut ops, T0, block.terminal_pc);
                        materialize_nzcv(&mut ops);
                        dynasm!(ops ; .arch aarch64 ; b => epilogue);
                    }
                    IrOp::ReadStatus { dst, spsr } => {
                        let spsr_off = SPSR_OFF as u32;
                        if spsr {
                            dynasm!(ops ; .arch aarch64 ; ldr W(T0), [x19, #spsr_off]);
                        } else {
                            // `MRS` hands the guest the word, so a lazy write has to land first.
                            materialize_nzcv(&mut ops);
                            flush_nzcv(&mut ops);
                            dynasm!(ops ; .arch aarch64 ; mov W(T0), W(CPSR));
                        }
                        st_reg(&mut ops, dst, T0);
                    }
                    // `bits = (target & !mask) | (value & mask)`: a merge, not an assignment. `bic` clears
                    // exactly the masked field. The CPSR half lives in `w21`, which is the block's
                    // authoritative copy and gets materialised into the state at the epilogue — so an MSR
                    // that writes the flags is seen by anything after it in the block and by every block
                    // that follows.
                    IrOp::WriteStatus { src, mask, spsr } => {
                        // The CPSR half is a merge into `w21`, so its flag bits have to be current
                        // before the merge and re-seeded into the stash afterwards.
                        if !spsr {
                            materialize_nzcv(&mut ops);
                            flush_nzcv(&mut ops);
                        }
                        emit_value(&mut ops, T0, src);
                        load_const32(&mut ops, T16, mask);
                        dynasm!(ops ; .arch aarch64 ; and W(T0), W(T0), W(T16));
                        if spsr {
                            let spsr_off = SPSR_OFF as u32;
                            dynasm!(ops ; .arch aarch64 ; ldr W(T2), [x19, #spsr_off]);
                            dynasm!(ops ; .arch aarch64 ; bic W(T2), W(T2), W(T16));
                            dynasm!(ops ; .arch aarch64 ; orr W(T2), W(T2), W(T0));
                            dynasm!(ops ; .arch aarch64 ; str W(T2), [x19, #spsr_off]);
                        } else {
                            dynasm!(ops ; .arch aarch64 ; bic W(CPSR), W(CPSR), W(T16));
                            dynasm!(ops ; .arch aarch64 ; orr W(CPSR), W(CPSR), W(T0));
                            seed_nzcv(&mut ops);
                        }
                    }
                    _ => unreachable!("is_supported admitted an unimplemented operation"),
                }
                // Only a non-logical flag-setting ALU leaves PSTATE holding the guest flags; every other
                // operation either clobbers them or computes them into `w21` by hand.
                flags_live =
                    matches!(*op, IrOp::Alu { op, set_flags: true, .. } if !op.is_logical());
            }
            for (target, label) in &conds {
                if *target >= take {
                    dynasm!(ops ; .arch aarch64 ; => *label);
                    // A `Cond` label is a join: the skipped side carries the pre-`Cond` state and the
                    // fallthrough side the post-`Cond` one, so neither can be believed afterwards.
                    mark_stale();
                }
            }
            if !last_part {
                // A fused trace falls straight into the next part instead of leaving through a link. The
                // budget test sits on the hot path as `cmp` + `b.gt` (two instructions, no indirect branch);
                // only the exhaust path pays for materialising the PC, which is the successor — the same PC
                // an unfused chain exit would have reported.
                // A conditional tail is the fallthrough trace's shape: "taken" leaves for its own target,
                // "not taken" *is* the successor, so the successor's code comes right here. The taken side is
                // emitted behind an inverted `b.cond`, which keeps the not-taken path down to
                // `msr nzcv; b.!cond; cmp; b.gt` and lets the next part begin with no extra jump.
                if fused_branch {
                    if let Some(IrOp::BranchConditional { cond, target }) = block.ops.last() {
                        // Tried (and reverted): moving this taken side's chain exit out of line like
                        // the part exits above. None of the benches produce a fallthrough trace in a
                        // hot loop, so the change read flat on every shape (call loop 4125 -> 4123,
                        // jump-through fused 4832 -> 4796) and could not be told apart from layout
                        // noise; unmeasured code in a hot path is not worth keeping.
                        let skip = ops.new_dynamic_label();
                        // Under lazy flags this is already what PSTATE holds, so the `msr` drops out.
                        sync_pstate(&mut ops, flags_live);
                        // The caller only fuses `cond < 14`; an always-taken tail has no fallthrough to land on.
                        branch_cond(&mut ops, inverse_cond(*cond), skip);
                        match target {
                            Value::Imm(pc) => emit_chain_to(
                                &mut ops, epilogue, body, *pc, thumb, entry_pc, &mut slots,
                            ),
                            _ => {
                                emit_value(&mut ops, T0, *target);
                                if thumb {
                                    clear_low(&mut ops, T0, 1);
                                } else {
                                    clear_low(&mut ops, T0, 2);
                                }
                                materialize_nzcv(&mut ops);
                                dynasm!(ops ;
 .arch aarch64 ;
 b => epilogue);
                            }
                        }
                        dynasm!(ops ;
 .arch aarch64 ;
 => skip);
                        // Same join reason as `Cond`: the skipped ops' flag writes belong to the other
                        // side only.
                        mark_stale();
                    }
                }
                // Out of line: the hot path is the not-taken test and the next part is emitted
                // right here, with no jump over a five-word exit stub.
                let spent = ops.new_dynamic_label();
                budget_gone(&mut ops, spent);
                cold_exits.push((spent, parts[part_index + 1].start_pc, nzcv_stale()));
                continue;
            }
            if pass == 1 {
                // The plain path: the whole block, bounds branch included, then the ordinary sequential exit.
                emit_chain_to(
                    &mut ops,
                    epilogue,
                    body,
                    block.next_pc,
                    thumb,
                    entry_pc,
                    &mut slots,
                );
                continue;
            }
            if let Some((index, targets)) = dispatch {
                emit_dispatch(
                    &mut ops,
                    epilogue,
                    body,
                    block.next_pc,
                    index,
                    targets,
                    thumb,
                    entry_pc,
                    &mut slots,
                );
            } else if let Some((helper, charge)) = native_div {
                // A zero divisor takes the original static call: same target and same link site as the
                // `b <helper>` it replaces, so the guest sees the software helper exactly as before.
                // The quotient path is ABI-level (r1..r3 may differ from the helper), and is charged as
                // `x64_div_charge` instructions instead of compiling the helper out in full.
                let software = ops.new_dynamic_label();
                ld_reg(&mut ops, T0, 0);
                ld_reg(&mut ops, T1, 1);
                dynasm!(ops ; .arch aarch64 ; cbz W(T1), => software);
                dynasm!(ops ; .arch aarch64 ; udiv W(T0), W(T0), W(T1));
                st_reg(&mut ops, 0, T0);
                charge_budget(&mut ops, charge);
                emit_chain_to(
                    &mut ops,
                    epilogue,
                    body,
                    block.next_pc,
                    thumb,
                    entry_pc,
                    &mut slots,
                );
                dynasm!(ops ; .arch aarch64 ; => software);
                emit_chain_to(
                    &mut ops, epilogue, body, helper, thumb, entry_pc, &mut slots,
                );
            } else {
                // Sequential exit: a block that ran out of instructions without a terminator (the translation
                // limit, or a conditional whose label sits past the tail) falls through here.
                emit_chain_to(
                    &mut ops,
                    epilogue,
                    body,
                    block.next_pc,
                    thumb,
                    entry_pc,
                    &mut slots,
                );
            }
        }
    }
    for (label, pc, stale) in cold_exits {
        dynasm!(ops ; .arch aarch64 ; => label);
        // The budget test below the body is flag-free (`tbnz`, and `charge_budget` is a plain `sub`
        // because laziness requires `BUDGET_DOUBLED`), so in a lazy block PSTATE holds the guest's
        // flags on this pad whether this is the first pass or the tenth. The `stale` fall-back is
        // for the eager compile, where the walk's state is the accurate one.
        if lazy_active() || stale {
            capture_nzcv(&mut ops);
        }
        load_const32(&mut ops, T0, pc);
        dynasm!(ops ; .arch aarch64 ; b => epilogue);
    }
    for (label, pc) in faults {
        dynasm!(ops ; .arch aarch64 ; => label);
        // Unlike the budget pads, this one is reached after the host has taken PSTATE over (the
        // bounds `cmp`, or a Rust callback), so the word is already current and must not be recaptured.
        load_const32(&mut ops, T0, pc);
        dynasm!(ops ; .arch aarch64 ; b => epilogue);
    }
    let epilogue_off = ops.offset().0;
    let epilogue_real = ops.new_dynamic_label();
    dynasm!(ops ; .arch aarch64 ; => epilogue);
    // `LIST_FUSE_STORES`' deferred frame lands here, on the way out and before anything leaves the
    // block. A pending exception means this exit is already reporting a fault at its own PC, and the
    // `push` that would have written the frame is the instruction that faulted, so the bytes stay
    // untouched -- which is what the interpreter would leave behind too.
    if let Some((base, regs)) = pending_frame {
        let skip = ops.new_dynamic_label();
        let flush_fault = ops.new_dynamic_label();
        flush_fault_stub = Some(flush_fault);
        let exc_off = EXC_OFF as u32;
        dynasm!(ops ; .arch aarch64 ; ldr W(T16), [x19, #exc_off]);
        dynasm!(ops ; .arch aarch64 ; cbnz W(T16), => skip);
        let count = 4 * regs.count_ones();
        if let Some(host) = cached_host(base) {
            add_sub_imm(&mut ops, CURSOR, host, count, true);
        } else {
            ld_reg(&mut ops, T0, base);
            add_sub_imm(&mut ops, CURSOR, T0, count, true);
        }
        let miss = ops.new_dynamic_label();
        if let Some(done) = emit_lists_window(&mut ops, &funcs, regs, true, miss) {
            cold_lists.push((miss, done, flush_fault, regs, true));
        } else {
            emit_lists_generic(&mut ops, &funcs, flush_fault, regs, true, &mut cold_mem);
        }
        dynasm!(ops ; .arch aarch64 ; => skip);
    }
    dynasm!(ops ; .arch aarch64 ; => epilogue_real);
    // Every exit — a link slot that still points here, a fault landing, a straight return — reaches
    // `ArmState` through this one store of the cached registers.
    spill_cache(&mut ops);
    if BUDGET_DOUBLED {
        // Back to a plain instruction count. `asr` keeps a negative remainder negative, so the
        // number the driver reads is the same one the `cmp`/`b.le` encoding would have left.
        add_sub_imm(&mut ops, BUDGET, BUDGET, 1, false);
        dynasm!(ops ; .arch aarch64 ; asr W(BUDGET), W(BUDGET), #1);
    }
    dynasm!(ops ; .arch aarch64 ; str W(BUDGET), [x19, #budget_off]);
    // Every exit that could arrive with `w21` behind has already captured on its own edge or pad;
    // there is deliberately no capture *here*, because this landing is shared with the ones that
    // arrive after a host compare took PSTATE over (fault pads, link-slot misses), where a capture
    // would write the compare's NZCV into the word.
    flush_nzcv(&mut ops);
    dynasm!(ops ; .arch aarch64 ; str W(CPSR), [x19, #cpsr_off]);
    dynasm!(ops ;
 .arch aarch64 ;
 ldp x29, x30, [sp, #80]);
    dynasm!(ops ; .arch aarch64 ; ldp x27, x28, [sp, #64]);
    dynasm!(ops ; .arch aarch64 ; ldp x25, x26, [sp, #48]);
    dynasm!(ops ; .arch aarch64 ; ldp x23, x24, [sp, #32]);
    dynasm!(ops ; .arch aarch64 ; ldp x21, x22, [sp, #16]);
    dynasm!(ops ;
 .arch aarch64 ;
 ldp x19, x20, [sp], #112);
    dynasm!(ops ; .arch aarch64 ; ret);
    // Everything past this `ret` is out of line, reached only from paths that already materialised
    // the flags before they branched away. `PSTATE` in those chunks is the bounds compare's, not the
    // guest's, so lazy emission is off for them: a stray `capture_nzcv` here would write the wrong
    // flags into `w21`.
    LAZY_ACTIVE.with(|cell| cell.set(false));
    clear_nzcv_stale();
    // The deferred `push`'s fallback: the frame is not inside any window, so nothing could prove the
    // stores safe and they run through the callbacks here. The base update comes *first* and is undone
    // only on the way back out: the interpreter finishes an `STM` -- writeback included -- before the
    // fault is reported, and the folded `pop` behind this pair still expects the base nothing moved.
    for (miss, done, fault, base, regs) in deferred_lists {
        dynasm!(ops ; .arch aarch64 ; => miss);
        let n = 4 * regs.count_ones();
        ld_reg(&mut ops, T0, base);
        add_const(&mut ops, T0, T0, n, true);
        st_reg(&mut ops, base, T0);
        emit_lists_generic(&mut ops, &funcs, fault, regs, true, &mut cold_mem);
        ld_reg(&mut ops, T0, base);
        add_const(&mut ops, T0, T0, n, false);
        st_reg(&mut ops, base, T0);
        dynasm!(ops ; .arch aarch64 ; b => done);
    }
    // The deferred frame's store could fault (the `push` it replaces is what would have faulted in
    // the interpreter), so its landing reports the part's own PC and then joins the real epilogue.
    if let Some(stub) = flush_fault_stub {
        dynasm!(ops ; .arch aarch64 ; => stub);
        let pc = pending_frame_pc
            .or_else(|| parts.last().map(|part| part.start_pc))
            .unwrap_or(entry_pc);
        load_const32(&mut ops, T0, pc);
        dynasm!(ops ; .arch aarch64 ; b => epilogue_real);
    }
    // The `LDM`/`STM` per-element fall-backs (`cold_lists`): only a span check that found no window
    // branches here, and each one branches back into the body at its own `done`.
    for (miss, done, fault, regs, store) in cold_lists {
        dynasm!(ops ; .arch aarch64 ; => miss);
        emit_lists_generic(&mut ops, &funcs, fault, regs, store, &mut cold_mem);
        dynasm!(ops ; .arch aarch64 ; b => done);
    }
    // The inlined accesses' fall-backs, also after `ret`; `flush_cold` drains everything, including
    // any chunk pushed by the list fall-backs above.
    flush_cold(&mut ops, &funcs, &mut cold_mem);
    // Pad the tail — which `ret` just made unreachable — so the *next* block's prologue starts on a    // 16-byte boundary. Every block is one buffer appended to a page-aligned arena, so the offset    // here is the absolute alignment modulo 16. Measured: without it, a four-instruction Thumb    // loop's reading moves 3219 → 4152 MIPS purely from where its body lands.
    if ALIGN_BLOCKS > 4 {
        let here = ops.offset().0;
        let align = ALIGN_BLOCKS as usize;
        let pad = (align - here % align) % align;
        for _ in 0..pad / 4 {
            dynasm!(ops ;
 .arch aarch64 ;
 nop);
        }
    }
    let code = ops.finalize().ok()?;
    let len = code.len();
    let commit = arena.commit(&code)?;
    debug_assert_eq!(commit, base);
    // The code page's base is only known now: every slot starts out as "unlinked", i.e. pointing at
    // this block's own epilogue, so an unpatched site returns to the driver exactly like a plain exit.
    let epilogue_addr = base as u64 + epilogue_off as u64;
    for slot in &mut slots {
        slot.stub = epilogue_addr;
        slot.target.store(epilogue_addr, Ordering::Relaxed);
    }
    // `RYN_BLOCK_STATS=1` prints one line per compiled block: guest instructions, host instructions,
    // and how those split into prologue, body and epilogue. It is the only way left to see emitted
    // code sizes (`dump_words` was deleted); `docs/AARCH64.md` §9.6 is the ledger it produced.
    if std::env::var("RYN_BLOCK_STATS").is_ok() {
        // The first IR op is the cheapest way to tell *which* block this is when several programs
        // share a start pc (every bench ring does).
        let first: String = format!("{:?}", parts[0].ops.first())
            .chars()
            .take(44)
            .collect();
        let mrs = code
            .chunks(4)
            .filter(|c| {
                let mut w = [0u8; 4];
                w.copy_from_slice(c);
                (u32::from_le_bytes(w) & 0xFFFF_FFE0) == 0xD53B_4200
            })
            .count();
        println!(
            "STAT pc={entry_pc:08x} guest={} host={} pro={} body={} epi={} parts={} mem={} lazy={} caps={} mrs={mrs} first={first}",
            block.instruction_count,
            len / 4,
            body_off / 4,
            (epilogue_off - body_off) / 4,
            (len - epilogue_off) / 4,
            parts.len(),
            needs_memory,
            block_lazy,
            CAPTURES.with(|cell| cell.get()),
        );
    }
    if std::env::var("RYN_BLOCK_WORDS").is_ok() {
        for (i, chunk) in code.chunks(4).enumerate() {
            let mut word = [0u8; 4];
            word.copy_from_slice(chunk);
            println!("W {i:04} {:08x}", u32::from_le_bytes(word));
        }
    }
    Some(JitBlock {
        len,
        entry: unsafe { std::mem::transmute(base as *const u8) },
        body: (base + body_off) as *const u8,
        start_pc: entry_pc,
        thumb,
        needs_memory,
        count: block.instruction_count,
        slots: slots.into_boxed_slice(),
        exchange,
    })
}

fn check_fault(ops: &mut Asm, fault: dynasmrt::DynamicLabel) {
    let fault_off = FAULT_OFF as u32;
    dynasm!(ops ; .arch aarch64 ; ldr W(T16), [x19, #fault_off]);
    dynasm!(ops ; .arch aarch64 ; cbnz W(T16), => fault);
}

fn window_bytes(size: MemSize) -> usize {
    match size {
        MemSize::U8 => 1,
        MemSize::U16 => 2,
        MemSize::U32 => 4,
    }
}

/// The largest in-window offset that still leaves room for one `size` access.
fn window_limit(window: FastWindow, size: MemSize) -> Option<u32> {
    let limit = window.len.checked_sub(window_bytes(size))?;
    u32::try_from(limit).ok()
}

/// The offset of a compile-time constant address, if window 0 covers it whole.
fn absolute_offset(window: FastWindow, addr: u32, size: MemSize) -> Option<u32> {
    let offset = addr.checked_sub(window.base)? as usize;
    (offset.checked_add(window_bytes(size))? <= window.len && offset <= u32::MAX as usize)
        .then(|| offset as u32)
}

/// Encodes a load/store with an unsigned scaled offset: `size 111 V=0 001 opc imm12 Rn Rt`.
///
/// `opc` is `00` for a store, `01` for a zero-extending load and `10` for a 32-bit sign-extending
/// load, which is the whole reason this is written out by hand: the four extension shapes of one
/// size otherwise need four different dynasm mnemonics, and the offset comes from the window at
/// compile time. `None` when the offset is unaligned for the access width or does not fit `imm12`
/// (`4095 × width` bytes); the caller then falls back to `load_const32` + the register form.
fn enc_ldst_imm(
    size: MemSize,
    signed: bool,
    store: bool,
    base: u8,
    offset: u32,
    rt: u8,
) -> Option<u32> {
    if signed && !store && size == MemSize::U32 {
        return None;
    }
    let scale = u32::try_from(window_bytes(size)).ok()?;
    if offset % scale != 0 {
        return None;
    }
    let imm12 = offset / scale;
    if imm12 >= 4096 {
        return None;
    }
    let size_bits = match size {
        MemSize::U8 => 0u32,
        MemSize::U16 => 1,
        MemSize::U32 => 2,
    };
    let opc = if store {
        0
    } else if signed {
        2
    } else {
        1
    };
    Some(
        (size_bits << 30)
            | (0b111 << 27)
            | (0b001 << 24)
            | (opc << 22)
            | (imm12 << 10)
            | (u32::from(base) << 5)
            | u32::from(rt),
    )
}

/// The host register holding window `index`'s base: windows 0 and 1 are pinned in [`WINDOW`] and
/// [`WINDOW1`], the rest are materialised into `T16` at the hit site.
fn window_base(ops: &mut Asm, index: usize, ptr: *mut u8) -> u8 {
    if index == 0 {
        WINDOW
    } else if index == 1 && SECOND_WINDOW {
        WINDOW1
    } else {
        load_const64(ops, T16, ptr as u64);
        T16
    }
}

/// The callback path of a read: address in `T0`, result lands in `T0` (with the extension applied).
fn call_read(
    ops: &mut Asm,
    funcs: &MemFuncs,
    fault: dynasmrt::DynamicLabel,
    size: MemSize,
    signed: bool,
) {
    dynasm!(ops ; .arch aarch64 ; mov W(T1), W(T0));
    dynasm!(ops ; .arch aarch64 ; mov x0, x20);
    // The callback is Rust: the guest flags must be in w21 before PSTATE stops being ours, and
    // the materialise clobbers T16, so it runs before the callback address is loaded.
    materialize_nzcv(ops);
    load_const64(ops, T16, funcs.read[size as usize] as u64);
    spill_cache(ops);
    dynasm!(ops ; .arch aarch64 ; blr x16);
    reload_cache(ops);
    check_fault(ops, fault);
    match (size, signed) {
        (MemSize::U8, true) => dynasm!(ops ; .arch aarch64 ; sxtb W(T0), W(T0)),
        (MemSize::U16, true) => dynasm!(ops ; .arch aarch64 ; sxth W(T0), W(T0)),
        (MemSize::U8, false) => dynasm!(ops ; .arch aarch64 ; uxtb W(T0), W(T0)),
        (MemSize::U16, false) => dynasm!(ops ; .arch aarch64 ; uxth W(T0), W(T0)),
        _ => {}
    }
    remat_limits(ops, funcs);
}

/// Reads one value from the address in `T0`, leaving it in `T0`, inlined when a window covers it.
///
/// Shape: one `cmp`/`b.ls` per window (unsigned "offset <= limit", where wrapping makes a below-base
/// address a huge offset), then the callback as the fall-back; the hit paths sit after it and jump
/// back to a shared `done`. A window hit cannot fault — that is the host's promise — so the fault
/// check stays on the callback path only.
fn emit_read_value(
    ops: &mut Asm,
    funcs: &MemFuncs,
    fault: dynasmrt::DynamicLabel,
    size: MemSize,
    signed: bool,
    addr: u8,
    out: u8,
    cold: &mut Vec<ColdMem>,
) {
    if FASTMEM_COLD_OUTL {
        return emit_read_value_outl(ops, funcs, fault, size, signed, addr, out, cold);
    }
    let mut hits: Vec<(dynasmrt::DynamicLabel, u8, usize, *mut u8)> = Vec::new();
    for (index, window) in funcs.windows.iter().enumerate() {
        let Some(window) = *window else { continue };
        let Some(limit) = window_limit(window, size) else {
            continue;
        };
        // A zero-based window needs no subtraction: the address *is* the offset.
        let offset = if window.base == 0 {
            addr
        } else {
            load_const32(ops, T17, window.base);
            dynasm!(ops ; .arch aarch64 ; sub W(T17), W(addr), W(T17));
            T17
        };
        window_check(ops, funcs, index, size, offset, limit);
        let hit = ops.new_dynamic_label();
        dynasm!(ops ;
 .arch aarch64 ;
 b.ls => hit);
        hits.push((hit, offset, index, window.ptr));
    }
    if hits.is_empty() {
        return call_read(ops, funcs, fault, size, signed);
    }
    let done = ops.new_dynamic_label();
    if addr != T0 {
        dynasm!(ops ; .arch aarch64 ; mov W(T0), W(addr));
    }
    call_read(ops, funcs, fault, size, signed);
    if out != T0 {
        dynasm!(ops ; .arch aarch64 ; mov W(out), W(T0));
    }
    dynasm!(ops ;
 .arch aarch64 ;
 b => done);
    for (hit, offset, index, ptr) in hits {
        dynasm!(ops ;
 .arch aarch64 ;
 => hit);
        read_hit(ops, size, signed, index, ptr, offset, out);
        dynasm!(ops ;
 .arch aarch64 ;
 b => done);
    }
    dynasm!(ops ;
 .arch aarch64 ;
 => done);
}
/// A fall-back that has been moved out of line: the inlined check branches here on a miss, the
/// chunk is emitted after the block's `ret`, and it branches back into the body at its own `done`.
struct ColdMem {
    miss: dynasmrt::DynamicLabel,
    done: dynasmrt::DynamicLabel,
    fault: dynasmrt::DynamicLabel,
    kind: ColdKind,
    /// The register the guest address lives in — `T0` normally, or a cached guest register's home
    /// when [`MEM_HOME`] let the access skip the copy into `T0`.
    addr: u8,
    /// Where the value is: the load result's destination for a read, the store's source for a write.
    value: u8,
}

/// What the out-of-line chunk has to redo once the window check failed.
enum ColdKind {
    Read(MemSize, bool),
    Write(MemSize),
}

/// The inlined hit of a window: one load off the access's offset register.
fn read_hit(
    ops: &mut Asm,
    size: MemSize,
    signed: bool,
    index: usize,
    ptr: *mut u8,
    offset: u8,
    out: u8,
) {
    let base = window_base(ops, index, ptr);
    match (size, signed) {
        (MemSize::U8, true) => dynasm!(ops ; .arch aarch64 ; ldrsb W(out), [X(base), X(offset)]),
        (MemSize::U16, true) => dynasm!(ops ; .arch aarch64 ; ldrsh W(out), [X(base), X(offset)]),
        (MemSize::U8, false) => dynasm!(ops ; .arch aarch64 ; ldrb W(out), [X(base), X(offset)]),
        (MemSize::U16, false) => dynasm!(ops ; .arch aarch64 ; ldrh W(out), [X(base), X(offset)]),
        _ => dynasm!(ops ; .arch aarch64 ; ldr W(out), [X(base), X(offset)]),
    }
}

/// The inlined hit of a window for a write: one store of the value in `value`.
fn write_hit(ops: &mut Asm, size: MemSize, index: usize, ptr: *mut u8, offset: u8, value: u8) {
    let base = window_base(ops, index, ptr);
    match size {
        MemSize::U8 => dynasm!(ops ; .arch aarch64 ; strb W(value), [X(base), X(offset)]),
        MemSize::U16 => dynasm!(ops ; .arch aarch64 ; strh W(value), [X(base), X(offset)]),
        MemSize::U32 => dynasm!(ops ; .arch aarch64 ; str W(value), [X(base), X(offset)]),
    }
}

/// The callback path of a write: address in `T0`, value in `T2`.
fn call_write(ops: &mut Asm, funcs: &MemFuncs, fault: dynasmrt::DynamicLabel, size: MemSize) {
    dynasm!(ops ; .arch aarch64 ; mov W(T1), W(T0));
    dynasm!(ops ; .arch aarch64 ; mov x0, x20);
    materialize_nzcv(ops);
    load_const64(ops, T16, funcs.write[size as usize] as u64);
    spill_cache(ops);
    dynasm!(ops ; .arch aarch64 ; blr x16);
    reload_cache(ops);
    check_fault(ops, fault);
    remat_limits(ops, funcs);
}

/// [`emit_read_value`] with the fall-back moved out of line (see [`FASTMEM_COLD_OUTL`]).
///
/// The layout is chosen so a hit runs straight through: `cmp`/`b.hi => miss` inverts the old
/// `b.ls => hit`, the load follows immediately, and the miss path waits after `ret`. With one
/// window — the shape every block has — a hit costs **no taken branch at all**, where the inline
/// layout cost two (`b.ls` over the callback, `b` back to `done`).
fn emit_read_value_outl(
    ops: &mut Asm,
    funcs: &MemFuncs,
    fault: dynasmrt::DynamicLabel,
    size: MemSize,
    signed: bool,
    addr: u8,
    out: u8,
    cold: &mut Vec<ColdMem>,
) {
    let mut checks: Vec<(usize, *mut u8, u32, u32)> = Vec::new();
    for (index, window) in funcs.windows.iter().enumerate() {
        let Some(window) = *window else { continue };
        let Some(limit) = window_limit(window, size) else {
            continue;
        };
        checks.push((index, window.ptr, window.base, limit));
    }
    let Some(last) = checks.len().checked_sub(1) else {
        if addr != T0 {
            dynasm!(ops ; .arch aarch64 ; mov W(T0), W(addr));
        }
        call_read(ops, funcs, fault, size, signed);
        if out != T0 {
            dynasm!(ops ; .arch aarch64 ; mov W(out), W(T0));
        }
        return;
    };
    let done = ops.new_dynamic_label();
    for (position, (index, ptr, base, limit)) in checks.iter().copied().enumerate() {
        // A zero-based window needs no subtraction: the address *is* the offset.
        let offset = if base == 0 {
            addr
        } else {
            load_const32(ops, T17, base);
            dynasm!(ops ; .arch aarch64 ; sub W(T17), W(addr), W(T17));
            T17
        };
        window_check(ops, funcs, index, size, offset, limit);
        if position == last {
            let miss = ops.new_dynamic_label();
            dynasm!(ops ; .arch aarch64 ; b.hi => miss);
            read_hit(ops, size, signed, index, ptr, offset, out);
            cold.push(ColdMem {
                miss,
                done,
                fault,
                kind: ColdKind::Read(size, signed),
                addr,
                value: out,
            });
        } else {
            // Further windows are rare: a miss of window `position` walks to the next check, a hit
            // runs the load and rejoins `done`.
            let next = ops.new_dynamic_label();
            dynasm!(ops ; .arch aarch64 ; b.hi => next);
            read_hit(ops, size, signed, index, ptr, offset, out);
            dynasm!(ops ; .arch aarch64 ; b => done);
            dynasm!(ops ; .arch aarch64 ; => next);
        }
    }
    dynasm!(ops ; .arch aarch64 ; => done);
}

/// [`emit_write`] with the fall-back moved out of line; shared with host callbacks that need a
/// host closure, so the value ends up in `T2`.
fn emit_write_outl(
    ops: &mut Asm,
    funcs: &MemFuncs,
    fault: dynasmrt::DynamicLabel,
    size: MemSize,
    addr: u8,
    value: u8,
    cold: &mut Vec<ColdMem>,
) {
    let mut checks: Vec<(usize, *mut u8, u32, u32)> = Vec::new();
    for (index, window) in funcs.windows.iter().enumerate() {
        let Some(window) = *window else { continue };
        let Some(limit) = window_limit(window, size) else {
            continue;
        };
        checks.push((index, window.ptr, window.base, limit));
    }
    let Some(last) = checks.len().checked_sub(1) else {
        if addr != T0 {
            dynasm!(ops ; .arch aarch64 ; mov W(T0), W(addr));
        }
        if value != T2 {
            dynasm!(ops ; .arch aarch64 ; mov W(T2), W(value));
        }
        return call_write(ops, funcs, fault, size);
    };
    let done = ops.new_dynamic_label();
    for (position, (index, ptr, base, limit)) in checks.iter().copied().enumerate() {
        let offset = if base == 0 {
            addr
        } else {
            load_const32(ops, T17, base);
            dynasm!(ops ; .arch aarch64 ; sub W(T17), W(addr), W(T17));
            T17
        };
        window_check(ops, funcs, index, size, offset, limit);
        if position == last {
            let miss = ops.new_dynamic_label();
            dynasm!(ops ; .arch aarch64 ; b.hi => miss);
            write_hit(ops, size, index, ptr, offset, value);
            cold.push(ColdMem {
                miss,
                done,
                fault,
                kind: ColdKind::Write(size),
                addr,
                value,
            });
        } else {
            let next = ops.new_dynamic_label();
            dynasm!(ops ; .arch aarch64 ; b.hi => next);
            write_hit(ops, size, index, ptr, offset, value);
            dynasm!(ops ; .arch aarch64 ; b => done);
            dynasm!(ops ; .arch aarch64 ; => next);
        }
    }
    dynasm!(ops ; .arch aarch64 ; => done);
}

/// Emit the queued fall-backs. They live after the block's `ret`, where nothing falls into them;
/// each one branches back to the `done` label inside the body.
fn flush_cold(ops: &mut Asm, funcs: &MemFuncs, cold: &mut Vec<ColdMem>) {
    while let Some(entry) = cold.pop() {
        dynasm!(ops ; .arch aarch64 ; => entry.miss);
        match entry.kind {
            ColdKind::Read(size, signed) => {
                if entry.addr != T0 {
                    dynasm!(ops ; .arch aarch64 ; mov W(T0), W(entry.addr));
                }
                call_read(ops, funcs, entry.fault, size, signed);
                if entry.value != T0 {
                    dynasm!(ops ; .arch aarch64 ; mov W(entry.value), W(T0));
                }
            }
            ColdKind::Write(size) => {
                if entry.addr != T0 {
                    dynasm!(ops ; .arch aarch64 ; mov W(T0), W(entry.addr));
                }
                if entry.value != T2 {
                    dynasm!(ops ; .arch aarch64 ; mov W(T2), W(entry.value));
                }
                call_write(ops, funcs, entry.fault, size);
            }
        }
        dynasm!(ops ; .arch aarch64 ; b => entry.done);
    }
}

/// [`emit_read_value`] straight into a guest register.
///
/// With [`MEM_HOME`] the load's destination *is* the guest register's home (no `mov` after the
/// load), and the address is taken straight from the base register's home when the access is the
/// plain `ldr rt, [rn]` shape (no `mov` before the check either).
fn emit_read(
    ops: &mut Asm,
    funcs: &MemFuncs,
    fault: dynasmrt::DynamicLabel,
    size: MemSize,
    signed: bool,
    dst: u8,
    cold: &mut Vec<ColdMem>,
) {
    let out = if MEM_HOME {
        cached_host(dst).unwrap_or(T0)
    } else {
        T0
    };
    emit_read_value(ops, funcs, fault, size, signed, T0, out, cold);
    // The value has to reach the guest register unless its home *is* `out`.
    if cached_host(dst) != Some(out) {
        st_reg(ops, dst, out);
    }
}
/// `cmp Wn, #imm` in a single instruction when the window limit fits ARM's modified immediate
/// (12 bits, optionally shifted left by 12); otherwise the caller loads the constant and compares.
/// The limit is a compile-time property of the window (`len - bytes`), so the short form covers every
/// realistic window size and saves one `movz` on the hot path of every inlined access.
/// Switch for the single-instruction form; off restores movz + register cmp for every access.
const WINDOW_LIMIT_IMM: bool = true;
fn cmp_window_limit(ops: &mut Asm, reg: u8, value: u32) -> bool {
    if !WINDOW_LIMIT_IMM {
        return false;
    }
    // The 12-bit field holds `value` itself when it fits, or `value >> 12` when the low bits are
    // zero. Masking first (`value & 0xFFF`) silently truncates anything between 0x1000 and 0xFFF*
    // into a wrong constant, which is what a 4 KiB window's `0x3FFC` limit used to do: it fell
    // through to `movz` + register `cmp` on every inlined access.
    let (imm12, shift) = if value < 4096 {
        (value, 0)
    } else if value & 0xFFF == 0 && value >> 12 < 4096 {
        (value >> 12, 12)
    } else {
        return false;
    };
    // SUBS WZR, Wn, #imm12 {, lsl #12} — `cmp` is the flag-setting alias.
    let word = 0x7100_001Fu32 | (shift << 22) | (imm12 << 10) | (u32::from(reg) << 5);
    dynasm!(ops ;
 .arch aarch64 ;
 .u32 word);
    true
}
/// Writes the value in `value` to the address in `addr`, inlined when a window covers it.
fn emit_write(
    ops: &mut Asm,
    funcs: &MemFuncs,
    fault: dynasmrt::DynamicLabel,
    size: MemSize,
    addr: u8,
    value: u8,
    cold: &mut Vec<ColdMem>,
) {
    if FASTMEM_COLD_OUTL {
        return emit_write_outl(ops, funcs, fault, size, addr, value, cold);
    }
    let mut hits: Vec<(dynasmrt::DynamicLabel, u8, usize, *mut u8)> = Vec::new();
    for (index, window) in funcs.windows.iter().enumerate() {
        let Some(window) = *window else { continue };
        let Some(limit) = window_limit(window, size) else {
            continue;
        };
        let offset = if window.base == 0 {
            addr
        } else {
            load_const32(ops, T17, window.base);
            dynasm!(ops ;
 .arch aarch64 ;
 sub W(T17), W(addr), W(T17));
            T17
        };
        window_check(ops, funcs, index, size, offset, limit);
        let hit = ops.new_dynamic_label();
        dynasm!(ops ; .arch aarch64 ; b.ls => hit);
        hits.push((hit, offset, index, window.ptr));
    }
    let done = ops.new_dynamic_label();
    if addr != T0 {
        dynasm!(ops ; .arch aarch64 ; mov W(T0), W(addr));
    }
    if value != T2 {
        dynasm!(ops ; .arch aarch64 ; mov W(T2), W(value));
    }
    dynasm!(ops ;
 .arch aarch64 ;
 mov W(T1), W(T0));
    dynasm!(ops ;
 .arch aarch64 ;
 mov x0, x20);
    load_const64(ops, T16, funcs.write[size as usize] as u64);
    spill_cache(ops);
    dynasm!(ops ;
 .arch aarch64 ;
 blr x16);
    reload_cache(ops);
    check_fault(ops, fault);
    remat_limits(ops, funcs);
    dynasm!(ops ; .arch aarch64 ; b => done);
    for (hit, offset, index, ptr) in hits {
        dynasm!(ops ; .arch aarch64 ; => hit);
        write_hit(ops, size, index, ptr, offset, value);
    }
    dynasm!(ops ; .arch aarch64 ; => done);
}
fn emit_multiple_start(ops: &mut Asm, base: u8, regs: u16, add: bool, pre_index: bool) {
    let n = regs.count_ones() * 4;
    // The byte delta from the base to the first element.
    let mut delta: i32 = if add {
        if pre_index { 4 } else { 0 }
    } else {
        -(n as i32) + if pre_index { 0 } else { 4 }
    };
    match (LIST_BASE_FOLD, cached_host(base)) {
        (true, Some(host)) => {
            if delta != 0 {
                add_sub_imm(ops, T0, host, delta.unsigned_abs(), delta < 0);
            } else {
                dynasm!(ops ; .arch aarch64 ; mov W(T0), W(host));
            }
        }
        _ => {
            ld_reg(ops, T0, base);
            if delta != 0 {
                add_const(ops, T0, T0, delta.unsigned_abs(), delta < 0);
            }
        }
    }
    dynasm!(ops ;
 .arch aarch64 ;
 mov X(CURSOR), X(T0));
}
fn writeback_lists(ops: &mut Asm, base: u8, regs: u16, add: bool) {
    let n = regs.count_ones() * 4;
    match (LIST_BASE_FOLD, cached_host(base)) {
        (true, Some(host)) => {
            add_sub_imm(ops, host, host, n, !add);
        }
        _ => {
            ld_reg(ops, T0, base);
            add_const(ops, T0, T0, n, !add);
            st_reg(ops, base, T0);
        }
    }
}

/// A `push … pop …` pair on the same slots inside one block needs no memory read at all: nothing
/// wrote the listed registers in between, so the pop would load back the very values the push
/// stored — into the very slots it read them from. Dropping the loads removes one span check,
/// one address computation and one `ldr` plus one state `str` per element, and with them the
/// store→load forward each of those `ldr`s was waiting on.
///
/// This does not depend on the register cache: for an element held in a host register the push
/// stored the home's value and the pop's elision leaves that home untouched (still authoritative),
/// while for an element living in its state slot the push read that slot and the pop would write
/// the same value back into it. Either way there is nothing to move.
///
/// The pair is only recognised when nothing in between can disturb it: no memory write, no branch,
/// no write to the base or to any pushed register (`list_bypass_keeps`); anything else falls back to
/// the ordinary list path. On the device this is the `STMDB`/`LDMIA` benches: the eight-access ring
/// 860 → 925 MIPS, the sixteen-access one 579 → 929 (see §8.19).
const LIST_BYPASS: bool = true;

/// With `LIST_BYPASS`, also drop the pair's two base updates. The push's `sub` and the pop's `add`
/// are inverses, so addressing the pushed slots off the *unmoved* base (`sp - 4·n + 4·i`) leaves the
/// pair with no base change at all — and removes the two `ldr`/`str` round trips through the base's
/// state slot. Those are what the plain bypass leaves behind, and on the eight-access ring that
/// store→load forward is the loop's dependency chain, which is why the loads it just removed took no
/// time with it. Requires that nothing in between *reads* the base, since it would see the moved
/// value; a memory access there is already excluded by `list_bypass_keeps`.
const LIST_FUSE: bool = true;

/// With LIST_FUSE_STORES, a push whose matching pop is fully bypassed emits no stores at all:
/// the bytes it would write are below sp again the moment the pop's writeback is folded away, and
/// the only reader of them was the load that no longer happens. What is left of the pair is a
/// sp decrement and increment that cancel, i.e. nothing. The trade is the one the x64 backend's
/// push/pop elimination makes: a fault the stores would have raised is no longer raised here, and
/// the slots keep stale bytes until something else writes them.
///
/// Dropping the stores outright measured +21.6% / +42.4% on the two `push/pop` rings, but it also
/// left the frame bytes stale, and `tests::jit`'s `digest` hashes `DATA..DATA+0x2000` -- the slots
/// below `sp` are observable state here, so the outright drop is rejected (§8.22 in
/// `docs/AARCH64.md`).
///
/// What this switch does now is **defer** them instead: when nothing after the pair can read the
/// frame (no memory access, no fault, no write to a pushed register or the base, and no branch out
/// of the trace except back to one of its own part starts), the stores move to the epilogue and run
/// once on the way out, before anything outside the block can look. See [`frame_unread`] and
/// [`no_exit_before`].
///
/// The deferred push of a hot loop hits `pending_frame` already holding the same `(base, regs)` and
/// costs nothing, which is what makes this pay: eight-access ring 4012.5 → 4847.6 MIPS, sixteen
/// 3405.7 → 4820.8, the exchange call loop unchanged at 1838.9 (§8.23). An earlier version that
/// deferred without restricting the exits let a chained back edge skip the flush, and the exchange
/// ring read bytes that were never written.
///
/// The price is that a fault the stores would have raised now lands at the exit instead of at the
/// `push`: [`LIST_FUSE_STORES_CHECK`] buys that back.
const LIST_FUSE_STORES: bool = true;

/// With `LIST_FUSE_STORES` the frame's stores no longer happen at the `push`, so a stack page the
/// host has not mapped would fault at the block's exit -- after `subs`/`bne` have already run --
/// where the interpreter stops *at the push*, with `sp` and the flags untouched. This closes that
/// hole: before deferring, the deferred op runs the same span check `emit_lists_window` puts in
/// front of its direct stores, and a frame whose whole span is inside a fastmem window cannot fault
/// on the store side, so deferring it is exact. A frame outside every window -- or a list too short
/// for the check to be worth its keep -- takes the callback fallback instead, in the interpreter's
/// order (writeback first), and faults at the `push`. Cost: `sub` + `cmp` + `b.hi` plus the `msr`
/// that hands PSTATE back to the guest, on every elided push.
const LIST_FUSE_STORES_CHECK: bool = true;

/// With `CACHE_SP`, `sp` is a register, so `sp - 4·n` is one `sub` from the home instead of
/// `mov` + `sub`, and a writeback is one `add` on the home instead of load/add/store. Pure
/// instruction count, and these rings are now emission-bound rather than chain-bound (§8.19).
const LIST_BASE_FOLD: bool = true;

/// Pair adjacent list elements into one `ldp`/`stp`. Guest registers are 4 bytes apart both in
/// `ArmState` (consecutive slots) and in the accessed span, so two elements that are consecutive
/// guest registers cost two instructions instead of four, and with both elements cached one.
const LIST_PAIR_ACCESS: bool = true;

/// The `(push, pop, pc-pair)` index triples in `ops` that collapse into one slot range: same base,
/// matching masks, canonical shapes, and nothing in between that writes memory, branches, or writes
/// the base or any register of either list.
///
/// `pc-pair` marks the one mask shape that is allowed to differ: the pop's last element is `pc` where
/// the push's is `lr`. That is the frame a subroutine saves and restores (`push {r4, lr}` /
/// `pop {r4, pc}`), and there too every load is dead — `lr` still holds what the push stored, so the
/// return address is already in a register.
fn fused_list_pairs(ops: &[IrOp], require_no_base_read: bool) -> Vec<(usize, usize, bool)> {
    let mut pairs = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        let IrOp::StoreMultiple {
            base,
            regs,
            add,
            pre_index,
            writeback,
        } = *op
        else {
            continue;
        };
        if !list_push_shape(add, pre_index, writeback) || regs == 0 || regs & (1 << 15) != 0 {
            continue;
        }
        let Some((j, pop_regs)) =
            ops.iter()
                .enumerate()
                .skip(i + 1)
                .find_map(|(j, next)| match *next {
                    IrOp::LoadMultiple {
                        base: pop_base,
                        regs: pop_regs,
                        add: pop_add,
                        pre_index: pop_pre,
                        writeback: pop_wb,
                    } if pop_base == base && list_pop_shape(pop_add, pop_pre, pop_wb) => {
                        Some((j, pop_regs))
                    }
                    _ => None,
                })
        else {
            continue;
        };
        let Some(pc_pair) = list_pair_masks(regs, pop_regs) else {
            continue;
        };
        if ops[i + 1..j].iter().any(|next| {
            // `regs` is the push's own mask, and for a `pc` pair it already names `lr`, which is
            // the register the pop's `pc` would take its value from — so the guard covers the only
            // register the pop can introduce.
            !list_bypass_keeps(next, base, regs)
                || (require_no_base_read && crate::ir::facts::reads_reg(next, base))
        }) {
            continue;
        }
        pairs.push((i, j, pc_pair));
    }
    pairs
}

/// Whether a pop mask pairs with a push mask, and whether the pairing is through `lr`/`pc`.
/// The two masks must name the same elements — the only permitted difference is the pop's `pc`
/// standing where the push has `lr`, and that is the whole point of the second answer.
fn list_pair_masks(push: u16, pop: u16) -> Option<bool> {
    if push.count_ones() != pop.count_ones() {
        return None;
    }
    let low_push = push & 0x7FFF;
    let low_pop = pop & 0x7FFF;
    if pop & (1 << 15) == 0 {
        return (low_push == low_pop).then_some(false);
    }
    // `pop {..., pc}` where the push saved `lr`: the two masks then differ by exactly that element.
    if push & (1 << 14) == 0 {
        return None;
    }
    (low_push == low_pop | (1 << 14)).then_some(true)
}

/// Canonical `push`: `STMDB` with pre-index writeback, so the live range starts at the base the
/// writeback leaves behind.
fn list_push_shape(add: bool, pre_index: bool, writeback: bool) -> bool {
    !add && pre_index && writeback
}

/// Canonical `pop`: `LDMIA` with post-index writeback, the exact inverse of [`list_push_shape`].
fn list_pop_shape(add: bool, pre_index: bool, writeback: bool) -> bool {
    add && !pre_index && writeback
}

/// Whether `op` between a push and its matching pop leaves the pair usable.
fn list_bypass_keeps(op: &IrOp, base: u8, regs: u16) -> bool {
    if !matches!(op, IrOp::Nop | IrOp::Alu { .. } | IrOp::Mul { .. }) {
        return false;
    }
    let mut written = [0u8; 8];
    let count = crate::ir::facts::writes_regs(op, &mut written);
    !written[..count]
        .iter()
        .any(|&r| r == base || regs & (1 << r) != 0)
}

/// Whether the stores of an elided `push` may be **deferred** to the block's exit (see
/// [`LIST_FUSE_STORES`]).
///
/// Dropping them would leave the frame bytes stale, and `tests::jit`'s `digest` treats the slots
/// below `sp` as observable state -- so the bytes still have to land, just not immediately. They
/// only have to be in memory before anything can read them, and inside this block the only readers
/// would be a later memory access. So the deferral is legal when every operation after the pair
/// neither touches memory nor can fault nor rewrites a pushed register or the frame's base, and
/// whose branches stay inside the block (a self-loop chains back to `body`, where the frame is
/// still pending). Anything else and the push stores where it stands, as before.
fn frame_unread(ops: &[IrOp], base: u8, regs: u16, entry: &[u32]) -> bool {
    let mut written = [0u8; 16];
    ops.iter().all(|op| {
        if uses_memory(op) {
            return false;
        }
        if matches!(
            op,
            IrOp::Swi { .. } | IrOp::Breakpoint { .. } | IrOp::JumpExchange { .. }
        ) {
            return false;
        }
        if crate::ir::facts::writes_reg(op, 15) || crate::ir::facts::writes_reg(op, base) {
            return false;
        }
        let count = crate::ir::facts::writes_regs(op, &mut written);
        if written[..count].iter().any(|&r| regs & (1 << r) != 0) {
            return false;
        }
        match op {
            IrOp::Jump { target } | IrOp::BranchConditional { target, .. } => {
                matches!(target, Value::Imm(pc) if entry.contains(pc))
            }
            _ => true,
        }
    })
}

/// The stricter half, for the instructions *before* the pair: none of them may leave the block or
/// fault, because the exit they take would reach the epilogue (and the deferred frame) without the
/// push ever having run.
fn no_exit_before(ops: &[IrOp], base: u8, regs: u16, lo: u32, hi: u32) -> bool {
    ops.iter().all(|op| {
        if uses_memory(op) || crate::ir::facts::may_fault(op) {
            return false;
        }
        if matches!(
            op,
            IrOp::Swi { .. } | IrOp::Breakpoint { .. } | IrOp::JumpExchange { .. }
        ) {
            return false;
        }
        if crate::ir::facts::writes_reg(op, base) {
            return false;
        }
        let mut written = [0u8; 16];
        let count = crate::ir::facts::writes_regs(op, &mut written);
        if written[..count].iter().any(|&r| regs & (1 << r) != 0) {
            return false;
        }
        match op {
            IrOp::Jump { target } | IrOp::BranchConditional { target, .. } => {
                matches!(target, Value::Imm(pc) if *pc >= lo && *pc < hi)
            }
            _ => true,
        }
    })
}

/// One window check for a whole `LDM`/`STM` span, then one access per element (see [`LISTS_WINDOW`]).
///
/// `CURSOR` holds the address of the first element and a span of `4 * (count - 1)` bytes is
/// contiguous, so a *single* unsigned compare decides the whole list: when the offset is
/// `<= limit - span`, the first and the last address are both inside the window, and so is every
/// element between them. The elements then run as `ldr`/`str` off that offset, one `add` apart.
/// The generic per-element path (each with its own check, and the callback as fall-back) is what
/// the `b.hi => miss` lands on, so it is emitted once and only reached when no window holds the span.
///
/// Returns the `done` label after `miss` when a span-sized window exists, `None` (emitting nothing)
/// otherwise, so the caller can fall back cleanly.

/// The window a list's span check would use: the first window wide enough to hold all `regs`
/// elements, plus the largest first-element offset that still fits inside it. `None` when the
/// memory declares no window (the callback-only case) or none is wide enough for the span.
fn lists_window_candidate(funcs: &MemFuncs, regs: u16) -> Option<(FastWindow, u32)> {
    let count = regs.count_ones();
    if !LISTS_WINDOW || count < LISTS_MIN {
        return None;
    }
    let span = 4 * (count - 1);
    funcs.windows.iter().flatten().find_map(|window| {
        let limit = window_limit(*window, MemSize::U32)?;
        (limit >= span).then_some((*window, limit - span))
    })
}

/// [`emit_lists_window`]'s span check on its own, for a caller that wants the proof without the
/// stores: `CURSOR` holds the first element's guest address, and a `b.hi` to `miss` means no window
/// covers the whole span -- so an access to any element must go through the callback path. Keep
/// this in step with the check inside `emit_lists_window`.
fn emit_lists_window_check(
    ops: &mut Asm,
    window: FastWindow,
    tail: u32,
    miss: dynasmrt::DynamicLabel,
) {
    // The span check below is `sub` + `cmp`, both flag-setting.
    materialize_nzcv(ops);
    // A zero-based window needs no subtraction: the address *is* the offset.
    if window.base == 0 {
        dynasm!(ops ; .arch aarch64 ; mov W(T17), W(CURSOR));
    } else {
        load_const32(ops, T17, window.base);
        dynasm!(ops ; .arch aarch64 ; sub W(T17), W(CURSOR), W(T17));
    }
    if !cmp_window_limit(ops, T17, tail) {
        load_const32(ops, T16, tail);
        dynasm!(ops ; .arch aarch64 ; cmp W(T17), W(T16));
    }
    dynasm!(ops ; .arch aarch64 ; b.hi => miss);
}

fn emit_lists_window(
    ops: &mut Asm,
    funcs: &MemFuncs,
    regs: u16,
    store: bool,
    miss: dynasmrt::DynamicLabel,
) -> Option<dynasmrt::DynamicLabel> {
    let count = regs.count_ones();
    if !LISTS_WINDOW || count < LISTS_MIN {
        return None;
    }
    let span = 4 * (count - 1);
    let mut candidates = Vec::new();
    for (index, window) in funcs.windows.iter().enumerate() {
        let Some(window) = *window else { continue };
        let Some(limit) = window_limit(window, MemSize::U32) else {
            continue;
        };
        if limit >= span {
            candidates.push((index, window, limit - span));
        }
    }
    if candidates.is_empty() {
        return None;
    }
    let done = ops.new_dynamic_label();
    let last = candidates.len() - 1;
    // The span check below is `sub` + `cmp`, both flag-setting.
    materialize_nzcv(ops);
    for (position, (index, window, tail)) in candidates.into_iter().enumerate() {
        // A zero-based window needs no subtraction: the address *is* the offset.
        if window.base == 0 {
            dynasm!(ops ; .arch aarch64 ; mov W(T17), W(CURSOR));
        } else {
            load_const32(ops, T17, window.base);
            dynasm!(ops ; .arch aarch64 ; sub W(T17), W(CURSOR), W(T17));
        }
        if !cmp_window_limit(ops, T17, tail) {
            load_const32(ops, T16, tail);
            dynasm!(ops ; .arch aarch64 ; cmp W(T17), W(T16));
        }
        let next_window = if position == last {
            miss
        } else {
            ops.new_dynamic_label()
        };
        dynasm!(ops ; .arch aarch64 ; b.hi => next_window);
        let base = window_base(ops, index, window.ptr);
        // The window pointer plus the offset is the first element's host address; every other
        // element is a fixed immediate away (16 elements × 4 bytes fits `ldr/str`'s scaled imm12).
        // That replaces the per-element `add` — which chained every access through one register —
        // with nothing, and lets the accesses issue independently.
        dynasm!(ops ; .arch aarch64 ; add X(T17), X(base), X(T17));
        // Elements that are consecutive guest registers are 4 bytes apart in the span *and* in
        // `ArmState`, so a pair is one `ldp`/`stp` on each side: two instructions instead of four,
        // and one when both elements live in host homes.
        let elements: Vec<u8> = (0..16u8).filter(|e| regs & (1 << e) != 0).collect();
        let mut k = 0usize;
        while k < elements.len() {
            let first = elements[k];
            let second = if LIST_PAIR_ACCESS {
                elements.get(k + 1).copied().filter(|e| *e == first + 1)
            } else {
                None
            };
            let imm = 4 * k as u32;
            let imm_p = imm as i32;
            if let Some(snd) = second {
                let home_a = cached_host(first);
                let home_b = cached_host(snd);
                let off_a = reg_off(first) as i32;
                if store {
                    match (home_a, home_b) {
                        (Some(a), Some(b)) => {
                            dynasm!(ops ; .arch aarch64 ; stp W(a), W(b), [X(T17), #imm_p]);
                        }
                        (Some(a), None) => {
                            ld_reg(ops, T2, snd);
                            dynasm!(ops ; .arch aarch64 ; stp W(a), W(T2), [X(T17), #imm_p]);
                        }
                        (None, Some(b)) => {
                            ld_reg(ops, T1, first);
                            dynasm!(ops ; .arch aarch64 ; stp W(T1), W(b), [X(T17), #imm_p]);
                        }
                        (None, None) => {
                            dynasm!(ops ; .arch aarch64 ; ldp W(T1), W(T2), [x19, #off_a]);
                            dynasm!(ops ; .arch aarch64 ; stp W(T1), W(T2), [X(T17), #imm_p]);
                        }
                    }
                } else {
                    match (home_a, home_b) {
                        (Some(a), Some(b)) => {
                            dynasm!(ops ; .arch aarch64 ; ldp W(a), W(b), [X(T17), #imm_p]);
                        }
                        (Some(a), None) => {
                            dynasm!(ops ; .arch aarch64 ; ldp W(a), W(T0), [X(T17), #imm_p]);
                            st_reg(ops, snd, T0);
                        }
                        (None, Some(b)) => {
                            dynasm!(ops ; .arch aarch64 ; ldp W(T0), W(b), [X(T17), #imm_p]);
                            st_reg(ops, first, T0);
                        }
                        (None, None) => {
                            dynasm!(ops ; .arch aarch64 ; ldp W(T1), W(T2), [X(T17), #imm_p]);
                            dynasm!(ops ; .arch aarch64 ; stp W(T1), W(T2), [x19, #off_a]);
                        }
                    }
                }
                k += 2;
                continue;
            }
            if store {
                // A cached element stores straight out of its home register: the `mov` into `T2`
                // that `ld_reg` would emit first is one of the two instructions an element costs.
                if let Some(host) = cached_host(first) {
                    if imm == 0 {
                        dynasm!(ops ;
 .arch aarch64 ;
 str W(host), [X(T17)]);
                    } else {
                        dynasm!(ops ;
 .arch aarch64 ;
 str W(host), [X(T17), #imm]);
                    }
                } else {
                    ld_reg(ops, T2, first);
                    if imm == 0 {
                        dynasm!(ops ; .arch aarch64 ; str W(T2), [X(T17)]);
                    } else {
                        dynasm!(ops ; .arch aarch64 ; str W(T2), [X(T17), #imm]);
                    }
                }
            } else if let Some(host) = cached_host(first) {
                if imm == 0 {
                    dynasm!(ops ; .arch aarch64 ; ldr W(host), [X(T17)]);
                } else {
                    dynasm!(ops ; .arch aarch64 ; ldr W(host), [X(T17), #imm]);
                }
            } else {
                if imm == 0 {
                    dynasm!(ops ; .arch aarch64 ; ldr W(T0), [X(T17)]);
                } else {
                    dynasm!(ops ; .arch aarch64 ; ldr W(T0), [X(T17), #imm]);
                }
                st_reg(ops, first, T0);
            }
            k += 1;
        }
        // The last hit path falls through into `done`; earlier ones jump over their own successors.
        if position != last {
            dynasm!(ops ; .arch aarch64 ; b => done);
            dynasm!(ops ; .arch aarch64 ; => next_window);
        }
    }
    dynasm!(ops ; .arch aarch64 ; => done);
    Some(done)
}

/// The per-element `LDM`/`STM` path: every element forms `CURSOR` into `T0` and goes through the
/// window-check-then-callback machinery on its own.
fn emit_lists_generic(
    ops: &mut Asm,
    funcs: &MemFuncs,
    fault: dynasmrt::DynamicLabel,
    regs: u16,
    store: bool,
    cold: &mut Vec<ColdMem>,
) {
    // With no direct windows, every word otherwise repeats the same cache spill,
    // ABI call, reload and fault branch. Windowed/mixed spans retain their inline
    // per-word path; this bridge changes no access ordering or callback count.
    if regs.count_ones() >= 8 && funcs.windows.iter().all(Option::is_none) {
        materialize_nzcv(ops);
        spill_cache(ops);
        dynasm!(ops ; .arch aarch64 ; mov x0, x19 ; mov x1, x20 ; mov W(T2), W(CURSOR));
        load_const32(ops, 3, u32::from(regs));
        load_const32(ops, 4, u32::from(store));
        load_const64(ops, T16, funcs.list as u64);
        dynasm!(ops ; .arch aarch64 ; blr x16 ; mov W(CURSOR), w0);
        reload_cache(ops);
        check_fault(ops, fault);
        return;
    }
    for index in 0..16u8 {
        if regs & (1 << index) == 0 {
            continue;
        }
        if store {
            ld_reg(ops, T2, index);
        }
        dynasm!(ops ; .arch aarch64 ; mov W(T0), W(CURSOR));
        if store {
            emit_write(ops, funcs, fault, MemSize::U32, T0, T2, cold);
        } else {
            emit_read(ops, funcs, fault, MemSize::U32, false, index, cold);
        }
        // The cursor only ever steps by the access size, so it is a plain immediate add: `movz
        // w17,#4` + `add` was two instructions where one will do, on every element of every list
        // that is too short for the window path (`push {r4,lr}` — the ARM call prologue — is two).
        add_sub_imm(ops, CURSOR, CURSOR, 4, false);
    }
}

fn emit_address(
    ops: &mut Asm,
    address: Address,
    pre_index: bool,
    writeback: bool,
    skip_writeback_if: Option<u8>,
) {
    match address {
        Address::Absolute(value) => load_const32(ops, T0, value),
        Address::Register { base, offset, add } => {
            ld_reg(ops, T0, base);
            if pre_index {
                match offset {
                    Value::Imm(imm) => {
                        // A zero offset is the overwhelmingly common shape (`ldr r1, [r2]`), and
                        // `add w0, w0, #0` was being emitted into every such access.
                        if imm != 0 {
                            add_sub_imm(ops, T0, T0, imm, !add);
                        }
                    }
                    _ => {
                        emit_value(ops, T1, offset);
                        if add {
                            dynasm!(ops ;
 .arch aarch64 ;
 add W(T0), W(T0), W(T1));
                        } else {
                            dynasm!(ops ;
 .arch aarch64 ;
 sub W(T0), W(T0), W(T1));
                        }
                    }
                }
                if writeback && skip_writeback_if != Some(base) {
                    st_reg(ops, base, T0);
                }
            } else if writeback && skip_writeback_if != Some(base) {
                let written = match offset {
                    Value::Imm(imm) => {
                        if imm == 0 {
                            // Nothing to add: the write-back value *is* the current address, but it
                            // still has to be written (`T2` would be garbage otherwise).
                            Some(T0)
                        } else {
                            add_sub_imm(ops, T2, T0, imm, !add);
                            None
                        }
                    }
                    _ => {
                        emit_value(ops, T1, offset);
                        if add {
                            dynasm!(ops ;
 .arch aarch64 ;
 add W(T2), W(T0), W(T1));
                        } else {
                            dynasm!(ops ;
 .arch aarch64 ;
 sub W(T2), W(T0), W(T1));
                        }
                        None
                    }
                };
                st_reg(ops, base, written.unwrap_or(T2));
            }
        }
    }
}
/// Forms the address for a doubleword access: the effective address lands in `CURSOR`, and the/// writeback value (when requested) in `SLOT2`, before any memory callback can clobber it.
fn emit_double_address(ops: &mut Asm, address: Address, pre_index: bool, writeback: bool) {
    match address {
        Address::Absolute(value) => {
            load_const32(ops, T0, value);
            dynasm!(ops ;
 .arch aarch64 ;
 mov W(CURSOR), W(T0));
        }
        Address::Register { base, offset, add } => {
            ld_reg(ops, T0, base);
            match offset {
                Value::Imm(imm) => {
                    if imm != 0 {
                        add_sub_imm(ops, T0, T0, imm, !add);
                    }
                }
                _ => {
                    emit_value(ops, T1, offset);
                    if add {
                        dynasm!(ops ;
 .arch aarch64 ;
 add W(T0), W(T0), W(T1));
                    } else {
                        dynasm!(ops ;
 .arch aarch64 ;
 sub W(T0), W(T0), W(T1));
                    }
                }
            }
            if writeback {
                dynasm!(ops ;
 .arch aarch64 ;
 mov W(SLOT2), W(T0));
            }
            if pre_index {
                dynasm!(ops ;
 .arch aarch64 ;
 mov W(CURSOR), W(T0));
            } else {
                ld_reg(ops, T0, base);
                dynasm!(ops ;
 .arch aarch64 ;
 mov W(CURSOR), W(T0));
            }
        }
    }
}
/// Leaves the block with `w0` already holding the (masked) target pc.////// With budget left, control goes straight into the linked body — the frame is compatible, so the/// target's prologue is skipped and it charges its own instructions at its `body` label. A site/// whose target is the block's own start jumps directly (`b`); anything else hops through a/// patchable slot that starts out pointing at this block's epilogue, so an unlinked site behaves/// exactly like a plain return.
fn emit_chain(
    ops: &mut Asm,
    epilogue: dynasmrt::DynamicLabel,
    body: dynasmrt::DynamicLabel,
    target_pc: u32,
    thumb: bool,
    self_start_pc: u32,
    slots: &mut Vec<Box<LinkSlot>>,
) {
    if target_pc == self_start_pc {
        // The block's own start pc only matters on the way out, and a self-loop re-enters here
        // every iteration: keep the constant on the slow side of the budget test so the hot
        // backedge is one not-taken `tbnz` + `b body`.
        let slow = ops.new_dynamic_label();
        budget_gone(ops, slow);
        // The backedge re-enters the body *proper*: under [`EXIT_LAZY`] that is `loop_entry`, one
        // `msr` past `body`, because PSTATE already holds this loop's flags and the word behind it
        // is the stale one.
        let target = LOOP_ENTRY.with(|cell| cell.borrow().as_ref().copied().unwrap_or(body));
        dynasm!(ops ;
 .arch aarch64 ;
 b => target);
        dynasm!(ops ;
 .arch aarch64 ;
 => slow);
        // The backedge itself keeps the flags in PSTATE (that is what makes it a backedge), so only
        // the budget-exhaust side that leaves the block has to bring `w21` up to date. This pad is
        // reached on the first pass *and* on every later round, and in a lazy block PSTATE is the
        // guest's on both, so the capture is unconditional rather than driven by the walk's state.
        if lazy_active() {
            capture_nzcv(ops);
        } else {
            materialize_nzcv(ops);
        }
        load_const32(ops, T0, target_pc);
        dynasm!(ops ;
 .arch aarch64 ;
 b => epilogue);
        return;
    }
    // Anything but a re-entry to this block's own `body` runs in a different compile, which reads
    // its flags out of `w21` — either at its own `msr` points or at its prologue — so the word has
    // to be current on the way out. The self-hop above is the one case that can keep them in
    // PSTATE, and it is the hot backedge.
    materialize_nzcv(ops);
    budget_gone(ops, epilogue);
    let slot = Box::new(LinkSlot {
        target: AtomicU64::new(0),
        stub: 0,
        target_pc,
        thumb,
    });
    load_const64(ops, T16, slot.cell_ptr() as u64);
    dynasm!(ops ;
 .arch aarch64 ;
 ldr x16, [x16]);
    dynasm!(ops ;
 .arch aarch64 ;
 br x16);
    slots.push(slot);
}
/// The lower half of an eight-way `add pc, rX, lsl #2` jump table: the block's own address
/// arithmetic has already masked the case number into `index`, so all that is left is a compare
/// chain over the eight case bodies.
///
/// Each case body is reached through a link slot, so an unlinked case (its block not compiled yet)
/// simply returns `target.pc` to the driver, exactly like the interpreter's own dispatch. The case's
/// own instructions are charged before the jump (`target.charge`), matching the x64 table.
fn emit_dispatch(
    ops: &mut Asm,
    epilogue: dynasmrt::DynamicLabel,
    body: dynasmrt::DynamicLabel,
    fallback_pc: u32,
    index: u8,
    targets: &[super::X64DispatchTarget],
    thumb: bool,
    self_start_pc: u32,
    slots: &mut Vec<Box<LinkSlot>>,
) {
    let out_of_range = ops.new_dynamic_label();
    let stubs: Vec<_> = (0..targets.len())
        .map(|_| ops.new_dynamic_label())
        .collect();
    ld_reg(ops, T0, index);
    load_const32(ops, T1, (targets.len() - 1) as u32);
    // The compare chain below is flag-setting, and so is `ubfx`'s caller state: materialise once,
    // here, before the first `cmp` takes PSTATE.
    materialize_nzcv(ops);
    dynasm!(ops ;
 .arch aarch64 ;
 cmp W(T0), W(T1));
    dynasm!(ops ;
 .arch aarch64 ;
 b.hi => out_of_range);
    for (case, stub) in stubs.iter().enumerate() {
        // The last case is the fall-through: the range check above already proved it.
        if case + 1 == stubs.len() {
            dynasm!(ops ;
 .arch aarch64 ;
 b => *stub);
            break;
        }
        load_const32(ops, T1, case as u32);
        dynasm!(ops ;
 .arch aarch64 ;
 cmp W(T0), W(T1));
        dynasm!(ops ;
 .arch aarch64 ;
 b.eq => *stub);
    }
    dynasm!(ops ;
 .arch aarch64 ;
 b => out_of_range);
    dynasm!(ops ;
 .arch aarch64 ;
 => out_of_range);
    emit_chain_to(
        ops,
        epilogue,
        body,
        fallback_pc,
        thumb,
        self_start_pc,
        slots,
    );
    for (target, stub) in targets.iter().zip(stubs) {
        dynasm!(ops ;
 .arch aarch64 ;
 => stub);
        // The flag side effect of the case's own compare, as the interpreter would have performed it.
        match target.flags {
            super::X64DispatchFlags::Inherit => {}
            super::X64DispatchFlags::Compare { value, imm } => {
                ld_reg(ops, T0, value);
                load_const32(ops, T1, imm);
                dynasm!(ops ;
 .arch aarch64 ;
 subs wzr, W(T0), W(T1));
                capture_nzcv(ops);
            }
            super::X64DispatchFlags::Test { value, imm } => {
                ld_reg(ops, T0, value);
                load_const32(ops, T1, imm);
                dynasm!(ops ;
 .arch aarch64 ;
 and W(T2), W(T0), W(T1));
                logical_flags(ops, T2, Carry::Keep);
            }
        }
        charge_budget(ops, target.charge);
        emit_chain_to(ops, epilogue, body, target.pc, thumb, self_start_pc, slots);
    }
}
/// `emit_chain` for a known-constant target: sets the return value first, since the budget test may
/// hand it back to the driver.
fn emit_chain_to(
    ops: &mut Asm,
    epilogue: dynasmrt::DynamicLabel,
    body: dynasmrt::DynamicLabel,
    target_pc: u32,
    thumb: bool,
    self_start_pc: u32,
    slots: &mut Vec<Box<LinkSlot>>,
) {
    if target_pc == self_start_pc {
        // The pc load now lives on [`emit_chain`]'s slow side.
        emit_chain(ops, epilogue, body, target_pc, thumb, self_start_pc, slots);
        return;
    }
    load_const32(ops, T0, target_pc);
    emit_chain(ops, epilogue, body, target_pc, thumb, self_start_pc, slots);
}
// ---- ALU ----
/// The A32 decoder spells every register operand as `Shifted { LSL #0 }` even when the source
/// instruction has no shift, so `add r1, r2, r3` arrives as a shifted operand. Folding that back to
/// `Reg` is exact (LSL #0 leaves the value and the carry alone) and it matters twice over: the
/// specialised shapes below (`ALU_DST_HOME_IMM`, `ALU_REG_REG`) key on `Value::Reg`, and the shifted
/// path loads its operand into a temporary up front and then loads it again in the generic tail.
fn plain(value: Value) -> Value {
    match value {
        Value::Shifted {
            reg,
            shift: ShiftType::Lsl,
            by: Shifter::Imm(0),
        } => Value::Reg(reg),
        other => other,
    }
}

fn emit_alu(
    ops: &mut Asm,
    op: AluOp,
    dst: Option<u8>,
    a: Value,
    b: Option<Value>,
    set_flags: bool,
) {
    let a = plain(a);
    let b = b.map(plain);
    let is_test = op.is_test();
    let logical = op.is_logical();
    // A64 folds an immediate shift into arithmetic and non-flag-setting logical ops.
    // Logical S operations still need ARM's shifter carry, unlike A64's logical NZCV.
    if let (
        Value::Reg(lhs),
        Some(Value::Shifted {
            reg,
            shift,
            by: Shifter::Imm(amount),
        }),
    ) = (a, b)
        && amount < 32
        && !(logical && (set_flags || is_test))
        && matches!(
            op,
            AluOp::Add
                | AluOp::Sub
                | AluOp::Cmp
                | AluOp::Cmn
                | AluOp::And
                | AluOp::Eor
                | AluOp::Orr
                | AluOp::Bic
        )
        && let Some(kind) = match shift {
            ShiftType::Lsl => Some(0),
            ShiftType::Lsr if amount != 0 => Some(1),
            ShiftType::Asr if amount != 0 => Some(2),
            ShiftType::Ror if amount != 0 && logical => Some(3),
            _ => None,
        }
    {
        let hn = cached_host(lhs).unwrap_or(T0);
        let hm = cached_host(reg).unwrap_or(T1);
        if hn == T0 {
            ld_reg(ops, T0, lhs);
        }
        if hm == T1 {
            ld_reg(ops, T1, reg);
        }
        let home = dst.and_then(cached_host);
        let hd = if is_test { 31 } else { home.unwrap_or(T2) };
        let word = enc_alu_reg(op, is_test || set_flags, hd, hn, hm).unwrap()
            | (kind << 22)
            | (u32::from(amount) << 10);
        ops.push_u32(word);
        if is_test || set_flags {
            write_alu_flags(ops);
        }
        if let (Some(guest), false, None) = (dst, is_test, home) {
            st_reg(ops, guest, T2);
        }
        return;
    }
    // A shifted logical operand updates C from the shifter; compute that first, while the    // source register is still loaded. MOV/MVN carry the shift on the first operand, everything    // else on the second.
    let mut carry = Carry::Keep;
    let mut a_ready = false;
    let mut rhs_ready = false;
    let shifted = match b {
        Some(Value::Shifted { reg, shift, by }) => Some((false, reg, shift, by)),
        Some(_) => None,
        None => match a {
            Value::Shifted { reg, shift, by } => Some((true, reg, shift, by)),
            _ => None,
        },
    };
    let flags_from_shifter = logical && set_flags;
    if let Some((is_a, reg, shift, by)) = shifted {
        let slot = if is_a { T0 } else { T1 };
        let operand = if is_a { a } else { b.unwrap() };
        match by {
            Shifter::Reg(rs) => {
                // Emit the shifted value and optional carry before the ALU result.
                emit_register_shift(
                    ops,
                    slot,
                    if flags_from_shifter { Some(T17) } else { None },
                    reg,
                    rs,
                    shift,
                );
                if flags_from_shifter {
                    carry = Carry::Reg(T17);
                }
                if is_a {
                    a_ready = true;
                } else {
                    rhs_ready = true;
                }
            }
            Shifter::Imm(amount) => {
                emit_value(ops, slot, operand);
                if is_a {
                    a_ready = true;
                } else {
                    rhs_ready = true;
                }
                if !matches!(shift, ShiftType::Lsl if amount == 0) {
                    // The carry comes from the unshifted source, and RRX reads C out of CPSR,                    // so the value has to be materialised before any of that.
                    if flags_from_shifter {
                        ld_reg(ops, T2, reg);
                        shift_carry(ops, T2, shift, amount);
                        carry = Carry::Reg(T17);
                        if is_a {
                            a_ready = true;
                        } else {
                            rhs_ready = true;
                        }
                    }
                }
            }
        }
    } else if flags_from_shifter {
        match (b, a) {
            (_, Value::ImmC { carry: known, .. }) => carry = Carry::Const(known),
            (Some(Value::ImmC { carry: known, .. }), _) => carry = Carry::Const(known),
            _ => {}
        }
    }
    // Carry has been consumed above; the value of a rotated immediate can now use
    // the ordinary immediate encodings without discarding its logical-S carry.
    let value_only = |v| match v {
        Value::ImmC { value, .. } => Value::Imm(value),
        other => other,
    };
    let a = value_only(a);
    let b = b.map(value_only);
    if !a_ready
        && !rhs_ready
        && let (Value::Reg(src), Some(Value::Imm(mask))) = (a, b)
        && matches!(
            op,
            AluOp::And | AluOp::Bic | AluOp::Orr | AluOp::Eor | AluOp::Tst | AluOp::Teq
        )
    {
        let rn = cached_host(src).unwrap_or(T0);
        let home = if is_test {
            None
        } else {
            dst.and_then(cached_host)
        };
        let rd = home.unwrap_or(T2);
        if let Some(word) = enc_logical_imm(op, rd, rn, mask) {
            if rn == T0 {
                ld_reg(ops, T0, src);
            }
            ops.push_u32(word);
            if set_flags {
                logical_flags(ops, rd, carry);
            }
            if let (Some(guest), false, None) = (dst, is_test, home) {
                st_reg(ops, guest, T2);
            }
            return;
        }
    }
    if !a_ready
        && !rhs_ready
        && matches!(op, AluOp::Mov | AluOp::Mvn)
        && let Value::Reg(src) = a
    {
        let home = dst.and_then(cached_host);
        let rd = home.unwrap_or(T2);
        if op == AluOp::Mov {
            ld_reg(ops, rd, src);
        } else {
            let rn = cached_host(src).unwrap_or(T0);
            if rn == T0 {
                ld_reg(ops, T0, src);
            }
            dynasm!(ops ; .arch aarch64 ; orn W(rd), wzr, W(rn));
        }
        if set_flags {
            logical_flags(ops, rd, carry);
        }
        if let (Some(guest), None) = (dst, home) {
            st_reg(ops, guest, T2);
        }
        return;
    }
    // Read a cached source in place even when the destination is different or
    // uncached. This also handles ImmC after its carry has been preserved above.
    if ALU_DST_HOME_IMM
        && !a_ready
        && !rhs_ready
        && matches!(op, AluOp::Add | AluOp::Sub | AluOp::Cmp | AluOp::Cmn)
        && let (Value::Reg(src), Some(Value::Imm(imm))) = (a, b)
        && let Some(rn) = cached_host(src)
    {
        let home = if is_test {
            None
        } else {
            dst.and_then(cached_host)
        };
        let rd = if is_test { 31 } else { home.unwrap_or(T2) };
        if let Some(word) = enc_add_sub_imm(
            false,
            matches!(op, AluOp::Sub | AluOp::Cmp),
            is_test || set_flags,
            rd,
            rn,
            imm,
        ) {
            ops.push_u32(word);
            if is_test || set_flags {
                write_alu_flags(ops);
            }
            if let (Some(guest), false, None) = (dst, is_test, home) {
                st_reg(ops, guest, T2);
            }
            return;
        }
    }
    // A/B control: with `ALU_LATE_LOAD` off the operand lands in `T0` before the specialised
    // shapes look at it, so every fast-path hit leaves a dead `mov` behind (and the fast paths
    // cannot fire at all when `a` is a cached register).
    if !a_ready && !ALU_LATE_LOAD {
        emit_value(ops, T0, a);
        a_ready = true;
    }
    // `mov Rd, #imm` — the shape of every return address and small constant — goes straight into
    // the destination: the generic path materialises it into `T0`, moves it to `T2` and then moves
    // it *again* into the cached register (three instructions for one constant).
    if !a_ready
        && !rhs_ready
        && !is_test
        && matches!(op, AluOp::Mov | AluOp::Mvn)
        && let Value::Imm(imm) = a
    {
        let home = dst.and_then(cached_host);
        let rd = home.unwrap_or(T2);
        load_const32(ops, rd, if op == AluOp::Mvn { !imm } else { imm });
        if set_flags {
            // MOVS/MVNS use the decoded shifter carry and preserve V.
            logical_flags(ops, rd, carry);
        }
        if let (Some(guest), None) = (dst, home) {
            st_reg(ops, guest, T2);
        }
        return;
    }
    // Use each cached operand directly, including mixed cached/uncached shapes.
    // Logical setters merge N/Z and ARM shifter C separately; A64 ANDS would
    // incorrectly clear C/V. Tests need a temporary result rather than WZR.
    if ALU_REG_REG
        && !a_ready
        && !rhs_ready
        && let (Value::Reg(a_reg), Some(Value::Reg(b_reg))) = (a, b)
        && let Some(word) = enc_alu_reg(
            op,
            !logical && (is_test || set_flags),
            if is_test {
                if logical { T2 } else { 31 }
            } else {
                dst.and_then(cached_host).unwrap_or(T2)
            },
            cached_host(a_reg).unwrap_or(T0),
            cached_host(b_reg).unwrap_or(T1),
        )
    {
        if cached_host(a_reg).is_none() {
            ld_reg(ops, T0, a_reg);
        }
        if cached_host(b_reg).is_none() {
            ld_reg(ops, T1, b_reg);
        }
        dynasm!(ops ; .arch aarch64 ; .u32 word);
        if logical && set_flags {
            logical_flags(
                ops,
                if is_test {
                    T2
                } else {
                    dst.and_then(cached_host).unwrap_or(T2)
                },
                carry,
            );
        } else if !logical && (is_test || set_flags) {
            write_alu_flags(ops);
        }
        if let (Some(guest), false, None) = (dst, is_test, dst.and_then(cached_host)) {
            st_reg(ops, guest, T2);
        }
        return;
    }
    if !a_ready && ALU_LATE_LOAD {
        emit_value(ops, T0, a);
    }
    // `add/sub/cmp/cmn rX, rY, #imm` fits the A64 immediate form, so the constant never needs a
    // register: the whole operation becomes one instruction, and `T1` stays free.
    if !rhs_ready
        && let Some(Value::Imm(imm)) = b
        && matches!(op, AluOp::Add | AluOp::Cmn | AluOp::Sub | AluOp::Cmp)
    {
        let sub = matches!(op, AluOp::Sub | AluOp::Cmp);
        let keep_flags = is_test || set_flags;
        // The result can go straight into the destination's home register, which drops the `mov`
        // that `st_reg` would otherwise emit; see `ALU_DST_HOME_IMM`.
        let home = if ALU_DST_HOME_IMM && !is_test {
            dst.and_then(cached_host)
        } else {
            None
        };
        let rd = home.unwrap_or(if is_test { 31 } else { T2 });
        if let Some(word) = enc_add_sub_imm(false, sub, keep_flags, rd, T0, imm) {
            dynasm!(ops ;
 .arch aarch64 ;
 .u32 word);
            if keep_flags {
                write_alu_flags(ops);
            }
            if let (Some(guest), false, None) = (dst, is_test, home) {
                st_reg(ops, guest, T2);
            }
            return;
        }
    }
    if !rhs_ready {
        if let Some(rhs) = b {
            emit_value(ops, T1, rhs);
        }
    }
    match op {
        AluOp::And | AluOp::Tst => dynasm!(ops ;
 .arch aarch64 ;
 and W(T2), W(T0), W(T1)),
        AluOp::Eor | AluOp::Teq => dynasm!(ops ;
 .arch aarch64 ;
 eor W(T2), W(T0), W(T1)),
        AluOp::Orr => dynasm!(ops ;
 .arch aarch64 ;
 orr W(T2), W(T0), W(T1)),
        AluOp::Bic => dynasm!(ops ;
 .arch aarch64 ;
 bic W(T2), W(T0), W(T1)),
        AluOp::Mov => dynasm!(ops ;
 .arch aarch64 ;
 mov W(T2), W(T0)),
        AluOp::Mvn => dynasm!(ops ;
 .arch aarch64 ;
 orn W(T2), wzr, W(T0)),
        AluOp::Add | AluOp::Cmn => {
            if is_test {
                dynasm!(ops ;
 .arch aarch64 ;
 adds wzr, W(T0), W(T1));
                write_alu_flags(ops);
            } else {
                if set_flags {
                    dynasm!(ops ; .arch aarch64 ; adds W(T2), W(T0), W(T1));
                    write_alu_flags(ops);
                } else {
                    // Lazy guest NZCV may still live in PSTATE.
                    dynasm!(ops ; .arch aarch64 ; add W(T2), W(T0), W(T1));
                }
            }
        }
        AluOp::Sub | AluOp::Cmp => {
            if is_test {
                dynasm!(ops ;
 .arch aarch64 ;
 subs wzr, W(T0), W(T1));
                write_alu_flags(ops);
            } else {
                if set_flags {
                    dynasm!(ops ; .arch aarch64 ; subs W(T2), W(T0), W(T1));
                    write_alu_flags(ops);
                } else {
                    dynasm!(ops ; .arch aarch64 ; sub W(T2), W(T0), W(T1));
                }
            }
        }
        AluOp::Rsb => {
            if set_flags {
                dynasm!(ops ; .arch aarch64 ; subs W(T2), W(T1), W(T0));
                write_alu_flags(ops);
            } else {
                dynasm!(ops ; .arch aarch64 ; sub W(T2), W(T1), W(T0));
            }
        }
        AluOp::Adc => {
            sync_pstate(ops, false);
            if set_flags {
                dynasm!(ops ; .arch aarch64 ; adcs W(T2), W(T0), W(T1));
                write_alu_flags(ops);
            } else {
                dynasm!(ops ; .arch aarch64 ; adc W(T2), W(T0), W(T1));
            }
        }
        AluOp::Sbc => {
            sync_pstate(ops, false);
            if set_flags {
                dynasm!(ops ; .arch aarch64 ; sbcs W(T2), W(T0), W(T1));
                write_alu_flags(ops);
            } else {
                dynasm!(ops ; .arch aarch64 ; sbc W(T2), W(T0), W(T1));
            }
        }
        AluOp::Rsc => {
            sync_pstate(ops, false);
            if set_flags {
                dynasm!(ops ; .arch aarch64 ; sbcs W(T2), W(T1), W(T0));
                write_alu_flags(ops);
            } else {
                dynasm!(ops ; .arch aarch64 ; sbc W(T2), W(T1), W(T0));
            }
        }
    }
    if logical && set_flags {
        if std::env::var("RYN_JIT_DEBUG").is_ok() {
            let tag = match carry {
                Carry::Keep => "keep".to_string(),
                Carry::Const(v) => format!("const {v}"),
                Carry::Reg(r) => format!("reg t{r}"),
            };
            eprintln!("alu {op:?} a={a:?} b={b:?} carry={tag}");
        }
        logical_flags(ops, T2, carry);
    }
    if let (Some(dst), false) = (dst, is_test) {
        st_reg(ops, dst, T2);
    }
}

fn branch_cond(ops: &mut Asm, cond: u32, label: dynasmrt::DynamicLabel) {
    match cond {
        0 => dynasm!(ops ;
 .arch aarch64 ;
 b.eq => label),
        1 => dynasm!(ops ;
 .arch aarch64 ;
 b.ne => label),
        2 => dynasm!(ops ;
 .arch aarch64 ;
 b.cs => label),
        3 => dynasm!(ops ;
 .arch aarch64 ;
 b.cc => label),
        4 => dynasm!(ops ;
 .arch aarch64 ;
 b.mi => label),
        5 => dynasm!(ops ;
 .arch aarch64 ;
 b.pl => label),
        6 => dynasm!(ops ;
 .arch aarch64 ;
 b.vs => label),
        7 => dynasm!(ops ;
 .arch aarch64 ;
 b.vc => label),
        8 => dynasm!(ops ;
 .arch aarch64 ;
 b.hi => label),
        9 => dynasm!(ops ;
 .arch aarch64 ;
 b.ls => label),
        10 => dynasm!(ops ;
 .arch aarch64 ;
 b.ge => label),
        11 => dynasm!(ops ;
 .arch aarch64 ;
 b.lt => label),
        12 => dynasm!(ops ;
 .arch aarch64 ;
 b.gt => label),
        13 => dynasm!(ops ;
 .arch aarch64 ;
 b.le => label),
        14 => dynasm!(ops ;
 .arch aarch64 ;
 b => label),
        _ => {}
    }
}
fn inverse_cond(cond: u32) -> u32 {
    match cond {
        0 => 1,
        1 => 0,
        2 => 3,
        3 => 2,
        4 => 5,
        5 => 4,
        6 => 7,
        7 => 6,
        8 => 9,
        9 => 8,
        10 => 11,
        11 => 10,
        12 => 13,
        13 => 12,
        _ => 14,
    }
}
// ---- Entry points ----
pub fn compile<M: Memory>(
    block: &BasicBlock,
    thumb: bool,
    windows: [Option<FastWindow>; MAX_WINDOWS],
    arena: &mut CodeArena,
) -> Option<JitBlock> {
    compile_with_options::<M>(block, thumb, windows, arena, super::X64Options::default())
}
pub fn compile_with_options<M: Memory>(
    block: &BasicBlock,
    thumb: bool,
    windows: [Option<FastWindow>; MAX_WINDOWS],
    arena: &mut CodeArena,
    options: super::X64Options,
) -> Option<JitBlock> {
    compile_body::<M>(&[block], thumb, windows, arena, options, None)
}
pub fn compile_dispatch<M: Memory>(
    block: &BasicBlock,
    index: u8,
    targets: &[super::X64DispatchTarget],
    thumb: bool,
    windows: [Option<FastWindow>; MAX_WINDOWS],
    arena: &mut CodeArena,
    options: super::X64Options,
) -> Option<JitBlock> {
    if targets.len() != 8 || index == 15 {
        return None;
    }
    compile_body::<M>(
        &[block],
        thumb,
        windows,
        arena,
        options,
        Some((index, targets)),
    )
}
/// Multi-block fusion for *call returns*: `mov lr, #ret; b callee` in the head, the callee's own
/// straight-line body ending in `bx lr`, and the block the call returns into.
///
/// The trace is built by [`crate::cpu::translate_call_return_trace`], which only hands over this
/// shape when the callee is branch-free, never writes `r14`, cannot fault before its return, and
/// really does return to the head's `next_pc`. That makes the fusion a straight-line concatenation:
/// the `b callee` and the `bx lr` both disappear, and the part boundary costs nothing at all. The
/// unfused shape still exists for every budget, so anything else (a native-divide trace, which
/// shares this entry point) compiles the head alone exactly as before.
fn compile_call_return<M: Memory>(
    blocks: &[&BasicBlock],
    thumb: bool,
    windows: [Option<FastWindow>; MAX_WINDOWS],
    arena: &mut CodeArena,
    options: super::X64Options,
) -> Option<JitBlock> {
    let head = *blocks.first()?;
    let debug = std::env::var("RYN_CR_DEBUG").is_ok();
    if debug {
        eprintln!(
            "call-return trace at {:#x}: {} parts, tail {:?}",
            head.start_pc,
            blocks.len(),
            head.ops.last().map(|op| std::mem::discriminant(op))
        );
    }
    let head_only =
        |arena: &mut CodeArena| compile_body::<M>(&[head], thumb, windows, arena, options, None);
    if !CALL_RETURN_FUSION || blocks.len() < 3 {
        return head_only(arena);
    }
    let return_pc = match head.ops.get(head.ops.len().checked_sub(2)?) {
        Some(IrOp::Alu {
            op: AluOp::Mov,
            dst: Some(14),
            a: Value::Imm(pc),
            b: None,
            set_flags: false,
        }) => *pc,
        _ => return head_only(arena),
    };
    let callee_pc = match head.ops.last() {
        Some(IrOp::Jump {
            target: Value::Imm(pc),
        }) => *pc,
        _ => return head_only(arena),
    };
    if callee_pc != blocks[1].start_pc || return_pc != blocks[0].next_pc {
        return head_only(arena);
    }
    let mut parts: Vec<BasicBlock> = Vec::with_capacity(blocks.len());
    for (index, part) in blocks.iter().enumerate() {
        let last = index + 1 == blocks.len();
        if last {
            parts.push((*part).clone());
            continue;
        }
        let next = blocks[index + 1];
        // Three tails are legitimate, and each is checked against the part that follows it:
        //
        // * the call itself (`b callee`) — the callee's part is emitted right after this one, so the
        //   jump goes away;
        // * the callee's `bx lr` — it returns to the next part, which the recording proved is the
        //   return site, so the indirect branch goes away and the callee falls through *into* its
        //   caller;
        // * an unrolled trace's inverted `bne`: the *not-taken* side is the loop's continuation,
        //   which `compile_body` emits as the fallthrough; the taken side leaves the body. That tail
        //   has to stay in place, so it is kept rather than dropped.
        //
        // Anything else keeps the unfused shape: the driver must still be handed a compilable head.
        let mut keep_whole = false;
        let drop_tail = match (*part).ops.last() {
            Some(IrOp::Jump {
                target: Value::Imm(target),
            }) => *target == next.start_pc,
            Some(IrOp::JumpExchange {
                target: Value::Reg(14),
            }) => next.start_pc == return_pc,
            Some(IrOp::BranchConditional { cond, .. }) => {
                keep_whole = *cond < 14 && next.start_pc == (*part).next_pc;
                keep_whole
            }
            _ => false,
        };
        if keep_whole {
            parts.push((*part).clone());
            continue;
        }
        if !drop_tail || (*part).ops.len() < 2 {
            return head_only(arena);
        }
        parts.push(BasicBlock {
            ops: (*part).ops[..(*part).ops.len() - 1].to_vec(),
            ..(*part).clone()
        });
    }
    let refs: Vec<&BasicBlock> = parts.iter().collect();
    if debug {
        eprintln!("  -> fused into {} parts", refs.len());
    }
    compile_body::<M>(&refs, thumb, windows, arena, options, None)
}
/// A tail `b <successor>` whose successor is a block of its own is compiled as one body: the jump/// becomes a fallthrough and both blocks share one cache entry and one frame.////// The unfused shape still exists at every budget, so anything that does not fit the shape (a jump/// into another part, a tail that is not a plain `b`) falls back to the head-only compilation/// instead of answering `None` — the driver would otherwise drop the JIT for this PC.
fn compile_jump_through<M: Memory>(
    blocks: &[&BasicBlock],
    thumb: bool,
    windows: [Option<FastWindow>; MAX_WINDOWS],
    arena: &mut CodeArena,
    options: super::X64Options,
) -> Option<JitBlock> {
    let head = *blocks.first()?;
    let head_only =
        |arena: &mut CodeArena| compile_body::<M>(&[head], thumb, windows, arena, options, None);
    if blocks.len() < 2 {
        return head_only(arena);
    }
    let mut parts: Vec<BasicBlock> = Vec::with_capacity(blocks.len());
    for (index, part) in blocks.iter().enumerate() {
        let last = index + 1 == blocks.len();
        if last {
            parts.push((*part).clone());
            continue;
        }
        // Only an unconditional `b <next part>` disappears: its successor is emitted right here.        // A conditionally-executed tail (`Cond` pointing at the jump) has no such successor path —        // not taking the jump leaves at the block's own `next_pc` — so it stays unfused.
        let tail = (*part).ops.len().saturating_sub(1);
        if (*part).ops.iter().enumerate().any(|(index, op)| {
            matches!(op, IrOp::Cond {
 skip, .. }
 if index + 1 + usize::from(*skip) >= tail)
        }) {
            return head_only(arena);
        }
        match (*part).ops.last() {
            Some(IrOp::Jump {
                target: Value::Imm(target),
            }) if *target == blocks[index + 1].start_pc => {}
            _ => return head_only(arena),
        }
        parts.push(BasicBlock {
            ops: (*part).ops[..(*part).ops.len() - 1].to_vec(),
            ..(*part).clone()
        });
    }
    let refs: Vec<&BasicBlock> = parts.iter().collect();
    compile_body::<M>(&refs, thumb, windows, arena, options, None)
}
pub fn compile_with_trace<M: Memory>(
    blocks: &[&BasicBlock],
    thumb: bool,
    windows: [Option<FastWindow>; MAX_WINDOWS],
    arena: &mut CodeArena,
    options: super::X64Options,
) -> Option<JitBlock> {
    compile_call_return::<M>(blocks, thumb, windows, arena, options)
}
pub fn compile_with_jump_through<M: Memory>(
    blocks: &[&BasicBlock],
    thumb: bool,
    windows: [Option<FastWindow>; MAX_WINDOWS],
    arena: &mut CodeArena,
    options: super::X64Options,
) -> Option<JitBlock> {
    compile_jump_through::<M>(blocks, thumb, windows, arena, options)
}
pub fn compile_with_fallthrough_trace<M: Memory>(
    blocks: &[&BasicBlock],
    thumb: bool,
    windows: [Option<FastWindow>; MAX_WINDOWS],
    arena: &mut CodeArena,
    options: super::X64Options,
) -> Option<JitBlock> {
    compile_fallthrough::<M>(blocks, thumb, windows, arena, options)
}
/// A trace whose parts continue at their own `next_pc` — the shape a conditional tail leaves behind/// when the branch is not taken. Fusing it means the intermediate part's `BranchConditional` keeps/// its taken edge as a link site while the not-taken edge falls straight into the next part, so the/// part boundary costs `msr nzcv; b.!cond; cmp; b.gt` instead of a full block entry and exit.////// As with jump-through, anything that does not fit the shape falls back to compiling the head/// alone rather than answering `None`: `None` would make the driver drop the JIT for this PC.
fn compile_fallthrough<M: Memory>(
    blocks: &[&BasicBlock],
    thumb: bool,
    windows: [Option<FastWindow>; MAX_WINDOWS],
    arena: &mut CodeArena,
    options: super::X64Options,
) -> Option<JitBlock> {
    let head = *blocks.first()?;
    let head_only =
        |arena: &mut CodeArena| compile_body::<M>(&[head], thumb, windows, arena, options, None);
    if blocks.len() < 2 {
        return head_only(arena);
    }
    for (index, part) in blocks.iter().enumerate() {
        if index + 1 == blocks.len() {
            break;
        }
        let next = blocks[index + 1];
        // A `Cond` that skips over the tail has no fallthrough path of its own: not taking the
        // conditional instruction leaves at the part's own `next_pc`, not at the branch.
        let tail = (*part).ops.len().saturating_sub(1);
        if (*part)            .ops            .iter()
            .enumerate()
            .any(|(index, op)| {
                matches!(op, IrOp::Cond { skip, .. } if index + 1 + usize::from(*skip) >= tail)
            }
)        {
            return head_only(arena);
        }
        match (*part).ops.last() {
            // `cond == 14` is an unconditional branch: the not-taken side never runs.
            Some(IrOp::BranchConditional {
                cond,
                target: Value::Imm(target),
            }) if *cond < 14 && *target != next.start_pc => {}
            _ => return head_only(arena),
        }
        // The part has to fall through to the next part's entry, which is the whole point.
        if (*part).next_pc != next.start_pc {
            return head_only(arena);
        }
    }
    let refs: Vec<&BasicBlock> = blocks.iter().copied().collect();
    compile_body::<M>(&refs, thumb, windows, arena, options, None)
}
