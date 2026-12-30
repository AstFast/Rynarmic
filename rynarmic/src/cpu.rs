//! The CPU shell: fetch, decode, execute, advance PC.
//!
//! Two paths are offered: `step` decodes and executes one instruction at a time, while `run_cached`
//! goes through the basic-block cache and prefers JIT code. A cache miss translates a block; a block
//! that cannot be compiled falls back to the IR interpreter.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "wasm-backend")]
use crate::backend::wasm::{WasmBackend, WasmLayout, WasmRuntime, WasmStop};
use crate::backend::{self, CodeArena, ExchangeSlot, JitBlock, JitFn, X64Options};
use crate::block::{self, BasicBlock, Translation};
use crate::common::bits::cond_holds;
use crate::decoder::{self, DecodeError};
use crate::executor::{Executor, Flow};
use crate::ir::IrOp;
use crate::memory::{AccessFault, AccessKind, Memory};
use crate::state::ArmState;

/// Timing of the most recent capacity recycle; available only with `cache-profile`.
#[cfg(feature = "cache-profile")]
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeCacheRecycleProfile {
    pub cached_slots: usize,
    pub scanned_slots: usize,
    pub native_blocks: usize,
    pub retired_blocks: usize,
    pub link_buckets: usize,
    pub scan: std::time::Duration,
    pub links: std::time::Duration,
    pub blocks: std::time::Duration,
    pub arena: std::time::Duration,
    pub total: std::time::Duration,
}

#[cfg(feature = "cache-profile")]
#[derive(Clone, Copy, Debug)]
pub struct NativeCacheReclaimProfile {
    pub blocks: usize,
    pub elapsed: std::time::Duration,
}

/// Timing of a native compilation attempt. Deferred blocks do not update this record.
#[cfg(feature = "cache-profile")]
#[derive(Clone, Copy, Debug)]
pub struct NativeCompileProfile {
    pub sequence: u64,
    pub guest_pc: u32,
    pub produced_code: bool,
    pub prepare: std::time::Duration,
    pub trace: std::time::Duration,
    pub emit: std::time::Duration,
    pub register: std::time::Duration,
    pub total: std::time::Duration,
    pub backend: Option<backend::NativeEmitProfile>,
}

/// Something that happened during execution and needs the host's attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExceptionKind {
    UndefinedInstruction(u32),
    UnsupportedInstruction(DecodeError),
    SoftwareInterrupt(u32),
    Breakpoint(u32),
    /// An access or a fetch reached an address the host cannot serve (reported through
    /// [`Memory::set_fault_flag`]).
    ///
    /// `addr` and `kind` come from [`Memory::take_fault`]; the caller reads the PC at the point of
    /// failure from `state.pc()`. The interpreter is exact to the instruction; the JIT path is exact
    /// to the **block start**, since a block keeps no per-instruction PC — the same convention
    /// dynarmic uses.
    AccessFault {
        addr: u32,
        kind: AccessKind,
    },
}

impl core::fmt::Display for ExceptionKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ExceptionKind::UndefinedInstruction(enc) => {
                write!(f, "undefined instruction at {enc:#010x}")
            }
            ExceptionKind::UnsupportedInstruction(err) => write!(f, "{err}"),
            ExceptionKind::SoftwareInterrupt(imm) => write!(f, "swi #{imm:#x}"),
            ExceptionKind::Breakpoint(imm) => write!(f, "bkpt #{imm:#x}"),
            ExceptionKind::AccessFault { addr, kind } => {
                write!(
                    f,
                    "{} fault at {addr:#010x}",
                    match kind {
                        AccessKind::Fetch => "prefetch",
                        AccessKind::Read => "read",
                        AccessKind::Write => "write",
                    }
                )
            }
        }
    }
}

impl std::error::Error for ExceptionKind {}

/// The result of a single step, for the caller to observe (statistics, breakpoints, and so on).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepOutcome {
    /// An instruction executed normally.
    Executed,
    /// The instruction was skipped by its condition code, or was only the first half of a 32-bit
    /// Thumb instruction.
    Skipped,
}

/// The outcome of [`Cpu::run_wasm`].
#[cfg(feature = "wasm-backend")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WasmExecution {
    /// Guest instructions executed, as the module charged for them.
    pub executed: u64,
    /// Why the call returned.
    pub stop: WasmStop,
    /// The exception the interpreter raised, if any; a side exit also shows up here as an
    /// [`ExceptionKind::AccessFault`] so that a host written against the older API still sees it.
    pub exception: Option<ExceptionKind>,
}

/// How many slots the single-step path's decode cache holds.
///
/// Direct mapping is enough: the PCs the single-step path visits cluster in a small range (a
/// function body plus its loop), so 512 slots hold a whole stretch of hot code, and a collision only
/// degrades to decoding again.
const STEP_CACHE_SLOTS: usize = 512;

/// The decode result for one instruction, reused by the single-step path.
///
/// **The key includes the instruction word itself**, not just the address, so a guest that rewrites
/// its code invalidates the entry automatically, with no explicit invalidation call. `pc` is part of
/// the key too, because PC-relative addressing is folded into an absolute address at decode time.
struct StepEntry {
    valid: bool,
    pc: u32,
    inst: u32,
    /// bit0 = Thumb, bit1 = the condition held (both outcomes of a conditional execution are
    /// cached separately)
    flags: u8,
    /// What r15 reads during execution (ARM = pc+8, Thumb = (pc+4) & !3)
    pc_during: u32,
    next_pc: u32,
    ops: Vec<IrOp>,
}

impl StepEntry {
    fn new() -> Self {
        Self {
            valid: false,
            pc: 0,
            inst: 0,
            flags: 0,
            pc_during: 0,
            next_pc: 0,
            ops: Vec::new(),
        }
    }
}

/// The direct-mapped index into the decode cache.
///
/// Both the instruction word and the pc take part: the former makes an entry invalidate itself when
/// the code is rewritten, the latter keeps PC-relative addressing (folded into absolute addresses at
/// decode time) from landing on the wrong address.
fn step_slot(pc: u32, inst: u32, code: u8) -> usize {
    let mut h = pc.wrapping_mul(0x9E37_79B1) ^ inst ^ ((code as u32) << 24);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2545_F491);
    ((h ^ (h >> 13)) as usize) & (STEP_CACHE_SLOTS - 1)
}

pub struct Cpu<M: Memory> {
    pub state: ArmState,
    pub memory: M,
    /// The first halfword of a Thumb `BL`/`BLX` (address, encoding), waiting for the second half to
    /// pair it with.
    pending_thumb_bl: Option<(u32, u16)>,
    /// An IR buffer reused per instruction, so nothing is allocated per step.
    scratch: Vec<IrOp>,
    /// Whether to attempt compiling basic blocks to machine code.
    jit_enabled: bool,
    /// How many more new blocks may be compiled this turn; `None` means no limit.
    ///
    /// Compilation happens on the executing thread, so compiling a few thousand blocks in one turn
    /// keeps the host busy for hundreds of milliseconds **inside a single call**, with the picture
    /// and the state both frozen. When the quota runs out, the remaining blocks are still decoded but
    /// produce no machine code (`entry` stays null, so they run on the interpreter) and are filled in
    /// next turn when the budget refreshes — the cost of entering a new scene is spread over several
    /// frames that way. Unlike `jit_enabled`, changing this does **not** clear the cache: it affects
    /// only future compilations, and already-compiled blocks keep running.
    compile_budget: Option<u32>,
    /// Whether to inline accesses inside a window as host `mov`s.
    ///
    /// The window base is an immediate baked into the machine code, so toggling this has to clear
    /// the cache.
    fastmem_enabled: bool,
    /// x64-only lowering policies; changing them invalidates compiled code.
    x64_options: X64Options,
    /// The previous block's entry, cached.
    ///
    /// In a tight loop (`bne` back to the block start) the PC is identical every round, so comparing
    /// it hits directly and saves the chain of dependent loads that computing the index, reading the
    /// slot and comparing the tag would cost.
    last_block: Option<LastBlock>,
    /// Owner of the compiled code.
    ///
    /// An entry address may not become invalid when its cache slot is overwritten: `last_block` can
    /// still point at this code after the slot was taken by another address, so ownership of the
    /// code lives here and the cache slot records only the entry address. The machine code itself
    /// lives in [`Core::code_arena`]'s mapping, so `Vec` reallocation moving the `JitBlock`
    /// structures does not invalidate it.
    jit_arena: Vec<JitBlock>,
    /// Inaccessible metadata from old native generations, freed in bounded batches on compilation.
    /// Their machine code has already been reset; these blocks must never be entered or linked.
    retired_jit: Vec<JitBlock>,
    /// The machine code itself: one block of memory appended to block by block.
    ///
    /// Once every block carried its own `mmap` plus `mprotect`, which was 62% of the per-block
    /// compilation cost (52 µs). With "a few mappings per process, everything else a byte copy" the
    /// cost of producing the same code fell from 35.2 µs to 0.82 µs.
    ///
    /// It lives as long as `jit_arena`: `invalidate_code_cache` clears the blocks first and only then
    /// rewinds the cursor.
    code_arena: CodeArena,
    /// The compiled-code ceiling; tests lower it to exercise the invalidation path.
    jit_arena_limit: usize,
    /// Every backpatchable link slot, registered across blocks.
    ///
    /// The slots live in their own blocks' heap allocations, so this table has to be cleared
    /// **before** `jit_arena`: on invalidation the slots are written back to "unlinked" while the
    /// code pages are still there to write to.
    link_sites: Vec<LinkSite>,
    /// Indices into `link_sites`, bucketed by "target (pc, thumb, source frame layout)".
    ///
    /// Without it `patch_links` would scan **every** link site for each block compiled, making
    /// compiling N blocks O(N²) — around 400 million comparisons at 20,000 blocks, a measurable
    /// share of cold compilation. The index is used only while compiling and never enters the hot
    /// path. The `frame` in the key is the **source** block's frame layout, because a backpatch
    /// happens only on edges where both sides lay out the frame the same way (a link jump skips the
    /// prologue).
    link_index: HashMap<(u32, bool, bool), Vec<usize>>,
    /// The single-step path's decode cache. Allocated lazily: a host that never calls `step()` does
    /// not pay for the memory.
    step_cache: Vec<StepEntry>,
    /// The direct-mapped basic-block cache: locate with `(pc >> 1) & MASK`, then compare the tag
    /// inside the slot. Direct mapping rather than a hash table, because a typical block is only 2 to
    /// 10 instructions and hashing would eat the gain.
    blocks: Vec<Option<BlockSlot>>,
    /// Each occupied index appears once; capacity resets only visit populated slots.
    occupied_block_indices: Vec<usize>,
    cached_blocks: usize,
    compiled_blocks: usize,
    /// Changes whenever native entries and their link slots are released.
    code_cache_generation: u64,
    native_cache_recycles: u64,
    #[cfg(feature = "cache-profile")]
    last_native_cache_recycle_profile: Option<NativeCacheRecycleProfile>,
    #[cfg(feature = "cache-profile")]
    last_native_cache_reclaim_profile: Option<NativeCacheReclaimProfile>,
    #[cfg(feature = "cache-profile")]
    native_compile_sequence: u64,
    #[cfg(feature = "cache-profile")]
    last_native_compile_profile: Option<NativeCompileProfile>,
    /// The WebAssembly backend, when a host has installed one (see [`Cpu::set_wasm_runtime`]).
    ///
    /// `None` — the state on every platform, including `wasm32`, unless a host opts in — means the
    /// WebAssembly path does not exist as far as this `Cpu` is concerned and everything runs on the
    /// interpreter exactly as before.
    #[cfg(feature = "wasm-backend")]
    wasm: Option<Box<WasmBackend>>,
    /// Whether [`Cpu::run_wasm`] hands blocks without a compiled region back as
    /// [`WasmStop::Fallback`] instead of interpreting them here.
    ///
    /// Off by default so every existing host keeps the in-crate interpreter; a host with a faster
    /// interpreter of its own turns it on via [`Cpu::set_wasm_handback`].
    #[cfg(feature = "wasm-backend")]
    wasm_handback: bool,
}

/// One link site waiting to be backpatched.
#[derive(Clone, Copy)]
struct LinkSite {
    /// The slot's heap address, referenced as an immediate from the machine code.
    slot: *const AtomicU64,
    /// The target while unlinked (the source block's epilogue).
    stub: u64,
    /// The successor block's guest address and instruction set.
    target_pc: u32,
    thumb: bool,
    /// The source block's frame layout class; only matching frames may link (see
    /// `emit_link_site`).
    frame: bool,
}

/// What the driver has to remember after a successful compilation.
#[derive(Clone, Copy)]
struct CompiledEntry {
    /// The function entry (prologue).
    entry: *const u8,
    /// The block body's entry (past the prologue), where a link jump lands.
    body: *const u8,
    /// The frame layout class.
    frame: bool,
    /// The inline-cache slot of an exchange terminator.
    exchange: *const ExchangeSlot,
}

impl CompiledEntry {
    const NONE: CompiledEntry = CompiledEntry {
        entry: std::ptr::null(),
        body: std::ptr::null(),
        frame: false,
        exchange: std::ptr::null(),
    };
}

/// The result of one block lookup: everything needed to run a block.
#[derive(Clone, Copy)]
struct Loaded {
    /// The machine-code entry (prologue); null means there is no JIT version and the interpreter
    /// runs it.
    entry: *const u8,
    /// The block body's entry (past the prologue), where static links and the inline cache land.
    body: *const u8,
    /// The frame layout class: a jump into a body is only allowed between matching frames.
    frame: bool,
    /// The inline-cache slot of an exchange terminator; null means this block has no exchange
    /// branch.
    exchange: *const ExchangeSlot,
}

impl Loaded {
    /// Interpreted only: there is no JIT version.
    const INTERPRETED: Loaded = Loaded {
        entry: std::ptr::null(),
        body: std::ptr::null(),
        frame: false,
        exchange: std::ptr::null(),
    };
}

/// The fast-hit information for the previous block.
#[derive(Clone, Copy)]
struct LastBlock {
    pc: u32,
    thumb: bool,
    loaded: Loaded,
}

/// The ceiling on compiled code: reaching it recycles native code while retaining decoded IR.
const JIT_ARENA_LIMIT: usize = 16384;

struct BlockSlot {
    tag: u64,
    /// Entry/body/exchange are usable only in this native generation. Old raw pointers can remain
    /// in retained IR slots after recycling; validate before returning or patching any of them.
    native_generation: u64,
    /// The entry for `native_generation`; null or an expired generation uses the interpreter.
    ///
    /// Sitting first in the structure is deliberate: the hot path reads only `tag`/`entry`/`count`,
    /// and those three fields share one cache line, so running a block does not have to chase
    /// `BasicBlock`'s heap pointer.
    entry: *const u8,
    /// How many guest instructions the block holds.
    count: u32,
    /// The sequential exit. Needed only by the interpreter path and for locating an exception.
    next_pc: u32,
    /// The compiled body's entry (past the prologue).
    ///
    /// A link site may be registered **after** its target block was compiled (which is what happens
    /// when a `b` jumps backwards), and by then there is no "a new block was compiled" event to
    /// trigger the backpatch, so registration also looks the cache slot up.
    body: *const u8,
    /// The body's frame layout class, compared against a link site when backpatching.
    frame: bool,
    /// The inline-cache slot of an exchange terminator (null means this block has no exchange
    /// branch).
    exchange: *const ExchangeSlot,
    /// `None` means this address cannot form a block and has to be single-stepped.
    ///
    /// Caching a failed translation matters: a translation allocates a `Vec`, and such an address is
    /// retried every time it is passed. Uncached, code dense with conditional branches measured
    /// 3.8 MIPS — seven times slower than plain single-stepping.
    block: Option<Box<BasicBlock>>,
    /// This block awaits compilation after quota exhaustion (see [`Cpu::set_compile_budget`]).
    /// Expiration after native recycling is tracked independently by `native_generation`.
    ///
    /// It has to be recorded: once the budget refreshes, compilation has to be allowed, or the
    /// block gets cached as "this address cannot be compiled" forever and that block runs on the
    /// interpreter from then on.
    denied: bool,
}

impl BlockSlot {
    #[inline]
    fn has_current_native(&self, generation: u64) -> bool {
        self.native_generation == generation && !self.entry.is_null()
    }

    #[inline]
    fn awaits_compilation(&self, generation: u64) -> bool {
        self.denied || (!self.entry.is_null() && self.native_generation != generation)
    }

    /// The cache entry for "this address can only be single-stepped".
    fn single_step(tag: u64) -> BlockSlot {
        BlockSlot {
            tag,
            entry: std::ptr::null(),
            native_generation: 0,
            count: 0,
            next_pc: 0,
            body: std::ptr::null(),
            frame: false,
            exchange: std::ptr::null(),
            block: None,
            denied: false,
        }
    }
}

/// How many cache slots there are (a power of two).
///
/// Indexing on the low bits alone would cover only `BLOCK_CACHE_SIZE * 2` bytes of address space:
/// 8 KiB at 4096 slots, while a real application image is hundreds of KiB, so two hot stretches
/// `0x14000` or `0x42000` apart would land in exactly the same slot. Under direct mapping they evict
/// each other every round, and the same blocks are translated and compiled over and over —
/// measured, 300 ms of virtual time produced 7911 compilations for only 2155 distinct blocks, the
/// hottest pair recompiling 68 times each, leaving the JIT 2.4 times slower than the interpreter.
/// 65536 slots cover 128 KiB and, with the high-bit folding below, hot
/// block collisions disappear.
const BLOCK_CACHE_SIZE: usize = 65536;
/// `log2(BLOCK_CACHE_SIZE)`, used for the folding; change it along with the slot count.
const CACHE_INDEX_BITS: u32 = 16;

enum X64Trace {
    CallReturn(Vec<BasicBlock>),
    NativeDiv(Vec<BasicBlock>),
    Fallthrough(Vec<BasicBlock>),
    Dispatch {
        index: u8,
        targets: Vec<crate::backend::X64DispatchTarget>,
    },
    JumpThrough(Vec<BasicBlock>),
}

#[inline]
fn translate_call_return_trace<M: Memory>(
    memory: &mut M,
    call: &BasicBlock,
    thumb: bool,
) -> Result<Option<Vec<BasicBlock>>, DecodeError> {
    use crate::ir::{AluOp, Value};

    if thumb || call.ops.len() < 2 {
        return Ok(None);
    }
    let (
        Some(IrOp::Jump {
            target: Value::Imm(callee_pc),
        }),
        Some(IrOp::Alu {
            op: AluOp::Mov,
            dst: Some(14),
            a: Value::Imm(return_pc),
            b: None,
            set_flags: false,
        }),
    ) = (call.ops.last(), call.ops.get(call.ops.len() - 2))
    else {
        return Ok(None);
    };
    if *return_pc != call.next_pc {
        return Ok(None);
    }
    let callee = match block::translate(memory, *callee_pc, thumb)? {
        Translation::Block(block) => block,
        Translation::SingleStep => return Ok(None),
    };
    let returned = match block::translate(memory, call.next_pc, thumb)? {
        Translation::Block(block) => block,
        Translation::SingleStep => return Ok(None),
    };
    let callee_tail = &callee.ops[..callee.ops.len().saturating_sub(1)];
    if callee.has_cond
        || !matches!(
            callee.ops.last(),
            Some(IrOp::JumpExchange {
                target: Value::Reg(14)
            })
        )
        || callee_tail.iter().any(|op| {
            matches!(
                op,
                IrOp::Jump { .. }
                    | IrOp::BranchConditional { .. }
                    | IrOp::JumpExchange { .. }
                    | IrOp::Swi { .. }
                    | IrOp::Breakpoint { .. }
            ) || matches!(
                op,
                IrOp::Alu { dst: Some(14), .. }
                    | IrOp::Mul { dst: 14, .. }
                    | IrOp::MulHalf { dst: 14, .. }
                    | IrOp::MulWordHalf { dst: 14, .. }
                    | IrOp::Clz { dst: 14, .. }
                    | IrOp::Load { dst: 14, .. }
            )
        })
        || returned.instruction_count > 32
        || returned.ops.is_empty()
        || returned.ops[..returned.ops.len() - 1].iter().any(|op| {
            matches!(
                op,
                IrOp::Jump { .. }
                    | IrOp::BranchConditional { .. }
                    | IrOp::JumpExchange { .. }
                    | IrOp::Swi { .. }
                    | IrOp::Breakpoint { .. }
            )
        })
    {
        return Ok(None);
    }
    let mut blocks = vec![call.clone(), callee, returned];
    if matches!(blocks[2].ops.last(), Some(IrOp::BranchConditional { .. })) {
        let continuation = match block::translate(memory, blocks[2].next_pc, thumb) {
            Ok(Translation::Block(block)) => block,
            _ => return Ok(Some(blocks)),
        };
        let returns_to_call = matches!(
            continuation.ops.last(),
            Some(IrOp::Jump { target: Value::Imm(pc) }) if *pc == call.start_pc
        );
        if returns_to_call
            && continuation.instruction_count <= 32
            && !continuation.ops.is_empty()
            && !continuation.ops[..continuation.ops.len() - 1]
                .iter()
                .any(|op| {
                    matches!(
                        op,
                        IrOp::Jump { .. }
                            | IrOp::BranchConditional { .. }
                            | IrOp::JumpExchange { .. }
                            | IrOp::Swi { .. }
                            | IrOp::Breakpoint { .. }
                    )
                })
        {
            blocks.push(continuation);
        }
    }
    Ok(Some(blocks))
}

#[derive(Clone, Copy)]
struct DispatchFlags {
    value: u8,
    known: u8,
}

impl DispatchFlags {
    const N: u8 = 1;
    const Z: u8 = 2;
    const C: u8 = 4;
    const V: u8 = 8;

    fn cmp(a: u32, b: u32) -> Self {
        let result = a.wrapping_sub(b);
        Self {
            value: ((result >> 31) as u8 & 1)
                | (((result == 0) as u8) << 1)
                | (((a >= b) as u8) << 2)
                | ((((a ^ b) & (a ^ result) & 0x8000_0000) != 0) as u8) << 3,
            known: Self::N | Self::Z | Self::C | Self::V,
        }
    }

    fn test(value: u32) -> Self {
        Self {
            value: ((value >> 31) as u8 & 1) | (((value == 0) as u8) << 1),
            known: Self::N | Self::Z,
        }
    }

    fn holds(self, cond: u32) -> bool {
        let n = self.value & Self::N != 0;
        let z = self.value & Self::Z != 0;
        let c = self.value & Self::C != 0;
        let v = self.value & Self::V != 0;
        let known = |bit: u8| self.known & bit != 0;
        match cond {
            0 => known(Self::Z) && z,
            1 => known(Self::Z) && !z,
            2 => known(Self::C) && c,
            3 => known(Self::C) && !c,
            4 => known(Self::N) && n,
            5 => known(Self::N) && !n,
            6 => known(Self::V) && v,
            7 => known(Self::V) && !v,
            8 => known(Self::C | Self::Z) && c && !z,
            9 => known(Self::C | Self::Z) && (!c || z),
            10 => known(Self::N | Self::V) && n == v,
            11 => known(Self::N | Self::V) && n != v,
            12 => known(Self::N | Self::V | Self::Z) && !z && n == v,
            13 => known(Self::N | Self::V | Self::Z) && (z || n != v),
            _ => false,
        }
    }
}

enum DispatchStep {
    Next(u32, u32, crate::backend::X64DispatchFlags),
    Rejected,
}

#[allow(clippy::too_many_arguments)]
fn dispatch_step<M: Memory>(
    memory: &mut M,
    pc: u32,
    thumb: bool,
    entry_pc: u32,
    state_reg: u8,
    index_reg: u8,
    state: u32,
    index: u32,
) -> Result<DispatchStep, DecodeError> {
    use crate::ir::{AluOp, Value};

    let block = match block::translate(memory, pc, thumb)? {
        Translation::Block(block) => block,
        Translation::SingleStep => return Ok(DispatchStep::Rejected),
    };
    let Some(IrOp::BranchConditional { cond, target }) = block.ops.last() else {
        return Ok(DispatchStep::Rejected);
    };
    let Value::Imm(target) = target else {
        return Ok(DispatchStep::Rejected);
    };
    let mut flags = None;
    let mut exit_flags = crate::backend::X64DispatchFlags::Inherit;
    let mut recognized = false;
    for op in &block.ops[..block.ops.len() - 1] {
        match op {
            IrOp::Nop => {}
            IrOp::Alu {
                op: AluOp::And,
                dst: Some(dst),
                a: Value::Reg(src),
                b: Some(Value::Imm(7)),
                set_flags: _,
            } if pc == entry_pc && *src == state_reg && *dst == index_reg => {}
            IrOp::Alu {
                op: AluOp::Cmp,
                a: Value::Reg(reg),
                b: Some(Value::Imm(value)),
                set_flags: true,
                ..
            } if *reg == index_reg => {
                flags = Some(DispatchFlags::cmp(index, *value));
                if pc != entry_pc {
                    exit_flags = crate::backend::X64DispatchFlags::Compare {
                        value: *reg,
                        imm: *value,
                    };
                }
                recognized = true;
            }
            IrOp::Alu {
                op: AluOp::Tst,
                a: Value::Reg(reg),
                b: Some(Value::Imm(value)),
                set_flags: true,
                ..
            } if *reg == state_reg && value.is_power_of_two() => {
                flags = Some(DispatchFlags::test(state & *value));
                if pc != entry_pc {
                    exit_flags = crate::backend::X64DispatchFlags::Test {
                        value: *reg,
                        imm: *value,
                    };
                }
                recognized = true;
            }
            IrOp::Alu {
                set_flags: true, ..
            } => return Ok(DispatchStep::Rejected),
            IrOp::Alu {
                dst: Some(dst),
                set_flags: false,
                ..
            } if pc == entry_pc && *dst != state_reg && *dst != index_reg => {}
            IrOp::Alu { .. } => return Ok(DispatchStep::Rejected),
            IrOp::Load { dst, .. } if pc != entry_pc || *dst == state_reg || *dst == index_reg => {
                return Ok(DispatchStep::Rejected);
            }
            IrOp::Load { .. } if pc == entry_pc => {}
            IrOp::Load { .. } => return Ok(DispatchStep::Rejected),
            IrOp::Cond { .. }
            | IrOp::Mul { .. }
            | IrOp::MulLong { .. }
            | IrOp::MulHalf { .. }
            | IrOp::MulWordHalf { .. }
            | IrOp::Saturating { .. }
            | IrOp::Clz { .. }
            | IrOp::Swap { .. }
            | IrOp::Store { .. }
            | IrOp::StoreDouble { .. }
            | IrOp::LoadDouble { .. }
            | IrOp::LoadMultiple { .. }
            | IrOp::StoreMultiple { .. }
            | IrOp::Jump { .. }
            | IrOp::BranchConditional { .. }
            | IrOp::JumpExchange { .. }
            | IrOp::Swi { .. }
            | IrOp::Breakpoint { .. }
            | IrOp::ReadStatus { .. }
            | IrOp::WriteStatus { .. } => return Ok(DispatchStep::Rejected),
        }
    }
    if !recognized {
        return Ok(DispatchStep::Rejected);
    }
    let taken = flags.expect("recognized dispatch flags").holds(*cond);
    Ok(DispatchStep::Next(
        if taken { *target } else { block.next_pc },
        block.instruction_count,
        exit_flags,
    ))
}

fn translate_dispatch_trace<M: Memory>(
    memory: &mut M,
    entry: &BasicBlock,
    thumb: bool,
) -> Result<Option<(u8, Vec<crate::backend::X64DispatchTarget>)>, DecodeError> {
    use crate::ir::{AluOp, Value};

    if thumb || !matches!(entry.ops.last(), Some(IrOp::BranchConditional { .. })) {
        return Ok(None);
    }
    let Some(IrOp::Alu {
        op: AluOp::And,
        dst: Some(index_reg),
        a: Value::Reg(state_reg),
        b: Some(Value::Imm(7)),
        ..
    }) = entry.ops.iter().find(|op| {
        matches!(
            op,
            IrOp::Alu {
                op: AluOp::And,
                dst: Some(_),
                a: Value::Reg(_),
                b: Some(Value::Imm(7)),
                ..
            }
        )
    })
    else {
        return Ok(None);
    };
    if *index_reg == 15 || *state_reg == 15 || *index_reg == *state_reg {
        return Ok(None);
    }

    let mut targets = Vec::with_capacity(8);
    for index in 0..8u32 {
        let mut pc = entry.start_pc;
        let state = index;
        let mut current = index;
        let mut skipped = 0;
        let mut exit_flags = crate::backend::X64DispatchFlags::Inherit;
        for step in 0..16 {
            match dispatch_step(
                memory,
                pc,
                thumb,
                entry.start_pc,
                *state_reg,
                *index_reg,
                state,
                current,
            )? {
                DispatchStep::Next(next, charge, flags) => {
                    pc = next;
                    if step == 0 {
                        current = state & 7;
                    } else {
                        skipped += charge;
                        exit_flags = flags;
                    }
                }
                DispatchStep::Rejected if step > 0 => {
                    targets.push(crate::backend::X64DispatchTarget {
                        pc,
                        charge: skipped,
                        flags: exit_flags,
                    });
                    break;
                }
                DispatchStep::Rejected => return Ok(None),
            }
            if step == 15 {
                return Ok(None);
            }
        }
    }
    if targets.iter().all(|target| target.pc == targets[0].pc) {
        return Ok(None);
    }
    for target in &targets {
        let Translation::Block(_) = block::translate(memory, target.pc, thumb)? else {
            return Ok(None);
        };
    }
    Ok(Some((*index_reg, targets)))
}

const MAX_CALL_SELFLOOP_UNROLL_INSNS: u32 = 16;

fn unroll_call_return_trace(blocks: &mut Vec<BasicBlock>) {
    use crate::ir::Value;

    if blocks.len() != 3
        || blocks
            .iter()
            .map(|block| block.instruction_count)
            .sum::<u32>()
            > MAX_CALL_SELFLOOP_UNROLL_INSNS
        || blocks
            .iter()
            .any(|block| block.ops.iter().any(crate::ir::facts::may_fault))
    {
        return;
    }
    let call_pc = blocks[0].start_pc;
    let original = blocks[2].clone();
    let Some(IrOp::BranchConditional { cond, target }) = original.ops.last() else {
        return;
    };
    if *cond >= 14 || *target != Value::Imm(call_pc) {
        return;
    }
    let mut first = original.clone();
    let Some(IrOp::BranchConditional { cond, target, .. }) = first.ops.last_mut() else {
        unreachable!();
    };
    *cond ^= 1;
    *target = Value::Imm(original.next_pc);
    first.next_pc = call_pc;
    *blocks = vec![
        blocks[0].clone(),
        blocks[1].clone(),
        first,
        blocks[0].clone(),
        blocks[1].clone(),
        original,
    ];
}

fn translate_native_div_trace<M: Memory>(
    memory: &mut M,
    call: &BasicBlock,
    thumb: bool,
    options: X64Options,
) -> Result<Option<Vec<BasicBlock>>, DecodeError> {
    use crate::ir::{AluOp, Value};

    if thumb
        || call.has_cond
        || call.ops.len() < 2
        || !options.native_x64_div
        || options.x64_div_helper == 0
        || options.x64_div_charge == 0
    {
        return Ok(None);
    }
    let (
        Some(IrOp::Jump {
            target: Value::Imm(target),
        }),
        Some(IrOp::Alu {
            op: AluOp::Mov,
            dst: Some(14),
            a: Value::Imm(return_pc),
            b: None,
            set_flags: false,
        }),
    ) = (call.ops.last(), call.ops.get(call.ops.len() - 2))
    else {
        return Ok(None);
    };
    if *target != options.x64_div_helper || *return_pc != call.next_pc {
        return Ok(None);
    }
    let returned = match block::translate(memory, call.next_pc, thumb)? {
        Translation::Block(block) => block,
        Translation::SingleStep => return Ok(None),
    };
    if returned.instruction_count > 32
        || returned.ops.is_empty()
        || returned.ops[..returned.ops.len() - 1].iter().any(|op| {
            matches!(
                op,
                IrOp::Jump { .. }
                    | IrOp::BranchConditional { .. }
                    | IrOp::JumpExchange { .. }
                    | IrOp::Swi { .. }
                    | IrOp::Breakpoint { .. }
            )
        })
        || !matches!(
            returned.ops.last(),
            Some(IrOp::Jump { target: Value::Imm(pc) })
                | Some(IrOp::BranchConditional { target: Value::Imm(pc), .. })
            if *pc == call.start_pc
        )
    {
        return Ok(None);
    }
    Ok(Some(vec![call.clone(), returned]))
}

/// Translates up to eight original blocks along conditional fallthrough edges. A decode failure or
/// single-step successor ends the trace without discarding the prefix; no synthetic cache entries are made.
fn translate_fallthrough_trace<M: Memory>(
    memory: &mut M,
    initial: &BasicBlock,
    thumb: bool,
) -> Result<Vec<BasicBlock>, DecodeError> {
    use crate::ir::Value;

    let mut blocks = vec![initial.clone()];
    let mut seen = [initial.start_pc]
        .into_iter()
        .collect::<std::collections::HashSet<_>>();
    while blocks.len() < 8 {
        let Some(IrOp::BranchConditional { target, .. }) = blocks.last().unwrap().ops.last() else {
            break;
        };
        if matches!(target, Value::Imm(pc) if *pc < blocks.last().unwrap().start_pc) {
            break;
        }
        let pc = blocks.last().unwrap().next_pc;
        if !seen.insert(pc) {
            break;
        }
        match block::translate(memory, pc, thumb)? {
            Translation::Block(block) => {
                if matches!(block.ops.last(), Some(IrOp::BranchConditional { target: Value::Imm(target), .. }) if *target == block.start_pc)
                {
                    break;
                }
                blocks.push(block);
            }
            Translation::SingleStep => break,
        }
    }
    Ok(blocks)
}

/// Fuses one non-call unconditional jump with its branch successor. The successor keeps its own
/// entry flags, charge and fault PC; only the shared JIT frame is amortized.
fn translate_jump_through_trace<M: Memory>(
    memory: &mut M,
    initial: &BasicBlock,
    thumb: bool,
) -> Result<Option<Vec<BasicBlock>>, DecodeError> {
    use crate::ir::Value;

    let Some(IrOp::Jump {
        target: Value::Imm(target),
    }) = initial.ops.last()
    else {
        return Ok(None);
    };
    if *target == initial.start_pc
        || initial.instruction_count > 32
        || initial.ops.iter().any(|op| {
            crate::ir::facts::writes_reg(op, 14)
                || crate::ir::facts::writes_reg(op, 15)
                || matches!(op, IrOp::Swi { .. } | IrOp::Breakpoint { .. })
        })
    {
        return Ok(None);
    }
    let Translation::Block(successor) = block::translate(memory, *target, thumb)? else {
        return Ok(None);
    };
    if successor.instruction_count > 32
        || successor.ops.is_empty()
        || !matches!(
            successor.ops.last(),
            Some(IrOp::BranchConditional {
                target: Value::Imm(_),
                ..
            })
        )
        || successor.ops[..successor.ops.len() - 1]
            .iter()
            .any(|op| matches!(op, IrOp::Swi { .. } | IrOp::Breakpoint { .. }))
    {
        return Ok(None);
    }
    Ok(Some(vec![initial.clone(), successor]))
}

fn cache_index(pc: u32, thumb: bool) -> usize {
    // Thumb instructions are halfword-aligned and ARM word-aligned, so shift both right by one.
    // Taking only the low bits is the same as "address modulo 128 KiB" — precisely the stride
    // compiler layout produces most often — so the high bits are xor-ed in and the whole address
    // takes part in the decision. (A multiplicative hash will not do: an odd multiplier is a
    // bijection on the low sixteen bits, so no high-bit information gets in at all.)
    let h = pc >> 1;
    let mixed = h ^ (h >> CACHE_INDEX_BITS) ^ (h >> 26);
    ((mixed as usize) ^ ((thumb as usize) << (CACHE_INDEX_BITS - 1))) & (BLOCK_CACHE_SIZE - 1)
}

#[inline]
fn cache_tag(pc: u32, thumb: bool) -> u64 {
    (pc as u64) | ((thumb as u64) << 32)
}

impl<M: Memory> Cpu<M> {
    pub fn new(memory: M) -> Self {
        Self {
            state: ArmState::default(),
            memory,
            pending_thumb_bl: None,
            scratch: Vec::with_capacity(4),
            last_block: None,
            jit_arena: Vec::new(),
            retired_jit: Vec::new(),
            code_arena: backend::CodeArena::new(backend::MAX_ARENA_BYTES),
            jit_arena_limit: JIT_ARENA_LIMIT,
            link_sites: Vec::new(),
            link_index: HashMap::new(),
            jit_enabled: true,
            compile_budget: None,
            fastmem_enabled: true,
            x64_options: X64Options::default(),
            step_cache: Vec::new(),
            // The cache slots are allocated only once `run_cached` is used, so a purely
            // single-stepping host does not waste the memory
            blocks: Vec::new(),
            occupied_block_indices: Vec::new(),
            cached_blocks: 0,
            compiled_blocks: 0,
            code_cache_generation: 0,
            native_cache_recycles: 0,
            #[cfg(feature = "cache-profile")]
            last_native_cache_recycle_profile: None,
            #[cfg(feature = "cache-profile")]
            last_native_cache_reclaim_profile: None,
            #[cfg(feature = "cache-profile")]
            native_compile_sequence: 0,
            #[cfg(feature = "cache-profile")]
            last_native_compile_profile: None,
            #[cfg(feature = "wasm-backend")]
            wasm: None,
            #[cfg(feature = "wasm-backend")]
            wasm_handback: false,
        }
    }

    /// Executes straight from the decode cache where possible; `None` means a miss.
    ///
    /// The single-step path re-decodes one instruction on every `step()` (the A32 decoder is a large
    /// match, measured at about 21 ns per instruction, two fifths of the total cost). Decoding the
    /// same encoding at the same address over and over is pure waste: hot loops, function bodies and
    /// frequently used system-call stubs all come back to the same handful of PCs.
    fn try_step_cache(
        &mut self,
        pc: u32,
        inst: u32,
        thumb: bool,
        passed: bool,
    ) -> Option<Result<StepOutcome, ExceptionKind>> {
        let code = (thumb as u8) | ((passed as u8) << 1);
        let slot = step_slot(pc, inst, code);
        let entry = self.step_cache.get(slot)?;
        if !entry.valid || entry.pc != pc || entry.inst != inst || entry.flags != code {
            return None;
        }
        let during = entry.pc_during;
        let next = entry.next_pc;
        let empty = entry.ops.is_empty();
        // Matching the decode path: r15 during execution is the pipelined value
        self.state.set_pc(during);
        let flow = {
            let ops = &self.step_cache[slot].ops;
            Executor::new(&mut self.state, &mut self.memory).execute(ops)
        };
        Some(self.finish(flow, empty, next, pc))
    }

    /// Stores the operations just decoded in the cache (lazily allocated, overwritten when full).
    fn fill_step_cache(
        &mut self,
        pc: u32,
        inst: u32,
        thumb: bool,
        passed: bool,
        pc_during: u32,
        next_pc: u32,
    ) {
        if self.step_cache.is_empty() {
            self.step_cache = (0..STEP_CACHE_SLOTS).map(|_| StepEntry::new()).collect();
        }
        let code = (thumb as u8) | ((passed as u8) << 1);
        let slot = step_slot(pc, inst, code);
        let (cache, scratch) = (&mut self.step_cache, &self.scratch);
        let entry = &mut cache[slot];
        entry.valid = true;
        entry.pc = pc;
        entry.inst = inst;
        entry.flags = code;
        entry.pc_during = pc_during;
        entry.next_pc = next_pc;
        entry.ops.clear();
        entry.ops.extend_from_slice(scratch);
    }

    /// Hands the access-fault flag slot to the memory implementation and clears it.
    ///
    /// Rebound before every run: the host may move the `Cpu`, so the slot address must not be cached
    /// across calls.
    fn bind_fault_flag(&mut self) {
        self.state.fault = 0;
        let slot = &mut self.state.fault as *mut u32;
        self.memory.set_fault_flag(slot);
    }

    /// Turns a host-reported access fault into an exception, clearing the flag on the way.
    ///
    /// With `as_fetch` the kind is rewritten to [`AccessKind::Fetch`]: a fetch goes through the
    /// ordinary `read_u32` on the host side, so the memory implementation cannot tell "fetch" from
    /// "data read" — only the call site knows.
    fn take_memory_fault(&mut self, as_fetch: bool) -> ExceptionKind {
        let fault = self.memory.take_fault().unwrap_or(AccessFault {
            addr: self.state.pc(),
            kind: AccessKind::Read,
        });
        self.state.fault = 0;
        ExceptionKind::AccessFault {
            addr: fault.addr,
            kind: if as_fetch {
                AccessKind::Fetch
            } else {
                fault.kind
            },
        }
    }

    /// Executes one instruction (A32 or Thumb, as CPSR.T decides).
    pub fn step(&mut self) -> Result<StepOutcome, ExceptionKind> {
        self.bind_fault_flag();
        let pc = self.state.pc();

        if self.state.thumb() {
            self.step_thumb(pc)
        } else {
            self.step_arm(pc)
        }
    }

    fn step_thumb(&mut self, pc: u32) -> Result<StepOutcome, ExceptionKind> {
        let inst = self.memory.read_u16(pc);
        if self.state.fault != 0 {
            let kind = self.take_memory_fault(true);
            self.state.set_pc(pc);
            return Err(kind);
        }
        let flags = self.state.cpsr;

        // 32-bit Thumb: the prefix was stored, and this halfword completes the instruction
        if let Some((prefix_pc, prefix)) = self.pending_thumb_bl.take() {
            let ops = decoder::thumb::decode_bl_pair(prefix, inst, prefix_pc)
                .map_err(ExceptionKind::UnsupportedInstruction)?;
            self.state.set_pc((pc.wrapping_add(4)) & !3);
            return self.finish_with(&ops, pc.wrapping_add(2), pc);
        }
        if decoder::thumb::is_bl_prefix(inst) {
            // The first half is only a prefix: record it and advance to the next halfword, with no
            // execution effect
            self.pending_thumb_bl = Some((pc, inst));
            self.state.set_pc(pc.wrapping_add(2));
            return Ok(StepOutcome::Skipped);
        }

        let passed = cond_holds(
            ((inst >> 8) & 0xF) as u32,
            flags.n(),
            flags.z(),
            flags.c(),
            flags.v(),
        );
        if let Some(result) = self.try_step_cache(pc, inst as u32, true, passed) {
            return result;
        }
        self.scratch.clear();
        decoder::thumb::decode_into(inst, pc, passed, &mut self.scratch)
            .map_err(ExceptionKind::UnsupportedInstruction)?;
        // In Thumb state reading PC gives (instruction address + 4) with bit 1 cleared
        let during = (pc.wrapping_add(4)) & !3;
        let next_pc = pc.wrapping_add(2);
        self.state.set_pc(during);
        self.fill_step_cache(pc, inst as u32, true, passed, during, next_pc);
        self.finish_scratch(next_pc, pc)
    }

    fn step_arm(&mut self, pc: u32) -> Result<StepOutcome, ExceptionKind> {
        let inst = self.memory.read_u32(pc);
        if self.state.fault != 0 {
            let kind = self.take_memory_fault(true);
            self.state.set_pc(pc);
            return Err(kind);
        }
        let flags = self.state.cpsr;
        let cond = inst >> 28;
        let passed = cond == 0xF || cond_holds(cond, flags.n(), flags.z(), flags.c(), flags.v());
        if let Some(result) = self.try_step_cache(pc, inst, false, passed) {
            return result;
        }
        self.scratch.clear();
        decoder::a32::decode_into(inst, pc, passed, &mut self.scratch)
            .map_err(ExceptionKind::UnsupportedInstruction)?;
        // In A32 state reading PC gives (instruction address + 8)
        let during = pc.wrapping_add(8);
        let next_pc = pc.wrapping_add(4);
        self.state.set_pc(during);
        self.fill_step_cache(pc, inst, false, passed, during, next_pc);
        self.finish_scratch(next_pc, pc)
    }

    fn finish_scratch(
        &mut self,
        next_pc: u32,
        instruction_pc: u32,
    ) -> Result<StepOutcome, ExceptionKind> {
        let empty = self.scratch.is_empty();
        let flow = {
            let state = &mut self.state;
            let memory = &mut self.memory;
            Executor::new(state, memory).execute(&self.scratch)
        };
        self.finish(flow, empty, next_pc, instruction_pc)
    }

    fn finish_with(
        &mut self,
        ops: &[IrOp],
        next_pc: u32,
        instruction_pc: u32,
    ) -> Result<StepOutcome, ExceptionKind> {
        let empty = ops.is_empty();
        let flow = {
            let state = &mut self.state;
            let memory = &mut self.memory;
            Executor::new(state, memory).execute(ops)
        };
        self.finish(flow, empty, next_pc, instruction_pc)
    }

    fn finish(
        &mut self,
        flow: Flow,
        empty: bool,
        next_pc: u32,
        instruction_pc: u32,
    ) -> Result<StepOutcome, ExceptionKind> {
        match flow {
            Flow::Next => {
                self.state.set_pc(next_pc);
                if empty {
                    Ok(StepOutcome::Skipped)
                } else {
                    Ok(StepOutcome::Executed)
                }
            }
            Flow::Branch(target) => {
                self.state
                    .set_pc(ArmState::branch_target(self.state.thumb(), target));
                Ok(StepOutcome::Executed)
            }
            Flow::Exchange(target) => {
                self.state.cpsr.set_t(target & 1 != 0);
                self.state.set_pc(target & !1);
                Ok(StepOutcome::Executed)
            }
            Flow::Exception(kind) => {
                // On an exception PC goes back to the failing instruction and the host decides the
                // vector and the mode switch
                self.pending_thumb_bl = None;
                self.state.set_pc(instruction_pc);
                Err(kind)
            }
        }
    }

    /// Turns the JIT backend on or off. Toggling clears the block cache (the slots hold compiled
    /// machine code).
    pub fn set_jit_enabled(&mut self, enabled: bool) {
        if self.jit_enabled != enabled {
            self.jit_enabled = enabled;
            self.invalidate_code_cache();
        }
    }

    /// Sets the ceiling on compiled code, in blocks.
    ///
    /// Lowering it exercises the "arena full, so invalidate before compiling" path (the randomized
    /// differential tests use it to force invalidation), and it also serves a host with a small code
    /// budget. Toggling clears the cache, because the old blocks' entry addresses are about to
    /// become invalid.
    pub fn set_jit_arena_limit(&mut self, limit: usize) {
        self.jit_arena_limit = limit.max(1);
        self.invalidate_code_cache();
    }

    /// Turns inlined accesses on or off. On by default; with it off, every access goes through a
    /// host callback.
    ///
    /// The window base is an immediate compiled into the machine code, so toggling clears the code
    /// cache, for the same reason as [`Cpu::set_jit_enabled`].
    pub fn set_fastmem_enabled(&mut self, enabled: bool) {
        if self.fastmem_enabled != enabled {
            self.fastmem_enabled = enabled;
            self.invalidate_code_cache();
        }
    }

    /// Whether accesses inside a window are currently inlined.
    pub fn fastmem_enabled(&self) -> bool {
        self.fastmem_enabled
    }

    /// Sets x64-only lowering policies and clears compiled code when they change.
    ///
    /// Native division is opt-in because the helper address and its ABI are guest-specific. A zero
    /// helper address or charge leaves the software path in place.
    pub fn set_x64_options(&mut self, options: X64Options) {
        if self.x64_options != options {
            self.x64_options = options;
            self.invalidate_code_cache();
        }
    }

    /// The currently selected x64 lowering policies.
    /// Installs a WebAssembly backend, or removes the one that was there.
    ///
    /// **This is the only way the WebAssembly path becomes reachable.** Without it — on every
    /// platform, `wasm32` included — `Cpu` interprets, exactly as it did before the backend existed.
    /// The host supplies the engine by implementing
    /// [`WasmRuntime`](crate::backend::wasm::WasmRuntime); this crate never names one, so it keeps
    /// building for the host and for `wasm32-unknown-unknown` alike.
    ///
    /// `layout` is the memory contract the host will honour: where guest RAM lives in the module's
    /// linear memory, how big it is, which windows are inlinable and where `ArmState` sits. See
    /// [`WasmLayout`](crate::backend::wasm::WasmLayout).
    #[cfg(feature = "wasm-backend")]
    pub fn set_wasm_runtime(&mut self, runtime: Option<Box<dyn WasmRuntime>>, layout: WasmLayout) {
        self.wasm = runtime.map(|runtime| Box::new(WasmBackend::new(runtime, layout)));
    }

    /// Installs a pre-configured backend, or removes one. For tests and hosts that want to set the
    /// cache limits or the compile options.
    #[cfg(feature = "wasm-backend")]
    pub fn set_wasm_backend(&mut self, backend: Option<WasmBackend>) {
        self.wasm = backend.map(Box::new);
    }

    /// Whether a block without a compiled region is handed back to the caller instead of being
    /// interpreted by this crate ([`WasmStop::Fallback`]).
    ///
    /// Off by default. A host that turns this on serves the returned block with its own
    /// interpreter and re-enters [`Cpu::run_wasm`] when the PC reaches an entry listed by
    /// [`Cpu::wasm_region_entries`]; see [`Cpu::set_wasm_handback`].
    #[cfg(feature = "wasm-backend")]
    pub fn set_wasm_handback(&mut self, enabled: bool) {
        self.wasm_handback = enabled;
    }

    /// Entrance addresses `(pc, thumb)` of the cached compiled regions, if the WebAssembly backend
    /// is installed.
    ///
    /// A handback host polls this after [`WasmStop::Fallback`] and lets its own interpreter run
    /// until the PC reaches one of them, where the next [`Cpu::run_wasm`] call can enter compiled
    /// code again.
    #[cfg(feature = "wasm-backend")]
    pub fn wasm_region_entries(&self) -> Vec<(u32, bool)> {
        self.wasm
            .as_deref()
            .map(WasmBackend::region_entries)
            .unwrap_or_default()
    }

    /// Version of the cached-region entry set; changes when a region is installed, evicted,
    /// retired or invalidated. A handback host caches [`Cpu::wasm_region_entries`] against this so
    /// it can poll every sample without rebuilding its lookup table each time.
    #[cfg(feature = "wasm-backend")]
    pub fn wasm_region_version(&self) -> u64 {
        self.wasm
            .as_deref()
            .map(WasmBackend::region_version)
            .unwrap_or(0)
    }

    /// Records one demand request for `(pc, thumb)` without running guest code or touching
    /// [`Self::state`], letting a hot entry queue its region compile and spending this turn's
    /// compile quota exactly as [`Self::run_wasm`] would for a vacant entry.
    ///
    /// Returns `true` when a compiled region exists for the entry afterwards. A handback host
    /// uses this after an `SVC` dispatch to keep the demand profile without a full state mirror
    /// on every host call.
    #[cfg(feature = "wasm-backend")]
    pub fn wasm_observe(&mut self, pc: u32, thumb: bool) -> bool {
        let Cpu {
            wasm,
            memory,
            compile_budget,
            ..
        } = self;
        let Some(backend) = wasm.as_deref_mut() else {
            return false;
        };
        backend.observe(pc, thumb, memory, || match *compile_budget {
            None => true,
            Some(left) if left > 0 => {
                *compile_budget = Some(left - 1);
                true
            }
            Some(_) => false,
        })
    }

    /// The installed backend, if any.
    #[cfg(feature = "wasm-backend")]
    pub fn wasm_backend(&self) -> Option<&WasmBackend> {
        self.wasm.as_deref()
    }

    /// The installed backend, if any, mutably.
    #[cfg(feature = "wasm-backend")]
    pub fn wasm_backend_mut(&mut self) -> Option<&mut WasmBackend> {
        self.wasm.as_deref_mut()
    }

    /// Runs `sync` on the linear memory of the region at the guest's current PC, compiling it if
    /// needed, so a host can write its guest pages into the module before a call.
    ///
    /// **Copy mode only.** A host that declared
    /// [`WasmRuntime::shared_memory`] already has
    /// its bytes in the module — the module imports the host's own memory — so there is nothing to
    /// seed: this returns `false`, runs nothing, and does not compile or spend quota. Calling it is
    /// harmless, which is what lets one host loop serve both models.
    ///
    /// Returns `false` when the entry cannot be compiled (nothing was touched).
    #[cfg(feature = "wasm-backend")]
    pub fn wasm_sync_memory(&mut self, sync: impl FnOnce(&mut [u8])) -> bool {
        let Some(mut backend) = self.wasm.take() else {
            return false;
        };
        if backend.shared_memory() {
            self.wasm = Some(backend);
            return false;
        }
        let pc = self.state.pc();
        let thumb = self.state.thumb();
        // Seeding needs the region to exist, so this may have to compile it — and that is work the
        // quota exists to bound. A host that refreshes the quota per slice therefore builds at most
        // that many new regions per slice, here or inside `run_wasm`.
        let may_compile = !backend.needs_compilation(pc, thumb) || self.take_compile_budget();
        let touched = backend
            .with_memory(pc, thumb, &mut self.memory, may_compile, sync)
            .is_some();
        self.wasm = Some(backend);
        touched
    }

    /// Runs `flush` on the linear memory of the region the last [`Cpu::run_wasm`] call entered, so a
    /// host can read guest writes back into its own pages.
    ///
    /// **Copy mode only.** A shared-memory host gets `false`: there is no per-region copy, the
    /// module wrote into the host's own bytes.
    #[cfg(feature = "wasm-backend")]
    pub fn wasm_flush_memory(&mut self, flush: impl FnOnce(&mut [u8])) -> bool {
        let Some(backend) = self.wasm.as_mut() else {
            return false;
        };
        match backend.last_region_memory_mut() {
            Some(memory) => {
                flush(memory);
                true
            }
            None => false,
        }
    }

    /// Runs up to `max_instructions` on the WebAssembly backend, interpreting what it refuses.
    ///
    /// The loop is: try a compiled region at the current PC; if there is none (or it cannot dispatch
    /// this PC) interpret one basic block and try again. A block the emitter refused is therefore
    /// **never** compiled — it is interpreted, one block at a time. Refusal is reserved for a block
    /// with no instruction-address table to report a side exit against; every instruction shape,
    /// `SVC`/`BKPT` included, compiles.
    ///
    /// The budget is charged per whole block, so `executed` may exceed `max_instructions` by at most
    /// one block — the same policy as [`Cpu::run_cached`].
    ///
    /// # How far one call reaches
    ///
    /// It depends on who owns the linear memory, which the host states once through
    /// [`WasmRuntime::shared_memory`].
    ///
    /// Under the **copy model** (the default) a call runs inside **at most one** region. A region is
    /// a module instance with its own linear memory, and this crate never copies guest RAM, so when
    /// the guest leaves the region it just ran, the call ends there — `executed` still counts
    /// everything that ran — and the next image is the host's to seed:
    ///
    /// ```text
    /// seed (wasm_sync_memory) -> run_wasm -> flush (wasm_flush_memory) -> repeat
    /// ```
    ///
    /// Under a **shared memory** every instance addresses the same bytes the guest and the host do,
    /// so a call runs from region to region until the budget or an exit stops it, compiling later
    /// entries in place. There is nothing to seed or flush, and the host loop is just
    /// `run_wasm` -> repeat.
    ///
    /// Either way the loop repeats until `executed` stops advancing or the guest stops. Seeding the
    /// same region twice is cheap: a cached region costs no compile quota.
    ///
    /// # What the host should look at, and what it must do
    ///
    /// * [`WasmStop::SideExit`](crate::backend::wasm::WasmStop::SideExit) — an access outside every
    ///   declared window. The record carries the address, width and direction; `PC` points at the
    ///   **instruction that made the access**, and the register file and `CPSR` are exactly as they
    ///   stood **before that instruction ran**. Two ways to serve it:
    ///   - it is a device or a watchpoint: perform the access yourself, then continue from `PC`;
    ///   - it is not: interpret that one instruction with [`Cpu::step`], which reproduces the
    ///     interpreter's state byte for byte — *including* its partial effects. This is the only
    ///     way to get there exactly, and it is why the backend does not try to synthesise that
    ///     state itself: the interpreter applies a faulting instruction's register write and base
    ///     writeback **with the value the host's callback returned** (zero for an unmapped page),
    ///     which no compiled code can know without performing the access.
    /// * [`WasmStop::Exception`](crate::backend::wasm::WasmStop::Exception) — the interpreter raised
    ///   while serving a block the backend refused to compile; the reason is in `exception`.
    /// * [`WasmStop::CompileBudget`](crate::backend::wasm::WasmStop::CompileBudget) — the quota from
    ///   [`Cpu::set_compile_budget`] ran out while an entry still had no region. The guest did
    ///   advance (that entry was interpreted), so this is not a stall: call again with a refreshed
    ///   quota to let the pending regions compile. Never reported under the default unlimited
    ///   quota. Seeding with [`Cpu::wasm_sync_memory`] spends the same quota, because a region has
    ///   to exist before it can be seeded; a host that refreshes the quota per slice therefore
    ///   builds at most that many regions per slice, here or inside `run_wasm`.
    #[cfg(feature = "wasm-backend")]
    pub fn run_wasm(&mut self, max_instructions: u64) -> WasmExecution {
        self.run_wasm_inner(max_instructions, true)
    }

    /// Polls finished background compilations once, for a host that calls
    /// [`Cpu::run_wasm_unpolled`] in a tight sampling loop and only wants the host-runtime poll
    /// at slice boundaries rather than on every sample.
    #[cfg(feature = "wasm-backend")]
    pub fn wasm_poll_pending(&mut self) {
        if let Some(backend) = self.wasm.as_deref_mut() {
            backend.poll_pending();
        }
    }

    /// [`Cpu::run_wasm`] without the entry poll. The caller must have called
    /// [`Cpu::wasm_poll_pending`] (or [`Cpu::run_wasm`]) at a coarser boundary; a sampled handback
    /// loop calls this once per sample, where polling the host compiler would cross into the host
    /// runtime thousands of times per slice.
    #[cfg(feature = "wasm-backend")]
    pub fn run_wasm_unpolled(&mut self, max_instructions: u64) -> WasmExecution {
        self.run_wasm_inner(max_instructions, false)
    }

    #[cfg(feature = "wasm-backend")]
    fn run_wasm_inner(&mut self, max_instructions: u64, poll: bool) -> WasmExecution {
        let Some(mut backend) = self.wasm.take() else {
            return WasmExecution {
                executed: 0,
                stop: WasmStop::NotInstalled,
                exception: None,
            };
        };
        if poll {
            backend.poll_pending();
        }
        let outcome = self.drive_wasm(&mut backend, max_instructions);
        self.wasm = Some(backend);
        outcome
    }

    /// The body of [`Cpu::run_wasm`], with the backend borrowed out of `self`.
    #[cfg(feature = "wasm-backend")]
    fn drive_wasm(&mut self, backend: &mut WasmBackend, max_instructions: u64) -> WasmExecution {
        if self.blocks.is_empty() {
            self.blocks = (0..BLOCK_CACHE_SIZE).map(|_| None).collect();
        }
        let mut executed = 0u64;
        // Whether this call deferred a region build because the quota was used up. Reported as a
        // distinct stop reason so a host can tell "the guest ran out of work" from "the guest ran
        // out of *compile budget* and there is still code to compile".
        let mut deferred = false;
        // The region this call entered, if any. Only that one still holds this call's image under
        // the copy model; the backend's own `last` outlives the call and would answer for a region
        // a *previous* call seeded.
        let mut ran: Option<(u32, bool)> = None;
        self.state.materialize_lazy_flags();
        while executed < max_instructions {
            let pc = self.state.pc();
            let thumb = self.state.thumb();
            // Compilation is metered the way the x64 backend meters it: a region that would have to
            // be built now costs one unit, and an exhausted quota defers it to a later call while
            // the interpreter keeps the guest moving. A cached region costs nothing, so a hot loop
            // never notices the quota. `None` means no limit, which is the default. The backend is
            // handed the quota as a callback so it asks at most once per block: asking in the
            // driver as well made every deferred block hash its entry twice.
            let compile_budget = &mut self.compile_budget;
            let mut denied = false;
            let outcome = backend.run_with_quota(
                &mut self.state,
                &mut self.memory,
                max_instructions - executed,
                || match *compile_budget {
                    None => true,
                    Some(left) if left > 0 => {
                        *compile_budget = Some(left - 1);
                        true
                    }
                    Some(_) => {
                        denied = true;
                        false
                    }
                },
            );
            deferred |= denied;
            let ran_region = outcome.is_some();
            match outcome {
                Some(run) if run.executed > 0 => {
                    executed += run.executed;
                    ran = Some((pc, thumb));
                    match run.stop {
                        WasmStop::Budget => {
                            // The region ran out of its own budget. Whether the call may keep going
                            // depends on who owns the memory:
                            //
                            // * shared: every instance addresses the same bytes the guest does, so
                            //   the next region already sees this one's stores — run straight on,
                            //   whether it was cached or has to be compiled now;
                            // * copy: only the region just run holds this call's image. A different
                            //   one is a different module whose memory nobody filled, so hand
                            //   control back and let the host seed it.
                            let next_pc = self.state.pc();
                            let next_thumb = self.state.thumb();
                            if !backend.shared_memory() && ran != Some((next_pc, next_thumb)) {
                                break;
                            }
                            continue;
                        }
                        WasmStop::SideExit(exit) => {
                            // The record carries the direction and the address; the guest state is
                            // already what the interpreter would leave.
                            let kind = if exit.write {
                                AccessKind::Write
                            } else {
                                AccessKind::Read
                            };
                            return WasmExecution {
                                executed,
                                stop: WasmStop::SideExit(exit),
                                exception: Some(ExceptionKind::AccessFault {
                                    addr: exit.addr,
                                    kind,
                                }),
                            };
                        }
                        WasmStop::Raised(kind) => {
                            // `SVC`/`BKPT` from compiled code: the module left PC at the raising
                            // instruction and the driver already read the marker back out of the
                            // state area, so all that is left is to hand the exception over.
                            return WasmExecution {
                                executed,
                                stop: WasmStop::Raised(kind),
                                exception: Some(kind),
                            };
                        }
                        other => {
                            return WasmExecution {
                                executed,
                                stop: other,
                                exception: None,
                            };
                        }
                    }
                }
                // A region that made no progress has nothing to say about this PC.
                _ => {}
            }
            if !ran_region && self.wasm_handback {
                // No compiled region to run at this PC and the host asked to serve fallback
                // blocks itself: hand the state back now instead of decoding it here. The host
                // interprets until its own PC reaches an entry from `wasm_region_entries` and
                // calls again there.
                return WasmExecution {
                    executed,
                    stop: WasmStop::Fallback,
                    exception: None,
                };
            }
            // Fill the block cache, then interpret exactly one block. `run_interpreted` needs the
            // cache slot, and it is also the path that a refused block takes from now on.
            if let Err(kind) = self.lookup_or_translate(pc, thumb) {
                return WasmExecution {
                    executed,
                    stop: WasmStop::Exception,
                    exception: Some(kind),
                };
            }
            self.state.set_pc(pc);
            let before = executed;
            if let Err(kind) = self.run_interpreted(pc, thumb, &mut executed) {
                return WasmExecution {
                    executed,
                    stop: WasmStop::Exception,
                    exception: Some(kind),
                };
            }
            if executed == before {
                // Nothing moved and nothing raised: stop rather than spin. The caller can look at
                // `pc` and decide.
                break;
            }
            // The interpreter may have landed somewhere the host has not readied. Under the copy
            // model that means the region it just left (or any other) does not hold this call's
            // image, so stop and let the host seed: the same hand-over the compiled path makes.
            // With a shared memory there is nothing to ready.
            if !backend.shared_memory() && ran != Some((self.state.pc(), self.state.thumb())) {
                break;
            }
        }
        WasmExecution {
            executed,
            stop: if deferred {
                WasmStop::CompileBudget
            } else {
                WasmStop::Budget
            },
            exception: None,
        }
    }

    pub fn x64_options(&self) -> X64Options {
        self.x64_options
    }

    /// Whether the JIT is on.
    pub fn jit_enabled(&self) -> bool {
        self.jit_enabled
    }

    /// Sets how many more new blocks may be compiled this turn; `None` means no limit.
    ///
    /// Unlike [`Cpu::set_jit_enabled`] this does **not** clear the cache: the quota only decides
    /// whether new blocks may still be compiled, and already-compiled blocks keep running, so
    /// refreshing it per turn does not disturb the hot path. When the quota is exhausted, new blocks
    /// are still decoded and simply run on the interpreter, with compilation catching up next turn
    /// when the budget returns.
    ///
    /// Both backends obey it. For the wasm backend it meters the regions [`Cpu::run_wasm`] has to
    /// build as the guest moves from entry to entry (`WasmStop::CompileBudget` reports that some
    /// were left pending); a region already compiled costs nothing, and seeding memory through
    /// [`Cpu::wasm_sync_memory`] deliberately does not spend it.
    pub fn set_compile_budget(&mut self, budget: Option<u32>) {
        self.compile_budget = budget;
    }

    /// How much compilation quota is left this turn (`None` means no limit).
    pub fn compile_budget(&self) -> Option<u32> {
        self.compile_budget
    }

    /// Whether a new block may be compiled now: the JIT is on and this turn's quota is not used up.
    ///
    /// Read-only; it does not spend quota. A slot that was blocked by the quota uses it to decide
    /// whether to retry.
    fn compile_allowed(&self) -> bool {
        self.jit_enabled
            && cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
            && match self.compile_budget {
                None => true,
                Some(left) => left > 0,
            }
    }

    /// Takes one unit of compilation quota. `false` means this block is not compiled this turn.
    fn take_compile_budget(&mut self) -> bool {
        match self.compile_budget {
            None => true,
            Some(left) if left > 0 => {
                self.compile_budget = Some(left - 1);
                true
            }
            Some(_) => false,
        }
    }

    /// Clears the basic-block cache.
    ///
    /// A guest that writes to its own code has to call this, or the old blocks keep running.
    pub fn invalidate_code_cache(&mut self) {
        self.state.materialize_lazy_flags();
        // Writing the link slots back to "unlinked" is **defensive**: invalidation discards
        // everything, and the slots live in blocks that are being released, so nobody touches them
        // after the table is cleared and today the step is unobservable.
        // It stays because single-block invalidation or eviction would make a dangling jump the
        // hardest kind of crash to find, and the order may not be reversed either: unlink first,
        // release the code pages after.
        for site in &self.link_sites {
            // SAFETY: the slot is owned by a block in `jit_arena`, which has not been released yet.
            unsafe { (*site.slot).store(site.stub, Ordering::Relaxed) };
        }
        self.link_sites.clear();
        // The index holds indices into `link_sites`, meaningless once the table is empty.
        self.link_index.clear();
        for index in self.occupied_block_indices.drain(..) {
            self.blocks[index] = None;
        }
        self.cached_blocks = 0;
        self.compiled_blocks = 0;
        self.code_cache_generation = self.code_cache_generation.wrapping_add(1);
        self.last_block = None;
        // The code pages go with the arena; any entry address left behind would dangle
        self.jit_arena.clear();
        self.retired_jit.clear();
        // The code memory is no longer a per-block mmap but is carved out of `code_arena`; every
        // block is gone, so rewinding the cursor is safe here. **The order may not be reversed**:
        // clear the blocks first, reset after.
        self.code_arena.reset();
        // Compiled wasm regions have the old block set, window pointers and state offsets baked in;
        // they go the same way. The emitted-module cache inside survives, keyed by content.
        #[cfg(feature = "wasm-backend")]
        if let Some(wasm) = self.wasm.as_mut() {
            wasm.invalidate();
        }
    }

    /// Recycles native code at capacity while retaining decoded blocks.
    fn recycle_native_code(&mut self) {
        #[cfg(feature = "cache-profile")]
        let started = std::time::Instant::now();
        #[cfg(feature = "cache-profile")]
        let mut profile = NativeCacheRecycleProfile {
            cached_slots: self.occupied_block_indices.len(),
            scanned_slots: if self.code_cache_generation == u64::MAX {
                self.occupied_block_indices.len()
            } else {
                0
            },
            native_blocks: self.jit_arena.len(),
            retired_blocks: self.retired_jit.len(),
            link_buckets: self.link_index.len(),
            ..Default::default()
        };
        // Expire every native entry logically, without scanning the retained cache slots.
        self.last_block = None;
        if self.code_cache_generation == u64::MAX {
            // Prevent an ancient generation-zero pointer becoming valid again after wraparound.
            self.invalidate_code_cache();
        } else {
            self.code_cache_generation += 1;
        }
        self.native_cache_recycles = self.native_cache_recycles.wrapping_add(1);
        self.compiled_blocks = 0;
        #[cfg(feature = "cache-profile")]
        let scanned = std::time::Instant::now();
        self.link_sites.clear();
        self.link_index.clear();
        #[cfg(feature = "cache-profile")]
        let links_cleared = std::time::Instant::now();
        // The generation guard and cleared links make all old blocks unreachable now.
        // Moving the metadata does not execute or inspect its now-stale code pointers.
        if self.retired_jit.is_empty() {
            // Keep a second buffer so the new generation need not regrow its Vec in the hot path.
            self.retired_jit.reserve(self.jit_arena.capacity());
            std::mem::swap(&mut self.jit_arena, &mut self.retired_jit);
        } else {
            // Variable-size blocks may fill the code arena before the previous batch drains.
            // Reclamation per compilation exceeds additions, so old metadata remains bounded.
            self.retired_jit.append(&mut self.jit_arena);
        }
        #[cfg(feature = "cache-profile")]
        let blocks_cleared = std::time::Instant::now();
        self.code_arena.reset();
        #[cfg(feature = "cache-profile")]
        {
            let finished = std::time::Instant::now();
            profile.scan = scanned - started;
            profile.links = links_cleared - scanned;
            profile.blocks = blocks_cleared - links_cleared;
            profile.arena = finished - blocks_cleared;
            profile.total = finished - started;
            self.last_native_cache_recycle_profile = Some(profile);
        }
    }

    /// How many basic blocks are cached (constant-time diagnostic).
    pub fn cached_block_count(&self) -> usize {
        self.cached_blocks
    }

    /// How many cache slots have compiled native code (constant-time diagnostic).
    pub fn compiled_block_count(&self) -> usize {
        self.compiled_blocks
    }

    /// Native execution-memory capacity and mapping mode, without exposing host addresses.
    pub fn native_code_memory(&self) -> (usize, bool) {
        (self.code_arena.capacity(), self.code_arena.is_dual_mapped())
    }

    /// Native arena capacity resets since construction; explicit invalidation is excluded.
    pub fn native_cache_recycle_count(&self) -> u64 {
        self.native_cache_recycles
    }

    fn reclaim_retired_jit(&mut self) {
        if self.retired_jit.is_empty() {
            return;
        }
        #[cfg(feature = "cache-profile")]
        let started = std::time::Instant::now();
        #[cfg(feature = "cache-profile")]
        let before = self.retired_jit.len();
        // Bound destructor work per compilation rather than dropping a full arena at once.
        const BATCH: usize = 8;
        self.retired_jit
            .truncate(self.retired_jit.len().saturating_sub(BATCH));
        #[cfg(feature = "cache-profile")]
        {
            self.last_native_cache_reclaim_profile = Some(NativeCacheReclaimProfile {
                blocks: before - self.retired_jit.len(),
                elapsed: started.elapsed(),
            });
        }
    }

    #[cfg(feature = "cache-profile")]
    pub fn last_native_cache_recycle_profile(&self) -> Option<NativeCacheRecycleProfile> {
        self.last_native_cache_recycle_profile
    }

    #[cfg(feature = "cache-profile")]
    pub fn retired_native_block_count(&self) -> usize {
        self.retired_jit.len()
    }

    #[cfg(feature = "cache-profile")]
    pub fn last_native_cache_reclaim_profile(&self) -> Option<NativeCacheReclaimProfile> {
        self.last_native_cache_reclaim_profile
    }

    #[cfg(feature = "cache-profile")]
    pub fn native_compile_count(&self) -> u64 {
        self.native_compile_sequence
    }

    #[cfg(feature = "cache-profile")]
    pub fn last_native_compile_profile(&self) -> Option<NativeCompileProfile> {
        self.last_native_compile_profile
    }

    /// How many link sites are actually linked (their slot no longer points at their own epilogue),
    /// for tests and observation.
    pub fn linked_site_count(&self) -> usize {
        self.link_sites
            .iter()
            .filter(|site| {
                // SAFETY: the slot is owned by a block in `jit_arena` and is not released while it
                // is still in the table.
                (unsafe { (*site.slot).load(Ordering::Relaxed) }) != site.stub
            })
            .count()
    }

    /// Registers a newly compiled block: collects its link slots and backpatches the slots aiming at
    /// it.
    fn register_compiled(&mut self, jit: JitBlock) -> CompiledEntry {
        let entry = jit.entry_ptr();
        let body = jit.body_ptr();
        let exchange = jit.exchange_ptr();
        let start_pc = jit.start_pc();
        let thumb = jit.thumb();
        let frame = jit.frame_class();

        let first_site = self.link_sites.len();
        for slot in jit.slots() {
            let index = self.link_sites.len();
            self.link_sites.push(LinkSite {
                slot: slot.cell_ptr(),
                stub: slot.stub,
                target_pc: slot.target_pc,
                thumb: slot.thumb,
                frame,
            });
            // Bucket by target, so `patch_links` need not scan the whole table.
            self.link_index
                .entry((slot.target_pc, slot.thumb, frame))
                .or_default()
                .push(index);
        }

        self.jit_arena.push(jit);
        // The block's own link sites are in the table too: a self-loop (`b .`) links through this
        // very step.
        self.patch_links(start_pc, thumb, frame, body);

        // The other direction: this block's link sites may point at blocks compiled **long ago**
        // (a `b` jumping backwards), and that edge never sees a "target compiled" event, so the
        // cache slot has to be consulted on the spot.
        for index in first_site..self.link_sites.len() {
            self.patch_site_from_cache(self.link_sites[index]);
        }

        CompiledEntry {
            entry,
            body,
            frame,
            exchange,
        }
    }

    /// Backpatches one link site from the cache slot (its target may have been compiled before the
    /// site was registered).
    fn patch_site_from_cache(&self, site: LinkSite) {
        let index = cache_index(site.target_pc, site.thumb);
        let Some(slot) = &self.blocks[index] else {
            return;
        };
        if slot.tag == cache_tag(site.target_pc, site.thumb)
            && slot.has_current_native(self.code_cache_generation)
            && !slot.body.is_null()
            && slot.frame == site.frame
        {
            // SAFETY: the slot is owned by a block in `jit_arena`, and `slot.body` belongs to that
            // arena as well. The generation check excludes retained, expired body pointers.
            unsafe { (*site.slot).store(slot.body as u64, Ordering::Relaxed) };
        }
    }

    /// Points every link slot aiming at `start_pc` at `body`.
    ///
    /// Only source blocks with **the same frame layout** are backpatched: a link jump skips the
    /// target's prologue, so both sides must lay out the stack frame identically — otherwise the
    /// body would use an unsaved `MEM` or spill area, or the epilogue would pop under the wrong
    /// layout.
    fn patch_links(&mut self, start_pc: u32, thumb: bool, frame: bool, body: *const u8) {
        // Take only the bucket for this target whose source frame matches: each pc is compiled once,
        // so the bucket need not be kept afterwards. Link sites registered later that also aim at
        // this pc are handled by the reverse backpatch in `register_compiled`.
        let Some(bucket) = self.link_index.remove(&(start_pc, thumb, frame)) else {
            return;
        };
        for index in bucket {
            let site = self.link_sites[index];
            // SAFETY: the slot is owned by a block in `jit_arena`, and `body` belongs to a block in
            // the same arena.
            unsafe { (*site.slot).store(body as u64, Ordering::Relaxed) };
        }
    }

    /// The execution loop built on the basic-block cache.
    ///
    /// Compared with [`Cpu::run`], nothing is decoded instruction by instruction inside a block and
    /// there is no PC dispatch per instruction.
    ///
    /// **The granularity is the block, not the instruction**: on return the number of instructions
    /// actually executed may slightly exceed `max_instructions` (by at most one block). That matches
    /// the interrupt check granularity of a real emulator, and a caller should service timers and
    /// interrupts at block boundaries. Use [`Cpu::step`] where exact single-stepping is required.
    pub fn run_cached(&mut self, max_instructions: u64) -> Result<u64, ExceptionKind> {
        let (executed, result) = self.run_cached_counted(max_instructions);
        result.map(|()| executed)
    }

    /// As [`Cpu::run_cached`], but **bringing back the executed count even when an exception
    /// interrupts it**.
    ///
    /// Benchmarks need that: letting the measured program end with a `SWI` (see
    /// `tests/support/prog/start.s`) gives both the "it finished" signal and an exact instruction
    /// count — no spinning in a dead loop, so idling never counts towards throughput.
    pub fn run_cached_counted(
        &mut self,
        max_instructions: u64,
    ) -> (u64, Result<(), ExceptionKind>) {
        let mut executed = 0u64;
        self.bind_fault_flag();

        if self.blocks.is_empty() {
            self.blocks = (0..BLOCK_CACHE_SIZE).map(|_| None).collect();
        }

        // PC is carried in a local around the loop and written back to the state only when needed: a
        // JIT block hands the new PC to the next round as its return value rather than through
        // memory, which removes one store-to-load dependency chain from the hot loop.
        self.state.materialize_lazy_flags();
        let mut pc = self.state.pc();
        // The inline-cache slot of the previous block (if it ended in an exchange branch) plus its
        // frame class: once the target block is known, `(pc, body)` goes in, so the next exchange at
        // the same place jumps straight there.
        let mut pending: Option<(*const ExchangeSlot, bool)> = None;

        while executed < max_instructions {
            let thumb = self.state.thumb();

            // The tight-loop fast path: neither the PC nor the instruction-set state changed, so the
            // previous block's entry is reused directly.
            //
            // No instruction count is needed here: the JIT reports what it executed through the
            // difference in `state.jit_budget`, and the interpreter path takes `count` from the cache
            // slot itself.
            let cache_generation = self.code_cache_generation;
            let loaded = match self.last_block {
                Some(last) if last.pc == pc && last.thumb == thumb => last.loaded,
                _ => {
                    match self.lookup_or_translate(pc, thumb) {
                        Ok(result) => {
                            self.last_block = if result.entry.is_null() {
                                None
                            } else {
                                Some(LastBlock {
                                    pc,
                                    thumb,
                                    loaded: result,
                                })
                            };
                            result
                        }
                        Err(kind) => {
                            // On failure PC has to stop at **the failing instruction**, not at the
                            // previous block boundary
                            self.state.materialize_lazy_flags();
                            self.state.set_pc(pc);
                            return (executed, Err(kind));
                        }
                    }
                }
            };

            // Fill the inline cache: the source block just finished and the target is known. Blocks
            // with different frame layouts cannot jump into each other's bodies, so that case is left
            // empty (the stale value in the slot will not match, costing one extra compare).
            if let Some((slot, src_frame)) = pending.take()
                && !loaded.body.is_null()
                && loaded.frame == src_frame
                && self.code_cache_generation == cache_generation
            {
                // SAFETY: the slot is owned by a block in `jit_arena`; `loaded.body` belongs to the
                // same generation. The generation check rejects a pending slot if translation
                // recycled or invalidated the code owning it.
                unsafe { (*slot).store(pc, self.state.thumb(), loaded.body) };
            }

            let entry = loaded.entry;
            if !entry.is_null() {
                // SAFETY: `entry` was produced by `compile_with_options::<M>` for the same M as this `Cpu<M>`;
                // the code is owned by `jit_arena` and stays valid until `invalidate_code_cache`;
                // the machine code touches only `state` and `memory`, and finishes before returning.
                let run: JitFn = unsafe { std::mem::transmute(entry) };
                // Hand over the budget left in this call; at the block tail the chain decides for
                // itself whether there is budget to keep chaining, which is how a chain cannot walk
                // around `max_instructions`.
                let remaining = (max_instructions - executed).min(u32::MAX as u64) as u32;
                self.state.jit_budget = remaining;
                pc = unsafe {
                    run(
                        &mut self.state as *mut _,
                        &mut self.memory as *mut _ as *mut u8,
                    )
                };
                // A chain may have run several blocks; it writes the remaining budget back to the
                // state, and the difference is what actually executed. The last block tests the
                // budget only after running whole, so the difference may exceed `remaining` by one
                // block.
                let consumed = i64::from(remaining) - i64::from(self.state.jit_budget as i32);
                executed += consumed.max(1) as u64;
                // For a block ending in an exchange branch, the returned `pc` is its branch target;
                // once the next round has looked up the block at that target, the slot is filled
                // (and a hit never comes back to the driver again).
                if !loaded.exchange.is_null() {
                    pending = Some((loaded.exchange, loaded.frame));
                }
                if self.state.fault != 0 {
                    // The block stopped at the fault. The backend supplies its recorded
                    // instruction PC (or a block start for backends/trace shapes without it).
                    let kind = self.take_memory_fault(false);
                    self.state.materialize_lazy_flags();
                    self.state.set_pc(pc);
                    return (executed, Err(kind));
                }
                if self.state.pending_exception != 0 {
                    // SVC/BKPT: the marker a block raises. RESULT is already this instruction's
                    // address (pc is it), matching the interpreter's convention (PC stops at the SVC
                    // itself and the host advances it once it has been served).
                    let marker = std::mem::take(&mut self.state.pending_exception);
                    let kind = if marker & 0x4000_0000 != 0 {
                        ExceptionKind::Breakpoint(marker & 0x00FF_FFFF)
                    } else {
                        ExceptionKind::SoftwareInterrupt(marker & 0x00FF_FFFF)
                    };
                    self.state.materialize_lazy_flags();
                    self.state.set_pc(pc);
                    return (executed, Err(kind));
                }
                continue;
            }

            // The interpreter path reads PC and CPSR from the state, so sync them and materialize the
            // flags here
            self.state.materialize_lazy_flags();
            self.state.set_pc(pc);
            if let Err(kind) = self.run_interpreted(pc, thumb, &mut executed) {
                return (executed, Err(kind));
            }
            pc = self.state.pc();
        }

        self.state.materialize_lazy_flags();
        self.state.set_pc(pc);
        (executed, Ok(()))
    }

    /// Compiles an already translated block, or defers it until quota returns.
    fn compile_cached_block(&mut self, block: &BasicBlock, thumb: bool) -> (CompiledEntry, bool) {
        // An exhausted quota means "not compiled this turn", not "this address cannot
        // be compiled": the former keeps `denied` so the next turn retries, the
        // latter must not retry (it would waste a decode every turn).
        let mut denied = false;
        // Unsupported native targets use IR directly. In particular wasm32-unknown-unknown
        // has no native emitter or std::time::Instant, even when cache-profile is enabled.
        let compiled = if self.jit_enabled
            && cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
        {
            if self.take_compile_budget() {
                #[cfg(feature = "cache-profile")]
                let started = std::time::Instant::now();
                self.reclaim_retired_jit();
                if self.jit_arena.len() >= self.jit_arena_limit {
                    // Recycle before compiling so the new entry belongs to the new generation.
                    self.recycle_native_code();
                }
                // The flat windows are the memory implementation's business; without
                // any, the callback path is used. The pointers must stay valid while
                // the block lives, which is `Memory::fast_window`'s contract.
                let windows = if self.fastmem_enabled {
                    self.memory.fast_windows()
                } else {
                    [None; crate::memory::MAX_WINDOWS]
                };
                // Running out of code memory also means recycle-then-compile, for
                // the same reason as the block ceiling: once the arena is reset, the
                // entries compiled before it point at positions that will be
                // overwritten.
                if self.code_arena.remaining() < crate::backend::MIN_BLOCK_ROOM {
                    self.recycle_native_code();
                }
                #[cfg(feature = "cache-profile")]
                let prepared = std::time::Instant::now();
                let mut trace = if self.x64_options.x64_dispatch_tables
                    && matches!(block.ops.last(), Some(IrOp::BranchConditional { .. }))
                {
                    translate_dispatch_trace(&mut self.memory, block, thumb).map(|parts| {
                        parts.map(|(index, targets)| X64Trace::Dispatch { index, targets })
                    })
                } else {
                    Ok(None)
                };
                if matches!(trace, Ok(None)) {
                    trace = if self.x64_options.fuse_native_div_returns
                        && self.x64_options.native_x64_div
                    {
                        translate_native_div_trace(&mut self.memory, block, thumb, self.x64_options)
                            .map(|parts| parts.map(X64Trace::NativeDiv))
                    } else {
                        Ok(None)
                    };
                }
                if matches!(trace, Ok(None)) {
                    trace = if self.x64_options.fuse_fallthrough
                        && matches!(block.ops.last(), Some(IrOp::BranchConditional { .. }))
                    {
                        translate_fallthrough_trace(&mut self.memory, block, thumb).map(|parts| {
                            let eligible = parts.len() > 1
                                && parts
                                    .iter()
                                    .any(|part| part.ops.iter().any(crate::ir::facts::may_fault));
                            eligible.then_some(X64Trace::Fallthrough(parts))
                        })
                    } else if self.x64_options.fuse_call_returns {
                        translate_call_return_trace(&mut self.memory, block, thumb)
                            .map(|parts| parts.map(X64Trace::CallReturn))
                    } else {
                        Ok(None)
                    };
                }
                if matches!(trace, Ok(None)) && self.x64_options.x64_jump_through {
                    trace = translate_jump_through_trace(&mut self.memory, block, thumb)
                        .map(|parts| parts.map(X64Trace::JumpThrough));
                }
                if self.state.fault != 0 {
                    // Speculative successor translation must not move a fetch fault
                    // ahead of the current block's execution or an untaken branch.
                    let _ = self.take_memory_fault(true);
                    trace = Ok(None);
                }
                #[cfg(feature = "cache-profile")]
                let traced = std::time::Instant::now();
                let compiled = match trace {
                    Ok(Some(X64Trace::Dispatch { index, targets })) => {
                        backend::compile_dispatch::<M>(
                            block,
                            index,
                            &targets,
                            thumb,
                            windows,
                            &mut self.code_arena,
                            self.x64_options,
                        )
                    }
                    Ok(Some(X64Trace::Fallthrough(parts))) => {
                        backend::compile_with_fallthrough_trace::<M>(
                            &parts.iter().collect::<Vec<_>>(),
                            thumb,
                            windows,
                            &mut self.code_arena,
                            self.x64_options,
                        )
                    }
                    Ok(Some(X64Trace::NativeDiv(parts))) => backend::compile_with_trace::<M>(
                        &parts.iter().collect::<Vec<_>>(),
                        thumb,
                        windows,
                        &mut self.code_arena,
                        self.x64_options,
                    ),
                    Ok(Some(X64Trace::CallReturn(mut parts))) => {
                        if self.x64_options.unroll_fused_call_selfloops {
                            unroll_call_return_trace(&mut parts);
                        }
                        backend::compile_with_trace::<M>(
                            &parts.iter().collect::<Vec<_>>(),
                            thumb,
                            windows,
                            &mut self.code_arena,
                            self.x64_options,
                        )
                    }
                    Ok(Some(X64Trace::JumpThrough(parts))) => {
                        backend::compile_with_jump_through::<M>(
                            &parts.iter().collect::<Vec<_>>(),
                            thumb,
                            windows,
                            &mut self.code_arena,
                            self.x64_options,
                        )
                    }
                    Ok(None) => backend::compile_with_options::<M>(
                        block,
                        thumb,
                        windows,
                        &mut self.code_arena,
                        self.x64_options,
                    ),
                    Err(_) => None,
                };
                #[cfg(feature = "cache-profile")]
                let emitted = std::time::Instant::now();
                #[cfg(feature = "cache-profile")]
                let backend_profile = {
                    #[cfg(target_arch = "x86_64")]
                    {
                        compiled
                            .as_ref()
                            .and_then(|_| backend::x64::last_emit_profile())
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        None
                    }
                };
                let entry = match compiled {
                    Some(jit) => self.register_compiled(jit),
                    None => CompiledEntry::NONE,
                };
                #[cfg(feature = "cache-profile")]
                {
                    let finished = std::time::Instant::now();
                    self.native_compile_sequence += 1;
                    self.last_native_compile_profile = Some(NativeCompileProfile {
                        sequence: self.native_compile_sequence,
                        guest_pc: block.start_pc,
                        produced_code: !entry.entry.is_null(),
                        prepare: prepared - started,
                        trace: traced - prepared,
                        emit: emitted - traced,
                        register: finished - emitted,
                        total: finished - started,
                        backend: backend_profile,
                    });
                }
                entry
            } else {
                denied = true;
                CompiledEntry::NONE
            }
        } else {
            CompiledEntry::NONE
        };
        (compiled, denied)
    }

    /// Replaces a cache slot and maintains diagnostic counts outside the execution hot path.
    fn replace_block_slot(&mut self, index: usize, slot: BlockSlot) {
        if let Some(old) = &self.blocks[index] {
            self.cached_blocks -= usize::from(old.block.is_some());
            self.compiled_blocks -= usize::from(old.has_current_native(self.code_cache_generation));
        } else {
            self.occupied_block_indices.push(index);
        }
        self.cached_blocks += usize::from(slot.block.is_some());
        self.compiled_blocks += usize::from(slot.has_current_native(self.code_cache_generation));
        self.blocks[index] = Some(slot);
    }

    /// Looks up IR and compiles deferred blocks without translating them again.
    fn lookup_or_translate(&mut self, pc: u32, thumb: bool) -> Result<Loaded, ExceptionKind> {
        let index = cache_index(pc, thumb);
        let tag = cache_tag(pc, thumb);
        let hit = matches!(&self.blocks[index], Some(slot) if slot.tag == tag);
        let retry = hit
            && self.blocks[index]
                .as_ref()
                .is_some_and(|slot| slot.awaits_compilation(self.code_cache_generation))
            && self.compile_allowed();
        if !hit || retry {
            let block = if retry {
                // Own the existing Box across compilation, which may recycle the native arena.
                let slot = self.blocks[index]
                    .replace(BlockSlot::single_step(tag))
                    .expect("matching deferred slot");
                self.cached_blocks -= usize::from(slot.block.is_some());
                self.compiled_blocks -=
                    usize::from(slot.has_current_native(self.code_cache_generation));
                slot.block.expect("a deferred slot has translated IR")
            } else {
                let translated = block::translate(&mut self.memory, pc, thumb);
                if self.state.fault != 0 {
                    let kind = self.take_memory_fault(true);
                    self.state.set_pc(pc);
                    return Err(kind);
                }
                match translated.map_err(ExceptionKind::UnsupportedInstruction)? {
                    Translation::SingleStep => {
                        self.replace_block_slot(index, BlockSlot::single_step(tag));
                        return Ok(Loaded::INTERPRETED);
                    }
                    Translation::Block(block) => Box::new(block),
                }
            };
            let (compiled, denied) = self.compile_cached_block(&block, thumb);
            self.replace_block_slot(
                index,
                BlockSlot {
                    tag,
                    entry: compiled.entry,
                    native_generation: self.code_cache_generation,
                    count: block.instruction_count,
                    next_pc: block.next_pc,
                    body: compiled.body,
                    frame: compiled.frame,
                    exchange: compiled.exchange,
                    block: Some(block),
                    denied,
                },
            );
        }
        let slot = self.blocks[index]
            .as_ref()
            .expect("the cache slot was just filled");
        if crate::trace::covers(pc) || !slot.has_current_native(self.code_cache_generation) {
            return Ok(Loaded::INTERPRETED);
        }
        Ok(Loaded {
            entry: slot.entry,
            body: slot.body,
            frame: slot.frame,
            exchange: slot.exchange,
        })
    }

    /// Interprets one block (or a single step).
    /// The register file at `pc`, for `RYNARMIC_TRACE_PC`: one line per instruction, since the
    /// window also caps a block at one instruction (`crate::trace::covers`).
    ///
    /// Out of line and cold: a run without the window set never reaches it, and the block driver
    /// is the hot loop this must not disturb.
    #[cold]
    #[inline(never)]
    fn trace_registers(&self, pc: u32) {
        let r = &self.state.r;
        eprintln!(
            "{pc:08x}  r0={:08x} r1={:08x} r2={:08x} r3={:08x} r4={:08x} r5={:08x} r6={:08x}              r7={:08x} r8={:08x} r9={:08x} r10={:08x} r11={:08x} r12={:08x} sp={:08x} lr={:08x}              cpsr={:08x}",
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
            r[5],
            r[6],
            r[7],
            r[8],
            r[9],
            r[10],
            r[11],
            r[12],
            r[13],
            r[14],
            self.state.cpsr.bits(),
        );
    }

    fn run_interpreted(
        &mut self,
        pc: u32,
        thumb: bool,
        executed: &mut u64,
    ) -> Result<(), ExceptionKind> {
        self.state.materialize_lazy_flags();
        let index = cache_index(pc, thumb);
        let tag = cache_tag(pc, thumb);
        debug_assert!(matches!(&self.blocks[index], Some(slot) if slot.tag == tag));

        let flow = {
            let slot = self.blocks[index]
                .as_ref()
                .expect("the cache slot was just filled");
            let Some(block) = slot.block.as_ref() else {
                // Known not to form a block: single-step
                self.step()?;
                *executed += 1;
                return Ok(());
            };
            let state = &mut self.state;
            let memory = &mut self.memory;
            let mut executor = Executor::new(state, memory);
            if block.has_cond {
                executor.execute_guarded(&block.ops)
            } else {
                executor.execute(&block.ops)
            }
        };
        // Printed **after** the instruction, which is the same point the host's own `--trace` prints
        // at: the two engines are compared line for line, and a trace that stood before execution on
        // one side and after it on the other reads as a divergence that is only an offset.
        if crate::trace::covers(pc) {
            self.trace_registers(pc);
        }

        let slot = self.blocks[index]
            .as_ref()
            .expect("the cache slot was just filled");
        *executed += slot.count as u64;
        let (next_pc, terminal_pc) = (slot.next_pc, slot.block.as_ref().map(|b| b.terminal_pc));

        match flow {
            Flow::Next => self.state.set_pc(next_pc),
            Flow::Branch(target) => self
                .state
                .set_pc(ArmState::branch_target(self.state.thumb(), target)),
            Flow::Exchange(target) => {
                self.state.cpsr.set_t(target & 1 != 0);
                self.state.set_pc(target & !1);
            }
            Flow::Exception(kind) => {
                if let Some(terminal_pc) = terminal_pc {
                    self.state.set_pc(terminal_pc);
                }
                return Err(kind);
            }
        }
        Ok(())
    }

    /// Runs continuously, returning how many instructions actually executed.
    pub fn run(&mut self, max_instructions: u64) -> Result<u64, ExceptionKind> {
        let mut count = 0;
        while count < max_instructions {
            self.step()?;
            count += 1;
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SimpleMemory;

    struct FetchCountingMemory {
        inner: SimpleMemory,
        fetches: usize,
    }

    fn retirement_test_cpu() -> Cpu<SimpleMemory> {
        let mut memory = SimpleMemory::new(0, 0x1000);
        for index in 0..32u32 {
            let pc = index * 4;
            let target = ((index + 1) % 32) * 4;
            let offset = target.wrapping_sub(pc + 8) >> 2;
            memory.write_u32(pc, 0xEA00_0000 | (offset & 0x00FF_FFFF));
        }
        let mut cpu = Cpu::new(memory);
        cpu.set_jit_arena_limit(16);
        cpu.run_cached(17).unwrap();
        assert_eq!(cpu.retired_jit.len(), 16);
        assert_eq!(cpu.jit_arena.len(), 1);
        cpu
    }

    #[cfg(feature = "cache-profile")]
    #[test]
    fn compilation_profile_distinguishes_attempts_from_deferred_and_cached_runs() {
        let mut memory = SimpleMemory::new(0, 0x100);
        memory.write_u32(0, 0xEAFF_FFFE);
        let mut cpu = Cpu::new(memory);
        cpu.set_compile_budget(Some(0));
        cpu.run_cached(1).unwrap();
        assert_eq!(cpu.native_compile_count(), 0);
        assert!(cpu.last_native_compile_profile().is_none());

        cpu.set_compile_budget(Some(1));
        cpu.run_cached(1).unwrap();
        let profile = cpu.last_native_compile_profile().unwrap();
        assert_eq!(profile.sequence, 1);
        assert_eq!(profile.guest_pc, 0);
        assert!(profile.produced_code);
        assert_eq!(
            profile.prepare + profile.trace + profile.emit + profile.register,
            profile.total
        );
        #[cfg(target_arch = "x86_64")]
        {
            let backend = profile.backend.unwrap();
            assert_eq!(backend.guest_pc, profile.guest_pc);
            assert!(backend.code_bytes > 0);
            assert_eq!(
                backend.setup
                    + backend.instructions
                    + backend.finalize
                    + backend.commit
                    + backend.finish,
                backend.total
            );
        }
        cpu.run_cached(100).unwrap();
        assert_eq!(cpu.native_compile_count(), 1);
        assert_eq!(cpu.last_native_compile_profile().unwrap().sequence, 1);
    }

    #[test]
    fn retired_native_metadata_is_reclaimed_in_bounded_batches() {
        let mut cpu = retirement_test_cpu();
        cpu.run_cached(1).unwrap();
        assert_eq!(cpu.retired_jit.len(), 8);
        cpu.run_cached(1).unwrap();
        assert!(cpu.retired_jit.is_empty());
        assert_eq!(cpu.state.pc(), 19 * 4);
        cpu.invalidate_code_cache();
        assert!(cpu.retired_jit.is_empty());
        assert!(cpu.jit_arena.is_empty());
        assert_eq!(cpu.compiled_block_count(), 0);
        assert_eq!(cpu.cached_block_count(), 0);
    }

    #[test]
    fn recycling_before_retirement_finishes_keeps_old_metadata_bounded() {
        let mut cpu = retirement_test_cpu();
        // Simulate the code arena filling sooner in the next generation.
        cpu.jit_arena_limit = 1;
        cpu.run_cached(1).unwrap();
        assert_eq!(cpu.retired_jit.len(), 9); // 16 - batch(8) + one old active block
        for step in 0..100 {
            cpu.run_cached(1).unwrap();
            assert!(cpu.retired_jit.len() <= 16);
            assert_eq!(cpu.jit_arena.len(), 1);
            assert_eq!(cpu.compiled_block_count(), 1);
            assert_eq!(cpu.state.pc(), ((19 + step) % 32) * 4);
        }
        cpu.invalidate_code_cache();
        assert!(cpu.retired_jit.is_empty());
        assert!(cpu.jit_arena.is_empty());
    }

    impl Memory for FetchCountingMemory {
        fn read_u8(&mut self, addr: u32) -> u8 {
            self.inner.read_u8(addr)
        }
        fn write_u8(&mut self, addr: u32, value: u8) {
            self.inner.write_u8(addr, value);
        }
        fn read_u32(&mut self, addr: u32) -> u32 {
            self.fetches += 1;
            self.inner.read_u32(addr)
        }
    }

    #[test]
    fn deferred_compilation_reuses_ir_without_fetching_again() {
        let mut inner = SimpleMemory::new(0, 0x100);
        inner.write_words(0, &[0xEAFF_FFFE]); // b .
        let mut cpu = Cpu::new(FetchCountingMemory { inner, fetches: 0 });
        cpu.set_compile_budget(Some(0));
        cpu.run_cached(1).unwrap();
        assert_eq!(cpu.cached_block_count(), 1);
        assert_eq!(cpu.compiled_block_count(), 0);
        let fetches = cpu.memory.fetches;
        let original = cpu.blocks[cache_index(0, false)]
            .as_ref()
            .unwrap()
            .block
            .as_deref()
            .unwrap() as *const BasicBlock;
        cpu.set_compile_budget(Some(1));
        cpu.run_cached(1).unwrap();
        assert_eq!(
            cpu.memory.fetches, fetches,
            "compilation must not fetch the block again"
        );
        assert_eq!(cpu.compile_budget(), Some(0));
        assert_eq!(cpu.compiled_block_count(), 1);
        let reused = cpu.blocks[cache_index(0, false)]
            .as_ref()
            .unwrap()
            .block
            .as_deref()
            .unwrap() as *const BasicBlock;
        assert_eq!(original, reused, "reuse the existing allocation");
        cpu.invalidate_code_cache();
        assert_eq!(cpu.cached_block_count(), 0);
        assert_eq!(cpu.compiled_block_count(), 0);
    }

    #[test]
    fn expired_native_entries_fall_back_to_ir_until_compilation_quota_returns() {
        let mut inner = SimpleMemory::new(0, 0x200);
        inner.write_words(0, &[0xE3A0_0007, 0xEAFF_FFFE]); // mov r0,#7; b .
        inner.write_words(0x100, &[0xE3A0_0009, 0xEAFF_FFFE]); // mov r0,#9; b .
        let mut cpu = Cpu::new(FetchCountingMemory { inner, fetches: 0 });
        cpu.set_jit_arena_limit(1);
        cpu.run_cached(2).unwrap();
        let old_generation = cpu.code_cache_generation;
        cpu.state.set_pc(0x100);
        cpu.run_cached(2).unwrap();
        assert_ne!(old_generation, cpu.code_cache_generation);
        assert!(
            !cpu.blocks[cache_index(0, false)]
                .as_ref()
                .unwrap()
                .has_current_native(cpu.code_cache_generation)
        );
        let fetches = cpu.memory.fetches;
        cpu.set_compile_budget(Some(0));
        cpu.state.set_pc(0);
        cpu.run_cached(2).unwrap();
        assert_eq!(
            cpu.state.reg(0),
            7,
            "expired code must not enter the overwritten arena"
        );
        assert_eq!(cpu.memory.fetches, fetches);
        assert_eq!(cpu.cached_block_count(), 2);
        assert_eq!(cpu.compiled_block_count(), 1);
        cpu.set_compile_budget(Some(1));
        cpu.state.set_pc(0);
        cpu.run_cached(2).unwrap();
        assert_eq!(cpu.state.reg(0), 7);
        assert_eq!(cpu.memory.fetches, fetches);
        assert_eq!(cpu.compiled_block_count(), 1);
        assert_eq!(cpu.compile_budget(), Some(0));
    }

    #[test]
    fn reverse_linking_rejects_expired_target_bodies() {
        let mut memory = SimpleMemory::new(0, 0x200);
        memory.write_words(0, &[0xE280_0001, 0xEA00_003D]); // add r0,#1; b 0x100
        memory.write_words(0x100, &[0xE281_1001, 0xEAFF_FFBD]); // add r1,#1; b 0
        let mut cpu = Cpu::new(memory);
        cpu.set_jit_arena_limit(1);
        cpu.run_cached(4).unwrap();
        assert_eq!(cpu.state.pc(), 0);
        assert_eq!(
            cpu.linked_site_count(),
            0,
            "old targets cannot be backpatched"
        );
        cpu.run_cached(40).unwrap();
        assert_eq!(cpu.state.pc(), 0);
        assert_eq!(cpu.state.reg(0), 11);
        assert_eq!(cpu.state.reg(1), 11);
        assert_eq!(cpu.compiled_block_count(), 1);
        assert_eq!(cpu.linked_site_count(), 0);
    }

    #[test]
    fn native_generation_wrap_discards_ancient_cache_entries() {
        let mut memory = SimpleMemory::new(0, 0x200);
        memory.write_words(0, &[0xEAFF_FFFE]);
        memory.write_words(0x100, &[0xEAFF_FFFE]);
        let mut cpu = Cpu::new(memory);
        cpu.set_jit_arena_limit(1);
        cpu.code_cache_generation = u64::MAX;
        cpu.run_cached(1).unwrap();
        // Simulate an IR slot left from generation zero while the counter approaches wrap.
        cpu.blocks[cache_index(0, false)]
            .as_mut()
            .unwrap()
            .native_generation = 0;
        cpu.state.set_pc(0x100);
        cpu.run_cached(1).unwrap();
        assert_eq!(cpu.code_cache_generation, 0);
        assert!(cpu.blocks[cache_index(0, false)].is_none());
        assert_eq!(cpu.cached_block_count(), 1);
        assert_eq!(cpu.compiled_block_count(), 1);
    }

    #[test]
    fn capacity_recycling_retains_ir_and_discards_pending_exchange_slots() {
        let mut inner = SimpleMemory::new(0, 0x200);
        inner.write_words(0, &[0xE280_0001, 0xE12F_FF11]); // add r0, #1; bx r1
        inner.write_words(0x100, &[0xE283_3001, 0xE12F_FF12]); // add r3, #1; bx r2
        let mut cpu = Cpu::new(FetchCountingMemory { inner, fetches: 0 });
        cpu.set_jit_arena_limit(1);
        cpu.state.set_reg(1, 0x100);
        cpu.set_compile_budget(Some(0));
        cpu.run_cached(4).unwrap();
        assert_eq!(cpu.cached_block_count(), 2);
        let fetches = cpu.memory.fetches;
        cpu.set_compile_budget(None);
        cpu.run_cached(100).unwrap();
        assert_eq!(cpu.memory.fetches, fetches);
        assert_eq!(cpu.state.reg(0), 26);
        assert_eq!(cpu.state.reg(3), 26);
        assert_eq!(cpu.state.pc(), 0);
        assert_eq!(cpu.cached_block_count(), 2);
        assert_eq!(cpu.compiled_block_count(), 1);
        assert!(cpu.native_cache_recycle_count() > 1);
        let recycles = cpu.native_cache_recycle_count();
        cpu.invalidate_code_cache();
        assert_eq!(cpu.cached_block_count(), 0);
        assert_eq!(cpu.compiled_block_count(), 0);
        assert_eq!(cpu.native_cache_recycle_count(), recycles);
    }

    #[test]
    fn diagnostic_counts_account_for_cache_slot_collisions() {
        let mut memory = SimpleMemory::new(0, 0x50000);
        for pc in [0, 0x40004] {
            memory.write_words(pc, &[0xEAFF_FFFE]);
        }
        assert_eq!(cache_index(0, false), cache_index(0x40004, false));
        let mut cpu = Cpu::new(memory);
        cpu.set_jit_arena_limit(1);
        for pc in [0, 0x40004, 0, 0x40004] {
            cpu.state.set_pc(pc);
            cpu.run_cached(1).unwrap();
            assert_eq!(cpu.cached_block_count(), 1);
            assert_eq!(cpu.compiled_block_count(), 1);
        }
    }

    #[test]
    fn recognizes_call_return_self_loop() {
        let mut memory = crate::memory::SimpleMemory::new(0, 0x1000);
        memory.write_words(0x100, &[0xEB00_000E, 0xE250_0001, 0x1AFF_FFFC, 0xEF00_0000]);
        memory.write_words(0x140, &[0xE1A0_0000, 0xE12F_FF1E]);
        let call = match block::translate(&mut memory, 0x100, false).unwrap() {
            Translation::Block(block) => block,
            Translation::SingleStep => panic!("call must translate"),
        };
        let trace = translate_call_return_trace(&mut memory, &call, false).unwrap();
        assert!(trace.is_some(), "the synthetic BL/BX loop must be eligible");
    }

    #[test]
    fn unroll_call_return_trace_rejects_large_or_faulting_cycles() {
        let mut memory = SimpleMemory::new(0, 0x1000);
        memory.write_words(0x100, &[0xEB00_000E, 0xE250_0001, 0x1AFF_FFFC, 0xEF00_0000]);
        memory.write_words(0x140, &[0xE1A0_0000, 0xE12F_FF1E]);
        let call = match block::translate(&mut memory, 0x100, false).unwrap() {
            Translation::Block(block) => block,
            Translation::SingleStep => panic!("call must translate"),
        };
        let mut trace = translate_call_return_trace(&mut memory, &call, false)
            .unwrap()
            .unwrap();
        unroll_call_return_trace(&mut trace);
        assert_eq!(trace.len(), 6);

        let mut large = translate_call_return_trace(&mut memory, &call, false)
            .unwrap()
            .unwrap();
        large[0].instruction_count = MAX_CALL_SELFLOOP_UNROLL_INSNS + 1;
        unroll_call_return_trace(&mut large);
        assert_eq!(large.len(), 3);

        memory.write_words(
            0x100,
            &[
                0xE591_0000,
                0xEB00_0010,
                0xE250_0001,
                0x1AFF_FFFB,
                0xEF00_0000,
            ],
        );
        memory.write_words(0x14C, &[0xE1A0_0000, 0xE12F_FF1E]);
        let call = match block::translate(&mut memory, 0x100, false).unwrap() {
            Translation::Block(block) => block,
            Translation::SingleStep => panic!("call must translate"),
        };
        let mut faulting = translate_call_return_trace(&mut memory, &call, false)
            .unwrap()
            .unwrap();
        unroll_call_return_trace(&mut faulting);
        assert_eq!(faulting.len(), 3);
    }

    #[test]
    fn recognizes_eight_way_dispatch_chain() {
        let mut program = vec![0; 48];
        program[0] = 0xE202_3007; // and r3, r2, #7
        program[1] = 0xE353_0003; // cmp r3, #3
        program[2] = 0xE284_4001; // add r4, r4, #1
        program[3] = 0x0A00_001B; // beq case3
        program[4] = 0xE312_0004; // tst r2, #4
        program[5] = 0x0A00_0009; // beq low
        program[6] = 0xE353_0005; // cmp r3, #5
        program[7] = 0x0A00_001B; // beq case5
        program[8] = 0xE353_0006; // cmp r3, #6
        program[9] = 0x0A00_001D; // beq case6
        program[10] = 0xE353_0004; // cmp r3, #4
        program[11] = 0x1A00_001F; // bne default
        program[16] = 0xE312_0001; // tst r2, #1
        program[17] = 0x1A00_0005; // bne case1
        program[18] = 0xE353_0002; // cmp r3, #2
        program[19] = 0x0A00_0007; // beq case2
        for (index, value) in [
            (12, 5),
            (20, 1),
            (24, 2),
            (28, 3),
            (32, 4),
            (36, 6),
            (40, 7),
            (44, 8),
        ] {
            program[index] = 0xE280_0000 | value;
            program[index + 1] = 0xE12F_FF1E;
        }
        let mut memory = SimpleMemory::new(0, 0x2000);
        memory.write_words(0x1000, &program);
        let entry = match block::translate(&mut memory, 0x1000, false).unwrap() {
            Translation::Block(block) => block,
            Translation::SingleStep => panic!("dispatch entry must translate"),
        };
        let (index, targets) = translate_dispatch_trace(&mut memory, &entry, false)
            .unwrap()
            .unwrap();
        assert_eq!(index, 3);
        use crate::backend::{X64DispatchFlags, X64DispatchTarget};
        assert_eq!(
            targets,
            [
                (20, 6, X64DispatchFlags::Compare { value: 3, imm: 2 }),
                (24, 4, X64DispatchFlags::Test { value: 2, imm: 1 }),
                (28, 6, X64DispatchFlags::Compare { value: 3, imm: 2 }),
                (32, 0, X64DispatchFlags::Inherit),
                (12, 8, X64DispatchFlags::Compare { value: 3, imm: 4 }),
                (36, 4, X64DispatchFlags::Compare { value: 3, imm: 5 }),
                (40, 6, X64DispatchFlags::Compare { value: 3, imm: 6 }),
                (44, 8, X64DispatchFlags::Compare { value: 3, imm: 4 }),
            ]
            .map(|(pc, charge, flags)| X64DispatchTarget {
                pc: 0x1000 + pc * 4,
                charge,
                flags,
            })
        );
    }

    #[test]
    fn recognizes_native_div_return_self_loop() {
        let mut memory = SimpleMemory::new(0, 0x1000);
        memory.write_words(
            0x100,
            &[
                0xE381_1001, // orr r1, r1, #1
                0xEB00_000D, // bl 0x140
                0xE254_4001, // subs r4, r4, #1
                0x1AFF_FFFB, // bne 0x100
                0xEF00_0000, // swi #0
            ],
        );
        memory.write_words(0x140, &[0xE3A0_0077, 0xE12F_FF1E]);
        let call = match block::translate(&mut memory, 0x100, false).unwrap() {
            Translation::Block(block) => block,
            Translation::SingleStep => panic!("call must translate"),
        };
        let options = X64Options {
            native_x64_div: true,
            x64_div_helper: 0x140,
            x64_div_charge: 7,
            ..X64Options::default()
        };
        let trace = translate_native_div_trace(&mut memory, &call, false, options).unwrap();
        assert_eq!(trace.map(|parts| parts.len()), Some(2));
    }

    #[test]
    fn jit_arena_limit_invalidates_before_compiling() {
        let mut memory = SimpleMemory::new(0, 0x100);
        memory.write_words(
            0,
            &[
                0xEAFF_FFFF, // 0: b 4
                0xEAFF_FFFF, // 4: b 8
                0xEAFF_FFFC, // 8: b 0
            ],
        );
        let mut cpu = Cpu::new(memory);
        cpu.jit_arena_limit = 2;
        cpu.state.set_pc(0);

        // Three blocks run in a cycle, so a limit of 2 forces repeated invalidation; the entries
        // must come from the arena throughout
        cpu.run_cached(12).unwrap();

        assert!(cpu.jit_arena.len() <= 2);
        assert_eq!(cpu.state.pc(), 0);
        assert!(cpu.compiled_block_count() > 0);
    }

    /// Hot blocks that collide under a low-bit-only direct map: each pair shares the low address
    /// bits and differs by a large stride, so a direct map of the low bits would make the two
    /// blocks evict each other every round and recompile each time. The index has to take the
    /// high bits into account.
    #[test]
    fn cache_index_does_not_alias_power_of_two_strided_blocks() {
        for (a, b) in [
            (0x1000_0000u32, 0x1001_4000u32),
            (0x1000_5e10, 0x1004_7e10),
            (0x1000_5e2c, 0x1004_7e2c),
            (0x1000_93ac, 0x1001_53ac),
            (0x1002_53ac, 0x1000_53ac),
        ] {
            assert_ne!(
                cache_index(a, false),
                cache_index(b, false),
                "{a:#x} and {b:#x} sharing a slot would evict each other and recompile every round"
            );
        }
        assert_ne!(
            cache_index(0x1000_0000, false),
            cache_index(0x1004_0000, false),
            "the high bits have to take part in the index"
        );
        assert_ne!(
            cache_index(0x1000_0000, false),
            cache_index(0x1000_0000, true),
            "the ARM and Thumb blocks at one address must not share a slot either"
        );
    }
}
