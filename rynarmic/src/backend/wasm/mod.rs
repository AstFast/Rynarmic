//! WebAssembly backend for real kernels.
//!
//! One wasm function per basic block: no arguments, returns the new PC, guest
//! registers live in locals, `ArmState` lives in the shared linear memory at
//! [`STATE_BASE`]. Field offsets come from `offset_of!`, so the emitter and the
//! runtime can never disagree about the layout.
//!
//! Flag semantics mirror [`crate::executor`] exactly:
//! * arithmetic sets NZCV from an exact carry/overflow computation (a 64-bit
//!   signed sum for overflow), for `ADD/ADC/SUB/SBC/RSB/RSC` alike;
//! * logical operations set NZC and leave V alone, C coming from the shifter
//!   (or the old C when nothing is shifted);
//! * `MUL` sets NZ only.
//!
//! Emitted today: `Alu` (all sixteen, immediate and register shifts, flags,
//! test ops), `Mul`/`MulLong`/`MulHalf`/`MulWordHalf`, `Clz`, `Saturating`
//! (`QADD`/`QSUB`/`QDADD`/`QDSUB`), `Swap` (`SWP`/`SWPB`), `Load`/`Store` of
//! every width with pre/post index and writeback, `LoadDouble`/`StoreDouble`
//! (`LDRD`/`STRD`), LDM/STM, `ReadStatus`/`WriteStatus` (`MRS`/`MSR`), `Swi`
//! and `Breakpoint` (`SVC`/`BKPT`, as a marker plus an exit at that
//! instruction), `Cond` guards, and the three control transfers. The register
//! match has no catch-all, so a new IR shape cannot slip through unwritten.
//!
//! What a block can be refused for is memory, never an instruction: an access
//! whose instruction address the block cannot name — a [`BasicBlock`] assembled
//! by hand without an `op_pc` table — is refused rather than approximated,
//! because a side exit has to point the host at the instruction it stopped at.
//! Everything else compiles: an absolute address outside every declared window
//! becomes a side exit at that instruction, not a refusal.

use std::mem::offset_of;

use wasm_encoder::{
    BlockType, BranchHint, BranchHints, CodeSection, ConstExpr, EntityType, ExportKind,
    ExportSection, Function, FunctionSection, GlobalSection, GlobalType, Instruction, MemArg,
    MemoryType, Module, TypeSection, ValType,
};

use crate::ir::facts::{may_fault, reads_reg, writes_reg};
use crate::ir::{Address, AluOp, IrOp, MemSize, SatOp, ShiftType, Shifter, Value};
use crate::state::{ArmState, Cpsr};
use crate::{
    BasicBlock,
    block::{EntryFlags, cpsr_bits, flag_live_mask_with, flag_read_mask, flag_write_mask},
};

pub mod layout;
pub mod region;
pub mod runtime;
pub use layout::{
    LayoutError, PAGE_SIZE, STATUS_SIDE_EXIT, SideExit, WasmLayout, WasmWindow, WindowSpec,
    exit_info,
};
pub use region::{CompilePolicy, WasmBackend, WasmCounters, WasmRun, WasmStop};
pub use runtime::{CompileTicket, Compiled, WasmInstance, WasmRuntime, WasmRuntimeError};

/// Guest RAM occupies `[0, RAM_SIZE)`; the state area starts right after it.
///
/// These two constants describe [`WasmLayout::default`], the fixture layout every pre-existing test
/// was written against. A module compiled for a different layout gets its addresses from
/// [`WasmLayout`] instead; these are kept so the old entry points and their tests keep meaning what
/// they always did.
pub const RAM_SIZE: u32 = 64 * 1024;
/// Page-aligned start of `ArmState` (page 1 of the shared memory).
pub const STATE_BASE: u32 = RAM_SIZE;

const R_OFF: u32 = offset_of!(ArmState, r) as u32;
const CPSR_OFF: u32 = offset_of!(ArmState, cpsr) as u32;
const FAULT_OFF: u32 = offset_of!(ArmState, fault) as u32;
const BUDGET_OFF: u32 = offset_of!(ArmState, jit_budget) as u32;

/// Address of `r[index]` inside the shared memory.
pub fn r_addr(index: u32) -> u32 {
    STATE_BASE + R_OFF + 4 * index
}

/// Address of the `CPSR` word.
pub fn cpsr_addr() -> u32 {
    STATE_BASE + CPSR_OFF
}

/// Address of the access-fault flag.
pub fn fault_addr() -> u32 {
    STATE_BASE + FAULT_OFF
}

/// Address of the instruction budget.
pub fn budget_addr() -> u32 {
    STATE_BASE + BUDGET_OFF
}

// Locals: r0..r15, the CPSR word, nine i32 temps, one i64 temp.
const CPSR: u32 = 16;
const T0: u32 = 17;
const T1: u32 = 18;
const T2: u32 = 19;
const T3: u32 = 20;
const T4: u32 = 21;
const T5: u32 = 22;
const T6: u32 = 23;
const T7: u32 = 24;
const RET: u32 = 25;
/// Remaining budget while a fused loop iterates; written back once on exit.
const BUD: u32 = 26;
// The deferred-flag tuple holds the operands and result of the last instruction that set the
// flags. They are dedicated locals because everything else clobbers T0..T7; the materialization
// at a block exit is the only reader.
const PA: u32 = 27;
const PB: u32 = 28;
const PRES: u32 = 29;
/// The guest PC a side exit has to report; written on the cold exit path only.
const XP: u32 = 30;

/// r0..r15, CPSR, T0..T7, RET, BUD, PA, PB, PRES, XP.
const LOCALS_I32: u32 = 31;
/// The one i64 local: the sign-extended sum used for the overflow flag. It is declared after the
/// i32 block, so its index is exactly `LOCALS_I32` — which is why it is derived rather than spelled
/// out, and why adding an i32 local must not silently renumber it.
const SQ: u32 = LOCALS_I32;
const LOCALS_I64: u32 = 1;

/// All four flags, in the [`crate::block`] bit-set encoding the liveness table uses.
const F_ALL: u8 = 0xF;

/// Why a block cannot be compiled by this backend yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unsupported(pub &'static str);

/// Knobs for the batch compilers. Defaults select the portable configuration;
/// experimental variants remain opt-in.
///
/// [`Default`] is the measured-best portable configuration: self/cross-loop fusion,
/// selective flags, deferred flags, slim simple-condition reads, merged memory guards and merged
/// post-index writebacks are on. Tier slicing, branch hints and Wasm SIMD remain opt-in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchOptions {
    /// Keep a self-looping block's iterations inside one wasm `loop` instead of going back through
    /// `br_table`, avoiding dispatcher overhead on the backedge.
    pub fuse_self_loops: bool,
    /// Fold a recognized A -> B -> A cycle into A's arm. Kernels without that
    /// shape emit byte-identical modules.
    pub fuse_cross_loops: bool,
    /// Compute only the flags the block's remaining operations actually read. `cmp` followed by
    /// `bne` needs Z alone, but the full form computes N, Z, C and V and merges all four.
    pub selective_flags: bool,
    /// Keep the flag write in locals (`PA`/`PB`/`PRES`) and materialize it into the CPSR only where
    /// the value is actually needed: at a conditional branch, at a block exit, and before a
    /// faulting access. A `subs` + `bne` pair then costs about 13 wasm instructions instead of 35,
    /// because the carry/overflow arithmetic and the read-modify-write of the CPSR word move off
    /// the hot path.
    ///
    /// Only a fused self-looping block without a direct CPSR consumer qualifies. A `Cond` guard is
    /// allowed when its region leaves flags untouched: the guard may read the tuple, and both paths
    /// then carry the same pending write. Conditional flag writes and cross-block cycles stay eager.
    pub deferred_flags: bool,
    /// Block-level instruction threshold before returning to the wrapper. The last block still runs
    /// whole, so a call may overshoot by one block. The wrapper re-enters while work remains, giving
    /// engines without OSR repeated calls to tier up.
    pub slice_instructions: Option<u32>,
    /// Emit Chrome 137+ branch hints for cold fault/budget exits and hot loop back edges.
    pub branch_hints: bool,
    /// Use a masked CPSR read for simple N/Z/C/V conditions; compound conditions stay normalized.
    pub slim_flag_bits: bool,
    /// Coalesce guards for consecutive same-base memory runs, with a checked cold path.
    pub merge_memory_guards: bool,
    /// On the guard-proven hot path, defer consecutive post-index writebacks and fold their
    /// cumulative offsets into memory arguments. The checked cold path keeps per-access writeback.
    pub merge_memory_writebacks: bool,
    /// Lower a four-load/four-store 16-byte copy to one v128 load and one v128 store on the
    /// guard-proven hot path. The resulting module requires an engine with Wasm SIMD enabled.
    pub simd_memory: bool,
    /// Keep a SIMD copy's four lanes in the v128 local until a block exit, budget exit, or checked
    /// memory access. Only single-copy self-loop blocks whose later operations do not read or write
    /// those four registers qualify. Requires `simd_memory` and merged memory guards.
    pub defer_simd_extracts: bool,
    /// Inline a static leaf call and its `bx lr` return into a self-looping caller, removing two
    /// batch dispatches. Callee and return code must be non-faulting; internal segment boundaries
    /// preserve budget hand-backs and materialize flags.
    pub fuse_call_returns: bool,
    /// Emit adjacent same-condition `Cond` regions under one guard when the first region leaves flags
    /// untouched. This removes duplicate condition evaluation and branches without changing semantics.
    pub fuse_cond_regions: bool,
    /// Lower adjacent same-condition, single-result ALU guards to one condition value and `select`.
    /// Flag-writing, faulting, multi-operation and PC-writing guards keep their original control flow.
    pub branchless_cond_alu: bool,
    /// Lower a fused self-loop's terminal `subs rN,rN,#1; bne self` tail to a direct decrement and
    /// back-edge branch. Full NZCV remains pending until a loop exit or budget hand-back.
    pub specialize_loop_tail: bool,
    /// Replace non-zero calls to `wasm_div_helper` with `i32.div_u`. Zero divisors still enter the
    /// original helper. This is an ABI-level optimization: caller-saved r1..r3 may retain values
    /// different from the software helper, and `wasm_div_charge` is added to the budget for each
    /// replaced call so skipping helper blocks cannot make the work budget unlimited.
    pub native_wasm_div: bool,
    /// Guest address of the unsigned division helper replaced by `native_wasm_div`.
    pub wasm_div_helper: u32,
    /// Conservative guest-work charge for one replaced non-zero division call.
    pub wasm_div_charge: u32,
}

impl Default for BatchOptions {
    fn default() -> Self {
        Self {
            fuse_self_loops: true,
            fuse_cross_loops: true,
            selective_flags: true,
            deferred_flags: true,
            slice_instructions: None,
            branch_hints: false,
            slim_flag_bits: true,
            merge_memory_guards: true,
            merge_memory_writebacks: true,
            simd_memory: false,
            defer_simd_extracts: false,
            fuse_call_returns: true,
            fuse_cond_regions: false,
            branchless_cond_alu: false,
            specialize_loop_tail: true,
            native_wasm_div: false,
            wasm_div_helper: 0,
            wasm_div_charge: 0,
        }
    }
}

/// How one guest instruction defines the CPSR bits, kept so the write can be materialized later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlagKind {
    /// `PA + PB` into `PRES`: carry is `res < a`, overflow is `(~(a^b) & (a^res)) >> 31`.
    Add,
    /// `PA - PB` into `PRES`: carry is `a >= b`, overflow is `((a^b) & (a^res)) >> 31`.
    Sub,
    /// `a - 1` into `PRES`: carry is `res != 0xffffffff`, overflow is `res == 0x7fffffff`.
    SubOne,
    /// A bitwise result into `PRES`; C, when it is written at all, is already 0/1 in `PB`.
    Logic,
    /// `PA * PB` (or with an accumulate) into `PRES`: N and Z only, C and V keep their values.
    Mul,
}

/// A pending flag write: which bits it defines, and how to get them from `PA`/`PB`/`PRES`.
#[derive(Clone, Copy, Debug)]
struct Pending {
    kind: FlagKind,
    /// CPSR bits (`Cpsr::N` … `Cpsr::V`) this instruction writes.
    bits: u32,
}

fn memarg(align: u32) -> MemArg {
    memarg_at(align, 0)
}

/// Memory argument with a static byte offset, so `[base, #imm]` needs no add.
fn memarg_at(align: u32, offset: u32) -> MemArg {
    MemArg {
        offset: u64::from(offset),
        align,
        target: wasm_encoder::MemArgTarget::Memory(0),
        ordering: None,
    }
}

/// Wraps a batch `run(entry, n)` in a wasm-side repeat loop. Registers and CPSR are reset before
/// every call, execution stops at the first fault, and the returned i32 is total guest work charged.
pub fn compile_repeat_wrapper(initial_regs: &[u32; 16]) -> Vec<u8> {
    let mut module = Module::new();

    let mut types = TypeSection::new();
    types
        .ty()
        .function([ValType::I32, ValType::I32], [ValType::I32]);
    types
        .ty()
        .function([ValType::I32, ValType::I32, ValType::I32], [ValType::I32]);
    module.section(&types);

    let mut imports = wasm_encoder::ImportSection::new();
    imports.import(
        "env",
        "memory",
        EntityType::Memory(MemoryType {
            minimum: 2,
            maximum: Some(2),
            memory64: false,
            shared: false,
            page_size_log2: None,
        }),
    );
    imports.import("env", "run", EntityType::Function(0));
    module.section(&imports);

    let mut functions = FunctionSection::new();
    functions.function(1);
    module.section(&functions);

    let mut exports = ExportSection::new();
    exports.export("run_repeat", ExportKind::Func, 1);
    module.section(&exports);

    let mut codes = CodeSection::new();
    let mut f = Function::new([(3, ValType::I32)]);
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::LocalSet(3));
    f.instruction(&Instruction::Block(BlockType::Empty));
    f.instruction(&Instruction::Loop(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(2));
    f.instruction(&Instruction::I32Eqz);
    f.instruction(&Instruction::BrIf(1));
    for reg in 0..16u32 {
        f.instruction(&Instruction::I32Const(r_addr(reg) as i32));
        f.instruction(&Instruction::I32Const(initial_regs[reg as usize] as i32));
        f.instruction(&Instruction::I32Store(memarg(2)));
    }
    f.instruction(&Instruction::I32Const(cpsr_addr() as i32));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Store(memarg(2)));
    f.instruction(&Instruction::I32Const(budget_addr() as i32));
    f.instruction(&Instruction::I32Load(memarg(2)));
    f.instruction(&Instruction::LocalSet(4));
    f.instruction(&Instruction::LocalGet(4));
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::I32LeS);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(4));
    f.instruction(&Instruction::LocalSet(5));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::LocalSet(5));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalGet(0));
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::Call(0));
    f.instruction(&Instruction::Drop);
    f.instruction(&Instruction::LocalGet(3));
    f.instruction(&Instruction::LocalGet(5));
    f.instruction(&Instruction::I32Const(budget_addr() as i32));
    f.instruction(&Instruction::I32Load(memarg(2)));
    f.instruction(&Instruction::I32Sub);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalSet(3));
    f.instruction(&Instruction::I32Const(fault_addr() as i32));
    f.instruction(&Instruction::I32Load(memarg(2)));
    f.instruction(&Instruction::BrIf(1));
    f.instruction(&Instruction::LocalGet(2));
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32Sub);
    f.instruction(&Instruction::LocalSet(2));
    f.instruction(&Instruction::Br(0));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalGet(3));
    f.instruction(&Instruction::End);
    codes.function(&f);
    module.section(&codes);

    module.finish()
}

/// Repeats an independent kernel in wasm until `target` guest instructions are charged or the first fault.
pub fn compile_sustained_wrapper(initial_regs: &[u32; 16], initial_cpsr: u32) -> Vec<u8> {
    let mut module = Module::new();

    let mut types = TypeSection::new();
    types
        .ty()
        .function([ValType::I32, ValType::I32], [ValType::I32]);
    types
        .ty()
        .function([ValType::I32, ValType::I32, ValType::I32], [ValType::I32]);
    module.section(&types);

    let mut imports = wasm_encoder::ImportSection::new();
    imports.import(
        "env",
        "memory",
        EntityType::Memory(MemoryType {
            minimum: 2,
            maximum: Some(2),
            memory64: false,
            shared: false,
            page_size_log2: None,
        }),
    );
    imports.import("env", "run", EntityType::Function(0));
    module.section(&imports);

    let mut functions = FunctionSection::new();
    functions.function(1);
    module.section(&functions);

    let mut exports = ExportSection::new();
    exports.export("run_sustained", ExportKind::Func, 1);
    module.section(&exports);

    let mut codes = CodeSection::new();
    let mut f = Function::new([(5, ValType::I32)]);
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::LocalSet(3));
    f.instruction(&Instruction::Block(BlockType::Empty));
    f.instruction(&Instruction::Loop(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(3));
    f.instruction(&Instruction::LocalGet(2));
    f.instruction(&Instruction::I32GeS);
    f.instruction(&Instruction::BrIf(1));
    for reg in 0..16u32 {
        f.instruction(&Instruction::I32Const(r_addr(reg) as i32));
        f.instruction(&Instruction::I32Const(initial_regs[reg as usize] as i32));
        f.instruction(&Instruction::I32Store(memarg(2)));
    }
    f.instruction(&Instruction::I32Const(cpsr_addr() as i32));
    f.instruction(&Instruction::I32Const(initial_cpsr as i32));
    f.instruction(&Instruction::I32Store(memarg(2)));
    f.instruction(&Instruction::I32Const(budget_addr() as i32));
    f.instruction(&Instruction::I32Load(memarg(2)));
    f.instruction(&Instruction::LocalSet(4));
    f.instruction(&Instruction::LocalGet(4));
    f.instruction(&Instruction::LocalSet(5));
    f.instruction(&Instruction::LocalGet(4));
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::I32GtS);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::LocalSet(5));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalGet(0));
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::Call(0));
    f.instruction(&Instruction::Drop);
    f.instruction(&Instruction::I32Const(budget_addr() as i32));
    f.instruction(&Instruction::I32Load(memarg(2)));
    f.instruction(&Instruction::LocalSet(6));
    f.instruction(&Instruction::LocalGet(5));
    f.instruction(&Instruction::LocalGet(6));
    f.instruction(&Instruction::I32Sub);
    f.instruction(&Instruction::LocalSet(7));
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::I32Eqz);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::LocalSet(7));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalGet(3));
    f.instruction(&Instruction::LocalGet(7));
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalSet(3));
    f.instruction(&Instruction::I32Const(fault_addr() as i32));
    f.instruction(&Instruction::I32Load(memarg(2)));
    f.instruction(&Instruction::BrIf(1));
    f.instruction(&Instruction::LocalGet(7));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32LeS);
    f.instruction(&Instruction::BrIf(1));
    f.instruction(&Instruction::Br(0));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalGet(3));
    f.instruction(&Instruction::End);
    codes.function(&f);
    module.section(&codes);

    module.finish()
}

/// Emits one wasm module holding the block function, exported as `run`.
pub fn compile_block(block: &BasicBlock) -> Result<Vec<u8>, Unsupported> {
    let mut module = Module::new();

    let mut types = TypeSection::new();
    types.ty().function([], [ValType::I32]);
    module.section(&types);

    let mut imports = wasm_encoder::ImportSection::new();
    imports.import(
        "env",
        "memory",
        EntityType::Memory(MemoryType {
            minimum: 2,
            maximum: Some(2),
            memory64: false,
            shared: false,
            page_size_log2: None,
        }),
    );
    module.section(&imports);

    let mut functions = FunctionSection::new();
    functions.function(0);
    module.section(&functions);

    let mut exports = ExportSection::new();
    exports.export("run", ExportKind::Func, 0);
    module.section(&exports);

    let mut codes = CodeSection::new();
    let mut f = Function::new([(LOCALS_I32, ValType::I32), (LOCALS_I64, ValType::I64)]);
    emit_block_body(&mut f, block, true, false, false, false)?;
    f.instruction(&Instruction::End);
    codes.function(&f);
    module.section(&codes);

    Ok(module.finish())
}

/// Emits a block function body: prologue, body, epilogue, and the `(result i32)`
/// new PC. Shared by the single-block modules and by batch modules.
fn emit_block_body(
    f: &mut Function,
    block: &BasicBlock,
    charge_budget: bool,
    fuse_loop: bool,
    selective_flags: bool,
    deferred_flags: bool,
) -> Result<(), Unsupported> {
    // A written register needs its entry value even when the block only writes it: the fault path
    // spills the **whole** register file (a faulting access has to hand the host exactly the state
    // the interpreter leaves), so a local that was never loaded would be spilled as zero. The
    // batch path already folds `written` in for the same reason; this one has to as well, or the
    // registers a block merely writes would be zeroed by its own fault handler.
    let (needs, written) = analyse(block);
    let must_load = needs | written;

    for r in 0..16u32 {
        if must_load & (1 << r) == 0 {
            continue;
        }
        f.instruction(&Instruction::I32Const(r_addr(r) as i32));
        f.instruction(&Instruction::I32Load(memarg(2)));
        f.instruction(&Instruction::LocalSet(r));
    }
    f.instruction(&Instruction::I32Const(cpsr_addr() as i32));
    f.instruction(&Instruction::I32Load(memarg(2)));
    f.instruction(&Instruction::LocalSet(CPSR));

    // Budget accounting, as the x64 backend does it: a block charges its own
    // instruction count, and the driver checks for exhaustion after it returns.
    // A fused loop charges per iteration instead, because it does not return.
    if charge_budget && !fuse_loop {
        f.instruction(&Instruction::I32Const(budget_addr() as i32));
        f.instruction(&Instruction::I32Const(budget_addr() as i32));
        f.instruction(&Instruction::I32Load(memarg(2)));
        f.instruction(&Instruction::I32Const(block.instruction_count as i32));
        f.instruction(&Instruction::I32Sub);
        f.instruction(&Instruction::I32Store(memarg(2)));
    }

    // Three nested scopes:
    //   OUT — its end is the epilogue, shared by both paths;
    //   F   — its end is the cold fault handler;
    //   B   — its end is the normal continuation.
    // A branch always lands at the *end* of its target block, which is why the
    // cold code sits between the `End`s instead of inside an `if`.
    f.instruction(&Instruction::Block(BlockType::Empty)); // OUT
    f.instruction(&Instruction::Block(BlockType::Empty)); // F
    f.instruction(&Instruction::I32Const(block.next_pc as i32));
    f.instruction(&Instruction::LocalSet(RET));
    f.instruction(&Instruction::Block(BlockType::Empty)); // B

    // Fusion: a block whose taken branch loops back to its own start becomes a
    // wasm `loop`. The prologue, the epilogue and the dispatch then run once per
    // *trip*, not once per iteration — which is the whole point on the hot loops
    // of every kernel (all of them are `... ; bne self`).
    let base = if fuse_loop {
        // The budget lives in a local for the whole trip and is written back once
        // in the epilogue: charging it through memory every iteration would put a
        // store-to-load dependency in the innermost loop.
        f.instruction(&Instruction::I32Const(budget_addr() as i32));
        f.instruction(&Instruction::I32Load(memarg(2)));
        f.instruction(&Instruction::LocalSet(BUD));
        // A fused loop does not return, so it charges itself per iteration; the
        // dispatcher skips its charge for a fused block. The exhaustion exit
        // hands back the block's own PC, which is what keeps `b .` terminating
        // exactly on the budget.
        //
        // Order: check, then charge. The check that runs on every iteration after
        // this one lives at the back edge, where the deferred flag tuple is known
        // (see `Emitter::back_edge`); this one covers arriving with the budget
        // already spent, and runs once per trip.
        f.instruction(&Instruction::LocalGet(BUD));
        f.instruction(&Instruction::I32Const(0));
        f.instruction(&Instruction::I32LeS);
        f.instruction(&Instruction::If(BlockType::Empty));
        f.instruction(&Instruction::I32Const(block.start_pc as i32));
        f.instruction(&Instruction::LocalSet(RET));
        f.instruction(&Instruction::Br(1)); // -> B's end
        f.instruction(&Instruction::End);
        f.instruction(&Instruction::LocalGet(BUD));
        f.instruction(&Instruction::I32Const(block.instruction_count as i32));
        f.instruction(&Instruction::I32Sub);
        f.instruction(&Instruction::LocalSet(BUD));
        f.instruction(&Instruction::Loop(BlockType::Empty)); // L
        1
    } else {
        0
    };

    let mut st = Emitter {
        layout: WasmLayout::default(),
        op_pc: block.op_pc.clone(),
        written,
        returned: false,
        nesting: base,
        raise_exit: None,
        loop_pc: if fuse_loop {
            Some(block.start_pc)
        } else {
            None
        },
        deferred: deferred_flags && fuse_loop && can_defer_flags(block),
        pending: None,
        entry_need: entry_flag_need(block),
        loop_count: block.instruction_count,
        branch_hints: None,
        slim_flag_bits: false,
        merge_memory_guards: false,
        merge_memory_writebacks: false,
        simd_local: None,
        simd_pending_local: None,
        pending_simd: None,
        defer_simd_extracts: false,
        fuse_cond_regions: false,
        select_cond_local: None,
        loop_tail: None,
        native_div_helper: None,
        next_pc: block.next_pc,
        div_charge: 0,
    };
    let live = if selective_flags {
        Some(&block.flag_live_mask_at[..])
    } else {
        None
    };
    st.emit_range(f, &block.ops, 0, live)?;
    // The fall-through exit owes the CPSR the same as any branch out.
    st.materialize_simd(f);
    st.materialize(f, F_ALL);

    if fuse_loop {
        f.instruction(&Instruction::End); // closes L — the fall-through exit
    }
    f.instruction(&Instruction::End); // closes B — normal exits land here
    f.instruction(&Instruction::Br(1)); // ...and skip the fault handler
    f.instruction(&Instruction::End); // closes F — a guarded access lands here
    // Shared side-exit handler: the record is already written by the guard site, so all that is
    // left is to stop the slice and hand over an **interpreter-exact** state — the whole register
    // file, the materialized CPSR, and the PC of the instruction that side-exited.
    f.instruction(&Instruction::I32Const(fault_addr() as i32));
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32Store(memarg(2)));
    st.spill_all(f);
    f.instruction(&Instruction::LocalGet(XP));
    f.instruction(&Instruction::LocalSet(RET));
    f.instruction(&Instruction::End); // closes OUT — both paths fall through

    if fuse_loop {
        // One write-back per trip, and it also covers the exhaustion exit.
        f.instruction(&Instruction::I32Const(budget_addr() as i32));
        f.instruction(&Instruction::LocalGet(BUD));
        f.instruction(&Instruction::I32Store(memarg(2)));
    }

    st.epilogue(f);
    f.instruction(&Instruction::LocalGet(RET));
    Ok(())
}

/// Whether the block's taken branch is a loop back to its own first instruction.
fn is_self_loop(block: &BasicBlock) -> bool {
    if !cfg!(feature = "wasm-fuse") {
        return false;
    }
    self_loop_target(block) == Some(block.start_pc)
}

fn loop_tail_plan(block: &BasicBlock) -> Option<LoopTailPlan> {
    let tail = block.ops.get(block.ops.len().checked_sub(2)?..)?;
    let [alu, branch] = tail else {
        return None;
    };
    let IrOp::Alu {
        op: AluOp::Sub,
        dst: Some(reg @ 0..=14),
        a: Value::Reg(a),
        b: Some(Value::Imm(1)),
        set_flags: true,
    } = alu
    else {
        return None;
    };
    if *a != *reg
        || !matches!(
            branch,
            IrOp::BranchConditional {
                cond: 1,
                target: Value::Imm(target),
            } if *target == block.start_pc
        )
    {
        return None;
    }
    Some(LoopTailPlan { reg: *reg })
}

/// The static branch target the block ends on, if there is exactly one.
fn self_loop_target(block: &BasicBlock) -> Option<u32> {
    let mut target = None;
    for op in &block.ops {
        match op {
            IrOp::Jump {
                target: Value::Imm(t),
            }
            | IrOp::BranchConditional {
                target: Value::Imm(t),
                ..
            } => target = Some(*t),
            _ => {}
        }
    }
    target
}

#[derive(Clone, Copy)]
struct CrossLoop {
    tail: usize,
}

/// Recognizes A -> B -> A, where A falls through to B and its taken conditional
/// branch exits forward. B's jump is the only edge folded into A's arm.
fn cross_loop_at(blocks: &[BasicBlock], head: usize) -> Option<CrossLoop> {
    let head_block = &blocks[head];
    let Some(IrOp::BranchConditional {
        target: Value::Imm(exit),
        ..
    }) = top_level_terminal(head_block)
    else {
        return None;
    };
    if exit <= head_block.start_pc || exit == head_block.next_pc {
        return None;
    }
    let tail = blocks
        .iter()
        .position(|b| b.start_pc == head_block.next_pc)?;
    if tail == head {
        return None;
    }
    let tail_block = &blocks[tail];
    let Some(IrOp::Jump {
        target: Value::Imm(back),
    }) = top_level_terminal(tail_block)
    else {
        return None;
    };
    if back != head_block.start_pc {
        return None;
    }
    Some(CrossLoop { tail })
}

fn top_level_terminal(block: &BasicBlock) -> Option<IrOp> {
    let mut i = 0;
    while i < block.ops.len() {
        let op = block.ops[i];
        if let IrOp::Cond { skip, .. } = op {
            i += 1 + skip as usize;
            continue;
        }
        if matches!(
            op,
            IrOp::Jump { .. } | IrOp::BranchConditional { .. } | IrOp::JumpExchange { .. }
        ) {
            return (i + 1 == block.ops.len()).then_some(op);
        }
        i += 1;
    }
    None
}

fn has_memory_access(block: &BasicBlock) -> bool {
    block.ops.iter().any(|op| {
        matches!(
            op,
            IrOp::Load { .. }
                | IrOp::Store { .. }
                | IrOp::LoadMultiple { .. }
                | IrOp::StoreMultiple { .. }
        )
    })
}

/// Emits one module holding every block in `blocks`, plus an exported
/// `run(pc, n)` that dispatches between them with `br_table`: no table, no
/// `call_indirect`. Dispatch stays inside wasm, which is the only way to avoid
/// paying a host call per block.
pub fn compile_batch(blocks: &[BasicBlock], base_pc: u32) -> Result<Vec<u8>, Unsupported> {
    if blocks.is_empty() {
        return Err(Unsupported("empty batch"));
    }
    // Index blocks by their instruction slot relative to the batch base, so a
    // `br_table` can dispatch on `(pc - base) / 4` directly.
    let slots = blocks.len().max(1);
    let table_len = blocks
        .iter()
        .map(|b| ((b.start_pc - base_pc) / 4) as usize)
        .max()
        .unwrap_or(0)
        + 1;

    let mut module = Module::new();

    let mut types = TypeSection::new();
    types.ty().function([], [ValType::I32]); // type 0: a block
    types
        .ty()
        .function([ValType::I32, ValType::I32], [ValType::I32]); // type 1: run
    module.section(&types);

    let mut imports = wasm_encoder::ImportSection::new();
    imports.import(
        "env",
        "memory",
        EntityType::Memory(MemoryType {
            minimum: 2,
            maximum: Some(2),
            memory64: false,
            shared: false,
            page_size_log2: None,
        }),
    );
    module.section(&imports);

    let mut functions = FunctionSection::new();
    for _ in 0..blocks.len() {
        functions.function(0);
    }
    functions.function(1);
    module.section(&functions);

    let mut exports = ExportSection::new();
    exports.export("run", ExportKind::Func, blocks.len() as u32);
    module.section(&exports);

    let mut codes = CodeSection::new();
    for block in blocks {
        let mut f = Function::new([(LOCALS_I32, ValType::I32), (LOCALS_I64, ValType::I64)]);
        emit_block_body(&mut f, block, false, is_self_loop(block), false, false)?;
        f.instruction(&Instruction::End);
        codes.function(&f);
    }

    // run(pc, n) -> pc: dispatch inside wasm, one `br_table` per block.
    // run(pc, n) -> pc: the dispatch loop lives inside wasm. `br_table` on
    // `(pc - base) / 4` hits the block whose slot it lands in, so no table and no
    // `call_indirect` anywhere in the hot path. The budget is kept in a local for
    // the whole call and written back once on exit, instead of a load/store per
    // block: the field is only observable from the host between calls.
    let mut f = Function::new([(3, ValType::I32)]);
    f.instruction(&Instruction::I32Const(fault_addr() as i32));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Store(memarg(2)));
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::I32Eqz);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I32)));
    f.instruction(&Instruction::LocalGet(0));
    f.instruction(&Instruction::Else);
    let pc = 2u32; // params are locals 0 and 1
    let count = 3u32;
    let budget = 4u32;
    f.instruction(&Instruction::LocalGet(0));
    f.instruction(&Instruction::LocalSet(pc));
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::LocalSet(count));
    f.instruction(&Instruction::I32Const(budget_addr() as i32));
    f.instruction(&Instruction::I32Load(memarg(2)));
    f.instruction(&Instruction::LocalSet(budget));

    let arms = table_len + 1; // one label per slot, plus the miss arm
    let mut targets: Vec<Option<u32>> = Vec::new();
    for slot in 0..table_len {
        targets.push(
            blocks
                .iter()
                .position(|b| ((b.start_pc - base_pc) / 4) as usize == slot)
                .map(|i| i as u32),
        );
    }

    f.instruction(&Instruction::Block(BlockType::Empty)); // EXIT
    f.instruction(&Instruction::Loop(BlockType::Empty)); // LOOP
    f.instruction(&Instruction::LocalGet(count));
    f.instruction(&Instruction::I32Eqz);
    f.instruction(&Instruction::BrIf(1)); // count spent -> EXIT
    f.instruction(&Instruction::LocalGet(budget));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32LeS);
    f.instruction(&Instruction::BrIf(1)); // budget spent -> EXIT

    for _ in 0..arms {
        f.instruction(&Instruction::Block(BlockType::Empty));
    }
    // The selector has to be pushed inside the innermost arm: entering a block
    // resets the operand stack to its own height, so a value pushed before the
    // nesting is invisible to the `br_table`.
    f.instruction(&Instruction::LocalGet(pc));
    f.instruction(&Instruction::I32Const(base_pc as i32));
    f.instruction(&Instruction::I32Sub);
    f.instruction(&Instruction::I32Const(2));
    f.instruction(&Instruction::I32ShrU);
    // Depth of slot s is `arms - 1 - s`; the miss arm is innermost (depth 0).
    let mut depths: Vec<u32> = (0..table_len).map(|s| (arms - 1 - s) as u32).collect();
    depths.push(0);
    f.instruction(&Instruction::BrTable(depths.into(), 0));

    // Miss arm: hand the pc back to the host.
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::Br(table_len as u32 + 1)); // -> EXIT

    // Each slot's body sits after its own `End`. While emitting slot `s` the
    // open scopes are slots 0..s-1 plus LOOP, so LOOP is at depth `s`.
    for slot in (0..table_len).rev() {
        f.instruction(&Instruction::End);
        if let Some(i) = targets[slot] {
            let block = &blocks[i as usize];
            f.instruction(&Instruction::Call(i));
            f.instruction(&Instruction::LocalSet(pc));
            if is_self_loop(block) {
                // A fused loop charged itself in memory per iteration, so the
                // cached budget is stale: reload it and use it for the check.
                f.instruction(&Instruction::I32Const(budget_addr() as i32));
                f.instruction(&Instruction::I32Load(memarg(2)));
                f.instruction(&Instruction::LocalSet(budget));
            } else {
                f.instruction(&Instruction::LocalGet(budget));
                f.instruction(&Instruction::I32Const(block.instruction_count as i32));
                f.instruction(&Instruction::I32Sub);
                f.instruction(&Instruction::LocalSet(budget));
            }
            f.instruction(&Instruction::I32Const(fault_addr() as i32));
            f.instruction(&Instruction::I32Load(memarg(2)));
            f.instruction(&Instruction::BrIf(slot as u32 + 1)); // fault -> EXIT
            f.instruction(&Instruction::LocalGet(budget));
            f.instruction(&Instruction::I32Const(0));
            f.instruction(&Instruction::I32LeS);
            f.instruction(&Instruction::BrIf(slot as u32 + 1)); // -> EXIT
            f.instruction(&Instruction::LocalGet(count));
            f.instruction(&Instruction::I32Const(1));
            f.instruction(&Instruction::I32Sub);
            f.instruction(&Instruction::LocalSet(count));
            f.instruction(&Instruction::Br(slot as u32)); // -> LOOP
        } else {
            f.instruction(&Instruction::Br(slot as u32 + 1)); // -> EXIT
        }
    }
    f.instruction(&Instruction::End); // LOOP
    f.instruction(&Instruction::End); // EXIT
    f.instruction(&Instruction::I32Const(budget_addr() as i32));
    f.instruction(&Instruction::LocalGet(budget));
    f.instruction(&Instruction::I32Store(memarg(2)));
    f.instruction(&Instruction::LocalGet(pc));
    f.instruction(&Instruction::End); // zero-count fast path
    f.instruction(&Instruction::End);
    codes.function(&f);
    module.section(&codes);

    let _ = slots;
    Ok(module.finish())
}
/// Scratch slots the inline batch's exported wrapper parks `pc` and `n` in.
///
/// The core takes no parameters so that `r0..r15` can stay at locals 0..15 and
/// share every helper with the per-block modules; the wrapper moves the two
/// arguments into the state area instead. The address is past `ArmState` but
/// still page 1 of the shared memory.
const PC_SLOT: u32 = 256;
const COUNT_SLOT: u32 = 260;
const _: () = assert!(std::mem::size_of::<ArmState>() as u32 <= PC_SLOT);

/// The four locals the tier-sliced wrapper adds. Derived from the fixed block rather than spelled
/// out: they must land **after** the i64 local, and hard-coded indices are exactly how a new i32
/// local silently shifts this kind of table onto the wrong type.
const SLICE_BASE: u32 = LOCALS_I32 + LOCALS_I64;
const SLICE_LIMIT: u32 = SLICE_BASE;
const SLICE_LEFT: u32 = SLICE_BASE + 1;
const SLICE_CONT: u32 = SLICE_BASE + 2;
const SLICE_STATE: u32 = SLICE_BASE + 3;

/// Address the inline batch's wrapper writes the entry PC to.
pub fn pc_slot_addr() -> u32 {
    STATE_BASE + PC_SLOT
}

/// Address the inline batch's wrapper writes its instruction cap to.
pub fn count_slot_addr() -> u32 {
    STATE_BASE + COUNT_SLOT
}

/// One function for the whole batch: the register file stays in locals while the
/// dispatch loop hands control from block to block, so a block boundary costs a
/// charge plus a `br` — no `call`, no register reload, no write-back.
///
/// Keeping registers resident removes the prologue/epilogue pair for every
/// block but the first and last of a call.
///
/// This entry point compiles for [`WasmLayout::default`] — the two-page fixture layout. A host
/// with its own memory map calls [`compile_batch_inline_with_layout`].
pub fn compile_batch_inline(
    blocks: &[BasicBlock],
    base_pc: u32,
    options: BatchOptions,
) -> Result<Vec<u8>, Unsupported> {
    compile_batch_inline_with_layout(blocks, base_pc, options, &WasmLayout::default())
}

/// As [`compile_batch_inline`], for an explicit memory layout.
///
/// Every address the module bakes in — the register file, the `CPSR` word, the budget, the argument
/// slots, the side-exit record — comes from `layout`, and so do the memory pages it imports and the
/// windows each access is guarded against.
pub fn compile_batch_inline_with_layout(
    blocks: &[BasicBlock],
    base_pc: u32,
    options: BatchOptions,
    layout: &WasmLayout,
) -> Result<Vec<u8>, Unsupported> {
    if blocks.is_empty() {
        return Err(Unsupported("empty batch"));
    }
    let fused_blocks;
    let mut call_return_plans = Vec::new();
    let blocks = if options.fuse_call_returns && options.fuse_self_loops {
        let (fused, plans) = fuse_call_return_blocks(blocks);
        fused_blocks = fused;
        call_return_plans = plans;
        fused_blocks.as_slice()
    } else {
        blocks
    };
    if call_return_plans.is_empty() {
        call_return_plans = vec![None; blocks.len()];
    }
    match options.slice_instructions {
        Some(0) => return Err(Unsupported("zero instruction slice")),
        Some(slice) if slice > i32::MAX as u32 => {
            return Err(Unsupported("instruction slice exceeds signed budget"));
        }
        _ => {}
    }
    // One prologue/epilogue for the whole batch: load every register any block
    // reads or writes, store every register any block writes. A block can fault
    // before its first write, so written-only registers still need their entry value.
    let mut must_load = 0u16;
    let mut written = 0u16;
    for block in blocks {
        let (needs, writes) = analyse(block);
        must_load |= needs | writes;
        written |= writes;
    }

    let mut module = Module::new();

    let mut types = TypeSection::new();
    types.ty().function([], [ValType::I32]); // type 0: core
    types
        .ty()
        .function([ValType::I32, ValType::I32], [ValType::I32]); // type 1: wrapper
    module.section(&types);

    let mut imports = wasm_encoder::ImportSection::new();
    imports.import(
        "env",
        "memory",
        EntityType::Memory(MemoryType {
            minimum: layout.min_pages as u64,
            maximum: layout.max_pages.map(|pages| pages as u64),
            memory64: false,
            shared: false,
            page_size_log2: None,
        }),
    );
    module.section(&imports);

    let mut functions = FunctionSection::new();
    functions.function(0);
    functions.function(1);
    module.section(&functions);

    let mut exports = ExportSection::new();
    exports.export("run", ExportKind::Func, 1);
    module.section(&exports);

    let mut codes = CodeSection::new();

    let mut locals = vec![(LOCALS_I32, ValType::I32), (LOCALS_I64, ValType::I64)];
    let mut next_local = LOCALS_I32 + LOCALS_I64;
    if options.slice_instructions.is_some() {
        locals.push((4, ValType::I32));
        next_local += 4;
    }
    let select_cond_local = if options.branchless_cond_alu
        && blocks.iter().any(|block| {
            block
                .ops
                .windows(4)
                .any(|ops| branchless_cond_pair(ops).is_some())
        }) {
        let local = next_local;
        locals.push((1, ValType::I32));
        next_local += 1;
        Some(local)
    } else {
        None
    };
    let simd_local = if options.simd_memory
        && options.merge_memory_guards
        && blocks
            .iter()
            .any(|block| block_has_simd_copy(block, layout))
    {
        let local = next_local;
        locals.push((1, ValType::V128));
        next_local += 1;
        Some(local)
    } else {
        None
    };
    let simd_pending_local = if simd_local.is_some()
        && options.defer_simd_extracts
        && blocks
            .iter()
            .any(|block| block_can_defer_simd_extracts(block, layout))
    {
        let local = next_local;
        locals.push((1, ValType::I32));
        Some(local)
    } else {
        None
    };
    let mut f = Function::new(locals);
    f.instruction(&Instruction::I32Const(layout.pc_slot_addr() as i32));
    f.instruction(&Instruction::I32Load(memarg(2)));
    f.instruction(&Instruction::LocalSet(RET));
    f.instruction(&Instruction::I32Const(layout.budget_addr() as i32));
    f.instruction(&Instruction::I32Load(memarg(2)));
    f.instruction(&Instruction::LocalSet(BUD));
    if options.slice_instructions.is_some() {
        f.instruction(&Instruction::LocalGet(BUD));
        f.instruction(&Instruction::LocalSet(SLICE_STATE));
    }
    // `n` caps the instruction count of this call; the state budget caps it too.
    // Since both are counted in instructions, take the smaller one and keep a
    // single counter in the loop.
    f.instruction(&Instruction::I32Const(layout.count_slot_addr() as i32));
    f.instruction(&Instruction::I32Load(memarg(2)));
    f.instruction(&Instruction::LocalSet(T0));
    f.instruction(&Instruction::LocalGet(BUD));
    f.instruction(&Instruction::LocalGet(T0));
    f.instruction(&Instruction::I32GtS);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(T0));
    f.instruction(&Instruction::LocalSet(BUD));
    f.instruction(&Instruction::End);
    if let Some(slice) = options.slice_instructions {
        f.instruction(&Instruction::I32Const(slice as i32));
        f.instruction(&Instruction::LocalGet(BUD));
        f.instruction(&Instruction::I32LtS);
        f.instruction(&Instruction::If(BlockType::Empty));
        f.instruction(&Instruction::I32Const(slice as i32));
        f.instruction(&Instruction::LocalSet(BUD));
        f.instruction(&Instruction::End);
        f.instruction(&Instruction::LocalGet(BUD));
        f.instruction(&Instruction::LocalSet(SLICE_LIMIT));
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::LocalSet(SLICE_LEFT));
        f.instruction(&Instruction::I32Const(1));
        f.instruction(&Instruction::LocalSet(SLICE_CONT));
    }

    for r in 0..16u32 {
        if must_load & (1 << r) == 0 {
            continue;
        }
        f.instruction(&Instruction::I32Const(layout.r_addr(r) as i32));
        f.instruction(&Instruction::I32Load(memarg(2)));
        f.instruction(&Instruction::LocalSet(r));
    }
    f.instruction(&Instruction::I32Const(layout.cpsr_addr() as i32));
    f.instruction(&Instruction::I32Load(memarg(2)));
    f.instruction(&Instruction::LocalSet(CPSR));

    let branch_hints = emit_inline_dispatch(
        &mut f,
        blocks,
        base_pc,
        options,
        layout,
        &call_return_plans,
        written,
        simd_local,
        simd_pending_local,
        select_cond_local,
    )?;

    for r in 0..16u32 {
        if written & (1 << r) == 0 {
            continue;
        }
        f.instruction(&Instruction::I32Const(layout.r_addr(r) as i32));
        f.instruction(&Instruction::LocalGet(r));
        f.instruction(&Instruction::I32Store(memarg(2)));
    }
    f.instruction(&Instruction::I32Const(layout.cpsr_addr() as i32));
    f.instruction(&Instruction::LocalGet(CPSR));
    f.instruction(&Instruction::I32Store(memarg(2)));
    f.instruction(&Instruction::I32Const(layout.budget_addr() as i32));
    if options.slice_instructions.is_some() {
        f.instruction(&Instruction::LocalGet(SLICE_STATE));
        f.instruction(&Instruction::LocalGet(SLICE_LIMIT));
        f.instruction(&Instruction::LocalGet(BUD));
        f.instruction(&Instruction::I32Sub);
        f.instruction(&Instruction::I32Sub);
    } else {
        f.instruction(&Instruction::LocalGet(BUD));
    }
    f.instruction(&Instruction::I32Store(memarg(2)));
    if options.slice_instructions.is_some() {
        f.instruction(&Instruction::I32Const(layout.pc_slot_addr() as i32));
        f.instruction(&Instruction::LocalGet(RET));
        f.instruction(&Instruction::I32Store(memarg(2)));
        f.instruction(&Instruction::I32Const(layout.count_slot_addr() as i32));
        f.instruction(&Instruction::LocalGet(SLICE_LEFT));
        f.instruction(&Instruction::LocalGet(SLICE_LIMIT));
        f.instruction(&Instruction::LocalGet(BUD));
        f.instruction(&Instruction::I32Sub);
        f.instruction(&Instruction::I32Sub);
        f.instruction(&Instruction::I32Store(memarg(2)));
        f.instruction(&Instruction::I32Const(layout.status_addr() as i32));
        f.instruction(&Instruction::LocalGet(SLICE_CONT));
        f.instruction(&Instruction::I32Store(memarg(2)));
    }
    f.instruction(&Instruction::LocalGet(RET));
    f.instruction(&Instruction::End);
    codes.function(&f);

    // Wrapper: park the arguments where the parameterless core can read them.
    let mut f = if options.slice_instructions.is_some() {
        Function::new([(4, ValType::I32)])
    } else {
        Function::new([])
    };
    f.instruction(&Instruction::I32Const(layout.fault_addr() as i32));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Store(memarg(2)));
    // A stale side-exit record from a previous call must not be read as this call's.
    f.instruction(&Instruction::I32Const(layout.status_addr() as i32));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Store(memarg(2)));
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::I32Eqz);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I32)));
    f.instruction(&Instruction::LocalGet(0));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::I32Const(layout.pc_slot_addr() as i32));
    f.instruction(&Instruction::LocalGet(0));
    f.instruction(&Instruction::I32Store(memarg(2)));
    f.instruction(&Instruction::I32Const(layout.count_slot_addr() as i32));
    f.instruction(&Instruction::LocalGet(1));
    f.instruction(&Instruction::I32Store(memarg(2)));
    if options.slice_instructions.is_some() {
        let pc = 2u32;
        let initial_state = 3u32;
        let initial_limit = 4u32;
        f.instruction(&Instruction::I32Const(layout.budget_addr() as i32));
        f.instruction(&Instruction::I32Load(memarg(2)));
        f.instruction(&Instruction::LocalSet(initial_state));
        f.instruction(&Instruction::LocalGet(1));
        f.instruction(&Instruction::LocalGet(initial_state));
        f.instruction(&Instruction::I32LtS);
        f.instruction(&Instruction::If(BlockType::Empty));
        f.instruction(&Instruction::LocalGet(1));
        f.instruction(&Instruction::LocalSet(initial_limit));
        f.instruction(&Instruction::Else);
        f.instruction(&Instruction::LocalGet(initial_state));
        f.instruction(&Instruction::LocalSet(initial_limit));
        f.instruction(&Instruction::End);
        f.instruction(&Instruction::LocalGet(0));
        f.instruction(&Instruction::LocalSet(pc));
        f.instruction(&Instruction::Block(BlockType::Empty)); // EXIT
        f.instruction(&Instruction::Loop(BlockType::Empty)); // LOOP
        f.instruction(&Instruction::Call(0));
        f.instruction(&Instruction::LocalSet(pc));
        f.instruction(&Instruction::I32Const(layout.fault_addr() as i32));
        f.instruction(&Instruction::I32Load(memarg(2)));
        f.instruction(&Instruction::BrIf(1));
        f.instruction(&Instruction::I32Const(layout.budget_addr() as i32));
        f.instruction(&Instruction::I32Load(memarg(2)));
        f.instruction(&Instruction::I32Const(0));
        f.instruction(&Instruction::I32LeS);
        f.instruction(&Instruction::BrIf(1));
        f.instruction(&Instruction::I32Const(layout.count_slot_addr() as i32));
        f.instruction(&Instruction::I32Load(memarg(2)));
        f.instruction(&Instruction::I32Const(0));
        f.instruction(&Instruction::I32LeS);
        f.instruction(&Instruction::BrIf(1));
        f.instruction(&Instruction::I32Const(layout.status_addr() as i32));
        f.instruction(&Instruction::I32Load(memarg(2)));
        f.instruction(&Instruction::I32Eqz);
        f.instruction(&Instruction::BrIf(1));
        f.instruction(&Instruction::Br(0));
        f.instruction(&Instruction::End); // LOOP
        f.instruction(&Instruction::End); // EXIT
        f.instruction(&Instruction::I32Const(layout.budget_addr() as i32));
        f.instruction(&Instruction::LocalGet(initial_limit));
        f.instruction(&Instruction::LocalGet(initial_state));
        f.instruction(&Instruction::I32Const(layout.budget_addr() as i32));
        f.instruction(&Instruction::I32Load(memarg(2)));
        f.instruction(&Instruction::I32Sub);
        f.instruction(&Instruction::I32Sub);
        f.instruction(&Instruction::I32Store(memarg(2)));
        f.instruction(&Instruction::LocalGet(pc));
    } else {
        f.instruction(&Instruction::Call(0));
    }
    f.instruction(&Instruction::End); // zero-count fast path
    f.instruction(&Instruction::End);
    codes.function(&f);

    if options.branch_hints && !branch_hints.is_empty() {
        let mut hints = BranchHints::new();
        hints.function_hints(0, branch_hints);
        module.section(&hints);
    }
    module.section(&codes);
    Ok(module.finish())
}

#[allow(clippy::too_many_arguments)]
fn emit_inline_dispatch(
    f: &mut Function,
    blocks: &[BasicBlock],
    _base_pc: u32,
    options: BatchOptions,
    layout: &WasmLayout,
    call_return_plans: &[Option<CallReturnPlan>],
    written: u16,
    simd_local: Option<u32>,
    simd_pending_local: Option<u32>,
    select_cond_local: Option<u32>,
) -> Result<Vec<BranchHint>, Unsupported> {
    // A *compact* dispatcher: every dispatcher block is one real block of the region, selected
    // by comparing RET against the sorted block starts. Unlike a `br_table` indexed by bytes of
    // guest address space, gaps between block starts cost nothing, so a region can span a whole
    // function without emitting one arm per missing 4-byte slot.
    let block_count = blocks.len();
    f.instruction(&Instruction::Block(BlockType::Empty)); // EXIT
    f.instruction(&Instruction::Loop(BlockType::Empty)); // LOOP
    f.instruction(&Instruction::LocalGet(BUD));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32LeS);
    f.instruction(&Instruction::BrIf(1));

    // One arm per block plus the default arm (innermost) that leaves the module with RET unchanged.
    let arms = block_count + 1;
    for _ in 0..arms {
        f.instruction(&Instruction::Block(BlockType::Empty));
    }
    for (i, block) in blocks.iter().enumerate() {
        // Depth to arm block `i`: the innermost arm is the default, block 0 is outermost.
        f.instruction(&Instruction::LocalGet(RET));
        f.instruction(&Instruction::I32Const(block.start_pc as i32));
        f.instruction(&Instruction::I32Eq);
        f.instruction(&Instruction::BrIf((block_count - i) as u32));
    }

    f.instruction(&Instruction::End);
    if options.slice_instructions.is_some() {
        f.instruction(&Instruction::I32Const(0));
        f.instruction(&Instruction::LocalSet(SLICE_CONT));
    }
    f.instruction(&Instruction::Br(arms as u32));

    let mut branch_hints = Vec::new();
    for i in (0..block_count).rev() {
        f.instruction(&Instruction::End);
        let block = &blocks[i];
        f.instruction(&Instruction::Block(BlockType::Empty));
        f.instruction(&Instruction::Block(BlockType::Empty));
        f.instruction(&Instruction::I32Const(block.next_pc as i32));
        f.instruction(&Instruction::LocalSet(RET));

        let cross = options
            .fuse_cross_loops
            .then(|| cross_loop_at(blocks, i))
            .flatten();
        let call_return = call_return_plans[i];
        let fuse = call_return.is_some()
            || (cross.is_none()
                && options.fuse_self_loops
                && self_loop_target(block) == Some(block.start_pc));
        let loop_tail =
            if fuse && call_return.is_none() && cross.is_none() && options.specialize_loop_tail {
                loop_tail_plan(block)
            } else {
                None
            };
        let mut nesting = 0u32;
        if fuse || cross.is_some() {
            f.instruction(&Instruction::LocalGet(BUD));
            f.instruction(&Instruction::I32Const(0));
            f.instruction(&Instruction::I32LeS);
            f.instruction(&Instruction::If(BlockType::Empty));
            f.instruction(&Instruction::I32Const(block.start_pc as i32));
            f.instruction(&Instruction::LocalSet(RET));
            f.instruction(&Instruction::Br(1));
            f.instruction(&Instruction::End);
            if call_return.is_none() {
                f.instruction(&Instruction::LocalGet(BUD));
                f.instruction(&Instruction::I32Const(block.instruction_count as i32));
                f.instruction(&Instruction::I32Sub);
                f.instruction(&Instruction::LocalSet(BUD));
            }
            f.instruction(&Instruction::Loop(BlockType::Empty));
            nesting = 1;
        } else {
            f.instruction(&Instruction::LocalGet(BUD));
            f.instruction(&Instruction::I32Const(block.instruction_count as i32));
            f.instruction(&Instruction::I32Sub);
            f.instruction(&Instruction::LocalSet(BUD));
        }

        let mut st = Emitter {
            layout: *layout,
            op_pc: block.op_pc.clone(),
            written,
            returned: false,
            nesting,
            // From the body, the dispatcher's EXIT label sits past this block's two wrapper
            // scopes, the LOOP, and one arm block per lower slot; `nesting` already counts any
            // guard/branch `if`s emitted inside the body.
            raise_exit: Some(i as u32 + 3),
            loop_pc: if fuse || cross.is_some() {
                Some(block.start_pc)
            } else {
                None
            },
            deferred: options.deferred_flags && fuse && can_defer_flags(block),
            pending: None,
            entry_need: entry_flag_need(block),
            loop_count: if call_return.is_some() {
                0
            } else {
                block.instruction_count
            },
            branch_hints: options.branch_hints.then(Vec::new),
            slim_flag_bits: options.slim_flag_bits,
            merge_memory_guards: options.merge_memory_guards,
            merge_memory_writebacks: options.merge_memory_writebacks,
            simd_local,
            simd_pending_local,
            pending_simd: None,
            defer_simd_extracts: options.defer_simd_extracts
                && options.simd_memory
                && fuse
                && simd_pending_local.is_some()
                && block_can_defer_simd_extracts(block, layout),
            fuse_cond_regions: options.fuse_cond_regions,
            select_cond_local,
            loop_tail,
            native_div_helper: options.native_wasm_div.then_some(options.wasm_div_helper),
            next_pc: block.next_pc,
            div_charge: options.wasm_div_charge,
        };
        let live = if options.selective_flags {
            Some(&block.flag_live_mask_at[..])
        } else {
            None
        };
        if cross.is_some() && has_memory_access(block) {
            f.instruction(&Instruction::I32Const(block.start_pc as i32));
            f.instruction(&Instruction::LocalSet(PA));
        }
        if let Some(plan) = call_return {
            st.emit_call_return(f, &block.ops, plan, live)?;
        } else {
            st.emit_range(f, &block.ops, 0, live)?;
        }

        if let Some(cross) = cross {
            let tail = &blocks[cross.tail];
            st.materialize_simd(f);
            st.materialize(f, F_ALL);
            f.instruction(&Instruction::LocalGet(BUD));
            f.instruction(&Instruction::I32Const(0));
            f.instruction(&Instruction::I32LeS);
            f.instruction(&Instruction::If(BlockType::Empty));
            f.instruction(&Instruction::I32Const(tail.start_pc as i32));
            f.instruction(&Instruction::LocalSet(RET));
            f.instruction(&Instruction::Br(nesting + 1));
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::LocalGet(BUD));
            f.instruction(&Instruction::I32Const(tail.instruction_count as i32));
            f.instruction(&Instruction::I32Sub);
            f.instruction(&Instruction::LocalSet(BUD));
            if has_memory_access(tail) {
                f.instruction(&Instruction::I32Const(tail.start_pc as i32));
                f.instruction(&Instruction::LocalSet(PA));
            }
            let tail_live = if options.selective_flags {
                Some(&tail.flag_live_mask_at[..])
            } else {
                None
            };
            // The tail belongs to another block, so its operations are addressed by *its* table.
            st.op_pc = tail.op_pc.clone();
            st.emit_range(f, &tail.ops, 0, tail_live)?;
        }
        if let Some(hints) = st.branch_hints.as_mut() {
            branch_hints.append(hints);
        }
        st.materialize_simd(f);
        st.materialize(f, F_ALL);

        if fuse || cross.is_some() {
            f.instruction(&Instruction::End);
        }
        f.instruction(&Instruction::End);
        f.instruction(&Instruction::Br(i as u32 + 1));
        f.instruction(&Instruction::End);
        // Shared side-exit handler for every guarded access in this block. `cross` loops used to
        // carry the PC in `PA`; the guard site now parks the exact instruction address in `XP`, so
        // the record and the returned PC agree even inside a fused cross-loop tail.
        f.instruction(&Instruction::I32Const(layout.fault_addr() as i32));
        f.instruction(&Instruction::I32Const(1));
        f.instruction(&Instruction::I32Store(memarg(2)));
        st.spill_all(f);
        f.instruction(&Instruction::LocalGet(XP));
        f.instruction(&Instruction::LocalSet(RET));
        f.instruction(&Instruction::Br(i as u32 + 1));
    }
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
    Ok(branch_hints)
}

/// Compiles a sustained driver whose repeat loop, register file and core dispatch share one wasm function.
pub fn compile_batch_inline_sustained(
    blocks: &[BasicBlock],
    base_pc: u32,
    options: BatchOptions,
    initial_regs: &[u32; 16],
    initial_cpsr: u32,
) -> Result<Vec<u8>, Unsupported> {
    if blocks.is_empty() {
        return Err(Unsupported("empty batch"));
    }
    if options.slice_instructions.is_some() {
        return Err(Unsupported(
            "sustained driver does not support instruction slices",
        ));
    }
    if options.branch_hints {
        return Err(Unsupported(
            "sustained driver does not support branch hints",
        ));
    }

    let fused_blocks;
    let mut call_return_plans = Vec::new();
    let blocks = if options.fuse_call_returns && options.fuse_self_loops {
        let (fused, plans) = fuse_call_return_blocks(blocks);
        fused_blocks = fused;
        call_return_plans = plans;
        fused_blocks.as_slice()
    } else {
        blocks
    };
    if call_return_plans.is_empty() {
        call_return_plans = vec![None; blocks.len()];
    }

    let mut must_load = 0u16;
    let mut written = 0u16;
    for block in blocks {
        let (needs, writes) = analyse(block);
        must_load |= needs | writes;
        written |= writes;
    }

    let mut locals = vec![(LOCALS_I32, ValType::I32), (LOCALS_I64, ValType::I64)];
    let mut next_local = LOCALS_I32 + LOCALS_I64;
    let select_cond_local = if options.branchless_cond_alu
        && blocks.iter().any(|block| {
            block
                .ops
                .windows(4)
                .any(|ops| branchless_cond_pair(ops).is_some())
        }) {
        let local = next_local;
        locals.push((1, ValType::I32));
        next_local += 1;
        Some(local)
    } else {
        None
    };
    let simd_local = if options.simd_memory
        && options.merge_memory_guards
        && blocks
            .iter()
            .any(|block| block_has_simd_copy(block, &WasmLayout::default()))
    {
        let local = next_local;
        locals.push((1, ValType::V128));
        next_local += 1;
        Some(local)
    } else {
        None
    };
    let simd_pending_local = if simd_local.is_some()
        && options.defer_simd_extracts
        && blocks
            .iter()
            .any(|block| block_can_defer_simd_extracts(block, &WasmLayout::default()))
    {
        let local = next_local;
        locals.push((1, ValType::I32));
        next_local += 1;
        Some(local)
    } else {
        None
    };
    let entry_local = next_local;
    let n_local = next_local + 1;
    let target_local = next_local + 2;
    let total_local = next_local + 3;
    let effective_local = next_local + 4;
    let charged_local = next_local + 5;
    locals.push((6, ValType::I32));

    let mut module = Module::new();
    let mut types = TypeSection::new();
    types.ty().function([], [ValType::I32]);
    types
        .ty()
        .function([ValType::I32, ValType::I32, ValType::I32], [ValType::I32]);
    module.section(&types);

    let mut imports = wasm_encoder::ImportSection::new();
    imports.import(
        "env",
        "memory",
        EntityType::Memory(MemoryType {
            minimum: 2,
            maximum: Some(2),
            memory64: false,
            shared: false,
            page_size_log2: None,
        }),
    );
    module.section(&imports);

    let mut functions = FunctionSection::new();
    functions.function(0);
    functions.function(1);
    module.section(&functions);
    let mut globals = GlobalSection::new();
    for _ in 0..3 {
        globals.global(
            GlobalType {
                val_type: ValType::I32,
                mutable: true,
                shared: false,
            },
            &ConstExpr::i32_const(0),
        );
    }
    module.section(&globals);
    let mut exports = ExportSection::new();
    exports.export("run_sustained", ExportKind::Func, 1);
    module.section(&exports);

    let mut codes = CodeSection::new();
    let mut f = Function::new(locals);
    f.instruction(&Instruction::GlobalGet(0));
    f.instruction(&Instruction::LocalSet(entry_local));
    f.instruction(&Instruction::GlobalGet(1));
    f.instruction(&Instruction::LocalSet(n_local));
    f.instruction(&Instruction::GlobalGet(2));
    f.instruction(&Instruction::LocalSet(target_local));
    f.instruction(&Instruction::Block(BlockType::Result(ValType::I32)));
    f.instruction(&Instruction::LocalGet(target_local));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32LeS);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::Br(1));
    f.instruction(&Instruction::End);

    for reg in 0..16u32 {
        f.instruction(&Instruction::I32Const(initial_regs[reg as usize] as i32));
        f.instruction(&Instruction::LocalSet(reg));
    }
    f.instruction(&Instruction::I32Const(initial_cpsr as i32));
    f.instruction(&Instruction::LocalSet(CPSR));
    f.instruction(&Instruction::I32Const(budget_addr() as i32));
    f.instruction(&Instruction::I32Load(memarg(2)));
    f.instruction(&Instruction::LocalSet(BUD));
    f.instruction(&Instruction::I32Const(fault_addr() as i32));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Store(memarg(2)));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::LocalSet(total_local));

    f.instruction(&Instruction::Block(BlockType::Empty));
    f.instruction(&Instruction::Loop(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(total_local));
    f.instruction(&Instruction::LocalGet(target_local));
    f.instruction(&Instruction::I32GeS);
    f.instruction(&Instruction::BrIf(1));

    for reg in 0..16u32 {
        if must_load & (1 << reg) == 0 {
            continue;
        }
        f.instruction(&Instruction::I32Const(initial_regs[reg as usize] as i32));
        f.instruction(&Instruction::LocalSet(reg));
    }
    f.instruction(&Instruction::I32Const(initial_cpsr as i32));
    f.instruction(&Instruction::LocalSet(CPSR));
    f.instruction(&Instruction::LocalGet(entry_local));
    f.instruction(&Instruction::LocalSet(RET));

    f.instruction(&Instruction::LocalGet(n_local));
    f.instruction(&Instruction::I32Eqz);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::LocalSet(charged_local));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(BUD));
    f.instruction(&Instruction::LocalSet(effective_local));
    f.instruction(&Instruction::LocalGet(BUD));
    f.instruction(&Instruction::LocalGet(n_local));
    f.instruction(&Instruction::I32GtS);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(n_local));
    f.instruction(&Instruction::LocalSet(effective_local));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalGet(effective_local));
    f.instruction(&Instruction::LocalSet(BUD));
    emit_inline_dispatch(
        &mut f,
        blocks,
        base_pc,
        options,
        &WasmLayout::default(),
        &call_return_plans,
        written,
        simd_local,
        simd_pending_local,
        select_cond_local,
    )?;
    f.instruction(&Instruction::LocalGet(effective_local));
    f.instruction(&Instruction::LocalGet(BUD));
    f.instruction(&Instruction::I32Sub);
    f.instruction(&Instruction::LocalSet(charged_local));
    f.instruction(&Instruction::End);

    f.instruction(&Instruction::LocalGet(total_local));
    f.instruction(&Instruction::LocalGet(charged_local));
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalSet(total_local));
    f.instruction(&Instruction::I32Const(fault_addr() as i32));
    f.instruction(&Instruction::I32Load(memarg(2)));
    f.instruction(&Instruction::BrIf(1));
    f.instruction(&Instruction::LocalGet(charged_local));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32LeS);
    f.instruction(&Instruction::BrIf(1));
    f.instruction(&Instruction::Br(0));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);

    for reg in 0..16u32 {
        f.instruction(&Instruction::I32Const(r_addr(reg) as i32));
        f.instruction(&Instruction::LocalGet(reg));
        f.instruction(&Instruction::I32Store(memarg(2)));
    }
    f.instruction(&Instruction::I32Const(cpsr_addr() as i32));
    f.instruction(&Instruction::LocalGet(CPSR));
    f.instruction(&Instruction::I32Store(memarg(2)));
    f.instruction(&Instruction::I32Const(budget_addr() as i32));
    f.instruction(&Instruction::LocalGet(BUD));
    f.instruction(&Instruction::I32Store(memarg(2)));
    f.instruction(&Instruction::LocalGet(n_local));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Ne);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::I32Const(pc_slot_addr() as i32));
    f.instruction(&Instruction::LocalGet(entry_local));
    f.instruction(&Instruction::I32Store(memarg(2)));
    f.instruction(&Instruction::I32Const(count_slot_addr() as i32));
    f.instruction(&Instruction::LocalGet(n_local));
    f.instruction(&Instruction::I32Store(memarg(2)));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalGet(total_local));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
    codes.function(&f);

    let mut wrapper = Function::new([]);
    wrapper.instruction(&Instruction::LocalGet(0));
    wrapper.instruction(&Instruction::GlobalSet(0));
    wrapper.instruction(&Instruction::LocalGet(1));
    wrapper.instruction(&Instruction::GlobalSet(1));
    wrapper.instruction(&Instruction::LocalGet(2));
    wrapper.instruction(&Instruction::GlobalSet(2));
    wrapper.instruction(&Instruction::Call(0));
    wrapper.instruction(&Instruction::End);
    codes.function(&wrapper);
    module.section(&codes);
    Ok(module.finish())
}

#[derive(Clone, Copy)]
struct LoopTailPlan {
    reg: u8,
}

#[derive(Clone, Copy)]
struct CallReturnPlan {
    call_ops: usize,
    callee_ops: usize,
    call_count: u32,
    callee_count: u32,
    return_count: u32,
    callee_pc: u32,
    return_pc: u32,
}

/// Inline static `bl leaf; bx lr` self-loop traces into their callers.
///
/// The callee and return block stay in the batch for direct entry; only the call arm is replaced. Restricting
/// the callee/return half to non-faulting code preserves the fault-PC contract of the fused arm. The three
/// original budget charges stay inside the fused body so partial-budget hand-backs remain identical.
fn fuse_call_return_blocks(
    blocks: &[BasicBlock],
) -> (Vec<BasicBlock>, Vec<Option<CallReturnPlan>>) {
    let mut out = blocks.to_vec();
    let mut plans = vec![None; out.len()];
    for index in 0..out.len() {
        let Some((callee_index, return_index, callee_pc)) = call_return_parts(&out[index], &out)
        else {
            continue;
        };
        let call = &out[index];
        let callee = &out[callee_index];
        let returned = &out[return_index];
        // The fused block spans three source blocks, so its per-operation instruction addresses are
        // concatenated the same way — and only when all three tables line up item for item. A table
        // that does not line up is not repaired here, because a guessed instruction address is
        // worse than no fusion: a side exit would then point the host at a neighbouring
        // instruction. Skipping the fusion keeps every block's table whole, and the un-fused call
        // still runs on its own arm.
        if call.op_pc.len() != call.ops.len()
            || callee.op_pc.len() != callee.ops.len()
            || returned.op_pc.len() != returned.ops.len()
        {
            continue;
        }
        let mut ops =
            Vec::with_capacity(call.ops.len() + callee.ops.len() + returned.ops.len() - 2);
        ops.extend_from_slice(&call.ops[..call.ops.len() - 1]);
        ops.extend_from_slice(&callee.ops[..callee.ops.len() - 1]);
        ops.extend_from_slice(&returned.ops);
        let mut op_pc = Vec::with_capacity(ops.len());
        op_pc.extend_from_slice(&call.op_pc[..call.ops.len() - 1]);
        op_pc.extend_from_slice(&callee.op_pc[..callee.ops.len() - 1]);
        op_pc.extend_from_slice(&returned.op_pc);
        let mut flag_live_mask_at = flag_live_mask_with(&ops, F_ALL);
        for boundary in [call.ops.len() - 1, call.ops.len() + callee.ops.len() - 2] {
            flag_live_mask_at[boundary] = F_ALL;
        }
        let flag_live_at = flag_live_mask_at.iter().map(|mask| *mask != 0).collect();
        let plan = CallReturnPlan {
            call_ops: call.ops.len() - 1,
            callee_ops: callee.ops.len() - 1,
            call_count: call.instruction_count,
            callee_count: callee.instruction_count,
            return_count: returned.instruction_count,
            callee_pc,
            return_pc: call.next_pc,
        };
        out[index] = BasicBlock {
            start_pc: call.start_pc,
            next_pc: returned.next_pc,
            terminal_pc: returned.terminal_pc,
            instruction_count: call.instruction_count
                + callee.instruction_count
                + returned.instruction_count,
            ops,
            op_pc,
            has_cond: false,
            entry_flags: call.entry_flags,
            flag_live_at,
            flag_live_mask_at,
        };
        plans[index] = Some(plan);
    }
    (out, plans)
}

fn call_return_parts(call: &BasicBlock, blocks: &[BasicBlock]) -> Option<(usize, usize, u32)> {
    if call.has_cond || call.entry_flags != EntryFlags::NoAccess || call.ops.len() < 2 {
        return None;
    }
    let Some(IrOp::Jump {
        target: Value::Imm(callee_pc),
    }) = call.ops.last()
    else {
        return None;
    };
    let Some(IrOp::Alu {
        op: AluOp::Mov,
        dst: Some(14),
        a: Value::Imm(return_pc),
        b: None,
        set_flags: false,
    }) = call.ops.get(call.ops.len() - 2)
    else {
        return None;
    };
    if *return_pc != call.next_pc {
        return None;
    }
    let callee_index = blocks
        .iter()
        .position(|block| block.start_pc == *callee_pc)?;
    let return_index = blocks
        .iter()
        .position(|block| block.start_pc == call.next_pc)?;
    if callee_index == return_index {
        return None;
    }
    let callee = &blocks[callee_index];
    if callee.has_cond
        || callee.entry_flags != EntryFlags::NoAccess
        || callee.ops.is_empty()
        || !matches!(
            callee.ops.last(),
            Some(IrOp::JumpExchange {
                target: Value::Reg(14)
            })
        )
        || callee.ops[..callee.ops.len() - 1]
            .iter()
            .any(|op| has_inner_control(op) || may_fault(op) || writes_reg(op, 14))
    {
        return None;
    }
    let returned = &blocks[return_index];
    if returned.has_cond
        || returned.entry_flags == EntryFlags::NeedsMaterialized
        || returned.ops.is_empty()
        || returned.ops[..returned.ops.len() - 1]
            .iter()
            .any(|op| has_inner_control(op) || may_fault(op))
        || returned
            .ops
            .iter()
            .any(|op| matches!(op, IrOp::Swi { .. } | IrOp::Breakpoint { .. }))
    {
        return None;
    }
    if !matches!(
        returned.ops.last(),
        Some(IrOp::BranchConditional {
            target: Value::Imm(target),
            ..
        }) if *target == call.start_pc
    ) {
        return None;
    }
    Some((callee_index, return_index, *callee_pc))
}

fn has_inner_control(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Jump { .. } | IrOp::BranchConditional { .. } | IrOp::JumpExchange { .. }
    )
}

/// Which registers must be loaded on entry and which are written on exit.
pub(super) fn analyse(block: &BasicBlock) -> (u16, u16) {
    let mut must_load = 0u16;
    let mut defined = 0u16;
    let mut written = 0u16;
    for op in &block.ops {
        let (reads, writes) = access(op);
        must_load |= reads & !defined;
        defined |= writes;
        written |= writes;
    }
    (must_load, written)
}

fn access(op: &IrOp) -> (u16, u16) {
    let mut reads = 0u16;
    let mut writes = 0u16;
    let mark = |value: Value, mask: &mut u16| match value {
        Value::Reg(r) => *mask |= 1 << r,
        Value::Imm(_) | Value::ImmC { .. } => {}
        Value::Shifted { reg, by, .. } => {
            *mask |= 1 << reg;
            if let Shifter::Reg(r) = by {
                *mask |= 1 << r;
            }
        }
    };
    match *op {
        IrOp::Alu { dst, a, b, .. } => {
            mark(a, &mut reads);
            if let Some(b) = b {
                mark(b, &mut reads);
            }
            if let Some(d) = dst {
                writes |= 1 << d;
            }
        }
        // Both multiplicands are reads. Leaving them out used to make a block whose `mul` takes
        // its operands from outside the block compute with whatever the locals held — zero.
        IrOp::Mul {
            dst,
            a,
            b,
            accumulate,
            ..
        } => {
            reads |= (1 << a) | (1 << b);
            if let Some(acc) = accumulate {
                reads |= 1 << acc;
            }
            writes |= 1 << dst;
        }
        IrOp::MulLong {
            lo,
            hi,
            a,
            b,
            accumulate,
            ..
        } => {
            reads |= (1 << a) | (1 << b);
            if accumulate {
                reads |= (1 << lo) | (1 << hi);
            }
            writes |= (1 << lo) | (1 << hi);
        }
        // The halfword multiplies differ in where their operands and result live, so each shape
        // names them itself: the long form accumulates into `dst`/`dst + 1`, the others into `dst`.
        IrOp::MulHalf {
            dst,
            addend,
            a,
            b,
            long,
            ..
        } => {
            reads |= (1 << a) | (1 << b);
            if let Some(acc) = addend {
                reads |= 1 << acc;
            }
            if long {
                reads |= (1 << dst) | (1 << (dst + 1));
                writes |= (1 << dst) | (1 << (dst + 1));
            } else {
                writes |= 1 << dst;
            }
        }
        IrOp::MulWordHalf {
            dst, addend, a, b, ..
        } => {
            reads |= (1 << a) | (1 << b);
            if let Some(acc) = addend {
                reads |= 1 << acc;
            }
            writes |= 1 << dst;
        }
        IrOp::Saturating { dst, a, b, .. } => {
            reads |= (1 << a) | (1 << b);
            writes |= 1 << dst;
        }
        IrOp::Swap {
            dst, src, address, ..
        } => {
            reads |= (1 << src) | base_of(address) | offset_reads(address);
            writes |= 1 << dst;
        }
        IrOp::LoadDouble {
            rt,
            address,
            writeback,
            ..
        } => {
            reads |= base_of(address) | offset_reads(address);
            writes |= (1 << rt) | (1 << (rt + 1));
            if writeback && matches!(address, Address::Register { .. }) {
                writes |= base_of(address);
            }
        }
        IrOp::StoreDouble {
            rt,
            address,
            writeback,
            ..
        } => {
            // Both halves of the pair are reads: `strd` stores nothing back into them.
            reads |= (1 << rt) | (1 << (rt + 1));
            reads |= base_of(address) | offset_reads(address);
            if writeback && matches!(address, Address::Register { .. }) {
                writes |= base_of(address);
            }
        }
        IrOp::ReadStatus { dst, .. } => writes |= 1 << dst,
        // `MSR` names its source through `Value`, so it goes through the same marking as a jump.
        IrOp::WriteStatus { src, .. } => mark(src, &mut reads),
        IrOp::Clz { dst, src } => {
            reads |= 1 << src;
            writes |= 1 << dst;
        }
        IrOp::Load {
            dst,
            address,
            writeback,
            ..
        } => {
            reads |= base_of(address) | offset_reads(address);
            writes |= 1 << dst;
            if writeback && matches!(address, Address::Register { .. }) {
                writes |= base_of(address);
            }
        }
        IrOp::Store {
            src,
            address,
            writeback,
            ..
        } => {
            reads |= 1 << src;
            reads |= base_of(address) | offset_reads(address);
            if writeback && matches!(address, Address::Register { .. }) {
                writes |= base_of(address);
            }
        }
        // An LDM reads the base and writes every listed register; an STM reads the base and every
        // listed register and writes nothing but the base. Both used to fall into a conservative
        // "touches everything" arm, which loaded sixteen registers a block did not use.
        IrOp::LoadMultiple {
            base,
            regs,
            writeback,
            ..
        } => {
            reads |= 1 << base;
            for r in 0..16u8 {
                if regs & (1 << r) != 0 {
                    writes |= 1 << r;
                }
            }
            if writeback {
                writes |= 1 << base;
            }
        }
        IrOp::StoreMultiple {
            base,
            regs,
            writeback,
            ..
        } => {
            reads |= 1 << base;
            for r in 0..16u8 {
                if regs & (1 << r) != 0 {
                    reads |= 1 << r;
                }
            }
            if writeback {
                writes |= 1 << base;
            }
        }
        IrOp::Jump { target } => mark(target, &mut reads),
        IrOp::BranchConditional { target, .. } => mark(target, &mut reads),
        IrOp::JumpExchange { target } => mark(target, &mut reads),
        // A raise touches no register and, being a terminator, nothing follows it in the block.
        // There is deliberately no catch-all arm: a new `IrOp` variant has to be answered here,
        // and the answer is what keeps the prologue and epilogue honest about which registers a
        // block reads and writes.
        IrOp::Swi { .. } | IrOp::Breakpoint { .. } | IrOp::Cond { .. } | IrOp::Nop => {}
    }
    (reads, writes)
}

fn base_of(address: Address) -> u16 {
    match address {
        Address::Register { base, .. } => 1 << base,
        Address::Absolute(_) => 0,
    }
}

fn offset_reads(address: Address) -> u16 {
    let mut reads = 0u16;
    if let Address::Register { offset, .. } = address {
        match offset {
            Value::Reg(r) => reads |= 1 << r,
            Value::Shifted { reg, by, .. } => {
                reads |= 1 << reg;
                if let Shifter::Reg(r) = by {
                    reads |= 1 << r;
                }
            }
            _ => {}
        }
    }
    reads
}

struct Emitter {
    /// The memory contract this module was compiled for; every address and every access guard
    /// comes from it.
    layout: WasmLayout,
    /// The block's [`BasicBlock::op_pc`] table: the guest instruction behind each IR position.
    ///
    /// Needed because a side exit has to report the *instruction* that touched the bad address. An
    /// empty table means the block does not know, and a guarded access then refuses to compile
    /// rather than reporting the block start and calling it close enough.
    op_pc: Vec<u32>,
    written: u16,
    returned: bool,
    /// The block's own PC when its body is wrapped in a `loop` for a self-loop:
    /// a branch back to it is a `br` to the loop instead of a return.
    loop_pc: Option<u32>,
    /// How many `if`/`block` scopes enclose the current instruction; a `br` to
    /// the function-level exit block uses exactly this as its depth.
    nesting: u32,
    /// For a block inside a region dispatcher: the `br` depth, relative to the body's own
    /// `nesting`, that leaves the whole module (the dispatcher's EXIT label) instead of branching
    /// back into the dispatch loop. A raise must use it: branching back with `RET` at the raising
    /// PC would re-enter the same block and raise again until the slice budget is gone whenever
    /// that PC is a compiled block start. `None` outside a dispatcher (a single-block module)
    /// where the existing block exit already reaches the epilogue.
    raise_exit: Option<u32>,
    /// Keep flag writes in `PA`/`PB`/`PRES` instead of merging them into the CPSR at the writing
    /// instruction. Direct CPSR consumers and conditional flag writes disqualify the block; a
    /// flag-neutral `Cond` region may read the tuple without changing it — see [`can_defer_flags`].
    deferred: bool,
    /// The flag write that is still only in the tuple.
    pending: Option<Pending>,
    /// The flags a jump back to this block's own start must already have in the CPSR: what the
    /// body reads before it writes anything.
    entry_need: u8,
    /// The block's own instruction count, which a fused trip charges itself per iteration.
    loop_count: u32,
    branch_hints: Option<Vec<BranchHint>>,
    slim_flag_bits: bool,
    merge_memory_guards: bool,
    merge_memory_writebacks: bool,
    simd_local: Option<u32>,
    simd_pending_local: Option<u32>,
    pending_simd: Option<PendingSimd>,
    defer_simd_extracts: bool,
    fuse_cond_regions: bool,
    select_cond_local: Option<u32>,
    loop_tail: Option<LoopTailPlan>,
    native_div_helper: Option<u32>,
    next_pc: u32,
    div_charge: u32,
}

impl Emitter {
    fn emit_call_return(
        &mut self,
        f: &mut Function,
        ops: &[IrOp],
        plan: CallReturnPlan,
        live: Option<&[u8]>,
    ) -> Result<(), Unsupported> {
        let call_end = plan.call_ops;
        let callee_end = call_end + plan.callee_ops;
        let segments = [
            (&ops[..call_end], 0, plan.call_count, Some(plan.callee_pc)),
            (
                &ops[call_end..callee_end],
                call_end,
                plan.callee_count,
                Some(plan.return_pc),
            ),
            (&ops[callee_end..], callee_end, plan.return_count, None),
        ];
        for (ops, base, count, exit_pc) in segments {
            f.instruction(&Instruction::LocalGet(BUD));
            f.instruction(&Instruction::I32Const(count as i32));
            f.instruction(&Instruction::I32Sub);
            f.instruction(&Instruction::LocalSet(BUD));
            self.emit_range(f, ops, base, live)?;
            if let Some(exit_pc) = exit_pc {
                self.materialize_simd(f);
                self.materialize(f, F_ALL);
                f.instruction(&Instruction::LocalGet(BUD));
                f.instruction(&Instruction::I32Const(0));
                f.instruction(&Instruction::I32LeS);
                f.instruction(&Instruction::If(BlockType::Empty));
                f.instruction(&Instruction::I32Const(exit_pc as i32));
                f.instruction(&Instruction::LocalSet(RET));
                f.instruction(&Instruction::Br(self.nesting + 1));
                f.instruction(&Instruction::End);
            }
        }
        Ok(())
    }

    fn emit_select_alu(
        &mut self,
        f: &mut Function,
        op: IrOp,
        condition: u32,
    ) -> Result<(), Unsupported> {
        let IrOp::Alu {
            op,
            dst: Some(dst),
            a,
            b,
            set_flags: false,
        } = op
        else {
            unreachable!("branchless Cond pair contains a selectable ALU");
        };
        self.emit_alu(f, op, None, a, b, false, 0)?;
        f.instruction(&Instruction::LocalGet(T2));
        f.instruction(&Instruction::LocalGet(u32::from(dst)));
        f.instruction(&Instruction::LocalGet(condition));
        f.instruction(&Instruction::Select);
        f.instruction(&Instruction::LocalSet(u32::from(dst)));
        Ok(())
    }

    /// The instruction address behind `op` at position `index`, if emitting it could ever need one.
    ///
    /// Only an exit names an instruction: a side exit, a raise, a refusal from the engine. An
    /// operation that merely writes a register or a flag cannot leave the region, and an access the
    /// layout serves inline never tests anything — so those are emitted with a dummy address and a
    /// block without an `op_pc` table can still carry them. Requiring the table for them would
    /// refuse blocks that need no locator at all.
    fn pc_for(&self, index: usize, op: &IrOp) -> Result<u32, Unsupported> {
        if self.needs_pc(op) {
            self.pc_at(index)
        } else {
            Ok(0)
        }
    }

    /// Whether emitting `op` could leave the region, and therefore has to say where it was.
    fn needs_pc(&self, op: &IrOp) -> bool {
        match op {
            // A register-addressed access is guarded at run time. An absolute one is decided at
            // translation time: folded into the load when a window covers it, and a side exit when
            // none does — only the second case has to name the instruction.
            IrOp::Load { address, size, .. } => match address {
                Address::Register { .. } => true,
                Address::Absolute(addr) => self
                    .layout
                    .window_covering(*addr, size.bytes(), false)
                    .is_none(),
            },
            IrOp::Store { address, size, .. } => match address {
                Address::Register { .. } => true,
                Address::Absolute(addr) => self
                    .layout
                    .window_covering(*addr, size.bytes(), true)
                    .is_none(),
            },
            // The double accesses guard their address unconditionally, absolute or not: a pair
            // spans two words, so the guard has to see the range rather than one address.
            IrOp::LoadDouble { .. } | IrOp::StoreDouble { .. } => true,
            // Multi-register transfers are always base-register addressed and always guarded.
            IrOp::LoadMultiple { .. } | IrOp::StoreMultiple { .. } => true,
            // A raise stops at exactly this instruction for the host to serve.
            IrOp::Swi { .. } | IrOp::Breakpoint { .. } => true,
            _ => false,
        }
    }

    /// The guest instruction behind IR position `index`.
    ///
    /// [`Unsupported`] when the block came without a complete table. A side exit has to name the
    /// instruction it stopped at, and a guessed name sends the host to `step()` at an address the
    /// interpreter never stopped at — the one failure this backend refuses to approximate. Every
    /// block [`crate::block::translate`] produces carries a table matching `ops` item for item, and
    /// so does every block derived from one (fusion, loop tails, batch splices); this arm is the
    /// explicit refusal for a [`BasicBlock`] assembled by hand with an empty `op_pc`.
    fn pc_at(&self, index: usize) -> Result<u32, Unsupported> {
        self.op_pc
            .get(index)
            .copied()
            .ok_or(Unsupported("block supplied without a complete op_pc table"))
    }

    fn hint(&mut self, f: &Function, value: u32) {
        if let Some(hints) = self.branch_hints.as_mut() {
            hints.push(BranchHint {
                branch_func_offset: f.byte_len() as u32,
                branch_hint_value: value,
            });
        }
    }

    /// Flushes the pending write into the CPSR for the bits `mask` names. This is the single place
    /// a deferred flag write becomes architectural state: at a conditional branch, at a block exit,
    /// in front of an access that can fault, and wherever a later instruction reuses the tuple.
    fn materialize(&self, f: &mut Function, mask: u8) {
        let Some(p) = self.pending else { return };
        self.emit_merge(f, p, cpsr_bits(mask) & p.bits);
    }

    /// Emits the merge for `bits` of `p` and no more. Read-only on `self.pending` on purpose: an
    /// exit materializes from a path that may not dominate the rest of the block, so the bits must
    /// stay pending for the other path.
    fn emit_merge(&self, f: &mut Function, p: Pending, bits: u32) {
        if bits == 0 {
            return;
        }
        let want_c = bits & Cpsr::C != 0;
        let want_v = bits & Cpsr::V != 0;
        let (c_local, v_local) = match p.kind {
            FlagKind::Add | FlagKind::Sub => {
                if want_c {
                    if p.kind == FlagKind::Add {
                        // `res < a` means a carry out of bit 31.
                        f.instruction(&Instruction::LocalGet(PRES));
                        f.instruction(&Instruction::LocalGet(PA));
                        f.instruction(&Instruction::I32LtU);
                    } else {
                        // No borrow.
                        f.instruction(&Instruction::LocalGet(PA));
                        f.instruction(&Instruction::LocalGet(PB));
                        f.instruction(&Instruction::I32GeU);
                    }
                    f.instruction(&Instruction::LocalSet(T3));
                }
                if want_v {
                    f.instruction(&Instruction::LocalGet(PA));
                    f.instruction(&Instruction::LocalGet(PB));
                    f.instruction(&Instruction::I32Xor);
                    if p.kind == FlagKind::Add {
                        f.instruction(&Instruction::I32Const(-1));
                        f.instruction(&Instruction::I32Xor);
                    }
                    f.instruction(&Instruction::LocalGet(PA));
                    f.instruction(&Instruction::LocalGet(PRES));
                    f.instruction(&Instruction::I32Xor);
                    f.instruction(&Instruction::I32And);
                    f.instruction(&Instruction::I32Const(31));
                    f.instruction(&Instruction::I32ShrU);
                    f.instruction(&Instruction::LocalSet(T4));
                }
                (want_c.then_some(T3), want_v.then_some(T4))
            }
            FlagKind::SubOne => {
                if want_c {
                    f.instruction(&Instruction::LocalGet(PRES));
                    f.instruction(&Instruction::I32Const(-1));
                    f.instruction(&Instruction::I32Ne);
                    f.instruction(&Instruction::LocalSet(T3));
                }
                if want_v {
                    f.instruction(&Instruction::LocalGet(PRES));
                    f.instruction(&Instruction::I32Const(0x7fff_ffff));
                    f.instruction(&Instruction::I32Eq);
                    f.instruction(&Instruction::LocalSet(T4));
                }
                (want_c.then_some(T3), want_v.then_some(T4))
            }
            // The shifter's carry is already 0/1 in `PB`.
            FlagKind::Logic => (want_c.then_some(PB), None),
            FlagKind::Mul => (None, None),
        };
        merge_flags(f, PRES, c_local, v_local, bits);
    }

    /// Materializes `bits` of `p`, for the case where a later instruction takes the tuple over —
    /// the only place the pending state shrinks.
    fn flush(&mut self, f: &mut Function, p: Pending, bits: u32) {
        self.emit_merge(f, p, bits);
        let left = p.bits & !bits;
        self.pending = if left == 0 {
            None
        } else {
            Some(Pending { bits: left, ..p })
        };
    }

    /// Pushes flag `bit` (31 N, 30 Z, 29 C, 28 V) as 0/1, from the tuple when it is still pending.
    ///
    /// Reading the tuple is cheaper than the CPSR form (`local.get` + `i32.shr_u` + `i32.and`):
    /// Z is one `i32.eqz`, N is a single shift, C is one compare. Only a deferral-disabled block
    /// falls through to the CPSR.
    fn flag_bit(&self, f: &mut Function, bit: u32, slim: bool) {
        if let Some(p) = self.pending
            && p.bits & (1u32 << bit) != 0
        {
            match (p.kind, bit) {
                (_, 31) => {
                    f.instruction(&Instruction::LocalGet(PRES));
                    f.instruction(&Instruction::I32Const(31));
                    f.instruction(&Instruction::I32ShrU);
                    return;
                }
                (_, 30) => {
                    f.instruction(&Instruction::LocalGet(PRES));
                    f.instruction(&Instruction::I32Eqz);
                    return;
                }
                (FlagKind::Add, 29) => {
                    f.instruction(&Instruction::LocalGet(PRES));
                    f.instruction(&Instruction::LocalGet(PA));
                    f.instruction(&Instruction::I32LtU);
                    return;
                }
                (FlagKind::Sub, 29) => {
                    f.instruction(&Instruction::LocalGet(PA));
                    f.instruction(&Instruction::LocalGet(PB));
                    f.instruction(&Instruction::I32GeU);
                    return;
                }
                (FlagKind::SubOne, 29) => {
                    f.instruction(&Instruction::LocalGet(PRES));
                    f.instruction(&Instruction::I32Const(-1));
                    f.instruction(&Instruction::I32Ne);
                    return;
                }
                (FlagKind::Logic, 29) => {
                    f.instruction(&Instruction::LocalGet(PB));
                    return;
                }
                (FlagKind::Add, 28) => {
                    f.instruction(&Instruction::LocalGet(PA));
                    f.instruction(&Instruction::LocalGet(PB));
                    f.instruction(&Instruction::I32Xor);
                    f.instruction(&Instruction::I32Const(-1));
                    f.instruction(&Instruction::I32Xor);
                    f.instruction(&Instruction::LocalGet(PA));
                    f.instruction(&Instruction::LocalGet(PRES));
                    f.instruction(&Instruction::I32Xor);
                    f.instruction(&Instruction::I32And);
                    f.instruction(&Instruction::I32Const(31));
                    f.instruction(&Instruction::I32ShrU);
                    return;
                }
                (FlagKind::Sub, 28) => {
                    f.instruction(&Instruction::LocalGet(PA));
                    f.instruction(&Instruction::LocalGet(PB));
                    f.instruction(&Instruction::I32Xor);
                    f.instruction(&Instruction::LocalGet(PA));
                    f.instruction(&Instruction::LocalGet(PRES));
                    f.instruction(&Instruction::I32Xor);
                    f.instruction(&Instruction::I32And);
                    f.instruction(&Instruction::I32Const(31));
                    f.instruction(&Instruction::I32ShrU);
                    return;
                }
                (FlagKind::SubOne, 28) => {
                    f.instruction(&Instruction::LocalGet(PRES));
                    f.instruction(&Instruction::I32Const(0x7fff_ffff));
                    f.instruction(&Instruction::I32Eq);
                    return;
                }
                _ => {}
            }
        }
        if slim {
            flag_bit_cpsr_slim(f, bit);
        } else {
            flag_bit_cpsr(f, bit);
        }
    }

    /// Stores the written registers plus the CPSR.
    fn epilogue(&self, f: &mut Function) {
        for r in 0..16u32 {
            if self.written & (1 << r) == 0 {
                continue;
            }
            f.instruction(&Instruction::I32Const(self.layout.r_addr(r) as i32));
            f.instruction(&Instruction::LocalGet(r));
            f.instruction(&Instruction::I32Store(memarg(2)));
        }
        f.instruction(&Instruction::I32Const(self.layout.cpsr_addr() as i32));
        f.instruction(&Instruction::LocalGet(CPSR));
        f.instruction(&Instruction::I32Store(memarg(2)));
    }

    /// Stores the written registers plus the CPSR on the side-exit path.
    ///
    /// The side-exit handler used to store every local, including registers the region never
    /// touches — those locals were never loaded and hold zero, so the stores only clobbered slots
    /// the state sync is meant to leave alone. What a side exit needs is every register that may
    /// have been written by any block (entry values for the ones the fault beat to their write,
    /// as the prologue loaded them), which is exactly `written`; the untouched slots keep what
    /// `sync_in` put there, so the caller can read the whole register file back after a wide sync.
    fn spill_all(&self, f: &mut Function) {
        for r in 0..16u32 {
            if self.written & (1 << r) == 0 {
                continue;
            }
            f.instruction(&Instruction::I32Const(self.layout.r_addr(r) as i32));
            f.instruction(&Instruction::LocalGet(r));
            f.instruction(&Instruction::I32Store(memarg(2)));
        }
        f.instruction(&Instruction::I32Const(self.layout.cpsr_addr() as i32));
        f.instruction(&Instruction::LocalGet(CPSR));
        f.instruction(&Instruction::I32Store(memarg(2)));
    }

    /// Leaves the block with `value` as the new PC: sets RET and breaks out to
    /// the single epilogue. A branch back to the block's own start inside a fused
    /// loop is the one value that does **not** leave: it jumps to the `loop` label
    /// instead, so the trip repeats without the dispatch.
    fn exit_to(&mut self, f: &mut Function, value: Value) -> Result<(), Unsupported> {
        if self.back_edge(f, value)? {
            return Ok(());
        }
        // Leaving the block: the host reads the CPSR word, so every deferred bit has to be in it.
        self.materialize_simd(f);
        self.materialize(f, F_ALL);
        emit_value_into(f, value, T0)?;
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::LocalSet(RET));
        f.instruction(&Instruction::Br(self.nesting));
        Ok(())
    }

    fn branch_to(&mut self, f: &mut Function, target: u32) {
        self.materialize_simd(f);
        self.materialize(f, F_ALL);
        f.instruction(&Instruction::I32Const(target as i32));
        f.instruction(&Instruction::LocalSet(RET));
        f.instruction(&Instruction::Br(self.nesting));
    }

    /// `SVC`/`BKPT`: leaves the marker the driver turns into an [`crate::ExceptionKind`] and exits
    /// with PC at the raising instruction.
    ///
    /// PC stops **at** the instruction, not after it — the host advances it once it has served the
    /// exception, and that is where the interpreter leaves PC too (`Execution`/`run_interpreted`
    /// report `pc` unchanged for these). Everything the instruction left behind must be visible to
    /// the host: the marker in the state area, the deferred flags in the CPSR, and the register file
    /// via the epilogue — hence [`Self::branch_to`], which materializes before it branches.
    fn emit_raise(&mut self, f: &mut Function, imm: u32, breakpoint: bool, pc: u32) {
        let marker = (1u32 << 31) | ((breakpoint as u32) << 30) | (imm & 0x00FF_FFFF);
        f.instruction(&Instruction::I32Const(self.layout.exception_addr() as i32));
        f.instruction(&Instruction::I32Const(marker as i32));
        f.instruction(&Instruction::I32Store(memarg(2)));
        if let Some(extra) = self.raise_exit {
            // Leave the module straight away. Falling back into the dispatcher with `RET = pc`
            // would re-enter this very block when the raising instruction is a compiled block
            // start (an import thunk is exactly that) and raise over and over until the budget
            // runs out, reporting a whole slice as executed for one instruction.
            self.materialize_simd(f);
            self.materialize(f, F_ALL);
            f.instruction(&Instruction::I32Const(pc as i32));
            f.instruction(&Instruction::LocalSet(RET));
            f.instruction(&Instruction::Br(self.nesting + extra));
        } else {
            self.branch_to(f, pc);
        }
        self.returned = true;
    }

    fn emit_native_div(&mut self, f: &mut Function, helper: u32) -> Result<(), Unsupported> {
        f.instruction(&Instruction::LocalGet(1));
        f.instruction(&Instruction::I32Eqz);
        f.instruction(&Instruction::If(BlockType::Empty));
        self.nesting += 1;
        self.branch_to(f, helper);
        self.nesting -= 1;
        f.instruction(&Instruction::End);

        f.instruction(&Instruction::LocalGet(0));
        f.instruction(&Instruction::LocalGet(1));
        f.instruction(&Instruction::I32DivU);
        f.instruction(&Instruction::LocalSet(0));

        f.instruction(&Instruction::LocalGet(BUD));
        f.instruction(&Instruction::I32Const(self.div_charge as i32));
        f.instruction(&Instruction::I32Sub);
        f.instruction(&Instruction::LocalSet(BUD));
        self.exit_to(f, Value::Imm(self.next_pc))?;
        self.returned = true;
        Ok(())
    }

    fn emit_loop_tail(&mut self, f: &mut Function, plan: LoopTailPlan) -> Result<(), Unsupported> {
        let loop_pc = self
            .loop_pc
            .ok_or(Unsupported("loop tail without fused loop"))?;
        let reg = u32::from(plan.reg);
        f.instruction(&Instruction::LocalGet(reg));
        f.instruction(&Instruction::I32Const(1));
        f.instruction(&Instruction::I32Sub);
        f.instruction(&Instruction::LocalTee(PRES));
        f.instruction(&Instruction::LocalSet(reg));
        self.pending = Some(Pending {
            kind: FlagKind::SubOne,
            bits: cpsr_bits(F_ALL),
        });
        self.materialize(f, self.entry_need);
        f.instruction(&Instruction::LocalGet(reg));
        self.hint(f, 1);
        f.instruction(&Instruction::If(BlockType::Empty));
        self.nesting += 1;
        f.instruction(&Instruction::LocalGet(BUD));
        f.instruction(&Instruction::I32Const(0));
        f.instruction(&Instruction::I32LeS);
        f.instruction(&Instruction::If(BlockType::Empty));
        self.nesting += 1;
        f.instruction(&Instruction::I32Const(loop_pc as i32));
        f.instruction(&Instruction::LocalSet(RET));
        self.materialize_simd(f);
        self.materialize(f, F_ALL);
        f.instruction(&Instruction::Br(self.nesting));
        self.nesting -= 1;
        f.instruction(&Instruction::End);
        f.instruction(&Instruction::LocalGet(BUD));
        f.instruction(&Instruction::I32Const(self.loop_count as i32));
        f.instruction(&Instruction::I32Sub);
        f.instruction(&Instruction::LocalSet(BUD));
        f.instruction(&Instruction::Br(self.nesting - 1));
        self.nesting -= 1;
        f.instruction(&Instruction::End);
        Ok(())
    }

    /// A branch to the block's own PC inside a fused loop becomes a jump to the
    /// `loop` label instead of a return, so the prologue/epilogue/dispatch run
    /// once per trip. Returns whether it handled the branch.
    fn back_edge(&mut self, f: &mut Function, value: Value) -> Result<bool, Unsupported> {
        let Some(loop_pc) = self.loop_pc else {
            return Ok(false);
        };
        let Value::Imm(target) = value else {
            return Ok(false);
        };
        if target != loop_pc {
            return Ok(false);
        }
        // The next trip re-reads whatever this block reads before writing it, and nothing else:
        // for a `... ; bne self` loop that is no bits at all, so a deferred write never reaches
        // the CPSR inside the trip.
        self.materialize(f, self.entry_need);
        // The budget is charged and checked at the *bottom* of the trip, where the deferred tuple
        // is known: at the top the check could exit with the previous trip's flags still pending,
        // and the emitter has not seen the body yet. Semantics are unchanged — one check per
        // iteration, before the charge.
        f.instruction(&Instruction::LocalGet(BUD));
        f.instruction(&Instruction::I32Const(0));
        f.instruction(&Instruction::I32LeS);
        self.hint(f, 0);
        f.instruction(&Instruction::If(BlockType::Empty));
        self.nesting += 1;
        f.instruction(&Instruction::I32Const(loop_pc as i32));
        f.instruction(&Instruction::LocalSet(RET));
        // Out of budget: hand the block back with everything the trip wrote in the CPSR.
        self.materialize_simd(f);
        self.materialize(f, F_ALL);
        f.instruction(&Instruction::Br(self.nesting));
        self.nesting -= 1;
        f.instruction(&Instruction::End);
        f.instruction(&Instruction::LocalGet(BUD));
        f.instruction(&Instruction::I32Const(self.loop_count as i32));
        f.instruction(&Instruction::I32Sub);
        f.instruction(&Instruction::LocalSet(BUD));
        // The loop sits exactly outside every `if` a guard opened.
        f.instruction(&Instruction::Br(self.nesting - 1));
        Ok(true)
    }

    fn return_with(&mut self, f: &mut Function, value: Value) -> Result<(), Unsupported> {
        self.exit_to(f, value)?;
        self.returned = true;
        Ok(())
    }

    /// `BX`, `BLX`, and a `LDM`/`POP` that writes PC: bit 0 of the target selects the instruction set
    /// and is cleared from the PC itself.
    ///
    /// The interpreter spells every one of those as an exchange, and it is the only place the `T`
    /// flag ever moves — so the compiled path has to do the same. Without it a `bx lr` return lands
    /// on an odd PC, and a `blx` into ARM code keeps running in Thumb.
    fn emit_exchange(&mut self, f: &mut Function, target: Value) -> Result<(), Unsupported> {
        self.materialize_simd(f);
        self.materialize(f, F_ALL);
        emit_value_into(f, target, T0)?;
        // `T = target & 1`, everything else in the CPSR untouched. The CPSR is a local and the
        // epilogue stores it, so writing the local is enough.
        f.instruction(&Instruction::LocalGet(CPSR));
        f.instruction(&Instruction::I32Const(!(Cpsr::T as i32)));
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::I32Const(1));
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::I32Const(Cpsr::T.trailing_zeros() as i32));
        f.instruction(&Instruction::I32Shl);
        f.instruction(&Instruction::I32Or);
        f.instruction(&Instruction::LocalSet(CPSR));
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::I32Const(!1));
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::LocalSet(RET));
        f.instruction(&Instruction::Br(self.nesting));
        self.returned = true;
        Ok(())
    }

    fn emit_range(
        &mut self,
        f: &mut Function,
        ops: &[IrOp],
        base: usize,
        live: Option<&[u8]>,
    ) -> Result<(), Unsupported> {
        let mut i = 0;
        while i < ops.len() {
            if self.returned {
                return Ok(());
            }
            if base == 0
                && i + 2 == ops.len()
                && let Some(plan) = self.loop_tail
            {
                self.emit_loop_tail(f, plan)?;
                return Ok(());
            }
            if self.merge_memory_guards
                && let Some(run) = analyse_memory_run(&ops[i..], self.layout.flat_merge_limit())
            {
                let run_ops = &ops[i..i + run.len];
                if self.simd_local.is_some()
                    && run.simd_copy.is_none()
                    && let Some(offset) = analyse_simd_copy_offset(run_ops)
                {
                    for (offset, op) in run_ops[..offset].iter().enumerate() {
                        let pc = self.pc_at(base + i + offset)?;
                        self.emit_memory_op(f, op, true, pc)?;
                    }
                    i += offset;
                    continue;
                }
                self.emit_memory_run(f, run_ops, &run, base + i)?;
                i += run.len;
                continue;
            }
            match ops[i] {
                IrOp::Cond { cond, skip } => {
                    if let Some(local) = self.select_cond_local
                        && let Some((pair_cond, first, second)) = branchless_cond_pair(&ops[i..])
                    {
                        self.emit_condition(f, pair_cond);
                        f.instruction(&Instruction::LocalSet(local));
                        self.emit_select_alu(f, first, local)?;
                        self.emit_select_alu(f, second, local)?;
                        i += 4;
                        continue;
                    }
                    let first_end = (i + 1 + skip as usize).min(ops.len());
                    let mut end = first_end;
                    if self.fuse_cond_regions {
                        while let Some(IrOp::Cond {
                            cond: next_cond,
                            skip: next_skip,
                        }) = ops.get(end)
                        {
                            if *next_cond != cond {
                                break;
                            }
                            let next_end = (end + 1 + *next_skip as usize).min(ops.len());
                            if next_end <= end
                                || !cond_region_preserves_flags(&ops[i + 1..next_end])
                            {
                                break;
                            }
                            end = next_end;
                        }
                    }
                    self.emit_condition(f, cond);
                    f.instruction(&Instruction::If(BlockType::Empty));
                    self.nesting += 1;
                    let mut cursor = i;
                    while cursor < end {
                        let IrOp::Cond { skip, .. } = ops[cursor] else {
                            unreachable!("fused Cond regions are adjacent");
                        };
                        let region_end = (cursor + 1 + skip as usize).min(end);
                        self.emit_range(f, &ops[cursor + 1..region_end], base + cursor + 1, live)?;
                        cursor = region_end;
                    }
                    self.nesting -= 1;
                    f.instruction(&Instruction::End);
                    i = end;
                }
                op => {
                    // What the *next* position needs, i.e. which of the flags this operation
                    // writes must survive it. Conservative (all four) when the mask is off.
                    let need = live.map_or(u8::MAX, |mask| {
                        mask.get(base + i + 1).copied().unwrap_or(F_ALL)
                    });
                    let is_call = i > 0 && matches!(ops[i - 1], IrOp::Alu { dst: Some(14), .. });
                    let pc = self.pc_for(base + i, &op)?;
                    self.emit_op(f, op, need, is_call, pc)?;
                    i += 1;
                }
            }
        }
        Ok(())
    }

    fn emit_op(
        &mut self,
        f: &mut Function,
        op: IrOp,
        need: u8,
        is_call: bool,
        pc: u32,
    ) -> Result<(), Unsupported> {
        match op {
            IrOp::Nop => {}
            IrOp::Alu {
                op,
                dst,
                a,
                b,
                set_flags,
            } => self.emit_alu(f, op, dst, a, b, set_flags, need)?,
            IrOp::Mul {
                dst,
                a,
                b,
                accumulate,
                set_flags,
            } => {
                let tuple = self.deferred && set_flags;
                let res = if tuple { PRES } else { T0 };
                // A pending write from before this `mul` only owes what `mul` does not write.
                let bits = cpsr_bits(need) & (Cpsr::N | Cpsr::Z);
                if tuple {
                    if let Some(old) = self.pending {
                        let extra = old.bits & !bits;
                        if extra != 0 {
                            self.flush(f, old, extra);
                        }
                    }
                    self.pending = None;
                }
                f.instruction(&Instruction::LocalGet(u32::from(a)));
                f.instruction(&Instruction::LocalGet(u32::from(b)));
                f.instruction(&Instruction::I32Mul);
                if let Some(acc) = accumulate {
                    f.instruction(&Instruction::LocalGet(u32::from(acc)));
                    f.instruction(&Instruction::I32Add);
                }
                f.instruction(&Instruction::LocalSet(res));
                if set_flags {
                    if tuple {
                        if bits != 0 {
                            self.pending = Some(Pending {
                                kind: FlagKind::Mul,
                                bits,
                            });
                        }
                    } else {
                        // `mul` only ever produces N and Z; C keeps its value.
                        merge_flags(f, res, None, None, bits);
                    }
                }
                f.instruction(&Instruction::LocalGet(res));
                f.instruction(&Instruction::LocalSet(u32::from(dst)));
            }
            IrOp::Clz { dst, src } => {
                f.instruction(&Instruction::LocalGet(u32::from(src)));
                f.instruction(&Instruction::I32Clz);
                f.instruction(&Instruction::LocalSet(u32::from(dst)));
            }
            IrOp::MulLong {
                lo,
                hi,
                a,
                b,
                signed,
                accumulate,
                set_flags,
            } => self.emit_multiply_long(f, lo, hi, a, b, signed, accumulate, set_flags, need),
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
                self.emit_multiply_half(f, dst, addend, a, b, a_high, b_high, long, set_flags, need)
            }
            IrOp::MulWordHalf {
                dst,
                addend,
                a,
                b,
                b_high,
                set_flags,
            } => self.emit_multiply_word_half(f, dst, addend, a, b, b_high, set_flags, need),
            IrOp::Saturating { op, dst, a, b } => self.emit_saturating(f, op, dst, a, b),
            IrOp::Swap {
                dst,
                src,
                address,
                byte,
            } => self.emit_swap(f, dst, src, address, byte, pc)?,
            IrOp::LoadDouble {
                rt,
                address,
                pre_index,
                writeback,
            } => self.emit_load_double(f, rt, address, pre_index, writeback, pc)?,
            IrOp::StoreDouble {
                rt,
                address,
                pre_index,
                writeback,
            } => self.emit_store_double(f, rt, address, pre_index, writeback, pc)?,
            IrOp::ReadStatus { dst, spsr } => self.emit_read_status(f, dst, spsr),
            IrOp::WriteStatus { src, mask, spsr } => self.emit_write_status(f, src, mask, spsr)?,
            IrOp::Load {
                dst,
                address,
                size,
                signed,
                pre_index,
                writeback,
            } => self.emit_load(
                f, dst, address, size, signed, pre_index, writeback, true, pc,
            )?,
            IrOp::Store {
                src,
                address,
                size,
                pre_index,
                writeback,
            } => self.emit_store(f, src, address, size, pre_index, writeback, true, pc)?,
            IrOp::LoadMultiple {
                base,
                regs,
                add,
                pre_index,
                writeback,
            } => self.emit_load_multiple(f, base, regs, add, pre_index, writeback, pc)?,
            IrOp::StoreMultiple {
                base,
                regs,
                add,
                pre_index,
                writeback,
            } => self.emit_store_multiple(f, base, regs, add, pre_index, writeback, pc)?,
            IrOp::Jump { target } => {
                if is_call
                    && let Value::Imm(target) = target
                    && self.native_div_helper == Some(target)
                {
                    self.emit_native_div(f, target)?;
                } else {
                    self.return_with(f, target)?;
                }
            }
            IrOp::BranchConditional { cond, target } => {
                self.emit_condition(f, cond);
                let taken = match target {
                    Value::Imm(target) if self.loop_pc == Some(target) => 1,
                    _ => 0,
                };
                self.hint(f, taken);
                f.instruction(&Instruction::If(BlockType::Empty));
                self.nesting += 1;
                self.exit_to(f, target)?;
                self.nesting -= 1;
                f.instruction(&Instruction::End);
            }
            IrOp::JumpExchange { target } => self.emit_exchange(f, target)?,
            // `SVC`/`BKPT`: the block writes the exception marker and leaves with PC at *this*
            // instruction, so the driver reports the exception the interpreter would.
            IrOp::Swi { imm } => self.emit_raise(f, imm, false, pc),
            IrOp::Breakpoint { imm } => self.emit_raise(f, imm, true, pc),
            // A `Cond` guard is expanded by `emit_range` before it reaches here. Refusing is the
            // right answer if that ever stops being true: a guard compiled as an operation would
            // drop the condition.
            IrOp::Cond { .. } => {
                return Err(Unsupported("conditional guard in the operation emitter"));
            }
        }
        Ok(())
    }

    fn emit_memory_run(
        &mut self,
        f: &mut Function,
        ops: &[IrOp],
        run: &MemoryRun,
        base_index: usize,
    ) -> Result<(), Unsupported> {
        for (index, &(base, limit)) in run.bases.iter().enumerate() {
            f.instruction(&Instruction::LocalGet(u32::from(base)));
            f.instruction(&Instruction::I32Const(limit as i32));
            f.instruction(&Instruction::I32LeU);
            if index != 0 {
                f.instruction(&Instruction::I32And);
            }
        }
        self.hint(f, 1);
        f.instruction(&Instruction::If(BlockType::Empty));
        self.nesting += 1;
        if let Some(local) = self.simd_local
            && let Some(copy) = run.simd_copy
        {
            self.emit_simd_copy(f, copy, local);
            for (offset, op) in ops[8..].iter().enumerate() {
                let pc = self.pc_at(base_index + 8 + offset)?;
                self.emit_memory_op(f, op, false, pc)?;
            }
        } else if self.merge_memory_writebacks && !run.writeback.is_empty() {
            self.emit_post_index_run(f, ops, &run.writeback)?;
        } else {
            for op in ops {
                self.emit_memory_op(f, op, false, 0)?;
            }
        }
        self.nesting -= 1;
        f.instruction(&Instruction::Else);
        self.nesting += 1;
        self.materialize_simd(f);
        // Every cold access can fault, but they all share this one path-sensitive materialization.
        let pending_simd = self.pending_simd.take();
        for (offset, op) in ops.iter().enumerate() {
            let pc = self.pc_at(base_index + offset)?;
            self.emit_memory_op(f, op, true, pc)?;
        }
        self.pending_simd = pending_simd;
        self.nesting -= 1;
        f.instruction(&Instruction::End);
        Ok(())
    }

    fn emit_simd_copy(&mut self, f: &mut Function, copy: SimdCopy, local: u32) {
        f.instruction(&Instruction::LocalGet(u32::from(copy.src)));
        f.instruction(&Instruction::V128Load(memarg_at(4, 0)));
        f.instruction(&Instruction::LocalSet(local));
        if self.defer_simd_extracts {
            self.pending_simd = Some(PendingSimd {
                local,
                regs: copy.regs,
            });
            if let Some(flag) = self.simd_pending_local {
                f.instruction(&Instruction::I32Const(1));
                f.instruction(&Instruction::LocalSet(flag));
            }
        } else {
            Self::emit_simd_extracts(f, local, copy.regs);
        }
        f.instruction(&Instruction::LocalGet(u32::from(copy.dst)));
        f.instruction(&Instruction::LocalGet(local));
        f.instruction(&Instruction::V128Store(memarg_at(4, 0)));
        for base in [copy.src, copy.dst] {
            f.instruction(&Instruction::LocalGet(u32::from(base)));
            f.instruction(&Instruction::I32Const(16));
            f.instruction(&Instruction::I32Add);
            f.instruction(&Instruction::LocalSet(u32::from(base)));
        }
    }

    fn emit_simd_extracts(f: &mut Function, local: u32, regs: [u8; 4]) {
        for (lane, reg) in regs.into_iter().enumerate() {
            f.instruction(&Instruction::LocalGet(local));
            f.instruction(&Instruction::I32x4ExtractLane(lane as u8));
            f.instruction(&Instruction::LocalSet(u32::from(reg)));
        }
    }

    fn materialize_simd(&mut self, f: &mut Function) {
        let Some(pending) = self.pending_simd else {
            return;
        };
        let flag = self
            .simd_pending_local
            .expect("deferred SIMD has a pending flag local");
        f.instruction(&Instruction::LocalGet(flag));
        f.instruction(&Instruction::If(BlockType::Empty));
        Self::emit_simd_extracts(f, pending.local, pending.regs);
        f.instruction(&Instruction::I32Const(0));
        f.instruction(&Instruction::LocalSet(flag));
        f.instruction(&Instruction::End);
    }

    fn emit_post_index_run(
        &mut self,
        f: &mut Function,
        ops: &[IrOp],
        writebacks: &[(u8, u32)],
    ) -> Result<(), Unsupported> {
        let mut offsets: Vec<(u8, u32)> = writebacks.iter().map(|&(base, _)| (base, 0)).collect();
        for op in ops {
            let (base, dst, src, size, signed, offset) = match *op {
                IrOp::Load {
                    dst,
                    address: Address::Register { base, offset, .. },
                    size,
                    signed,
                    ..
                } => (base, Some(dst), None, size, signed, offset),
                IrOp::Store {
                    src,
                    address: Address::Register { base, offset, .. },
                    size,
                    ..
                } => (base, None, Some(src), size, false, offset),
                _ => unreachable!("post-index run contains a non-memory operation"),
            };
            let index = offsets
                .iter()
                .position(|&(other, _)| other == base)
                .expect("post-index run base was analysed");
            let extra = offsets[index].1;
            f.instruction(&Instruction::LocalGet(u32::from(base)));
            if let Some(dst) = dst {
                Self::emit_load_mem(f, dst, size, signed, extra);
            } else {
                f.instruction(&Instruction::LocalGet(u32::from(
                    src.expect("store has a source register"),
                )));
                Self::emit_store_mem(f, size, extra);
            }
            let value = match offset {
                Value::Imm(value) | Value::ImmC { value, .. } => value,
                _ => unreachable!("post-index run contains a dynamic offset"),
            };
            offsets[index].1 = extra
                .checked_add(value)
                .expect("post-index run was checked for overflow");
        }
        for (base, delta) in writebacks {
            f.instruction(&Instruction::LocalGet(u32::from(*base)));
            if *delta != 0 {
                f.instruction(&Instruction::I32Const(*delta as i32));
                f.instruction(&Instruction::I32Add);
            }
            f.instruction(&Instruction::LocalSet(u32::from(*base)));
        }
        Ok(())
    }

    fn emit_memory_op(
        &mut self,
        f: &mut Function,
        op: &IrOp,
        check_bounds: bool,
        pc: u32,
    ) -> Result<(), Unsupported> {
        match *op {
            IrOp::Load {
                dst,
                address,
                size,
                signed,
                pre_index,
                writeback,
            } => self.emit_load(
                f,
                dst,
                address,
                size,
                signed,
                pre_index,
                writeback,
                check_bounds,
                pc,
            ),
            IrOp::Store {
                src,
                address,
                size,
                pre_index,
                writeback,
            } => self.emit_store(
                f,
                src,
                address,
                size,
                pre_index,
                writeback,
                check_bounds,
                pc,
            ),
            _ => unreachable!("memory run contains a non-memory operation"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_load(
        &mut self,
        f: &mut Function,
        dst: u8,
        address: Address,
        size: MemSize,
        signed: bool,
        pre_index: bool,
        writeback: bool,
        check_bounds: bool,
        pc: u32,
    ) -> Result<(), Unsupported> {
        // `[base]` alone is the common case: the offset folds into the load.
        //
        // An absolute address (a PC-relative literal folded at translation time) inside a window
        // needs no run-time guard, but it still has to be rebased from guest address to linear
        // memory offset: on a shared-memory host a window's host_offset is a page pointer, not
        // its guest_base, so using the guest address directly read whatever lived at that numeric
        // offset in linear memory. Outside every window it is a side exit *at this instruction*,
        // not a refusal: the host has to serve that address anyway (MMIO, an unmapped page, a
        // watchpoint), and refusing would cost the block every *other* instruction in it.
        let extra = match address {
            Address::Absolute(addr) if check_bounds => {
                let width = size.bytes();
                match self.layout.window_covering(addr, width, false) {
                    Some(window) => {
                        let linear = window
                            .host_offset
                            .wrapping_add(addr.wrapping_sub(window.guest_base));
                        f.instruction(&Instruction::I32Const(linear as i32));
                        f.instruction(&Instruction::LocalSet(T0));
                        0
                    }
                    None => {
                        // `T0` holds the guest address the side-exit record reports.
                        f.instruction(&Instruction::I32Const(addr as i32));
                        f.instruction(&Instruction::LocalSet(T0));
                        self.side_exit_unconditional(f, size, 0, false, pc);
                        return Ok(());
                    }
                }
            }
            _ => emit_address(f, address, pre_index, writeback)?,
        };
        if check_bounds {
            match address {
                Address::Absolute(_) => {}
                Address::Register { .. } => self.guard_access(f, size, extra, false, pc)?,
            }
        }
        // **After** the guard, never before: on a side exit the interpreter leaves the base register
        // untouched (it writes back only after a successful access), so committing the writeback
        // first would hand the host a register file the interpreter never produces.
        if writeback && let Address::Register { base, .. } = address {
            f.instruction(&Instruction::LocalGet(T1));
            f.instruction(&Instruction::LocalSet(u32::from(base)));
        }

        f.instruction(&Instruction::LocalGet(T0));
        Self::emit_load_mem(f, dst, size, signed, extra);
        Ok(())
    }

    fn emit_load_mem(f: &mut Function, dst: u8, size: MemSize, signed: bool, extra: u32) {
        let align = match size {
            MemSize::U8 => 0,
            MemSize::U16 => 1,
            MemSize::U32 => 2,
        };
        f.instruction(&match (size, signed) {
            (MemSize::U8, false) => Instruction::I32Load8U(memarg_at(align, extra)),
            (MemSize::U8, true) => Instruction::I32Load8S(memarg_at(align, extra)),
            (MemSize::U16, false) => Instruction::I32Load16U(memarg_at(align, extra)),
            (MemSize::U16, true) => Instruction::I32Load16S(memarg_at(align, extra)),
            (MemSize::U32, _) => Instruction::I32Load(memarg_at(align, extra)),
        });
        f.instruction(&Instruction::LocalSet(u32::from(dst)));
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_store(
        &mut self,
        f: &mut Function,
        src: u8,
        address: Address,
        size: MemSize,
        pre_index: bool,
        writeback: bool,
        check_bounds: bool,
        pc: u32,
    ) -> Result<(), Unsupported> {
        // As in `emit_load`: an absolute address inside a window is unguarded but must still be
        // rebased onto the window's host offset; a store needs a *writable* window, and outside
        // every writable window it is a side exit because the host has to see the write (a
        // watchpoint, an MMIO register) and the interpreter would perform it behind its back.
        let extra = match address {
            Address::Absolute(addr) if check_bounds => {
                let width = size.bytes();
                match self.layout.window_covering(addr, width, true) {
                    Some(window) => {
                        let linear = window
                            .host_offset
                            .wrapping_add(addr.wrapping_sub(window.guest_base));
                        f.instruction(&Instruction::I32Const(linear as i32));
                        f.instruction(&Instruction::LocalSet(T0));
                        0
                    }
                    None => {
                        f.instruction(&Instruction::I32Const(addr as i32));
                        f.instruction(&Instruction::LocalSet(T0));
                        self.side_exit_unconditional(f, size, 0, true, pc);
                        return Ok(());
                    }
                }
            }
            _ => emit_address(f, address, pre_index, writeback)?,
        };
        if check_bounds {
            match address {
                Address::Absolute(_) => {}
                Address::Register { .. } => self.guard_access(f, size, extra, true, pc)?,
            }
        }
        // The stored value is read **before** the writeback, exactly as the interpreter does
        // (`str r0, [r0], #4` stores the old r0). The base is one of the locals, so the read has to
        // be pinned in a temp first when the two coincide.
        let value = if writeback && matches!(address, Address::Register { base, .. } if base == src)
        {
            f.instruction(&Instruction::LocalGet(u32::from(src)));
            f.instruction(&Instruction::LocalSet(T5));
            Some(T5)
        } else {
            None
        };
        if writeback && let Address::Register { base, .. } = address {
            f.instruction(&Instruction::LocalGet(T1));
            f.instruction(&Instruction::LocalSet(u32::from(base)));
        }

        f.instruction(&Instruction::LocalGet(T0));
        match value {
            Some(temp) => f.instruction(&Instruction::LocalGet(temp)),
            None => f.instruction(&Instruction::LocalGet(u32::from(src))),
        };
        Self::emit_store_mem(f, size, extra);
        Ok(())
    }

    fn emit_store_mem(f: &mut Function, size: MemSize, extra: u32) {
        let align = match size {
            MemSize::U8 => 0,
            MemSize::U16 => 1,
            MemSize::U32 => 2,
        };
        f.instruction(&match size {
            MemSize::U8 => Instruction::I32Store8(memarg_at(align, extra)),
            MemSize::U16 => Instruction::I32Store16(memarg_at(align, extra)),
            MemSize::U32 => Instruction::I32Store(memarg_at(align, extra)),
        });
    }

    fn emit_multiple_start(f: &mut Function, base: u8, regs: u16, add: bool, pre_index: bool) {
        let total = regs.count_ones() * 4;
        f.instruction(&Instruction::LocalGet(u32::from(base)));
        match (pre_index, add) {
            (true, true) => {
                f.instruction(&Instruction::I32Const(4));
                f.instruction(&Instruction::I32Add);
            }
            (true, false) => {
                f.instruction(&Instruction::I32Const(total as i32));
                f.instruction(&Instruction::I32Sub);
            }
            (false, false) => {
                f.instruction(&Instruction::I32Const(total as i32));
                f.instruction(&Instruction::I32Sub);
                f.instruction(&Instruction::I32Const(4));
                f.instruction(&Instruction::I32Add);
            }
            (false, true) => {}
        }
        f.instruction(&Instruction::LocalSet(T0));
    }

    fn emit_multiple_writeback(f: &mut Function, base: u8, regs: u16, add: bool, writeback: bool) {
        if !writeback {
            return;
        }
        let total = regs.count_ones() * 4;
        f.instruction(&Instruction::LocalGet(u32::from(base)));
        f.instruction(&Instruction::I32Const(total as i32));
        f.instruction(&if add {
            Instruction::I32Add
        } else {
            Instruction::I32Sub
        });
        f.instruction(&Instruction::LocalSet(u32::from(base)));
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_load_multiple(
        &mut self,
        f: &mut Function,
        base: u8,
        regs: u16,
        add: bool,
        pre_index: bool,
        writeback: bool,
        pc: u32,
    ) -> Result<(), Unsupported> {
        Self::emit_multiple_start(f, base, regs, add, pre_index);
        // `guard_access` rebases `T0` from the guest address onto the matched window's host
        // offset, so the guest cursor has to live somewhere else across the loop; keeping it in
        // `T0` and adding 4 to the rebased value only worked for identity-mapped windows.
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::LocalSet(T7));
        for index in 0..16u8 {
            if regs & (1 << index) == 0 {
                continue;
            }
            // One guard per element: a side exit on the fourth word leaves the first three registers
            // written and the base untouched, which is exactly the interpreter's partial effect.
            f.instruction(&Instruction::LocalGet(T7));
            f.instruction(&Instruction::LocalSet(T0));
            self.guard_access(f, MemSize::U32, 0, false, pc)?;
            f.instruction(&Instruction::LocalGet(T0));
            Self::emit_load_mem(f, index, MemSize::U32, false, 0);
            f.instruction(&Instruction::LocalGet(T7));
            f.instruction(&Instruction::I32Const(4));
            f.instruction(&Instruction::I32Add);
            f.instruction(&Instruction::LocalSet(T7));
        }
        Self::emit_multiple_writeback(f, base, regs, add, writeback);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_store_multiple(
        &mut self,
        f: &mut Function,
        base: u8,
        regs: u16,
        add: bool,
        pre_index: bool,
        writeback: bool,
        pc: u32,
    ) -> Result<(), Unsupported> {
        Self::emit_multiple_start(f, base, regs, add, pre_index);
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::LocalSet(T7));
        for index in 0..16u8 {
            if regs & (1 << index) == 0 {
                continue;
            }
            f.instruction(&Instruction::LocalGet(T7));
            f.instruction(&Instruction::LocalSet(T0));
            self.guard_access(f, MemSize::U32, 0, true, pc)?;
            f.instruction(&Instruction::LocalGet(T0));
            f.instruction(&Instruction::LocalGet(u32::from(index)));
            Self::emit_store_mem(f, MemSize::U32, 0);
            f.instruction(&Instruction::LocalGet(T7));
            f.instruction(&Instruction::I32Const(4));
            f.instruction(&Instruction::I32Add);
            f.instruction(&Instruction::LocalSet(T7));
        }
        Self::emit_multiple_writeback(f, base, regs, add, writeback);
        Ok(())
    }

    /// Guards one access against the declared windows: inside one, the access is inlined; outside
    /// every one, control leaves the region through the block's shared side-exit handler.
    ///
    /// `extra` is the static offset already folded into the memory argument, so the check allows for
    /// it. `write` asks for a *writable* window, which is how a watchpointed or ROM page stays out of
    /// reach of a store. `pc` is the guest instruction this access belongs to — the side-exit record
    /// reports it, and it is what makes the exit instruction-exact instead of block-exact.
    ///
    /// **The address in `T0` is rebased onto the window that matched**, because a window's host
    /// offset need not equal its guest base (the planner packs them page-aligned, so the second
    /// window is usually somewhere else entirely). That rebase is the difference between "inlined"
    /// and "reads the wrong bytes", and it is why the guard cannot be a plain OR of compares when
    /// the windows are not identity-mapped.
    ///
    /// Two shapes:
    ///
    /// * every window identity-mapped (`host_offset == guest_base`) — a branchless chain of
    ///   OR-ed `(addr - base) <= len - width - extra` compares, then one `if` for the miss;
    /// * otherwise — one `if` per window that rebases `T0` and leaves for the access, then the miss
    ///   path. More branches, but only the windows that can actually match are emitted, which for a
    ///   real host is one or two.
    ///
    /// The effective address must be in `T0`; `T0` comes back rebased onto the window that matched,
    /// and `T3`/`T4` are clobbered. `T1` is **not** touched, which is what lets a caller keep a
    /// writeback value there across two guards (see [`Emitter::emit_load_double`]).
    fn guard_access(
        &mut self,
        f: &mut Function,
        size: MemSize,
        extra: u32,
        write: bool,
        pc: u32,
    ) -> Result<(), Unsupported> {
        // An access that leaves the region mid-way has to hand the host the CPSR the interpreter
        // would leave, so whatever is still only in the deferred tuple goes out first. Emits
        // nothing when the block has no pending write at this point, which is the common case.
        self.materialize_simd(f);
        self.materialize(f, F_ALL);

        let width = size.bytes();
        // Which windows could serve this access at all is decided at compile time: a read-only
        // window costs nothing on a load, and a window too small for this width is skipped.
        let mut candidates: Vec<(WasmWindow, u32)> = Vec::new();
        for window in self.layout.declared() {
            if write && !window.writable {
                continue;
            }
            let need = width + extra;
            if window.len < need {
                continue;
            }
            let limit = window.len - need;
            candidates.push((window, limit));
        }
        if candidates.is_empty() {
            // No window can serve this access in any run — a store against read-only windows, or an
            // address space with no windows at all. The access is a side exit by construction:
            // emit it as one, unconditionally, rather than refusing the block. Refusing would put
            // the interpreter in charge, and the interpreter would complete the store behind the
            // host's back, which is precisely what a watchpointed window must not allow.
            self.side_exit_unconditional(f, size, extra, write, pc);
            return Ok(());
        }

        if candidates
            .iter()
            .all(|(window, _)| window.host_offset == window.guest_base)
        {
            // Identity-mapped: the address needs no rebase, so the hit test folds into one boolean.
            for (emitted, (window, limit)) in candidates.iter().enumerate() {
                f.instruction(&Instruction::LocalGet(T0));
                f.instruction(&Instruction::I32Const(window.guest_base as i32));
                f.instruction(&Instruction::I32Sub);
                f.instruction(&Instruction::LocalSet(T3));
                f.instruction(&Instruction::LocalGet(T3));
                f.instruction(&Instruction::I32Const(*limit as i32));
                f.instruction(&Instruction::I32LeU);
                if emitted == 0 {
                    f.instruction(&Instruction::LocalSet(T4));
                } else {
                    f.instruction(&Instruction::LocalGet(T4));
                    f.instruction(&Instruction::I32Or);
                    f.instruction(&Instruction::LocalSet(T4));
                }
            }
            f.instruction(&Instruction::LocalGet(T4));
            f.instruction(&Instruction::I32Eqz);
            f.instruction(&Instruction::If(BlockType::Empty));
            self.nesting += 1;
            self.side_exit_record(f, size, extra, write, pc);
            f.instruction(&Instruction::Br(self.nesting + 1));
            self.nesting -= 1;
            f.instruction(&Instruction::End);
            return Ok(());
        }

        // Paged windows: try each, and let the winner rebase `T0` and leave for the access.
        f.instruction(&Instruction::Block(BlockType::Empty)); // WINDOWS
        self.nesting += 1;
        for (window, limit) in &candidates {
            f.instruction(&Instruction::LocalGet(T0));
            f.instruction(&Instruction::I32Const(window.guest_base as i32));
            f.instruction(&Instruction::I32Sub);
            f.instruction(&Instruction::LocalSet(T3));
            f.instruction(&Instruction::LocalGet(T3));
            f.instruction(&Instruction::I32Const(*limit as i32));
            f.instruction(&Instruction::I32LeU);
            f.instruction(&Instruction::If(BlockType::Empty));
            // Depth 1 is WINDOWS: this leaves both the `if` and the enclosing block, so the access
            // that follows the `End` below runs with a rebased address.
            //
            // `T3` is already relative to the window (`T0 - guest_base`), so the linear address is
            // `T3 + host_offset` — **not** `T0 + (host_offset - guest_base)`, which is the same
            // number only when the window is identity-mapped.
            f.instruction(&Instruction::LocalGet(T3));
            f.instruction(&Instruction::I32Const(window.host_offset as i32));
            f.instruction(&Instruction::I32Add);
            f.instruction(&Instruction::LocalSet(T0));
            f.instruction(&Instruction::Br(1));
            f.instruction(&Instruction::End);
        }
        // Nothing matched.
        self.side_exit_record(f, size, extra, write, pc);
        f.instruction(&Instruction::Br(self.nesting + 1));
        self.nesting -= 1;
        f.instruction(&Instruction::End);
        Ok(())
    }

    /// The cold half of a side exit: write the record, park the instruction's PC in `XP`, and let
    /// the caller branch to the block's shared handler.
    /// Leaves the region at `pc` with a side-exit record, without consulting any window.
    ///
    /// For accesses that are a side exit by construction: no declared window could ever serve them
    /// (a store against read-only windows, an address space with none), or the address is a
    /// translation-time constant that no window covers. Refusing the block instead would put the
    /// interpreter in charge, and the interpreter would complete the access behind the host's
    /// back — which is exactly what a watchpointed page must not allow.
    ///
    /// The deferred flag tuple goes out first: the host is owed the `CPSR` the instructions before
    /// this one leave behind, not the one from before the block.
    fn side_exit_unconditional(
        &mut self,
        f: &mut Function,
        size: MemSize,
        extra: u32,
        write: bool,
        pc: u32,
    ) {
        self.materialize_simd(f);
        self.materialize(f, F_ALL);
        // No `if` wraps this exit, so the branch depth is the body's own `nesting` plus the two
        // wrapper scopes to the shared handler. (Adding one here as the guarded path does puts
        // the branch inside the enclosing arm block instead: in a multi-block region that can
        // land on the next block and execute past an access that had already side-exited.)
        self.side_exit_record(f, size, extra, write, pc);
        f.instruction(&Instruction::Br(self.nesting + 1));
    }

    fn side_exit_record(&self, f: &mut Function, size: MemSize, extra: u32, write: bool, pc: u32) {
        f.instruction(&Instruction::I32Const(self.layout.exit_pc_addr() as i32));
        f.instruction(&Instruction::I32Const(pc as i32));
        f.instruction(&Instruction::I32Store(memarg(2)));
        f.instruction(&Instruction::I32Const(self.layout.exit_addr_addr() as i32));
        f.instruction(&Instruction::LocalGet(T0));
        if extra != 0 {
            // `emit_address` folds a static offset into the memory argument, so T0 holds the base:
            // the record owes the host the address the access actually touched.
            f.instruction(&Instruction::I32Const(extra as i32));
            f.instruction(&Instruction::I32Add);
        }
        f.instruction(&Instruction::I32Store(memarg(2)));
        f.instruction(&Instruction::I32Const(self.layout.exit_info_addr() as i32));
        f.instruction(&Instruction::I32Const(
            exit_info(width_code(size), write, false) as i32,
        ));
        f.instruction(&Instruction::I32Store(memarg(2)));
        f.instruction(&Instruction::I32Const(self.layout.status_addr() as i32));
        f.instruction(&Instruction::I32Const(STATUS_SIDE_EXIT as i32));
        f.instruction(&Instruction::I32Store(memarg(2)));
        f.instruction(&Instruction::I32Const(pc as i32));
        f.instruction(&Instruction::LocalSet(XP));
    }

    // -----------------------------------------------------------------------------------------
    // The shapes that are not about a single inlined access. They are methods rather than inline
    // arms because each has an *order* to get right — which register is read before which write,
    // and where a flag write lands — and that order is the whole correctness argument.
    // -----------------------------------------------------------------------------------------

    /// Adds a static offset that [`emit_address`] left out of `T0` back into it.
    ///
    /// A single access can keep that offset in the memory argument; the double accesses cannot,
    /// because they have to reason about a *range* of addresses, and the guard has to see the
    /// address the access will really touch.
    fn fold_static_offset(&self, f: &mut Function, extra: u32) {
        if extra == 0 {
            return;
        }
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::I32Const(extra as i32));
        f.instruction(&Instruction::I32Add);
        f.instruction(&Instruction::LocalSet(T0));
    }

    /// `UMULL`/`UMULLS`/`SMULL`/`SMULLS`/`UMLAL`/`SMLAL`: a full 64-bit product into `lo`/`hi`.
    #[allow(clippy::too_many_arguments)]
    fn emit_multiply_long(
        &mut self,
        f: &mut Function,
        lo: u8,
        hi: u8,
        a: u8,
        b: u8,
        signed: bool,
        accumulate: bool,
        set_flags: bool,
        need: u8,
    ) {
        let extend = if signed {
            Instruction::I64ExtendI32S
        } else {
            Instruction::I64ExtendI32U
        };
        f.instruction(&Instruction::LocalGet(u32::from(a)));
        f.instruction(&extend);
        f.instruction(&Instruction::LocalGet(u32::from(b)));
        f.instruction(&extend);
        f.instruction(&Instruction::I64Mul);
        if accumulate {
            // `((u64) RdHi << 32) | RdLo`, added to the product's bits. The addition is on the same
            // two's-complement pattern either way, which is why a signed product accumulates into
            // an unsigned accumulator without a separate path.
            f.instruction(&Instruction::LocalGet(u32::from(hi)));
            f.instruction(&Instruction::I64ExtendI32U);
            f.instruction(&Instruction::I64Const(32));
            f.instruction(&Instruction::I64Shl);
            f.instruction(&Instruction::LocalGet(u32::from(lo)));
            f.instruction(&Instruction::I64ExtendI32U);
            f.instruction(&Instruction::I64Or);
            f.instruction(&Instruction::I64Add);
        }
        f.instruction(&Instruction::LocalSet(SQ));
        // RdLo then RdHi, the interpreter's order: a host replaying the instruction through `step`
        // would see that order if the pair aliased.
        f.instruction(&Instruction::LocalGet(SQ));
        f.instruction(&Instruction::I32WrapI64);
        f.instruction(&Instruction::LocalSet(u32::from(lo)));
        f.instruction(&Instruction::LocalGet(SQ));
        f.instruction(&Instruction::I64Const(32));
        f.instruction(&Instruction::I64ShrU);
        f.instruction(&Instruction::I32WrapI64);
        f.instruction(&Instruction::LocalSet(u32::from(hi)));
        if !set_flags {
            return;
        }
        // N is bit 31 of RdHi and Z is "both halves are zero", so neither can come out of the
        // 32-bit `merge_flags` the rest of the emitter uses. The write goes into the CPSR directly,
        // and the deferred tuple is emptied first: it describes an *older* instruction and would
        // otherwise be merged over this one at the next exit.
        self.materialize(f, F_ALL);
        self.pending = None;
        let bits = cpsr_bits(need) & (Cpsr::N | Cpsr::Z);
        if bits == 0 {
            return;
        }
        f.instruction(&Instruction::LocalGet(CPSR));
        f.instruction(&Instruction::I32Const(!bits as i32));
        f.instruction(&Instruction::I32And);
        if bits & Cpsr::N != 0 {
            f.instruction(&Instruction::LocalGet(u32::from(hi)));
            f.instruction(&Instruction::I32Const(Cpsr::N as i32));
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::I32Or);
        }
        if bits & Cpsr::Z != 0 {
            f.instruction(&Instruction::LocalGet(u32::from(lo)));
            f.instruction(&Instruction::LocalGet(u32::from(hi)));
            f.instruction(&Instruction::I32Or);
            f.instruction(&Instruction::I32Eqz);
            f.instruction(&Instruction::I32Const(30));
            f.instruction(&Instruction::I32Shl);
            f.instruction(&Instruction::I32Or);
        }
        f.instruction(&Instruction::LocalSet(CPSR));
    }

    /// Puts the sign-extended `high`/`low` half of `reg` into `dest`.
    fn emit_signed_half(f: &mut Function, reg: u8, high: bool, dest: u32) {
        f.instruction(&Instruction::LocalGet(u32::from(reg)));
        f.instruction(&Instruction::I32Const(16));
        if high {
            f.instruction(&Instruction::I32ShrS);
        } else {
            f.instruction(&Instruction::I32Shl);
            f.instruction(&Instruction::I32Const(16));
            f.instruction(&Instruction::I32ShrS);
        }
        f.instruction(&Instruction::LocalSet(dest));
    }

    /// Sets `CPSR.Q` when `base + product` overflows `i32`.
    ///
    /// This is how `SMLAxy`/`SMLAWy` report a saturating accumulation: the product is at most 30
    /// bits, so the addition is the only place an overflow can come from. Q is not part of NZCV and
    /// never goes through the deferred tuple, so writing it here cannot disturb a later read.
    fn emit_q_on_add_overflow(f: &mut Function, base: u32, product: u32, result: u32) {
        f.instruction(&Instruction::LocalGet(base));
        f.instruction(&Instruction::LocalGet(result));
        f.instruction(&Instruction::I32Xor);
        f.instruction(&Instruction::LocalGet(product));
        f.instruction(&Instruction::LocalGet(result));
        f.instruction(&Instruction::I32Xor);
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::I32Const(31));
        f.instruction(&Instruction::I32ShrS);
        // All ones when it overflowed, zero otherwise; masking with the Q bit's position turns that
        // straight into "set Q", so there is no branch here.
        f.instruction(&Instruction::I32Const(Cpsr::Q as i32));
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::LocalGet(CPSR));
        f.instruction(&Instruction::I32Or);
        f.instruction(&Instruction::LocalSet(CPSR));
    }

    /// `SMLAxy`/`SMULxy`/`SMLALxy`: a 16-bit by 16-bit product, added to a 32-bit addend or to a
    /// 64-bit accumulator pair.
    #[allow(clippy::too_many_arguments)]
    fn emit_multiply_half(
        &mut self,
        f: &mut Function,
        dst: u8,
        addend: Option<u8>,
        a: u8,
        b: u8,
        a_high: bool,
        b_high: bool,
        long: bool,
        set_flags: bool,
        need: u8,
    ) {
        Self::emit_signed_half(f, a, a_high, T5);
        Self::emit_signed_half(f, b, b_high, T6);
        f.instruction(&Instruction::LocalGet(T5));
        f.instruction(&Instruction::LocalGet(T6));
        f.instruction(&Instruction::I32Mul);
        f.instruction(&Instruction::LocalSet(T5)); // the product, at most 30 bits wide
        if long {
            f.instruction(&Instruction::LocalGet(u32::from(dst + 1)));
            f.instruction(&Instruction::I64ExtendI32U);
            f.instruction(&Instruction::I64Const(32));
            f.instruction(&Instruction::I64Shl);
            f.instruction(&Instruction::LocalGet(u32::from(dst)));
            f.instruction(&Instruction::I64ExtendI32U);
            f.instruction(&Instruction::I64Or);
            f.instruction(&Instruction::LocalGet(T5));
            f.instruction(&Instruction::I64ExtendI32S);
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::LocalSet(SQ));
            f.instruction(&Instruction::LocalGet(SQ));
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::LocalSet(u32::from(dst)));
            f.instruction(&Instruction::LocalGet(SQ));
            f.instruction(&Instruction::I64Const(32));
            f.instruction(&Instruction::I64ShrU);
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::LocalSet(u32::from(dst + 1)));
            // The long form sets no flags at all (the interpreter's `if long` branch never touches
            // the CPSR), so there is nothing left to do.
            return;
        }
        // The addend is read twice — once to add, once to test the overflow — and `dst` is written
        // only after both, so an aliasing `Ra == Rd` still sees the value from before the
        // instruction.
        match addend {
            Some(acc) => f.instruction(&Instruction::LocalGet(u32::from(acc))),
            None => f.instruction(&Instruction::I32Const(0)),
        };
        f.instruction(&Instruction::LocalGet(T5));
        f.instruction(&Instruction::I32Add);
        f.instruction(&Instruction::LocalSet(T7));
        if let Some(acc) = addend {
            Self::emit_q_on_add_overflow(f, u32::from(acc), T5, T7);
        }
        if set_flags {
            self.materialize(f, F_ALL);
            self.pending = None;
            merge_flags(f, T7, None, None, cpsr_bits(need) & (Cpsr::N | Cpsr::Z));
        }
        f.instruction(&Instruction::LocalGet(T7));
        f.instruction(&Instruction::LocalSet(u32::from(dst)));
    }

    /// `SMLAWy`/`SMULWy`: the top 32 bits of `Rn * Rm.y`, added to a 32-bit addend.
    #[allow(clippy::too_many_arguments)]
    fn emit_multiply_word_half(
        &mut self,
        f: &mut Function,
        dst: u8,
        addend: Option<u8>,
        a: u8,
        b: u8,
        b_high: bool,
        set_flags: bool,
        need: u8,
    ) {
        f.instruction(&Instruction::LocalGet(u32::from(a)));
        f.instruction(&Instruction::I64ExtendI32S);
        Self::emit_signed_half(f, b, b_high, T6);
        f.instruction(&Instruction::LocalGet(T6));
        f.instruction(&Instruction::I64ExtendI32S);
        f.instruction(&Instruction::I64Mul);
        // The shift happens in 64 bits, before the truncation: shifting the wrapped 32-bit product
        // would drop the bits the ARM semantics ask for.
        f.instruction(&Instruction::I64Const(16));
        f.instruction(&Instruction::I64ShrS);
        f.instruction(&Instruction::I32WrapI64);
        f.instruction(&Instruction::LocalSet(T5));
        match addend {
            Some(acc) => f.instruction(&Instruction::LocalGet(u32::from(acc))),
            None => f.instruction(&Instruction::I32Const(0)),
        };
        f.instruction(&Instruction::LocalGet(T5));
        f.instruction(&Instruction::I32Add);
        f.instruction(&Instruction::LocalSet(T7));
        if let Some(acc) = addend {
            Self::emit_q_on_add_overflow(f, u32::from(acc), T5, T7);
        }
        if set_flags {
            self.materialize(f, F_ALL);
            self.pending = None;
            merge_flags(f, T7, None, None, cpsr_bits(need) & (Cpsr::N | Cpsr::Z));
        }
        f.instruction(&Instruction::LocalGet(T7));
        f.instruction(&Instruction::LocalSet(u32::from(dst)));
    }

    /// `QADD`/`QSUB`/`QDADD`/`QDSUB`: signed saturating arithmetic, setting Q on any saturation.
    fn emit_saturating(&mut self, f: &mut Function, op: SatOp, dst: u8, a: u8, b: u8) {
        // Rn first, Rm second: the IR calls them `a` and `b`, and the executor's `Rd = Rm ± Rn`
        // means `b` is the one that keeps its sign on saturation.
        f.instruction(&Instruction::LocalGet(u32::from(a)));
        f.instruction(&Instruction::LocalSet(T5)); // Rn
        f.instruction(&Instruction::LocalGet(u32::from(b)));
        f.instruction(&Instruction::LocalSet(T6)); // Rm
        f.instruction(&Instruction::I32Const(0));
        f.instruction(&Instruction::LocalSet(T2)); // Q accumulator: zero or all ones
        match op {
            SatOp::Add => Self::emit_saturated(f, true, T6, T5, T7),
            SatOp::Sub => Self::emit_saturated(f, false, T6, T5, T7),
            // `QDADD` is `sat(Rm + sat(2 * Rn))`: the doubling saturates on its own, and either
            // step can raise Q.
            SatOp::DoubleAdd => {
                Self::emit_saturated(f, true, T5, T5, T4);
                Self::emit_saturated(f, true, T6, T4, T7);
            }
            SatOp::DoubleSub => {
                Self::emit_saturated(f, true, T5, T5, T4);
                Self::emit_saturated(f, false, T6, T4, T7);
            }
        }
        f.instruction(&Instruction::LocalGet(T7));
        f.instruction(&Instruction::LocalSet(u32::from(dst)));
        f.instruction(&Instruction::LocalGet(T2));
        f.instruction(&Instruction::I32Const(Cpsr::Q as i32));
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::LocalGet(CPSR));
        f.instruction(&Instruction::I32Or);
        f.instruction(&Instruction::LocalSet(CPSR));
    }

    /// `out = x ± y` with saturation, and "it overflowed" (zero or all ones) OR-ed into `T2`.
    ///
    /// `x`, `y` and `out` are local indices, and `out` must differ from both.
    fn emit_saturated(f: &mut Function, add: bool, x: u32, y: u32, out: u32) {
        f.instruction(&Instruction::LocalGet(x));
        f.instruction(&Instruction::LocalGet(y));
        f.instruction(&if add {
            Instruction::I32Add
        } else {
            Instruction::I32Sub
        });
        f.instruction(&Instruction::LocalSet(T1)); // the wrapped result
        // Overflow means the operands' signs agree with each other and disagree with the result's.
        // A subtraction compares the subtrahend against the minuend, not against the result.
        if add {
            f.instruction(&Instruction::LocalGet(x));
            f.instruction(&Instruction::LocalGet(T1));
            f.instruction(&Instruction::I32Xor);
            f.instruction(&Instruction::LocalGet(y));
            f.instruction(&Instruction::LocalGet(T1));
            f.instruction(&Instruction::I32Xor);
        } else {
            f.instruction(&Instruction::LocalGet(x));
            f.instruction(&Instruction::LocalGet(y));
            f.instruction(&Instruction::I32Xor);
            f.instruction(&Instruction::LocalGet(x));
            f.instruction(&Instruction::LocalGet(T1));
            f.instruction(&Instruction::I32Xor);
        }
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::I32Const(31));
        f.instruction(&Instruction::I32ShrS);
        f.instruction(&Instruction::LocalSet(T3)); // zero or all ones
        // The saturation value is `(x >> 31) ^ i32::MAX`: all ones for a negative `x` gives
        // `i32::MIN`, zero gives `i32::MAX`. That covers both directions of both operations,
        // including `sat_sub(0, i32::MIN)`, which saturates up rather than down.
        f.instruction(&Instruction::LocalGet(x));
        f.instruction(&Instruction::I32Const(31));
        f.instruction(&Instruction::I32ShrS);
        f.instruction(&Instruction::I32Const(0x7fff_ffff));
        f.instruction(&Instruction::I32Xor);
        f.instruction(&Instruction::LocalGet(T1));
        f.instruction(&Instruction::LocalGet(T3));
        f.instruction(&Instruction::Select);
        f.instruction(&Instruction::LocalSet(out));
        f.instruction(&Instruction::LocalGet(T2));
        f.instruction(&Instruction::LocalGet(T3));
        f.instruction(&Instruction::I32Or);
        f.instruction(&Instruction::LocalSet(T2));
    }

    /// `SWP`/`SWPB`: read, write, and hand the old value to `dst`.
    fn emit_swap(
        &mut self,
        f: &mut Function,
        dst: u8,
        src: u8,
        address: Address,
        byte: bool,
        pc: u32,
    ) -> Result<(), Unsupported> {
        let size = if byte { MemSize::U8 } else { MemSize::U32 };
        // `SWP` has no writeback, and its own address operand is the bare base register.
        let extra = emit_address(f, address, true, false)?;
        self.fold_static_offset(f, extra);
        // One guard covers both halves: same address, same width, so an inlined read means an
        // inlined write. A read-only window refuses here, which is exactly what keeps a
        // watchpointed page out of reach of the store.
        self.guard_access(f, size, 0, true, pc)?;
        let (load, store) = if byte {
            (
                Instruction::I32Load8U(memarg(0)),
                Instruction::I32Store8(memarg(0)),
            )
        } else {
            (
                Instruction::I32Load(memarg(2)),
                Instruction::I32Store(memarg(2)),
            )
        };
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&load);
        f.instruction(&Instruction::LocalSet(T5)); // the value that was there
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::LocalGet(u32::from(src)));
        f.instruction(&store);
        // The store happens before `dst` is written, which is the interpreter's order: an
        // `swp r0, r0, [r1]` leaves memory holding the old r0 and r0 holding the old memory word.
        f.instruction(&Instruction::LocalGet(T5));
        f.instruction(&Instruction::LocalSet(u32::from(dst)));
        Ok(())
    }

    /// `LDRD`: two consecutive words into `rt` and `rt + 1`.
    fn emit_load_double(
        &mut self,
        f: &mut Function,
        rt: u8,
        address: Address,
        pre_index: bool,
        writeback: bool,
        pc: u32,
    ) -> Result<(), Unsupported> {
        let extra = emit_address(f, address, pre_index, writeback)?;
        self.fold_static_offset(f, extra);
        // Both guards test a *guest* address, and the first one rebases `T0` onto the window it
        // matched, so the guest address is parked in `T7` before the first access and the second
        // word's address is derived from it.
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::LocalSet(T7));
        f.instruction(&Instruction::LocalGet(T7));
        f.instruction(&Instruction::I32Const(4));
        f.instruction(&Instruction::I32Add);
        f.instruction(&Instruction::LocalSet(T6));
        self.guard_access(f, MemSize::U32, 0, false, pc)?;
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::I32Load(memarg(2)));
        f.instruction(&Instruction::LocalSet(T5)); // low
        f.instruction(&Instruction::LocalGet(T6));
        f.instruction(&Instruction::LocalSet(T0));
        self.guard_access(f, MemSize::U32, 0, false, pc)?;
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::I32Load(memarg(2)));
        f.instruction(&Instruction::LocalSet(T6)); // high
        // The writeback comes **before** the pair, which is the interpreter's order: `ldrd r0, [r1]`
        // writes r1 (the base) and then overwrites it with the high word. Nothing is written until
        // both halves are known to be serviceable, so a side exit on the second word still hands the
        // host the state from *before* the instruction.
        if writeback && let Address::Register { base, .. } = address {
            f.instruction(&Instruction::LocalGet(T1));
            f.instruction(&Instruction::LocalSet(u32::from(base)));
        }
        f.instruction(&Instruction::LocalGet(T5));
        f.instruction(&Instruction::LocalSet(u32::from(rt)));
        f.instruction(&Instruction::LocalGet(T6));
        f.instruction(&Instruction::LocalSet(u32::from(rt + 1)));
        Ok(())
    }

    /// `STRD`: `rt` and `rt + 1` to two consecutive words.
    fn emit_store_double(
        &mut self,
        f: &mut Function,
        rt: u8,
        address: Address,
        pre_index: bool,
        writeback: bool,
        pc: u32,
    ) -> Result<(), Unsupported> {
        // The pair is read before the address is even computed, which is what makes `strd r0, [r0]`
        // store the old r0 and the old r1.
        f.instruction(&Instruction::LocalGet(u32::from(rt)));
        f.instruction(&Instruction::LocalSet(T5)); // low
        f.instruction(&Instruction::LocalGet(u32::from(rt + 1)));
        f.instruction(&Instruction::LocalSet(T7)); // high
        let extra = emit_address(f, address, pre_index, writeback)?;
        self.fold_static_offset(f, extra);
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::LocalSet(T6)); // the guest address
        // Both guards run before either store: a side exit has to leave memory exactly as the
        // instruction found it, because the host replays the instruction itself.
        self.guard_access(f, MemSize::U32, 0, true, pc)?;
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::LocalSet(T2)); // host address of the low word
        f.instruction(&Instruction::LocalGet(T6));
        f.instruction(&Instruction::I32Const(4));
        f.instruction(&Instruction::I32Add);
        f.instruction(&Instruction::LocalSet(T0));
        self.guard_access(f, MemSize::U32, 0, true, pc)?;
        f.instruction(&Instruction::LocalGet(T2));
        f.instruction(&Instruction::LocalGet(T5));
        f.instruction(&Instruction::I32Store(memarg(2)));
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::LocalGet(T7));
        f.instruction(&Instruction::I32Store(memarg(2)));
        if writeback && let Address::Register { base, .. } = address {
            f.instruction(&Instruction::LocalGet(T1));
            f.instruction(&Instruction::LocalSet(u32::from(base)));
        }
        Ok(())
    }

    /// `MRS`: the whole CPSR word, or the SPSR straight out of the state area.
    fn emit_read_status(&mut self, f: &mut Function, dst: u8, spsr: bool) {
        if spsr {
            // SPSR has no local: only `MRS`/`MSR` touch it, so it stays in the state area and the
            // module reaches it with one load.
            f.instruction(&Instruction::I32Const(self.layout.spsr_addr() as i32));
            f.instruction(&Instruction::I32Load(memarg(2)));
        } else {
            // Defensive: a block containing `MRS` clears `flag_read_mask` for all four bits, so
            // deferral is already off and the tuple is empty.
            self.materialize(f, F_ALL);
            self.pending = None;
            f.instruction(&Instruction::LocalGet(CPSR));
        }
        f.instruction(&Instruction::LocalSet(u32::from(dst)));
    }

    /// `MSR`: a read-modify-write of the whole PSR word with `mask` selecting the fields.
    fn emit_write_status(
        &mut self,
        f: &mut Function,
        src: Value,
        mask: u32,
        spsr: bool,
    ) -> Result<(), Unsupported> {
        // Whatever the previous instruction left in the deferred tuple belongs in the CPSR before
        // this write, which replaces fields wholesale. Clearing `pending` afterwards is what stops
        // a later exit from merging that older write back over this one.
        self.materialize(f, F_ALL);
        self.pending = None;
        emit_value_into(f, src, T0)?;
        f.instruction(&Instruction::LocalGet(T0));
        f.instruction(&Instruction::I32Const(mask as i32));
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::LocalSet(T0)); // the bits being written
        if spsr {
            f.instruction(&Instruction::I32Const(self.layout.spsr_addr() as i32));
            f.instruction(&Instruction::I32Load(memarg(2)));
            f.instruction(&Instruction::I32Const(!mask as i32));
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::LocalGet(T0));
            f.instruction(&Instruction::I32Or);
            f.instruction(&Instruction::LocalSet(T1));
            f.instruction(&Instruction::I32Const(self.layout.spsr_addr() as i32));
            f.instruction(&Instruction::LocalGet(T1));
            f.instruction(&Instruction::I32Store(memarg(2)));
        } else {
            f.instruction(&Instruction::LocalGet(CPSR));
            f.instruction(&Instruction::I32Const(!mask as i32));
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::LocalGet(T0));
            f.instruction(&Instruction::I32Or);
            f.instruction(&Instruction::LocalSet(CPSR));
        }
        Ok(())
    }
}

/// The `MemSize` to `EXIT_INFO_SLOT` width code.
const fn width_code(size: MemSize) -> u32 {
    match size {
        MemSize::U8 => 0,
        MemSize::U16 => 1,
        MemSize::U32 => 2,
    }
}

#[derive(Clone, Copy)]
struct PendingSimd {
    local: u32,
    regs: [u8; 4],
}

#[derive(Clone, Copy)]
struct SimdCopy {
    src: u8,
    dst: u8,
    regs: [u8; 4],
}

struct MemoryRun {
    len: usize,
    bases: Vec<(u8, u32)>,
    writeback: Vec<(u8, u32)>,
    simd_copy: Option<SimdCopy>,
}

/// One merged guard covers a run of accesses with a shared base register, which the emitter can
/// only express while the run lies inside a single window anchored at guest address 0. `flat_len`
/// is that window's length; `None` declines to merge and the accesses get per-access guards, which
/// is always correct and only costs a compare each.
fn analyse_memory_run(ops: &[IrOp], flat_len: Option<u32>) -> Option<MemoryRun> {
    let flat_len = flat_len?;
    let mut bases: Vec<(u8, u32, u32)> = Vec::new();
    let mut written = 0u16;
    let mut len = 0usize;
    for op in ops {
        let (dst, address, size, pre_index, writeback) = match op {
            IrOp::Load {
                dst,
                address,
                size,
                pre_index,
                writeback,
                ..
            } => (Some(*dst), address, *size, *pre_index, *writeback),
            IrOp::Store {
                address,
                size,
                pre_index,
                writeback,
                ..
            } => (None, address, *size, *pre_index, *writeback),
            _ => break,
        };
        let Address::Register { base, offset, add } = address else {
            break;
        };
        if !add || (pre_index && writeback) {
            break;
        }
        let value = match offset {
            Value::Imm(value) | Value::ImmC { value, .. } => *value,
            _ => break,
        };
        let base = *base;
        if written & (1u16 << base) != 0 || dst == Some(base) {
            break;
        }
        if let Some(dst) = dst
            && bases.iter().any(|&(other, _, _)| other == dst)
        {
            break;
        }
        let index = match bases.iter().position(|&(other, _, _)| other == base) {
            Some(index) => index,
            None => {
                bases.push((base, 0, 0));
                bases.len() - 1
            }
        };
        let effective = if pre_index {
            let Some(effective) = bases[index].1.checked_add(value) else {
                break;
            };
            effective
        } else {
            bases[index].1
        };
        let Some(end) = effective.checked_add(size.bytes()) else {
            break;
        };
        bases[index].2 = bases[index].2.max(end);
        if !pre_index && writeback {
            let Some(delta) = bases[index].1.checked_add(value) else {
                break;
            };
            bases[index].1 = delta;
        }
        if let Some(dst) = dst {
            written |= 1u16 << dst;
        }
        len += 1;
    }
    if len < 2 {
        return None;
    }
    let writeback = analyse_post_index_writeback(&ops[..len]);
    let simd_copy = analyse_simd_copy(&ops[..len]);
    let mut limits = Vec::with_capacity(bases.len());
    for (base, _, end) in bases {
        if end > flat_len {
            return None;
        }
        limits.push((base, flat_len - end));
    }
    Some(MemoryRun {
        len,
        bases: limits,
        writeback,
        simd_copy,
    })
}

fn block_has_simd_copy(block: &BasicBlock, layout: &WasmLayout) -> bool {
    let flat_len = layout.flat_merge_limit();
    (0..block.ops.len()).any(|index| {
        analyse_memory_run(&block.ops[index..], flat_len).is_some_and(|run| run.simd_copy.is_some())
    })
}

fn block_can_defer_simd_extracts(block: &BasicBlock, layout: &WasmLayout) -> bool {
    let flat_len = layout.flat_merge_limit();
    if block.ops.iter().any(|op| matches!(op, IrOp::Cond { .. })) {
        return false;
    }
    let mut found = None;
    for index in 0..block.ops.len() {
        if let Some(copy) =
            analyse_memory_run(&block.ops[index..], flat_len).and_then(|run| run.simd_copy)
            && found.replace((index, copy)).is_some()
        {
            return false;
        }
    }
    let Some((index, copy)) = found else {
        return false;
    };
    let reads_lane = |op: &IrOp| copy.regs.iter().any(|&reg| reads_reg(op, reg));
    if block.ops[..index].iter().any(reads_lane) {
        return false;
    }
    let tail = &block.ops[index + 8..];
    !tail.iter().any(|op| {
        copy.regs
            .iter()
            .any(|&reg| reads_reg(op, reg) || writes_reg(op, reg))
    })
}

fn analyse_simd_copy(ops: &[IrOp]) -> Option<SimdCopy> {
    if ops.len() < 8 {
        return None;
    }
    let mut src = None;
    let mut dst = None;
    let mut regs = [0u8; 4];
    for (index, op) in ops[..4].iter().enumerate() {
        let IrOp::Load {
            dst: loaded,
            address:
                Address::Register {
                    base,
                    offset,
                    add: true,
                },
            size: MemSize::U32,
            signed: false,
            pre_index: false,
            writeback: true,
        } = op
        else {
            return None;
        };
        if !matches!(offset, Value::Imm(4) | Value::ImmC { value: 4, .. })
            || src.is_some_and(|src| src != *base)
            || regs[..index].contains(loaded)
        {
            return None;
        }
        src = Some(*base);
        regs[index] = *loaded;
    }
    for (index, op) in ops[4..8].iter().enumerate() {
        let IrOp::Store {
            src: stored,
            address:
                Address::Register {
                    base,
                    offset,
                    add: true,
                },
            size: MemSize::U32,
            pre_index: false,
            writeback: true,
        } = op
        else {
            return None;
        };
        if !matches!(offset, Value::Imm(4) | Value::ImmC { value: 4, .. })
            || dst.is_some_and(|dst| dst != *base)
            || *stored != regs[index]
        {
            return None;
        }
        dst = Some(*base);
    }
    let src = src?;
    let dst = dst?;
    if src == dst || regs.contains(&src) || regs.contains(&dst) {
        return None;
    }
    Some(SimdCopy { src, dst, regs })
}

fn analyse_simd_copy_offset(ops: &[IrOp]) -> Option<usize> {
    (1..ops.len().saturating_sub(7)).find(|&index| analyse_simd_copy(&ops[index..]).is_some())
}

fn analyse_post_index_writeback(ops: &[IrOp]) -> Vec<(u8, u32)> {
    let mut bases: Vec<(u8, u32)> = Vec::new();
    for op in ops {
        let (address, pre_index, writeback) = match op {
            IrOp::Load {
                address,
                pre_index,
                writeback,
                ..
            } => (address, *pre_index, *writeback),
            IrOp::Store {
                address,
                pre_index,
                writeback,
                ..
            } => (address, *pre_index, *writeback),
            _ => return Vec::new(),
        };
        if pre_index || !writeback {
            return Vec::new();
        }
        let Address::Register {
            base,
            offset,
            add: true,
        } = address
        else {
            return Vec::new();
        };
        let index = match bases.iter().position(|&(other, _)| other == *base) {
            Some(index) => index,
            None => {
                bases.push((*base, 0));
                bases.len() - 1
            }
        };
        let value = match offset {
            Value::Imm(value) | Value::ImmC { value, .. } => *value,
            _ => return Vec::new(),
        };
        let Some(delta) = bases[index].1.checked_add(value) else {
            return Vec::new();
        };
        bases[index].1 = delta;
    }
    for op in ops {
        if let IrOp::Store { src, .. } = op
            && bases.iter().any(|&(base, _)| base == *src)
        {
            return Vec::new();
        }
    }
    bases
}

/// Pushes 1 when the condition holds, mirroring `executor::cond_holds`.
impl Emitter {
    fn emit_condition(&self, f: &mut Function, cond: u32) {
        let n = |f: &mut Function| self.flag_bit(f, 31, false);
        let z = |f: &mut Function| self.flag_bit(f, 30, false);
        let c = |f: &mut Function| self.flag_bit(f, 29, false);
        let v = |f: &mut Function| self.flag_bit(f, 28, false);
        let n_slim = |f: &mut Function| self.flag_bit(f, 31, self.slim_flag_bits);
        let z_slim = |f: &mut Function| self.flag_bit(f, 30, self.slim_flag_bits);
        let c_slim = |f: &mut Function| self.flag_bit(f, 29, self.slim_flag_bits);
        let v_slim = |f: &mut Function| self.flag_bit(f, 28, self.slim_flag_bits);
        let not = |f: &mut Function| {
            f.instruction(&Instruction::I32Eqz);
        };
        let and = |f: &mut Function| {
            f.instruction(&Instruction::I32And);
        };
        let or = |f: &mut Function| {
            f.instruction(&Instruction::I32Or);
        };
        let n_eq_v = |f: &mut Function| {
            n(f);
            v(f);
            f.instruction(&Instruction::I32Xor);
            f.instruction(&Instruction::I32Eqz);
        };
        match cond {
            0x0 => z_slim(f),
            0x1 => {
                z_slim(f);
                not(f);
            }
            0x2 => c_slim(f),
            0x3 => {
                c_slim(f);
                not(f);
            }
            0x4 => n_slim(f),
            0x5 => {
                n_slim(f);
                not(f);
            }
            0x6 => v_slim(f),
            0x7 => {
                v_slim(f);
                not(f);
            }
            0x8 => {
                // HI: C and not Z
                c(f);
                z(f);
                not(f);
                and(f);
            }
            0x9 => {
                // LS: not C or Z
                c(f);
                not(f);
                z(f);
                or(f);
            }
            0xA => n_eq_v(f),
            0xB => {
                n_eq_v(f);
                not(f);
            }
            0xC => {
                // GT: not Z and N == V
                z(f);
                not(f);
                n_eq_v(f);
                and(f);
            }
            0xD => {
                // LE: Z or N != V
                z(f);
                n_eq_v(f);
                not(f);
                or(f);
            }
            0xE => {
                f.instruction(&Instruction::I32Const(1));
            }
            _ => {
                f.instruction(&Instruction::I32Const(0));
            }
        }
        // Mutation hook (off by default): built with `wasm-mutation-cond`, every
        // guard and branch tests the opposite condition. The differential suite must
        // go red — that is how the guard polarity is held honest.
        if cfg!(feature = "wasm-mutation-cond") {
            f.instruction(&Instruction::I32Eqz);
        }
    }
}

fn flag_bit_cpsr(f: &mut Function, bit: u32) {
    f.instruction(&Instruction::LocalGet(CPSR));
    f.instruction(&Instruction::I32Const(bit as i32));
    f.instruction(&Instruction::I32ShrU);
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32And);
}

fn flag_bit_cpsr_slim(f: &mut Function, bit: u32) {
    f.instruction(&Instruction::LocalGet(CPSR));
    f.instruction(&Instruction::I32Const((1u32 << bit) as i32));
    f.instruction(&Instruction::I32And);
}

/// Pushes the N and Z bits of `result` that `nz` asks for — a single value, already ORed when both
/// are asked for, and nothing at all when neither is.
///
/// Skipping one of the two saves only an `i32.and`/`i32.shl` pair, but the point is that callers
/// that need `Z` alone (`cmp` + `bne`, the commonest flag use in compiled code) never touch bit 31.
fn emit_nz_bits(f: &mut Function, result: u32, nz: u32) {
    let n = nz & Cpsr::N != 0;
    let z = nz & Cpsr::Z != 0;
    if n {
        f.instruction(&Instruction::LocalGet(result));
        f.instruction(&Instruction::I32Const(0x8000_0000u32 as i32));
        f.instruction(&Instruction::I32And);
    }
    if z {
        f.instruction(&Instruction::LocalGet(result));
        f.instruction(&Instruction::I32Eqz);
        f.instruction(&Instruction::I32Const(30));
        f.instruction(&Instruction::I32Shl);
        if n {
            f.instruction(&Instruction::I32Or);
        }
    }
}

/// Writes the flags `need` names into CPSR: N/Z from `result`, C from the local `c`, V from the
/// local `v`.
///
/// `None` means "this form cannot produce that flag", and a bit that `need` does not name keeps its
/// old value — so this is still **one** read-modify-write of the CPSR word however few bits it
/// writes. Skipping the C or V computation is the entire saving: on `cmp` + `bcc` the carry is
/// genuinely needed, but on `subs` + `bne` it is three instructions of dead arithmetic.
fn merge_flags(f: &mut Function, result: u32, c: Option<u32>, v: Option<u32>, need: u32) {
    let nz = need & (Cpsr::N | Cpsr::Z);
    let mut written = nz;
    if c.is_some() {
        written |= Cpsr::C;
    }
    if v.is_some() {
        written |= Cpsr::V;
    }
    if written == 0 {
        return;
    }
    f.instruction(&Instruction::LocalGet(CPSR));
    f.instruction(&Instruction::I32Const(!written as i32));
    f.instruction(&Instruction::I32And);
    if nz != 0 {
        emit_nz_bits(f, result, nz);
        f.instruction(&Instruction::I32Or);
    }
    if let Some(c) = c {
        f.instruction(&Instruction::LocalGet(c));
        f.instruction(&Instruction::I32Const(29));
        f.instruction(&Instruction::I32Shl);
        f.instruction(&Instruction::I32Or);
    }
    if let Some(v) = v {
        f.instruction(&Instruction::LocalGet(v));
        f.instruction(&Instruction::I32Const(28));
        f.instruction(&Instruction::I32Shl);
        f.instruction(&Instruction::I32Or);
    }
    f.instruction(&Instruction::LocalSet(CPSR));
}
/// Computes `v` into `dest`.
fn emit_value_into(f: &mut Function, v: Value, dest: u32) -> Result<(), Unsupported> {
    match v {
        Value::Reg(r) => {
            f.instruction(&Instruction::LocalGet(u32::from(r)));
            f.instruction(&Instruction::LocalSet(dest));
        }
        Value::Imm(v) | Value::ImmC { value: v, .. } => {
            f.instruction(&Instruction::I32Const(v as i32));
            f.instruction(&Instruction::LocalSet(dest));
        }
        Value::Shifted { reg, shift, by } => {
            f.instruction(&Instruction::LocalGet(u32::from(reg)));
            f.instruction(&Instruction::LocalSet(T7));
            match by {
                Shifter::Imm(amount) => emit_shift_imm(f, shift, amount, dest),
                Shifter::Reg(rs) => emit_shift_reg(f, shift, rs, dest)?,
            }
        }
    }
    Ok(())
}

/// Shifts `T7` by an immediate amount into `dest`.
fn emit_shift_imm(f: &mut Function, shift: ShiftType, amount: u8, dest: u32) {
    let amount = u32::from(amount);
    match shift {
        ShiftType::Lsl => {
            if amount == 0 {
                f.instruction(&Instruction::LocalGet(T7));
            } else if amount >= 32 {
                // A full left shift clears the word (wasm would mask the count).
                f.instruction(&Instruction::I32Const(0));
            } else {
                f.instruction(&Instruction::LocalGet(T7));
                f.instruction(&Instruction::I32Const(amount as i32));
                f.instruction(&Instruction::I32Shl);
            }
        }
        ShiftType::Lsr => {
            // LSR #32 (encoded as amount 0 in the instruction) clears the word.
            if amount >= 32 {
                f.instruction(&Instruction::I32Const(0));
            } else {
                f.instruction(&Instruction::LocalGet(T7));
                f.instruction(&Instruction::I32Const(amount as i32));
                f.instruction(&Instruction::I32ShrU);
            }
        }
        ShiftType::Asr => {
            f.instruction(&Instruction::LocalGet(T7));
            f.instruction(&Instruction::I32Const(
                if amount >= 32 { 31 } else { amount } as i32,
            ));
            f.instruction(&Instruction::I32ShrS);
        }
        ShiftType::Ror => {
            if amount == 0 {
                f.instruction(&Instruction::LocalGet(T7));
            } else {
                f.instruction(&Instruction::LocalGet(T7));
                f.instruction(&Instruction::I32Const(amount as i32));
                f.instruction(&Instruction::I32ShrU);
                f.instruction(&Instruction::LocalGet(T7));
                f.instruction(&Instruction::I32Const((32 - amount) as i32));
                f.instruction(&Instruction::I32Shl);
                f.instruction(&Instruction::I32Or);
            }
        }
        ShiftType::Rrx => {
            f.instruction(&Instruction::LocalGet(CPSR));
            f.instruction(&Instruction::I32Const(29));
            f.instruction(&Instruction::I32ShrU);
            f.instruction(&Instruction::I32Const(1));
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::I32Const(31));
            f.instruction(&Instruction::I32Shl);
            f.instruction(&Instruction::LocalGet(T7));
            f.instruction(&Instruction::I32Const(1));
            f.instruction(&Instruction::I32ShrU);
            f.instruction(&Instruction::I32Or);
        }
    }
    f.instruction(&Instruction::LocalSet(dest));
}

/// Shifts `T7` by the register `rs`, masking the amount the way ARM does.
fn emit_shift_reg(
    f: &mut Function,
    shift: ShiftType,
    rs: u8,
    dest: u32,
) -> Result<(), Unsupported> {
    if !matches!(shift, ShiftType::Lsl | ShiftType::Lsr | ShiftType::Asr) {
        return Err(Unsupported("register-specified rotate"));
    }
    f.instruction(&Instruction::LocalGet(u32::from(rs)));
    f.instruction(&Instruction::I32Const(0xFF));
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::LocalSet(T6));

    f.instruction(&Instruction::LocalGet(T6));
    f.instruction(&Instruction::I32Const(32));
    f.instruction(&Instruction::I32GeU);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I32)));
    match shift {
        ShiftType::Asr => {
            f.instruction(&Instruction::LocalGet(T7));
            f.instruction(&Instruction::I32Const(31));
            f.instruction(&Instruction::I32ShrS);
        }
        _ => {
            f.instruction(&Instruction::I32Const(0));
        }
    }
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(T7));
    f.instruction(&Instruction::LocalGet(T6));
    f.instruction(&match shift {
        ShiftType::Lsl => Instruction::I32Shl,
        ShiftType::Lsr => Instruction::I32ShrU,
        _ => Instruction::I32ShrS,
    });
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalSet(dest));
    Ok(())
}

/// `a + b` with exact ARM flags: result into `T2`, carry into `T3`, overflow
/// into `T4`. Two bit tricks instead of a 64-bit sum — carry-out is `res < a`
/// (unsigned), overflow is `(~(a^b) & (a^res)) >> 31`.
///
/// Only the flags `need` names are computed; the result always is, because every arithmetic form
/// writes it to a register or is a test that computes it for the flags anyway.
fn add_flags(f: &mut Function, a: u32, b: u32, need: u32) {
    f.instruction(&Instruction::LocalGet(a));
    f.instruction(&Instruction::LocalGet(b));
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalSet(T2));

    if need & Cpsr::C != 0 {
        f.instruction(&Instruction::LocalGet(T2));
        f.instruction(&Instruction::LocalGet(a));
        f.instruction(&Instruction::I32LtU);
        f.instruction(&Instruction::LocalSet(T3));
    }

    if need & Cpsr::V != 0 {
        f.instruction(&Instruction::LocalGet(a));
        f.instruction(&Instruction::LocalGet(b));
        f.instruction(&Instruction::I32Xor);
        f.instruction(&Instruction::I32Const(-1));
        f.instruction(&Instruction::I32Xor);
        f.instruction(&Instruction::LocalGet(a));
        f.instruction(&Instruction::LocalGet(T2));
        f.instruction(&Instruction::I32Xor);
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::I32Const(31));
        f.instruction(&Instruction::I32ShrU);
        f.instruction(&Instruction::LocalSet(T4));
    }
}

/// `a - b` with exact ARM flags: result into `T2`, carry (no borrow) into `T3`,
/// overflow into `T4`.
fn sub_flags(f: &mut Function, a: u32, b: u32, need: u32) {
    f.instruction(&Instruction::LocalGet(a));
    f.instruction(&Instruction::LocalGet(b));
    f.instruction(&Instruction::I32Sub);
    f.instruction(&Instruction::LocalSet(T2));

    if need & Cpsr::C != 0 {
        f.instruction(&Instruction::LocalGet(a));
        f.instruction(&Instruction::LocalGet(b));
        f.instruction(&Instruction::I32GeU);
        f.instruction(&Instruction::LocalSet(T3));
    }

    if need & Cpsr::V != 0 {
        f.instruction(&Instruction::LocalGet(a));
        f.instruction(&Instruction::LocalGet(b));
        f.instruction(&Instruction::I32Xor);
        f.instruction(&Instruction::LocalGet(a));
        f.instruction(&Instruction::LocalGet(T2));
        f.instruction(&Instruction::I32Xor);
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::I32Const(31));
        f.instruction(&Instruction::I32ShrU);
        f.instruction(&Instruction::LocalSet(T4));
    }
}

/// Computes `a + b + cin` exactly: result into `T2`, carry into `T3`, overflow
/// into `T4` (each 0 or 1). A 64-bit signed sum makes overflow exact for every
/// carry-in value.
fn add_with_carry(f: &mut Function, a: u32, b: u32, carry_in: Option<u32>, need: u32) {
    f.instruction(&Instruction::LocalGet(a));
    f.instruction(&Instruction::LocalGet(b));
    f.instruction(&Instruction::I32Add);
    if let Some(cin) = carry_in {
        f.instruction(&Instruction::LocalGet(cin));
        f.instruction(&Instruction::I32Add);
    }
    f.instruction(&Instruction::LocalSet(T2));

    if need & Cpsr::C != 0 {
        // carry = ((a & b) | ((a | b) & !result)) >> 31
        f.instruction(&Instruction::LocalGet(a));
        f.instruction(&Instruction::LocalGet(b));
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::LocalGet(a));
        f.instruction(&Instruction::LocalGet(b));
        f.instruction(&Instruction::I32Or);
        f.instruction(&Instruction::LocalGet(T2));
        f.instruction(&Instruction::I32Const(-1));
        f.instruction(&Instruction::I32Xor);
        f.instruction(&Instruction::I32And);
        f.instruction(&Instruction::I32Or);
        f.instruction(&Instruction::I32Const(31));
        f.instruction(&Instruction::I32ShrU);
        f.instruction(&Instruction::LocalSet(T3));
    }

    if need & Cpsr::V != 0 {
        // overflow = (sext(a) + sext(b) + cin) != sext(result)
        f.instruction(&Instruction::LocalGet(a));
        f.instruction(&Instruction::I64ExtendI32S);
        f.instruction(&Instruction::LocalGet(b));
        f.instruction(&Instruction::I64ExtendI32S);
        f.instruction(&Instruction::I64Add);
        if let Some(cin) = carry_in {
            f.instruction(&Instruction::LocalGet(cin));
            f.instruction(&Instruction::I64ExtendI32U);
            f.instruction(&Instruction::I64Add);
        }
        f.instruction(&Instruction::LocalSet(SQ));
        f.instruction(&Instruction::LocalGet(SQ));
        f.instruction(&Instruction::LocalGet(T2));
        f.instruction(&Instruction::I64ExtendI32S);
        f.instruction(&Instruction::I64Ne);
        f.instruction(&Instruction::LocalSet(T4));
    }
}

/// Copies the CPSR's C into `dest`, for the forms that take a carry-in.
fn carry_bit_of_cpsr(f: &mut Function, dest: u32) {
    f.instruction(&Instruction::LocalGet(CPSR));
    f.instruction(&Instruction::I32Const(29));
    f.instruction(&Instruction::I32ShrU);
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::LocalSet(dest));
}

/// Puts the shifter's carry for `v` into `dest`; `false` means "no shifter,
/// the old C applies".
fn shifter_carry(f: &mut Function, v: Value, dest: u32) -> Result<bool, Unsupported> {
    match v {
        Value::ImmC { carry, .. } => {
            f.instruction(&Instruction::I32Const(carry as i32));
            f.instruction(&Instruction::LocalSet(dest));
            Ok(true)
        }
        Value::Shifted {
            reg,
            shift,
            by: Shifter::Imm(amount),
        } => {
            let amount = u32::from(amount);
            // ROR takes its carry from bit 31 of the *rotated* value, not the source.
            if matches!(shift, ShiftType::Ror) && amount != 0 {
                f.instruction(&Instruction::LocalGet(u32::from(reg)));
                f.instruction(&Instruction::I32Const(amount as i32));
                f.instruction(&Instruction::I32ShrU);
                f.instruction(&Instruction::LocalGet(u32::from(reg)));
                f.instruction(&Instruction::I32Const((32 - amount) as i32));
                f.instruction(&Instruction::I32Shl);
                f.instruction(&Instruction::I32Or);
                f.instruction(&Instruction::I32Const(31));
                f.instruction(&Instruction::I32ShrU);
                f.instruction(&Instruction::LocalSet(dest));
                return Ok(true);
            }
            let bit = match shift {
                ShiftType::Rrx => Some(0),
                ShiftType::Lsl if amount == 0 => None,
                ShiftType::Lsl => Some(32 - amount),
                ShiftType::Lsr | ShiftType::Asr if amount == 0 => None,
                ShiftType::Lsr | ShiftType::Asr => Some(if amount >= 32 { 31 } else { amount - 1 }),
                ShiftType::Ror if amount == 0 => None,
                ShiftType::Ror => Some(31),
            };
            match bit {
                None => carry_bit_of_cpsr(f, dest),
                Some(bit) => {
                    f.instruction(&Instruction::LocalGet(u32::from(reg)));
                    f.instruction(&Instruction::I32Const(bit as i32));
                    f.instruction(&Instruction::I32ShrU);
                    f.instruction(&Instruction::I32Const(1));
                    f.instruction(&Instruction::I32And);
                    f.instruction(&Instruction::LocalSet(dest));
                }
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Whether a block's flag writes may stay in the tuple until something reads them.
///
/// Direct CPSR consumers (`adc`/`sbc`/`rsc`, `rrx`, register-specified shifts, `mrs`) disqualify
/// the block. A `Cond` guard itself may read the tuple, but its region must leave flags untouched:
/// otherwise the static pending state would describe only the taken path. Branch conditions may
/// always read the tuple because they do not modify it.
fn can_defer_flags(block: &BasicBlock) -> bool {
    let mut i = 0;
    while i < block.ops.len() {
        match block.ops[i] {
            IrOp::Cond { skip, .. } => {
                let end = (i + 1 + skip as usize).min(block.ops.len());
                if !cond_region_preserves_flags(&block.ops[i + 1..end]) {
                    return false;
                }
                i = end;
            }
            IrOp::BranchConditional { .. } => i += 1,
            op => {
                if flag_read_mask(&op) != 0 {
                    return false;
                }
                i += 1;
            }
        }
    }
    true
}

fn branchless_cond_pair(ops: &[IrOp]) -> Option<(u32, IrOp, IrOp)> {
    let [
        IrOp::Cond { cond, skip: 1 },
        first,
        IrOp::Cond {
            cond: next_cond,
            skip: 1,
        },
        second,
    ] = ops.get(..4)?
    else {
        return None;
    };
    if cond != next_cond || !selectable_cond_alu(first) || !selectable_cond_alu(second) {
        return None;
    }
    Some((*cond, *first, *second))
}

fn selectable_cond_alu(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Alu {
            op: alu,
            dst: Some(0..=14),
            set_flags: false,
            ..
        } if !alu.is_test()
    )
}

fn cond_region_preserves_flags(ops: &[IrOp]) -> bool {
    let mut i = 0;
    while i < ops.len() {
        match ops[i] {
            IrOp::Cond { skip, .. } => {
                let end = (i + 1 + skip as usize).min(ops.len());
                if !cond_region_preserves_flags(&ops[i + 1..end]) {
                    return false;
                }
                i = end;
            }
            IrOp::BranchConditional { .. } => i += 1,
            op => {
                if flag_read_mask(&op) != 0 || flag_write_mask(&op) != 0 {
                    return false;
                }
                i += 1;
            }
        }
    }
    true
}

/// The flags a jump back to this block's own start must already have in the CPSR: what the
/// body reads before it writes anything. This linear scan is precise for every deferred block,
/// because their conditional regions are flag-neutral; conditional writes keep deferral off.
fn entry_flag_need(block: &BasicBlock) -> u8 {
    let mut need = 0u8;
    let mut written = 0u8;
    for op in &block.ops {
        need |= flag_read_mask(op) & !written;
        written |= flag_write_mask(op);
    }
    need
}

/// Whether the operand's shifter produces a C of its own, as opposed to leaving the old C in place
/// (`lsl #0`, `lsr #0`, `ror #0`, a register-specified shift).
fn shifter_defines_carry(v: Value) -> bool {
    match v {
        Value::ImmC { .. } => true,
        Value::Shifted {
            shift,
            by: Shifter::Imm(amount),
            ..
        } => match shift {
            ShiftType::Rrx => true,
            _ => amount != 0,
        },
        _ => false,
    }
}

impl Emitter {
    /// The arithmetic and logical forms: operands, result, and the flag write — either merged into
    /// the CPSR here (the eager path) or left in `PA`/`PB`/`PRES` for the next reader.
    #[allow(clippy::too_many_arguments)]
    fn emit_alu(
        &mut self,
        f: &mut Function,
        op: AluOp,
        dst: Option<u8>,
        a: Value,
        b: Option<Value>,
        set_flags: bool,
        needed: u8,
    ) -> Result<(), Unsupported> {
        // Which CPSR bits the rest of the block still reads (all four when the liveness mask is off).
        let need = cpsr_bits(needed);
        // A flag *writer* that defers owns the tuple; everybody else works in the scratch locals,
        // because an instruction that writes no flags must not disturb a pending one.
        let tuple = self.deferred && set_flags;
        let (ta, tb, tr) = if tuple { (PA, PB, PRES) } else { (T0, T1, T2) };
        // `rsb` computes `b - a`: loading the operands swapped keeps the subtraction "first minus
        // second", which is what the carry and overflow rules are written against.
        let (oa, ob) = if tuple && op == AluOp::Rsb {
            (tb, ta)
        } else {
            (ta, tb)
        };

        let mut deferred_write = None;
        if tuple {
            debug_assert!(
                !matches!(op, AluOp::Adc | AluOp::Sbc | AluOp::Rsc),
                "carry-in forms read C and are excluded by can_defer_flags"
            );
            let kind = match op {
                AluOp::Add | AluOp::Cmn => FlagKind::Add,
                AluOp::Sub | AluOp::Cmp | AluOp::Rsb => FlagKind::Sub,
                _ => FlagKind::Logic,
            };
            let mut bits = match kind {
                FlagKind::Logic => need & (Cpsr::N | Cpsr::Z | Cpsr::C),
                _ => need,
            };
            // A logical op whose shifter has no carry of its own leaves C alone; then C is *not*
            // written, so whatever the tuple still owes for it has to be flushed instead. An
            // arithmetic op always writes all four, whatever its operand shape.
            if kind == FlagKind::Logic && bits & Cpsr::C != 0 {
                let shifter = if op.is_move() { a } else { b.unwrap_or(a) };
                if !shifter_defines_carry(shifter) {
                    bits &= !Cpsr::C;
                }
            }
            if let Some(old) = self.pending {
                let extra = old.bits & !bits;
                if extra != 0 {
                    self.flush(f, old, extra);
                }
            }
            deferred_write = if bits == 0 {
                None
            } else {
                Some(Pending { kind, bits })
            };
            self.pending = None;
        }

        emit_value_into(f, a, oa)?;
        if !op.is_move() {
            let b = b.ok_or(Unsupported("binary op without a second operand"))?;
            emit_value_into(f, b, ob)?;
        }

        // Carry-in for the arithmetic forms that actually need one. `SUB/CMP/RSB`
        // are emitted as a plain subtraction, so they no longer pay for it.
        let mut arithmetic_cin = None;
        if matches!(op, AluOp::Adc | AluOp::Sbc | AluOp::Rsc) {
            carry_bit_of_cpsr(f, T5);
            arithmetic_cin = Some(T5);
        }

        // Logical C comes from the shifter of the second operand (the first for
        // MOV/MVN); it is computed after the result so an RRX reads the old C.
        let result = if tuple {
            // The result alone: the carry and the overflow are derived from the tuple if and
            // when somebody asks for them.
            if matches!(
                op,
                AluOp::Add | AluOp::Cmn | AluOp::Sub | AluOp::Cmp | AluOp::Rsb
            ) {
                let arith = if matches!(op, AluOp::Add | AluOp::Cmn) {
                    Instruction::I32Add
                } else {
                    Instruction::I32Sub
                };
                f.instruction(&Instruction::LocalGet(oa));
                f.instruction(&Instruction::LocalGet(ob));
                f.instruction(&arith);
                f.instruction(&Instruction::LocalSet(tr));
            } else {
                emit_logic(f, op, ta, tb, tr);
            }
            tr
        } else {
            match op {
                AluOp::Add | AluOp::Cmn => {
                    add_flags(f, ta, tb, need);
                    tr
                }
                AluOp::Sub | AluOp::Cmp => {
                    sub_flags(f, ta, tb, need);
                    tr
                }
                AluOp::Rsb => {
                    sub_flags(f, tb, ta, need);
                    tr
                }
                AluOp::Adc => {
                    add_with_carry(f, ta, tb, arithmetic_cin, need);
                    tr
                }
                AluOp::Sbc => {
                    // `a + !b + cin`, which is `a - b - !cin`.
                    f.instruction(&Instruction::LocalGet(tb));
                    f.instruction(&Instruction::I32Const(-1));
                    f.instruction(&Instruction::I32Xor);
                    f.instruction(&Instruction::LocalSet(tb));
                    add_with_carry(f, ta, tb, arithmetic_cin, need);
                    tr
                }
                AluOp::Rsc => {
                    f.instruction(&Instruction::LocalGet(ta));
                    f.instruction(&Instruction::I32Const(-1));
                    f.instruction(&Instruction::I32Xor);
                    f.instruction(&Instruction::LocalSet(ta));
                    add_with_carry(f, tb, ta, arithmetic_cin, need);
                    tr
                }
                AluOp::And
                | AluOp::Tst
                | AluOp::Eor
                | AluOp::Teq
                | AluOp::Orr
                | AluOp::Bic
                | AluOp::Mov
                | AluOp::Mvn => {
                    emit_logic(f, op, ta, tb, tr);
                    tr
                }
            }
        };

        if let Some(pending) = deferred_write {
            // The shifter carry, when C really is being written, is the one piece of flag
            // arithmetic that has to happen here: it comes from the operand, not from the result.
            if pending.bits & Cpsr::C != 0 && pending.kind == FlagKind::Logic {
                let shifter = if op.is_move() { a } else { b.unwrap_or(a) };
                let known = shifter_carry(f, shifter, tb)?;
                debug_assert!(known, "shifter_defines_carry agreed there is a carry");
            }
            self.pending = Some(pending);
        } else if set_flags && !tuple {
            let arithmetic = matches!(
                op,
                AluOp::Add
                    | AluOp::Cmn
                    | AluOp::Sub
                    | AluOp::Cmp
                    | AluOp::Rsb
                    | AluOp::Adc
                    | AluOp::Sbc
                    | AluOp::Rsc
            );
            if arithmetic {
                let carry = if need & Cpsr::C != 0 { Some(T3) } else { None };
                let overflow = if need & Cpsr::V != 0 { Some(T4) } else { None };
                merge_flags(f, result, carry, overflow, need);
            } else {
                // C from the shifter, or the old C when nothing is shifted. Nothing is emitted at
                // all when the block no longer reads C — a logical op inside a `... ; bne` loop is
                // then just the bit operation.
                let carry = if need & Cpsr::C != 0 {
                    let shifter = if op.is_move() { a } else { b.unwrap_or(a) };
                    let known = shifter_carry(f, shifter, T5)?;
                    if !known {
                        carry_bit_of_cpsr(f, T5);
                    }
                    Some(T5)
                } else {
                    None
                };
                merge_flags(f, result, carry, None, need);
            }
        }
        if let Some(d) = dst
            && !op.is_test()
        {
            f.instruction(&Instruction::LocalGet(result));
            f.instruction(&Instruction::LocalSet(u32::from(d)));
        }
        Ok(())
    }
}

/// The logical results, into `dest`.
fn emit_logic(f: &mut Function, op: AluOp, a: u32, b: u32, dest: u32) {
    match op {
        AluOp::And | AluOp::Tst => {
            f.instruction(&Instruction::LocalGet(a));
            f.instruction(&Instruction::LocalGet(b));
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::LocalSet(dest));
        }
        AluOp::Eor | AluOp::Teq => {
            f.instruction(&Instruction::LocalGet(a));
            f.instruction(&Instruction::LocalGet(b));
            f.instruction(&Instruction::I32Xor);
            f.instruction(&Instruction::LocalSet(dest));
        }
        AluOp::Orr => {
            f.instruction(&Instruction::LocalGet(a));
            f.instruction(&Instruction::LocalGet(b));
            f.instruction(&Instruction::I32Or);
            f.instruction(&Instruction::LocalSet(dest));
        }
        AluOp::Bic => {
            f.instruction(&Instruction::LocalGet(b));
            f.instruction(&Instruction::I32Const(-1));
            f.instruction(&Instruction::I32Xor);
            f.instruction(&Instruction::LocalGet(a));
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::LocalSet(dest));
        }
        AluOp::Mov => {
            f.instruction(&Instruction::LocalGet(a));
            f.instruction(&Instruction::LocalSet(dest));
        }
        AluOp::Mvn => {
            f.instruction(&Instruction::LocalGet(a));
            f.instruction(&Instruction::I32Const(-1));
            f.instruction(&Instruction::I32Xor);
            f.instruction(&Instruction::LocalSet(dest));
        }
        _ => unreachable!("emit_logic called for a non-logical opcode"),
    }
}
/// memory argument. The post-index writeback value goes to `T1` — only when the
/// caller actually writes back.
fn emit_address(
    f: &mut Function,
    address: Address,
    pre_index: bool,
    writeback: bool,
) -> Result<u32, Unsupported> {
    match address {
        Address::Absolute(addr) => {
            f.instruction(&Instruction::I32Const(addr as i32));
            f.instruction(&Instruction::LocalSet(T0));
            Ok(0)
        }
        Address::Register { base, offset, add } => {
            // `[base, #imm]` pre-indexed needs no arithmetic at all: the offset
            // becomes the memory argument's static offset.
            if let (Value::Imm(v) | Value::ImmC { value: v, .. }, true) = (&offset, add) {
                let v = *v;
                if pre_index {
                    f.instruction(&Instruction::LocalGet(u32::from(base)));
                    f.instruction(&Instruction::LocalSet(T0));
                    if writeback {
                        f.instruction(&Instruction::LocalGet(u32::from(base)));
                        if v != 0 {
                            f.instruction(&Instruction::I32Const(v as i32));
                            f.instruction(&Instruction::I32Add);
                        }
                        f.instruction(&Instruction::LocalSet(T1));
                    }
                    return Ok(v);
                }
                // Post-indexed: the access uses the bare base, the writeback the sum.
                f.instruction(&Instruction::LocalGet(u32::from(base)));
                f.instruction(&Instruction::LocalSet(T0));
                if writeback {
                    f.instruction(&Instruction::LocalGet(u32::from(base)));
                    if v != 0 {
                        f.instruction(&Instruction::I32Const(v as i32));
                        f.instruction(&Instruction::I32Add);
                    }
                    f.instruction(&Instruction::LocalSet(T1));
                }
                return Ok(0);
            }

            // General case: fold the offset into a computed address.
            f.instruction(&Instruction::LocalGet(u32::from(base)));
            f.instruction(&Instruction::LocalSet(T1));
            emit_value_into(f, offset, T6)?;
            f.instruction(&Instruction::LocalGet(T1));
            f.instruction(&Instruction::LocalGet(T6));
            let arith = if add {
                Instruction::I32Add
            } else {
                Instruction::I32Sub
            };
            f.instruction(&arith);
            f.instruction(&Instruction::LocalSet(T6)); // the offset address
            if pre_index {
                f.instruction(&Instruction::LocalGet(T6));
                f.instruction(&Instruction::LocalSet(T0));
            } else {
                f.instruction(&Instruction::LocalGet(T1));
                f.instruction(&Instruction::LocalSet(T0));
            }
            if writeback {
                f.instruction(&Instruction::LocalGet(T6));
                f.instruction(&Instruction::LocalSet(T1));
            }
            Ok(0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block_of(start_pc: u32, next_pc: u32, ops: Vec<IrOp>) -> BasicBlock {
        let n = ops.len();
        BasicBlock {
            start_pc,
            next_pc,
            terminal_pc: next_pc.wrapping_sub(4),
            instruction_count: n as u32,
            ops,
            op_pc: vec![start_pc; n],
            has_cond: false,
            entry_flags: EntryFlags::NoAccess,
            flag_live_at: vec![true; n + 1],
            flag_live_mask_at: vec![0xFF; n + 1],
        }
    }

    /// A `bl leaf` whose callee returns through `bx lr`: the shape the fusion exists for.
    fn call_leaf_return() -> Vec<BasicBlock> {
        let call = block_of(
            0x1000,
            0x1008,
            vec![
                IrOp::Nop,
                IrOp::Alu {
                    op: AluOp::Mov,
                    dst: Some(14),
                    a: Value::Imm(0x1008),
                    b: None,
                    set_flags: false,
                },
                IrOp::Jump {
                    target: Value::Imm(0x2000),
                },
            ],
        );
        let callee = block_of(
            0x2000,
            0x2004,
            vec![
                IrOp::Alu {
                    op: AluOp::Add,
                    dst: Some(0),
                    a: Value::Reg(0),
                    b: Some(Value::Imm(1)),
                    set_flags: false,
                },
                IrOp::JumpExchange {
                    target: Value::Reg(14),
                },
            ],
        );
        let returned = block_of(
            0x1008,
            0x1010,
            vec![
                IrOp::Nop,
                IrOp::BranchConditional {
                    cond: 0,
                    target: Value::Imm(0x1000),
                },
            ],
        );
        vec![call, callee, returned]
    }

    #[test]
    fn a_fused_block_needs_all_three_instruction_tables() {
        let (blocks, plans) = fuse_call_return_blocks(&call_leaf_return());
        assert!(
            plans[0].is_some(),
            "the leaf call fuses when every table lines up"
        );
        assert_eq!(
            blocks[0].op_pc.len(),
            blocks[0].ops.len(),
            "a fused block names every operation"
        );

        let mut broken = call_leaf_return();
        broken[1].op_pc.clear();
        let (blocks, plans) = fuse_call_return_blocks(&broken);
        assert!(
            plans[0].is_none(),
            "a short table is not repaired by guessing: the fusion is skipped instead"
        );
        assert_eq!(
            blocks[0].ops.len(),
            broken[0].ops.len(),
            "the call block is left exactly as it arrived"
        );
        assert_eq!(blocks[0].op_pc.len(), blocks[0].ops.len());
    }
}
