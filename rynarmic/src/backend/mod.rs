//! Backend abstraction.
//!
//! Three backends exist: x86-64 (`x64`, `dynasm-rs`), AArch64 (`aarch64`), and WebAssembly
//! (`wasm`, behind the `wasm-backend` feature). Each is gated to the host it can emit for, so a
//! given build normally has one. A backend compiles a
//! [`BasicBlock`](crate::BasicBlock) to machine code; any block it cannot compile stays with the
//! interpreter, so a backend is always allowed to cover only part of the instruction set.

/// Phases of the last successful x64 emission on the current thread.
#[cfg(feature = "cache-profile")]
#[derive(Clone, Copy, Debug)]
pub struct NativeEmitProfile {
    pub guest_pc: u32,
    pub code_bytes: usize,
    pub setup: std::time::Duration,
    pub instructions: std::time::Duration,
    pub finalize: std::time::Duration,
    pub commit: std::time::Duration,
    pub finish: std::time::Duration,
    pub total: std::time::Duration,
}

// The code-memory container depends on std alone, so it compiles on every platform: it has to
// exist off x86-64 too, because `Core` holds one unconditionally. No block is ever compiled into
// it there.
#[cfg(target_arch = "aarch64")]
pub mod aarch64;
pub mod code_arena;
#[cfg(feature = "wasm-backend")]
pub mod wasm;
#[cfg(target_arch = "x86_64")]
pub mod x64;

#[cfg(target_arch = "aarch64")]
pub use aarch64::{
    ExchangeSlot, JitBlock, JitFn, compile, compile_dispatch, compile_with_fallthrough_trace,
    compile_with_jump_through, compile_with_options, compile_with_trace,
};
pub use code_arena::{CodeArena, MAX_ARENA_BYTES, MIN_BLOCK_ROOM};
#[cfg(target_arch = "x86_64")]
pub use x64::{
    ExchangeSlot, JitBlock, JitFn, compile, compile_dispatch, compile_with_fallthrough_trace,
    compile_with_jump_through, compile_with_options, compile_with_trace,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X64DispatchFlags {
    Inherit,
    Compare { value: u8, imm: u32 },
    Test { value: u8, imm: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X64DispatchTarget {
    pub pc: u32,
    pub charge: u32,
    pub flags: X64DispatchFlags,
}

/// Optional x64 lowering policies. The default keeps the generic backend independent of guest ABI details.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X64Options {
    /// Replace eligible static `__aeabi_uidiv` calls with the host unsigned divide instruction.
    /// Zero divisors still enter the original guest helper. This is ABI-level: caller-saved r1..r3
    /// may differ from the software helper on the replaced non-zero path.
    pub native_x64_div: bool,
    /// Guest address of the unsigned division helper recognized by `native_x64_div`.
    pub x64_div_helper: u32,
    /// Conservative guest-work charge for each replaced non-zero division call.
    pub x64_div_charge: u32,
    /// Inline eligible static `BL leaf; BX LR` self-loop calls.
    pub fuse_call_returns: bool,
    /// Fuse an eligible native-div call with its returning self-loop continuation.
    pub fuse_native_div_returns: bool,
    /// Keep fused self-loop flags in x86 registers across the backedge and materialize only on exit.
    /// Enabled by default; it has no effect without call/native-div trace fusion.
    pub fuse_hot_backedges: bool,
    /// Compile up to eight conditional-branch fallthrough successors into one x64 trace.
    pub fuse_fallthrough: bool,
    /// Move scalar memory callback slow paths to the block tail so window hits fall through.
    pub out_of_line_memory_slow: bool,
    /// Encode ARM carry directly with SETNC instead of SETC followed by XOR.
    pub compact_flag_descriptors: bool,
    /// Duplicate an eligible fused call self-loop once, amortizing the backedge and budget check.
    /// Limited to fault-free cycles of at most sixteen guest instructions.
    pub unroll_fused_call_selfloops: bool,
    /// Lower recognized eight-way conditional dispatch chains to a backpatchable host jump table.
    pub x64_dispatch_tables: bool,
    /// Fuse a strict non-call unconditional jump with its single branch successor.
    pub x64_jump_through: bool,
    /// Fuse LSR/EOR-shift/dual-EOR-immediate leaf sequences without changing guest state.
    pub x64_shift_xor_leaf: bool,
    /// Keep a strict fused call-loop leaf's accumulator, index, bound and temporary in host registers.
    pub x64_call_loop_leaf: bool,
    /// Bound resident call-loop execution by a precomputed guest-budget limit.
    /// Requires `x64_call_loop_leaf`.
    pub x64_call_loop_budget_limit: bool,
    /// Fold U32 pre-indexed base-plus-lsl2 address calculations into LEA.
    pub x64_scaled_u32_address: bool,
}

impl Default for X64Options {
    fn default() -> Self {
        Self {
            native_x64_div: false,
            x64_div_helper: 0,
            x64_div_charge: 0,
            fuse_call_returns: false,
            fuse_native_div_returns: false,
            fuse_hot_backedges: true,
            fuse_fallthrough: false,
            out_of_line_memory_slow: false,
            compact_flag_descriptors: false,
            unroll_fused_call_selfloops: false,
            x64_dispatch_tables: false,
            x64_jump_through: false,
            x64_shift_xor_leaf: false,
            x64_call_loop_leaf: false,
            x64_call_loop_budget_limit: false,
            x64_scaled_u32_address: false,
        }
    }
}

/// The exchange-cache slot as it appears on platforms without a JIT: never constructed, and no
/// machine code refers to it.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[derive(Default)]
pub struct ExchangeSlot;

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
impl ExchangeSlot {
    /// Placeholder: with no JIT, no machine code can fill this slot.
    pub fn store(&self, _pc: u32, _thumb: bool, _entry: *const u8) {}
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod stub {
    //! The placeholder backend for platforms other than x86-64: compilation is always declined and
    //! everything runs on the interpreter.
    //!
    //! `Cpu::register_compiled` type-checks on every platform, so this module's `JitBlock` must
    //! offer the whole set of query methods with the same names and shapes as the x64 backend —
    //! even though none of them is ever called, because `compile` always answers `None` and the
    //! driver never gets a `JitBlock` to hold.

    use crate::backend::code_arena::CodeArena;
    use crate::block::BasicBlock;
    use crate::memory::{FastWindow, MAX_WINDOWS, Memory};
    use crate::state::ArmState;
    use std::sync::atomic::AtomicU64;

    /// A link slot placeholder: `slots()` is always empty, and these fields exist only so that the
    /// construction of `LinkSite` still type-checks.
    pub struct LinkSlot {
        pub stub: u64,
        pub target_pc: u32,
        pub thumb: bool,
    }

    impl LinkSlot {
        pub fn cell_ptr(&self) -> *const AtomicU64 {
            std::ptr::null()
        }
    }

    /// A placeholder type that is never constructed.
    pub struct JitBlock;

    /// The placeholder signature, kept in the same shape as the real backend's.
    pub type JitFn = unsafe extern "C" fn(*mut ArmState, *mut u8) -> u32;

    impl JitBlock {
        pub fn code_len(&self) -> usize {
            0
        }

        pub fn exchange_ptr(&self) -> *const super::ExchangeSlot {
            std::ptr::null()
        }

        pub fn entry_ptr(&self) -> *const u8 {
            std::ptr::null()
        }

        pub fn body_ptr(&self) -> *const u8 {
            std::ptr::null()
        }

        pub fn start_pc(&self) -> u32 {
            0
        }

        pub fn thumb(&self) -> bool {
            false
        }

        pub fn frame_class(&self) -> bool {
            false
        }

        pub fn slots(&self) -> impl Iterator<Item = &LinkSlot> {
            std::iter::empty()
        }

        /// # Safety
        ///
        /// The placeholder implementation does nothing.
        pub unsafe fn run<M>(&self, _state: *mut ArmState, _memory: *mut M) -> u32 {
            0
        }
    }

    /// Off x86-64 there is no backend; the window and arena arguments are there only to keep the
    /// signature in step with the real `compile`.
    pub fn compile<M: Memory>(
        _block: &BasicBlock,
        _thumb: bool,
        _windows: [Option<FastWindow>; MAX_WINDOWS],
        _arena: &mut CodeArena,
    ) -> Option<JitBlock> {
        compile_with_options::<M>(
            _block,
            _thumb,
            _windows,
            _arena,
            super::X64Options::default(),
        )
    }

    /// Off-x86-64 placeholder matching the real backend's option-aware entry point.
    pub fn compile_with_options<M: Memory>(
        _block: &BasicBlock,
        _thumb: bool,
        _windows: [Option<FastWindow>; MAX_WINDOWS],
        _arena: &mut CodeArena,
        _options: super::X64Options,
    ) -> Option<JitBlock> {
        None
    }

    pub fn compile_dispatch<M: Memory>(
        _block: &BasicBlock,
        _index: u8,
        _targets: &[super::X64DispatchTarget],
        _thumb: bool,
        _windows: [Option<FastWindow>; MAX_WINDOWS],
        _arena: &mut CodeArena,
        _options: super::X64Options,
    ) -> Option<JitBlock> {
        None
    }

    pub fn compile_with_trace<M: Memory>(
        _blocks: &[&BasicBlock],
        _thumb: bool,
        _windows: [Option<FastWindow>; MAX_WINDOWS],
        _arena: &mut CodeArena,
        _options: super::X64Options,
    ) -> Option<JitBlock> {
        None
    }

    pub fn compile_with_jump_through<M: Memory>(
        _blocks: &[&BasicBlock],
        _thumb: bool,
        _windows: [Option<FastWindow>; MAX_WINDOWS],
        _arena: &mut CodeArena,
        _options: super::X64Options,
    ) -> Option<JitBlock> {
        None
    }

    pub fn compile_with_fallthrough_trace<M: Memory>(
        _blocks: &[&BasicBlock],
        _thumb: bool,
        _windows: [Option<FastWindow>; MAX_WINDOWS],
        _arena: &mut CodeArena,
        _options: super::X64Options,
    ) -> Option<JitBlock> {
        None
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use stub::{
    JitBlock, JitFn, compile, compile_dispatch, compile_with_fallthrough_trace,
    compile_with_jump_through, compile_with_options, compile_with_trace,
};
