//! The host-side half of the WebAssembly backend.
//!
//! The emitter produces module bytes; something has to compile, instantiate and call them. That
//! something is the host's WebAssembly engine — a browser's `WebAssembly`, Node, `wasmi` in the
//! tests, or a console's own loader. This module is the seam.
//!
//! Two rules keep the seam narrow:
//!
//! * **No dependency on any engine.** `rynarmic` never names `js-sys`, `web-sys` or `wasmi`; the
//!   crate keeps building for the host and for `wasm32-unknown-unknown` with the same feature, and
//!   the host supplies the engine by implementing [`WasmRuntime`].
//! * **The host owns the linear memory, and the runner addresses it by offset.** The CPU-side
//!   runner moves the register file, `CPSR`, `SPSR`, `PC`, the budget and the side-exit record in
//!   and out through [`WasmInstance`]'s word and byte accessors — never through a slice. A slice
//!   cannot exist over `wasm32`'s own memory (its base is address zero, which
//!   `slice::from_raw_parts` rejects), so a slice-based seam would force every `wasm32` host into
//!   the copy model. Guest RAM is **not** copied by this crate: keeping it in sync is the host's
//!   business (see [`crate::backend::wasm::layout`] for the mapping invariant), because only the
//!   host knows whether its pages are a copy, a shared buffer or a view.
//!
//! # Copy hosts and shared-memory hosts
//!
//! A **copy host** has a linear memory of its own for each module instance. It seeds the guest
//! pages into it before a call ([`crate::Cpu::wasm_sync_memory`]) and flushes them back after
//! ([`crate::Cpu::wasm_flush_memory`]), because each region is a separate instance with a separate
//! memory.
//!
//! A **shared-memory host** declares [`WasmRuntime::shared_memory`] and imports one memory that
//! every instance — and the guest itself — shares. Seeding and flushing are then meaningless, the
//! two copy hooks above are no-ops, and the driver is free to run straight from one region into the
//! next: they all read the same bytes. This is the shape a `wasm32` host *must* use, since the only
//! memory it can import is its own.
//!
//! # What the module expects of the engine
//!
//! * one imported memory named `env.memory` with the layout's minimum page count, and its maximum
//!   when the layout declares one (`max_pages: None` leaves the memory growable; a shared host that
//!   brings its own memory may ignore both numbers and only has to satisfy the minimum);
//! * one exported function `run(i32, i32) -> i32` — `(pc, budget)`;
//! * the `bulk-memory` and `simd` proposals are **not** required by the default options, but are by
//!   `BatchOptions::simd_memory`. An engine without SIMD must leave that option off; the module
//!   simply fails to validate otherwise, and the failure is the engine's to report.

use crate::backend::wasm::layout::{MemoryWords, WasmLayout};

/// Anything that went wrong while compiling, instantiating or calling a module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmRuntimeError(pub String);

impl WasmRuntimeError {
    /// Wraps an engine-specific message.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl core::fmt::Display for WasmRuntimeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for WasmRuntimeError {}

/// A compilation the host is running in the background.
///
/// Obtained from [`WasmRuntime::begin_instantiate`]; kept opaque by the backend, which only hands
/// it back to the runtime that produced it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CompileTicket(pub u64);

/// What [`WasmRuntime::poll_instantiate`] found for a ticket.
pub enum Compiled {
    /// Still compiling; the caller keeps interpreting this entry.
    Pending,
    /// The instance is ready and takes over on the next call.
    Ready(Box<dyn WasmInstance>),
    /// The engine rejected the module; the entry is refused rather than retried forever.
    Failed(WasmRuntimeError),
}

/// One instantiated module plus offset access to the linear memory it runs on.
///
/// The CPU-side runner holds one of these per compiled region and moves state through the
/// [`MemoryWords`] accessors around each call. Nothing on that path asks for a slice, which is what
/// lets a `wasm32` host answer from its own linear memory.
///
/// # Implementing it against your own linear memory
///
/// The accessors address the module's linear memory exactly as the emitted code does: byte `0` is
/// the first byte of the imported memory. A host that shares its own memory (the `wasm32` case) can
/// answer with a raw pointer read, and **must** use `read_unaligned`/`write_unaligned` — the
/// layout's offsets are not required to be aligned:
///
/// ```ignore
/// // `BASE` is the base of the running module's memory (address 0 on wasm32).
/// fn read_word(&mut self, addr: u32) -> Option<u32> {
///     let at = BASE.wrapping_add(addr as usize);
///     if addr as usize + 4 > self.len() { return None; }
///     Some(u32::from_le(unsafe { core::ptr::read_unaligned(at as *const u32) }))
/// }
/// ```
///
/// A copy-mode host answers out of its own buffer instead, and additionally implements
/// [`Self::memory_mut`] so the host's own seeding and flushing steps have a slice to work on.
pub trait WasmInstance: MemoryWords {
    /// Calls `run(pc, budget)` and returns the new `PC`.
    ///
    /// `budget` is the number of guest instructions the caller wants at most. The module charges a
    /// whole block before running it, so it may **overshoot by one block** — the same policy the
    /// x64 backend uses. The number actually executed is the difference between the budget handed
    /// in and the budget word the module leaves behind.
    fn run(&mut self, pc: u32, budget: u32) -> Result<u32, WasmRuntimeError>;

    /// The whole linear memory as one mutable slice, for a **copy host** to seed guest pages into
    /// and flush them back out.
    ///
    /// The CPU-side runner never asks for this on a call — state moves through the accessors — so
    /// a host whose memory it cannot hand out as one slice answers `None` and loses nothing. That
    /// is exactly the shared-memory case: the executing module's memory starts at address zero and
    /// cannot be sliced.
    ///
    /// Seeding and flushing are copy-mode steps. A shared host declares
    /// [`WasmRuntime::shared_memory`] instead and never calls them.
    fn memory_mut(&mut self) -> Option<&mut [u8]> {
        None
    }
}

/// The engine. A host implements this once and hands it to [`crate::Cpu::set_wasm_runtime`].
///
/// The trait is deliberately tiny: `compile` and `instantiate` are one step because every engine
/// does them back to back, and nothing here knows what a guest instruction is.
pub trait WasmRuntime {
    /// Compiles and instantiates `module`, creating (or reusing) a linear memory that satisfies
    /// `layout`.
    ///
    /// A runtime that caches compiled modules is free to do so — the CPU-side runner already caches
    /// module bytes by content hash, so a recompile after invalidation can skip the emitter.
    fn instantiate(
        &mut self,
        module: &[u8],
        layout: &WasmLayout,
    ) -> Result<Box<dyn WasmInstance>, WasmRuntimeError>;

    /// Starts compiling `module` without blocking, when the engine can.
    ///
    /// Returning `Some(ticket)` promises that [`Self::instantiate`] will **not** be called for this
    /// module, and that [`Self::poll_instantiate`] will eventually answer `Ready` or `Failed`.
    /// Meanwhile the driver interprets the entry, so a browser's background compile never stalls
    /// the thread that produces frames and audio. The default `None` means "compile synchronously".
    fn begin_instantiate(&mut self, module: &[u8], layout: &WasmLayout) -> Option<CompileTicket> {
        let _ = (module, layout);
        None
    }

    /// Polls a ticket from [`Self::begin_instantiate`].
    ///
    /// A ticket the runtime no longer knows (for example after [`Self::cancel_instantiate`]) must
    /// answer `Pending`, never `Ready` for some other module.
    fn poll_instantiate(&mut self, ticket: CompileTicket) -> Compiled {
        let _ = ticket;
        Compiled::Pending
    }

    /// Abandons a ticket: the result, if it still arrives, is dropped. Called when the backend
    /// invalidates its regions, so the host can release the pending module instead of keeping it
    /// for a layout nobody will use.
    fn cancel_instantiate(&mut self, ticket: CompileTicket) {
        let _ = ticket;
    }

    /// Whether [`Self::instantiate`] may be called on the caller's thread.
    ///
    /// `true` — the default — means a synchronous compile is always available: when the queue of
    /// background tickets is full, the backend builds the region on the spot and the call runs
    /// compiled code immediately. That is the right trade for a native engine, where the compile
    /// costs microseconds against the interpreter's per-block overhead.
    ///
    /// `false` is for a host whose engine only compiles off-thread — a browser's
    /// `WebAssembly.Module` promise, for instance, where the synchronous form blocks the thread
    /// that produces frames. The backend then **never** calls [`Self::instantiate`] for a new
    /// region: when the ticket queue has no room it keeps interpreting that entry, counts a stall
    /// in [`WasmCounters::regions_stalled`](crate::backend::wasm::WasmCounters::regions_stalled),
    /// and retries once a ticket lands. Stalls therefore mean "the queue never drained", not "the
    /// entry is unusable": nothing is remembered as refused.
    ///
    /// A host that answers `false` has to implement [`Self::begin_instantiate`] to return `Some`,
    /// otherwise no region is ever compiled and the guest runs interpreted throughout.
    fn sync_instantiate_allowed(&self) -> bool {
        true
    }

    /// Whether every instance this runtime makes shares one live linear memory with the guest.
    ///
    /// `false` — the default — is the copy model: each instance owns a memory, the host seeds it
    /// before a call and flushes it after, and a call cannot continue from one region into another
    /// without the host's help.
    ///
    /// `true` means the host imports one memory that all instances and the guest address the same
    /// way (the only shape a `wasm32` host can build). Then:
    ///
    /// * [`crate::Cpu::wasm_sync_memory`] and [`crate::Cpu::wasm_flush_memory`] do nothing and
    ///   return `false`; calling them is harmless but pointless;
    /// * a store in one region is visible to every other region, so one `run_wasm` call may run
    ///   from region to region on its own;
    /// * [`WasmLayout`]'s page alignment and [`WasmLayout::byte_len`] stop being requirements: the
    ///   host brings a memory of its own and only has to satisfy `min_pages` (and `max_pages`, when
    ///   the layout declares one).
    ///
    /// This is read **once**, when the backend is built
    /// ([`crate::backend::wasm::WasmBackend::new`]).
    fn shared_memory(&self) -> bool {
        false
    }
}

/// A runtime that only records what it was asked to do.
///
/// Tests use it to prove the compile budget and the queue behaviour without depending on an engine;
/// it instantiates nothing and [`Self::instantiate`] answers with a stub instance whose memory is
/// zeroed and whose `run` returns the entry PC unchanged.
#[derive(Debug, Default)]
pub struct RecordingRuntime {
    /// Every module handed to [`WasmRuntime::instantiate`], in call order.
    pub modules: Vec<Vec<u8>>,
    /// The layouts those modules were instantiated for.
    pub layouts: Vec<WasmLayout>,
}

impl RecordingRuntime {
    /// How many instantiations have happened so far.
    pub fn compile_count(&self) -> usize {
        self.modules.len()
    }
}

/// The instance [`RecordingRuntime`] hands back: nothing runs.
pub struct StubInstance {
    memory: Vec<u8>,
}

impl MemoryWords for StubInstance {
    fn read_word(&mut self, addr: u32) -> Option<u32> {
        self.memory.read_word(addr)
    }

    fn write_word(&mut self, addr: u32, value: u32) -> bool {
        self.memory.write_word(addr, value)
    }

    fn read_bytes(&mut self, addr: u32, out: &mut [u8]) -> bool {
        self.memory.read_bytes(addr, out)
    }

    fn write_bytes(&mut self, addr: u32, src: &[u8]) -> bool {
        self.memory.write_bytes(addr, src)
    }
}

impl WasmInstance for StubInstance {
    fn run(&mut self, pc: u32, _budget: u32) -> Result<u32, WasmRuntimeError> {
        Ok(pc)
    }

    fn memory_mut(&mut self) -> Option<&mut [u8]> {
        Some(&mut self.memory)
    }
}

impl WasmRuntime for RecordingRuntime {
    fn instantiate(
        &mut self,
        module: &[u8],
        layout: &WasmLayout,
    ) -> Result<Box<dyn WasmInstance>, WasmRuntimeError> {
        self.modules.push(module.to_vec());
        self.layouts.push(*layout);
        Ok(Box::new(StubInstance {
            memory: vec![0; layout.byte_len() as usize],
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_recording_runtime_counts_what_it_was_asked_to_do() {
        let layout = WasmLayout::default();
        let mut runtime = RecordingRuntime::default();
        let mut instance = runtime
            .instantiate(&[0x00, 0x61, 0x73, 0x6d], &layout)
            .expect("always accepted");
        assert_eq!(runtime.compile_count(), 1);
        assert_eq!(runtime.layouts[0], layout);
        assert_eq!(
            instance
                .memory_mut()
                .expect("the stub owns its memory")
                .len(),
            layout.byte_len() as usize
        );
        // The stub answers the accessor seam, and out-of-range is a value.
        assert_eq!(instance.read_word(0), Some(0));
        assert!(instance.write_word(8, 0x1234));
        assert_eq!(instance.read_word(8), Some(0x1234));
        assert_eq!(instance.read_word(layout.byte_len() - 2), None);
        assert!(!instance.write_word(layout.byte_len() - 2, 0));
    }

    #[test]
    fn a_runtime_is_copy_mode_unless_it_says_otherwise() {
        let runtime = RecordingRuntime::default();
        assert!(!runtime.shared_memory());
    }
}
