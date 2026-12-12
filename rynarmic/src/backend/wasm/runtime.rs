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
//! * **The host owns the linear memory.** [`WasmInstance::memory_mut`] hands the module's memory
//!   back so the CPU can move the register file, `CPSR`, `PC`, the budget and the side-exit record
//!   in and out. Guest RAM is **not** copied by this crate: keeping it in sync is the host's
//!   business (see [`crate::backend::wasm::layout`] for the mapping invariant), because only the
//!   host knows whether its pages are a copy, a shared buffer or a view.
//!
//! # What the module expects of the engine
//!
//! * one imported memory named `env.memory` with the layout's minimum and maximum page counts
//!   (today's emitter fixes the maximum, so the memory can never grow under the code);
//! * one exported function `run(i32, i32) -> i32` — `(pc, budget)`;
//! * the `bulk-memory` and `simd` proposals are **not** required by the default options, but are by
//!   `BatchOptions::simd_memory`. An engine without SIMD must leave that option off; the module
//!   simply fails to validate otherwise, and the failure is the engine's to report.

use crate::backend::wasm::layout::WasmLayout;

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

/// One instantiated module plus access to the linear memory it runs on.
///
/// The CPU-side runner holds one of these per compiled region and moves state through
/// [`Self::memory_mut`] around each call.
pub trait WasmInstance {
    /// The module's linear memory.
    fn memory(&self) -> &[u8];

    /// The module's linear memory, mutably.
    fn memory_mut(&mut self) -> &mut [u8];

    /// Calls `run(pc, budget)` and returns the new `PC`.
    ///
    /// `budget` is the number of guest instructions the caller wants at most. The module charges a
    /// whole block before running it, so it may **overshoot by one block** — the same policy the
    /// x64 backend uses. The number actually executed is the difference between the budget handed
    /// in and the budget word the module leaves behind.
    fn run(&mut self, pc: u32, budget: u32) -> Result<u32, WasmRuntimeError>;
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

impl WasmInstance for StubInstance {
    fn memory(&self) -> &[u8] {
        &self.memory
    }

    fn memory_mut(&mut self) -> &mut [u8] {
        &mut self.memory
    }

    fn run(&mut self, pc: u32, _budget: u32) -> Result<u32, WasmRuntimeError> {
        Ok(pc)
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
        let instance = runtime
            .instantiate(&[0x00, 0x61, 0x73, 0x6d], &layout)
            .expect("always accepted");
        assert_eq!(runtime.compile_count(), 1);
        assert_eq!(runtime.layouts[0], layout);
        assert_eq!(instance.memory().len(), layout.byte_len() as usize);
    }
}
