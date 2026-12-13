//! Rynarmic — a dynamic recompiler for ARM A32 and Thumb (ARMv5TEJ).
//!
//! This crate incorporates code rewritten from Dynarmic (0BSD, Copyright (C) 2017
//! merryhime); see the repository README and LICENSE-DYNARMIC.txt for the full
//! attribution and licence text. An AI agent rewrote the Dynarmic C++ sources into
//! Rust; human contribution was limited to testing. The
//! `decoder -> ir -> executor/backend` layering follows Dynarmic's.
//!
//! One IR and one block cache are shared by the interpreter (`executor`) and three
//! host backends: x86-64 through dynasm-rs (`backend::x64`, the primary one),
//! AArch64 (`backend::aarch64`, built only when the host is AArch64), and WebAssembly
//! (`backend::wasm`, behind the `wasm-backend` feature). The backends are exported as
//! a C ABI by the sibling `rynarmic-capi` crate, and for Android by `rynarmic-jni`.

pub mod backend;
pub mod block;
pub mod common;
pub mod cpu;
pub mod decoder;
pub mod executor;
pub mod ir;
pub mod memory;
pub mod state;
pub mod trace;

pub use block::BasicBlock;
#[cfg(feature = "wasm-backend")]
pub use cpu::WasmExecution;
pub use cpu::{Cpu, ExceptionKind, StepOutcome};
pub use decoder::DecodeError;
pub use ir::{AluOp, IrOp, MemSize, ShiftType, Shifter, Value};
pub use memory::{Memory, SimpleMemory};
pub use state::{ArmState, Cpsr, Mode};
