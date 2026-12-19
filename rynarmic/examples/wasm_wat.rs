//! Dumps a real kernel block as WAT, so the emitted code can be read instruction
//! by instruction instead of inferred from byte counts.
//!
//! `cargo run --example wasm_wat --features wasm-backend -- memcpy`
//! `cargo run --example wasm_wat --features wasm-backend -- batch:memcpy`
//! `cargo run --example wasm_wat --features wasm-backend -- simd-defer:memcpy`

#[cfg(feature = "wasm-backend")]
#[path = "../tests/support/kernels.rs"]
pub mod kernels;

#[cfg(feature = "wasm-backend")]
mod inner {
    use super::kernels;

    use rynarmic::Memory;
    use rynarmic::backend::wasm::{
        BatchOptions, RAM_SIZE, compile_batch, compile_batch_inline, compile_block,
    };
    use rynarmic::block::{self, Translation};

    struct Flat(Vec<u8>);

    impl Memory for Flat {
        fn read_u8(&mut self, addr: u32) -> u8 {
            self.0.get(addr as usize).copied().unwrap_or(0)
        }

        fn write_u8(&mut self, addr: u32, value: u8) {
            if let Some(slot) = self.0.get_mut(addr as usize) {
                *slot = value;
            }
        }
    }

    pub fn dump(arg: &str) {
        // `inline:<kernel>` uses the default switches; `defer:` and `plain:` disable
        // deferred flags and optional fusions for comparison.
        let (mode, which) = match arg.split_once(':') {
            Some(("batch", kernel)) => ("batch", kernel),
            Some(("inline", kernel)) => ("inline", kernel),
            Some(("callfuse", kernel)) => ("callfuse", kernel),
            Some(("condfuse", kernel)) => ("condfuse", kernel),
            Some(("select", kernel)) => ("select", kernel),
            Some(("tail", kernel)) => ("tail", kernel),
            Some(("defer", kernel)) => ("defer", kernel),
            Some(("plain", kernel)) => ("plain", kernel),
            Some(("slice", kernel)) => ("slice", kernel),
            Some(("writeback", kernel)) => ("writeback", kernel),
            Some(("simd", kernel)) => ("simd", kernel),
            Some(("simd-defer", kernel)) => ("simd-defer", kernel),
            _ => ("block", arg),
        };
        let program = match which {
            "loop" => kernels::countdown_program(),
            "udiv" => kernels::udiv_program(),
            "call" => kernels::call_program_with_function(),
            _ => kernels::memcpy_program(),
        };
        let mut mem = Flat(vec![0; RAM_SIZE as usize]);
        for (i, word) in program.iter().enumerate() {
            let at = kernels::CODE as usize + 4 * i;
            mem.0[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }

        if mode == "inline" {
            let blocks = reachable(&mut mem, &program);
            let bytes = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
                .expect("compile inline");
            println!(
                ";; inline, {} blocks, {} bytes\n{}",
                blocks.len(),
                bytes.len(),
                wasmprinter::print_bytes(&bytes).expect("print")
            );
            return;
        }

        if mode == "callfuse" || mode == "condfuse" || mode == "select" || mode == "tail" {
            let blocks = reachable(&mut mem, &program);
            let options = BatchOptions {
                fuse_call_returns: mode == "callfuse",
                fuse_cond_regions: mode == "condfuse",
                branchless_cond_alu: mode == "select",
                specialize_loop_tail: mode == "tail",
                ..BatchOptions::default()
            };
            let bytes = compile_batch_inline(&blocks, kernels::CODE, options).expect("compile");
            println!(
                ";; inline ({mode}), {} blocks, {} bytes\n{}",
                blocks.len(),
                bytes.len(),
                wasmprinter::print_bytes(&bytes).expect("print")
            );
            return;
        }

        if mode == "batch" {
            let blocks = reachable(&mut mem, &program);
            let bytes = compile_batch(&blocks, kernels::CODE).expect("compile batch");
            println!(
                ";; batch, {} blocks, {} bytes\n{}",
                blocks.len(),
                bytes.len(),
                wasmprinter::print_bytes(&bytes).expect("print")
            );
            return;
        }

        if mode == "defer"
            || mode == "plain"
            || mode == "slice"
            || mode == "writeback"
            || mode == "simd"
            || mode == "simd-defer"
        {
            let blocks = reachable(&mut mem, &program);
            let options = BatchOptions {
                fuse_self_loops: true,
                fuse_cross_loops: false,
                selective_flags: true,
                deferred_flags: mode == "defer",
                slice_instructions: (mode == "slice").then_some(5),
                branch_hints: false,
                slim_flag_bits: false,
                merge_memory_guards: mode == "writeback" || mode == "simd" || mode == "simd-defer",
                merge_memory_writebacks: mode == "writeback"
                    || mode == "simd"
                    || mode == "simd-defer",
                simd_memory: mode == "simd" || mode == "simd-defer",
                defer_simd_extracts: mode == "simd-defer",
                fuse_call_returns: false,
                fuse_cond_regions: false,
                branchless_cond_alu: false,
                specialize_loop_tail: false,
                native_wasm_div: false,
                wasm_div_helper: 0,
                wasm_div_charge: 0,
            };
            let bytes = compile_batch_inline(&blocks, kernels::CODE, options).expect("compile");
            println!(
                ";; inline ({mode}), {} blocks, {} bytes\n{}",
                blocks.len(),
                bytes.len(),
                wasmprinter::print_bytes(&bytes).expect("print")
            );
            return;
        }

        let Translation::Block(b) =
            block::translate(&mut mem, kernels::CODE, false).expect("translate")
        else {
            panic!("no block");
        };
        let bytes = compile_block(&b).expect("compile");
        println!(
            ";; {} ops, {} instructions, {} bytes\n{}",
            b.ops.len(),
            b.instruction_count,
            bytes.len(),
            wasmprinter::print_bytes(&bytes).expect("print")
        );
    }

    /// All blocks reachable from the program entry.
    fn reachable(mem: &mut Flat, program: &[u32]) -> Vec<rynarmic::BasicBlock> {
        let program_end = kernels::CODE + 4 * program.len() as u32;
        let mut pending = vec![kernels::CODE];
        let mut seen = std::collections::BTreeSet::new();
        let mut blocks = Vec::new();
        while let Some(pc) = pending.pop() {
            if pc < kernels::CODE || pc >= program_end || !seen.insert(pc) {
                continue;
            }
            let Some(Translation::Block(b)) =
                Some(block::translate(mem, pc, false).expect("translate"))
            else {
                continue;
            };
            pending.push(b.next_pc);
            for op in &b.ops {
                match op {
                    rynarmic::IrOp::Jump {
                        target: rynarmic::Value::Imm(t),
                    }
                    | rynarmic::IrOp::BranchConditional {
                        target: rynarmic::Value::Imm(t),
                        ..
                    } => pending.push(*t),
                    _ => {}
                }
            }
            blocks.push(b);
        }
        blocks
    }
}

#[cfg(feature = "wasm-backend")]
fn main() {
    inner::dump(&std::env::args().nth(1).unwrap_or_else(|| "memcpy".into()));
}

#[cfg(not(feature = "wasm-backend"))]
fn main() {
    eprintln!("run with --features wasm-backend");
}
