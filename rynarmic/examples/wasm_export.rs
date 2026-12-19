//! Exports the reachable blocks of a hand-assembled kernel as separate wasm
//! modules plus an `index.json` describing the entry state, so the emitted code
//! can be timed in a real engine instead of a byte count.
//!
//! `cargo run --example wasm_export --features wasm-backend -- memcpy ../tools/wasm-bench/real`

#[cfg(feature = "wasm-backend")]
#[path = "../tests/support/kernels.rs"]
pub mod kernels;

#[cfg(feature = "wasm-backend")]
mod inner {
    use super::kernels;

    use std::fs;
    use std::path::Path;

    use rynarmic::Memory;
    use rynarmic::backend::wasm::{
        BatchOptions, RAM_SIZE, budget_addr, compile_batch, compile_batch_inline,
        compile_batch_inline_sustained, compile_block, compile_repeat_wrapper,
        compile_sustained_wrapper, cpsr_addr, fault_addr, r_addr,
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

    pub fn export(which: &str, out_dir: &str) {
        let (program, regs): (Vec<u32>, Vec<(u32, u32)>) = match which {
            "loop" => (kernels::countdown_program(), vec![(2, 5_000_000)]),
            "read4" => (
                kernels::read4_program(),
                vec![(1, kernels::SRC), (2, 5_000_000), (3, 0), (4, 0)],
            ),
            "udiv" => (
                kernels::udiv_program(),
                // dividend / divisor / accumulator scratch
                vec![(0, 100_000), (1, 7), (2, 0), (3, 0), (4, 0)],
            ),
            "udiv-long" => (
                kernels::udiv_long_program(64),
                vec![(0, 123), (1, 7), (2, 0), (3, 0), (4, 0)],
            ),
            "cross-loop" => (
                kernels::cross_loop_program(),
                vec![(2, 0), (3, 0), (4, 5_000_000)],
            ),
            "call" => (
                kernels::call_program_with_function(),
                vec![(4, 200), (5, 0), (0, 0)],
            ),
            "memcpy-tail" => (
                kernels::memcpy_tail_program(),
                vec![(0, kernels::DST), (1, kernels::SRC), (2, 2_000)],
            ),
            _ => (
                kernels::memcpy_program(),
                // destination, source, word count (a multiple of four)
                vec![(0, kernels::DST), (1, kernels::SRC), (2, 2_000)],
            ),
        };

        let mut mem = Flat(vec![0; RAM_SIZE as usize]);
        for (i, word) in program.iter().enumerate() {
            let at = kernels::CODE as usize + 4 * i;
            mem.0[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        // Give the copy kernel a recognisable source buffer.
        for i in 0..(RAM_SIZE as usize - kernels::SRC as usize).min(8 * 1024) {
            mem.0[kernels::SRC as usize + i] = (i % 251) as u8;
        }

        let dir = Path::new(out_dir);
        fs::create_dir_all(dir).expect("create out dir");

        let program_end = kernels::CODE + 4 * program.len() as u32;
        let mut pending = vec![kernels::CODE];
        let mut visited = std::collections::BTreeSet::new();
        let mut entries = Vec::new();
        let mut batch_blocks = Vec::new();
        while let Some(pc) = pending.pop() {
            if pc < kernels::CODE || pc >= program_end || !visited.insert(pc) {
                continue;
            }
            let Some(Translation::Block(b)) =
                Some(block::translate(&mut mem, pc, false).expect("translate"))
            else {
                continue;
            };
            let code = compile_block(&b).expect("compile");
            // A block that only branches to itself is a halt stub (`b .`), not
            // work. Leaving it out of the batch means the guest pc walks off the
            // batch, the miss arm hands it back, and a timing run ends on the
            // kernel's real instruction count instead of spinning out the
            // budget — which would otherwise dominate every measurement.
            let halt = matches!(
                b.ops.as_slice(),
                [rynarmic::IrOp::Jump { target: rynarmic::Value::Imm(t) }] if *t == b.start_pc
            );
            if halt {
                println!(
                    "{which}: halt stub at {:#x} left out of the batch",
                    b.start_pc
                );
                continue;
            }
            batch_blocks.push(b.clone());
            let file = format!("blk_{pc:08x}.wasm");
            fs::write(dir.join(&file), &code).expect("write block");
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
            entries.push(format!(
                "{{\"pc\":{pc},\"file\":\"{file}\",\"instr\":{},\"next\":{},\"bytes\":{}}}",
                b.instruction_count,
                b.next_pc,
                code.len()
            ));
        }

        if let Ok(batch) = compile_batch(&batch_blocks, kernels::CODE) {
            fs::write(dir.join("batch.wasm"), &batch).expect("write batch");
            println!("{which}: batch module {} bytes", batch.len());
        }
        // The inline batch keeps the registers in locals for the whole call. This
        // baseline disables every optional fusion so later variants differ only by their named switch.
        let plain = BatchOptions {
            fuse_self_loops: false,
            fuse_cross_loops: false,
            selective_flags: false,
            deferred_flags: false,
            slice_instructions: None,
            branch_hints: false,
            slim_flag_bits: false,
            merge_memory_guards: false,
            merge_memory_writebacks: false,
            simd_memory: false,
            defer_simd_extracts: false,
            fuse_call_returns: false,
            fuse_cond_regions: false,
            branchless_cond_alu: false,
            specialize_loop_tail: false,
            native_wasm_div: false,
            wasm_div_helper: 0,
            wasm_div_charge: 0,
        };
        if let Ok(inline) = compile_batch_inline(&batch_blocks, kernels::CODE, plain) {
            fs::write(dir.join("batch_inline.wasm"), &inline).expect("write inline batch");
            println!("{which}: inline batch module {} bytes", inline.len());
        }
        // Same core, but every flag write computes only the bits the block still reads
        // for comparison with the eager flag writer.
        if let Ok(selective) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                fuse_self_loops: false,
                fuse_cross_loops: false,
                selective_flags: true,
                deferred_flags: false,
                slice_instructions: None,
                branch_hints: false,
                slim_flag_bits: false,
                merge_memory_guards: false,
                merge_memory_writebacks: false,
                simd_memory: false,
                defer_simd_extracts: false,
                fuse_call_returns: false,
                fuse_cond_regions: false,
                branchless_cond_alu: false,
                specialize_loop_tail: false,
                native_wasm_div: false,
                wasm_div_helper: 0,
                wasm_div_charge: 0,
            },
        ) {
            fs::write(dir.join("batch_inline_live.wasm"), &selective)
                .expect("write selective inline batch");
            println!("{which}: selective inline module {} bytes", selective.len());
        }
        // Same core, but a self-looping block keeps its trip inside one wasm
        // `loop` to avoid per-iteration dispatcher overhead.
        let fus = BatchOptions {
            fuse_self_loops: true,
            fuse_cross_loops: false,
            selective_flags: false,
            deferred_flags: false,
            slice_instructions: None,
            branch_hints: false,
            slim_flag_bits: false,
            merge_memory_guards: false,
            merge_memory_writebacks: false,
            simd_memory: false,
            defer_simd_extracts: false,
            fuse_call_returns: false,
            fuse_cond_regions: false,
            branchless_cond_alu: false,
            specialize_loop_tail: false,
            native_wasm_div: false,
            wasm_div_helper: 0,
            wasm_div_charge: 0,
        };
        if let Ok(fused) = compile_batch_inline(&batch_blocks, kernels::CODE, fus) {
            fs::write(dir.join("batch_inline_fuse.wasm"), &fused)
                .expect("write fused inline batch");
            println!("{which}: fused inline module {} bytes", fused.len());
        }
        // Fused + selective with eager flag writes, for comparison with deferred flags.
        if let Ok(flags) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                fuse_self_loops: true,
                fuse_cross_loops: false,
                selective_flags: true,
                deferred_flags: false,
                slice_instructions: None,
                branch_hints: false,
                slim_flag_bits: false,
                merge_memory_guards: false,
                merge_memory_writebacks: false,
                simd_memory: false,
                defer_simd_extracts: false,
                fuse_call_returns: false,
                fuse_cond_regions: false,
                branchless_cond_alu: false,
                specialize_loop_tail: false,
                native_wasm_div: false,
                wasm_div_helper: 0,
                wasm_div_charge: 0,
            },
        ) {
            fs::write(dir.join("batch_inline_flags.wasm"), &flags)
                .expect("write eager-flags inline batch");
            println!("{which}: eager-flags inline module {} bytes", flags.len());
        }
        // Flags stay in locals until something reads them, one switch away from
        // the eager `batch_inline_flags.wasm` variant.
        if let Ok(deferred) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                fuse_self_loops: true,
                fuse_cross_loops: false,
                selective_flags: true,
                deferred_flags: true,
                slice_instructions: None,
                branch_hints: false,
                slim_flag_bits: false,
                merge_memory_guards: false,
                merge_memory_writebacks: false,
                simd_memory: false,
                defer_simd_extracts: false,
                fuse_call_returns: false,
                fuse_cond_regions: false,
                branchless_cond_alu: false,
                specialize_loop_tail: false,
                native_wasm_div: false,
                wasm_div_helper: 0,
                wasm_div_charge: 0,
            },
        ) {
            fs::write(dir.join("batch_inline_defer.wasm"), &deferred)
                .expect("write deferred inline batch");
            println!("{which}: deferred inline module {} bytes", deferred.len());
        }
        // The shipping configuration, including measured cross-loop fusion.
        if let Ok(best) =
            compile_batch_inline(&batch_blocks, kernels::CODE, BatchOptions::default())
        {
            fs::write(dir.join("batch_inline_best.wasm"), &best).expect("write best inline batch");
            println!("{which}: best inline module {} bytes", best.len());
        }
        let mut initial_regs = [0u32; 16];
        for &(reg, value) in &regs {
            initial_regs[reg as usize] = value;
        }
        let sustained = compile_sustained_wrapper(&initial_regs, 0);
        fs::write(dir.join("batch_inline_sustained.wasm"), &sustained)
            .expect("write wasm-side sustained driver");
        println!("{which}: sustained driver module {} bytes", sustained.len());
        let fused = compile_batch_inline_sustained(
            &batch_blocks,
            kernels::CODE,
            BatchOptions::default(),
            &initial_regs,
            0,
        )
        .expect("fused sustained driver");
        fs::write(dir.join("batch_inline_fused.wasm"), &fused)
            .expect("write fused sustained driver");
        println!(
            "{which}: fused sustained driver module {} bytes",
            fused.len()
        );
        if which == "udiv" {
            let repeat = compile_repeat_wrapper(&initial_regs);
            fs::write(dir.join("batch_inline_repeat64.wasm"), &repeat)
                .expect("write wasm-side repeat wrapper");
            println!("{which}: repeat wrapper module {} bytes", repeat.len());
        }
        if let Ok(no_tail) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                specialize_loop_tail: false,
                native_wasm_div: false,
                wasm_div_helper: 0,
                wasm_div_charge: 0,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_notail.wasm"), &no_tail)
                .expect("write pre-loop-tail inline batch");
            println!(
                "{which}: pre-loop-tail inline module {} bytes",
                no_tail.len()
            );
        }
        if let Ok(no_call) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                fuse_call_returns: false,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_nocallfuse.wasm"), &no_call)
                .expect("write pre-call-fusion inline batch");
            println!(
                "{which}: pre-call-fusion inline module {} bytes",
                no_call.len()
            );
        }
        if let Ok(call) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                fuse_call_returns: true,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_callfuse.wasm"), &call)
                .expect("write call-fused inline batch");
            println!("{which}: call-fused inline module {} bytes", call.len());
        }
        if let Ok(cond) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                fuse_cond_regions: true,
                specialize_loop_tail: false,
                native_wasm_div: false,
                wasm_div_helper: 0,
                wasm_div_charge: 0,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_condfuse.wasm"), &cond)
                .expect("write Cond-fused inline batch");
            println!("{which}: Cond-fused inline module {} bytes", cond.len());
        }
        if let Ok(select) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                branchless_cond_alu: true,
                specialize_loop_tail: false,
                native_wasm_div: false,
                wasm_div_helper: 0,
                wasm_div_charge: 0,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_select.wasm"), &select)
                .expect("write branchless-Cond inline batch");
            println!(
                "{which}: branchless-Cond inline module {} bytes",
                select.len()
            );
        }
        if let Ok(tail) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                specialize_loop_tail: true,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_tail.wasm"), &tail)
                .expect("write loop-tail-specialized inline batch");
            println!(
                "{which}: loop-tail-specialized inline module {} bytes",
                tail.len()
            );
        }
        // Explicit cross-loop arm for A/B. It is byte-identical to `best` on
        // kernels without a matching two-block cycle.
        if let Ok(cross) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                fuse_cross_loops: true,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_cross.wasm"), &cross).expect("write cross-loop batch");
            println!("{which}: cross-loop inline module {} bytes", cross.len());
        }
        if let Ok(guarded) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                merge_memory_guards: true,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_guard.wasm"), &guarded).expect("write guarded batch");
            println!(
                "{which}: merged-guard inline module {} bytes",
                guarded.len()
            );
        }
        if let Ok(noguard) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                merge_memory_guards: false,
                merge_memory_writebacks: false,
                simd_memory: false,
                defer_simd_extracts: false,
                fuse_call_returns: false,
                fuse_cond_regions: false,
                branchless_cond_alu: false,
                specialize_loop_tail: false,
                native_wasm_div: false,
                wasm_div_helper: 0,
                wasm_div_charge: 0,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_noguard.wasm"), &noguard)
                .expect("write noguard batch");
            println!("{which}: noguard inline module {} bytes", noguard.len());
        }
        if let Ok(nowriteback) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                merge_memory_writebacks: false,
                simd_memory: false,
                defer_simd_extracts: false,
                fuse_call_returns: false,
                fuse_cond_regions: false,
                branchless_cond_alu: false,
                specialize_loop_tail: false,
                native_wasm_div: false,
                wasm_div_helper: 0,
                wasm_div_charge: 0,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_nowriteback.wasm"), &nowriteback)
                .expect("write unmerged-writeback batch");
            println!(
                "{which}: unmerged-writeback inline module {} bytes",
                nowriteback.len()
            );
        }
        if let Ok(writeback) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                merge_memory_writebacks: true,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_writeback.wasm"), &writeback)
                .expect("write merged-writeback batch");
            println!(
                "{which}: merged-writeback inline module {} bytes",
                writeback.len()
            );
        }
        if let Ok(simd) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                simd_memory: true,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_simd.wasm"), &simd).expect("write SIMD inline batch");
            println!("{which}: SIMD inline module {} bytes", simd.len());
        }
        if let Ok(simd_defer) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                simd_memory: true,
                defer_simd_extracts: true,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_simd_defer.wasm"), &simd_defer)
                .expect("write deferred-SIMD inline batch");
            println!(
                "{which}: deferred-SIMD inline module {} bytes",
                simd_defer.len()
            );
        }
        if let Ok(slim) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                slim_flag_bits: true,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_slim.wasm"), &slim).expect("write slim batch");
            println!("{which}: slim-flag inline module {} bytes", slim.len());
        }
        if let Ok(hinted) = compile_batch_inline(
            &batch_blocks,
            kernels::CODE,
            BatchOptions {
                branch_hints: true,
                ..BatchOptions::default()
            },
        ) {
            fs::write(dir.join("batch_inline_hint.wasm"), &hinted).expect("write hinted batch");
            println!("{which}: hinted inline module {} bytes", hinted.len());
        }
        for (label, slice) in [("8k", 8_192), ("64k", 65_536), ("1m", 1_048_576)] {
            let file = format!("batch_inline_slice{label}.wasm");
            if let Ok(sliced) = compile_batch_inline(
                &batch_blocks,
                kernels::CODE,
                BatchOptions {
                    slice_instructions: Some(slice),
                    ..BatchOptions::default()
                },
            ) {
                fs::write(dir.join(&file), &sliced).expect("write sliced inline batch");
                println!("{which}: {file} {} bytes", sliced.len());
            }
        }
        fs::write(dir.join("ram.bin"), &mem.0).expect("write ram");
        let regs_json: Vec<String> = regs
            .iter()
            .map(|(r, v)| format!("{{\"r\":{r},\"v\":{v}}}"))
            .collect();
        let index = format!(
            "{{\"kernel\":\"{which}\",\"entry\":{},\"r_base\":{},\"cpsr_off\":{},\"budget_off\":{},\
             \"fault_off\":{},\"ram_size\":{},\"blocks\":[{}],\"regs\":[{}]}}",
            kernels::CODE,
            r_addr(0),
            cpsr_addr(),
            budget_addr(),
            fault_addr(),
            RAM_SIZE,
            entries.join(","),
            regs_json.join(",")
        );
        fs::write(dir.join("index.json"), index).expect("write index");
        println!("{which}: {} blocks exported to {out_dir}", entries.len());
    }
}

#[cfg(feature = "wasm-backend")]
fn main() {
    let which = std::env::args().nth(1).unwrap_or_else(|| "memcpy".into());
    let out = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "../tools/wasm-bench/real".into());
    inner::export(&which, &out);
}

#[cfg(not(feature = "wasm-backend"))]
fn main() {
    eprintln!("run with --features wasm-backend");
}
