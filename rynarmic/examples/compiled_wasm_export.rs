//! Exports one genuinely compiled ARM kernel from `tests/support/prog/` as a wasm batch module.
//!
//! Usage: `cargo run --release --example compiled_wasm_export --features wasm-backend -- mix ../tools/wasm-bench/real/compiled-mix`

#[cfg(feature = "wasm-backend")]
mod inner {
    include!(concat!(env!("OUT_DIR"), "/compiled_bench.rs"));

    use std::fs;
    use std::path::Path;

    use rynarmic::Memory;
    use rynarmic::backend::wasm::{
        BatchOptions, RAM_SIZE, budget_addr, compile_batch_inline, cpsr_addr, fault_addr, r_addr,
    };
    use rynarmic::block::{self, Translation};
    use rynarmic::cpu::ExceptionKind;
    use rynarmic::ir::IrOp;

    const STACK: u32 = 0xF000;
    const STOP: u32 = 0x1F00;
    const DST: u32 = 0x4000;
    const SRC: u32 = 0x8000;
    const BUF: u32 = 0xC000;
    const COPY_WORDS: u32 = 4096;
    const BUF_WORDS: u32 = 256;
    const LIMIT: u64 = 40_000_000;
    // Longest non-zero path in GCC 15.3's __aeabi_uidiv, excluding the final SWI.
    const DIV_MAX_CHARGE: u32 = 197;

    #[derive(Clone)]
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

    struct Spec {
        args: [u32; 3],
        expected: u32,
        reset: Option<(u32, u32)>,
    }

    fn spec(kernel: &str) -> Spec {
        match kernel {
            "div" => Spec {
                args: [100_000, 0xDEAD_BEEF, 0],
                expected: 0x3584_5A8D,
                reset: None,
            },
            "copy" => Spec {
                args: [DST, SRC, COPY_WORDS],
                expected: 0x1D32_7000,
                reset: None,
            },
            "call" => Spec {
                args: [200_000, 0x1234_5678, 0],
                expected: 0xE808_2FD4,
                reset: None,
            },
            "mix" => Spec {
                args: [BUF, BUF_WORDS, 200],
                expected: 0x4B96_6AFF,
                reset: Some((BUF, BUF_WORDS * 4)),
            },
            "state" => Spec {
                args: [BUF, BUF_WORDS, 100],
                expected: 0x54AB_1B4C,
                reset: Some((BUF, BUF_WORDS * 4)),
            },
            "recursive" => Spec {
                args: [12, 0xA5A5_5A5A, 0],
                expected: 0xF5B4_1BD5,
                reset: None,
            },
            "stride" => Spec {
                args: [BUF, BUF_WORDS, 500],
                expected: 0x5287_49CB,
                reset: Some((BUF, BUF_WORDS * 4)),
            },
            "combined" => Spec {
                args: [BUF, BUF_WORDS, 64],
                expected: 0x0FD0_30EE,
                reset: Some((BUF, BUF_WORDS * 4)),
            },
            _ => panic!("unknown compiled kernel {kernel}"),
        }
    }

    fn mix32(mut x: u32) -> u32 {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7FEB_352D);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846C_A68B);
        x ^ (x >> 16)
    }

    fn reset_copy_source(mem: &mut [u8]) {
        for i in 0..COPY_WORDS {
            let value = i.wrapping_mul(2_654_435_761).to_le_bytes();
            let at = SRC as usize + i as usize * 4;
            mem[at..at + 4].copy_from_slice(&value);
        }
    }

    fn reset_buffer(mem: &mut [u8]) {
        for i in 0..BUF_WORDS {
            let value = mix32(0x9E37_79B9 ^ i).to_le_bytes();
            let at = BUF as usize + i as usize * 4;
            mem[at..at + 4].copy_from_slice(&value);
        }
    }

    fn plain_options() -> BatchOptions {
        BatchOptions {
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
        }
    }

    fn terminal_is_conditional(ops: &[IrOp]) -> bool {
        let Some(terminal) = ops.len().checked_sub(1) else {
            return false;
        };
        let mut i = 0;
        while i < ops.len() {
            if let IrOp::Cond { skip, .. } = ops[i] {
                let end = i + 1 + skip as usize;
                if terminal < end {
                    return true;
                }
                i = end;
            } else {
                i += 1;
            }
        }
        false
    }

    pub fn export(kernel: &str, out_dir: &str) {
        if !AVAILABLE {
            println!("no ARM cross toolchain, skipping {kernel}");
            return;
        }
        let Spec {
            args,
            expected,
            reset,
        } = spec(kernel);
        let entry = KERNEL_ENTRIES
            .iter()
            .find_map(|(label, entry)| (*label == kernel).then_some(*entry))
            .unwrap_or_else(|| panic!("missing compiled kernel {kernel}"));

        let mut ram = vec![0u8; RAM_SIZE as usize];
        ram[BASE as usize..BASE as usize + BLOB.len()].copy_from_slice(BLOB);
        ram[STOP as usize..STOP as usize + 4].copy_from_slice(&[0x00, 0x00, 0x00, 0xEF]);
        if kernel == "copy" {
            reset_copy_source(&mut ram);
        } else if reset.is_some() {
            reset_buffer(&mut ram);
        }
        let mut mem = Flat(ram.clone());

        let mut cpu = rynarmic::Cpu::new(mem.clone());
        cpu.state.set_pc(entry);
        cpu.state.set_reg(13, STACK);
        cpu.state.set_reg(14, STOP);
        cpu.state.set_reg(0, args[0]);
        cpu.state.set_reg(1, args[1]);
        cpu.state.set_reg(2, args[2]);
        let (instructions, result) = cpu.run_cached_counted(LIMIT);
        assert!(
            matches!(result, Err(ExceptionKind::SoftwareInterrupt(0))),
            "reference run failed: {result:?}"
        );
        assert_eq!(
            cpu.state.reg(0),
            expected,
            "reference checksum for {kernel}"
        );

        let image_end = BASE + BLOB.len() as u32;
        let valid_pc = |pc: u32| (ENTRY..image_end).contains(&pc);
        let mut pending = vec![entry];
        let mut visited = std::collections::BTreeSet::new();
        let mut blocks = Vec::new();
        while let Some(pc) = pending.pop() {
            if !valid_pc(pc) || !visited.insert(pc) {
                continue;
            }
            let b = match block::translate(&mut mem, pc, false)
                .unwrap_or_else(|error| panic!("translate block at {pc:#x}: {error:?}"))
            {
                Translation::Block(b) => b,
                Translation::SingleStep => {
                    panic!("reachable block at {pc:#x} needs single-stepping")
                }
            };
            // BL lowers to an LR write followed by Jump, so both sides are reachable.
            let calls = matches!(
                b.ops.get(b.ops.len().saturating_sub(2)),
                Some(IrOp::Alu { dst: Some(14), .. })
            );
            match b.ops.last() {
                Some(IrOp::Jump {
                    target: rynarmic::ir::Value::Imm(target),
                }) => {
                    pending.push(*target);
                    if calls {
                        pending.push(b.next_pc);
                    }
                }
                Some(IrOp::BranchConditional {
                    target: rynarmic::ir::Value::Imm(target),
                    ..
                }) => {
                    pending.push(*target);
                    pending.push(b.next_pc);
                }
                Some(IrOp::Swi { .. } | IrOp::Breakpoint { .. }) => {}
                Some(IrOp::JumpExchange { .. }) => {
                    // A block can contain guards and still end in an unconditional pop {pc}.
                    if terminal_is_conditional(&b.ops) {
                        pending.push(b.next_pc);
                    }
                }
                _ => pending.push(b.next_pc),
            }
            blocks.push(b);
        }
        blocks.sort_by_key(|b| b.start_pc);
        let base_pc = blocks.first().expect("at least one block").start_pc;

        let dir = Path::new(out_dir);
        fs::create_dir_all(dir).expect("create out dir");
        let best = compile_batch_inline(&blocks, base_pc, BatchOptions::default())
            .expect("compile best inline batch");
        let plain = compile_batch_inline(&blocks, base_pc, plain_options())
            .expect("compile plain inline batch");
        fs::write(dir.join("batch_inline_best.wasm"), &best).expect("write best batch");
        fs::write(dir.join("batch_inline_plain.wasm"), &plain).expect("write plain batch");
        let has_div_call = blocks.iter().any(|b| {
            b.ops.windows(2).any(|pair| {
                matches!(
                    pair,
                    [
                        IrOp::Alu { dst: Some(14), .. },
                        IrOp::Jump {
                            target: rynarmic::ir::Value::Imm(target)
                        }
                    ] if *target == DIV_HELPER
                )
            })
        });
        let native_div = has_div_call.then(|| {
            compile_batch_inline(
                &blocks,
                base_pc,
                BatchOptions {
                    native_wasm_div: true,
                    wasm_div_helper: DIV_HELPER,
                    wasm_div_charge: DIV_MAX_CHARGE,
                    ..BatchOptions::default()
                },
            )
            .expect("compile native-div inline batch")
        });
        if let Some(code) = &native_div {
            fs::write(dir.join("batch_inline_native_div.wasm"), code)
                .expect("write native-div batch");
        }
        fs::write(dir.join("ram.bin"), &ram).expect("write ram");

        let mut regs = [0u32; 16];
        regs[0] = args[0];
        regs[1] = args[1];
        regs[2] = args[2];
        regs[13] = STACK;
        regs[14] = STOP;
        let regs_json: Vec<String> = regs
            .iter()
            .enumerate()
            .map(|(r, v)| format!("{{\"r\":{r},\"v\":{v}}}"))
            .collect();
        let blocks_json: Vec<String> = blocks
            .iter()
            .map(|b| {
                format!(
                    "{{\"pc\":{},\"instr\":{},\"next\":{}}}",
                    b.start_pc, b.instruction_count, b.next_pc
                )
            })
            .collect();
        let reset_json = reset
            .map(|(off, len)| format!("[{{\"off\":{off},\"len\":{len}}}]"))
            .unwrap_or_else(|| "[]".into());
        let index = format!(
            "{{\"kernel\":\"compiled-{kernel}\",\"entry\":{entry},\"stop\":{STOP},\"r_base\":{},\"cpsr_off\":{},\"budget_off\":{},\
             \"fault_off\":{},\"ram_size\":{RAM_SIZE},\"instructions\":{instructions},\"checksum\":{expected},\
             \"reset_regions\":{reset_json},\"blocks\":[{}],\"regs\":[{}]}}",
            r_addr(0),
            cpsr_addr(),
            budget_addr(),
            fault_addr(),
            blocks_json.join(","),
            regs_json.join(",")
        );
        fs::write(dir.join("index.json"), index).expect("write index");
        println!(
            "compiled-{kernel}: {} blocks, {instructions} instructions, best {} bytes, plain {} bytes, native-div {} -> {out_dir}",
            blocks.len(),
            best.len(),
            plain.len(),
            native_div
                .as_ref()
                .map(|code| code.len().to_string())
                .unwrap_or_else(|| "-".into())
        );
    }
}

#[cfg(feature = "wasm-backend")]
fn main() {
    let kernel = std::env::args().nth(1).unwrap_or_else(|| "mix".into());
    let out = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "../tools/wasm-bench/real/compiled-mix".into());
    inner::export(&kernel, &out);
}

#[cfg(not(feature = "wasm-backend"))]
fn main() {
    eprintln!("run with --features wasm-backend");
}
