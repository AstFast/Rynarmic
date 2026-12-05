//! Measured throughput of genuinely compiled ARM kernels (`arm-none-eabi-gcc -O2`).
//!
//! Usage: `cargo run --release --example compiled_bench`
//! Set `RYNARMIC_X64_NATIVE_DIV=1` to also measure the opt-in host-division path against the same
//! reference guest instruction count. `RYNARMIC_X64_FUSE_NATIVE_DIV=1` additionally fuses an eligible
//! native-div call with its returning self-loop continuation. `RYNARMIC_X64_HOT_BACKEDGES=1`
//! keeps fused self-loop flags in host registers across the backedge; `RYNARMIC_X64_HOT_BACKEDGES_AB=1`
//! runs a same-binary A/B/B/A plus A/A comparison. `RYNARMIC_X64_UNROLL_CALL_AB=1` compares one
//! duplicated fused call self-loop against the otherwise identical options. `RYNARMIC_X64_DISPATCH_AB=1`
//! compares the eight-way dispatch table against the same accepted call/flag options. `RYNARMIC_X64_SHIFT_XOR_AB=1`
//! isolates the shift/XOR leaf fusion on top of those options. `RYNARMIC_X64_CALL_LOOP_AB=1`
//! compares resident call-loop registers against that accepted baseline. Without a toolchain it
//! says so and exits (`build.rs` does not fail).
//!
//! Unlike `real_code.rs`, whose kernels are hand-assembled and merely close in shape, this is machine code a compiler really produced:
//! the block boundaries, the register allocation and the `__aeabi_uidiv` calls are all real.

include!(concat!(env!("OUT_DIR"), "/compiled_bench.rs"));

use std::time::{Duration, Instant};

use rynarmic::backend::X64Options;
use rynarmic::{Cpu, Memory, cpu::ExceptionKind, memory::SimpleMemory};

const MEMORY_SIZE: usize = 0x1_0000;
const STACK: u32 = 0xF000;
const STOP: u32 = 0xFF00;
const DST: u32 = 0x4000;
const SRC: u32 = 0x8000;
const BUF: u32 = 0xC000;
const COPY_WORDS: u32 = 4096;
const BUF_WORDS: u32 = 256;
const LIMIT: u64 = 40_000_000;
const ROUNDS: usize = 5;
const DIV_MAX_CHARGE: u32 = 197;

fn kernel_entry(name: &str) -> u32 {
    KERNEL_ENTRIES
        .iter()
        .find_map(|(label, entry)| (*label == name).then_some(*entry))
        .unwrap_or_else(|| panic!("missing compiled kernel {name}"))
}

fn new_cpu(jit: bool) -> Cpu<SimpleMemory> {
    let mut memory = SimpleMemory::new(0, MEMORY_SIZE);
    memory.write_bytes(BASE, BLOB);
    memory.write_bytes(STOP, &[0x00, 0x00, 0x00, 0xEF]);
    let mut cpu = Cpu::new(memory);
    cpu.set_jit_enabled(jit);
    cpu
}

fn enter(cpu: &mut Cpu<SimpleMemory>, entry: u32, args: [u32; 3]) {
    cpu.state.set_pc(entry);
    cpu.state.set_reg(13, STACK);
    cpu.state.set_reg(14, STOP);
    cpu.state.set_reg(0, args[0]);
    cpu.state.set_reg(1, args[1]);
    cpu.state.set_reg(2, args[2]);
}

fn mix32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

fn reset_buffer(cpu: &mut Cpu<SimpleMemory>) {
    for i in 0..BUF_WORDS {
        cpu.memory.write_u32(BUF + i * 4, mix32(0x9E37_79B9 ^ i));
    }
}

fn reset_copy_source(cpu: &mut Cpu<SimpleMemory>) {
    for i in 0..COPY_WORDS {
        cpu.memory
            .write_u32(SRC + i * 4, i.wrapping_mul(2_654_435_761));
    }
}

/// Runs once and returns `(elapsed, instruction count reported by the JIT path, checksum)`.
///
/// The single-step path's count is not measured separately: for one piece of code and one input the executed count is deterministic,
/// so the JIT's number is used for both arms, which is what makes them comparable.
fn once(cpu: &mut Cpu<SimpleMemory>, entry: u32, args: [u32; 3]) -> (Duration, u64, u32) {
    enter(cpu, entry, args);
    let start = Instant::now();
    let (elapsed, count) = if cpu.jit_enabled() {
        let (executed, result) = cpu.run_cached_counted(LIMIT);
        assert!(
            matches!(result, Err(ExceptionKind::SoftwareInterrupt(0))),
            "the kernel should end with swi #0, got {result:?}"
        );
        (start.elapsed(), executed)
    } else {
        let result = cpu.run(LIMIT);
        assert!(
            matches!(result, Err(ExceptionKind::SoftwareInterrupt(0))),
            "the kernel should end with swi #0, got {result:?}"
        );
        (start.elapsed(), 0)
    };
    (elapsed, count, cpu.state.reg(0))
}

fn report(name: &str, kernel: &str, args: [u32; 3], prep: impl Fn(&mut Cpu<SimpleMemory>)) {
    let entry = kernel_entry(kernel);
    let mut cpu = new_cpu(true);
    prep(&mut cpu);
    let (_, count, checksum) = once(&mut cpu, entry, args);
    let blocks = cpu.compiled_block_count();
    let fallback = cpu.cached_block_count().saturating_sub(blocks);
    let mut best_jit = Duration::MAX;
    for _ in 0..ROUNDS {
        prep(&mut cpu);
        let (elapsed, _, actual) = once(&mut cpu, entry, args);
        assert_eq!(actual, checksum, "{name} changed checksum between runs");
        best_jit = best_jit.min(elapsed);
    }

    let to_mips = |best: Duration| count as f64 / best.as_secs_f64() / 1_000_000.0;

    if std::env::var_os("RYNARMIC_X64_FALLTHROUGH").is_some() {
        if std::env::var_os("RYNARMIC_X64_AB").is_some() {
            let mut baseline = new_cpu(true);
            let mut fused = new_cpu(true);
            fused.set_x64_options(X64Options {
                fuse_fallthrough: true,
                ..X64Options::default()
            });
            let mut a = Vec::new();
            let mut b = Vec::new();
            for cpu in [&mut baseline, &mut fused] {
                prep(cpu);
                let (_, _, actual) = once(cpu, entry, args);
                assert_eq!(actual, checksum, "paired warmup checksum for {name}");
            }
            for round in 0..12 {
                let order = if round % 4 == 2 {
                    [false, true]
                } else {
                    [true, false]
                };
                for use_fused in order {
                    let cpu = if use_fused { &mut fused } else { &mut baseline };
                    prep(cpu);
                    let (elapsed, _, actual) = once(cpu, entry, args);
                    assert_eq!(actual, checksum, "paired checksum for {name}");
                    if use_fused {
                        b.push(elapsed);
                    } else {
                        a.push(elapsed);
                    }
                }
            }
            a.sort();
            b.sort();
            let ratio = a[a.len() / 2].as_secs_f64() / b[b.len() / 2].as_secs_f64();
            let aa = (a[a.len() / 10].as_secs_f64() / a[a.len() / 2].as_secs_f64())
                .max(a[a.len() * 9 / 10].as_secs_f64() / a[a.len() / 2].as_secs_f64());
            println!(
                "  fallthrough paired median {ratio:.3}x; A/A p10-p90 {:.3}x; A={:.1} B={:.1} MIPS; checksum={checksum:08X}",
                aa.max(1.0 / aa),
                count as f64 / a[a.len() / 2].as_secs_f64() / 1_000_000.0,
                count as f64 / b[b.len() / 2].as_secs_f64() / 1_000_000.0,
            );
        } else {
            let mut cpu = new_cpu(true);
            cpu.set_x64_options(X64Options {
                fuse_fallthrough: true,
                ..X64Options::default()
            });
            prep(&mut cpu);
            let (_, _, actual) = once(&mut cpu, entry, args);
            assert_eq!(actual, checksum, "fallthrough fusion disagrees for {name}");
            let mut best_fused = Duration::MAX;
            for _ in 0..ROUNDS {
                prep(&mut cpu);
                let (elapsed, _, actual) = once(&mut cpu, entry, args);
                assert_eq!(actual, checksum, "{name} changed fallthrough checksum");
                best_fused = best_fused.min(elapsed);
            }
            let fused = count as f64 / best_fused.as_secs_f64() / 1_000_000.0;
            println!(
                "  fallthrough {fused:>7.1} MIPS ({:>5.2}x)   reference-checksum={checksum:08X}",
                fused / to_mips(best_jit),
            );
        }
    }

    if std::env::var_os("RYNARMIC_X64_FUSE_CALLS").is_some() {
        if std::env::var_os("RYNARMIC_X64_AB").is_some() {
            let mut baseline = new_cpu(true);
            let mut fused = new_cpu(true);
            fused.set_x64_options(X64Options {
                fuse_call_returns: true,
                fuse_hot_backedges: std::env::var_os("RYNARMIC_X64_HOT_BACKEDGES").is_some(),
                ..X64Options::default()
            });
            let mut a = Vec::new();
            let mut b = Vec::new();
            for cpu in [&mut baseline, &mut fused] {
                prep(cpu);
                let (_, _, actual) = once(cpu, entry, args);
                assert_eq!(actual, checksum, "paired warmup checksum for {name}");
            }
            for round in 0..12 {
                let order = if round % 4 == 2 {
                    [false, true]
                } else {
                    [true, false]
                };
                for use_fused in order {
                    let cpu = if use_fused { &mut fused } else { &mut baseline };
                    prep(cpu);
                    let (elapsed, _, actual) = once(cpu, entry, args);
                    assert_eq!(actual, checksum, "paired checksum for {name}");
                    if use_fused {
                        b.push(elapsed);
                    } else {
                        a.push(elapsed);
                    }
                }
            }
            a.sort();
            b.sort();
            let ratio = a[a.len() / 2].as_secs_f64() / b[b.len() / 2].as_secs_f64();
            let aa = (a[a.len() / 10].as_secs_f64() / a[a.len() / 2].as_secs_f64())
                .max(a[a.len() * 9 / 10].as_secs_f64() / a[a.len() / 2].as_secs_f64());
            println!(
                "  paired A/B/B/A median {ratio:.3}x; A/A p10-p90 {:.3}x; A={:.1} B={:.1} MIPS; checksum={checksum:08X}",
                aa.max(1.0 / aa),
                count as f64 / a[a.len() / 2].as_secs_f64() / 1_000_000.0,
                count as f64 / b[b.len() / 2].as_secs_f64() / 1_000_000.0,
            );
        } else {
            let mut cpu = new_cpu(true);
            cpu.set_x64_options(X64Options {
                fuse_call_returns: true,
                ..X64Options::default()
            });
            prep(&mut cpu);
            let (_, _, actual) = once(&mut cpu, entry, args);
            assert_eq!(actual, checksum, "call fusion disagrees for {name}");
            let mut best_fused = Duration::MAX;
            for _ in 0..ROUNDS {
                prep(&mut cpu);
                let (elapsed, _, actual) = once(&mut cpu, entry, args);
                assert_eq!(
                    actual, checksum,
                    "{name} changed fused checksum between runs"
                );
                best_fused = best_fused.min(elapsed);
            }
            let fused = count as f64 / best_fused.as_secs_f64() / 1_000_000.0;
            println!(
                "  call-fuse {fused:>7.1} MIPS ({:>5.2}x)   reference-checksum={checksum:08X}",
                fused / to_mips(best_jit),
            );
        }
    }

    if std::env::var_os("RYNARMIC_X64_HOT_BACKEDGES_AB").is_some()
        || std::env::var_os("RYNARMIC_X64_MEMORY_SLOW_AB").is_some()
        || std::env::var_os("RYNARMIC_X64_COMPACT_FLAGS_AB").is_some()
        || std::env::var_os("RYNARMIC_X64_UNROLL_CALL_AB").is_some()
        || std::env::var_os("RYNARMIC_X64_DISPATCH_AB").is_some()
        || std::env::var_os("RYNARMIC_X64_JUMP_THROUGH_AB").is_some()
        || std::env::var_os("RYNARMIC_X64_SHIFT_XOR_AB").is_some()
        || std::env::var_os("RYNARMIC_X64_CALL_LOOP_AB").is_some()
        || std::env::var_os("RYNARMIC_X64_CALL_BUDGET_LIMIT_AB").is_some()
        || std::env::var_os("RYNARMIC_X64_SCALED_ADDRESS_AB").is_some()
    {
        let memory_ab = std::env::var_os("RYNARMIC_X64_MEMORY_SLOW_AB").is_some();
        let compact_flags_ab = std::env::var_os("RYNARMIC_X64_COMPACT_FLAGS_AB").is_some();
        let unroll_call_ab = std::env::var_os("RYNARMIC_X64_UNROLL_CALL_AB").is_some();
        let dispatch_ab = std::env::var_os("RYNARMIC_X64_DISPATCH_AB").is_some();
        let jump_through_ab = std::env::var_os("RYNARMIC_X64_JUMP_THROUGH_AB").is_some();
        let shift_xor_ab = std::env::var_os("RYNARMIC_X64_SHIFT_XOR_AB").is_some();
        let call_loop_ab = std::env::var_os("RYNARMIC_X64_CALL_LOOP_AB").is_some();
        let budget_limit_ab = std::env::var_os("RYNARMIC_X64_CALL_BUDGET_LIMIT_AB").is_some();
        let scaled_address_ab = std::env::var_os("RYNARMIC_X64_SCALED_ADDRESS_AB").is_some();
        let experiment = if scaled_address_ab {
            "x64-scaled-u32-address"
        } else if budget_limit_ab {
            "x64-call-loop-budget-limit"
        } else if call_loop_ab {
            "x64-call-loop-leaf"
        } else if shift_xor_ab {
            "x64-shift-xor-leaf"
        } else if dispatch_ab {
            "x64-dispatch-table"
        } else if jump_through_ab {
            "x64-jump-through"
        } else if unroll_call_ab {
            "unroll-call-selfloop"
        } else if compact_flags_ab {
            "compact-flag-descriptors"
        } else if memory_ab {
            "memory-slow"
        } else {
            "hot-backedge"
        };
        let common = X64Options {
            fuse_call_returns: true,
            fuse_fallthrough: std::env::var_os("RYNARMIC_X64_FALLTHROUGH").is_some(),
            native_x64_div: std::env::var_os("RYNARMIC_X64_NATIVE_DIV").is_some(),
            x64_div_helper: DIV_HELPER,
            x64_div_charge: DIV_MAX_CHARGE,
            x64_dispatch_tables: dispatch_ab
                || jump_through_ab
                || shift_xor_ab
                || call_loop_ab
                || budget_limit_ab
                || scaled_address_ab,
            fuse_native_div_returns: std::env::var_os("RYNARMIC_X64_FUSE_NATIVE_DIV").is_some(),
            ..X64Options::default()
        };
        let mut baseline = new_cpu(true);
        let mut hot = new_cpu(true);
        let accepted = compact_flags_ab
            || unroll_call_ab
            || dispatch_ab
            || jump_through_ab
            || shift_xor_ab
            || call_loop_ab
            || budget_limit_ab
            || scaled_address_ab;
        baseline.set_x64_options(X64Options {
            fuse_hot_backedges: true,
            out_of_line_memory_slow: memory_ab,
            compact_flag_descriptors: accepted,
            x64_dispatch_tables: dispatch_ab
                || jump_through_ab
                || shift_xor_ab
                || call_loop_ab
                || budget_limit_ab
                || scaled_address_ab,
            unroll_fused_call_selfloops: unroll_call_ab
                || dispatch_ab
                || jump_through_ab
                || shift_xor_ab
                || call_loop_ab
                || budget_limit_ab
                || scaled_address_ab,
            x64_shift_xor_leaf: shift_xor_ab
                || jump_through_ab
                || call_loop_ab
                || budget_limit_ab
                || scaled_address_ab,
            x64_call_loop_leaf: call_loop_ab
                || jump_through_ab
                || budget_limit_ab
                || scaled_address_ab,
            x64_jump_through: jump_through_ab || budget_limit_ab || scaled_address_ab,
            x64_call_loop_budget_limit: budget_limit_ab || scaled_address_ab,
            x64_scaled_u32_address: scaled_address_ab,
            ..common
        });
        hot.set_x64_options(X64Options {
            fuse_hot_backedges: true,
            out_of_line_memory_slow: memory_ab,
            compact_flag_descriptors: accepted,
            unroll_fused_call_selfloops: unroll_call_ab
                || dispatch_ab
                || jump_through_ab
                || shift_xor_ab
                || call_loop_ab
                || budget_limit_ab
                || scaled_address_ab,
            x64_dispatch_tables: dispatch_ab
                || jump_through_ab
                || shift_xor_ab
                || call_loop_ab
                || budget_limit_ab
                || scaled_address_ab,
            x64_jump_through: jump_through_ab || budget_limit_ab || scaled_address_ab,
            x64_shift_xor_leaf: shift_xor_ab
                || jump_through_ab
                || call_loop_ab
                || budget_limit_ab
                || scaled_address_ab,
            x64_call_loop_leaf: call_loop_ab
                || jump_through_ab
                || budget_limit_ab
                || scaled_address_ab,
            x64_call_loop_budget_limit: budget_limit_ab || scaled_address_ab,
            x64_scaled_u32_address: scaled_address_ab,
            ..common
        });
        let mut a = Vec::new();
        let mut b = Vec::new();
        for cpu in [&mut baseline, &mut hot] {
            prep(cpu);
            let (_, _, actual) = once(cpu, entry, args);
            assert_eq!(actual, checksum, "{experiment} warmup checksum for {name}");
        }
        for round in 0..12 {
            let order = if round % 4 == 2 {
                [false, true]
            } else {
                [true, false]
            };
            for use_hot in order {
                let cpu = if use_hot { &mut hot } else { &mut baseline };
                prep(cpu);
                let (elapsed, _, actual) = once(cpu, entry, args);
                assert_eq!(actual, checksum, "{experiment} paired checksum for {name}");
                if use_hot {
                    b.push(elapsed);
                } else {
                    a.push(elapsed);
                }
            }
        }
        a.sort();
        b.sort();
        let ratio = a[a.len() / 2].as_secs_f64() / b[b.len() / 2].as_secs_f64();
        let aa = (a[a.len() / 10].as_secs_f64() / a[a.len() / 2].as_secs_f64())
            .max(a[a.len() * 9 / 10].as_secs_f64() / a[a.len() / 2].as_secs_f64());
        println!(
            "  {experiment} paired A/B/B/A median {ratio:.3}x; A/A p10-p90 {:.3}x; A={:.1} B={:.1} MIPS; checksum={checksum:08X}",
            aa.max(1.0 / aa),
            count as f64 / a[a.len() / 2].as_secs_f64() / 1_000_000.0,
            count as f64 / b[b.len() / 2].as_secs_f64() / 1_000_000.0,
        );
    }

    if std::env::var_os("RYNARMIC_X64_NATIVE_DIV").is_some() {
        let mut cpu = new_cpu(true);
        cpu.set_x64_options(X64Options {
            native_x64_div: true,
            x64_div_helper: DIV_HELPER,
            x64_div_charge: DIV_MAX_CHARGE,
            fuse_call_returns: std::env::var_os("RYNARMIC_X64_FUSE_CALLS").is_some(),
            fuse_native_div_returns: std::env::var_os("RYNARMIC_X64_FUSE_NATIVE_DIV").is_some(),
            fuse_fallthrough: std::env::var_os("RYNARMIC_X64_FALLTHROUGH").is_some(),
            fuse_hot_backedges: std::env::var_os("RYNARMIC_X64_HOT_BACKEDGES").is_some(),
            out_of_line_memory_slow: std::env::var_os("RYNARMIC_X64_MEMORY_SLOW").is_some(),
            compact_flag_descriptors: std::env::var_os("RYNARMIC_X64_COMPACT_FLAGS").is_some(),
            unroll_fused_call_selfloops: std::env::var_os("RYNARMIC_X64_UNROLL_CALL").is_some(),
            x64_dispatch_tables: std::env::var_os("RYNARMIC_X64_DISPATCH").is_some(),
            x64_jump_through: std::env::var_os("RYNARMIC_X64_JUMP_THROUGH").is_some(),
            x64_shift_xor_leaf: std::env::var_os("RYNARMIC_X64_SHIFT_XOR").is_some(),
            x64_call_loop_leaf: std::env::var_os("RYNARMIC_X64_CALL_LOOP_LEAF").is_some(),
            x64_call_loop_budget_limit: std::env::var_os("RYNARMIC_X64_CALL_BUDGET_LIMIT")
                .is_some(),
            x64_scaled_u32_address: std::env::var_os("RYNARMIC_X64_SCALED_ADDRESS").is_some(),
        });
        prep(&mut cpu);
        let (_, _, actual) = once(&mut cpu, entry, args);
        assert_eq!(actual, checksum, "native division disagrees for {name}");
        let mut best_native = Duration::MAX;
        for _ in 0..ROUNDS {
            prep(&mut cpu);
            let (elapsed, _, actual) = once(&mut cpu, entry, args);
            assert_eq!(
                actual, checksum,
                "{name} changed native checksum between runs"
            );
            best_native = best_native.min(elapsed);
        }
        let native = count as f64 / best_native.as_secs_f64() / 1_000_000.0;
        println!(
            "  native-div {native:>7.1} MIPS ({:>5.2}x)   reference-checksum={checksum:08X}",
            native / to_mips(best_jit),
        );
    }

    let mut cpu = new_cpu(false);
    prep(&mut cpu);
    let (_, _, reference) = once(&mut cpu, entry, args);
    assert_eq!(reference, checksum, "the interpreter disagrees for {name}");
    let mut best_interp = Duration::MAX;
    for _ in 0..ROUNDS {
        prep(&mut cpu);
        let (elapsed, _, actual) = once(&mut cpu, entry, args);
        assert_eq!(actual, checksum, "{name} changed checksum between runs");
        best_interp = best_interp.min(elapsed);
    }

    let (jit, interp) = (to_mips(best_jit), to_mips(best_interp));
    println!(
        "{name:<22} {count:>8} insns   step {interp:>7.1}   block+JIT {jit:>7.1} MIPS   ({:>5.2}x)   [{blocks} blocks{fallback}]   checksum={checksum:08X}",
        jit / interp,
        fallback = if fallback == 0 {
            String::new()
        } else {
            format!(" / {fallback} interpreted")
        }
    );
}

fn main() {
    if !AVAILABLE {
        println!(
            "no ARM cross toolchain, skipping. Set RYNARMIC_ARM_GCC to point at arm-none-eabi-gcc."
        );
        return;
    }

    println!(
        "bare-metal image of {} bytes (entry={ENTRY:#X}); best of {ROUNDS} rounds per arm.\n",
        BLOB.len()
    );

    report(
        "div (100k rounds)",
        "div",
        [100_000, 0xDEAD_BEEF, 0],
        |_| {},
    );
    report(
        "copy (4096 words)",
        "copy",
        [DST, SRC, COPY_WORDS],
        reset_copy_source,
    );
    report(
        "call (200k calls)",
        "call",
        [200_000, 0x1234_5678, 0],
        |_| {},
    );
    report("mix (200x256)", "mix", [BUF, BUF_WORDS, 200], reset_buffer);
    report(
        "state (100x256)",
        "state",
        [BUF, BUF_WORDS, 100],
        reset_buffer,
    );
    report(
        "recursive (depth 12)",
        "recursive",
        [12, 0xA5A5_5A5A, 0],
        |_| {},
    );
    report(
        "stride (500x64)",
        "stride",
        [BUF, BUF_WORDS, 500],
        reset_buffer,
    );
    report(
        "combined (64 rounds)",
        "combined",
        [BUF, BUF_WORDS, 64],
        reset_buffer,
    );

    let (blocks, before, after) = rynarmic::ir::optimize_totals();
    if blocks > 0 {
        let ratio = 100.0 * before.saturating_sub(after) as f64 / before as f64;
        println!(
            "\nIR optimization: {blocks} block translations, IR operations {before} -> {after} (-{ratio:.1}%); \
             levels: RYNARMIC_IR_OPT=off|prop|dce|full (full by default)"
        );
    }

    println!(
        "\nNote: all eight kernels are real compiled output (-O2), more trustworthy than hand-written kernels; they are still not CoreMark."
    );
}
