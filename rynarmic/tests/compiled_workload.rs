//! Genuinely compiled ARM kernels (`arm-none-eabi-gcc`; see `build.rs` and `support/prog/`).
//!
//! Unlike `real_workload.rs`, whose kernels are hand-assembled, this is real machine code produced from C:
//! it goes through `__aeabi_uidiv` and exhibits whatever block shapes and register allocation the compiler chose.
//!
//! Every expected value is recomputed in Rust rather than relying on "the two paths agree", so a wrong compiler optimization or a
//! wrong emulator both surface here. Without a toolchain the cases return early and say why.

include!(concat!(env!("OUT_DIR"), "/compiled_bench.rs"));

use rynarmic::backend::X64Options;
use rynarmic::{Cpu, Memory, cpu::ExceptionKind, memory::SimpleMemory};

const MEMORY_SIZE: usize = 0x1_0000;
const STACK: u32 = 0xF000;
const STOP: u32 = 0xFF00;
const DST: u32 = 0x4000;
const SRC: u32 = 0x8000;
const BUF: u32 = 0xC000;
const WORDS: u32 = 256;
const LIMIT: u64 = 40_000_000;
const DIV_MAX_CHARGE: u32 = 197;

fn mix32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

fn initial_buffer(seed: u32) -> Vec<u32> {
    (0..WORDS)
        .map(|i| mix32(seed ^ i.wrapping_mul(0x9E37_79B9)))
        .collect()
}

fn expect_div(rounds: u32, seed: u32) -> u32 {
    let mut acc = seed;
    for i in 1..=rounds {
        acc = acc.wrapping_add(0xFFFF_0000u32 / (i | 1));
        acc ^= acc >> 3;
        if acc & 1 != 0 {
            acc = acc.wrapping_add(0x9E37_79B9);
        } else {
            acc = acc.wrapping_sub(0x7F4A_7C15);
        }
    }
    acc
}

fn expect_copy(src: &[u32]) -> u32 {
    let mut sum = 0u32;
    for (i, value) in src.iter().enumerate() {
        sum = sum.wrapping_add(value.wrapping_add(i as u32));
    }
    sum
}

fn expect_call(rounds: u32, seed: u32) -> u32 {
    let mut acc = seed;
    for i in 0..rounds {
        let x = acc.wrapping_add(i);
        acc = (x << 1) ^ (x >> 3) ^ 0x1234;
    }
    acc
}

fn expect_mix(buf: &mut [u32], rounds: u32) -> u32 {
    let mut acc = 0x1234_5678;
    for r in 0..rounds {
        for (i, slot) in buf.iter_mut().enumerate() {
            let i = i as u32;
            let mut x = *slot
                ^ r.wrapping_mul(0x9E37_79B9)
                    .wrapping_add(i.wrapping_mul(0x85EB_CA6B));
            x = mix32(x.wrapping_add(acc));
            if (x ^ (x >> 7)) & 3 != 0 {
                acc = acc.wrapping_add(x ^ (acc << 5));
            } else {
                acc ^= x.wrapping_add(acc >> 3);
            }
            if i & 15 == 0 {
                acc = acc.wrapping_add(0xFFFF_FFFF / ((x & 0xFF) | 1));
            }
            *slot = x;
        }
    }
    acc ^ mix32(buf[buf.len() - 1])
}

const STATE_TABLE: [u32; 16] = [
    0x243F_6A88,
    0x85A3_08D3,
    0x1319_8A2E,
    0x0370_7344,
    0xA409_3822,
    0x299F_31D0,
    0x082E_FA98,
    0xEC4E_6C89,
    0x4528_21E6,
    0x38D0_1377,
    0xBE54_66CF,
    0x34E9_0C6C,
    0xC0AC_29B7,
    0xC97C_50DD,
    0x3F84_D5B5,
    0xB547_0917,
];

fn expect_state(buf: &mut [u32], rounds: u32) -> u32 {
    let words = buf.len() as u32;
    let mask = words - 1;
    let mut acc: u32 = 0xC001_D00D;
    let mut state = 3;
    for _ in 0..rounds {
        state = (state * 5 + 3) & 15;
        for i in 0..buf.len() as u32 {
            let x = buf[i as usize];
            match state & 7 {
                0 => {
                    acc = acc.wrapping_add(x ^ STATE_TABLE[(i & 15) as usize]);
                    state = (state + 1) & 15;
                }
                1 => {
                    acc = acc.rotate_left(3);
                    acc ^= x.wrapping_add(0x9E37_79B9);
                    state = (state + 7) & 15;
                }
                2 => {
                    if x & 0x8000 != 0 {
                        acc = acc.wrapping_sub(x >> 1);
                    } else {
                        acc = acc.wrapping_add(x << 2);
                    }
                    state = (state + 3) & 15;
                }
                3 => {
                    acc ^= mix32(x ^ state);
                    state = (state + 11) & 15;
                }
                4 => {
                    acc = acc.wrapping_add((x & 0xFFFF).wrapping_mul(state + 1));
                    state = (state + 5) & 15;
                }
                5 => {
                    acc ^= x >> (state & 31);
                    state = (state + 13) & 15;
                }
                6 => {
                    acc = acc.wrapping_add(buf[((i + (state & 3)) & mask) as usize]);
                    state = (state + 9) & 15;
                }
                _ => {
                    acc = acc.wrapping_sub(mix32(x.wrapping_add(state)));
                    state = (state + 15) & 15;
                }
            }
            buf[i as usize] = acc ^ x;
        }
    }
    acc ^ state
}

fn expect_tree(n: u32, x: u32) -> u32 {
    if n == 0 {
        return mix32(x);
    }
    let a = expect_tree(n - 1, x.wrapping_add(0x9E37_79B9));
    let b = expect_tree(n - 1, x ^ n.wrapping_mul(0x85EB_CA6B));
    if n & 1 != 0 {
        a.wrapping_add(a ^ (b >> 1))
    } else {
        a.wrapping_sub(b).wrapping_add(b ^ (a << 1))
    }
}

fn expect_recursive(depth: u32, seed: u32) -> u32 {
    expect_tree(depth, seed) ^ 0xD1B5_4A35
}

fn expect_stride(buf: &mut [u32], rounds: u32) -> u32 {
    let mask = buf.len() as u32 - 1;
    let mut acc: u32 = 0x6C8E_9CF5;
    for _ in 0..rounds {
        for i in (0..buf.len() as u32).step_by(4) {
            let a = buf[i as usize];
            let b = buf[((i + 1) & mask) as usize];
            let c = buf[((i + 67) & mask) as usize];
            let d = buf[((i + 255) & mask) as usize];
            acc = acc.wrapping_add(a ^ (b << 1) ^ (c >> 2) ^ d.wrapping_mul(3));
            buf[i as usize] = mix32(acc.wrapping_add(a));
            if acc & 0x1_0000 != 0 {
                let slot = &mut buf[((i + 3) & mask) as usize];
                *slot ^= acc >> 9;
            }
        }
    }
    acc
}

fn expect_combined(buf: &mut [u32], rounds: u32) -> u32 {
    let mut acc = expect_mix(buf, rounds);
    acc ^= expect_state(buf, rounds >> 1);
    acc = acc.wrapping_add(expect_stride(buf, rounds >> 2));
    acc ^ expect_recursive(8, acc)
}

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

fn run_entry(
    entry: u32,
    args: [u32; 3],
    jit: bool,
    prep: impl Fn(&mut Cpu<SimpleMemory>),
) -> (u32, u64, Cpu<SimpleMemory>) {
    run_entry_with_options(entry, args, jit, X64Options::default(), prep)
}

fn run_entry_with_options(
    entry: u32,
    args: [u32; 3],
    jit: bool,
    options: X64Options,
    prep: impl Fn(&mut Cpu<SimpleMemory>),
) -> (u32, u64, Cpu<SimpleMemory>) {
    let mut cpu = new_cpu(jit);
    cpu.set_x64_options(options);
    cpu.state.set_pc(entry);
    cpu.state.set_reg(13, STACK);
    cpu.state.set_reg(14, STOP);
    cpu.state.set_reg(0, args[0]);
    cpu.state.set_reg(1, args[1]);
    cpu.state.set_reg(2, args[2]);
    prep(&mut cpu);

    let (executed, result) = cpu.run_cached_counted(LIMIT);
    match result {
        Err(ExceptionKind::SoftwareInterrupt(0)) => {}
        Err(other) => {
            panic!("the kernel ended abnormally: {other:?} (after {executed} instructions)")
        }
        Ok(()) => panic!("the kernel hit the {LIMIT}-instruction ceiling without finishing"),
    }
    if jit {
        assert!(
            cpu.compiled_block_count() > 0,
            "the compiled code should be taken up by the JIT"
        );
    }
    (cpu.state.reg(0), executed, cpu)
}

fn write_buffer(cpu: &mut Cpu<SimpleMemory>, buf: &[u32]) {
    for (i, value) in buf.iter().enumerate() {
        cpu.memory.write_u32(BUF + i as u32 * 4, *value);
    }
}

fn read_buffer(cpu: &Cpu<SimpleMemory>) -> Vec<u32> {
    (0..WORDS)
        .map(|i| cpu.memory.peek_u32(BUF + i * 4))
        .collect()
}

fn native_div_options() -> X64Options {
    X64Options {
        native_x64_div: true,
        x64_div_helper: DIV_HELPER,
        x64_div_charge: DIV_MAX_CHARGE,
        x64_dispatch_tables: true,
        x64_jump_through: true,
        x64_shift_xor_leaf: true,
        x64_call_loop_leaf: true,
        fuse_hot_backedges: true,
        ..X64Options::default()
    }
}

fn fused_call_options() -> X64Options {
    X64Options {
        fuse_call_returns: true,
        fuse_hot_backedges: true,
        compact_flag_descriptors: true,
        unroll_fused_call_selfloops: true,
        x64_dispatch_tables: true,
        x64_jump_through: true,
        x64_shift_xor_leaf: true,
        x64_call_loop_leaf: true,
        ..X64Options::default()
    }
}

fn fused_fallthrough_options() -> X64Options {
    X64Options {
        fuse_fallthrough: true,
        ..X64Options::default()
    }
}

fn check_scalar_kernel(name: &str, args: [u32; 3], expected: u32) {
    let (result, executed, _) = run_entry(kernel_entry(name), args, true, |_| {});
    assert_eq!(result, expected, "{name} checksum");
    assert!(executed > 0, "{name} executed no instructions");
    let (reference, _, reference_cpu) = run_entry(kernel_entry(name), args, false, |_| {});
    assert_eq!(
        result, reference,
        "the JIT and interpreter disagree for {name}"
    );
    let (out_of_line, _, _) = run_entry_with_options(
        kernel_entry(name),
        args,
        true,
        X64Options {
            out_of_line_memory_slow: true,
            fuse_call_returns: true,
            fuse_hot_backedges: true,
            ..X64Options::default()
        },
        |_| {},
    );
    assert_eq!(
        out_of_line, expected,
        "out-of-line memory paths disagree for {name}"
    );
    let (native, _, native_cpu) =
        run_entry_with_options(kernel_entry(name), args, true, native_div_options(), |_| {});
    assert_eq!(
        native,
        expected,
        "native division disagrees for {name}: actual_r={:?}, expected_r={:?}, actual_pc={:#x}, expected_pc={:#x}, actual_cpsr={:#x}, expected_cpsr={:#x}",
        native_cpu.state.r,
        reference_cpu.state.r,
        native_cpu.state.pc(),
        reference_cpu.state.pc(),
        native_cpu.state.cpsr.bits(),
        reference_cpu.state.cpsr.bits()
    );
    let (fused, _, _) =
        run_entry_with_options(kernel_entry(name), args, true, fused_call_options(), |_| {});
    assert_eq!(fused, expected, "call fusion disagrees for {name}");
    let (fused, _, _) = run_entry_with_options(
        kernel_entry(name),
        args,
        true,
        fused_fallthrough_options(),
        |_| {},
    );
    assert_eq!(fused, expected, "fallthrough fusion disagrees for {name}");
}

fn check_buffer_kernel(
    name: &str,
    args: [u32; 3],
    seed: u32,
    model: impl FnOnce(&mut [u32]) -> u32,
) {
    let mut expected_buf = initial_buffer(seed);
    let expected = model(&mut expected_buf);
    let (result, executed, cpu) = run_entry(kernel_entry(name), args, true, |cpu| {
        write_buffer(cpu, &initial_buffer(seed));
    });
    assert_eq!(result, expected, "{name} checksum");
    assert_eq!(read_buffer(&cpu), expected_buf, "{name} final buffer");
    assert!(executed > 0, "{name} executed no instructions");

    let (reference, _, cpu) = run_entry(kernel_entry(name), args, false, |cpu| {
        write_buffer(cpu, &initial_buffer(seed));
    });
    assert_eq!(
        result, reference,
        "the JIT and interpreter disagree for {name}"
    );
    assert_eq!(
        read_buffer(&cpu),
        expected_buf,
        "interpreter final buffer for {name}"
    );

    let (native, _, cpu) = run_entry_with_options(
        kernel_entry(name),
        args,
        true,
        native_div_options(),
        |cpu| {
            write_buffer(cpu, &initial_buffer(seed));
        },
    );
    assert_eq!(native, expected, "native division checksum for {name}");
    assert_eq!(
        read_buffer(&cpu),
        expected_buf,
        "native division final buffer for {name}"
    );

    let (fused, _, cpu) = run_entry_with_options(
        kernel_entry(name),
        args,
        true,
        fused_call_options(),
        |cpu| {
            write_buffer(cpu, &initial_buffer(seed));
        },
    );
    assert_eq!(fused, expected, "call fusion checksum for {name}");
    assert_eq!(
        read_buffer(&cpu),
        expected_buf,
        "call fusion final buffer for {name}"
    );

    let (out_of_line, _, cpu) = run_entry_with_options(
        kernel_entry(name),
        args,
        true,
        X64Options {
            out_of_line_memory_slow: true,
            fuse_call_returns: true,
            ..X64Options::default()
        },
        |cpu| {
            write_buffer(cpu, &initial_buffer(seed));
        },
    );
    assert_eq!(
        out_of_line, expected,
        "out-of-line memory checksum for {name}, rounds={}",
        args[2]
    );
    assert_eq!(
        read_buffer(&cpu),
        expected_buf,
        "out-of-line memory final buffer for {name}"
    );

    let (fused, _, cpu) = run_entry_with_options(
        kernel_entry(name),
        args,
        true,
        fused_fallthrough_options(),
        |cpu| {
            write_buffer(cpu, &initial_buffer(seed));
        },
    );
    assert_eq!(fused, expected, "fallthrough fusion checksum for {name}");
    assert_eq!(
        read_buffer(&cpu),
        expected_buf,
        "fallthrough fusion final buffer for {name}"
    );
}

fn skip_without_toolchain() -> bool {
    if AVAILABLE {
        false
    } else {
        eprintln!(
            "skipped: no ARM cross toolchain (set RYNARMIC_ARM_GCC, or put arm-none-eabi-gcc on PATH)"
        );
        true
    }
}

#[test]
fn compiled_div_kernel_matches_rust() {
    if skip_without_toolchain() {
        return;
    }
    for (rounds, seed) in [(1u32, 0u32), (64, 12345), (1000, 0xDEAD_BEEF)] {
        check_scalar_kernel("div", [rounds, seed, 0], expect_div(rounds, seed));
    }
}

#[test]
fn compiled_copy_kernel_matches_rust() {
    if skip_without_toolchain() {
        return;
    }
    let src: Vec<u32> = (0..WORDS).map(|i| i.wrapping_mul(2_654_435_761)).collect();
    let (result, _, cpu) = run_entry(kernel_entry("copy"), [DST, SRC, WORDS], true, |cpu| {
        for (i, value) in src.iter().enumerate() {
            cpu.memory.write_u32(SRC + i as u32 * 4, *value);
        }
    });
    assert_eq!(result, expect_copy(&src), "the copy kernel's checksum");
    for (i, value) in src.iter().enumerate() {
        assert_eq!(
            cpu.memory.peek_u32(DST + i as u32 * 4),
            value.wrapping_add(i as u32),
            "word {i} was not copied correctly"
        );
    }
    let (reference, _, _) = run_entry(kernel_entry("copy"), [DST, SRC, WORDS], false, |cpu| {
        for (i, value) in src.iter().enumerate() {
            cpu.memory.write_u32(SRC + i as u32 * 4, *value);
        }
    });
    assert_eq!(result, reference, "the JIT and the interpreter disagree");
}

#[test]
fn compiled_call_kernel_matches_rust() {
    if skip_without_toolchain() {
        return;
    }
    for (rounds, seed) in [(1u32, 7u32), (2000, 0x1234_5678)] {
        check_scalar_kernel("call", [rounds, seed, 0], expect_call(rounds, seed));
    }
}

#[test]
fn compiled_mix_kernel_matches_rust() {
    if skip_without_toolchain() {
        return;
    }
    for rounds in [0, 1, 4, 16] {
        check_buffer_kernel("mix", [BUF, WORDS, rounds], 0x1234_5678 ^ rounds, |buf| {
            expect_mix(buf, rounds)
        });
    }
}

#[test]
fn compiled_state_kernel_matches_rust() {
    if skip_without_toolchain() {
        return;
    }
    for rounds in [0, 1, 3, 8] {
        check_buffer_kernel("state", [BUF, WORDS, rounds], 0xC001_D00D ^ rounds, |buf| {
            expect_state(buf, rounds)
        });
    }
}

#[test]
fn compiled_recursive_kernel_matches_rust() {
    if skip_without_toolchain() {
        return;
    }
    for (depth, seed) in [
        (0, 0),
        (1, 7),
        (5, 0x1234_5678),
        (8, 0xDEAD_BEEF),
        (10, 0xA5A5_5A5A),
    ] {
        check_scalar_kernel("recursive", [depth, seed, 0], expect_recursive(depth, seed));
    }
}

#[test]
fn compiled_stride_kernel_matches_rust() {
    if skip_without_toolchain() {
        return;
    }
    for rounds in [0, 1, 4, 16] {
        check_buffer_kernel(
            "stride",
            [BUF, WORDS, rounds],
            0x6C8E_9CF5 ^ rounds,
            |buf| expect_stride(buf, rounds),
        );
    }
}

#[test]
fn compiled_combined_kernel_matches_rust() {
    if skip_without_toolchain() {
        return;
    }
    for rounds in [1, 2, 4] {
        check_buffer_kernel(
            "combined",
            [BUF, WORDS, rounds],
            0xCAFE_BABE ^ rounds,
            |buf| expect_combined(buf, rounds),
        );
    }
}
