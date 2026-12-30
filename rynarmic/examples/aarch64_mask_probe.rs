//! Repeatable logical-immediate and indirect-chain probes with checked results.
use rynarmic::{Cpsr, Cpu, ExceptionKind, memory::SimpleMemory};
use std::time::Instant;

fn frequency() -> u32 {
    std::fs::read_to_string("/sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}
fn instruction(name: &str) -> u32 {
    match name {
        "and" => 0xe20110ff,
        "orr" => 0xe381120f, // ORR r1,r1,#0xf0000000
        "eor" => 0xe2211102, // EOR r1,r1,#0x80000000
        "bic" => 0xe3c110ff,
        "unencodable" => 0xe221105a,
        "control" => 0xe2811007,
        _ => panic!("unknown case"),
    }
}
fn machine(name: &str, jit: bool, n: u32) -> Cpu<SimpleMemory> {
    let instruction = instruction(name);
    let mut memory = SimpleMemory::new(0, 0x4000);
    memory.write_words(
        0x1000,
        &[instruction, 0xe0211002, 0xe2500001, 0x1afffffb, 0xef000123],
    );
    let mut cpu = Cpu::new(memory);
    cpu.set_jit_enabled(jit);
    reset(&mut cpu, n);
    cpu
}
fn parallel(name: &str, n: u32) {
    let mut words = Vec::new();
    for _ in 0..2 {
        for reg in 0..4u32 {
            let fields = (reg << 16) | (reg << 12);
            words.push((instruction(name) & !0x000ff000) | fields);
            words.push((instruction("eor") & !0x000ff000) | fields);
        }
    }
    words.push(0xe25dd001); // SUBS sp,sp,#1; guest SP is only a counter here.
    let offset = -(words.len() as i32 + 2);
    words.push(0x1a000000 | (offset as u32 & 0xffffff));
    let per_round = words.len() as u64;
    words.push(0xef000123);
    let reset = |c: &mut Cpu<SimpleMemory>, n| {
        c.state.r = [0; 16];
        c.state.set_pc(0x1000);
        c.state.r[13] = n;
        for (reg, value) in c.state.r[..4].iter_mut().enumerate() {
            *value = 0x12345678u32.wrapping_add(reg as u32 * 0x11111111);
        }
        c.state.cpsr = Cpsr::from_bits(0x38000013);
    };
    let make = |jit| {
        let mut m = SimpleMemory::new(0, 0x4000);
        m.write_words(0x1000, &words);
        let mut c = Cpu::new(m);
        c.set_jit_enabled(jit);
        reset(&mut c, 37);
        c
    };
    let execute = |c: &mut Cpu<SimpleMemory>, jit: bool, n| {
        let budget = u64::from(n) * per_round + 1;
        let result = if jit {
            c.run_cached(budget)
        } else {
            c.run(budget)
        };
        assert!(matches!(
            result,
            Err(ExceptionKind::SoftwareInterrupt(0x123))
        ));
    };
    let transform = |x| {
        (match name {
            "and" => x & 255,
            "orr" => x | 0xf0000000,
            "eor" => x ^ 0x80000000,
            "bic" => x & !255,
            "unencodable" => x ^ 0x5a,
            _ => panic!("unsupported parallel case"),
        }) ^ 0x80000000
    };
    let expected: [u32; 4] = std::array::from_fn(|reg| {
        let initial = 0x12345678u32.wrapping_add(reg as u32 * 0x11111111);
        // For these fixed bitwise maps F^3=F. Each round applies F twice.
        transform(transform(initial))
    });
    let check = |c: &Cpu<SimpleMemory>| {
        assert_eq!(&c.state.r[..4], &expected);
        assert_eq!(c.state.r[13], 0);
        assert_eq!(c.state.cpsr.bits(), 0x68000013);
    };
    let mut reference = make(false);
    let mut actual = make(true);
    execute(&mut reference, false, 37);
    execute(&mut actual, true, 37);
    assert_eq!(actual.state.r, reference.state.r);
    assert_eq!(actual.state.cpsr, reference.state.cpsr);
    check(&actual);
    reset(&mut actual, n);
    execute(&mut actual, true, n);
    check(&actual);
    let compiled = actual.compiled_block_count();
    assert!(compiled > 0);
    actual.set_compile_budget(Some(0));
    let mut times = Vec::new();
    let mut frequencies = Vec::new();
    for _ in 0..5 {
        reset(&mut actual, n);
        let before = frequency();
        let start = Instant::now();
        execute(&mut actual, true, n);
        times.push(start.elapsed().as_micros());
        frequencies.push((before, frequency()));
        check(&actual);
        assert_eq!(actual.compiled_block_count(), compiled);
    }
    println!(
        "case={name}_parallel n={n} warm_us={times:?} frequency_khz={frequencies:?} blocks={compiled} checksum={expected:08x?}"
    );
}
fn reset(c: &mut Cpu<SimpleMemory>, n: u32) {
    c.state.r = [0; 16];
    c.state.set_pc(0x1000);
    c.state.r[0] = n;
    c.state.r[1] = 0x12345678;
    c.state.r[2] = 0x01010101;
    c.state.cpsr = Cpsr::from_bits(0x38000013);
}
fn run(c: &mut Cpu<SimpleMemory>, jit: bool, n: u32) {
    let result = if jit {
        c.run_cached(u64::from(n) * 4 + 1)
    } else {
        c.run(u64::from(n) * 4 + 1)
    };
    assert!(
        matches!(result, Err(ExceptionKind::SoftwareInterrupt(0x123))),
        "{result:?}"
    );
}
fn reference(name: &str, n: u32) -> u32 {
    let mut value = 0x12345678u32;
    for _ in 0..n {
        value = match name {
            "and" => value & 255,
            "orr" => value | 0xf0000000,
            "eor" => value ^ 0x80000000,
            "bic" => value & !255,
            "unencodable" => value ^ 0x5a,
            "control" => value.wrapping_add(7),
            _ => unreachable!(),
        } ^ 0x01010101;
    }
    value
}
fn hot(name: &str, n: u32) {
    let mut expected = machine(name, false, 37);
    let mut actual = machine(name, true, 37);
    run(&mut expected, false, 37);
    run(&mut actual, true, 37);
    assert_eq!(actual.state.r, expected.state.r);
    assert_eq!(actual.state.cpsr, expected.state.cpsr);
    assert_eq!(actual.state.r[1], reference(name, 37));
    let expected_result = reference(name, n);
    reset(&mut actual, n);
    run(&mut actual, true, n);
    actual.set_compile_budget(Some(0));
    let compiled = actual.compiled_block_count();
    assert!(compiled > 0);
    let mut samples = Vec::new();
    let mut frequencies = Vec::new();
    for _ in 0..5 {
        reset(&mut actual, n);
        let before = frequency();
        let start = Instant::now();
        run(&mut actual, true, n);
        samples.push(start.elapsed().as_micros());
        frequencies.push((before, frequency()));
        assert_eq!(actual.state.r[0], 0);
        assert_eq!(actual.state.r[1], expected_result);
        assert_eq!(actual.state.cpsr.bits(), 0x68000013);
        assert_eq!(actual.compiled_block_count(), compiled);
    }
    println!(
        "case={name} n={n} warm_us={samples:?} frequency_khz={frequencies:?} blocks={compiled} checksum={expected_result:08x}"
    );
}
const BLOCKS: u32 = 1024;
fn chain_machine() -> Cpu<SimpleMemory> {
    let mut memory = SimpleMemory::new(0, 0x20000);
    for i in 0..BLOCKS {
        memory.write_words(
            0x1000 + i * 16,
            &[
                0xe2800001,
                0xe4921004,
                if i + 1 == BLOCKS {
                    0xef000123
                } else {
                    0xe12fff11
                },
                0xe1a00000,
            ],
        );
        memory.write_words(
            0x10000 + i * 4,
            &[if i + 1 == BLOCKS {
                0
            } else {
                0x1000 + (i + 1) * 16
            }],
        );
    }
    let mut c = Cpu::new(memory);
    c.set_jit_enabled(true);
    c.set_jit_arena_limit(8192);
    c
}
fn reset_chain(c: &mut Cpu<SimpleMemory>) {
    c.state.r = [0; 16];
    c.state.set_pc(0x1000);
    c.state.r[2] = 0x10000;
    c.state.cpsr = Cpsr::from_bits(0xf0000013);
}
fn run_chain(c: &mut Cpu<SimpleMemory>) {
    assert!(matches!(
        c.run_cached(u64::from(BLOCKS) * 3),
        Err(ExceptionKind::SoftwareInterrupt(0x123))
    ));
    assert_eq!(c.state.r[0], BLOCKS);
    assert_eq!(c.state.r[1], 0);
    assert_eq!(c.state.r[2], 0x10000 + BLOCKS * 4);
    assert_eq!(c.state.cpsr.bits(), 0xf0000013);
    assert_eq!(c.state.pc(), 0x1000 + (BLOCKS - 1) * 16 + 8);
    assert_eq!(c.native_cache_recycle_count(), 0);
}
fn cold_chain() {
    let mut cold = Vec::new();
    let mut warm = Vec::new();
    let mut frequencies = Vec::new();
    for _ in 0..5 {
        let mut c = chain_machine();
        reset_chain(&mut c);
        let before = frequency();
        let start = Instant::now();
        run_chain(&mut c);
        cold.push(start.elapsed().as_micros());
        frequencies.push((before, frequency()));
        let compiled = c.compiled_block_count();
        assert!(compiled >= BLOCKS as usize);
        c.set_compile_budget(Some(0));
        let start = Instant::now();
        for _ in 0..100 {
            reset_chain(&mut c);
            run_chain(&mut c);
        }
        warm.push(start.elapsed().as_micros());
        assert_eq!(c.compiled_block_count(), compiled);
    }
    println!(
        "case=cold_exchange blocks={BLOCKS} cold_us={cold:?} warm_100_us={warm:?} frequency_khz={frequencies:?}"
    );
}
fn main() {
    let name = std::env::var("RYN_MASK_CASE").unwrap_or_else(|_| "and".into());
    let n = std::env::var("RYN_MASK_ITERATIONS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20_000_000);
    if name == "cold_exchange" {
        cold_chain();
    } else if let Some(name) = name.strip_suffix("_parallel") {
        parallel(name, n);
    } else {
        hot(&name, n);
    }
}
