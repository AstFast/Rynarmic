//! Small repeatable hot-path benchmark; checks results against the interpreter before timing.
use rynarmic::{
    Cpsr, Cpu, Memory,
    memory::{FastWindow, MAX_WINDOWS},
};
use std::time::Instant;

struct Ram {
    bytes: Vec<u8>,
    windows: bool,
}
impl Memory for Ram {
    fn read_u8(&mut self, a: u32) -> u8 {
        self.bytes[a as usize]
    }
    fn write_u8(&mut self, a: u32, v: u8) {
        self.bytes[a as usize] = v;
    }
    fn fast_windows(&self) -> [Option<FastWindow>; MAX_WINDOWS] {
        let mut out = [None; MAX_WINDOWS];
        if self.windows {
            for (i, base) in [0x1000, 0x8000, 0xc000].into_iter().enumerate() {
                out[i] = Some(FastWindow {
                    base,
                    ptr: unsafe { self.bytes.as_ptr().add(base as usize) } as *mut u8,
                    len: 0x1000,
                });
            }
        }
        out
    }
}
fn machine(name: &str, jit: bool, n: u32) -> Cpu<Ram> {
    let mut ram = Ram {
        bytes: vec![0; 65536],
        windows: !name.ends_with("callback"),
    };
    let code: &[u32] = match name {
        "shift_arm" => &[
            0xe1b0_2311,
            0xe021_1002,
            0xe250_0001,
            0x1aff_fffb,
            0xef00_0123,
        ],
        "shift_arithmetic" => &[0xe081_1312, 0xe250_0001, 0x1aff_fffc, 0xef00_0123],
        "shift_immediate_alu" => &[0xe081_1182, 0xe250_0001, 0x1aff_fffc, 0xef00_0123],
        "rotated_immediate_alu" => &[0xe281_1c02, 0xe250_0001, 0x1aff_fffc, 0xef00_0123],
        // MOVS r1,r1,LSR #3; EOR r1,r1,r2; ADC r3,r3,#0 consumes shifter C.
        "logical_flags" => &[
            0xe1b0_11a1,
            0xe021_1002,
            0xe2a3_3000,
            0xe250_0001,
            0x1aff_fffa,
            0xef00_0123,
        ],
        // MULS r1,r2,r1; ADDMI consumes N before the loop's SUBS overwrites it.
        "multiply_flags" => &[
            0xe011_0192,
            0x4283_3001,
            0xe250_0001,
            0x1aff_fffb,
            0xef00_0123,
        ],
        "alu_control" => &[0xe281_1007, 0xe250_0001, 0x1aff_fffc, 0xef00_0123],
        "list_second" | "list_third" | "list_callback" => &[
            0xe894_002e,
            0xe884_002e,
            0xe250_0001,
            0x1aff_fffb,
            0xef00_0123,
        ],
        "list8_callback" => &[
            0xe894_06ee,
            0xe884_06ee,
            0xe250_0001,
            0x1aff_fffb,
            0xef00_0123,
        ],
        "shift_thumb" => &[],
        _ => panic!("unknown scenario"),
    };
    for (i, v) in code.iter().enumerate() {
        ram.write_u32(0x1000 + i as u32 * 4, *v);
    }
    if name == "shift_thumb" {
        // lsls r1,r2; eors r1,r3; subs r0,#1; bne 0x1000; bkpt #0
        for (i, v) in [0x4091u16, 0x4059, 0x3801, 0xd1fb, 0xbe00]
            .into_iter()
            .enumerate()
        {
            ram.write_u16(0x1000 + i as u32 * 2, v);
        }
    }
    let mut c = Cpu::new(ram);
    c.set_jit_enabled(jit);
    reset(&mut c, name, n);
    c
}
fn reset(c: &mut Cpu<Ram>, name: &str, n: u32) {
    c.state.r = [0; 16];
    c.state.set_pc(0x1000);
    c.state.cpsr = Cpsr::from_bits(0x3000_0013 | if name == "shift_thumb" { 0x20 } else { 0 });
    for (r, v) in [
        (0, n),
        (1, 0x12345678),
        (2, 5),
        (3, 5),
        (4, if name == "list_third" { 0xc100 } else { 0x8100 }),
        (13, 0xcff0),
    ] {
        c.state.set_reg(r, v);
    }
}
fn finish(c: &mut Cpu<Ram>, jit: bool) {
    let result = if jit {
        c.run_cached(500_000_000)
    } else {
        c.run(500_000_000)
    };
    assert!(
        matches!(
            result,
            Err(rynarmic::ExceptionKind::SoftwareInterrupt(0x123))
                | Err(rynarmic::ExceptionKind::Breakpoint(0))
        ),
        "{result:?}"
    );
}
fn main() {
    let n = std::env::var("RYN_PROBE_ITERATIONS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2_000_000u32);
    println!("arch={} iterations={n} samples=5", std::env::consts::ARCH);
    let selected = std::env::var("RYN_PROBE_CASE").ok();
    let warmup = std::env::var("RYN_PROBE_WARMUP")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(50_000);
    for name in [
        "shift_arm",
        "shift_arithmetic",
        "shift_thumb",
        "shift_immediate_alu",
        "rotated_immediate_alu",
        "logical_flags",
        "multiply_flags",
        "list_second",
        "list_third",
        "list_callback",
        "list8_callback",
        "alu_control",
    ] {
        if selected.as_ref().is_some_and(|s| s != name) {
            continue;
        }
        let mut expected = machine(name, false, 37);
        finish(&mut expected, false);
        let mut actual = machine(name, true, 37);
        let cold = Instant::now();
        finish(&mut actual, true);
        let cold_us = cold.elapsed().as_micros();
        assert_eq!(actual.state.r, expected.state.r, "{name}");
        assert_eq!(
            actual.state.cpsr.bits(),
            expected.state.cpsr.bits(),
            "{name}"
        );
        assert_eq!(actual.memory.bytes, expected.memory.bytes, "{name}");
        assert!(actual.compiled_block_count() > 0);
        reset(&mut actual, name, warmup);
        finish(&mut actual, true);
        let mut us = Vec::new();
        let mut freq = Vec::new();
        for _ in 0..5 {
            reset(&mut actual, name, n);
            let before =
                std::fs::read_to_string("/sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq")
                    .unwrap_or_default();
            let start = Instant::now();
            finish(&mut actual, true);
            us.push(start.elapsed().as_micros());
            let after =
                std::fs::read_to_string("/sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq")
                    .unwrap_or_default();
            freq.push((
                before.trim().parse::<u32>().unwrap_or(0),
                after.trim().parse::<u32>().unwrap_or(0),
            ));
        }
        println!(
            "case={name} cold_us={cold_us} warm_us={us:?} blocks={} checksum={:08x}",
            actual.compiled_block_count(),
            actual.state.reg(1)
        );
        println!("frequency_khz={freq:?}");
    }
}
