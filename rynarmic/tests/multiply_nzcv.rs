//! Multiplication updates only N/Z (or Q for DSP accumulation). Host PSTATE
//! cannot remain authoritative after the emitter merges the preserved bits.
use rynarmic::{Cpsr, Cpu, memory::SimpleMemory};

#[test]
fn thumb_multiply_flags_survive_native_and_ir_quota_handoffs() {
    for quota in [0, 1, 32] {
        let make = || {
            let mut mem = SimpleMemory::new(0, 0x4000);
            mem.write_thumb(0x1000, &[0x4348, 0xe07d]); // muls r0,r1; b 0x1100
            mem.write_thumb(0x1100, &[0x415a, 0xe77d]); // adcs r2,r3; b 0x1000
            let mut c = Cpu::new(mem);
            c.state.set_pc(0x1000);
            c.state.cpsr = Cpsr::from_bits(0x3000_0033);
            c.state.set_reg(0, 7);
            c.state.set_reg(1, 3);
            c.state.set_reg(2, u32::MAX);
            c
        };
        let mut expected = make();
        let mut actual = make();
        actual.set_jit_enabled(true);
        for turn in 0..12 {
            actual.set_compile_budget(Some(if turn % 2 == 0 { quota } else { 0 }));
            expected.run(2).unwrap();
            assert_eq!(actual.run_cached(2).unwrap(), 2);
            assert_eq!(
                actual.state.r, expected.state.r,
                "quota={quota} turn={turn}"
            );
            assert_eq!(
                actual.state.cpsr.bits(),
                expected.state.cpsr.bits(),
                "quota={quota} turn={turn}"
            );
        }
        if quota > 0 {
            assert!(actual.compiled_block_count() > 0);
        }
    }
}

#[test]
fn multiply_self_loop_preserves_carry_and_overflow() {
    for thumb in [false, true] {
        for flags in [0, 0x1000_0000, 0x2000_0000, 0x3000_0000] {
            for input in [0, 1, 0x8000_0000, 0xffff_ffff] {
                let make = || {
                    let mut mem = SimpleMemory::new(0, 0x4000);
                    if thumb {
                        mem.write_thumb(0x1000, &[0x4348, 0xe7fd]);
                    }
                    // muls r0,r1; b 0x1000
                    else {
                        mem.write_words(0x1000, &[0xe010_0190, 0xeaff_fffd]);
                    } // muls r0,r0,r1; b 0x1000
                    let mut cpu = Cpu::new(mem);
                    cpu.state.set_pc(0x1000);
                    cpu.state.cpsr = Cpsr::from_bits(0x13 | flags | if thumb { 0x20 } else { 0 });
                    cpu.state.set_reg(0, input);
                    cpu.state.set_reg(1, 3);
                    cpu
                };
                let mut expected = make();
                expected.run(2).unwrap();
                let mut actual = make();
                actual.set_jit_enabled(true);
                assert_eq!(actual.run_cached(2).unwrap(), 2);
                assert!(actual.compiled_block_count() > 0);
                assert_eq!(actual.state.r, expected.state.r);
                assert_eq!(
                    actual.state.cpsr.bits(),
                    expected.state.cpsr.bits(),
                    "thumb={thumb} flags={flags:#x} input={input:#x}"
                );
            }
        }
    }
}

#[test]
fn arm_multiply_families_preserve_flags_at_loop_and_block_exits() {
    for instruction in [
        0xe010_0190, // muls r0,r0,r1
        0xe030_3192, // mlas r0,r2,r1,r3
        0xe091_0293, // umulls r0,r1,r3,r2
        0xe0d1_0293, // smulls r0,r1,r3,r2
        0xe0b1_0293, // umlals r0,r1,r3,r2
        0xe0f1_0293, // smlals r0,r1,r3,r2
        0xe100_3182, // smlabb r0,r2,r1,r3
        0xe120_3182, // smlawb r0,r2,r1,r3
    ] {
        for flags in [0, 0x1000_0000, 0x2000_0000, 0x3000_0000, 0xf000_0000] {
            for loop_back in [false, true] {
                for budget in [2, 6] {
                    let make = || {
                        let mut mem = SimpleMemory::new(0, 0x4000);
                        mem.write_words(
                            0x1000,
                            &[
                                instruction,
                                if loop_back { 0xeaff_fffd } else { 0xeaff_ffff },
                                0xeaff_fffe,
                            ],
                        );
                        let mut cpu = Cpu::new(mem);
                        cpu.state.set_pc(0x1000);
                        cpu.state.cpsr = Cpsr::from_bits(0x13 | flags);
                        for (r, v) in [
                            (0, 0xffff_ffff),
                            (1, 0x7fff_7fff),
                            (2, 0x7fff_7fff),
                            (3, 0x7fff_ffff),
                        ] {
                            cpu.state.set_reg(r, v);
                        }
                        cpu
                    };
                    let mut expected = make();
                    expected.run(budget).unwrap();
                    let mut actual = make();
                    actual.set_jit_enabled(true);
                    assert_eq!(actual.run_cached(budget).unwrap(), budget);
                    assert!(actual.compiled_block_count() > 0);
                    assert_eq!(
                        actual.state.r, expected.state.r,
                        "instruction={instruction:#x}"
                    );
                    assert_eq!(
                        actual.state.cpsr.bits(),
                        expected.state.cpsr.bits(),
                        "instruction={instruction:#x} flags={flags:#x} loop={loop_back} budget={budget}"
                    );
                }
            }
        }
    }
}
