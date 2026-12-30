#![cfg(target_arch = "aarch64")]
//! Non-exchanging PC writes must retain Thumb target bit 1.
use rynarmic::{Cpsr, Cpu, ExceptionKind, Memory, memory::SimpleMemory};

fn check(mut expected: Cpu<SimpleMemory>, mut actual: Cpu<SimpleMemory>) {
    actual.set_jit_enabled(true);
    assert_eq!(
        expected.run(64),
        Err(ExceptionKind::SoftwareInterrupt(0x5a))
    );
    assert_eq!(
        actual.run_cached(64),
        Err(ExceptionKind::SoftwareInterrupt(0x5a))
    );
    assert!(actual.compiled_block_count() > 0);
    assert_eq!(actual.state.r, expected.state.r);
    assert_eq!(actual.state.cpsr.bits(), expected.state.cpsr.bits());
}

#[test]
fn indirect_alu_pc_writes_align_to_the_current_instruction_set() {
    for thumb in [false, true] {
        for add in [false, true] {
            for low in 0..4 {
                for reg in [0u32, 3, 7, 8, 12, 14] {
                    let make = || {
                        let mut m = SimpleMemory::new(0, 0x4000);
                        let target = 0x1100 + low;
                        if thumb {
                            let op = if add { 0x4487 } else { 0x4687 };
                            m.write_thumb(0x1000, &[op | ((reg as u16) << 3)]);
                            m.write_thumb(0x1100, &[0x2677, 0xdf5a]);
                        } else {
                            m.write_words(
                                0x1000,
                                &[if add {
                                    0xe080f001 | (reg << 16)
                                } else {
                                    0xe1a0f000 | reg
                                }],
                            );
                            m.write_words(0x1100, &[0xef00005a]);
                        }
                        let mut c = Cpu::new(m);
                        c.state.cpsr = Cpsr::from_bits(0xb8000013 | if thumb { 0x20 } else { 0 });
                        c.state.set_pc(0x1000);
                        c.state.set_reg(
                            reg as u8,
                            if thumb && add {
                                target - 0x1004
                            } else {
                                target
                            },
                        );
                        if !thumb && add {
                            c.state.set_reg(1, 0);
                        }
                        c
                    };
                    check(make(), make());
                }
            }
        }
    }
}

#[test]
fn thumb_halfword_dispatch_retains_every_case_target() {
    for index in 0..16 {
        let make = || {
            let mut m = SimpleMemory::new(0, 0x4000);
            // LSL r3,#1; ADD r3,pc; LDRH r3,[r3,#4]; LSL r3,#1; ADD pc,r3.
            m.write_thumb(0x1000, &[0x005b, 0x447b, 0x889b, 0x005b, 0x449f]);
            for n in 0..16u32 {
                let target = 0x1100 + n * 8 + (n & 1) * 2;
                m.write_u16(0x100a + n * 2, ((target - 0x100c) / 2) as u16);
                if n & 1 != 0 {
                    m.write_thumb(target - 2, &[0x26ee]);
                }
                m.write_thumb(target, &[0x20a0 | n as u16, 0xdf5a]);
            }
            let mut c = Cpu::new(m);
            c.state.cpsr = Cpsr::from_bits(0x38000033);
            c.state.set_pc(0x1000);
            c.state.set_reg(3, index);
            c
        };
        check(make(), make());
    }
}
