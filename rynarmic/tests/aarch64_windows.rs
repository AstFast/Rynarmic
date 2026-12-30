#![cfg(target_arch = "aarch64")]
use rynarmic::{
    Cpsr, Cpu, ExceptionKind, Memory,
    memory::{FastWindow, MAX_WINDOWS},
};

#[derive(Clone)]
struct Ram {
    bytes: Vec<u8>,
    order: usize,
    windows: bool,
    reads: usize,
    writes: usize,
}
impl Memory for Ram {
    fn read_u8(&mut self, a: u32) -> u8 {
        if a >= 0x7000 {
            self.reads += 1;
        }
        self.bytes[a as usize]
    }
    fn write_u8(&mut self, a: u32, v: u8) {
        if a >= 0x7000 {
            self.writes += 1;
        }
        self.bytes[a as usize] = v;
    }
    fn fast_windows(&self) -> [Option<FastWindow>; MAX_WINDOWS] {
        let mut out = [None; MAX_WINDOWS];
        if self.windows {
            for (i, base) in [0x1000, 0x8000, 0xc000].into_iter().enumerate() {
                out[(i + self.order) % 3] = Some(FastWindow {
                    base,
                    len: 0x1000,
                    ptr: unsafe { self.bytes.as_ptr().add(base as usize) } as *mut u8,
                });
            }
        }
        out
    }
}
#[test]
fn lists_match_across_every_window_and_boundary() {
    for region in [0x8000, 0xc000] {
        for order in 0..3 {
            for regs in [0x002eu32, 0x23ef] {
                for add in [false, true] {
                    for pre in [false, true] {
                        for writeback in [false, true] {
                            for load in [false, true] {
                                for whole in [false, true] {
                                    let instruction = 0xe8040000
                                        | (u32::from(pre) << 24)
                                        | (u32::from(add) << 23)
                                        | (u32::from(writeback) << 21)
                                        | (u32::from(load) << 20)
                                        | regs;
                                    let mut memory = Ram {
                                        bytes: vec![0; 0x11000],
                                        order,
                                        windows: true,
                                        reads: 0,
                                        writes: 0,
                                    };
                                    for a in (0..0x11000).step_by(4) {
                                        memory.bytes[a..a + 4].copy_from_slice(
                                            &(a as u32).wrapping_mul(0x1020301).to_le_bytes(),
                                        );
                                    }
                                    memory.write_u32(0x1000, instruction);
                                    memory.write_u32(0x1004, 0xef000123);
                                    let make = |jit| {
                                        let mut c = Cpu::new(memory.clone());
                                        c.set_jit_enabled(jit);
                                        c.state.set_pc(0x1000);
                                        c.state.cpsr = Cpsr::from_bits(0xb0000013);
                                        for r in 0..15 {
                                            c.state.set_reg(r, 0x11220000 + r as u32);
                                        }
                                        c.state.set_reg(
                                            4,
                                            if whole {
                                                region + 0x200
                                            } else if add {
                                                region + 0x1000 - 8
                                            } else {
                                                region + 8
                                            },
                                        );
                                        c
                                    };
                                    let mut expected = make(false);
                                    let mut actual = make(true);
                                    assert!(matches!(
                                        expected.run(2),
                                        Err(ExceptionKind::SoftwareInterrupt(0x123))
                                    ));
                                    assert!(matches!(
                                        actual.run_cached(2),
                                        Err(ExceptionKind::SoftwareInterrupt(0x123))
                                    ));
                                    assert!(actual.compiled_block_count() > 0);
                                    assert_eq!(
                                        actual.state.r, expected.state.r,
                                        "instruction={instruction:#x} region={region:#x} whole={whole}"
                                    );
                                    assert_eq!(
                                        actual.state.cpsr.bits(),
                                        expected.state.cpsr.bits()
                                    );
                                    assert_eq!(actual.memory.bytes, expected.memory.bytes);
                                    let callbacks = actual.memory.reads + actual.memory.writes;
                                    if whole {
                                        assert_eq!(callbacks, 0);
                                    } else {
                                        assert!(
                                            callbacks > 0,
                                            "a partially covered list must use callbacks for the uncovered words"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
