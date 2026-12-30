//! A non-S arithmetic instruction must preserve a preceding comparison's NZCV,
//! including when the native backend keeps those flags in the host PSTATE.
use rynarmic::{Cpsr, Cpu, memory::SimpleMemory};

#[test]
fn arithmetic_without_s_preserves_comparison_flags() {
    let instructions = [
        0xe285_6c02, // add r6, r5, #512 (rotated immediate / ImmC)
        0xe245_6c02, // sub r6, r5, #512
        0xe265_6c02, // rsb r6, r5, #512
        0xe085_e009, // add lr, r5, r9 (uncached destination)
        0xe045_e009, // sub lr, r5, r9
        0xe065_e009, // rsb lr, r5, r9
        0xe085_6089, // add r6, r5, r9, lsl #1
        0xe045_6089, // sub r6, r5, r9, lsl #1
        0xe065_6089, // rsb r6, r5, r9, lsl #1
    ];
    for arithmetic in instructions {
        for (lhs, rhs) in [
            (0, 0),
            (0, 1),
            (1, 0),
            (0x8000_0000, 1),
            (0x7fff_ffff, u32::MAX),
        ] {
            let make = || {
                let mut mem = SimpleMemory::new(0, 0x4000);
                mem.write_words(
                    0x1000,
                    &[
                        0xe157_0008, // cmp r7, r8
                        arithmetic,
                        0xeaff_ffff, // b 0x100c (end of the three-instruction block)
                    ],
                );
                let mut cpu = Cpu::new(mem);
                cpu.state.set_pc(0x1000);
                cpu.state.cpsr = Cpsr::from_bits(0x13);
                cpu.state.set_reg(5, 0x2000);
                cpu.state.set_reg(7, lhs);
                cpu.state.set_reg(8, rhs);
                cpu.state.set_reg(9, 0x8000_0001);
                cpu
            };
            let mut interpreted = make();
            interpreted.run(3).unwrap();
            let mut native = make();
            native.set_jit_enabled(true);
            assert_eq!(native.run_cached(3).unwrap(), 3);
            assert_eq!(
                native.state.r, interpreted.state.r,
                "encoding={arithmetic:#x}"
            );
            assert_eq!(
                native.state.cpsr.bits(),
                interpreted.state.cpsr.bits(),
                "encoding={arithmetic:#x} cmp {lhs:#x}, {rhs:#x}"
            );
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            assert!(native.compiled_block_count() > 0);
        }
    }
}
