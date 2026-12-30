#![cfg(target_arch = "aarch64")]
use rynarmic::{Cpsr, Cpu, memory::SimpleMemory};

#[test]
fn cpsr_control_write_must_not_link_to_an_old_isa_body() {
    let make = || {
        let mut mem = SimpleMemory::new(0, 0x4000);
        mem.write_words(0x1000, &[0xe121_f000, 0xe3a0_0000, 0xeaff_fffe]);
        // 0xe3a00000 is LSLS r0,r0,#0 ; B 0x174a when decoded as Thumb.
        mem.write_thumb(0x174a, &[0x2109, 0xe7fe]);
        let mut c = Cpu::new(mem);
        c.state.cpsr = Cpsr::from_bits(0x13);
        c
    };
    let mut expected = make();
    expected.state.set_pc(0x1000);
    expected.state.set_reg(0, 0x33);
    expected.run(5).unwrap();
    let mut actual = make();
    actual.set_jit_enabled(true);
    actual.state.set_pc(0x1004);
    actual.run_cached(2).unwrap(); // cached ARM body at successor
    assert!(actual.compiled_block_count() > 0);
    actual.state.set_pc(0x1000);
    actual.state.set_reg(0, 0x33);
    actual.run_cached(5).unwrap();
    assert_eq!(actual.state.r, expected.state.r);
    assert_eq!(actual.state.cpsr.bits(), expected.state.cpsr.bits());
}
