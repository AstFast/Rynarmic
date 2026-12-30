use rynarmic::{
    Cpu,
    memory::{Memory, SimpleMemory},
};

#[test]
fn store_writeback_reads_the_original_source_when_it_aliases_the_base() {
    for base in [1u32, 5, 13] {
        for shape in [
            0xe4a0_0004,
            0xe5a0_0004,
            0xe420_0004,
            0xe520_0004,
            0xe4e0_0001,
            0xe5e0_0001,
        ] {
            let instruction = shape | (base << 16) | (base << 12);
            let make = || {
                let mut mem = SimpleMemory::new(0, 0x8000);
                mem.write_words(0x1000, &[instruction, 0xeaff_fffe]);
                let mut c = Cpu::new(mem);
                c.state.set_pc(0x1000);
                c.state.set_reg(base as u8, 0x2400);
                c
            };
            let mut expected = make();
            expected.run(2).unwrap();
            let mut actual = make();
            actual.set_jit_enabled(true);
            actual.run_cached(2).unwrap();
            assert!(actual.compiled_block_count() > 0);
            assert_eq!(actual.state.r, expected.state.r);
            for addr in 0x23f8..0x2410 {
                assert_eq!(
                    actual.memory.read_u8(addr),
                    expected.memory.read_u8(addr),
                    "instruction={instruction:#x} address={addr:#x}"
                );
            }
        }
    }
}
