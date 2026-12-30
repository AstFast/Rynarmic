//! Cold translation/emission and linked warm-chain measurements with result checks.
use rynarmic::{Cpsr, Cpu, ExceptionKind, memory::SimpleMemory};
use std::time::Instant;
const BLOCKS: u32 = 1024;
fn machine() -> Cpu<SimpleMemory> {
    let mut mem = SimpleMemory::new(0, 0x20000);
    for i in 0..BLOCKS {
        mem.write_words(
            0x1000 + 16 * i,
            &[
                0xe3e01000,
                0xe2800c02,
                0xe0222001,
                if i + 1 == BLOCKS {
                    0xef000123
                } else {
                    0xeaffffff
                },
            ],
        );
    }
    let mut c = Cpu::new(mem);
    c.set_jit_enabled(true);
    c.set_jit_arena_limit(8192);
    reset(&mut c);
    c
}
fn reset(c: &mut Cpu<SimpleMemory>) {
    c.state.r = [0; 16];
    c.state.set_pc(0x1000);
    c.state.cpsr = Cpsr::from_bits(0xf0000013);
}
fn run(c: &mut Cpu<SimpleMemory>) {
    assert!(matches!(
        c.run_cached(BLOCKS as u64 * 4),
        Err(ExceptionKind::SoftwareInterrupt(0x123))
    ));
    assert_eq!(c.state.reg(0), BLOCKS * 512);
    assert_eq!(c.state.reg(1), u32::MAX);
    assert_eq!(c.state.reg(2), 0);
    assert_eq!(c.state.cpsr.bits(), 0xf0000013);
}
fn main() {
    let mut cold = Vec::new();
    let mut warm = Vec::new();
    for _ in 0..5 {
        let mut c = machine();
        let start = Instant::now();
        run(&mut c);
        cold.push(start.elapsed().as_micros());
        assert_eq!(c.cached_block_count(), BLOCKS as usize);
        assert_eq!(c.compiled_block_count(), BLOCKS as usize);
        assert_eq!(c.native_cache_recycle_count(), 0);
        c.set_compile_budget(Some(0));
        let start = Instant::now();
        for _ in 0..100 {
            reset(&mut c);
            run(&mut c);
        }
        warm.push(start.elapsed().as_micros());
    }
    println!("blocks={BLOCKS} cold_us={cold:?} linked_100_passes_us={warm:?}");
}
