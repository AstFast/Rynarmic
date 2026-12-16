//! Diagnostic aid: find the first divergence between the block-cached run and single-stepping
//! on a synthetic mixed ALU/load/branch program.
//!
//! Usage: `cargo run --release --example dump_ir_diff`
#![allow(dead_code, unused_variables, unused_mut, clippy::collapsible_if)]

use rynarmic::{Cpsr, Cpu, memory::SimpleMemory};

const CODE: u32 = 0x1000;
const DATA_START: u32 = 0x2000;
const MEMORY_SIZE: usize = 0x8000;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn new_cpu(program: &[u32], rng: &mut Rng) -> Cpu<SimpleMemory> {
    let mut memory = SimpleMemory::new(0, MEMORY_SIZE);
    memory.write_words(CODE, program);
    let mut cpu = Cpu::new(memory);
    cpu.state.set_pc(CODE);
    for reg in 0..13u8 {
        let value = DATA_START + ((rng.next() % 0x1FFF) as u32 & !3);
        cpu.state.set_reg(reg, value);
    }
    let flags = rng.next() as u32 & 0xF000_0000;
    cpu.state.cpsr = Cpsr::from_bits(cpu.state.cpsr.bits() | flags);
    cpu
}

fn snapshot(cpu: &Cpu<SimpleMemory>) -> String {
    let regs: Vec<String> = cpu.state.r.iter().map(|v| format!("{v:08x}")).collect();
    format!("{} cpsr={:08x}", regs.join(","), cpu.state.cpsr.bits())
}

/// A short synthetic loop with ALU, load/store and conditional branches. All bytes are
/// hand-written for this example; no external binary is embedded.
fn synthetic_program() -> Vec<u32> {
    vec![
        0xE3A0_1008, // mov  r1, #8
        0xE59B_2000, // ldr  r2, [r11]
        0xE092_2001, // adds r2, r2, r1
        0xE58B_2004, // str  r2, [r11, #4]
        0xE251_1001, // subs r1, r1, #1
        0x1AFF_FFFA, // bne  0x1004
        0xE350_0000, // cmp  r0, #0
        0x0A00_0002, // beq  0x102C
        0xE280_0001, // add  r0, r0, #1
        0xEAFF_FFFE, // b    .
        0xEAFF_FFFE, // b    .
        0xEAFF_FFFE, // b    .
    ]
}

fn main() {
    let program = synthetic_program();
    let init: u64 = 0x9E37_79B9_7F4A_7C15;

    // The single-step path and the cached path must start from the same seeded state.
    {
        let mut cached = new_cpu(&program, &mut Rng(init));
        let mut stepped = new_cpu(&program, &mut Rng(init));

        // A short instruction trace (pc / word / r11) for the first steps.
        {
            let mut tr = new_cpu(&program, &mut Rng(init));
            for i in 0..59u64 {
                let pc = tr.state.pc();
                let idx = ((pc.wrapping_sub(CODE)) / 4) as usize;
                if let Some(&w) = program.get(idx) {
                    let writes_r11 = (w >> 12) & 0xF == 11 || (w >> 16) & 0xF == 11;
                    if writes_r11 || i >= 55 {
                        println!(
                            "step {i}: pc={pc:#x} word={w:08X} r11={:08x}",
                            tr.state.r[11]
                        );
                    }
                }
                tr.run(1).unwrap();
            }
        }
        let _ = &stepped;
        // Compare point by point at the same executed count: the cached path charges whole
        // blocks, so it may execute more instructions than the requested budget.
        let mut first = None;
        for k in [28u64] {
            let mut c = new_cpu(&program, &mut Rng(init));
            let (executed, _) = c.run_cached_counted(k);
            let mut st = new_cpu(&program, &mut Rng(init));
            st.run(executed).unwrap();
            if snapshot(&c) != snapshot(&st) {
                first = Some((k, executed));
                break;
            }
        }
        match first {
            Some((k, executed)) => {
                let mut c = new_cpu(&program, &mut Rng(init));
                let _ = c.run_cached_counted(k);
                let mut st = new_cpu(&program, &mut Rng(init));
                let _ = st.run(executed);
                // Memory differences
                let mut diffs = Vec::new();
                let mut addr = DATA_START;
                while addr < MEMORY_SIZE as u32 {
                    let a = c.memory.peek_u32(addr);
                    let b = st.memory.peek_u32(addr);
                    if a != b {
                        diffs.push(format!("{addr:#x}: block {a:08x} vs step {b:08x}"));
                    }
                    addr += 4;
                }
                println!("{} memory differences: {}", diffs.len(), diffs.join("; "));
                // Find the block that produced the tail instruction and print its IR (with r11 writes marked).
                let tail = c.state.pc();
                let mut start = CODE;
                let mut found = None;
                while start < tail {
                    if let Ok(rynarmic::block::Translation::Block(b)) = rynarmic::block::translate(
                        &mut new_cpu(&program, &mut Rng(1)).memory,
                        start,
                        false,
                    ) {
                        if b.next_pc == tail || (b.start_pc <= tail && b.next_pc > tail) {
                            found = Some(b);
                        }
                    }
                    start += 4;
                }
                if let Some(b) = found {
                    println!(
                        "source block pc={:#x} instructions={} next={:#x}",
                        b.start_pc, b.instruction_count, b.next_pc
                    );
                    for (j, op) in b.ops.iter().enumerate() {
                        let mark = if format!("{op:?}").contains("Some(11)")
                            || format!("{op:?}").contains("a: 11")
                            || format!("{op:?}").contains("b: 11")
                        {
                            " <<<< r11"
                        } else {
                            ""
                        };
                        println!("  [{j}] {op:?}{mark}");
                    }
                }
                let pc = c.state.pc();
                let index = ((pc.wrapping_sub(CODE)) / 4) as usize;
                println!(
                    "earliest divergence: budget {k}, {executed} executed, block tail pc={pc:#x}"
                );
                println!(
                    "  tail instruction word={:08X?}",
                    program.get(index.saturating_sub(1))
                );
                println!("  block: {}", snapshot(&c));
                println!("  step : {}", snapshot(&st));
            }
            None => println!("no divergence at the sampled instruction counts"),
        }
    }
}
