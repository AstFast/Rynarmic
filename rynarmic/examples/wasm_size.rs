//! Measures the emitted code size for the hand-assembled kernels, so the
//! bytes-per-guest-instruction budget can be checked against real blocks.
//!
//! `cargo run --example wasm_size --features wasm-backend`

#[cfg(feature = "wasm-backend")]
#[path = "../tests/support/kernels.rs"]
pub mod kernels;

#[cfg(feature = "wasm-backend")]
mod inner {
    use super::kernels;

    use rynarmic::Memory;
    use rynarmic::backend::wasm::{RAM_SIZE, compile_block};
    use rynarmic::block::{self, Translation};

    struct Flat(Vec<u8>);

    impl Memory for Flat {
        fn read_u8(&mut self, addr: u32) -> u8 {
            self.0.get(addr as usize).copied().unwrap_or(0)
        }

        fn write_u8(&mut self, addr: u32, value: u8) {
            if let Some(slot) = self.0.get_mut(addr as usize) {
                *slot = value;
            }
        }
    }

    pub fn measure(name: &str, program: &[u32]) {
        let mut mem = Flat(vec![0; RAM_SIZE as usize]);
        for (i, word) in program.iter().enumerate() {
            let at = kernels::CODE as usize + 4 * i;
            mem.0[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }

        // Walk every block reachable from the entry, visiting each once.
        let program_end = kernels::CODE + 4 * program.len() as u32;
        let mut pending = vec![kernels::CODE];
        let mut visited = std::collections::BTreeSet::new();
        let mut blocks = 0;
        let mut instructions = 0u32;
        let mut bytes = 0usize;
        while let Some(pc) = pending.pop() {
            if pc < kernels::CODE || pc >= program_end {
                continue;
            }
            if !visited.insert(pc) {
                continue;
            }
            if std::env::var("SIZE_TRACE").is_ok() {
                println!("visit {pc:#x}");
            }
            match block::translate(&mut mem, pc, false).expect("translate") {
                Translation::Block(b) => {
                    match compile_block(&b) {
                        Ok(code) => bytes += code.len(),
                        Err(why) => {
                            println!("{name}: block {:#x} declined: {}", b.start_pc, why.0);
                            return;
                        }
                    }
                    blocks += 1;
                    instructions += b.instruction_count;
                    pending.push(b.next_pc);
                    for op in &b.ops {
                        let target = match op {
                            rynarmic::IrOp::Jump {
                                target: rynarmic::Value::Imm(t),
                            } => Some(*t),
                            rynarmic::IrOp::BranchConditional {
                                target: rynarmic::Value::Imm(t),
                                ..
                            } => Some(*t),
                            _ => None,
                        };
                        if let Some(t) = target {
                            pending.push(t);
                        }
                    }
                }
                Translation::SingleStep => {}
            }
        }
        println!(
            "{name}: {blocks} blocks, {instructions} instructions, {bytes} bytes = {:.1} bytes/instr",
            bytes as f64 / f64::from(instructions.max(1))
        );
    }
}

#[cfg(feature = "wasm-backend")]
fn main() {
    inner::measure("udiv", &inner::kernels::udiv_program());
    inner::measure("memcpy", &inner::kernels::memcpy_program());
    inner::measure("call", &inner::kernels::call_program_with_function());
}

#[cfg(not(feature = "wasm-backend"))]
fn main() {
    eprintln!("run with --features wasm-backend");
}
