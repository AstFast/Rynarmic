//! Per-IR-operation byte cost: compiles growing prefixes of a block and reports
//! the delta each operation adds, so the volume work targets the real contributors
//! instead of guesses.
//!
//! `cargo run --example wasm_opcost --features wasm-backend`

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

    fn load(program: &[u32]) -> Flat {
        let mut mem = Flat(vec![0; RAM_SIZE as usize]);
        for (i, word) in program.iter().enumerate() {
            let at = kernels::CODE as usize + 4 * i;
            mem.0[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        mem
    }

    pub fn costs(name: &str, program: &[u32]) {
        let mut mem = load(program);
        let mut pending = vec![kernels::CODE];
        let mut visited = std::collections::BTreeSet::new();
        while let Some(pc) = pending.pop() {
            if !visited.insert(pc) {
                continue;
            }
            let b = match block::translate(&mut mem, pc, false).expect("translate") {
                Translation::Block(b) => b,
                Translation::SingleStep => continue,
            };
            pending.push(b.next_pc);
            if b.has_cond {
                println!("{name} {:#x}: skipped (condition guards)", b.start_pc);
                continue;
            }
            let full = compile_block(&b).expect("compile");
            println!(
                "{name} {:#x}: {} ops, {:.1} bytes/instr ({} instructions)",
                b.start_pc,
                b.ops.len(),
                full.len() as f64 / f64::from(b.instruction_count.max(1)),
                b.instruction_count
            );
            let mut prev = 0usize;
            for n in 1..=b.ops.len() {
                let prefix = rynarmic::BasicBlock {
                    start_pc: b.start_pc,
                    next_pc: b.next_pc,
                    terminal_pc: b.terminal_pc,
                    instruction_count: b.instruction_count,
                    ops: b.ops[..n].to_vec(),
                    op_pc: b.op_pc.get(..n).map(<[u32]>::to_vec).unwrap_or_default(),
                    has_cond: false,
                    flag_live_at: vec![true; n + 1],
                    flag_live_mask_at: vec![0xFF; n + 1],
                    entry_flags: b.entry_flags,
                };
                let bytes = compile_block(&prefix).expect("compile prefix").len();
                println!(
                    "    +{:<3} {:>4} bytes  {:?}",
                    bytes - prev,
                    "",
                    format_op(&b.ops[n - 1])
                );
                prev = bytes;
            }
        }
    }

    fn format_op(op: &rynarmic::IrOp) -> String {
        use rynarmic::IrOp;
        match op {
            IrOp::Alu {
                op,
                dst,
                a,
                b,
                set_flags,
            } => format!("alu {op:?} d={dst:?} a={a:?} b={b:?} flags={set_flags}"),
            IrOp::Load { dst, address, .. } => format!("load r{dst} {address:?}"),
            IrOp::Store { src, address, .. } => format!("store r{src} {address:?}"),
            IrOp::BranchConditional { cond, .. } => format!("b{cond}"),
            IrOp::Jump { .. } => "b".to_string(),
            other => format!("{other:?}"),
        }
    }
}

#[cfg(feature = "wasm-backend")]
fn main() {
    inner::costs("memcpy", &inner::kernels::memcpy_program());
    inner::costs("udiv", &inner::kernels::udiv_program());
}

#[cfg(not(feature = "wasm-backend"))]
fn main() {
    eprintln!("run with --features wasm-backend");
}
