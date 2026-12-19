//! Prints the shape of each hand-assembled kernel's block graph: how many
//! instructions a block holds, what its terminal looks like, and which chains a
//! straight-line merge could form. It measures the block shapes that chaining
//! can cover without changing execution semantics.
//!
//! `cargo run --example wasm_shape --features wasm-backend`

#[cfg(feature = "wasm-backend")]
#[path = "../tests/support/kernels.rs"]
pub mod kernels;

#[cfg(feature = "wasm-backend")]
mod inner {
    use super::kernels;

    use std::collections::{BTreeMap, BTreeSet};

    use rynarmic::backend::wasm::RAM_SIZE;
    use rynarmic::block::{self, BasicBlock, Translation};
    use rynarmic::{IrOp, Memory, Value};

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

    fn successors(b: &BasicBlock) -> (Vec<u32>, &'static str) {
        let mut jump = None;
        let mut cond = None;
        let mut dynamic = false;
        for op in &b.ops {
            match op {
                IrOp::Jump {
                    target: Value::Imm(t),
                } => jump = Some(*t),
                IrOp::Jump { .. } => dynamic = true,
                IrOp::BranchConditional {
                    target: Value::Imm(t),
                    ..
                } => cond = Some(*t),
                IrOp::BranchConditional { .. } => dynamic = true,
                IrOp::JumpExchange { .. } => dynamic = true,
                _ => {}
            }
        }
        if dynamic {
            return (vec![], "dynamic");
        }
        match (jump, cond) {
            (Some(t), None) => (vec![t], "jump"),
            (None, Some(t)) => (vec![t, b.next_pc], "bcond"),
            _ => (vec![b.next_pc], "fallthrough"),
        }
    }

    /// Greedy straight-line merge: start at an unclaimed block, then keep
    /// appending `successors[0]` while it is the block's only successor, exists
    /// in the batch, is not already in this chain, and the chain is under the cap.
    fn chains(blocks: &[BasicBlock], cap: usize) -> Vec<Vec<usize>> {
        let at: BTreeMap<u32, usize> = blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.start_pc, i))
            .collect();
        let single: Vec<Option<usize>> = blocks
            .iter()
            .map(|b| {
                let (succ, kind) = successors(b);
                if kind == "jump" && succ.len() == 1 {
                    at.get(&succ[0]).copied()
                } else {
                    None
                }
            })
            .collect();
        let inbound = |i: usize| {
            single
                .iter()
                .enumerate()
                .filter(|(_, s)| **s == Some(i))
                .count()
        };
        let mut claimed = vec![false; blocks.len()];
        let mut out = Vec::new();
        for i in 0..blocks.len() {
            if claimed[i] {
                continue;
            }
            let mut chain = vec![i];
            let mut cur = i;
            claimed[i] = true;
            // A block that is itself the target of two chains stays put: merging
            // it in would duplicate its body.
            while chain.len() < cap {
                let Some(next) = single[cur] else { break };
                if claimed[next] || chain.contains(&next) || inbound(next) > 1 {
                    break;
                }
                claimed[next] = true;
                chain.push(next);
                cur = next;
            }
            out.push(chain);
        }
        out
    }

    pub fn shape(name: &str, program: &[u32]) {
        let mut mem = Flat(vec![0; RAM_SIZE as usize]);
        for (i, word) in program.iter().enumerate() {
            let at = kernels::CODE as usize + 4 * i;
            mem.0[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        let program_end = kernels::CODE + 4 * program.len() as u32;
        let mut pending = vec![kernels::CODE];
        let mut seen = BTreeSet::new();
        let mut blocks = Vec::new();
        while let Some(pc) = pending.pop() {
            if pc < kernels::CODE || pc >= program_end || !seen.insert(pc) {
                continue;
            }
            let Some(Translation::Block(b)) =
                Some(block::translate(&mut mem, pc, false).expect("translate"))
            else {
                continue;
            };
            pending.push(b.next_pc);
            let (succ, _) = successors(&b);
            pending.extend(succ.iter().copied());
            blocks.push(b);
        }
        blocks.sort_by_key(|b| b.start_pc);

        println!("\n{name}: {} blocks", blocks.len());
        for b in &blocks {
            let (succ, kind) = successors(b);
            println!(
                "  {:#06x}: {:2} instrs, terminal {kind:11}, next {:#06x}, succ {:?}",
                b.start_pc, b.instruction_count, b.next_pc, succ
            );
        }
        for cap in [2usize, 4] {
            let ch = chains(&blocks, cap);
            let merged: usize = ch.iter().filter(|c| c.len() > 1).map(|c| c.len()).sum();
            let instrs: u32 = blocks.iter().map(|b| b.instruction_count).sum();
            let merged_instrs: u32 = ch
                .iter()
                .filter(|c| c.len() > 1)
                .map(|c| c.iter().map(|i| blocks[*i].instruction_count).sum::<u32>())
                .sum();
            let avg: f64 = ch.iter().map(|c| c.len() as f64).sum::<f64>() / ch.len() as f64;
            println!(
                "  cap {cap}: {} chains (avg {:.2}, longest {}), {merged}/{} blocks merged, {merged_instrs}/{} instrs",
                ch.len(),
                avg,
                ch.iter().map(|c| c.len()).max().unwrap_or(0),
                blocks.len(),
                instrs
            );
            for c in ch.iter().filter(|c| c.len() > 1) {
                let parts: Vec<String> = c
                    .iter()
                    .map(|i| {
                        format!(
                            "{:#x}({})",
                            blocks[*i].start_pc, blocks[*i].instruction_count
                        )
                    })
                    .collect();
                println!("    chain: {}", parts.join(" -> "));
            }
        }
    }
}

#[cfg(feature = "wasm-backend")]
fn main() {
    inner::shape("loop", &inner::kernels::countdown_program());
    inner::shape("read4", &inner::kernels::read4_program());
    inner::shape("udiv", &inner::kernels::udiv_program());
    inner::shape("memcpy", &inner::kernels::memcpy_program());
    inner::shape("call", &inner::kernels::call_program_with_function());
}

#[cfg(not(feature = "wasm-backend"))]
fn main() {
    eprintln!("run with --features wasm-backend");
}
