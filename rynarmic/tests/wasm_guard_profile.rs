//! Measurement harness: how many windows does `guard_access` actually see?
//!
//! Ignored by the normal suite; run it with `--features wasm-backend --test wasm_guard_profile --
//! --ignored --nocapture`. Reports the window count per layout and the candidate count per guarded
//! access over the shared corpus, the realistic kernels, and synthetic 2/4/8-window hosts. It also
//! prints emitted byte sizes with and without `merge_memory_guards` — that is a code-size figure,
//! not a speed figure; the runtime A/B for merging is `docs/WASM-EXP.md` §W14.
//!
//! No assertions on the distribution: this is evidence for a decision, not a spec.

#![cfg(feature = "wasm-backend")]

#[path = "corpus/mod.rs"]
mod corpus;
#[path = "support/kernels.rs"]
mod kernels;

use std::collections::BTreeMap;

use rynarmic::backend::wasm::region::plan_region;
use rynarmic::backend::wasm::{BatchOptions, WasmLayout, compile_batch_inline_with_layout};
use rynarmic::ir::{Address, IrOp};
use rynarmic::state::ArmState;
use rynarmic::{BasicBlock, SimpleMemory};

const RAM: usize = 0x1_0000;

#[derive(Default)]
struct Stats {
    layouts: BTreeMap<usize, usize>,
    candidates: BTreeMap<usize, usize>,
    paged: usize,
    identity: usize,
    accesses: usize,
    regions: usize,
    blocks: usize,
    with_merge: usize,
    without_merge: usize,
    emitted: usize,
}

fn dense_prefix(blocks: &[BasicBlock], entry: u32) -> Vec<BasicBlock> {
    let shift = if blocks
        .iter()
        .all(|b| b.start_pc.wrapping_sub(entry) % 4 == 0)
    {
        2
    } else {
        1
    };
    let mut kept = Vec::new();
    for block in blocks {
        if block.start_pc.wrapping_sub(entry) >> shift != kept.len() as u32 {
            break;
        }
        kept.push(block.clone());
    }
    kept
}

/// Mirrors `guard_access`'s candidate rule (`write && !writable`, `len < width`) — if that rule
/// changes, update this too. The width is what `guard_access` has to cover; `extra` from writeback
/// is ignored because it only matters for windows smaller than the access, and the default window
/// is 64 KiB.
fn width(op: &IrOp) -> Option<(u32, bool)> {
    match op {
        IrOp::Load { address, size, .. } => {
            if matches!(address, Address::Register { .. }) {
                Some((size.bytes(), false))
            } else {
                None
            }
        }
        IrOp::Store { address, size, .. } => {
            if matches!(address, Address::Register { .. }) {
                Some((size.bytes(), true))
            } else {
                None
            }
        }
        IrOp::Swap { address, byte, .. } => {
            if matches!(address, Address::Register { .. }) {
                Some((if *byte { 1 } else { 4 }, true))
            } else {
                None
            }
        }
        IrOp::LoadDouble { address, .. } => {
            if matches!(address, Address::Register { .. }) {
                Some((8, false))
            } else {
                None
            }
        }
        IrOp::StoreDouble { address, .. } => {
            if matches!(address, Address::Register { .. }) {
                Some((8, true))
            } else {
                None
            }
        }
        IrOp::LoadMultiple { regs, .. } => Some((4 * regs.count_ones(), false)),
        IrOp::StoreMultiple { regs, .. } => Some((4 * regs.count_ones(), true)),
        _ => None,
    }
}

fn observe(blocks: &[BasicBlock], entry: u32, layout: &WasmLayout, stats: &mut Stats) {
    stats.regions += 1;
    stats.blocks += blocks.len();
    *stats.layouts.entry(layout.declared().count()).or_default() += 1;

    for block in blocks {
        for op in &block.ops {
            let Some((need, write)) = width(op) else {
                continue;
            };
            let candidates: Vec<_> = layout
                .declared()
                .filter(|w| !(write && !w.writable) && w.len >= need)
                .collect();
            stats.accesses += 1;
            *stats.candidates.entry(candidates.len()).or_default() += 1;
            if candidates.iter().any(|w| w.host_offset != w.guest_base) {
                stats.paged += 1;
            } else {
                stats.identity += 1;
            }
        }
    }

    let with = compile_batch_inline_with_layout(blocks, entry, BatchOptions::default(), layout);
    let mut no_merge = BatchOptions::default();
    no_merge.merge_memory_guards = false;
    let without = compile_batch_inline_with_layout(blocks, entry, no_merge, layout);
    if let (Ok(on), Ok(off)) = (with, without) {
        stats.with_merge += on.len();
        stats.without_merge += off.len();
        stats.emitted += 1;
    }
}

fn report(title: &str, stats: &Stats) {
    println!("\n=== {title} ===");
    println!(
        "regions {} blocks {} accesses {}",
        stats.regions, stats.blocks, stats.accesses
    );
    println!("layout window count: {:?}", stats.layouts);
    println!(
        "candidate windows per guarded access: {:?}",
        stats.candidates
    );
    println!(
        "guard shape: identity {} paged {}",
        stats.identity, stats.paged
    );
    println!(
        "module bytes: merge on {} off {} (delta on-off {}), {} regions emitted",
        stats.with_merge,
        stats.without_merge,
        stats.with_merge as isize - stats.without_merge as isize,
        stats.emitted
    );
}

#[test]
#[ignore = "measurement harness: run explicitly with --ignored --nocapture"]
fn profile() {
    let mut corpus_stats = Stats::default();
    for program in corpus::PROGRAMS {
        for case in program.cases {
            let mut memory = SimpleMemory::new(0, RAM);
            corpus::install(case, &mut memory, &mut ArmState::default());
            let layout = corpus::layout(case);
            let blocks = dense_prefix(
                &plan_region(case.entry, case.code.thumb(), &mut memory),
                case.entry,
            );
            if !blocks.is_empty() {
                observe(&blocks, case.entry, &layout, &mut corpus_stats);
            }
        }
    }
    report("shared corpus", &corpus_stats);

    // Real-shape kernels, in a plain one-window layout.
    let mut kernel_stats = Stats::default();
    let layout = WasmLayout::default();
    for words in [
        kernels::udiv_program(),
        kernels::cross_loop_program(),
        kernels::countdown_program(),
        kernels::read4_program(),
        kernels::memcpy_program(),
        kernels::memcpy_tail_program(),
    ] {
        let mut memory = SimpleMemory::new(0, RAM);
        memory.write_words(kernels::CODE, &words);
        let blocks = dense_prefix(
            &plan_region(kernels::CODE, false, &mut memory),
            kernels::CODE,
        );
        observe(&blocks, kernels::CODE, &layout, &mut kernel_stats);
    }
    report("realistic kernels", &kernel_stats);

    // Synthetic many-window hosts: what does one extra window cost per guarded access?
    for windows in [2usize, 4, 8] {
        let mut stats = Stats::default();
        let specs: Vec<_> = (0..windows)
            .map(|i| rynarmic::backend::wasm::WindowSpec::ram(i as u32 * 0x1000, 0x1000))
            .collect();
        let layout = WasmLayout::plan(&specs).expect("plan");
        let mut memory = SimpleMemory::new(0, RAM);
        memory.write_words(kernels::CODE, &kernels::read4_program());
        let blocks = dense_prefix(
            &plan_region(kernels::CODE, false, &mut memory),
            kernels::CODE,
        );
        observe(&blocks, kernels::CODE, &layout, &mut stats);
        report(
            &format!("read4 with {windows} non-identity windows"),
            &stats,
        );
    }
}
