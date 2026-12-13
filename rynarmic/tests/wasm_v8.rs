//! A second engine on the **same programs** the interpreter differential uses.
//!
//! `wasmi` is an interpreter, so `wasm_region`'s differential proves what a module *means* on one
//! implementation. It cannot prove two things this file does:
//!
//! * that a production validator-and-JIT **accepts** the module (a module `wasmi` tolerates but V8
//!   rejects is a broken backend for every browser host), and
//! * that a second implementation of the same specification agrees on the result, byte for byte.
//!
//! Both tests read [`corpus`]. Every program there is compiled and run here, so a fixture cannot
//! be widened in one test and left stale in the other. Each case is compiled with the production
//! [`plan_region`] walk and [`BatchOptions`], in the layout the case declares — this is the module
//! `Cpu` would ship, not an approximation of it.
//!
//! Programs that leave one region for another are handled the way a host handles them: `wasmi`
//! runs a tape of frames, planning each entry against the guest image the previous frame left,
//! and V8 replays that tape with the same module bytes and the same memory at every frame. Each
//! frame is compared separately, so a divergence names the entry that produced it. A side exit or
//! a pending exception ends the tape: serving either one is the host's job, and neither engine
//! should guess at it.
//!
//! Skipped when `node` is not available (`RYNARMIC_NODE` overrides the executable), the way the
//! unicorn differentials are skipped without `RYNARMIC_UNICORN`.

#![cfg(feature = "wasm-backend")]

mod corpus;

use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;

use corpus::Case;
use rynarmic::backend::wasm::layout::STATUS_SIDE_EXIT;
use rynarmic::backend::wasm::region::plan_region;
use rynarmic::backend::wasm::{BatchOptions, WasmLayout, compile_batch_inline_with_layout};
use rynarmic::state::ArmState;
use rynarmic::{BasicBlock, SimpleMemory};
use wasmi::{Engine, Instance, Linker, Memory as WasmiMemory, MemoryType, Module, Store};

/// The guest address space every fixture fits in.
const RAM: usize = 0x1_0000;

// ---------------------------------------------------------------------------------------------
// One frame: the module, the memory handed to it, and what wasmi got back.
// ---------------------------------------------------------------------------------------------

struct Frame {
    label: String,
    module: Vec<u8>,
    before: Vec<u8>,
    after: Vec<u8>,
    /// The arguments the host handed to `run`, so V8 gets exactly the same call.
    entry: u32,
    budget: u32,
    returned: u32,
}

/// The prefix of a planned region the dispatcher can express, mirroring the backend's rule: slot `i`
/// sits at `entry + (i << shift)`, with the shift derived from the block starts.
fn dense_prefix(blocks: &[BasicBlock], entry: u32) -> Vec<BasicBlock> {
    let shift = if blocks
        .iter()
        .all(|block| block.start_pc.wrapping_sub(entry) % 4 == 0)
    {
        2
    } else {
        1
    };
    let mut kept: Vec<BasicBlock> = Vec::new();
    for block in blocks {
        if block.start_pc.wrapping_sub(entry) >> shift != kept.len() as u32 {
            break;
        }
        kept.push(block.clone());
    }
    kept
}

fn word(image: &[u8], at: u32) -> u32 {
    let at = at as usize;
    u32::from_le_bytes([image[at], image[at + 1], image[at + 2], image[at + 3]])
}

fn put_word(image: &mut [u8], at: u32, value: u32) {
    let at = at as usize;
    image[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// The guest image a case starts from. Code can live outside the declared windows — instruction
/// fetch never goes through a window — so keep the whole guest and overlay only the windows from
/// the module's memory after each frame.
fn guest_image(case: &Case) -> Vec<u8> {
    let mut memory = SimpleMemory::new(0, RAM);
    let mut state = ArmState::default();
    corpus::install(case, &mut memory, &mut state);
    memory.as_slice().to_vec()
}

fn overlay_windows(layout: &WasmLayout, guest: &mut [u8], linear: &[u8]) {
    for window in layout.declared() {
        let host = window.host_offset as usize;
        let base = window.guest_base as usize;
        let len = window.len as usize;
        guest[base..base + len].copy_from_slice(&linear[host..host + len]);
    }
}

/// The module's memory at a call boundary: guest bytes in their windows, the register file and
/// status words the module reads at entry, and the call's budget.
fn seed(layout: &WasmLayout, guest: &[u8], state: &ArmState, pc: u32, budget: u32) -> Vec<u8> {
    let mut linear = vec![0u8; layout.byte_len() as usize];
    for window in layout.declared() {
        let host = window.host_offset as usize;
        let base = window.guest_base as usize;
        let len = window.len as usize;
        linear[host..host + len].copy_from_slice(&guest[base..base + len]);
    }
    for index in 0..16 {
        put_word(&mut linear, layout.r_addr(index), state.r[index as usize]);
    }
    put_word(&mut linear, layout.cpsr_addr(), state.cpsr.bits());
    put_word(&mut linear, layout.spsr_addr(), state.spsr.bits());
    patch_call(layout, &mut linear, pc, budget);
    linear
}

/// The only words a second call into the same layout has to change. The register file, the guest
/// bytes and the state area all carry over from the previous frame exactly as a host would leave
/// them; clearing the record and the marker keeps a previous call's answer out of this one.
fn patch_call(layout: &WasmLayout, linear: &mut [u8], pc: u32, budget: u32) {
    for (at, value) in [
        (layout.budget_addr(), budget),
        (layout.pc_slot_addr(), pc),
        (layout.count_slot_addr(), budget),
        (layout.fault_addr(), 0),
    ] {
        put_word(linear, at, value);
    }
    layout.clear_side_exit(linear);
    layout.clear_exception(linear);
}

fn compile(blocks: &[BasicBlock], entry: u32, layout: &WasmLayout) -> Vec<u8> {
    compile_batch_inline_with_layout(blocks, entry, BatchOptions::default(), layout)
        .expect("the case's every block is emittable")
}

/// Plans and runs one case on wasmi, returning the tape V8 has to replay.
fn tape(case: &Case, label: &str) -> Vec<Frame> {
    let layout = corpus::layout(case);
    let mut state = ArmState::default();
    corpus::install(case, &mut SimpleMemory::new(0, RAM), &mut state);

    let mut guest = guest_image(case);
    let mut linear = seed(&layout, &guest, &state, case.entry, case.budget);
    let mut pc = case.entry;
    let mut remaining = case.budget;
    let mut frames = Vec::new();

    while remaining > 0 {
        let thumb = word(&linear, layout.cpsr_addr()) & 0x20 != 0;
        let mut memory = SimpleMemory::new(0, RAM);
        memory.as_mut_slice().copy_from_slice(&guest);
        let blocks = dense_prefix(&plan_region(pc, thumb, &mut memory), pc);
        if blocks.is_empty() {
            break;
        }
        let module = compile(&blocks, pc, &layout);
        patch_call(&layout, &mut linear, pc, remaining);
        let before = linear.clone();
        let (mut after, returned) = run_wasmi(&module, &layout, &before, pc, remaining)
            .unwrap_or_else(|error| panic!("{label}: wasmi: {error}"));

        let executed = i64::from(remaining) - i64::from(word(&after, layout.budget_addr()));
        frames.push(Frame {
            label: format!("{label}#{}", frames.len()),
            module,
            before,
            after: after.clone(),
            entry: pc,
            budget: remaining,
            returned,
        });

        if executed <= 0 {
            break;
        }
        if word(&after, layout.status_addr()) == STATUS_SIDE_EXIT
            || layout.read_exception(&mut after).is_some()
        {
            break;
        }
        remaining = (i64::from(remaining) - executed).max(0) as u32;
        pc = returned;
        overlay_windows(&layout, &mut guest, &after);
        linear = after;
    }
    frames
}

/// Runs one frame on wasmi and hands back the whole linear memory and the returned PC.
fn run_wasmi(
    module: &[u8],
    layout: &WasmLayout,
    image: &[u8],
    pc: u32,
    budget: u32,
) -> Result<(Vec<u8>, u32), String> {
    let engine = Engine::default();
    let module = Module::new(&engine, module).map_err(|error| format!("validate: {error}"))?;
    let mut store = Store::new(&engine, ());
    let memory_type = MemoryType::new(layout.min_pages, layout.max_pages)
        .map_err(|error| format!("memory type: {error}"))?;
    let memory =
        WasmiMemory::new(&mut store, memory_type).map_err(|error| format!("memory: {error}"))?;

    let mut linker = Linker::new(&engine);
    linker
        .define("env", "memory", memory)
        .map_err(|error| format!("import: {error}"))?;
    let instance: Instance = linker
        .instantiate(&mut store, &module)
        .and_then(|pre| pre.start(&mut store))
        .map_err(|error| format!("instantiate: {error}"))?;
    memory.data_mut(&mut store).copy_from_slice(image);

    let run = instance
        .get_typed_func::<(i32, i32), i32>(&store, "run")
        .map_err(|error| format!("export: {error}"))?;
    let returned = run
        .call(&mut store, (pc as i32, budget as i32))
        .map_err(|error| format!("run: {error}"))?;
    Ok((memory.data(&store).to_vec(), returned as u32))
}

// ---------------------------------------------------------------------------------------------
// V8, through `node`. One process for the whole tape: `node`'s start-up cost would otherwise be
// the dominant cost of a corpus this size.
// ---------------------------------------------------------------------------------------------

const DRIVER: &str = r#"
import { readFileSync, writeFileSync } from 'node:fs';
const [, , manifestPath] = process.argv;
for (const line of readFileSync(manifestPath, 'utf8').split('\n')) {
  if (!line) continue;
  const [dir, pages, pc, budget] = line.split('\t');
  try {
    const module = await WebAssembly.compile(readFileSync(dir + '/module.wasm'));
    const memory = new WebAssembly.Memory({ initial: Number(pages), maximum: Number(pages) });
    const instance = await WebAssembly.instantiate(module, { env: { memory } });
    new Uint8Array(memory.buffer).set(readFileSync(dir + '/before.bin'));
    const pcOut = instance.exports.run(Number(pc) | 0, Number(budget) | 0);
    writeFileSync(dir + '/after.bin', Buffer.from(memory.buffer));
    writeFileSync(dir + '/return.txt', String(pcOut | 0));
  } catch (error) {
    writeFileSync(dir + '/error.txt', String(error));
  }
}
"#;

fn node_binary() -> Option<String> {
    if let Ok(path) = std::env::var("RYNARMIC_NODE") {
        return Some(path);
    }
    let probe = Command::new("node").arg("--version").output().ok()?;
    probe.status.success().then(|| "node".to_string())
}

/// Writes the tape out and lets V8 replay it in one process. Each frame gets its own module and
/// its own memory — a region is a separate instance with its own linear memory, and that is the
/// contract both engines are being held to.
fn run_v8(node: &str, root: &Path, frames: &[Frame]) -> Result<Vec<(Vec<u8>, u32)>, String> {
    let mut manifest = String::new();
    for (index, frame) in frames.iter().enumerate() {
        let dir = root.join(format!("frame-{index:04}"));
        std::fs::create_dir_all(&dir).map_err(|error| format!("temp dir: {error}"))?;
        std::fs::write(dir.join("module.wasm"), &frame.module)
            .map_err(|error| format!("module: {error}"))?;
        std::fs::write(dir.join("before.bin"), &frame.before)
            .map_err(|error| format!("image: {error}"))?;
        manifest.push_str(&format!(
            "{}\t{}\t{}\t{}\n",
            dir.to_string_lossy(),
            frames_pages(frame),
            frame.entry,
            frame.budget
        ));
    }
    let manifest_path = root.join("manifest.txt");
    std::fs::write(&manifest_path, manifest).map_err(|error| format!("manifest: {error}"))?;
    let driver = root.join("driver.mjs");
    std::fs::write(&driver, DRIVER).map_err(|error| format!("driver: {error}"))?;

    let output = Command::new(node)
        .arg(&driver)
        .arg(&manifest_path)
        .output()
        .map_err(|error| format!("running `{node}`: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "V8 failed the tape: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }

    let mut results = Vec::new();
    for (index, frame) in frames.iter().enumerate() {
        let dir = root.join(format!("frame-{index:04}"));
        if let Ok(error) = std::fs::read_to_string(dir.join("error.txt")) {
            return Err(format!(
                "{}: V8 rejected or failed the module: {error}",
                frame.label
            ));
        }
        let after = std::fs::read(dir.join("after.bin"))
            .map_err(|error| format!("{}: after.bin: {error}", frame.label))?;
        let returned: u32 = std::fs::read_to_string(dir.join("return.txt"))
            .map_err(|error| format!("{}: return.txt: {error}", frame.label))?
            .trim()
            .parse()
            .map_err(|error| format!("{}: returned PC: {error}", frame.label))?;
        results.push((after, returned));
    }
    Ok(results)
}

/// The number of 64 KiB pages the module imports.
fn frames_pages(frame: &Frame) -> u32 {
    (frame.before.len() / 0x1_0000) as u32
}

/// First byte where two images disagree, for a failure message that says *where*.
fn first_difference(left: &[u8], right: &[u8]) -> Option<(usize, u8, u8)> {
    left.iter()
        .zip(right)
        .position(|(a, b)| a != b)
        .map(|at| (at, left[at], right[at]))
}

#[test]
fn v8_and_wasmi_agree_on_every_case() {
    let Some(node) = node_binary() else {
        eprintln!("skipping the V8 differential: no `node` (set RYNARMIC_NODE to point at one)");
        return;
    };
    let root = std::env::temp_dir().join(format!("rynarmic-v8-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("temp root");

    let mut frames = Vec::new();
    let mut cases = 0usize;
    for program in corpus::PROGRAMS {
        for case in program.cases {
            cases += 1;
            let label = format!("{}/{}", program.name, case.label);
            let built = tape(case, &label);
            assert!(
                !built.is_empty(),
                "{label}: no region was ever planned, so V8 saw no module"
            );
            frames.extend(built);
        }
    }

    let results = run_v8(&node, &root, &frames)
        .unwrap_or_else(|message| panic!("V8 differential: {message}"));
    assert_eq!(results.len(), frames.len(), "every frame has to reach V8");
    eprintln!(
        "V8 differential: {cases} cases, {} frames compared",
        frames.len()
    );
    for (frame, (actual, returned)) in frames.iter().zip(results) {
        assert_eq!(
            returned, frame.returned,
            "{}: the returned PC differs",
            frame.label
        );
        if let Some((at, ours, theirs)) = first_difference(&frame.after, &actual) {
            panic!(
                "{}: V8 and wasmi disagree at {at:#x} (wasmi {ours:#04x}, V8 {theirs:#04x})",
                frame.label
            );
        }
        assert_eq!(
            frame.after.len(),
            actual.len(),
            "{}: linear memory size",
            frame.label
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}

/// Which operation families the corpus actually exercises, by `Debug` variant name.
fn families() -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    let mut state = ArmState::default();
    for program in corpus::PROGRAMS {
        for case in program.cases {
            let mut memory = SimpleMemory::new(0, RAM);
            corpus::install(case, &mut memory, &mut state);
            for block in plan_region(case.entry, case.code.thumb(), &mut memory) {
                for op in &block.ops {
                    let rendered = format!("{op:?}");
                    let name = rendered
                        .split([' ', '{'])
                        .next()
                        .unwrap_or_default()
                        .to_string();
                    seen.insert(name);
                }
            }
        }
    }
    seen
}

#[test]
fn the_corpus_covers_every_emitted_operation_family() {
    // A family the emitter has a branch for but the corpus never produces is a shape V8 has never
    // validated. Adding one to the emitter without a fixture in the shared corpus fails this test.
    let required = [
        "Alu",
        "Mul",
        "MulLong",
        "MulHalf",
        "Saturating",
        "Clz",
        "Swap",
        "Load",
        "Store",
        "LoadDouble",
        "StoreDouble",
        "LoadMultiple",
        "StoreMultiple",
        "ReadStatus",
        "WriteStatus",
        "Cond",
        "Jump",
        "BranchConditional",
        "JumpExchange",
        "Swi",
        "Breakpoint",
    ];
    let seen = families();
    let missing: Vec<&str> = required
        .iter()
        .copied()
        .filter(|name| !seen.contains(*name))
        .collect();
    assert!(
        missing.is_empty(),
        "the shared corpus never exercises {missing:?}; seen: {seen:?}"
    );
}
