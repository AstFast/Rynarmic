//! The compiled-region cache and the driver that runs it.
//!
//! A *region* is the unit this backend compiles and caches: a set of basic blocks that start at a
//! common entry and hand control to each other through the inline `br_table` dispatcher of
//! [`super::compile_batch_inline_with_layout`]. Registers stay in wasm locals across block
//! boundaries, so a region boundary costs one charge and one `br` instead of a call and a reload.
//!
//! # What a region promises
//!
//! * it is keyed by `(entry PC, instruction set)` and by the **set of blocks it contains**, so a
//!   region is never reused for a different successor set;
//! * every block in it either compiles or is not in it. Refusal is reserved for a block that
//!   cannot name its instructions (assembled by hand without an `op_pc` table); such a block is
//!   *never* part of a region — the region is truncated to the contiguous prefix the emitter
//!   accepted, and that block is interpreted one instruction at a time by `Cpu`. The refusal is
//!   remembered, so the walk is paid once rather than per call. An absolute address outside every
//!   declared window is **not** a refusal: it becomes a side exit at that instruction, so the rest
//!   of the block still runs compiled;
//! * an entry whose **first** operation already leaves the region is not compiled at all. The
//!   module could never execute a compiled instruction, yet every call would pay the state sync,
//!   the spill and an instantiation to report `executed == 0`, which the driver discards. It is a
//!   value judgement, not a refusal — the emitter covers that block — and unlike a refusal it is
//!   counted on its own ([`WasmCounters::regions_skipped_unprofitable`]);
//! * a `SVC`/`BKPT` compiles. The block writes the pending-exception marker into the state area and
//!   leaves with PC at that instruction — the same place the interpreter stops — and this driver
//!   reads the marker back out and clears it, so the host sees one raise, not a stale one;
//! * a memory access outside every declared window leaves through the module's side-exit record,
//!   with `PC` at the accessing instruction and the register file and `CPSR` exactly as they stood
//!   **before** it ran. The host decides what that means: an MMIO register or a watchpoint it
//!   serves itself, or — for an unmapped page — a fault, resolved by interpreting that one
//!   instruction, which is the only thing that reproduces the interpreter's partial effects;
//! * the instruction budget is charged per whole block, so a call may overshoot the request by at
//!   most one block — the same policy the x64 backend uses;
//! * a call copies only the part of the guest state the region touches: the registers its blocks
//!   load or write, `CPSR`, and `SPSR` only when the region contains an `MRS`/`MSR` that addresses
//!   it. Handing the whole file over each way would cost sixteen registers on a call that may
//!   execute a handful of instructions — see [`WasmCounters::state_sync_words`].
//!
//! # What it does not do
//!
//! Guest RAM is not copied: the module indexes the linear memory the host filled, and writes into
//! it in place; keeping that in sync with the host's pages is the host's job (see
//! [`super::layout`]). Per call this runner moves only registers, `CPSR`, `SPSR`, `PC`, the budget,
//! the side-exit record and the pending-exception marker, and it moves them through
//! [`super::layout::MemoryWords`] rather than a slice, so a `wasm32` host can answer out of its own
//! linear memory.
//!
//! # Copy hosts and shared-memory hosts
//!
//! Under the **copy model** ([`super::WasmRuntime::shared_memory`] false, the default) each region
//! is a separate instance with its own memory, so a call cannot cross into a region nobody seeded:
//! the driver ends the call at the boundary and the host loop is seed, run, flush.
//!
//! Under a **shared memory** every instance addresses the same bytes the guest does, so no seeding
//! is needed and the driver may keep going from one region into the next inside a single call. The
//! two copy hooks ([`WasmBackend::with_memory`], [`WasmBackend::last_region_memory_mut`]) then
//! answer `None`, and [`crate::Cpu::wasm_sync_memory`] is a documented no-op.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::block::{self, BasicBlock, Translation};
use crate::cpu::ExceptionKind;
use crate::ir::{Address, IrOp, Value};
use crate::memory::Memory;
use crate::state::ArmState;

use super::layout::{MemoryWords, SideExit, WasmLayout};
use super::runtime::{CompileTicket, Compiled, WasmInstance, WasmRuntime, WasmRuntimeError};
use super::{BatchOptions, compile_batch_inline_with_layout};

/// How many blocks one region may hold.
///
/// Small enough that a region is compiled well inside one frame's work, large enough that a hot
/// loop usually fits in one region.
pub const MAX_REGION_BLOCKS: usize = 16;

/// How far (in bytes of guest address space) a region may reach from its entry.
pub const MAX_REGION_SPAN: u32 = 0x1000;

/// How many regions the cache holds before the oldest is evicted.
pub const MAX_CACHED_REGIONS: usize = 256;

/// How many emitted modules are kept by content hash for reuse after invalidation.
pub const MAX_CACHED_MODULES: usize = 64;

/// What stopped one call into a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasmStop {
    /// The requested instruction budget ran out (or the region ended and nothing was left to do).
    Budget,
    /// The compile quota ran out with an entry still to compile.
    ///
    /// The guest did advance — the entry was interpreted instead — but at least one reachable
    /// address has no region yet, so a host that wants it compiled should call again with a
    /// refreshed quota ([`crate::Cpu::set_compile_budget`]). Never reported when the quota is
    /// unlimited, which is the default.
    CompileBudget,
    /// An access left the declared windows; the host has to serve it.
    SideExit(SideExit),
    /// The module raised a `SVC`/`BKPT`. PC is at the raising instruction, which is where the
    /// interpreter leaves it, and the register file and CPSR already reflect everything before it.
    Raised(ExceptionKind),
    /// The engine refused to run the module (a trap, an out-of-bounds access, a broken module).
    EngineTrap,
    /// The interpreter raised (a `SVC`, a `BKPT`, an unsupported encoding) while serving a block
    /// the backend refused to compile.
    Exception,
    /// No backend is installed on this `Cpu`; nothing was executed.
    NotInstalled,
}

/// The outcome of one call into the compiled backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WasmRun {
    /// Guest instructions executed, from the module's own budget accounting.
    pub executed: u64,
    /// Where the guest stands now.
    pub pc: u32,
    /// Why the call returned.
    pub stop: WasmStop,
}

/// Running totals, for tests and for a host that wants to watch its own code churn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WasmCounters {
    /// Regions successfully compiled.
    pub regions_compiled: usize,
    /// Blocks that went into those regions.
    pub blocks_compiled: usize,
    /// Compile attempts the emitter refused (`Unsupported`), split by why — so a host can tell a
    /// shape the emitter does not cover from a block that arrived without an instruction-address
    /// table.
    ///
    /// One refusal can count more than one: the region builder does not learn *which* block the
    /// emitter objected to, so it retries with a one-shorter prefix and may refuse that too.
    ///
    /// [`rejection::ABSOLUTE_UNSERVABLE`] is a sentinel rather than a category: an absolute address
    /// outside every window is a side exit now, so nothing in this crate produces it. A non-zero
    /// count means an emitter change let a refusal creep back in.
    pub blocks_rejected: [usize; 3],
    /// Regions whose entry block leaves the region on its first operation, so compiling them could
    /// never execute a compiled instruction. They are left to the interpreter: a call into such a
    /// region would pay the state sync, the spill and an instantiation only to report
    /// `executed == 0`, which the driver discards.
    pub regions_skipped_unprofitable: usize,
    /// Region builds deferred because the compile quota was exhausted.
    ///
    /// A deferral is not a refusal: nothing is remembered as unusable, the entry is simply
    /// interpreted this call and compiled on a later one.
    pub regions_deferred: usize,
    /// Regions dropped by the cache size limit.
    pub regions_evicted: usize,
    /// Words copied between the guest state and the module across all calls: sixteen registers each
    /// way plus the control slots, before any region shrinks it to what it actually touches. For a
    /// host measuring its own per-call cost, this is the number that matters for short slices.
    pub state_sync_words: usize,
    /// Calls that ended in a side exit.
    pub side_exits: usize,
    /// Calls that ended in a `SVC`/`BKPT` raised by compiled code.
    pub raised: usize,
    /// Calls where the engine failed.
    pub engine_traps: usize,
    /// Compilations that reused an emitted module instead of re-emitting it.
    pub module_hits: usize,
    /// Compilations that emitted a fresh module.
    pub module_misses: usize,
    /// Regions handed to the host for background compilation.
    pub regions_queued: usize,
    /// Background compilations that completed and were installed.
    pub regions_async_ready: usize,
}

/// The index into [`WasmCounters::blocks_rejected`] for each refusal reason.
mod rejection {
    /// A shape the emitter does not cover at all (`Unsupported`).
    pub const SHAPE: usize = 0;
    /// An absolute (PC-relative) access the layout cannot serve. Kept as a sentinel: the emitter
    /// side-exits these instead of refusing, so this must stay at zero (see the field docs).
    pub const ABSOLUTE_UNSERVABLE: usize = 1;
    /// A block handed to the emitter without a complete `op_pc` table, so an exact side exit is
    /// impossible. Only a `BasicBlock` assembled by hand can reach this.
    pub const NO_OPERATION_PC: usize = 2;
}

fn rejection_index(reason: &str) -> usize {
    if reason.contains("absolute") {
        rejection::ABSOLUTE_UNSERVABLE
    } else if reason.contains("op_pc") {
        rejection::NO_OPERATION_PC
    } else {
        rejection::SHAPE
    }
}

/// One compiled region: an instantiated module plus everything the driver needs to call it.
struct Region {
    instance: Box<dyn WasmInstance>,
    entry_pc: u32,
    /// The block starts the region dispatches to, in slot order.
    blocks: Vec<u32>,
    /// Which parts of the guest state this region actually moves through the state area.
    sync: StateSync,
}

/// A module the host is compiling in the background, with what the region will need when it lands.
struct PendingCompile {
    ticket: CompileTicket,
    /// The block starts, kept from the plan so installation does not have to plan again.
    blocks: Vec<u32>,
    sync: StateSync,
}

/// Which registers a region touches, so a call copies only those instead of the whole file.
///
/// The emitter loads exactly the registers its batch reads — plus those it writes, because a fault
/// may land before the first write — and spills exactly the registers its blocks write. This mirrors
/// that aggregation ([`super::analyse`]) over the blocks the region was actually built from, so it
/// is a **superset** of what the module touches. A superset is safe; a subset would hand the module
/// a stale local.
#[derive(Clone, Copy, Debug, Default)]
struct StateSync {
    /// Registers the module loads at entry.
    reads: u16,
    /// Registers the module may spill back on exit.
    writes: u16,
    /// Whether the region addresses the `SPSR` word. `MRS`/`MSR` reach it directly through the
    /// state area rather than through a local, so only they need it seeded or read back.
    spsr: bool,
}

/// The state a region built from `blocks` moves, aggregated the way the batch prologue does it.
fn sync_for(blocks: &[BasicBlock]) -> StateSync {
    let mut sync = StateSync::default();
    for block in blocks {
        let (needs, writes) = super::analyse(block);
        sync.reads |= needs | writes;
        sync.writes |= writes;
        sync.spsr |= block.ops.iter().any(|op| {
            matches!(
                op,
                IrOp::ReadStatus { spsr: true, .. } | IrOp::WriteStatus { spsr: true, .. }
            )
        });
    }
    sync
}

/// The compiled backend: a runtime, a layout, and the caches.
pub struct WasmBackend {
    runtime: Box<dyn WasmRuntime>,
    layout: WasmLayout,
    regions: HashMap<(u32, bool), Region>,
    /// Insertion order, for deterministic eviction.
    order: VecDeque<(u32, bool)>,
    /// Emitted modules by content hash, so a recompile after invalidation skips the emitter.
    modules: HashMap<u64, Vec<u8>>,
    modules_order: VecDeque<u64>,
    /// Entries the emitter refused, so a refused block is not re-translated and re-emitted on
    /// every call. A guest stuck on a refused instruction would otherwise pay a full translation
    /// per step, and the rejection counters would climb without anything new being learned.
    /// [`Self::invalidate`] clears it, because the guest's own code may have changed.
    refused: HashSet<(u32, bool)>,
    /// Modules the host is compiling in the background, by entry. While a ticket is here the entry
    /// is interpreted; a later call polls the ticket and installs the region.
    pending: HashMap<(u32, bool), PendingCompile>,
    counters: WasmCounters,
    /// The region the most recent call entered, so a host can flush guest RAM back out.
    last: Option<(u32, bool)>,
    options: BatchOptions,
    max_regions: usize,
    max_modules: usize,
    /// Whether the host declared one live memory shared by every instance
    /// ([`super::WasmRuntime::shared_memory`]), read once in [`WasmBackend::new`].
    shared: bool,
}

/// The blocks a region entered at `(entry_pc, thumb)` holds, in slot order.
///
/// This is the walk [`WasmBackend::run`] performs before compiling: it starts at the entry and
/// follows the successors it can see statically (a branch target, a fallthrough, or both), bounded
/// by [`MAX_REGION_BLOCKS`] and [`MAX_REGION_SPAN`]. Blocks the emitter then refuses are still in
/// the list — `run` is the one that truncates, by retrying with a shorter prefix — so a caller that
/// wants exactly the compiled module compiles the list and keeps whatever prefix the emitter
/// accepts, which is what `run` does.
///
/// Exposed because a test (or a host diagnosing a miscompile) has to be able to reproduce the same
/// block set the backend would compile, without duplicating the successor rules.
pub fn plan_region<M: Memory>(entry_pc: u32, thumb: bool, memory: &mut M) -> Vec<BasicBlock> {
    let mut blocks: Vec<BasicBlock> = Vec::new();
    let mut seen: Vec<u32> = Vec::new();
    let mut queue: VecDeque<u32> = VecDeque::new();
    queue.push_back(entry_pc);
    while let Some(pc) = queue.pop_front() {
        if seen.contains(&pc) || blocks.len() >= MAX_REGION_BLOCKS {
            continue;
        }
        if pc.wrapping_sub(entry_pc) >= MAX_REGION_SPAN {
            continue;
        }
        seen.push(pc);
        let translated = match block::translate(memory, pc, thumb) {
            Ok(Translation::Block(block)) => block,
            // A single-step address cannot head a region, and nothing may fall into it.
            Ok(Translation::SingleStep) | Err(_) => continue,
        };
        for successor in successors(&translated) {
            queue.push_back(successor);
        }
        blocks.push(translated);
    }
    blocks.sort_by_key(|block| block.start_pc);
    blocks
}

impl WasmBackend {
    /// A backend that compiles with the measured-best portable options.
    pub fn new(runtime: Box<dyn WasmRuntime>, layout: WasmLayout) -> Self {
        let shared = runtime.shared_memory();
        Self {
            runtime,
            layout,
            regions: HashMap::new(),
            order: VecDeque::new(),
            modules: HashMap::new(),
            modules_order: VecDeque::new(),
            refused: HashSet::new(),
            pending: HashMap::new(),
            counters: WasmCounters::default(),
            last: None,
            options: BatchOptions::default(),
            max_regions: MAX_CACHED_REGIONS,
            max_modules: MAX_CACHED_MODULES,
            shared,
        }
    }

    /// Whether the host declared one memory shared by every instance.
    ///
    /// Decided by [`super::WasmRuntime::shared_memory`] when the backend was built. When true there
    /// is nothing to seed: the guest, every region and the host all address the same bytes, so
    /// [`crate::Cpu::wasm_sync_memory`] and [`crate::Cpu::wasm_flush_memory`] are no-ops and a call
    /// may run from region to region.
    pub fn shared_memory(&self) -> bool {
        self.shared
    }

    /// The layout every compiled region is built for.
    pub fn layout(&self) -> &WasmLayout {
        &self.layout
    }

    /// Replaces the layout and drops every region: the modules have the old offsets baked in.
    ///
    /// The module-bytes cache survives, because it is keyed by the emitted bytes — which include
    /// the layout's offsets, so a module built for the old layout can never be handed out for the
    /// new one.
    pub fn set_layout(&mut self, layout: WasmLayout) {
        if self.layout == layout {
            return;
        }
        self.layout = layout;
        self.drop_regions();
    }

    /// The options every region is compiled with.
    pub fn options(&self) -> BatchOptions {
        self.options
    }

    /// Sets the compile options and drops every region (the emitted bytes change).
    pub fn set_options(&mut self, options: BatchOptions) {
        if self.options == options {
            return;
        }
        self.options = options;
        self.drop_regions();
    }

    /// The running totals.
    pub fn counters(&self) -> WasmCounters {
        self.counters
    }

    /// How many regions are cached.
    pub fn region_count(&self) -> usize {
        self.regions.len()
    }

    /// How many emitted modules are cached by content.
    pub fn module_cache_len(&self) -> usize {
        self.modules.len()
    }

    /// Runs `f` on the linear memory of the region entered at `(pc, thumb)`, compiling that region
    /// first if needed.
    ///
    /// This is the hook a host uses to write its guest pages into the module before a call: this
    /// crate never copies guest RAM itself (see the module docs), so *somebody* has to, and doing it
    /// here means the region already exists. Returns `None` when the entry cannot be compiled.
    ///
    /// `may_compile` is the host's compile quota. Seeding requires the region to exist, so a call
    /// that would have to build one spends quota exactly like [`Self::run`] does; when the quota is
    /// used up it returns `None` and counts a deferral instead of compiling anyway. A host that
    /// refreshes its quota per slice therefore builds at most that many regions per slice, whether
    /// they are built here or inside a run.
    /// A shared-memory host has nothing to seed — the module already sees the host's bytes — so
    /// this answers `None` there without compiling anything or spending quota. [`Self::shared_memory`]
    /// tells that apart from "the entry cannot be compiled".
    pub fn with_memory<M: Memory, R>(
        &mut self,
        pc: u32,
        thumb: bool,
        guest: &mut M,
        may_compile: bool,
        f: impl FnOnce(&mut [u8]) -> R,
    ) -> Option<R> {
        if self.shared {
            return None;
        }
        if !may_compile && self.needs_compilation(pc, thumb) {
            self.counters.regions_deferred += 1;
            return None;
        }
        self.region_for(pc, thumb, guest)?;
        let region = self.regions.get_mut(&(pc, thumb))?;
        Some(f(region.instance.memory_mut()?))
    }

    /// The linear memory of the region the last call entered.
    ///
    /// A host reads its guest writes back out through this after [`Self::run`]: every region returns
    /// to the same memory image, so one flush covers whatever ran.
    /// `None` when no call has run yet, or when the host is a shared-memory host: there is no
    /// per-instance copy to flush.
    pub fn last_region_memory_mut(&mut self) -> Option<&mut [u8]> {
        let key = self.last?;
        self.regions.get_mut(&key)?.instance.memory_mut()
    }

    /// The block starts the cached region entered at `(pc, thumb)` dispatches to, if it is cached.
    ///
    /// For tests and diagnostics: it is how a caller can see *which* successors were compiled
    /// together, rather than only that something was.
    pub fn region_blocks(&self, pc: u32, thumb: bool) -> Option<&[u32]> {
        self.regions.get(&(pc, thumb)).map(|r| r.blocks.as_slice())
    }

    /// Caps the region and module caches, for tests that want to see eviction.
    pub fn set_cache_limits(&mut self, regions: usize, modules: usize) {
        self.max_regions = regions.max(1);
        self.max_modules = modules.max(1);
    }

    /// Drops every compiled region, keeping the emitted-module cache.
    ///
    /// A host calls this when its window set changes, when the guest writes to its own code, or
    /// when the arena is reset. Compiled modules have pointers and offsets baked in, so nothing may
    /// survive that.
    pub fn invalidate(&mut self) {
        self.drop_regions();
    }

    fn drop_regions(&mut self) {
        for (_, pending) in self.pending.drain() {
            self.runtime.cancel_instantiate(pending.ticket);
        }
        self.regions.clear();
        self.order.clear();
        self.refused.clear();
    }

    /// Compiles (or looks up) the region entered at `(pc, thumb)`.
    ///
    /// `None` means the entry block cannot be compiled at all: the emitter refused it, so the caller
    /// has to interpret it. `blocks_rejected` records why.
    fn region_for<M: Memory>(&mut self, pc: u32, thumb: bool, memory: &mut M) -> Option<()> {
        let key = (pc, thumb);
        if self.regions.contains_key(&key) {
            return Some(());
        }
        if self.refused.contains(&key) {
            return None;
        }
        if self.pending.contains_key(&key) {
            // Already compiling in the background; the caller interprets until it lands.
            return None;
        }
        let Some((blocks, module)) = self.emit_region(pc, thumb, memory) else {
            // Bounded like a cache, not grown forever: a guest that walks a long run of addresses
            // the emitter refuses should not leak. Clearing on the limit is safe — the next attempt
            // at a remembered address simply translates again.
            if self.refused.len() >= self.max_regions.saturating_mul(4).max(16) {
                self.refused.clear();
            }
            self.refused.insert(key);
            return None;
        };
        let layout = self.layout;
        let block_pcs: Vec<u32> = blocks.iter().map(|block| block.start_pc).collect();
        let sync = sync_for(&blocks);
        // A host that compiles in the background takes the module now and answers through
        // `poll_instantiate`; this call — and every call until it lands — interprets the entry.
        if self.pending.len() < self.max_regions {
            if let Some(ticket) = self.runtime.begin_instantiate(&module, &layout) {
                self.pending.insert(
                    key,
                    PendingCompile {
                        ticket,
                        blocks: block_pcs,
                        sync,
                    },
                );
                self.counters.regions_queued += 1;
                return None;
            }
        }
        let instance = match self.runtime.instantiate(&module, &layout) {
            Ok(instance) => instance,
            Err(_) => {
                self.counters.engine_traps += 1;
                return None;
            }
        };
        self.install_region(key, pc, instance, block_pcs, sync);
        Some(())
    }

    /// Installs a finished region, evicting the oldest when the cache is full.
    fn install_region(
        &mut self,
        key: (u32, bool),
        entry_pc: u32,
        instance: Box<dyn WasmInstance>,
        blocks: Vec<u32>,
        sync: StateSync,
    ) {
        // Evict before inserting, so the cache never exceeds its limit even for one call.
        while self.regions.len() >= self.max_regions {
            match self.order.pop_front() {
                Some(old) => {
                    self.regions.remove(&old);
                    self.counters.regions_evicted += 1;
                }
                None => break,
            }
        }
        self.counters.regions_compiled += 1;
        self.counters.blocks_compiled += blocks.len();
        self.order.push_back(key);
        self.regions.insert(
            key,
            Region {
                instance,
                entry_pc,
                blocks,
                sync,
            },
        );
    }

    /// Collects background compilations that have finished.
    ///
    /// Called at the top of [`Self::run`], so the completion is observed on the next call rather
    /// than mid-call: a host's compiler finishes between turns (a browser resolves the compile
    /// promise between tasks), and the driver keeps interpreting in the meantime.
    fn poll_pending(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let tickets: Vec<((u32, bool), CompileTicket)> = self
            .pending
            .iter()
            .map(|(key, pending)| (*key, pending.ticket))
            .collect();
        for (key, ticket) in tickets {
            match self.runtime.poll_instantiate(ticket) {
                Compiled::Pending => {}
                Compiled::Ready(instance) => {
                    if let Some(pending) = self.pending.remove(&key) {
                        self.counters.regions_async_ready += 1;
                        self.install_region(key, key.0, instance, pending.blocks, pending.sync);
                    }
                }
                Compiled::Failed(_) => {
                    // The engine rejected the module; retrying would fail the same way, so treat
                    // the entry as refused and let the interpreter serve it.
                    self.pending.remove(&key);
                    self.counters.engine_traps += 1;
                    if self.refused.len() >= self.max_regions.saturating_mul(4).max(16) {
                        self.refused.clear();
                    }
                    self.refused.insert(key);
                }
            }
        }
    }

    /// Translates the region's blocks and emits their module.
    ///
    /// The block set is **dense** in the dispatcher's slot space: a missing slot inside the span
    /// would make `br_table` fall through into the next arm's block, so a gap truncates the region
    /// there instead, and the tail is trimmed until the emitter accepts the whole prefix. A block
    /// the emitter refuses is therefore never part of a region — it is interpreted instead.
    fn emit_region<M: Memory>(
        &mut self,
        entry_pc: u32,
        thumb: bool,
        memory: &mut M,
    ) -> Option<(Vec<BasicBlock>, Vec<u8>)> {
        let mut blocks = plan_region(entry_pc, thumb, memory);
        // A block is only usable in a region if every operation can name the instruction it came
        // from — otherwise a side exit inside it could not be reported exactly. `translate` always
        // keeps the two in step, so this guards a future derivation that forgets: it turns a short
        // table into a clean skip here rather than into a refusal of the whole prefix later.
        let short: usize = blocks
            .iter()
            .filter(|block| block.op_pc.len() != block.ops.len())
            .count();
        if short > 0 {
            self.counters.blocks_rejected[rejection::NO_OPERATION_PC] += short;
            blocks.retain(|block| block.op_pc.len() == block.ops.len());
        }
        if blocks.is_empty() {
            return None;
        }
        // A region entered at a block whose first operation already leaves it can never execute a
        // compiled instruction: the module would spill and report `executed == 0` on every single
        // call, the driver would discard that result and interpret instead, and the host would have
        // paid a state sync plus an instantiation for nothing. Leaving the entry to the interpreter
        // is strictly cheaper, and this is a value judgement rather than a refusal — nothing about
        // correctness depends on it.
        if let Some(entry) = blocks.iter().find(|block| block.start_pc == entry_pc)
            && entry_leaves_immediately(entry, &self.layout)
        {
            self.counters.regions_skipped_unprofitable += 1;
            return None;
        }
        blocks.sort_by_key(|block| block.start_pc);
        // A region is indexed by address, and the dispatcher derives its shift from the block
        // starts: ARM blocks are 4 bytes apart, Thumb ones may be 2. The prefix is rebuilt from
        // scratch after every truncation because the shift itself depends on which blocks are in
        // the set — dropping the one block that stepped by two can turn a 2-shift region into a
        // 4-shift one, and "dense" has to mean the same thing here as in the generated `br_table`.
        let mut keep = blocks.len();
        while keep > 0 {
            let candidates = &blocks[..keep];
            let shift = super::slot_shift(candidates, entry_pc);
            let mut dense_len = 0usize;
            for block in candidates {
                if block.start_pc.wrapping_sub(entry_pc) >> shift != dense_len as u32 {
                    break;
                }
                dense_len += 1;
            }
            if dense_len == 0 {
                // The entry is always slot 0, so this is unreachable; shrinking keeps the loop
                // honest instead of spinning if that ever stops being true.
                keep -= 1;
                continue;
            }
            let dense = &candidates[..dense_len];
            match compile_batch_inline_with_layout(dense, entry_pc, self.options, &self.layout) {
                Ok(module) => return Some((dense.to_vec(), self.cached_module(module))),
                Err(reason) => {
                    self.counters.blocks_rejected[rejection_index(reason.0)] += 1;
                    // Drop the last block of the prefix and everything after it: a refused block is
                    // never part of a region, it is interpreted one instruction at a time.
                    keep = dense_len - 1;
                }
            }
        }
        None
    }

    /// Returns the module bytes, reusing a cached copy when this exact code was emitted before.
    ///
    /// The key is a hash of the emitted bytes, so a recompile after [`Self::invalidate`] skips the
    /// emitter and keeps the work of compiling it (which a host runtime may also cache on its side).
    /// Eviction is oldest-first, which keeps it deterministic.
    fn cached_module(&mut self, module: Vec<u8>) -> Vec<u8> {
        let hash = fnv1a(&module);
        if let Some(cached) = self.modules.get(&hash) {
            self.counters.module_hits += 1;
            return cached.clone();
        }
        self.counters.module_misses += 1;
        while self.modules.len() >= self.max_modules {
            match self.modules_order.pop_front() {
                Some(old) => {
                    self.modules.remove(&old);
                }
                None => break,
            }
        }
        self.modules.insert(hash, module.clone());
        self.modules_order.push_back(hash);
        module
    }

    /// Whether running `(pc, thumb)` right now would have to compile a new region.
    ///
    /// An entry already in the cache costs nothing. One already refused, skipped as unprofitable,
    /// or already being compiled in the background will not start new work, so it must not spend
    /// the host's compile quota either.
    pub fn needs_compilation(&self, pc: u32, thumb: bool) -> bool {
        let key = (pc, thumb);
        !self.regions.contains_key(&key)
            && !self.refused.contains(&key)
            && !self.pending.contains_key(&key)
    }

    /// Runs one call into the region entered at the guest's current PC.
    ///
    /// Returns `None` when the entry cannot be compiled, in which case the caller interprets. On
    /// success the guest state has been written back and `run.executed` is the number of guest
    /// instructions the module charged for.
    ///
    /// One call never crosses into another region. A module's linear memory is its own, and this
    /// crate does not copy guest RAM, so leaving for an address that has no region yet ends the call
    /// (the driver sees the new PC and hands control back) rather than running on an image nobody
    /// seeded.
    ///
    /// `may_compile` is the host's compile quota for this turn. When it is `false` and the entry
    /// would need a new region, the call counts a deferral and returns `None` without compiling —
    /// the caller interprets, so the guest keeps moving while the work is spread over later calls.
    pub fn run<M: Memory>(
        &mut self,
        state: &mut ArmState,
        memory: &mut M,
        budget: u64,
        may_compile: bool,
    ) -> Option<WasmRun> {
        // Background compilations land between calls; collect them before deciding anything.
        self.poll_pending();
        let pc = state.pc();
        let thumb = state.thumb();
        if !may_compile && self.needs_compilation(pc, thumb) {
            self.counters.regions_deferred += 1;
            return None;
        }
        self.region_for(pc, thumb, memory)?;
        let region = self.regions.get(&(pc, thumb))?;
        let entry = region.entry_pc;
        // A region is only enterable at its own entry: the dispatcher's table starts there.
        if entry != pc {
            return None;
        }
        let budget = budget.min(u32::MAX as u64) as u32;
        self.last = Some((pc, thumb));
        let region = self.regions.get_mut(&(pc, thumb))?;
        let sync = region.sync;
        let layout = self.layout;
        let instance = &mut *region.instance;
        let synced = sync_in(instance, &layout, state, budget, sync);
        self.counters.state_sync_words += synced;
        let result = instance.run(pc, budget);
        let mut executed = 0u64;
        let stop = match result {
            Ok(returned_pc) => {
                self.counters.state_sync_words += desync(instance, &layout, state, sync);
                // The module charges a whole block before running it, so the remainder can be
                // negative: the overshoot is one block, the same policy the x64 backend uses.
                let remaining = instance.read_word(layout.budget_addr()).unwrap_or(0) as i32;
                executed = (i64::from(budget) - i64::from(remaining)).max(0) as u64;
                // A raise comes first: `SVC`/`BKPT` is a terminator, so the block cannot also have
                // left through a side exit, and the marker is the more specific answer.
                if let Some((breakpoint, imm)) = layout.read_exception(instance) {
                    layout.clear_exception(instance);
                    state.set_pc(returned_pc);
                    state.materialize_lazy_flags();
                    self.counters.raised += 1;
                    let kind = if breakpoint {
                        ExceptionKind::Breakpoint(imm)
                    } else {
                        ExceptionKind::SoftwareInterrupt(imm)
                    };
                    WasmStop::Raised(kind)
                } else {
                    match layout.read_side_exit(instance) {
                        Some(exit) => {
                            // The PC in the record is authoritative: the module spills it with the
                            // register file, so the two always describe the same instruction.
                            state.set_pc(exit.pc);
                            state.materialize_lazy_flags();
                            self.counters.side_exits += 1;
                            WasmStop::SideExit(exit)
                        }
                        None => {
                            state.set_pc(returned_pc);
                            state.materialize_lazy_flags();
                            WasmStop::Budget
                        }
                    }
                }
            }
            Err(_) => {
                self.counters.engine_traps += 1;
                WasmStop::EngineTrap
            }
        };
        let pc = state.pc();
        Some(WasmRun { executed, pc, stop })
    }
}

/// The static successors of a block, in the order the region builder should visit them.
///
/// Only successors a region can enter by address are listed: a computed jump (`bx`, `ldr pc`) is
/// not one, because the region cannot be assembled without knowing the target.
fn successors(block: &BasicBlock) -> Vec<u32> {
    let mut out = Vec::new();
    match block.ops.last() {
        Some(IrOp::Jump {
            target: Value::Imm(target),
        }) => out.push(*target),
        Some(IrOp::BranchConditional {
            target: Value::Imm(target),
            ..
        }) => {
            out.push(*target);
            out.push(block.next_pc);
        }
        Some(IrOp::JumpExchange { .. })
        | Some(IrOp::Swi { .. })
        | Some(IrOp::Breakpoint { .. }) => {}
        _ => out.push(block.next_pc),
    }
    out
}

/// Writes the guest state the module reads at entry: the registers it loads, `CPSR`, `SPSR` when
/// the region addresses it, the budget and the entry PC, and clears the fault, side-exit and
/// exception words.
///
/// Returns how many words it touched, so a host can watch the per-call cost of a region rather than
/// only its execution.
fn sync_in<M: MemoryWords + ?Sized>(
    memory: &mut M,
    layout: &WasmLayout,
    state: &ArmState,
    budget: u32,
    sync: StateSync,
) -> usize {
    let mut words = 0;
    for index in 0..16 {
        if sync.reads & (1 << index) == 0 {
            continue;
        }
        if memory.write_word(layout.r_addr(index), state.r[index as usize]) {
            words += 1;
        }
    }
    if memory.write_word(layout.cpsr_addr(), state.cpsr.bits()) {
        words += 1;
    }
    // `SPSR` is not carried in a local — `MRS`/`MSR` read and write the state area's copy — so the
    // host has to seed it or a `MSR SPSR_*` would merge into whatever the previous call left.
    if sync.spsr && memory.write_word(layout.spsr_addr(), state.spsr.bits()) {
        words += 1;
    }
    for (addr, value) in [
        (layout.budget_addr(), budget),
        (layout.pc_slot_addr(), state.pc()),
        // The module counts down from `budget` too; the wrapper's `n` is the same ceiling.
        (layout.count_slot_addr(), budget),
        (layout.fault_addr(), 0),
    ] {
        if memory.write_word(addr, value) {
            words += 1;
        }
    }
    // A record or a marker left by the previous call would otherwise be read as this call's.
    layout.clear_side_exit(memory);
    layout.clear_exception(memory);
    words += 2;
    words
}

/// Reads back the guest state the module may have changed: the registers it spills, `CPSR`, and
/// `SPSR` when the region addresses it.
///
/// Only `sync.writes` is read back on purpose. A side exit spills *all* sixteen registers, but the
/// untouched ones still hold the values `sync_in` put there, so reading them back would be a no-op
/// at best — and when the region never loaded one, the spilled value is a wasm local's zero, which
/// the guest state must not adopt.
fn desync<M: MemoryWords + ?Sized>(
    memory: &mut M,
    layout: &WasmLayout,
    state: &mut ArmState,
    sync: StateSync,
) -> usize {
    let mut words = 0;
    for index in 0..16 {
        if sync.writes & (1 << index) == 0 {
            continue;
        }
        if let Some(value) = memory.read_word(layout.r_addr(index)) {
            state.r[index as usize] = value;
            words += 1;
        }
    }
    if let Some(cpsr) = memory.read_word(layout.cpsr_addr()) {
        state.cpsr = crate::state::Cpsr::from_bits(cpsr);
        words += 1;
    }
    if sync.spsr
        && let Some(spsr) = memory.read_word(layout.spsr_addr())
    {
        state.spsr = crate::state::Cpsr::from_bits(spsr);
        words += 1;
    }
    words
}

/// FNV-1a over the emitted bytes: the module cache key.
///
/// Collisions are a correctness question, not a performance one — a colliding key would hand back
/// module bytes for a different region. 64 bits over a few kilobytes of code makes that a
/// non-event, and the alternative (comparing every cached module byte for byte) costs more than the
/// recompile it avoids.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Blocks a region refused, for diagnostics: the reason text the emitter gave.
pub fn rejection_reason(err: &super::Unsupported) -> &'static str {
    err.0
}

impl core::fmt::Debug for WasmBackend {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WasmBackend")
            .field("layout", &self.layout)
            .field("regions", &self.regions.len())
            .field("modules", &self.modules.len())
            .field("counters", &self.counters)
            .finish()
    }
}

/// The engine's error type, re-exported so a host can log it without naming the module.
pub type EngineError = WasmRuntimeError;

/// Whether no declared window could ever serve this access, so the emitter makes it an
/// unconditional side exit.
///
/// Conservative on purpose. For a register address it only asks whether *any* window could hold the
/// width, ignoring the static offset the guard also folds in; that can miss an access the guard
/// would reject anyway, but it never claims one is unservable when it is not. A false negative costs
/// the region a wasted compile (the first operation exits), a false positive would skip a region
/// that does work — so the test errs towards compiling.
fn access_is_unservable(layout: &WasmLayout, address: Address, width: u32, write: bool) -> bool {
    match address {
        Address::Absolute(addr) => layout.window_covering(addr, width, write).is_none(),
        Address::Register { .. } => !layout
            .declared()
            .any(|window| (!write || window.writable) && window.len >= width),
    }
}

/// Whether a region entered at `block` could never execute a compiled instruction.
///
/// Only the block's **first** operation matters: an exit leaves the region at that point, so every
/// operation after it is unreachable. A `Cond` guard in front of the access makes it conditional and
/// is therefore not this case — the block does continue when the condition fails.
fn entry_leaves_immediately(block: &BasicBlock, layout: &WasmLayout) -> bool {
    match block.ops.first() {
        Some(IrOp::Load { address, size, .. }) => {
            access_is_unservable(layout, *address, size.bytes(), false)
        }
        Some(IrOp::Store { address, size, .. }) => {
            access_is_unservable(layout, *address, size.bytes(), true)
        }
        // A double access tests each word with its own guard, and the first one is on the low word.
        Some(IrOp::LoadDouble { address, .. }) => access_is_unservable(layout, *address, 4, false),
        Some(IrOp::StoreDouble { address, .. }) => access_is_unservable(layout, *address, 4, true),
        // A multi-register transfer is base-register addressed, so only the width can make it
        // unservable before any address is known.
        Some(IrOp::LoadMultiple { regs, .. }) | Some(IrOp::StoreMultiple { regs, .. }) => {
            let width = 4 * regs.count_ones();
            !layout.declared().any(|window| window.len >= width)
        }
        _ => false,
    }
}
