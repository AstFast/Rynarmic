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
//! * a call moves the guest state as an image of `ArmState` in one `write_bytes` each way plus the
//!   three scratch words, rather than one host call per field: on an SVC-heavy guest the region
//!   call happens every few dozen instructions, and a dozen virtual `write_word`/`read_word` calls
//!   per call cost more than the image transfer — see [`WasmCounters::state_sync_words`]. The
//!   emitter only spills the registers a block wrote, so an untouched register in the read-back
//!   image still holds the value `sync_in` seeded;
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

use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};

/// A multiply-xor hasher for the backend's `(pc, thumb)` tables.
///
/// The fallback driver asks "is there a region for this block" for every interpreted block —
/// millions of times per slice on a guest whose working set exceeds a frame's compile quota — and
/// the default `RandomState`'s SipHash round function showed up as a large share of that loop.
/// The keys are a guest address and a bit; folding them with one multiply-xor each is enough for
/// a short-lived local cache table.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut value = self.0;
        for &byte in bytes {
            value = (value ^ u64::from(byte)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = value;
    }

    fn write_u8(&mut self, value: u8) {
        self.0 = (self.0 ^ u64::from(value)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_u32(&mut self, value: u32) {
        self.0 = (self.0 ^ u64::from(value)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0 ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type KeyBuildHasher = BuildHasherDefault<KeyHasher>;
/// A map keyed by an entry `(pc, thumb)` — the fallback path's hot lookups.
type KeyMap<V> = HashMap<(u32, bool), V, KeyBuildHasher>;

/// The entry is refused: the emitter has no module for it until invalidation.
const REFUSED: u8 = 1;
/// The entry was turned away while the compile queue was full and the host cannot compile here.
const STALLED: u8 = 2;
/// The entry already has a background compile in flight.
const PENDING: u8 = 4;
/// The entry's region was retired after its observed calls mostly side-exited with little work.
const UNPROFITABLE: u8 = 8;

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

/// Upper bound for [`WasmBackend::set_max_region_blocks`].
///
/// [`plan_region`] keeps [`MAX_REGION_BLOCKS`] for its callers, while a host may ask the backend
/// for a larger region to cover a longer hot loop.
const MAX_CONFIGURED_REGION_BLOCKS: usize = 64;

/// How far (in bytes of guest address space) a region may reach from its entry.
pub const MAX_REGION_SPAN: u32 = 0x1000;

/// How many regions the cache holds before the oldest is evicted.
pub const MAX_CACHED_REGIONS: usize = 256;

/// How many emitted modules are kept by content hash for reuse after invalidation.
pub const MAX_CACHED_MODULES: usize = 64;

/// How many entry demands are remembered before the counts are dropped as a cache.
///
/// Bounded like `refused`: a guest that walks a long run of addresses must not leak, and forgetting
/// a count costs that entry its history, never its correctness — the next sighting starts it over.
pub const MAX_TRACKED_DEMANDS: usize = 65536;

/// How many hit-count buckets the demand distribution is kept in.
///
/// The floors double-ish from 1 to 4096+, so the bar is a bucket lookup rather than a sort while
/// still separating a hot self-loop from a block met a few hundred times.
const DEMAND_BUCKETS: usize = 12;

/// How many hits are counted before the demand bar is recomputed.
///
/// The bar is read on the hot path, so it is refreshed in batches: 256 hits is a fraction of one
/// interpreted block's cost in the aggregate, and the bar moves by whole buckets, which are orders
/// of magnitude apart anyway.
const DEMAND_REFRESH: u32 = 256;

/// One region in `DEFAULT_DEMAND_SHARE` entries is worth compiling by default: the hottest 3%.
///
/// A frame can absorb a handful of regions, and a pack's working set is thousands of entries, so
/// the top few percent is the only slice that can be served. [`WasmBackend::set_demand_share`]
/// moves it.
const DEFAULT_DEMAND_SHARE: usize = 32;

/// How many side-exit sites are remembered. A hot-spot list, not a log: past a few dozen entries
/// the tail is all ones.
const MAX_SIDE_EXIT_SITES: usize = 128;

/// When the backend may compile a region the guest has not entered before.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompilePolicy {
    /// Compile each entry the first time the guest reaches it.
    ///
    /// The right default: a native engine compiles in microseconds, and a guest that runs each
    /// address once is still better off compiled than interpreted. It is also what every host did
    /// before demand was counted, so nothing that does not ask for the other policy changes.
    #[default]
    OnEntry,
    /// Interpret an entry until it has asked often enough to be worth one of the frame's slots.
    ///
    /// A browser compiles a region as a whole module, at a cost measured per frame rather than per
    /// instruction, and it can only land those compiles between frames. A pack therefore reaches
    /// thousands of entries for every region it can afford, and the entries worth affording are the
    /// ones the guest keeps coming back to. [`WasmBackend::set_compile_policy`] switches it on;
    /// [`WasmBackend::set_demand_share`] decides how large that top slice is.
    Demand,
}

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
    /// The entry has no compiled region to run and the host asked for fallback blocks to be
    /// handed back ([`crate::Cpu::set_wasm_handback`]).
    ///
    /// Nothing ran inside the module for this call beyond `executed`; PC is on the entry the
    /// host should interpret itself. The host re-enters when it reaches an address listed by
    /// [`crate::Cpu::wasm_region_entries`], which is where a cached region starts again.
    Fallback,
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
    /// Regions dropped because their own calls showed them unprofitable: mostly side exits with
    /// little compiled work between them. The entry is remembered as unprofitable like a refusal,
    /// so the next frame's compile quota goes to entries that can keep control in the module.
    pub regions_demoted: usize,
    /// Words copied between the guest state and the module across all calls: sixteen registers each
    /// way plus the control slots, before any region shrinks it to what it actually touches; a
    /// narrow region copies only the registers it loads or writes, a wide one (eight or more
    /// registers) copies the whole file in one transfer each way. For a host measuring its own
    /// per-call cost, this is the number that matters for short slices.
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
    /// Region builds left to the interpreter because every ticket slot was taken and the host
    /// cannot compile on the caller's thread
    /// ([`super::WasmRuntime::sync_instantiate_allowed`]).
    ///
    /// Not a refusal: the entry is retried once a slot frees up, so a guest parked on it is
    /// interpreted until then. A host that watches this climb while `regions_async_ready` stands
    /// still is looking at a queue that never drains — its compiles cannot finish because the
    /// thread never yields, which is a scheduling problem on its side — rather than at code the
    /// backend could not handle.
    pub regions_stalled: usize,
    /// Entries left to the interpreter because they had not asked often enough to be worth a
    /// compile slot ([`CompilePolicy::Demand`]).
    ///
    /// Not a refusal and not a failure: this is the backend declining to spend a frame's compile
    /// capacity on code that runs once. A host reading it beside `regions_hot` can see how sharply
    /// the guest's code splits into recurring and one-off.
    pub regions_cold: usize,
    /// Entries that did reach the demand bar and went on to be compiled or queued.
    pub regions_hot: usize,
    /// Entries whose demand is currently counted. Saturates at
    /// [`MAX_TRACKED_DEMANDS`](crate::backend::wasm::MAX_TRACKED_DEMANDS), where the counts are
    /// dropped and start over.
    pub demands_tracked: usize,
    /// Guest instructions the compiled regions retired, as the modules themselves charged them.
    ///
    /// A host that compares this against `Cpu::steps` gets the share of the work that ran compiled:
    /// the one number that says whether translation is buying anything at all, independently of how
    /// many regions exist.
    pub instructions_compiled: u64,
    /// Calls that entered a compiled region and came back. `side_exits + region_calls` is the
    /// work-splitting: a run that ends in a side exit is a run whose access the module could not
    /// serve, and the guest pays a trip back into the host for it.
    pub region_calls: usize,
    /// Distinct (instruction, page) pairs a side exit came from — the sites the compiled code keeps
    /// handing back to the host. Capped; [`WasmBackend::side_exit_sites`] lists them by count.
    pub side_exit_sites: usize,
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
    /// How many calls this region has served, and how many of them ended in a side exit.
    calls: u32,
    side_exits: u32,
    /// Guest instructions those calls retired, as the module charged them.
    executed: u64,
    /// Clock stamp of the most recent call, for the lazy LRU eviction order.
    last_used: u64,
}

/// Calls a region must serve before its observed cost may retire it.
const DEMOTE_MIN_CALLS: u32 = 4;
/// Instruction-equivalents one compiled region call costs even without leaving the module: the
/// state sync, the wasm call and the driver roundtrip against the interpreter work it replaces.
const DEMOTE_CALL_COST: u64 = 8;
/// Instruction-equivalents one side exit costs: the host roundtrip and single-step interpretation
/// of the access dwarf the handful of instructions the module may have retired before it. A
/// region whose calls bounce out often has to retire well over this line per exit to stay.
const DEMOTE_SIDE_EXIT_COST: u64 = 80;

/// The hit count that opens each demand bucket: `0` is unused, the rest are the bucket floors.
const DEMAND_FLOOR: [u16; DEMAND_BUCKETS] = [0, 1, 2, 3, 4, 8, 16, 32, 64, 256, 1024, 4096];

/// The bucket a hit count falls in, `DEMAND_BUCKETS`-bounded so the bar can be read from counts.
fn demand_bucket(hits: u16) -> usize {
    match hits {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4..=7 => 4,
        8..=15 => 5,
        16..=31 => 6,
        32..=63 => 7,
        64..=255 => 8,
        256..=1023 => 9,
        1024..=4095 => 10,
        _ => 11,
    }
}

/// A module the host is compiling in the background, with what the region will need when it lands.
struct PendingCompile {
    ticket: CompileTicket,
    /// The block starts, kept from the plan so installation does not have to plan again.
    blocks: Vec<u32>,
}

/// The compiled backend: a runtime, a layout, and the caches.
pub struct WasmBackend {
    runtime: Box<dyn WasmRuntime>,
    layout: WasmLayout,
    regions: KeyMap<Region>,
    /// Entries of live regions, in no particular order: eviction scans each region's `last_used`
    /// stamp to pick the oldest victim. A call only updates that stamp, so the hit path never
    /// maintains a queue; the scan runs only when a full cache takes a new region.
    order: VecDeque<(u32, bool)>,
    /// Monotonic-ish stamp for the LRU order.
    clock: u64,
    /// Emitted modules by content hash, so a recompile after invalidation skips the emitter.
    modules: HashMap<u64, Vec<u8>>,
    modules_order: VecDeque<u64>,
    /// Entries that are not a live region, by why: `REFUSED`, `STALLED`, `PENDING`, or
    /// `UNPROFITABLE`.
    ///
    /// One map so the fallback driver's "can this entry run compiled?" test is a single lookup.
    /// A refused block is never re-translated and re-emitted on every call; a stalled one was
    /// turned away while the ticket queue was full and is retried once a slot frees up; a pending
    /// one already has a background compile in `pending` and is interpreted until it lands; an
    /// unprofitable one had a region that mostly side-exited with little work.
    marks: KeyMap<u8>,
    /// How many entries currently carry the `REFUSED` mark (a subset of `marks`).
    refused_len: usize,
    /// How many entries currently carry the `STALLED` mark (a subset of `marks`).
    stalled_len: usize,
    /// How many entries currently carry the `UNPROFITABLE` mark (a subset of `marks`).
    unprofitable_len: usize,
    /// Modules the host is compiling in the background, by entry. While a ticket is here the entry
    /// is interpreted; a later call polls the ticket and installs the region.
    pending: KeyMap<PendingCompile>,
    counters: WasmCounters,
    /// The region the most recent call entered, so a host can flush guest RAM back out.
    last: Option<(u32, bool)>,
    options: BatchOptions,
    max_regions: usize,
    max_modules: usize,
    /// Upper bound on the blocks one region may hold, as set by
    /// [`Self::set_max_region_blocks`]. One compiles a single block per module: the smallest unit
    /// whose compile cost and side exits stay attributable to that block alone.
    max_blocks: usize,
    /// Bumped whenever the set of cached region entries changes (install, evict, retire, drop), so
    /// a host can cache [`Self::region_entries`] without asking for it on every lookup.
    region_version: u64,
    /// Whether the host declared one live memory shared by every instance
    /// ([`super::WasmRuntime::shared_memory`]), read once in [`WasmBackend::new`].
    shared: bool,
    /// When a region the guest has not entered before may be compiled.
    policy: CompilePolicy,
    /// How many times each entry has asked for one, saturating at 65535.
    ///
    /// Only maintained under [`CompilePolicy::Demand`], where it is the ranking: a frame can afford
    /// a handful of regions while the guest walks thousands of entries, so the entries that get the
    /// slots are the ones asking most — and asking is exactly being interpreted.
    demands: KeyMap<u16>,
    /// How many entries sit at each hit count ([`DEMAND_BUCKETS`]), so the bar is a percentile
    /// without keeping the counts sorted.
    demand_buckets: [u32; DEMAND_BUCKETS],
    /// The hit count an entry needs to be worth a compile slot under [`CompilePolicy::Demand`].
    demand_bar: u16,
    /// Lower bound for [`Self::demand_bar`]; 2 unless a host raised it.
    demand_min_hits: u16,
    /// Hits counted since the bar was last recomputed. The recompute is amortised, never per hit.
    demand_since_bar: u32,
    /// How large the top slice of the demand distribution is, as a denominator: one region in
    /// `demand_share` is worth compiling. [`Self::set_demand_share`] changes it.
    demand_share: usize,
    /// Where the compiled code keeps handing control back, by (instruction, page), with counts.
    ///
    /// Bounded like the other diagnostics: this is a hot-spot list, not a log. What it answers is
    /// "which address does the module refuse to serve", which is the difference between a layout
    /// that needs another window and code that should not be compiled at all.
    side_exit_hot: HashMap<(u32, u32), u32>,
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
    plan_region_with_limit(entry_pc, thumb, memory, MAX_REGION_BLOCKS)
}

/// [`plan_region`] with an explicit block limit; the backend passes its configured granularity.
fn plan_region_with_limit<M: Memory>(
    entry_pc: u32,
    thumb: bool,
    memory: &mut M,
    max_blocks: usize,
) -> Vec<BasicBlock> {
    let mut blocks: Vec<BasicBlock> = Vec::new();
    let mut seen: Vec<u32> = Vec::new();
    let mut queue: VecDeque<u32> = VecDeque::new();
    queue.push_back(entry_pc);
    while let Some(pc) = queue.pop_front() {
        if seen.contains(&pc) || blocks.len() >= max_blocks {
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
            regions: KeyMap::default(),
            order: VecDeque::new(),
            clock: 0,
            modules: HashMap::new(),
            modules_order: VecDeque::new(),
            marks: KeyMap::default(),
            refused_len: 0,
            stalled_len: 0,
            unprofitable_len: 0,
            pending: KeyMap::default(),
            counters: WasmCounters::default(),
            last: None,
            options: BatchOptions::default(),
            max_regions: MAX_CACHED_REGIONS,
            max_modules: MAX_CACHED_MODULES,
            max_blocks: MAX_REGION_BLOCKS,
            region_version: 0,
            shared,
            policy: CompilePolicy::default(),
            demands: KeyMap::default(),
            demand_buckets: [0; DEMAND_BUCKETS],
            demand_bar: 2,
            demand_min_hits: 2,
            demand_since_bar: 0,
            demand_share: DEFAULT_DEMAND_SHARE,
            side_exit_hot: HashMap::new(),
        }
    }

    /// The sites the compiled code hands control back from, hottest first.
    ///
    /// Each entry is `(instruction PC, guest page, count)`. A page that repeats here is either a
    /// window the layout does not declare — the module cannot serve it, so every access to it costs
    /// a trip into the host — or a fault the guest is genuinely making. The counts tell them apart:
    /// a device register polls, a genuine fault does not.
    pub fn side_exit_sites(&self) -> Vec<(u32, u32, u32)> {
        let mut sites: Vec<(u32, u32, u32)> = self
            .side_exit_hot
            .iter()
            .map(|((pc, page), count)| (*pc, *page, *count))
            .collect();
        sites.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
        sites
    }

    /// Records one side exit against the instruction and page it came from.
    ///
    /// Kept as a free-standing field update rather than a `&mut self` method: the caller is inside a
    /// match that still holds the region's instance, and the borrow checker is right to object.
    fn record_site(map: &mut HashMap<(u32, u32), u32>, pc: u32, addr: u32) {
        let key = (pc, addr >> 12);
        let known = map.contains_key(&key);
        if !known && map.len() >= MAX_SIDE_EXIT_SITES {
            // Saturated: this is a hot-spot report, and the sites already in it are the ones worth
            // reading. Dropping a newcomer costs nothing but its absence.
            return;
        }
        let count = map.entry(key).or_insert(0);
        *count = count.saturating_add(1);
    }

    /// Sets when a region the guest has not entered before may be compiled.
    ///
    /// Switching policy forgets the demand counts: a count gathered under one policy says nothing
    /// about the other, and keeping it would let the previous run's history decide the next one's
    /// first compiles.
    pub fn set_compile_policy(&mut self, policy: CompilePolicy) {
        if self.policy == policy {
            return;
        }
        self.policy = policy;
        self.forget_demands();
    }

    /// The policy in force; [`CompilePolicy::OnEntry`] until a host asks otherwise.
    pub fn compile_policy(&self) -> CompilePolicy {
        self.policy
    }

    /// Sets how large a top slice of the demand distribution is worth compiling, as a denominator:
    /// one region in `share` entries.
    ///
    /// The frame's compile capacity is measured in regions and the guest's code in thousands of
    /// entries, so the interesting question is not "how many hits is hot" but "how thin is the top
    /// slice". A denominator keeps that independent of the guest's code size: `32` means the
    /// hottest 3%.
    pub fn set_demand_share(&mut self, share: usize) {
        self.demand_share = share.max(1);
        self.refresh_demand_bar();
    }

    /// Floor for [`Self::demand_bar`]: an entry must be requested at least this many times before
    /// [`CompilePolicy::Demand`] spends a slot on it.
    ///
    /// The default (2) is the measured percentile alone. A browser whose module compile costs
    /// milliseconds can raise it so a frame only compiles entries that have already proven they
    /// will be called again and again.
    pub fn set_demand_min_hits(&mut self, hits: u16) {
        self.demand_min_hits = hits.max(2);
        self.refresh_demand_bar();
    }

    /// The hit count an entry currently needs to be worth a compile slot.
    pub fn demand_bar(&self) -> u16 {
        self.demand_bar
    }

    /// Records one request for `(pc, thumb)` and lets a hot entry start compiling, without
    /// running guest code or mirroring any register state into the backend.
    ///
    /// This is the handback host's cheap demand probe: a segment runner calls it when the guest
    /// returns from an `SVC` to an entry with no cached region, so the demand distribution sees
    /// the same return sites the old full probe did. Returns `true` when a compiled region exists
    /// for the entry afterwards; a background compile that was only queued answers `false` until
    /// it is polled in.
    pub fn observe<M: Memory>(
        &mut self,
        pc: u32,
        thumb: bool,
        memory: &mut M,
        mut take_budget: impl FnMut() -> bool,
    ) -> bool {
        let key = (pc, thumb);
        if self.regions.contains_key(&key) {
            return true;
        }
        if self.marks.contains_key(&key) {
            return false;
        }
        if self.policy == CompilePolicy::Demand {
            let hits = self.count_demand(key);
            if hits < self.demand_bar {
                self.counters.regions_cold += 1;
                return false;
            }
            self.counters.regions_hot += 1;
        }
        if !take_budget() {
            self.counters.regions_deferred += 1;
            return false;
        }
        let _ = self.compile_region(pc, thumb, memory);
        self.regions.contains_key(&key)
    }

    /// Counts one request for `key` and answers its new hit count.
    fn count_demand(&mut self, key: (u32, bool)) -> u16 {
        let entry = self.demands.entry(key).or_insert(0);
        let before = *entry;
        let after = before.saturating_add(1);
        *entry = after;
        if after > before {
            if before > 0 {
                self.demand_buckets[demand_bucket(before)] -= 1;
            }
            self.demand_buckets[demand_bucket(after)] += 1;
        }
        if self.demands.len() > MAX_TRACKED_DEMANDS {
            // Bounded like `refused`. Forgetting is safe: every entry simply starts its history
            // again, and an entry that is genuinely hot re-earns its count within a few calls.
            self.forget_demands();
            return 1;
        }
        self.demand_since_bar += 1;
        if self.demand_since_bar >= DEMAND_REFRESH {
            self.refresh_demand_bar();
        }
        after
    }

    /// Recomputes the bar from the demand distribution.
    ///
    /// Walking the buckets from the hottest down and stopping once `demands / demand_share`
    /// entries have been passed gives the count at that percentile without a sort. The floor of two
    /// is deliberate: an entry the guest passed once is cheaper interpreted than compiled, and
    /// compiling it is what [`CompilePolicy::OnEntry`] already does for hosts that want that.
    fn refresh_demand_bar(&mut self) {
        self.demand_since_bar = 0;
        let tracked: u32 = self.demand_buckets.iter().sum();
        if tracked == 0 {
            // Nothing has asked yet: the floor is the only thing that can be said, and it says
            // "interpret it twice before spending a slot on it".
            self.demand_bar = self.demand_min_hits;
            return;
        }
        let target = (tracked as usize / self.demand_share).max(1) as u32;
        let mut seen = 0;
        let mut bar = DEMAND_FLOOR[DEMAND_BUCKETS - 1];
        for index in (1..DEMAND_BUCKETS).rev() {
            seen += self.demand_buckets[index];
            if seen >= target {
                bar = DEMAND_FLOOR[index];
                break;
            }
        }
        self.demand_bar = bar.max(self.demand_min_hits);
    }

    /// Drops every demand count and starts the distribution over.
    fn forget_demands(&mut self) {
        self.demands.clear();
        self.demand_buckets = [0; DEMAND_BUCKETS];
        self.demand_bar = self.demand_min_hits;
        self.demand_since_bar = 0;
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
        WasmCounters {
            demands_tracked: self.demands.len(),
            side_exit_sites: self.side_exit_hot.len(),
            ..self.counters
        }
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

    /// `(pc, thumb)` of every cached region entry.
    ///
    /// A host with its own faster interpreter uses this to decide where to hand control back to
    /// the compiled backend while it serves fallback blocks itself
    /// ([`crate::Cpu::set_wasm_handback`]).
    pub fn region_entries(&self) -> Vec<(u32, bool)> {
        self.regions.keys().copied().collect()
    }

    /// Version of the cached-region entry set; changes on every install, eviction, retirement and
    /// invalidation.
    ///
    /// A host polling [`Self::region_entries`] compares this first so it only rebuilds its lookup
    /// table when an entry actually changed.
    pub fn region_version(&self) -> u64 {
        self.region_version
    }

    /// Sets how many blocks one region may group, from `1` (one module per basic block) up to
    /// [`MAX_REGION_BLOCKS`].
    ///
    /// The region is the compile unit: a smaller granularity keeps a hot block's module small and
    /// its compile, sync and side-exit statistics attributable to that block alone, at the cost of
    /// a host roundtrip when control falls from one block to the next.
    pub fn set_max_region_blocks(&mut self, blocks: usize) {
        self.max_blocks = blocks.clamp(1, MAX_CONFIGURED_REGION_BLOCKS);
    }

    /// The current block limit for one region ([`Self::set_max_region_blocks`]).
    pub fn max_region_blocks(&self) -> usize {
        self.max_blocks
    }

    /// Caps the region and module caches, for tests that want to see eviction.
    pub fn set_cache_limits(&mut self, regions: usize, modules: usize) {
        self.max_regions = regions.max(1);
        self.max_modules = modules.max(1);
        // The bar is a percentile of the demand distribution, and the slice it serves is derived
        // from the cache size, so a new limit is a new bar.
        self.refresh_demand_bar();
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
        self.region_version = self.region_version.wrapping_add(1);
        self.marks.clear();
        self.refused_len = 0;
        self.stalled_len = 0;
        self.unprofitable_len = 0;
        self.forget_demands();
    }

    /// Marks `key` as refused, dropping the refusal record first when its bound is reached.
    ///
    /// Bounded like a cache, not grown forever: a guest that walks a long run of addresses the
    /// emitter refuses should not leak. Clearing on the limit is safe — the next attempt at a
    /// remembered address simply translates again.
    fn mark_refused(&mut self, key: (u32, bool)) {
        if self.refused_len >= self.max_regions.saturating_mul(4).max(16) {
            self.clear_refused();
        }
        let mark = self.marks.entry(key).or_insert(0);
        if *mark & REFUSED == 0 {
            *mark |= REFUSED;
            self.refused_len += 1;
        }
    }

    fn clear_refused(&mut self) {
        self.marks.retain(|_, mark| {
            *mark &= !REFUSED;
            *mark != 0
        });
        self.refused_len = 0;
    }

    /// Marks `key` as stalled, bounding the record the same way [`Self::mark_refused`] does.
    fn mark_stalled(&mut self, key: (u32, bool)) {
        if self.stalled_len >= self.max_regions.saturating_mul(4).max(16) {
            self.clear_stalled();
        }
        let mark = self.marks.entry(key).or_insert(0);
        if *mark & STALLED == 0 {
            *mark |= STALLED;
            self.stalled_len += 1;
        }
    }

    fn clear_stalled(&mut self) {
        self.marks.retain(|_, mark| {
            *mark &= !STALLED;
            *mark != 0
        });
        self.stalled_len = 0;
    }

    /// Marks `key` as unprofitable, bounding the record like [`Self::mark_refused`] does.
    fn mark_unprofitable(&mut self, key: (u32, bool)) {
        if self.unprofitable_len >= self.max_regions.saturating_mul(4).max(16) {
            self.marks.retain(|_, mark| {
                *mark &= !UNPROFITABLE;
                *mark != 0
            });
            self.unprofitable_len = 0;
        }
        let mark = self.marks.entry(key).or_insert(0);
        if *mark & UNPROFITABLE == 0 {
            *mark |= UNPROFITABLE;
            self.unprofitable_len += 1;
        }
    }

    fn mark_pending(&mut self, key: (u32, bool)) {
        *self.marks.entry(key).or_insert(0) |= PENDING;
    }

    /// Clears the pending mark for `key`, dropping the mark if no other reason holds it.
    fn unmark_pending(&mut self, key: (u32, bool)) {
        if let Some(mark) = self.marks.get_mut(&key) {
            *mark &= !PENDING;
            if *mark == 0 {
                self.marks.remove(&key);
            }
        }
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
        if self.marks.contains_key(&key) {
            // Refused, already compiling in the background, or turned away while the queue was
            // full: all three mean "interpret this entry for now" with nothing new to translate.
            return None;
        }
        if self.policy == CompilePolicy::Demand {
            // Demand is counted for every entry, including the ones that go on to compile: the
            // ranking has to be fed by the entries that lose, or it would never see them.
            let hits = self.count_demand(key);
            if hits < self.demand_bar {
                self.counters.regions_cold += 1;
                return None;
            }
            self.counters.regions_hot += 1;
        }
        self.compile_region(pc, thumb, memory)
    }

    /// Emits, queues and installs a region the entry test has already accepted.
    ///
    /// Shared by [`Self::region_for`] and the hot path [`Self::run_with_quota`]: the latter has
    /// already answered "region cached? blocked? hot enough?" so it avoids repeating the lookups
    /// and the demand count per interpreted block.
    fn compile_region<M: Memory>(&mut self, pc: u32, thumb: bool, memory: &mut M) -> Option<()> {
        let key = (pc, thumb);
        let Some((blocks, module)) = self.emit_region(pc, thumb, memory) else {
            self.mark_refused(key);
            return None;
        };
        let layout = self.layout;
        let block_pcs: Vec<u32> = blocks.iter().map(|block| block.start_pc).collect();
        // A host that compiles in the background takes the module now and answers through
        // `poll_instantiate`; this call — and every call until it lands — interprets the entry.
        if self.pending.len() < self.max_regions
            && let Some(ticket) = self.runtime.begin_instantiate(&module, &layout)
        {
            self.pending.insert(
                key,
                PendingCompile {
                    ticket,
                    blocks: block_pcs,
                },
            );
            self.mark_pending(key);
            self.counters.regions_queued += 1;
            return None;
        }
        // No ticket, and a host that cannot compile on this thread must not be asked to: a
        // browser's synchronous compile is what turns one new region into a dropped frame, and
        // the queue being full is the *normal* state during a long turn there, not an emergency.
        // Interpret the entry and remember it, so the next call with a free slot queues it.
        if !self.runtime.sync_instantiate_allowed() {
            self.counters.regions_stalled += 1;
            self.mark_stalled(key);
            return None;
        }
        let instance = match self.runtime.instantiate(&module, &layout) {
            Ok(instance) => instance,
            Err(_) => {
                self.counters.engine_traps += 1;
                return None;
            }
        };
        self.install_region(key, pc, instance, block_pcs);
        Some(())
    }

    /// Installs a finished region, evicting the least recently used one when the cache is full.
    ///
    /// The eviction policy is LRU: every call stamps `Region::last_used`, and a full cache scans
    /// the live regions for the smallest stamp. Under strict FIFO a working set above the cache
    /// limit evicted hot regions in arrival order and paid a recompile for each; scanning only on
    /// eviction keeps the per-call cost at one store.
    fn install_region(
        &mut self,
        key: (u32, bool),
        entry_pc: u32,
        instance: Box<dyn WasmInstance>,
        blocks: Vec<u32>,
    ) {
        // Evict before inserting, so the cache never exceeds its limit even for one call.
        while self.regions.len() >= self.max_regions && self.evict_oldest() {}
        self.counters.regions_compiled += 1;
        self.counters.blocks_compiled += blocks.len();
        self.clock = self.clock.wrapping_add(1);
        let stamp = self.clock;
        self.order.push_back(key);
        self.regions.insert(
            key,
            Region {
                instance,
                entry_pc,
                blocks,
                calls: 0,
                side_exits: 0,
                executed: 0,
                last_used: stamp,
            },
        );
        self.region_version = self.region_version.wrapping_add(1);
    }

    /// Removes the least recently used live region, dropping queue entries whose region was
    /// already retired or invalidated. Returns `false` when no live region remains to evict.
    fn evict_oldest(&mut self) -> bool {
        let mut live = VecDeque::with_capacity(self.order.len());
        let mut victim = None;
        let mut oldest = u64::MAX;
        for key in self.order.drain(..) {
            let Some(region) = self.regions.get(&key) else {
                continue;
            };
            if region.last_used <= oldest {
                oldest = region.last_used;
                victim = Some(key);
            }
            live.push_back(key);
        }
        self.order = live;
        let Some(victim) = victim else {
            return false;
        };
        self.order.retain(|&key| key != victim);
        self.regions.remove(&victim);
        self.counters.regions_evicted += 1;
        true
    }

    /// Collects background compilations that have finished.
    ///
    /// Called once at the top of [`crate::Cpu::run_wasm`], not on every [`Self::run`] call: a host's
    /// compiler finishes between turns (a browser resolves the compile promise between tasks), and
    /// within one synchronous turn nothing can land. Polling per region call crossed the host
    /// boundary once per pending module for every interpreted block in a burst, which cost far more
    /// than the interpreted work itself.
    pub(crate) fn poll_pending(&mut self) {
        // A slot is free again — or the limits were raised — so entries turned away while the
        // queue was full may be retried. Clearing costs one pass over a bounded set and only
        // happens on the transition, which is what keeps a stalled guest from translating the
        // same region on every interpreted block.
        if self.stalled_len > 0 && self.pending.len() < self.max_regions {
            self.clear_stalled();
        }
        if self.pending.is_empty() {
            return;
        }
        // Poll each ticket while borrowing the pending map and the runtime as disjoint fields.
        // The common answer is `Pending` for every ticket, so only the rare finished ones are
        // recorded: the old code collected every ticket into a fresh `Vec` on every call, which is
        // one allocation and free per guest slice.
        let mut ready: Vec<((u32, bool), Compiled)> = Vec::new();
        for (key, pending) in self.pending.iter() {
            match self.runtime.poll_instantiate(pending.ticket) {
                Compiled::Pending => {}
                other => ready.push((*key, other)),
            }
        }
        for (key, result) in ready {
            match result {
                Compiled::Ready(instance) => {
                    if let Some(pending) = self.pending.remove(&key) {
                        self.unmark_pending(key);
                        self.counters.regions_async_ready += 1;
                        self.install_region(key, key.0, instance, pending.blocks);
                    }
                }
                Compiled::Failed(_) => {
                    // The engine rejected the module; retrying would fail the same way, so treat
                    // the entry as refused and let the interpreter serve it.
                    self.pending.remove(&key);
                    self.unmark_pending(key);
                    self.counters.engine_traps += 1;
                    self.mark_refused(key);
                }
                Compiled::Pending => unreachable!("pending entries are filtered out above"),
            }
        }
    }

    /// Translates the region's blocks and emits their module.
    ///
    /// Blocks need not occupy consecutive dispatcher slots: a missing slot's arm leaves the module
    /// (through the dispatcher's EXIT label) with `RET` unchanged, so a branch or return to an
    /// address inside the span that starts no block just hands that PC back to the driver. The tail
    /// is trimmed until the emitter accepts the whole prefix: a block the emitter refuses is
    /// therefore never part of a region — it is interpreted instead.
    fn emit_region<M: Memory>(
        &mut self,
        entry_pc: u32,
        thumb: bool,
        memory: &mut M,
    ) -> Option<(Vec<BasicBlock>, Vec<u8>)> {
        let mut blocks = plan_region_with_limit(entry_pc, thumb, memory, self.max_blocks);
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
        // Retry shorter prefixes when the emitter refuses a shape: a refused block is never part
        // of a region, it is interpreted one instruction at a time.
        let mut keep = blocks.len();
        while keep > 0 {
            let candidates = &blocks[..keep];
            match compile_batch_inline_with_layout(candidates, entry_pc, self.options, &self.layout)
            {
                Ok(module) => return Some((candidates.to_vec(), self.cached_module(module))),
                Err(reason) => {
                    self.counters.blocks_rejected[rejection_index(reason.0)] += 1;
                    keep -= 1;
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

    /// Whether `(pc, thumb)` is remembered as something other than a live region.
    ///
    /// A refused entry can never compile, a pending one is already compiling in the background,
    /// and a stalled one was turned away while the ticket queue was full. All three answer a
    /// call without starting work. The two maps are usually empty — the common state during a
    /// frame is "no region yet, quota spent" — so their emptiness is tested before hashing the
    /// key: this runs once per interpreted block.
    fn blocked(&self, key: (u32, bool)) -> bool {
        self.marks.contains_key(&key)
    }

    /// Whether an entry with no cached region could be compiled right now, ignoring the region
    /// cache. [`Self::needs_compilation`] adds the cache check in front.
    fn wants_compilation(&self, key: (u32, bool)) -> bool {
        if self.blocked(key) {
            return false;
        }
        match self.policy {
            CompilePolicy::OnEntry => true,
            // A cold entry asks for nothing: measuring it here is what keeps the host's quota for
            // the entries that will actually get it.
            CompilePolicy::Demand => {
                self.demands.get(&key).copied().unwrap_or(0) >= self.demand_bar
            }
        }
    }

    /// Whether running `(pc, thumb)` right now would have to compile a new region.
    ///
    /// An entry already in the cache costs nothing. One already refused, skipped as unprofitable,
    /// already being compiled in the background, waiting for a free ticket slot, or — under
    /// [`CompilePolicy::Demand`] — still too cold to be worth a slot will not start new work, so it
    /// must not spend the host's compile quota either.
    pub fn needs_compilation(&self, pc: u32, thumb: bool) -> bool {
        let key = (pc, thumb);
        !self.regions.contains_key(&key) && self.wants_compilation(key)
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
        self.run_with_quota(state, memory, budget, || may_compile)
    }

    /// [`Self::run`] with the compile quota as a callback, asked only when the entry actually
    /// wants a new region.
    ///
    /// The driver calls this once per interpreted block, so "does this entry need compiling" is
    /// tested once here instead of once in the driver and again inside the call. On a guest whose
    /// working set is much larger than a frame's compile quota — every block is deferred — that
    /// duplicate lookup was the fallback interpreter's dominant overhead.
    pub(crate) fn run_with_quota<M: Memory>(
        &mut self,
        state: &mut ArmState,
        memory: &mut M,
        budget: u64,
        mut take_budget: impl FnMut() -> bool,
    ) -> Option<WasmRun> {
        // The caller (or [`crate::Cpu::run_wasm`]) polls finished compilations once per turn;
        // polling here would repeat across every region call inside a synchronous turn.
        let pc = state.pc();
        let thumb = state.thumb();
        let key = (pc, thumb);
        let budget = budget.min(u32::MAX as u64) as u32;
        let layout = self.layout;
        let mut executed = 0u64;
        let mut ran = false;
        let mut side_exit = false;
        let mut demote = false;
        let stop;
        // One `entry` probe on the hot path. The slow path below runs only when there is no region
        // for the key; after a synchronous compile the loop repeats and takes the occupied arm.
        let mut tried_compile = false;
        loop {
            match self.regions.entry(key) {
                Entry::Occupied(occupied) => {
                    let region = occupied.into_mut();
                    if region.entry_pc != pc {
                        // A region is only enterable at its own entry: the dispatcher's table
                        // starts there.
                        return None;
                    }
                    self.last = Some(key);
                    let instance = &mut *region.instance;
                    let synced = sync_in(instance, &layout, state, budget);
                    self.counters.state_sync_words += synced;
                    let result = instance.run(pc, budget);
                    stop = match result {
                        Ok(returned_pc) => {
                            ran = true;
                            let desynced = desync(instance, &layout, state);
                            self.counters.state_sync_words += desynced.words;
                            // The module charges a whole block before running it, so the
                            // remainder can be negative: the overshoot is one block, the same
                            // policy the x64 backend uses.
                            executed = (i64::from(budget) - i64::from(desynced.remaining as i32))
                                .max(0) as u64;
                            // What translation actually bought: this call ran inside a module, and
                            // the module says how much guest work it charged for. `steps` minus
                            // this is the interpreted share, which is the only honest denominator
                            // for "is the JIT worth it".
                            self.counters.instructions_compiled += executed;
                            self.counters.region_calls += 1;
                            // A raise comes first: `SVC`/`BKPT` is a terminator, so the block
                            // cannot also have left through a side exit, and the marker is the
                            // more specific answer. The marker comes back inside the same state
                            // image as the registers, so reading it costs no extra host call.
                            if let Some((breakpoint, imm)) =
                                WasmLayout::decode_exception(desynced.exception)
                            {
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
                                        // The PC in the record is authoritative: the module spills
                                        // it with the register file, so the two always describe the
                                        // same instruction.
                                        side_exit = true;
                                        state.set_pc(exit.pc);
                                        state.materialize_lazy_flags();
                                        self.counters.side_exits += 1;
                                        Self::record_site(
                                            &mut self.side_exit_hot,
                                            exit.pc,
                                            exit.addr,
                                        );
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
                    if ran {
                        region.calls = region.calls.saturating_add(1);
                        region.executed = region.executed.saturating_add(executed);
                        if side_exit {
                            region.side_exits = region.side_exits.saturating_add(1);
                        }
                        self.clock = self.clock.wrapping_add(1);
                        region.last_used = self.clock;
                        // A region that spends most of its calls bouncing through the host for one
                        // access costs more than the compiled instructions it retired. Once enough
                        // calls have shown the cost model above is in the red, retire it and let
                        // the interpreter serve the entry; the next frames' compile quota goes to
                        // entries that keep control in the module.
                        let cost = u64::from(region.calls) * DEMOTE_CALL_COST
                            + u64::from(region.side_exits) * DEMOTE_SIDE_EXIT_COST;
                        demote = region.calls >= DEMOTE_MIN_CALLS && region.executed < cost;
                    }
                    break;
                }
                Entry::Vacant(_) => {
                    if tried_compile {
                        return None;
                    }
                    if self.marks.contains_key(&key) {
                        // Refused, pending, stalled or retired: interpret this entry for now.
                        return None;
                    }
                    if self.policy == CompilePolicy::Demand {
                        // Count every request, including the ones that lose, so the bar sees the
                        // distribution; then the hot path asks the quota once instead of once here
                        // and once again inside `region_for`.
                        let hits = self.count_demand(key);
                        if hits < self.demand_bar {
                            self.counters.regions_cold += 1;
                            return None;
                        }
                        self.counters.regions_hot += 1;
                    }
                    if !take_budget() {
                        // The entry would compile now, but the turn's quota is spent: count the
                        // deferral and let the caller interpret.
                        self.counters.regions_deferred += 1;
                        return None;
                    }
                    self.compile_region(pc, thumb, memory)?;
                    tried_compile = true;
                }
            }
        }
        if demote {
            self.regions.remove(&key);
            self.mark_unprofitable(key);
            self.counters.regions_demoted += 1;
            self.region_version = self.region_version.wrapping_add(1);
        }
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

/// Bytes of the state-area image: the same [`ArmState`] layout the emitter's offsets come from.
const STATE_IMAGE_LEN: usize = core::mem::size_of::<ArmState>();

/// The fields `desync` reads back that do not live in the host's [`ArmState`].
struct Desynced {
    /// Words the image transfer covered.
    words: usize,
    /// The budget the module left; the difference from the entry budget is what it executed.
    remaining: u32,
    /// The pending-exception marker the module left (0 when none), decoded by
    /// [`WasmLayout::decode_exception`].
    exception: u32,
}

/// Writes the guest state the module reads at entry as one image of [`ArmState`].
///
/// The state area *is* an [`ArmState`] laid out by `offset_of!`: every field the module touches
/// sits at the offset of the host's own struct (see [`WasmLayout::r_addr`] and its siblings). So
/// instead of one virtual `write_word` per field — a dozen host calls per region call on an
/// SVC-heavy guest — the host takes one copy of the struct, normalises the fields that are the
/// module's rather than the host's, and moves it with a single `write_bytes`.
///
/// `pending_exception` is normalised to zero: the module starts with no marker, and its own writes
/// are read back through the image. `fault` and the scratch argument slots (entry PC, instruction
/// cap, cleared status) are written by the module wrapper itself before the core body starts, so
/// they need no transfer from here. `jit_budget` carries this call's `budget`, since the module
/// charges blocks from it. Returns the number of words copied, so a host can still measure the
/// per-call transfer.
fn sync_in<M: MemoryWords + ?Sized>(
    memory: &mut M,
    layout: &WasmLayout,
    state: &ArmState,
    budget: u32,
) -> usize {
    // SAFETY: `ArmState` is a tree of plain `u32` fields (no references, no destructor), so its
    // bytes are a valid image. The copy yields a fully initialised value; the flag word and the
    // budget are then overwritten before any byte is read out.
    let mut image = core::mem::MaybeUninit::<ArmState>::uninit();
    let image_ptr = image.as_mut_ptr();
    unsafe {
        core::ptr::copy_nonoverlapping(
            state as *const ArmState as *const u8,
            image_ptr as *mut u8,
            STATE_IMAGE_LEN,
        );
        (*image_ptr).fault = 0;
        (*image_ptr).pending_exception = 0;
        (*image_ptr).jit_budget = budget;
    }
    // SAFETY: every byte of `image` was written above.
    let bytes = unsafe { core::slice::from_raw_parts(image_ptr as *const u8, STATE_IMAGE_LEN) };
    if memory.write_bytes(layout.state_offset, bytes) {
        STATE_IMAGE_LEN / 4
    } else {
        0
    }
}

/// Reads the state image back after the module returned and reports the two fields that are not
/// part of the register/status pair: the remaining budget and the pending-exception marker.
///
/// The module spilled its written registers and `CPSR` into the same image `sync_in` seeded, so
/// one `read_bytes` returns those and every untouched register as well — an untouched register
/// still holds exactly the value `sync_in` put there (the emitter only spills written registers).
/// `lazy_flags`, `cond_cache` and `fault` are host bookkeeping the module never rewrites, so they
/// are left as the host had them.
fn desync<M: MemoryWords + ?Sized>(
    memory: &mut M,
    layout: &WasmLayout,
    state: &mut ArmState,
) -> Desynced {
    let mut image = core::mem::MaybeUninit::<ArmState>::uninit();
    // SAFETY: `read_bytes` fills the whole image; `ArmState`'s fields are all plain `u32`s, so
    // every bit pattern the module wrote is a valid value.
    let bytes =
        unsafe { core::slice::from_raw_parts_mut(image.as_mut_ptr() as *mut u8, STATE_IMAGE_LEN) };
    if !memory.read_bytes(layout.state_offset, bytes) {
        return Desynced {
            words: 0,
            remaining: 0,
            exception: 0,
        };
    }
    // SAFETY: the read above initialised every byte of `image`.
    let image = unsafe { image.assume_init() };
    state.r = image.r;
    state.cpsr = image.cpsr;
    state.spsr = image.spsr;
    Desynced {
        words: STATE_IMAGE_LEN / 4,
        remaining: image.jit_budget,
        exception: image.pending_exception,
    }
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
