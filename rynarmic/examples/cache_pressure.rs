//! Native cache pressure benchmark: cargo run --release --example cache_pressure -- 128 32 20000
use std::time::Instant;

use rynarmic::{Cpu, Memory, SimpleMemory};

#[cfg(windows)]
fn performance_clock() -> (i64, i64) {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryPerformanceCounter(value: *mut i64) -> i32;
        fn QueryPerformanceFrequency(value: *mut i64) -> i32;
    }
    let (mut counter, mut frequency) = (0, 0);
    // SAFETY: both APIs write one i64 into a live local and keep no pointers.
    let success = unsafe {
        QueryPerformanceFrequency(&mut frequency) != 0 && QueryPerformanceCounter(&mut counter) != 0
    };
    assert!(success, "performance clock unavailable");
    (counter, frequency)
}

#[cfg(feature = "cache-profile")]
#[path = "support/alloc_tracking.rs"]
mod alloc_tracking;

#[cfg(all(feature = "cache-profile", windows))]
fn thread_cycles() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn QueryThreadCycleTime(thread: *mut std::ffi::c_void, cycles: *mut u64) -> i32;
    }
    let mut cycles = 0;
    // SAFETY: the pseudo-handle identifies this live thread; `cycles` is a writable u64.
    let success = unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
    assert_ne!(success, 0, "QueryThreadCycleTime failed");
    cycles
}

#[cfg(all(feature = "cache-profile", not(windows)))]
fn thread_cycles() -> u64 {
    unreachable!("thread cycle measurement is currently supported only on Windows")
}

#[cfg(feature = "cache-profile")]
struct SlowCompile {
    ns: u128,
    step: usize,
    cycles: u64,
    compile: Option<rynarmic::cpu::NativeCompileProfile>,
    reclaim: Option<rynarmic::cpu::NativeCacheReclaimProfile>,
    allocations: Option<alloc_tracking::Snapshot>,
    start_offset_ns: u128,
}

struct CountingMemory {
    inner: SimpleMemory,
    fetches: u64,
}

impl Memory for CountingMemory {
    fn read_u8(&mut self, addr: u32) -> u8 {
        self.inner.read_u8(addr)
    }
    fn write_u8(&mut self, addr: u32, value: u8) {
        self.inner.write_u8(addr, value);
    }
    fn read_u32(&mut self, addr: u32) -> u32 {
        self.fetches += 1;
        self.inner.read_u32(addr)
    }
}

fn distribution(label: &str, samples: &mut [(u128, usize)]) {
    if samples.is_empty() {
        println!("class={label} count=0");
        return;
    }
    samples.sort_unstable();
    let len = samples.len();
    println!(
        "class={label} count={len} p50_ns={} p95_ns={} p99_ns={} max_ns={} max_step={}",
        samples[len / 2].0,
        samples[len * 95 / 100].0,
        samples[len * 99 / 100].0,
        samples[len - 1].0,
        samples[len - 1].1,
    );
    for &(ns, step) in samples.iter().rev().take(5) {
        println!("slow class={label} step={step} call_ns={ns}");
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let number = |index: usize, default: usize| {
        args.get(index)
            .map_or(default, |s| s.parse().expect("integer argument"))
    };
    let blocks = number(0, 128);
    let limit = number(1, 32);
    let steps = number(2, 20_000);
    #[cfg(feature = "cache-profile")]
    let measure_cycles = std::env::var_os("RYNARMIC_CACHE_CYCLES").is_some();
    #[cfg(feature = "cache-profile")]
    let measure_allocations = std::env::var_os("RYNARMIC_CACHE_ALLOCS").is_some();
    #[cfg(feature = "cache-profile")]
    assert!(
        !measure_cycles || cfg!(windows),
        "thread cycles currently require Windows"
    );
    assert!(blocks > 0 && blocks <= 65_536 && steps > 0);
    let base = 0x1000u32;
    let mut inner = SimpleMemory::new(0, base as usize + blocks * 4);
    for index in 0..blocks {
        let pc = base + index as u32 * 4;
        let target = base + ((index + 1) % blocks) as u32 * 4;
        let offset = target.wrapping_sub(pc.wrapping_add(8)) >> 2;
        inner.write_words(pc, &[0xEA00_0000 | (offset & 0x00FF_FFFF)]);
    }
    let mut cpu = Cpu::new(CountingMemory { inner, fetches: 0 });
    cpu.set_jit_arena_limit(limit);
    cpu.state.set_pc(base);
    cpu.run_cached(blocks as u64).unwrap();
    let warm_fetches = cpu.memory.fetches;
    let warm_recycles = cpu.native_cache_recycle_count();
    let mut samples = Vec::with_capacity(steps);
    let mut regular = Vec::with_capacity(steps);
    let mut recycled = Vec::new();
    #[cfg(feature = "cache-profile")]
    let mut profiles = Vec::new();
    #[cfg(feature = "cache-profile")]
    let mut reclaiming = Vec::new();
    #[cfg(feature = "cache-profile")]
    let mut reclaim_profiles = Vec::new();
    #[cfg(feature = "cache-profile")]
    let mut slow_compiles = Vec::new();
    #[cfg(feature = "cache-profile")]
    let mut cycle_reference = Vec::new();
    #[cfg(feature = "cache-profile")]
    let mut allocation_histogram = [0usize; 128];
    #[cfg(windows)]
    let measurement_clock = performance_clock();
    #[cfg(feature = "cache-profile")]
    let measurement_started = Instant::now();
    for step in 0..steps {
        let before = cpu.native_cache_recycle_count();
        #[cfg(feature = "cache-profile")]
        let retired_before = cpu.retired_native_block_count();
        #[cfg(feature = "cache-profile")]
        let compile_before = cpu.native_compile_count();
        #[cfg(feature = "cache-profile")]
        if measure_allocations {
            alloc_tracking::start();
        }
        #[cfg(feature = "cache-profile")]
        let cycles_before = if measure_cycles { thread_cycles() } else { 0 };
        let start = Instant::now();
        assert_eq!(cpu.run_cached(1).unwrap(), 1);
        let ns = start.elapsed().as_nanos();
        #[cfg(feature = "cache-profile")]
        let cycles = if measure_cycles {
            thread_cycles().wrapping_sub(cycles_before)
        } else {
            0
        };
        #[cfg(feature = "cache-profile")]
        let allocations = if measure_allocations {
            Some(alloc_tracking::stop())
        } else {
            None
        };
        samples.push(ns);
        let did_recycle = cpu.native_cache_recycle_count() != before;
        if did_recycle {
            recycled.push((ns, step));
            #[cfg(feature = "cache-profile")]
            profiles.push((step, ns, cpu.last_native_cache_recycle_profile().unwrap()));
        } else {
            regular.push((ns, step));
            #[cfg(feature = "cache-profile")]
            if cpu.retired_native_block_count() < retired_before {
                reclaiming.push((ns, step));
                reclaim_profiles.push((ns, step, cpu.last_native_cache_reclaim_profile().unwrap()));
            }
        }
        #[cfg(feature = "cache-profile")]
        if !did_recycle {
            let compile = if cpu.native_compile_count() != compile_before {
                cpu.last_native_compile_profile()
            } else {
                None
            };
            let reclaim = if cpu.retired_native_block_count() < retired_before {
                cpu.last_native_cache_reclaim_profile()
            } else {
                None
            };
            if measure_cycles && compile.is_some() && reclaim.is_none() && ns < 10_000 {
                cycle_reference.push((cycles, ns));
            }
            if compile.is_some()
                && reclaim.is_none()
                && ns < 50_000
                && let Some(snapshot) = allocations
            {
                allocation_histogram[(snapshot.calls as usize).min(127)] += 1;
            }
            if ns >= 50_000 {
                slow_compiles.push(SlowCompile {
                    ns,
                    step,
                    cycles,
                    compile,
                    reclaim,
                    allocations,
                    start_offset_ns: start.duration_since(measurement_started).as_nanos(),
                });
            }
        }
    }
    #[cfg(windows)]
    let measurement_finished = performance_clock();
    assert_eq!(cpu.state.pc(), base + (steps % blocks) as u32 * 4);
    let elapsed: u128 = samples.iter().sum();
    samples.sort_unstable();
    println!(
        "blocks={blocks} limit={limit} steps={steps} mean_ns={} p50_ns={} p95_ns={} p99_ns={} max_ns={} repeated_fetches={} cached_blocks={} native_recycles={}",
        elapsed / steps as u128,
        samples[steps / 2],
        samples[steps * 95 / 100],
        samples[steps * 99 / 100],
        samples[steps - 1],
        cpu.memory.fetches - warm_fetches,
        cpu.cached_block_count(),
        cpu.native_cache_recycle_count() - warm_recycles,
    );
    println!(
        "tail p999_ns={} p9999_ns={} over_50us={} over_100us={} over_500us={} over_1ms={}",
        samples[steps * 999 / 1000],
        samples[steps * 9999 / 10000],
        steps - samples.partition_point(|&ns| ns <= 50_000),
        steps - samples.partition_point(|&ns| ns <= 100_000),
        steps - samples.partition_point(|&ns| ns <= 500_000),
        steps - samples.partition_point(|&ns| ns <= 1_000_000),
    );
    #[cfg(windows)]
    println!(
        "measurement_window start_qpc={} end_qpc={} qpc_frequency={}",
        measurement_clock.0, measurement_finished.0, measurement_clock.1,
    );
    distribution("regular", &mut regular);
    distribution("recycle", &mut recycled);
    #[cfg(feature = "cache-profile")]
    distribution("reclaim_subset_of_regular", &mut reclaiming);
    #[cfg(feature = "cache-profile")]
    {
        if !cycle_reference.is_empty() {
            cycle_reference.sort_unstable();
            let (cycles, ns) = cycle_reference[cycle_reference.len() / 2];
            println!(
                "cycle_reference count={} median_cycles={cycles} sample_wall_ns={ns} cycles_per_ns={:.3}",
                cycle_reference.len(),
                cycles as f64 / ns as f64,
            );
        }
        if measure_allocations {
            for (calls, count) in allocation_histogram.iter().enumerate() {
                if *count > 0 {
                    println!("allocation_reference system_calls={calls} samples={count}");
                }
            }
        }
        slow_compiles.sort_unstable_by_key(|sample| (sample.ns, sample.step));
        for sample in slow_compiles.iter().rev().take(20) {
            let (prepare, trace, emit, register, total, sequence, pc) =
                sample.compile.map_or((0, 0, 0, 0, 0, 0, 0), |p| {
                    (
                        p.prepare.as_nanos(),
                        p.trace.as_nanos(),
                        p.emit.as_nanos(),
                        p.register.as_nanos(),
                        p.total.as_nanos(),
                        p.sequence,
                        p.guest_pc,
                    )
                });
            println!(
                "slow_compile step={} call_ns={} start_offset_ns={} thread_cycles={} sequence={sequence} pc={pc} prepare_ns={prepare} trace_ns={trace} emit_ns={emit} register_ns={register} compile_ns={total} release_ns={}",
                sample.step,
                sample.ns,
                sample.start_offset_ns,
                sample.cycles,
                sample.reclaim.map_or(0, |p| p.elapsed.as_nanos()),
            );
            if let Some(backend) = sample.compile.and_then(|p| p.backend) {
                println!(
                    "slow_emit step={} pc={} bytes={} setup_ns={} instructions_ns={} finalize_ns={} commit_ns={} finish_ns={} backend_ns={}",
                    sample.step,
                    backend.guest_pc,
                    backend.code_bytes,
                    backend.setup.as_nanos(),
                    backend.instructions.as_nanos(),
                    backend.finalize.as_nanos(),
                    backend.commit.as_nanos(),
                    backend.finish.as_nanos(),
                    backend.total.as_nanos(),
                );
            }
            if let Some(allocations) = sample.allocations {
                println!(
                    "slow_alloc step={} calls={} total_ns={} max_ns={} max_kind={} max_size={}",
                    sample.step,
                    allocations.calls,
                    allocations.total_ns,
                    allocations.max_ns,
                    allocations.max_kind,
                    allocations.max_size,
                );
            }
        }
    }
    #[cfg(feature = "cache-profile")]
    {
        reclaim_profiles.sort_unstable_by_key(|&(ns, step, _)| (ns, step));
        for &(ns, step, profile) in reclaim_profiles.iter().rev().take(5) {
            println!(
                "reclaim step={step} call_ns={ns} release_ns={} released_blocks={}",
                profile.elapsed.as_nanos(),
                profile.blocks,
            );
        }
    }
    #[cfg(feature = "cache-profile")]
    for (step, ns, profile) in profiles {
        println!(
            "recycle step={step} call_ns={ns} total_ns={} scan_ns={} links_ns={} blocks_ns={} arena_ns={} slots={} scanned_slots={} native_blocks={} retired_blocks={} buckets={}",
            profile.total.as_nanos(),
            profile.scan.as_nanos(),
            profile.links.as_nanos(),
            profile.blocks.as_nanos(),
            profile.arena.as_nanos(),
            profile.cached_slots,
            profile.scanned_slots,
            profile.native_blocks,
            profile.retired_blocks,
            profile.link_buckets,
        );
    }
}
