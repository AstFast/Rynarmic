//! Opt-in, main-thread allocation timing for the cache pressure diagnostic only.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default)]
pub struct Snapshot {
    pub calls: u64,
    pub total_ns: u128,
    pub max_ns: u128,
    pub max_size: usize,
    /// 1 = alloc, 2 = alloc_zeroed, 3 = realloc, 4 = dealloc.
    pub max_kind: u8,
}

std::thread_local! {
    static STATS: Cell<Snapshot> = const { Cell::new(Snapshot {
        calls: 0, total_ns: 0, max_ns: 0, max_size: 0, max_kind: 0,
    }) };
}

// Only the thread whose TLS has already been initialized may enter the tracking path.
static PROFILE_THREAD: AtomicU32 = AtomicU32::new(0);

#[cfg(windows)]
fn current_thread_id() -> u32 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
    }
    // SAFETY: this API takes no arguments and returns the calling thread's identifier.
    unsafe { GetCurrentThreadId() }
}

#[cfg(not(windows))]
fn current_thread_id() -> u32 {
    0
}

fn enabled() -> bool {
    let thread = PROFILE_THREAD.load(Ordering::Relaxed);
    thread != 0 && thread == current_thread_id()
}

fn record(kind: u8, size: usize, started: Instant) {
    let ns = started.elapsed().as_nanos();
    // Timing and Cell updates allocate nothing. Ignore teardown rather than panicking in an allocator.
    let _ = STATS.try_with(|stats| {
        let mut snapshot = stats.get();
        snapshot.calls += 1;
        snapshot.total_ns += ns;
        if ns > snapshot.max_ns {
            snapshot.max_ns = ns;
            snapshot.max_size = size;
            snapshot.max_kind = kind;
        }
        stats.set(snapshot);
    });
}

pub fn start() {
    #[cfg(not(windows))]
    panic!("allocation tracking currently requires Windows");
    // Initialize TLS before enabling hooks, avoiding allocator recursion during TLS initialization.
    #[cfg(windows)]
    {
        STATS.with(|stats| stats.set(Snapshot::default()));
        PROFILE_THREAD.store(current_thread_id(), Ordering::Relaxed);
    }
}

pub fn stop() -> Snapshot {
    PROFILE_THREAD.store(0, Ordering::Relaxed);
    STATS.with(Cell::get)
}

struct TrackedSystem;

// SAFETY: every operation delegates its exact pointer/layout contract to System.
// The optional tracking path only reads clocks and updates initialized thread-local Copy data.
unsafe impl GlobalAlloc for TrackedSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !enabled() {
            return unsafe { System.alloc(layout) };
        }
        let started = Instant::now();
        let ptr = unsafe { System.alloc(layout) };
        record(1, layout.size(), started);
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !enabled() {
            return unsafe { System.alloc_zeroed(layout) };
        }
        let started = Instant::now();
        let ptr = unsafe { System.alloc_zeroed(layout) };
        record(2, layout.size(), started);
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if !enabled() {
            return unsafe { System.realloc(ptr, layout, size) };
        }
        let started = Instant::now();
        let result = unsafe { System.realloc(ptr, layout, size) };
        record(3, size, started);
        result
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if !enabled() {
            unsafe { System.dealloc(ptr, layout) };
            return;
        }
        let started = Instant::now();
        unsafe { System.dealloc(ptr, layout) };
        record(4, layout.size(), started);
    }
}

#[global_allocator]
static ALLOCATOR: TrackedSystem = TrackedSystem;
