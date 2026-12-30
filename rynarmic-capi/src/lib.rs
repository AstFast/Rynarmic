//! Platform-neutral C ABI for rynarmic.
//!
//! One `Cpu<SimpleMemory>` per handle, driven through the same `ryn_*` functions on every host:
//!
//! * **Windows / Linux / macOS** — build the `cdylib` (`rynarmic_capi.dll` / `librynarmic_capi.so`)
//!   or the `staticlib`; the header is `include/rynarmic.h`.
//! * **Android** — `rynarmic-jni` is a thin JNI wrapper over this crate; the same `.so` is the JNI
//!   library's dependency.
//! * **wasm32** — the `cdylib` is a `.wasm` module whose exports are these functions; the host reads
//!   and writes guest memory through [`ryn_memory_ptr`] and its linear-memory view. On this target
//!   the core runs on the interpreter (the wasm backend's emitter is a separate capability), so
//!   this API is the control/correctness surface, not the performance path.
//!
//! Guest memory is a flat native buffer with a configurable base address. A platform with disjoint
//! regions or MMIO needs a host mapper (or the Rust `Memory` trait) rather than this ABI.
//!
//! The handle is a raw `Box<Core>` pointer. It is not thread-safe: one handle belongs to one thread
//! at a time, and every call validates it against null.

use rynarmic::backend::X64Options;
use rynarmic::memory::{AccessKind, Memory, SimpleMemory};
use rynarmic::state::{ArmState, Cpsr};
use rynarmic::{Cpu, ExceptionKind};

/// Bumped whenever a symbol's meaning or a struct layout changes.
pub const RYN_ABI_VERSION: u32 = 3;

/// The largest guest memory this ABI will allocate, in bytes.
pub const MAX_MEMORY_BYTES: u32 = 256 << 20;

pub const RYN_EXC_NONE: i32 = 0;
pub const RYN_EXC_UNDEFINED: i32 = 1;
pub const RYN_EXC_UNSUPPORTED: i32 = 2;
pub const RYN_EXC_SWI: i32 = 3;
pub const RYN_EXC_BREAKPOINT: i32 = 4;
pub const RYN_EXC_ACCESS_FAULT: i32 = 5;

/// [`RynException::kind`] for an access fault; zero for the other exception classes.
pub const RYN_FAULT_FETCH: u32 = 1;
pub const RYN_FAULT_READ: u32 = 2;
pub const RYN_FAULT_WRITE: u32 = 3;

/// What the last run stopped on, with the detail a host needs to service it.
///
/// `detail` carries the SWI/BKPT immediate, the undefined instruction encoding, or the faulting
/// address. `pc` is the guest PC at the stop — for an SWI/BKPT that is the instruction itself, so
/// the host advances by 4 once it has serviced the call; for a JIT-reported access fault it is the
/// **block start** (the JIT keeps no per-instruction PC), and the interpreter is exact.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RynException {
    pub code: i32,
    pub pc: u32,
    pub detail: u32,
    pub kind: u32,
}

pub struct Core {
    cpu: Cpu<SimpleMemory>,
    base: u32,
    size: u32,
    last_exception: RynException,
}

/// The same option set the benchmarks run as `RYN_X64_MAX=1`: every backend fusion that does not
/// need a guest-specific helper address. AArch64 hard-wires its own switches; the options that do
/// exist there (jump-through, dispatch tables, fused calls) are the ones set here.
fn preferred_options() -> X64Options {
    X64Options {
        fuse_call_returns: true,
        fuse_fallthrough: true,
        out_of_line_memory_slow: true,
        compact_flag_descriptors: true,
        unroll_fused_call_selfloops: true,
        x64_dispatch_tables: true,
        x64_jump_through: true,
        x64_shift_xor_leaf: true,
        x64_call_loop_leaf: true,
        x64_call_loop_budget_limit: true,
        x64_scaled_u32_address: true,
        ..X64Options::default()
    }
}

fn exception_from(kind: ExceptionKind, pc: u32) -> RynException {
    let (code, detail, fault_kind) = match kind {
        ExceptionKind::UndefinedInstruction(enc) => (RYN_EXC_UNDEFINED, enc, 0),
        ExceptionKind::UnsupportedInstruction(_) => (RYN_EXC_UNSUPPORTED, 0, 0),
        ExceptionKind::SoftwareInterrupt(imm) => (RYN_EXC_SWI, imm, 0),
        ExceptionKind::Breakpoint(imm) => (RYN_EXC_BREAKPOINT, imm, 0),
        ExceptionKind::AccessFault { addr, kind } => (
            RYN_EXC_ACCESS_FAULT,
            addr,
            match kind {
                AccessKind::Fetch => RYN_FAULT_FETCH,
                AccessKind::Read => RYN_FAULT_READ,
                AccessKind::Write => RYN_FAULT_WRITE,
            },
        ),
    };
    RynException {
        code,
        pc,
        detail,
        kind: fault_kind,
    }
}

/// The ABI the loaded library implements; compare against the host's expectation.
#[unsafe(no_mangle)]
pub extern "C" fn ryn_abi_version() -> u32 {
    RYN_ABI_VERSION
}

/// Creates a core with `memory_size` bytes of guest memory at address 0.
///
/// Returns null for a size of zero, a size above [`MAX_MEMORY_BYTES`], or a range that overflows
/// the 32-bit guest address space.
#[unsafe(no_mangle)]
pub extern "C" fn ryn_new(memory_size: u32) -> *mut Core {
    ryn_new_at(0, memory_size)
}

/// [`ryn_new`] with the guest memory starting at `base` instead of 0.
#[unsafe(no_mangle)]
pub extern "C" fn ryn_new_at(base: u32, memory_size: u32) -> *mut Core {
    if memory_size == 0 || memory_size > MAX_MEMORY_BYTES || base.checked_add(memory_size).is_none()
    {
        return std::ptr::null_mut();
    }
    let mut cpu = Cpu::new(SimpleMemory::new(base, memory_size as usize));
    cpu.set_jit_enabled(true);
    cpu.set_fastmem_enabled(true);
    cpu.set_x64_options(preferred_options());
    Box::into_raw(Box::new(Core {
        cpu,
        base,
        size: memory_size,
        last_exception: RynException::default(),
    }))
}

/// Frees a handle from [`ryn_new`]. A null handle is ignored; a handle must be freed once.
///
/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`] and not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_free(handle: *mut Core) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// The guest address the flat memory starts at.
///
/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_memory_base(handle: *mut Core) -> u32 {
    unsafe { handle.as_ref() }.map_or(0, |core| core.base)
}

/// The flat memory's size in bytes.
///
/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_memory_size(handle: *mut Core) -> u32 {
    unsafe { handle.as_ref() }.map_or(0, |core| core.size)
}

/// The host address of the guest memory, or null if there is none.
///
/// Bulk host access (a wasm `Uint8Array` view, a C `memcpy`, an Android `memcpy`) uses this instead
/// of copying through [`ryn_load`]/[`ryn_read`]. The pointer stays valid until the handle is freed;
/// the host must not write while a call is executing guest code (one handle, one thread).
///
/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_memory_ptr(handle: *mut Core) -> *mut u8 {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return std::ptr::null_mut();
    };
    core.cpu
        .memory
        .fast_window()
        .map_or(std::ptr::null_mut(), |window| window.ptr)
}

/// Copies `len` bytes into guest memory at `address` and returns how many landed. Bytes outside the
/// mapped range are dropped and not counted.
///
/// # Safety
///
/// `handle` must be live and `data` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_load(
    handle: *mut Core,
    address: u32,
    data: *const u8,
    len: u32,
) -> u32 {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    if data.is_null() || len == 0 {
        return 0;
    }
    let start = u64::from(address);
    let end = start + u64::from(len);
    let from = start.max(u64::from(core.base));
    let to = end.min(u64::from(core.base) + u64::from(core.size));
    if to <= from {
        return 0;
    }
    let count = (to - from) as usize;
    // `copy` also supports a source inside the guest buffer returned by memory_ptr.
    unsafe {
        std::ptr::copy(
            data.add((from - start) as usize),
            core.cpu
                .memory
                .as_mut_slice()
                .as_mut_ptr()
                .add((from - u64::from(core.base)) as usize),
            count,
        );
    }
    count as u32
}

/// Copies `len` bytes out of guest memory and returns how many were in range. Bytes outside the
/// mapped range are written as zero so the host always gets a defined buffer.
///
/// # Safety
///
/// `handle` must be live and `data` must point to `len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_read(handle: *mut Core, address: u32, data: *mut u8, len: u32) -> u32 {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    if data.is_null() || len == 0 {
        return 0;
    }
    let start = u64::from(address);
    let end = start + u64::from(len);
    let from = start.max(u64::from(core.base));
    let to = end.min(u64::from(core.base) + u64::from(core.size));
    if to <= from {
        unsafe { std::ptr::write_bytes(data, 0, len as usize) };
        return 0;
    }
    let prefix = (from - start) as usize;
    let count = (to - from) as usize;
    // Copy before zero-filling so an overlapping destination cannot erase the source.
    unsafe {
        std::ptr::copy(
            core.cpu
                .memory
                .as_slice()
                .as_ptr()
                .add((from - u64::from(core.base)) as usize),
            data.add(prefix),
            count,
        );
        std::ptr::write_bytes(data, 0, prefix);
        std::ptr::write_bytes(data.add(prefix + count), 0, len as usize - prefix - count);
    }
    count as u32
}

/// Runs at most `max_instructions` guest instructions (block granularity, like `run_cached`).
/// Returns how many instructions actually ran; the exception, if any, is latched and read with
/// [`ryn_take_exception`].
///
/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_run(handle: *mut Core, max_instructions: u64) -> u64 {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    let (executed, result) = core.cpu.run_cached_counted(max_instructions);
    core.last_exception = match result {
        Ok(()) => RynException::default(),
        Err(kind) => exception_from(kind, core.cpu.state.pc()),
    };
    executed
}

/// Returns the last run's exception code and clears the latch. When `out` is non-null it is filled
/// with the full [`RynException`] (code, pc, detail, kind). `0` means the last run was clean.
///
/// # Safety
///
/// `handle` must be live; `out` is either null or points to one writable `RynException`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_take_exception(handle: *mut Core, out: *mut RynException) -> i32 {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        if !out.is_null() {
            unsafe { out.write(RynException::default()) };
        }
        return RYN_EXC_ACCESS_FAULT;
    };
    let exception = std::mem::take(&mut core.last_exception);
    if !out.is_null() {
        unsafe { out.write(exception) };
    }
    exception.code
}

/// Zeroes the guest registers, CPSR, SPSR and any latched exception. Memory and compiled code are
/// untouched: call [`ryn_invalidate`] after rewriting guest code.
///
/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_reset(handle: *mut Core) {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return;
    };
    core.cpu.state = ArmState::default();
    core.last_exception = RynException::default();
}

/// Copies the sixteen guest registers out. Returns 16, or 0 for a null handle/pointer.
///
/// # Safety
///
/// `handle` must be live and `out` must point to sixteen writable `u32`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_get_regs(handle: *mut Core, out: *mut u32) -> u32 {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    unsafe { std::ptr::copy_nonoverlapping(core.cpu.state.r.as_ptr(), out, 16) };
    16
}

/// Copies sixteen guest registers in. Returns 16, or 0 for a null handle/pointer.
///
/// # Safety
///
/// `handle` must be live and `input` must point to sixteen readable `u32`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_set_regs(handle: *mut Core, input: *const u32) -> u32 {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    if input.is_null() {
        return 0;
    }
    unsafe { std::ptr::copy_nonoverlapping(input, core.cpu.state.r.as_mut_ptr(), 16) };
    16
}

/// Guest register `index` (0..=15). Out-of-range indices return 0.
///
/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_reg(handle: *mut Core, index: u32) -> u32 {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    if index >= 16 {
        return 0;
    }
    core.cpu.state.reg(index as u8)
}

/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_set_reg(handle: *mut Core, index: u32, value: u32) {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return;
    };
    if index < 16 {
        core.cpu.state.set_reg(index as u8, value);
    }
}

/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_pc(handle: *mut Core) -> u32 {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    core.cpu.state.pc()
}

/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_set_pc(handle: *mut Core, value: u32) {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return;
    };
    core.cpu.state.set_pc(value);
}

/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_cpsr(handle: *mut Core) -> u32 {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    core.cpu.state.cpsr.bits()
}

/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_set_cpsr(handle: *mut Core, value: u32) {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return;
    };
    core.cpu.state.cpsr = Cpsr::from_bits(value);
}

/// Turns the JIT on or off. Toggling clears the block cache. On wasm32 the core is always on the
/// interpreter, so this only records the request.
///
/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_set_jit(handle: *mut Core, enabled: u32) {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return;
    };
    core.cpu.set_jit_enabled(enabled != 0);
}

/// Turns inlined fast-memory accesses on or off. Toggling clears the block cache.
///
/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_set_fastmem(handle: *mut Core, enabled: u32) {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return;
    };
    core.cpu.set_fastmem_enabled(enabled != 0);
}

/// Discards the whole block cache and compiled code. Call after the guest rewrites its own code.
///
/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_invalidate(handle: *mut Core) {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return;
    };
    core.cpu.invalidate_code_cache();
}

/// How many blocks currently have compiled code; a diagnostic for hosts and tests.
///
/// # Safety
///
/// `handle` must be a live pointer returned by [`ryn_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ryn_compiled_blocks(handle: *mut Core) -> u32 {
    let Some(core) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    core.cpu.compiled_block_count() as u32
}
