//! A self-managed block of executable memory, appended to block by block.
//!
//! # Why it exists
//!
//! Giving every block its own `dynasmrt::Assembler::new()` (one `mmap`) plus a `finalize()`
//! (`mprotect` and a copy) measured **35.2 µs**. Assembling the same block with `VecAssembler` into
//! ordinary heap memory and copying it into a pre-reserved executable region costs **0.82 µs** — a
//! factor of 43, and that overhead was 62% of the 52 µs a single block costs to compile.
//!
//! # Why code may be moved freely
//!
//! There is **no** `rel32` link between blocks: every cross-block edge goes through a
//! [`LinkSlot`](super::x64::LinkSlot) indirect jump, so a block's code is valid at any address.
//! In-block labels (prologue, `fallthrough`, a self-loop's `body`) are relative jumps and hold as
//! long as the block moves whole — and since `VecAssembler` needs **the address the code will be
//! loaded at**, a position is requested from the arena before assembling and that address is used.
//!
//! # The cost
//!
//! The fast path is one **RWX** mapping: writable, readable and executable. That is not an
//! oversight — JIT code has to be both, and flipping permissions per block is exactly the system
//! call being avoided. The price is that anything able to write this memory can change code that is
//! running, so it is used only for the host's own generated code and guest data must never be
//! allowed to land in it.
//!
//! Android's app sandbox rejects anonymous RWX mappings (the `execmem` SELinux deny), so on Unix
//! the arena falls back to a **W^X dual mapping** of one `memfd`: a writable alias the arena copies
//! into and a read-execute alias the generated code is entered through. Both aliases share the same
//! pages (`MAP_SHARED`), so a store through `write` is visible at `exec` after the I-cache flush.
//! `RYN_JIT_WX=1` forces that path, which is how it is exercised on the device and in CI.

/// Each block start is 16-byte aligned: x86 fetches fine unaligned, but aligned block starts are
/// easier to inspect in a profile, and the cost is under one byte per block.
const BLOCK_ALIGN: usize = 16;

/// A process normally has one `CodeArena`, reserved at `MAX_ARENA_BYTES`.
///
/// 65536 cached blocks × about 170 bytes each is roughly 11 MiB, so 32 MiB leaves a factor of two
/// in hand. It is virtual address space only — the operating system commits physical pages when
/// they are actually written.
pub const MAX_ARENA_BYTES: usize = 32 << 20;

/// The minimum free space required before compiling a block. A block rarely exceeds 4 KiB (even a
/// 32-instruction block is a few hundred bytes), and 8 KiB is left so that "the last block just
/// fits" never ends up half written.
pub const MIN_BLOCK_ROOM: usize = 8 << 10;

pub struct CodeArena {
    /// Where `commit` copies bytes. Equal to `exec` for one RWX mapping; a separate writable alias
    /// for the W^X fallback.
    write: usize,
    /// Where the generated code is entered. Stored as a `usize` rather than `*mut u8` so that the
    /// arena stays `Send`: a `Cpu` may be moved to another thread, and a raw pointer would make it
    /// `!Send`.
    exec: usize,
    /// The number of bytes reserved.
    len: usize,
    /// The number of bytes used so far, padding included. Only grows; `reset` puts it back to zero.
    used: usize,
    /// The `memfd` backing a W^X dual mapping; -1 for a single mapping.
    fd: i32,
}

impl CodeArena {
    /// Reserves `len` bytes of executable memory, rounded up to a page.
    ///
    /// A failed reservation yields an arena of capacity zero: `remaining()` is always 0, so `compile`
    /// never gets space and every block falls back to the interpreter. That beats making the
    /// constructor fallible — the interpreter is a complete, usable path, and running without a JIT
    /// is merely slow.
    pub fn new(len: usize) -> Self {
        let len = page_round(len.max(MIN_BLOCK_ROOM));
        match unsafe { reserve(len) } {
            Some(mapping) => Self {
                write: mapping.write,
                exec: mapping.exec,
                len: mapping.len,
                used: 0,
                fd: mapping.fd,
            },
            None => {
                eprintln!(
                    "jit: could not reserve {len} bytes of executable memory; this run is fully interpreted"
                );
                Self {
                    write: 0,
                    exec: 0,
                    len: 0,
                    used: 0,
                    fd: -1,
                }
            }
        }
    }

    /// Whether the memory was really obtained.
    pub fn is_available(&self) -> bool {
        self.len != 0
    }

    /// How many bytes are still allocatable.
    pub fn remaining(&self) -> usize {
        self.len.saturating_sub(self.used)
    }

    /// How many bytes have been used.
    pub fn used(&self) -> usize {
        self.used
    }

    /// The total capacity.
    pub fn capacity(&self) -> usize {
        self.len
    }

    /// Where the next block will land. This has to be asked before assembling, because
    /// `VecAssembler` needs the address the code will be loaded at to resolve in-block labels.
    pub fn next_address(&self) -> usize {
        self.exec + align_up(self.used)
    }

    /// Copies `bytes` into the next position and returns its entry address.
    ///
    /// `None` when there is not enough room; a caller should check [`Self::remaining`] **before**
    /// compiling, so that no assembly is wasted.
    pub fn commit(&mut self, bytes: &[u8]) -> Option<usize> {
        let start = align_up(self.used);
        let end = start.checked_add(bytes.len())?;
        if end > self.len {
            return None;
        }
        // SAFETY: `start..end` lies inside this arena's reservation (just checked) and that range is
        // writable through `write`; `bytes` does not overlap it (one is on the host heap, the other
        // in this mapping).
        unsafe {
            let dst = (self.write as *mut u8).add(start);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
        self.used = end;
        Some(self.exec + start)
    }

    /// Discards every allocated block. **The caller must clear all `JitBlock`s at the same time**:
    /// after a reset their entry pointers aim at positions that will be overwritten.
    ///
    /// Nothing is zeroed: a new block overwrites its own stretch, and the padding between blocks is
    /// never executed.
    pub fn reset(&mut self) {
        self.used = 0;
    }
}

impl Drop for CodeArena {
    fn drop(&mut self) {
        if self.exec != 0 {
            // SAFETY: `write`/`exec`/`len`/`fd` came from `reserve`, and this runs once.
            let mapping = Mapping {
                write: self.write,
                exec: self.exec,
                len: self.len,
                fd: self.fd,
            };
            unsafe { release(&mapping) };
        }
    }
}

impl std::fmt::Debug for CodeArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodeArena")
            .field("used", &self.used)
            .field("capacity", &self.len)
            .finish()
    }
}

#[inline]
fn align_up(n: usize) -> usize {
    (n + BLOCK_ALIGN - 1) & !(BLOCK_ALIGN - 1)
}

#[inline]
fn page_round(n: usize) -> usize {
    const PAGE: usize = 4096;
    (n + PAGE - 1) & !(PAGE - 1)
}

// ---------------------------------------------------------------------------
// Platform: reserve one block of executable memory.
//
// Only a handful of primitives are needed, so neither libc nor windows-sys is pulled in: the
// constants and signatures here are part of a stable ABI, whereas one more dependency would have to
// follow dynasmrt's version. Windows uses `VirtualAlloc`. Unix first tries one anonymous RWX
// `mmap`; when that is refused (Android's app sandbox, or `RYN_JIT_WX=1`) it falls back to one
// `memfd` mapped twice, writable and read-execute.
// ---------------------------------------------------------------------------

struct Mapping {
    write: usize,
    exec: usize,
    len: usize,
    fd: i32,
}

#[cfg(windows)]
unsafe fn reserve(len: usize) -> Option<Mapping> {
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    unsafe extern "system" {
        fn VirtualAlloc(
            address: *mut u8,
            size: usize,
            allocation_type: u32,
            protect: u32,
        ) -> *mut u8;
    }
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null_mut(),
            len,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_EXECUTE_READWRITE,
        )
    };
    (!at.is_null()).then_some(Mapping {
        write: at as usize,
        exec: at as usize,
        len,
        fd: -1,
    })
}

#[cfg(windows)]
unsafe fn release(mapping: &Mapping) {
    const MEM_RELEASE: u32 = 0x8000;
    unsafe extern "system" {
        fn VirtualFree(address: *mut u8, size: usize, free_type: u32) -> i32;
    }
    // `MEM_RELEASE` requires a size of 0 and frees the whole reservation.
    unsafe { VirtualFree(mapping.write as *mut u8, 0, MEM_RELEASE) };
}

#[cfg(unix)]
const PROT_READ: i32 = 1;
#[cfg(unix)]
const PROT_WRITE: i32 = 2;
#[cfg(unix)]
const PROT_EXEC: i32 = 4;

#[cfg(unix)]
unsafe extern "C" {
    fn mmap(
        address: *mut u8,
        length: usize,
        protect: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut u8;
    fn munmap(address: *mut u8, length: usize) -> i32;
    fn ftruncate(fd: i32, length: i64) -> i32;
    fn close(fd: i32) -> i32;
    /// Raw syscall: `memfd_create` is API 30 in bionic, and the syscall itself has been there since
    /// Linux 3.17, so the number is stabler than the symbol.
    fn syscall(number: isize, ...) -> isize;
}

/// One anonymous read-write-execute mapping, the fast path where the platform allows it.
#[cfg(unix)]
unsafe fn anon_rwx(len: usize) -> Option<usize> {
    const MAP_PRIVATE: i32 = 0x02;
    // Linux uses 0x20; the BSDs and macOS use 0x1000.
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
    const MAP_ANON: i32 = 0x1000;
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "freebsd")))]
    const MAP_ANON: i32 = 0x20;
    let at = unsafe {
        mmap(
            std::ptr::null_mut(),
            len,
            PROT_READ | PROT_WRITE | PROT_EXEC,
            MAP_PRIVATE | MAP_ANON,
            -1,
            0,
        )
    };
    // `MAP_FAILED` is -1, not null.
    (!at.is_null() && at as isize != -1).then_some(at as usize)
}

/// One `memfd` mapped twice: a writable alias and a read-execute alias over the same pages.
#[cfg(unix)]
unsafe fn dual_map(len: usize) -> Option<Mapping> {
    const MAP_SHARED: i32 = 0x01;
    const MFD_CLOEXEC: i32 = 0x0001;
    #[cfg(target_arch = "aarch64")]
    const SYS_MEMFD_CREATE: isize = 279;
    #[cfg(target_arch = "x86_64")]
    const SYS_MEMFD_CREATE: isize = 319;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    const SYS_MEMFD_CREATE: isize = -1;
    if SYS_MEMFD_CREATE < 0 {
        return None;
    }
    let fd = unsafe { syscall(SYS_MEMFD_CREATE, c"rynarmic-jit".as_ptr(), MFD_CLOEXEC) };
    if fd < 0 {
        return None;
    }
    let fd = fd as i32;
    if unsafe { ftruncate(fd, len as i64) } != 0 {
        unsafe { close(fd) };
        return None;
    }
    let map = |prot: i32| {
        let at = unsafe { mmap(std::ptr::null_mut(), len, prot, MAP_SHARED, fd, 0) };
        (!at.is_null() && at as isize != -1).then_some(at as usize)
    };
    let Some(write) = map(PROT_READ | PROT_WRITE) else {
        unsafe { close(fd) };
        return None;
    };
    let Some(exec) = map(PROT_READ | PROT_EXEC) else {
        unsafe { munmap(write as *mut u8, len) };
        unsafe { close(fd) };
        return None;
    };
    Some(Mapping {
        write,
        exec,
        len,
        fd,
    })
}

#[cfg(unix)]
unsafe fn reserve(len: usize) -> Option<Mapping> {
    let force_wx = std::env::var_os("RYN_JIT_WX").is_some();
    if !force_wx && let Some(at) = unsafe { anon_rwx(len) } {
        return Some(Mapping {
            write: at,
            exec: at,
            len,
            fd: -1,
        });
    }
    let mapping = unsafe { dual_map(len) };
    if force_wx && let Some(mapping) = &mapping {
        eprintln!(
            "jit: W^X dual mapping (rw {:#x}, rx {:#x})",
            mapping.write, mapping.exec
        );
    }
    mapping
}

#[cfg(unix)]
unsafe fn release(mapping: &Mapping) {
    if mapping.exec != 0 {
        unsafe { munmap(mapping.exec as *mut u8, mapping.len) };
    }
    if mapping.write != 0 && mapping.write != mapping.exec {
        unsafe { munmap(mapping.write as *mut u8, mapping.len) };
    }
    if mapping.fd >= 0 {
        unsafe { close(mapping.fd) };
    }
}

#[cfg(not(any(windows, unix)))]
unsafe fn reserve(_len: usize) -> Option<Mapping> {
    None
}

#[cfg(not(any(windows, unix)))]
unsafe fn release(_mapping: &Mapping) {}

#[cfg(test)]
mod tests {
    use super::*;

    /// This memory really has to be executable: the whole pooling scheme rests on it.
    ///
    /// The machine code is `mov eax, 42; ret`, called as a function. If the mapping's protection
    /// were wrong this would not return 42 but raise an access violation — and that is exactly the
    /// failure a unit test should catch.
    #[test]
    fn committed_bytes_are_executable() {
        let mut arena = CodeArena::new(1 << 16);
        if !arena.is_available() {
            eprintln!("skipped: this platform gives no executable memory");
            return;
        }
        // `mov eax, 42; ret` on x86-64, `movz w0, #42; ret` on AArch64.
        #[cfg(target_arch = "x86_64")]
        let code = [0xB8u8, 42, 0, 0, 0, 0xC3];
        #[cfg(target_arch = "aarch64")]
        let code = [0x40u8, 0x05, 0x80, 0x52, 0xC0, 0x03, 0x5F, 0xD6];
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = &mut arena;
            eprintln!("skipped: no machine-code snippet for this architecture");
            return;
        }
        let at = arena.commit(&code).expect("a fresh arena has room");
        // AArch64 does not snoop the I-cache against stores: the backend flushes after every
        // commit, and this test writes code directly, so it has to flush too.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!(
                "dc cvau, {p}",
                "dsb ish",
                "ic ivau, {p}",
                "dsb ish",
                "isb",
                p = in(reg) at as u64,
                options(nostack),
            );
        }
        let run: extern "C" fn() -> u32 = unsafe { std::mem::transmute(at) };
        assert_eq!(run(), 42, "the machine code written in has to run");
    }

    /// The W^X fallback must map the same pages twice and the execute alias must really run. This
    /// is the path Android's app sandbox takes when it refuses an anonymous RWX mapping.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn dual_mapping_is_writable_and_executable() {
        let len = page_round(4096);
        let mapping = unsafe { dual_map(len) }.expect("the memfd dual mapping should succeed");
        assert_ne!(
            mapping.write, mapping.exec,
            "the aliases must not be the same address"
        );
        #[cfg(target_arch = "x86_64")]
        let code = [0xB8u8, 42, 0, 0, 0, 0xC3];
        #[cfg(target_arch = "aarch64")]
        let code = [0x40u8, 0x05, 0x80, 0x52, 0xC0, 0x03, 0x5F, 0xD6];
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let code = [0u8; 0];
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), mapping.write as *mut u8, code.len());
        }
        // A store through `write` is visible through `exec`: one memfd, two MAP_SHARED aliases.
        let seen = unsafe { std::ptr::read_volatile(mapping.exec as *const u8) };
        assert_eq!(seen, code[0], "the aliases must share the same pages");
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                core::arch::asm!(
                    "dc cvau, {p}",
                    "dsb ish",
                    "ic ivau, {p}",
                    "dsb ish",
                    "isb",
                    p = in(reg) mapping.exec as u64,
                    options(nostack),
                );
            }
            let run: extern "C" fn() -> u32 = unsafe { std::mem::transmute(mapping.exec) };
            assert_eq!(run(), 42, "the execute alias has to run the bytes");
        }
        unsafe { release(&mapping) };
    }

    /// The address asked for before assembling and the one commit lands at must agree: `VecAssembler`
    /// resolves in-block labels against the former, and if the two diverge every relative jump points
    /// somewhere else.
    #[test]
    fn next_address_matches_where_commit_lands() {
        let mut arena = CodeArena::new(1 << 16);
        if !arena.is_available() {
            return;
        }
        for round in 0..4u8 {
            let expected = arena.next_address();
            let code = [0x90u8; 7]; // nop
            let at = arena.commit(&code).expect("space");
            assert_eq!(
                at, expected,
                "block {round} landed elsewhere than announced"
            );
        }
    }

    /// Two blocks may not overlap, or a later one tramples an earlier one.
    #[test]
    fn consecutive_blocks_do_not_overlap() {
        let mut arena = CodeArena::new(1 << 16);
        if !arena.is_available() {
            return;
        }
        let a = arena.commit(&[0x90u8; 5]).expect("space");
        let b = arena.commit(&[0xCCu8; 5]).expect("space");
        assert!(
            b >= a + 5,
            "the second block {b:#x} landed inside the first {a:#x}+5"
        );
        assert_eq!(
            b % BLOCK_ALIGN,
            0,
            "a block start has to be {BLOCK_ALIGN}-byte aligned"
        );
    }

    /// When it does not fit, say so plainly instead of writing past the end.
    #[test]
    fn a_block_that_does_not_fit_is_refused() {
        let mut arena = CodeArena::new(MIN_BLOCK_ROOM);
        if !arena.is_available() {
            return;
        }
        // One block eats nearly the whole arena, so a second cannot fit.
        let big = vec![0x90u8; arena.capacity() - 16];
        assert!(arena.commit(&big).is_some());
        assert!(arena.commit(&[0x90u8; 64]).is_none());
    }

    /// After `reset` writing starts from the beginning again, which is the semantics
    /// `invalidate_code_cache` depends on.
    #[test]
    fn reset_rewinds_to_the_start() {
        let mut arena = CodeArena::new(1 << 16);
        if !arena.is_available() {
            return;
        }
        let first = arena.next_address();
        arena.commit(&[0x90u8; 5]).expect("space");
        assert!(arena.used() > 0);
        arena.reset();
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.remaining(), arena.capacity());
        assert_eq!(
            arena.next_address(),
            first,
            "a reset has to return to the same start"
        );
    }
}
