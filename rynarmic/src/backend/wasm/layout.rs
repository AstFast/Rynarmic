//! Where the guest's memory and the CPU state live inside the module's linear memory.
//!
//! Until this module existed the emitter hard-coded the layout of its own tests: guest RAM at
//! `[0, 64 KiB)`, `ArmState` right after it, two memory pages, one flat window with no holes. That
//! is a useful fixture and a useless contract — a real host has paged memory, up to eight windows
//! that are plain RAM, and everything else (MMIO, unmapped pages, watchpointed pages) served by
//! host code.
//!
//! [`WasmLayout`] is that contract in data form. Everything the emitter bakes into a module comes
//! from here: the linear-memory size it imports, the offset of `ArmState`, the scratch slots, and
//! the set of windows an access may be inlined against.
//!
//! # The mapping invariant
//!
//! For every window `w`:
//!
//! * `w.host_offset % PAGE_SIZE == 0` — a host that maps pages can place it without a shifted
//!   copy;
//! * the linear memory holds byte-for-byte what [`Memory::read_u8`](crate::Memory::read_u8) would
//!   return at `[w.host_offset, w.host_offset + w.len)` for guest `[w.guest_base, w.guest_base +
//!   w.len)`;
//! * **the whole window is mapped and is RAM.** The guard checks bounds only. A window with a hole
//!   in it turns "unmapped page" into a silent read of whatever is in the linear memory, so a host
//!   whose page is not resident must not declare it in a window (it must leave a gap between
//!   windows instead, which costs one compare on the access path);
//! * `w.writable == false` forbids stores. The emitter refuses to inline a store against a
//!   read-only window and side-exits instead — a watchpointed or ROM window therefore never takes
//!   a write behind the host's back;
//! * windows are disjoint in **guest** space, and the emitter matches them in declaration order.
//!
//! Whether the guest RAM is a copy, a shared buffer or a view is the host's business. The module
//! only ever touches the linear memory, so the host has to sync guest writes back out of it — but
//! per call the CPU-side runner moves nothing but registers, `CPSR`, `SPSR`, `PC`, the budget
//! counters, the side-exit record and the pending-exception marker, all of which live in the state
//! area and the scratch slots.

use crate::memory::MAX_WINDOWS;
use crate::state::ArmState;

/// WebAssembly page size. A window's host offset is aligned to it.
pub const PAGE_SIZE: u32 = 64 * 1024;

/// One window: a guest range that is plain RAM at a stable place in the linear memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WasmWindow {
    /// The first guest address the window covers.
    pub guest_base: u32,
    /// The window's size in bytes. Zero-length windows do not exist (they would guard nothing).
    pub len: u32,
    /// Where `guest_base` lives in the linear memory; a multiple of [`PAGE_SIZE`].
    pub host_offset: u32,
    /// Whether the host allows stores. A read-only window answers "not in a window" to a store
    /// guard, so the store leaves for a side exit instead of being inlined.
    pub writable: bool,
}

impl WasmWindow {
    /// The last guest address inside the window (inclusive).
    pub const fn end(self) -> u32 {
        self.guest_base.wrapping_add(self.len)
    }

    /// Whether `[addr, addr + width)` fits entirely inside the window.
    ///
    /// Compile-time companion of the emitted guard: an absolute address that answers `true` here is
    /// inlined with no run-time check at all.
    pub const fn covers(self, addr: u32, width: u32) -> bool {
        if width == 0 || width > self.len {
            return false;
        }
        // Compare in `u64` so a window ending at the top of the address space is not a special case
        // at compile time (the emitted guard has no such luxury and relies on the wrap rule below).
        let start = addr as u64;
        let base = self.guest_base as u64;
        start >= base && start + width as u64 <= base + self.len as u64
    }
}

/// The complete memory contract of one module.
///
/// [`Default`] reproduces the layout every pre-existing test was written against: 64 KiB of guest
/// RAM at `[0, 64 KiB)`, `ArmState` immediately after it, exactly two pages, one writable window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WasmLayout {
    /// The inlinable windows, matched in order. `None` slots are unused.
    pub windows: [Option<WasmWindow>; MAX_WINDOWS],
    /// Where [`ArmState`] sits in the linear memory.
    pub state_offset: u32,
    /// Where the argument slots and the side-exit record sit (see [`WasmLayout::pc_slot_addr`]).
    pub scratch_offset: u32,
    /// The module's declared minimum memory size, in pages.
    pub min_pages: u32,
    /// The module's declared maximum, in pages. `Some(min)` pins the memory so it can never grow
    /// under the compiled code — the default, and what a JIT wants.
    pub max_pages: Option<u32>,
}

/// The scratch slots, relative to [`WasmLayout::scratch_offset`].
///
/// The first three are the batch wrapper's arguments (`pc`, the instruction cap) and the status
/// word the core reports through. The rest are the side-exit record: written by the module on the
/// way out, read by [`crate::Cpu`].
pub const PC_SLOT: u32 = 0;
/// The instruction cap the wrapper was called with.
pub const COUNT_SLOT: u32 = 4;
/// Non-zero while [the side-exit record] is valid.
pub const STATUS_SLOT: u32 = 8;
/// The guest PC of the instruction that side-exited.
pub const EXIT_PC_SLOT: u32 = 12;
/// The effective address of the access that side-exited.
pub const EXIT_ADDR_SLOT: u32 = 16;
/// Width and direction of the side-exiting access; see [`exit_info`].
pub const EXIT_INFO_SLOT: u32 = 20;
/// How much scratch the layout reserves. Keeps the state area clear of the slots.
pub const SCRATCH_LEN: u32 = 32;

/// How far past [`WasmLayout::state_offset`] the scratch slots begin.
///
/// 256 reproduces the historical fixture layout exactly and comfortably clears `ArmState`; the
/// compile-time assertion below keeps it honest if the state grows.
pub const SCRATCH_RESERVE: u32 = 256;

const _: () = assert!(std::mem::size_of::<ArmState>() <= SCRATCH_RESERVE as usize);

/// `STATUS_SLOT` is set to this (its only legal value) when a side exit is pending.
///
/// A distinct value rather than a bare flag: a host that reads the slot without checking the module
/// version sees an obviously wrong number instead of a plausible `1`.
pub const STATUS_SIDE_EXIT: u32 = 0x5349_4445; // "SIDE"

/// The `EXIT_INFO_SLOT` word: access width in bits 0..1, direction in bit 2, fetch in bit 3.
///
/// Width code: 0 = byte, 1 = halfword, 2 = word. Direction: 0 = read, 1 = write. Fetch marks an
/// instruction-fetch access, which today only the fixed-layout single-block path emits.
pub const fn exit_info(width_code: u32, write: bool, fetch: bool) -> u32 {
    (width_code & 3) | ((write as u32) << 2) | ((fetch as u32) << 3)
}

/// The width, in bytes, encoded in an [`exit_info`] word.
pub const fn exit_width(info: u32) -> u32 {
    1 << (info & 3)
}

/// Whether the access encoded in an [`exit_info`] word was a write.
pub const fn exit_is_write(info: u32) -> bool {
    info & 4 != 0
}

impl Default for WasmLayout {
    fn default() -> Self {
        // The fixture layout: one flat window over all of page 0, state on page 1.
        Self {
            windows: [
                Some(WasmWindow {
                    guest_base: 0,
                    len: PAGE_SIZE,
                    host_offset: 0,
                    writable: true,
                }),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            state_offset: PAGE_SIZE,
            scratch_offset: PAGE_SIZE + 256,
            min_pages: 2,
            max_pages: Some(2),
        }
    }
}

impl WasmLayout {
    /// The layout for a flat guest of `len` bytes at guest address 0, writable, plus the state area
    /// on the next page boundary.
    ///
    /// The convenience constructor a caller reaches for when it has one contiguous block of RAM:
    /// `WasmLayout::flat(64 * 1024)` is [`WasmLayout::default`] spelled differently.
    pub fn flat(len: u32) -> Self {
        Self::plan(&[WindowSpec {
            guest_base: 0,
            len,
            writable: true,
        }])
        .expect("a single non-empty zero-based window always plans")
    }

    /// Plans a layout for `specs`, packing the windows page-aligned in declaration order and
    /// putting the state area and the scratch slots after them.
    ///
    /// Returns an error rather than a layout that would break the invariant: an empty window, a
    /// guest range that wraps, two windows overlapping in guest space, or more than
    /// [`MAX_WINDOWS`] of them.
    pub fn plan(specs: &[WindowSpec]) -> Result<Self, LayoutError> {
        if specs.len() > MAX_WINDOWS {
            return Err(LayoutError::TooManyWindows(specs.len()));
        }
        let mut windows: [Option<WasmWindow>; MAX_WINDOWS] = [None; MAX_WINDOWS];
        let mut host_cursor = 0u32;
        for (index, spec) in specs.iter().enumerate() {
            if spec.len == 0 {
                return Err(LayoutError::EmptyWindow(index));
            }
            let end = spec.guest_base.checked_add(spec.len);
            let Some(end) = end else {
                return Err(LayoutError::GuestRangeWraps(index));
            };
            // Disjointness: the guard chain matches in declaration order, so an overlap would let a
            // window shadow another depending on the order the emitter happened to emit.
            for earlier in windows.iter().flatten() {
                if spec.guest_base < earlier.end() && earlier.guest_base < end {
                    return Err(LayoutError::OverlappingWindows);
                }
            }
            windows[index] = Some(WasmWindow {
                guest_base: spec.guest_base,
                len: spec.len,
                host_offset: host_cursor,
                writable: spec.writable,
            });
            host_cursor = align_up(host_cursor + spec.len, PAGE_SIZE);
        }
        // The state area needs its own page: the module stores the register file with plain
        // `i32.store`s at fixed offsets, and a window ending mid-page would share the page with it,
        // making a stray guest access able to scribble on `ArmState`.
        // The state area gets the next page to itself: the module stores the register file with
        // plain `i32.store`s at fixed offsets, and a window ending mid-page would share a page with
        // `ArmState`, letting a stray guest access scribble on it.
        let state_offset = host_cursor;
        // The scratch slots follow `ArmState` inside the same page. They are read and written only
        // by the wrapper and the side-exit path, never by a guest access, so sharing the page with
        // the state area is safe; this also keeps `WasmLayout::default` byte-identical to the
        // fixture layout the first tests were written against.
        let scratch_offset = state_offset + SCRATCH_RESERVE;
        let end = scratch_offset + SCRATCH_LEN;
        let pages = align_up(end, PAGE_SIZE) / PAGE_SIZE;
        Ok(Self {
            windows,
            state_offset,
            scratch_offset,
            min_pages: pages,
            max_pages: Some(pages),
        })
    }

    /// The windows that are actually declared, in match order.
    pub fn declared(&self) -> impl Iterator<Item = WasmWindow> + '_ {
        self.windows.iter().flatten().copied()
    }

    /// The length of a writable window anchored at guest address 0, if the layout has one.
    ///
    /// The merged memory guard (one compare covering a run of accesses with a shared base register)
    /// can only be expressed for a window starting at 0, because it checks only an upper bound.
    /// Every other layout gets per-access guards, which are always correct and cost one extra
    /// compare per access.
    pub fn flat_merge_limit(&self) -> Option<u32> {
        self.declared()
            .find(|w| w.guest_base == 0 && w.writable)
            .map(|w| w.len)
            .filter(|len| *len >= 4)
    }

    /// The linear memory the module imports, in bytes.
    pub fn byte_len(&self) -> u32 {
        self.min_pages * PAGE_SIZE
    }

    /// Address of `r[index]`.
    pub fn r_addr(&self, index: u32) -> u32 {
        self.state_offset + std::mem::offset_of!(ArmState, r) as u32 + 4 * index
    }

    /// Address of the `CPSR` word.
    pub fn cpsr_addr(&self) -> u32 {
        self.state_offset + std::mem::offset_of!(ArmState, cpsr) as u32
    }

    /// Address of the access-fault flag word.
    pub fn fault_addr(&self) -> u32 {
        self.state_offset + std::mem::offset_of!(ArmState, fault) as u32
    }

    /// Address of the `SPSR` word.
    ///
    /// The module reaches it with a plain load/store rather than keeping it in a local: a block
    /// never reads it except through `MRS`, and one local spent on every block to save one load on
    /// a rare instruction is the wrong trade.
    pub fn spsr_addr(&self) -> u32 {
        self.state_offset + std::mem::offset_of!(ArmState, spsr) as u32
    }

    /// Address of the pending-exception marker word.
    ///
    /// A block ending in `SVC`/`BKPT` writes its marker here and leaves with PC at that instruction,
    /// which is where the interpreter's PC stops too. The driver reads the word once the module has
    /// returned; see [`Self::read_exception`].
    pub fn exception_addr(&self) -> u32 {
        self.state_offset + std::mem::offset_of!(ArmState, pending_exception) as u32
    }

    /// Decodes the marker a module raises, if any: `(breakpoint, imm)`.
    ///
    /// The encoding is [`ArmState::pending_exception`]'s: bit 31 says "pending", bit 30 says
    /// "breakpoint" rather than `SVC`, and the low 24 bits carry the immediate. Reading it through
    /// this function rather than testing the bits by hand is what keeps the module and the core from
    /// disagreeing about a word they both own.
    pub fn read_exception(&self, memory: &[u8]) -> Option<(bool, u32)> {
        let marker = read_word(memory, self.exception_addr())?;
        if marker & (1 << 31) == 0 {
            return None;
        }
        Some((marker & (1 << 30) != 0, marker & 0x00FF_FFFF))
    }

    /// Clears the marker, so the next call cannot mistake it for a fresh one.
    pub fn clear_exception(&self, memory: &mut [u8]) {
        write_word(memory, self.exception_addr(), 0);
    }

    /// Address of the instruction budget.
    pub fn budget_addr(&self) -> u32 {
        self.state_offset + std::mem::offset_of!(ArmState, jit_budget) as u32
    }

    /// Address of the entry-PC slot the batch wrapper parks its argument in.
    pub fn pc_slot_addr(&self) -> u32 {
        self.scratch_offset + PC_SLOT
    }

    /// Address of the instruction-cap slot.
    pub fn count_slot_addr(&self) -> u32 {
        self.scratch_offset + COUNT_SLOT
    }

    /// Address of the status word.
    pub fn status_addr(&self) -> u32 {
        self.scratch_offset + STATUS_SLOT
    }

    /// Address of the guest PC in the side-exit record.
    pub fn exit_pc_addr(&self) -> u32 {
        self.scratch_offset + EXIT_PC_SLOT
    }

    /// Address of the effective address in the side-exit record.
    pub fn exit_addr_addr(&self) -> u32 {
        self.scratch_offset + EXIT_ADDR_SLOT
    }

    /// Address of the width/direction word in the side-exit record.
    pub fn exit_info_addr(&self) -> u32 {
        self.scratch_offset + EXIT_INFO_SLOT
    }

    /// The window that fully covers an absolute access, if any; used to decide at translation time
    /// whether the address can be inlined — with no run-time guard at all — or has to leave as a
    /// side exit at that instruction.
    pub fn window_covering(&self, addr: u32, width: u32, write: bool) -> Option<WasmWindow> {
        self.declared()
            .find(|w| (!write || w.writable) && w.covers(addr, width))
    }

    /// Reads the side-exit record out of `memory`, if the status word says one is pending.
    pub fn read_side_exit(&self, memory: &[u8]) -> Option<SideExit> {
        let status = read_word(memory, self.status_addr())?;
        if status != STATUS_SIDE_EXIT {
            return None;
        }
        let info = read_word(memory, self.exit_info_addr())?;
        Some(SideExit {
            pc: read_word(memory, self.exit_pc_addr())?,
            addr: read_word(memory, self.exit_addr_addr())?,
            width: exit_width(info),
            write: exit_is_write(info),
        })
    }

    /// Clears the side-exit status word. The module does this on entry; the CPU-side runner does it
    /// too, so a module that trapped before reaching its first instruction cannot leave a stale
    /// record behind.
    pub fn clear_side_exit(&self, memory: &mut [u8]) {
        write_word(memory, self.status_addr(), 0);
    }
}

/// One memory access that left the compiled region for the host to serve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SideExit {
    /// The guest PC of the instruction that made the access — **not** the region's entry PC.
    pub pc: u32,
    /// The effective address.
    pub addr: u32,
    /// Access width in bytes: 1, 2 or 4.
    pub width: u32,
    /// A store, as opposed to a load.
    pub write: bool,
}

/// A window as a caller describes it, before offsets are assigned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowSpec {
    /// The first guest address.
    pub guest_base: u32,
    /// The size in bytes; must be non-zero.
    pub len: u32,
    /// Whether stores are allowed.
    pub writable: bool,
}

impl WindowSpec {
    /// A writable window.
    pub const fn ram(guest_base: u32, len: u32) -> Self {
        Self {
            guest_base,
            len,
            writable: true,
        }
    }

    /// A read-only window.
    pub const fn rom(guest_base: u32, len: u32) -> Self {
        Self {
            guest_base,
            len,
            writable: false,
        }
    }
}

/// Why a set of windows cannot be planned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutError {
    /// More than [`MAX_WINDOWS`] windows were given.
    TooManyWindows(usize),
    /// Window `index` has length zero.
    EmptyWindow(usize),
    /// Window `index` reaches past `u32::MAX`.
    GuestRangeWraps(usize),
    /// Two windows share guest addresses.
    OverlappingWindows,
}

impl core::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            LayoutError::TooManyWindows(n) => {
                write!(f, "{n} windows given, at most {MAX_WINDOWS} can be inlined")
            }
            LayoutError::EmptyWindow(i) => write!(f, "window {i} is empty"),
            LayoutError::GuestRangeWraps(i) => write!(f, "window {i} wraps the address space"),
            LayoutError::OverlappingWindows => {
                write!(f, "two windows overlap in guest space")
            }
        }
    }
}

impl std::error::Error for LayoutError {}

const fn align_up(value: u32, alignment: u32) -> u32 {
    value.div_ceil(alignment) * alignment
}

fn read_word(memory: &[u8], addr: u32) -> Option<u32> {
    let start = addr as usize;
    let bytes = memory.get(start..start + 4)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn write_word(memory: &mut [u8], addr: u32, value: u32) {
    let start = addr as usize;
    if let Some(slot) = memory.get_mut(start..start + 4) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_layout_is_the_historical_two_page_fixture() {
        let layout = WasmLayout::default();
        assert_eq!(layout.min_pages, 2);
        assert_eq!(layout.max_pages, Some(2));
        assert_eq!(layout.byte_len(), 2 * PAGE_SIZE);
        // The values every pre-existing test was written against.
        assert_eq!(layout.r_addr(0), PAGE_SIZE);
        assert_eq!(layout.pc_slot_addr(), PAGE_SIZE + 256);
        assert_eq!(layout.count_slot_addr(), PAGE_SIZE + 260);
        assert_eq!(layout.status_addr(), PAGE_SIZE + 264);
        assert_eq!(layout.declared().count(), 1);
        let window = layout.declared().next().expect("one window");
        assert_eq!(window.guest_base, 0);
        assert_eq!(window.len, PAGE_SIZE);
        assert!(window.writable);
        // The state area must not collide with the scratch slots the wrapper uses.
        assert!(
            layout.state_offset + std::mem::size_of::<ArmState>() as u32 <= layout.scratch_offset
        );
    }

    #[test]
    fn flat_is_the_default_spelled_differently() {
        assert_eq!(WasmLayout::flat(PAGE_SIZE), WasmLayout::default());
    }

    #[test]
    fn windows_are_packed_page_aligned_and_disjoint_from_the_state() {
        let layout = WasmLayout::plan(&[
            WindowSpec::ram(0x0, 0x1000),
            WindowSpec::rom(0x10_0000, 0x2000),
            WindowSpec::ram(0x20_0000, 0x1_0000),
        ])
        .expect("plans");
        let windows: Vec<WasmWindow> = layout.declared().collect();
        assert_eq!(windows.len(), 3);
        for window in &windows {
            assert_eq!(window.host_offset % PAGE_SIZE, 0);
        }
        assert_eq!(windows[0].host_offset, 0);
        assert_eq!(windows[1].host_offset, PAGE_SIZE);
        assert_eq!(windows[2].host_offset, 2 * PAGE_SIZE);
        // State starts at the next page boundary after the last window.
        assert_eq!(layout.state_offset, 3 * PAGE_SIZE);
        assert!(
            layout.state_offset + std::mem::size_of::<ArmState>() as u32 <= layout.scratch_offset
        );
        assert!(layout.byte_len() >= layout.scratch_offset + SCRATCH_LEN);
    }

    #[test]
    fn overlapping_or_empty_windows_are_refused() {
        assert_eq!(
            WasmLayout::plan(&[WindowSpec::ram(0, 16), WindowSpec::ram(8, 16)]),
            Err(LayoutError::OverlappingWindows)
        );
        assert_eq!(
            WasmLayout::plan(&[WindowSpec::ram(0, 0)]),
            Err(LayoutError::EmptyWindow(0))
        );
        assert_eq!(
            WasmLayout::plan(&[WindowSpec::ram(0xFFFF_F000, 0x2000)]),
            Err(LayoutError::GuestRangeWraps(0))
        );
        let too_many: Vec<WindowSpec> = (0..=MAX_WINDOWS as u32)
            .map(|i| WindowSpec::ram(i * 0x1_0000, 0x1000))
            .collect();
        assert_eq!(
            WasmLayout::plan(&too_many),
            Err(LayoutError::TooManyWindows(MAX_WINDOWS + 1))
        );
    }

    #[test]
    fn coverage_is_inclusive_of_the_last_byte_and_exclusive_of_the_first_outside() {
        let layout = WasmLayout::plan(&[WindowSpec::ram(0x1000, 0x100)]).expect("plans");
        let window = layout.declared().next().unwrap();
        assert!(!window.covers(0x0FFF, 4));
        assert!(window.covers(0x1000, 4));
        // Last word entirely inside.
        assert!(window.covers(0x1000 + 0x100 - 4, 4));
        // One byte past the end.
        assert!(!window.covers(0x1000 + 0x100 - 3, 4));
        // A read-only window never covers a write.
        let rom = WasmLayout::plan(&[WindowSpec::rom(0x1000, 0x100)]).expect("plans");
        assert!(rom.window_covering(0x1000, 4, false).is_some());
        assert!(rom.window_covering(0x1000, 4, true).is_none());
    }

    #[test]
    fn side_exit_record_round_trips() {
        let layout = WasmLayout::default();
        let mut memory = vec![0u8; layout.byte_len() as usize];
        assert_eq!(layout.read_side_exit(&memory), None);
        write_word(&mut memory, layout.status_addr(), STATUS_SIDE_EXIT);
        write_word(&mut memory, layout.exit_pc_addr(), 0x1234);
        write_word(&mut memory, layout.exit_addr_addr(), 0xDEAD_BEEF);
        write_word(
            &mut memory,
            layout.exit_info_addr(),
            exit_info(2, true, false),
        );
        assert_eq!(
            layout.read_side_exit(&memory),
            Some(SideExit {
                pc: 0x1234,
                addr: 0xDEAD_BEEF,
                width: 4,
                write: true,
            })
        );
        layout.clear_side_exit(&mut memory);
        assert_eq!(layout.read_side_exit(&memory), None);
        assert_eq!(exit_width(exit_info(0, false, false)), 1);
        assert_eq!(exit_width(exit_info(1, false, false)), 2);
        assert!(!exit_is_write(exit_info(2, false, true)));
    }
}
