#![cfg(target_arch = "aarch64")]
use rynarmic::memory::{AccessFault, AccessKind, FastWindow, SimpleMemory};
use rynarmic::{Cpsr, Cpu, ExceptionKind, Memory};

struct Ram {
    inner: SimpleMemory,
    window: bool,
    fail: Option<AccessKind>,
    slot: *mut u32,
    last: Option<AccessFault>,
}
impl Ram {
    fn fault(&mut self, addr: u32, kind: AccessKind) -> bool {
        if addr >= 0x2000 && self.fail == Some(kind) {
            assert!(!self.slot.is_null());
            unsafe {
                self.slot.write(1);
            }
            if self.last.is_none() {
                self.last = Some(AccessFault { addr, kind });
            }
            true
        } else {
            false
        }
    }
}
impl Memory for Ram {
    fn read_u8(&mut self, addr: u32) -> u8 {
        if self.fault(addr, AccessKind::Read) {
            0
        } else {
            self.inner.read_u8(addr)
        }
    }
    fn write_u8(&mut self, addr: u32, value: u8) {
        if !self.fault(addr, AccessKind::Write) {
            self.inner.write_u8(addr, value);
        }
    }
    fn fast_window(&self) -> Option<FastWindow> {
        if self.window {
            self.inner.fast_window()
        } else {
            None
        }
    }
    fn set_fault_flag(&mut self, slot: *mut u32) {
        self.slot = slot;
    }
    fn take_fault(&mut self) -> Option<AccessFault> {
        self.last.take()
    }
}
fn machine(reg: u8, byte: bool, window: bool, fail: Option<AccessKind>, jit: bool) -> Cpu<Ram> {
    let mut inner = SimpleMemory::new(0, 0x4000);
    let word = 0xe1010090 | (u32::from(reg) << 12) | u32::from(reg) | (u32::from(byte) << 22);
    inner.write_words(0x1000, &[word, 0xef000123]);
    inner.write_u32(0x2000, 0x89abcdef);
    let mut c = Cpu::new(Ram {
        inner,
        window,
        fail,
        slot: std::ptr::null_mut(),
        last: None,
    });
    c.set_jit_enabled(jit);
    c.state.set_pc(0x1000);
    c.state.r[1] = 0x2000;
    c.state.r[reg as usize] = 0x12345678;
    c.state.cpsr = Cpsr::from_bits(0xb80000d3);
    c
}
#[test]
fn swap_in_place_preserves_original_source_in_windows_and_callbacks() {
    for reg in [0, 2, 7, 13] {
        for byte in [false, true] {
            for window in [false, true] {
                let mut expected = machine(reg, byte, window, None, false);
                let mut actual = machine(reg, byte, window, None, true);
                assert!(matches!(
                    expected.run(2),
                    Err(ExceptionKind::SoftwareInterrupt(0x123))
                ));
                assert!(matches!(
                    actual.run_cached(2),
                    Err(ExceptionKind::SoftwareInterrupt(0x123))
                ));
                assert!(actual.compiled_block_count() > 0);
                assert_eq!(actual.state.r, expected.state.r);
                assert_eq!(actual.state.cpsr, expected.state.cpsr);
                assert!(actual.memory.inner.as_slice() == expected.memory.inner.as_slice());
                assert_eq!(
                    actual.state.r[reg as usize],
                    if byte { 0xef } else { 0x89abcdef }
                );
                assert_eq!(
                    actual.memory.inner.read_u32(0x2000),
                    if byte { 0x89abcd78 } else { 0x12345678 }
                );
            }
        }
    }
}
#[test]
fn failed_swap_does_not_commit_destination_or_successor() {
    for kind in [AccessKind::Read, AccessKind::Write] {
        for byte in [false, true] {
            let mut c = machine(0, byte, false, Some(kind), true);
            assert!(
                matches!(c.run_cached(2), Err(ExceptionKind::AccessFault {addr: 0x2000, kind: k}) if k == kind)
            );
            assert!(c.compiled_block_count() > 0);
            assert_eq!(c.state.pc(), 0x1000);
            assert_eq!(c.state.r[0], 0x12345678);
            assert_eq!(c.state.r[1], 0x2000);
            assert_eq!(c.state.cpsr.bits(), 0xb80000d3);
            assert_eq!(c.memory.inner.read_u32(0x2000), 0x89abcdef);
        }
    }
}
