#![cfg(target_arch = "aarch64")]
use rynarmic::memory::{AccessFault, AccessKind};
use rynarmic::{Cpsr, Cpu, ExceptionKind, Memory};

#[derive(Clone)]
struct Ram {
    bytes: Vec<u8>,
    calls: Vec<u32>,
    fault_at: Option<u32>,
    fault: *mut u32,
    last: Option<AccessFault>,
}
impl Ram {
    fn access(&mut self, addr: u32, kind: AccessKind) -> bool {
        if addr < 0x2000 {
            return true;
        }
        self.calls.push(addr);
        if self.fault_at == Some(addr) {
            assert!(!self.fault.is_null());
            unsafe {
                self.fault.write(1);
            }
            self.last = Some(AccessFault { addr, kind });
            return false;
        }
        true
    }
}
impl Memory for Ram {
    fn read_u8(&mut self, addr: u32) -> u8 {
        self.bytes[addr as usize]
    }
    fn write_u8(&mut self, addr: u32, v: u8) {
        self.bytes[addr as usize] = v;
    }
    fn read_u32(&mut self, addr: u32) -> u32 {
        if !self.access(addr, AccessKind::Read) {
            return 0xdeadbeef;
        }
        u32::from_le_bytes(
            self.bytes[addr as usize..addr as usize + 4]
                .try_into()
                .unwrap(),
        )
    }
    fn write_u32(&mut self, addr: u32, value: u32) {
        if self.access(addr, AccessKind::Write) {
            self.bytes[addr as usize..addr as usize + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    fn set_fault_flag(&mut self, slot: *mut u32) {
        self.fault = slot;
    }
    fn take_fault(&mut self) -> Option<AccessFault> {
        self.last.take()
    }
}
fn cpu(instruction: u32, base: u32, jit: bool) -> Cpu<Ram> {
    let mut bytes = vec![0; 0x4000];
    for addr in (0x2000..0x3000).step_by(4) {
        bytes[addr..addr + 4].copy_from_slice(&(addr as u32 ^ 0x13572468).to_le_bytes());
    }
    bytes[0x1000..0x1004].copy_from_slice(&instruction.to_le_bytes());
    bytes[0x1004..0x1008].copy_from_slice(&0xef000123u32.to_le_bytes());
    let mut c = Cpu::new(Ram {
        bytes,
        calls: vec![],
        fault_at: None,
        fault: std::ptr::null_mut(),
        last: None,
    });
    c.set_jit_enabled(jit);
    for r in 0..15 {
        c.state.r[r] = 0x76540000 + r as u32;
    }
    c.state.r[8] = base;
    c.state.set_pc(0x1000);
    c.state.cpsr = Cpsr::from_bits(0xb0000013);
    c
}
#[test]
fn callback_lists_preserve_order_registers_memory_and_writeback() {
    for mask in [0x0007, 0x00ef, 0x00ff, 0x60ef] {
        for add in [false, true] {
            for pre in [false, true] {
                for writeback in [false, true] {
                    for load in [false, true] {
                        let insn = 0xe8080000
                            | (u32::from(pre) << 24)
                            | (u32::from(add) << 23)
                            | (u32::from(writeback) << 21)
                            | (u32::from(load) << 20)
                            | mask;
                        let mut expected = cpu(insn, 0x2400, false);
                        let mut actual = cpu(insn, 0x2400, true);
                        assert!(matches!(
                            expected.run(2),
                            Err(ExceptionKind::SoftwareInterrupt(0x123))
                        ));
                        assert!(matches!(
                            actual.run_cached(2),
                            Err(ExceptionKind::SoftwareInterrupt(0x123))
                        ));
                        assert!(actual.compiled_block_count() > 0);
                        assert_eq!(actual.state.r, expected.state.r, "insn={insn:#x}");
                        assert_eq!(actual.state.cpsr, expected.state.cpsr);
                        assert_eq!(actual.memory.bytes, expected.memory.bytes);
                        assert_eq!(actual.memory.calls, expected.memory.calls);
                    }
                }
            }
        }
    }
}
#[test]
fn callback_lists_stop_at_each_fault_without_failed_load_or_writeback() {
    for load in [false, true] {
        for failed in 0..8 {
            // STMIA/LDMIA r8!, {r0-r7}; the first failing word must end the list.
            let mut c = cpu(0xe8a800ff | (u32::from(load) << 20), 0x2000, true);
            c.memory.fault_at = Some(0x2000 + failed * 4);
            let before = c.state.r;
            let memory_before = c.memory.bytes.clone();
            assert!(matches!(
                c.run_cached(2),
                Err(ExceptionKind::AccessFault { .. })
            ));
            assert!(c.compiled_block_count() > 0);
            assert_eq!(c.state.pc(), 0x1000);
            assert_eq!(c.state.r[8], before[8]);
            assert_eq!(c.state.cpsr.bits(), 0xb0000013);
            assert_eq!(
                c.memory.calls,
                (0..=failed).map(|i| 0x2000 + i * 4).collect::<Vec<_>>()
            );
            for i in 0..8 {
                let addr = 0x2000 + i * 4;
                let start = addr as usize;
                let original =
                    u32::from_le_bytes(memory_before[start..start + 4].try_into().unwrap());
                assert_eq!(
                    c.state.r[i as usize],
                    if load && i < failed {
                        original
                    } else {
                        before[i as usize]
                    }
                );
                let word = u32::from_le_bytes(c.memory.bytes[start..start + 4].try_into().unwrap());
                assert_eq!(
                    word,
                    if !load && i < failed {
                        before[i as usize]
                    } else {
                        original
                    }
                );
            }
        }
    }
}
