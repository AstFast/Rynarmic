//! The access-fault channel and resuming after `SVC`: the two seams a host relies on when using Rynarmic as an HLE backend.
//!
//! 1. **Access faults**: when the host's memory implementation cannot serve an address inside `read_*`/`write_*`,
//!    it writes non-zero into the slot given to `Memory::set_fault_flag`, and the CPU must stop **at once** and hand back
//!    an `ExceptionKind::AccessFault`, rather than carrying on with whatever garbage the callback returned.
//! 2. **Resuming after SVC**: after an `SVC` the PC stops at the SVC itself with the state intact, so a host can set registers, push the PC
//!    past it, and run again to carry on — the semantics a runtime built on "every call is one SVC" depends on.
//!    (Continues the previous sentence.)

use rynarmic::{
    Cpu, ExceptionKind,
    backend::X64Options,
    memory::{AccessFault, AccessKind, FastWindow, Memory},
};

const CODE: u32 = 0x1000;
const DATA: u32 = 0x2000;
/// An address deliberately left unmapped (page zero, so that a null pointer faults loudly)
const NOWHERE: u32 = 0x0000_0000;

/// Paged memory: `[CODE, DATA + 0x1000)` is mapped and anything else raises.
struct FaultMemory {
    base: u32,
    data: Vec<u8>,
    slot: Option<*mut u32>,
    last: Option<AccessFault>,
    /// Whether to declare a fast window over `[base, base + len)`.
    window: bool,
}

impl FaultMemory {
    fn new() -> Self {
        Self {
            base: CODE,
            data: vec![0; 0x2000],
            slot: None,
            last: None,
            window: false,
        }
    }

    fn windowed() -> Self {
        Self {
            window: true,
            ..Self::new()
        }
    }

    fn offset(&self, addr: u32) -> Option<usize> {
        let offset = addr.wrapping_sub(self.base) as usize;
        (offset < self.data.len()).then_some(offset)
    }

    fn fail(&mut self, addr: u32, kind: AccessKind) {
        if let Some(slot) = self.slot {
            // SAFETY: the slot is bound by the `Cpu` before execution and points at its `ArmState::fault`,
            // which stays valid until this method returns (the `Cpu` does not move during a callback).
            unsafe { *slot = 1 };
        }
        if self.last.is_none() {
            self.last = Some(AccessFault { addr, kind });
        }
    }
}

impl Memory for FaultMemory {
    fn read_u8(&mut self, addr: u32) -> u8 {
        match self.offset(addr) {
            Some(offset) => self.data[offset],
            None => {
                self.fail(addr, AccessKind::Read);
                0
            }
        }
    }

    fn write_u8(&mut self, addr: u32, value: u8) {
        match self.offset(addr) {
            Some(offset) => self.data[offset] = value,
            None => self.fail(addr, AccessKind::Write),
        }
    }

    fn set_fault_flag(&mut self, slot: *mut u32) {
        self.slot = Some(slot);
    }

    fn take_fault(&mut self) -> Option<AccessFault> {
        self.last.take()
    }

    fn fast_window(&self) -> Option<FastWindow> {
        // Off by default: the other tests here want the callback path. The deferred-push test needs
        // a window to exist, because that is what the backend's span check is a check *of*.
        self.window.then_some(FastWindow {
            ptr: self.data.as_ptr() as *mut u8,
            base: self.base,
            len: self.data.len(),
        })
    }
}

fn cpu_with(words: &[u32]) -> Cpu<FaultMemory> {
    cpu_with_memory(FaultMemory::new(), words)
}

/// The same, on a memory that declares a fast window over its mapped range, so the backend inlines
/// accesses it can prove and falls back for the ones it cannot.
fn windowed_cpu_with(words: &[u32]) -> Cpu<FaultMemory> {
    cpu_with_memory(FaultMemory::windowed(), words)
}

fn cpu_with_memory(mut memory: FaultMemory, words: &[u32]) -> Cpu<FaultMemory> {
    for (i, word) in words.iter().enumerate() {
        let addr = CODE + (i as u32) * 4;
        for (k, byte) in word.to_le_bytes().iter().enumerate() {
            memory.write_u8(addr + k as u32, *byte);
        }
    }
    let mut cpu = Cpu::new(memory);
    cpu.state.set_pc(CODE);
    cpu
}

/// Asserts that this is an access fault and returns `(addr, kind)`.
fn expect_fault(result: Result<impl std::fmt::Debug, ExceptionKind>) -> (u32, AccessKind) {
    match result {
        Err(ExceptionKind::AccessFault { addr, kind }) => (addr, kind),
        other => panic!("expected an AccessFault, got {other:?}"),
    }
}

#[test]
fn call_fusion_does_not_speculatively_fault_before_the_call() {
    use rynarmic::backend::X64Options;

    let mut cpu = cpu_with(&[
        0xEB00_07FE, // bl CODE + 0x2000 (unmapped)
        0xE250_0001, // subs r0, r0, #1
        0x1AFF_FFFC, // bne CODE
        0xEF00_0000, // swi #0
    ]);
    cpu.set_x64_options(X64Options {
        fuse_call_returns: true,
        ..X64Options::default()
    });
    cpu.state.set_reg(0, 1);

    let (executed, result) = cpu.run_cached_counted(1);
    assert!(
        result.is_ok(),
        "budget stops before the callee fetch: {result:?}"
    );
    assert_eq!(executed, 1);
    assert_eq!(cpu.state.pc(), 0x3000);
    assert_eq!(cpu.state.reg(14), CODE + 4);

    let (_, result) = cpu.run_cached_counted(1);
    assert_eq!(expect_fault(result), (0x3000, AccessKind::Fetch));
}

#[test]
fn fallthrough_fusion_reports_the_faulting_part() {
    use rynarmic::backend::X64Options;

    const PART_WORDS: usize = 8;
    const STOP_INDEX: usize = 4 * PART_WORDS + 4;
    let mut program = vec![0; STOP_INDEX + 4];
    for part in 0..4 {
        let i = part * PART_WORDS;
        program[i] = 0xE281_1001; // adds r1, r1, #1
        if part == 0 {
            program[i + 1] = 0xE282_2001; // adds r2, r2, #1
            program[i + 2] = 0xE282_2002; // adds r2, r2, #2
        } else {
            program[i + 1] = 0xE593_2000; // ldr r2, [r3]
            program[i + 2] = 0xE583_1004; // str r1, [r3, #4]
        }
        program[i + 3] = 0xE283_3010; // add r3, r3, #16
        program[i + 4] = 0xE350_0000; // cmp r0, #0
        program[i + 5] = 0x0A00_0000 | ((STOP_INDEX - i - 7) as u32 & 0x00FF_FFFF); // beq stop
        program[i + 6] = 0xE1A0_0000; // nop
        program[i + 7] = 0xE1A0_0000; // nop
    }
    program[4 * PART_WORDS] = 0xEF00_0000;
    program[STOP_INDEX] = 0xEF00_0000;

    for part in 1..4 {
        let r3 = 0x3000 - ((part - 1) * 16) as u32;
        let mut reference = cpu_with(&program);
        reference.state.set_reg(0, 1);
        reference.state.set_reg(3, r3);
        let (_, result) = reference.run_cached_counted(100);
        let expected = expect_fault(result);

        let mut cpu = cpu_with(&program);
        cpu.set_x64_options(X64Options {
            fuse_fallthrough: true,
            ..X64Options::default()
        });
        cpu.state.set_reg(0, 1);
        cpu.state.set_reg(3, r3);
        let (_, result) = cpu.run_cached_counted(100);
        assert_eq!(expect_fault(result), expected, "part {part}");
        assert_eq!(cpu.state.pc(), reference.state.pc(), "part {part}");
    }
}

#[test]
fn jump_through_reports_the_successor_fault_without_speculative_fetch() {
    let program = [
        0xE281_1001, // add r1, r1, #1
        0xEA00_0000, // b successor
        0xEF00_0000, // swi #0
        0xE592_2000, // successor: ldr r2, [r2]
        0xE250_0001, // subs r0, r0, #1
        0x1AFF_FFF8, // bne initial
    ];
    for out_of_line in [false, true] {
        let mut reference = cpu_with(&program);
        reference.state.set_reg(0, 1);
        reference.state.set_reg(2, NOWHERE);
        let expected = expect_fault(reference.run_cached(100));

        let mut fused = cpu_with(&program);
        fused.set_x64_options(X64Options {
            x64_jump_through: true,
            out_of_line_memory_slow: out_of_line,
            ..X64Options::default()
        });
        fused.state.set_reg(0, 1);
        fused.state.set_reg(2, NOWHERE);
        assert_eq!(expect_fault(fused.run_cached(100)), expected);
        assert_eq!(fused.state.pc(), CODE + 3 * 4);
        assert_eq!(fused.state.pc(), reference.state.pc());
        assert_eq!(fused.state.reg(1), reference.state.reg(1));
    }

    let mut cpu = cpu_with(&[0xEA00_07FE]); // b unmapped
    cpu.set_x64_options(X64Options {
        x64_jump_through: true,
        ..X64Options::default()
    });
    let (executed, result) = cpu.run_cached_counted(1);
    assert!(
        result.is_ok(),
        "speculative fetch surfaced early: {result:?}"
    );
    assert_eq!(executed, 1);
    assert_eq!(cpu.state.pc(), 0x3000);
    assert_eq!(
        expect_fault(cpu.run_cached_counted(1).1),
        (0x3000, AccessKind::Fetch)
    );
}

#[test]
fn fused_call_reports_a_fault_inside_the_callee() {
    use rynarmic::backend::X64Options;

    let mut program = vec![0; 20];
    program[0] = 0xEB00_000E; // bl CODE + 0x40
    program[1] = 0xE250_0001; // subs r0, r0, #1
    program[2] = 0x1AFF_FFFC; // bne CODE
    program[3] = 0xEF00_0000; // swi #0
    program[16] = 0xE591_0000; // ldr r0, [r1]
    program[17] = 0xE12F_FF1E; // bx lr

    let mut reference = cpu_with(&program);
    reference.state.set_reg(0, 1);
    let expected = expect_fault(reference.run_cached(100));

    let mut fused = cpu_with(&program);
    fused.set_x64_options(X64Options {
        fuse_call_returns: true,
        ..X64Options::default()
    });
    fused.state.set_reg(0, 1);
    assert_eq!(expect_fault(fused.run_cached(100)), expected);
    assert_eq!(fused.state.pc(), reference.state.pc());
    assert_eq!(fused.state.reg(14), reference.state.reg(14));
}

#[test]
fn fused_call_reports_a_fault_in_the_fallthrough_continuation() {
    use rynarmic::backend::X64Options;

    let mut program = vec![0; 20];
    program[0] = 0xEB00_000E; // bl CODE + 0x40
    program[1] = 0xE250_0001; // subs r0, r0, #1
    program[2] = 0x0A00_0004; // beq exit
    program[3] = 0xE591_2000; // ldr r2, [r1]
    program[4] = 0xEAFF_FFFA; // b CODE
    program[8] = 0xEF00_0000; // swi #0
    program[16] = 0xE1A0_0000; // mov r0, r0
    program[17] = 0xE12F_FF1E; // bx lr

    let mut reference = cpu_with(&program);
    reference.state.set_reg(0, 2);
    reference.state.set_reg(1, NOWHERE);
    let expected = expect_fault(reference.run_cached(100));

    let mut fused = cpu_with(&program);
    fused.set_x64_options(X64Options {
        fuse_call_returns: true,
        ..X64Options::default()
    });
    fused.state.set_reg(0, 2);
    fused.state.set_reg(1, NOWHERE);
    assert_eq!(expect_fault(fused.run_cached(100)), expected);
    assert_eq!(fused.state.pc(), CODE + 3 * 4);
    assert_eq!(fused.state.pc(), reference.state.pc());
    assert_eq!(fused.state.reg(14), reference.state.reg(14));
}

/// A read of an unmapped address: the single-step path must stop exactly at that instruction.
#[test]
fn read_fault_interpreter_stops_at_the_instruction() {
    // ldr r0, [r1] -- r1 points at an unmapped page
    let mut cpu = cpu_with(&[0xE591_0000]);
    cpu.state.set_reg(1, NOWHERE);

    let (addr, kind) = expect_fault(cpu.step());
    assert_eq!(addr, NOWHERE);
    assert_eq!(kind, AccessKind::Read);
    assert_eq!(cpu.state.pc(), CODE, "PC stops at the failing instruction");
    assert_eq!(cpu.state.reg(0), 0, "a failed read must not write r0");
}

#[cfg(target_arch = "aarch64")]
#[test]
fn thumb_native_fault_reports_the_memory_instruction_after_a_prefix() {
    // movs r2,#7; ldr r0,[r1,#12]; adds r2,#1; b .
    let mut cpu = cpu_with(&[0x68c8_2207, 0xe7fe_3201]);
    cpu.state.cpsr.set_t(true);
    cpu.state.set_reg(1, 0);
    cpu.set_jit_enabled(true);
    let (addr, kind) = expect_fault(cpu.run_cached(8));
    assert_eq!(addr, 12);
    assert_eq!(kind, AccessKind::Read);
    assert_eq!(cpu.state.pc(), CODE + 2);
    assert_eq!(cpu.state.reg(2), 7);
    assert!(cpu.compiled_block_count() > 0);
}

/// A write to an unmapped address: the JIT path must stop too, rather than dropping the write and carrying on.
#[test]
fn write_fault_stops_the_jit_block() {
    // mov r0, #1 ; str r0, [r1] ; add r2, r2, #1
    let mut cpu = cpu_with(&[0xE3A0_0001, 0xE581_0000, 0xE282_2001]);
    cpu.state.set_reg(1, NOWHERE);
    cpu.state.set_reg(2, 0);
    cpu.set_x64_options(X64Options {
        out_of_line_memory_slow: true,
        ..X64Options::default()
    });

    let (addr, kind) = expect_fault(cpu.run_cached(8));
    assert_eq!(addr, NOWHERE);
    assert_eq!(kind, AccessKind::Write);
    assert_eq!(
        cpu.state.reg(2),
        0,
        "no instruction after the fault may execute"
    );
    assert_eq!(
        cpu.state.pc(),
        if cfg!(target_arch = "aarch64") {
            CODE + 4
        } else {
            CODE
        },
        "AArch64 uses the instruction mapping; other backends retain the block-start PC"
    );
}

#[test]
fn deferred_push_faults_at_the_push() {
    // `LIST_FUSE_STORES` moves this push's stores to the block's exit. When the stack page cannot be
    // written, that must not move the *fault*: the interpreter stops at the `push` with `sp` moved
    // by the writeback, and the instructions behind it (`subs` here) never run.
    // The stack ring's shape (`push {…}` / `pop {…}` / `subs` / `bne`), which is where the stores
    // are deferred: three elements, because that is where the backend's span check becomes
    // affordable (`LISTS_MIN`) -- the deferral rides on it.
    let program = [
        0xE92D_0070, // 0x1000: push {r4, r5, r6}
        0xE8BD_0070, // 0x1004: pop  {r4, r5, r6}
        0xE250_0001, // 0x1008: subs r0, r0, #1
        0x1AFF_FFFB, // 0x100C: bne 0x1000
        0xEAFF_FFFE, // 0x1010: b .
    ];
    // A window has to exist for the backend to have anything to prove: with one, a frame below
    // `sp = 0` is outside it, so the push's stores must take the callback path after all.
    let mut jit = windowed_cpu_with(&program);
    let mut stepped = windowed_cpu_with(&program);
    for cpu in [&mut jit, &mut stepped] {
        cpu.state.set_reg(13, NOWHERE);
        cpu.state.set_reg(0, 1);
    }

    // The reference: one instruction, the fault at the first element the push would write.
    let (addr, kind) = expect_fault(stepped.step());
    assert_eq!((addr, kind), (NOWHERE.wrapping_sub(12), AccessKind::Write));

    let (jit_addr, jit_kind) = expect_fault(jit.run_cached(16));
    assert_eq!((jit_addr, jit_kind), (addr, kind));
    assert_eq!(
        jit.state.pc(),
        stepped.state.pc(),
        "the fault is reported at the push, not at the block's exit"
    );
    assert_eq!(
        jit.state.reg(0),
        stepped.state.reg(0),
        "no instruction after the push may run"
    );
    // The full state, `sp` included, is the aarch64 path's claim: it finishes the `STM` the way the
    // interpreter does, writeback and all, before reporting the fault. The x64 backend leaves a
    // faulting write before its writeback, for every store and not just this one, and that is older
    // than this test.
    #[cfg(target_arch = "aarch64")]
    {
        assert_eq!(jit.state.r, stepped.state.r, "registers, `sp` included");
        assert_eq!(jit.state.cpsr.bits(), stepped.state.cpsr.bits(), "flags");
    }
}

#[test]
fn scaled_u32_addresses_keep_read_and_write_faults() {
    for (instruction, kind) in [
        (0xE791_0102, AccessKind::Read),
        (0xE781_0102, AccessKind::Write),
    ] {
        for out_of_line in [false, true] {
            let program = [instruction, 0xE282_2001];
            let mut reference = cpu_with(&program);
            reference.set_jit_enabled(false);
            reference.state.set_reg(0, 0xCAFE_BABE);
            reference.state.set_reg(1, 0xFFFF_F000);
            reference.state.set_reg(2, 0x400);
            let expected = expect_fault(reference.step());

            let mut jit = cpu_with(&program);
            jit.set_x64_options(X64Options {
                x64_scaled_u32_address: true,
                out_of_line_memory_slow: out_of_line,
                ..X64Options::default()
            });
            jit.state.set_reg(0, 0xCAFE_BABE);
            jit.state.set_reg(1, 0xFFFF_F000);
            jit.state.set_reg(2, 0x400);
            assert_eq!(expect_fault(jit.run_cached(8)), expected);
            assert_eq!(expected, (0, kind));
            assert_eq!(jit.state.pc(), CODE);
            assert_eq!(jit.state.reg(1), reference.state.reg(1));
            assert_eq!(jit.state.reg(2), reference.state.reg(2));
            assert_eq!(
                jit.state.reg(3),
                0,
                "no instruction after the fault may execute"
            );
            assert!(jit.compiled_block_count() > 0);
        }
    }
}

#[test]
fn out_of_line_slow_path_reports_read_fault() {
    let mut cpu = cpu_with(&[0xE591_0000, 0xE282_2001]);
    cpu.state.set_reg(0, 0x1234);
    cpu.state.set_reg(1, NOWHERE);
    cpu.state.set_reg(2, 0);
    cpu.set_x64_options(X64Options {
        out_of_line_memory_slow: true,
        ..X64Options::default()
    });
    let (addr, kind) = expect_fault(cpu.run_cached(8));
    assert_eq!(addr, NOWHERE);
    assert_eq!(kind, AccessKind::Read);
    assert_eq!(cpu.state.reg(0), 0x1234);
    assert_eq!(cpu.state.reg(2), 0);
    assert_eq!(cpu.state.pc(), CODE);
}

/// The fast path (already mapped) is unaffected: the fault slot stays 0 and behaviour matches having no channel at all.
#[test]
fn mapped_accesses_do_not_raise() {
    let mut cpu = cpu_with(&[0xE591_0000, 0xE282_2001, 0xEAFF_FFFE]);
    cpu.state.set_reg(1, DATA);
    cpu.state.set_reg(2, 0);
    cpu.memory.data[(DATA - CODE) as usize] = 0xAB;

    let executed = cpu.run_cached(8).unwrap();
    assert!(
        executed >= 2,
        "at least two instructions run (the `b .` spin afterwards eats the rest of the budget)"
    );
    assert_eq!(cpu.state.reg(0), 0xAB);
    assert_eq!(cpu.state.reg(2), 1);
    assert_eq!(cpu.state.fault, 0);
}

/// A fetch of an unmapped address: `AccessKind::Fetch`, with the PC pointing at the address that could not be read.
#[test]
fn fetch_fault_is_reported_as_fetch() {
    // b to an unmapped address
    let mut cpu = cpu_with(&[0xEA00_0000 | 0x1000]); // b +0x4000 → 0x5008
    let (addr, kind) = expect_fault(cpu.run_cached(4));
    assert_eq!(kind, AccessKind::Fetch);
    assert!(addr != 0, "the fetch address has to be reported");
}

/// Resuming after `SVC`: the PC stops at the SVC, a host may rewrite registers and memory, and running on carries forward.
#[test]
fn svc_yields_and_resumes() {
    // mov r0, #1 ; svc #0x123 ; add r0, r0, #41
    let mut cpu = cpu_with(&[0xE3A0_0001, 0xEF00_0123, 0xE280_0029, 0xEAFF_FFFE]);

    match cpu.run_cached(8) {
        Err(ExceptionKind::SoftwareInterrupt(imm)) => assert_eq!(imm, 0x123),
        other => panic!("expected SoftwareInterrupt(0x123), got {other:?}"),
    }
    assert_eq!(cpu.state.pc(), CODE + 4, "PC stops at the SVC itself");
    assert_eq!(
        cpu.state.reg(0),
        1,
        "the instruction before the SVC has taken effect"
    );

    // The host services the call: put the answer in r0 and push the PC past the SVC
    cpu.state.set_reg(0, 7);
    cpu.state.set_pc(CODE + 8);

    cpu.run_cached(4)
        .expect("execution should continue after resuming");
    assert_eq!(
        cpu.state.reg(0),
        7 + 41,
        "later instructions use the value the host returned"
    );
    assert!(cpu.state.pc() > CODE + 8, "the add has been passed");
}

/// The SVC's block has to really compile to machine code, with the exception carried back to the driver through `pending_exception`.
/// This verifies that SVCs go through the JIT: without a compiled block the test proves nothing.
#[test]
fn svc_block_is_compiled_and_reports_the_exception() {
    // mov r0, #1 ; svc #0x123 ; add r0, r0, #41 ; b .
    let mut cpu = cpu_with(&[0xE3A0_0001, 0xEF00_0123, 0xE280_0029, 0xEAFF_FFFE]);

    match cpu.run_cached(8) {
        Err(ExceptionKind::SoftwareInterrupt(imm)) => assert_eq!(imm, 0x123),
        other => panic!("expected SoftwareInterrupt(0x123), got {other:?}"),
    }
    assert!(
        cpu.compiled_block_count() > 0,
        "the SVC block has to be really compiled, or this test has no witness"
    );
    assert_eq!(cpu.state.pc(), CODE + 4, "PC stops at the SVC itself");
    assert_eq!(
        cpu.state.reg(0),
        1,
        "the instruction before the SVC has taken effect"
    );
    assert_eq!(
        cpu.state.pending_exception, 0,
        "the driver clears it on reading"
    );

    // The host services the call, pushes the PC past it, and execution continues
    cpu.state.set_pc(CODE + 8);
    cpu.run_cached(4)
        .expect("execution should continue after resuming");
    assert!(cpu.state.pc() > CODE + 8, "the SVC has been passed");
}

/// BKPT also goes through the JIT, with bit 30 of the marker telling a breakpoint from an SVC.
#[test]
fn bkpt_block_reports_the_breakpoint() {
    // bkpt #7 ; b .
    let mut cpu = cpu_with(&[0xE120_0077, 0xEAFF_FFFE]);
    match cpu.run_cached(4) {
        Err(ExceptionKind::Breakpoint(imm)) => assert_eq!(imm, 7),
        other => panic!("expected Breakpoint(7), got {other:?}"),
    }
    assert!(
        cpu.compiled_block_count() > 0,
        "the BKPT block has to be really compiled"
    );
    assert_eq!(cpu.state.pc(), CODE, "PC stops at the BKPT itself");
}

/// The same through the interpreter: `run` must stop at the SVC too, and resume.
#[test]
fn svc_resumes_on_the_interpreter_too() {
    let mut cpu = cpu_with(&[0xE3A0_0001, 0xEF00_0007, 0xE280_0029]);
    match cpu.run(8) {
        Err(ExceptionKind::SoftwareInterrupt(imm)) => assert_eq!(imm, 7),
        other => panic!("expected SoftwareInterrupt(7), got {other:?}"),
    }
    assert_eq!(cpu.state.pc(), CODE + 4);

    cpu.state.set_reg(0, 100);
    cpu.state.set_pc(CODE + 8);
    cpu.run(4).unwrap();
    assert_eq!(cpu.state.reg(0), 141);
}
