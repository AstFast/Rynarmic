//! The same `BasicBlock` through the interpreter and through the wasm backend
//! must leave identical state.
//!
//! Blocks are built directly from IR here (no decoder involved), so a failure
//! points at one instruction shape rather than at a whole program. The kernel
//! cases then run the hand-assembled programs from `support/kernels.rs` block by
//! block on both paths.

#![cfg(feature = "wasm-backend")]

use std::collections::HashMap;
use std::mem::size_of;

use rynarmic::Memory;
use rynarmic::backend::wasm::{
    BatchOptions, STATE_BASE, budget_addr, compile_batch, compile_batch_inline,
    compile_batch_inline_sustained, compile_block, compile_repeat_wrapper,
    compile_sustained_wrapper, cpsr_addr, fault_addr, r_addr,
};
use rynarmic::block::{self, BasicBlock, EntryFlags, Translation};
use rynarmic::executor::{Executor, Flow};
use rynarmic::ir::{Address, AluOp, IrOp, MemSize, ShiftType, Shifter, Value};
use rynarmic::state::{ArmState, Cpsr};
use wasmi::{Engine, Linker, Memory as WasmMemory, MemoryType, Module, Store};
use wasmparser::{Validator, WasmFeatures};

#[path = "support/kernels.rs"]
mod kernels;

struct Flat(Vec<u8>);

impl Flat {
    fn new() -> Self {
        Flat(vec![0; rynarmic::backend::wasm::RAM_SIZE as usize])
    }

    fn load_program(&mut self, program: &[u32], at: u32) {
        for (i, word) in program.iter().enumerate() {
            let addr = at as usize + 4 * i;
            self.0[addr..addr + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

impl Memory for Flat {
    fn read_u8(&mut self, addr: u32) -> u8 {
        self.0.get(addr as usize).copied().unwrap_or(0)
    }

    fn write_u8(&mut self, addr: u32, value: u8) {
        if let Some(slot) = self.0.get_mut(addr as usize) {
            *slot = value;
        }
    }
}

fn block(start_pc: u32, ops: Vec<IrOp>, next_pc: u32) -> BasicBlock {
    let n = ops.len();
    BasicBlock {
        start_pc,
        next_pc,
        terminal_pc: start_pc,
        instruction_count: 1,
        ops,
        // A fixture block is one synthetic instruction, so every operation belongs to it.
        op_pc: vec![start_pc; n],
        has_cond: false,
        entry_flags: EntryFlags::NoAccess,
        flag_live_at: vec![true; n + 1],
        flag_live_mask_at: vec![0xFF; n + 1],
    }
}

/// Runs the block through the interpreter.
fn run_interpreter(b: &BasicBlock, state: &mut ArmState, mem: &mut Flat) -> u32 {
    let flow = if b.has_cond {
        Executor::new(state, mem).execute_guarded(&b.ops)
    } else {
        Executor::new(state, mem).execute(&b.ops)
    };
    match flow {
        Flow::Next => b.next_pc,
        Flow::Branch(target) => target,
        Flow::Exchange(target) => {
            let t = (target & 1) << 5;
            state.cpsr = Cpsr::from_bits((state.cpsr.bits() & !Cpsr::T) | t);
            target & !1
        }
        Flow::Exception(kind) => panic!("unexpected exception {kind:?}"),
    }
}

struct Wasm {
    store: Store<()>,
    memory: WasmMemory,
    engine: Engine,
    modules: HashMap<u32, Module>,
}

impl Wasm {
    fn new(mem: &Flat, state: &ArmState) -> Self {
        let engine = Engine::default();
        let mut store = Store::new(&engine, ());
        let memory = WasmMemory::new(&mut store, MemoryType::new(2, Some(2)).expect("type"))
            .expect("memory");
        let data = memory.data_mut(&mut store);
        data[..mem.0.len()].copy_from_slice(&mem.0);
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (state as *const ArmState) as *const u8,
                size_of::<ArmState>(),
            )
        };
        data[STATE_BASE as usize..STATE_BASE as usize + bytes.len()].copy_from_slice(bytes);
        Wasm {
            store,
            memory,
            engine,
            modules: HashMap::new(),
        }
    }

    fn run_block(&mut self, b: &BasicBlock) -> i32 {
        if !self.modules.contains_key(&b.start_pc) {
            let code = compile_block(b).expect("block should compile");
            let module = Module::new(&self.engine, &code[..]).expect("module validates");
            self.modules.insert(b.start_pc, module);
        }
        let module = self.modules.get(&b.start_pc).expect("cached");
        let mut linker = Linker::new(&self.engine);
        linker.define("env", "memory", self.memory).expect("define");
        let instance = linker
            .instantiate(&mut self.store, module)
            .expect("instantiate")
            .start(&mut self.store)
            .expect("start");
        let run = instance
            .get_typed_func::<(), i32>(&self.store, "run")
            .expect("export");
        run.call(&mut self.store, ()).expect("run")
    }

    fn state(&mut self) -> ArmState {
        let data = self.memory.data(&self.store);
        let mut state = ArmState::default();
        unsafe {
            let dst = &mut state as *mut ArmState as *mut u8;
            std::ptr::copy_nonoverlapping(
                data[STATE_BASE as usize..].as_ptr(),
                dst,
                size_of::<ArmState>(),
            );
        }
        state
    }

    fn ram(&mut self) -> Vec<u8> {
        self.memory.data(&self.store)[..rynarmic::backend::wasm::RAM_SIZE as usize].to_vec()
    }
}

fn reg_dump(r: [u32; 16]) -> String {
    (0..16)
        .map(|i| format!("r{i}={:#010x}", r[i]))
        .collect::<Vec<_>>()
        .join(" ")
}

fn flags_text(c: Cpsr) -> String {
    format!(
        "N{}Z{}C{}V{}",
        c.bits() >> 31 & 1,
        c.bits() >> 30 & 1,
        c.bits() >> 29 & 1,
        c.bits() >> 28 & 1
    )
}

/// Runs one block on both paths and asserts identical registers, CPSR and RAM.
fn assert_same(b: &BasicBlock, initial: &ArmState) {
    let mut mem_i = Flat::new();
    let mut mem_w = Flat::new();
    let mut si = initial.clone();
    let mut sw = initial.clone();

    let pc_i = run_interpreter(b, &mut si, &mut mem_i);
    let mut w = Wasm::new(&mem_w, initial);
    let pc_w = w.run_block(b);
    let sw_after = w.state();
    mem_w.0 = w.ram();

    assert_eq!(
        pc_i,
        pc_w as u32,
        "PC differs for block {:#x}: interp {pc_i:#x}, wasm {pc_w:#x}\ninterp {}\nwasm   {}",
        b.start_pc,
        reg_dump(si.r),
        reg_dump(sw_after.r)
    );
    assert_eq!(
        si.r,
        sw_after.r,
        "registers differ for block {:#x}\ninterp {}\nwasm   {}\nflags interp {} wasm {}",
        b.start_pc,
        reg_dump(si.r),
        reg_dump(sw_after.r),
        flags_text(si.cpsr),
        flags_text(sw_after.cpsr)
    );
    assert_eq!(
        si.cpsr.bits(),
        sw_after.cpsr.bits(),
        "CPSR differs for block {:#x}: interp {} wasm {}",
        b.start_pc,
        flags_text(si.cpsr),
        flags_text(sw_after.cpsr)
    );
    assert_eq!(mem_i.0, mem_w.0, "RAM differs for block {:#x}", b.start_pc);
    sw = sw_after;
    let _ = (&mut sw, &mut mem_w);
}

const VALUES: [u32; 10] = [
    0,
    1,
    2,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFF,
    0x8000_0001,
    0x0F0F_0F0F,
    0x1234_5678,
    0xDEAD_BEEF,
];

fn alu_ops() -> Vec<AluOp> {
    use AluOp::*;
    vec![
        And, Eor, Sub, Rsb, Add, Adc, Sbc, Rsc, Tst, Teq, Cmp, Cmn, Orr, Mov, Bic, Mvn,
    ]
}

#[test]
fn alu_flags_match_interpreter() {
    // Every opcode × 10 operand values × 10 × 2 carry states, compared bit for bit.
    for op in alu_ops() {
        for &x in &VALUES {
            for &y in &VALUES {
                for carry in [false, true] {
                    let ops = vec![
                        IrOp::Alu {
                            op,
                            dst: Some(0),
                            a: Value::Reg(1),
                            b: if matches!(op, AluOp::Mov | AluOp::Mvn) {
                                None
                            } else {
                                Some(Value::Reg(2))
                            },
                            set_flags: true,
                        },
                        IrOp::Jump {
                            target: Value::Imm(0x40),
                        },
                    ];
                    let b = block(0x100, ops, 0x108);
                    let mut initial = ArmState::default();
                    initial.r[1] = x;
                    initial.r[2] = y;
                    initial.cpsr = Cpsr::from_bits(Cpsr::Z | if carry { Cpsr::C } else { 0 });
                    // Name the failing combination instead of leaving the caller to
                    // hunt for it: this matrix is 3200 cases.
                    let case = format!("{op:?} x={x:#010x} y={y:#010x} carry={carry}");
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        assert_same(&b, &initial)
                    }))
                    .is_err()
                    {
                        panic!("ALU case failed: {case}");
                    }
                }
            }
        }
    }
}

#[test]
fn shifts_match_interpreter() {
    for shift in [
        ShiftType::Lsl,
        ShiftType::Lsr,
        ShiftType::Asr,
        ShiftType::Ror,
        ShiftType::Rrx,
    ] {
        for amount in 0..=32u8 {
            for &x in &VALUES {
                for carry in [false, true] {
                    let ops = vec![
                        IrOp::Alu {
                            op: AluOp::Mov,
                            dst: Some(0),
                            a: Value::Shifted {
                                reg: 1,
                                shift,
                                by: Shifter::Imm(amount),
                            },
                            b: None,
                            set_flags: true,
                        },
                        IrOp::Jump {
                            target: Value::Imm(0x40),
                        },
                    ];
                    let b = block(0x100, ops, 0x108);
                    let mut initial = ArmState::default();
                    initial.r[1] = x;
                    initial.cpsr = Cpsr::from_bits(if carry { Cpsr::C } else { 0 });
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        assert_same(&b, &initial)
                    }));
                    if outcome.is_err() {
                        panic!("shift {shift:?} amount {amount} x={x:#010x} carry {carry} failed");
                    }
                }
            }
        }
    }
}

#[test]
fn loads_and_stores_match_interpreter() {
    // LDR/STR of every width, pre- and post-indexed, with writeback.
    for size in [MemSize::U8, MemSize::U16, MemSize::U32] {
        for pre_index in [true, false] {
            for offset in [0u32, 4, 0x100] {
                for signed in [false, true] {
                    if size == MemSize::U32 && signed {
                        continue;
                    }
                    let address = Address::Register {
                        base: 1,
                        offset: Value::Imm(offset),
                        add: true,
                    };
                    let ops = vec![
                        IrOp::Store {
                            src: 2,
                            address,
                            size,
                            pre_index,
                            writeback: true,
                        },
                        IrOp::Load {
                            dst: 3,
                            address: Address::Register {
                                base: 1,
                                offset: Value::Imm(offset),
                                add: true,
                            },
                            size,
                            signed,
                            pre_index,
                            writeback: true,
                        },
                        IrOp::Jump {
                            target: Value::Imm(0x40),
                        },
                    ];
                    let b = block(0x100, ops, 0x108);
                    let mut initial = ArmState::default();
                    initial.r[1] = 0x2000;
                    initial.r[2] = 0x89AB_CDEF;
                    assert_same(&b, &initial);
                }
            }
        }
    }
}

#[test]
fn multiple_loads_and_stores_match_interpreter() {
    let stored = (1 << 2) | (1 << 3) | (1 << 4);
    let loaded = (1 << 6) | (1 << 7) | (1 << 8);
    for add in [false, true] {
        for pre_index in [false, true] {
            for writeback in [false, true] {
                let ops = vec![
                    IrOp::StoreMultiple {
                        base: 1,
                        regs: stored,
                        add,
                        pre_index,
                        writeback,
                    },
                    IrOp::LoadMultiple {
                        base: 5,
                        regs: loaded,
                        add,
                        pre_index,
                        writeback,
                    },
                    IrOp::Jump {
                        target: Value::Imm(0x40),
                    },
                ];
                let b = block(0x100, ops, 0x108);
                let mut initial = ArmState::default();
                initial.r[1] = 0x2000;
                initial.r[5] = 0x2000;
                initial.r[2] = 0x1111_1111;
                initial.r[3] = 0x2222_2222;
                initial.r[4] = 0x3333_3333;
                initial.r[6] = 0xAAAA_AAAA;
                initial.r[7] = 0xBBBB_BBBB;
                initial.r[8] = 0xCCCC_CCCC;
                assert_same(&b, &initial);
            }
        }
    }
}

#[test]
fn multiple_load_to_pc_matches_interpreter() {
    let b = block(
        0x100,
        vec![
            IrOp::StoreMultiple {
                base: 1,
                regs: (1 << 2) | (1 << 3),
                add: true,
                pre_index: false,
                writeback: false,
            },
            IrOp::LoadMultiple {
                base: 1,
                regs: (1 << 4) | (1 << 15),
                add: true,
                pre_index: false,
                writeback: false,
            },
            IrOp::JumpExchange {
                target: Value::Reg(15),
            },
        ],
        0x108,
    );
    let mut initial = ArmState::default();
    initial.r[1] = 0x2000;
    initial.r[2] = 0x1234_5678;
    initial.r[3] = 0x40;
    assert_same(&b, &initial);
}

#[test]
fn multiple_transfer_fault_preserves_completed_prefix() {
    let ram_size = rynarmic::backend::wasm::RAM_SIZE;
    let mut mem = Flat::new();
    mem.write_u32(ram_size - 4, 0xCAFE_BABE);

    let load = block(
        0x100,
        vec![
            IrOp::LoadMultiple {
                base: 1,
                regs: (1 << 2) | (1 << 3) | (1 << 4),
                add: true,
                pre_index: false,
                writeback: true,
            },
            IrOp::Jump {
                target: Value::Imm(0x40),
            },
        ],
        0x108,
    );
    let mut initial = ArmState::default();
    initial.r[1] = ram_size - 4;
    initial.r[2] = 0x2222_2222;
    initial.r[3] = 0x3333_3333;
    initial.r[4] = 0x4444_4444;
    let mut wasm = Wasm::new(&mem, &initial);
    assert_eq!(wasm.run_block(&load), load.start_pc as i32);
    let state = wasm.state();
    assert_eq!(state.fault, 1);
    assert_eq!(state.r[1], ram_size - 4);
    assert_eq!(state.r[2], 0xCAFE_BABE);
    assert_eq!(state.r[3], 0x3333_3333);
    assert_eq!(state.r[4], 0x4444_4444);

    let store = block(
        0x100,
        vec![
            IrOp::StoreMultiple {
                base: 1,
                regs: (1 << 2) | (1 << 3),
                add: true,
                pre_index: false,
                writeback: true,
            },
            IrOp::Jump {
                target: Value::Imm(0x40),
            },
        ],
        0x108,
    );
    initial.r[1] = ram_size - 4;
    initial.r[2] = 0x5555_5555;
    initial.r[3] = 0x6666_6666;
    let mut wasm = Wasm::new(&mem, &initial);
    assert_eq!(wasm.run_block(&store), store.start_pc as i32);
    let state = wasm.state();
    assert_eq!(state.fault, 1);
    assert_eq!(state.r[1], ram_size - 4);
    assert_eq!(
        wasm.ram()[ram_size as usize - 4..ram_size as usize],
        0x5555_5555u32.to_le_bytes()
    );
}

#[test]
fn native_wasm_div_replaces_nonzero_calls_and_falls_back_on_zero() {
    let call_pc = kernels::CODE;
    let helper_pc = kernels::CODE + 0x100;
    let return_pc = kernels::CODE + 0x200;
    let mut call = block(
        call_pc,
        vec![
            IrOp::Alu {
                op: AluOp::Mov,
                dst: Some(14),
                a: Value::Imm(return_pc),
                b: None,
                set_flags: false,
            },
            IrOp::Jump {
                target: Value::Imm(helper_pc),
            },
        ],
        return_pc,
    );
    call.instruction_count = 2;
    let mut helper = block(
        helper_pc,
        vec![
            IrOp::Alu {
                op: AluOp::Mov,
                dst: Some(3),
                a: Value::Reg(1),
                b: None,
                set_flags: false,
            },
            IrOp::Alu {
                op: AluOp::Mov,
                dst: Some(0),
                a: Value::Imm(0xDEAD_BEEF),
                b: None,
                set_flags: false,
            },
            IrOp::JumpExchange {
                target: Value::Reg(14),
            },
        ],
        helper_pc + 8,
    );
    helper.instruction_count = 3;
    let blocks = [call, helper];
    let host = Flat::new();
    let plain = compile_batch_inline(&blocks, call_pc, BatchOptions::default()).expect("plain");
    let native = compile_batch_inline(
        &blocks,
        call_pc,
        BatchOptions {
            native_wasm_div: true,
            wasm_div_helper: helper_pc,
            wasm_div_charge: 7,
            ..BatchOptions::default()
        },
    )
    .expect("native div");
    assert_ne!(plain, native);
    assert!(
        wasmprinter::print_bytes(&native)
            .expect("print")
            .contains("i32.div_u")
    );

    for (dividend, divisor) in [
        (0, 0),
        (0xFFFF_FFFF, 0),
        (0, 1),
        (0xFFFF_FFFF, 1),
        (7, 2),
        (7, 3),
        (0x8000_0000, 3),
        (0xFFFF_FFFF, 0xFFFF_FFFF),
    ] {
        let mut initial = ArmState::default();
        initial.jit_budget = 1_000;
        initial.r[0] = dividend;
        initial.r[1] = divisor;
        let (plain_pc, plain_state, plain_ram) =
            run_module_at(&plain, &host, &initial, call_pc, 1_000);
        let (native_pc, native_state, native_ram) =
            run_module_at(&native, &host, &initial, call_pc, 1_000);
        assert_eq!(native_pc, return_pc);
        assert_eq!(native_pc, plain_pc);
        assert_eq!(native_state.fault, 0);
        assert_eq!(native_state.fault, plain_state.fault);
        assert_eq!(native_state.r[14], return_pc);
        assert_eq!(native_state.cpsr, initial.cpsr);
        assert_eq!(
            &native_ram[..rynarmic::backend::wasm::RAM_SIZE as usize],
            &plain_ram[..rynarmic::backend::wasm::RAM_SIZE as usize]
        );
        if divisor == 0 {
            assert_eq!(native_state.r[0], 0xDEAD_BEEF);
            assert_eq!(native_state.jit_budget, plain_state.jit_budget);
        } else {
            assert_eq!(native_state.r[0], dividend / divisor);
            assert_eq!(plain_state.r[0], 0xDEAD_BEEF);
            assert_eq!(native_state.jit_budget, initial.jit_budget - 2 - 7);
            assert_eq!(plain_state.jit_budget, initial.jit_budget - 5);
        }
    }
}

/// Runs a whole program on both paths for `budget` instructions.
fn program_diff(name: &str, program: &[u32], initial: ArmState, budget: u64) {
    let mut host = Flat::new();
    host.load_program(program, kernels::CODE);

    // Interpreter.
    let mut si = initial.clone();
    let mut mem_i = Flat::new();
    mem_i.0.copy_from_slice(&host.0);
    let mut pc = kernels::CODE;
    let mut executed = 0u64;
    while executed < budget {
        match block::translate(&mut mem_i, pc, false).expect("translate") {
            Translation::Block(b) => {
                let flags = if b.has_cond {
                    Executor::new(&mut si, &mut mem_i).execute_guarded(&b.ops)
                } else {
                    Executor::new(&mut si, &mut mem_i).execute(&b.ops)
                };
                executed += u64::from(b.instruction_count);
                pc = match flags {
                    Flow::Next => b.next_pc,
                    Flow::Branch(target) => target,
                    Flow::Exchange(target) => {
                        let t = (target & 1) << 5;
                        si.cpsr = Cpsr::from_bits((si.cpsr.bits() & !Cpsr::T) | t);
                        target & !1
                    }
                    Flow::Exception(kind) => panic!("{name}: unexpected exception {kind:?}"),
                };
            }
            Translation::SingleStep => panic!("{name}: block at {pc:#x} needs single-stepping"),
        }
    }

    // Wasm.
    let mut sw = initial.clone();
    let mut w = Wasm::new(&host, &initial);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let mut wpc = kernels::CODE;
    let mut ran = 0u64;
    while ran < budget {
        match block::translate(&mut translator, wpc, false).expect("translate") {
            Translation::Block(b) => {
                ran += u64::from(b.instruction_count);
                wpc = w.run_block(&b) as u32;
            }
            Translation::SingleStep => panic!("{name}: block at {wpc:#x} needs single-stepping"),
        }
    }
    sw = w.state();
    let ram_w = w.ram();

    assert_eq!(
        ran, executed,
        "{name}: instruction counts diverged ({ran} vs {executed})"
    );
    assert_eq!(
        si.r,
        sw.r,
        "{name}: registers differ\ninterp {}\nwasm   {}\nflags interp {} wasm {}",
        reg_dump(si.r),
        reg_dump(sw.r),
        flags_text(si.cpsr),
        flags_text(sw.cpsr)
    );
    assert_eq!(
        si.cpsr.bits(),
        sw.cpsr.bits(),
        "{name}: CPSR differs: interp {} wasm {}",
        flags_text(si.cpsr),
        flags_text(sw.cpsr)
    );
    assert_eq!(mem_i.0, ram_w, "{name}: guest RAM differs");
}

#[test]
fn udiv_kernel_matches_interpreter() {
    let mut initial = ArmState::default();
    initial.r[0] = 0xDEAD_BEEF;
    initial.r[1] = 7;
    program_diff(
        "udiv",
        &kernels::udiv_program(),
        initial,
        kernels::UDIV_INSTRUCTIONS,
    );
}

#[test]
fn memcpy_kernel_matches_interpreter() {
    let mut program_src = Flat::new();
    let src = kernels::SRC as usize;
    for i in 0..64u32 {
        program_src.0[src + 4 * i as usize..src + 4 * i as usize + 4]
            .copy_from_slice(&(i.wrapping_mul(0x0101_0101) ^ 0xA5A5_A5A5).to_le_bytes());
    }
    let mut host = Flat::new();
    host.load_program(&kernels::memcpy_program(), kernels::CODE);
    host.0[src..src + 256].copy_from_slice(&program_src.0[src..src + 256]);

    let mut initial = ArmState::default();
    initial.r[0] = kernels::DST;
    initial.r[1] = kernels::SRC;
    initial.r[2] = 16; // four rounds of four words

    let mut mem_i = Flat::new();
    mem_i.0.copy_from_slice(&host.0);
    let mut si = initial.clone();
    let mut pc = kernels::CODE;
    let mut executed = 0u64;
    let budget = 4 * 10 + 1;
    while executed < budget {
        match block::translate(&mut mem_i, pc, false).expect("translate") {
            Translation::Block(b) => {
                let flow = if b.has_cond {
                    Executor::new(&mut si, &mut mem_i).execute_guarded(&b.ops)
                } else {
                    Executor::new(&mut si, &mut mem_i).execute(&b.ops)
                };
                executed += u64::from(b.instruction_count);
                pc = match flow {
                    Flow::Next => b.next_pc,
                    Flow::Branch(t) => t,
                    _ => panic!("unexpected flow"),
                };
            }
            Translation::SingleStep => panic!("single step"),
        }
    }

    let mut w = Wasm::new(&host, &initial);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let mut wpc = kernels::CODE;
    let mut ran = 0u64;
    while ran < budget {
        match block::translate(&mut translator, wpc, false).expect("translate") {
            Translation::Block(b) => {
                ran += u64::from(b.instruction_count);
                wpc = w.run_block(&b) as u32;
            }
            Translation::SingleStep => panic!("single step"),
        }
    }
    let sw = w.state();
    let ram_w = w.ram();

    assert_eq!(executed, ran);
    assert_eq!(
        si.r,
        sw.r,
        "memcpy: registers differ\n{}\n{}",
        reg_dump(si.r),
        reg_dump(sw.r)
    );
    assert_eq!(mem_i.0, ram_w, "memcpy: guest RAM differs");
}

#[test]
fn call_kernel_matches_interpreter() {
    let mut initial = ArmState::default();
    initial.r[4] = 200;
    program_diff(
        "call",
        &kernels::call_program_with_function(),
        initial,
        kernels::CALL_INSTRUCTIONS,
    );
}

#[test]
fn self_loop_terminates_when_budget_runs_out() {
    // `b .` at the entry: a block that returns its own PC. Without budget
    // accounting this spins forever.
    let program = vec![0xEAFF_FFFEu32];
    let mut initial = ArmState::default();
    initial.jit_budget = 64;
    initial.r[0] = 7;

    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut w = Wasm::new(&host, &initial);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);

    let mut pc = kernels::CODE;
    let mut runs = 0u32;
    loop {
        let b = match block::translate(&mut translator, pc, false).expect("translate") {
            Translation::Block(b) => b,
            Translation::SingleStep => panic!("self loop should translate"),
        };
        let next = w.run_block(&b) as u32;
        runs += 1;
        assert_eq!(next, pc, "a self loop must not move the PC");
        assert!(runs < 100_000, "budget never exhausted: {runs} runs");
        if w.state().jit_budget as i32 <= 0 {
            break;
        }
        pc = next;
    }
    // Each entry charges one instruction, so 64 runs spend exactly the budget.
    assert_eq!(runs, 64, "self-loop should spend the budget, not overshoot");
}

#[test]
fn specialized_loop_tail_changes_countdown_bytes_and_matches_budgets() {
    let program = kernels::countdown_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let plain = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            specialize_loop_tail: false,
            ..BatchOptions::default()
        },
    )
    .expect("plain loop");
    let specialized = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            specialize_loop_tail: true,
            ..BatchOptions::default()
        },
    )
    .expect("specialized loop");
    let default = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
        .expect("default loop");
    assert_eq!(
        default, specialized,
        "loop-tail specialization must default on"
    );
    assert_ne!(
        plain, specialized,
        "loop-tail specialization must change code"
    );
    assert!(specialized.len() < plain.len());
    let plain_wat = wasmprinter::print_bytes(&plain).expect("print plain loop");
    let specialized_wat = wasmprinter::print_bytes(&specialized).expect("print specialized loop");
    assert!(plain_wat.contains("i32.ge_u"));
    assert!(!specialized_wat.contains("i32.ge_u"));
    assert!(specialized_wat.contains("local.tee 29"));

    for value in [0, 1, 2, 3, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff] {
        for budget in [0, 1, 2, 3, 4, 5, 9, 10, 100] {
            let mut initial = ArmState {
                jit_budget: 1_000,
                ..ArmState::default()
            };
            initial.cpsr = Cpsr::from_bits(0xf000_0013);
            initial.r[2] = value;
            let (plain_pc, plain_state, plain_ram) =
                run_module_at(&plain, &host, &initial, kernels::CODE, budget);
            let (specialized_pc, specialized_state, specialized_ram) =
                run_module_at(&specialized, &host, &initial, kernels::CODE, budget);
            assert_eq!(
                specialized_pc, plain_pc,
                "PC differs for value {value:#x}, n={budget}"
            );
            assert_eq!(specialized_state.r, plain_state.r);
            assert_eq!(specialized_state.cpsr, plain_state.cpsr);
            assert_eq!(specialized_state.jit_budget, plain_state.jit_budget);
            assert_eq!(specialized_state.fault, plain_state.fault);
            assert_eq!(specialized_ram, plain_ram);
        }
    }
}

#[test]
fn specialized_loop_tail_matches_every_general_register() {
    let host = Flat::new();
    let target = kernels::CODE + 0x100;
    for reg in 0u8..15 {
        let mut b = block(
            kernels::CODE,
            vec![
                IrOp::Alu {
                    op: AluOp::Sub,
                    dst: Some(reg),
                    a: Value::Reg(reg),
                    b: Some(Value::Imm(1)),
                    set_flags: true,
                },
                IrOp::BranchConditional {
                    cond: 1,
                    target: Value::Imm(kernels::CODE),
                },
            ],
            target,
        );
        b.instruction_count = 2;
        let blocks = vec![b];
        let plain = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                specialize_loop_tail: false,
                ..BatchOptions::default()
            },
        )
        .expect("plain register loop");
        let specialized = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                specialize_loop_tail: true,
                ..BatchOptions::default()
            },
        )
        .expect("specialized register loop");
        assert_ne!(plain, specialized, "register {reg} must specialize");
        for value in [1, 2, 0x8000_0000] {
            for budget in 0..=5 {
                let mut initial = ArmState {
                    jit_budget: 1_000,
                    ..ArmState::default()
                };
                initial.cpsr = Cpsr::from_bits(0x6000_0013);
                initial.r[reg as usize] = value;
                let (plain_pc, plain_state, _) =
                    run_module_at(&plain, &host, &initial, kernels::CODE, budget);
                let (specialized_pc, specialized_state, _) =
                    run_module_at(&specialized, &host, &initial, kernels::CODE, budget);
                assert_eq!(specialized_pc, plain_pc, "PC differs for r{reg}");
                assert_eq!(
                    specialized_state.r, plain_state.r,
                    "registers differ for r{reg}"
                );
                assert_eq!(
                    specialized_state.cpsr, plain_state.cpsr,
                    "CPSR differs for r{reg}"
                );
                assert_eq!(specialized_state.jit_budget, plain_state.jit_budget);
            }
        }
    }
}

#[test]
fn specialized_loop_tail_preserves_flags_read_at_loop_entry() {
    let host = Flat::new();
    let target = kernels::CODE + 0x100;
    let mut b = block(
        kernels::CODE,
        vec![
            IrOp::Cond { cond: 1, skip: 1 },
            IrOp::Alu {
                op: AluOp::Mov,
                dst: Some(3),
                a: Value::Imm(1),
                b: None,
                set_flags: false,
            },
            IrOp::Alu {
                op: AluOp::Sub,
                dst: Some(2),
                a: Value::Reg(2),
                b: Some(Value::Imm(1)),
                set_flags: true,
            },
            IrOp::BranchConditional {
                cond: 1,
                target: Value::Imm(kernels::CODE),
            },
        ],
        target,
    );
    b.instruction_count = 4;
    b.has_cond = true;
    let blocks = vec![b];
    let plain = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            specialize_loop_tail: false,
            ..BatchOptions::default()
        },
    )
    .expect("plain flags");
    let specialized = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            specialize_loop_tail: true,
            ..BatchOptions::default()
        },
    )
    .expect("specialized flags");
    assert_ne!(plain, specialized);
    for z in [false, true] {
        for budget in 1..=10 {
            let mut initial = ArmState {
                jit_budget: 1_000,
                ..ArmState::default()
            };
            initial.cpsr = Cpsr::from_bits(0x13 | if z { Cpsr::Z } else { 0 });
            initial.r[2] = 3;
            let (plain_pc, plain_state, _) =
                run_module_at(&plain, &host, &initial, kernels::CODE, budget);
            let (specialized_pc, specialized_state, _) =
                run_module_at(&specialized, &host, &initial, kernels::CODE, budget);
            assert_eq!(specialized_pc, plain_pc, "PC differs for z={z}, n={budget}");
            assert_eq!(
                specialized_state.r, plain_state.r,
                "registers differ for z={z}"
            );
            assert_eq!(
                specialized_state.cpsr, plain_state.cpsr,
                "CPSR differs for z={z}"
            );
            assert_eq!(specialized_state.jit_budget, plain_state.jit_budget);
        }
    }
}

#[test]
fn specialized_loop_tail_changes_udiv_bytes_and_matches_across_budgets() {
    let program = kernels::udiv_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let plain = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            specialize_loop_tail: false,
            ..BatchOptions::default()
        },
    )
    .expect("plain udiv");
    let specialized = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            specialize_loop_tail: true,
            ..BatchOptions::default()
        },
    )
    .expect("specialized udiv");
    assert_ne!(plain, specialized);
    assert!(specialized.len() < plain.len());
    for (dividend, divisor) in [
        (0, 1),
        (100_000, 7),
        (0x7fff_ffff, 3),
        (0x8000_0000, 0x7fff_ffff),
        (0xffff_ffff, 0xffff_ffff),
        (0xffff_ffff, 0),
    ] {
        for entry in [kernels::CODE, kernels::CODE + 0xc] {
            for budget in [0, 1, 3, 4, 11, 12, 13, 21, 100, 292, 293] {
                let mut initial = ArmState {
                    jit_budget: 10_000,
                    ..ArmState::default()
                };
                initial.r[0] = dividend;
                initial.r[1] = divisor;
                let (plain_pc, plain_state, plain_ram) =
                    run_module_at(&plain, &host, &initial, entry, budget);
                let (specialized_pc, specialized_state, specialized_ram) =
                    run_module_at(&specialized, &host, &initial, entry, budget);
                assert_eq!(
                    specialized_pc, plain_pc,
                    "PC differs at {entry:#x}, n={budget}"
                );
                assert_eq!(specialized_state.r, plain_state.r);
                assert_eq!(specialized_state.cpsr, plain_state.cpsr);
                assert_eq!(specialized_state.jit_budget, plain_state.jit_budget);
                assert_eq!(specialized_state.fault, plain_state.fault);
                assert_eq!(specialized_ram, plain_ram);
            }
        }
    }
}

#[test]
fn specialized_loop_tail_rejects_other_shapes() {
    let target = kernels::CODE + 0x100;
    let tail = |op: AluOp, dst: u8, a: u8, b: u32, set_flags, cond, branch_target| {
        vec![
            IrOp::Alu {
                op,
                dst: Some(dst),
                a: Value::Reg(a),
                b: Some(Value::Imm(b)),
                set_flags,
            },
            IrOp::BranchConditional {
                cond,
                target: Value::Imm(branch_target),
            },
        ]
    };
    for (name, ops) in [
        ("sub-two", tail(AluOp::Sub, 2, 2, 2, true, 1, kernels::CODE)),
        ("add", tail(AluOp::Add, 2, 2, 1, true, 1, kernels::CODE)),
        (
            "different-source",
            tail(AluOp::Sub, 2, 3, 1, true, 1, kernels::CODE),
        ),
        (
            "no-flags",
            tail(AluOp::Sub, 2, 2, 1, false, 1, kernels::CODE),
        ),
        ("eq", tail(AluOp::Sub, 2, 2, 1, true, 0, kernels::CODE)),
        ("other-target", tail(AluOp::Sub, 2, 2, 1, true, 1, target)),
        (
            "pc-write",
            tail(AluOp::Sub, 15, 15, 1, true, 1, kernels::CODE),
        ),
    ] {
        let mut b = block(kernels::CODE, ops, target);
        b.instruction_count = 2;
        let blocks = vec![b];
        let plain = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                specialize_loop_tail: false,
                ..BatchOptions::default()
            },
        )
        .expect("plain rejected tail");
        let specialized = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                specialize_loop_tail: true,
                ..BatchOptions::default()
            },
        )
        .expect("specialized rejected tail");
        assert_eq!(plain, specialized, "{name} must not specialize");
    }
}

#[test]
fn out_of_bounds_access_stops_at_block_start_and_charges_budget() {
    // An access outside the guest window must leave the block through the shared
    // fault handler: the flag is raised and the PC stops at the block start,
    // matching the x64 JIT contract. The whole block was charged on entry.
    for store in [false, true] {
        let ops = vec![
            if store {
                IrOp::Store {
                    src: 0,
                    address: Address::Register {
                        base: 1,
                        offset: Value::Imm(0),
                        add: true,
                    },
                    size: MemSize::U32,
                    pre_index: true,
                    writeback: false,
                }
            } else {
                IrOp::Load {
                    dst: 0,
                    address: Address::Register {
                        base: 1,
                        offset: Value::Imm(0),
                        add: true,
                    },
                    size: MemSize::U32,
                    signed: false,
                    pre_index: true,
                    writeback: false,
                }
            },
            IrOp::Jump {
                target: Value::Imm(0x40),
            },
        ];
        let mut b = block(0x100, ops, 0x104);
        b.terminal_pc = 0x104;
        b.instruction_count = 2;
        let mut initial = ArmState::default();
        initial.jit_budget = 10;
        // Four bytes past the end of guest RAM: the last U32 access cannot fit.
        initial.r[1] = rynarmic::backend::wasm::RAM_SIZE + 4;
        let mut mem = Flat::new();
        let mut w = Wasm::new(&mem, &initial);
        let pc = w.run_block(&b);
        assert_eq!(
            pc as u32,
            b.start_pc,
            "a fault ({}) must stop at the block start",
            if store { "store" } else { "load" }
        );
        assert_eq!(w.state().fault, 1, "the fault flag must be raised");
        assert_eq!(
            w.state().jit_budget,
            8,
            "the whole block is charged on entry"
        );
        mem.0 = w.ram();
        // Nothing may have been written outside the window (the mapping is only
        // the two pages of RAM plus the state page).
        assert_eq!(
            w.state().r[0],
            initial.r[0],
            "a faulting load writes no register"
        );
    }
}

#[test]
fn state_layout_addresses_agree_with_the_struct() {
    // The emitter addresses state through `offset_of!`; this pins the accessors
    // to the same facts so a layout change shows up as a test failure rather
    // than as wrong execution.
    let mut s = ArmState::default();
    s.r[3] = 0x1234_5678;
    s.cpsr = Cpsr::from_bits(0xA000_0000);
    let base = &s as *const ArmState as usize;
    assert_eq!(
        r_addr(3) as usize - STATE_BASE as usize,
        &s.r[3] as *const u32 as usize - base
    );
    assert_eq!(
        cpsr_addr() as usize - STATE_BASE as usize,
        &s.cpsr as *const Cpsr as usize - base
    );
}

/// Every block reachable from a program's entry.
fn reachable_blocks(mem: &mut Flat, program: &[u32]) -> Vec<BasicBlock> {
    let end = kernels::CODE + 4 * program.len() as u32;
    let mut pending = vec![kernels::CODE];
    let mut seen = std::collections::BTreeSet::new();
    let mut blocks = Vec::new();
    while let Some(pc) = pending.pop() {
        if pc < kernels::CODE || pc >= end || !seen.insert(pc) {
            continue;
        }
        let Translation::Block(b) = block::translate(mem, pc, false).expect("translate") else {
            continue;
        };
        pending.push(b.next_pc);
        for op in &b.ops {
            match op {
                IrOp::Jump {
                    target: Value::Imm(t),
                }
                | IrOp::BranchConditional {
                    target: Value::Imm(t),
                    ..
                } => pending.push(*t),
                _ => {}
            }
        }
        blocks.push(b);
    }
    blocks
}

/// The batch module must run a whole kernel with dispatch inside wasm and land on
/// exactly the interpreter's state. This is the witness for `compile_batch`: its
/// `br_table` nesting and arm depths are only correct if the arms are actually
/// hit, which a byte count cannot show.
#[test]
fn batch_module_runs_the_whole_kernel() {
    let mut initial = ArmState::default();
    initial.r[0] = 0xDEAD_BEEF;
    initial.r[1] = 7;
    initial.jit_budget = kernels::UDIV_INSTRUCTIONS as u32;

    let mut host = Flat::new();
    host.load_program(&kernels::udiv_program(), kernels::CODE);

    // Reference: the interpreter, with the same instruction budget.
    let mut mem_i = Flat::new();
    mem_i.0.copy_from_slice(&host.0);
    let mut si = initial.clone();
    let mut pc = kernels::CODE;
    let mut executed = 0u64;
    while executed < kernels::UDIV_INSTRUCTIONS {
        match block::translate(&mut mem_i, pc, false).expect("translate") {
            Translation::Block(b) => {
                let flow = if b.has_cond {
                    Executor::new(&mut si, &mut mem_i).execute_guarded(&b.ops)
                } else {
                    Executor::new(&mut si, &mut mem_i).execute(&b.ops)
                };
                executed += u64::from(b.instruction_count);
                pc = match flow {
                    Flow::Next => b.next_pc,
                    Flow::Branch(t) => t,
                    _ => panic!("unexpected flow"),
                };
            }
            Translation::SingleStep => panic!("single step"),
        }
    }

    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let program = kernels::udiv_program();
    let blocks = reachable_blocks(&mut translator, &program);
    assert!(blocks.len() > 1, "the udiv kernel has several blocks");
    let code = compile_batch(&blocks, kernels::CODE).expect("batch should compile");

    let engine = Engine::default();
    let mut store = Store::new(&engine, ());
    let memory =
        WasmMemory::new(&mut store, MemoryType::new(2, Some(2)).expect("type")).expect("memory");
    let data = memory.data_mut(&mut store);
    data[..host.0.len()].copy_from_slice(&host.0);
    let bytes = unsafe {
        std::slice::from_raw_parts(
            (&initial as *const ArmState) as *const u8,
            size_of::<ArmState>(),
        )
    };
    data[STATE_BASE as usize..STATE_BASE as usize + bytes.len()].copy_from_slice(bytes);

    let module = Module::new(&engine, &code[..]).expect("batch module validates");
    let mut linker = Linker::new(&engine);
    linker.define("env", "memory", memory).expect("define");
    let instance = linker
        .instantiate(&mut store, &module)
        .expect("instantiate")
        .start(&mut store)
        .expect("start");
    let run = instance
        .get_typed_func::<(i32, i32), i32>(&store, "run")
        .expect("export");
    // One call: the batch dispatches internally until the budget is spent.
    run.call(&mut store, (kernels::CODE as i32, 100_000))
        .expect("run");

    let data = memory.data(&store);
    let mut state = ArmState::default();
    unsafe {
        let dst = &mut state as *mut ArmState as *mut u8;
        std::ptr::copy_nonoverlapping(
            data[STATE_BASE as usize..].as_ptr(),
            dst,
            size_of::<ArmState>(),
        );
    }

    assert_eq!(
        si.r,
        state.r,
        "registers differ\n{}\n{}",
        reg_dump(si.r),
        reg_dump(state.r)
    );
    assert_eq!(si.cpsr, state.cpsr, "CPSR differs");
    assert_eq!(state.fault, 0, "no access faults in this kernel");
    assert!(
        (state.jit_budget as i32) <= 0,
        "the budget should be spent, not suspended: {}",
        state.jit_budget
    );
    assert_eq!(
        &mem_i.0[..(kernels::DST as usize)],
        &data[..(kernels::DST as usize)]
    );
}

/// The inline batch shares one fault handler per arm and one budget across the
/// whole call, so both need a witness: an access outside the RAM window must set
/// the flag, hand back the faulting block's start PC, charge that block once and
/// stop instead of redispatching the same fault until the budget is gone.
#[test]
fn inline_batch_reports_the_faulting_block() {
    let program = kernels::memcpy_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);

    let mut initial = ArmState::default();
    initial.r[0] = kernels::DST;
    initial.r[1] = rynarmic::backend::wasm::RAM_SIZE; // one past the last word
    initial.r[2] = 4;
    initial.jit_budget = 1_000;

    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let entry = blocks
        .iter()
        .find(|b| b.start_pc == kernels::CODE)
        .expect("entry block");
    // Every switch off: this case pins the plain inline core, the others cover the shipping
    // configuration (fused + selective) and each switch on its own.
    let code = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            fuse_self_loops: false,
            fuse_cross_loops: false,
            selective_flags: false,
            deferred_flags: false,
            slice_instructions: None,
            branch_hints: false,
            slim_flag_bits: false,
            merge_memory_guards: false,
            merge_memory_writebacks: false,
            simd_memory: false,
            defer_simd_extracts: false,
            fuse_call_returns: false,
            fuse_cond_regions: false,
            branchless_cond_alu: false,
            specialize_loop_tail: false,
            native_wasm_div: false,
            wasm_div_helper: 0,
            wasm_div_charge: 0,
        },
    )
    .expect("inline batch should compile");

    let engine = Engine::default();
    let mut store = Store::new(&engine, ());
    let memory =
        WasmMemory::new(&mut store, MemoryType::new(2, Some(2)).expect("type")).expect("memory");
    let data = memory.data_mut(&mut store);
    data[..host.0.len()].copy_from_slice(&host.0);
    let bytes = unsafe {
        std::slice::from_raw_parts(
            (&initial as *const ArmState) as *const u8,
            size_of::<ArmState>(),
        )
    };
    data[STATE_BASE as usize..STATE_BASE as usize + bytes.len()].copy_from_slice(bytes);

    let module = Module::new(&engine, &code[..]).expect("inline batch validates");
    let mut linker = Linker::new(&engine);
    linker.define("env", "memory", memory).expect("define");
    let instance = linker
        .instantiate(&mut store, &module)
        .expect("instantiate")
        .start(&mut store)
        .expect("start");
    let run = instance
        .get_typed_func::<(i32, i32), i32>(&store, "run")
        .expect("export");
    let pc = run
        .call(&mut store, (kernels::CODE as i32, 1_000))
        .expect("run");

    let data = memory.data(&store);
    let mut state = ArmState::default();
    unsafe {
        let dst = &mut state as *mut ArmState as *mut u8;
        std::ptr::copy_nonoverlapping(
            data[STATE_BASE as usize..].as_ptr(),
            dst,
            size_of::<ArmState>(),
        );
    }

    assert_ne!(
        state.fault, 0,
        "an out-of-range load must raise the fault flag"
    );
    assert_eq!(
        pc as u32, entry.start_pc,
        "the faulting block's start PC comes back"
    );
    assert_eq!(
        state.jit_budget,
        1_000 - entry.instruction_count,
        "the faulting block is charged exactly once"
    );
    assert_eq!(state.r[2], 4, "no iteration after the fault may run");
    assert_eq!(
        state.r[3], 0,
        "the faulting load does not write its destination"
    );
}

#[test]
fn batch_stops_at_first_fault_and_charges_one_block() {
    let program = kernels::memcpy_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut initial = ArmState::default();
    initial.r[0] = kernels::DST;
    initial.r[1] = rynarmic::backend::wasm::RAM_SIZE;
    initial.r[2] = 4;
    initial.jit_budget = 1_000;

    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let entry = blocks
        .iter()
        .find(|b| b.start_pc == kernels::CODE)
        .expect("entry block");
    let code = compile_batch(&blocks, kernels::CODE).expect("batch");
    let (pc, state, _) = run_module(&code, &host, &initial, 1_000);
    assert_eq!(pc, entry.start_pc);
    assert_ne!(state.fault, 0);
    assert_eq!(state.jit_budget, 1_000 - entry.instruction_count);
    assert_eq!(state.r[2], 4, "no iteration after the fault may run");
}

#[test]
fn zero_count_call_preserves_budget_and_clears_stale_fault() {
    let program = kernels::countdown_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut initial = ArmState::default();
    initial.r[2] = 5;
    initial.jit_budget = 123;
    initial.fault = 1;
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);

    let batch = compile_batch(&blocks, kernels::CODE).expect("batch");
    let inline = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
        .expect("inline batch");
    for code in [batch, inline] {
        let (pc, state, _) = run_module(&code, &host, &initial, 0);
        assert_eq!(pc, kernels::CODE);
        assert_eq!(
            state.jit_budget, 123,
            "a zero-count call must not spend budget"
        );
        assert_eq!(state.fault, 0, "the driver clears a stale fault on entry");
        assert_eq!(
            state.r[2], 5,
            "a zero-count call executes no guest instruction"
        );
    }
}

/// Selective flag emission must agree with the interpreter bit for bit, kernel by kernel.
///
/// The five kernels between them consume every flag shape the selective path can skip: `udiv` is
/// `cmp` + `bcs` (C only, so V is dead) and `subs` + `bne` (Z only, so C and V are dead), `read4`
/// is a guarded block ending in `bcc`/`bpl`, `memcpy` has a post-indexed word loop, and `call`
/// exercises the inter-block hand-off. A writer that skipped a flag its successor still reads
/// fails here first.
#[test]
fn selective_flags_match_the_interpreter_on_every_kernel() {
    kernels_agree_under(
        BatchOptions {
            selective_flags: true,
            ..BatchOptions::default()
        },
        "selective",
    );
}

/// Deferred flags keep the last write in `PA`/`PB`/`PRES` and materialize it only at a
/// branch, a block exit or a fault. The same five kernels, because the risky shapes are exactly
/// the ones above: a flag consumed by the branch that ends the trip (`bcs`, `bne`), a flag nobody
/// reads inside the block but the host reads afterwards, and a fault after a flag write.
#[test]
fn deferred_flags_match_the_interpreter_on_every_kernel() {
    kernels_agree_under(
        BatchOptions {
            deferred_flags: true,
            ..BatchOptions::default()
        },
        "deferred",
    );
}

/// Both switches at once, which is the configuration the next milestone ships if it measures well.
#[test]
fn deferred_and_selective_flags_match_the_interpreter_together() {
    kernels_agree_under(
        BatchOptions {
            deferred_flags: true,
            selective_flags: true,
            ..BatchOptions::default()
        },
        "deferred+selective",
    );
}

#[test]
fn cond_aware_deferred_flags_apply_to_udiv() {
    let program = kernels::udiv_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let eager = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            deferred_flags: false,
            ..BatchOptions::default()
        },
    )
    .expect("eager inline");
    let deferred = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            deferred_flags: true,
            ..BatchOptions::default()
        },
    )
    .expect("deferred inline");
    assert_ne!(
        eager, deferred,
        "udiv must use the Cond-aware deferred path"
    );
}

#[test]
fn cond_aware_deferred_flags_preserve_loop_entry_flags() {
    const HEAD: u32 = kernels::CODE;
    const EXIT: u32 = kernels::CODE + 12;
    let mut guarded = block(
        HEAD,
        vec![
            IrOp::Cond { cond: 0x0, skip: 1 },
            IrOp::Alu {
                op: AluOp::Add,
                dst: Some(2),
                a: Value::Reg(2),
                b: Some(Value::Imm(1)),
                set_flags: false,
            },
            IrOp::Alu {
                op: AluOp::Add,
                dst: Some(3),
                a: Value::Reg(3),
                b: Some(Value::Imm(1)),
                set_flags: true,
            },
            IrOp::BranchConditional {
                cond: 0x1,
                target: Value::Imm(HEAD),
            },
        ],
        EXIT,
    );
    guarded.has_cond = true;
    guarded.entry_flags = EntryFlags::NeedsMaterialized;
    guarded.instruction_count = 3;
    guarded.terminal_pc = HEAD + 8;
    let blocks = vec![guarded.clone()];
    let eager = compile_batch_inline(
        &blocks,
        HEAD,
        BatchOptions {
            deferred_flags: false,
            ..BatchOptions::default()
        },
    )
    .expect("eager inline");
    let deferred = compile_batch_inline(
        &blocks,
        HEAD,
        BatchOptions {
            deferred_flags: true,
            ..BatchOptions::default()
        },
    )
    .expect("deferred inline");
    assert_ne!(
        eager, deferred,
        "a flag-neutral guard must not disable deferral"
    );

    let host = Flat::new();
    for budget in [3u32, 4, 6, 7, 10, 13] {
        let mut initial = ArmState::default();
        initial.r[2] = 10;
        initial.r[3] = 0;
        initial.cpsr = Cpsr::from_bits(Cpsr::Z);
        initial.jit_budget = budget;

        let mut expected = initial.clone();
        let mut mem = Flat::new();
        let mut remaining = budget as i64;
        while remaining > 0 {
            assert_eq!(run_interpreter(&guarded, &mut expected, &mut mem), HEAD);
            remaining -= guarded.instruction_count as i64;
            expected.jit_budget = remaining as u32;
        }

        let (pc, actual, _) = run_module_at(&deferred, &host, &initial, HEAD, budget as i32);
        assert_eq!(pc, HEAD, "budget {budget} must stop at the loop head");
        assert_eq!(actual.r, expected.r, "registers differ at budget {budget}");
        assert_eq!(
            actual.cpsr, expected.cpsr,
            "CPSR differs at budget {budget}"
        );
        assert_eq!(
            actual.jit_budget, expected.jit_budget,
            "budget differs at {budget}"
        );
    }
}

#[test]
fn deferred_logical_alus_match_interpreter_in_fused_loops() {
    const HEAD: u32 = kernels::CODE;
    const EXIT: u32 = kernels::CODE + 12;
    for op in [
        AluOp::And,
        AluOp::Tst,
        AluOp::Eor,
        AluOp::Teq,
        AluOp::Orr,
        AluOp::Bic,
        AluOp::Mov,
        AluOp::Mvn,
    ] {
        let mut looped = block(
            HEAD,
            vec![
                IrOp::Alu {
                    op: AluOp::Add,
                    dst: Some(3),
                    a: Value::Reg(3),
                    b: Some(Value::Imm(1)),
                    set_flags: true,
                },
                IrOp::Alu {
                    op,
                    dst: (!op.is_test()).then_some(0),
                    a: Value::Reg(1),
                    b: if op.is_move() {
                        None
                    } else {
                        Some(Value::Reg(2))
                    },
                    set_flags: true,
                },
                IrOp::BranchConditional {
                    cond: 0x1,
                    target: Value::Imm(HEAD),
                },
            ],
            EXIT,
        );
        looped.instruction_count = 3;
        looped.terminal_pc = HEAD + 8;
        let blocks = vec![looped.clone()];
        let eager = compile_batch_inline(
            &blocks,
            HEAD,
            BatchOptions {
                deferred_flags: false,
                ..BatchOptions::default()
            },
        )
        .expect("eager inline");
        let deferred = compile_batch_inline(
            &blocks,
            HEAD,
            BatchOptions {
                deferred_flags: true,
                ..BatchOptions::default()
            },
        )
        .expect("deferred inline");
        assert_ne!(eager, deferred, "{op:?} must take the deferred path");

        let host = Flat::new();
        for budget in [3u32, 6, 9] {
            let mut initial = ArmState::default();
            initial.r[0] = 0xAAAA_AAAA;
            initial.r[1] = 0x0F0F;
            initial.r[2] = 0x00FF;
            initial.jit_budget = budget;

            let mut expected = initial.clone();
            let mut mem = Flat::new();
            let mut expected_pc = HEAD;
            let mut remaining = budget as i64;
            while remaining > 0 {
                expected_pc = run_interpreter(&looped, &mut expected, &mut mem);
                remaining -= looped.instruction_count as i64;
                expected.jit_budget = remaining as u32;
            }

            let (pc, actual, _) = run_module_at(&deferred, &host, &initial, HEAD, budget as i32);
            assert_eq!(pc, expected_pc, "PC differs for {op:?}, budget {budget}");
            assert_eq!(
                actual.r, expected.r,
                "registers differ for {op:?}, budget {budget}"
            );
            assert_eq!(
                actual.cpsr, expected.cpsr,
                "CPSR differs for {op:?}, budget {budget}"
            );
            assert_eq!(
                actual.jit_budget, expected.jit_budget,
                "budget differs for {op:?}, budget {budget}"
            );
        }
    }
}

#[test]
fn conditional_flag_writes_stay_on_the_eager_path() {
    const HEAD: u32 = kernels::CODE;
    const EXIT: u32 = kernels::CODE + 12;
    let mut guarded = block(
        HEAD,
        vec![
            IrOp::Alu {
                op: AluOp::Add,
                dst: Some(3),
                a: Value::Reg(3),
                b: Some(Value::Imm(1)),
                set_flags: true,
            },
            IrOp::Cond { cond: 0x0, skip: 1 },
            IrOp::Alu {
                op: AluOp::Sub,
                dst: Some(2),
                a: Value::Reg(2),
                b: Some(Value::Imm(1)),
                set_flags: true,
            },
            IrOp::BranchConditional {
                cond: 0x3,
                target: Value::Imm(HEAD),
            },
        ],
        EXIT,
    );
    guarded.has_cond = true;
    guarded.entry_flags = EntryFlags::NeedsMaterialized;
    guarded.instruction_count = 3;
    guarded.terminal_pc = HEAD + 8;
    let blocks = vec![guarded.clone()];
    let eager = compile_batch_inline(
        &blocks,
        HEAD,
        BatchOptions {
            deferred_flags: false,
            ..BatchOptions::default()
        },
    )
    .expect("eager inline");
    let deferred = compile_batch_inline(
        &blocks,
        HEAD,
        BatchOptions {
            deferred_flags: true,
            ..BatchOptions::default()
        },
    )
    .expect("deferred inline");
    let host = Flat::new();
    for r3 in [1u32, 0xFFFF_FFFF] {
        for budget in [3u32, 6, 9] {
            let mut initial = ArmState::default();
            initial.r[2] = 5;
            initial.r[3] = r3;
            initial.jit_budget = budget;

            let mut expected = initial.clone();
            let mut mem = Flat::new();
            let mut expected_pc = HEAD;
            let mut remaining = budget as i64;
            while expected_pc == HEAD && remaining > 0 {
                expected_pc = run_interpreter(&guarded, &mut expected, &mut mem);
                remaining -= guarded.instruction_count as i64;
                expected.jit_budget = remaining as u32;
            }

            let (pc, actual, _) = run_module_at(&deferred, &host, &initial, HEAD, budget as i32);
            assert_eq!(
                pc, expected_pc,
                "PC differs for r3={r3:#x}, budget {budget}"
            );
            assert_eq!(
                actual.r, expected.r,
                "registers differ for r3={r3:#x}, budget {budget}"
            );
            assert_eq!(
                actual.cpsr, expected.cpsr,
                "CPSR differs for r3={r3:#x}, budget {budget}"
            );
            assert_eq!(actual.jit_budget, expected.jit_budget);
        }
    }
    assert_eq!(
        eager, deferred,
        "a conditional flag write must keep the whole block eager"
    );
}

fn kernels_agree_under(options: BatchOptions, label: &str) {
    let cases: Vec<(&str, Vec<u32>, u32, ArmState)> = vec![
        (
            "udiv",
            kernels::udiv_program(),
            kernels::UDIV_INSTRUCTIONS as u32,
            {
                let mut s = ArmState::default();
                s.r[0] = 0xDEAD_BEEF;
                s.r[1] = 7;
                s
            },
        ),
        (
            "udiv-long",
            kernels::udiv_long_program(4),
            4 * (kernels::UDIV_INSTRUCTIONS + 1) as u32,
            {
                let mut s = ArmState::default();
                s.r[0] = 123;
                s.r[1] = 7;
                s
            },
        ),
        ("memcpy", kernels::memcpy_program(), 16 * 10, {
            let mut s = ArmState::default();
            s.r[0] = kernels::DST;
            s.r[1] = kernels::SRC;
            s.r[2] = 64;
            s
        }),
        (
            "call",
            // The leaf function has to be patched in: without it the kernel branches into
            // zeroed memory and the two engines legitimately part company.
            kernels::call_program_with_function(),
            kernels::CALL_INSTRUCTIONS as u32,
            {
                let mut s = ArmState::default();
                s.r[0] = 3;
                s
            },
        ),
        ("read4", kernels::read4_program(), 6 * 64, {
            let mut s = ArmState::default();
            s.r[1] = kernels::SRC;
            s.r[2] = 64;
            s
        }),
        ("countdown", kernels::countdown_program(), 2 * 64, {
            let mut s = ArmState::default();
            s.r[2] = 1_000;
            s
        }),
    ];

    for (name, program, budget, mut initial) in cases {
        initial.jit_budget = budget;
        let mut host = Flat::new();
        host.load_program(&program, kernels::CODE);

        // Interpreter, for the reference.
        let mut mem_i = Flat::new();
        mem_i.0.copy_from_slice(&host.0);
        let mut si = initial.clone();
        let mut pc = kernels::CODE;
        let mut executed = 0u64;
        while executed < u64::from(budget) {
            let Translation::Block(b) = block::translate(&mut mem_i, pc, false).expect("translate")
            else {
                panic!("{name}: single step");
            };
            executed += u64::from(b.instruction_count);
            pc = run_interpreter(&b, &mut si, &mut mem_i);
        }

        let mut translator = Flat::new();
        translator.0.copy_from_slice(&host.0);
        let blocks = reachable_blocks(&mut translator, &program);
        let code =
            compile_batch_inline(&blocks, kernels::CODE, options).expect("inline batch compiles");

        let (pc_wasm, state, data) = run_module(&code, &host, &initial, budget as i32);
        assert_eq!(state.fault, 0, "{name}: no access faults in this kernel");
        assert_eq!(
            si.r,
            state.r,
            "{name} [{label}]: registers differ\n{}\n{}",
            reg_dump(si.r),
            reg_dump(state.r)
        );
        assert_eq!(
            si.cpsr, state.cpsr,
            "{name} [{label}]: CPSR differs {:?} vs {:?}",
            si.cpsr, state.cpsr
        );
        assert_eq!(
            pc_wasm, pc,
            "{name} [{label}]: the next PC after the budget differs (interpreter {pc:#x}, wasm {pc_wasm:#x})"
        );
        assert_eq!(
            &mem_i.0[..],
            &data[..rynarmic::backend::wasm::RAM_SIZE as usize],
            "{name} [{label}]: guest RAM differs"
        );
    }
}
fn run_module(code: &[u8], host: &Flat, initial: &ArmState, n: i32) -> (u32, ArmState, Vec<u8>) {
    run_module_at(code, host, initial, kernels::CODE, n)
}

fn run_module_at(
    code: &[u8],
    host: &Flat,
    initial: &ArmState,
    entry: u32,
    n: i32,
) -> (u32, ArmState, Vec<u8>) {
    let engine = Engine::default();
    let mut store = Store::new(&engine, ());
    let memory =
        WasmMemory::new(&mut store, MemoryType::new(2, Some(2)).expect("type")).expect("memory");
    let data = memory.data_mut(&mut store);
    data[..host.0.len()].copy_from_slice(&host.0);
    let bytes = unsafe {
        std::slice::from_raw_parts(
            (initial as *const ArmState) as *const u8,
            size_of::<ArmState>(),
        )
    };
    data[STATE_BASE as usize..STATE_BASE as usize + bytes.len()].copy_from_slice(bytes);

    let module = Module::new(&engine, code).expect("module validates");
    let mut linker = Linker::new(&engine);
    linker.define("env", "memory", memory).expect("define");
    let instance = linker
        .instantiate(&mut store, &module)
        .expect("instantiate")
        .start(&mut store)
        .expect("start");
    let run = instance
        .get_typed_func::<(i32, i32), i32>(&store, "run")
        .expect("export");
    let pc = run.call(&mut store, (entry as i32, n)).expect("run");

    let data = memory.data(&store);
    let mut state = ArmState::default();
    unsafe {
        let dst = &mut state as *mut ArmState as *mut u8;
        std::ptr::copy_nonoverlapping(
            data[STATE_BASE as usize..].as_ptr(),
            dst,
            size_of::<ArmState>(),
        );
    }
    (pc as u32, state, data.to_vec())
}

fn run_repeat_case(
    core_code: &[u8],
    wrapper_code: Option<&[u8]>,
    host: &Flat,
    initial: &ArmState,
    reset_regs: &[u32; 16],
    entry: i32,
    n: i32,
    reps: i32,
) -> (i32, ArmState, Vec<u8>) {
    let engine = Engine::default();
    let mut store = Store::new(&engine, ());
    let memory =
        WasmMemory::new(&mut store, MemoryType::new(2, Some(2)).expect("type")).expect("memory");
    let data = memory.data_mut(&mut store);
    data[..host.0.len()].copy_from_slice(&host.0);
    let bytes = unsafe {
        std::slice::from_raw_parts(
            (initial as *const ArmState) as *const u8,
            size_of::<ArmState>(),
        )
    };
    data[STATE_BASE as usize..STATE_BASE as usize + bytes.len()].copy_from_slice(bytes);

    let mut linker = Linker::new(&engine);
    linker.define("env", "memory", memory).expect("define");
    let core = Module::new(&engine, core_code).expect("core validates");
    let core = linker
        .instantiate(&mut store, &core)
        .expect("instantiate core")
        .start(&mut store)
        .expect("start core");
    let run = core
        .get_typed_func::<(i32, i32), i32>(&store, "run")
        .expect("core run");

    let total = if let Some(wrapper_code) = wrapper_code {
        linker
            .define(
                "env",
                "run",
                core.get_func(&store, "run").expect("core func"),
            )
            .expect("define run");
        let wrapper = Module::new(&engine, wrapper_code).expect("wrapper validates");
        let wrapper = linker
            .instantiate(&mut store, &wrapper)
            .expect("instantiate wrapper")
            .start(&mut store)
            .expect("start wrapper");
        wrapper
            .get_typed_func::<(i32, i32, i32), i32>(&mut store, "run_repeat")
            .expect("repeat export")
            .call(&mut store, (entry, n, reps))
            .expect("repeat")
    } else {
        let mut total = 0i32;
        for _ in 0..reps.max(0) {
            {
                let data = memory.data_mut(&mut store);
                for reg in 0..16u32 {
                    data[r_addr(reg) as usize..r_addr(reg) as usize + 4]
                        .copy_from_slice(&reset_regs[reg as usize].to_le_bytes());
                }
                data[cpsr_addr() as usize..cpsr_addr() as usize + 4]
                    .copy_from_slice(&0u32.to_le_bytes());
            }
            let before = i32::from_le_bytes(
                memory.data(&store)[budget_addr() as usize..budget_addr() as usize + 4]
                    .try_into()
                    .unwrap(),
            );
            run.call(&mut store, (entry, n)).expect("run");
            let data = memory.data(&store);
            let left = i32::from_le_bytes(
                data[budget_addr() as usize..budget_addr() as usize + 4]
                    .try_into()
                    .unwrap(),
            );
            total += before.min(n) - left;
            let fault = i32::from_le_bytes(
                data[fault_addr() as usize..fault_addr() as usize + 4]
                    .try_into()
                    .unwrap(),
            );
            if fault != 0 {
                break;
            }
        }
        total
    };

    let data = memory.data(&store);
    let mut state = ArmState::default();
    unsafe {
        let dst = &mut state as *mut ArmState as *mut u8;
        std::ptr::copy_nonoverlapping(
            data[STATE_BASE as usize..].as_ptr(),
            dst,
            size_of::<ArmState>(),
        );
    }
    (total, state, data.to_vec())
}

fn run_sustained_case(
    core_code: &[u8],
    wrapper_code: Option<&[u8]>,
    host: &Flat,
    initial: &ArmState,
    reset_regs: &[u32; 16],
    entry: i32,
    n: i32,
    target: i32,
) -> (i32, ArmState, Vec<u8>) {
    let engine = Engine::default();
    let mut store = Store::new(&engine, ());
    let memory =
        WasmMemory::new(&mut store, MemoryType::new(2, Some(2)).expect("type")).expect("memory");
    let data = memory.data_mut(&mut store);
    data[..host.0.len()].copy_from_slice(&host.0);
    let bytes = unsafe {
        std::slice::from_raw_parts(
            (initial as *const ArmState) as *const u8,
            size_of::<ArmState>(),
        )
    };
    data[STATE_BASE as usize..STATE_BASE as usize + bytes.len()].copy_from_slice(bytes);

    let mut linker = Linker::new(&engine);
    linker.define("env", "memory", memory).expect("define");
    let core = Module::new(&engine, core_code).expect("core validates");
    let core = linker
        .instantiate(&mut store, &core)
        .expect("instantiate core")
        .start(&mut store)
        .expect("start core");
    let run = core
        .get_typed_func::<(i32, i32), i32>(&store, "run")
        .expect("core run");

    let total = if let Some(wrapper_code) = wrapper_code {
        linker
            .define(
                "env",
                "run",
                core.get_func(&store, "run").expect("core func"),
            )
            .expect("define run");
        let wrapper = Module::new(&engine, wrapper_code).expect("wrapper validates");
        let wrapper = linker
            .instantiate(&mut store, &wrapper)
            .expect("instantiate wrapper")
            .start(&mut store)
            .expect("start wrapper");
        wrapper
            .get_typed_func::<(i32, i32, i32), i32>(&mut store, "run_sustained")
            .expect("sustained export")
            .call(&mut store, (entry, n, target))
            .expect("sustained")
    } else {
        let mut total = 0i32;
        while total < target {
            {
                let data = memory.data_mut(&mut store);
                for reg in 0..16u32 {
                    data[r_addr(reg) as usize..r_addr(reg) as usize + 4]
                        .copy_from_slice(&reset_regs[reg as usize].to_le_bytes());
                }
                data[cpsr_addr() as usize..cpsr_addr() as usize + 4]
                    .copy_from_slice(&0u32.to_le_bytes());
            }
            let before = i32::from_le_bytes(
                memory.data(&store)[budget_addr() as usize..budget_addr() as usize + 4]
                    .try_into()
                    .unwrap(),
            );
            run.call(&mut store, (entry, n)).expect("run");
            let data = memory.data(&store);
            let left = i32::from_le_bytes(
                data[budget_addr() as usize..budget_addr() as usize + 4]
                    .try_into()
                    .unwrap(),
            );
            let charged = if n == 0 { 0 } else { before.min(n) - left };
            total += charged;
            let fault = i32::from_le_bytes(
                data[fault_addr() as usize..fault_addr() as usize + 4]
                    .try_into()
                    .unwrap(),
            );
            if fault != 0 || charged <= 0 {
                break;
            }
        }
        total
    };

    let data = memory.data(&store);
    let mut state = ArmState::default();
    unsafe {
        let dst = &mut state as *mut ArmState as *mut u8;
        std::ptr::copy_nonoverlapping(
            data[STATE_BASE as usize..].as_ptr(),
            dst,
            size_of::<ArmState>(),
        );
    }
    (total, state, data.to_vec())
}

fn run_fused_sustained_case(
    module_code: &[u8],
    host: &Flat,
    initial: &ArmState,
    entry: i32,
    n: i32,
    target: i32,
) -> (i32, ArmState, Vec<u8>) {
    let engine = Engine::default();
    let mut store = Store::new(&engine, ());
    let memory =
        WasmMemory::new(&mut store, MemoryType::new(2, Some(2)).expect("type")).expect("memory");
    let data = memory.data_mut(&mut store);
    data[..host.0.len()].copy_from_slice(&host.0);
    let bytes = unsafe {
        std::slice::from_raw_parts(
            (initial as *const ArmState) as *const u8,
            size_of::<ArmState>(),
        )
    };
    data[STATE_BASE as usize..STATE_BASE as usize + bytes.len()].copy_from_slice(bytes);

    let mut linker = Linker::new(&engine);
    linker.define("env", "memory", memory).expect("define");
    let module = Module::new(&engine, module_code).expect("module validates");
    let instance = linker
        .instantiate(&mut store, &module)
        .expect("instantiate")
        .start(&mut store)
        .expect("start");
    let total = instance
        .get_typed_func::<(i32, i32, i32), i32>(&mut store, "run_sustained")
        .expect("sustained export")
        .call(&mut store, (entry, n, target))
        .expect("sustained");

    let data = memory.data(&store);
    let mut state = ArmState::default();
    unsafe {
        let dst = &mut state as *mut ArmState as *mut u8;
        std::ptr::copy_nonoverlapping(
            data[STATE_BASE as usize..].as_ptr(),
            dst,
            size_of::<ArmState>(),
        );
    }
    (total, state, data.to_vec())
}

#[test]
fn sustained_wrapper_matches_sequential_calls_until_target() {
    let program = kernels::countdown_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let core = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default()).expect("core");
    let mut reset_regs = [0u32; 16];
    reset_regs[2] = 3;
    let wrapper = compile_sustained_wrapper(&reset_regs, 0);
    let mut initial = ArmState::default();
    initial.jit_budget = 1_000;

    for target in [-1, 0, 1, 6, 7, 12, 13, 100] {
        for n in [0, 1, 5, 6, 7, 100, -1] {
            let expected = run_sustained_case(
                &core,
                None,
                &host,
                &initial,
                &reset_regs,
                kernels::CODE as i32,
                n,
                target,
            );
            let actual = run_sustained_case(
                &core,
                Some(&wrapper),
                &host,
                &initial,
                &reset_regs,
                kernels::CODE as i32,
                n,
                target,
            );
            assert_eq!(
                actual.0, expected.0,
                "work differs for target={target}, n={n}"
            );
            assert_eq!(
                actual.1.r, expected.1.r,
                "registers differ for target={target}, n={n}"
            );
            assert_eq!(
                actual.1.cpsr, expected.1.cpsr,
                "CPSR differs for target={target}, n={n}"
            );
            assert_eq!(
                actual.1.jit_budget, expected.1.jit_budget,
                "budget differs for target={target}, n={n}"
            );
            assert_eq!(
                actual.1.fault, expected.1.fault,
                "fault differs for target={target}, n={n}"
            );
            assert_eq!(
                actual.2, expected.2,
                "memory differs for target={target}, n={n}"
            );
        }
    }

    let exact = run_sustained_case(
        &core,
        Some(&wrapper),
        &host,
        &initial,
        &reset_regs,
        kernels::CODE as i32,
        100,
        13,
    );
    assert_eq!(
        exact.0, 18,
        "three six-instruction runs must reach the target"
    );
}

#[test]
fn sustained_wrapper_stops_at_first_fault() {
    let program = kernels::memcpy_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let core = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default()).expect("core");
    let mut reset_regs = [0u32; 16];
    reset_regs[0] = kernels::DST;
    reset_regs[1] = rynarmic::backend::wasm::RAM_SIZE;
    reset_regs[2] = 4;
    let wrapper = compile_sustained_wrapper(&reset_regs, 0);
    let mut initial = ArmState::default();
    initial.jit_budget = 1_000;
    initial.r[0] = reset_regs[0];
    initial.r[1] = reset_regs[1];
    initial.r[2] = reset_regs[2];

    let expected = run_sustained_case(
        &core,
        None,
        &host,
        &initial,
        &reset_regs,
        kernels::CODE as i32,
        100,
        100,
    );
    let actual = run_sustained_case(
        &core,
        Some(&wrapper),
        &host,
        &initial,
        &reset_regs,
        kernels::CODE as i32,
        100,
        100,
    );
    assert_eq!(expected.1.fault, 1, "reference must fault");
    assert_eq!(actual.0, expected.0, "faulting work must be charged once");
    assert_eq!(actual.1.r, expected.1.r);
    assert_eq!(actual.1.cpsr, expected.1.cpsr);
    assert_eq!(actual.1.jit_budget, expected.1.jit_budget);
    assert_eq!(actual.1.fault, expected.1.fault);
    assert_eq!(actual.2, expected.2);
}

#[test]
fn fused_sustained_driver_matches_sequential_calls_until_target() {
    let program = kernels::countdown_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let options = BatchOptions::default();
    let core = compile_batch_inline(&blocks, kernels::CODE, options).expect("core");
    let wrapper = compile_sustained_wrapper(&[0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 0);
    let fused = compile_batch_inline_sustained(
        &blocks,
        kernels::CODE,
        options,
        &[0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        0,
    )
    .expect("fused");
    let reset_regs = [0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut initial = ArmState::default();
    initial.jit_budget = 1_000;

    for target in [-1, 0, 1, 6, 7, 12, 13, 100] {
        for n in [0, 1, 5, 6, 7, 100, -1] {
            let expected = run_sustained_case(
                &core,
                None,
                &host,
                &initial,
                &reset_regs,
                kernels::CODE as i32,
                n,
                target,
            );
            let actual =
                run_fused_sustained_case(&fused, &host, &initial, kernels::CODE as i32, n, target);
            assert_eq!(
                actual.0, expected.0,
                "work differs for target={target}, n={n}"
            );
            assert_eq!(
                actual.1.r, expected.1.r,
                "registers differ for target={target}, n={n}"
            );
            assert_eq!(
                actual.1.cpsr, expected.1.cpsr,
                "CPSR differs for target={target}, n={n}"
            );
            assert_eq!(
                actual.1.jit_budget, expected.1.jit_budget,
                "budget differs for target={target}, n={n}"
            );
            assert_eq!(
                actual.1.fault, expected.1.fault,
                "fault differs for target={target}, n={n}"
            );
            assert_eq!(
                actual.2, expected.2,
                "memory differs for target={target}, n={n}"
            );
        }
    }
    assert!(
        fused.len() < core.len() + wrapper.len(),
        "fused driver {} B must be smaller than core+wrapper {} B",
        fused.len(),
        core.len() + wrapper.len()
    );
}

#[test]
fn fused_sustained_driver_stops_at_first_fault() {
    let program = kernels::memcpy_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let options = BatchOptions::default();
    let core = compile_batch_inline(&blocks, kernels::CODE, options).expect("core");
    let reset_regs = [
        kernels::DST,
        rynarmic::backend::wasm::RAM_SIZE,
        4,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    let fused = compile_batch_inline_sustained(&blocks, kernels::CODE, options, &reset_regs, 0)
        .expect("fused");
    let mut initial = ArmState::default();
    initial.jit_budget = 1_000;
    initial.r[0] = reset_regs[0];
    initial.r[1] = reset_regs[1];
    initial.r[2] = reset_regs[2];

    let expected = run_sustained_case(
        &core,
        None,
        &host,
        &initial,
        &reset_regs,
        kernels::CODE as i32,
        100,
        100,
    );
    let actual = run_fused_sustained_case(&fused, &host, &initial, kernels::CODE as i32, 100, 100);
    assert_eq!(expected.1.fault, 1, "reference must fault");
    assert_eq!(actual.0, expected.0, "faulting work must be charged once");
    assert_eq!(actual.1.r, expected.1.r);
    assert_eq!(actual.1.cpsr, expected.1.cpsr);
    assert_eq!(actual.1.jit_budget, expected.1.jit_budget);
    assert_eq!(actual.1.fault, expected.1.fault);
    assert_eq!(actual.2, expected.2);
}

#[test]
fn repeat_wrapper_matches_sequential_batch_calls() {
    let program = kernels::countdown_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let core = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default()).expect("core");
    let mut reset_regs = [0u32; 16];
    reset_regs[2] = 3;
    let wrapper = compile_repeat_wrapper(&reset_regs);
    let mut initial = ArmState::default();
    initial.jit_budget = 1_000;

    for reps in [0, 1, 2, 5] {
        for n in [0, 1, 2, 3, 4, 5, 9, 10, 100] {
            let expected = run_repeat_case(
                &core,
                None,
                &host,
                &initial,
                &reset_regs,
                kernels::CODE as i32,
                n,
                reps,
            );
            let actual = run_repeat_case(
                &core,
                Some(&wrapper),
                &host,
                &initial,
                &reset_regs,
                kernels::CODE as i32,
                n,
                reps,
            );
            assert_eq!(actual.0, expected.0, "work differs for reps={reps}, n={n}");
            if n == 100 {
                assert_eq!(
                    actual.0,
                    reps * 6,
                    "each countdown run must charge six instructions"
                );
            }
            assert_eq!(
                actual.1.r, expected.1.r,
                "registers differ for reps={reps}, n={n}"
            );
            assert_eq!(
                actual.1.cpsr, expected.1.cpsr,
                "CPSR differs for reps={reps}, n={n}"
            );
            assert_eq!(actual.1.jit_budget, expected.1.jit_budget);
            assert_eq!(actual.1.fault, expected.1.fault);
            assert_eq!(
                actual.2, expected.2,
                "memory differs for reps={reps}, n={n}"
            );
        }
    }
}

#[test]
fn repeat_wrapper_stops_at_first_fault() {
    let program = kernels::memcpy_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let core = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default()).expect("core");
    let mut reset_regs = [0u32; 16];
    reset_regs[0] = kernels::DST;
    reset_regs[1] = rynarmic::backend::wasm::RAM_SIZE;
    reset_regs[2] = 4;
    let wrapper = compile_repeat_wrapper(&reset_regs);
    let mut initial = ArmState::default();
    initial.jit_budget = 1_000;
    initial.r[0] = reset_regs[0];
    initial.r[1] = reset_regs[1];
    initial.r[2] = reset_regs[2];
    let direct = run_module_at(&core, &host, &initial, kernels::CODE, 100);
    assert_eq!(
        direct.1.fault, 1,
        "direct core must fault: pc={:#x}, budget={}, r0={:#x}, r1={:#x}, r2={}",
        direct.0, direct.1.jit_budget, direct.1.r[0], direct.1.r[1], direct.1.r[2]
    );
    let expected = run_repeat_case(
        &core,
        None,
        &host,
        &initial,
        &reset_regs,
        kernels::CODE as i32,
        100,
        3,
    );
    let actual = run_repeat_case(
        &core,
        Some(&wrapper),
        &host,
        &initial,
        &reset_regs,
        kernels::CODE as i32,
        100,
        3,
    );
    assert_eq!(
        expected.1.fault, 1,
        "reference fault={}, work={}, budget={}",
        expected.1.fault, expected.0, expected.1.jit_budget
    );
    assert_eq!(actual.0, expected.0, "faulting work must be charged once");
    assert_eq!(actual.1.r, expected.1.r);
    assert_eq!(actual.1.cpsr, expected.1.cpsr);
    assert_eq!(actual.1.jit_budget, expected.1.jit_budget);
    assert_eq!(actual.1.fault, expected.1.fault);
    assert_eq!(actual.2, expected.2);
}

#[test]
fn instruction_slices_match_interpreter_on_every_kernel() {
    for slice in [1, 7, 64] {
        kernels_agree_under(
            BatchOptions {
                slice_instructions: Some(slice),
                ..BatchOptions::default()
            },
            "sliced",
        );
    }
}

#[test]
fn instruction_slice_preserves_partial_count_and_budget() {
    let program = kernels::countdown_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let plain = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
        .expect("plain inline");
    let sliced = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            slice_instructions: Some(8),
            ..BatchOptions::default()
        },
    )
    .expect("sliced inline");
    assert_ne!(plain, sliced, "the slice switch must change emitted code");

    for n in [-1, 0, 1, 2, 3, 7, 8, 9, 65, 1_001] {
        let mut initial = ArmState::default();
        initial.r[2] = 5_000;
        initial.jit_budget = 1_000;
        initial.fault = 1;
        let (plain_pc, plain_state, _) = run_module(&plain, &host, &initial, n);
        let (sliced_pc, sliced_state, _) = run_module(&sliced, &host, &initial, n);
        assert_eq!(sliced_pc, plain_pc, "PC differs at n={n}");
        assert_eq!(sliced_state.r, plain_state.r, "registers differ at n={n}");
        assert_eq!(sliced_state.cpsr, plain_state.cpsr, "CPSR differs at n={n}");
        assert_eq!(
            sliced_state.jit_budget, plain_state.jit_budget,
            "budget differs at n={n}"
        );
        assert_eq!(
            sliced_state.fault, plain_state.fault,
            "fault differs at n={n}"
        );
    }
}

#[test]
fn instruction_slice_stops_at_fault_without_reentry() {
    let program = kernels::memcpy_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let plain = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
        .expect("plain inline");
    let sliced = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            slice_instructions: Some(5),
            ..BatchOptions::default()
        },
    )
    .expect("sliced inline");

    let mut initial = ArmState::default();
    initial.r[0] = kernels::DST;
    initial.r[1] = rynarmic::backend::wasm::RAM_SIZE;
    initial.r[2] = 4;
    initial.jit_budget = 1_000;
    let (plain_pc, plain_state, _) = run_module(&plain, &host, &initial, 1_000);
    let (sliced_pc, sliced_state, _) = run_module(&sliced, &host, &initial, 1_000);
    assert_eq!(sliced_pc, plain_pc);
    assert_eq!(sliced_state.r, plain_state.r);
    assert_eq!(sliced_state.cpsr, plain_state.cpsr);
    assert_eq!(sliced_state.jit_budget, plain_state.jit_budget);
    assert_ne!(sliced_state.fault, 0);
    assert_eq!(sliced_state.r[2], 4, "the fault must prevent re-entry");
}

#[test]
fn instruction_slice_preserves_cross_block_boundaries() {
    let program = kernels::cross_loop_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let plain = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
        .expect("plain inline");
    let sliced = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            slice_instructions: Some(5),
            ..BatchOptions::default()
        },
    )
    .expect("sliced inline");

    for entry in [kernels::CODE, kernels::CODE + 12] {
        for budget in 0..=50 {
            let mut initial = ArmState::default();
            initial.r[4] = 5;
            initial.jit_budget = budget;
            let (plain_pc, plain_state, _) =
                run_module_at(&plain, &host, &initial, entry, budget as i32);
            let (sliced_pc, sliced_state, _) =
                run_module_at(&sliced, &host, &initial, entry, budget as i32);
            assert_eq!(
                sliced_pc, plain_pc,
                "PC differs at entry {entry:#x}, budget {budget}"
            );
            assert_eq!(sliced_state.r, plain_state.r);
            assert_eq!(sliced_state.cpsr, plain_state.cpsr);
            assert_eq!(sliced_state.jit_budget, plain_state.jit_budget);
            assert_eq!(sliced_state.fault, plain_state.fault);
        }
    }
}

#[test]
fn instruction_slice_stops_on_an_empty_dispatch_slot() {
    let head = block(
        kernels::CODE,
        vec![IrOp::Jump {
            target: Value::Imm(kernels::CODE + 8),
        }],
        kernels::CODE + 4,
    );
    let tail = block(
        kernels::CODE + 12,
        vec![IrOp::Jump {
            target: Value::Imm(kernels::CODE + 16),
        }],
        kernels::CODE + 16,
    );
    let blocks = vec![head, tail];
    let host = Flat::new();
    let plain = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
        .expect("plain inline");
    let sliced = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            slice_instructions: Some(64),
            ..BatchOptions::default()
        },
    )
    .expect("sliced inline");

    let mut initial = ArmState::default();
    initial.jit_budget = 1_000;
    let (plain_pc, plain_state, _) = run_module(&plain, &host, &initial, 1_000);
    let (sliced_pc, sliced_state, _) = run_module(&sliced, &host, &initial, 1_000);
    assert_eq!(sliced_pc, plain_pc);
    assert_eq!(sliced_pc, kernels::CODE + 8);
    assert_eq!(sliced_state.r, plain_state.r);
    assert_eq!(sliced_state.cpsr, plain_state.cpsr);
    assert_eq!(sliced_state.jit_budget, plain_state.jit_budget);
    assert_eq!(sliced_state.fault, plain_state.fault);
}

#[test]
fn merged_memory_guards_match_interpreter_on_every_kernel() {
    kernels_agree_under(
        BatchOptions {
            merge_memory_guards: true,
            ..BatchOptions::default()
        },
        "merged-guards",
    );
}

#[test]
fn merged_memory_guards_preserve_fault_visibility() {
    type GuardCase = (Vec<u32>, Vec<(u32, u32)>);
    let cases: Vec<GuardCase> = vec![
        (
            kernels::memcpy_program(),
            vec![
                (0, 0),
                (0, 4),
                (0, 8),
                (0, 12),
                (0, 16),
                (4, 0),
                (8, 0),
                (12, 0),
                (16, 0),
                (32, 32),
            ]
            .into_iter()
            .flat_map(|(src, dst)| {
                [
                    rynarmic::backend::wasm::RAM_SIZE - 20 - src,
                    rynarmic::backend::wasm::RAM_SIZE - 16 - src,
                    rynarmic::backend::wasm::RAM_SIZE - 12 - src,
                    rynarmic::backend::wasm::RAM_SIZE - 8 - src,
                    rynarmic::backend::wasm::RAM_SIZE - 4 - src,
                    rynarmic::backend::wasm::RAM_SIZE - src,
                ]
                .into_iter()
                .map(move |src| (src, rynarmic::backend::wasm::RAM_SIZE - 20 - dst))
            })
            .collect(),
        ),
        (
            kernels::read4_program(),
            vec![(0, 0), (4, 0), (8, 0), (12, 0), (16, 0), (32, 0)]
                .into_iter()
                .map(|(src, dst)| {
                    (
                        rynarmic::backend::wasm::RAM_SIZE - 20 - src,
                        rynarmic::backend::wasm::RAM_SIZE - 20 - dst,
                    )
                })
                .collect(),
        ),
    ];

    for (program, positions) in cases {
        let mut host = Flat::new();
        host.load_program(&program, kernels::CODE);
        let mut translator = Flat::new();
        translator.0.copy_from_slice(&host.0);
        let blocks = reachable_blocks(&mut translator, &program);
        let plain = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                merge_memory_guards: false,
                ..BatchOptions::default()
            },
        )
        .expect("plain inline");
        let guarded = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                merge_memory_guards: true,
                ..BatchOptions::default()
            },
        )
        .expect("guarded inline");
        assert_ne!(
            plain, guarded,
            "the guard switch must change memory kernels"
        );

        for (src, dst) in positions {
            let mut initial = ArmState::default();
            initial.r[0] = dst;
            initial.r[1] = src;
            initial.r[2] = if program.len() == 11 { 4 } else { 1 };
            initial.jit_budget = 1_000;
            let (plain_pc, plain_state, plain_ram) = run_module(&plain, &host, &initial, 1_000);
            let (guarded_pc, guarded_state, guarded_ram) =
                run_module(&guarded, &host, &initial, 1_000);
            assert_eq!(
                guarded_pc, plain_pc,
                "PC differs at src={src:#x}, dst={dst:#x}"
            );
            assert_eq!(
                guarded_state.r, plain_state.r,
                "registers differ at src={src:#x}, dst={dst:#x}"
            );
            assert_eq!(guarded_state.cpsr, plain_state.cpsr);
            assert_eq!(guarded_state.jit_budget, plain_state.jit_budget);
            assert_eq!(guarded_state.fault, plain_state.fault);
            assert_eq!(
                guarded_ram, plain_ram,
                "RAM differs at src={src:#x}, dst={dst:#x}"
            );
        }
    }
}

#[test]
fn merged_memory_guards_reject_unsupported_shapes() {
    let load = |dst: u8, base: u8, offset: u32, pre_index: bool, writeback: bool| IrOp::Load {
        dst,
        address: Address::Register {
            base,
            offset: Value::Imm(offset),
            add: true,
        },
        size: MemSize::U32,
        signed: false,
        pre_index,
        writeback,
    };
    let cases = vec![
        vec![load(1, 1, 0, false, false), load(2, 1, 4, false, false)],
        vec![load(2, 1, 4, true, true), load(3, 1, 4, true, true)],
        vec![
            load(2, 1, u32::MAX, false, true),
            load(3, 1, 4, false, true),
        ],
    ];
    for ops in cases {
        let b = block(kernels::CODE, ops, kernels::CODE + 0x40);
        let blocks = vec![b];
        let plain = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                merge_memory_guards: false,
                ..BatchOptions::default()
            },
        )
        .expect("plain inline");
        let guarded = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                merge_memory_guards: true,
                ..BatchOptions::default()
            },
        )
        .expect("guarded inline");
        assert_eq!(
            plain, guarded,
            "unsupported memory shapes must stay unchanged"
        );
    }
}

#[test]
fn merged_memory_guards_preserve_nested_cond_faults() {
    let mut b = block(
        kernels::CODE,
        vec![
            IrOp::Cond { cond: 0x0, skip: 2 },
            IrOp::Load {
                dst: 3,
                address: Address::Register {
                    base: 1,
                    offset: Value::Imm(0),
                    add: true,
                },
                size: MemSize::U32,
                signed: false,
                pre_index: true,
                writeback: false,
            },
            IrOp::Load {
                dst: 4,
                address: Address::Register {
                    base: 1,
                    offset: Value::Imm(4),
                    add: true,
                },
                size: MemSize::U32,
                signed: false,
                pre_index: true,
                writeback: false,
            },
            IrOp::Jump {
                target: Value::Imm(kernels::CODE + 0x40),
            },
        ],
        kernels::CODE + 0x40,
    );
    b.has_cond = true;
    b.entry_flags = EntryFlags::NeedsMaterialized;
    b.instruction_count = 4;
    let blocks = vec![b];
    let host = Flat::new();
    let plain = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            merge_memory_guards: false,
            ..BatchOptions::default()
        },
    )
    .expect("plain inline");
    let guarded = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            merge_memory_guards: true,
            ..BatchOptions::default()
        },
    )
    .expect("guarded inline");
    assert_ne!(plain, guarded);

    for cond in [false, true] {
        let mut initial = ArmState::default();
        initial.r[1] = rynarmic::backend::wasm::RAM_SIZE - 4;
        initial.cpsr = Cpsr::from_bits(if cond { Cpsr::Z } else { 0 });
        initial.jit_budget = 100;
        let (plain_pc, plain_state, plain_ram) = run_module(&plain, &host, &initial, 100);
        let (guarded_pc, guarded_state, guarded_ram) = run_module(&guarded, &host, &initial, 100);
        assert_eq!(guarded_pc, plain_pc, "PC differs with cond={cond}");
        assert_eq!(
            guarded_state.r, plain_state.r,
            "registers differ with cond={cond}"
        );
        assert_eq!(guarded_state.cpsr, plain_state.cpsr);
        assert_eq!(guarded_state.jit_budget, plain_state.jit_budget);
        assert_eq!(guarded_state.fault, plain_state.fault);
        assert_eq!(guarded_ram, plain_ram);
    }
}

#[test]
fn merged_memory_writebacks_change_bytes_without_changing_execution() {
    let program = kernels::memcpy_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let plain = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            merge_memory_writebacks: false,
            ..BatchOptions::default()
        },
    )
    .expect("plain writebacks");
    let merged = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            merge_memory_writebacks: true,
            ..BatchOptions::default()
        },
    )
    .expect("merged writebacks");
    assert_ne!(
        plain, merged,
        "post-index writeback merging must change code"
    );

    let mut initial = ArmState::default();
    initial.r[0] = kernels::DST;
    initial.r[1] = kernels::SRC;
    initial.r[2] = 64;
    initial.jit_budget = 160;
    let (plain_pc, plain_state, plain_ram) = run_module(&plain, &host, &initial, 160);
    let (merged_pc, merged_state, merged_ram) = run_module(&merged, &host, &initial, 160);
    assert_eq!(merged_pc, plain_pc);
    assert_eq!(merged_state.r, plain_state.r);
    assert_eq!(merged_state.cpsr, plain_state.cpsr);
    assert_eq!(merged_state.jit_budget, plain_state.jit_budget);
    assert_eq!(merged_state.fault, plain_state.fault);
    assert_eq!(merged_ram, plain_ram);
}

#[test]
fn merged_memory_writebacks_match_interpreter_on_every_kernel() {
    kernels_agree_under(
        BatchOptions {
            merge_memory_writebacks: true,
            ..BatchOptions::default()
        },
        "merged-writebacks",
    );
}

#[test]
fn merged_memory_writebacks_preserve_fault_visibility() {
    let program = kernels::memcpy_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let plain = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            merge_memory_writebacks: false,
            ..BatchOptions::default()
        },
    )
    .expect("plain writebacks");
    let merged = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            merge_memory_writebacks: true,
            ..BatchOptions::default()
        },
    )
    .expect("merged writebacks");

    for src_tail in [20, 16, 12, 8, 4, 0] {
        for dst_tail in [20, 16, 12, 8, 4, 0] {
            let mut initial = ArmState::default();
            initial.r[0] = rynarmic::backend::wasm::RAM_SIZE - dst_tail;
            initial.r[1] = rynarmic::backend::wasm::RAM_SIZE - src_tail;
            initial.r[2] = 4;
            initial.jit_budget = 100;
            let (plain_pc, plain_state, plain_ram) = run_module(&plain, &host, &initial, 100);
            let (merged_pc, merged_state, merged_ram) = run_module(&merged, &host, &initial, 100);
            assert_eq!(
                merged_pc, plain_pc,
                "PC differs at src_tail={src_tail}, dst_tail={dst_tail}"
            );
            assert_eq!(
                merged_state.r, plain_state.r,
                "registers differ at src_tail={src_tail}, dst_tail={dst_tail}: {:?} vs {:?}",
                merged_state.r, plain_state.r
            );
            assert_eq!(merged_state.cpsr, plain_state.cpsr);
            assert_eq!(merged_state.jit_budget, plain_state.jit_budget);
            assert_eq!(merged_state.fault, plain_state.fault);
            assert_eq!(merged_ram, plain_ram);
            let should_fault = src_tail < 16 || dst_tail < 16;
            assert_eq!(
                plain_state.fault != 0,
                should_fault,
                "fault expectation differs at src_tail={src_tail}, dst_tail={dst_tail}"
            );
        }
    }
}

#[test]
fn merged_memory_writebacks_preserve_load_destination_aliasing() {
    let exit = kernels::CODE + 0x40;
    let mut b = block(
        kernels::CODE,
        vec![
            IrOp::Load {
                dst: 1,
                address: Address::Register {
                    base: 1,
                    offset: Value::Imm(4),
                    add: true,
                },
                size: MemSize::U32,
                signed: false,
                pre_index: false,
                writeback: true,
            },
            IrOp::Store {
                src: 3,
                address: Address::Register {
                    base: 2,
                    offset: Value::Imm(4),
                    add: true,
                },
                size: MemSize::U32,
                pre_index: false,
                writeback: true,
            },
            IrOp::Jump {
                target: Value::Imm(exit),
            },
        ],
        exit,
    );
    b.instruction_count = 3;
    let blocks = vec![b];
    let plain = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            merge_memory_writebacks: false,
            ..BatchOptions::default()
        },
    )
    .expect("plain writebacks");
    let merged = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            merge_memory_writebacks: true,
            ..BatchOptions::default()
        },
    )
    .expect("merged writebacks");
    assert_eq!(
        plain, merged,
        "self-aliasing load must disable the memory run"
    );

    let mut host = Flat::new();
    host.0[0x100..0x104].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    let mut initial = ArmState::default();
    initial.r[1] = 0x100;
    initial.r[2] = 0x200;
    initial.r[3] = 0x1234_5678;
    initial.jit_budget = 3;
    let (plain_pc, plain_state, plain_ram) = run_module(&plain, &host, &initial, 3);
    let (merged_pc, merged_state, merged_ram) = run_module(&merged, &host, &initial, 3);
    assert_eq!(merged_pc, plain_pc);
    assert_eq!(merged_pc, exit);
    assert_eq!(merged_state.r, plain_state.r);
    assert_eq!(merged_state.r[1], 0xDEAD_BEEF);
    assert_eq!(merged_state.r[2], 0x204);
    assert_eq!(merged_state.cpsr, plain_state.cpsr);
    assert_eq!(merged_state.jit_budget, plain_state.jit_budget);
    assert_eq!(merged_state.fault, plain_state.fault);
    assert_eq!(merged_ram, plain_ram);
}

#[test]
fn merged_memory_writebacks_reject_unsupported_shapes() {
    let store = |src: u8, base: u8, offset: u32, pre_index: bool| IrOp::Store {
        src,
        address: Address::Register {
            base,
            offset: Value::Imm(offset),
            add: true,
        },
        size: MemSize::U32,
        pre_index,
        writeback: true,
    };
    let cases = vec![
        vec![store(1, 1, 4, false), store(1, 1, 4, false)],
        vec![store(2, 1, 4, false), store(3, 2, 4, false)],
        vec![store(2, 1, 4, true), store(3, 1, 4, false)],
    ];
    for ops in cases {
        let blocks = vec![block(kernels::CODE, ops, kernels::CODE + 0x40)];
        let plain = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                merge_memory_writebacks: false,
                ..BatchOptions::default()
            },
        )
        .expect("plain writebacks");
        let merged = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                merge_memory_writebacks: true,
                ..BatchOptions::default()
            },
        )
        .expect("merged writebacks");
        assert_eq!(
            plain, merged,
            "unsupported writeback shapes must stay unchanged"
        );
    }

    let program = kernels::read4_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let plain = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            merge_memory_writebacks: false,
            ..BatchOptions::default()
        },
    )
    .expect("plain read4");
    let merged = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            merge_memory_writebacks: true,
            ..BatchOptions::default()
        },
    )
    .expect("merged read4");
    assert_eq!(plain, merged, "runs without writeback must stay unchanged");
}

#[test]
fn simd_memory_changes_memcpy_bytes_and_validates() {
    let program = kernels::memcpy_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let scalar = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
        .expect("scalar inline");
    let simd = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            simd_memory: true,
            ..BatchOptions::default()
        },
    )
    .expect("SIMD inline");
    assert_ne!(scalar, simd, "SIMD lowering must change memcpy code");
    Validator::new_with_features(WasmFeatures::default() | WasmFeatures::SIMD)
        .validate_all(&simd)
        .expect("SIMD module validates");
    let wat = wasmprinter::print_bytes(&simd).expect("print SIMD module");
    assert!(wat.contains("v128.load"));
    assert!(wat.contains("v128.store"));
    assert_eq!(wat.matches("i32x4.extract_lane").count(), 4);

    let sliced = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            simd_memory: true,
            slice_instructions: Some(8_192),
            ..BatchOptions::default()
        },
    )
    .expect("SIMD sliced inline");
    Validator::new_with_features(WasmFeatures::default() | WasmFeatures::SIMD)
        .validate_all(&sliced)
        .expect("SIMD sliced module validates");

    let program = kernels::read4_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let scalar = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
        .expect("scalar read4");
    let simd = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            simd_memory: true,
            ..BatchOptions::default()
        },
    )
    .expect("SIMD read4");
    assert_eq!(scalar, simd, "non-copy kernels must stay byte-identical");

    let no_guard_scalar = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            merge_memory_guards: false,
            ..BatchOptions::default()
        },
    )
    .expect("unguarded scalar read4");
    let no_guard_simd = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            merge_memory_guards: false,
            simd_memory: true,
            ..BatchOptions::default()
        },
    )
    .expect("unguarded SIMD read4");
    assert_eq!(
        no_guard_scalar, no_guard_simd,
        "SIMD requires merged guards"
    );
}

#[test]
fn simd_memory_finds_copy_after_prefix_and_keeps_scalar_tail() {
    let load = |dst: u8, base: u8, offset: u32, pre_index: bool, writeback: bool| IrOp::Load {
        dst,
        address: Address::Register {
            base,
            offset: Value::Imm(offset),
            add: true,
        },
        size: MemSize::U32,
        signed: false,
        pre_index,
        writeback,
    };
    let store = |src: u8, base: u8, offset: u32, pre_index: bool, writeback: bool| IrOp::Store {
        src,
        address: Address::Register {
            base,
            offset: Value::Imm(offset),
            add: true,
        },
        size: MemSize::U32,
        pre_index,
        writeback,
    };
    let regs = [3, 4, 5, 6];
    let mut prefix = vec![load(2, 1, 4, false, true)];
    for reg in regs {
        prefix.push(load(reg, 1, 4, false, true));
    }
    for reg in regs {
        prefix.push(store(reg, 0, 4, false, true));
    }
    let mut pre_index_tail = prefix.clone();
    pre_index_tail.push(load(7, 1, 4, true, false));
    pre_index_tail.push(store(7, 0, 4, true, false));

    for (name, ops) in [("prefix", prefix), ("pre-index-tail", pre_index_tail)] {
        let blocks = vec![block(kernels::CODE, ops, kernels::CODE + 0x40)];
        let simd = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                simd_memory: true,
                ..BatchOptions::default()
            },
        )
        .expect("SIMD inline");
        Validator::new_with_features(WasmFeatures::default() | WasmFeatures::SIMD)
            .validate_all(&simd)
            .expect("SIMD module validates");
        let wat = wasmprinter::print_bytes(&simd).expect("print SIMD module");
        assert!(wat.contains("v128.load"), "{name}: SIMD load missing");
        assert!(wat.contains("v128.store"), "{name}: SIMD store missing");
    }
}

#[test]
fn simd_memory_rejects_non_copy_shapes() {
    let copy_ops =
        |src: u8, dst: u8, regs: [u8; 4], store_regs: [u8; 4], offset: u32, pre_index: bool| {
            let mut ops = Vec::with_capacity(8);
            for reg in regs {
                ops.push(IrOp::Load {
                    dst: reg,
                    address: Address::Register {
                        base: src,
                        offset: Value::Imm(offset),
                        add: true,
                    },
                    size: MemSize::U32,
                    signed: false,
                    pre_index,
                    writeback: true,
                });
            }
            for reg in store_regs {
                ops.push(IrOp::Store {
                    src: reg,
                    address: Address::Register {
                        base: dst,
                        offset: Value::Imm(offset),
                        add: true,
                    },
                    size: MemSize::U32,
                    pre_index,
                    writeback: true,
                });
            }
            ops
        };
    let cases = vec![
        copy_ops(1, 0, [3, 4, 5, 6], [4, 3, 5, 6], 4, false),
        copy_ops(1, 0, [3, 3, 5, 6], [3, 3, 5, 6], 4, false),
        copy_ops(1, 0, [3, 4, 5, 6], [3, 4, 5, 6], 2, false),
        copy_ops(1, 0, [3, 4, 5, 6], [3, 4, 5, 6], 4, true),
        copy_ops(1, 1, [3, 4, 5, 6], [3, 4, 5, 6], 4, false),
    ];
    for ops in cases {
        let blocks = vec![block(kernels::CODE, ops, kernels::CODE + 0x40)];
        let scalar = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
            .expect("scalar inline");
        let simd = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                simd_memory: true,
                ..BatchOptions::default()
            },
        )
        .expect("SIMD inline");
        assert_eq!(scalar, simd, "non-copy shapes must not enable SIMD");
    }
}

#[test]
fn inline_batch_fault_preserves_unwritten_register_values() {
    let program = kernels::memcpy_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let code = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
        .expect("inline batch");
    let mut initial = ArmState {
        jit_budget: 100,
        ..ArmState::default()
    };
    initial.r[0] = kernels::DST;
    initial.r[1] = rynarmic::backend::wasm::RAM_SIZE;
    initial.r[2] = 4;
    initial.r[3] = 0x1111_1111;
    initial.r[4] = 0x2222_2222;
    initial.r[5] = 0x3333_3333;
    initial.r[6] = 0x4444_4444;
    let (pc, state, _) = run_module(&code, &host, &initial, 100);
    assert_eq!(pc, kernels::CODE);
    assert_eq!(state.fault, 1);
    assert_eq!(state.r[3], initial.r[3]);
    assert_eq!(state.r[4], initial.r[4]);
    assert_eq!(state.r[5], initial.r[5]);
    assert_eq!(state.r[6], initial.r[6]);
}

#[test]
fn deferred_simd_extracts_move_lanes_after_store() {
    let program = kernels::memcpy_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let immediate = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            simd_memory: true,
            ..BatchOptions::default()
        },
    )
    .expect("immediate SIMD");
    let deferred = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            simd_memory: true,
            defer_simd_extracts: true,
            ..BatchOptions::default()
        },
    )
    .expect("deferred SIMD");
    assert_ne!(immediate, deferred);
    Validator::new_with_features(WasmFeatures::default() | WasmFeatures::SIMD)
        .validate_all(&deferred)
        .expect("deferred SIMD validates");
    let immediate_wat = wasmprinter::print_bytes(&immediate).expect("print immediate SIMD");
    let deferred_wat = wasmprinter::print_bytes(&deferred).expect("print deferred SIMD");
    assert!(
        immediate_wat.find("i32x4.extract_lane").unwrap()
            < immediate_wat.find("v128.store").unwrap()
    );
    assert!(
        deferred_wat.find("v128.store").unwrap() < deferred_wat.find("i32x4.extract_lane").unwrap()
    );
}

#[test]
fn deferred_simd_extracts_reject_register_access_across_iterations() {
    let load = |dst: u8| IrOp::Load {
        dst,
        address: Address::Register {
            base: 1,
            offset: Value::Imm(4),
            add: true,
        },
        size: MemSize::U32,
        signed: false,
        pre_index: false,
        writeback: true,
    };
    let store = |src: u8| IrOp::Store {
        src,
        address: Address::Register {
            base: 0,
            offset: Value::Imm(4),
            add: true,
        },
        size: MemSize::U32,
        pre_index: false,
        writeback: true,
    };
    let regs = [3, 4, 5, 6];
    let mut copy = Vec::new();
    for reg in regs {
        copy.push(load(reg));
    }
    for reg in regs {
        copy.push(store(reg));
    }
    let read_lane = IrOp::Alu {
        op: AluOp::Mov,
        dst: Some(7),
        a: Value::Reg(3),
        b: None,
        set_flags: false,
    };
    let write_lane = IrOp::Alu {
        op: AluOp::Mov,
        dst: Some(3),
        a: Value::Imm(0),
        b: None,
        set_flags: false,
    };
    let mut tail_read = copy.clone();
    tail_read.push(read_lane);
    let mut prefix_read = vec![read_lane];
    prefix_read.extend(copy.clone());
    let mut tail_write = copy;
    tail_write.push(write_lane);

    for (name, mut ops) in [
        ("tail-read", tail_read),
        ("prefix-read", prefix_read),
        ("tail-write", tail_write),
    ] {
        ops.push(IrOp::Alu {
            op: AluOp::Sub,
            dst: Some(2),
            a: Value::Reg(2),
            b: Some(Value::Imm(1)),
            set_flags: true,
        });
        ops.push(IrOp::BranchConditional {
            cond: 0x1,
            target: Value::Imm(kernels::CODE),
        });
        let mut b = block(kernels::CODE, ops, kernels::CODE + 0x40);
        b.instruction_count = b.ops.len() as u32;
        let blocks = vec![b];
        let deferred = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                simd_memory: true,
                defer_simd_extracts: true,
                ..BatchOptions::default()
            },
        )
        .expect("deferred SIMD");
        let wat = wasmprinter::print_bytes(&deferred).expect("print deferred SIMD");
        assert!(
            wat.find("i32x4.extract_lane").unwrap() < wat.find("v128.store").unwrap(),
            "{name} must force eager extraction"
        );
    }
}

#[test]
fn fused_call_returns_change_bytes_and_match_across_budgets() {
    let program = kernels::call_program_with_function();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let plain = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            fuse_call_returns: false,
            ..BatchOptions::default()
        },
    )
    .expect("plain call");
    let fused = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            fuse_call_returns: true,
            ..BatchOptions::default()
        },
    )
    .expect("fused call");
    assert_ne!(plain, fused, "static call/return fusion must change code");

    for entry in [kernels::CODE, kernels::CODE + 0x10, kernels::CODE + 0x40] {
        for budget in [0, 1, 3, 4, 6, 7, 8, 13, 14, 21, 100, 1_402] {
            let mut initial = ArmState {
                jit_budget: 1_000,
                ..ArmState::default()
            };
            initial.r[0] = 10;
            initial.r[4] = 5;
            initial.r[5] = 7;
            initial.r[14] = 0xDEAD_BEEF;
            let (plain_pc, plain_state, plain_ram) =
                run_module_at(&plain, &host, &initial, entry, budget);
            let (fused_pc, fused_state, fused_ram) =
                run_module_at(&fused, &host, &initial, entry, budget);
            assert_eq!(
                fused_pc, plain_pc,
                "PC differs at entry {entry:#x}, n={budget}"
            );
            assert_eq!(
                fused_state.r, plain_state.r,
                "registers differ at entry {entry:#x}, n={budget}"
            );
            assert_eq!(fused_state.cpsr, plain_state.cpsr);
            assert_eq!(fused_state.jit_budget, plain_state.jit_budget);
            assert_eq!(fused_state.fault, plain_state.fault);
            assert_eq!(fused_ram, plain_ram);
        }
    }

    let program = kernels::memcpy_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let plain = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
        .expect("plain memcpy");
    let fused = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            fuse_call_returns: true,
            ..BatchOptions::default()
        },
    )
    .expect("fused memcpy");
    assert_eq!(plain, fused, "non-call kernels must stay byte-identical");
}

#[test]
fn fused_call_return_budget_exit_materializes_deferred_flags() {
    let program = kernels::call_program_with_function();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let mut blocks = reachable_blocks(&mut translator, &program);
    for block in &mut blocks {
        if block.start_pc == kernels::CODE + 0x40 {
            for op in &mut block.ops {
                if let IrOp::Alu {
                    op: AluOp::Add,
                    set_flags,
                    ..
                } = op
                {
                    *set_flags = true;
                }
            }
        }
    }
    let plain = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            fuse_call_returns: false,
            ..BatchOptions::default()
        },
    )
    .expect("plain call");
    let fused = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            fuse_call_returns: true,
            ..BatchOptions::default()
        },
    )
    .expect("fused call");
    assert_ne!(plain, fused);
    for entry in [kernels::CODE + 8, kernels::CODE + 0x40] {
        for budget in 4..8 {
            let mut initial = ArmState {
                jit_budget: 1_000,
                ..ArmState::default()
            };
            initial.cpsr = Cpsr::from_bits(0x13);
            initial.r[0] = 0x7fff_ffff;
            initial.r[4] = 0x7fff_ffff;
            let (plain_pc, plain_state, _) = run_module_at(&plain, &host, &initial, entry, budget);
            let (fused_pc, fused_state, _) = run_module_at(&fused, &host, &initial, entry, budget);
            assert_eq!(fused_pc, plain_pc, "PC differs at n={budget}");
            assert_eq!(
                fused_state.r, plain_state.r,
                "registers differ at n={budget}"
            );
            if entry == kernels::CODE + 8 && budget == 4 {
                assert_ne!(
                    plain_state.cpsr.bits() & 0xf000_0000,
                    0,
                    "witness must write flags"
                );
            }
            assert_eq!(
                fused_state.cpsr, plain_state.cpsr,
                "CPSR differs at entry {entry:#x}, n={budget}"
            );
        }
    }
}

#[test]
fn call_return_fusion_rejects_faulting_callee() {
    let call = block(
        kernels::CODE,
        vec![
            IrOp::Alu {
                op: AluOp::Mov,
                dst: Some(14),
                a: Value::Imm(kernels::CODE + 0x10),
                b: None,
                set_flags: false,
            },
            IrOp::Jump {
                target: Value::Imm(kernels::CODE + 0x40),
            },
        ],
        kernels::CODE + 0x10,
    );
    let callee = block(
        kernels::CODE + 0x40,
        vec![
            IrOp::Load {
                dst: 0,
                address: Address::Register {
                    base: 1,
                    offset: Value::Imm(0),
                    add: true,
                },
                size: MemSize::U32,
                signed: false,
                pre_index: true,
                writeback: false,
            },
            IrOp::JumpExchange {
                target: Value::Reg(14),
            },
        ],
        kernels::CODE + 0x48,
    );
    let returned = block(
        kernels::CODE + 0x10,
        vec![IrOp::Jump {
            target: Value::Imm(kernels::CODE + 0x10),
        }],
        kernels::CODE + 0x14,
    );
    let blocks = vec![call, callee, returned];
    let plain = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            fuse_call_returns: false,
            ..BatchOptions::default()
        },
    )
    .expect("plain call");
    let fused = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            fuse_call_returns: true,
            ..BatchOptions::default()
        },
    )
    .expect("fused call");
    assert_eq!(plain, fused, "a faulting callee must keep its own fault PC");
}

#[test]
fn branchless_cond_alu_changes_udiv_bytes_and_matches_across_budgets() {
    let program = kernels::udiv_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let plain =
        compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default()).expect("plain udiv");
    let selected = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            branchless_cond_alu: true,
            ..BatchOptions::default()
        },
    )
    .expect("branchless udiv");
    assert_ne!(plain, selected, "branchless Cond ALU must change code");
    assert!(
        selected.len() < plain.len(),
        "select lowering should shrink udiv"
    );
    let plain_wat = wasmprinter::print_bytes(&plain).expect("print plain udiv");
    let selected_wat = wasmprinter::print_bytes(&selected).expect("print selected udiv");
    assert_eq!(plain_wat.matches("select").count(), 0);
    assert!(
        selected_wat.matches("select").count() >= 2,
        "the conditional subtract/add pair must lower to two selects"
    );

    for (dividend, divisor) in [
        (0, 1),
        (1, 1),
        (100_000, 7),
        (0x7fff_ffff, 3),
        (0x8000_0000, 0x7fff_ffff),
        (0xffff_ffff, 0xffff_ffff),
        (0xffff_ffff, 0),
    ] {
        for entry in [kernels::CODE, kernels::CODE + 0xc] {
            for budget in [0, 1, 3, 4, 11, 12, 13, 21, 100, 292, 293] {
                let mut initial = ArmState {
                    jit_budget: 10_000,
                    ..ArmState::default()
                };
                initial.r[0] = dividend;
                initial.r[1] = divisor;
                let (plain_pc, plain_state, plain_ram) =
                    run_module_at(&plain, &host, &initial, entry, budget);
                let (selected_pc, selected_state, selected_ram) =
                    run_module_at(&selected, &host, &initial, entry, budget);
                assert_eq!(
                    selected_pc, plain_pc,
                    "PC differs for {dividend:#x}/{divisor:#x} at {entry:#x}, n={budget}"
                );
                assert_eq!(selected_state.r, plain_state.r);
                assert_eq!(selected_state.cpsr, plain_state.cpsr);
                assert_eq!(selected_state.jit_budget, plain_state.jit_budget);
                assert_eq!(selected_state.fault, plain_state.fault);
                assert_eq!(selected_ram, plain_ram);
            }
        }
    }
}

#[test]
fn branchless_cond_alu_leaves_other_kernels_byte_identical() {
    for program in [
        kernels::countdown_program(),
        kernels::read4_program(),
        kernels::memcpy_program(),
        kernels::cross_loop_program(),
    ] {
        let mut host = Flat::new();
        host.load_program(&program, kernels::CODE);
        let mut translator = Flat::new();
        translator.0.copy_from_slice(&host.0);
        let blocks = reachable_blocks(&mut translator, &program);
        let plain = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
            .expect("plain kernel");
        let selected = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                branchless_cond_alu: true,
                ..BatchOptions::default()
            },
        )
        .expect("selected kernel");
        assert_eq!(
            plain, selected,
            "kernels without a selectable pair must not change"
        );
    }
}

#[test]
fn branchless_cond_alu_matches_interpreter_on_every_kernel() {
    kernels_agree_under(
        BatchOptions {
            branchless_cond_alu: true,
            ..BatchOptions::default()
        },
        "branchless Cond ALU",
    );
}

#[test]
fn branchless_cond_alu_matches_every_condition_and_register_dependency() {
    let host = Flat::new();
    let target = kernels::CODE + 0x100;
    for cond in 0..16 {
        let mut b = block(
            kernels::CODE,
            vec![
                IrOp::Alu {
                    op: AluOp::Cmp,
                    dst: None,
                    a: Value::Reg(0),
                    b: Some(Value::Reg(1)),
                    set_flags: true,
                },
                IrOp::Cond { cond, skip: 1 },
                IrOp::Alu {
                    op: AluOp::Add,
                    dst: Some(2),
                    a: Value::Reg(2),
                    b: Some(Value::Reg(3)),
                    set_flags: false,
                },
                IrOp::Cond { cond, skip: 1 },
                IrOp::Alu {
                    op: AluOp::Sub,
                    dst: Some(2),
                    a: Value::Reg(2),
                    b: Some(Value::Imm(1)),
                    set_flags: false,
                },
                IrOp::Jump {
                    target: Value::Imm(target),
                },
            ],
            target,
        );
        b.instruction_count = b.ops.len() as u32;
        b.has_cond = true;
        let blocks = vec![b];
        let plain = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
            .expect("plain conditions");
        let selected = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                branchless_cond_alu: true,
                ..BatchOptions::default()
            },
        )
        .expect("selected conditions");
        assert_ne!(plain, selected, "condition {cond} must lower to select");
        for (a, b) in [
            (0, 0),
            (0x7fff_ffff, 1),
            (0x8000_0000, 0x7fff_ffff),
            (0xffff_ffff, 0),
        ] {
            for budget in 0..=6 {
                let mut initial = ArmState {
                    jit_budget: 1_000,
                    ..ArmState::default()
                };
                initial.r[0] = a;
                initial.r[1] = b;
                initial.r[2] = 0x1234_5678;
                initial.r[3] = 0x8765_4321;
                let (plain_pc, plain_state, _) =
                    run_module_at(&plain, &host, &initial, kernels::CODE, budget);
                let (selected_pc, selected_state, _) =
                    run_module_at(&selected, &host, &initial, kernels::CODE, budget);
                assert_eq!(selected_pc, plain_pc, "PC differs for condition {cond}");
                assert_eq!(
                    selected_state.r, plain_state.r,
                    "registers differ for {cond}"
                );
                assert_eq!(
                    selected_state.cpsr, plain_state.cpsr,
                    "CPSR differs for {cond}"
                );
                assert_eq!(selected_state.jit_budget, plain_state.jit_budget);
            }
        }
    }
}

#[test]
fn branchless_cond_alu_rejects_unsafe_guard_shapes() {
    let add = IrOp::Alu {
        op: AluOp::Add,
        dst: Some(2),
        a: Value::Reg(2),
        b: Some(Value::Imm(1)),
        set_flags: false,
    };
    let mut shapes = vec![
        (
            "multi-op",
            vec![
                IrOp::Cond { cond: 2, skip: 2 },
                add,
                add,
                IrOp::Cond { cond: 2, skip: 1 },
                add,
            ],
        ),
        (
            "flag-write",
            vec![
                IrOp::Cond { cond: 2, skip: 1 },
                IrOp::Alu {
                    op: AluOp::Add,
                    dst: Some(2),
                    a: Value::Reg(2),
                    b: Some(Value::Imm(1)),
                    set_flags: true,
                },
                IrOp::Cond { cond: 2, skip: 1 },
                add,
            ],
        ),
        (
            "pc-write",
            vec![
                IrOp::Cond { cond: 2, skip: 1 },
                IrOp::Alu {
                    op: AluOp::Add,
                    dst: Some(15),
                    a: Value::Reg(2),
                    b: Some(Value::Imm(1)),
                    set_flags: false,
                },
                IrOp::Cond { cond: 2, skip: 1 },
                add,
            ],
        ),
        (
            "different-condition",
            vec![
                IrOp::Cond { cond: 2, skip: 1 },
                add,
                IrOp::Cond { cond: 3, skip: 1 },
                add,
            ],
        ),
        (
            "faulting-load",
            vec![
                IrOp::Cond { cond: 2, skip: 1 },
                IrOp::Load {
                    dst: 2,
                    address: Address::Register {
                        base: 1,
                        offset: Value::Imm(0),
                        add: true,
                    },
                    size: MemSize::U32,
                    signed: false,
                    pre_index: true,
                    writeback: false,
                },
                IrOp::Cond { cond: 2, skip: 1 },
                add,
            ],
        ),
    ];
    for (name, ops) in shapes.drain(..) {
        let target = kernels::CODE + 0x100;
        let mut ops = ops;
        ops.push(IrOp::Jump {
            target: Value::Imm(target),
        });
        let mut b = block(kernels::CODE, ops, target);
        b.instruction_count = b.ops.len() as u32;
        b.has_cond = true;
        let blocks = vec![b];
        let plain = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
            .expect("plain rejected shape");
        let selected = compile_batch_inline(
            &blocks,
            kernels::CODE,
            BatchOptions {
                branchless_cond_alu: true,
                ..BatchOptions::default()
            },
        )
        .expect("selected rejected shape");
        assert_eq!(plain, selected, "{name} guard must not be selected");
    }
}

#[test]
fn fused_cond_regions_change_bytes_and_match_across_budgets() {
    let program = kernels::udiv_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let plain =
        compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default()).expect("plain udiv");
    let fused = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            fuse_cond_regions: true,
            ..BatchOptions::default()
        },
    )
    .expect("fused udiv");
    assert_ne!(plain, fused, "same-condition Cond fusion must change code");
    assert!(
        fused.len() < plain.len(),
        "Cond fusion should not grow the module"
    );
    let plain_wat = wasmprinter::print_bytes(&plain).expect("print plain udiv");
    let fused_wat = wasmprinter::print_bytes(&fused).expect("print fused udiv");
    assert!(
        fused_wat.matches("i32.const 536870912").count()
            < plain_wat.matches("i32.const 536870912").count(),
        "the duplicate CS guard must disappear"
    );

    for budget in [0, 1, 8, 9, 10, 11, 12, 13, 21, 22, 23, 24, 100, 292] {
        let mut initial = ArmState {
            jit_budget: 1_000,
            ..ArmState::default()
        };
        initial.r[0] = 100_000;
        initial.r[1] = 7;
        let (plain_pc, plain_state, plain_ram) = run_module(&plain, &host, &initial, budget);
        let (fused_pc, fused_state, fused_ram) = run_module(&fused, &host, &initial, budget);
        assert_eq!(fused_pc, plain_pc, "PC differs at n={budget}");
        assert_eq!(
            fused_state.r, plain_state.r,
            "registers differ at n={budget}"
        );
        assert_eq!(fused_state.cpsr, plain_state.cpsr);
        assert_eq!(fused_state.jit_budget, plain_state.jit_budget);
        assert_eq!(fused_state.fault, plain_state.fault);
        assert_eq!(fused_ram, plain_ram);
    }
}

#[test]
fn cond_region_fusion_rejects_flag_writing_guards() {
    let ops = vec![
        IrOp::Alu {
            op: AluOp::Cmp,
            dst: None,
            a: Value::Reg(0),
            b: Some(Value::Reg(1)),
            set_flags: true,
        },
        IrOp::Cond { cond: 2, skip: 1 },
        IrOp::Alu {
            op: AluOp::Sub,
            dst: Some(2),
            a: Value::Reg(0),
            b: Some(Value::Reg(1)),
            set_flags: true,
        },
        IrOp::Cond { cond: 2, skip: 1 },
        IrOp::Alu {
            op: AluOp::Add,
            dst: Some(3),
            a: Value::Reg(3),
            b: Some(Value::Imm(1)),
            set_flags: false,
        },
        IrOp::Jump {
            target: Value::Imm(kernels::CODE + 0x40),
        },
    ];
    let blocks = vec![block(kernels::CODE, ops, kernels::CODE + 0x40)];
    let plain =
        compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default()).expect("plain Cond");
    let fused = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            fuse_cond_regions: true,
            ..BatchOptions::default()
        },
    )
    .expect("fused Cond");
    assert_eq!(plain, fused, "a flag-writing guard must not be fused");
}

#[test]
fn slim_flag_bits_change_bytes_without_changing_execution() {
    let program = kernels::cross_loop_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let plain = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            slim_flag_bits: false,
            merge_memory_guards: false,
            ..BatchOptions::default()
        },
    )
    .expect("plain inline");
    let slim = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            slim_flag_bits: true,
            ..BatchOptions::default()
        },
    )
    .expect("slim inline");
    assert_ne!(plain, slim, "slim flag reads must change emitted code");

    let mut initial = ArmState::default();
    initial.r[4] = 5;
    initial.jit_budget = 23;
    let (plain_pc, plain_state, _) = run_module(&plain, &host, &initial, 23);
    let (slim_pc, slim_state, _) = run_module(&slim, &host, &initial, 23);
    assert_eq!(slim_pc, plain_pc);
    assert_eq!(slim_state.r, plain_state.r);
    assert_eq!(slim_state.cpsr, plain_state.cpsr);
    assert_eq!(slim_state.jit_budget, plain_state.jit_budget);
    assert_eq!(slim_state.fault, plain_state.fault);
}

#[test]
fn slim_flag_bits_match_interpreter_on_every_kernel() {
    kernels_agree_under(
        BatchOptions {
            slim_flag_bits: true,
            ..BatchOptions::default()
        },
        "slim-flags",
    );
}

#[test]
fn branch_hints_change_bytes_without_changing_execution() {
    let program = kernels::countdown_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let plain = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
        .expect("plain inline");
    let hinted = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            branch_hints: true,
            ..BatchOptions::default()
        },
    )
    .expect("hinted inline");
    assert_ne!(plain, hinted, "branch hints must add module metadata");
    let wat = wasmprinter::print_bytes(&hinted).expect("print hinted module");
    assert!(wat.contains("@metadata.code.branch_hint"));

    let mut initial = ArmState::default();
    initial.r[2] = 5_000;
    initial.jit_budget = 1_000;
    let (plain_pc, plain_state, _) = run_module(&plain, &host, &initial, 1_000);
    let (hinted_pc, hinted_state, _) = run_module(&hinted, &host, &initial, 1_000);
    assert_eq!(hinted_pc, plain_pc);
    assert_eq!(hinted_state.r, plain_state.r);
    assert_eq!(hinted_state.cpsr, plain_state.cpsr);
    assert_eq!(hinted_state.jit_budget, plain_state.jit_budget);
    assert_eq!(hinted_state.fault, plain_state.fault);
}

#[test]
fn branch_hints_match_interpreter_on_every_kernel() {
    kernels_agree_under(
        BatchOptions {
            branch_hints: true,
            ..BatchOptions::default()
        },
        "branch-hints",
    );
}

#[test]
fn zero_instruction_slice_is_rejected() {
    let program = kernels::countdown_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let error = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            slice_instructions: Some(0),
            ..BatchOptions::default()
        },
    )
    .expect_err("a zero slice cannot make progress");
    assert_eq!(error.0, "zero instruction slice");
}

#[test]
fn oversized_instruction_slice_is_rejected() {
    let program = kernels::countdown_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    let error = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            slice_instructions: Some(i32::MAX as u32 + 1),
            ..BatchOptions::default()
        },
    )
    .expect_err("a slice outside the signed budget range cannot make progress");
    assert_eq!(error.0, "instruction slice exceeds signed budget");
}

/// A self-looping block is the hot path of every kernel, so the per-trip `loop`
/// variant must agree with the plain dispatch on *partial* trips too: the budget
/// can run out in the middle of a trip, and then the block's own PC must come
/// back with the budget spent.
#[test]
fn fused_inline_matches_the_batch_on_a_self_loop() {
    let program = kernels::countdown_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);

    let plain = compile_batch(&blocks, kernels::CODE).expect("batch");
    let fused = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            fuse_self_loops: true,
            ..BatchOptions::default()
        },
    )
    .expect("fused inline");

    // 2, 3 and 7 straddle the two-instruction block, so at least one budget ends
    // mid-trip; the larger ones check that a long trip is charged every time.
    for budget in [2u32, 3, 7, 1_000, 1_023] {
        let mut initial = ArmState::default();
        initial.r[2] = 5_000_000;
        initial.jit_budget = budget;

        let (pc_plain, plain_state, _) = run_module(&plain, &host, &initial, budget as i32);
        let (pc_fused, fused_state, _) = run_module(&fused, &host, &initial, budget as i32);

        assert_eq!(pc_plain, pc_fused, "post-run PC differs at budget {budget}");
        assert_eq!(
            plain_state.r,
            fused_state.r,
            "registers differ at budget {budget}\n{}\n{}",
            reg_dump(plain_state.r),
            reg_dump(fused_state.r)
        );
        assert_eq!(
            plain_state.jit_budget, fused_state.jit_budget,
            "budget field differs at budget {budget}"
        );
        assert!(
            (fused_state.jit_budget as i32) <= 0,
            "the budget should be spent at budget {budget}: {}",
            fused_state.jit_budget
        );
        // The trip count is exactly the number of whole blocks the budget paid for.
        let trips = (budget + 1) / 2;
        assert_eq!(
            fused_state.r[2],
            5_000_000 - trips,
            "trip count wrong at budget {budget}"
        );
    }
}

/// A real two-block cycle: A conditionally exits forward and otherwise falls
/// through to B; B jumps back to A. The guard in A must run only on iterations
/// that continue, and the budget may stop at either original block boundary.
#[test]
fn cross_block_loop_preserves_guards_and_per_block_budget() {
    const HEAD: u32 = kernels::CODE;
    const TAIL: u32 = kernels::CODE + 4;
    const EXIT: u32 = kernels::CODE + 8;
    let mut head = block(
        HEAD,
        vec![
            IrOp::Cond { cond: 0x1, skip: 1 },
            IrOp::Alu {
                op: AluOp::Add,
                dst: Some(2),
                a: Value::Reg(2),
                b: Some(Value::Imm(1)),
                set_flags: false,
            },
            IrOp::BranchConditional {
                cond: 0x0,
                target: Value::Imm(EXIT),
            },
        ],
        TAIL,
    );
    head.terminal_pc = HEAD + 8;
    head.instruction_count = 3;
    head.has_cond = true;
    head.entry_flags = EntryFlags::NeedsMaterialized;
    let mut tail = block(
        TAIL,
        vec![
            IrOp::Alu {
                op: AluOp::Sub,
                dst: Some(3),
                a: Value::Reg(3),
                b: Some(Value::Imm(1)),
                set_flags: true,
            },
            IrOp::Jump {
                target: Value::Imm(HEAD),
            },
        ],
        EXIT,
    );
    tail.terminal_pc = TAIL + 4;
    tail.instruction_count = 2;
    let blocks = vec![head, tail];
    let host = Flat::new();
    let plain = compile_batch_inline(
        &blocks,
        HEAD,
        BatchOptions {
            fuse_self_loops: true,
            fuse_cross_loops: false,
            selective_flags: true,
            deferred_flags: true,
            slice_instructions: None,
            branch_hints: false,
            slim_flag_bits: false,
            merge_memory_guards: false,
            merge_memory_writebacks: false,
            simd_memory: false,
            defer_simd_extracts: false,
            fuse_call_returns: false,
            fuse_cond_regions: false,
            branchless_cond_alu: false,
            specialize_loop_tail: false,
            native_wasm_div: false,
            wasm_div_helper: 0,
            wasm_div_charge: 0,
        },
    )
    .expect("plain inline");
    let fused = compile_batch_inline(
        &blocks,
        HEAD,
        BatchOptions {
            fuse_cross_loops: true,
            ..BatchOptions::default()
        },
    )
    .expect("fused inline");
    assert_ne!(plain, fused, "the fusion switch must change emitted code");
    let plain_wat = wasmprinter::print_bytes(&plain).expect("print plain");
    let fused_wat = wasmprinter::print_bytes(&fused).expect("print fused");
    assert_eq!(
        fused_wat.matches("loop ;;").count(),
        plain_wat.matches("loop ;;").count() + 1,
        "the two-block cycle must add an arm-local wasm loop"
    );

    for rounds in [1u32, 2, 5] {
        for budget in 0..=3 + rounds * 5 + 2 {
            let mut initial = ArmState::default();
            initial.r[2] = 100;
            initial.r[3] = rounds;
            initial.jit_budget = budget;
            let (plain_pc, plain_state, _) = run_module(&plain, &host, &initial, budget as i32);
            let (fused_pc, fused_state, _) = run_module(&fused, &host, &initial, budget as i32);
            assert_eq!(
                fused_pc, plain_pc,
                "PC differs at rounds {rounds}, budget {budget}"
            );
            assert_eq!(
                fused_state.r, plain_state.r,
                "registers differ at rounds {rounds}, budget {budget}"
            );
            assert_eq!(
                fused_state.cpsr, plain_state.cpsr,
                "CPSR differs at rounds {rounds}, budget {budget}"
            );
            assert_eq!(
                fused_state.jit_budget, plain_state.jit_budget,
                "budget differs at rounds {rounds}, budget {budget}"
            );
            assert_eq!(fused_state.fault, 0);
        }
    }

    let mut initial = ArmState::default();
    initial.r[2] = 100;
    initial.r[3] = 5;
    initial.jit_budget = 5;
    let (pc, state, _) = run_module(&fused, &host, &initial, 5);
    assert_eq!(pc, HEAD, "one whole A+B iteration returns to A");
    assert_eq!(state.r[2], 101);
    assert_eq!(state.r[3], 4);
    assert_eq!(state.jit_budget, 0);

    let mut initial = ArmState::default();
    initial.r[2] = 100;
    initial.r[3] = 5;
    initial.jit_budget = 3;
    let (pc, state, _) = run_module(&fused, &host, &initial, 3);
    assert_eq!(pc, TAIL, "budget ending after A returns to B");
    assert_eq!(state.r[2], 101);
    assert_eq!(state.r[3], 5);
    assert_eq!(state.jit_budget, 0);

    let mut initial = ArmState::default();
    initial.r[2] = 100;
    initial.r[3] = 2;
    initial.jit_budget = 100;
    let (pc, state, _) = run_module_at(&fused, &host, &initial, TAIL, 100);
    assert_eq!(pc, EXIT, "entry at B must still reach the forward exit");
    assert_eq!(state.r[2], 101);
    assert_eq!(state.r[3], 0);
}

/// The exported benchmark is decoder-produced rather than hand-built IR. Check
/// that cross-loop fusion changes its bytes and still matches the interpreter
/// when the budget ends at either original block boundary.
#[test]
fn cross_block_loop_kernel_matches_interpreter_across_budget_boundaries() {
    const TAIL: u32 = kernels::CODE + 12;
    const HALT: u32 = kernels::CODE + 20;
    let program = kernels::cross_loop_program();
    let mut host = Flat::new();
    host.load_program(&program, kernels::CODE);
    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let blocks = reachable_blocks(&mut translator, &program);
    assert_eq!(blocks.len(), 3, "head, tail and halt stub");

    let plain = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            fuse_cross_loops: false,
            ..BatchOptions::default()
        },
    )
    .expect("plain");
    let fused = compile_batch_inline(
        &blocks,
        kernels::CODE,
        BatchOptions {
            fuse_cross_loops: true,
            ..BatchOptions::default()
        },
    )
    .expect("cross-loop fused");
    assert_ne!(
        plain, fused,
        "the benchmark must exercise cross-loop fusion"
    );

    for (entry, budgets) in [
        (kernels::CODE, vec![1u32, 2, 3, 4, 5, 6, 7, 8, 13, 18, 23]),
        (TAIL, vec![1, 2, 3, 4, 5, 7, 12, 17]),
    ] {
        for budget in budgets {
            let mut initial = ArmState::default();
            initial.r[4] = 5;
            initial.jit_budget = budget;

            let mut mem_i = Flat::new();
            mem_i.0.copy_from_slice(&host.0);
            let mut si = initial.clone();
            let mut pc = entry;
            let mut executed = 0u32;
            while executed < budget {
                let Translation::Block(b) =
                    block::translate(&mut mem_i, pc, false).expect("translate")
                else {
                    panic!("single step");
                };
                executed += b.instruction_count;
                pc = run_interpreter(&b, &mut si, &mut mem_i);
            }

            let (plain_pc, plain_state, _) =
                run_module_at(&plain, &host, &initial, entry, budget as i32);
            let (fused_pc, fused_state, _) =
                run_module_at(&fused, &host, &initial, entry, budget as i32);
            assert_eq!(
                plain_pc, pc,
                "plain PC differs at entry {entry:#x}, budget {budget}"
            );
            assert_eq!(
                fused_pc, pc,
                "fused PC differs at entry {entry:#x}, budget {budget}"
            );
            assert_eq!(
                plain_state.r, si.r,
                "plain registers differ at budget {budget}"
            );
            assert_eq!(
                fused_state.r, si.r,
                "fused registers differ at budget {budget}"
            );
            assert_eq!(
                plain_state.cpsr, si.cpsr,
                "plain CPSR differs at budget {budget}"
            );
            assert_eq!(
                fused_state.cpsr, si.cpsr,
                "fused CPSR differs at budget {budget}"
            );
            assert_eq!(plain_state.jit_budget, fused_state.jit_budget);
            assert_eq!(plain_state.fault, 0);
            assert_eq!(fused_state.fault, 0);
        }
    }

    let mut initial = ArmState::default();
    initial.r[4] = 5;
    initial.jit_budget = 23;
    let (pc, state, _) = run_module(&fused, &host, &initial, 23);
    assert_eq!(pc, HALT);
    assert_eq!(state.r[2], 4);
    assert_eq!(state.r[3], 5);
}

/// Each half of a fused cycle can fault, and the shared arm handler must name
/// that half's start PC rather than the head's. The second case faults on the
/// next iteration, after the tail has replaced PA's head marker.
#[test]
fn cross_block_loop_reports_the_faulting_half() {
    const HEAD: u32 = kernels::CODE;
    const TAIL: u32 = kernels::CODE + 0x40;
    const EXIT: u32 = kernels::CODE + 0x80;
    let mut head = block(
        HEAD,
        vec![
            IrOp::Load {
                dst: 4,
                address: Address::Register {
                    base: 1,
                    offset: Value::Imm(0),
                    add: true,
                },
                size: MemSize::U32,
                signed: false,
                pre_index: true,
                writeback: false,
            },
            IrOp::BranchConditional {
                cond: 0x0,
                target: Value::Imm(EXIT),
            },
        ],
        TAIL,
    );
    head.terminal_pc = HEAD + 4;
    head.instruction_count = 2;
    let mut tail = block(
        TAIL,
        vec![
            IrOp::Load {
                dst: 5,
                address: Address::Register {
                    base: 2,
                    offset: Value::Imm(0),
                    add: true,
                },
                size: MemSize::U32,
                signed: false,
                pre_index: true,
                writeback: false,
            },
            IrOp::Alu {
                op: AluOp::Mov,
                dst: Some(1),
                a: Value::Imm(rynarmic::backend::wasm::RAM_SIZE),
                b: None,
                set_flags: false,
            },
            IrOp::Jump {
                target: Value::Imm(HEAD),
            },
        ],
        EXIT,
    );
    tail.terminal_pc = TAIL + 4;
    tail.instruction_count = 3;
    let blocks = vec![head, tail];
    let plain = compile_batch_inline(
        &blocks,
        HEAD,
        BatchOptions {
            fuse_self_loops: true,
            fuse_cross_loops: false,
            ..BatchOptions::default()
        },
    )
    .expect("plain inline");
    let fused = compile_batch_inline(
        &blocks,
        HEAD,
        BatchOptions {
            fuse_cross_loops: true,
            ..BatchOptions::default()
        },
    )
    .expect("fused inline");
    assert_ne!(plain, fused);

    let mut host = Flat::new();
    host.0[0x200..0x204].copy_from_slice(&0x1122_3344u32.to_le_bytes());
    host.0[0x300..0x304].copy_from_slice(&0x5566_7788u32.to_le_bytes());
    for (tail_fault, expected_pc, expected_budget) in [(true, TAIL, 95), (false, HEAD, 93)] {
        let mut initial = ArmState::default();
        initial.r[1] = 0x200;
        initial.r[2] = if tail_fault {
            rynarmic::backend::wasm::RAM_SIZE
        } else {
            0x300
        };
        initial.jit_budget = 100;
        let (plain_pc, plain_state, _) = run_module(&plain, &host, &initial, 100);
        let (fused_pc, fused_state, _) = run_module(&fused, &host, &initial, 100);
        assert_eq!(fused_pc, plain_pc);
        assert_eq!(fused_pc, expected_pc);
        assert_eq!(fused_state.r, plain_state.r);
        assert_eq!(fused_state.cpsr, plain_state.cpsr);
        assert_eq!(fused_state.jit_budget, plain_state.jit_budget);
        assert_eq!(fused_state.jit_budget, expected_budget);
        assert_ne!(fused_state.fault, 0);
        assert_eq!(fused_state.r[4], 0x1122_3344);
        assert_eq!(fused_state.r[5], if tail_fault { 0 } else { 0x5566_7788 });
    }
}

/// The inline batch keeps the register file in locals for the whole call, so the
/// witness has to be a *whole kernel* run: a single-arm test would not exercise
/// the hand-off between blocks, which is exactly the new code path.
#[test]
fn inline_batch_runs_the_whole_kernel() {
    let mut initial = ArmState::default();
    initial.r[0] = 0xDEAD_BEEF;
    initial.r[1] = 7;
    initial.jit_budget = kernels::UDIV_INSTRUCTIONS as u32;

    let mut host = Flat::new();
    host.load_program(&kernels::udiv_program(), kernels::CODE);

    let mut mem_i = Flat::new();
    mem_i.0.copy_from_slice(&host.0);
    let mut si = initial.clone();
    let mut pc = kernels::CODE;
    let mut executed = 0u64;
    while executed < kernels::UDIV_INSTRUCTIONS {
        let Translation::Block(b) = block::translate(&mut mem_i, pc, false).expect("translate")
        else {
            panic!("single step");
        };
        let flow = if b.has_cond {
            Executor::new(&mut si, &mut mem_i).execute_guarded(&b.ops)
        } else {
            Executor::new(&mut si, &mut mem_i).execute(&b.ops)
        };
        executed += u64::from(b.instruction_count);
        pc = match flow {
            Flow::Next => b.next_pc,
            Flow::Branch(t) => t,
            _ => panic!("unexpected flow"),
        };
    }

    let mut translator = Flat::new();
    translator.0.copy_from_slice(&host.0);
    let program = kernels::udiv_program();
    let blocks = reachable_blocks(&mut translator, &program);
    let code = compile_batch_inline(&blocks, kernels::CODE, BatchOptions::default())
        .expect("inline batch should compile");

    let engine = Engine::default();
    let mut store = Store::new(&engine, ());
    let memory =
        WasmMemory::new(&mut store, MemoryType::new(2, Some(2)).expect("type")).expect("memory");
    let data = memory.data_mut(&mut store);
    data[..host.0.len()].copy_from_slice(&host.0);
    let bytes = unsafe {
        std::slice::from_raw_parts(
            (&initial as *const ArmState) as *const u8,
            size_of::<ArmState>(),
        )
    };
    data[STATE_BASE as usize..STATE_BASE as usize + bytes.len()].copy_from_slice(bytes);

    let module = Module::new(&engine, &code[..]).expect("inline batch validates");
    let mut linker = Linker::new(&engine);
    linker.define("env", "memory", memory).expect("define");
    let instance = linker
        .instantiate(&mut store, &module)
        .expect("instantiate")
        .start(&mut store)
        .expect("start");
    let run = instance
        .get_typed_func::<(i32, i32), i32>(&store, "run")
        .expect("export");
    run.call(&mut store, (kernels::CODE as i32, 100_000))
        .expect("run");

    let data = memory.data(&store);
    let mut state = ArmState::default();
    unsafe {
        let dst = &mut state as *mut ArmState as *mut u8;
        std::ptr::copy_nonoverlapping(
            data[STATE_BASE as usize..].as_ptr(),
            dst,
            size_of::<ArmState>(),
        );
    }

    assert_eq!(
        si.r,
        state.r,
        "registers differ\n{}\n{}",
        reg_dump(si.r),
        reg_dump(state.r)
    );
    assert_eq!(si.cpsr, state.cpsr, "CPSR differs");
    assert_eq!(state.fault, 0, "no access faults in this kernel");
    assert!(
        (state.jit_budget as i32) <= 0,
        "the budget should be spent, not suspended: {}",
        state.jit_budget
    );
    assert_eq!(
        &mem_i.0[..(kernels::DST as usize)],
        &data[..(kernels::DST as usize)]
    );
}
