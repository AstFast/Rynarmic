//! A real `BasicBlock` becomes wasm bytes, instantiates in a host runtime,
//! and returns the right PC with the right register writes. It runs without a
//! browser so the emitter's correctness never depends on one.

#![cfg(feature = "wasm-backend")]

use rynarmic::backend::wasm::{compile_block, cpsr_addr, r_addr};
use rynarmic::block::{BasicBlock, EntryFlags};
use rynarmic::ir::{AluOp, IrOp, Value};
use wasmi::{Engine, Linker, Memory, MemoryType, Module, Store};

fn block(start_pc: u32, ops: Vec<IrOp>, next_pc: u32) -> BasicBlock {
    let n = ops.len();
    BasicBlock {
        start_pc,
        next_pc,
        terminal_pc: start_pc,
        instruction_count: 1,
        ops,
        has_cond: false,
        entry_flags: EntryFlags::NoAccess,
        flag_live_at: vec![true; n + 1],
        flag_live_mask_at: vec![0xFF; n + 1],
    }
}

/// Runs the emitted module with `regs` preloaded; returns `(pc, regs)`.
fn run(block: &BasicBlock, regs: [u32; 16]) -> (i32, [u32; 16]) {
    let code = compile_block(block).expect("block should compile");

    let engine = Engine::default();
    let module = Module::new(&engine, &code[..]).expect("module should validate");
    let mut store = Store::new(&engine, ());
    let memory = Memory::new(
        &mut store,
        MemoryType::new(2, Some(2)).expect("memory type"),
    )
    .expect("memory");
    let mut linker = Linker::new(&engine);
    linker
        .define("env", "memory", memory)
        .expect("import memory");
    let instance = linker
        .instantiate(&mut store, &module)
        .expect("instantiate")
        .start(&mut store)
        .expect("start");
    let run = instance
        .get_typed_func::<(), i32>(&store, "run")
        .expect("export run");

    {
        let data = memory.data_mut(&mut store);
        for (i, value) in regs.iter().enumerate() {
            let at = r_addr(0) as usize + 4 * i;
            data[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        let at = cpsr_addr() as usize;
        data[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
    }

    let pc = run.call(&mut store, ()).expect("run");

    let mut out = [0u32; 16];
    let data = memory.data(&store);
    for (i, slot) in out.iter_mut().enumerate() {
        let at = r_addr(0) as usize + 4 * i;
        *slot = u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
    }
    (pc, out)
}

#[test]
fn mov_then_add_returns_jump_target() {
    let b = block(
        0x1000,
        vec![
            IrOp::Alu {
                op: AluOp::Mov,
                dst: Some(0),
                a: Value::Imm(5),
                b: None,
                set_flags: false,
            },
            IrOp::Alu {
                op: AluOp::Add,
                dst: Some(1),
                a: Value::Reg(0),
                b: Some(Value::Imm(7)),
                set_flags: false,
            },
            IrOp::Jump {
                target: Value::Imm(0x2000),
            },
        ],
        0x1008,
    );
    let (pc, regs) = run(&b, [0; 16]);
    assert_eq!(pc, 0x2000);
    assert_eq!(regs[0], 5);
    assert_eq!(regs[1], 12);
}

#[test]
fn register_math_wraps_and_rsb_orders_operands() {
    // r2 = r3 - r0 where r3 = 1, r0 = 2 -> wraps to 0xFFFF_FFFF.
    let b = block(
        0x2000,
        vec![
            IrOp::Alu {
                op: AluOp::Rsb,
                dst: Some(2),
                a: Value::Reg(0),
                b: Some(Value::Reg(3)),
                set_flags: false,
            },
            IrOp::Jump {
                target: Value::Imm(0x2004),
            },
        ],
        0x2004,
    );
    let mut regs = [0u32; 16];
    regs[0] = 2;
    regs[3] = 1;
    let (pc, out) = run(&b, regs);
    assert_eq!(pc, 0x2004);
    assert_eq!(out[2], 0xFFFF_FFFF);
    assert_eq!(out[0], 2);
}

#[test]
fn block_without_jump_returns_next_pc() {
    let b = block(
        0x3000,
        vec![IrOp::Alu {
            op: AluOp::Eor,
            dst: Some(4),
            a: Value::Reg(4),
            b: Some(Value::Imm(0xFF)),
            set_flags: false,
        }],
        0x3004,
    );
    let mut regs = [0u32; 16];
    regs[4] = 0x0F;
    let (pc, out) = run(&b, regs);
    assert_eq!(pc, 0x3004);
    assert_eq!(out[4], 0xF0);
}

#[test]
fn unsupported_shapes_are_reported() {
    // MulLong has no wasm emission yet, so the block must be declined rather than
    // silently mistranslated.
    let b = block(
        0x4000,
        vec![IrOp::MulLong {
            lo: 2,
            hi: 3,
            a: 0,
            b: 1,
            signed: false,
            accumulate: false,
            set_flags: false,
        }],
        0x4004,
    );
    assert!(compile_block(&b).is_err());
}
