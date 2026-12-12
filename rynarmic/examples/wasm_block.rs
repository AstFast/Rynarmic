//! Emits the wasm module for one hand-built block and prints its size, so the
//! generated code can be dumped to WAT and inspected by eye.
//!
//! `cargo run --example wasm_block --features wasm-backend -- out/sample.wasm`

#[cfg(feature = "wasm-backend")]
fn main() {
    use rynarmic::backend::wasm::compile_block;
    use rynarmic::block::{BasicBlock, EntryFlags};
    use rynarmic::ir::{AluOp, IrOp, Value};

    let ops = vec![
        IrOp::Alu {
            op: AluOp::Mov,
            dst: Some(0),
            a: Value::Reg(1),
            b: None,
            set_flags: false,
        },
        IrOp::Alu {
            op: AluOp::Add,
            dst: Some(0),
            a: Value::Reg(0),
            b: Some(Value::Imm(1)),
            set_flags: false,
        },
        IrOp::Alu {
            op: AluOp::And,
            dst: Some(2),
            a: Value::Reg(0),
            b: Some(Value::Reg(3)),
            set_flags: false,
        },
        IrOp::Jump {
            target: Value::Imm(0x8000),
        },
    ];
    let n = ops.len();
    let block = BasicBlock {
        start_pc: 0x1000,
        next_pc: 0x100C,
        terminal_pc: 0x1008,
        instruction_count: 3,
        ops,
        op_pc: vec![0x1000; n],
        has_cond: false,
        entry_flags: EntryFlags::NoAccess,
        flag_live_at: vec![true; n + 1],
        flag_live_mask_at: vec![0xFF; n + 1],
    };

    let bytes = compile_block(&block).expect("block compiles");
    let path = std::env::args().nth(1).expect("output path");
    std::fs::write(&path, &bytes).expect("write");
    println!("{} bytes -> {}", bytes.len(), path);
}

#[cfg(not(feature = "wasm-backend"))]
fn main() {
    eprintln!("run with --features wasm-backend");
}
