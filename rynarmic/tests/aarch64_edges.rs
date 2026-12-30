#![cfg(target_arch = "aarch64")]
use rynarmic::{
    backend::{self, CodeArena},
    block::{BasicBlock, EntryFlags},
    executor::{Executor, Flow},
    ir::{Address, AluOp, IrOp, MemSize, ShiftType, Shifter, Value},
    memory::{Memory, SimpleMemory},
    state::{ArmState, Cpsr},
};

fn check(ops: Vec<IrOp>, initial: ArmState) {
    let mut expected = initial.clone();
    let mut actual = initial;
    let mut a = SimpleMemory::new(0, 0x4000);
    let mut b = SimpleMemory::new(0, 0x4000);
    for addr in (0..0x4000).step_by(4) {
        let value = (addr as u32).wrapping_mul(0x1020301);
        a.write_u32(addr as u32, value);
        b.write_u32(addr as u32, value);
    }
    let block = BasicBlock {
        start_pc: 0x1000,
        next_pc: 0x1800,
        terminal_pc: 0x1000,
        instruction_count: 1,
        has_cond: ops.iter().any(|op| matches!(op, IrOp::Cond { .. })),
        entry_flags: EntryFlags::NeedsMaterialized,
        op_pc: vec![0x1000; ops.len()],
        flag_live_at: vec![true; ops.len() + 1],
        flag_live_mask_at: vec![0xff; ops.len() + 1],
        ops,
    };
    let flow = if block.has_cond {
        Executor::new(&mut expected, &mut a).execute_guarded(&block.ops)
    } else {
        Executor::new(&mut expected, &mut a).execute(&block.ops)
    };
    assert!(matches!(flow, Flow::Next));
    let mut arena = CodeArena::new(0x10000);
    let jit = backend::compile::<SimpleMemory>(
        &block,
        false,
        [None; rynarmic::memory::MAX_WINDOWS],
        &mut arena,
    )
    .expect("native compile");
    let pc = unsafe { jit.run(&mut actual, &mut b) };
    assert_eq!(pc, block.next_pc);
    assert_eq!(actual.r, expected.r, "ops={:?}", block.ops);
    assert_eq!(
        actual.cpsr.bits(),
        expected.cpsr.bits(),
        "ops={:?}",
        block.ops
    );
    for addr in (0..0x4000).step_by(4) {
        assert_eq!(a.read_u32(addr), b.read_u32(addr), "addr={addr:#x}");
    }
}
fn state(x: u32, count: u32, flags: u32) -> ArmState {
    let mut s = ArmState::default();
    s.set_pc(0x1000);
    s.r[0] = 0x55;
    s.r[1] = x;
    s.r[2] = count;
    s.r[3] = 0x2000;
    s.cpsr = Cpsr::from_bits(0x13 | flags);
    s
}

#[test]
fn logical_immediates_match_with_aliases_and_decoded_carry() {
    for mask in [
        0,
        u32::MAX,
        1,
        0x80000000,
        0x00100010,
        0xf0f0f0f0,
        0x00ff00ff,
        0x33333333,
        0x12345678,
    ] {
        for op in [
            AluOp::And,
            AluOp::Orr,
            AluOp::Eor,
            AluOp::Bic,
            AluOp::Tst,
            AluOp::Teq,
        ] {
            for flags in [0, 0x10000000, 0x20000000, 0xf80000c0] {
                for operand in [
                    Value::Imm(mask),
                    Value::ImmC {
                        value: mask,
                        carry: false,
                    },
                    Value::ImmC {
                        value: mask,
                        carry: true,
                    },
                ] {
                    for (src, dst) in [(0, 0), (7, 7), (13, 0)] {
                        let mut initial = state(0, 0, flags);
                        initial.r[src as usize] = 0x80012345;
                        check(
                            vec![IrOp::Alu {
                                op,
                                dst: if op.is_test() { None } else { Some(dst) },
                                a: Value::Reg(src),
                                b: Some(operand),
                                set_flags: true,
                            }],
                            initial,
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn multiply_cached_destinations_and_accumulator_aliases_match_the_executor() {
    for flags in [0, 0x10000000, 0x20000000, 0xf80000c0] {
        for x in [0, 1, 0x80000001, u32::MAX] {
            for (a, b, dst) in [(0, 1, 0), (1, 1, 1), (6, 7, 7), (13, 1, 13), (1, 7, 0)] {
                for accumulate in [None, Some(a), Some(b), Some(dst)] {
                    for set_flags in [false, true] {
                        let mut s = state(x, 0, flags);
                        s.r[6] = x.wrapping_add(3);
                        s.r[7] = x.wrapping_sub(7);
                        s.r[13] = 0x80000000;
                        check(
                            vec![IrOp::Mul {
                                a,
                                b,
                                dst,
                                accumulate,
                                set_flags,
                            }],
                            s,
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn logical_flag_merge_preserves_all_other_status_bits() {
    for flags in 0u32..16 {
        for x in [0, 0x80000001] {
            for op in [
                AluOp::Mov,
                AluOp::Mvn,
                AluOp::And,
                AluOp::Eor,
                AluOp::Orr,
                AluOp::Bic,
                AluOp::Tst,
                AluOp::Teq,
            ] {
                for rhs in [
                    Value::Reg(1),
                    Value::ImmC {
                        value: x,
                        carry: false,
                    },
                    Value::ImmC {
                        value: x,
                        carry: true,
                    },
                    Value::Shifted {
                        reg: 1,
                        shift: ShiftType::Lsr,
                        by: Shifter::Imm(1),
                    },
                    Value::Shifted {
                        reg: 1,
                        shift: ShiftType::Ror,
                        by: Shifter::Reg(2),
                    },
                ] {
                    let unary = matches!(op, AluOp::Mov | AluOp::Mvn);
                    check(
                        vec![IrOp::Alu {
                            op,
                            dst: if op.is_test() { None } else { Some(7) },
                            a: if unary { rhs } else { Value::Reg(0) },
                            b: if unary { None } else { Some(rhs) },
                            set_flags: true,
                        }],
                        state(x, 33, (flags << 28) | 0x080000c0),
                    );
                }
            }
        }
    }
}

#[test]
fn immediate_shift_alu_and_aliases_match_the_executor() {
    for op in [
        AluOp::Add,
        AluOp::Sub,
        AluOp::Cmp,
        AluOp::Cmn,
        AluOp::And,
        AluOp::Eor,
        AluOp::Orr,
        AluOp::Bic,
    ] {
        for shift in [
            ShiftType::Lsl,
            ShiftType::Lsr,
            ShiftType::Asr,
            ShiftType::Ror,
        ] {
            for amount in [0, 1, 16, 31] {
                for (lhs, rhs, dst) in [(0, 1, 0), (7, 6, 6), (13, 7, 13), (1, 1, 9)] {
                    for set_flags in [false, true] {
                        if op.is_test() && !set_flags {
                            continue;
                        }
                        let mut s = state(0x80000001, 0, 0x30000000);
                        s.r[6] = 0xffff1234;
                        s.r[7] = 0x7fffffff;
                        s.r[13] = 0x80000000;
                        check(
                            vec![IrOp::Alu {
                                op,
                                dst: if op.is_test() { None } else { Some(dst) },
                                a: Value::Reg(lhs),
                                b: Some(Value::Shifted {
                                    reg: rhs,
                                    shift,
                                    by: Shifter::Imm(amount),
                                }),
                                set_flags,
                            }],
                            s,
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn immediate_and_direct_moves_keep_logical_carry_and_overflow() {
    for value in [0, 1, 0xffff, 0x12340000, 0xffff1234, 0x1234ffff, u32::MAX] {
        for op in [AluOp::Mov, AluOp::Mvn, AluOp::Add, AluOp::Sub, AluOp::Cmp] {
            for carry in [false, true] {
                for set_flags in [false, true] {
                    if op.is_test() && !set_flags {
                        continue;
                    }
                    for dst in [0, 1, 7, 13] {
                        let unary = matches!(op, AluOp::Mov | AluOp::Mvn);
                        let imm = Value::ImmC { value, carry };
                        check(
                            vec![IrOp::Alu {
                                op,
                                dst: if op.is_test() { None } else { Some(dst) },
                                a: if unary { imm } else { Value::Reg(dst) },
                                b: if unary { None } else { Some(imm) },
                                set_flags,
                            }],
                            state(value, 0, 0x30000000),
                        );
                        if unary {
                            check(
                                vec![IrOp::Alu {
                                    op,
                                    dst: Some(dst),
                                    a: Value::Reg(1),
                                    b: None,
                                    set_flags,
                                }],
                                state(value, 0, 0x30000000),
                            );
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn immediate_shift_ir_edges_match_the_executor() {
    for shift in [
        ShiftType::Lsl,
        ShiftType::Lsr,
        ShiftType::Asr,
        ShiftType::Ror,
        ShiftType::Rrx,
    ] {
        for amount in [0, 1, 31, 32, 33, 63, 255] {
            for x in [0, 1, 0x80000001, u32::MAX] {
                for flags in [0, 0x30000000] {
                    check(
                        vec![IrOp::Alu {
                            op: AluOp::Mov,
                            dst: Some(0),
                            a: Value::Shifted {
                                reg: 1,
                                shift,
                                by: Shifter::Imm(amount),
                            },
                            b: None,
                            set_flags: true,
                        }],
                        state(x, 0, flags),
                    );
                }
            }
        }
    }
}
#[test]
fn register_shift_edges_and_operand_aliases_match_the_executor() {
    for shift in [
        ShiftType::Lsl,
        ShiftType::Lsr,
        ShiftType::Asr,
        ShiftType::Ror,
        ShiftType::Rrx,
    ] {
        for count in [0, 1, 31, 32, 33, 63, 64, 255, 256, 257, u32::MAX] {
            for x in [0, 1, 0x80000001, u32::MAX] {
                for flags in [0, 0x10000000, 0x20000000, 0xf0000000] {
                    for dst in [0, 1, 2, 7, 13] {
                        check(
                            vec![IrOp::Alu {
                                op: AluOp::Mov,
                                dst: Some(dst),
                                a: Value::Shifted {
                                    reg: 1,
                                    shift,
                                    by: Shifter::Reg(2),
                                },
                                b: None,
                                set_flags: true,
                            }],
                            state(x, count, flags),
                        );
                    }
                }
            }
        }
    }
}
#[test]
fn shifted_memory_address_keeps_its_base() {
    check(
        vec![IrOp::Load {
            dst: 0,
            address: Address::Register {
                base: 3,
                offset: Value::Shifted {
                    reg: 1,
                    shift: ShiftType::Lsl,
                    by: Shifter::Reg(2),
                },
                add: true,
            },
            size: MemSize::U32,
            signed: false,
            pre_index: true,
            writeback: false,
        }],
        state(5, 2, 0x30000000),
    );
}

#[test]
fn register_shift_in_alu_preserves_operands_and_prior_flags() {
    for op in [
        AluOp::Add,
        AluOp::Adc,
        AluOp::Sbc,
        AluOp::Rsc,
        AluOp::And,
        AluOp::Eor,
        AluOp::Tst,
        AluOp::Cmp,
    ] {
        for shift in [
            ShiftType::Lsl,
            ShiftType::Lsr,
            ShiftType::Asr,
            ShiftType::Ror,
        ] {
            for count in [0, 1, 31, 32, 33, 256] {
                for flags in [0, 0x30000000, 0xf0000000] {
                    for prefix in [false, true] {
                        let mut ops = Vec::new();
                        if prefix {
                            ops.push(IrOp::Alu {
                                op: AluOp::Cmn,
                                dst: None,
                                a: Value::Reg(7),
                                b: Some(Value::Imm(1)),
                                set_flags: true,
                            });
                        }
                        ops.push(IrOp::Alu {
                            op,
                            dst: if op.is_test() { None } else { Some(0) },
                            a: Value::Reg(3),
                            b: Some(Value::Shifted {
                                reg: 1,
                                shift,
                                by: Shifter::Reg(2),
                            }),
                            set_flags: true,
                        });
                        let mut initial = state(0x80000001, count, flags);
                        initial.r[7] = u32::MAX;
                        check(ops, initial);
                    }
                }
            }
        }
    }
}

#[test]
fn guarded_nonflag_shift_does_not_replace_guest_carry() {
    for count in [0, 1, 31, 32, 33, 255, 256] {
        for flags in [0, 0x10000000, 0x20000000, 0xf0000000] {
            check(
                vec![
                    IrOp::Cond { cond: 2, skip: 1 },
                    IrOp::Alu {
                        op: AluOp::Mov,
                        dst: Some(0),
                        a: Value::Shifted {
                            reg: 1,
                            shift: ShiftType::Lsl,
                            by: Shifter::Reg(2),
                        },
                        b: None,
                        set_flags: false,
                    },
                    IrOp::Alu {
                        op: AluOp::Adc,
                        dst: Some(3),
                        a: Value::Reg(3),
                        b: Some(Value::Imm(0)),
                        set_flags: true,
                    },
                ],
                state(0x80000001, count, flags),
            );
        }
    }
}
