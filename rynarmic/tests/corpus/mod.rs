//! The programs the two WebAssembly differentials share.
//!
//! `wasm_region` runs these through `Cpu` against the interpreter; `wasm_v8` runs the same bytes
//! under wasmi and under V8. One definition, two witnesses: a fixture cannot drift so that one test
//! covers a shape the other has quietly stopped covering, and every program is compiled by both
//! engines from the same starting point.
//!
//! Everything here is data. A [`Case`] is a complete starting point — the code, the guest bytes,
//! the register file, `CPSR`, `SPSR`, the window plan and the budget — so a harness only has to
//! choose a case, [`install`] it, and assert. Nothing in this module knows what a `Cpu` is, which is
//! what lets `wasm_v8` use it without an interpreter.
//!
//! # Names
//!
//! A [`Program`] is named after the test in `wasm_region` that owns it; the corpus is the test list
//! in data form. A program with more than one [`Case`] is one whose test runs the same code from
//! several starting states (both `swp` encodings, a jump table by index, the same block under a
//! writable and a read-only window). The canonical case is the first one.

#![allow(dead_code)]

use rynarmic::Memory;
use rynarmic::backend::wasm::{WasmLayout, WindowSpec};
use rynarmic::state::{ArmState, Cpsr};

/// Where every program starts.
pub const CODE: u32 = 0x1000;
/// The guest address space the fixtures use: 64 KiB, which is also the default window.
pub const RAM: u32 = 0x1_0000;
/// `b .` in ARM encoding: the self-loop that gives every program a stopping point.
pub const B_SELF: u32 = 0xEAFF_FFFE;
/// `b .` in Thumb encoding.
pub const B_SELF_THUMB: u16 = 0xE7FE;
/// Where a Thumb fixture parks its `bx lr` / `blx` target.
pub const SPIN_THUMB: u32 = 0x2000;

// ---------------------------------------------------------------------------------------------
// Instruction encoders, so a fixture reads as the instruction it is.
// ---------------------------------------------------------------------------------------------

/// `mov rd, #imm8`
pub const fn mov_imm(rd: u32, imm: u32) -> u32 {
    0xE3A0_0000 | (rd << 12) | (imm & 0xFF)
}
/// `ldr rd, [rn]`
pub const fn ldr(rn: u32, rd: u32) -> u32 {
    0xE590_0000 | (rn << 16) | (rd << 12)
}
/// `ldr rd, [rn, #imm]`
pub const fn ldr_off(rn: u32, rd: u32, imm: u32) -> u32 {
    0xE590_0000 | (rn << 16) | (rd << 12) | (imm & 0xFFF)
}
/// `ldr rd, [rn], #imm` (post-indexed, writeback)
pub const fn ldr_post(rn: u32, rd: u32, imm: u32) -> u32 {
    0xE490_0000 | (rn << 16) | (rd << 12) | (imm & 0xFFF)
}
/// `str rd, [rn, #imm]`
pub const fn str_off(rn: u32, rd: u32, imm: u32) -> u32 {
    0xE580_0000 | (rn << 16) | (rd << 12) | (imm & 0xFFF)
}
/// `ldmia rn, {r2, r3, r4}`
pub const fn ldmia_rn(rn: u32) -> u32 {
    0xE890_0000 | (rn << 16) | 0x1C
}
/// `subs rn, rn, #imm`
pub const fn subs_self_imm(rn: u32, imm: u32) -> u32 {
    0xE250_0000 | (rn << 16) | (rn << 12) | (imm & 0xFF)
}
/// `str r0, [pc, #0x800]` — an absolute store far outside any fixture window.
pub const STR_PC_FAR: u32 = 0xE58F_0800;
/// `ldr r0, [pc, #0x800]` — the same, as a load.
pub const LDR_PC_FAR: u32 = 0xE59F_0800;
/// `mov r0, #0xFF, ror 8` — an address above every 64 KiB window.
pub const MOV_R0_FAR: u32 = 0xE3A0_04FF;

/// `swp r1, r2, [r0]`
pub const SWP: u32 = 0xE100_1092;
/// `swpb r0, r1, [r2]`
pub const SWPB: u32 = 0xE142_0091;
/// `umull r0, r1, r2, r3`
pub const UMULL: u32 = 0xE081_0293;
/// `smull r0, r1, r2, r3`
pub const SMULL: u32 = 0xE0C1_0293;
/// `umlal r0, r1, r2, r3`
pub const UMLAL: u32 = 0xE0A1_0293;
/// `smlals r0, r1, r2, r3` — signed, accumulating, and setting N/Z.
pub const SMLALS: u32 = 0xE0F1_0293;
/// `smlabb r0, r1, r2, r3`
pub const SMLABB: u32 = 0xE100_1283;
/// `smulbt r0, r2, r3`
pub const SMULBT: u32 = 0xE160_02A3;
/// `smlalbb r2, r3, r4, r5`
pub const SMLALBB: u32 = 0xE140_2485;
/// `smlawb r0, r1, r2, r3`
pub const SMLAWB: u32 = 0xE120_1283;
/// `smulwb r0, r2, r3`
pub const SMULWB: u32 = 0xE120_02A3;
/// `qadd r0, r1, r2`
pub const QADD: u32 = 0xE102_0051;
/// `qsub r0, r1, r2`
pub const QSUB: u32 = 0xE122_0051;
/// `qdadd r0, r1, r2`
pub const QDADD: u32 = 0xE142_0051;
/// `qdsub r0, r1, r2`
pub const QDSUB: u32 = 0xE162_0051;
/// `clz r0, r1`
pub const CLZ: u32 = 0xE16F_0F11;
/// `ldrd r0, [r1, #8]`
pub const LDRD: u32 = 0xE1C1_00D8;
/// `strd r0, [r1, #8]`
pub const STRD: u32 = 0xE1C1_00F8;
/// `ldrd r0, [r1], #8` (post-indexed)
pub const LDRD_POST: u32 = 0xE0E1_00D8;
/// `strd r0, [r1, #8]!` (pre-indexed, writeback)
pub const STRD_PRE_WB: u32 = 0xE1E1_00F8;
/// `mrs r0, cpsr`
pub const MRS_CPSR: u32 = 0xE10F_0000;
/// `mrs r0, spsr`
pub const MRS_SPSR: u32 = 0xE14F_0000;
/// `msr cpsr_f, r0`
pub const MSR_CPSR_F: u32 = 0xE128_F000;
/// `msr spsr_f, r0`
pub const MSR_SPSR_F: u32 = 0xE168_F000;
/// `msr cpsr_c, #0x13` — writes the mode, so the block ends at it.
pub const MSR_CPSR_C: u32 = 0xE321_F013;
/// `movs r0, #1` — a logical flag write, the pending flag an `msr` has to flush.
pub const MOVS_R0_1: u32 = 0xE3B0_0001;
/// `svc #0`
pub const SVC_ZERO: u32 = 0xEF00_0000;

// ---------------------------------------------------------------------------------------------
// The data model.
// ---------------------------------------------------------------------------------------------

/// The code a fixture runs.
#[derive(Clone, Copy, Debug)]
pub enum Code {
    Arm(&'static [u32]),
    Thumb(&'static [u16]),
}

impl Code {
    pub fn thumb(self) -> bool {
        matches!(self, Code::Thumb(_))
    }
}

/// One window, in the shape [`WindowSpec`] wants but const-constructible.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub base: u32,
    pub len: u32,
    pub writable: bool,
}

/// The default plan: one writable window over all of the fixture's guest space.
pub const FLAT: &[Window] = &[Window {
    base: 0,
    len: RAM,
    writable: true,
}];

/// A writable window at `base`.
pub const fn ram(base: u32, len: u32) -> Window {
    Window {
        base,
        len,
        writable: true,
    }
}

/// A read-only window at `base`: stores must leave for the host instead of being inlined.
pub const fn rom(base: u32, len: u32) -> Window {
    Window {
        base,
        len,
        writable: false,
    }
}

/// One guest-memory write, in the width the fixture means. A store of the wrong width is exactly
/// what several of these programs exist to catch, so the width is part of the data.
#[derive(Clone, Copy, Debug)]
pub enum Write {
    Word(u32, u32),
    Half(u32, u16),
    Byte(u32, u8),
    /// Code at a second address (a jump target, a callee, another region's entry).
    Arm(u32, &'static [u32]),
    Thumb(u32, &'static [u16]),
}

/// One starting point for one program.
#[derive(Clone, Copy, Debug)]
pub struct Case {
    /// Distinguishes the cases of a program; ignored for single-case programs.
    pub label: &'static str,
    pub entry: u32,
    pub code: Code,
    pub windows: &'static [Window],
    /// Total guest instructions this case is given. `Cpu`'s budget is per call, so a test that
    /// slices differently passes its own number.
    pub budget: u32,
    /// `r0..r14` at entry. `PC` is [`Case::entry`].
    pub regs: [u32; 15],
    pub cpsr: u32,
    pub spsr: u32,
    pub writes: &'static [Write],
}

/// A program: one fixture in the test list, and the starting states it is run from.
#[derive(Clone, Copy, Debug)]
pub struct Program {
    pub name: &'static str,
    pub cases: &'static [Case],
}

/// `[0; 15]` with the listed registers set, in const form.
pub const fn regs(pairs: &[(usize, u32)]) -> [u32; 15] {
    let mut out = [0u32; 15];
    let mut index = 0;
    while index < pairs.len() {
        out[pairs[index].0] = pairs[index].1;
        index += 1;
    }
    out
}

impl Case {
    /// A case at [`CODE`], in the default window, in ARM supervisor mode, with a budget of 16.
    pub const fn new(label: &'static str, code: Code) -> Self {
        Self {
            label,
            entry: CODE,
            code,
            windows: FLAT,
            budget: 16,
            regs: [0; 15],
            cpsr: 0x1F,
            spsr: 0,
            writes: &[],
        }
    }

    pub const fn at(mut self, entry: u32) -> Self {
        self.entry = entry;
        self
    }
    pub const fn budget(mut self, budget: u32) -> Self {
        self.budget = budget;
        self
    }
    pub const fn regs(mut self, regs: [u32; 15]) -> Self {
        self.regs = regs;
        self
    }
    pub const fn cpsr(mut self, bits: u32) -> Self {
        self.cpsr = bits;
        self
    }
    pub const fn spsr(mut self, bits: u32) -> Self {
        self.spsr = bits;
        self
    }
    pub const fn windows(mut self, windows: &'static [Window]) -> Self {
        self.windows = windows;
        self
    }
    pub const fn writes(mut self, writes: &'static [Write]) -> Self {
        self.writes = writes;
        self
    }
}

/// Thumb supervisor mode: bit 5 is the T flag.
pub const THUMB_SUPERVISOR: u32 = 0x3F;
/// ARM supervisor mode.
pub const ARM_SUPERVISOR: u32 = 0x1F;

/// The layout a case asks for.
pub fn layout(case: &Case) -> WasmLayout {
    let specs: Vec<WindowSpec> = case
        .windows
        .iter()
        .map(|window| WindowSpec {
            guest_base: window.base,
            len: window.len,
            writable: window.writable,
        })
        .collect();
    WasmLayout::plan(&specs).expect("the corpus's window plans")
}

/// Writes the code, the guest bytes and the state a case describes.
///
/// Generic over [`Memory`], so the same case seeds `SimpleMemory` (the interpreter and the region
/// planner) and the differential's fault-reporting memory, and the two cannot disagree about which
/// byte a fixture puts where.
pub fn install<M: Memory>(case: &Case, memory: &mut M, state: &mut ArmState) {
    match case.code {
        Code::Arm(words) => {
            for (index, word) in words.iter().enumerate() {
                memory.write_u32(case.entry + 4 * index as u32, *word);
            }
        }
        Code::Thumb(halfwords) => {
            for (index, halfword) in halfwords.iter().enumerate() {
                let at = case.entry + 2 * index as u32;
                let bytes = halfword.to_le_bytes();
                memory.write_u8(at, bytes[0]);
                memory.write_u8(at + 1, bytes[1]);
            }
        }
    }
    for write in case.writes {
        match *write {
            Write::Word(addr, value) => memory.write_u32(addr, value),
            Write::Half(addr, value) => {
                let bytes = value.to_le_bytes();
                memory.write_u8(addr, bytes[0]);
                memory.write_u8(addr + 1, bytes[1]);
            }
            Write::Byte(addr, value) => memory.write_u8(addr, value),
            Write::Arm(addr, words) => {
                for (index, word) in words.iter().enumerate() {
                    memory.write_u32(addr + 4 * index as u32, *word);
                }
            }
            Write::Thumb(addr, halfwords) => {
                for (index, halfword) in halfwords.iter().enumerate() {
                    let at = addr + 2 * index as u32;
                    let bytes = halfword.to_le_bytes();
                    memory.write_u8(at, bytes[0]);
                    memory.write_u8(at + 1, bytes[1]);
                }
            }
        }
    }
    state.r[..15].copy_from_slice(&case.regs);
    state.cpsr = Cpsr::from_bits(case.cpsr);
    state.spsr = Cpsr::from_bits(case.spsr);
    state.set_pc(case.entry);
}

// ---------------------------------------------------------------------------------------------
// The programs.
// ---------------------------------------------------------------------------------------------

/// Every program in the corpus, in the order the `wasm_region` tests are written.
pub const PROGRAMS: &[Program] = &[
    // ---- A. Side exits, walls and budgets --------------------------------------------------
    Program {
        name: "a_side_exit_reports_the_instruction_and_an_interpreter_exact_state",
        cases: &[Case::new(
            "inside",
            Code::Arm(&[mov_imm(0, 0x20), mov_imm(1, 0x40), ldr(0, 2), B_SELF]),
        )
        .writes(&[Write::Word(0x20, 0xCAFE_BABE)])],
    },
    Program {
        name: "a_side_exit_on_the_first_access_stops_at_that_instruction",
        cases: &[Case::new(
            "first-access",
            Code::Arm(&[MOV_R0_FAR, ldr(0, 1), mov_imm(2, 1), B_SELF]),
        )],
    },
    Program {
        name: "a_side_exit_on_the_second_access_reports_the_second_instruction",
        cases: &[Case::new(
            "second-access",
            Code::Arm(&[mov_imm(0, 0x20), ldr(0, 1), MOV_R0_FAR, ldr(0, 2), B_SELF]),
        )
        .writes(&[Write::Word(0x20, 0x1111_2222)])],
    },
    Program {
        name: "deferred_flags_are_in_the_cpsr_when_the_side_exit_happens",
        cases: &[Case::new(
            "deferred-flags",
            Code::Arm(&[subs_self_imm(2, 1), ldr(0, 1), B_SELF]),
        )
        .regs(regs(&[(0, 0xFF00_0000), (2, 1)]))],
    },
    Program {
        name: "a_faulting_ldm_keeps_the_prefix_and_leaves_the_base_alone",
        cases: &[Case::new("partial-ldm", Code::Arm(&[ldmia_rn(1), B_SELF]))
            .regs(regs(&[
                (1, RAM - 4),
                (2, 0x2222_2222),
                (3, 0x3333_3333),
                (4, 0x4444_4444),
            ]))
            .writes(&[Write::Word(RAM - 4, 0xCAFE_BABE)])],
    },
    Program {
        name: "a_faulting_post_index_load_does_not_write_the_base_back",
        cases: &[
            Case::new("post-index", Code::Arm(&[ldr_post(1, 2, 4), B_SELF]))
                .regs(regs(&[(1, 0xFF00_0000)])),
        ],
    },
    Program {
        name: "the_last_word_inside_a_window_is_inlined_and_the_first_byte_outside_is_not",
        cases: &[
            Case::new("last-word", Code::Arm(&[ldr_off(0, 1, 4), B_SELF]))
                .regs(regs(&[(0, RAM - 8)]))
                .writes(&[Write::Word(RAM - 4, 0x0BAD_F00D)]),
            Case::new("first-byte-outside", Code::Arm(&[ldr_off(0, 1, 4), B_SELF]))
                .regs(regs(&[(0, RAM - 4)])),
        ],
    },
    Program {
        name: "a_read_only_window_serves_loads_and_side_exits_stores",
        cases: &[Case::new(
            "read-only",
            Code::Arm(&[mov_imm(0, 1), str_off(0, 1, 0), B_SELF]),
        )
        .windows(&[rom(0, RAM)])],
    },
    Program {
        name: "an_absolute_store_outside_every_writable_window_side_exits_instead_of_writing",
        cases: &[Case::new(
            "absolute-store",
            Code::Arm(&[mov_imm(0, 7), STR_PC_FAR, B_SELF]),
        )
        .windows(&[ram(CODE, 0x10)])
        .budget(4)],
    },
    Program {
        name: "an_absolute_store_into_a_read_only_window_side_exits",
        cases: &[Case::new(
            "absolute-store-rom",
            Code::Arm(&[mov_imm(0, 7), STR_PC_FAR, B_SELF]),
        )
        .windows(&[rom(CODE, 0x10)])
        .budget(4)],
    },
    Program {
        name: "an_absolute_access_inside_a_window_needs_no_exit",
        cases: &[Case::new("absolute-load", Code::Arm(&[ldr_off(15, 0, 0x10), B_SELF])).budget(4)],
    },
    Program {
        name: "the_budget_is_charged_per_block_and_overshoots_by_at_most_one",
        cases: &[Case::new(
            "one-block",
            Code::Arm(&[
                mov_imm(0, 1),
                mov_imm(1, 2),
                mov_imm(2, 3),
                mov_imm(3, 4),
                mov_imm(4, 5),
                B_SELF,
            ]),
        )
        .budget(1)],
    },
    Program {
        name: "a_loop_is_charged_across_calls_without_losing_instructions",
        // `bne` back to `CODE`: the offset is relative to `pc + 8`, so three instructions back.
        cases: &[
            Case::new("countdown", Code::Arm(&[subs_self_imm(0, 1), 0x1AFF_FFFD]))
                .regs(regs(&[(0, 100)]))
                .budget(8),
        ],
    },
    Program {
        name: "an_absolute_access_outside_every_window_side_exits_at_that_instruction",
        cases: &[Case::new(
            "absolute-load-far",
            Code::Arm(&[mov_imm(1, 5), LDR_PC_FAR, B_SELF]),
        )
        .windows(&[ram(CODE, 0x10)])
        .budget(4)],
    },
    // ---- B. Raises ---------------------------------------------------------------------------
    Program {
        name: "svc_and_bkpt_compile_and_stop_at_the_raising_instruction",
        cases: &[
            Case::new("svc", Code::Arm(&[mov_imm(0, 7), 0xEF00_0012, B_SELF])).budget(8),
            Case::new("bkpt", Code::Arm(&[mov_imm(0, 7), 0xE120_1273, B_SELF])).budget(8),
        ],
    },
    Program {
        name: "a_raise_hands_over_the_flags_the_instructions_before_it_set",
        cases: &[Case::new(
            "flags-before-svc",
            Code::Arm(&[subs_self_imm(2, 1), SVC_ZERO, B_SELF]),
        )
        .regs(regs(&[(2, 1)]))
        .budget(8)],
    },
    Program {
        name: "a_conditional_raise_only_raises_when_the_condition_holds",
        cases: &[
            Case::new("taken", Code::Arm(&[0x0F00_0012, mov_imm(0, 1), B_SELF]))
                .cpsr(0x4000_001F)
                .budget(8),
            Case::new("skipped", Code::Arm(&[0x0F00_0012, mov_imm(0, 1), B_SELF]))
                .cpsr(ARM_SUPERVISOR)
                .budget(8),
        ],
    },
    Program {
        name: "a_raise_forgets_where_it_stands",
        cases: &[Case::new("svc-once", Code::Arm(&[SVC_ZERO, B_SELF])).budget(8)],
    },
    Program {
        name: "an_entry_that_leaves_immediately_is_left_to_the_interpreter",
        cases: &[Case::new(
            "leaves-immediately",
            Code::Arm(&[LDR_PC_FAR, LDR_PC_FAR, LDR_PC_FAR, LDR_PC_FAR, B_SELF]),
        )
        .windows(&[ram(CODE, 0x10)])
        .budget(4)],
    },
    Program {
        name: "a_register_access_entry_is_never_skipped",
        cases: &[
            Case::new("register-access", Code::Arm(&[ldr(1, 0), B_SELF]))
                .regs(regs(&[(1, CODE + 0x40)]))
                .budget(4),
        ],
    },
    // ---- C. Caches ----------------------------------------------------------------------------
    Program {
        name: "invalidation_drops_regions_and_a_recompile_reuses_the_module_bytes",
        cases: &[Case::new("one-region", Code::Arm(&[mov_imm(0, 7), B_SELF])).budget(8)],
    },
    Program {
        name: "the_region_cache_evicts_oldest_first_when_it_is_full",
        cases: &[
            Case::new(
                "first-entry",
                Code::Arm(&[mov_imm(0, 1), B_SELF, mov_imm(1, 2), B_SELF]),
            )
            .budget(8),
            Case::new(
                "second-entry",
                Code::Arm(&[mov_imm(0, 1), B_SELF, mov_imm(1, 2), B_SELF]),
            )
            .at(CODE + 8)
            .budget(8),
        ],
    },
    Program {
        name: "the_module_cache_evicts_oldest_first_when_it_is_full",
        cases: &[
            Case::new(
                "first-entry",
                Code::Arm(&[mov_imm(0, 1), B_SELF, mov_imm(1, 2), B_SELF]),
            )
            .budget(8),
            Case::new(
                "second-entry",
                Code::Arm(&[mov_imm(0, 1), B_SELF, mov_imm(1, 2), B_SELF]),
            )
            .at(CODE + 8)
            .budget(8),
        ],
    },
    // ---- D. The seam --------------------------------------------------------------------------
    Program {
        name: "without_a_runtime_the_backend_is_not_reachable",
        cases: &[Case::new("no-runtime", Code::Arm(&[mov_imm(0, 1), B_SELF])).budget(8)],
    },
    Program {
        name: "a_recording_runtime_sees_one_instantiation_per_region",
        cases: &[Case::new("one-instantiation", Code::Arm(&[mov_imm(0, 3), B_SELF])).budget(8)],
    },
    Program {
        name: "two_windows_are_guarded_independently",
        cases: &[
            Case::new("window-one", Code::Arm(&[ldr(0, 1), B_SELF]))
                .regs(regs(&[(0, 0x8010)]))
                .windows(&[ram(0, 0x1000), ram(0x8000, 0x1000)])
                .writes(&[Write::Word(0x8010, 0xDEAD_BEEF)])
                .budget(8),
            Case::new("gap", Code::Arm(&[ldr(0, 1), B_SELF]))
                .regs(regs(&[(0, 0x4000)]))
                .windows(&[ram(0, 0x1000), ram(0x8000, 0x1000)])
                .budget(8),
        ],
    },
    // ---- E. The instruction shapes this backend used to refuse -------------------------------
    Program {
        name: "a_bare_multiply_reads_its_operands_from_outside_the_block",
        cases: &[Case::new("mul", Code::Arm(&[0xE003_0291, B_SELF]))
            .regs(regs(&[(1, 3), (2, 5)]))
            .budget(2)],
    },
    Program {
        name: "swap_matches_the_interpreter",
        cases: &[
            Case::new("swp", Code::Arm(&[SWP, B_SELF]))
                .regs(regs(&[(1, 0x1234_5678), (2, 0x20)]))
                .writes(&[Write::Word(0x20, 0xCAFE_BABE), Write::Byte(0x24, 0x5A)])
                .budget(2),
            Case::new("swpb", Code::Arm(&[SWPB, B_SELF]))
                .regs(regs(&[(1, 0x1234_5678), (2, 0x20)]))
                .writes(&[Write::Word(0x20, 0xCAFE_BABE), Write::Byte(0x24, 0x5A)])
                .budget(2),
        ],
    },
    Program {
        name: "the_long_multiplies_match_the_interpreter",
        cases: &[
            Case::new("umull", Code::Arm(&[UMULL, B_SELF])).full_long_mul(),
            Case::new("smull", Code::Arm(&[SMULL, B_SELF])).full_long_mul(),
            Case::new("umlal", Code::Arm(&[UMLAL, B_SELF])).full_long_mul(),
            Case::new("smlals", Code::Arm(&[SMLALS, B_SELF])).full_long_mul(),
        ],
    },
    Program {
        name: "the_halfword_multiplies_match_the_interpreter",
        cases: &[
            Case::new("smlabb", Code::Arm(&[SMLABB, B_SELF])).halfword_mul(),
            Case::new("smulbt", Code::Arm(&[SMULBT, B_SELF])).halfword_mul(),
            Case::new("smlalbb", Code::Arm(&[SMLALBB, B_SELF])).halfword_mul(),
            Case::new("smlawb", Code::Arm(&[SMLAWB, B_SELF])).halfword_mul(),
            Case::new("smulwb", Code::Arm(&[SMULWB, B_SELF])).halfword_mul(),
        ],
    },
    Program {
        name: "saturating_arithmetic_matches_the_interpreter",
        cases: &[
            Case::new("qadd", Code::Arm(&[QADD, B_SELF])).saturating(),
            Case::new("qsub", Code::Arm(&[QSUB, B_SELF])).saturating(),
            Case::new("qdadd", Code::Arm(&[QDADD, B_SELF])).saturating(),
            Case::new("qdsub", Code::Arm(&[QDSUB, B_SELF])).saturating(),
        ],
    },
    Program {
        name: "a_count_leading_zeros_matches_the_interpreter",
        cases: &[Case::new("clz", Code::Arm(&[CLZ, B_SELF]))
            .regs(regs(&[
                (1, 0x0000_FFFF),
                (3, 0x0001_0001),
                (4, 0x0000_0101),
            ]))
            .budget(2)],
    },
    Program {
        name: "mrs_and_msr_match_the_interpreter",
        cases: &[
            Case::new("mrs-cpsr", Code::Arm(&[MRS_CPSR, B_SELF]))
                .cpsr(0x6000_001F)
                .budget(2),
            Case::new("mrs-spsr", Code::Arm(&[MRS_SPSR, B_SELF]))
                .spsr(0xC000_0013)
                .budget(2),
            Case::new("msr-cpsr-f", Code::Arm(&[MSR_CPSR_F, B_SELF]))
                .regs(regs(&[(0, 0xF000_0000)]))
                .cpsr(0x0800_001F)
                .budget(2),
            Case::new("msr-cpsr-f-zero", Code::Arm(&[MSR_CPSR_F, B_SELF]))
                .cpsr(ARM_SUPERVISOR)
                .budget(2),
            Case::new("msr-spsr-f", Code::Arm(&[MSR_SPSR_F, MRS_SPSR, B_SELF]))
                .regs(regs(&[(0, 0x9000_0000)]))
                .spsr(0x0000_0013)
                .budget(3),
            Case::new("msr-cpsr-c", Code::Arm(&[MSR_CPSR_C, MRS_CPSR, B_SELF]))
                .cpsr(ARM_SUPERVISOR)
                .budget(3),
            Case::new("movs-then-msr", Code::Arm(&[MOVS_R0_1, MSR_CPSR_F, B_SELF]))
                .cpsr(ARM_SUPERVISOR)
                .budget(3),
        ],
    },
    Program {
        name: "ldrd_and_strd_match_the_interpreter",
        cases: &[
            Case::new("ldrd", Code::Arm(&[LDRD, B_SELF]))
                .regs(regs(&[(1, 0x40)]))
                .writes(&[
                    Write::Word(0x48, 0x1111_2222),
                    Write::Word(0x4C, 0x3333_4444),
                ])
                .budget(2),
            Case::new("ldrd-post", Code::Arm(&[LDRD_POST, B_SELF]))
                .regs(regs(&[(1, 0x40)]))
                .writes(&[
                    Write::Word(0x48, 0x1111_2222),
                    Write::Word(0x4C, 0x3333_4444),
                ])
                .budget(2),
            Case::new("strd", Code::Arm(&[STRD, B_SELF]))
                .regs(regs(&[(0, 0xDEAD_BEEF), (1, 0x40)]))
                .writes(&[Write::Word(0x48, 0x1111_2222)])
                .budget(2),
            Case::new("strd-pre-wb", Code::Arm(&[STRD_PRE_WB, B_SELF]))
                .regs(regs(&[(0, 0xDEAD_BEEF), (1, 0x40)]))
                .writes(&[Write::Word(0x48, 0x1111_2222)])
                .budget(2),
            Case::new("strd-aliased", Code::Arm(&[0xE1C0_00F8, B_SELF]))
                .regs(regs(&[(0, 0x40), (1, 0x5555_6666)]))
                .writes(&[Write::Word(0x48, 0)])
                .budget(2),
        ],
    },
    Program {
        name: "a_double_load_side_exits_before_writing_either_register",
        cases: &[Case::new("second-word-outside", Code::Arm(&[LDRD, B_SELF]))
            .regs(regs(&[(0, 0xAAAA_AAAA), (1, RAM - 12), (2, 0xBBBB_BBBB)]))
            .writes(&[Write::Word(RAM - 4, 0x0BAD_F00D)])
            .budget(8)],
    },
    // ---- F. Thumb, block coverage and the quota ----------------------------------------------
    Program {
        name: "a_thumb_region_dispatches_on_halfword_steps",
        cases: &[Case::new(
            "halfword-steps",
            Code::Thumb(&[
                0x2002, // movs r0, #2
                0x3801, // subs r0, #1
                0xD1FD, // bne  -6
                0xE7FE, // b .
            ]),
        )
        .cpsr(THUMB_SUPERVISOR)
        .budget(8)],
    },
    Program {
        name: "a_compile_quota_bounds_the_regions_one_slice_can_build",
        cases: &[TWO_REGIONS.budget(8)],
    },
    Program {
        name: "a_refreshed_quota_compiles_the_deferred_entry",
        cases: &[TWO_REGIONS.budget(8)],
    },
    Program {
        name: "an_exhausted_quota_makes_progress_without_compiling_anything",
        cases: &[TWO_REGIONS.budget(2)],
    },
    Program {
        name: "a_cached_region_does_not_spend_the_quota",
        cases: &[Case::new("one-region", Code::Arm(&[mov_imm(0, 7), B_SELF])).budget(8)],
    },
    Program {
        name: "an_unlimited_quota_never_defers_a_region",
        cases: &[TWO_REGIONS.budget(8)],
    },
    // ---- G. Sparse state sync ------------------------------------------------------------------
    Program {
        name: "a_call_syncs_only_the_registers_the_region_touches",
        cases: &[Case::new("one-register", Code::Arm(&[mov_imm(0, 7), B_SELF])).budget(1)],
    },
    Program {
        name: "a_region_that_reads_a_register_outside_itself_still_gets_it",
        cases: &[Case::new("read-outside", Code::Arm(&[0xE080_0001, B_SELF]))
            .regs(regs(&[(0, 40), (1, 2)]))
            .budget(1)],
    },
    Program {
        name: "a_region_that_never_touches_spsr_does_not_copy_it",
        cases: &[
            Case::new("without-spsr", Code::Arm(&[mov_imm(0, 7), B_SELF]))
                .spsr(0x6000_0013)
                .budget(1),
            Case::new("with-spsr", Code::Arm(&[MRS_SPSR, B_SELF]))
                .spsr(0x6000_0013)
                .budget(1),
        ],
    },
    Program {
        name: "a_sparse_sync_does_not_leak_state_between_calls",
        cases: &[Case::new(
            "two-registers",
            Code::Arm(&[mov_imm(0, 7), mov_imm(1, 9), B_SELF]),
        )
        .budget(1)],
    },
    // ---- H. The Thumb corpus -------------------------------------------------------------------
    Program {
        name: "a_thumb_function_matches_the_interpreter",
        cases: &[Case::new(
            "sum-loop",
            Code::Thumb(&[
                0x2100, // movs r1, #0     (sum)
                0x2204, // movs r2, #4     (count)
                0x6803, // ldr  r3, [r0]
                0x18C9, // adds r1, r1, r3
                0x3004, // adds r0, #4
                0x3A01, // subs r2, #1
                0xD1FA, // bne  -6
                0x6001, // str  r1, [r0]
                0xE7FE, // b .
            ]),
        )
        .regs(regs(&[(0, 0x1100)]))
        .writes(&[
            Write::Word(0x1100, 1),
            Write::Word(0x1104, 2),
            Write::Word(0x1108, 3),
            Write::Word(0x110C, 4),
        ])
        .cpsr(THUMB_SUPERVISOR)
        .budget(64)],
    },
    Program {
        name: "a_thumb_push_pop_round_trip_matches_the_interpreter",
        cases: &[Case::new(
            "push-pop",
            Code::Thumb(&[
                0xB530, // push {r4, r5, lr}
                0x2407, // movs r4, #7
                0x2509, // movs r5, #9
                0x1961, // adds r1, r4, r5
                0xBD30, // pop  {r4, r5, pc}
            ]),
        )
        .regs(regs(&[
            (4, 0x1111),
            (5, 0x2222),
            (13, 0x3000),
            (14, SPIN_THUMB | 1),
        ]))
        .writes(&[Write::Thumb(SPIN_THUMB, &[B_SELF_THUMB])])
        .cpsr(THUMB_SUPERVISOR)
        .budget(16)],
    },
    Program {
        name: "a_thumb_side_exit_names_a_halfword_instruction",
        cases: &[
            Case::new("literal-outside", Code::Thumb(&[0x2105, 0x4801, 0xE7FE]))
                .windows(&[ram(CODE, 8)])
                .cpsr(THUMB_SUPERVISOR)
                .budget(4),
            Case::new("literal-inlined", Code::Thumb(&[0x2105, 0x4801, 0xE7FE]))
                .windows(&[ram(CODE, 0x10)])
                .writes(&[Write::Word(CODE + 8, 0xDEAD_BEEF)])
                .cpsr(THUMB_SUPERVISOR)
                .budget(4),
        ],
    },
    Program {
        name: "a_thumb_region_carries_four_dense_blocks",
        cases: &[
            Case::new("dense-four", Code::Thumb(&[0xE7FF, 0xE7FF, 0xE7FF, 0xE7FE]))
                .cpsr(THUMB_SUPERVISOR)
                .budget(8),
        ],
    },
    Program {
        name: "a_thumb_bl_pair_calls_and_returns",
        cases: &[Case::new(
            "bl-bx",
            Code::Thumb(&[
                0x2000, // movs r0, #0
                0xF000, // bl upper
                0xF802, // bl lower -> 0x100A
                0x3001, // adds r0, #1
                0xE7FE, // b .
                0x3007, // adds r0, #7
                0x4770, // bx lr
            ]),
        )
        .cpsr(THUMB_SUPERVISOR)
        .budget(32)],
    },
    Program {
        name: "a_thumb_blx_immediate_switches_to_arm_state",
        cases: &[Case::new(
            "blx-arm",
            Code::Thumb(&[
                0x2101, // movs r1, #1
                0xF000, // blx upper
                0xE805, // blx lower -> 0x1010, switching to ARM
                0xE7FE, // b .
                0xE7FE, 0xE7FE, 0xE7FE, 0xE7FE,
            ]),
        )
        .writes(&[Write::Arm(0x1010, &[B_SELF])])
        .cpsr(THUMB_SUPERVISOR)
        .budget(32)],
    },
    Program {
        name: "a_thumb_halfword_accesses_match_the_interpreter",
        cases: &[Case::new(
            "halfword",
            Code::Thumb(&[
                0x8801, // ldrh  r1, [r0, #0]
                0x8843, // ldrh  r3, [r0, #2]
                0x5785, // ldrsb r5, [r0, r6]
                0x5F87, // ldrsh r7, [r0, r6]
                0x8041, // strh  r1, [r0, #2]
                0x80C3, // strh  r3, [r0, #6]
                0xE7FE, // b .
            ]),
        )
        .regs(regs(&[(0, 0x1100), (6, 4)]))
        .writes(&[
            Write::Half(0x1100, 0xBEEF),
            Write::Half(0x1102, 0x1234),
            Write::Half(0x1104, 0x8080),
        ])
        .cpsr(THUMB_SUPERVISOR)
        .budget(16)],
    },
    Program {
        name: "a_halfword_side_exit_reports_width_two",
        cases: &[
            Case::new("load", Code::Thumb(&[0x2105, 0x8800, 0xE7FE]))
                .windows(&[ram(CODE, 8)])
                .regs(regs(&[(0, 0x800)]))
                .cpsr(THUMB_SUPERVISOR)
                .budget(4),
            Case::new("store", Code::Thumb(&[0x2180, 0x8001, 0xE7FE]))
                .windows(&[ram(CODE, 8)])
                .regs(regs(&[(0, 0x80)]))
                .writes(&[Write::Half(0x80, 0xAAAA)])
                .cpsr(THUMB_SUPERVISOR)
                .budget(4),
        ],
    },
    Program {
        name: "a_thumb_add_pc_jump_table_dispatches_by_index",
        cases: &[
            Case::new("index-0", add_pc_table())
                .regs(regs(&[(0, 0)]))
                .cpsr(THUMB_SUPERVISOR)
                .budget(16),
            Case::new("index-1", add_pc_table())
                .regs(regs(&[(0, 1)]))
                .cpsr(THUMB_SUPERVISOR)
                .budget(16),
        ],
    },
    Program {
        name: "a_thumb_mov_pc_jump_table_dispatches_by_index",
        cases: &[
            Case::new("index-0", mov_pc_table())
                .regs(regs(&[(0, 0)]))
                .writes(&[Write::Word(0x100A, 0x1018), Write::Word(0x100E, 0x101C)])
                .cpsr(THUMB_SUPERVISOR)
                .budget(16),
            Case::new("index-1", mov_pc_table())
                .regs(regs(&[(0, 1)]))
                .writes(&[Write::Word(0x100A, 0x1018), Write::Word(0x100E, 0x101C)])
                .cpsr(THUMB_SUPERVISOR)
                .budget(16),
        ],
    },
    Program {
        name: "a_thumb_blx_register_switches_to_arm_state",
        cases: &[Case::new("blx-arm", Code::Thumb(&[0x2003, 0x4788, 0xE7FE]))
            .regs(regs(&[(1, 0x1010)]))
            .writes(&[Write::Arm(0x1010, &[B_SELF])])
            .cpsr(THUMB_SUPERVISOR)
            .budget(32)],
    },
    Program {
        name: "a_thumb_blx_register_stays_in_thumb_on_an_odd_target",
        cases: &[
            Case::new("blx-thumb", Code::Thumb(&[0x2003, 0x4788, 0x3001, 0xE7FE]))
                .regs(regs(&[(1, SPIN_THUMB | 1)]))
                .writes(&[Write::Thumb(SPIN_THUMB, &[B_SELF_THUMB])])
                .cpsr(THUMB_SUPERVISOR)
                .budget(32),
        ],
    },
    Program {
        name: "a_thumb_byte_accesses_match_the_interpreter",
        cases: &[Case::new(
            "byte",
            Code::Thumb(&[
                0x7801, // ldrb r1, [r0, #0]
                0x7842, // ldrb r2, [r0, #1]
                0x5C83, // ldrb r3, [r0, r2]
                0x70C1, // strb r1, [r0, #3]
                0x5483, // strb r3, [r0, r2]
                0xE7FE, // b .
            ]),
        )
        .regs(regs(&[(0, 0x1100)]))
        .writes(&[
            Write::Byte(0x1100, 0x12),
            Write::Byte(0x1101, 0x34),
            Write::Byte(0x1102, 0x7E),
            Write::Byte(0x1103, 0xAA),
            Write::Byte(0x1133, 0x01),
            Write::Byte(0x1134, 0x7F),
            Write::Byte(0x1135, 0x02),
        ])
        .cpsr(THUMB_SUPERVISOR)
        .budget(16)],
    },
    Program {
        name: "a_thumb_sp_relative_accesses_match_the_interpreter",
        cases: &[Case::new(
            "sp-frame",
            Code::Thumb(&[0x9100, 0x9301, 0x9A02, 0x9C03, 0xE7FE]),
        )
        .regs(regs(&[(1, 0x1234_5678), (3, 0x9ABC_DEF0), (13, 0x2000)]))
        .writes(&[
            Write::Word(0x2008, 0xAAAA_5555),
            Write::Word(0x200C, 0xBBBB_6666),
        ])
        .cpsr(THUMB_SUPERVISOR)
        .budget(16)],
    },
    Program {
        name: "a_thumb_ldmia_stmia_off_the_stack_matches_the_interpreter",
        cases: &[Case::new(
            "ldmia-stmia",
            Code::Thumb(&[0xC006, 0xCB30, 0xC803, 0xE7FE]),
        )
        .regs(regs(&[
            (0, 0x1100),
            (1, 0xA000_0001),
            (2, 0xA000_0002),
            (3, 0x1200),
        ]))
        .writes(&[
            Write::Word(0x1200, 0xD00D_0001),
            Write::Word(0x1204, 0xD00D_0002),
            Write::Word(0x1108, 0xC0DE_0001),
            Write::Word(0x110C, 0xC0DE_0002),
        ])
        .cpsr(THUMB_SUPERVISOR)
        .budget(16)],
    },
    Program {
        name: "a_thumb_prologue_epilogue_with_the_alu_group_matches_the_interpreter",
        cases: &[Case::new(
            "prologue",
            Code::Thumb(&[
                0xB081, // sub sp, #4
                0xAC01, // add r4, sp, #4
                0x4008, // ands r0, r1
                0x405A, // eors r2, r3
                0x43F5, // mvns r5, r6
                0xB001, // add sp, #4
                0xE7FE, // b .
            ]),
        )
        .regs(regs(&[
            (0, 0xF0F0_00FF),
            (1, 0xFF00_0F0F),
            (2, 0x1234_5678),
            (3, 0xFFFF_0000),
            (6, 0x0000_00F0),
            (13, 0x2000),
        ]))
        .cpsr(THUMB_SUPERVISOR)
        .budget(16)],
    },
];

/// `mov r0, #1 ; b 0x3000` and, at 0x3000, `mov r0, #2 ; b .` — two entries too far apart to merge
/// into one region, so reaching the second one needs a second region.
const TWO_REGIONS: Case = Case::new("two-regions", Code::Arm(&[mov_imm(0, 1), 0xEA00_07FD]))
    .writes(&[Write::Arm(0x3000, &[mov_imm(0, 2), 0xEAFF_FFFD])]);

/// The `add pc, rs` switch a Thumb-1 compiler emits.
const fn add_pc_table() -> Code {
    Code::Thumb(&[
        0x0043, // lsls r3, r0, #1
        0x447B, // add  r3, pc        -> 0x1006
        0x88DB, // ldrh r3, [r3, #6]  -> 0x100C + 2*index
        0x449F, // add  pc, r3        -> 0x100A + entry
        0xE7FE, // b .   (never reached)
        0xE7FE, // b .   (the offset base)
        0x000E, // entry 0 -> 0x1018
        0x0010, // entry 1 -> 0x101A
        0xE7FE, 0xE7FE, 0xE7FE, 0xE7FE, 0x2007, // 1018: movs r0, #7
        0x2109, // 101A: movs r1, #9
        0xE7FE, // 101C: b .
    ])
}

/// The `mov pc, rs` switch: a table of word addresses.
const fn mov_pc_table() -> Code {
    Code::Thumb(&[
        0x0083, // lsls r3, r0, #2
        0x447B, // add  r3, pc        -> 0x1006
        0x685B, // ldr  r3, [r3, #4]  -> table at 0x100A + 4*index
        0x469F, // mov  pc, r3
        0xE7FE, // b .   (never reached)
        0xE7FE, // 100A: the table's first word starts here
        0xE7FE, 0xE7FE, 0xE7FE, 0xE7FE, 0xE7FE, 0xE7FE, 0x2005, // 1018: movs r0, #5
        0x3201, // 101A: adds r2, #1
        0x2309, // 101C: movs r3, #9
        0xE7FE, // 101E: b .
    ])
}

/// The register file the long-multiply cases start from: a full product on both halves, with the
/// destination pair also being the accumulator.
impl Case {
    const fn full_long_mul(self) -> Self {
        self.regs(regs(&[
            (0, 0x1234_5678),
            (1, 0x9ABC_DEF0),
            (2, 0xFFFF_FFFF),
            (3, 0xFFFF_FFF7),
        ]))
        .budget(2)
    }

    /// A large signed product against an almost-full addend, so the accumulate can overflow.
    const fn halfword_mul(self) -> Self {
        self.regs(regs(&[
            (1, 0x7FFF_FFFF),
            (2, 0x0000_8000),
            (3, 0x0000_8000),
            (4, 0x0000_8000),
            (5, 0x0000_8000),
        ]))
        .budget(2)
    }

    /// The saturating boundary: `r1` at the top of the range, `r2 = 1`.
    const fn saturating(self) -> Self {
        self.regs(regs(&[(1, 0x7FFF_FFFF), (2, 1)])).budget(2)
    }
}

/// Looks a program up by name, panicking with the list when the name is not there.
pub fn find(name: &str) -> &'static Program {
    PROGRAMS
        .iter()
        .find(|program| program.name == name)
        .unwrap_or_else(|| {
            let names: Vec<&str> = PROGRAMS.iter().map(|program| program.name).collect();
            panic!("no program named {name:?}; the corpus has {names:#?}")
        })
}

/// The single case of a program, or the canonical (first) one.
pub fn case(name: &str) -> &'static Case {
    &find(name).cases[0]
}

/// The case of a program with a given label.
pub fn labelled(name: &str, label: &str) -> &'static Case {
    find(name)
        .cases
        .iter()
        .find(|case| case.label == label)
        .unwrap_or_else(|| panic!("{name:?} has no case labelled {label:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_program_has_a_unique_name_and_at_least_one_case() {
        let mut seen = std::collections::BTreeSet::new();
        for program in PROGRAMS {
            assert!(!program.cases.is_empty(), "{} has no case", program.name);
            assert!(seen.insert(program.name), "{} appears twice", program.name);
            let mut labels = std::collections::BTreeSet::new();
            for case in program.cases {
                assert!(
                    labels.insert(case.label),
                    "{}: duplicate label {:?}",
                    program.name,
                    case.label
                );
            }
        }
    }

    /// The corpus is the `wasm_region` test list: one program per test, plus `clz`, which only the
    /// V8 fixtures used to cover. Drift in either direction shows up here.
    #[test]
    fn the_corpus_is_the_test_list() {
        assert_eq!(PROGRAMS.len(), 61, "sixty tests and `clz`");
    }
}
