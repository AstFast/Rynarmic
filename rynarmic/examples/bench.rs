//! Interpreter throughput benchmark, providing the baseline that block-level IR and its optimizations are measured against.
//!
//! Usage: `cargo run --release --example bench`

use std::time::Instant;

use rynarmic::{
    Cpu,
    backend::X64Options,
    memory::{FastWindow, MAX_WINDOWS, Memory, SimpleMemory},
};

const CODE: u32 = 0x1000;
const SPIN: u32 = 0x2000;
const DATA: u32 = 0x2100;
const HEAP: u32 = 0x3100;

/// Every scenario builds its CPU here. `RYN_X64_MAX=1` turns on all x64 optimizations that do not
/// need a guest-specific helper address, so the two backends can be compared with their fast paths
/// actually enabled: `X64Options::default()` leaves everything off except `fuse_hot_backedges`,
/// while the AArch64 backend has its equivalents hard-wired on. Without the variable the bench runs
/// at those defaults, which is what made the x64 readings look like a different backend.
fn cpu_from<M: Memory>(memory: M) -> Cpu<M> {
    let mut cpu = Cpu::new(memory);
    if std::env::var("RYN_X64_MAX").is_ok() {
        cpu.set_x64_options(X64Options {
            fuse_call_returns: true,
            fuse_fallthrough: true,
            out_of_line_memory_slow: true,
            compact_flag_descriptors: true,
            unroll_fused_call_selfloops: true,
            x64_dispatch_tables: true,
            x64_jump_through: true,
            x64_shift_xor_leaf: true,
            x64_call_loop_leaf: true,
            x64_call_loop_budget_limit: true,
            x64_scaled_u32_address: true,
            ..X64Options::default()
        });
    }
    cpu
}

fn bench_arm(iterations: u32, cached: bool) -> f64 {
    let mut memory = SimpleMemory::new(0, 0x4000);
    memory.write_words(
        CODE,
        &[
            0xE250_0001, // subs r0, r0, #1
            0x1AFF_FFFD, // bne  0x1000
            0xEAFF_FFFE, // b .
        ],
    );
    memory.write_words(SPIN, &[0xEAFF_FFFE]);

    let mut cpu = cpu_from(memory);
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(0, iterations);

    // Two instructions per iteration, plus one final `b .`
    let budget = (iterations as u64) * 2 + 1;
    let start = Instant::now();
    if cached {
        cpu.run_cached(budget)
            .expect("the benchmark should raise no exception");
    } else {
        cpu.run(budget)
            .expect("the benchmark should raise no exception");
    }
    let elapsed = start.elapsed().as_secs_f64();
    budget as f64 / elapsed / 1_000_000.0
}

/// Six *distinct* ALU shapes writing `r1` from the constant `r2`/`r3`, each followed by a store so
/// the result stays live; then the counter and the branch — fourteen instructions per round.
///
/// Getting a shape that the block optimizer does not eat took three tries, and both failures are
/// worth keeping: `add r1,r2,r3` repeated six times is idempotent and collapses to one `add`, and
/// six different ops writing `r1` with no reader in the block are dead stores, so only the last
/// survives. A store after each op is what keeps all six.
fn bench_arm_reg_reg(iterations: u32, cached: bool) -> f64 {
    let mut memory = SimpleMemory::new(0, 0x4000);
    memory.write_words(
        CODE,
        &[
            0xE082_1003, // add r1, r2, r3
            0xE584_1000, // str r1, [r4]
            0xE042_1003, // sub r1, r2, r3
            0xE584_1000,
            0xE002_1003, // and r1, r2, r3
            0xE584_1000,
            0xE182_1003, // orr r1, r2, r3
            0xE584_1000,
            0xE022_1003, // eor r1, r2, r3
            0xE584_1000,
            0xE1C2_1003, // bic r1, r2, r3
            0xE584_1000,
            0xE250_0001, // subs r0, r0, #1
            0x1AFF_FFF1, // bne  0x1000
            0xEAFF_FFFE, // b .
        ],
    );
    memory.write_words(SPIN, &[0xEAFF_FFFE]);

    let mut cpu = cpu_from(memory);
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(0, iterations);
    cpu.state.set_reg(2, 0x1234_5678);
    cpu.state.set_reg(3, 0x0000_00FF);
    cpu.state.set_reg(4, DATA);

    // Fourteen instructions per iteration, plus one final `b .`
    let budget = (iterations as u64) * 14 + 1;
    let start = Instant::now();
    if cached {
        cpu.run_cached(budget)
            .expect("the benchmark should raise no exception");
    } else {
        cpu.run(budget)
            .expect("the benchmark should raise no exception");
    }
    let elapsed = start.elapsed().as_secs_f64();
    budget as f64 / elapsed / 1_000_000.0
}

/// `add r1, r2, #1` and `add r3, r2, #2`, folded into one `eor` and stored once so both results
/// stay live; then the counter and the branch — six instructions per round, one store. This is
/// the `ALU_DST_HOME_IMM` shape: destination cached, first operand cached, second operand
/// immediate, and one reader for the pair so an ALU result costs a single instruction.
fn bench_arm_imm_home(iterations: u32, cached: bool) -> f64 {
    let mut memory = SimpleMemory::new(0, 0x4000);
    memory.write_words(
        CODE,
        &[
            0xE282_1001, // add r1, r2, #1
            0xE282_3002, // add r3, r2, #2
            0xE021_1003, // eor r1, r1, r3
            0xE584_1000, // str r1, [r4]
            0xE250_0001, // subs r0, r0, #1
            0x1AFF_FFF9, // bne  0x1000
            0xEAFF_FFFE, // b .
        ],
    );
    memory.write_words(SPIN, &[0xEAFF_FFFE]);

    let mut cpu = cpu_from(memory);
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(0, iterations);
    cpu.state.set_reg(2, 0x1234_5678);
    cpu.state.set_reg(4, DATA);

    // Six instructions per iteration, plus one final `b .`
    let budget = (iterations as u64) * 6 + 1;
    let start = Instant::now();
    if cached {
        cpu.run_cached(budget)
            .expect("the benchmark should raise no exception");
    } else {
        cpu.run(budget)
            .expect("the benchmark should raise no exception");
    }
    let elapsed = start.elapsed().as_secs_f64();
    budget as f64 / elapsed / 1_000_000.0
}

/// The same four-instruction body emitted three times before the counter and the branch — twelve
/// ALU/store instructions plus the counter and the branch, fourteen per round. This is the
/// "would unrolling the self-loop pay?" probe: if the round rate stays put while the work per round
/// grows, the branch-bound reading in §5 is right and the loop edge (three taken branches per
/// round) is what costs, not the words.
fn bench_arm_imm_pair(iterations: u32, cached: bool) -> f64 {
    let mut memory = SimpleMemory::new(0, 0x4000);
    memory.write_words(
        CODE,
        &[
            0xE282_1001, // add r1, r2, #1
            0xE282_3002, // add r3, r2, #2
            0xE021_1003, // eor r1, r1, r3
            0xE584_1000, // str r1, [r4]
            0xE282_1001, // add r1, r2, #1
            0xE282_3002, // add r3, r2, #2
            0xE021_1003, // eor r1, r1, r3
            0xE584_1004, // str r1, [r4, #4]
            0xE282_1001, // add r1, r2, #1
            0xE282_3002, // add r3, r2, #2
            0xE021_1003, // eor r1, r1, r3
            0xE584_1008, // str r1, [r4, #8]
            0xE250_0001, // subs r0, r0, #1
            0x1AFF_FFF1, // bne  0x1000
            0xEAFF_FFFE, // b .
        ],
    );
    memory.write_words(SPIN, &[0xEAFF_FFFE]);

    let mut cpu = cpu_from(memory);
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(0, iterations);
    cpu.state.set_reg(2, 0x1234_5678);
    cpu.state.set_reg(4, DATA);

    // Fourteen instructions per iteration, plus one final `b .`
    let budget = (iterations as u64) * 14 + 1;
    let start = Instant::now();
    if cached {
        cpu.run_cached(budget)
            .expect("the benchmark should raise no exception");
    } else {
        cpu.run(budget)
            .expect("the benchmark should raise no exception");
    }
    let elapsed = start.elapsed().as_secs_f64();
    budget as f64 / elapsed / 1_000_000.0
}

fn bench_thumb(iterations: u32, cached: bool) -> f64 {
    let mut memory = SimpleMemory::new(0, 0x4000);
    memory.write_thumb(
        CODE,
        &[
            0x3901, // subs r1, #1
            0xD1FD, // bne 0x1000
            0xE7FE, // b .
        ],
    );
    memory.write_thumb(SPIN, &[0xE7FE]);

    let mut cpu = cpu_from(memory);
    cpu.state.cpsr.set_t(true);
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(1, iterations);

    let budget = (iterations as u64) * 2 + 1;
    let start = Instant::now();
    if cached {
        cpu.run_cached(budget)
            .expect("the benchmark should raise no exception");
    } else {
        cpu.run(budget)
            .expect("the benchmark should raise no exception");
    }
    let elapsed = start.elapsed().as_secs_f64();
    budget as f64 / elapsed / 1_000_000.0
}

/// A conditionally executed ARM loop: `cmp`, `moveq`/`addne`, `subs`, `bne`.
///
/// Such code is very common in A32 (compilers use conditional execution to remove short branches). If conditional instructions could not go into a block,
/// every one of them would force a fallback to single-stepping and blocks would be cut down to one to three instructions.
fn bench_arm_predicated(iterations: u32, cached: bool) -> f64 {
    let mut memory = SimpleMemory::new(0, 0x4000);
    memory.write_words(
        CODE,
        &[
            0xE350_0000, // cmp   r0, #0
            0x03A0_1001, // moveq r1, #1
            0x1281_1002, // addne r1, r1, #2
            0xE250_0001, // subs  r0, r0, #1
            0x1AFF_FFFB, // bne   CODE
            0xEAFF_FFFE, // b .
        ],
    );
    memory.write_words(SPIN, &[0xEAFF_FFFE]);

    let mut cpu = cpu_from(memory);
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(0, iterations);
    cpu.state.cpsr.set_z(true);

    let budget = (iterations as u64) * 4 + 1;
    let start = Instant::now();
    if cached {
        cpu.run_cached(budget)
            .expect("the benchmark should raise no exception");
    } else {
        cpu.run(budget)
            .expect("the benchmark should raise no exception");
    }
    budget as f64 / start.elapsed().as_secs_f64() / 1_000_000.0
}

/// A loop closer to real Thumb code: a PC-relative constant load, arithmetic, and a conditional branch.
fn bench_thumb_literal(iterations: u32, cached: bool) -> f64 {
    let mut memory = SimpleMemory::new(0, 0x4000);
    memory.write_thumb(
        CODE,
        &[
            0x480F, // 1000: ldr r0, [pc, #0x3C]  -> 0x1040
            0x3101, // 1002: adds r1, #1
            0x3A01, // 1004: subs r2, #1
            0xD1FB, // 1006: bne 0x1000
            0xE7FE, // 1008: b .
        ],
    );
    memory.write_words(0x1040, &[0x1234_5678]);

    let mut cpu = cpu_from(memory);
    cpu.state.cpsr.set_t(true);
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(2, iterations);

    let budget = (iterations as u64) * 4 + 1;
    let start = Instant::now();
    if cached {
        cpu.run_cached(budget)
            .expect("the benchmark should raise no exception");
    } else {
        cpu.run(budget)
            .expect("the benchmark should raise no exception");
    }
    budget as f64 / start.elapsed().as_secs_f64() / 1_000_000.0
}

/// The same memory without a fast window: identical semantics, but every access has to go through
/// the callback, which is what the JIT does when the host hands over no window.
struct SlowMemory {
    inner: SimpleMemory,
}

impl Memory for SlowMemory {
    fn read_u8(&mut self, addr: u32) -> u8 {
        self.inner.read_u8(addr)
    }

    fn write_u8(&mut self, addr: u32, value: u8) {
        self.inner.write_u8(addr, value)
    }
}

/// The same memory, but the host hands over only a 4 KiB window around `DATA`. The window limit
/// (`len - 4 = 0xFFC`) fits ARM's 12-bit modified immediate, which is exactly the case the
/// single-instruction `cmp` in `cmp_window_limit` covers; the whole-range 16 KiB window used by the
/// other scenarios has limit `0x3FFC`, which does not fit.
struct SmallWindow {
    inner: SimpleMemory,
}

impl Memory for SmallWindow {
    fn read_u8(&mut self, addr: u32) -> u8 {
        self.inner.read_u8(addr)
    }

    fn write_u8(&mut self, addr: u32, value: u8) {
        self.inner.write_u8(addr, value)
    }

    fn fast_windows(&self) -> [Option<FastWindow>; MAX_WINDOWS] {
        let mut windows = [None; MAX_WINDOWS];
        let Some(whole) = self.inner.fast_window() else {
            return windows;
        };
        windows[0] = Some(FastWindow {
            // SAFETY: `DATA` lies inside the region the inner memory handed over, and the window
            // starts at that same pointer, so this stays within the allocation.
            ptr: unsafe { whole.ptr.add((DATA - whole.base) as usize) },
            base: DATA,
            len: 0x1000,
        });
        windows
    }
}

/// The same memory handing over **two** 4 KiB windows: one at `DATA`, one at `HEAP`. Real guests
/// split image/heap/stack across segments, and only segment 0 has its base pinned in a register;
/// this is the scenario that shows what pinning segment 1 as well is worth.
struct TwoWindows {
    inner: SimpleMemory,
}

impl Memory for TwoWindows {
    fn read_u8(&mut self, addr: u32) -> u8 {
        self.inner.read_u8(addr)
    }

    fn write_u8(&mut self, addr: u32, value: u8) {
        self.inner.write_u8(addr, value)
    }

    fn fast_windows(&self) -> [Option<FastWindow>; MAX_WINDOWS] {
        let mut windows = [None; MAX_WINDOWS];
        let Some(whole) = self.inner.fast_window() else {
            return windows;
        };
        for (slot, base) in windows.iter_mut().zip([DATA, HEAP]) {
            // SAFETY: both bases lie inside the region the inner memory handed over, so the
            // adjusted pointers stay within the allocation.
            *slot = Some(FastWindow {
                ptr: unsafe { whole.ptr.add((base - whole.base) as usize) },
                base,
                len: 0x1000,
            });
        }
        windows
    }
}

/// The same loop, but each round reads from `DATA` and writes to `HEAP`, so both windows are on the
/// access path and the second one is only inlinable if its base is to hand.
fn bench_arm_two_windows<M: Memory>(memory: M, iterations: u32) -> f64 {
    let mut cpu = cpu_from(memory);
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(0, iterations);
    cpu.state.set_reg(3, DATA);
    cpu.state.set_reg(6, HEAP);

    let budget = (iterations as u64) * 4 + 1;
    let start = Instant::now();
    cpu.run_cached(budget)
        .expect("the benchmark should raise no exception");
    budget as f64 / start.elapsed().as_secs_f64() / 1_000_000.0
}

fn two_window_program(mut memory: SimpleMemory) -> SimpleMemory {
    memory.write_words(
        CODE,
        &[
            0xE593_2000, // ldr r2, [r3]   (DATA)
            0xE586_2000, // str r2, [r6]   (HEAP)
            0xE250_0001, // subs r0, r0, #1
            0x1AFF_FFFB, // bne CODE
            0xEAFF_FFFE, // b .
        ],
    );
    memory.write_words(SPIN, &[0xEAFF_FFFE]);
    memory.write_words(DATA, &[0x1234_5678]);
    memory.write_words(HEAP, &[0x9ABC_DEF0]);
    memory
}

/// The load/store loop with the address in segment 1 instead of segment 0: every access goes
/// through the second window, which is where pinning its base should actually pay.
fn bench_arm_second_window<M: Memory>(memory: M, iterations: u32) -> f64 {
    let mut cpu = cpu_from(memory);
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(0, iterations);
    cpu.state.set_reg(3, HEAP);

    let budget = (iterations as u64) * 4 + 1;
    let start = Instant::now();
    cpu.run_cached(budget)
        .expect("the benchmark should raise no exception");
    budget as f64 / start.elapsed().as_secs_f64() / 1_000_000.0
}

/// A load/store loop: two memory operations per round, so it measures the access path rather than
/// the ALU path.
fn bench_arm_memory<M: Memory>(memory: M, iterations: u32, cached: bool) -> f64 {
    let mut cpu = cpu_from(memory);
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(0, iterations);
    cpu.state.set_reg(3, DATA);

    let budget = (iterations as u64) * 4 + 1;
    let start = Instant::now();
    if cached {
        cpu.run_cached(budget)
            .expect("the benchmark should raise no exception");
    } else {
        cpu.run(budget)
            .expect("the benchmark should raise no exception");
    }
    budget as f64 / start.elapsed().as_secs_f64() / 1_000_000.0
}

fn memory_program(mut memory: SimpleMemory) -> SimpleMemory {
    memory.write_words(
        CODE,
        &[
            0xE593_2000, // ldr r2, [r3]
            0xE583_2000, // str r2, [r3]
            0xE250_0001, // subs r0, r0, #1
            0x1AFF_FFFB, // bne CODE
            0xEAFF_FFFE, // b .
        ],
    );
    memory.write_words(SPIN, &[0xEAFF_FFFE]);
    memory.write_words(DATA, &[0x1234_5678]);
    memory
}

/// A push/pop loop: eight register accesses per round through `STMDB`/`LDMIA`, which is what a
/// function prologue and epilogue do.
fn bench_arm_stack<M: Memory>(memory: M, iterations: u32, cached: bool) -> f64 {
    let mut cpu = cpu_from(memory);
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(0, iterations);
    cpu.state.set_reg(13, DATA + 0x100);

    let budget = (iterations as u64) * 4 + 1;
    let start = Instant::now();
    if cached {
        cpu.run_cached(budget)
            .expect("the benchmark should raise no exception");
    } else {
        cpu.run(budget)
            .expect("the benchmark should raise no exception");
    }
    budget as f64 / start.elapsed().as_secs_f64() / 1_000_000.0
}

/// A call/return loop: `push {r4, lr}` … `pop {r4, pc}`, so every round ends in an exchange exit —
/// the branch target lives in a guest register and cannot be linked at compile time.
fn bench_arm_exchange<M: Memory>(memory: M, iterations: u32, cached: bool) -> f64 {
    let mut cpu = cpu_from(memory);
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(0, iterations);
    cpu.state.set_reg(13, DATA + 0x100);
    // The pop reads its return address out of `lr`, so the loop has to be entered with `lr` = CODE.
    cpu.state.set_reg(14, CODE);

    let budget = (iterations as u64) * 3 + 1;
    let start = Instant::now();
    if cached {
        cpu.run_cached(budget)
            .expect("the benchmark should raise no exception");
    } else {
        cpu.run(budget)
            .expect("the benchmark should raise no exception");
    }
    budget as f64 / start.elapsed().as_secs_f64() / 1_000_000.0
}

fn exchange_program(mut memory: SimpleMemory) -> SimpleMemory {
    memory.write_words(
        CODE,
        &[
            0xE92D_4010, // push {r4, lr}
            0xE250_0001, // subs r0, r0, #1
            0xE8BD_8010, // pop  {r4, pc}  — an exchange exit back to CODE
            0xEAFF_FFFE, // b . (never reached)
        ],
    );
    memory.write_words(DATA, &[0x1234_5678]);
    memory
}

fn stack_program(mut memory: SimpleMemory) -> SimpleMemory {
    memory.write_words(
        CODE,
        &[
            0xE92D_00F0, // push {r4-r7}
            0xE8BD_00F0, // pop  {r4-r7}
            0xE250_0001, // subs r0, r0, #1
            0x1AFF_FFFB, // bne CODE
            0xEAFF_FFFE, // b .
        ],
    );
    memory.write_words(SPIN, &[0xEAFF_FFFE]);
    memory
}

/// The same loop with eight registers in each list: sixteen accesses a round, and the span check
/// replaces sixteen window checks instead of eight.
fn stack8_program(mut memory: SimpleMemory) -> SimpleMemory {
    memory.write_words(
        CODE,
        &[
            0xE92D_0FF0, // push {r4-r11}
            0xE8BD_0FF0, // pop  {r4-r11}
            0xE250_0001, // subs r0, r0, #1
            0x1AFF_FFFB, // bne CODE
            0xEAFF_FFFE, // b .
        ],
    );
    memory.write_words(SPIN, &[0xEAFF_FFFE]);
    memory
}

/// A two-block loop reached by an unconditional jump: `add; b successor` then `subs; bne back`.
/// Four instructions per round split over two blocks, so the unfused path pays a block exit and a
/// block entry every round — which is exactly what `x64_jump_through` is meant to remove.
fn bench_arm_jump_through(iterations: u32, cached: bool, fuse: bool) -> f64 {
    let memory = jump_through_program();
    let mut cpu = cpu_from(memory);
    cpu.set_x64_options(rynarmic::backend::X64Options {
        x64_jump_through: fuse,
        ..rynarmic::backend::X64Options::default()
    });
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(1, iterations);

    // Four instructions per iteration, plus one final `b .`
    let budget = (iterations as u64) * 4 + 1;
    let start = Instant::now();
    if cached {
        cpu.run_cached(budget)
            .expect("the benchmark should raise no exception");
    } else {
        cpu.run(budget)
            .expect("the benchmark should raise no exception");
    }
    let elapsed = start.elapsed().as_secs_f64();
    if std::env::var("RYN_JT_DEBUG").is_ok() {
        println!(
            "  [jt] fuse={fuse} blocks={} linked={}",
            cpu.compiled_block_count(),
            cpu.linked_site_count()
        );
    }
    budget as f64 / elapsed / 1_000_000.0
}

fn jump_through_program() -> SimpleMemory {
    let mut memory = SimpleMemory::new(0, 0x4000);
    memory.write_words(
        CODE,
        &[
            0xE280_0001, // add r0, r0, #1
            0xEA00_0000, // b    CODE+12 (the successor block)
            0xE1A0_0000, // mov  r0, r0 (padding: never executed)
            0xE251_1001, // subs r1, r1, #1
            0x1AFF_FFFA, // bne  CODE
            0xEAFF_FFFE, // b .
        ],
    );
    memory.write_words(SPIN, &[0xEAFF_FFFE]);
    memory
}

/// A real `bl`/`bx lr` call loop: the head calls a leaf, the leaf returns, and the block the call
/// returns into is the one that closes the loop. Without the fusion that is three block entries a
/// round (`call` → `callee` → `returned`); with it, one body covers all three.
fn bench_arm_call_return<M: Memory>(memory: M, iterations: u32, cached: bool) -> f64 {
    let mut cpu = cpu_from(memory);
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(0, iterations);

    // Five guest instructions a round: `bl`, the leaf's `mov`, `bx lr`, `subs`, `bne`.
    let budget = (iterations as u64) * 5 + 1;
    let start = Instant::now();
    if cached {
        cpu.run_cached(budget)
            .expect("the benchmark should raise no exception");
    } else {
        cpu.run(budget)
            .expect("the benchmark should raise no exception");
    }
    budget as f64 / start.elapsed().as_secs_f64() / 1_000_000.0
}

fn call_return_program() -> SimpleMemory {
    let mut memory = SimpleMemory::new(0, 0x4000);
    memory.write_words(
        CODE,
        &[
            0xEB00_0002, // bl   CODE+16 (the leaf)
            0xE250_0001, // subs r0, r0, #1
            0x1AFF_FFFC, // bne  CODE
            0xEAFF_FFFE, // b . (never reached: the budget runs out inside the loop)
            0xE3A0_3007, // mov  r3, #7 (the leaf: branch-free, never touches r14)
            0xE12F_FF1E, // bx   lr
        ],
    );
    memory.write_words(SPIN, &[0xEAFF_FFFE]);
    memory
}

/// The cache entries this loop needs, so a flat reading can be told apart from "the fusion never
/// ran": the call PC keeps three entries unfused and one fused.
fn call_return_block_count() -> usize {
    let mut cpu = cpu_from(call_return_program());
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(0, 1_000);
    cpu.run_cached(5_001)
        .expect("the benchmark should raise no exception");
    cpu.cached_block_count()
}

/// The cache entries the same loop needs with and without the fusion, so a "no gain" reading cannot
/// be explained away by "the fusion never ran".
fn jump_through_block_count(fuse: bool) -> usize {
    let mut cpu = cpu_from(jump_through_program());
    cpu.set_x64_options(rynarmic::backend::X64Options {
        x64_jump_through: fuse,
        ..rynarmic::backend::X64Options::default()
    });
    cpu.state.set_pc(CODE);
    cpu.state.set_reg(1, 1_000);
    cpu.run_cached(4_001)
        .expect("the benchmark should raise no exception");
    cpu.cached_block_count()
}

/// Best of several runs, because this measurement is noisy in one direction only.
/// Repeating the same binary on the machine this was written on moved a row by up to 49% (`Thumb
/// with PC-relative loads` ranged 1926-2875 MIPS over three runs) — thermal drift on a laptop, not
/// code. Noise only ever makes a run *slower*, so the minimum is the closest thing to the number the
/// code owns, and it is the only way a comparison against a stored baseline means anything.
/// `compiled_bench` already did this; this example did not, which is why its first recorded table and
/// its next disagreed by more than any code change could explain.
const ROUNDS: usize = 3;

fn best(mut run: impl FnMut() -> f64) -> f64 {
    (0..ROUNDS).map(|_| run()).fold(f64::MIN, f64::max)
}

fn main() {
    let iterations = 5_000_000;

    // Warm up first, so that the first allocation and a cold instruction cache stay out of the numbers
    bench_arm(100_000, false);
    bench_thumb(100_000, false);
    bench_arm(100_000, true);
    bench_thumb(100_000, true);

    bench_thumb_literal(100_000, false);
    bench_thumb_literal(100_000, true);
    bench_arm_predicated(100_000, false);
    bench_arm_predicated(100_000, true);
    bench_arm_memory(memory_program(SimpleMemory::new(0, 0x4000)), 100_000, false);
    bench_arm_memory(memory_program(SimpleMemory::new(0, 0x4000)), 100_000, true);
    bench_arm_memory(
        SlowMemory {
            inner: memory_program(SimpleMemory::new(0, 0x4000)),
        },
        100_000,
        true,
    );
    bench_arm_stack(stack_program(SimpleMemory::new(0, 0x4000)), 100_000, true);
    bench_arm_jump_through(100_000, true, false);
    bench_arm_jump_through(100_000, true, true);

    let arm_step = best(|| bench_arm(iterations, false));
    let thumb_step = best(|| bench_thumb(iterations, false));
    let arm_cached = best(|| bench_arm(iterations, true));
    let thumb_cached = best(|| bench_thumb(iterations, true));

    println!("iterations: {iterations} (two instructions each), best of {ROUNDS} runs\n");
    println!("A32   interpreted: {arm_step:7.1} MIPS");
    println!(
        "A32   block cache: {arm_cached:7.1} MIPS  ({:.2}x)",
        arm_cached / arm_step
    );
    println!("Thumb interpreted: {thumb_step:7.1} MIPS");
    println!(
        "Thumb block cache: {thumb_cached:7.1} MIPS  ({:.2}x)",
        thumb_cached / thumb_step
    );
    let lit_step = best(|| bench_thumb_literal(iterations, false));
    let lit_cached = best(|| bench_thumb_literal(iterations, true));
    println!();
    let pred_step = best(|| bench_arm_predicated(iterations, false));
    let pred_cached = best(|| bench_arm_predicated(iterations, true));
    println!("A32 with conditional execution (four per round):");
    println!("  interpreted: {pred_step:7.1} MIPS");
    println!(
        "  block cache: {pred_cached:7.1} MIPS  ({:.2}x)",
        pred_cached / pred_step
    );
    println!();
    println!("Thumb with PC-relative loads (four per round):");
    println!("  interpreted: {lit_step:7.1} MIPS");
    println!(
        "  block cache: {lit_cached:7.1} MIPS  ({:.2}x)",
        lit_cached / lit_step
    );
    println!();
    println!("A32 register-to-register ALU loop (fourteen per round):");
    let rr_cached = best(|| bench_arm_reg_reg(iterations, true));
    println!("  block cache: {rr_cached:7.1} MIPS");
    println!();
    println!("A32 immediate-to-cached-destination ALU loop (six per round):");
    let ih_cached = best(|| bench_arm_imm_home(iterations, true));
    println!("  block cache: {ih_cached:7.1} MIPS");
    println!();
    println!("A32 immediate-to-cached-destination ALU loop, body twice (twelve per round):");
    let ip_cached = best(|| bench_arm_imm_pair(iterations, true));
    println!("  block cache: {ip_cached:7.1} MIPS");
    println!();
    println!("A32 load/store loop (one load and one store per round):");
    let mem_step = best(|| {
        bench_arm_memory(
            memory_program(SimpleMemory::new(0, 0x4000)),
            iterations,
            false,
        )
    });
    let mem_window = best(|| {
        bench_arm_memory(
            memory_program(SimpleMemory::new(0, 0x4000)),
            iterations,
            true,
        )
    });
    let mem_callback = best(|| {
        bench_arm_memory(
            SlowMemory {
                inner: memory_program(SimpleMemory::new(0, 0x4000)),
            },
            iterations,
            true,
        )
    });
    println!("  interpreted:          {mem_step:7.1} MIPS");
    println!(
        "  block cache, callback:{mem_callback:7.1} MIPS  ({:.2}x)",
        mem_callback / mem_step
    );
    println!(
        "  block cache, window:  {mem_window:7.1} MIPS  ({:.2}x, {:.2}x the callback)",
        mem_window / mem_step,
        mem_window / mem_callback
    );
    println!();
    println!();
    println!("A32 load/store loop, 4 KiB window (limit `0xFFC` fits one `cmp`):");
    let mem_small = best(|| {
        bench_arm_memory(
            SmallWindow {
                inner: memory_program(SimpleMemory::new(0, 0x4000)),
            },
            iterations,
            true,
        )
    });
    println!("  block cache, window:  {mem_small:7.1} MIPS");
    println!();

    println!("A32 cross-segment loop (read `DATA`, write `HEAP`, two 4 KiB windows):");
    let two_window = best(|| {
        bench_arm_two_windows(
            TwoWindows {
                inner: two_window_program(SimpleMemory::new(0, 0x4000)),
            },
            iterations,
        )
    });
    println!("  block cache, two windows: {two_window:7.1} MIPS");
    let second_only = best(|| {
        bench_arm_second_window(
            TwoWindows {
                inner: memory_program(SimpleMemory::new(0, 0x4000)),
            },
            iterations,
        )
    });
    println!("  block cache, second window only: {second_only:7.1} MIPS");
    println!();

    println!("A32 push/pop loop (eight register accesses per round):");
    let stk_step = best(|| {
        bench_arm_stack(
            stack_program(SimpleMemory::new(0, 0x4000)),
            iterations,
            false,
        )
    });
    let stk_window = best(|| {
        bench_arm_stack(
            stack_program(SimpleMemory::new(0, 0x4000)),
            iterations,
            true,
        )
    });
    let stk_callback = best(|| {
        bench_arm_stack(
            SlowMemory {
                inner: stack_program(SimpleMemory::new(0, 0x4000)),
            },
            iterations,
            true,
        )
    });
    println!("  interpreted:          {stk_step:7.1} MIPS");
    println!(
        "  block cache, callback:{stk_callback:7.1} MIPS  ({:.2}x)",
        stk_callback / stk_step
    );
    println!(
        "  block cache, window:  {stk_window:7.1} MIPS  ({:.2}x, {:.2}x the callback)",
        stk_window / stk_step,
        stk_window / stk_callback
    );
    println!();
    let stk8_window = best(|| {
        bench_arm_stack(
            stack8_program(SimpleMemory::new(0, 0x4000)),
            iterations,
            true,
        )
    });
    let stk8_callback = best(|| {
        bench_arm_stack(
            SlowMemory {
                inner: stack8_program(SimpleMemory::new(0, 0x4000)),
            },
            iterations,
            true,
        )
    });
    println!("A32 push/pop loop (sixteen register accesses per round, eight per list):");
    println!(
        "  block cache, callback:{stk8_callback:7.1} MIPS; window: {stk8_window:7.1} MIPS  ({:.2}x the callback)",
        stk8_window / stk8_callback
    );
    println!();
    println!("A32 call/return loop (`push {{r4,lr}}` … `pop {{r4,pc}}`, three per round):");
    let exc_step = best(|| {
        bench_arm_exchange(
            exchange_program(SimpleMemory::new(0, 0x4000)),
            iterations,
            false,
        )
    });
    let exc_cached = best(|| {
        bench_arm_exchange(
            exchange_program(SimpleMemory::new(0, 0x4000)),
            iterations,
            true,
        )
    });
    println!("  interpreted:          {exc_step:7.1} MIPS");
    println!(
        "  block cache:          {exc_cached:7.1} MIPS  ({:.2}x)",
        exc_cached / exc_step
    );
    println!();
    println!("A32 call loop (`bl` into a leaf, `bx lr`, then `subs; bne`, five per round):");
    let cr_cached = best(|| bench_arm_call_return(call_return_program(), iterations, true));
    let cr_step = best(|| bench_arm_call_return(call_return_program(), iterations, false));
    println!("  interpreted:          {cr_step:7.1} MIPS");
    println!(
        "  block cache:          {cr_cached:7.1} MIPS  ({:.2}x)",
        cr_cached / cr_step
    );
    println!("  cache entries:        {}", call_return_block_count());
    println!();
    println!("A32 jump-through loop (`add; b` then `subs; bne`, two blocks per round):");
    let jt_unfused = best(|| bench_arm_jump_through(iterations, true, false));
    let jt_fused = best(|| bench_arm_jump_through(iterations, true, true));
    println!("  block cache:          {jt_unfused:7.1} MIPS");
    println!(
        "  block cache, fused:   {jt_fused:7.1} MIPS  ({:.2}x)",
        jt_fused / jt_unfused
    );
    println!(
        "  cache entries:        {} without the fusion, {} with it",
        jump_through_block_count(false),
        jump_through_block_count(true)
    );
    println!();
    println!(
        "Note: the block cache removes repeated decoding and per-instruction PC dispatch; translating blocks to machine code adds another order of magnitude."
    );
    println!(
        "      Registers stay in memory between blocks; see the load/store row for the access path."
    );
}
