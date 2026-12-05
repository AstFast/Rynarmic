//! Diagnostic: print the machine-code bytes a stretch of instructions compiles to.
use rynarmic::{Memory, backend, block, memory::SimpleMemory};

const CODE: u32 = 0x1000;

fn dump(name: &str, words: &[u32]) {
    let mut memory = SimpleMemory::new(0, 0x8000);
    memory.write_words(CODE, words);
    let translated = match block::translate(&mut memory, CODE, false) {
        Ok(block::Translation::Block(block)) => block,
        _ => return println!("{name}: cannot form a block"),
    };
    let window = memory.fast_window();
    let mut windows = [None; rynarmic::memory::MAX_WINDOWS];
    windows[0] = window;
    let mut arena = backend::CodeArena::new(1 << 20);
    let jit = backend::compile::<SimpleMemory>(&translated, false, windows, &mut arena).unwrap();
    let ptr = jit.entry_ptr();
    let len = jit.code_len();
    println!("{name}: {len} bytes");
    for chunk in 0..len.div_ceil(16) {
        print!("  {:04X}  ", chunk * 16);
        for i in 0..16 {
            let off = chunk * 16 + i;
            if off < len {
                print!("{:02X} ", unsafe { *ptr.add(off) });
            } else {
                print!("   ");
            }
        }
        println!();
    }
}

fn main() {
    // Two adds as a block of their own: prologue, two instructions, epilogue, so each add's shape is visible at a glance
    dump(
        "add r0, r0, r1 ×2",
        &[
            0xE080_0001, // add r0, r0, r1
            0xE080_0001,
            0xEAFF_FFFE, // b .
        ],
    );
    dump(
        "add r0, r1, #7 ×2",
        &[
            0xE281_0007, // add r0, r1, #7
            0xE281_0007,
            0xEAFF_FFFE,
        ],
    );
    dump("mov r0, r1 ×2", &[0xE1A0_0001, 0xE1A0_0001, 0xEAFF_FFFE]);
    let mut filled = vec![0xE1A0_0001u32; 31];
    filled.push(0xEAFF_FFFE);
    dump("mov r0, r1 x31 (fills the block)", &filled);
    // The udiv guard shape: expect to see the capture (0F 9x setcc) and cmovne (0F 45)
    dump(
        "cmp; subcs (shifted); orrcs; cmp (the udiv shape)",
        &[
            0xE150_0001, // cmp   r0, r1
            0x2041_20A0, // subcs r2, r1, r0, lsr #1
            0x2383_3001, // orrcs r3, r3, #1
            0xE150_0001, // cmp   r0, r1 (overwrites the flags at the chain's end)
            0xEAFF_FFFE, // b .
        ],
    );
    // The five shapes `dump_words` measures on the AArch64 side, so the two backends' code size can
    // be compared word for word on identical programs.
    dump(
        "exchange loop",
        &[
            0xE92D_4010, // push {r4,lr}
            0xE250_0001, // subs r0, r0, #1
            0xE8BD_8010, // pop {r4,pc}
        ],
    );
    dump("two-insn self loop", &[0xE250_0001, 0x1AFF_FFFB]);
    dump(
        "list loop",
        &[
            0xE92D_00F0, // push {r4-r7}
            0xE8BD_00F0, // pop {r4-r7}
            0xEAFF_FFFC, // b CODE
        ],
    );
    dump(
        "reg-reg alu loop",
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
        ],
    );
    dump(
        "imm-home alu loop",
        &[
            0xE282_1001, // add r1, r2, #1
            0xE282_3002, // add r3, r2, #2
            0xE021_1003, // eor r1, r1, r3
            0xE584_1000, // str r1, [r4]
            0xE250_0001, // subs r0, r0, #1
            0x1AFF_FFF9, // bne  0x1000
        ],
    );
    dump(
        "window load/store loop",
        &[
            0xE592_1000, // ldr r1, [r2]
            0xE584_1000, // str r1, [r4]
            0xE250_0001, // subs r0, r0, #1
            0x1AFF_FFFD, // bne  0x1000
        ],
    );
}
