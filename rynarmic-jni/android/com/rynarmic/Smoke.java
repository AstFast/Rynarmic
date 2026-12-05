package com.rynarmic;

import java.util.Arrays;

/**
 * End-to-end JNI smoke: run a countdown loop, read state and code back, service an SWI with its
 * detail, and reset.
 *
 * <p>Run with the native library on {@code java.library.path}, e.g.
 * {@code java -Djava.library.path=target/release -cp target/java com.rynarmic.Smoke}.
 */
public final class Smoke {
    public static void main(String[] args) {
        require(NativeCore.ABI_VERSION == 3, "unexpected ABI " + NativeCore.ABI_VERSION);

        int[] words = {
            0xE2500001, // subs r0, r0, #1
            0x1AFFFFFD, // bne  0x1000
            0xEAFFFFFE, // b    .
        };
        byte[] code = toBytes(words);
        byte[] swi = toBytes(new int[] {
            0xE3A00007, // mov r0, #7
            0xEF000123, // swi #0x123
        });

        try (NativeCore core = new NativeCore(0x4000)) {
            require(core.memoryBase() == 0, "base");
            require(core.memorySize() == 0x4000, "size");

            core.load(0x1000, code);
            int[] regs = new int[16];
            regs[0] = 3;
            core.setRegs(regs);
            core.setPc(0x1000);

            long executed = core.run(6);
            int[] after = new int[16];
            core.getRegs(after);
            int exception = core.takeException();
            int blocks = core.compiledBlocks();

            byte[] back = new byte[code.length];
            core.read(0x1000, back);

            require(executed == 6, "executed=" + executed);
            require(after[0] == 0, "r0=" + after[0]);
            require(after[15] == 0x1008, "pc=" + Integer.toHexString(after[15]));
            require(exception == NativeCore.EXC_NONE, "exception=" + exception);
            require(blocks > 0, "no block compiled");
            require(Arrays.equals(code, back), "memory read-back differs");

            // SWI: the stop reports the instruction PC and the immediate.
            core.load(0x2000, swi);
            core.setPc(0x2000);
            core.run(10);
            int[] info = new int[4];
            int swiCode = core.takeException(info);
            require(swiCode == NativeCore.EXC_SWI, "swi code=" + swiCode);
            require(info[1] == 0x2004, "swi pc=" + Integer.toHexString(info[1]));
            require(info[2] == 0x123, "swi imm=" + Integer.toHexString(info[2]));
            require(core.reg(0) == 7, "mov before the SWI");

            core.reset();
            require(core.pc() == 0, "reset pc");
            int[] zeroed = new int[16];
            core.getRegs(zeroed);
            for (int value : zeroed) {
                require(value == 0, "reset left a register set");
            }

            System.out.println(
                    "jni smoke ok: executed=" + executed
                            + " r0=" + after[0]
                            + String.format(" pc=0x%x", after[15])
                            + " blocks=" + blocks
                            + String.format(" swi=0x%x@0x%x", info[2], info[1])
                            + " abi=" + NativeCore.ABI_VERSION);
        }
    }

    private static byte[] toBytes(int[] words) {
        byte[] bytes = new byte[words.length * 4];
        for (int i = 0; i < words.length; i++) {
            bytes[4 * i] = (byte) words[i];
            bytes[4 * i + 1] = (byte) (words[i] >>> 8);
            bytes[4 * i + 2] = (byte) (words[i] >>> 16);
            bytes[4 * i + 3] = (byte) (words[i] >>> 24);
        }
        return bytes;
    }

    private static void require(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }
}
