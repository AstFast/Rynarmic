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
        checkTransferBoundaries();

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

    private static void checkTransferBoundaries() {
        try (NativeCore core = new NativeCore(0x1000, 8)) {
            byte[] source = {1, 2, 3, 4, 5, 6, 7, 8};
            core.load(0x1000, source);
            byte[] out = new byte[12];
            Arrays.fill(out, (byte) 0x55);
            core.read(0xFFE, out);
            require(Arrays.equals(out, new byte[] {0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0}),
                    "read must clip and zero both ends");
            core.load(0xFFE, source);
            core.read(0x1000, out);
            require(Arrays.equals(out, new byte[] {3, 4, 5, 6, 7, 8, 7, 8, 0, 0, 0, 0}),
                    "load must skip the unmapped prefix");
            core.load(0x1006, source);
            core.read(0x1006, out);
            require(out[0] == 1 && out[1] == 2 && out[2] == 0, "load must clip the tail");
            core.read(0x2000, out);
            require(Arrays.equals(out, new byte[12]), "unmapped reads must clear reused arrays");
            byte[] large = new byte[12 << 10];
            Arrays.fill(large, (byte) 0x55);
            core.read(0, large);
            for (int i = 0; i < large.length; i++) {
                if (i < 0x1000 || i >= 0x1008) {
                    require(large[i] == 0, "zero-fill must span multiple chunks");
                }
            }
            core.read(0x2000, large);
            require(Arrays.equals(large, new byte[large.length]), "fully unmapped large read");
            int pc = core.pc();
            require(core.run(-1) == 0 && core.pc() == pc, "negative run budget");
            core.load(0x1000, new byte[0]);
            core.read(0x1000, new byte[0]);
        }
        try (NativeCore core = new NativeCore(16)) {
            core.load(0, new byte[] {42, 43, 44, 45});
            byte[] out = new byte[8];
            Arrays.fill(out, (byte) 0x55);
            core.read(0xFFFFFFFC, out);
            require(Arrays.equals(out, new byte[8]), "read must not wrap into low guest memory");
        }
        try (NativeCore core = new NativeCore(0xFFFFF000, 0xFFF)) {
            core.load(0xFFFFFFFC, new byte[] {1, 2, 3, 4, 5, 6});
            byte[] out = new byte[6];
            core.read(0xFFFFFFFC, out);
            require(Arrays.equals(out, new byte[] {1, 2, 3, 0, 0, 0}), "high mapping bounds");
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
