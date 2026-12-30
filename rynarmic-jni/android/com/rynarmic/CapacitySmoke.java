package com.rynarmic;

import java.util.Arrays;
import java.util.Locale;

/** Explicit capacity check; kept separate from the small CI smoke test. */
public final class CapacitySmoke {
    private static final int MIB = 1 << 20;

    public static void main(String[] args) {
        checkMemory(0, 64 * MIB);
        checkMemory(0x80000000, 256 * MIB);
        boolean rejected = false;
        try (NativeCore ignored = new NativeCore(256 * MIB + 1)) {
            throw new AssertionError("allocation above the API limit succeeded");
        } catch (IllegalArgumentException expected) {
            rejected = true;
        }
        require(rejected, "memory size limit");
        System.out.println("capacity smoke ok: above-limit allocation rejected");
    }

    private static void checkMemory(int base, int size) {
        try (NativeCore core = new NativeCore(base, size)) {
            require(core.memoryBase() == base && core.memorySize() == size, "mapping metadata");
            byte[] source = new byte[MIB];
            byte[] out = new byte[MIB];
            long start = System.nanoTime();
            // First write every region, then revisit it: catch aliases between distant offsets.
            for (int offset = 0; offset < size; offset += MIB) {
                Arrays.fill(source, (byte) (offset / MIB));
                core.load(base + offset, source);
            }
            for (int offset = 0; offset < size; offset += MIB) {
                Arrays.fill(source, (byte) (offset / MIB));
                core.read(base + offset, out);
                require(Arrays.equals(source, out), "full memory sweep at offset " + offset);
            }
            double sweepMs = (System.nanoTime() - start) / 1e6;

            byte[] large = new byte[64 * MIB];
            for (int i = 0; i < large.length; i++) large[i] = (byte) (i ^ (i >>> 13));
            byte[] back = new byte[large.length];
            start = System.nanoTime();
            core.load(base + size - large.length, large);
            core.read(base + size - large.length, back);
            double pairMs = (System.nanoTime() - start) / 1e6;
            require(Arrays.equals(large, back), "64 MiB contiguous round trip");

            byte[] tail = {11, 22, 33, 44, 55, 66, 77, 88};
            core.load(base + size - 4, tail);
            byte[] clipped = new byte[8];
            Arrays.fill(clipped, (byte) 0x55);
            core.read(base + size - 4, clipped);
            require(Arrays.equals(clipped, new byte[] {11, 22, 33, 44, 0, 0, 0, 0}),
                    "end-of-mapping clipping");

            byte[] code = {42, 0, (byte) 0xA0, (byte) 0xE3,
                    (byte) 0xFE, (byte) 0xFF, (byte) 0xFF, (byte) 0xEA};
            core.load(base + 0xA00, code); // mov r0, #42; b .
            core.setPc(base + 0xA00);
            core.run(100);
            require(core.reg(0) == 42 && core.pc() == base + 0xA04, "execution in large mapping");
            require(core.takeException() == NativeCore.EXC_NONE, "execution exception");
            require(core.compiledBlocks() > 0, "execution must use native JIT");
            System.out.printf(Locale.ROOT,
                    "memory_mib=%d base=0x%08x verified_bytes=%d sweep_ms=%.2f transfer_mib=64 pair_ms=%.2f jit=ok%n",
                    size / MIB, base, size, sweepMs, pairMs);
        }
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
