package com.rynarmic;

/**
 * Minimal JNI surface for the rynarmic ARMv5TEJ core.
 *
 * <p>Guest memory is a flat native buffer of {@code memorySizeBytes} bytes starting at
 * {@code base}; it is not a Java array. Load code with {@link #load(int, byte[])}, run with
 * {@link #run(long)}, then read state back. One instance is owned by one thread at a time.
 *
 * <p>Load the native library as {@code librynarmic_jni.so} (built for
 * {@code aarch64-linux-android}).
 */
public final class NativeCore implements AutoCloseable {
    static {
        System.loadLibrary("rynarmic_jni");
    }

    /** The native ABI this library implements. */
    public static final int ABI_VERSION = nativeAbiVersion();

    public static final int EXC_NONE = 0;
    public static final int EXC_UNDEFINED = 1;
    public static final int EXC_UNSUPPORTED = 2;
    public static final int EXC_SWI = 3;
    public static final int EXC_BREAKPOINT = 4;
    public static final int EXC_ACCESS_FAULT = 5;

    public static final int FAULT_FETCH = 1;
    public static final int FAULT_READ = 2;
    public static final int FAULT_WRITE = 3;

    private long handle;

    public NativeCore(int memorySizeBytes) {
        this(0, memorySizeBytes);
    }

    public NativeCore(int base, int memorySizeBytes) {
        handle = nativeNewAt(base, memorySizeBytes);
        if (handle == 0) {
            throw new IllegalArgumentException(
                    "memory range must be non-empty, <= 268435456 bytes and fit in 32 bits: base="
                            + base + " size=" + memorySizeBytes);
        }
    }

    @Override
    public void close() {
        long h = handle;
        handle = 0;
        if (h != 0) {
            nativeFree(h);
        }
    }

    public int memoryBase() {
        checkOpen();
        return nativeMemoryBase(handle);
    }

    public int memorySize() {
        checkOpen();
        return nativeMemorySize(handle);
    }

    public void load(int address, byte[] data) {
        checkOpen();
        nativeLoad(handle, address, data);
    }

    public void read(int address, byte[] out) {
        checkOpen();
        nativeRead(handle, address, out);
    }

    /** Runs at most {@code maxInstructions} guest instructions; returns how many actually ran. */
    public long run(long maxInstructions) {
        checkOpen();
        return nativeRun(handle, maxInstructions);
    }

    /** Returns the last run's exception code and clears it (0 = clean). */
    public int takeException() {
        return takeException(new int[4]);
    }

    /**
     * Returns the exception code and, when {@code out} has room for four ints, fills it with
     * {@code { code, pc, detail, kind }}. {@code detail} is the SWI/BKPT immediate, the undefined
     * encoding, or the faulting address; {@code kind} is a {@code FAULT_*} code for access faults.
     * For an SWI/BKPT, {@code pc} is the instruction itself: advance by 4 after servicing it.
     */
    public int takeException(int[] out) {
        checkOpen();
        return nativeTakeException(handle, out);
    }

    /** Zeroes registers, CPSR and any latched exception; memory and compiled code are untouched. */
    public void reset() {
        checkOpen();
        nativeReset(handle);
    }

    /** Copies sixteen guest registers out; {@code out} must have room for 16 ints. */
    public void getRegs(int[] out) {
        checkOpen();
        nativeGetRegs(handle, out);
    }

    /** Copies sixteen guest registers in; {@code in} must have room for 16 ints. */
    public void setRegs(int[] in) {
        checkOpen();
        nativeSetRegs(handle, in);
    }

    public int reg(int index) {
        checkOpen();
        return nativeReg(handle, index);
    }

    public void setReg(int index, int value) {
        checkOpen();
        nativeSetReg(handle, index, value);
    }

    public int pc() {
        checkOpen();
        return nativePc(handle);
    }

    public void setPc(int pc) {
        checkOpen();
        nativeSetPc(handle, pc);
    }

    public int cpsr() {
        checkOpen();
        return nativeCpsr(handle);
    }

    public void setCpsr(int value) {
        checkOpen();
        nativeSetCpsr(handle, value);
    }

    public void setJit(boolean enabled) {
        checkOpen();
        nativeSetJit(handle, enabled);
    }

    public void setFastmem(boolean enabled) {
        checkOpen();
        nativeSetFastmem(handle, enabled);
    }

    /** Discards compiled code and the block cache; call after the guest rewrites code. */
    public void invalidate() {
        checkOpen();
        nativeInvalidate(handle);
    }

    /** How many blocks currently hold compiled code (diagnostic). */
    public int compiledBlocks() {
        checkOpen();
        return nativeCompiledBlocks(handle);
    }

    private void checkOpen() {
        if (handle == 0) {
            throw new IllegalStateException("NativeCore is closed");
        }
    }

    private static native int nativeAbiVersion();

    private static native long nativeNewAt(int base, int memorySize);

    private static native void nativeFree(long handle);

    private static native int nativeMemoryBase(long handle);

    private static native int nativeMemorySize(long handle);

    private static native void nativeLoad(long handle, int address, byte[] data);

    private static native void nativeRead(long handle, int address, byte[] out);

    private static native long nativeRun(long handle, long maxInstructions);

    private static native int nativeTakeException(long handle, int[] out);

    private static native void nativeReset(long handle);

    private static native void nativeGetRegs(long handle, int[] out);

    private static native void nativeSetRegs(long handle, int[] in);

    private static native int nativeReg(long handle, int index);

    private static native void nativeSetReg(long handle, int index, int value);

    private static native int nativePc(long handle);

    private static native void nativeSetPc(long handle, int value);

    private static native int nativeCpsr(long handle);

    private static native void nativeSetCpsr(long handle, int value);

    private static native void nativeSetJit(long handle, boolean enabled);

    private static native void nativeSetFastmem(long handle, boolean enabled);

    private static native void nativeInvalidate(long handle);

    private static native int nativeCompiledBlocks(long handle);
}
