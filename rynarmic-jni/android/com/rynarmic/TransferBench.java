package com.rynarmic;

/** JNI byte-array transfer microbenchmark. Run in separate JVMs for each native library. */
public final class TransferBench {
    public static void main(String[] args) {
        try (NativeCore core = new NativeCore(2 << 20)) {
            for (int size : new int[] {64, 4096, 1 << 20}) {
                byte[] data = new byte[size];
                data[0] = 42;
                int iterations = Math.max(512, (64 << 20) / size);
                for (int i = 0; i < iterations; i++) {
                    core.load(0, data);
                    core.read(0, data);
                }
                double[] samples = new double[7];
                for (int sample = 0; sample < samples.length; sample++) {
                    long start = System.nanoTime();
                    for (int i = 0; i < iterations; i++) {
                        core.load(0, data);
                        core.read(0, data);
                    }
                    samples[sample] = (System.nanoTime() - start) / (double) iterations;
                    if (data[0] != 42) throw new AssertionError("transfer corrupted data");
                }
                java.util.Arrays.sort(samples);
                System.out.printf(java.util.Locale.ROOT,
                        "size=%d pair_median_ns=%.1f samples=%d iterations=%d%n",
                        size, samples[samples.length / 2], samples.length, iterations);
            }
        }
    }
}
