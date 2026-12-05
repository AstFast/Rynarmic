# rynarmic-jni

JNI binding over [`rynarmic-capi`](../rynarmic-capi). The core, the memory model, the exception
structure and the `ryn_*` ABI live there; this crate adds `Java_com_rynarmic_NativeCore_*` symbols
and the byte/int array copies. `librynarmic_jni.so` embeds the C ABI, so an Android host and a
native C host drive the same functions.

## Layout

```
src/jni_bridge.rs   Java_com_rynarmic_NativeCore_* wrappers (array copies only)
android/com/rynarmic/NativeCore.java   reference Java surface
android/com/rynarmic/Smoke.java        JVM end-to-end smoke
```

The C header, ABI version and native smoke live in `rynarmic-capi`.

## Build

Host (for the JVM smoke):

```sh
cargo build --release -p rynarmic-jni          # rynarmic_jni.dll / librynarmic_jni.so
```

Android (`aarch64-linux-android`), with the NDK:

```sh
NDK="$ANDROID_NDK_HOME"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/clang.exe"
export RUSTFLAGS='-C link-arg=--target=aarch64-linux-android24 -C link-arg=-fuse-ld=lld'
cargo build --release -p rynarmic-jni --target aarch64-linux-android
# target/aarch64-linux-android/release/librynarmic_jni.so -> app/src/main/jniLibs/arm64-v8a/
```

On Windows, point the linker at `clang.exe`, not the NDK's `*-clang.cmd`: Cargo starts the linker
with `CreateProcess`, which does not run batch files. `--target` replaces what the wrapper adds;
clang finds `../sysroot` relative to its own `bin/`.

## Java usage

```java
import com.rynarmic.NativeCore;

try (NativeCore core = new NativeCore(0x4000)) {   // or new NativeCore(base, size)
    core.load(0x1000, code);       // byte[] of A32/Thumb machine code
    int[] regs = new int[16];
    regs[0] = 3;
    core.setRegs(regs);
    core.setPc(0x1000);

    long executed = core.run(6);   // block granularity, like Cpu::run_cached
    int[] info = new int[4];       // { code, pc, detail, kind }
    int code = core.takeException(info);
    core.getRegs(regs);
}
```

`System.loadLibrary("rynarmic_jni")` is called by `NativeCore`; put `librynarmic_jni.so` in the
app's `jniLibs/arm64-v8a/`.

## Java surface

| Java | Notes |
|---|---|
| `NativeCore.ABI_VERSION` | mirrors `ryn_abi_version()` (currently 3) |
| `new NativeCore(int size)` / `(int base, int size)` | flat guest memory, 1..=256 MiB |
| `memoryBase()/memorySize()` | what was mapped |
| `load/read` | byte-array copy; read zero-fills out of range |
| `run(long max)` | returns executed; block granularity |
| `takeException()/takeException(int[4])` | latched, cleared on read |
| `reset()` | zeroes registers/CPSR; memory and code cache untouched |
| `getRegs/setRegs(int[16])` | one coherent snapshot |
| `reg/setReg/pc/setPc/cpsr/setCpsr` | per-field accessors |
| `setJit/setFastmem` | toggling clears the block cache |
| `invalidate()` | after guest code rewrites itself |
| `compiledBlocks()` | diagnostic |

Exception and fault-kind constants mirror the C header. For an SWI/BKPT, `info[1]` is the
instruction PC — service it, then advance by 4.

## Verification

```sh
cargo build --release -p rynarmic-jni
mkdir -p target/java
javac -d target/java android/com/rynarmic/*.java
java -Djava.library.path=target/release -cp target/java com.rynarmic.Smoke
```

Expected: `jni smoke ok: executed=6 r0=0 pc=0x1008 blocks=1 swi=0x123@0x2004 abi=3`.
The native (no JVM) and wasm proofs of the same ABI are in `rynarmic-capi`.

## Limits

- One flat guest memory range; disjoint regions or MMIO need a host mapper (or the Rust `Memory`
  trait) rather than this bridge.
- One handle is not thread-safe; create one per thread or serialize calls.
- JNI symbol names embed `com.rynarmic.NativeCore`; renaming the package or class means renaming
  the exports (or switching to `RegisterNatives`).
- Panics abort (the release profile is `panic = "abort"`).
