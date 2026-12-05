# rynarmic-capi

Platform-neutral C ABI for rynarmic. One `Cpu<SimpleMemory>` per handle, driven through the same
`ryn_*` functions from every host:

| Host | Artifact | Symbol carrier |
|---|---|---|
| Windows | `rynarmic_capi.dll` + `rynarmic.h` | native exports |
| Linux / macOS | `librynarmic_capi.so` / `.dylib`, `.a` | native exports |
| Android | `librynarmic_jni.so` (the JNI crate links this in) | native exports inside the JNI library |
| WebAssembly | `rynarmic_capi.wasm` | wasm exports + exported `memory` |

The header is [`include/rynarmic.h`](include/rynarmic.h); ABI version **3**.

## Model

- Guest memory is a **flat native buffer** with a configurable base. Bulk access uses
  `ryn_memory_ptr` (the buffer address; a linear-memory offset in the wasm build) rather than
  copying through `ryn_load`/`ryn_read`.
- The handle is a raw pointer, not thread-safe: one handle belongs to one thread at a time.
- On native hosts the core runs on the JIT (x64 or AArch64); on wasm32 it runs on the interpreter.
  The wasm **performance** path is the separate emitter (`backend::wasm`), not this ABI.
- Exceptions are latched by `ryn_run` and read with `ryn_take_exception`: code, stop PC, detail
  (SWI/BKPT immediate, undefined encoding, or fault address) and fault kind. For SWI/BKPT, service
  the call and advance `pc` by 4; a JIT access fault reports the block start.

## Build

Native:

```sh
cargo build --release -p rynarmic-capi      # DLL / .so / .dylib, plus .a and .rlib
```

Android (inside the JNI library):

```sh
NDK="$ANDROID_NDK_HOME"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/clang.exe"
export RUSTFLAGS='-C link-arg=--target=aarch64-linux-android24 -C link-arg=-fuse-ld=lld'
cargo build --release -p rynarmic-capi -p rynarmic-jni --target aarch64-linux-android
```

wasm32:

```sh
rustup target add wasm32-unknown-unknown
cargo build --release -p rynarmic-capi --target wasm32-unknown-unknown
# -> target/wasm32-unknown-unknown/release/rynarmic_capi.wasm
```

On Windows, point the linker at `clang.exe`, not the NDK's `*-clang.cmd` (Cargo does not run batch
files through `cmd.exe`).

## C usage

```c
#include "rynarmic.h"

RynCore *core = ryn_new(0x4000);
uint8_t *ram = ryn_memory_ptr(core);
memcpy(ram + 0x1000, code, code_len);
ryn_set_regs(core, regs);            /* sixteen u32s */
ryn_set_pc(core, 0x1000);

uint64_t executed = ryn_run(core, 6);
RynException exc;
int code = ryn_take_exception(core, &exc);
if (code == RYN_EXC_SWI) {
    /* service exc.detail, then */
    ryn_set_pc(core, exc.pc + 4);
}
ryn_free(core);
```

wasm (JS) sees the same names; `ryn_run` takes/returns a **BigInt** (`6n`), handles and pointers
are plain numbers, and `memory` is exported for views over `ryn_memory_ptr`:

```js
const { instance } = await WebAssembly.instantiate(bytes, {});
const e = instance.exports;
const handle = e.ryn_new(0x4000);
const ptr = e.ryn_memory_ptr(handle) >>> 0;
new DataView(e.memory.buffer).setUint32(ptr + 0x1000, 0xe2500001, true);
```

## Verification

```sh
cargo test -p rynarmic-capi                                  # native (x64 JIT) witnesses
cargo test -p rynarmic-capi --target aarch64-unknown-linux-musl -- --test-threads=1   # qemu
cargo build --release -p rynarmic-capi --example smoke --target aarch64-linux-android
adb push target/aarch64-linux-android/release/examples/smoke /data/local/tmp/
adb shell 'chmod 755 /data/local/tmp/smoke; RYN_JIT_WX=1 taskset 80 /data/local/tmp/smoke'
node tools/capi-smoke.mjs                                    # wasm32 (interpreter)
```

Expected native: `capi smoke ok: executed=6 r0=0 pc=0x1008 blocks=1`.
Expected wasm: `wasm capi smoke ok: abi=3 executed=6 r0=0 pc=0x1008 swi=0x123@0x2004 compiled_blocks=0`.
