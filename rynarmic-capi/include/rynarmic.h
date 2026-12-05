/*
 * Platform-neutral C ABI for rynarmic.
 *
 * The same symbols exist in:
 *   - rynarmic_capi.dll / librynarmic_capi.so / .a   (Windows, Linux, macOS)
 *   - librynarmic_jni.so                              (Android; the JNI layer calls these)
 *   - the wasm32 cdylib                               (exported as .wasm functions)
 *
 * The handle is opaque and not thread-safe: one handle belongs to one thread at a time. Every
 * function accepts NULL and reports "nothing happened" rather than crashing, but a handle that
 * has been freed (or was never valid) must not be passed.
 *
 * Guest memory is a flat native buffer of `memory_size` bytes starting at `base`. Load code with
 * ryn_load, run with ryn_run, then read state back.
 */
#ifndef RYNARMIC_H
#define RYNARMIC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RYN_ABI_VERSION 3u
#define RYN_MAX_MEMORY (256u << 20)

#define RYN_EXC_NONE 0
#define RYN_EXC_UNDEFINED 1
#define RYN_EXC_UNSUPPORTED 2
#define RYN_EXC_SWI 3
#define RYN_EXC_BREAKPOINT 4
#define RYN_EXC_ACCESS_FAULT 5

#define RYN_FAULT_FETCH 1u
#define RYN_FAULT_READ 2u
#define RYN_FAULT_WRITE 3u

typedef struct RynCore RynCore;

/*
 * What the last run stopped on. `detail` is the SWI/BKPT immediate, the undefined instruction
 * encoding, or the faulting address; `kind` is a RYN_FAULT_* code for access faults. `pc` is the
 * guest PC at the stop: for an SWI/BKPT it is the instruction itself (advance by 4 after
 * servicing it), and a JIT-reported access fault reports the block start.
 */
typedef struct RynException {
    int32_t code;
    uint32_t pc;
    uint32_t detail;
    uint32_t kind;
} RynException;

uint32_t ryn_abi_version(void);

RynCore *ryn_new(uint32_t memory_size);
RynCore *ryn_new_at(uint32_t base, uint32_t memory_size);
void ryn_free(RynCore *handle);

uint32_t ryn_memory_base(RynCore *handle);
uint32_t ryn_memory_size(RynCore *handle);
/* Host pointer to the guest memory (a wasm linear address in the wasm32 build). */
uint8_t *ryn_memory_ptr(RynCore *handle);

/* Returns the number of bytes that landed inside the mapped range. */
uint32_t ryn_load(RynCore *handle, uint32_t address, const uint8_t *data, uint32_t len);
/* Returns the number of bytes that were in range; the rest of `data` is zero-filled. */
uint32_t ryn_read(RynCore *handle, uint32_t address, uint8_t *data, uint32_t len);

/* Returns how many guest instructions ran (block granularity). */
uint64_t ryn_run(RynCore *handle, uint64_t max_instructions);

/* Returns the exception code and clears the latch; `out` may be NULL. */
int32_t ryn_take_exception(RynCore *handle, RynException *out);

void ryn_reset(RynCore *handle);

/* Both return 16 on success (sixteen u32s), 0 on a NULL handle/pointer. */
uint32_t ryn_get_regs(RynCore *handle, uint32_t *out);
uint32_t ryn_set_regs(RynCore *handle, const uint32_t *input);

uint32_t ryn_reg(RynCore *handle, uint32_t index);
void ryn_set_reg(RynCore *handle, uint32_t index, uint32_t value);

uint32_t ryn_pc(RynCore *handle);
void ryn_set_pc(RynCore *handle, uint32_t value);
uint32_t ryn_cpsr(RynCore *handle);
void ryn_set_cpsr(RynCore *handle, uint32_t value);

/* 0/1; changing either clears the block cache. On wasm32 the core is always interpreted. */
void ryn_set_jit(RynCore *handle, uint32_t enabled);
void ryn_set_fastmem(RynCore *handle, uint32_t enabled);

/* Discards compiled code; call after the guest rewrites its own code. */
void ryn_invalidate(RynCore *handle);

uint32_t ryn_compiled_blocks(RynCore *handle);

#ifdef __cplusplus
}
#endif

#endif /* RYNARMIC_H */
