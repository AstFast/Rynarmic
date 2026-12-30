// Loads the wasm32 build of rynarmic-capi and drives the same ryn_* ABI the Windows DLL and the
// JNI library expose. On wasm32 the core runs on the interpreter (the wasm emitter is a separate
// capability), so this proves API parity, not throughput.
//
// Usage: node tools/capi-smoke.mjs [target/wasm32-unknown-unknown/release/rynarmic_capi.wasm]

import { readFileSync } from 'node:fs';

const modulePath =
  process.argv[2] ?? 'target/wasm32-unknown-unknown/release/rynarmic_capi.wasm';
const { instance } = await WebAssembly.instantiate(readFileSync(modulePath), {});
const e = instance.exports;
// Allocation (ryn_new, and the core's IR scratch while running) can grow linear memory and detach
// an old ArrayBuffer, so every access re-reads the current buffer.
const mem = () => new Uint8Array(e.memory.buffer);
const view = () => new DataView(e.memory.buffer);

function require(condition, message) {
  if (!condition) throw new Error(message);
}
function u32(value) {
  return value >>> 0;
}
function writeWords(ptr, words) {
  words.forEach((word, index) => view().setUint32(ptr + 4 * index, word, true));
}
function readWords(ptr, count) {
  return Array.from({ length: count }, (_, index) => view().getUint32(ptr + 4 * index, true));
}

require(u32(e.ryn_abi_version()) === 3, `abi=${u32(e.ryn_abi_version())}`);
const handle = e.ryn_new(0x4000);
require(handle !== 0, 'ryn_new returned null');
const guest = u32(e.ryn_memory_ptr(handle));
require(guest !== 0, 'ryn_memory_ptr returned null');

// 0x1000: subs r0, r0, #1 / 0x1004: bne 0x1000 / 0x1008: b .
writeWords(guest + 0x1000, [0xe2500001, 0x1afffffd, 0xeafffffe]);
e.ryn_set_reg(handle, 0, 3);
e.ryn_set_pc(handle, 0x1000);

const executed = e.ryn_run(handle, 6n);
const r0 = u32(e.ryn_reg(handle, 0));
const pc = u32(e.ryn_pc(handle));
require(executed === 6n, `executed=${executed}`);
require(r0 === 0, `r0=${r0}`);
require(pc === 0x1008, `pc=0x${pc.toString(16)}`);

// Bulk snapshot through a scratch area at the end of guest RAM.
const scratch = guest + 0x3f00;
const regsPtr = scratch;
require(u32(e.ryn_get_regs(handle, regsPtr)) === 16, 'ryn_get_regs');
const regs = readWords(regsPtr, 16);
require(regs[0] === 0 && regs[15] === 0x1008, 'register snapshot');

// SWI: mov r0,#7 / swi #0x123, with the full exception struct.
writeWords(guest + 0x2000, [0xe3a00007, 0xef000123]);
e.ryn_set_pc(handle, 0x2000);
e.ryn_run(handle, 10n);
const exceptionPtr = scratch + 0x40;
const swiCode = e.ryn_take_exception(handle, exceptionPtr);
const exception = readWords(exceptionPtr, 4);
require(swiCode === 3, `swi code=${swiCode}`);
require(exception[1] === 0x2004, `swi pc=0x${exception[1].toString(16)}`);
require(exception[2] === 0x123, `swi imm=0x${exception[2].toString(16)}`);

e.ryn_reset(handle);
require(u32(e.ryn_pc(handle)) === 0, 'reset pc');
const compiledBlocks = u32(e.ryn_compiled_blocks(handle));
// Crossing the guest address-space boundary must not read low guest RAM.
mem()[guest] = 0x5a;
mem().fill(0xaa, scratch, scratch + 8);
require(u32(e.ryn_read(handle, 0xfffffffc, scratch, 8)) === 0, 'read wrapped');
require(mem().subarray(scratch, scratch + 8).every((byte) => byte === 0), 'read zero-fill');
// wasm32 uses 32-bit usize: a wide fetch at UINT32_MAX must not overflow its slice end.
e.ryn_set_pc(handle, 0xffffffff);
e.ryn_run(handle, 1n);

e.ryn_free(handle);

console.log(
  `wasm capi smoke ok: abi=3 executed=${executed} r0=${r0} ` +
    `pc=0x${pc.toString(16)} swi=0x${exception[2].toString(16)}@0x${exception[1].toString(16)} ` +
    `compiled_blocks=${compiledBlocks}`,
);
