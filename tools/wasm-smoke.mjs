// Loads a module emitted by `examples/wasm_export.rs` in a real JS engine and checks that it
// runs: no access fault, a positive instruction count, and the kernel's expected final register.
// This is the WASM platform's end-to-end gate — the Rust emitter is verified by `wasm_diff`
// (wasmi), and this proves the artifact also instantiates and executes outside Rust.
//
// Usage: node tools/wasm-smoke.mjs <export-dir> [module.wasm]

import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = process.argv[2];
const moduleName = process.argv[3] ?? 'batch_inline.wasm';
if (!dir) {
  console.error('usage: node tools/wasm-smoke.mjs <export-dir> [module.wasm]');
  process.exit(2);
}

const index = JSON.parse(readFileSync(join(dir, 'index.json'), 'utf8'));
const ram = readFileSync(join(dir, 'ram.bin'));
const BUDGET = 1 << 30;

const memory = new WebAssembly.Memory({ initial: 2, maximum: 2 });
new Uint8Array(memory.buffer).set(ram.subarray(0, memory.buffer.byteLength));
const view = new DataView(memory.buffer);

const instance = new WebAssembly.Instance(
  new WebAssembly.Module(readFileSync(join(dir, moduleName))),
  { env: { memory } },
);
const run = instance.exports.run;
if (typeof run !== 'function') {
  throw new Error(`${moduleName} must export run(pc, budget)`);
}

for (const { r, v } of index.regs) view.setUint32(index.r_base + 4 * r, v, true);
view.setUint32(index.cpsr_off, 0, true);
view.setUint32(index.fault_off, 0, true);
view.setUint32(index.budget_off, BUDGET, true);

const pc = run(index.entry, BUDGET);
const fault = view.getUint32(index.fault_off, true);
if (fault !== 0) {
  throw new Error(`access fault at pc=0x${(pc >>> 0).toString(16)}`);
}
const left = view.getInt32(index.budget_off, true);
const executed = BUDGET - left;
if (executed <= 0) {
  throw new Error('the kernel executed no instructions');
}
const r2 = view.getUint32(index.r_base + 8, true);
if (index.kernel === 'loop' && r2 !== 0) {
  throw new Error(`loop must finish with r2=0, got 0x${r2.toString(16)}`);
}

console.log(
  `wasm smoke ok: kernel=${index.kernel} module=${moduleName} ` +
    `pc=0x${(pc >>> 0).toString(16)} executed=${executed} r2=0x${r2.toString(16)}`,
);
