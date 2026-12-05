//! Drives the C ABI end to end without a JVM: load a tiny A32 loop, run it, check the result.
//! Cross-compile for `aarch64-linux-android` and run it through adb to validate the ABI on bionic;
//! it is also the native proof that JNI and wasm see the same symbols.

use rynarmic_capi::{
    ryn_compiled_blocks, ryn_free, ryn_load, ryn_new, ryn_pc, ryn_reg, ryn_run, ryn_set_pc,
    ryn_set_reg, ryn_take_exception,
};

fn main() {
    // 0x1000: subs r0, r0, #1
    // 0x1004: bne  0x1000
    // 0x1008: b    .
    let code: Vec<u8> = [0xE250_0001u32, 0x1AFF_FFFD, 0xEAFF_FFFE]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();

    unsafe {
        let handle = ryn_new(0x4000);
        assert!(!handle.is_null(), "the ABI must allocate its core");
        assert_eq!(
            ryn_load(handle, 0x1000, code.as_ptr(), code.len() as u32),
            code.len() as u32
        );
        ryn_set_reg(handle, 0, 3);
        ryn_set_pc(handle, 0x1000);

        let executed = ryn_run(handle, 6);
        let r0 = ryn_reg(handle, 0);
        let pc = ryn_pc(handle);
        let exception = ryn_take_exception(handle, std::ptr::null_mut());
        let blocks = ryn_compiled_blocks(handle);

        assert_eq!(executed, 6, "three subs/bne rounds");
        assert_eq!(r0, 0, "the counter has to reach zero");
        assert_eq!(pc, 0x1008, "the not-taken bne falls through");
        assert_eq!(exception, 0, "the loop raises nothing");
        assert!(blocks > 0, "the JIT has to compile the loop");

        ryn_free(handle);
        println!("capi smoke ok: executed={executed} r0={r0} pc={pc:#x} blocks={blocks}");
    }
}
