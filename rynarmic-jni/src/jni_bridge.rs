//! `Java_com_rynarmic_NativeCore_*` symbols. Every function is a thin wrapper over the C ABI in
//! the crate root; the only JNI work here is copying arrays.
//!
//! Changing the Java package or class name changes these symbol names — keep them in step with
//! `android/com/rynarmic/NativeCore.java`.

use jni::JNIEnv;
use jni::objects::{JByteArray, JClass, JIntArray};
use jni::sys::{jboolean, jint, jlong};

use rynarmic_capi::Core;

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeAbiVersion(
    _env: JNIEnv,
    _class: JClass,
) -> jint {
    rynarmic_capi::RYN_ABI_VERSION as jint
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeNew(
    _env: JNIEnv,
    _class: JClass,
    memory_size: jint,
) -> jlong {
    if memory_size <= 0 {
        return 0;
    }
    rynarmic_capi::ryn_new(memory_size as u32) as usize as jlong
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeNewAt(
    _env: JNIEnv,
    _class: JClass,
    base: jint,
    memory_size: jint,
) -> jlong {
    if memory_size <= 0 {
        return 0;
    }
    rynarmic_capi::ryn_new_at(base as u32, memory_size as u32) as usize as jlong
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeFree(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    unsafe { rynarmic_capi::ryn_free(handle as usize as *mut Core) };
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeMemoryBase(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jint {
    unsafe { rynarmic_capi::ryn_memory_base(handle as usize as *mut Core) as jint }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeMemorySize(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jint {
    unsafe { rynarmic_capi::ryn_memory_size(handle as usize as *mut Core) as jint }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeLoad(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    address: jint,
    data: JByteArray,
) {
    let len = match env.get_array_length(&data) {
        Ok(n) if n > 0 => n as usize,
        _ => return,
    };
    let mut bytes = vec![0i8; len];
    if env.get_byte_array_region(&data, 0, &mut bytes).is_err() {
        return;
    }
    unsafe {
        rynarmic_capi::ryn_load(
            handle as usize as *mut Core,
            address as u32,
            bytes.as_ptr() as *const u8,
            len as u32,
        );
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeRead(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    address: jint,
    out: JByteArray,
) {
    let len = match env.get_array_length(&out) {
        Ok(n) if n > 0 => n as usize,
        _ => return,
    };
    let mut bytes = vec![0i8; len];
    unsafe {
        rynarmic_capi::ryn_read(
            handle as usize as *mut Core,
            address as u32,
            bytes.as_mut_ptr() as *mut u8,
            len as u32,
        );
    }
    let _ = env.set_byte_array_region(&out, 0, &bytes);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeRun(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    max_instructions: jlong,
) -> jlong {
    unsafe {
        rynarmic_capi::ryn_run(handle as usize as *mut Core, max_instructions as u64) as jlong
    }
}

/// Fills `out` with `{ code, pc, detail, kind }` when it has room for four ints; returns the code.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeTakeException(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    out: JIntArray,
) -> jint {
    let mut exception = rynarmic_capi::RynException::default();
    let code =
        unsafe { rynarmic_capi::ryn_take_exception(handle as usize as *mut Core, &mut exception) };
    let has_room = env.get_array_length(&out).is_ok_and(|len| len >= 4);
    if has_room {
        let fields = [
            exception.code,
            exception.pc as jint,
            exception.detail as jint,
            exception.kind as jint,
        ];
        let _ = env.set_int_array_region(&out, 0, &fields);
    }
    code
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeReset(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    unsafe { rynarmic_capi::ryn_reset(handle as usize as *mut Core) };
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeGetRegs(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    out: JIntArray,
) {
    let mut regs = [0u32; 16];
    let copied =
        unsafe { rynarmic_capi::ryn_get_regs(handle as usize as *mut Core, regs.as_mut_ptr()) };
    if copied == 16 && env.get_array_length(&out).is_ok_and(|len| len >= 16) {
        let signed: [jint; 16] = std::array::from_fn(|i| regs[i] as jint);
        let _ = env.set_int_array_region(&out, 0, &signed);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeSetRegs(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    input: JIntArray,
) {
    let mut signed = [0i32; 16];
    if env.get_int_array_region(&input, 0, &mut signed).is_err() {
        return;
    }
    let regs: [u32; 16] = std::array::from_fn(|i| signed[i] as u32);
    unsafe {
        rynarmic_capi::ryn_set_regs(handle as usize as *mut Core, regs.as_ptr());
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeReg(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    index: jint,
) -> jint {
    unsafe { rynarmic_capi::ryn_reg(handle as usize as *mut Core, index as u32) as jint }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeSetReg(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    index: jint,
    value: jint,
) {
    unsafe { rynarmic_capi::ryn_set_reg(handle as usize as *mut Core, index as u32, value as u32) };
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativePc(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jint {
    unsafe { rynarmic_capi::ryn_pc(handle as usize as *mut Core) as jint }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeSetPc(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    value: jint,
) {
    unsafe { rynarmic_capi::ryn_set_pc(handle as usize as *mut Core, value as u32) };
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeCpsr(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jint {
    unsafe { rynarmic_capi::ryn_cpsr(handle as usize as *mut Core) as jint }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeSetCpsr(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    value: jint,
) {
    unsafe { rynarmic_capi::ryn_set_cpsr(handle as usize as *mut Core, value as u32) };
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeSetJit(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    enabled: jboolean,
) {
    unsafe { rynarmic_capi::ryn_set_jit(handle as usize as *mut Core, enabled as u32) };
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeSetFastmem(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    enabled: jboolean,
) {
    unsafe { rynarmic_capi::ryn_set_fastmem(handle as usize as *mut Core, enabled as u32) };
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeInvalidate(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    unsafe { rynarmic_capi::ryn_invalidate(handle as usize as *mut Core) };
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeCompiledBlocks(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jint {
    unsafe { rynarmic_capi::ryn_compiled_blocks(handle as usize as *mut Core) as jint }
}
