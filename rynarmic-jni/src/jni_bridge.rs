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

/// The portion of a Java byte array covered by flat guest memory, without address wraparound.
#[derive(Debug, PartialEq, Eq)]
struct TransferRange {
    array_offset: usize,
    memory_offset: usize,
    len: usize,
}

fn transfer_range(address: u32, len: usize, base: u32, size: u32) -> Option<TransferRange> {
    let start = u64::from(address);
    let from = start.max(u64::from(base));
    let to = (start + len as u64).min(u64::from(base) + u64::from(size));
    (from < to).then(|| TransferRange {
        array_offset: (from - start) as usize,
        memory_offset: (from - u64::from(base)) as usize,
        len: (to - from) as usize,
    })
}

fn zero_array_region(
    env: &JNIEnv<'_>,
    array: &JByteArray<'_>,
    start: usize,
    len: usize,
) -> jni::errors::Result<()> {
    // Out-of-range output needs no heap allocation, even for a large Java array.
    let zeros = [0i8; 4096];
    let mut offset = start;
    let end = start + len;
    while offset < end {
        let count = (end - offset).min(zeros.len());
        env.set_byte_array_region(array, offset as jint, &zeros[..count])?;
        offset += count;
    }
    Ok(())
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
    let handle = handle as usize as *mut Core;
    // SAFETY: the handle follows the same lifetime and single-thread contract as the C ABI.
    let base = unsafe { rynarmic_capi::ryn_memory_base(handle) };
    let size = unsafe { rynarmic_capi::ryn_memory_size(handle) };
    let Some(range) = transfer_range(address as u32, len, base, size) else {
        return;
    };
    let ptr = unsafe { rynarmic_capi::ryn_memory_ptr(handle) };
    // SAFETY: the checked range is within the stable guest buffer; Java arrays cannot alias it.
    // This only copies bytes through JNI, without pinning a Java array or executing guest code.
    let destination = unsafe {
        std::slice::from_raw_parts_mut(ptr.add(range.memory_offset).cast::<i8>(), range.len)
    };
    let _ = env.get_byte_array_region(&data, range.array_offset as jint, destination);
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
    let handle = handle as usize as *mut Core;
    // SAFETY: the handle follows the same lifetime and single-thread contract as the C ABI.
    let base = unsafe { rynarmic_capi::ryn_memory_base(handle) };
    let size = unsafe { rynarmic_capi::ryn_memory_size(handle) };
    let Some(range) = transfer_range(address as u32, len, base, size) else {
        let _ = zero_array_region(&env, &out, 0, len);
        return;
    };
    let ptr = unsafe { rynarmic_capi::ryn_memory_ptr(handle) };
    // SAFETY: the range is mapped and the Java output cannot alias native guest memory.
    let source =
        unsafe { std::slice::from_raw_parts(ptr.add(range.memory_offset).cast::<i8>(), range.len) };
    if env
        .set_byte_array_region(&out, range.array_offset as jint, source)
        .is_err()
    {
        return;
    }
    if zero_array_region(&env, &out, 0, range.array_offset).is_err() {
        return;
    }
    let suffix = range.array_offset + range.len;
    let _ = zero_array_region(&env, &out, suffix, len - suffix);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rynarmic_NativeCore_nativeRun(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    max_instructions: jlong,
) -> jlong {
    if max_instructions <= 0 {
        return 0;
    }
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
