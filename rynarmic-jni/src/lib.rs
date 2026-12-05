//! JNI binding over the shared `rynarmic-capi` C ABI.
//!
//! The core, its memory model, exception/state functions and the ABI version live in
//! `rynarmic-capi`; this crate only adds the `Java_com_rynarmic_NativeCore_*` symbols and the
//! byte/integer array copies. The resulting `librynarmic_jni.so` embeds the C ABI, so Android and
//! the native C DLL expose the same `ryn_*` functions.
//!
//! See `rynarmic-capi/include/rynarmic.h` for the ABI and `android/com/rynarmic/NativeCore.java`
//! for the Java surface.

pub mod jni_bridge;
