//! Host-side witnesses for the C ABI. JNI and wasm expose the same symbols.

use rynarmic_capi::{
    RYN_EXC_ACCESS_FAULT, RYN_EXC_NONE, RYN_EXC_SWI, RynException, ryn_compiled_blocks, ryn_free,
    ryn_get_regs, ryn_load, ryn_memory_base, ryn_memory_ptr, ryn_memory_size, ryn_new, ryn_new_at,
    ryn_pc, ryn_read, ryn_reg, ryn_reset, ryn_run, ryn_set_fastmem, ryn_set_jit, ryn_set_pc,
    ryn_set_reg, ryn_set_regs, ryn_take_exception,
};

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn take(handle: *mut rynarmic_capi::Core) -> (i32, RynException) {
    let mut info = RynException::default();
    let code = unsafe { ryn_take_exception(handle, &mut info) };
    (code, info)
}

#[test]
fn a_countdown_loop_runs_and_reports_state() {
    let code = words_to_bytes(&[
        0xE250_0001, // subs r0, r0, #1
        0x1AFF_FFFD, // bne  0x1000
        0xEAFF_FFFE, // b    .
    ]);
    unsafe {
        let handle = ryn_new(0x4000);
        assert!(!handle.is_null());
        assert_eq!(
            ryn_load(handle, 0x1000, code.as_ptr(), code.len() as u32),
            code.len() as u32
        );
        ryn_set_reg(handle, 0, 3);
        ryn_set_pc(handle, 0x1000);

        assert_eq!(ryn_run(handle, 6), 6);
        assert_eq!(ryn_reg(handle, 0), 0);
        assert_eq!(ryn_pc(handle), 0x1008);
        let (code, info) = take(handle);
        assert_eq!(code, RYN_EXC_NONE);
        assert_eq!(info.code, RYN_EXC_NONE);
        assert!(
            ryn_compiled_blocks(handle) > 0,
            "the JIT should have compiled the loop"
        );

        let mut regs = [0u32; 16];
        assert_eq!(ryn_get_regs(handle, regs.as_mut_ptr()), 16);
        assert_eq!(regs[0], 0);
        assert_eq!(regs[15], 0x1008);

        ryn_free(handle);
    }
}

#[test]
fn memory_ptr_is_the_guest_buffer() {
    unsafe {
        let handle = ryn_new(0x4000);
        let ptr = ryn_memory_ptr(handle);
        assert!(!ptr.is_null());
        ptr.write(0x5A);
        let mut byte = 0u8;
        assert_eq!(ryn_read(handle, 0, &mut byte, 1), 1);
        assert_eq!(byte, 0x5A, "writes through the pointer are guest writes");
        ryn_free(handle);
    }
}

#[test]
fn an_swi_reports_its_pc_and_immediate_once() {
    let code = words_to_bytes(&[
        0xE3A0_0007, // mov r0, #7
        0xEF00_0123, // swi #0x123
    ]);
    unsafe {
        let handle = ryn_new(0x4000);
        assert_eq!(
            ryn_load(handle, 0x2000, code.as_ptr(), code.len() as u32),
            code.len() as u32
        );
        ryn_set_pc(handle, 0x2000);
        assert!(ryn_run(handle, 10) >= 1, "the mov has to execute");
        assert_eq!(ryn_reg(handle, 0), 7);

        let (code, info) = take(handle);
        assert_eq!(code, RYN_EXC_SWI);
        assert_eq!(info.pc, 0x2004, "the stop PC is the SWI itself");
        assert_eq!(info.detail, 0x123, "the immediate is reported");
        assert_eq!(info.kind, 0);
        assert_eq!(take(handle).0, RYN_EXC_NONE, "taking clears the latch");

        ryn_set_pc(handle, info.pc + 4);
        assert_eq!(ryn_pc(handle), 0x2008);
        ryn_free(handle);
    }
}

#[test]
fn memory_base_clamps_and_register_bulk_round_trips() {
    unsafe {
        let handle = ryn_new_at(0x8000, 0x1000);
        assert!(!handle.is_null());
        assert_eq!(ryn_memory_base(handle), 0x8000);
        assert_eq!(ryn_memory_size(handle), 0x1000);
        assert!(
            ryn_new_at(0xFFFF_F000, 0x2000).is_null(),
            "a base+size overflow has to be refused"
        );

        let source = [1u8, 2, 3, 4];
        assert_eq!(
            ryn_load(handle, 0x7FFE, source.as_ptr(), 4),
            2,
            "only the in-range tail lands"
        );
        let mut out = [0xAAu8; 4];
        assert_eq!(ryn_read(handle, 0x7FFE, out.as_mut_ptr(), 4), 2);
        assert_eq!(out, [0, 0, 3, 4], "out-of-range reads are zero-filled");

        let regs = [
            10u32,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            0x8000_0000,
        ];
        assert_eq!(ryn_set_regs(handle, regs.as_ptr()), 16);
        let mut back = [0u32; 16];
        assert_eq!(ryn_get_regs(handle, back.as_mut_ptr()), 16);
        assert_eq!(back, regs);

        ryn_free(handle);
    }
}

#[test]
fn reset_clears_registers_and_the_latch() {
    unsafe {
        let handle = ryn_new(0x4000);
        ryn_set_reg(handle, 0, 0xDEAD_BEEF);
        ryn_set_pc(handle, 0x1234);
        ryn_reset(handle);
        let mut regs = [0xFFFF_FFFFu32; 16];
        ryn_get_regs(handle, regs.as_mut_ptr());
        assert_eq!(regs, [0u32; 16]);
        assert_eq!(ryn_pc(handle), 0);
        ryn_free(handle);
    }
}

#[test]
fn jit_and_fastmem_toggles_keep_guest_state() {
    let code = words_to_bytes(&[
        0xE250_0001, // subs r0, r0, #1
        0x1AFF_FFFD, // bne  0x1000
        0xEAFF_FFFE, // b    .
    ]);
    unsafe {
        let handle = ryn_new(0x4000);
        ryn_load(handle, 0x1000, code.as_ptr(), code.len() as u32);
        ryn_set_reg(handle, 0, 3);
        ryn_set_pc(handle, 0x1000);

        assert_eq!(ryn_run(handle, 2), 2);
        ryn_set_jit(handle, 0);
        ryn_set_fastmem(handle, 0);
        assert_eq!(ryn_run(handle, 2), 2);
        ryn_set_fastmem(handle, 1);
        ryn_set_jit(handle, 1);
        assert_eq!(ryn_run(handle, 2), 2);

        assert_eq!(ryn_reg(handle, 0), 0);
        assert_eq!(ryn_pc(handle), 0x1008);
        ryn_free(handle);
    }
}

#[test]
fn null_handles_are_safe() {
    unsafe {
        assert_eq!(ryn_run(std::ptr::null_mut(), 10), 0);
        assert_eq!(ryn_reg(std::ptr::null_mut(), 0), 0);
        assert_eq!(
            ryn_take_exception(std::ptr::null_mut(), std::ptr::null_mut()),
            RYN_EXC_ACCESS_FAULT
        );
        assert_eq!(ryn_memory_base(std::ptr::null_mut()), 0);
        assert!(ryn_memory_ptr(std::ptr::null_mut()).is_null());
        ryn_free(std::ptr::null_mut());
    }
}

#[test]
fn reads_past_address_space_do_not_wrap_into_low_memory() {
    unsafe {
        let handle = ryn_new(16);
        let source = [1u8, 2, 3, 4];
        ryn_load(handle, 0, source.as_ptr(), 4);
        let mut out = [0xAA; 8];
        assert_eq!(ryn_read(handle, u32::MAX - 3, out.as_mut_ptr(), 8), 0);
        assert_eq!(out, [0; 8]);
        assert_eq!(ryn_load(handle, u32::MAX - 1, source.as_ptr(), 4), 0);
        assert_eq!(ryn_read(handle, 0, out.as_mut_ptr(), 4), 4);
        assert_eq!(&out[..4], &source);
        ryn_free(handle);
    }
}

#[test]
fn bulk_transfers_clip_both_edges_and_support_overlapping_guest_buffers() {
    unsafe {
        let handle = ryn_new_at(0x1000, 8);
        let source = [1u8, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(ryn_load(handle, 0x1000, source.as_ptr(), 8), 8);
        let mut out = [0xAA; 12];
        assert_eq!(ryn_read(handle, 0xFFE, out.as_mut_ptr(), 12), 8);
        assert_eq!(out, [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0]);
        let ptr = ryn_memory_ptr(handle);
        assert_eq!(ryn_load(handle, 0x1002, ptr, 6), 6);
        assert_eq!(ryn_read(handle, 0x1000, out.as_mut_ptr(), 8), 8);
        assert_eq!(&out[..8], &[1, 2, 1, 2, 3, 4, 5, 6]);
        assert_eq!(ryn_read(handle, 0xFFE, ptr, 8), 6);
        assert_eq!(ryn_read(handle, 0x1000, out.as_mut_ptr(), 8), 8);
        assert_eq!(&out[..8], &[0, 0, 1, 2, 1, 2, 3, 4]);
        assert_eq!(ryn_load(handle, 0x1006, source.as_ptr(), 8), 2);
        ryn_free(handle);
    }
}
