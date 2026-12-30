use rynarmic::{Memory, SimpleMemory};

#[test]
fn wide_accesses_outside_memory_return_zero_and_drop_writes() {
    let mut memory = SimpleMemory::new(0x1000, 16);
    memory.write_u32(0x1000, 0x1234_5678);
    for addr in [0x0FFF, u32::MAX, u32::MAX - 1, u32::MAX - 2] {
        assert_eq!(memory.read_u16(addr), 0);
        assert_eq!(memory.read_u32(addr), 0);
        assert_eq!(memory.peek_u32(addr), 0);
        memory.write_u16(addr, 0xFFFF);
        memory.write_u32(addr, u32::MAX);
    }
    assert_eq!(memory.peek_u32(0x1000), 0x1234_5678);
}

#[test]
fn wide_accesses_at_maximum_address_do_not_overflow_usize() {
    let mut memory = SimpleMemory::new(0, 16);
    assert_eq!(memory.read_u16(u32::MAX), 0);
    assert_eq!(memory.read_u32(u32::MAX), 0);
    assert_eq!(memory.peek_u32(u32::MAX), 0);
    memory.write_u16(u32::MAX, 0xFFFF);
    memory.write_u32(u32::MAX, u32::MAX);
    assert_eq!(memory.as_slice(), &[0; 16]);
}
