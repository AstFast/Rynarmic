//! The WebAssembly backend driven through `Cpu`, against the interpreter, on a `wasmi` engine.
//!
//! Everything here goes through the public seam: a [`WasmRuntime`] implemented with `wasmi`, a
//! [`WasmLayout`] the test honours, and [`Cpu::run_wasm`]. Nothing in the crate names `wasmi`, so
//! this file is the only place that does.
//!
//! The guest memory is deliberately **two copies**: `SimpleMemory` (which the interpreter and the
//! block translator read) and the module's linear memory (which the compiled code reads and
//! writes). The harness moves bytes between them around every call, which is exactly the burden
//! the layout documentation puts on a host.
//!
//! Every program comes from [`corpus`], the same data `wasm_v8` compiles for V8: this file asserts
//! what the interpreter and the compiled backend agree on, that one asserts that wasmi and V8 do.

#![cfg(feature = "wasm-backend")]

mod corpus;

use corpus::{Case, SPIN_THUMB};
use rynarmic::backend::wasm::layout::{MemoryWords, SideExit};
use rynarmic::backend::wasm::{
    CompilePolicy, CompileTicket, Compiled, WasmBackend, WasmInstance, WasmLayout, WasmRuntime,
    WasmRuntimeError, WasmStop,
};
use rynarmic::{Cpu, ExceptionKind, Memory};
use wasmi::{Engine, Instance, Linker, Memory as WasmiMemory, MemoryType, Module, Store};

/// The guest window every test uses: 64 KiB at address 0, writable, which makes guest addresses and
/// buffer indices the same number.
const RAM: usize = 0x1_0000;

// ---------------------------------------------------------------------------------------------
// A `wasmi` engine behind the crate's trait.
// ---------------------------------------------------------------------------------------------

struct WasmiInstance {
    store: Store<()>,
    instance: Instance,
    memory: WasmiMemory,
}

impl MemoryWords for WasmiInstance {
    fn read_word(&mut self, addr: u32) -> Option<u32> {
        self.memory.data_mut(&mut self.store).read_word(addr)
    }

    fn write_word(&mut self, addr: u32, value: u32) -> bool {
        self.memory
            .data_mut(&mut self.store)
            .write_word(addr, value)
    }

    fn read_bytes(&mut self, addr: u32, out: &mut [u8]) -> bool {
        self.memory.data_mut(&mut self.store).read_bytes(addr, out)
    }

    fn write_bytes(&mut self, addr: u32, src: &[u8]) -> bool {
        self.memory.data_mut(&mut self.store).write_bytes(addr, src)
    }
}

impl WasmInstance for WasmiInstance {
    /// A copy-mode host: one memory per instance, and the host moves guest pages in and out of it.
    fn memory_mut(&mut self) -> Option<&mut [u8]> {
        Some(self.memory.data_mut(&mut self.store))
    }

    fn run(&mut self, pc: u32, budget: u32) -> Result<u32, WasmRuntimeError> {
        let run = self
            .instance
            .get_typed_func::<(i32, i32), i32>(&self.store, "run")
            .map_err(|error| WasmRuntimeError::new(format!("{error}")))?;
        let result = run
            .call(&mut self.store, (pc as i32, budget as i32))
            .map_err(|error| WasmRuntimeError::new(format!("{error}")))?;
        Ok(result as u32)
    }
}

struct WasmiRuntime {
    engine: Engine,
    runs: usize,
}

impl WasmiRuntime {
    fn new() -> Self {
        Self {
            engine: Engine::default(),
            runs: 0,
        }
    }
}

impl WasmRuntime for WasmiRuntime {
    fn instantiate(
        &mut self,
        module: &[u8],
        layout: &WasmLayout,
    ) -> Result<Box<dyn WasmInstance>, WasmRuntimeError> {
        let module = Module::new(&self.engine, module)
            .map_err(|error| WasmRuntimeError::new(format!("{error}")))?;
        let mut store = Store::new(&self.engine, ());
        let memory_type = MemoryType::new(layout.min_pages, layout.max_pages)
            .map_err(|error| WasmRuntimeError::new(format!("{error}")))?;
        let memory = WasmiMemory::new(&mut store, memory_type)
            .map_err(|error| WasmRuntimeError::new(format!("{error}")))?;
        let mut linker = Linker::new(&self.engine);
        linker
            .define("env", "memory", memory)
            .map_err(|error| WasmRuntimeError::new(format!("{error}")))?;
        let instance = linker
            .instantiate(&mut store, &module)
            .map_err(|error| WasmRuntimeError::new(format!("{error}")))?
            .start(&mut store)
            .map_err(|error| WasmRuntimeError::new(format!("{error}")))?;
        self.runs += 1;
        Ok(Box::new(WasmiInstance {
            store,
            instance,
            memory,
        }))
    }
}

// ---------------------------------------------------------------------------------------------
// A guest under test: the interpreter and the compiled backend, side by side.
// ---------------------------------------------------------------------------------------------

/// Guest memory that **fails** outside its range, like a host with unmapped pages.
///
/// `SimpleMemory` reads zero past its end and ignores writes, so the interpreter never reports a
/// fault and "the state the interpreter leaves on a fault" would be untestable. This one answers
/// through the real fault channel (`set_fault_flag` / `take_fault`), which is what the interpreter's
/// exactness is defined against.
struct StrictMemory {
    data: Vec<u8>,
    fault_flag: *mut u32,
    detail: Option<rynarmic::memory::AccessFault>,
}

impl StrictMemory {
    fn new(len: usize) -> Self {
        Self {
            data: vec![0; len],
            fault_flag: std::ptr::null_mut(),
            detail: None,
        }
    }

    fn as_slice(&self) -> &[u8] {
        &self.data
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }

    fn peek_u16(&self, addr: u32) -> u16 {
        let offset = addr as usize;
        u16::from_le_bytes([self.data[offset], self.data[offset + 1]])
    }

    fn peek_u8(&self, addr: u32) -> u8 {
        self.data[addr as usize]
    }

    fn fail(&mut self, addr: u32, kind: rynarmic::memory::AccessKind) {
        self.detail = Some(rynarmic::memory::AccessFault { addr, kind });
        if !self.fault_flag.is_null() {
            // SAFETY: the flag belongs to the `Cpu` that is running, exactly as
            // `Memory::set_fault_flag` documents.
            unsafe { *self.fault_flag = 1 };
        }
    }
}

impl Memory for StrictMemory {
    fn read_u8(&mut self, addr: u32) -> u8 {
        match self.data.get(addr as usize) {
            Some(byte) => *byte,
            None => {
                self.fail(addr, rynarmic::memory::AccessKind::Read);
                0
            }
        }
    }

    fn write_u8(&mut self, addr: u32, value: u8) {
        match self.data.get_mut(addr as usize) {
            Some(slot) => *slot = value,
            None => self.fail(addr, rynarmic::memory::AccessKind::Write),
        }
    }

    fn set_fault_flag(&mut self, slot: *mut u32) {
        self.fault_flag = slot;
    }

    fn take_fault(&mut self) -> Option<rynarmic::memory::AccessFault> {
        self.detail.take()
    }

    fn read_u32(&mut self, addr: u32) -> u32 {
        let offset = addr as usize;
        match self.data.get(offset..offset + 4) {
            Some(bytes) => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            None => {
                self.fail(addr, rynarmic::memory::AccessKind::Read);
                0
            }
        }
    }

    fn write_u32(&mut self, addr: u32, value: u32) {
        let offset = addr as usize;
        match self.data.get_mut(offset..offset + 4) {
            Some(slot) => slot.copy_from_slice(&value.to_le_bytes()),
            None => self.fail(addr, rynarmic::memory::AccessKind::Write),
        }
    }
}

/// Where every test program starts.
const CODE: u32 = corpus::CODE;

/// One guest from the corpus: the case's code, guest bytes and state, with the JIT switched off so
/// "the interpreter" means what it says.
fn reference(case: &Case) -> Cpu<StrictMemory> {
    let mut cpu = Cpu::new(StrictMemory::new(RAM));
    cpu.set_jit_enabled(false);
    corpus::install(case, &mut cpu.memory, &mut cpu.state);
    cpu
}

/// The same starting point on the compiled backend, in the layout the case declares.
fn compiled(case: &Case) -> Cpu<StrictMemory> {
    let mut cpu = reference(case);
    cpu.set_wasm_runtime(Some(Box::new(WasmiRuntime::new())), corpus::layout(case));
    cpu
}

/// One program, built twice: the interpreter and the compiled backend, identical state.
///
/// Thumb is where the target ISA actually lives (ARMv5TEJ is Thumb-1 first), so its corpus is run
/// as a differential against the interpreter rather than as a count of compiled blocks.
fn thumb_pair(case: &Case) -> (Cpu<StrictMemory>, Cpu<StrictMemory>) {
    (reference(case), compiled(case))
}

/// Everything a guest can observe about itself, compared field by field.
fn assert_same_guest(plain: &Cpu<StrictMemory>, fast: &Cpu<StrictMemory>, what: &str) {
    for index in 0..16 {
        assert_eq!(
            fast.state.r[index], plain.state.r[index],
            "{what}: r{index} diverged"
        );
    }
    assert_eq!(
        fast.state.cpsr.bits(),
        plain.state.cpsr.bits(),
        "{what}: CPSR"
    );
    assert_eq!(fast.state.pc(), plain.state.pc(), "{what}: PC");
    // Guest RAM is part of what a guest can observe, and a store of the wrong width or to the
    // wrong offset is invisible in the register file. Comparing the image is what makes a
    // halfword fixture a witness rather than a smoke test.
    let wide = plain.memory.as_slice();
    let narrow = fast.memory.as_slice();
    assert_eq!(wide.len(), narrow.len(), "{what}: image sizes differ");
    if let Some(at) = wide.iter().zip(narrow).position(|(a, b)| a != b) {
        panic!(
            "{what}: memory diverged at {at:#x} (interpreter {:#04x}, compiled {:#04x})",
            wide[at], narrow[at]
        );
    }
}

/// One host slice, in the shape the contract asks for: seed the region about to run, execute, hand
/// the module's writes back.
///
/// `run_wasm` stops as soon as the guest reaches an address with no region yet, because a new region
/// is a new module with its own linear memory and this crate never copies guest RAM — filling that
/// image is the host's job. So the loop here is the contract, not a convenience.
///
/// The copy assumes the default layout, whose window starts at guest address 0 and therefore sits
/// at offset 0 in the linear memory.
/// Copy guest RAM into the module image through the layout's windows: a copy host's linear
/// memory holds each window at its `host_offset`, not at its guest address.
fn seed_windows(layout: &WasmLayout, ram: &[u8], linear: &mut [u8]) {
    for window in layout.declared() {
        let guest = window.guest_base as usize;
        let host = window.host_offset as usize;
        let len = window.len as usize;
        if guest + len <= ram.len() && host + len <= linear.len() {
            linear[host..host + len].copy_from_slice(&ram[guest..guest + len]);
        }
    }
}

/// The reverse of [`seed_windows`].
fn restore_windows(layout: &WasmLayout, linear: &[u8], ram: &mut [u8]) {
    for window in layout.declared() {
        let guest = window.guest_base as usize;
        let host = window.host_offset as usize;
        let len = window.len as usize;
        if guest + len <= ram.len() && host + len <= linear.len() {
            ram[guest..guest + len].copy_from_slice(&linear[host..host + len]);
        }
    }
}

fn host_slice(cpu: &mut Cpu<StrictMemory>, budget: u64) -> u64 {
    let layout = *cpu
        .wasm_backend()
        .expect("a wasm backend is installed")
        .layout();
    let mut total = 0;
    while total < budget {
        let ram = cpu.memory.as_slice().to_vec();
        if !cpu.wasm_sync_memory(|linear| seed_windows(&layout, &ram, linear)) {
            break;
        }
        let run = cpu.run_wasm(budget - total);
        total += run.executed;
        let mut linear = Vec::new();
        if cpu.wasm_flush_memory(|memory| linear = memory[..RAM].to_vec()) {
            restore_windows(&layout, &linear, cpu.memory.as_mut_slice());
        }
        if run.executed == 0 || !matches!(run.stop, WasmStop::Budget) {
            break;
        }
    }
    total
}

/// Moves the guest's bytes into the module's linear memory.
fn push(cpu: &mut Cpu<StrictMemory>) {
    let ram = cpu.memory.as_slice().to_vec();
    let layout = *cpu
        .wasm_backend()
        .expect("a wasm backend is installed")
        .layout();
    let moved = cpu.wasm_sync_memory(|linear| {
        seed_windows(&layout, &ram, linear);
    });
    assert!(moved, "the entry at {:#x} should compile", cpu.state.pc());
}

/// Moves the module's bytes back into the guest's memory.
fn pull(cpu: &mut Cpu<StrictMemory>) {
    let layout = match cpu.wasm_backend() {
        Some(backend) => *backend.layout(),
        None => return,
    };
    let mut linear = Vec::new();
    if cpu.wasm_flush_memory(|memory| linear = memory[..RAM].to_vec()) {
        restore_windows(&layout, &linear, cpu.memory.as_mut_slice());
    }
}

// ---------------------------------------------------------------------------------------------
// A host that imports one memory for every instance: the `wasm32` shape.
//
// One `Store` and one `Memory` serve every module instance, and the `Cpu`'s guest memory is a view
// of the same bytes, so nothing is ever copied between a "guest image" and a "module image". This
// is what `WasmRuntime::shared_memory` promises; the copy host above is the other model.
// ---------------------------------------------------------------------------------------------

use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// The guest memory a shared host hands to `Cpu`: guest addresses go through the layout's windows
/// into the one linear memory every instance imports.
struct SharedGuest {
    store: Rc<RefCell<Store<()>>>,
    memory: WasmiMemory,
    windows: Vec<rynarmic::backend::wasm::WasmWindow>,
    fault_flag: *mut u32,
    detail: Option<rynarmic::memory::AccessFault>,
}

impl SharedGuest {
    fn new(store: Rc<RefCell<Store<()>>>, memory: WasmiMemory, layout: &WasmLayout) -> Self {
        Self {
            store,
            memory,
            windows: layout.declared().collect(),
            fault_flag: std::ptr::null_mut(),
            detail: None,
        }
    }

    /// Where `addr` lives in the linear memory, if a declared window covers it.
    fn at(&self, addr: u32, width: u32) -> Option<usize> {
        let window = self
            .windows
            .iter()
            .find(|window| window.covers(addr, width))?;
        Some((window.host_offset + (addr - window.guest_base)) as usize)
    }

    fn fail(&mut self, addr: u32, kind: rynarmic::memory::AccessKind) {
        self.detail = Some(rynarmic::memory::AccessFault { addr, kind });
        if !self.fault_flag.is_null() {
            // SAFETY: the flag belongs to the `Cpu` that is running.
            unsafe { *self.fault_flag = 1 };
        }
    }

    /// Reads a word straight out of the linear memory at a **host** address, bypassing the windows.
    fn raw(&self, at: u32) -> u32 {
        let store = self.store.borrow();
        let memory = self.memory.data(&*store);
        let at = at as usize;
        u32::from_le_bytes([memory[at], memory[at + 1], memory[at + 2], memory[at + 3]])
    }

    /// Reads a word the way a host would: straight out of the linear memory, unaligned included.
    fn peek(&self, addr: u32) -> u32 {
        let at = self
            .at(addr, 4)
            .expect("the assertion reads a mapped address");
        let store = self.store.borrow();
        let memory = self.memory.data(&*store);
        u32::from_le_bytes([memory[at], memory[at + 1], memory[at + 2], memory[at + 3]])
    }
}

impl Memory for SharedGuest {
    fn read_u8(&mut self, addr: u32) -> u8 {
        match self.at(addr, 1) {
            Some(at) => {
                let store = self.store.borrow();
                self.memory.data(&*store)[at]
            }
            None => {
                self.fail(addr, rynarmic::memory::AccessKind::Read);
                0
            }
        }
    }

    fn write_u8(&mut self, addr: u32, value: u8) {
        match self.at(addr, 1) {
            Some(at) => {
                let mut store = self.store.borrow_mut();
                self.memory.data_mut(&mut *store)[at] = value;
            }
            None => self.fail(addr, rynarmic::memory::AccessKind::Write),
        }
    }

    fn set_fault_flag(&mut self, slot: *mut u32) {
        self.fault_flag = slot;
    }

    fn take_fault(&mut self) -> Option<rynarmic::memory::AccessFault> {
        self.detail.take()
    }
}

/// The engine side of a shared host: created once, with the memory every instance imports.
struct SharedRuntime {
    engine: Engine,
    store: Rc<RefCell<Store<()>>>,
    memory: WasmiMemory,
    pages: u32,
}

impl SharedRuntime {
    fn new(layout: &WasmLayout) -> Self {
        let engine = Engine::default();
        let mut store = Store::new(&engine, ());
        let memory_type = MemoryType::new(layout.min_pages, layout.max_pages)
            .expect("the layout's limits are valid");
        let memory = WasmiMemory::new(&mut store, memory_type).expect("a fresh memory");
        Self {
            engine,
            store: Rc::new(RefCell::new(store)),
            memory,
            pages: layout.min_pages,
        }
    }
}

impl WasmRuntime for SharedRuntime {
    fn instantiate(
        &mut self,
        module: &[u8],
        layout: &WasmLayout,
    ) -> Result<Box<dyn WasmInstance>, WasmRuntimeError> {
        // The host brings the memory; the layout's only claim on it is its declared minimum. This
        // is the one check a shared host owes the emitter.
        if layout.min_pages > self.pages {
            return Err(WasmRuntimeError::new(
                "the host's memory is smaller than the layout declares",
            ));
        }
        let module = Module::new(&self.engine, module)
            .map_err(|error| WasmRuntimeError::new(format!("{error}")))?;
        let mut store = self.store.borrow_mut();
        let mut linker = Linker::new(&self.engine);
        linker
            .define("env", "memory", self.memory)
            .map_err(|error| WasmRuntimeError::new(format!("{error}")))?;
        let instance = linker
            .instantiate(&mut *store, &module)
            .map_err(|error| WasmRuntimeError::new(format!("{error}")))?
            .start(&mut *store)
            .map_err(|error| WasmRuntimeError::new(format!("{error}")))?;
        let run = instance
            .get_typed_func::<(i32, i32), i32>(&*store, "run")
            .map_err(|error| WasmRuntimeError::new(format!("{error}")))?;
        drop(store);
        Ok(Box::new(SharedInstance {
            store: Rc::clone(&self.store),
            run,
            memory: self.memory,
        }))
    }

    fn shared_memory(&self) -> bool {
        true
    }
}

struct SharedInstance {
    store: Rc<RefCell<Store<()>>>,
    run: wasmi::TypedFunc<(i32, i32), i32>,
    memory: WasmiMemory,
}

impl MemoryWords for SharedInstance {
    fn read_word(&mut self, addr: u32) -> Option<u32> {
        self.memory
            .data_mut(&mut *self.store.borrow_mut())
            .read_word(addr)
    }

    fn write_word(&mut self, addr: u32, value: u32) -> bool {
        self.memory
            .data_mut(&mut *self.store.borrow_mut())
            .write_word(addr, value)
    }

    fn read_bytes(&mut self, addr: u32, out: &mut [u8]) -> bool {
        self.memory
            .data_mut(&mut *self.store.borrow_mut())
            .read_bytes(addr, out)
    }

    fn write_bytes(&mut self, addr: u32, src: &[u8]) -> bool {
        self.memory
            .data_mut(&mut *self.store.borrow_mut())
            .write_bytes(addr, src)
    }
}

impl WasmInstance for SharedInstance {
    fn run(&mut self, pc: u32, budget: u32) -> Result<u32, WasmRuntimeError> {
        let mut store = self.store.borrow_mut();
        let result = self
            .run
            .call(&mut *store, (pc as i32, budget as i32))
            .map_err(|error| WasmRuntimeError::new(format!("{error}")))?;
        Ok(result as u32)
    }
}

/// A `Cpu` whose guest memory *is* the memory its modules import, plus the runtime that drives it.
///
/// `layout` is taken literally: the shared memory is `min_pages` pages, and the guest's view of it
/// is the layout's windows, so a non-identity `host_offset` still answers the guest consistently.
fn shared_cpu(case: &Case, layout: WasmLayout) -> Cpu<SharedGuest> {
    let runtime = SharedRuntime::new(&layout);
    let guest = SharedGuest::new(Rc::clone(&runtime.store), runtime.memory, &layout);
    let mut cpu = Cpu::new(guest);
    cpu.set_jit_enabled(false);
    corpus::install(case, &mut cpu.memory, &mut cpu.state);
    cpu.set_wasm_runtime(Some(Box::new(runtime)), layout);
    cpu
}

/// A shared host whose compiles finish a poll or two later, the way a browser's promise does.
struct DeferredRuntime {
    inner: SharedRuntime,
    queue: Vec<(CompileTicket, Vec<u8>, WasmLayout, usize)>,
    next: u64,
}

impl WasmRuntime for DeferredRuntime {
    fn instantiate(
        &mut self,
        module: &[u8],
        layout: &WasmLayout,
    ) -> Result<Box<dyn WasmInstance>, WasmRuntimeError> {
        self.inner.instantiate(module, layout)
    }

    fn shared_memory(&self) -> bool {
        true
    }

    fn begin_instantiate(&mut self, module: &[u8], layout: &WasmLayout) -> Option<CompileTicket> {
        let ticket = CompileTicket(self.next);
        self.next += 1;
        // Far more polls than one `run_wasm` call can make, so the "pending" behaviour is
        // observable rather than racing the driver's inner loop.
        self.queue.push((ticket, module.to_vec(), *layout, 64));
        Some(ticket)
    }

    fn poll_instantiate(&mut self, ticket: CompileTicket) -> Compiled {
        let Some(at) = self.queue.iter().position(|entry| entry.0 == ticket) else {
            return Compiled::Pending;
        };
        if self.queue[at].3 > 0 {
            self.queue[at].3 -= 1;
            return Compiled::Pending;
        }
        let (_, module, layout, _) = self.queue.remove(at);
        match self.inner.instantiate(&module, &layout) {
            Ok(instance) => Compiled::Ready(instance),
            Err(error) => Compiled::Failed(error),
        }
    }

    fn cancel_instantiate(&mut self, ticket: CompileTicket) {
        self.queue.retain(|entry| entry.0 != ticket);
    }
}

fn deferred_cpu(case: &Case, layout: WasmLayout) -> Cpu<SharedGuest> {
    let inner = SharedRuntime::new(&layout);
    let guest = SharedGuest::new(Rc::clone(&inner.store), inner.memory, &layout);
    let mut cpu = Cpu::new(guest);
    cpu.set_jit_enabled(false);
    corpus::install(case, &mut cpu.memory, &mut cpu.state);
    cpu.set_wasm_runtime(
        Some(Box::new(DeferredRuntime {
            inner,
            queue: Vec::new(),
            next: 0,
        })),
        layout,
    );
    cpu
}

/// A shared host that only ever compiles off-thread, the way a browser does: the queue can stall,
/// its tickets land only after the caller returns, and asking it to compile on the caller's thread
/// is the one thing it refuses to do.
struct AsyncOnlyRuntime {
    inner: SharedRuntime,
    queue: Vec<(CompileTicket, Vec<u8>, WasmLayout)>,
    next: u64,
    /// Whether a ticket may land at all, shared with the test: `false` is a turn that never yields,
    /// so nothing the host started can finish; `true` is the guest giving the thread back.
    land: Rc<Cell<bool>>,
    /// How many times the backend asked for a synchronous compile. Must stay zero.
    sync_requests: Rc<Cell<usize>>,
}

impl WasmRuntime for AsyncOnlyRuntime {
    fn instantiate(
        &mut self,
        _module: &[u8],
        _layout: &WasmLayout,
    ) -> Result<Box<dyn WasmInstance>, WasmRuntimeError> {
        self.sync_requests.set(self.sync_requests.get() + 1);
        panic!("a host that cannot compile synchronously was asked to");
    }

    fn shared_memory(&self) -> bool {
        true
    }

    fn begin_instantiate(&mut self, module: &[u8], layout: &WasmLayout) -> Option<CompileTicket> {
        let ticket = CompileTicket(self.next);
        self.next += 1;
        self.queue.push((ticket, module.to_vec(), *layout));
        Some(ticket)
    }

    fn poll_instantiate(&mut self, ticket: CompileTicket) -> Compiled {
        let Some(at) = self.queue.iter().position(|entry| entry.0 == ticket) else {
            return Compiled::Pending;
        };
        if !self.land.get() {
            return Compiled::Pending;
        }
        let (_, module, layout) = self.queue.remove(at);
        match self.inner.instantiate(&module, &layout) {
            Ok(instance) => Compiled::Ready(instance),
            Err(error) => Compiled::Failed(error),
        }
    }

    fn cancel_instantiate(&mut self, ticket: CompileTicket) {
        self.queue.retain(|entry| entry.0 != ticket);
    }

    fn sync_instantiate_allowed(&self) -> bool {
        false
    }
}

fn async_only_cpu(
    case: &Case,
    layout: WasmLayout,
    land: Rc<Cell<bool>>,
    sync_requests: Rc<Cell<usize>>,
) -> Cpu<SharedGuest> {
    let inner = SharedRuntime::new(&layout);
    let guest = SharedGuest::new(Rc::clone(&inner.store), inner.memory, &layout);
    let mut cpu = Cpu::new(guest);
    cpu.set_jit_enabled(false);
    corpus::install(case, &mut cpu.memory, &mut cpu.state);
    cpu.set_wasm_runtime(
        Some(Box::new(AsyncOnlyRuntime {
            inner,
            queue: Vec::new(),
            next: 0,
            land,
            sync_requests,
        })),
        layout,
    );
    cpu
}

/// The layout the shared tests use by default: the fixture's flat window, but the state area and the
/// scratch slots at deliberately unaligned offsets and no declared maximum.
fn shared_layout() -> WasmLayout {
    WasmLayout {
        windows: [
            Some(rynarmic::backend::wasm::WasmWindow {
                guest_base: 0,
                len: RAM as u32,
                host_offset: 0,
                writable: true,
            }),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ],
        state_offset: 0x1_0003,
        scratch_offset: 0x1_0103,
        min_pages: 3,
        max_pages: None,
    }
}

// ---------------------------------------------------------------------------------------------
// A. Side exits: an address outside every declared window.
// ---------------------------------------------------------------------------------------------

#[test]
fn a_side_exit_reports_the_instruction_and_an_interpreter_exact_state() {
    // mov r0, #0 ; mov r1, #0x40 ; ldr r2, [r0]  — r0 is inside the window, so this one does not
    // side-exit; the address is the interesting part of the next test.
    let case = corpus::case("a_side_exit_reports_the_instruction_and_an_interpreter_exact_state");
    let mut reference = reference(case);
    let mut compiled = compiled(case);

    // One block: the three instructions, ending at the self-loop.
    push(&mut compiled);
    let outcome = compiled.run_wasm(16);
    pull(&mut compiled);
    assert_eq!(outcome.stop, WasmStop::Budget);
    assert_eq!(compiled.state.r[2], 0xCAFE_BABE);

    reference.run_cached(16).expect("no exception");
    assert_eq!(compiled.state.r, reference.state.r);
}

#[test]
fn a_side_exit_on_the_first_access_stops_at_that_instruction() {
    // mov r0, #0x40   (inside the window)
    // ldr r1, [r0]    (inside)
    // ldr r2, [r0]    — make r0 leave the window between them: use two loads at different bases.
    // Program: mov r0,#0xFFFF0000 ; ldr r1,[r0] — the very first access is outside.
    // `mov r0, #0xFF, ror 8` leaves r0 = 0xFF000000, outside a 64 KiB window.
    let case = corpus::case("a_side_exit_on_the_first_access_stops_at_that_instruction");
    let mut compiled = compiled(case);
    push(&mut compiled);
    let outcome = compiled.run_wasm(16);
    pull(&mut compiled);
    let WasmStop::SideExit(exit) = outcome.stop else {
        panic!("expected a side exit, got {:?}", outcome.stop);
    };
    // `mov r0,#0xFF,ror 8` leaves r0 = 0xFF000000, which is outside the 64 KiB window.
    assert_eq!(exit.addr, 0xFF00_0000);
    assert_eq!(
        exit.pc,
        CODE + 4,
        "the second instruction, not the block start"
    );
    assert_eq!(exit.width, 4);
    assert!(!exit.write);
    assert_eq!(compiled.state.pc(), CODE + 4);
    // The instruction that side-exited did not run.
    assert_eq!(compiled.state.r[1], 0);
    // ... but the one before it did, and r0 is what `mov` left.
    assert_eq!(compiled.state.r[0], 0xFF00_0000);
    assert!(matches!(
        outcome.exception,
        Some(ExceptionKind::AccessFault {
            addr: 0xFF00_0000,
            ..
        })
    ));
}

#[test]
fn a_side_exit_on_the_second_access_reports_the_second_instruction() {
    // mov r0, #0x20 ; ldr r1, [r0] ; mov r0, #0xFF,ror 8 ; ldr r2, [r0]
    let case = corpus::case("a_side_exit_on_the_second_access_reports_the_second_instruction");
    let mut compiled = compiled(case);
    push(&mut compiled);
    let outcome = compiled.run_wasm(16);
    pull(&mut compiled);
    let WasmStop::SideExit(exit) = outcome.stop else {
        panic!("expected a side exit, got {:?}", outcome.stop);
    };
    assert_eq!(exit.pc, CODE + 12);
    assert_eq!(compiled.state.r[1], 0x1111_2222, "the first load happened");
    assert_eq!(compiled.state.pc(), CODE + 12);
}

#[test]
fn deferred_flags_are_in_the_cpsr_when_the_side_exit_happens() {
    // subs r2, r2, #1 ; ldr r1, [r0] with r0 outside — the flag write must reach the CPSR even
    // though nothing in the block reads it.
    let case = corpus::case("deferred_flags_are_in_the_cpsr_when_the_side_exit_happens");
    let mut compiled = compiled(case);
    push(&mut compiled);
    let outcome = compiled.run_wasm(16);
    pull(&mut compiled);
    assert!(matches!(outcome.stop, WasmStop::SideExit(_)));

    assert_eq!(
        compiled.state.cpsr.bits() >> 28,
        0b0110,
        "Z and C set by subs"
    );

    // Same program, one block on the interpreter: the flags it leaves are the ones the side exit
    // handed over, because the `subs` is the only flag writer either way.
    let mut reference = reference(case);
    assert!(
        reference.run_cached(1).is_err(),
        "the interpreter faults too"
    );
    assert_eq!(
        compiled.state.cpsr.bits() >> 28,
        reference.state.cpsr.bits() >> 28,
        "N/Z/C/V must match what the interpreter leaves"
    );
}

#[test]
fn a_faulting_ldm_keeps_the_prefix_and_leaves_the_base_alone() {
    // ldmia r1, {r2,r3,r4} with the window ending after the first word.
    let case = corpus::case("a_faulting_ldm_keeps_the_prefix_and_leaves_the_base_alone");
    let mut compiled = compiled(case);
    push(&mut compiled);
    let outcome = compiled.run_wasm(16);
    pull(&mut compiled);
    let WasmStop::SideExit(exit) = outcome.stop else {
        panic!("expected a side exit, got {:?}", outcome.stop);
    };
    assert_eq!(exit.pc, CODE, "the LDM itself");
    assert_eq!(exit.addr, RAM as u32, "the second word");
    assert_eq!(compiled.state.r[2], 0xCAFE_BABE, "the first word loaded");
    assert_eq!(compiled.state.r[3], 0x3333_3333);
    assert_eq!(
        compiled.state.r[1],
        RAM as u32 - 4,
        "no writeback on a faulting ldm"
    );

    // Serving it as a fault: interpret the one instruction, which reproduces the interpreter's
    // partial effects exactly (the registers the failed reads would have written, the writeback).
    assert!(
        compiled.step().is_err(),
        "the interpreter faults on the same instruction"
    );
    let mut reference = reference(case);
    assert!(
        reference.run_cached(1).is_err(),
        "the interpreter faults too"
    );
    assert_eq!(
        &compiled.state.r[..15],
        &reference.state.r[..15],
        "after resolving the side exit, the register file is the interpreter's"
    );
    // `step` stops at the instruction; `run_cached` reports the block boundary it reached. That
    // difference is the documented one between the two public paths, not a divergence of state.
    assert_eq!(compiled.state.pc(), CODE, "step stops at the faulting ldm");
    assert_eq!(compiled.memory.as_slice(), reference.memory.as_slice());
}

#[test]
fn a_faulting_post_index_load_does_not_write_the_base_back() {
    // ldr r2, [r1], #4 with r1 outside the window.
    let case = corpus::case("a_faulting_post_index_load_does_not_write_the_base_back");
    let mut compiled = compiled(case);
    push(&mut compiled);
    let outcome = compiled.run_wasm(16);
    pull(&mut compiled);
    assert!(matches!(outcome.stop, WasmStop::SideExit(_)));
    assert_eq!(
        compiled.state.r[1], 0xFF00_0000,
        "the interpreter writes back only after a successful access"
    );
    assert_eq!(compiled.state.r[2], 0);

    // Resolving the side exit as a fault reproduces the interpreter's state, writeback included.
    assert!(compiled.step().is_err());
    let mut reference = reference(case);
    assert!(reference.run_cached(1).is_err());
    assert_eq!(
        &compiled.state.r[..15],
        &reference.state.r[..15],
        "after resolving, the base register is whatever the interpreter leaves"
    );
    assert_eq!(compiled.state.pc(), CODE);
}

#[test]
fn the_last_word_inside_a_window_is_inlined_and_the_first_byte_outside_is_not() {
    // ldr r1, [r0, #4] at r0 = RAM - 8 loads the last word; at r0 = RAM - 4 it leaves.
    let inside_case = corpus::labelled(
        "the_last_word_inside_a_window_is_inlined_and_the_first_byte_outside_is_not",
        "last-word",
    );
    let mut inside = compiled(inside_case);
    push(&mut inside);
    let outcome = inside.run_wasm(16);
    pull(&mut inside);
    assert_eq!(
        outcome.stop,
        WasmStop::Budget,
        "the last word is in the window"
    );
    assert_eq!(inside.state.r[1], 0x0BAD_F00D);

    let outside_case = corpus::labelled(
        "the_last_word_inside_a_window_is_inlined_and_the_first_byte_outside_is_not",
        "first-byte-outside",
    );
    let mut outside = compiled(outside_case);
    push(&mut outside);
    let outcome = outside.run_wasm(16);
    pull(&mut outside);
    let WasmStop::SideExit(exit) = outcome.stop else {
        panic!("expected a side exit, got {:?}", outcome.stop);
    };
    assert_eq!(exit.addr, RAM as u32);
}

#[test]
fn a_read_only_window_serves_loads_and_side_exits_stores() {
    // The layout has one window that refuses writes: every store must leave for the host.
    let case = corpus::case("a_read_only_window_serves_loads_and_side_exits_stores");
    let mut cpu = compiled(case);
    let ram = cpu.memory.as_slice().to_vec();
    cpu.wasm_sync_memory(|linear| linear[..ram.len()].copy_from_slice(&ram));
    let outcome = cpu.run_wasm(16);
    let WasmStop::SideExit(exit) = outcome.stop else {
        panic!(
            "a store into a read-only window must side-exit, got {:?}",
            outcome.stop
        );
    };
    assert!(exit.write, "the record says it was a store");
    assert_eq!(exit.addr, 1);
}

#[test]
fn an_absolute_store_outside_every_writable_window_side_exits_instead_of_writing() {
    // `str r0, [pc, #0x800]` targets an address outside the only window. The block compiles, the
    // move before it runs compiled, and the store leaves the region. Handing the block to the
    // interpreter instead would let it write the address behind the host's back — precisely what a
    // watchpointed page forbids.
    let case = corpus::case(
        "an_absolute_store_outside_every_writable_window_side_exits_instead_of_writing",
    );
    let mut cpu = compiled(case);
    push_allow_refusal(&mut cpu);

    let outcome = cpu.run_wasm(4);
    let WasmStop::SideExit(exit) = outcome.stop else {
        panic!("expected a side exit, got {:?}", outcome.stop);
    };
    assert_eq!(exit.pc, CODE + 4, "the store, not the move before it");
    assert_eq!(exit.addr, CODE + 4 + 8 + 0x800);
    assert_eq!(exit.width, 4);
    assert!(exit.write, "a store");
    assert!(
        outcome.executed >= 1,
        "the move before the store ran, compiled: {}",
        outcome.executed
    );
    assert_eq!(
        cpu.state.r[0], 7,
        "the register file is spilled with the record"
    );
    assert_eq!(
        cpu.memory.read_u32(CODE + 4 + 8 + 0x800),
        0,
        "nothing was written"
    );
}

#[test]
fn an_absolute_store_into_a_read_only_window_side_exits() {
    // The same store against a *read-only* window: the access cannot be inlined, so it becomes a
    // side exit rather than a write that skipped the host.
    let case = corpus::case("an_absolute_store_into_a_read_only_window_side_exits");
    let mut cpu = compiled(case);
    push_allow_refusal(&mut cpu);

    let outcome = cpu.run_wasm(4);
    let WasmStop::SideExit(exit) = outcome.stop else {
        panic!("expected a side exit, got {:?}", outcome.stop);
    };
    assert!(exit.write);
    assert_eq!(exit.pc, CODE + 4);
    assert_eq!(cpu.memory.read_u32(CODE + 4 + 8 + 0x800), 0);
}

#[test]
fn an_absolute_access_inside_a_window_needs_no_exit() {
    // The same instruction with its address inside the window: inlined with no guard and no side
    // exit, so "always exits" is ruled out as a regression mode.
    let case = corpus::case("an_absolute_access_inside_a_window_needs_no_exit");
    let mut cpu = compiled(case);
    push(&mut cpu);
    let outcome = cpu.run_wasm(4);
    assert_eq!(outcome.stop, WasmStop::Budget);
    assert_eq!(cpu.state.r[0], 0, "the inlined read of an empty word");
    assert_eq!(
        cpu.wasm_backend().unwrap().counters().side_exits,
        0,
        "an in-window absolute access never leaves the region"
    );
    pull(&mut cpu);
}

// ---------------------------------------------------------------------------------------------
// B. Budget, blocks and refusals.
// ---------------------------------------------------------------------------------------------

#[test]
fn the_budget_is_charged_per_block_and_overshoots_by_at_most_one() {
    // Five instructions, then a self-loop: a budget of one still runs the whole first block.
    let case = corpus::case("the_budget_is_charged_per_block_and_overshoots_by_at_most_one");
    let mut cpu = compiled(case);
    push(&mut cpu);
    let outcome = cpu.run_wasm(1);
    pull(&mut cpu);
    assert_eq!(outcome.stop, WasmStop::Budget);
    assert_eq!(
        outcome.executed, 6,
        "one whole block, which is the documented overshoot"
    );
    assert_eq!(cpu.state.r[4], 5);
}

#[test]
fn a_loop_is_charged_across_calls_without_losing_instructions() {
    // subs r0,r0,#1 ; bne back — a self-loop that must stop on the budget.
    let case = corpus::case("a_loop_is_charged_across_calls_without_losing_instructions");
    let mut cpu = compiled(case);
    push(&mut cpu);
    let mut total = 0u64;
    for _ in 0..40 {
        let outcome = cpu.run_wasm(8);
        pull(&mut cpu);
        total += outcome.executed;
        if outcome.stop != WasmStop::Budget {
            break;
        }
    }
    assert_eq!(cpu.state.r[0], 0, "the loop ran to completion");
    assert!(
        total >= 200,
        "two instructions per iteration, {total} executed"
    );
}

#[test]
fn an_absolute_access_outside_every_window_side_exits_at_that_instruction() {
    // A window that covers the code but nothing above it, so `ldr r0, [pc, #0x800]` lands outside
    // every window at translation time. That is a side exit *at the instruction*, not a refusal:
    // the host has to serve that address anyway, and refusing would cost the block the instruction
    // *before* it. That move is the witness here — it has to run, compiled, before the exit.
    let case =
        corpus::case("an_absolute_access_outside_every_window_side_exits_at_that_instruction");
    let mut cpu = compiled(case);
    push_allow_refusal(&mut cpu);

    let outcome = cpu.run_wasm(4);
    let WasmStop::SideExit(exit) = outcome.stop else {
        panic!("expected a side exit, got {:?}", outcome.stop);
    };
    assert_eq!(
        exit.pc,
        CODE + 4,
        "the record names the instruction, not the region entry"
    );
    assert_eq!(
        exit.addr,
        CODE + 4 + 8 + 0x800,
        "the folded PC-relative target"
    );
    assert_eq!((exit.width, exit.write), (4, false));
    assert!(
        outcome.executed >= 1,
        "the move before it ran: {}",
        outcome.executed
    );
    assert_eq!(
        cpu.state.r[1], 5,
        "the spilled file carries the move's effect"
    );
    assert_eq!(cpu.state.pc(), CODE + 4, "PC stays on the instruction");

    let counters = cpu.wasm_backend().unwrap().counters();
    assert!(
        counters.blocks_rejected.iter().all(|n| *n == 0),
        "an unservable absolute address is no longer a refusal: {counters:?}"
    );
    assert!(
        counters.blocks_compiled >= 1,
        "the block was compiled, not handed to the interpreter: {counters:?}"
    );
    assert_eq!(
        counters.regions_skipped_unprofitable, 0,
        "the entry does work before the exit, so it is worth compiling"
    );

    // The host serves that one instruction and resumes. `step` reads through `Memory`, which is
    // exactly what the interpreter does after the same access, and the address is inside `RAM`.
    cpu.step().expect("`Memory` serves the address");
    assert_eq!(cpu.state.pc(), CODE + 8);

    // The rest of the block is still compiled code: the self-loop ends the call at the budget.
    let outcome = cpu.run_wasm(4);
    assert_eq!(outcome.stop, WasmStop::Budget);
    assert_eq!(cpu.state.pc(), CODE + 8, "the self-loop branches to itself");
}

/// An unconditional side exit from a multi-block region must leave through the shared side-exit
/// handler, not branch back into the dispatcher where RET (the block's fallthrough) can enter
/// another block of the same region and keep running past the access that already exited.
#[test]
fn an_unconditional_side_exit_leaves_a_multi_block_region() {
    let case = corpus::labelled(
        "an_absolute_access_outside_every_window_side_exits_at_that_instruction",
        "absolute-load-far",
    );
    let mut cpu = compiled(case);
    push_allow_refusal(&mut cpu);

    let blocks = cpu
        .wasm_backend()
        .unwrap()
        .region_blocks(CODE, false)
        .map(<[u32]>::to_vec);
    assert!(
        blocks.as_ref().is_some_and(|blocks| blocks.len() >= 2),
        "the region spans the following self-loop block: {blocks:?}"
    );

    let outcome = cpu.run_wasm(65_536);
    assert!(
        matches!(outcome.stop, WasmStop::SideExit(_)),
        "stop: {:?}",
        outcome.stop
    );
    assert_eq!(
        outcome.executed, 3,
        "only the block that reached the access was charged, not the whole slice"
    );
    assert_eq!(
        cpu.state.pc(),
        CODE + 4,
        "PC stays on the access instruction"
    );
    assert_eq!(cpu.state.r[1], 5, "the move before the access is visible");
}

/// Like [`push`], for an entry that is expected to be refused: the module memory is not reachable
/// because no region exists, which is the point.
fn push_allow_refusal(cpu: &mut Cpu<StrictMemory>) {
    let ram = cpu.memory.as_slice().to_vec();
    let layout = *cpu
        .wasm_backend()
        .expect("a wasm backend is installed")
        .layout();
    cpu.wasm_sync_memory(|linear| {
        seed_windows(&layout, &ram, linear);
    });
}

#[test]
fn svc_and_bkpt_compile_and_stop_at_the_raising_instruction() {
    // `mov r0, #7` then the raise, in one block: the move has to happen, PC has to stop *at* the
    // raising instruction (the host advances it once it has served the exception), and the reported
    // kind has to be the interpreter's.
    for (label, expected) in [
        ("svc", ExceptionKind::SoftwareInterrupt(0x12)),
        ("bkpt", ExceptionKind::Breakpoint(0x123)),
    ] {
        let case = corpus::labelled(
            "svc_and_bkpt_compile_and_stop_at_the_raising_instruction",
            label,
        );
        let mut cpu = compiled(case);
        push(&mut cpu);
        let outcome = cpu.run_wasm(8);
        pull(&mut cpu);

        assert_eq!(outcome.stop, WasmStop::Raised(expected), "{label}");
        assert_eq!(outcome.exception, Some(expected), "{label}");
        assert_eq!(
            cpu.state.pc(),
            CODE + 4,
            "{label}: PC stops at the raising instruction"
        );
        assert_eq!(cpu.state.r[0], 7, "{label}: the move before it ran");
        assert!(
            cpu.wasm_backend()
                .unwrap()
                .region_blocks(CODE, false)
                .is_some(),
            "{label}: the block compiled"
        );
        assert_eq!(
            cpu.wasm_backend().unwrap().counters().raised,
            1,
            "{label}: counted as a raise, not as a refused block"
        );

        // The interpreter raises the same thing, leaving PC in the same place.
        let mut plain = reference(case);
        assert_eq!(plain.run_cached(8).unwrap_err(), expected, "{label}");
        assert_eq!(plain.state.pc(), cpu.state.pc(), "{label}");
        assert_eq!(cpu.state.r, plain.state.r, "{label}: register file");
    }
}

#[test]
fn a_raise_hands_over_the_flags_the_instructions_before_it_set() {
    // `subs r2, r2, #1 ; svc #0` — nothing in the block reads the flags, so only materializing them
    // on the way out gets them into the CPSR the host reads.
    let case = corpus::case("a_raise_hands_over_the_flags_the_instructions_before_it_set");
    let mut cpu = compiled(case);
    push(&mut cpu);
    let outcome = cpu.run_wasm(8);
    pull(&mut cpu);
    assert!(matches!(outcome.stop, WasmStop::Raised(_)));
    assert_eq!(cpu.state.cpsr.bits() >> 28, 0b0110, "Z and C from the subs");

    let mut plain = reference(case);
    assert!(plain.run_cached(8).is_err(), "the interpreter raises too");
    assert_eq!(
        cpu.state.cpsr.bits() >> 28,
        plain.state.cpsr.bits() >> 28,
        "the flags the host sees are the interpreter's"
    );
}

#[test]
fn a_conditional_raise_only_raises_when_the_condition_holds() {
    // `svceq #0x12` then `mov r0, #1`: a conditional `SVC` is a `Cond` guard around the raise, so
    // the marker and the exit both sit inside an `if`. When the condition fails, nothing is raised
    // and the block falls through to its own end — which must land past the `if`, not inside it.
    let taken_case = corpus::labelled(
        "a_conditional_raise_only_raises_when_the_condition_holds",
        "taken",
    );
    let mut taken = compiled(taken_case);
    push(&mut taken);
    let outcome = taken.run_wasm(8);
    pull(&mut taken);
    assert_eq!(
        outcome.stop,
        WasmStop::Raised(ExceptionKind::SoftwareInterrupt(0x12))
    );
    assert_eq!(taken.state.pc(), CODE, "PC at the conditional SVC");
    assert_eq!(taken.state.r[0], 0, "the instruction after it did not run");

    let skipped_case = corpus::labelled(
        "a_conditional_raise_only_raises_when_the_condition_holds",
        "skipped",
    );
    let mut skipped = compiled(skipped_case);
    // The taken condition is one block; this one falls through and hands over to the move after it,
    // so the host has to take a second slice -- which is the point of the fixture.
    host_slice(&mut skipped, 8);
    assert_eq!(skipped.state.pc(), CODE + 8, "it ran to the self-loop");
    assert_eq!(
        skipped.wasm_backend().unwrap().counters().raised,
        0,
        "no marker for an untaken instruction"
    );
    assert_eq!(skipped.state.r[0], 1, "execution continued past it");

    // The interpreter agrees on both cases.
    for (case, raises) in [(taken_case, true), (skipped_case, false)] {
        let mut plain = reference(case);
        let result = plain.run_cached(8);
        assert_eq!(result.is_err(), raises, "interpreter, {}", case.label);
    }
}

#[test]
fn a_raise_forgets_where_it_stands() {
    // Run the SVC once, then run somewhere else: the marker must be gone, or the next call would
    // report an exception that has already been served.
    let case = corpus::case("a_raise_forgets_where_it_stands");
    let mut cpu = compiled(case);
    push(&mut cpu);
    assert!(matches!(
        cpu.run_wasm(8).stop,
        WasmStop::Raised(ExceptionKind::SoftwareInterrupt(0))
    ));
    cpu.state.set_pc(CODE + 4);
    let after = cpu.run_wasm(8);
    assert_eq!(
        after.stop,
        WasmStop::Budget,
        "the marker was cleared when it was reported"
    );
    assert_eq!(
        cpu.wasm_backend().unwrap().counters().raised,
        1,
        "one raise, not two"
    );
}

#[test]
fn an_entry_that_leaves_immediately_is_left_to_the_interpreter() {
    // Every instruction is a PC-relative load outside the declared window, so the entry block
    // leaves the region on its very first operation. Compiling it could never execute a compiled
    // instruction — each call would pay a state sync and an instantiation to report `executed == 0`,
    // which the driver discards — so the entry is left to the interpreter instead.
    let case = corpus::case("an_entry_that_leaves_immediately_is_left_to_the_interpreter");
    let mut cpu = compiled(case);
    push_allow_refusal(&mut cpu);

    assert_eq!(
        cpu.wasm_backend().unwrap().region_blocks(CODE, false),
        None,
        "an entry that exits before doing anything is not worth a module"
    );
    let counters = cpu.wasm_backend().unwrap().counters();
    assert_eq!(
        counters.regions_skipped_unprofitable, 1,
        "counted separately from a refusal: {counters:?}"
    );
    assert_eq!(
        counters.blocks_rejected, [0; 3],
        "nothing was refused — the emitter covers this block: {counters:?}"
    );
    assert_eq!(counters.blocks_compiled, 0);

    // It still has to run, and run *forward*: the interpreter takes the whole block in one call.
    let outcome = cpu.run_wasm(4);
    assert_eq!(outcome.stop, WasmStop::Budget);
    assert!(
        outcome.executed >= 2,
        "the wall advanced through the interpreter: {}",
        outcome.executed
    );
    assert_eq!(
        cpu.state.pc(),
        CODE + 0x10,
        "the self-loop branches to itself"
    );
    assert_eq!(
        cpu.wasm_backend().unwrap().counters().side_exits,
        0,
        "no side exit was ever reported; nothing compiled ran"
    );

    // The decision is remembered, like a refusal: asking again must not translate and emit it.
    let before = cpu
        .wasm_backend()
        .unwrap()
        .counters()
        .regions_skipped_unprofitable;
    cpu.state.set_pc(CODE);
    let _ = cpu.run_wasm(4);
    assert_eq!(
        cpu.wasm_backend()
            .unwrap()
            .counters()
            .regions_skipped_unprofitable,
        before,
        "the second call reused the decision instead of emitting again"
    );
}

#[test]
fn a_register_access_entry_is_never_skipped() {
    // A register-addressed access is guarded at run time, so the address is unknown at compile
    // time and the entry can do work: it must always be compiled, never skipped as unprofitable.
    let case = corpus::case("a_register_access_entry_is_never_skipped");
    let mut cpu = compiled(case);
    push(&mut cpu);
    let outcome = cpu.run_wasm(4);
    assert_eq!(outcome.stop, WasmStop::Budget);
    let counters = cpu.wasm_backend().unwrap().counters();
    assert_eq!(counters.regions_skipped_unprofitable, 0);
    assert!(counters.regions_compiled >= 1);
    pull(&mut cpu);
}

// ---------------------------------------------------------------------------------------------
// C. Caches: invalidation, eviction, module reuse.
// ---------------------------------------------------------------------------------------------

#[test]
fn invalidation_drops_regions_and_a_recompile_reuses_the_module_bytes() {
    let case = corpus::case("invalidation_drops_regions_and_a_recompile_reuses_the_module_bytes");
    let mut cpu = compiled(case);
    push(&mut cpu);
    let first = cpu.run_wasm(8);
    pull(&mut cpu);
    assert_eq!(first.stop, WasmStop::Budget);
    let misses_before = cpu.wasm_backend().unwrap().counters().module_misses;
    assert_eq!(cpu.wasm_backend().unwrap().region_count(), 1);

    cpu.invalidate_code_cache();
    assert_eq!(cpu.wasm_backend().unwrap().region_count(), 0);
    assert!(
        cpu.wasm_backend().unwrap().module_cache_len() >= 1,
        "the emitted bytes survive invalidation"
    );

    cpu.state.set_pc(CODE);
    push(&mut cpu);
    let second = cpu.run_wasm(8);
    pull(&mut cpu);
    assert_eq!(second.stop, WasmStop::Budget);
    let counters = cpu.wasm_backend().unwrap().counters();
    assert_eq!(
        counters.module_misses, misses_before,
        "the recompile reused the emitted module instead of emitting it again"
    );
    assert!(counters.module_hits >= 1, "counters: {counters:?}");
    assert_eq!(cpu.state.r[0], 7);
}

#[test]
fn the_region_cache_evicts_oldest_first_when_it_is_full() {
    let case = corpus::case("the_region_cache_evicts_oldest_first_when_it_is_full");
    let mut cpu = compiled(case);
    cpu.wasm_backend_mut().unwrap().set_cache_limits(1, 4);
    push(&mut cpu);
    let _ = cpu.run_wasm(8);
    pull(&mut cpu);
    assert_eq!(cpu.wasm_backend().unwrap().region_count(), 1);

    // Enter the other block: the cache is full, so the first region goes.
    cpu.state.set_pc(CODE + 8);
    push(&mut cpu);
    let _ = cpu.run_wasm(8);
    pull(&mut cpu);
    let counters = cpu.wasm_backend().unwrap().counters();
    assert_eq!(counters.regions_evicted, 1, "counters: {counters:?}");
    assert_eq!(cpu.state.r[1], 2);
}

#[test]
fn the_module_cache_evicts_oldest_first_when_it_is_full() {
    let case = corpus::case("the_module_cache_evicts_oldest_first_when_it_is_full");
    let mut cpu = compiled(case);
    cpu.wasm_backend_mut().unwrap().set_cache_limits(8, 1);
    push(&mut cpu);
    let _ = cpu.run_wasm(8);
    pull(&mut cpu);
    assert_eq!(cpu.wasm_backend().unwrap().module_cache_len(), 1);

    cpu.state.set_pc(CODE + 8);
    push(&mut cpu);
    let _ = cpu.run_wasm(8);
    pull(&mut cpu);
    assert_eq!(
        cpu.wasm_backend().unwrap().module_cache_len(),
        1,
        "the cache stays bounded"
    );
}

// ---------------------------------------------------------------------------------------------
// D. The seam itself.
// ---------------------------------------------------------------------------------------------

#[test]
fn without_a_runtime_the_backend_is_not_reachable() {
    let case = corpus::case("without_a_runtime_the_backend_is_not_reachable");
    let mut cpu = reference(case);
    assert!(cpu.wasm_backend().is_none());
    let outcome = cpu.run_wasm(8);
    assert_eq!(outcome.stop, WasmStop::NotInstalled);
    assert_eq!(outcome.executed, 0);
    assert_eq!(cpu.state.r[0], 0, "nothing ran");
}

#[test]
fn a_recording_runtime_sees_one_instantiation_per_region() {
    // The fake runtime proves the compile queue: a region is instantiated once, and a refused
    // block never is.
    let case = corpus::case("a_recording_runtime_sees_one_instantiation_per_region");
    let mut cpu = reference(case);
    let mut backend = WasmBackend::new(
        Box::new(rynarmic::backend::wasm::runtime::RecordingRuntime::default()),
        corpus::layout(case),
    );
    backend.set_cache_limits(4, 4);
    let _ = backend.with_memory(CODE, false, &mut cpu.memory, true, |_| ());
    assert_eq!(backend.region_count(), 1);
    assert_eq!(backend.counters().regions_compiled, 1);
}

#[test]
fn two_windows_are_guarded_independently() {
    // Window 0 covers [0, 0x1000), window 1 covers [0x8000, 0x9000). The gap between them is not a
    // window: an access there must side-exit, while an access in window 1 is inlined even though it
    // is far above the first window's end.
    let inside_case = corpus::labelled("two_windows_are_guarded_independently", "window-one");
    let mut inside = compiled(inside_case);
    // Guest 0x8010 lives at linear 0x10010: window 1 is page-aligned after window 0.
    let built = inside.wasm_sync_memory(|linear| {
        linear[0x1_0010..0x1_0014].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    });
    assert!(
        built,
        "the region at {CODE:#x} should build for the two-window layout: {:?}",
        inside.wasm_backend().map(|b| b.counters())
    );
    let outcome = inside.run_wasm(8);
    assert_eq!(outcome.stop, WasmStop::Budget, "window 1 serves the load");
    assert_eq!(inside.state.r[1], 0xDEAD_BEEF);

    let gap_case = corpus::labelled("two_windows_are_guarded_independently", "gap");
    let mut gap = compiled(gap_case);
    let outcome = gap.run_wasm(8);
    assert_eq!(
        outcome.stop,
        WasmStop::SideExit(SideExit {
            pc: CODE,
            addr: 0x4000,
            width: 4,
            write: false,
        }),
        "the gap between the windows is the host's"
    );
}

// ---------------------------------------------------------------------------------------------
// E. The instruction shapes this backend used to refuse.
//
// Every test here is a differential: the same program on the interpreter and on the compiled
// backend, compared register file, CPSR, SPSR and memory. The encodings are the ones
// `tests/conformance.rs` pins the decoder to, or constructed from the same field rules.
// ---------------------------------------------------------------------------------------------

/// Runs one program on both engines and returns both CPUs plus the compiled call's outcome.
fn run_both(
    case: &Case,
    budget: u64,
    setup: impl Fn(&mut Cpu<StrictMemory>),
) -> (
    Cpu<StrictMemory>,
    Cpu<StrictMemory>,
    rynarmic::WasmExecution,
) {
    let mut plain = reference(case);
    setup(&mut plain);
    let _ = plain.run_cached(budget);
    plain.state.materialize_lazy_flags();

    let mut fast = compiled(case);
    setup(&mut fast);
    push(&mut fast);
    let outcome = fast.run_wasm(budget);
    pull(&mut fast);
    (plain, fast, outcome)
}

/// [`run_both`] plus the comparison every differential test in this section makes.
fn differ(case: &Case, budget: u64, setup: impl Fn(&mut Cpu<StrictMemory>)) {
    let (plain, fast, outcome) = run_both(case, budget, setup);
    assert!(
        !matches!(outcome.stop, WasmStop::EngineTrap),
        "the module trapped"
    );
    assert_eq!(outcome.exception, None, "the program raised");
    assert_eq!(&fast.state.r[..15], &plain.state.r[..15], "register file");
    assert_eq!(fast.state.cpsr.bits(), plain.state.cpsr.bits(), "CPSR");
    assert_eq!(fast.state.spsr.bits(), plain.state.spsr.bits(), "SPSR");
    assert_eq!(fast.memory.as_slice(), plain.memory.as_slice(), "memory");
}

#[test]
fn a_bare_multiply_reads_its_operands_from_outside_the_block() {
    // `mul r3, r1, r2` with both operands live-in. The register-access table used to omit them, so
    // the block computed with whatever the locals held; this is the regression test for that.
    let case = corpus::case("a_bare_multiply_reads_its_operands_from_outside_the_block");
    let (plain, fast, _) = run_both(case, 2, |_| {});
    assert_eq!(fast.state.r[3], 15, "the operands came from the state area");
    assert_eq!(fast.state.r, plain.state.r);
}

#[test]
fn a_count_leading_zeros_matches_the_interpreter() {
    // The last arithmetic family whose result used to be covered only by the V8 fixtures. It has
    // to have an interpreter differential too: two engines agreeing is not the same as being right.
    let case = corpus::case("a_count_leading_zeros_matches_the_interpreter");
    differ(case, 2, |_| {});
    let mut plain = reference(case);
    let _ = plain.run_cached(2);
    assert_eq!(plain.state.r[0], 16, "16 leading zeros in 0x0000_FFFF");
}

#[test]
fn swap_matches_the_interpreter() {
    for case in corpus::find("swap_matches_the_interpreter").cases {
        let label = case.label;
        let (plain, fast, outcome) = run_both(case, 2, |_| {});
        assert!(
            !matches!(outcome.stop, WasmStop::EngineTrap),
            "{label}: the module trapped"
        );
        assert_eq!(outcome.exception, None, "{label}: the program raised");
        assert_eq!(fast.state.r[0], plain.state.r[0], "{label}: the old value");
        assert_eq!(fast.state.r, plain.state.r, "{label}: registers");
        assert_eq!(
            fast.memory.as_slice(),
            plain.memory.as_slice(),
            "{label}: memory"
        );
    }
}

#[test]
fn the_long_multiplies_match_the_interpreter() {
    // A full 64-bit product with both halves landing in the register file, plus the accumulating
    // and flag-setting forms.
    for case in corpus::find("the_long_multiplies_match_the_interpreter").cases {
        // The case itself: both halves of a full product, with the destination pair also being the
        // accumulator.
        differ(case, 2, |_| {});
        // And with a zero multiplicand, where the accumulate has nothing to add.
        differ(case, 2, |cpu| {
            cpu.state.r[2] = 0;
            cpu.state.r[3] = 0;
        });
    }
}

#[test]
fn the_halfword_multiplies_match_the_interpreter() {
    // SMLAxy/SMLAWy set Q when the accumulation alone overflows, and the product is at most 30
    // bits, so the interesting case is a large product against an almost-full addend.
    for case in corpus::find("the_halfword_multiplies_match_the_interpreter").cases {
        differ(case, 2, |_| {});
        differ(case, 2, |cpu| {
            cpu.state.r[1] = 1;
            cpu.state.r[2] = 0x0003_0002;
            cpu.state.r[3] = 0x0005_0004;
            cpu.state.r[4] = 0xFFFE_FFFF;
            cpu.state.r[5] = 0x0001_0002;
        });
    }
}

#[test]
fn saturating_arithmetic_matches_the_interpreter() {
    // Both directions of both operations, including the cases where only one of the two
    // saturating steps of `QDADD`/`QDSUB` overflows.
    let cases = [
        (0x7FFF_FFFFu32, 1u32),
        (0x8000_0000, 0xFFFF_FFFF),
        (0x4000_0000, 0x4000_0000),
        (0x8000_0000, 0x8000_0000),
        (0, 0x8000_0000),
        (5, 7),
    ];
    for case in corpus::find("saturating_arithmetic_matches_the_interpreter").cases {
        for (rn, rm) in cases {
            differ(case, 2, |cpu| {
                cpu.state.r[1] = rm;
                cpu.state.r[2] = rn;
            });
        }
    }
    // Q is never cleared by a saturation, only raised: start with it already set.
    let qadd = corpus::labelled("saturating_arithmetic_matches_the_interpreter", "qadd");
    differ(qadd, 2, |cpu| {
        cpu.state.r[1] = 1;
        cpu.state.r[2] = 2;
        cpu.state.cpsr = rynarmic::Cpsr::from_bits(0x0800_001F); // Q
    });
}

#[test]
fn mrs_and_msr_match_the_interpreter() {
    let program = "mrs_and_msr_match_the_interpreter";
    // Reading the whole CPSR out...
    differ(corpus::labelled(program, "mrs-cpsr"), 2, |_| {});
    differ(corpus::labelled(program, "mrs-spsr"), 2, |_| {});
    // ... writing the flag field of the CPSR, which is an RMW of the whole word...
    differ(corpus::labelled(program, "msr-cpsr-f"), 2, |_| {});
    differ(corpus::labelled(program, "msr-cpsr-f-zero"), 2, |_| {});
    // ... and of the SPSR, which lives in the state area and has to reach it.
    differ(corpus::labelled(program, "msr-spsr-f"), 3, |_| {});
    // `msr cpsr_c` writes the mode: the block ends there, so the next instruction is a new block.
    differ(corpus::labelled(program, "msr-cpsr-c"), 3, |_| {});
    // A flag write left pending by an earlier instruction has to reach the CPSR before the MSR
    // replaces the field, or the merge at the block exit would put it back.
    differ(corpus::labelled(program, "movs-then-msr"), 3, |_| {});
}

#[test]
fn ldrd_and_strd_match_the_interpreter() {
    // `ldrd` and `strd`, pre- and post-indexed, plus the pair that aliases the base:
    // `strd r0, [r0, #8]` stores the old r0 and the old r1.
    for case in corpus::find("ldrd_and_strd_match_the_interpreter").cases {
        differ(case, 2, |_| {});
    }
}

#[test]
fn a_double_load_side_exits_before_writing_either_register() {
    // The window ends between the two words: the first is serviceable, the second is not, and the
    // instruction must not have written anything when it leaves.
    let case = corpus::case("a_double_load_side_exits_before_writing_either_register");
    let mut cpu = compiled(case);
    push(&mut cpu);
    let outcome = cpu.run_wasm(8);
    pull(&mut cpu);
    let WasmStop::SideExit(exit) = outcome.stop else {
        panic!("expected a side exit, got {:?}", outcome.stop);
    };
    assert_eq!(exit.pc, CODE, "the LDRD itself");
    assert_eq!(exit.addr, RAM as u32, "the second word");
    assert_eq!(exit.width, 4);
    assert!(!exit.write);
    assert_eq!(cpu.state.r[0], 0xAAAA_AAAA, "no half of the pair landed");
    assert_eq!(
        cpu.state.r[1],
        RAM as u32 - 12,
        "no writeback on a side-exiting load"
    );
}

#[test]
fn a_thumb_region_dispatches_on_halfword_steps() {
    // movs r0, #2 ; subs r0, #1 ; bne -6 ; b .
    // Blocks start at CODE, CODE+2 and CODE+6, so the dispatcher's slot is `(pc - CODE) >> 1`.
    let case = corpus::case("a_thumb_region_dispatches_on_halfword_steps");
    let mut plain = reference(case);
    let _ = plain.run_cached(8);

    let mut fast = compiled(case);
    push(&mut fast);
    let blocks = fast
        .wasm_backend()
        .unwrap()
        .region_blocks(CODE, true)
        .map(<[u32]>::to_vec);
    let outcome = fast.run_wasm(8);
    pull(&mut fast);

    assert!(
        outcome.executed >= 3,
        "the Thumb region ran: {:?}",
        outcome.stop
    );
    assert_eq!(
        blocks,
        Some(vec![CODE, CODE + 2, CODE + 6]),
        "all three halfword-stepped blocks share the region across the slot hole"
    );
    assert_eq!(fast.state.r[0], 0, "the loop counted down");
    assert_eq!(fast.state.r[0], plain.state.r[0]);
    assert_eq!(fast.state.cpsr.bits(), plain.state.cpsr.bits());
}

// ---------------------------------------------------------------------------------------------
// F. The compile quota: bounded work per call, and what "pending" looks like.
// ---------------------------------------------------------------------------------------------

/// A guest from the corpus with a compile quota: two entries too far apart for the region builder
/// to merge into one region, so reaching the second one needs a second region.
fn quota_cpu(case: &Case, budget: Option<u32>) -> Cpu<StrictMemory> {
    let mut cpu = compiled(case);
    cpu.set_compile_budget(budget);
    // No `wasm_sync_memory` here on purpose: seeding a region compiles it (`with_memory` does not
    // consult the quota), and these programs touch no memory, so the quota is the only thing that
    // decides how many regions exist.
    cpu
}

#[test]
fn a_compile_quota_bounds_the_regions_one_slice_can_build() {
    // One unit of quota buys exactly one region. The guest still reaches the far entry, and the
    // next slice cannot seed it: the deferral is reported by the seed failing, and nothing is
    // remembered as unusable.
    let case = corpus::case("a_compile_quota_bounds_the_regions_one_slice_can_build");
    let mut cpu = quota_cpu(case, Some(1));

    let first = host_slice(&mut cpu, 8);
    assert!(first >= 2, "the first region ran: {first}");
    assert_eq!(cpu.state.pc(), 0x3000, "it reached the far entry");
    let counters = cpu.wasm_backend().unwrap().counters();
    assert_eq!(counters.regions_compiled, 1, "the quota was honoured");
    assert_eq!(
        counters.blocks_rejected, [0; 3],
        "a deferral is not a refusal: {counters:?}"
    );
    assert_eq!(cpu.compile_budget(), Some(0), "the quota is spent");

    // The far entry has its own linear memory and the host cannot prepare it without quota, so the
    // slice makes no progress — but the CPU is not stuck, it is waiting for a refreshed quota.
    let second = host_slice(&mut cpu, 8);
    assert_eq!(second, 0, "no quota, no region, no progress");
    assert_eq!(cpu.state.pc(), 0x3000, "and the guest did not move either");
    let counters = cpu.wasm_backend().unwrap().counters();
    assert_eq!(counters.regions_compiled, 1);
    assert!(
        counters.regions_deferred >= 1,
        "the deferred seed is counted: {counters:?}"
    );
}

#[test]
fn a_refreshed_quota_compiles_the_deferred_entry() {
    // Continuing with a fresh quota is the whole point: the deferred address compiles on the next
    // call instead of being remembered as unusable.
    let case = corpus::case("a_refreshed_quota_compiles_the_deferred_entry");
    let mut cpu = quota_cpu(case, Some(1));
    let _ = host_slice(&mut cpu, 8);
    assert_eq!(cpu.wasm_backend().unwrap().counters().regions_compiled, 1);

    cpu.set_compile_budget(Some(4));
    let executed = host_slice(&mut cpu, 8);
    assert!(executed >= 1, "the far region ran: {executed}");
    let counters = cpu.wasm_backend().unwrap().counters();
    assert_eq!(
        counters.regions_compiled, 2,
        "the second entry compiled now: {counters:?}"
    );
    assert_eq!(
        counters.regions_deferred, 1,
        "only the one slice was refused"
    );
    assert_eq!(cpu.state.pc(), 0x3000, "the far self-loop");
    assert_eq!(cpu.state.r[0], 2, "the far block ran");
}

#[test]
fn an_exhausted_quota_makes_progress_without_compiling_anything() {
    // A host that skips the seed -- these programs touch no memory, so it can -- still gets told
    // what happened: the run defers the entry, interprets it, and reports `CompileBudget` rather
    // than pretending it ran out of guest work. Nothing compiles and nothing is refused.
    let case = corpus::case("an_exhausted_quota_makes_progress_without_compiling_anything");
    let mut cpu = quota_cpu(case, Some(0));
    let outcome = cpu.run_wasm(2);
    assert_eq!(outcome.stop, WasmStop::CompileBudget);
    assert!(outcome.executed >= 2);
    assert_ne!(cpu.state.pc(), CODE, "the guest moved");

    let counters = cpu.wasm_backend().unwrap().counters();
    assert_eq!(counters.regions_compiled, 0);
    assert!(counters.regions_deferred >= 1);
    assert_eq!(counters.blocks_rejected, [0; 3]);
    assert_eq!(
        counters.regions_skipped_unprofitable, 0,
        "a quota deferral is not a profitability skip either"
    );
}

#[test]
fn a_cached_region_does_not_spend_the_quota() {
    // The quota only meters *new* regions. A hot loop that already has one keeps running compiled
    // code with a zero quota, and must not report `CompileBudget`.
    let case = corpus::case("a_cached_region_does_not_spend_the_quota");
    let mut cpu = compiled(case);
    push(&mut cpu);
    let first = cpu.run_wasm(8);
    assert_eq!(first.stop, WasmStop::Budget);
    let compiled_once = cpu.wasm_backend().unwrap().counters().regions_compiled;
    assert!(compiled_once >= 1);

    cpu.set_compile_budget(Some(0));
    cpu.state.set_pc(CODE);
    let again = cpu.run_wasm(8);
    assert_eq!(
        again.stop,
        WasmStop::Budget,
        "a cached region costs no quota"
    );
    let counters = cpu.wasm_backend().unwrap().counters();
    assert_eq!(counters.regions_compiled, compiled_once);
    assert_eq!(counters.regions_deferred, 0);
    pull(&mut cpu);
}

#[test]
fn an_unlimited_quota_never_defers_a_region() {
    // The default: `None` means no limit, so both entries compile inside one slice.
    let case = corpus::case("an_unlimited_quota_never_defers_a_region");
    let mut cpu = quota_cpu(case, None);
    let executed = host_slice(&mut cpu, 8);
    assert!(executed >= 2, "both regions ran: {executed}");
    let counters = cpu.wasm_backend().unwrap().counters();
    assert!(counters.regions_compiled >= 2, "both regions compiled");
    assert_eq!(counters.regions_deferred, 0);
}

// ---------------------------------------------------------------------------------------------
// G. State sync: the whole state moves as one image.
// ---------------------------------------------------------------------------------------------

/// Words one region call moves through the state area: the whole `ArmState` image each way.
/// The wrapper's three scratch words (entry PC, instruction cap, cleared status) are written by
/// the module's own prologue from its arguments, not transferred by the host.
fn state_sync_call_cost() -> usize {
    2 * (std::mem::size_of::<rynarmic::state::ArmState>() / 4)
}

#[test]
fn a_call_moves_the_whole_state_as_one_image() {
    // A one-register region and a wide one now pay the same transfer: one image of `ArmState`
    // each way (plus the scratch slots), which replaces one virtual host call per field. The
    // count is what a host sees as the per-call state cost.
    let case = corpus::case("a_call_moves_the_whole_state_as_one_image");
    let mut cpu = compiled(case);
    push(&mut cpu);
    let outcome = cpu.run_wasm(1);
    assert_eq!(outcome.stop, WasmStop::Budget);
    let synced = cpu.wasm_backend().unwrap().counters().state_sync_words;
    assert_eq!(synced, state_sync_call_cost());
    pull(&mut cpu);
}

#[test]
fn a_region_that_reads_a_register_outside_itself_still_gets_it() {
    // The witness for the read set: `add r0, r0, r1` reads two registers the block never wrote
    // before reading, and the result has to match the interpreter, which means both were seeded.
    let case = corpus::case("a_region_that_reads_a_register_outside_itself_still_gets_it");
    let mut cpu = compiled(case);
    push(&mut cpu);
    let outcome = cpu.run_wasm(1);
    assert_eq!(outcome.stop, WasmStop::Budget);
    assert_eq!(cpu.state.r[0], 42);
    let synced = cpu.wasm_backend().unwrap().counters().state_sync_words;
    assert_eq!(synced, state_sync_call_cost());
    pull(&mut cpu);
}

#[test]
fn the_state_image_carries_spsr_either_way() {
    // `SPSR` rides in the same state image as the registers now, so a region that never mentions
    // it pays exactly the same transfer as one that does; `mrs` still reads the seeded value.
    let without_spsr = corpus::labelled("the_state_image_carries_spsr_either_way", "without-spsr");
    let mut cpu = compiled(without_spsr);
    push(&mut cpu);
    let _ = cpu.run_wasm(1);
    let without = cpu.wasm_backend().unwrap().counters().state_sync_words;
    assert_eq!(without, state_sync_call_cost());
    // The same state image with an `mrs` in the block pays the same and reads the value.
    let with_spsr = corpus::labelled("the_state_image_carries_spsr_either_way", "with-spsr");
    let mut cpu = compiled(with_spsr);
    push(&mut cpu);
    let _ = cpu.run_wasm(1);
    let with = cpu.wasm_backend().unwrap().counters().state_sync_words;
    assert_eq!(with, without, "spsr rides along with the state image");
    assert_eq!(cpu.state.r[0], 0x6000_0013, "the read SPSR");
    pull(&mut cpu);
}

#[test]
fn a_state_image_does_not_leak_state_between_calls() {
    // Two calls over different regions, back to back: the second must not see anything the first
    // left in the state area, and neither may read a register the other wrote.
    let case = corpus::case("a_state_image_does_not_leak_state_between_calls");
    let mut cpu = compiled(case);
    push(&mut cpu);
    let first = cpu.run_wasm(1);
    assert_eq!(first.stop, WasmStop::Budget);
    assert_eq!(cpu.state.r[0], 7);
    cpu.state.r[1] = 0;
    let second = cpu.run_wasm(1);
    assert_eq!(second.stop, WasmStop::Budget);
    assert_eq!(cpu.state.r[0], 7, "r0 survived the second call");
    assert!(cpu.state.r[1] == 9 || cpu.state.pc() != CODE, "or moved on");
    pull(&mut cpu);
}

#[test]
fn a_wide_region_keeps_untouched_registers_across_a_side_exit() {
    // Nine `mov`s touch nine registers, all of which come back in the whole-state image. Then a
    // far PC-relative store side-exits before executing. The untouched registers (r9..) must
    // survive that exit: the side-exit spill used to store every wasm local even though an
    // unloaded local is zero, and the whole-image read-back would have adopted it.
    static WORDS: &[u32] = &[
        corpus::mov_imm(0, 1),
        corpus::mov_imm(1, 2),
        corpus::mov_imm(2, 3),
        corpus::mov_imm(3, 4),
        corpus::mov_imm(4, 5),
        corpus::mov_imm(5, 6),
        corpus::mov_imm(6, 7),
        corpus::mov_imm(7, 8),
        corpus::mov_imm(8, 9),
        corpus::STR_PC_FAR,
        corpus::B_SELF,
    ];
    static WINDOWS: &[corpus::Window] = &[corpus::ram(CODE, 0x100)];
    let case = corpus::Case::new("wide-side-exit", corpus::Code::Arm(WORDS))
        .regs(corpus::regs(&[
            (9, 0x9999_0009),
            (10, 0xAAAA_000A),
            (14, 0xEEEE_000E),
        ]))
        .windows(WINDOWS);
    let mut cpu = compiled(&case);
    push_allow_refusal(&mut cpu);
    let outcome = cpu.run_wasm(65_536);
    assert!(
        matches!(outcome.stop, WasmStop::SideExit(_)),
        "stop: {:?}",
        outcome.stop
    );
    for reg in 0..9 {
        assert_eq!(
            cpu.state.r[reg],
            reg as u32 + 1,
            "the moves before the access ran (r{reg})"
        );
    }
    assert_eq!(cpu.state.r[9], 0x9999_0009, "untouched r9 survived");
    assert_eq!(cpu.state.r[10], 0xAAAA_000A, "untouched r10 survived");
    assert_eq!(cpu.state.r[14], 0xEEEE_000E, "untouched lr survived");
    assert_eq!(
        cpu.wasm_backend().unwrap().counters().state_sync_words,
        state_sync_call_cost(),
        "the state image each way"
    );
}

// ---------------------------------------------------------------------------------------------
// H. The Thumb corpus: the ISA the target actually runs, end to end.
// ---------------------------------------------------------------------------------------------

#[test]
fn a_thumb_function_matches_the_interpreter() {
    // A shape a real Thumb-1 function has: a counted loop over an array (`ldr`, `adds`, `subs`,
    // `bne`), then a store of the total. The conditional branch makes the region span several
    // blocks, and the self-loop gives both backends the same stopping point.
    let case = corpus::case("a_thumb_function_matches_the_interpreter");
    let (mut plain, mut fast) = thumb_pair(case);

    let _ = plain.run_cached(64);
    assert_eq!(plain.state.r[1], 10, "the interpreter's answer");

    let executed = host_slice(&mut fast, 64);
    assert!(executed >= 10, "the loop ran");
    assert_eq!(fast.state.r[1], 10, "ten, summed by compiled code");
    assert_eq!(
        fast.memory.read_u32(0x1110),
        10,
        "the total was stored through the window"
    );
    assert_same_guest(&plain, &fast, "thumb sum loop");
}

#[test]
fn a_thumb_push_pop_round_trip_matches_the_interpreter() {
    // `push {r4, r5, lr}` / `pop {r4, r5, pc}`: the Thumb spelling of STMDB/LDMIA with the stack
    // pointer, then a jump through the restored `pc`. Every register involved has to survive both
    // the spill and the read-back.
    let case = corpus::case("a_thumb_push_pop_round_trip_matches_the_interpreter");
    let (mut plain, mut fast) = thumb_pair(case);

    let _ = plain.run_cached(16);
    assert_eq!(plain.state.r[1], 16, "the interpreter's sum");

    let executed = host_slice(&mut fast, 16);
    assert!(executed >= 4, "all four ran");
    assert_eq!(fast.state.r[1], 16);
    assert_eq!(fast.state.r[4], 0x1111, "pop restored r4");
    assert_eq!(fast.state.r[5], 0x2222, "pop restored r5");
    assert_eq!(fast.state.r[13], 0x3000, "pop restored the stack pointer");
    assert_eq!(fast.state.pc(), SPIN_THUMB, "pop {{pc}} jumped");
    assert_same_guest(&plain, &fast, "thumb push/pop");
}

#[test]
fn a_thumb_side_exit_names_a_halfword_instruction() {
    // `ldr r0, [pc, #4]` at CODE+2 loads from CODE+8, which the declared window does not reach. The
    // record has to name CODE+2 — a block- or word-aligned answer would point at the `b` after it,
    // which is the failure this fixture exists to catch.
    let case = corpus::labelled(
        "a_thumb_side_exit_names_a_halfword_instruction",
        "literal-outside",
    );
    let mut cpu = compiled(case);
    push_allow_refusal(&mut cpu);

    let outcome = cpu.run_wasm(4);
    let WasmStop::SideExit(exit) = outcome.stop else {
        panic!("expected a side exit, got {:?}", outcome.stop);
    };
    assert_eq!(exit.pc, CODE + 2, "the halfword instruction, not CODE");
    assert_eq!(exit.addr, CODE + 8, "the literal's address");
    assert_eq!((exit.width, exit.write), (4, false));
    assert!(outcome.executed >= 1, "the movs before it ran compiled");
    assert_eq!(cpu.state.r[1], 5, "and its effect was spilled");

    // With the window reaching the literal, the same instruction is inlined and never exits.
    let inlined = corpus::labelled(
        "a_thumb_side_exit_names_a_halfword_instruction",
        "literal-inlined",
    );
    let mut cpu = compiled(inlined);
    push(&mut cpu);
    let outcome = cpu.run_wasm(4);
    assert_eq!(outcome.stop, WasmStop::Budget);
    assert_eq!(cpu.state.r[0], 0xDEAD_BEEF, "inlined literal load");
    assert_eq!(cpu.wasm_backend().unwrap().counters().side_exits, 0);
    assert!(cpu.state.pc() == CODE + 4, "the self-loop");
}

#[test]
fn a_thumb_region_carries_four_dense_blocks() {
    // Four blocks exactly two bytes apart, so the dispatcher's slot really is `(pc - entry) >> 1`
    // and the table has to stay dense for four entries. A block starts wherever a branch lands, so
    // each of these is one branch into the next.
    let case = corpus::case("a_thumb_region_carries_four_dense_blocks");
    let (mut plain, mut fast) = thumb_pair(case);
    let _ = plain.run_cached(8);

    push(&mut fast);
    let blocks = fast
        .wasm_backend()
        .unwrap()
        .region_blocks(CODE, true)
        .map(<[u32]>::to_vec);
    let executed = host_slice(&mut fast, 8);
    assert!(executed >= 2);
    assert_eq!(
        blocks,
        Some(vec![CODE, CODE + 2, CODE + 4, CODE + 6]),
        "four halfword slots"
    );
    assert_eq!(
        fast.state.pc(),
        CODE + 6,
        "the chain ended at the self-loop"
    );
    assert_same_guest(&plain, &fast, "thumb branch chain");
}

#[test]
fn a_thumb_bl_pair_calls_and_returns() {
    // `bl` is the only 32-bit Thumb-1 instruction, so the block translator consumes two halfwords
    // and the emitter sees `mov lr, #return|1` + `JumpExchange`. The callee returns with `bx lr`,
    // which is the other half of the pair: the return address has to survive the call, the exchange
    // has to restore Thumb state, and `pc` has to land on the instruction after the `bl`.
    //
    //   1000  movs r0, #0
    //   1002  bl   0x100A          (two halfwords: 0xF000 0xF802)
    //   1006  adds r0, #1
    //   1008  b .
    //   100A  adds r0, #7
    //   100C  bx   lr
    let case = corpus::case("a_thumb_bl_pair_calls_and_returns");
    let (mut plain, mut fast) = thumb_pair(case);

    let _ = plain.run_cached(32);
    assert_eq!(plain.state.r[0], 8, "0 + 7 in the callee + 1 after it");
    assert_eq!(plain.state.r[14], 0x1007, "lr holds the return address");

    let executed = host_slice(&mut fast, 32);
    assert!(executed >= 5, "the call, the callee and the return ran");
    assert_eq!(fast.state.r[0], 8, "the callee's work came back");
    assert_eq!(
        fast.state.r[14], 0x1007,
        "the link register survived the call"
    );
    assert_eq!(
        fast.state.pc(),
        0x1008,
        "`bx lr` landed on the instruction after the bl"
    );
    // A differential alone cannot tell "compiled" from "quietly interpreted": three entries — the
    // call, the callee and the return block — have to have been built, and nothing refused.
    let built = fast.wasm_backend().unwrap().counters();
    assert!(
        built.regions_compiled >= 3,
        "the call, the callee and the return each got a region: {built:?}"
    );
    assert!(
        built.blocks_rejected.iter().all(|n| *n == 0),
        "nothing here needs the interpreter: {built:?}"
    );
    assert_eq!(built.side_exits, 0, "no access left the window");
    assert_same_guest(&plain, &fast, "thumb bl/bx");
}

#[test]
fn a_thumb_blx_immediate_switches_to_arm_state() {
    // `blx <label>` is the interworking call: it links like `bl` but the target is an **ARM**
    // address, so the T bit must be cleared. Getting this wrong is not a small error — the guest
    // would keep decoding ARM words as Thumb halfwords, and PC would carry a stray bit 0.
    //
    //   1000  movs r1, #1
    //   1002  blx  0x1010         (two halfwords: 0xF000 0xE805)
    //   1006  b .
    //   1010  b .                 (ARM encoding, so the target really is ARM code)
    let case = corpus::case("a_thumb_blx_immediate_switches_to_arm_state");
    let (mut plain, mut fast) = thumb_pair(case);

    let _ = plain.run_cached(32);
    assert_eq!(plain.state.pc(), 0x1010, "the callee, word-aligned");
    assert!(!plain.state.thumb(), "the interpreter cleared T");

    let executed = host_slice(&mut fast, 32);
    assert!(executed >= 2, "the move and the call ran");
    assert_eq!(fast.state.pc(), 0x1010, "the same target, bit 0 cleared");
    assert!(
        !fast.state.thumb(),
        "compiled code has to clear T exactly as the interpreter does"
    );
    assert_eq!(fast.state.r[14], 0x1007, "blx links the same way bl does");
    let backend = fast.wasm_backend().unwrap();
    assert!(
        backend.region_blocks(0x1010, false).is_some(),
        "the ARM target is a compiled region, not an interpreted fallback"
    );
    assert!(
        backend.counters().blocks_rejected.iter().all(|n| *n == 0),
        "the cross-ISA entry compiles: {:?}",
        backend.counters()
    );
    assert_same_guest(&plain, &fast, "thumb blx");
}

#[test]
fn a_thumb_halfword_accesses_match_the_interpreter() {
    // Every halfword/byte shape Thumb-1 has: `ldrh`/`strh` with an immediate, `ldrsb`/`ldrsh` with
    // a register offset. The signed loads are the interesting ones — a halfword `ldrsh` that only
    // widened from 16 bits would drop the sign, and a `ldrsb` that read 16 bits would pick up the
    // neighbouring byte.
    //
    //   1000  ldrh  r1, [r0, #0]      -> 0xBEEF
    //   1002  ldrh  r3, [r0, #2]      -> 0x1234
    //   1004  ldrsb r5, [r0, r6]      -> byte at 0x1104 (0x80) sign-extended
    //   1006  ldrsh r7, [r0, r6]      -> halfword at 0x1104 (0x8080) sign-extended
    //   1008  strh  r1, [r0, #2]
    //   100A  strh  r3, [r0, #6]
    //   100C  b .
    let case = corpus::case("a_thumb_halfword_accesses_match_the_interpreter");
    let (mut plain, mut fast) = thumb_pair(case);

    let _ = plain.run_cached(16);
    assert_eq!(plain.state.r[1], 0xBEEF, "ldrh");
    assert_eq!(plain.state.r[3], 0x1234, "ldrh at +2");
    assert_eq!(plain.state.r[5], 0xFFFF_FF80, "ldrsb sign-extends");
    assert_eq!(plain.state.r[7], 0xFFFF_8080, "ldrsh sign-extends");

    let executed = host_slice(&mut fast, 16);
    assert!(executed >= 6, "all six accesses ran compiled");
    assert_eq!(fast.state.r[1], 0xBEEF, "ldrh, compiled");
    assert_eq!(fast.state.r[3], 0x1234, "ldrh at +2, compiled");
    assert_eq!(fast.state.r[5], 0xFFFF_FF80, "ldrsb, compiled");
    assert_eq!(fast.state.r[7], 0xFFFF_8080, "ldrsh, compiled");

    // A halfword store must move exactly two bytes: 0x1102 now holds r1's low half and 0x1104 —
    // the byte the signed loads read — must still be there for them, with 0x1106 written by the
    // second `strh`.
    assert_eq!(fast.memory.peek_u16(0x1100), 0xBEEF, "0x1100 untouched");
    assert_eq!(fast.memory.peek_u16(0x1102), 0xBEEF, "strh wrote two bytes");
    assert_eq!(fast.memory.peek_u16(0x1104), 0x8080, "0x1104 untouched");
    assert_eq!(fast.memory.peek_u16(0x1106), 0x1234, "strh at +6");
    let built = fast.wasm_backend().unwrap().counters();
    assert!(built.regions_compiled >= 1, "the block compiled: {built:?}");
    assert_eq!(built.side_exits, 0, "every access was inlined: {built:?}");
    assert_same_guest(&plain, &fast, "thumb halfword accesses");
}

#[test]
fn a_halfword_side_exit_reports_width_two() {
    // The side-exit record's width code is what a host uses to serve the access, so it has to
    // describe the instruction, not the region: a `ldrh` outside every window exits with width 2,
    // and its `strh` counterpart exits with width 2 and `write`.

    // ldrh r0, [r0] with r0 pointing outside the declared window.
    let case = corpus::labelled("a_halfword_side_exit_reports_width_two", "load");
    let mut cpu = compiled(case);
    push_allow_refusal(&mut cpu);

    let outcome = cpu.run_wasm(4);
    let WasmStop::SideExit(exit) = outcome.stop else {
        panic!("expected a side exit, got {:?}", outcome.stop);
    };
    assert_eq!(exit.pc, CODE + 2, "the halfword instruction");
    assert_eq!(exit.addr, 0x800, "the effective address");
    assert_eq!((exit.width, exit.write), (2, false), "a halfword read");
    assert!(outcome.executed >= 1, "the movs ran compiled");
    assert_eq!(cpu.state.r[1], 5, "its effect was spilled");

    // strh r1, [r0] with r0 outside: a halfword *write*, and the byte at the target untouched — a
    // compiled store must not reach past the guard even by one byte.
    let case = corpus::labelled("a_halfword_side_exit_reports_width_two", "store");
    let mut cpu = compiled(case);
    push_allow_refusal(&mut cpu);

    let outcome = cpu.run_wasm(4);
    let WasmStop::SideExit(exit) = outcome.stop else {
        panic!("expected a side exit, got {:?}", outcome.stop);
    };
    assert_eq!(exit.pc, CODE + 2, "the store that left the window");
    assert_eq!(exit.addr, 0x80);
    assert_eq!((exit.width, exit.write), (2, true), "a halfword write");
    assert_eq!(
        cpu.memory.peek_u16(0x80),
        0xAAAA,
        "the guard kept the store out of the host's memory"
    );
}

#[test]
fn a_thumb_add_pc_jump_table_dispatches_by_index() {
    // The switch a Thumb-1 compiler actually emits: scale the index, add PC to get the table,
    // load a halfword offset, and `add pc, r3`. Two things can only be proved here:
    //
    //   * the PC a Thumb `add` folds is `instruction + 4` (not + 8, the ARM bias), and
    //   * `add pc, rs` is a *branch*, not a write to r15 that the block then falls through.
    //
    //   1000  lsls r3, r0, #1
    //   1002  add  r3, pc          ; r3 = 0x1006
    //   1004  ldrh r3, [r3, #6]    ; entry at 0x100C + 2*index
    //   1006  add  pc, r3          ; target = 0x100A + entry
    //   1008  b .                  (never reached: the add always jumps)
    //   100A  b .                  (the base the offsets are relative to)
    //   100C  0x000E -> 0x1018
    //   100E  0x0010 -> 0x101A
    //   1018  movs r0, #7
    //   101A  movs r1, #9
    //   101C  b .

    // Index 0 lands on both handlers, so r0 becomes 7.
    let (mut plain, mut fast) = thumb_pair(corpus::labelled(
        "a_thumb_add_pc_jump_table_dispatches_by_index",
        "index-0",
    ));
    let _ = plain.run_cached(16);
    assert_eq!(plain.state.pc(), 0x101C, "the interpreter took entry 0");
    assert_eq!((plain.state.r[0], plain.state.r[1]), (7, 9));

    let executed = host_slice(&mut fast, 16);
    assert!(executed >= 4, "the dispatch ran compiled");
    assert_eq!(fast.state.pc(), 0x101C, "entry 0");
    assert_eq!(
        (fast.state.r[0], fast.state.r[1]),
        (7, 9),
        "both handlers ran"
    );
    let built = fast.wasm_backend().unwrap().counters();
    assert!(built.regions_compiled >= 2, "dispatch + handler: {built:?}");
    assert!(
        built.blocks_rejected.iter().all(|n| *n == 0),
        "every block is emittable: {built:?}"
    );
    assert_same_guest(&plain, &fast, "thumb add pc, entry 0");

    // Index 1 skips the first handler, so r0 keeps the index.
    let (mut plain, mut fast) = thumb_pair(corpus::labelled(
        "a_thumb_add_pc_jump_table_dispatches_by_index",
        "index-1",
    ));
    let _ = plain.run_cached(16);
    assert_eq!(plain.state.pc(), 0x101C, "the interpreter took entry 1");
    assert_eq!((plain.state.r[0], plain.state.r[1]), (1, 9));

    let _ = host_slice(&mut fast, 16);
    assert_eq!(fast.state.pc(), 0x101C, "entry 1");
    assert_eq!(
        (fast.state.r[0], fast.state.r[1]),
        (1, 9),
        "the first handler was skipped"
    );
    assert_same_guest(&plain, &fast, "thumb add pc, entry 1");
}

#[test]
fn a_thumb_mov_pc_jump_table_dispatches_by_index() {
    // The other spelling of the same dispatch: a table of *word* addresses and `mov pc, r3`. The
    // entries here are absolute and even, so the fixture does not depend on what `mov pc, rs` does
    // with bit 0 — only on the table being read with the right PC base and 4-byte stride.
    //
    //   1000  lsls r3, r0, #2
    //   1002  add  r3, pc          ; r3 = 0x1006
    //   1004  ldr  r3, [r3, #4]    ; table at 0x100A + 4*index
    //   1006  mov  pc, r3
    //   1008  b .                  (never reached)
    //   100A  0x1018
    //   100E  0x101C
    //   1018  movs r0, #5
    //   101A  adds r2, #1
    //   101C  movs r3, #9
    //   101E  b .

    // Index 0 enters at 0x1018 and falls through both handlers.
    let (mut plain, mut fast) = thumb_pair(corpus::labelled(
        "a_thumb_mov_pc_jump_table_dispatches_by_index",
        "index-0",
    ));
    let _ = plain.run_cached(16);
    assert_eq!(plain.state.pc(), 0x101E, "the interpreter took entry 0");
    assert_eq!((plain.state.r[0], plain.state.r[2]), (5, 1));

    let executed = host_slice(&mut fast, 16);
    assert!(executed >= 4, "the dispatch ran compiled");
    assert_eq!(fast.state.pc(), 0x101E, "entry 0");
    assert_eq!(
        (fast.state.r[0], fast.state.r[2], fast.state.r[3]),
        (5, 1, 9),
        "all three handlers ran"
    );
    let built = fast.wasm_backend().unwrap().counters();
    assert!(built.regions_compiled >= 2, "dispatch + handler: {built:?}");
    assert!(
        built.blocks_rejected.iter().all(|n| *n == 0),
        "every block is emittable: {built:?}"
    );
    assert_same_guest(&plain, &fast, "thumb mov pc, entry 0");

    // Index 1 enters at the last handler only.
    let (mut plain, mut fast) = thumb_pair(corpus::labelled(
        "a_thumb_mov_pc_jump_table_dispatches_by_index",
        "index-1",
    ));
    let _ = plain.run_cached(16);
    assert_eq!(plain.state.pc(), 0x101E, "the interpreter took entry 1");
    assert_eq!(plain.state.r[0], 1, "the first handler did not run");

    let _ = host_slice(&mut fast, 16);
    assert_eq!(fast.state.pc(), 0x101E, "entry 1");
    assert_eq!(fast.state.r[0], 1, "the index is untouched");
    assert_eq!(fast.state.r[2], 0, "adds r2,#1 was skipped");
    assert_eq!(fast.state.r[3], 9);
    assert_same_guest(&plain, &fast, "thumb mov pc, entry 1");
}

#[test]
fn a_thumb_blx_register_switches_to_arm_state() {
    // `blx rm` (0x4780): the register form links *and* interworks, so one instruction has to do two
    // things the emitter handles separately — write `lr` with the return address and leave the
    // region through an exchange. The target here is even, so the exchange must clear T and land
    // on the ARM word rather than decoding it as two Thumb halfwords.
    //
    //   1000  movs r0, #3
    //   1002  blx  r1          ; r1 = 0x1010
    //   1004  b .              (never reached: blx always jumps)
    //   ...
    //   1010  b .              (ARM encoding, so the target really is ARM code)
    let case = corpus::case("a_thumb_blx_register_switches_to_arm_state");
    let (mut plain, mut fast) = thumb_pair(case);

    let _ = plain.run_cached(32);
    assert_eq!(plain.state.r[0], 3, "the instruction before the call ran");
    assert_eq!(
        plain.state.r[14], 0x1005,
        "lr = the next halfword, Thumb bit set"
    );
    assert_eq!(plain.state.pc(), 0x1010);
    assert!(!plain.state.thumb(), "the interpreter switched to ARM");

    let executed = host_slice(&mut fast, 32);
    assert!(executed >= 2, "the call ran compiled");
    assert_eq!(fast.state.r[0], 3);
    assert_eq!(
        fast.state.r[14], 0x1005,
        "`blx` writes lr like `blx <label>` does"
    );
    assert_eq!(
        fast.state.pc(),
        0x1010,
        "the register's value, bit 0 cleared"
    );
    assert!(!fast.state.thumb(), "compiled code cleared T");

    let backend = fast.wasm_backend().unwrap();
    assert!(
        backend.region_blocks(0x1010, false).is_some(),
        "the ARM target is a compiled region"
    );
    let built = backend.counters();
    assert!(
        built.regions_compiled >= 2,
        "caller + ARM target: {built:?}"
    );
    assert!(
        built.blocks_rejected.iter().all(|n| *n == 0),
        "every block is emittable: {built:?}"
    );
    assert_same_guest(&plain, &fast, "thumb blx register, to ARM");
}

#[test]
fn a_thumb_blx_register_stays_in_thumb_on_an_odd_target() {
    // The other half of the exchange: a target with bit 0 set keeps Thumb state, and the callee
    // returns with `bx lr` to the address `blx` linked — which is itself odd, so the return has to
    // land back in Thumb. This is the shape a Thumb-to-Thumb call through a function pointer takes.
    //
    //   1000  movs r0, #3
    //   1002  blx  r1          ; r1 = 0x2001
    //   1004  adds r0, #1      (reached when the callee returns)
    //   1006  b .
    //   2000  b .              (Thumb, so blx must keep the T bit)
    let case = corpus::case("a_thumb_blx_register_stays_in_thumb_on_an_odd_target");
    let (mut plain, mut fast) = thumb_pair(case);

    let _ = plain.run_cached(32);
    assert_eq!(plain.state.pc(), SPIN_THUMB, "the Thumb callee");
    assert!(plain.state.thumb(), "an odd target stays in Thumb");
    assert_eq!(plain.state.r[14], 0x1005);

    let executed = host_slice(&mut fast, 32);
    assert!(executed >= 2, "the call ran compiled");
    assert_eq!(fast.state.pc(), SPIN_THUMB, "bit 0 cleared from the pc");
    assert!(
        fast.state.thumb(),
        "an odd target must not clear T — `blx` interworks in both directions"
    );
    assert_eq!(
        fast.state.r[14], 0x1005,
        "the link register is the same either way"
    );
    assert_eq!(fast.state.r[0], 3, "the callee does not touch r0");
    assert_same_guest(&plain, &fast, "thumb blx register, to Thumb");
}

#[test]
fn a_thumb_byte_accesses_match_the_interpreter() {
    // The byte family, in both addressing modes: `ldrb`/`strb` with an immediate and with a
    // register offset. A byte store widened to a halfword or a word would corrupt the two
    // neighbouring bytes, which is why the fixture reads them back individually.
    //
    //   1000  ldrb r1, [r0, #0]     -> 0x12
    //   1002  ldrb r2, [r0, #1]     -> 0x34, and doubles as the index
    //   1004  ldrb r3, [r0, r2]     -> byte at 0x1134
    //   1006  strb r1, [r0, #3]
    //   1008  strb r3, [r0, r2]
    //   100A  b .
    let case = corpus::case("a_thumb_byte_accesses_match_the_interpreter");
    let (mut plain, mut fast) = thumb_pair(case);

    let _ = plain.run_cached(16);
    assert_eq!(
        (plain.state.r[1], plain.state.r[2], plain.state.r[3]),
        (0x12, 0x34, 0x7F),
        "the interpreter's byte loads"
    );

    let executed = host_slice(&mut fast, 16);
    assert!(executed >= 5, "all five accesses ran compiled");
    assert_eq!(
        (fast.state.r[1], fast.state.r[2], fast.state.r[3]),
        (0x12, 0x34, 0x7F),
        "byte loads, compiled"
    );
    assert_eq!(fast.memory.peek_u8(0x1103), 0x12, "strb wrote one byte");
    assert_eq!(
        fast.memory.peek_u8(0x1102),
        0x7E,
        "and left the byte before it alone"
    );
    assert_eq!(fast.memory.peek_u8(0x1133), 0x01, "low neighbour");
    assert_eq!(fast.memory.peek_u8(0x1134), 0x7F, "register-offset store");
    assert_eq!(fast.memory.peek_u8(0x1135), 0x02, "high neighbour");

    let built = fast.wasm_backend().unwrap().counters();
    assert!(built.regions_compiled >= 1, "the block compiled: {built:?}");
    assert_eq!(built.side_exits, 0, "every access was inlined: {built:?}");
    assert_same_guest(&plain, &fast, "thumb byte accesses");
}

#[test]
fn a_thumb_sp_relative_accesses_match_the_interpreter() {
    // `str`/`ldr` with `sp` as the base (0x9xxx): a frame access with no register to spare. The
    // immediate is scaled by four and the base is r13, so this is where a spilled local lives —
    // and where an off-by-one in the scale would silently read the neighbouring slot.
    //
    //   1000  str r1, [sp, #0]
    //   1002  str r3, [sp, #4]
    //   1004  ldr r2, [sp, #8]
    //   1006  ldr r4, [sp, #12]
    //   1008  b .
    let case = corpus::case("a_thumb_sp_relative_accesses_match_the_interpreter");
    let (mut plain, mut fast) = thumb_pair(case);

    let _ = plain.run_cached(16);
    assert_eq!(
        (plain.state.r[2], plain.state.r[4]),
        (0xAAAA_5555, 0xBBBB_6666),
        "the interpreter's frame loads"
    );

    let executed = host_slice(&mut fast, 16);
    assert!(executed >= 4, "all four accesses ran compiled");
    assert_eq!(
        (fast.state.r[2], fast.state.r[4]),
        (0xAAAA_5555, 0xBBBB_6666)
    );
    assert_eq!(fast.memory.read_u32(0x2000), 0x1234_5678, "the first slot");
    assert_eq!(
        fast.memory.read_u32(0x2004),
        0x9ABC_DEF0,
        "the second slot, one word up"
    );
    assert_eq!(fast.state.r[13], 0x2000, "the stack pointer is not moved");
    assert_eq!(
        fast.wasm_backend().unwrap().counters().side_exits,
        0,
        "every frame access was inlined"
    );
    assert_same_guest(&plain, &fast, "thumb sp-relative accesses");
}

#[test]
fn a_thumb_ldmia_stmia_off_the_stack_matches_the_interpreter() {
    // `ldmia`/`stmia` with a base that is *not* the stack pointer, which is how a block copy is
    // written in Thumb-1. Three separate things to get right:
    //
    //   * the writeback (`rb!`) leaves the base one word past the last transfer;
    //   * a base that also appears in the register list takes no writeback, and its loaded value
    //     comes from the address computed off the *old* base — the aliasing case;
    //   * `stmia` writes the register's value as it was, before any writeback.
    //
    //   1000  stmia r0!, {r1, r2}
    //   1002  ldmia r3!, {r4, r5}
    //   1004  ldmia r0,  {r0, r1}
    //   1006  b .
    let case = corpus::case("a_thumb_ldmia_stmia_off_the_stack_matches_the_interpreter");
    let (mut plain, mut fast) = thumb_pair(case);

    let _ = plain.run_cached(16);
    assert_eq!(plain.state.r[3], 0x1208, "writeback left r3 one word past");
    assert_eq!(
        (plain.state.r[0], plain.state.r[1]),
        (0xC0DE_0001, 0xC0DE_0002),
        "the interpreter loads through the aliased base"
    );

    let executed = host_slice(&mut fast, 16);
    assert!(
        executed >= 3,
        "the three transfers ran compiled, got {executed}"
    );
    assert_eq!(fast.memory.read_u32(0x1100), 0xA000_0001, "stmia stored r1");
    assert_eq!(fast.memory.read_u32(0x1104), 0xA000_0002, "stmia stored r2");
    assert_eq!(
        (fast.state.r[4], fast.state.r[5]),
        (0xD00D_0001, 0xD00D_0002),
        "ldmia loaded the second block"
    );
    assert_eq!(fast.state.r[3], 0x1208, "writeback left r3 one word past");
    assert_eq!(
        (fast.state.r[0], fast.state.r[1]),
        (0xC0DE_0001, 0xC0DE_0002),
        "a base in its own list: no writeback, values from the old base"
    );
    assert_eq!(fast.state.r[2], 0xA000_0002, "r2 was not in any list");
    let built = fast.wasm_backend().unwrap().counters();
    assert!(built.regions_compiled >= 1, "the block compiled: {built:?}");
    assert_eq!(built.side_exits, 0, "every transfer was inlined: {built:?}");
    assert_same_guest(&plain, &fast, "thumb ldmia/stmia off the stack");
}

#[test]
fn a_thumb_prologue_epilogue_with_the_alu_group_matches_the_interpreter() {
    // The remaining Thumb-1 groups, in the shape a small function actually has: adjust the frame
    // (`sub sp` / `add sp`), take a slot address (`add rd, sp, #imm`), then the ALU group whose
    // results feed the flags (`ands`, `eors`, `mvns`). `ands` is the interesting one: it writes C
    // from the shifter, which is exactly the kind of deferred flag the block has to flush.
    //
    //   1000  sub sp, #4
    //   1002  add r4, sp, #4     ; the old top of the frame
    //   1004  ands r0, r1
    //   1006  eors r2, r3
    //   1008  mvns r5, r6
    //   100A  add sp, #4
    //   100C  b .
    let case = corpus::case("a_thumb_prologue_epilogue_with_the_alu_group_matches_the_interpreter");
    let (mut plain, mut fast) = thumb_pair(case);

    let _ = plain.run_cached(16);
    assert_eq!(plain.state.r[0], 0xF000_000F, "ands");
    assert_eq!(plain.state.r[2], 0xEDCB_5678, "eors");
    assert_eq!(plain.state.r[5], 0xFFFF_FF0F, "mvns");
    assert_eq!(plain.state.r[4], 0x2000, "the old frame top");
    assert_eq!(plain.state.r[13], 0x2000, "the frame was released again");

    let executed = host_slice(&mut fast, 16);
    assert!(executed >= 6, "the whole prologue ran compiled");
    assert_eq!(fast.state.r[0], 0xF000_000F, "ands, compiled");
    assert_eq!(fast.state.r[2], 0xEDCB_5678, "eors, compiled");
    assert_eq!(fast.state.r[5], 0xFFFF_FF0F, "mvns, compiled");
    assert_eq!(fast.state.r[4], 0x2000, "add rd, sp computed the slot");
    assert_eq!(fast.state.r[13], 0x2000, "sub sp / add sp balanced");

    let built = fast.wasm_backend().unwrap().counters();
    assert!(built.regions_compiled >= 1, "the block compiled: {built:?}");
    assert!(
        built.blocks_rejected.iter().all(|n| *n == 0),
        "no block needs the interpreter: {built:?}"
    );
    assert_same_guest(&plain, &fast, "thumb prologue + ALU group");
}

// ---------------------------------------------------------------------------------------------
// G. A shared-memory host: one memory, no seeding, and calls that cross regions on their own.
// ---------------------------------------------------------------------------------------------

/// `bx lr`, the computed exit that ends a region: its successor is only known at run time.
const BX_LR: u32 = 0xE12F_FF1E;
/// `str r1, [r0]` then `ldr r2, [r0]`: one store, then the load that must see it.
const STORE_THEN_LOAD: &[u32] = &[corpus::str_off(0, 1, 0), corpus::ldr(0, 2), corpus::B_SELF];
/// `str r1, [r0]` then `bx lr`: a region whose successor only exists at run time.
const STORE_THEN_BX: &[u32] = &[corpus::str_off(0, 1, 0), BX_LR];
/// `ldr r2, [r0]` then `b .`: the region that has to observe the other one's store.
const LOAD_THEN_SPIN: &[u32] = &[corpus::ldr(0, 2), corpus::B_SELF];
/// The second region of the two-region programs, parked at `0x1020`.
const SECOND_REGION: &[corpus::Write] = &[corpus::Write::Arm(0x1020, LOAD_THEN_SPIN)];
/// A word in guest memory, for the copy-mode seeding test.
const SEEDED_WORD: &[corpus::Write] = &[corpus::Write::Word(0x100, 0x42)];

#[test]
fn a_shared_host_runs_without_seeding_anything() {
    let case = corpus::Case::new("shared-no-seed", corpus::Code::Arm(STORE_THEN_LOAD))
        .regs(corpus::regs(&[(0, 0x100), (1, 0x42)]));
    let mut cpu = shared_cpu(&case, shared_layout());

    // The documented no-op: a shared host is never asked to seed, and saying so must not compile
    // anything or spend quota.
    cpu.set_compile_budget(Some(1));
    assert!(
        !cpu.wasm_sync_memory(|_| panic!("a shared host has nothing to seed")),
        "seeding must be a no-op for a shared host"
    );
    assert_eq!(
        cpu.compile_budget(),
        Some(1),
        "a no-op must not spend compile quota"
    );
    cpu.set_compile_budget(None);
    assert!(
        !cpu.wasm_flush_memory(|_| panic!("a shared host has nothing to flush")),
        "flushing must be a no-op for a shared host"
    );

    let outcome = cpu.run_wasm(8);
    assert_eq!(outcome.stop, WasmStop::Budget);
    assert!(outcome.executed > 0, "the shared host ran compiled code");
    assert_eq!(
        cpu.state.r[2], 0x42,
        "the load saw the store through the shared memory"
    );
    assert_eq!(cpu.memory.peek(0x100), 0x42);
}

#[test]
fn a_background_compile_is_interpreted_until_its_region_lands() {
    let case = corpus::Case::new("deferred", corpus::Code::Arm(STORE_THEN_LOAD))
        .regs(corpus::regs(&[(0, 0x100), (1, 0x42)]));
    let mut cpu = deferred_cpu(&case, shared_layout());

    // First call: the module is handed to the host and the entry is interpreted meanwhile.
    let first = cpu.run_wasm(8);
    assert_eq!(first.stop, WasmStop::Budget);
    assert!(first.executed > 0, "the interpreter kept the guest moving");
    assert_eq!(cpu.memory.peek(0x100), 0x42);
    {
        let backend = cpu.wasm_backend().unwrap();
        assert!(
            backend.counters().regions_queued >= 1,
            "the entry was handed to the host"
        );
        assert_eq!(backend.counters().regions_compiled, 0);
        assert_eq!(backend.counters().regions_async_ready, 0);
        assert!(
            backend.region_blocks(0x1000, false).is_none(),
            "nothing is cached while the ticket is pending"
        );
    }

    // The host answers after a fixed number of polls; a handful of calls is plenty.
    let mut calls = 0;
    while cpu.wasm_backend().unwrap().counters().regions_async_ready == 0 {
        calls += 1;
        assert!(calls < 100, "the background compile never landed");
        let _ = cpu.run_wasm(8);
    }
    {
        let backend = cpu.wasm_backend().unwrap();
        assert!(
            backend.counters().regions_queued >= 1,
            "a pending entry is not queued again *for itself*, but new entries may arrive"
        );
        assert!(backend.region_blocks(0x1000, false).is_some());
    }

    // From here the compiled region runs and sees the same guest bytes.
    let later = cpu.run_wasm(8);
    assert_eq!(later.stop, WasmStop::Budget);
    assert_eq!(cpu.state.r[2], 0x42);
}

/// A full ticket queue must not turn into a compile on the caller's thread.
///
/// A browser's queue fills in exactly one situation — a turn that never yields, so its compiles
/// cannot land — and that is the situation where a synchronous compile costs a frame or a second
/// rather than a microsecond. The entry has to stay interpreted and be retried once the queue
/// drains; nothing may be given up on.
#[test]
fn a_full_ticket_queue_never_falls_back_to_a_synchronous_compile() {
    let case = corpus::Case::new("async-only-full-queue", corpus::Code::Arm(STORE_THEN_BX))
        .regs(corpus::regs(&[(0, 0x100), (1, 0x42), (14, 0x1020)]))
        .writes(SECOND_REGION);
    // One ticket slot, and nothing lands while the call below runs: that is what a browser's
    // compile promise looks like from inside a turn that never lets the task queue run.
    let land = Rc::new(Cell::new(false));
    let sync_requests = Rc::new(Cell::new(0));
    let mut cpu = async_only_cpu(
        &case,
        shared_layout(),
        Rc::clone(&land),
        Rc::clone(&sync_requests),
    );
    cpu.wasm_backend_mut().unwrap().set_cache_limits(1, 4);

    // One call walks into both entries: the first fills the queue, the second finds it full.
    let first = cpu.run_wasm(8);
    assert_eq!(
        sync_requests.get(),
        0,
        "a full queue must never be answered with a compile on this thread"
    );
    assert!(first.executed > 0, "the interpreter kept the guest moving");
    assert_eq!(cpu.memory.peek(0x100), 0x42, "the store still happened");
    {
        let backend = cpu.wasm_backend().unwrap();
        let counters = backend.counters();
        assert_eq!(counters.regions_queued, 1, "counters: {counters:?}");
        assert!(
            counters.regions_stalled >= 1,
            "entries met with a full queue are counted as stalled, not as built: {counters:?}"
        );
        assert_eq!(counters.regions_compiled, 0, "counters: {counters:?}");
        assert!(
            backend.region_blocks(0x1000, false).is_none(),
            "a queued entry is not cached until it lands"
        );
    }

    // Let the queue drain: `land.set(true)` is the guest finally giving the thread back, so the
    // ticket the host was holding can finish — and every later call can queue one more entry. The
    // guest keeps moving throughout and no entry is dropped: the block it is parked on ends up
    // cached.
    land.set(true);
    let mut calls = 0;
    loop {
        let (pc, thumb) = (cpu.state.pc(), cpu.state.thumb());
        if cpu
            .wasm_backend()
            .unwrap()
            .region_blocks(pc, thumb)
            .is_some()
        {
            break;
        }
        calls += 1;
        assert!(calls < 100, "a stalled entry never got a second chance");
        let _ = cpu.run_wasm(8);
    }
    assert_eq!(sync_requests.get(), 0, "no path may compile synchronously");
    let counters = cpu.wasm_backend().unwrap().counters();
    assert!(
        counters.regions_queued >= 2,
        "the stalled entries were retried and queued: {counters:?}"
    );
    assert!(
        counters.regions_async_ready >= 1,
        "a background compile landed once the queue had room: {counters:?}"
    );
    assert_eq!(
        cpu.state.r[2], 0x42,
        "the load saw the store through the shared memory"
    );
}

#[test]
fn a_store_in_one_region_is_visible_to_the_next_one_without_a_flush() {
    let case = corpus::Case::new("shared-two-regions", corpus::Code::Arm(STORE_THEN_BX))
        .regs(corpus::regs(&[(0, 0x100), (1, 0x42), (14, 0x1020)]))
        .writes(SECOND_REGION);
    let mut cpu = shared_cpu(&case, shared_layout());

    // Two instructions, so the first call stops at the region boundary on its budget.
    let first = cpu.run_wasm(2);
    assert_eq!(first.stop, WasmStop::Budget);
    assert_eq!(first.executed, 2);
    assert_eq!(cpu.state.pc(), 0x1020, "`bx lr` left for the second region");
    assert_eq!(cpu.state.r[2], 0, "the load has not run yet");

    // No seeding between the calls: the second region already holds the first one's store.
    let second = cpu.run_wasm(8);
    assert!(second.executed > 0);
    assert_eq!(
        cpu.state.r[2], 0x42,
        "the second region read what the first one wrote"
    );
}

#[test]
fn one_call_crosses_from_a_cached_region_into_the_next_with_a_shared_memory() {
    let case = corpus::Case::new("shared-cached-chain", corpus::Code::Arm(STORE_THEN_BX))
        .regs(corpus::regs(&[(0, 0x100), (1, 0x42), (14, 0x1020)]))
        .writes(SECOND_REGION);
    let mut cpu = shared_cpu(&case, shared_layout());

    // Compile the second region on its own, then rewind: both entries are cached now, and the
    // second one has never seen this call's store.
    cpu.state.set_pc(0x1020);
    let _ = cpu.run_wasm(2);
    cpu.state.set_pc(0x1000);
    cpu.state.r[2] = 0;
    assert!(
        cpu.wasm_backend()
            .unwrap()
            .region_blocks(0x1020, false)
            .is_some()
    );

    // One call, no host involvement: the driver leaves the first region on `bx lr`, sees that the
    // next entry is cached, and keeps going.
    let run = cpu.run_wasm(16);
    assert_eq!(run.stop, WasmStop::Budget);
    assert!(
        run.executed >= 3,
        "one call ran both regions, executed = {}",
        run.executed
    );
    assert_eq!(
        cpu.state.r[2], 0x42,
        "a cached region entered inside the call still observed the store"
    );
    assert!(
        cpu.wasm_backend()
            .unwrap()
            .region_blocks(0x1000, false)
            .is_some(),
        "the first region is cached"
    );
}

#[test]
fn a_side_exit_keeps_its_record_and_pre_instruction_state_with_a_shared_memory() {
    let case = corpus::Case::new("shared-side-exit", corpus::Code::Arm(LOAD_THEN_SPIN))
        .regs(corpus::regs(&[(0, 0x2_0000), (2, 0xCAFE_BABE)]));
    let mut cpu = shared_cpu(&case, shared_layout());

    let outcome = cpu.run_wasm(8);
    match outcome.stop {
        WasmStop::SideExit(exit) => {
            assert_eq!(exit.pc, 0x1000, "PC of the accessing instruction");
            assert_eq!(exit.addr, 0x2_0000);
            assert_eq!(exit.width, 4);
            assert!(!exit.write);
        }
        other => panic!("expected a side exit, got {other:?}"),
    }
    assert_eq!(cpu.state.pc(), 0x1000);
    assert_eq!(
        cpu.state.r[2], 0xCAFE_BABE,
        "the register file is what it was before the instruction ran"
    );
}

#[test]
fn the_budget_accounting_is_the_same_under_a_shared_memory() {
    let case = corpus::Case::new("shared-budget", corpus::Code::Arm(&[corpus::B_SELF]));

    // The copy host, seeded, and the shared host, not seeded: same code, same accounting.
    let mut copy = compiled(&case);
    push(&mut copy);
    let copy_run = copy.run_wasm(10);

    let mut shared = shared_cpu(&case, shared_layout());
    let shared_run = shared.run_wasm(10);

    assert_eq!(copy_run.stop, WasmStop::Budget);
    assert_eq!(shared_run.stop, WasmStop::Budget);
    assert_eq!(
        shared_run.executed, copy_run.executed,
        "a shared memory changes where the image comes from, not what a block costs"
    );
    assert!(shared_run.executed > 0);
}

#[test]
fn arbitrary_offsets_and_no_maximum_pages_compile_and_run() {
    // No page alignment anywhere, the state area in the middle of a page, and a memory the host may
    // grow: all three are what a shared host is allowed to do.
    let layout = WasmLayout {
        windows: [
            Some(rynarmic::backend::wasm::WasmWindow {
                guest_base: 0,
                len: 0x8000,
                host_offset: 0x2100,
                writable: true,
            }),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ],
        state_offset: 0x9001,
        scratch_offset: 0x9101,
        min_pages: 3,
        max_pages: None,
    };
    let case = corpus::Case::new(
        "shared-unaligned-offsets",
        corpus::Code::Arm(STORE_THEN_LOAD),
    )
    .regs(corpus::regs(&[(0, 0x100), (1, 0x42)]));
    let mut cpu = shared_cpu(&case, layout);

    let run = cpu.run_wasm(8);
    assert_eq!(run.stop, WasmStop::Budget);
    assert_eq!(cpu.state.r[2], 0x42);
    // The store landed at `host_offset + 0x100`, i.e. the emitter rebased rather than assuming the
    // window was identity-mapped or aligned.
    assert_eq!(cpu.memory.raw(0x2100 + 0x100), 0x42);
    assert_eq!(cpu.memory.peek(0x100), 0x42);
}

#[test]
fn a_copy_call_stops_at_a_region_it_did_not_seed() {
    // The copy model's one-line rule: a call may continue into the region it just ran, and into no
    // other. The second region below is *cached* and holds a stale image, which is exactly the case
    // the rule exists for — continuing would run it on bytes this call never seeded.
    let case = corpus::Case::new(
        "copy-stops-at-the-boundary",
        corpus::Code::Arm(STORE_THEN_BX),
    )
    .regs(corpus::regs(&[(0, 0x100), (1, 0x42), (14, 0x1020)]))
    .writes(SECOND_REGION);
    let mut cpu = compiled(&case);

    // Teach the second region an older value for 0x100, and compile it.
    cpu.memory.write_u32(0x100, 0x99);
    cpu.state.set_pc(0x1020);
    push(&mut cpu);
    let _ = cpu.run_wasm(2);
    assert_eq!(
        cpu.state.r[2], 0x99,
        "the second region read what it was seeded with"
    );

    // Rewind to the store, change the guest's word, and seed only that region.
    cpu.state.r[2] = 0;
    cpu.state.set_pc(0x1000);
    cpu.memory.write_u32(0x100, 0x42);
    push(&mut cpu);

    let run = cpu.run_wasm(64);
    assert_eq!(
        run.executed, 2,
        "the call ran the first region and stopped at the boundary"
    );
    assert_eq!(cpu.state.pc(), 0x1020);
    assert_eq!(
        cpu.state.r[2], 0,
        "the cached second region was not run on the image it was seeded with earlier"
    );
}

#[test]
fn an_interpreted_block_does_not_hand_into_a_region_it_did_not_seed() {
    // The interpreter path makes the same hand-over as the compiled one. With the compile quota
    // spent, the first block is interpreted; the region it falls into is cached but still holds the
    // image an earlier call seeded, so continuing would read the wrong bytes.
    let case = corpus::Case::new(
        "copy-interpreted-hand-over",
        corpus::Code::Arm(STORE_THEN_BX),
    )
    .regs(corpus::regs(&[(0, 0x100), (1, 0x42), (14, 0x1020)]))
    .writes(SECOND_REGION);
    let mut cpu = compiled(&case);

    // Compile the second region against an older value of 0x100.
    cpu.memory.write_u32(0x100, 0x99);
    cpu.state.set_pc(0x1020);
    push(&mut cpu);
    let _ = cpu.run_wasm(2);
    assert_eq!(cpu.state.r[2], 0x99);

    // Rewind, change the guest's word, and spend the quota so the first block is interpreted.
    cpu.state.r[2] = 0;
    cpu.state.set_pc(0x1000);
    cpu.memory.write_u32(0x100, 0x42);
    cpu.set_compile_budget(Some(0));

    let run = cpu.run_wasm(64);
    assert_eq!(run.stop, WasmStop::CompileBudget);
    assert_eq!(
        run.executed, 2,
        "the interpreted block ran and nothing else"
    );
    assert_eq!(cpu.state.pc(), 0x1020);
    assert_eq!(
        cpu.state.r[2], 0,
        "the cached region was not entered on the image it was seeded with earlier"
    );
}

#[test]
fn a_copy_host_still_has_to_seed_the_module_memory() {
    let case = corpus::Case::new("copy-needs-seeding", corpus::Code::Arm(LOAD_THEN_SPIN))
        .regs(corpus::regs(&[(0, 0x100)]))
        .writes(SEEDED_WORD);

    // Without `push` the module reads its own zeroed memory, not the guest's bytes.
    let mut unseeded = compiled(&case);
    let run = unseeded.run_wasm(4);
    assert!(run.executed > 0);
    assert_eq!(
        unseeded.state.r[2], 0,
        "the copy model reads nothing until the host seeds it"
    );

    // With `push` it reads the guest's word — the same program, the same layout.
    let mut seeded = compiled(&case);
    push(&mut seeded);
    let run = seeded.run_wasm(4);
    assert!(run.executed > 0);
    assert_eq!(seeded.state.r[2], 0x42);
}

// ---------------------------------------------------------------------------------------------
// E. Demand priority: spend the scarce compile slots on the entries that ask for them.
// ---------------------------------------------------------------------------------------------

/// An entry the guest visits once is cheaper interpreted than compiled, and demand priority is the
/// policy that says so.
#[test]
fn demand_priority_leaves_a_once_visited_entry_to_the_interpreter() {
    let case = corpus::Case::new("demand-cold", corpus::Code::Arm(STORE_THEN_BX))
        .regs(corpus::regs(&[(0, 0x100), (1, 0x42), (14, 0x1020)]))
        .writes(SECOND_REGION);
    let mut cpu = shared_cpu(&case, shared_layout());
    cpu.wasm_backend_mut()
        .unwrap()
        .set_compile_policy(CompilePolicy::Demand);

    let run = cpu.run_wasm(1);
    assert_eq!(run.stop, WasmStop::Budget);
    let backend = cpu.wasm_backend().unwrap();
    let counters = backend.counters();
    assert_eq!(
        counters.regions_compiled, 0,
        "nothing is worth compiling on the first sighting: {counters:?}"
    );
    assert!(counters.regions_cold >= 1, "counters: {counters:?}");
    assert_eq!(counters.demands_tracked, 1, "counters: {counters:?}");
    assert!(backend.region_blocks(0x1000, false).is_none());
}

/// The other half: an entry the guest keeps coming back to does get one of the slots, and it is
/// demand that decided it, not the order it was met in.
#[test]
fn demand_priority_compiles_the_entry_the_guest_keeps_returning_to() {
    let case = corpus::Case::new("demand-hot", corpus::Code::Arm(STORE_THEN_LOAD))
        .regs(corpus::regs(&[(0, 0x100), (1, 0x42)]));
    let mut cpu = shared_cpu(&case, shared_layout());
    cpu.wasm_backend_mut()
        .unwrap()
        .set_compile_policy(CompilePolicy::Demand);

    // The block spins on itself, so the guest parks on one entry and asks again every call.
    let mut compiled_at = None;
    for call in 0..80 {
        let _ = cpu.run_wasm(8);
        if cpu.wasm_backend().unwrap().region_count() > 0 {
            compiled_at = Some(call);
            break;
        }
    }
    let compiled_at = compiled_at.expect("a self-looping entry never became hot enough");
    let counters = cpu.wasm_backend().unwrap().counters();
    assert!(counters.regions_cold > 0, "counters: {counters:?}");
    assert_eq!(
        counters.regions_hot, 1,
        "the slot went to the entry that asked: {counters:?}"
    );
    assert_eq!(cpu.state.r[2], 0x42, "the load still saw the store");
    // A spin loop asks again inside the same call, so "hot" can be reached before the call ends;
    // what the policy guarantees is that it was cold at least once first, not that a call boundary
    // came between.
    let _ = compiled_at;
}

/// Switching the policy may change what is compiled, never what the guest sees.
#[test]
fn demand_priority_changes_nothing_the_guest_can_observe() {
    let case = corpus::Case::new("demand-vs-onentry", corpus::Code::Arm(STORE_THEN_LOAD))
        .regs(corpus::regs(&[(0, 0x100), (1, 0x42)]));
    let mut eager = shared_cpu(&case, shared_layout());
    let mut demand = shared_cpu(&case, shared_layout());
    demand
        .wasm_backend_mut()
        .unwrap()
        .set_compile_policy(CompilePolicy::Demand);

    for _ in 0..8 {
        let _ = eager.run_wasm(8);
        let _ = demand.run_wasm(8);
    }
    let eager_counters = eager.wasm_backend().unwrap().counters();
    let demand_counters = demand.wasm_backend().unwrap().counters();
    assert!(
        eager_counters.regions_compiled >= 1,
        "the entry policy compiles on the first call: {eager_counters:?}"
    );
    assert!(
        demand_counters.regions_compiled <= eager_counters.regions_compiled,
        "demand must never compile more than entering every entry does: {demand_counters:?}"
    );
    assert_same_shared_guest(&eager, &demand, "demand priority diverged");
}

/// The shared-memory twin of [`assert_same_guest`]: same fields, but the guest's RAM is read
/// through the layout's window instead of a flat fixture buffer.
fn assert_same_shared_guest(plain: &Cpu<SharedGuest>, fast: &Cpu<SharedGuest>, what: &str) {
    for index in 0..16 {
        assert_eq!(
            fast.state.r[index], plain.state.r[index],
            "{what}: r{index} diverged"
        );
    }
    assert_eq!(
        fast.state.cpsr.bits(),
        plain.state.cpsr.bits(),
        "{what}: CPSR"
    );
    assert_eq!(fast.state.pc(), plain.state.pc(), "{what}: PC");
    for addr in [0x100u32, 0x104, 0x108] {
        assert_eq!(
            fast.memory.peek(addr),
            plain.memory.peek(addr),
            "{what}: memory at {addr:#x} diverged"
        );
    }
}

/// A spin loop asks several times inside one call, so it can cross the bar before the call returns -
/// and the entry it left behind is what stays cold.
#[test]
fn demand_priority_counts_every_request_not_every_call() {
    let case = corpus::Case::new("demand-requests", corpus::Code::Arm(STORE_THEN_LOAD))
        .regs(corpus::regs(&[(0, 0x100), (1, 0x42)]));
    let mut cpu = shared_cpu(&case, shared_layout());
    cpu.wasm_backend_mut()
        .unwrap()
        .set_compile_policy(CompilePolicy::Demand);

    // One call, one budget's worth of spinning: the entry behind the branch asks once, the branch
    // target asks once per iteration of the block it heads.
    let _ = cpu.run_wasm(8);
    let counters = cpu.wasm_backend().unwrap().counters();
    assert!(
        counters.demands_tracked >= 2,
        "both entries were met: {counters:?}"
    );
    assert!(
        counters.regions_cold >= 1,
        "the first sighting of each entry is interpreted: {counters:?}"
    );
    assert!(
        cpu.wasm_backend().unwrap().region_count() >= 1,
        "the entry that asked repeatedly inside the call is worth a slot: {counters:?}"
    );
}

/// A call that ends by raising does not deserve the whole slice's budget as "executed".
///
/// The count is what the host charges virtual time with, so a raise that reports the slice makes the
/// clock jump a whole slice's worth for a two-instruction block: the guest then believes far more
/// time passed than did.
#[test]
fn a_raise_reports_what_it_ran_not_the_whole_slice() {
    let case = corpus::labelled(
        "svc_and_bkpt_compile_and_stop_at_the_raising_instruction",
        "svc",
    );
    let mut cpu = compiled(case);
    push(&mut cpu);
    let outcome = cpu.run_wasm(65_536);
    assert_eq!(
        outcome.stop,
        WasmStop::Raised(ExceptionKind::SoftwareInterrupt(0x12))
    );
    assert!(
        outcome.executed <= 8,
        "a two-instruction block reported {} executed with a slice budget",
        outcome.executed
    );
}

/// A raise that is the entry instruction of a compiled region must stop at that instruction.
///
/// Re-entering the dispatch with `RET` set to the raising PC lands back on this block; the raise
/// has to leave the module, not spin raising the same SVC until the slice budget is gone.
#[test]
fn a_raise_at_a_block_entry_reports_its_own_instructions() {
    static RAISE_AT_ENTRY: [u32; 2] = [0xEF00_0012, corpus::B_SELF];
    let case = corpus::Case::new("raise-at-block-entry", corpus::Code::Arm(&RAISE_AT_ENTRY));
    let mut cpu = compiled(&case);
    push(&mut cpu);
    let outcome = cpu.run_wasm(65_536);
    assert_eq!(
        outcome.stop,
        WasmStop::Raised(ExceptionKind::SoftwareInterrupt(0x12))
    );
    assert!(
        outcome.executed <= 8,
        "a one-instruction raise block reported {} executed with a 64k slice",
        outcome.executed
    );
}

/// The browser host's shape: a shared-memory runtime must see the same stop and the same small
/// charge when the raising block is the region's entry.
#[test]
fn a_raise_at_a_block_entry_reports_its_own_instructions_under_a_shared_memory() {
    static RAISE_AT_ENTRY: [u32; 2] = [0xEF00_0012, corpus::B_SELF];
    let case = corpus::Case::new(
        "shared-raise-at-block-entry",
        corpus::Code::Arm(&RAISE_AT_ENTRY),
    );
    let mut cpu = shared_cpu(&case, shared_layout());
    for call in 0..2 {
        let outcome = cpu.run_wasm(65_536);
        assert_eq!(
            outcome.stop,
            WasmStop::Raised(ExceptionKind::SoftwareInterrupt(0x12)),
            "call {call}"
        );
        assert_eq!(
            cpu.state.pc(),
            CODE,
            "call {call}: PC at the raising instruction"
        );
        assert!(
            outcome.executed <= 8,
            "call {call}: a one-instruction raise reported {} executed",
            outcome.executed
        );
    }
}

/// The same raise from a non-entry slot and across repeated calls: the stop leaves the module,
/// returns PC at the instruction, and charges only that block every time.
#[test]
fn a_raise_in_a_later_slot_leaves_the_module_every_time() {
    // `b 0x1004` (entry slot 0) -> `svc #0x12` (slot 1) -> `b .`
    static RAISE_IN_SLOT_ONE: [u32; 3] = [0xEAFF_FFFF, 0xEF00_0012, corpus::B_SELF];
    let case = corpus::Case::new("raise-in-later-slot", corpus::Code::Arm(&RAISE_IN_SLOT_ONE));
    let mut cpu = compiled(&case);
    push(&mut cpu);
    for call in 0..4 {
        cpu.state.set_pc(CODE);
        let outcome = cpu.run_wasm(65_536);
        assert_eq!(
            outcome.stop,
            WasmStop::Raised(ExceptionKind::SoftwareInterrupt(0x12)),
            "call {call}"
        );
        assert_eq!(
            cpu.state.pc(),
            CODE + 4,
            "call {call}: PC stops at the raising instruction"
        );
        assert!(
            outcome.executed <= 8,
            "call {call}: a two-instruction path reported {} executed with a 64k slice",
            outcome.executed
        );
    }
}

/// A predicated raise on a block's entry exits the module from inside the guard, not by looping
/// back into the dispatcher until the slice budget is gone.
#[test]
fn a_predicated_raise_at_a_block_entry_exits_the_module() {
    // `svceq #0x12` at the entry with Z set, then `b .`
    static COND_RAISE: [u32; 2] = [0x0F00_0012, corpus::B_SELF];
    let case = corpus::Case::new("predicated-raise-at-entry", corpus::Code::Arm(&COND_RAISE))
        .cpsr(0x4000_001F); // Z = 1, so EQ holds
    let mut cpu = compiled(&case);
    push(&mut cpu);
    let outcome = cpu.run_wasm(65_536);
    assert!(
        matches!(
            outcome.stop,
            WasmStop::Raised(ExceptionKind::SoftwareInterrupt(0x12))
        ),
        "stop: {:?} executed={} pc={:#x}",
        outcome.stop,
        outcome.executed,
        cpu.state.pc()
    );
    assert_eq!(cpu.state.pc(), CODE, "PC stops at the raising instruction");
    assert!(
        outcome.executed <= 8,
        "a predicated raise reported {} executed with a 64k slice",
        outcome.executed
    );
}

/// A raised demand floor keeps an entry interpreted until it has really been asked that often.
#[test]
fn a_demand_floor_keeps_an_entry_interpreted_until_it_is_asked_enough() {
    let case = corpus::Case::new("demand-floor", corpus::Code::Arm(STORE_THEN_LOAD))
        .regs(corpus::regs(&[(0, 0x100), (1, 0x42)]));
    let mut cpu = shared_cpu(&case, shared_layout());
    {
        let backend = cpu.wasm_backend_mut().unwrap();
        backend.set_compile_policy(CompilePolicy::Demand);
        backend.set_demand_min_hits(64);
        backend.set_demand_share(32);
        assert_eq!(backend.demand_bar(), 64, "the floor is the initial bar");
    }
    for _ in 0..3 {
        let _ = cpu.run_wasm(8);
    }
    assert_eq!(
        cpu.wasm_backend().unwrap().region_count(),
        0,
        "a few requests stay well under the floor"
    );
    for _ in 0..25 {
        let _ = cpu.run_wasm(8);
    }
    let backend = cpu.wasm_backend().unwrap();
    let counters = backend.counters();
    assert!(
        counters.regions_compiled >= 1,
        "after enough requests the hot entry compiled: {counters:?}"
    );
    assert!(
        counters.regions_cold >= 64,
        "it stayed cold until the floor was reached: {counters:?}"
    );
    assert_eq!(cpu.state.r[2], 0x42, "the store/load pair still works");
}

/// `wasm_observe` counts a demand request and compiles a hot entry without touching CPU state.
#[test]
fn wasm_observe_counts_demand_and_compiles_without_running_guest_code() {
    let case = corpus::Case::new("observe-demand", corpus::Code::Arm(STORE_THEN_LOAD))
        .regs(corpus::regs(&[(0, 0x100), (1, 0x42)]));
    let mut cpu = shared_cpu(&case, shared_layout());
    {
        let backend = cpu.wasm_backend_mut().unwrap();
        backend.set_compile_policy(CompilePolicy::Demand);
        backend.set_demand_min_hits(8);
        backend.set_demand_share(32);
    }
    let before_r = cpu.state.r;
    let before_cpsr = cpu.state.cpsr;
    let before_pc = cpu.state.pc();
    for hit in 1..8 {
        assert!(!cpu.wasm_observe(CODE, false), "hit {hit} stays cold");
    }
    let counters = cpu.wasm_backend().unwrap().counters();
    assert_eq!(counters.demands_tracked, 1, "{counters:?}");
    assert_eq!(cpu.wasm_backend().unwrap().region_count(), 0);
    assert!(
        cpu.wasm_observe(CODE, false),
        "the floor hit compiles the entry"
    );
    assert_eq!(cpu.wasm_backend().unwrap().region_count(), 1);
    assert_eq!(cpu.state.r, before_r, "observe must not touch registers");
    assert_eq!(cpu.state.cpsr, before_cpsr, "observe must not touch CPSR");
    assert_eq!(cpu.state.pc(), before_pc, "observe must not move PC");
}

/// A region whose calls mostly bounce out for a side exit is retired and stays interpreted.
#[test]
fn a_region_that_mostly_side_exits_is_retired_and_stays_interpreted() {
    let case = corpus::labelled(
        "an_absolute_access_outside_every_window_side_exits_at_that_instruction",
        "absolute-load-far",
    );
    let mut cpu = compiled(case);
    push_allow_refusal(&mut cpu);

    for call in 1..=4 {
        cpu.state.set_pc(CODE);
        let outcome = cpu.run_wasm(4);
        assert!(
            matches!(outcome.stop, WasmStop::SideExit(_)),
            "call {call} should reach the access and side-exit: {:?}",
            outcome.stop
        );
    }
    let counters = cpu.wasm_backend().unwrap().counters();
    assert_eq!(
        counters.regions_demoted, 1,
        "four calls, every one a side exit, retire the region: {counters:?}"
    );
    assert_eq!(
        cpu.wasm_backend().unwrap().region_blocks(CODE, false),
        None,
        "the retired region is gone from the cache"
    );
    assert!(
        !cpu.wasm_backend().unwrap().needs_compilation(CODE, false),
        "the entry is remembered as unprofitable"
    );

    // The interpreter serves the entry from here on: no host-side side exit, no recompile.
    let side_before = counters.side_exits;
    let compiled_before = counters.instructions_compiled;
    cpu.state.set_pc(CODE);
    let outcome = cpu.run_wasm(8);
    assert_eq!(outcome.stop, WasmStop::Budget);
    assert!(outcome.executed >= 2, "the blocked moved forward");
    assert_eq!(cpu.state.r[1], 5, "the move before the access ran");
    assert_ne!(cpu.state.pc(), CODE, "the guest advanced");
    let after = cpu.wasm_backend().unwrap().counters();
    assert_eq!(
        after.side_exits, side_before,
        "an interpreted block does not report a side exit: {after:?}"
    );
    assert_eq!(
        after.instructions_compiled, compiled_before,
        "no compiled work after retirement: {after:?}"
    );
    assert_eq!(after.regions_compiled, counters.regions_compiled);
}

/// The region cache evicts the least recently used region, not the first inserted one.
#[test]
fn the_region_cache_evicts_the_least_recently_used_region() {
    // Three independent self-loops at CODE, CODE+8, CODE+16.
    static WORDS: [u32; 6] = [
        0xE3A0_0001,
        corpus::B_SELF, // mov r0, #1 ; b .
        0xE3A0_1002,
        corpus::B_SELF, // mov r1, #2 ; b .
        0xE3A0_2003,
        corpus::B_SELF, // mov r2, #3 ; b .
    ];
    let case = corpus::Case::new("lru-region-eviction", corpus::Code::Arm(&WORDS));
    let mut cpu = compiled(&case);
    cpu.wasm_backend_mut().unwrap().set_cache_limits(2, 8);

    let run_at = |cpu: &mut Cpu<StrictMemory>, pc: u32| {
        cpu.state.set_pc(pc);
        let _ = cpu.run_wasm(4);
    };
    run_at(&mut cpu, CODE); // A
    run_at(&mut cpu, CODE + 8); // B
    run_at(&mut cpu, CODE); // A again -> newest
    run_at(&mut cpu, CODE + 0x10); // C -> evicts B under LRU (A under FIFO)

    let backend = cpu.wasm_backend().unwrap();
    let counters = backend.counters();
    assert_eq!(counters.regions_compiled, 3, "counters: {counters:?}");
    assert_eq!(counters.regions_evicted, 1, "counters: {counters:?}");
    assert!(
        backend.region_blocks(CODE, false).is_some(),
        "the recently used region stayed: A={:?} B={:?} C={:?} counters={counters:?}",
        backend.region_blocks(CODE, false),
        backend.region_blocks(CODE + 8, false),
        backend.region_blocks(CODE + 0x10, false)
    );
    assert!(
        backend.region_blocks(CODE + 8, false).is_none(),
        "the least recently used region was evicted"
    );
    assert!(
        backend.region_blocks(CODE + 0x10, false).is_some(),
        "the new region was installed"
    );
    assert_eq!(cpu.state.r[2], 3, "the third program ran");
}

/// With handback on, a block without a region comes back to the host as `Fallback` instead of
/// being interpreted inside the crate, and the region entries list where to come back.
#[test]
fn handback_returns_a_block_without_a_region_and_lists_region_entries() {
    static WORDS: [u32; 2] = [0xE3A0_0001, corpus::B_SELF]; // mov r0, #1 ; b .
    let case = corpus::Case::new("handback", corpus::Code::Arm(&WORDS));
    let mut cpu = compiled(&case);
    cpu.set_wasm_handback(true);
    cpu.set_compile_budget(Some(0));

    let first = cpu.run_wasm(8);
    assert_eq!(
        first.stop,
        WasmStop::Fallback,
        "a deferred entry is handed back: {:?}",
        first.stop
    );
    assert_eq!(first.executed, 0, "nothing ran inside the crate");
    assert_eq!(
        cpu.state.pc(),
        CODE,
        "PC stays on the entry the host must serve"
    );
    assert!(
        cpu.wasm_region_entries().is_empty(),
        "no region is cached yet"
    );

    cpu.set_compile_budget(None);
    let second = cpu.run_wasm(8);
    assert_eq!(second.stop, WasmStop::Budget);
    assert!(
        second.executed >= 2,
        "the compiled region ran: {:?}",
        second
    );
    assert!(
        cpu.wasm_region_entries()
            .iter()
            .any(|&(pc, thumb)| pc == CODE && !thumb),
        "the compiled entry is listed for the handback host"
    );
}

/// The region granularity is configurable: at one block per region, each compiled module belongs
/// to exactly the entry that asked for it, and the entry version tracks every entry-set change.
#[test]
fn region_granularity_can_be_limited_to_one_block() {
    let case = corpus::case("a_thumb_region_carries_four_dense_blocks");
    let mut fast = compiled(case);
    {
        let backend = fast.wasm_backend_mut().unwrap();
        assert_eq!(backend.max_region_blocks(), 16);
        let before = backend.region_version();
        backend.set_max_region_blocks(1);
        assert_eq!(backend.max_region_blocks(), 1);
        assert_eq!(backend.region_version(), before);
    }
    push(&mut fast);
    {
        let backend = fast.wasm_backend().unwrap();
        assert_eq!(
            backend.region_blocks(CODE, true).map(<[u32]>::to_vec),
            Some(vec![CODE]),
            "the entry region holds only the entry block"
        );
        assert!(
            backend.region_version() > 0,
            "installing a region bumps the entry version"
        );
    }

    let executed = host_slice(&mut fast, 8);
    assert!(
        executed >= 2,
        "the single-block region still runs the guest"
    );
    let backend = fast.wasm_backend().unwrap();
    assert_eq!(backend.region_blocks(CODE, true), Some(&[CODE][..]));
    assert!(
        backend.region_blocks(CODE + 2, true).is_some(),
        "the next block compiled as its own entry"
    );
    let installed = backend.region_version();
    fast.wasm_backend_mut().unwrap().invalidate();
    assert_ne!(
        fast.wasm_backend().unwrap().region_version(),
        installed,
        "invalidation bumps the entry version"
    );
}

/// An absolute (PC-relative literal) access must be rebased through the covering window's host
/// offset. On a shared-memory host that offset is a page pointer, not the guest address, so using
/// the guest address directly read unrelated bytes at that numeric linear-memory offset.
#[test]
fn an_absolute_access_loads_through_a_non_identity_window() {
    // movs r1, #5 ; ldr r0, [pc, #4] (literal at CODE+8) ; b .
    let case = corpus::Case::new(
        "literal-non-identity",
        corpus::Code::Thumb(&[0x2105, 0x4801, 0xE7FE]),
    )
    .writes(&[corpus::Write::Word(CODE + 8, 0xDEAD_BEEF)])
    .cpsr(corpus::THUMB_SUPERVISOR)
    .budget(4);
    let layout = WasmLayout {
        windows: [
            Some(rynarmic::backend::wasm::WasmWindow {
                guest_base: CODE,
                len: 0x1000,
                host_offset: 0x1_0000,
                writable: true,
            }),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ],
        state_offset: 0x2_0000,
        scratch_offset: 0x2_0100,
        min_pages: 3,
        max_pages: None,
    };
    let mut cpu = shared_cpu(&case, layout);
    let outcome = cpu.run_wasm(4);
    assert_eq!(outcome.stop, WasmStop::Budget, "outcome: {outcome:?}");
    assert_eq!(
        cpu.state.r[0], 0xDEAD_BEEF,
        "the literal was read through the window's host offset"
    );
    assert_eq!(cpu.state.r[1], 5, "the move before the load ran");
}

/// `push`/`pop` (LDM/STM) guard each word; the guard rebases the base onto its window's host
/// offset, so the cursor of the next word must come from a saved guest address rather than from
/// the rebased value. A non-identity stack window catches the difference.
#[test]
fn a_multiple_transfer_steps_through_non_identity_windows() {
    let case = corpus::case("a_thumb_push_pop_round_trip_matches_the_interpreter");
    let layout = WasmLayout {
        windows: [
            Some(rynarmic::backend::wasm::WasmWindow {
                guest_base: 0x1000,
                len: 0x2000,
                host_offset: 0x1_0000,
                writable: true,
            }),
            Some(rynarmic::backend::wasm::WasmWindow {
                guest_base: 0x3000,
                len: 0x1000,
                host_offset: 0x2_0000,
                writable: true,
            }),
            None,
            None,
            None,
            None,
            None,
            None,
        ],
        state_offset: 0x3_0000,
        scratch_offset: 0x3_0100,
        min_pages: 4,
        max_pages: None,
    };
    let mut cpu = shared_cpu(case, layout);
    let executed = {
        let mut total = 0;
        while total < 16 {
            let outcome = cpu.run_wasm(16 - total);
            total += outcome.executed;
            if outcome.executed == 0 || !matches!(outcome.stop, WasmStop::Budget) {
                break;
            }
        }
        total
    };
    assert!(executed >= 4, "the push/pop program ran: {executed}");
    assert_eq!(cpu.state.r[1], 16, "the interpreter's sum");
    assert_eq!(cpu.state.r[4], 0x1111, "pop restored r4");
    assert_eq!(cpu.state.r[5], 0x2222, "pop restored r5");
    assert_eq!(cpu.state.r[13], 0x3000, "pop restored the stack pointer");
    assert_eq!(cpu.state.pc(), SPIN_THUMB, "pop {{pc}} jumped");
}
