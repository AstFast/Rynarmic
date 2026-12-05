//! Build script: compiles `tests/support/prog/` into a bare-metal binary with an ARM cross toolchain.
//!
//! It does one thing: produce real ARM machine code so that the "real workload" benchmark does not run hand-assembled encodings.
//! A missing toolchain is **not an error**: a stub with `AVAILABLE = false` is written instead, so CI or a fresh clone
//! can still run `cargo test` without one and the affected cases skip themselves.
//!
//! Lookup order: the `RYNARMIC_ARM_GCC` environment variable, then
//! `arm-none-eabi-gcc` on PATH.
//!
//! The toolchain is not a build dependency: it only produces a real ARM workload
//! sample for performance measurements. A plain clone builds and tests without it.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=tests/support/prog/bench.c");
    setup_unicorn();
    println!("cargo:rerun-if-changed=tests/support/prog/start.s");
    println!("cargo:rerun-if-changed=tests/support/prog/link.ld");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=RYNARMIC_ARM_GCC");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let dest = out_dir.join("compiled_bench.rs");

    match find_toolchain().and_then(|tool| build(&tool, &out_dir)) {
        Some(artifact) => {
            fs::write(&dest, artifact).expect("write the compiled artifact");
        }
        None => {
            println!(
                "cargo:warning=no ARM cross toolchain found; real-workload cases will be skipped (set RYNARMIC_ARM_GCC to point at one)"
            );
            fs::write(
                &dest,
                "pub const AVAILABLE: bool = false;\npub const BASE: u32 = 0x1000;\npub const ENTRY: u32 = 0;\npub const DIV_HELPER: u32 = 0;\npub const KERNEL_ENTRIES: &[(&str, u32)] = &[];\npub static BLOB: &[u8] = &[];\n",
            )
            .expect("write the stub file");
        }
    }
}

/// The toolchain's `bin` directory (holding gcc, nm and objcopy).
fn find_toolchain() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("RYNARMIC_ARM_GCC") {
        let path = PathBuf::from(explicit);
        return Some(path.parent()?.to_path_buf());
    }

    // No directory discovery: the toolchain only generates a performance sample,
    // so a checkout never needs one sitting next to the sources. Store it
    // wherever convenient and point RYNARMIC_ARM_GCC at the compiler, or put it
    // on PATH.
    let path_var = env::var_os("PATH")?;
    env::split_paths(&path_var).find(|dir| has_tool(dir, "arm-none-eabi-gcc"))
}

fn has_tool(dir: &Path, stem: &str) -> bool {
    dir.join(format!("{stem}.exe")).is_file() || dir.join(stem).is_file()
}

fn tool(bin: &Path, stem: &str) -> PathBuf {
    let exe = bin.join(format!("{stem}.exe"));
    if exe.is_file() { exe } else { bin.join(stem) }
}

/// Compile, read the symbol table, extract the binary, and return the Rust source to write into OUT_DIR.
fn build(bin: &Path, out_dir: &Path) -> Option<String> {
    let progs = PathBuf::from(env::var("CARGO_MANIFEST_DIR").ok()?)
        .join("tests")
        .join("support")
        .join("prog");
    let elf = out_dir.join("bench.elf");
    let raw = out_dir.join("bench.bin");

    let status = Command::new(tool(bin, "arm-none-eabi-gcc"))
        .current_dir(&progs)
        .args([
            "-mcpu=arm926ej-s",
            "-marm",
            "-O2",
            "-nostdlib",
            "-ffreestanding",
            "-fno-builtin",
            // Keep switch targets statically enumerable by the wasm exporter.
            "-fno-jump-tables",
            "-Wall",
            "-T",
            "link.ld",
            "start.s",
            "bench.c",
            "-lgcc",
            "-o",
        ])
        .arg(&elf)
        .status()
        .ok()?;
    if !status.success() {
        return None;
    }

    // Take the entry address from the symbol table rather than assuming `_start` sits at 0x1000.
    // An nm line is "address type name", for instance `00001000 T _start`.
    let nm = Command::new(tool(bin, "arm-none-eabi-nm"))
        .arg(&elf)
        .output()
        .ok()?;
    let symbols = String::from_utf8_lossy(&nm.stdout);
    let symbol_addr = |wanted: &str| {
        symbols.lines().find_map(|line| {
            let mut fields = line.split_whitespace();
            let addr = fields.next()?;
            let _kind = fields.next()?;
            let name = fields.next()?;
            (name == wanted)
                .then(|| u32::from_str_radix(addr, 16).ok())
                .flatten()
        })
    };
    let entry = symbol_addr("_start")?;
    let div_helper = symbol_addr("__aeabi_uidiv")?;
    let kernels = [
        ("div", "kern_div"),
        ("copy", "kern_copy"),
        ("call", "kern_call"),
        ("mix", "kern_mix"),
        ("state", "kern_state"),
        ("recursive", "kern_recursive"),
        ("stride", "kern_stride"),
        ("combined", "kern_combined"),
    ]
    .into_iter()
    .map(|(label, symbol)| {
        let addr = symbol_addr(symbol)?;
        Some((label, addr))
    })
    .collect::<Option<Vec<_>>>()?;

    let status = Command::new(tool(bin, "arm-none-eabi-objcopy"))
        .args(["-O", "binary"])
        .arg(&elf)
        .arg(&raw)
        .status()
        .ok()?;
    if !status.success() {
        return None;
    }

    let bytes = fs::read(&raw).ok()?;
    let mut source = String::new();
    source
        .push_str("// Generated by build.rs from the ARM cross toolchain; do not edit by hand.\n");
    source.push_str("pub const AVAILABLE: bool = true;\n");
    source.push_str("pub const BASE: u32 = 0x1000;\n");
    source.push_str(&format!("pub const ENTRY: u32 = {entry:#X};\n"));
    source.push_str(&format!("pub const DIV_HELPER: u32 = {div_helper:#X};\n"));
    source.push_str("pub const KERNEL_ENTRIES: &[(&str, u32)] = &[\n");
    for (label, addr) in kernels {
        source.push_str(&format!("    (\"{label}\", {addr:#X}),\n"));
    }
    source.push_str("];\n");
    source.push_str("pub static BLOB: &[u8] = &[\n");
    for chunk in bytes.chunks(16) {
        source.push_str("    ");
        for byte in chunk {
            source.push_str(&format!("{byte:#04X}, "));
        }
        source.push('\n');
    }
    source.push_str("];\n");
    Some(source)
}

/// Links unicorn (an optional differential reference for comparison experiments)
/// when `RYNARMIC_UNICORN` points at an unpacked package holding `bin/unicorn.dll`
/// and an import library under `lib/`. Its DLL is copied next to the test and
/// example executables. When unset, nothing happens: the tests that use it are
/// gated on the `unicorn_ref` cfg, so a normal build needs no external library.
fn setup_unicorn() {
    println!("cargo:rerun-if-env-changed=RYNARMIC_UNICORN");
    // Declared unconditionally so a build without the optional reference does not
    // trip the `unexpected_cfgs` lint in every file that mentions this cfg.
    println!("cargo:rustc-check-cfg=cfg(unicorn_ref)");
    let Some(dir) = env::var_os("RYNARMIC_UNICORN").map(PathBuf::from) else {
        println!(
            "cargo:warning=no unicorn reference configured; differential cases are not compiled (set RYNARMIC_UNICORN to enable them)"
        );
        return;
    };
    // Two official package layouts: msvc's lib/unicorn.lib plus bin/unicorn.dll,
    // or mingw's lib/libunicorn.dll.a plus bin/libunicorn.dll
    let (lib, dll) = if dir.join("lib").join("unicorn.lib").is_file() {
        ("unicorn.lib", "unicorn.dll")
    } else if dir.join("lib").join("libunicorn.dll.a").is_file() {
        ("unicorn", "libunicorn.dll")
    } else {
        println!("cargo:warning=the unicorn directory is missing its import library or DLL");
        return;
    };
    let dll_path = dir.join("bin").join(dll);
    if !dll_path.is_file() {
        println!("cargo:warning=the unicorn directory is missing its DLL");
        return;
    }
    println!(
        "cargo:rustc-link-search=native={}",
        dir.join("lib").display()
    );
    println!(
        "cargo:rustc-link-lib=dylib={}",
        lib.trim_end_matches(".lib").trim_start_matches("lib")
    );
    println!("cargo:rustc-cfg=unicorn_ref");

    // Copy the DLL next to the test and example executables (Windows starts its DLL search in the exe's directory)
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    // out → build/rynarmic-xxx → build → <profile>
    let profile = out_dir
        .ancestors()
        .nth(3)
        .expect("the profile directory")
        .to_path_buf();
    for dest_dir in [
        profile.join("deps"),
        profile.clone(),
        profile.join("examples"),
    ] {
        if dest_dir.is_dir() {
            let _ = fs::copy(&dll_path, dest_dir.join(dll));
        }
    }
}
