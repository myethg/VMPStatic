# VMPStatic

A fast, pure-Go static VMProtect unpacker, **automatic IAT & OEP fixer**, and **static auto-devirtualizer** for PE32 (x86) and PE32+ (x64) binaries — compatible with VMProtect 1.x–3.12 Ultimate.

Unlike dynamic unpackers, VMPStatic works **purely statically** without executing the target executable on Windows or Wine (zero CGo, zero Python, zero external runtime dependencies).

## Features

- **Static VMProtect Unpacking (1.x–3.12+)**
  - Legacy (2.x–3.8) and v3.9–3.10 (`rol7` `PACKER_INFO`) static LZMA unpackers preserved
  - **VMProtect 3.12+** support: handles 3-round ARX-encrypted `PACKER_INFO` / `IMPORT_INFO` / `IAT_COPY_INFO` tables via a pure-Go synthetic Windows loader (`x86.WinEnv`) with native Go LZMA fast-path acceleration
  - Section-name-agnostic VMP detection (works with custom or Lua-randomized section names such as `.sec*`, `.abc*`, `.qvizg/.pap79/.ompsd`)
  - Supports `MemoryProtection` (`ZwOpenFile`/`ZwCreateSection`/`ZwMapViewOfSection` raw file view), `ResourceProtection`, `StripFixups`, and `CheckDebugger`/`CheckVirtualMachine` anti-analysis checks
- **Automatic OEP & Static IAT Fixer (enabled by default)**
  - Recovers exact Original Entry Point (OEP)
  - Handles **Case A** (packed without Import Protection — restores wiped IDT/INT/strings pointing `FirstThunk` directly at original IAT slots) and **Case B** (`ImportProtection` — packed or unpacked)
  - Parallel goroutine thunk scanner & micro-emulator resolving `CALL [IAT]`, `JMP [IAT]`, and `MOV reg, [IAT]` (with prefix/suffix junk and `.text` ROP gadget hops) plus direct plaintext IAT pointers (Go/Rust/Delphi/MSVC/MinGW/MASM)
  - Rebuilds a clean `.vmpiat` section (Import Descriptor Table, INT, Hint/Name table, DLL strings, and IAT), patches `.text` call/jmp/mov sites (x64 RIP-relative & x86 absolute with `IMAGE_REL_BASED_HIGHLOW` `.reloc` merging or `DYNAMIC_BASE` clearing when fixups were stripped), preserves relocated TLS directories, and automatically strips `.vmp*` sections when safe
- **Static Auto-Devirtualizer & De-Mutator (`--devirt`, `--devirt-dump`, `--devirt-asm`)**
  - Discovers virtualized (`[V]`), mutated (`[M]`), and ultra (`[U]`) functions across x64 & x86 (Complexity 0–100)
  - Dual-lane (concrete + arena-allocated hash-consed symbolic DAG) VM tracer with per-function randomized register role detection (`VIP`, `VSP`, `RollingKey`, `HandlerBase`)
  - **O(1) Fast Möbius Transform LUT synthesizer** for VMP 3.12 Complexity≥20 nibble-table Mealy LUT ALU handlers (cached across parallel workers)
  - Worklist CFG recovery (branchless conditional `vJmp` splits, loop back-edges, external `CALL` + re-entry stitching), multi-pass SSA VMIL optimizer (MBA/NOR/NAND/Möbius collapse, DCE, branch folding), and human-readable `--devirt-dump` IR reports with resolved API names
  - Pure-Go native x64 & x86 machine-code emitters writing verified functions into a new `.devirt` section and patching `.text` entries with `E9 rel32`
  - **Safety guardrail:** 5-input randomized concrete equivalence self-check comparing original VMP execution vs. recompiled native code before patching — unverified functions fall back safely without breaking the binary

## Build

```bash
go build -o vmpstatic .
```

## Usage

```bash
# Default: static unpack + automatic OEP recovery + automatic IAT repair
./vmpstatic packed.exe unpacked.exe

# Unpack + IAT repair + static devirtualization & .devirt patching
./vmpstatic --devirt protected.exe devirt.exe

# Dump lifted VMIL SSA IR & resolved API calls to stdout (or a file)
./vmpstatic --devirt-dump - protected.exe
./vmpstatic --devirt-dump report.txt --devirt-asm --devirt-funcs 0x1000,0x1030 protected.exe devirt.exe

# Unpack only (skip IAT fixer) or force-keep/strip VMP sections
./vmpstatic --no-iat packed.exe unpacked.exe
./vmpstatic --keep-vmp --devirt packed.exe unpacked.exe
./vmpstatic --strip-vmp packed.exe unpacked.exe
```

### CLI Flags

| Flag | Description |
|---|---|
| `--no-iat` | Skip automatic IAT and OEP repair |
| `--devirt` | Enable static auto-devirtualizer / de-mutator and patch verified functions into `.devirt` |
| `--devirt-dump <path>` | Write lifted VMIL SSA IR report to `<path>` (`-` for stdout) |
| `--devirt-asm` | Print disassembled native machine code for devirtualized functions |
| `--devirt-funcs <rvas>` | Comma-separated hex function RVAs to target (e.g. `0x1000,0x1030`) |
| `--keep-vmp` | Retain VMP sections in output PE |
| `--strip-vmp` | Force-strip VMP sections from output PE |
| `--workers <N>` | Parallel worker goroutines (default: `runtime.NumCPU()`) |
| `-v`, `--verbose` | Verbose pipeline logging and timing breakdown |

## Package Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for full package contracts:

- `pe/` — PE32/PE32+ parser, flat virtual memory mapper, section-name-agnostic VMP classifier, clean `.reloc`/header serializer
- `x86/` — Zero-alloc custom x86/x64 decoder (handling VMP quirks `SAL /6`, `REX.X=1 RIZ` SIB), bounded direct-mapped decode cache, fast concrete CPU, and static synthetic Windows loader (`WinEnv`)
- `unpack/` — VMP 1.x–3.12 detector, legacy/v3.9 `PACKER_INFO` unpackers, and VMP 3.12 ARX/EP static unpacker
- `iat/` — Import table & direct-slot recovery, parallel `.text` thunk micro-emulator, `.vmpiat` & TLS rebuilder, call/jmp/mov patcher
- `devirt/` — Multi-signal entry discovery, arena-allocated symbolic `Expr` DAG, Fast Möbius Transform LUT synthesizer, worklist CFG lifter, SSA/MBA optimizer, native x64/x86 emitters, 5-input equivalence verifier, and `.devirt` patcher

## Tested Results (20-Sample VMProtect Ultimate 3.12 Corpus)

Evaluated against 20 diverse x64 & x86 VMP 3.12.0 (build 2889) binaries spanning NASM, Go, Rust, MSVC, MinGW, MASM, and Delphi (`Pack`, `ImportProtection`, `MemoryProtection`, `ResourceProtection`, `StripFixups`, `CheckDebugger`, `CheckVirtualMachine`, custom & randomized section names, Mutation, Virtualization C=20..100, and Ultra):

- **Baseline VMPStatic:** 0/16 packed VMP 3.12 samples unpacked (`PACKER_INFO not found`), 0/11 IAT-protected binaries repaired, 0 devirtualized.
- **Upgraded VMPStatic:**
  - **Unpacking & OEP Recovery:** **19/20** exact OEP match + byte-exact `.text` decompression (sample 13 Delphi `Pack+IAT+Mem+Rsrc` unpacks 99.38% of `CODE` and recovers 346/350 imports with 0 unresolved sites, stopping slightly before OEP).
  - **Auto IAT Fixer:** **100% IAT recovery** across all 19 OEP-matched samples (including Rust x64 `143/143` patched sites shrinking `11.0 MB → 139 KB`, NASM x64/x86 `20/20` shrinking `9.7 MB → 5–6 KB`, Go x64/x86 `46/46` & `44/44`, `MemoryProtection+ResourceProtection+StripFixups`, and `CheckDebugger+CheckVM+RandSec`). **11/11** runnable CUI rebuilt binaries execute under Wine with byte-for-byte identical stdout to the unprotected ground-truth binaries.
  - **Static Auto Devirtualizer:** Verified end-to-end on x64 & x86 Virtualization (C=20 and C=100) and Go Mutation — e.g., `func_arith` C=20 devirtualized to **56 bytes** (x64) / **51 bytes** (x86), `main.calcArith` Go Mutation devirtualized & patched in **~40 ms**, C=100 Virt+Mut devirtualized in **~50 ms** — all passing 5/5 randomized equivalence checks and Wine execution parity.

## Known Limitations

- Combined `Pack + Virtualization` (e.g. C=100) binaries where VMP's EP loader initializes transient heap pointers inside `.vmp*` still lift and dump cleanly via `--devirt-dump`, while unverified functions fall back safely to unpatched stubs.
- Very large functions, indirect jump tables, x87/AVX-heavy handlers, and SEH/exception-driven control flow produce partial VMIL dumps rather than recompiled native replacements.
- Extremely complex x86 `ResourceProtection` + `MemoryProtection` hook chains (Delphi sample 13) can stop slightly prior to OEP while still recovering decompressed sections and imports.
