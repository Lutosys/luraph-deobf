# luraph_deobf

Pure-Rust static deobfuscator and devirtualizer for **Luraph Obfuscator v15.2** (Luau / Roblox). Built on Rust edition 2021 with zero external crate dependencies.

## Features

- **Junkie v3 SMC Patcher (`src/smc_patch.rs`)**: Pure-Rust decoder and static state-machine unroller for Junkie v3 offloaded SMC handler tables (`--smc-patch` / `--smc-handler`), inlining all `smc[k](...)` calls back into standalone Luraph v15.2 Luau with built-in Luau reparse verification.
- **Stage 1 (`src/stage1/`)**: Strict Luau lexer/parser and custom LZMA unpacker for Stage-1 compressed payloads, standalone VM detection, and uncompressed Stage-2 scripts.
- **Stage 2 (`src/deser/`)**: Sandboxed pure-data Luau deserializer extracting VM proto tables, constant pools, upvalue wiring, and `LPH_JIT` native functions.
- **Stage 2.5 (`src/vm_exec/`)**: Stackless Chunk-1 bootstrap unpacker with a deterministic Roblox/Luau environment (`Path2D`, `Instance`, `Enum`, `Vector3`, `CFrame`, `UDim2`, `Random`, `SharedTable`, `utf8.nfcnormalize`/`nfdnormalize`, `coroutine`, `pcall`/`xpcall`). Library calls stay offline by default (`ALLOW_PRECHECK_HTTP=false`). The CLI supports `api.jnkie.com` precheck and Chunk #2 continuation using `--script-key <KEY>` / `LURAPH_SCRIPT_KEY` (default `"KEYLESS"`), disabled via `--no-precheck` / `LURAPH_NO_PRECHECK=1`.
- **Stage 3 (`src/vm/`)**: AST-to-IR VM dispatcher and opcode handler lifter (`XorshiftBlockDecrypt`, `DynamicOpUnpack`, `LazyBufferXor`, control-flow & arithmetic/table/call templates).
- **Stage 4–5 (`src/cfg/`, `src/cff/`)**: Key-aware multi-dispatcher CFG builder, static SMC decryption, interprocedural key-weaving summaries, fallback `JumpReg` / dynamic-key hint recovery, and native `LPH_JIT` control-flow unflattening.
- **Stage 6 (`src/opt/`, `src/structurer/`, `src/codegen/`)**: SSA dataflow & copy/expression propagation, Roblox API semantic typing (`roblox_api.rs`, `roblox_enums.rs`), dominator/post-dominator region structuring (`for`/`while`/`repeat`/`if-elseif-else`, guard-clause flattening, scoped `local` placement), precedence-aware Luau emission, and built-in Luau re-parse validation.

## Requirements

- Rust toolchain (`rustc` / `cargo`, stable or nightly, edition 2021). Zero external crates are fetched during build.

## Build

```bash
cargo build --release
```

The compiled binary is written to:
- Linux / macOS: `target/release/luraph_deobf`
- Windows: `target\release\luraph_deobf.exe`

### Cross-compiling a static Linux x86_64 binary (optional)

Because `luraph_deobf` depends only on `std`, it can be cross-compiled with `rust-lld`:

```bash
rustup target add x86_64-unknown-linux-musl
RUSTFLAGS="-C linker=rust-lld -C linker-flavor=ld.lld -C target-feature=+crt-static" \
  cargo build --release --target x86_64-unknown-linux-musl --bin luraph_deobf
```

## Usage

```text
luraph_deobf <input.lua|dir> [-o <out_file|out_dir>] [options]
```

### Single File

Print deobfuscated Luau to stdout:

```bash
./target/release/luraph_deobf script.luau
```

Write output to a file with summary statistics on stderr:

```bash
./target/release/luraph_deobf script.luau -o script_deobf.luau --stats
```

### Batch Directory Mode

Deobfuscate an entire directory of `.lua` / `.luau` scripts in parallel:

```bash
./target/release/luraph_deobf ./samples -o ./output --stats --jobs 4
```

### CLI Options

| Flag | Description |
|---|---|
| `-o, --output <path>` | Output file path (single-file mode) or output directory (directory mode). Defaults to stdout for single files. |
| `--stats` | Print per-file and aggregate metrics (Chunk-2 unpack status, proto/block/op lift coverage, SMC counts, Luau re-parse check, timing) to stderr. |
| `-j, --jobs <N>` | Number of worker threads in directory mode (default: available CPU parallelism). |
| `--keep-bootstrap` | Keep Chunk-1 bootstrap/anti-tamper protos alongside unpacked Chunk-2 user protos. |
| `--no-unpack` | Skip Stage-2.5 Chunk-2 unpacking and lift Chunk #1 directly. |
| `--script-key <KEY>` | Script key for `api.jnkie.com` loaders (defaults to `KEYLESS`; also reads `LURAPH_SCRIPT_KEY`). |
| `--no-precheck` | Disable remote `api.jnkie.com` precheck requests (offline mode; also reads `LURAPH_NO_PRECHECK=1`). |
| `--smc-patch` | Decode a Junkie v3 SMC handler table and emit the standalone SMC-patched Luraph v15.2 script without running full devirtualization. |
| `--smc-handler <FILE>` | Provide the decoded Junkie v3 handler chunk (`handler.lua`) alongside a Junkie v3 payload (`code.lua`) for `--smc-patch` or full deobfuscation. |
| `--progress` | Emit machine-readable `@@PROGRESS <pct> <stage>` lines on stderr. |
| `--dump-stage2` | Print the Stage-1 LZMA-unpacked Stage-2 Luau VM wrapper to stdout and exit (single-file mode without `-o`), or write a `<stem>.stage2.luau` sidecar alongside the deobfuscated `.luau` output when `-o` is provided. |
| `--dump-disasm` | Print lifted pre-optimization IR basic blocks and instructions to stdout and exit (single-file mode without `-o`), or write a `<stem>.disasm.txt` sidecar alongside the deobfuscated `.luau` output when `-o` is provided. |
| `--dump-ir` | Print post-optimization IR to stdout and exit (single-file mode without `-o`), or write a `<stem>.ir.txt` sidecar alongside the deobfuscated `.luau` output when `-o` is provided. |
| `-h, --help` | Print CLI usage. |

### Stage-2.5 execution budget

- The Stage-2.5 bootstrap VM no longer has a fixed `5_000_000`-step cutoff (`5,000,001` step-limit error); its step cap is effectively unlimited (`u64::MAX`). Bounded salt/dispatcher probes remain individually bounded.

## Output Notes

Each deobfuscated `.luau` file begins with a header reporting:
- `Stage-2.5: Unpacked Chunk #2 (...)` when a self-contained two-layer script's real user chunk was unpacked.
- `Stage-2.5: Fallback Chunk #1 (remote key-gated loader ...)` when the script is a cloud/key-gated loader whose final payload is fetched from a remote endpoint (blocked offline; the endpoint URL is reported in the header).
- `Protos`, `Blocks`, `Ops lifted`, and resolved `SMC` counts.

## Project Layout

```text
Cargo.toml
src/
├── main.rs            # CLI driver & parallel directory runner
├── lib.rs             # Crate module exports
├── luau/              # Luau lexer, AST, recursive-descent parser
├── stage1/            # Stage-1 classifier & LZMA unpacker
├── deser/             # Sandboxed pure-data Stage-2 deserializer
├── vm/                # VM factory role analyzer, dispatcher & IR lifter
├── vm_exec/           # Stage-2.5 Chunk-1 stackless VM & Roblox environment
├── cfg/               # Key-aware CFG builder, SMC resolver, Unicode NFC/NFD
├── cff/               # Native LPH_JIT control-flow unflattener
├── ir/                # IR definitions & disassembly formatter
├── opt/               # SSA optimization, dead-store elimination & Roblox typing
├── structurer/        # Dominators, natural loops, region structurer & cleanup
├── codegen/           # Precedence-aware Luau emitter & static ISA reports
├── roblox_api.rs      # Roblox class/member/event metadata tables
├── roblox_enums.rs    # Roblox Enum item lookup tables
└── smc_patch.rs       # Junkie v3 SMC handler decoder & static state-machine inliner
```
