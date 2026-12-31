# Register allocation and optimiser, second version

Status: implemented in the Rust compiler (`src/regalloc.rs`, `src/gvn.rs`,
`src/webs.rs`, `src/opt.rs`, `src/elf.rs`), for the direct x86-64 emitter on
Linux and Windows, and in the Ferra-written compiler
(`ferra-src-clean/codegen_regalloc.fer`, `ir_gvn.fer`, `ir_webs.fer`,
`ir_flow.fer`, `ir_opt.fer`), which targets Linux. `--emit-asm` and arm64
keep one stack slot per temp.

## Why

The simulator in the measurements below ran more than twice as slowly as the
same program in Rust. Profiles showed three causes: values stored to a stack
slot and read back at once (loop counters, computed indices), registers given
up at every call, and the same `Vec` length and buffer pointer loaded again
for every access.

## Allocator (`regalloc.rs`)

- Live ranges are exact lists of segments, not one interval per temp.
- Temps are taken in order of gain; two orders are tried (whole gain, gain
  per length) and the better total is kept.
- The weight of an access is `5^loop depth`, halved for each forward jump of
  the same loop that skips it. A write weighs 3 reads.
- Functions are planned callees first, so a call only costs the registers
  that its callee (or something it calls) writes. Inside a recursion cycle,
  and for runtime helpers, all volatile registers count.
- A temp written once and lost over calls is stored to its home slot when it
  is written, then only reloaded.
- RAX and RDX are scratch. RCX is given out except where an instruction
  needs it (`keeps_rcx`); parameters arrive in it.
- Not allocated: floats and SIMD values (read from their slots), and temps
  reached through memory (`pinned_temps`).

Tried and dropped: renaming a spilled temp to a new temp inside each block
that uses it several times. It measured no faster (308-321 ms against
302 ms) and planned every function up to three times.

## Optimiser

- `webs.rs` splits a temp used for unrelated values into one temp per value.
  It runs first and once more after loop rotation.
- `gvn.rs` numbers values over the dominator tree, with version counters for
  memory, so repeated loads of a `Vec` length, buffer or element go away. It
  also threads jumps whose outcome is known and hoists loads out of loops.
- The inliner takes callees up to 12 instructions (24 when called from a
  loop, 120 with two or three call sites and one in a loop, 160 with a single
  call site), 400 instructions per caller and round.

## Emitter

Compare and arithmetic work directly on slots with an immediate or register;
constants go straight to a slot; multiplications by small constants use
`lea`/`shl`; arguments move to their registers in parallel.

`FERRA_SYM_MAP=file` writes the address of every function, for profilers.

## Measurements (2026-12-31)

Card-game simulator, 5,000 games, best of 6 alternating runs, same checksum
in all programs, Windows 11:

| Program | ms |
|---|---|
| Rust, `opt-level=3`, 64-bit elements | 225 |
| Ferra, this version | 302 |

10,000 games on the earlier allocator took 1,608-1,636 ms (Rust 452-600 ms in
those runs).

Self-build on Linux: compiler built by the old version 52.0 s, by this one
48.7 s; its binary grows from 4,279,736 to 4,998,808 bytes.

## Remaining gap

- Every temp has its own slot, so frames are large.
- `Vec` elements are 8 bytes whatever their type: more cache misses than
  Rust with `i16` or `f32` tables.
- No registers for floats.
