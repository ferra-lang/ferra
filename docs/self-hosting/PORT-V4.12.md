# Port record — v4.12 borrow and typing changes in the Ferra-written compiler

> 2026-12-29. Local commits on `ergonomics-4.12`, not pushed, not
> released. Design: `docs/design/V4.12.md`.

## What was ported

Design §1–§6: the implicit reborrow of `&mut` arguments, `&mut T` as
`&T`, open number literals, `&String` indexing, copies while
shared-borrowed, both soundness fixes, and (§7) the endless loop on a
reassigned reference (`ir_opt.fer`). The new Rust unit tests have
counterparts in `test_typecheck.fer` and `test_borrowck.fer`.

## What was not ported

In 4.12.0 and 4.12.1, design §8 (code speed) lived only in the Rust
ELF/PE emitter. It is ported in v4.12.2, below.

## Verification

- `cargo test` (Linux): 583 unit tests and all integration suites pass.
- Re-bootstrap after the version bump: stage2 == stage3 byte-identical,
  7,060,192 bytes.
- Gates from both compilers: fib 55, wc 4 13 75, traits, floats,
  threads 5050 / 4000, `reborrow_args`.
- Driver suites: typecheck 65/0, borrowck 55/0. `test_fmt` (3), `test_ir` (4),
  `test_parser` (1) and `test_driver` (5) have failures that 4.11.0
  has too. `test_codegen` used to hang on the loop fixed in §7; it now
  finishes, with 19 passed, 1 documented difference, 0 failed.

## v4.12.1 (2026-12-30)

Design §10 is ported (`borrowck_liveness.fer`, `borrowck_borrowck.fer`):
same messages and lines as the Rust checker on every new fixture.
Measured on Linux:

- `cargo test`: 584 unit tests and all integration suites pass.
- stage2 == stage3 byte-identical, 7,076,064 bytes; gates as above.
- All 16 driver suites pass; `test_ir` 22 passed, 1 documented
  difference. The earlier failures were: `fmt` put a space in `fn(..)`
  types (`fmt_fmt.fer`), stale IR snapshots (regenerated with
  `FERRA_NO_OPT=1`), and out-of-date expected texts in `test_parser`
  and `test_driver`.
- `check_codegen_outputs.sh`: 16 matched, 0 mismatched.

## v4.12.2 (2026-12-30)

Design §8 and V4.9 §11 are ported (design §12), Linux target. Measured
on Linux:

- `cargo test`: 585 unit tests and all integration suites pass.
- stage2 == stage3 byte-identical, 4,224,192 bytes; gates as above.
- Every program in `tests/` and `examples/` that the Rust compiler
  builds on its own (141), built by both compilers: same stdout, stderr
  and exit code. 6 of them (servers and freestanding cases) hit the time
  limit under both, so only their first seconds were compared.
- All 16 driver suites pass; `check_codegen_outputs.sh`: 16 matched,
  0 mismatched.

Not ported: the `FERRA_NO_REGALLOC`, `FERRA_NO_PEEPHOLE` and
`FERRA_NO_OPT` switches.

## v4.12.3 (2026-12-30)

Design §13 is in both compilers: kept references, loans per program
point, drop flags, the `try_clone` fix. Measured on Linux:

- `cargo test`: 588 unit tests and all integration suites pass.
- stage2 == stage3 byte-identical, 4,298,968 bytes; gates as above.
- All 16 driver suites pass (borrowck 69/0); `test_ir` 22 passed,
  1 documented difference. `check_codegen_outputs.sh`: 16 matched,
  0 mismatched. `check_driver_outputs.sh` was not run (it needs a
  stage-1 binary that is not in the tree).
- `tests/` and `examples/` built by both compilers: 143 programs behave
  the same, and 6 hit the time limit under both.
- 4.12.2 against 4.12.3 on the 475 `.fer` files of the repo: 468 same
  verdict and message. The other 7 are the new fixtures and
  `move_in_loop2` (new line number).
- Card simulator, 10,000 games: 1132 ms, 4.12.2 gives 1139 (same
  checksum; Rust compiler 1124 and 1123).

On Windows, the unit tests that passed for the baseline still pass.

## Faster code and language additions (2026-12-31)

`docs/design/REGALLOC-V2.md` and `docs/design/V4.12.md` §14 and §15 are now
in `ferra-src-clean`. Measured on Linux, in a container:

- stage-2 == stage-3 byte-identical, 5,153,608 bytes.
- All 16 driver suites pass; `test_ir` 22 passed, 1 documented difference
  (the reference listings of `string_build` and `string_methods` were
  regenerated from the Rust compiler); `check_codegen_outputs.sh`:
  16 matched, 0 mismatched.
- `tests/` and `examples/` built by both compilers: 147 programs behave
  the same, 37 are rejected by both, no differences.
- Card simulator, 10,000 games, five runs each, same checksum: 589-649 ms;
  built by the Rust compiler 596-660 ms. Before this port: 1035-1063 ms.
- The compiler builds itself in 21.5 s (17 s before the port): it does more
  optimisation work. About a third of that is system time, from mapping and
  unmapping every block over 4096 bytes.

A bug found on the way: the module loader did not renumber raw pointer types,
function types, closures and `.await` of files other than the first, so these
got wrong types in a program of several files. Fixed in `modules_loader.fer`.

Still open in the Ferra-written compiler:

- A struct that contains itself by value (`next: Option<Box<Node>>`) crashes
  the compiler; the Rust compiler prints an error.
- `append_bytes(p, &*v)` with `v: &Vec<u8>` is rejected; the Rust compiler
  accepts it.
