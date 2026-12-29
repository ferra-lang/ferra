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

Design §8 (code speed) is a deliberate exception, as in V4.9 §11: it
lives only in the Rust ELF/PE emitter. A program built by the
self-hosted compiler behaves the same but runs slower.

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
