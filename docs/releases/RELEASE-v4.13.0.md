# Ferra v4.13.0

The first published release since v4.9.0. It includes everything prepared as
v4.10.0 to v4.12.3, which were never published.

## Highlights

- **Windows binary.** The compiler is published for Windows x86-64 as well as
  Linux x86-64. `ferra run` on Windows builds and runs a native `.exe`.
- **Closures**: `|x| x + k`, stored, passed and returned, with the
  `fn(T) -> R` type. They capture by value.
- **Less to write**: a `&mut` argument is reborrowed for the call, `&mut T` is
  accepted where `&T` is expected, and number literals take the type around
  them.
- **Faster programs** on x86-64: a new register allocator, value numbering and
  live-range splitting.
- **Windows programs**: a `win32` package, programs without a console window,
  `std::net`, `std::time` and `std::io`.
- **Other additions**: `HashMap::entries()`, float constants, AVX in `asm!`,
  packed `f32` behind raw pointers.

## Speed

A card-game simulator playing 10,000 games took 589-649 ms when built by the
Ferra-written compiler and 596-660 ms when built by the Rust-built one. At
v4.12.1 the Ferra-written compiler's program took 4,992 ms (measured in a Linux
container on the same laptop). The same simulator written in Rust is still
faster: 225 ms against 302 ms for 5,000 games.

## Fixes

- Values moved in one place and assigned again in another could be freed twice.
- References kept by a called function, or hidden by a generic return type, are
  now tracked by the borrow checker.
- Values made only to be read, as in `size(&make())`, are now freed. Some forms
  still are not; see section 14 of the v4.12 design.
- `f().contains(x)`, `f().remove(i)` and `f().insert(i, x)` call `f` once.
- `try_clone` on a socket no longer crashes now and then on Linux.
- Functions with `asm!` save the registers their callers rely on.
- `&struct.string_field` passed as `&String` gives the right string.

## Programs that may stop compiling

The borrow checker now rejects unsound programs that v4.9.0 accepted, for
example using `r` after `let r = &v[0]; grow(&mut *v);`. There are no lifetime
annotations, so a function that could store a reference is assumed to store it.

## Known limits

- macOS binaries are not published, and macOS output is checked for structure
  only.
- Closures capture by value only and cannot be passed to `thread::spawn`.
- In the Ferra-written compiler, a struct that contains itself crashes the
  compiler instead of giving an error.

## Install

Linux:

```sh
curl -fsSL -o install.sh \
  https://raw.githubusercontent.com/ferra-lang/ferra/main/tooling/install.sh
sh install.sh --version v4.13.0
```

Windows (PowerShell):

```powershell
Invoke-WebRequest https://raw.githubusercontent.com/ferra-lang/ferra/main/tooling/install.ps1 -OutFile install.ps1
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Version v4.13.0
```

Both binaries are self-contained. The Windows binary is not code-signed, so
SmartScreen may warn about it. The installers check the published SHA-256.

## Documentation

- [Language specification](https://github.com/ferra-lang/ferra/blob/v4.13.0/docs/SPEC.md)
- [v4.11 design: closures](https://github.com/ferra-lang/ferra/blob/v4.13.0/docs/design/V4.11.md)
- [v4.12 design](https://github.com/ferra-lang/ferra/blob/v4.13.0/docs/design/V4.12.md)
- [Register allocator and measurements](https://github.com/ferra-lang/ferra/blob/v4.13.0/docs/design/REGALLOC-V2.md)
