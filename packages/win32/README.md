# win32

Windows programs with a window, in Ferra: open a window, draw text and boxes, read mouse and keyboard events, start a hidden program and read its output, read and write files with Unicode names. Windows x86-64 only (`--target windows-x86_64`).

Functions are found in the loaded DLLs at run time, so any Windows function can be called with `win(&mut w, "Name", &args)` after `win_load` has loaded its DLL.

```toml
[dependencies]
win32 = { path = "../win32" }

# No console window behind the program.
[windows]
subsystem = "gui"
```

With `subsystem = "gui"` there is no console: write to a file, not with `println!`.

`examples/hello-window` opens a window with a button that runs a command; `hello-window.exe --selftest` checks the package, writes the result to `%TEMP%\ferra-win32-selftest.txt` and exits with the number of failed checks.

`win_proc_open(pid)` watches a program that something else started; check `win_proc_path` and `win_proc_started` as well, because Windows reuses process numbers. `win_file_time` tells whether a file changed. `win_unix_time` and `win_local_time` give the time. `win_text_wrap` ends in "..." when the text does not fit.
