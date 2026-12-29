//! What Rusta prints to its stdout and stderr.
//!
//! The `print!` family of the standard library panics when it cannot write, so
//! `rusta -p "…" | head -2` would die with the work half done once `head` has
//! its two lines. The macros here stand in for that family in this crate: a
//! reader that is gone costs the output and nothing else.

use std::fmt::Arguments;
use std::io::Write;

/// Write to stdout, where someone still reads it.
pub(crate) fn to_stdout(text: Arguments<'_>) {
    let _ = std::io::stdout().lock().write_fmt(text);
}

/// Write to stderr, where someone still reads it.
pub(crate) fn to_stderr(text: Arguments<'_>) {
    let _ = std::io::stderr().lock().write_fmt(text);
}

macro_rules! print {
    ($($arg:tt)*) => { $crate::output::to_stdout(::std::format_args!($($arg)*)) };
}

macro_rules! println {
    () => { $crate::output::to_stdout(::std::format_args!("\n")) };
    ($($arg:tt)*) => {
        $crate::output::to_stdout(::std::format_args!("{}\n", ::std::format_args!($($arg)*)))
    };
}

macro_rules! eprint {
    ($($arg:tt)*) => { $crate::output::to_stderr(::std::format_args!($($arg)*)) };
}

macro_rules! eprintln {
    () => { $crate::output::to_stderr(::std::format_args!("\n")) };
    ($($arg:tt)*) => {
        $crate::output::to_stderr(::std::format_args!("{}\n", ::std::format_args!($($arg)*)))
    };
}
