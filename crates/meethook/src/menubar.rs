//! The menu bar app: the same recorder as `meethook record`, shown as a status item.
//!
//! - `log` is the file the run's failures and notices go to, with no meeting in it.
//! - `model` decides what the menu says. It has no AppKit in it.
//! - `transcribe` is one `meethook transcribe` child, kept apart from the recorder because
//!   transcribe.cpp can crash in C code and must not end a recording.
//! - `run` is one run of the recorder on a worker thread.
//! - `shell` is AppKit, on the main thread: it paints the model and passes clicks on.

mod log;
mod model;
#[cfg(target_os = "macos")]
mod run;
#[cfg(target_os = "macos")]
mod shell;
mod transcribe;

#[cfg(target_os = "macos")]
pub(crate) use shell::menubar;
