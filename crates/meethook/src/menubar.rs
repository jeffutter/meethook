//! The menu bar app: the same recorder as `meethook record`, shown as a status item.
//!
//! - `model` decides what the menu says. It has no AppKit in it.
//! - `run` is one run of the recorder on a worker thread.
//! - `shell` is AppKit, on the main thread: it paints the model and passes clicks on.

mod model;
#[cfg(target_os = "macos")]
mod run;
#[cfg(target_os = "macos")]
mod shell;

#[cfg(target_os = "macos")]
pub(crate) use shell::menubar;
