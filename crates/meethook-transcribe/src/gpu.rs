//! Which compute backend speech recognition loads onto: Metal on macOS, the CPU on request or
//! wherever Metal was not compiled in.
//!
//! In an environment where no Metal device is reachable -- a seatbelt sandbox, CI, a headless SSH
//! session, a VM without GPU passthrough -- asking transcribe.cpp for `Backend::Metal` fails with
//! a clean `Error::Backend` at load (checked by hiding the GPU from the process with
//! `sandbox-exec`). The previous engine, whisper.cpp, instead dereferenced a NULL Metal buffer
//! and died with SIGSEGV, which is why an earlier version of this module probed for a device
//! before loading; that probe, and the `objc2-metal` dependency behind it, are gone.
//!
//! **The decision: hard failure by default, with `MEETHOOK_CPU=1` as an explicit opt-in.**
//!
//! The sibling [`crate::open_session`] falls back CoreML -> CPU silently, and the two cases
//! deliberately do *not* behave the same way. CoreML declining a graph partition is a normal
//! outcome on healthy hardware, and the fallback is what keeps the intended target working. A
//! missing Metal device is never a property of the intended target -- an unsandboxed Apple
//! Silicon Mac always has one -- so it always means the environment is not what the user
//! thinks it is. Silently moving the recognizer onto the CPU inside an unattended batch turns
//! that into a several-fold slowdown (4x measured with the Nano model) nobody chose and nobody
//! can see.
//!
//! Off macOS there is no Metal at all: ggml is compiled for the CPU, [`backend`] says so, and
//! the refusal cannot happen. `MEETHOOK_CPU=1` still
//! parses and still means "run on the CPU" -- it is just the only path rather than an opt-out,
//! which keeps the variable meaningful on every platform rather than half of them.
//!
//! The env var is what keeps the error from being a dead end: it names a way forward, and it
//! already has a consumer -- verification work under the agent sandbox has to run recognition on
//! the CPU for exactly this reason. `MEETHOOK_TIMING_DEBUG` and `MEETHOOK_ACTIVITY_DEBUG` in
//! meethook-record set the naming convention.

use std::ffi::OsStr;
use std::fmt;

use transcribe_cpp::Backend;

/// The variable that gives up the GPU, named once because four places quote it.
///
/// This crate reads it and prints it in [`NoMetalDevice`], the CLI prints it in the startup note
/// that confirms the choice (`crates/meethook/src/commands.rs`), and `meethook transcribe --help`
/// advertises it. A rename that reaches only some of them leaves the help advertising a variable
/// nothing reads and the refusal pointing at a knob that does nothing -- which is worse than the
/// dead end this variable exists to avoid.
pub const CPU_ENV_VAR: &str = "MEETHOOK_CPU";

/// No usable Metal device, and the user did not ask for the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoMetalDevice(());

impl std::error::Error for NoMetalDevice {}

impl fmt::Display for NoMetalDevice {
    /// Names the cause, the environments that produce it, and the one thing the user can do
    /// about it.
    ///
    /// Without the last part this is a dead end: the machine almost certainly *has* a GPU,
    /// and the user has no way to guess that it is their sandbox and not their hardware.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "no usable Metal device: this process cannot reach the GPU."
        )?;
        writeln!(f)?;
        writeln!(
            f,
            "meethook transcribe runs speech recognition on Metal. Some environments hide the GPU even on"
        )?;
        writeln!(
            f,
            "a machine that has one -- a sandbox, CI, an SSH session with no window server, or"
        )?;
        writeln!(f, "a VM without GPU passthrough are the usual causes.")?;
        writeln!(f)?;
        write!(
            f,
            "Set {CPU_ENV_VAR}=1 to transcribe on the CPU instead. It produces the same \
             transcript, several times slower."
        )
    }
}

/// The backend to load the recognizer onto: [`Backend::Cpu`] when `MEETHOOK_CPU` asks for it or
/// when no GPU backend was compiled in, otherwise [`Backend::Metal`].
///
/// `Metal` rather than `Auto`, on purpose: `Auto` falls back to the CPU silently, which turns a
/// hidden GPU into a transcription several times slower (4x measured: RTFx 116 on Metal, 31 on
/// the CPU, on one 83 minute track) that nobody chose and nobody can see. `Metal` fails at load
/// instead, and [`load_error`] turns that failure into the explanation.
pub fn backend() -> Backend {
    if cpu_requested() || !cfg!(target_os = "macos") {
        Backend::Cpu
    } else {
        Backend::Metal
    }
}

/// Explains a failed load: with Metal requested, a backend error means there is no usable
/// device, which is the one thing the user can do something about.
pub fn load_error(requested: Backend, error: transcribe_cpp::Error) -> crate::Error {
    match (requested, &error) {
        (Backend::Metal, transcribe_cpp::Error::Backend(_)) => NoMetalDevice(()).into(),
        _ => crate::Error::Asr {
            source: Box::new(error),
        },
    }
}

/// Whether the user asked to transcribe on the CPU.
fn cpu_requested() -> bool {
    opted_in(std::env::var_os(CPU_ENV_VAR).as_deref())
}

/// Split from the read purely so it can be tested. `std::env::set_var` races every other
/// thread in the test binary -- several of which read `MEETHOOK_ROOT` -- which is exactly why
/// Rust 2024 made it `unsafe`.
///
/// An empty value counts as unset: that is how a variable exported without one arrives from a
/// shell or a CI config, and it should not silently give up the GPU.
fn opted_in(value: Option<&OsStr>) -> bool {
    value.is_some_and(|value| !value.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The message's whole job is to turn "segmentation fault" into something actionable. A
    /// refactor that drops either half quietly undoes that, which is why both are pinned.
    #[test]
    fn the_message_names_both_the_cause_and_the_way_forward() {
        let message = NoMetalDevice(()).to_string();
        assert!(message.contains("Metal"));
        assert!(message.contains("sandbox"));
        assert!(message.contains("MEETHOOK_CPU=1"));
    }

    /// Giving up the GPU has to be something the user actually asked for. An exported-but-
    /// empty variable is the case worth pinning: it is common, and reading it as an opt-in
    /// would put a whole batch on the CPU by accident.
    ///
    /// Deliberately no test asserting what `backend` returns with the variable unset -- that
    /// would be asserting the hardware the test happens to run on, not the code.
    #[test]
    fn only_a_non_empty_value_opts_in_to_the_cpu() {
        assert!(!opted_in(None));
        assert!(!opted_in(Some(OsStr::new(""))));
        assert!(opted_in(Some(OsStr::new("1"))));
    }
}
