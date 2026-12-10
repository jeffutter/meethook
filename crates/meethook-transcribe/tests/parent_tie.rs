//! In `--json-progress` mode the process ends when its parent dies, even by SIGKILL.
//!
//! The test binary plays three roles, chosen by `PARENT_TIE_ROLE`: the test itself, a parent that
//! spawns a child with a piped stdin and sleeps, and that child, which starts the stdin watcher
//! and sleeps. The test kills the parent with SIGKILL and waits for the child to disappear.

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const ROLE: &str = "PARENT_TIE_ROLE";

fn sleep_forever() -> ! {
    loop {
        std::thread::sleep(Duration::from_secs(3600));
    }
}

fn alive(pid: i32) -> bool {
    // SAFETY: signal 0 only checks that the process exists.
    unsafe { libc::kill(pid, 0) == 0 }
}

#[test]
fn killing_the_parent_makes_the_transcribe_process_exit() {
    match std::env::var(ROLE).as_deref() {
        Ok("child") => {
            meethook_transcribe::exit_when_stdin_closes();
            sleep_forever();
        }
        Ok("parent") => {
            #[allow(clippy::zombie_processes)] // the parent is SIGKILLed; init reaps the child
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "killing_the_parent_makes_the_transcribe_process_exit",
                ])
                .env(ROLE, "child")
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .spawn()
                .unwrap();
            // The pipe's write end lives in `child.stdin` for as long as this process does.
            println!("{}", child.id());
            let _held = child.stdin.take();
            sleep_forever();
        }
        _ => {}
    }
    if std::env::var(ROLE).is_ok() {
        return;
    }

    let mut parent = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "killing_the_parent_makes_the_transcribe_process_exit",
            "--nocapture",
        ])
        .env(ROLE, "parent")
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let lines = BufReader::new(parent.stdout.take().unwrap()).lines();
    let child_pid: i32 = lines
        .map_while(Result::ok)
        .find_map(|line| line.trim().parse().ok())
        .expect("the parent reports its child's pid");
    assert!(alive(child_pid), "the child should be running");

    // Not a polite stop: the kernel closing the pipe is the only signal the child gets.
    parent.kill().unwrap();
    parent.wait().unwrap();

    let deadline = Instant::now() + Duration::from_secs(10);
    while alive(child_pid) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    let survived = alive(child_pid);
    if survived {
        // SAFETY: cleaning up the process this test started.
        unsafe { libc::kill(child_pid, libc::SIGKILL) };
    }
    assert!(!survived, "the child outlived its parent");
}
