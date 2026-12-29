//! A shell command and the processes it starts, stopped together.
//!
//! A command runs in a process group of its own on Unix, so stopping it stops
//! what it started too. Killed alone, the `sh` of `sh -c "npm run dev"` would
//! leave `node` running, still holding the port and the output pipes. On
//! Windows, which has no process groups, the tree is ended with
//! `taskkill /T`.
//!
//! What a finished command leaves running (`server &`) is remembered by its
//! group, in [`Leftovers`], to be ended with the session.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

#[cfg(unix)]
use rustix::process::Signal;
use tokio::process::{Child, Command};

use crate::sync::LockExt;

/// How long a command asked to stop gets before it is killed.
pub const STOP_GRACE: Duration = Duration::from_secs(2);

/// Start `cmd` in a process group of its own, which it leads: the group id is
/// its pid. Does nothing on Windows.
pub fn isolate(cmd: &mut Command) {
    #[cfg(unix)]
    cmd.process_group(0);
    #[cfg(not(unix))]
    let _ = cmd;
}

/// Stop `child` and what it started: SIGTERM to its group, then SIGKILL to
/// what is left of the group once `grace` has passed. The shell that leads
/// the group usually exits at once, so it is the group, not the child, that
/// is waited for. The child is reaped. On Windows the tree is ended at once.
///
/// # Errors
/// Returns the error of waiting for the child.
pub async fn stop(child: &mut Child, grace: Duration) -> std::io::Result<std::process::ExitStatus> {
    #[cfg(unix)]
    if let Some(group) = child.id() {
        let deadline = tokio::time::Instant::now() + grace;
        signal(group, Signal::TERM);
        let status = tokio::time::timeout_at(deadline, child.wait()).await;
        end_group(group, deadline).await;
        if let Ok(status) = status {
            return status;
        }
    }
    #[cfg(not(unix))]
    let _ = grace;
    kill(child);
    child.wait().await
}

/// Kill `child` and what it started, at once and without waiting: for a
/// command that must end now. The child itself is killed whatever the
/// signal to its group could do.
pub fn kill(child: &mut Child) {
    if let Some(pid) = child.id() {
        kill_pid(pid);
    }
    let _ = child.start_kill();
}

/// Kill the command `pid` and what it started.
fn kill_pid(pid: u32) {
    #[cfg(unix)]
    signal(pid, Signal::KILL);
    #[cfg(windows)]
    {
        let _ = crate::child_env::std_command("taskkill")
            .args(["/T", "/F", "/PID", &pid.to_string()])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
}

/// Kills a command and what it started when dropped, unless disarmed: for a
/// call whose future can be dropped while its command runs — a cancelled
/// turn — as `kill_on_drop` kills the shell alone.
pub struct KillOnDrop(Option<u32>);

impl KillOnDrop {
    #[must_use]
    pub fn new(child: &Child) -> Self {
        Self(child.id())
    }

    /// The same for the command `pid`, [isolated](isolate) and started by
    /// someone else.
    #[must_use]
    pub fn of_pid(pid: u32) -> Self {
        Self(Some(pid))
    }

    /// The command was told to end: give it, and what it started, `wait` to do
    /// so, then ask what is left with SIGTERM. That is killed after `grace`;
    /// with none, it is left to end by itself. On Windows, where nothing can
    /// be asked, the tree is ended once `wait` has passed.
    pub async fn finish(mut self, wait: Duration, grace: Option<Duration>) {
        let Some(group) = self.0 else { return };
        #[cfg(unix)]
        {
            let deadline = tokio::time::Instant::now() + wait;
            while group_alive(group) && tokio::time::Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            if group_alive(group) {
                signal(group, Signal::TERM);
                if let Some(grace) = grace {
                    end_group(group, tokio::time::Instant::now() + grace).await;
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = grace;
            tokio::time::sleep(wait).await;
            kill_pid(group);
        }
        self.0 = None;
    }

    /// The command went to an owner of its own: leave it alone.
    pub fn disarm(&mut self) {
        self.0 = None;
    }

    /// The command ended: what it left running is for `leftovers` to end, or
    /// to go on running where there are none. Returns whether it left
    /// anything.
    pub fn release(mut self, leftovers: Option<&Arc<Leftovers>>) -> bool {
        let Some(group) = self.0.take().filter(|group| group_alive(*group)) else {
            return false;
        };
        if let Some(leftovers) = leftovers {
            leftovers.add(group);
        }
        true
    }
}

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        if let Some(pid) = self.0 {
            kill_pid(pid);
        }
    }
}

/// The process groups finished commands left something running in, on
/// purpose (`server &`, `nohup server &`). They are ended with the session:
/// by [`stop`](Self::stop), or killed when the last handle is dropped.
///
/// A group is forgotten once it is empty — the system may give its id to
/// another process then — so the groups are looked at every
/// [`LEFTOVER_CHECK`]. On Windows, which has no process groups, nothing is
/// remembered and what a command leaves running stays.
#[derive(Debug, Default)]
pub struct Leftovers {
    groups: Mutex<BTreeSet<u32>>,
}

/// How often the groups in [`Leftovers`] are looked at.
const LEFTOVER_CHECK: Duration = Duration::from_secs(1);

impl Leftovers {
    /// Remember `group`, whose command ended with something still running.
    fn add(self: &Arc<Self>, group: u32) {
        let first = {
            let mut groups = self.groups.lock_or_recover();
            groups.insert(group);
            groups.len() == 1
        };
        if first {
            tokio::spawn(Self::watch(Arc::downgrade(self)));
        }
    }

    /// Forget each group once it is empty, until none is left or the handles
    /// are gone.
    async fn watch(leftovers: Weak<Self>) {
        loop {
            tokio::time::sleep(LEFTOVER_CHECK).await;
            let Some(leftovers) = leftovers.upgrade() else {
                return;
            };
            let mut groups = leftovers.groups.lock_or_recover();
            groups.retain(|group| group_alive(*group));
            if groups.is_empty() {
                return;
            }
        }
    }

    /// End every group: SIGTERM, then SIGKILL to what is left once `grace`
    /// has passed.
    pub async fn stop(&self, grace: Duration) {
        #[cfg(unix)]
        {
            let deadline = tokio::time::Instant::now() + grace;
            let groups = self.groups.lock_or_recover().clone();
            for group in &groups {
                signal(*group, Signal::TERM);
            }
            for group in groups {
                end_group(group, deadline).await;
                self.groups.lock_or_recover().remove(&group);
            }
        }
        #[cfg(not(unix))]
        let _ = grace;
    }
}

impl Drop for Leftovers {
    fn drop(&mut self) {
        for group in std::mem::take(&mut *self.groups.lock_or_recover()) {
            kill_pid(group);
        }
    }
}

/// Wait until nothing runs in `group`, which was asked to stop, and kill what
/// still does at `deadline`.
#[cfg(unix)]
async fn end_group(group: u32, deadline: tokio::time::Instant) {
    while group_alive(group) {
        if tokio::time::Instant::now() >= deadline {
            signal(group, Signal::KILL);
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// The id of the process group `group`, as a signal takes it. `None` for 0
/// and 1, which mean Rusta's own group and every process.
#[cfg(unix)]
fn group_id(group: u32) -> Option<rustix::process::Pid> {
    let id = i32::try_from(group).ok().filter(|id| *id > 1)?;
    rustix::process::Pid::from_raw(id)
}

/// Send `signal` to the process group `group`. A group that is already gone
/// is no error.
#[cfg(unix)]
fn signal(group: u32, signal: Signal) {
    let Some(id) = group_id(group) else { return };
    match rustix::process::kill_process_group(id, signal) {
        Ok(()) | Err(rustix::io::Errno::SRCH) => {}
        Err(e) => tracing::warn!("could not send {signal:?} to process group {group}: {e}"),
    }
}

/// Whether any process Rusta may signal still runs in the group `group`.
fn group_alive(group: u32) -> bool {
    #[cfg(unix)]
    {
        group_id(group).is_some_and(|id| rustix::process::test_kill_process_group(id).is_ok())
    }
    #[cfg(not(unix))]
    {
        let _ = group;
        false
    }
}

/// What the tests of a command's processes need: a pid the command wrote to
/// a file, and whether a process is still running.
#[cfg(all(test, unix))]
pub(crate) mod testing {
    use std::time::Duration;

    /// Whether the system shows processes in `/proc`, where these checks look.
    pub(crate) fn can_see_processes() -> bool {
        std::path::Path::new("/proc/self/stat").exists()
    }

    /// The pid a command wrote to `file`, once it has.
    pub(crate) async fn pid_in(file: &std::path::Path) -> u32 {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(pid) = std::fs::read_to_string(file)
                .ok()
                .and_then(|text| text.trim().parse().ok())
            {
                return pid;
            }
            assert!(tokio::time::Instant::now() < deadline, "no pid in {file:?}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// Whether `pid` is a process still running, not a zombie.
    pub(crate) fn running(pid: u32) -> bool {
        std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .ok()
            .and_then(|stat| {
                stat.rsplit(')')
                    .next()
                    .map(|rest| rest.trim_start().to_owned())
            })
            .is_some_and(|rest| !rest.starts_with('Z'))
    }

    /// Kill the one process `pid`.
    pub(crate) fn kill_process(pid: u32) {
        let _ = std::process::Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .status();
    }

    /// Whether `pid` stops running within 30 s.
    pub(crate) async fn gone(pid: u32) -> bool {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        while running(pid) {
            if tokio::time::Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        true
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::testing::{can_see_processes, gone, kill_process, pid_in, running};
    use super::*;
    use std::process::Stdio;

    /// `script` in a group of its own. Nothing it leaves behind holds the
    /// test's output open, should the test fail.
    fn command(script: &str) -> Child {
        let mut cmd = Command::new("sh");
        cmd.arg("-c")
            .arg(script)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        isolate(&mut cmd);
        cmd.spawn().unwrap()
    }

    /// What a command started goes with it: on stop, and on kill.
    #[tokio::test]
    async fn the_processes_a_command_started_go_with_it() {
        if !can_see_processes() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        for stopping in [true, false] {
            let file = dir.path().join(format!("pid-{stopping}"));
            let mut child = command(&format!("sleep 300 & echo $! > {}; wait", file.display()));
            let grandchild = pid_in(&file).await;
            assert!(running(grandchild));
            let ended = if stopping {
                tokio::time::timeout(Duration::from_secs(10), stop(&mut child, STOP_GRACE)).await
            } else {
                kill(&mut child);
                tokio::time::timeout(Duration::from_secs(10), child.wait()).await
            };
            assert!(ended.is_ok(), "the command did not end");
            assert!(gone(grandchild).await, "the sleep outlived its command");
        }
    }

    /// A process that ignores SIGTERM is killed once the grace is over.
    #[tokio::test]
    async fn a_process_deaf_to_sigterm_is_killed_after_the_grace() {
        if !can_see_processes() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("pid");
        let mut child = command(&format!(
            "sh -c 'trap \"\" TERM; echo $$ > {}; i=0; while [ $i -lt 600 ]; do sleep 1; i=$((i+1)); done' & wait",
            file.display()
        ));
        let deaf = pid_in(&file).await;
        let ended = tokio::time::timeout(
            Duration::from_secs(10),
            stop(&mut child, Duration::from_millis(300)),
        )
        .await;
        assert!(ended.is_ok(), "the command did not end");
        assert!(gone(deaf).await, "the TERM-deaf process survived");
    }

    /// A guard disarmed leaves the group be; one dropped armed kills it.
    #[tokio::test]
    async fn a_dropped_guard_kills_and_a_disarmed_one_does_not() {
        if !can_see_processes() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        for armed in [true, false] {
            let file = dir.path().join(format!("pid-{armed}"));
            let mut child = command(&format!(
                "sleep 300 > /dev/null 2>&1 & echo $! > {}",
                file.display()
            ));
            let grandchild = pid_in(&file).await;
            let mut guard = KillOnDrop::new(&child);
            child.wait().await.unwrap();
            if !armed {
                guard.disarm();
            }
            drop(guard);
            if armed {
                assert!(gone(grandchild).await, "an armed guard kills the group");
            } else {
                assert!(running(grandchild), "a disarmed guard leaves it");
                kill_process(grandchild);
            }
        }
    }

    /// What a finished command left running is remembered while it runs, and
    /// ended: asked to stop, killed once the grace is over, and killed at once
    /// when nobody holds the record any more.
    #[tokio::test]
    async fn what_a_finished_command_left_running_is_ended_later() {
        if !can_see_processes() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let leftovers = Arc::new(Leftovers::default());

        let mut child = command("true");
        let guard = KillOnDrop::new(&child);
        child.wait().await.unwrap();
        assert!(!guard.release(Some(&leftovers)), "it left nothing running");

        let leave = async |script: &str, name: &str| {
            let file = dir.path().join(name);
            let mut child = command(&format!("{script} & echo $! > {}", file.display()));
            let guard = KillOnDrop::new(&child);
            child.wait().await.unwrap();
            assert!(guard.release(Some(&leftovers)), "it left a process running");
            pid_in(&file).await
        };
        let ended = leave("sleep 300", "ended").await;
        kill_process(ended);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        while !leftovers.groups.lock_or_recover().is_empty() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "an empty group is forgotten"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        let polite = leave("sleep 300", "polite").await;
        let deaf = leave("sh -c 'trap \"\" TERM; while :; do sleep 1; done'", "deaf").await;
        assert!(running(polite) && running(deaf));
        leftovers.stop(Duration::from_millis(500)).await;
        assert!(gone(polite).await && gone(deaf).await);
        assert!(leftovers.groups.lock_or_recover().is_empty());

        let dropped = leave("sleep 300", "dropped").await;
        drop(leftovers);
        assert!(gone(dropped).await, "it outlived the record of it");
    }
}
