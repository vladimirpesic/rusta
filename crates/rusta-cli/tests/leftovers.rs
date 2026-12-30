//! What a session's commands still run when Rusta exits: background tasks end
//! with it, and so does what a finished command left running (`server &`),
//! unless `--keep-processes-on-exit` lets that go on.

#![cfg(unix)]

use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use assert_cmd::cargo::CommandCargoExt;
use serde_json::{Value, json};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// A generation that leaves one process running, its id in `left`, and starts
/// a background task, its id in `task`.
fn two_processes() -> String {
    let call = |index: u32, arguments: Value| {
        json!({
            "index": index,
            "id": format!("call_{index}"),
            "type": "function",
            "function": {"name": "bash", "arguments": arguments.to_string()},
        })
    };
    let calls = [
        call(
            0,
            json!({"command": "sleep 300 > /dev/null 2>&1 & echo $! > left"}),
        ),
        call(
            1,
            json!({
                "command": "echo $$ > task; exec sleep 300",
                "run_in_background": true,
                "description": "a sleeper",
            }),
        ),
    ];
    let chunk = |delta: Value, finish: Value| {
        json!({
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "kimi-for-coding",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })
    };
    format!(
        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        chunk(
            json!({"role": "assistant", "tool_calls": calls}),
            Value::Null
        ),
        chunk(json!({}), json!("tool_calls")),
    )
}

/// The process id a command wrote to `file`.
async fn pid_in(file: &Path) -> String {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let written = std::fs::read_to_string(file).unwrap_or_default();
        if written.ends_with('\n') {
            return written.trim().to_string();
        }
        assert!(Instant::now() < deadline, "nothing in {}", file.display());
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Whether the process `pid` runs; one that ended and is not yet collected
/// does not.
fn running(pid: &str) -> bool {
    let state = Command::new("ps")
        .args(["-o", "stat=", "-p", pid])
        .output()
        .expect("ps runs");
    let state = String::from_utf8_lossy(&state.stdout).trim().to_string();
    !state.is_empty() && !state.starts_with('Z')
}

/// Set `command` up as the session this file runs: an isolated home and
/// repository, the mock server's address, and the prompt that starts both
/// processes.
fn isolated(command: &mut Command, home: &Path, repo: &Path, server: &MockServer, args: &[&str]) {
    command
        .env_clear()
        .env("HOME", home)
        .env("XDG_CONFIG_HOME", home.join(".config"))
        .env("XDG_DATA_HOME", home.join(".local/share"))
        .env("XDG_CACHE_HOME", home.join(".cache"))
        .env("PATH", "/usr/bin:/bin")
        .env("RUSTA_API_KEY", "sk-test")
        .current_dir(repo)
        .args(["--provider", "kimi", "--base-url", &server.uri(), "--yes"])
        .args(args)
        .args(["-p", "start both"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
}

/// Run a session that leaves both processes and then gets `answer`; `signal`
/// ends it while it waits for that. Returns how it exited and whether the
/// process left running and the background task run on.
async fn session(
    answer: ResponseTemplate,
    args: &[&str],
    signal: Option<&str>,
) -> (ExitStatus, bool, bool) {
    let server = MockServer::start().await;
    let completions = || Mock::given(method("POST")).and(path("/chat/completions"));
    completions()
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(two_processes()),
        )
        .up_to_n_times(1)
        .mount(&server)
        .await;
    completions().respond_with(answer).mount(&server).await;
    let home = tempfile::tempdir().unwrap();
    let repo = tempfile::tempdir().unwrap();
    let mut command = Command::cargo_bin("rusta").expect("rusta binary");
    isolated(&mut command, home.path(), repo.path(), &server, args);
    let mut child = command.spawn().expect("rusta starts");
    let left = pid_in(&repo.path().join("left")).await;
    let task = pid_in(&repo.path().join("task")).await;
    if let Some(signal) = signal {
        assert!(running(&left) && running(&task));
        let sent = Command::new("kill")
            .args([signal, &child.id().to_string()])
            .status()
            .expect("kill runs");
        assert!(sent.success());
    }
    let status = tokio::task::spawn_blocking(move || child.wait())
        .await
        .unwrap()
        .expect("the run exits");
    let ran_on = (status, running(&left), running(&task));
    for pid in [left, task] {
        let _ = Command::new("kill")
            .args(["-KILL", &pid])
            .stderr(Stdio::null())
            .status();
    }
    ran_on
}

#[tokio::test]
async fn what_commands_left_running_ends_with_a_failed_run() {
    let refused = ResponseTemplate::new(400).set_body_string("no");
    let (status, left, task) = session(refused, &[], None).await;
    assert_eq!(status.code(), Some(1));
    assert!(!left, "the process left running outlived Rusta");
    assert!(!task, "the background task outlived Rusta");
}

#[tokio::test]
async fn what_commands_left_running_can_be_kept() {
    let refused = ResponseTemplate::new(400).set_body_string("no");
    let (_, left, task) = session(refused, &["--keep-processes-on-exit"], None).await;
    assert!(left, "the process left running was ended");
    assert!(!task, "the background task outlived Rusta");
}

/// The signals of a stopped container and of a closed terminal.
#[tokio::test]
async fn what_commands_left_running_ends_with_a_run_stopped_from_outside() {
    for signal in ["-TERM", "-HUP"] {
        let late = ResponseTemplate::new(200).set_delay(Duration::from_secs(120));
        let (status, left, task) = session(late, &[], Some(signal)).await;
        assert!(status.code().is_some(), "{signal} killed Rusta: {status}");
        assert!(!left, "{signal}: the process left running outlived Rusta");
        assert!(!task, "{signal}: the background task outlived Rusta");
    }
}

/// A run started to ignore SIGHUP, as `nohup` starts one, lives through it; a
/// SIGTERM after it still ends the run and what it left running.
#[tokio::test]
async fn what_commands_left_running_survives_a_hangup_it_ignores() {
    let server = MockServer::start().await;
    let completions = || Mock::given(method("POST")).and(path("/chat/completions"));
    completions()
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(two_processes()),
        )
        .up_to_n_times(1)
        .mount(&server)
        .await;
    let late = ResponseTemplate::new(200).set_delay(Duration::from_secs(120));
    completions().respond_with(late).mount(&server).await;
    let home = tempfile::tempdir().unwrap();
    let repo = tempfile::tempdir().unwrap();
    let rusta = Command::cargo_bin("rusta").expect("rusta binary");
    // What `nohup` does before exec: SIGHUP ignored, which the run inherits.
    // The `exec` keeps the pid, so the signals below reach Rusta itself.
    let mut command = Command::new("sh");
    command
        .arg("-c")
        .arg("trap '' HUP; exec \"$0\" \"$@\"")
        .arg(rusta.get_program());
    isolated(&mut command, home.path(), repo.path(), &server, &[]);
    let mut child = command.spawn().expect("rusta starts");
    let left = pid_in(&repo.path().join("left")).await;
    let task = pid_in(&repo.path().join("task")).await;

    let sent = Command::new("kill")
        .args(["-HUP", &child.id().to_string()])
        .status()
        .expect("kill runs");
    assert!(sent.success());
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        assert!(
            child.try_wait().expect("the run is checked").is_none(),
            "-HUP ended a run started to ignore it"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let sent = Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .expect("kill runs");
    assert!(sent.success());
    let status = tokio::task::spawn_blocking(move || child.wait())
        .await
        .unwrap()
        .expect("the run exits");
    assert!(status.code().is_some(), "-TERM killed Rusta: {status}");
    assert!(!running(&left), "the process left running outlived Rusta");
    assert!(!running(&task), "the background task outlived Rusta");
    for pid in [left, task] {
        let _ = Command::new("kill")
            .args(["-KILL", &pid])
            .stderr(Stdio::null())
            .status();
    }
}
