//! A reader that goes away — `rusta -p "…" | head -2` — ends the output, not
//! the run: the turn finishes and is recorded.

#![cfg(unix)]

use std::process::{Command, Stdio};

use assert_cmd::cargo::CommandCargoExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[tokio::test]
async fn a_run_outlives_the_reader_of_its_output() {
    let server = MockServer::start().await;
    let events = [
        r#"{"choices":[{"index":0,"delta":{"role":"assistant","content":"One.\nTwo.\n"}}]}"#,
        r#"{"choices":[{"index":0,"delta":{"content":"Three."},"finish_reason":"stop"}]}"#,
        "[DONE]",
    ]
    .map(|event| format!("data: {event}\n\n"))
    .concat();
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(events, "text/event-stream"))
        .mount(&server)
        .await;

    let home = tempfile::tempdir().unwrap();
    let repo = tempfile::tempdir().unwrap();
    for stream_json in [false, true] {
        let records = home.path().join(format!("{stream_json}.jsonl"));
        let mut command = Command::cargo_bin("rusta").expect("rusta binary");
        command
            .env_clear()
            .env("HOME", home.path())
            .env("XDG_CONFIG_HOME", home.path().join(".config"))
            .env("XDG_DATA_HOME", home.path().join(".local/share"))
            .env("XDG_CACHE_HOME", home.path().join(".cache"))
            .env("PATH", "")
            .env("RUSTA_API_KEY", "sk-test")
            .current_dir(repo.path())
            .args(["--provider", "openai", "--model", "test"])
            .args(["--base-url", &server.uri()])
            .arg("--records")
            .arg(&records)
            .args(["-p", "count to three"])
            .args(stream_json.then_some("--stream-json"))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().expect("rusta starts");
        // Both readers are gone before a word is written.
        drop(child.stdout.take());
        drop(child.stderr.take());

        let status = tokio::task::spawn_blocking(move || child.wait())
            .await
            .unwrap()
            .expect("the run exits");
        assert!(status.success(), "stream_json {stream_json}: {status}");
        let recorded = std::fs::read_to_string(&records).expect("the turn is recorded");
        assert!(recorded.contains("Three."), "{recorded}");
    }
}
