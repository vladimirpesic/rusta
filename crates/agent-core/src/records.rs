use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use lm_bridge::message::Message;
use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;

/// Current record-file schema version.
pub const CURRENT_RECORD_VERSION: u32 = 1;

/// A single event stored in the JSONL record file.
///
/// Replayed in order, the events rebuild the conversation as the session
/// held it: its messages, what `/new` and `/undo` took away, and the system
/// prompt its requests carried.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "data")]
pub enum RecordEvent {
    /// A conversation message (user, assistant, tool, or system).
    Message(Message),
    /// The conversation before this line ended, and the next one begins:
    /// `/new` or `/clear`, or a run that started without resuming the session.
    NewConversation,
    /// The last `turns` turns were undone (`/undo`).
    Undo { turns: usize },
    /// The system prompt the conversation's requests carry from here on.
    SystemPrompt(RecordedPrompt),
}

impl RecordEvent {
    /// The message this event records, if it records one.
    #[must_use]
    pub fn message(&self) -> Option<&Message> {
        match self {
            Self::Message(message) => Some(message),
            _ => None,
        }
    }
}

/// A system prompt as the session's requests carried it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordedPrompt {
    pub text: String,
    /// What the prompt was built from, its folder listings left out: a resume
    /// that builds a prompt with the same fingerprint sends `text` as it was
    /// sent, so the provider's prompt cache still holds the conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
}

/// Envelope written to each JSONL line.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct RecordEnvelope {
    version: u32,
    event: RecordEvent,
}

/// The session state an agent keeps beside its records file, as
/// `<records file>.<kind>.json`: the todo list, goals, active skills, the
/// files it has read, and its scheduled prompts. A resume loads them; an
/// export carries them. A fork does not carry cron tasks — they schedule
/// prompts into this session, so a fork would double-fire the parent's
/// reminders.
pub const SESSION_SIDECARS: [&str; 5] = ["todos", "goals", "skills", "reads", "cron"];

/// The `kind` sidecar ([`SESSION_SIDECARS`]) of the records file `records`.
#[must_use]
pub fn sidecar_path(records: &Path, kind: &str) -> PathBuf {
    let name = records
        .file_name()
        .map_or_else(|| "records.jsonl".into(), |n| n.to_string_lossy());
    records.with_file_name(format!("{name}.{kind}.json"))
}

/// Append-only record store for conversation replay.
#[derive(Debug, Clone)]
pub struct Records {
    path: PathBuf,
    /// This process's view of the file, shared by its clones.
    view: Arc<Mutex<View>>,
}

/// Where a process's view of a records file begins — at its start for a
/// resumed session, at the end it had for a fresh one under the same file —
/// and how long the process last saw the file. A file longer than that was
/// written by another process (see [`crate::session_lock`]).
#[derive(Debug, Default, Clone, Copy)]
struct View {
    base: u64,
    len: u64,
    /// The lines the file had when this process last saw it.
    lines: u64,
    /// The line after which the current conversation begins: that of its
    /// [`RecordEvent::NewConversation`], `0` when it began with the file.
    conversation_line: u64,
    /// A fresh session under a file that already holds a conversation: its
    /// first write begins with a [`RecordEvent::NewConversation`], so that a
    /// resume continues it, not the one before. Written with the first
    /// record, not at startup, so a session that writes nothing ends nothing.
    boundary_due: bool,
}

impl Records {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            view: Arc::default(),
        }
    }

    /// Begin a fresh session's view where the file now ends: what came
    /// before it belongs to earlier conversations under this file, and the
    /// first record this session writes begins a new one.
    pub fn start_fresh(&self) {
        let bytes = std::fs::read(&self.path).unwrap_or_default();
        let len = bytes.len() as u64;
        let lines = line_count(&bytes);
        *self.view.lock().unwrap_or_else(|e| e.into_inner()) = View {
            base: len,
            len,
            lines,
            conversation_line: lines,
            boundary_due: len > 0,
        };
    }

    /// The line after which the current conversation begins in the file:
    /// where a compaction's pointer to the full conversation starts.
    #[must_use]
    pub fn conversation_line(&self) -> u64 {
        let view = *self.view.lock().unwrap_or_else(|e| e.into_inner());
        if view.boundary_due {
            // The boundary still to be written is the line before it.
            view.lines + 1
        } else {
            view.conversation_line
        }
    }

    /// Whether the file is not as long as this process last saw it: another
    /// process wrote the session since.
    #[must_use]
    pub fn appended_elsewhere(&self) -> bool {
        self.file_len() != self.view.lock().unwrap_or_else(|e| e.into_inner()).len
    }

    /// The events of this process's view: those of the whole file for a
    /// resumed session, those since it began for a fresh one, another
    /// process's included.
    pub async fn load_view(&self) -> Result<Vec<RecordEvent>, crate::errors::AgentError> {
        let bytes = match tokio::fs::read(&self.path).await {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(crate::errors::AgentError::Config(e.to_string())),
        };
        let mut view = *self.view.lock().unwrap_or_else(|e| e.into_inner());
        let base = usize::try_from(view.base)
            .unwrap_or(usize::MAX)
            .min(bytes.len());
        let first_line = line_count(&bytes[..base]);
        let (events, boundary) =
            self.parse_events(&String::from_utf8_lossy(&bytes[base..]), first_line);
        view.len = bytes.len() as u64;
        view.lines = line_count(&bytes);
        if let Some(line) = boundary {
            view.conversation_line = line;
            // Another process began a conversation: this one's is not due.
            view.boundary_due = false;
        }
        *self.view.lock().unwrap_or_else(|e| e.into_inner()) = view;
        Ok(Self::migrate(events))
    }

    fn file_len(&self) -> u64 {
        std::fs::metadata(&self.path).map_or(0, |meta| meta.len())
    }

    /// How many damaged lines are named individually before the log switches to
    /// a single summary. A truncated file can be damaged from some point to its
    /// end, and one warning per line would bury everything else.
    const MAX_DAMAGE_WARNINGS: usize = 5;

    /// Append a message to the record file using the current envelope format.
    pub async fn append(&self, message: &Message) -> Result<(), crate::errors::AgentError> {
        self.append_events(std::slice::from_ref(&RecordEvent::Message(message.clone())))
            .await
    }

    /// Append `events` to the record file, in order, using the current
    /// envelope format — after the [`RecordEvent::NewConversation`] a fresh
    /// session's first write begins with ([`Self::start_fresh`]).
    pub async fn append_events(
        &self,
        events: &[RecordEvent],
    ) -> Result<(), crate::errors::AgentError> {
        if events.is_empty() {
            return Ok(());
        }
        let boundary_due = self
            .view
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .boundary_due;
        let mut text = String::new();
        let mut lines = 0u64;
        // Where, counting the lines written here, the last conversation begins.
        let mut began_after = None;
        let boundary = boundary_due.then_some(&RecordEvent::NewConversation);
        for event in boundary.into_iter().chain(events) {
            let envelope = RecordEnvelope {
                version: CURRENT_RECORD_VERSION,
                event: event.clone(),
            };
            text.push_str(&serde_json::to_string(&envelope).map_err(config_error)?);
            text.push('\n');
            lines += 1;
            if matches!(event, RecordEvent::NewConversation) {
                began_after = Some(lines);
            }
        }
        // Private: the records hold the whole conversation.
        let path = self.path.clone();
        let file = tokio::task::spawn_blocking(move || crate::private_fs::open_append(&path))
            .await
            .map_err(config_error)?
            .map_err(config_error)?;
        let mut file = tokio::fs::File::from_std(file);
        file.write_all(text.as_bytes())
            .await
            .map_err(config_error)?;
        // `tokio::fs::File` buffers internally and its documentation warns that
        // dropping one without flushing can lose the write. A record is the only
        // durable trace of a turn — a resumed session reads it back — so the last
        // thing written before the process exits is exactly what must not vanish.
        file.flush().await.map_err(config_error)?;
        let len = file.metadata().await.ok().map(|meta| meta.len());
        let mut view = self.view.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(len) = len {
            view.len = len;
        }
        if let Some(after) = began_after {
            view.conversation_line = view.lines + after;
        }
        view.lines += lines;
        view.boundary_due = false;
        Ok(())
    }

    /// Every message in the file, of every conversation it holds, in order.
    /// This process's view then covers the whole file.
    pub async fn load(&self) -> Result<Vec<Message>, crate::errors::AgentError> {
        Ok(self
            .load_events()
            .await?
            .into_iter()
            .filter_map(|event| match event {
                RecordEvent::Message(message) => Some(message),
                _ => None,
            })
            .collect())
    }

    /// Load every event in the file, transparently migrating older formats.
    /// This process's view then covers the whole file.
    ///
    /// Reads the enveloped format, and plain-message JSONL (one message per
    /// line).
    pub async fn load_events(&self) -> Result<Vec<RecordEvent>, crate::errors::AgentError> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let content = tokio::fs::read_to_string(&self.path)
            .await
            .map_err(|e| crate::errors::AgentError::Config(e.to_string()))?;
        let (events, boundary) = self.parse_events(&content, 0);
        *self.view.lock().unwrap_or_else(|e| e.into_inner()) = View {
            base: 0,
            len: content.len() as u64,
            lines: line_count(content.as_bytes()),
            conversation_line: boundary.unwrap_or(0),
            boundary_due: false,
        };
        Ok(Self::migrate(events))
    }

    /// The events of the record lines `content` holds, a damaged line
    /// skipped with a warning, and the file line of the last
    /// [`RecordEvent::NewConversation`] among them. `first_line` is the
    /// number of lines before `content` in the file.
    fn parse_events(&self, content: &str, first_line: u64) -> (Vec<RecordEvent>, Option<u64>) {
        let mut events = Vec::new();
        let mut boundary = None;
        let mut damaged = 0usize;
        for (number, line) in content.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            match parse_record_line(line) {
                Ok(event) => {
                    if matches!(event, RecordEvent::NewConversation) {
                        boundary = Some(first_line + number as u64 + 1);
                    }
                    events.push(event);
                }
                // One unreadable line must not cost the whole session. A record
                // file is an append log: a process killed mid-write, a full
                // disk, or a hand-edit leaves exactly one damaged line, and
                // failing the load would throw away every intact turn around
                // it. Skipping is safe on the wire because the projector
                // synthesizes a placeholder for any tool call left unanswered
                // and drops any result left orphaned.
                Err(e) => {
                    damaged += 1;
                    if damaged <= Self::MAX_DAMAGE_WARNINGS {
                        tracing::warn!(
                            "skipping unreadable record at {}:{}: {e}",
                            self.path.display(),
                            number + 1
                        );
                    }
                }
            }
        }
        if damaged > 0 {
            tracing::warn!(
                "{damaged} unreadable record(s) skipped in {}; {} loaded",
                self.path.display(),
                events.len()
            );
        }
        (events, boundary)
    }

    /// Migrate a vector of loaded events to the current schema version.
    #[must_use]
    pub fn migrate(events: Vec<RecordEvent>) -> Vec<RecordEvent> {
        // Currently there is only one schema version, so the migration is a
        // no-op. Future versions can rewrite older events here.
        events
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// A failure to write or read the records file, as the agent reports it.
fn config_error(e: impl std::fmt::Display) -> crate::errors::AgentError {
    crate::errors::AgentError::Config(e.to_string())
}

/// The lines `bytes` holds, a last one without its newline counted.
fn line_count(bytes: &[u8]) -> u64 {
    let newlines = bytes.iter().filter(|&&b| b == b'\n').count() as u64;
    newlines + u64::from(bytes.last().is_some_and(|&b| b != b'\n'))
}

fn parse_record_line(line: &str) -> Result<RecordEvent, crate::errors::AgentError> {
    // Try the current enveloped format first.
    if let Ok(envelope) = serde_json::from_str::<RecordEnvelope>(line) {
        return Ok(envelope.event);
    }
    // Fall back to plain-message JSONL.
    let message: Message =
        serde_json::from_str(line).map_err(|e| crate::errors::AgentError::Config(e.to_string()))?;
    Ok(RecordEvent::Message(message))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A write by another process is noticed, and the view reloads it.
    #[tokio::test]
    async fn another_processs_write_is_noticed_and_reloaded() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session.jsonl");
        let ours = Records::new(&path);
        ours.start_fresh();
        assert!(!ours.appended_elsewhere(), "an empty file is as seen");
        ours.append(&Message::user("ours")).await.unwrap();
        assert!(!ours.appended_elsewhere(), "our own write is seen");

        Records::new(&path)
            .append(&Message::assistant_text("theirs"))
            .await
            .unwrap();
        assert!(ours.appended_elsewhere());
        let view = ours.load_view().await.unwrap();
        let texts: Vec<String> = view
            .iter()
            .filter_map(RecordEvent::message)
            .map(Message::text_content)
            .collect();
        assert_eq!(texts, ["ours", "theirs"]);
        assert!(!ours.appended_elsewhere(), "the reload is the new view");
        // The clone the context keeps shares the view.
        assert!(!ours.clone().appended_elsewhere());
    }

    /// A fresh session's view begins where the file ended; a loaded one
    /// covers the whole file.
    #[tokio::test]
    async fn a_view_begins_where_its_session_does() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session.jsonl");
        let earlier = Records::new(&path);
        earlier
            .append(&Message::user("an earlier session"))
            .await
            .unwrap();

        let fresh = Records::new(&path);
        fresh.start_fresh();
        earlier
            .append(&Message::user("another process"))
            .await
            .unwrap();
        let view = fresh.load_view().await.unwrap();
        assert_eq!(
            view,
            [RecordEvent::Message(Message::user("another process"))]
        );

        let resumed = Records::new(&path);
        assert_eq!(resumed.load().await.unwrap().len(), 2);
        assert!(!resumed.appended_elsewhere());
        assert_eq!(resumed.load_view().await.unwrap().len(), 2);
    }
    use lm_bridge::message::Message;

    #[tokio::test]
    async fn test_append_and_load_writes_envelope() {
        let temp = tempfile::tempdir().unwrap();
        let records = Records::new(temp.path().join("records.jsonl"));

        records.append(&Message::user("hello")).await.unwrap();
        records
            .append(&Message::assistant_text("hi there"))
            .await
            .unwrap();

        let loaded = records.load().await.unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].text_content(), "hello");
        assert_eq!(loaded[1].text_content(), "hi there");

        let raw = tokio::fs::read_to_string(records.path()).await.unwrap();
        for line in raw.lines() {
            let envelope: RecordEnvelope = serde_json::from_str(line).unwrap();
            assert_eq!(envelope.version, CURRENT_RECORD_VERSION);
        }
    }

    #[tokio::test]
    async fn test_load_legacy_plain_messages() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("records.jsonl");
        let legacy = [
            serde_json::to_string(&Message::user("legacy user")).unwrap(),
            serde_json::to_string(&Message::assistant_text("legacy assistant")).unwrap(),
        ]
        .join("\n");
        tokio::fs::write(&path, legacy).await.unwrap();

        let records = Records::new(path);
        let loaded = records.load().await.unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].text_content(), "legacy user");
        assert_eq!(loaded[1].text_content(), "legacy assistant");
    }

    #[tokio::test]
    async fn test_migrate_is_identity_for_current_events() {
        let events = vec![
            RecordEvent::Message(Message::user("hello")),
            RecordEvent::Message(Message::assistant_text("world")),
        ];
        let migrated = Records::migrate(events.clone());
        assert_eq!(migrated.len(), 2);
    }

    /// A record file is an append log: a process killed mid-write, a full disk,
    /// or a hand-edit damages one line. Failing the whole load would throw away
    /// every intact turn around it — the session becomes unresumable because of
    /// one bad byte.
    #[tokio::test]
    async fn a_damaged_line_does_not_cost_the_whole_session() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("records.jsonl");
        let records = Records::new(path.clone());
        records.append(&Message::user("first")).await.unwrap();
        records
            .append(&Message::assistant_text("second"))
            .await
            .unwrap();

        // Simulate a torn write: append a truncated line, then a good one.
        let mut raw = tokio::fs::read_to_string(&path).await.unwrap();
        raw.push_str("{\"version\":1,\"event\":{\"type\":\"Mess\n");
        tokio::fs::write(&path, raw).await.unwrap();
        records.append(&Message::user("third")).await.unwrap();

        let loaded = records
            .load()
            .await
            .expect("a damaged line must not fail the load");
        let texts: Vec<String> = loaded.iter().map(|m| m.text_content()).collect();
        assert_eq!(
            texts,
            vec!["first", "second", "third"],
            "every intact record must survive the damaged one"
        );
    }

    /// A fresh session under a file that holds a conversation begins its
    /// first write with a new-conversation mark; one that writes nothing
    /// leaves the file as it was.
    #[tokio::test]
    async fn a_fresh_sessions_first_write_begins_a_new_conversation() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session.jsonl");
        Records::new(&path)
            .append(&Message::user("before"))
            .await
            .unwrap();

        let idle = Records::new(&path);
        idle.start_fresh();
        assert_eq!(Records::new(&path).load_events().await.unwrap().len(), 1);

        let fresh = Records::new(&path);
        fresh.start_fresh();
        assert_eq!(fresh.conversation_line(), 2, "the mark will be line 2");
        fresh.append(&Message::user("after")).await.unwrap();
        fresh.append(&Message::user("again")).await.unwrap();
        assert_eq!(
            Records::new(&path).load_events().await.unwrap(),
            [
                RecordEvent::Message(Message::user("before")),
                RecordEvent::NewConversation,
                RecordEvent::Message(Message::user("after")),
                RecordEvent::Message(Message::user("again")),
            ],
            "one mark, before the first write alone"
        );
        assert_eq!(fresh.conversation_line(), 2);

        let first = Records::new(temp.path().join("new.jsonl"));
        first.start_fresh();
        first.append(&Message::user("only")).await.unwrap();
        assert_eq!(
            first.load_events().await.unwrap(),
            [RecordEvent::Message(Message::user("only"))],
            "an empty file needs no mark"
        );
    }

    /// Every kind of event reads back as it was written, and the line of
    /// the last new conversation is where the current one begins.
    #[tokio::test]
    async fn events_round_trip_and_the_last_conversation_is_located() {
        let temp = tempfile::tempdir().unwrap();
        let records = Records::new(temp.path().join("records.jsonl"));
        let events = vec![
            RecordEvent::SystemPrompt(RecordedPrompt {
                text: "You are Rusta.".to_string(),
                fingerprint: Some("abc".to_string()),
            }),
            RecordEvent::Message(Message::user("one")),
            RecordEvent::Undo { turns: 1 },
            RecordEvent::NewConversation,
            RecordEvent::SystemPrompt(RecordedPrompt {
                text: "You are Rusta.".to_string(),
                fingerprint: None,
            }),
            RecordEvent::Message(Message::user("two")),
        ];
        records.append_events(&events).await.unwrap();
        assert_eq!(records.conversation_line(), 4);

        let loaded = Records::new(records.path());
        assert_eq!(loaded.load_events().await.unwrap(), events);
        assert_eq!(loaded.conversation_line(), 4);
        let texts: Vec<String> = loaded
            .load()
            .await
            .unwrap()
            .iter()
            .map(Message::text_content)
            .collect();
        assert_eq!(texts, ["one", "two"], "every conversation's messages");
    }

    /// The last line is the one a killed process truncates.
    #[tokio::test]
    async fn a_truncated_final_line_is_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("records.jsonl");
        let records = Records::new(path.clone());
        records.append(&Message::user("kept")).await.unwrap();
        let mut raw = tokio::fs::read_to_string(&path).await.unwrap();
        raw.push_str("{\"version\":1,\"eve");
        tokio::fs::write(&path, raw).await.unwrap();

        let loaded = records.load().await.expect("must load");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].text_content(), "kept");
    }
}
