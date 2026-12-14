//! The language server's word on the files the agent just wrote or edited.
//!
//! After `write_file` or `edit_file` changes a file, the session's
//! diagnostics tool — Devscriptor's `get_diagnostics`, when the session has
//! it ([`crate::agent_loop::types::ExecutableToolContext::diagnostics_tool`])
//! — is asked for the file's errors, and the agent hears them with the call's
//! result, so a change that broke the build is fixed at once instead of after
//! a test run. It costs nothing when there is nothing to say: a file without
//! errors adds no words, unless it had some the agent was told of, when it
//! hears they are gone. What the agent hears is also told the front-end, as a
//! [`ToolEvent::LanguageServer`].
//!
//! The errors told are those the agent's changes brought: before the first
//! change to a file, the server is asked what it finds in the file as it is
//! ([`note_before_change`]), and errors it found then are left out of what
//! it says after, only counted. A file the agent creates had none. When the
//! server cannot tell in time, every error is told.
//!
//! The check waits [`EDIT_CHECK_WAIT`] at most. A language server that takes
//! longer — one starting, one analysing a file for the first time — answers
//! with the next step instead. When the model ends its turn while a check
//! still runs, the end waits for it, [`TURN_END_WAIT`] at most, and an error
//! it finds keeps the turn going one more step: otherwise the turn would end
//! with the file broken and nobody told. A check still running when the next
//! turn starts, or when the file is changed again, is dropped. Errors only, never
//! warnings, and never an answer the server gave for an older text of the file
//! (`stale`). The tool is called only where the agent could call it without
//! asking: it reads only, and no rule or answer of the session refuses it or
//! asks about it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::task::JoinHandle;

use crate::agent_loop::types::{ExecutableTool, ExecutableToolContext, ToolEvent, ToolEventSender};
use crate::permissions::{PermissionEngine, PolicyCheck};
use crate::sync::LockExt;
use crate::tools::ToolRegistry;

/// The longest a call's result waits for the check of the file it changed.
pub const EDIT_CHECK_WAIT: Duration = Duration::from_secs(3);
/// The longest the end of a turn waits for the checks still running.
pub const TURN_END_WAIT: Duration = Duration::from_secs(15);
/// The longest the first change to a file waits for the server's word on the
/// file as it was ([`note_before_change`]): long enough for a language server
/// that starts on that first check, and analyses a large file under load.
pub const BEFORE_CHANGE_WAIT: Duration = Duration::from_secs(15);
/// How long a check lets a server that pushes its diagnostics take, where
/// the tool takes the bound.
const PUSH_WAIT_MS: u64 = 10_000;
/// The most errors one file's words list.
const ERRORS_SHOWN: usize = 20;

/// An error the server reports: where it is, and what it says.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FoundError {
    /// `path:line:column`, counted from 1.
    at: String,
    /// Its message, and its source and code where the server gives them:
    /// `mismatched types [rustc E0308]`. The same error says the same
    /// wherever lines above it move it.
    says: String,
}

impl FoundError {
    /// The error as the agent is told it: `path:line:column: message [source code]`.
    fn line(&self) -> String {
        format!("{}: {}", self.at, self.says)
    }
}

/// A check's answer: the file's errors, or `None` when the server's answer
/// says nothing of the file as it is now.
type Answer = Option<Vec<FoundError>>;

/// One agent's checks: those still running, what it was told, and what the
/// files it changed held before.
#[derive(Debug, Default)]
pub struct EditChecks {
    /// The checks still running, by file.
    pending: HashMap<PathBuf, JoinHandle<Answer>>,
    /// The files the agent was told have errors, and how many.
    told: HashMap<PathBuf, usize>,
    /// For each file the agent set about changing, what the server said of
    /// it before the first change: what each of its errors says, none for a
    /// file the agent created; `None` when the server could not tell in time.
    before: HashMap<PathBuf, Option<Vec<String>>>,
}

/// What the agent hears of a file: the words, and whether they tell of
/// errors its changes brought.
struct Words {
    text: String,
    errors: bool,
}

impl EditChecks {
    /// Drop the checks still running: their answers would come after the turn
    /// they were for.
    pub fn drop_pending(&mut self) {
        for (_, check) in self.pending.drain() {
            check.abort();
        }
    }

    /// Keep `check` of `path` running, for a later step; an earlier check of
    /// the file is dropped.
    fn keep(&mut self, path: PathBuf, check: JoinHandle<Answer>) {
        if let Some(earlier) = self.pending.insert(path, check) {
            earlier.abort();
        }
    }

    /// Drop the check of `path` still running: the file changed again.
    fn drop_check(&mut self, path: &Path) {
        if let Some(check) = self.pending.remove(path) {
            check.abort();
        }
    }

    /// Every check still running, taken out.
    fn take_all(&mut self) -> Vec<(PathBuf, JoinHandle<Answer>)> {
        self.pending.drain().collect()
    }

    /// The checks that have finished, taken out of those running.
    fn take_finished(&mut self) -> Vec<(PathBuf, JoinHandle<Answer>)> {
        let finished: Vec<PathBuf> = self
            .pending
            .iter()
            .filter(|(_, check)| check.is_finished())
            .map(|(path, _)| path.clone())
            .collect();
        finished
            .into_iter()
            .filter_map(|path| self.pending.remove_entry(&path))
            .collect()
    }

    /// What the agent is to hear of `path` (shown as `shown`) from `answer`:
    /// the errors its changes brought, the others counted; that they are
    /// gone, when it was told of some; or nothing.
    fn words(&mut self, path: &Path, shown: &str, answer: Answer) -> Option<Words> {
        let errors = answer?;
        let before = self.before.get(path).and_then(Option::as_deref);
        let (errors, earlier) = match before {
            Some(before) => brought(errors, before),
            None => (errors, 0),
        };
        let new = if before.is_some() { "new " } else { "" };
        if errors.is_empty() {
            return self.told.remove(path).map(|_| Words {
                text: format!("The language server reports no {new}errors in {shown} now."),
                errors: false,
            });
        }
        self.told.insert(path.to_path_buf(), errors.len());
        let noun = if errors.len() == 1 { "error" } else { "errors" };
        let besides = match earlier {
            0 => String::new(),
            1 => ", besides the 1 it had before your changes".to_string(),
            n => format!(", besides the {n} it had before your changes"),
        };
        let mut text = format!(
            "The language server reports {} {new}{noun} in {shown} as it is now{besides}:",
            errors.len()
        );
        for error in errors.iter().take(ERRORS_SHOWN) {
            text.push('\n');
            text.push_str(&error.line());
        }
        if errors.len() > ERRORS_SHOWN {
            text.push_str(&format!("\n… and {} more.", errors.len() - ERRORS_SHOWN));
        }
        Some(Words { text, errors: true })
    }
}

/// The errors of `errors` that `before` did not have, and how many it had:
/// each error `before` lists answers for one that says the same.
fn brought(errors: Vec<FoundError>, before: &[String]) -> (Vec<FoundError>, usize) {
    let mut left: HashMap<&str, usize> = HashMap::new();
    for says in before {
        *left.entry(says.as_str()).or_default() += 1;
    }
    let mut earlier = 0;
    let brought = errors
        .into_iter()
        .filter(|error| match left.get_mut(error.says.as_str()) {
            Some(count) if *count > 0 => {
                *count -= 1;
                earlier += 1;
                false
            }
            _ => true,
        })
        .collect();
    (brought, earlier)
}

/// The diagnostics tool of `ctx`'s agent, when it has one it may call for
/// `path` unasked: in its `registry`, reading only, and allowed by
/// `permissions` as a call of it would be, without a question.
fn usable_tool(
    ctx: &ExecutableToolContext,
    registry: &std::sync::Mutex<ToolRegistry>,
    permissions: &PermissionEngine,
    path: &Path,
) -> Option<Arc<dyn ExecutableTool>> {
    let name = ctx.diagnostics_tool.as_deref()?;
    let tool = registry.lock_or_recover().get(name)?;
    if !tool.is_read_only() {
        return None;
    }
    let arguments = arguments(tool.as_ref(), path);
    let allowed = match permissions.check_policy(name, &arguments, ctx) {
        PolicyCheck::Allow => true,
        PolicyCheck::Deny | PolicyCheck::Prompt { .. } => false,
        PolicyCheck::NoMatch => {
            let rule = tool.approval_rule(&arguments);
            rule == "silent" || permissions.is_allowed(name, rule, &arguments, ctx)
        }
    };
    allowed.then_some(tool)
}

/// The arguments the check passes: the file, and, where the tool takes them,
/// errors alone and a bound on the wait.
fn arguments(tool: &dyn ExecutableTool, path: &Path) -> Value {
    let properties = &tool.tool_definition().parameters["properties"];
    let mut arguments = json!({ "file_path": path.display().to_string() });
    if properties.get("severity").is_some() {
        arguments["severity"] = json!("error");
    }
    if properties.get("wait_ms").is_some() {
        arguments["wait_ms"] = json!(PUSH_WAIT_MS);
    }
    arguments
}

/// Ask `tool` for the errors of `path`.
async fn check(tool: Arc<dyn ExecutableTool>, ctx: ExecutableToolContext, path: PathBuf) -> Answer {
    let arguments = arguments(tool.as_ref(), &path);
    let result = tool.execute(arguments, &ctx, "edit-check").await;
    if result.is_error {
        return None;
    }
    errors_of(&result.text_content(), &shown(&path, &ctx.cwd))
}

/// The errors in a diagnostics tool's answer, each at `shown:line:column`;
/// `None` when the answer is not one, or is `stale`, or is `checking`
/// without errors: the server's check of the file had yet to end, so no
/// errors is not a clean file. A diagnostic without a severity counts as an
/// error, as editors take it.
fn errors_of(answer: &str, shown: &str) -> Answer {
    let answer: Value = serde_json::from_str(answer.trim()).ok()?;
    if answer["stale"] == Value::Bool(true) {
        return None;
    }
    let diagnostics = answer["diagnostics"].as_array()?;
    let errors: Vec<FoundError> = diagnostics
        .iter()
        .filter(|d| matches!(d["severity"].as_str(), None | Some("error")))
        .map(|d| {
            let start = &d["range"]["start"];
            let line = start["line"].as_u64().map_or(1, |line| line + 1);
            let column = start["character"].as_u64().map_or(1, |c| c + 1);
            let message = d["message"].as_str().unwrap_or_default().trim();
            let label: Vec<&str> = [d["source"].as_str(), d["code"].as_str()]
                .into_iter()
                .flatten()
                .collect();
            FoundError {
                at: format!("{shown}:{line}:{column}"),
                says: if label.is_empty() {
                    message.to_string()
                } else {
                    format!("{message} [{}]", label.join(" "))
                },
            }
        })
        .collect();
    (!errors.is_empty() || answer["checking"] != Value::Bool(true)).then_some(errors)
}

/// `path` as the agent's words name it: relative to `cwd` when inside it.
fn shown(path: &Path, cwd: &Path) -> String {
    let cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
    path.strip_prefix(&cwd)
        .unwrap_or(path)
        .display()
        .to_string()
}

/// Tell the front-end what the agent hears: `text`, with the result of the
/// call `id` names, or in a note of its own.
fn tell(events: Option<&ToolEventSender>, id: Option<&str>, text: &str) {
    if let Some(events) = events {
        events(ToolEvent::LanguageServer {
            id: id.map(str::to_string),
            text: text.to_string(),
        });
    }
}

/// Before calls change the files `to_change` — each file a call is about to
/// write or edit — note what the diagnostics tool in `registry`, that
/// `permissions` lets run unasked, finds in those the agent has not set
/// about changing before, waiting [`BEFORE_CHANGE_WAIT`] at most: the errors
/// the checks after will leave out ([`EditChecks::words`]). A file that does
/// not exist has none. One the server does not answer for in time is noted
/// as unknown, and every error found in it after is told.
pub async fn note_before_change(
    ctx: &ExecutableToolContext,
    registry: &std::sync::Mutex<ToolRegistry>,
    permissions: &PermissionEngine,
    to_change: Vec<PathBuf>,
) {
    let mut checks = Vec::new();
    for path in to_change {
        let mut edit_checks = ctx.edit_checks.lock_or_recover();
        if edit_checks.before.contains_key(&path) {
            continue;
        }
        if !path.exists() {
            edit_checks.before.insert(path, Some(Vec::new()));
            continue;
        }
        drop(edit_checks);
        let Some(tool) = usable_tool(ctx, registry, permissions, &path) else {
            continue;
        };
        // Noted as unknown at once, so the path is checked once.
        ctx.edit_checks
            .lock_or_recover()
            .before
            .insert(path.clone(), None);
        let check = tokio::spawn(check(tool, ctx.clone(), path.clone()));
        checks.push((path, check));
    }
    let deadline = tokio::time::Instant::now() + BEFORE_CHANGE_WAIT;
    for (path, mut check) in checks {
        let errors = match tokio::time::timeout_at(deadline, &mut check).await {
            Ok(answer) => answer.ok().flatten(),
            Err(_) => {
                // An answer that came after the change would count the
                // change's errors as the file's own.
                check.abort();
                None
            }
        };
        let before = errors.map(|errors| errors.into_iter().map(|error| error.says).collect());
        ctx.edit_checks
            .lock_or_recover()
            .before
            .insert(path, before);
    }
}

/// Check the files the calls `changed` (each call's id and the file it
/// wrote) changed, with the diagnostics tool in `registry` that
/// `permissions` lets run unasked, waiting [`EDIT_CHECK_WAIT`] at most: the
/// words for each call's result, by call id, also told `events`. A check
/// not done by then keeps running, for [`later_words`].
pub async fn check_changed(
    ctx: &ExecutableToolContext,
    registry: &std::sync::Mutex<ToolRegistry>,
    permissions: &PermissionEngine,
    changed: Vec<(String, PathBuf)>,
    events: Option<&ToolEventSender>,
) -> HashMap<String, String> {
    let mut checks = Vec::new();
    for (id, path) in changed {
        ctx.edit_checks.lock_or_recover().drop_check(&path);
        let Some(tool) = usable_tool(ctx, registry, permissions, &path) else {
            continue;
        };
        let check = tokio::spawn(check(tool, ctx.clone(), path.clone()));
        checks.push((id, path, check));
    }
    let deadline = tokio::time::Instant::now() + EDIT_CHECK_WAIT;
    let mut said = HashMap::new();
    for (id, path, mut check) in checks {
        match tokio::time::timeout_at(deadline, &mut check).await {
            Ok(answer) => {
                let words = ctx.edit_checks.lock_or_recover().words(
                    &path,
                    &shown(&path, &ctx.cwd),
                    answer.ok().flatten(),
                );
                if let Some(words) = words {
                    tell(events, Some(&id), &words.text);
                    said.insert(id, words.text);
                }
            }
            Err(_) => ctx.edit_checks.lock_or_recover().keep(path, check),
        }
    }
    said
}

/// At the end of a turn, the checks still running, waited for
/// [`TURN_END_WAIT`] at most, or until `cancel`: their note, when one found
/// errors the agent's changes brought, which is worth one more step of the
/// turn; it is told `events` too. A check that only says errors are gone is
/// told with them, and is not worth a step alone.
pub async fn errors_at_turn_end(
    ctx: &ExecutableToolContext,
    cancel: &tokio_util::sync::CancellationToken,
    events: Option<&ToolEventSender>,
) -> Option<String> {
    let pending = ctx.edit_checks.lock_or_recover().take_all();
    if pending.is_empty() {
        return None;
    }
    let deadline = tokio::time::Instant::now() + TURN_END_WAIT;
    let mut said = Vec::new();
    let mut errors_found = false;
    for (path, mut check) in pending {
        let answer = tokio::select! {
            finished = tokio::time::timeout_at(deadline, &mut check) => {
                finished.ok().and_then(Result::ok).flatten()
            }
            () = cancel.cancelled() => None,
        };
        if !check.is_finished() {
            check.abort();
        }
        let words = ctx
            .edit_checks
            .lock_or_recover()
            .words(&path, &shown(&path, &ctx.cwd), answer);
        if let Some(words) = words {
            errors_found |= words.errors;
            said.push(words.text);
        }
    }
    errors_found.then(|| note(events, &said))
}

/// The note that carries `said`, the words of checks that answered after
/// their calls' results went out, told `events` as the model will hear them.
fn note(events: Option<&ToolEventSender>, said: &[String]) -> String {
    tell(events, None, &said.join("\n\n"));
    format!(
        "<system-reminder>\nThe language server answered after the results of your latest \
         changes:\n{}\n</system-reminder>",
        said.join("\n\n")
    )
}

/// The words of the checks that finished since their calls' results went
/// out, as a note for the next request, told `events` too; `None` when none
/// has anything to say.
pub async fn later_words(
    ctx: &ExecutableToolContext,
    events: Option<&ToolEventSender>,
) -> Option<String> {
    let finished = ctx.edit_checks.lock_or_recover().take_finished();
    let mut said = Vec::new();
    for (path, check) in finished {
        let answer = check.await.ok().flatten();
        let words = ctx
            .edit_checks
            .lock_or_recover()
            .words(&path, &shown(&path, &ctx.cwd), answer);
        said.extend(words.map(|words| words.text));
    }
    (!said.is_empty()).then(|| note(events, &said))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(at: &str, says: &str) -> FoundError {
        FoundError {
            at: at.to_string(),
            says: says.to_string(),
        }
    }

    #[test]
    fn errors_are_read_from_the_answer_and_a_stale_answer_says_nothing() {
        let answer = json!({ "diagnostics": [
            { "range": { "start": { "line": 11, "character": 4 } }, "severity": "error",
              "message": "mismatched types", "source": "rustc", "code": "E0308" },
            { "range": { "start": { "line": 2, "character": 0 } }, "severity": "warning",
              "message": "unused variable" },
            { "range": { "start": { "line": 20, "character": 0 } }, "message": "no severity" }
        ]})
        .to_string();
        assert_eq!(
            errors_of(&answer, "src/main.rs"),
            Some(vec![
                found("src/main.rs:12:5", "mismatched types [rustc E0308]"),
                found("src/main.rs:21:1", "no severity"),
            ])
        );
        let stale = json!({ "diagnostics": [], "stale": true }).to_string();
        assert_eq!(errors_of(&stale, "a.rs"), None);
        assert_eq!(errors_of("not json", "a.rs"), None);
        // A check still running: its errors so far are told, no errors is
        // nothing known.
        let checking = |diagnostics: Value| {
            json!({ "diagnostics": diagnostics, "checking": true }).to_string()
        };
        assert_eq!(errors_of(&checking(json!([])), "a.rs"), None);
        let broken = json!([{
            "range": { "start": { "line": 0, "character": 0 } },
            "severity": "error", "message": "broken"
        }]);
        assert_eq!(
            errors_of(&checking(broken), "a.rs"),
            Some(vec![found("a.rs:1:1", "broken")])
        );
        assert_eq!(
            errors_of(&json!({ "diagnostics": [] }).to_string(), "a.rs"),
            Some(vec![])
        );
    }

    /// Errors are told; their going is told once, and only after errors were.
    #[test]
    fn errors_and_their_going_are_told() {
        let mut checks = EditChecks::default();
        let path = Path::new("/w/a.rs");
        let text = |words: Option<Words>| words.map(|words| words.text);
        assert_eq!(text(checks.words(path, "a.rs", Some(Vec::new()))), None);
        let told = checks
            .words(path, "a.rs", Some(vec![found("a.rs:1:1", "broken")]))
            .unwrap();
        assert!(told.errors);
        assert_eq!(
            told.text,
            "The language server reports 1 error in a.rs as it is now:\na.rs:1:1: broken"
        );
        assert_eq!(
            text(checks.words(path, "a.rs", None)),
            None,
            "unknown says nothing"
        );
        let gone = checks.words(path, "a.rs", Some(Vec::new())).unwrap();
        assert!(!gone.errors);
        assert_eq!(
            gone.text,
            "The language server reports no errors in a.rs now."
        );
        assert_eq!(text(checks.words(path, "a.rs", Some(Vec::new()))), None);

        let many: Vec<FoundError> = (0..25)
            .map(|i| found("a.rs:1:1", &format!("e{i}")))
            .collect();
        let told = checks.words(path, "a.rs", Some(many)).unwrap().text;
        assert!(told.starts_with("The language server reports 25 errors in a.rs"));
        assert!(told.ends_with("a.rs:1:1: e19\n… and 5 more."), "{told}");
    }

    /// The errors a file had before the agent's first change to it are not
    /// told, only counted, wherever the change moved them; an error that
    /// says what an earlier one said is new once there are more of it. A
    /// file the agent created had none, and an unknown before tells all.
    #[test]
    fn errors_the_file_had_before_are_left_out() {
        let mut checks = EditChecks::default();
        let path = Path::new("/w/db.py");
        checks.before.insert(
            path.to_path_buf(),
            Some(vec!["Expression cannot be deleted".to_string(); 2]),
        );
        let old = |line: u32| found(&format!("db.py:{line}:5"), "Expression cannot be deleted");

        assert!(
            checks
                .words(path, "db.py", Some(vec![old(2010), old(2104)]))
                .is_none(),
            "the file's own errors, moved by the change, say nothing"
        );
        let told = checks
            .words(
                path,
                "db.py",
                Some(vec![
                    old(12),
                    old(30),
                    found("db.py:7:1", "\"x\" is not defined"),
                    old(40),
                ]),
            )
            .unwrap();
        assert!(told.errors);
        assert_eq!(
            told.text,
            "The language server reports 2 new errors in db.py as it is now, besides the 2 it \
             had before your changes:\ndb.py:7:1: \"x\" is not defined\ndb.py:40:5: Expression \
             cannot be deleted"
        );
        assert_eq!(
            checks
                .words(path, "db.py", Some(vec![old(12), old(30)]))
                .unwrap()
                .text,
            "The language server reports no new errors in db.py now."
        );

        let created = Path::new("/w/new.py");
        checks
            .before
            .insert(created.to_path_buf(), Some(Vec::new()));
        let told = checks
            .words(created, "new.py", Some(vec![found("new.py:1:1", "broken")]))
            .unwrap();
        assert_eq!(
            told.text,
            "The language server reports 1 new error in new.py as it is now:\nnew.py:1:1: broken"
        );

        let unknown = Path::new("/w/slow.py");
        checks.before.insert(unknown.to_path_buf(), None);
        let told = checks
            .words(
                unknown,
                "slow.py",
                Some(vec![found("slow.py:1:1", "broken")]),
            )
            .unwrap();
        assert_eq!(
            told.text,
            "The language server reports 1 error in slow.py as it is now:\nslow.py:1:1: broken"
        );
    }
}
