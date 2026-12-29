//! Context compaction helpers: the shape a compacted history takes, and the
//! texts that frame it.
//!
//! A compacted history keeps the user's own messages (the first and the latest
//! request whole, the others within a budget), then the model's handoff
//! summary, then the conversation's latest step as it was, when it fits. A
//! continuation anchor closes it, telling the model to resume the work, unless
//! a request it has not answered yet does.

use std::path::{Path, PathBuf};

use lm_bridge::message::{ContentPart, Message, Role};
use lm_bridge::tool::Tool;

/// The most tokens the user messages between the first and the latest request
/// may keep. Past it, the oldest and the most recent of them are kept.
const OTHER_REQUESTS_MAX_TOKENS: u64 = 20_000;
/// The share of a compaction's target size one kept request may take: the
/// first and the latest one each.
const REQUEST_SHARE: u64 = 4;
/// The share of what the user messages in between may keep that goes to the
/// oldest of them.
const OLDEST_REQUESTS_SHARE: u64 = 10;
/// Estimated token cost for an image/audio/video content part.
pub const MEDIA_TOKEN_ESTIMATE: u64 = 2_000;

/// How every compaction summary begins, whichever Rusta recorded it.
const COMPACTION_SUMMARY_MARKER: &str =
    "The conversation so far has been compacted to free up context.";

/// Prefix inserted before a compaction summary so the model recognizes it as
/// notes rather than a new user turn.
pub const COMPACTION_SUMMARY_PREFIX: &str = "The conversation so far has been compacted to free up context. What follows is your own working summary of this conversation — use it to continue your train of thought rather than starting over. Do not redo work it reports as done or run again a check it reports as passed; check whatever it marks as unverified before relying on it. Any user messages earlier in this context are preserved from the compacted conversation; where a system-reminder note among them marks an omitted middle section, the user messages it replaced are covered by this summary. The summary records which earlier requests were already addressed.";

/// Stands below a summary that the conversation's latest step follows. A
/// replay keeps the step again because it finds this note.
pub const KEPT_STEP_NOTE: &str = "The messages after this summary are the most recent step from before the compaction, kept as they were. The summary does not cover that step: read its results before repeating anything it did.";

/// Ends a user message a compaction had to cut.
const CUT_MESSAGE_NOTE: &str = "[The rest of this message was left out when the conversation was compacted; the compaction summary covers it.]";

/// The last message of a compacted history whose latest request is being worked
/// on. Without it the summary is the
/// final message, and a model can read it as the task's conclusion rather
/// than as notes to work from.
pub const COMPACTION_CONTINUATION_TEXT: &str = "<system-reminder>\nContext compaction is complete — continue the work that was in progress when it began.\n</system-reminder>";

/// The handoff instruction for the model that writes the summary, with
/// `{records_note}` and `{todo_note}` placeholders. See
/// [`render_compaction_instruction`].
const COMPACTION_INSTRUCTION_TEMPLATE: &str = include_str!("compaction_instruction.md");

/// How many tokens, by Rusta's estimate, a compaction keeps of what the user
/// wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeptRequests {
    /// The first request and the latest one, each: whole within it, cut at it.
    pub each: u64,
    /// The user messages in between, together.
    pub others: u64,
}

impl KeptRequests {
    /// What a compaction down to `target` tokens keeps.
    #[must_use]
    pub fn for_target(target: u64) -> Self {
        let each = target / REQUEST_SHARE;
        Self {
            each,
            others: each.min(OTHER_REQUESTS_MAX_TOKENS),
        }
    }
}

/// The user messages a compaction keeps ([`select_user_messages`]).
#[derive(Debug, Default)]
struct KeptUserMessages {
    /// Before the elision note, or none when nothing between was left out.
    head: Vec<Message>,
    tail: Vec<Message>,
    /// The tokens left out between the two.
    omitted_tokens: u64,
}

/// Whether a message counts as genuine user input that should survive
/// compaction: a user-role message that is neither a compaction summary nor
/// one of Rusta's own injections ([`is_injection`]).
pub fn is_real_user_input(message: &Message) -> bool {
    message.role == Role::User && !is_injection(message) && !is_compaction_summary_message(message)
}

/// Whether a user-role message was injected by Rusta rather than written by
/// the user: a `<system-reminder>` (compaction markers, cut-off notices, the
/// continuation anchor) or a background-task `<notification>`.
pub fn is_injection(message: &Message) -> bool {
    if message.role != Role::User {
        return false;
    }
    let text = message.text_content();
    let text = text.trim_start();
    text.starts_with("<system-reminder>") || text.starts_with("<notification ")
}

/// Whether `message` is a compaction summary.
pub fn is_compaction_summary_message(message: &Message) -> bool {
    message.role == Role::User
        && message
            .text_content()
            .starts_with(COMPACTION_SUMMARY_MARKER)
}

/// Estimate tokens for a text string with a cheap heuristic: ASCII
/// characters cost ~1/4 token each; non-ASCII code points cost 1 token each.
#[must_use]
pub fn estimate_tokens(text: &str) -> u64 {
    let mut ascii = 0u64;
    let mut non_ascii = 0u64;
    for ch in text.chars() {
        if ch.is_ascii() {
            ascii += 1;
        } else {
            non_ascii += 1;
        }
    }
    ascii.div_ceil(4) + non_ascii
}

/// Estimate the tokens one tool definition costs on the wire: its name,
/// description and parameter schema.
#[must_use]
pub fn estimate_tool_tokens(tool: &Tool) -> u64 {
    estimate_tokens(&tool.name)
        + estimate_tokens(&tool.description)
        + estimate_tokens(&tool.parameters.to_string())
}

/// Estimate the tokens `message` costs: its text and thinking at the rate of
/// [`estimate_tokens`], each media part at [`MEDIA_TOKEN_ESTIMATE`], its tool
/// calls with their arguments, and the tool definitions it carries.
#[must_use]
pub fn estimate_tokens_for_message(message: &Message) -> u64 {
    let role_tokens = estimate_tokens(match message.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    });

    let content_tokens: u64 = message
        .content
        .iter()
        .map(|part| match part {
            ContentPart::Text { text } => estimate_tokens(text),
            ContentPart::Think { think } => estimate_tokens(think),
            ContentPart::ImageUrl { .. }
            | ContentPart::AudioUrl { .. }
            | ContentPart::VideoUrl { .. } => MEDIA_TOKEN_ESTIMATE,
            // Echoed back verbatim to the gateway that sent it, so it costs
            // what its serialized form costs.
            ContentPart::ReasoningDetails { details } => {
                estimate_tokens(&serde_json::Value::from(details.clone()).to_string())
            }
        })
        .sum();

    let tool_tokens: u64 = message
        .tool_calls
        .iter()
        .map(|tc| {
            estimate_tokens(&tc.name)
                + tc.arguments.as_deref().map_or(0, estimate_tokens)
                + estimate_tokens(&tc.id)
        })
        .sum();

    let message_tool_tokens: u64 = message.tools.iter().map(estimate_tool_tokens).sum();

    role_tokens + content_tokens + tool_tokens + message_tool_tokens
}

/// The user messages of `messages` a compaction keeps: the first and the latest
/// request, and of those in between the oldest and the most recent that fit
/// whole. One in between that does not fit is left to the summary, which tells
/// more of it than a fragment would.
fn select_user_messages(messages: &[Message], budget: KeptRequests) -> KeptUserMessages {
    let mut between: Vec<&Message> = messages.iter().filter(|m| is_real_user_input(m)).collect();
    let mut kept = KeptUserMessages::default();
    let latest = if between.len() > 1 {
        between.pop()
    } else {
        None
    };
    if between.is_empty() {
        return kept;
    }
    kept.head.push(cut_message(between.remove(0), budget.each));

    let cost = |messages: &[&Message]| -> u64 {
        messages
            .iter()
            .map(|m| estimate_tokens_for_message(m))
            .sum()
    };
    let (oldest, recent) = if cost(&between) <= budget.others {
        (between.len(), 0)
    } else {
        let oldest = count_fitting(between.iter(), budget.others / OLDEST_REQUESTS_SHARE);
        let left = budget.others - cost(&between[..oldest]);
        (oldest, count_fitting(between[oldest..].iter().rev(), left))
    };
    let recent = &between[between.len() - recent..];
    let oldest = &between[..oldest];
    kept.omitted_tokens = cost(&between) - cost(oldest) - cost(recent);
    kept.head.extend(oldest.iter().map(|m| (*m).clone()));
    kept.tail.extend(recent.iter().map(|m| (*m).clone()));
    kept.tail
        .extend(latest.map(|latest| cut_message(latest, budget.each)));
    kept
}

/// How many of `messages`, from the first on, fit `budget` tokens together.
fn count_fitting<'a>(messages: impl Iterator<Item = &'a &'a Message>, budget: u64) -> usize {
    let mut used = 0u64;
    messages
        .take_while(|message| {
            used += estimate_tokens_for_message(message);
            used <= budget
        })
        .count()
}

/// `message`, whole when it takes at most `max_tokens`; otherwise the beginning
/// of its text, with a note that the rest was left out.
fn cut_message(message: &Message, max_tokens: u64) -> Message {
    if estimate_tokens_for_message(message) <= max_tokens {
        return message.clone();
    }
    let text = message.text_content();
    let beginning = truncate_text_to_tokens(&text, max_tokens);
    Message::user(format!("{beginning}\n\n{CUT_MESSAGE_NOTE}"))
}

fn truncate_text_to_tokens(text: &str, max_tokens: u64) -> &str {
    let mut ascii = 0u64;
    let mut non_ascii = 0u64;
    for (at, ch) in text.char_indices() {
        if ch.is_ascii() {
            ascii += 1;
        } else {
            non_ascii += 1;
        }
        if ascii.div_ceil(4) + non_ascii > max_tokens {
            return &text[..at];
        }
    }
    text
}

/// Where the latest step of `messages` begins, when a compaction can keep it
/// as it is: an assistant message whose tool calls all have their results,
/// with nothing after it but what the user or Rusta added.
///
/// `None` when no earlier step would be left to summarize, and when the step
/// carries reasoning a gateway bound to the conversation before it
/// ([`ContentPart::ReasoningDetails`]), which would be gone.
#[must_use]
pub fn latest_step(messages: &[Message]) -> Option<usize> {
    let complete = |m: &Message| m.role == Role::Assistant && !m.partial;
    let start = messages.iter().rposition(complete)?;
    if !messages[..start].iter().any(complete) {
        return None;
    }
    let step = &messages[start];
    let bound = |part: &ContentPart| matches!(part, ContentPart::ReasoningDetails { .. });
    if step.content.iter().any(bound) {
        return None;
    }
    let results = messages[start + 1..]
        .iter()
        .take_while(|m| m.role == Role::Tool)
        .count();
    let (results, after) = messages[start + 1..].split_at(results);
    let answered = step.tool_calls.iter().all(|call| {
        results
            .iter()
            .any(|result| result.tool_call_id.as_deref() == Some(call.id.as_str()))
    });
    let last = after
        .iter()
        .all(|m| !matches!(m.role, Role::Assistant | Role::Tool));
    (answered && last).then_some(start)
}

/// The definitions of the tools `step` calls that a message of `before`
/// declares and none of `step` does, as a message to put before it: a tool
/// loaded on a message ([`Message::tools`]) is known only while that message
/// is in the history.
#[must_use]
pub fn carried_definitions(before: &[Message], step: &[Message]) -> Option<Message> {
    let mut tools: Vec<Tool> = Vec::new();
    for call in step.iter().flat_map(|m| &m.tool_calls) {
        let named = |tool: &&Tool| tool.name == call.name;
        if step.iter().flat_map(|m| &m.tools).any(|tool| named(&tool))
            || tools.iter().any(|tool| named(&tool))
        {
            continue;
        }
        tools.extend(
            before
                .iter()
                .rev()
                .find_map(|m| m.tools.iter().find(named))
                .cloned(),
        );
    }
    (!tools.is_empty()).then(|| Message::declaring_tools(tools))
}

/// Build the elision marker that sits between the head and tail segments.
#[must_use]
pub fn build_compaction_elision_text(omitted_tokens: u64) -> String {
    format!(
        "<system-reminder>\nSome of this conversation's user messages were omitted here during \
         compaction: the messages above this note are the oldest user input, the messages below \
         are the most recent, and roughly {omitted_tokens} tokens in between were dropped. The \
         omitted content is covered by the compaction summary below.\n\
         </system-reminder>"
    )
}

/// Whether `message` is one of the markers [`apply_compaction`] generates (the
/// elision note or the continuation anchor). Replaying a transcript
/// regenerates them from the summary, so recorded copies are skipped.
#[must_use]
pub fn is_compaction_marker(message: &Message) -> bool {
    if message.role != Role::User {
        return false;
    }
    let text = message.text_content();
    text == COMPACTION_CONTINUATION_TEXT
        || text.starts_with(
            "<system-reminder>\nSome of this conversation's user messages were omitted here during",
        )
}

/// Where a compaction's source messages can still be read back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordsWindow {
    /// The session's records file (JSONL, one record per line).
    pub path: PathBuf,
    /// First and last line (1-based, inclusive) this compaction replaced.
    pub first_line: usize,
    pub last_line: usize,
    /// Where tool results that were moved out of the records file live.
    pub blob_dir: Option<PathBuf>,
}

/// The pointer appended to a summary: where the replaced messages still are,
/// and how to read them.
#[must_use]
pub fn build_records_pointer(window: &RecordsWindow) -> String {
    let blobs = window.blob_dir.as_deref().map_or_else(String::new, |dir| {
        format!(
            " Tool results longer than 2,000 characters appear there as `<blob id=\"ID\"/>`; \
             the full text is in {}/ID.",
            dir.display()
        )
    });
    format!(
        "## Context recovery\n\
         Everything before this summary is still on disk in this session's records file \
         (append-only, one JSON record per line): {}\n\
         This compaction replaced lines {}–{}. If you need exact command output, file contents, \
         error text or the wording of an earlier request, look it up there instead of guessing: \
         grep the file for a keyword to find the line, then read just that line with read_file \
         (offset=<line>, limit=1), following the continuation note's column_offset when a line \
         is long. Each line holds one message under `event.data` (`role`, `content`, \
         `tool_calls`).{blobs}",
        window.path.display(),
        window.first_line,
        window.last_line,
    )
}

/// The notice left where the fallback eviction removed messages.
#[must_use]
pub fn build_removal_notice(removed: usize, records: Option<&Path>) -> String {
    let pointer = records.map_or_else(String::new, |path| {
        format!(
            " They are still in the session's records file, one JSON record per line: {}.",
            path.display()
        )
    });
    format!(
        "<system-reminder>\n{removed} earlier messages were removed to free context; details of \
         that work are no longer available.{pointer}\n</system-reminder>"
    )
}

/// The handoff instruction for the summarizing model.
///
/// `has_records` says whether a records pointer will follow the summary, and
/// `has_todos` whether the live todo list will be re-attached; the
/// instruction only promises what will actually be there. `custom_instruction`
/// is `/compact <instruction>`'s focus text, appended verbatim as an
/// "Optional user instruction" block at the end.
#[must_use]
pub fn render_compaction_instruction(
    has_records: bool,
    has_todos: bool,
    custom_instruction: Option<&str>,
) -> String {
    let records_note = if has_records {
        "This session's records file stays on disk, and a pointer to it is appended below \
         this summary automatically, so you need not reproduce long outputs verbatim — keep \
         exact identifiers, key values and error lines, and name anything the next turn should \
         look up.\n\n"
    } else {
        ""
    };
    let todo_note = if has_todos {
        "Your todo list is re-attached automatically below this summary from its live source, \
         so do not transcribe it — copying it wastes space and can contradict the live version. \
         What that list cannot hold is the reasoning between tasks — why one was reordered or \
         dropped, or a decision on one that constrains another — so record that instead.\n\n"
    } else {
        ""
    };
    COMPACTION_INSTRUCTION_TEMPLATE
        .replace("{records_note}", records_note)
        .replace("{todo_note}", todo_note)
        .trim_end()
        .to_string()
        + &custom_instruction
            .filter(|custom| !custom.is_empty())
            .map_or_else(String::new, |custom| {
                format!("\n\nOptional user instruction:\n{custom}")
            })
}

/// What the summarizing model is shown after a reply that called tools: the
/// reply, and a refusal of each call that asks for the summary again.
/// Arguments that are not JSON (a call cut off half-way) go back empty, since
/// a provider refuses a history that holds them.
#[must_use]
pub fn reject_tool_calls(mut reply: Message) -> Vec<Message> {
    const REFUSAL: &str = "Error: no tool runs while the conversation is being compacted. Do not \
        call any tools, and do not go on with the work: every message before the compaction \
        instruction is history to summarize. Reply with the complete handoff summary, as text \
        only.";
    for call in &mut reply.tool_calls {
        let is_json = call
            .arguments
            .as_deref()
            .is_some_and(|text| serde_json::from_str::<serde_json::Value>(text).is_ok());
        if !is_json {
            call.arguments = Some("{}".to_string());
        }
    }
    let refusals: Vec<Message> = reply
        .tool_calls
        .iter()
        .map(|call| Message::tool_result(&call.id, REFUSAL))
        .collect();
    std::iter::once(reply).chain(refusals).collect()
}

/// The note below a summary whose request had no room for the `unread` oldest
/// messages.
#[must_use]
pub fn build_unread_note(unread: usize) -> String {
    format!(
        "The {unread} oldest messages did not fit the request this summary was made with, so it \
         tells nothing of them."
    )
}

/// Wrap a summary with the compaction-summary prefix.
#[must_use]
pub fn build_compaction_summary_text(summary: &str) -> String {
    let trimmed = summary.trim();
    if trimmed.is_empty() {
        format!("{COMPACTION_SUMMARY_PREFIX}\n(no summary available)")
    } else {
        format!("{COMPACTION_SUMMARY_PREFIX}\n{trimmed}")
    }
}

/// The compacted form of `messages`: the user messages `budget` keeps (with an
/// elision note where some were left out), the summary message `summary_text`,
/// the latest step and what came after it when the summary says it is kept
/// ([`KEPT_STEP_NOTE`]), and the continuation anchor, unless a request waits
/// for its answer after that step.
///
/// `summary_text` is the whole summary message, prefix included (see
/// [`build_compaction_summary_text`]).
#[must_use]
pub fn apply_compaction(
    messages: &[Message],
    summary_text: &str,
    budget: KeptRequests,
) -> Vec<Message> {
    let step = summary_text
        .contains(KEPT_STEP_NOTE)
        .then(|| latest_step(messages))
        .flatten();
    let (before, kept) = messages.split_at(step.unwrap_or(messages.len()));
    let users = select_user_messages(before, budget);

    let mut compacted = users.head;
    if users.omitted_tokens > 0 {
        compacted.push(Message::user(build_compaction_elision_text(
            users.omitted_tokens,
        )));
    }
    compacted.extend(users.tail);
    compacted.push(Message::user(summary_text));
    compacted.extend(carried_definitions(before, kept));
    compacted.extend_from_slice(kept);
    if !kept.iter().any(is_real_user_input) {
        compacted.push(Message::user(COMPACTION_CONTINUATION_TEXT));
    }
    compacted
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user_msg(text: &str) -> Message {
        Message::user(text)
    }

    /// A tool call's arguments cost what the same text costs anywhere else,
    /// and a tool a message carries costs its whole definition.
    #[test]
    fn arguments_and_carried_tools_cost_what_their_text_costs() {
        let arguments = format!("{{\"content\": \"{}\"}}", "x".repeat(4_000));
        let call = Message::assistant_tool_calls(vec![
            lm_bridge::message::ToolCall::new("c1", "write_file").with_arguments(arguments.clone()),
        ]);
        let text = Message::assistant_text(arguments.clone());
        assert_eq!(
            estimate_tokens_for_message(&call)
                - estimate_tokens("write_file")
                - estimate_tokens("c1"),
            estimate_tokens_for_message(&text),
        );

        let tool = Tool::new(
            "search",
            "Search the index.",
            serde_json::json!({"type": "object", "properties": {"query": {"type": "string"}}}),
        );
        let mut carrier = Message::system("");
        carrier.tools = vec![tool.clone()];
        assert_eq!(
            estimate_tokens_for_message(&carrier),
            estimate_tokens_for_message(&Message::system("")) + estimate_tool_tokens(&tool),
        );
        assert!(
            estimate_tool_tokens(&tool)
                > estimate_tokens("search") + estimate_tokens("Search the index.")
        );
    }

    #[test]
    fn test_estimate_tokens_ascii_vs_non_ascii() {
        assert_eq!(estimate_tokens("abcd"), 1);
        assert_eq!(estimate_tokens("abcde"), 2);
        assert_eq!(estimate_tokens("中文"), 2);
    }

    /// The texts [`select_user_messages`] keeps, before and after what it left
    /// out, and how many tokens that was.
    fn selected(messages: &[Message], budget: KeptRequests) -> (Vec<String>, Vec<String>, u64) {
        let kept = select_user_messages(messages, budget);
        let texts = |messages: &[Message]| messages.iter().map(Message::text_content).collect();
        (texts(&kept.head), texts(&kept.tail), kept.omitted_tokens)
    }

    /// The first and the latest request are kept whatever lies between, and of
    /// that the oldest and the most recent which fit whole.
    #[test]
    fn the_first_and_the_latest_request_are_kept_whole() {
        // 26 tokens each: 25 of text, one of role.
        let sized = |name: char| user_msg(&name.to_string().repeat(100));
        let between: Vec<char> = ('b'..='y').collect();
        let messages: Vec<Message> = std::iter::once(user_msg(&"a".repeat(4_000)))
            .chain(between.iter().map(|name| sized(*name)))
            .chain([user_msg(&"z".repeat(4_000))])
            .collect();
        let budget = KeptRequests {
            each: 1_001,
            others: 300,
        };
        let (head, tail, omitted) = selected(&messages, budget);
        let names = |texts: &[String]| -> String {
            texts
                .iter()
                .filter_map(|text| text.chars().next())
                .collect()
        };
        // A tenth of 300 holds one, and the 274 left ten.
        assert_eq!(names(&head), "ab");
        assert_eq!(names(&tail), "pqrstuvwxyz");
        assert_eq!(head[0].len(), 4_000);
        assert_eq!(tail.last().unwrap().len(), 4_000);
        assert_eq!(omitted, 13 * 26);
    }

    /// A message in between that does not fit is left to the summary, not
    /// kept as a fragment.
    #[test]
    fn a_large_message_in_between_is_left_out_whole() {
        let messages = [
            user_msg("the task"),
            user_msg(&"paste ".repeat(1_000)),
            user_msg("go on"),
        ];
        let budget = KeptRequests {
            each: 1_000,
            others: 1_000,
        };
        let (head, tail, omitted) = selected(&messages, budget);
        assert_eq!(
            (head, tail),
            (vec!["the task".into()], vec!["go on".into()])
        );
        assert_eq!(omitted, estimate_tokens_for_message(&messages[1]));
    }

    /// Everything is kept, with nothing left out, when it fits; a request over
    /// its share is cut at it and says so.
    #[test]
    fn small_requests_are_all_kept_and_an_oversized_one_is_cut() {
        let budget = KeptRequests {
            each: 100,
            others: 100,
        };
        let small = [user_msg("hello"), user_msg("wide"), user_msg("world")];
        let (head, tail, omitted) = selected(&small, budget);
        assert_eq!([head, tail].concat(), ["hello", "wide", "world"]);
        assert_eq!(omitted, 0);
        assert_eq!(selected(&small[..1], budget).0, ["hello"]);
        assert_eq!(selected(&[], budget), (vec![], vec![], 0));

        let (head, _, _) = selected(&[user_msg(&"long ".repeat(1_000))], budget);
        assert!(head[0].starts_with("long long"));
        assert!(head[0].ends_with(CUT_MESSAGE_NOTE));
        assert!(head[0].len() < 600, "{}", head[0].len());
    }

    /// An assistant message that calls `tool` as `id`, and its result.
    fn exchange(id: &str, tool: &str) -> [Message; 2] {
        [
            Message::assistant_tool_calls(vec![lm_bridge::message::ToolCall::new(id, tool)]),
            Message::tool_result(id, format!("result of {id}")),
        ]
    }

    /// The latest step can be kept once it is complete and has an earlier one
    /// before it to summarize.
    #[test]
    fn the_latest_step_is_found_only_when_it_is_complete() {
        let mut messages = vec![user_msg("the task")];
        messages.extend(exchange("one", "bash"));
        assert_eq!(latest_step(&messages), None, "nothing else to summarize");
        messages.extend(exchange("two", "bash"));
        assert_eq!(latest_step(&messages), Some(3));
        messages.push(user_msg("<system-reminder>\nnews\n</system-reminder>"));
        messages.push(user_msg("and now this"));
        assert_eq!(latest_step(&messages), Some(3));

        let mut open = messages.clone();
        open.remove(4);
        assert_eq!(latest_step(&open), None, "the call has no result");

        let mut interrupted = messages.clone();
        let mut partial = Message::assistant_text("I was about");
        partial.partial = true;
        interrupted.push(partial);
        assert_eq!(latest_step(&interrupted), None);

        let mut bound = messages;
        bound[3].content.push(ContentPart::ReasoningDetails {
            details: vec![serde_json::json!({"type": "reasoning.encrypted"})],
        });
        assert_eq!(latest_step(&bound), None);
    }

    /// A tool the kept step calls stays declared: its definition is put before
    /// the step when the message that declared it goes.
    #[test]
    fn a_loaded_tool_the_kept_step_calls_stays_declared() {
        let tool = |name: &str| Tool::new(name, "A tool.", serde_json::json!({"type": "object"}));
        let mut messages = vec![
            user_msg("the task"),
            Message::declaring_tools(vec![tool("search"), tool("unused")]),
        ];
        messages.extend(exchange("one", "bash"));
        messages.extend(exchange("two", "search"));
        let summary = format!(
            "{}\n\n{KEPT_STEP_NOTE}",
            build_compaction_summary_text("summary")
        );
        let compacted = apply_compaction(&messages, &summary, KeptRequests::for_target(10_000));
        assert_eq!(compacted[1].text_content(), summary);
        assert_eq!(compacted[2], Message::declaring_tools(vec![tool("search")]));
        assert_eq!(&compacted[3..5], &messages[4..]);
        assert_eq!(compacted.len(), 6);
    }

    /// A request that waits for its answer closes the compacted history: no
    /// anchor tells the model to go on with something else.
    #[test]
    fn a_waiting_request_stays_last() {
        let mut messages = vec![user_msg("the task")];
        messages.extend(exchange("one", "bash"));
        messages.push(Message::assistant_text("done"));
        messages.push(user_msg("next task"));
        let summary = format!(
            "{}\n\n{KEPT_STEP_NOTE}",
            build_compaction_summary_text("summary")
        );
        let budget = KeptRequests::for_target(10_000);
        let texts = |summary: &str| -> Vec<String> {
            apply_compaction(&messages, summary, budget)
                .iter()
                .map(Message::text_content)
                .collect()
        };
        assert_eq!(
            texts(&summary),
            ["the task", summary.as_str(), "done", "next task"]
        );
        // A summary that covers everything keeps no step.
        let whole = build_compaction_summary_text("summary");
        assert_eq!(
            texts(&whole),
            [
                "the task",
                "next task",
                whole.as_str(),
                COMPACTION_CONTINUATION_TEXT
            ]
        );
    }

    #[test]
    fn test_compaction_summary_text_wraps_prefix() {
        let text = build_compaction_summary_text("did the thing");
        assert!(text.starts_with(COMPACTION_SUMMARY_PREFIX));
        assert!(text.ends_with("did the thing"));
    }

    /// The compacted shape: the user's messages, then the summary, then the
    /// anchor — last, so the model resumes the work rather than reading the
    /// summary as a finished answer.
    #[test]
    fn test_apply_compaction_keeps_user_messages_then_summary_then_anchor() {
        let messages = vec![
            user_msg("first"),
            Message::assistant_text("answer"),
            Message::tool_result("tc", "result"),
            user_msg("<system-reminder>\ninjected\n</system-reminder>"),
            user_msg("second"),
        ];
        let summary = build_compaction_summary_text("summary");
        let compacted = apply_compaction(&messages, &summary, KeptRequests::for_target(10_000));
        let texts: Vec<String> = compacted.iter().map(Message::text_content).collect();
        assert_eq!(
            texts,
            [
                "first",
                "second",
                summary.as_str(),
                COMPACTION_CONTINUATION_TEXT
            ]
        );
        assert!(compacted.iter().all(|m| m.role == Role::User));
    }

    #[test]
    fn test_injections_are_not_real_user_input() {
        assert!(is_real_user_input(&user_msg("fix the bug")));
        assert!(!is_real_user_input(&user_msg(COMPACTION_CONTINUATION_TEXT)));
        assert!(!is_real_user_input(&user_msg(
            "<notification category=\"task\">done</notification>"
        )));
        assert!(!is_real_user_input(&user_msg(
            &build_compaction_summary_text("notes")
        )));
        assert!(is_compaction_marker(&user_msg(
            COMPACTION_CONTINUATION_TEXT
        )));
        assert!(is_compaction_marker(&user_msg(
            &build_compaction_elision_text(5)
        )));
        assert!(!is_compaction_marker(&user_msg("hello")));
    }

    /// The instruction promises a records pointer and a todo list only when
    /// they will be attached.
    #[test]
    fn test_instruction_mentions_only_what_is_attached() {
        let bare = render_compaction_instruction(false, false, None);
        assert!(bare.starts_with("You are about to run out of context."));
        assert!(!bare.contains("records file"));
        assert!(!bare.contains("todo list is re-attached"));
        assert!(!bare.contains("Optional user instruction"));
        assert!(!bare.contains('{'), "no placeholder is left: {bare}");
        let full = render_compaction_instruction(true, true, None);
        assert!(full.contains("records file stays on disk"));
        assert!(full.contains("todo list is re-attached"));
    }

    /// `/compact <instruction>`'s focus text reaches the summarizer as an
    /// "Optional user instruction" block at the end of the handoff
    /// instruction.
    #[test]
    fn test_instruction_carries_the_compact_focus_text() {
        let text = render_compaction_instruction(false, false, Some("keep the auth notes"));
        assert!(
            text.ends_with("Optional user instruction:\nkeep the auth notes"),
            "{text}"
        );
        // The template itself is untouched apart from the appended block.
        let bare = render_compaction_instruction(false, false, None);
        assert_eq!(
            text.len(),
            bare.len() + "\n\nOptional user instruction:\nkeep the auth notes".len()
        );
    }

    #[test]
    fn test_records_pointer_names_the_file_and_range() {
        let pointer = build_records_pointer(&RecordsWindow {
            path: PathBuf::from("/data/records.jsonl"),
            first_line: 3,
            last_line: 40,
            blob_dir: Some(PathBuf::from("/data/blobs")),
        });
        assert!(pointer.contains("/data/records.jsonl"));
        assert!(pointer.contains("lines 3–40"));
        assert!(pointer.contains("/data/blobs/ID"));
    }

    #[test]
    fn test_removal_notice_counts_and_points() {
        let notice = build_removal_notice(7, Some(Path::new("/data/records.jsonl")));
        assert!(notice.starts_with("<system-reminder>\n7 earlier messages were removed"));
        assert!(notice.contains("/data/records.jsonl"));
        assert!(!build_removal_notice(1, None).contains("records file"));
    }
}
