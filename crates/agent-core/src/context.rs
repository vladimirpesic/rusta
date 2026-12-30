use std::path::Path;
use std::time::Duration;

use lm_bridge::errors::LlmError;
use lm_bridge::message::{ContentPart, Message, Role};
use lm_bridge::provider::FinishReason;
use lm_bridge::tool::Tool;
use tokio::io::AsyncReadExt;
use tokio_util::sync::CancellationToken;

use crate::{
    agent_loop::llm::{CompactionNotice, Llm},
    blob::BlobStore,
    context_compaction::{self, KeptRequests, RecordsWindow},
    context_projector,
    errors::AgentError,
    records::{RecordEvent, RecordedPrompt, Records},
};

/// Minimum number of recent messages to preserve during any compaction.
const MIN_PRESERVED_MESSAGES: usize = 2;
/// Tool-result texts longer than this are moved to the blob sidecar.
const BLOB_THRESHOLD_CHARS: usize = 2_000;
/// Output cap for a summary request. Generous on purpose: reasoning models
/// spend part of it thinking before they write, and a summary cut off by the
/// cap is thrown away.
const COMPACTION_MAX_OUTPUT_TOKENS: u32 = 32_768;
/// What the summarizer's input leaves of the window for its reply, at the most:
/// a sixteenth of a small window.
const COMPACTION_OUTPUT_RESERVE: u64 = 16_384;
/// The share of the rest the summarizer's input may fill once the model's own
/// count of the conversation is known: all of it but a little, since an input
/// trimmed at its beginning is no longer the conversation the provider's
/// prompt cache holds.
const COMPACTION_INPUT_RATIO: f64 = 0.97;
/// The same while Rusta's estimate is all there is: it is a heuristic, so it
/// keeps headroom.
const COMPACTION_UNCOUNTED_INPUT_RATIO: f64 = 0.85;
/// Room for the summary, at the most, when deciding whether the latest step
/// can be kept beside it: an eighth of a small target.
const COMPACTION_SUMMARY_ROOM: u64 = 4_096;
/// Compactions in a row without a summary after which none is asked for any
/// more.
const MAX_SUMMARY_FAILURES: u32 = 3;
/// After the summarizer's own request overflows, or its summary does, its input
/// is cut to these shares of its size in turn before giving up.
const COMPACTION_SHRINK_RATIOS: [f64; 3] = [0.7, 0.5, 0.35];
/// Default for [`ContextMemory::set_compaction_max_attempts`]: model requests
/// one compaction may make, retries and shrinks included.
pub const DEFAULT_COMPACTION_MAX_ATTEMPTS: u32 = 5;
/// The smallest request, in estimated tokens, whose reported count teaches
/// [`ContextMemory::calibrate`] anything: below it the provider's fixed
/// framing of messages weighs more than their text.
const CALIBRATION_MIN_ESTIMATE: u64 = 2_000;
/// The bounds of the learned ratio: a report outside them says more about
/// the request (an image counted otherwise, a usage that left something out)
/// than about how the model counts text.
const CALIBRATION_BOUNDS: (f64, f64) = (0.5, 3.0);
/// How far one report moves the learned ratio once there is one.
const CALIBRATION_WEIGHT: f64 = 0.3;

/// The smallest and largest fraction of the window `compaction_threshold`
/// takes: half the window is what a compaction leaves behind (the block
/// threshold), and just below the whole window is where nothing would compact
/// in time.
const COMPACTION_THRESHOLD_BOUNDS: (f64, f64) = (0.5, 0.99);

/// Token-budget configuration for a conversation.
#[derive(Debug, Clone, Copy)]
pub struct ContextBudget {
    max_tokens: u64,
    /// Compaction triggers when the context grows beyond this ratio of the budget.
    proactive_threshold: u64,
    /// Compaction target that leaves comfortable headroom before the hard limit.
    block_threshold: u64,
}

impl ContextBudget {
    /// Create a budget from a maximum token limit.
    ///
    /// The proactive compaction trigger is set to 90 % of the limit and the
    /// block (target) threshold to 50 %, matching a safe-split heuristic.
    #[must_use]
    pub fn new(max_tokens: u64) -> Self {
        Self::reserving_output(max_tokens, None)
    }

    /// [`Self::new`], keeping `reservation` tokens of the window free for the
    /// model's output: compaction triggers at the lower of 90 % and
    /// `max_tokens − reservation`, never below the block threshold it
    /// compacts to. DeepSeek reserves 256K of its 1M window, so it compacts
    /// at 786,432 tokens, as DeepSeek's own guides configure.
    #[must_use]
    pub fn reserving_output(max_tokens: u64, reservation: Option<u64>) -> Self {
        Self::with_threshold_ratio(max_tokens, reservation, None)
    }

    /// [`Self::reserving_output`], with the fraction of the window at which
    /// compaction starts set by the settings (`compaction_threshold`): a ratio
    /// within 0.50–0.99 of `max_tokens`; `None`, or a value outside, keeps the
    /// default 90 %. The model's output reservation still caps the threshold,
    /// and it never falls below the block threshold it compacts to.
    #[must_use]
    pub fn with_threshold_ratio(
        max_tokens: u64,
        reservation: Option<u64>,
        ratio: Option<f64>,
    ) -> Self {
        let block_threshold = max_tokens.saturating_mul(5).saturating_div(10);
        let default_threshold = max_tokens.saturating_mul(9).saturating_div(10);
        let threshold = ratio
            .filter(|ratio| {
                ratio.is_finite()
                    && (COMPACTION_THRESHOLD_BOUNDS.0..=COMPACTION_THRESHOLD_BOUNDS.1)
                        .contains(ratio)
            })
            .map_or(default_threshold, |ratio| {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    clippy::cast_precision_loss
                )]
                {
                    (max_tokens as f64 * ratio) as u64
                }
            });
        let proactive_threshold = reservation.map_or(threshold, |reserved| {
            threshold
                .min(max_tokens.saturating_sub(reserved))
                .max(block_threshold)
        });
        Self {
            max_tokens,
            proactive_threshold,
            block_threshold,
        }
    }

    /// Maximum tokens allowed in the context window.
    #[must_use]
    pub fn max_tokens(&self) -> u64 {
        self.max_tokens
    }

    /// Threshold at which proactive compaction should run.
    #[must_use]
    pub fn proactive_threshold(&self) -> u64 {
        self.proactive_threshold
    }

    /// Target token count after proactive compaction.
    #[must_use]
    pub fn block_threshold(&self) -> u64 {
        self.block_threshold
    }
}

/// What a compaction needs besides the history itself.
pub struct CompactionInputs<'a> {
    /// The model that writes the summary. `None` goes straight to eviction.
    pub llm: Option<&'a dyn Llm>,
    /// The conversation's tool table, declared on the summary request so it
    /// shares the conversation's cached prefix.
    pub tools: &'a [Tool],
    /// The live todo list, rendered; re-attached below the summary.
    pub todo: Option<String>,
    /// `/compact <instruction>`'s focus text for the summarizer; auto
    /// compactions pass `None`.
    pub instruction: Option<String>,
    /// Whether the user asked for this compaction: it asks for a summary even
    /// after several could not be had.
    pub requested: bool,
    pub cancel: &'a CancellationToken,
    /// Where the summary requests are recorded with the session's others.
    pub ledger: Option<&'a crate::usage_ledger::UsageLedger>,
}

/// Why a multi-turn undo did not run: an undo count that is not fully
/// satisfiable undoes nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UndoError {
    /// Fewer than the requested turns can be undone; nothing was removed.
    Insufficient { requested: usize, undoable: usize },
}

impl std::fmt::Display for UndoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Insufficient {
                requested,
                undoable,
            } => write!(
                f,
                "Nothing to undo: only {undoable} of {requested} requested turn(s) available"
            ),
        }
    }
}

impl std::error::Error for UndoError {}

/// Why no summary could be made.
enum SummaryFailure {
    Cancelled,
    /// The request itself did not fit the model's window, however much of the
    /// conversation was left out of it.
    TooLarge(String),
    Failed(String),
}

/// A handoff summary a model wrote.
struct Summary {
    text: String,
    /// How many of the oldest messages did not fit the request for it.
    unread: usize,
}

/// Holds the conversation history and provides compaction.
pub struct ContextMemory {
    messages: Vec<Message>,
    system_prompt: String,
    budget: ContextBudget,
    records: Option<Records>,
    blob_store: Option<BlobStore>,
    blob_threshold_chars: usize,
    /// What happened to the conversation since the last
    /// [`persist`](Self::persist), in order: the messages added, and the
    /// conversations begun and turns undone, which a replay applies in place.
    ///
    /// Kept apart from `messages` because compaction rewrites the live
    /// history: an index into it cannot say what the records file still has to
    /// receive once messages have been removed or replaced.
    unwritten: Vec<RecordEvent>,
    /// What the system prompt was built from, its folder listings left out
    /// ([`RecordedPrompt::fingerprint`]); `None` when it is not known.
    prompt_fingerprint: Option<String>,
    /// Whether the records hold the system prompt this conversation's
    /// requests carry.
    prompt_recorded: bool,
    /// The last records-file line an earlier compaction's pointer covered.
    compacted_through_line: usize,
    /// Model requests one compaction may make.
    compaction_max_attempts: u32,
    /// Compactions in a row that got no summary: at
    /// [`MAX_SUMMARY_FAILURES`] the next ones evict without asking for one.
    summary_failures: u32,
    /// The estimate right after the last compaction. Proactive compaction does
    /// not run again until the context has grown past it.
    last_compacted_tokens: Option<u64>,
    /// How the model's own count of a request compares with Rusta's estimate
    /// of it, learned from the replies; `None` until a reply has taught it.
    /// See [`Self::calibrate`].
    token_scale: Option<f64>,
    /// Whether the provider's prompt cache serves this conversation's
    /// requests ([`crate::cache_watch`]).
    cache_watch: crate::cache_watch::CacheWatch,
}

impl ContextMemory {
    /// Create a new context with the given system prompt and token budget.
    #[must_use]
    pub fn new(system_prompt: impl Into<String>, max_tokens: u64) -> Self {
        Self {
            messages: Vec::new(),
            system_prompt: system_prompt.into(),
            budget: ContextBudget::new(max_tokens),
            records: None,
            blob_store: None,
            blob_threshold_chars: BLOB_THRESHOLD_CHARS,
            unwritten: Vec::new(),
            prompt_fingerprint: None,
            prompt_recorded: false,
            compacted_through_line: 0,
            compaction_max_attempts: DEFAULT_COMPACTION_MAX_ATTEMPTS,
            summary_failures: 0,
            last_compacted_tokens: None,
            token_scale: None,
            cache_watch: crate::cache_watch::CacheWatch::default(),
        }
    }

    /// Attach a records store for JSONL persistence.
    ///
    /// Also opens a sibling blob directory for offloading large tool outputs.
    #[must_use]
    pub fn with_records(mut self, records: Records) -> Self {
        if let Some(parent) = records.path().parent() {
            self.blob_store = BlobStore::new(parent.join("blobs")).ok();
        }
        self.records = Some(records);
        self
    }

    /// Attach an explicit blob store (overrides the sibling of the records path).
    #[must_use]
    pub fn with_blob_store(mut self, blob_store: BlobStore) -> Self {
        self.blob_store = Some(blob_store);
        self
    }

    /// Model requests one compaction may make, retries and shrinks included.
    /// `0` restores the default ([`DEFAULT_COMPACTION_MAX_ATTEMPTS`]).
    pub fn set_compaction_max_attempts(&mut self, attempts: u32) {
        self.compaction_max_attempts = if attempts == 0 {
            DEFAULT_COMPACTION_MAX_ATTEMPTS
        } else {
            attempts
        };
    }

    /// The session's records file, when one is attached.
    #[must_use]
    pub fn records_path(&self) -> Option<&Path> {
        self.records.as_ref().map(Records::path)
    }

    /// The records store, when the conversation is recorded.
    #[must_use]
    pub fn records(&self) -> Option<&Records> {
        self.records.as_ref()
    }

    /// Where large tool results are moved out of the records file.
    #[must_use]
    pub fn blob_dir(&self) -> Option<&Path> {
        self.blob_store.as_ref().map(BlobStore::dir)
    }

    /// Append `message` to the history and queue it for the records file.
    fn push(&mut self, message: Message) {
        if self.records.is_some() {
            self.unwritten.push(RecordEvent::Message(message.clone()));
        }
        self.messages.push(message);
    }

    /// The messages as stored, unprojected: a request carries them as
    /// [`ContextMemory::build_history`] gives them, which merges adjacent user
    /// messages (reminders fold into their neighbour) and drops vacuous ones.
    pub(crate) fn raw_messages(&self) -> &[Message] {
        &self.messages
    }

    pub fn add_user_message(&mut self, text: impl Into<String>) {
        self.push(Message::user(text));
    }

    /// The conversation's first exchange: the first prompt the user wrote,
    /// and the model's last text before the next one, its answer. `None`
    /// until that turn has an answer.
    pub fn first_exchange(&self) -> Option<(String, String)> {
        let start = self
            .messages
            .iter()
            .position(context_compaction::is_real_user_input)?;
        let turn = &self.messages[start + 1..];
        let end = turn
            .iter()
            .position(context_compaction::is_real_user_input)
            .unwrap_or(turn.len());
        let answer = turn[..end]
            .iter()
            .rev()
            .filter(|message| message.role == Role::Assistant)
            .map(Message::text_content)
            .find(|text| !text.trim().is_empty())?;
        Some((self.messages[start].text_content(), answer))
    }

    /// Whether any real user input is in the history — not an injected
    /// reminder or notification. A fresh sub-agent's task message is the
    /// first; a resumed agent replays its own.
    pub fn has_real_user_input(&self) -> bool {
        self.messages
            .iter()
            .any(context_compaction::is_real_user_input)
    }

    /// Whether a user message of exactly `text` is in the context. Asked of
    /// the messages as they were added: the history the model is sent joins
    /// consecutive user messages into one.
    pub fn has_user_message(&self, text: &str) -> bool {
        self.messages
            .iter()
            .any(|message| message.role == Role::User && message.text_content() == text)
    }

    /// Append the interruption reminder after a turn the user
    /// cancelled: the partial output above is incomplete and the next message
    /// continues the conversation. Added once — skipped when the newest
    /// message already is one — and taken away with its turn by
    /// [`ContextMemory::undo_last_turn`], since a reminder is an injection,
    /// not the start of one.
    pub fn add_interruption_reminder(&mut self) {
        let newest = self.messages.iter().rev().find(|message| {
            // What a cancelled turn leaves behind: a partial assistant
            // message with no tool calls and no text worth keeping.
            !(message.role == Role::Assistant
                && message.partial
                && message.tool_calls.is_empty()
                && message.text_content().trim().is_empty())
        });
        if let Some(message) = newest
            && crate::prompt::is_interruption_reminder(&message.text_content())
        {
            return;
        }
        self.push(Message::user(crate::prompt::interruption_reminder()));
    }

    /// Tell the model today's date with a reminder, unless the newest date
    /// reminder in the context already names it. The date stays out of the
    /// system prompt so the prompt prefix stays cacheable; compaction drops
    /// reminders, so a compacted context is told again at its next prompt.
    /// Returns whether a reminder was added.
    pub fn announce_date(&mut self, today: chrono::NaiveDate) -> bool {
        let announced = self.messages.iter().rev().find_map(|m| {
            if m.role != Role::User {
                return None;
            }
            match m.content.first() {
                Some(ContentPart::Text { text }) => crate::prompt::parse_date_reminder(text),
                _ => None,
            }
        });
        if announced == Some(today) {
            return false;
        }
        self.push(Message::user(crate::prompt::date_reminder(today)));
        true
    }

    pub fn add_assistant_text(&mut self, text: impl Into<String>) {
        self.push(Message::assistant_text(text));
    }

    pub fn add_message(&mut self, message: Message) {
        self.push(message);
    }

    /// Add a message, offloading large tool results to the blob sidecar.
    pub async fn add_message_with_blob(&mut self, mut message: Message) -> Result<(), AgentError> {
        if let Some(store) = &self.blob_store
            && message.role == Role::Tool
        {
            let text = message.text_content();
            if text.len() > self.blob_threshold_chars {
                let id = store.write(text.as_bytes()).await?;
                message.content = vec![ContentPart::Text {
                    text: crate::blob::marker(&id),
                }];
            }
        }
        self.push(message);
        Ok(())
    }

    /// Replay messages inherited by a fork. They are the caller's, so nothing
    /// is queued for writing.
    pub fn replay_messages(&mut self, messages: Vec<Message>) {
        for message in messages {
            self.replay_message(message);
        }
    }

    /// Replay events read back from the records file, in order: they rebuild
    /// the conversation as the session held it. They are already on disk, so
    /// nothing is queued for writing.
    ///
    /// - A message is added; a recorded compaction summary folds the history
    ///   before it into the compacted shape, exactly as it did when the
    ///   summary was made.
    /// - A new conversation drops everything before it, and an undo takes its
    ///   turns away again.
    /// - The last system prompt the conversation recorded is sent again as it
    ///   was, when this session's prompt was built from the same
    ///   ([`RecordedPrompt::fingerprint`]): a prompt rebuilt with a fresh
    ///   folder listing would make the provider's prompt cache miss the whole
    ///   conversation. A prompt built from something else — another Rusta,
    ///   other instructions — is this session's, and is recorded in its turn.
    pub fn replay_events(&mut self, events: Vec<RecordEvent>) {
        let mut recorded = None;
        for event in events {
            match event {
                RecordEvent::Message(message) => self.replay_message(message),
                RecordEvent::NewConversation => {
                    self.messages.clear();
                    self.last_compacted_tokens = None;
                    recorded = None;
                }
                RecordEvent::Undo { turns } => {
                    // A count past what the replay holds cuts nothing, as it
                    // did not live.
                    let _ = self.cut_turns(turns);
                }
                RecordEvent::SystemPrompt(prompt) => recorded = Some(prompt),
            }
        }
        self.adopt_recorded_prompt(recorded);
    }

    /// Add one replayed message. The elision note and continuation anchor a
    /// compaction generates are regenerated by its summary's fold, so
    /// recorded copies of them are skipped.
    fn replay_message(&mut self, message: Message) {
        if context_compaction::is_compaction_marker(&message) {
            return;
        }
        if context_compaction::is_compaction_summary_message(&message) {
            self.messages = context_compaction::apply_compaction(
                &self.messages,
                &message.text_content(),
                KeptRequests::for_target(self.compaction_target()),
            );
        } else {
            self.messages.push(message);
        }
    }

    /// Send the conversation's `recorded` system prompt again when this
    /// session's is the same, or built from the same; otherwise this
    /// session's prompt is the one to record.
    fn adopt_recorded_prompt(&mut self, recorded: Option<RecordedPrompt>) {
        self.prompt_recorded = match recorded {
            Some(prompt) if prompt.text == self.system_prompt => true,
            Some(prompt)
                if prompt.fingerprint.is_some()
                    && prompt.fingerprint == self.prompt_fingerprint =>
            {
                self.system_prompt = prompt.text;
                true
            }
            _ => false,
        };
    }

    /// Append any messages not yet written to the record file.
    ///
    /// A write failure is reported and dropped rather than propagated. Records
    /// are a side effect of the conversation, not the conversation itself: a
    /// full disk, a read-only mount, or a revoked permission should cost the
    /// transcript, not the user's in-flight work. The turn continues, and the
    /// queue is still cleared so a transient failure does not make the next
    /// call rewrite everything that already landed.
    pub async fn persist(&mut self) -> Result<(), crate::errors::AgentError> {
        let mut unwritten = std::mem::take(&mut self.unwritten);
        let Some(records) = &self.records else {
            return Ok(());
        };
        if unwritten.is_empty() {
            return Ok(());
        }
        // The prompt is recorded once per conversation, and again when it
        // changes: after the conversation's beginning, before what it carried.
        if !self.prompt_recorded {
            let at = unwritten
                .iter()
                .rposition(|event| matches!(event, RecordEvent::NewConversation))
                .map_or(0, |boundary| boundary + 1);
            unwritten.insert(
                at,
                RecordEvent::SystemPrompt(RecordedPrompt {
                    text: self.system_prompt.clone(),
                    fingerprint: self.prompt_fingerprint.clone(),
                }),
            );
        }
        match records.append_events(&unwritten).await {
            Ok(()) => self.prompt_recorded = true,
            Err(e) => tracing::warn!(
                "could not write to the record file {}: {e}. \
                 The session continues; this turn will not be in the transcript.",
                records.path().display()
            ),
        }
        Ok(())
    }

    /// Return a provider-safe copy of the message history, with the system
    /// prompt first.
    ///
    /// Blob references are expanded back to their original content, adjacent
    /// user messages are merged, and the tool-exchange adjacency is repaired
    /// (orphan tool results dropped, missing results synthesized).
    #[must_use]
    pub fn build_history(&self) -> Vec<Message> {
        self.project(
            &self.messages,
            &context_projector::ProjectOptions::standard(),
        )
    }

    /// A snapshot of this conversation for a forked sub-agent to inherit.
    ///
    /// Deliberately *unprojected*: blob references are expanded, because the
    /// blob store belongs to this agent and the child cannot resolve them, but
    /// the repair passes are left to the child. Projecting here would answer the
    /// still-open `agent` call — the one creating the fork — with the generic
    /// missing-result placeholder, before
    /// [`Agent::with_forked_context`](crate::Agent::with_forked_context) gets
    /// the chance to say what actually happened to it.
    ///
    /// The system prompt is not included: the child has its own.
    #[must_use]
    pub fn fork_snapshot(&self) -> Vec<Message> {
        self.messages
            .iter()
            .map(|m| self.expand_message_blobs(m))
            .collect()
    }

    /// This context's system prompt.
    #[must_use]
    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    /// Build a strict, repaired history for the one-shot resend fallback after
    /// provider tool-exchange / message-structure errors.
    #[must_use]
    pub fn build_repaired_history(&self) -> Vec<Message> {
        self.project(&self.messages, &context_projector::ProjectOptions::strict())
    }

    /// The system prompt and `messages`, some of this conversation's, as a
    /// request carries them.
    fn project(
        &self,
        messages: &[Message],
        options: &context_projector::ProjectOptions,
    ) -> Vec<Message> {
        let expanded: Vec<Message> = messages
            .iter()
            .map(|m| self.expand_message_blobs(m))
            .collect();
        let mut projected = context_projector::project(&expanded, options);
        let mut history = Vec::with_capacity(projected.len() + 1);
        history.push(Message::system(&self.system_prompt));
        history.append(&mut projected);
        history
    }

    /// `text` with each blob reference replaced by the content it points to;
    /// unchanged without a blob store.
    #[must_use]
    pub fn expand_blob_text(&self, text: &str) -> String {
        match &self.blob_store {
            Some(store) => expand_blob_refs(text, store),
            None => text.to_string(),
        }
    }

    fn expand_message_blobs(&self, message: &Message) -> Message {
        let Some(store) = &self.blob_store else {
            return message.clone();
        };
        let mut expanded = message.clone();
        for part in &mut expanded.content {
            if let ContentPart::Text { text } = part {
                *text = expand_blob_refs(text, store);
            }
        }
        expanded
    }

    /// Return the most recent non-empty assistant text, if any.
    #[must_use]
    pub fn last_assistant_text(&self) -> Option<String> {
        self.messages.iter().rev().find_map(|m| {
            if m.role == Role::Assistant && !m.text_content().is_empty() {
                Some(m.text_content())
            } else {
                None
            }
        })
    }

    /// Maximum tokens configured for this context.
    #[must_use]
    pub fn max_tokens(&self) -> u64 {
        self.budget.max_tokens()
    }

    /// The token budget, with its compaction thresholds.
    #[must_use]
    pub fn budget(&self) -> ContextBudget {
        self.budget
    }

    /// Reconfigure the context token budget.
    pub fn set_budget(&mut self, budget: ContextBudget) {
        self.budget = budget;
    }

    /// Learn how the model counts: a request Rusta estimated at `estimated`
    /// tokens ([`Self::request_estimate`]) the provider reported as `reported`
    /// prompt tokens. From then on [`Self::estimate_tokens`] gives the
    /// estimate as the model would count it, so compaction starts where the
    /// window really fills rather than where four characters a token says it
    /// does. The first report sets the ratio and each later one moves it part
    /// of the way, so that one odd request does not swing it.
    pub fn calibrate(&mut self, estimated: u64, reported: u64) {
        if estimated < CALIBRATION_MIN_ESTIMATE || reported == 0 {
            return;
        }
        #[allow(clippy::cast_precision_loss)]
        let observed = reported as f64 / estimated as f64;
        if !(CALIBRATION_BOUNDS.0..=CALIBRATION_BOUNDS.1).contains(&observed) {
            return;
        }
        self.token_scale = Some(self.token_scale.map_or(observed, |scale| {
            scale + (observed - scale) * CALIBRATION_WEIGHT
        }));
    }

    /// Forget what the replies of the model taught ([`Self::calibrate`],
    /// [`Self::observe_cache`]) and that it wrote no summary: another model
    /// counts tokens its own way, keeps its own cache, and may write one.
    pub fn forget_model(&mut self) {
        self.token_scale = None;
        self.summary_failures = 0;
        self.cache_watch.reset();
    }

    /// Judge whether the provider's prompt cache served a request of this
    /// conversation that reported `usage`, sent at Rusta's estimate
    /// `estimated` ([`Self::request_estimate`]): the notice when it keeps
    /// missing ([`crate::cache_watch`]).
    pub fn observe_cache(
        &mut self,
        usage: &lm_bridge::usage::TokenUsage,
        estimated: u64,
    ) -> Option<crate::cache_watch::CacheNotice> {
        self.cache_watch.observe(usage, estimated)
    }

    /// How long ago the conversation's last request was sent, and its prompt
    /// in tokens, when its reply reported usage: what the front-ends' cache
    /// expiry notice and idle compaction judge
    /// ([`crate::cache_watch::expiry_notice`]).
    #[must_use]
    pub fn last_request(&self) -> Option<(std::time::Duration, u64)> {
        self.cache_watch.last_request()
    }

    /// The ratio of the model's count to Rusta's estimate, once a reply has
    /// taught it.
    #[must_use]
    pub fn token_scale(&self) -> Option<f64> {
        self.token_scale
    }

    /// `estimate`, in Rusta's estimated tokens, as the model would count it.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn as_counted(&self, estimate: u64) -> u64 {
        self.token_scale
            .map_or(estimate, |scale| (estimate as f64 * scale).round() as u64)
    }

    /// `counted`, in tokens as the model counts them, in Rusta's estimated ones:
    /// the reverse of [`Self::as_counted`].
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn as_estimated(&self, counted: u64) -> u64 {
        self.token_scale
            .map_or(counted, |scale| (counted as f64 / scale) as u64)
    }

    /// Rusta's estimate of a request carrying this conversation and the tool
    /// table `tools`, before [`Self::calibrate`]'s ratio: what a reply's
    /// count of that request is compared with.
    #[must_use]
    pub fn request_estimate(&self, tools: &[Tool]) -> u64 {
        self.raw_estimate_tokens()
            + tools
                .iter()
                .map(context_compaction::estimate_tool_tokens)
                .sum::<u64>()
    }

    /// Replace the system prompt.
    pub fn set_system_prompt(&mut self, prompt: impl Into<String>) {
        let prompt = prompt.into();
        if prompt != self.system_prompt {
            self.prompt_recorded = false;
        }
        self.system_prompt = prompt;
    }

    /// Say what the system prompt was built from, its folder listings left
    /// out ([`RecordedPrompt::fingerprint`]): a resume whose prompt has the
    /// same sends the recorded one as it was.
    pub fn set_prompt_fingerprint(&mut self, fingerprint: Option<String>) {
        if fingerprint != self.prompt_fingerprint {
            self.prompt_recorded = false;
        }
        self.prompt_fingerprint = fingerprint;
    }

    /// Whether the estimated token count exceeds the hard budget.
    #[must_use]
    pub fn is_over_budget(&self) -> bool {
        self.estimate_tokens() > self.budget.max_tokens()
    }

    /// Whether a proactive compaction should run before a request that offers
    /// `tools`: the request is past the proactive threshold, and the
    /// conversation has grown since the last compaction.
    ///
    /// A compaction that could not bring the context under the threshold (the
    /// messages it must keep are that large) is not retried on every step:
    /// the next attempt waits until the context has grown by another 5 % of
    /// the window.
    #[must_use]
    pub fn needs_proactive_compaction(&self, tools: &[Tool]) -> bool {
        let conversation = self.estimate_tokens();
        let request = self.as_counted(self.request_estimate(tools));
        if request <= self.budget.proactive_threshold {
            return false;
        }
        let table = request.saturating_sub(conversation);
        match self.last_compacted_tokens {
            Some(after) if after.saturating_add(table) > self.budget.proactive_threshold => {
                conversation >= after.saturating_add(self.budget.max_tokens / 20)
            }
            _ => true,
        }
    }

    /// Drop the oldest tool results until the estimate is at most
    /// `target_tokens`, and return how many went. The calls stay, and a
    /// request says of each that its result is missing.
    pub fn drop_tool_results(&mut self, target_tokens: u64) -> usize {
        let mut dropped = 0;
        while self.messages.len() > MIN_PRESERVED_MESSAGES && self.estimate_tokens() > target_tokens
        {
            let Some(oldest) = self.messages.iter().position(|m| m.role == Role::Tool) else {
                break;
            };
            self.messages.remove(oldest);
            dropped += 1;
        }
        dropped
    }

    /// One past the last message of the block starting at `idx`: an assistant
    /// tool call together with the results that follow it, or one message.
    fn block_end(&self, idx: usize) -> usize {
        if self.messages[idx].role == Role::Assistant && !self.messages[idx].tool_calls.is_empty() {
            let mut end = idx + 1;
            while end < self.messages.len() && self.messages[end].role == Role::Tool {
                end += 1;
            }
            end
        } else {
            idx + 1
        }
    }

    /// Compact the context: replace it with a model-written handoff summary,
    /// or — when no summary can be had — evict the oldest messages down to
    /// `target` tokens, which the kept parts of a summarized context are
    /// measured by as well.
    ///
    /// The summary path keeps the user's own messages (the first and the
    /// latest request, and what fits of those in between), then the summary —
    /// with the live todo list and a pointer into the records file appended —
    /// then the latest step as it was, when there is room for it, and an
    /// anchor telling the model to go on with the work
    /// ([`context_compaction::apply_compaction`]). The summarizer sees the
    /// conversation up to the step that is kept, exactly as the provider was
    /// last sent it, so that its prompt cache serves the request; only a
    /// conversation that does not fit the window is trimmed, from the oldest
    /// end. It gets up to
    /// [`set_compaction_max_attempts`](Self::set_compaction_max_attempts)
    /// requests in all. After [`MAX_SUMMARY_FAILURES`] compactions in a row
    /// without a summary, or one whose request could not be made to fit, no
    /// further summary is asked for until a requested compaction gets one or
    /// the model changes.
    ///
    /// The eviction path never removes the first or the latest user message,
    /// and leaves a note saying how many messages went and where they can
    /// still be read.
    ///
    /// Returns what happened; only a cancellation is an error.
    pub async fn compact(
        &mut self,
        inputs: CompactionInputs<'_>,
        target: u64,
    ) -> Result<CompactionNotice, AgentError> {
        let tokens_before = self.estimate_tokens();
        if self.messages.is_empty() {
            return Ok(CompactionNotice::Unchanged {
                reason: "there is nothing to compact".to_string(),
            });
        }
        // Everything the summary replaces must be on disk before the pointer
        // to it is written.
        self.persist().await?;

        let kept = self.kept_step(target);
        let summary = match inputs.llm {
            Some(_) if !inputs.requested && self.summary_failures >= MAX_SUMMARY_FAILURES => {
                Err(SummaryFailure::Failed(
                    "earlier ones could not be had either; /compact or another model tries again"
                        .to_string(),
                ))
            }
            Some(llm) => {
                let summary = self.request_summary(llm, &inputs, kept).await;
                match &summary {
                    Ok(_) => self.summary_failures = 0,
                    Err(SummaryFailure::Failed(_)) => self.summary_failures += 1,
                    Err(SummaryFailure::TooLarge(_)) => {
                        self.summary_failures = MAX_SUMMARY_FAILURES;
                    }
                    Err(SummaryFailure::Cancelled) => {}
                }
                summary
            }
            None => Err(SummaryFailure::Failed("no model is attached".to_string())),
        };
        match summary {
            Ok(summary) => {
                let text = self
                    .summary_message(&summary, kept, inputs.todo.as_deref())
                    .await;
                self.messages = context_compaction::apply_compaction(
                    &self.messages,
                    &text,
                    KeptRequests::for_target(self.as_estimated(target)),
                );
                if self.records.is_some() {
                    // Only the summary is recorded: replaying it regenerates
                    // the rest of the compacted shape.
                    self.unwritten
                        .push(RecordEvent::Message(Message::user(text)));
                }
                let tokens_after = self.estimate_tokens();
                self.last_compacted_tokens = Some(tokens_after);
                Ok(CompactionNotice::Summarized {
                    tokens_before,
                    tokens_after,
                })
            }
            Err(SummaryFailure::Cancelled) => Err(AgentError::Interrupted),
            Err(SummaryFailure::TooLarge(reason) | SummaryFailure::Failed(reason)) => {
                tracing::warn!("compaction could not summarize ({reason}); evicting instead");
                Ok(self.evict_with_notice(target, reason))
            }
        }
    }

    /// Where the latest step begins, when a compaction down to `target` tokens
    /// has room for it and what follows it beside the summary and the user's
    /// requests.
    fn kept_step(&self, target: u64) -> Option<usize> {
        let target = self.as_estimated(target);
        let start = context_compaction::latest_step(&self.messages)?;
        let (before, step) = self.messages.split_at(start);
        let cost = |message: &Message| {
            context_compaction::estimate_tokens_for_message(&self.expand_message_blobs(message))
        };
        let KeptRequests { each, others } = KeptRequests::for_target(target);
        let requests: u64 = before
            .iter()
            .filter(|m| context_compaction::is_real_user_input(m))
            .map(|m| cost(m).min(each))
            .fold(0, u64::saturating_add)
            .min(2 * each + others);
        let needed = context_compaction::estimate_tokens(&self.system_prompt)
            + COMPACTION_SUMMARY_ROOM.min(target / 8)
            + requests
            + context_compaction::carried_definitions(before, step).map_or(0, |m| cost(&m))
            + step.iter().map(cost).sum::<u64>();
        (needed <= target).then_some(start)
    }

    /// The message a compaction puts in place of what `summary` tells: the
    /// summary, what it leaves out, the live todo list, and where the replaced
    /// messages can still be read. `kept` is where the step that is kept
    /// begins ([`Self::kept_step`]).
    async fn summary_message(
        &mut self,
        summary: &Summary,
        kept: Option<usize>,
        todo: Option<&str>,
    ) -> String {
        let mut sections = vec![context_compaction::build_compaction_summary_text(
            &summary.text,
        )];
        if summary.unread > 0 {
            sections.push(context_compaction::build_unread_note(summary.unread));
        }
        if kept.is_some() {
            sections.push(context_compaction::KEPT_STEP_NOTE.to_string());
        }
        if let Some(todo) = todo.filter(|t| !t.trim().is_empty()) {
            sections.push(format!("## TODO list\n{}", todo.trim_end()));
        }
        let kept = kept.map_or(0, |start| self.messages.len() - start);
        if let Some(window) = self.records_window(kept).await {
            sections.push(context_compaction::build_records_pointer(&window));
            self.compacted_through_line = window.last_line;
        }
        sections.join("\n\n")
    }

    /// Evicts down to `target_tokens` ([`evict_protected`](Self::evict_protected))
    /// and leaves a note after the first user message saying how many
    /// messages went and where they can still be read. `reason` says why a
    /// summary was not made instead.
    pub fn evict_with_notice(&mut self, target_tokens: u64, reason: String) -> CompactionNotice {
        let tokens_before = self.estimate_tokens();
        let removed = self.evict_protected(target_tokens);
        if removed == 0 {
            self.last_compacted_tokens = Some(tokens_before);
            return CompactionNotice::Unchanged { reason };
        }
        let notice = context_compaction::build_removal_notice(removed, self.records_path());
        let at = self
            .messages
            .iter()
            .position(context_compaction::is_real_user_input)
            .map_or(0, |first| first + 1);
        self.messages.insert(at, Message::user(notice));
        let tokens_after = self.estimate_tokens();
        self.last_compacted_tokens = Some(tokens_after);
        CompactionNotice::Evicted {
            removed,
            tokens_before,
            tokens_after,
            reason,
        }
    }

    /// Where compaction aims: half the window, well clear of the proactive
    /// threshold.
    #[must_use]
    pub fn compaction_target(&self) -> u64 {
        self.budget.block_threshold()
    }

    /// Asks `llm` for a handoff summary of the history before `kept`, or of
    /// all of it.
    async fn request_summary(
        &self,
        llm: &dyn Llm,
        inputs: &CompactionInputs<'_>,
        kept: Option<usize>,
    ) -> Result<Summary, SummaryFailure> {
        let mut history = self.project(
            &self.messages[..kept.unwrap_or(self.messages.len())],
            &context_projector::ProjectOptions::standard(),
        );
        let system = history.remove(0);
        if history.is_empty() {
            return Err(SummaryFailure::Failed(
                "there is nothing to summarize".to_string(),
            ));
        }
        let has_todos = inputs.todo.as_deref().is_some_and(|t| !t.trim().is_empty());
        let instruction = Message::user(context_compaction::render_compaction_instruction(
            self.records.is_some(),
            has_todos,
            inputs.instruction.as_deref(),
        ));

        // Fit the summarizer's input to the window up front:
        // an overrun costs a request and says nothing about how much to cut.
        let overhead = context_compaction::estimate_tokens_for_message(&system)
            + context_compaction::estimate_tokens_for_message(&instruction)
            + inputs
                .tools
                .iter()
                .map(context_compaction::estimate_tool_tokens)
                .sum::<u64>();
        let budget = self.summary_input_budget().saturating_sub(overhead);
        let whole = history.len();
        let mut messages = if budget > 0 && estimate_messages(&history) > budget {
            let recent = keep_recent_within(&history, budget);
            if recent.is_empty() { history } else { recent }
        } else {
            history
        };

        let max_attempts = self.compaction_max_attempts;
        let mut attempts = 0u32;
        let mut shrinks = COMPACTION_SHRINK_RATIOS.iter();
        // Less of the conversation, from its end; `None` when there is no less.
        let mut shrink = |messages: &[Message]| -> Option<Vec<Message>> {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let target = (estimate_messages(messages) as f64 * shrinks.next()?) as u64;
            let recent = keep_recent_within(messages, target);
            (!recent.is_empty()).then_some(recent)
        };
        let mut transient_retries = 0u32;
        // The reply that called tools and what it was told, once there was one.
        let mut correction = Vec::new();
        loop {
            attempts += 1;
            if inputs.cancel.is_cancelled() {
                return Err(SummaryFailure::Cancelled);
            }
            let mut request = Vec::with_capacity(messages.len() + 2);
            request.push(system.clone());
            request.extend(messages.iter().cloned());
            request.push(instruction.clone());
            request.extend(correction.iter().cloned());
            let exhausted = attempts >= max_attempts;
            let result = llm
                .summarize(
                    request,
                    inputs.tools.to_vec(),
                    Some(COMPACTION_MAX_OUTPUT_TOKENS),
                    inputs.cancel,
                )
                .await;
            let retry_after = match result {
                Ok(step) => {
                    if let Some(ledger) = inputs.ledger {
                        ledger.record(llm.model_name(), &step.usage);
                    }
                    // What it says beside its calls is about the work it went
                    // on with, not a summary.
                    if !step.message.tool_calls.is_empty() {
                        if exhausted || !correction.is_empty() {
                            return Err(SummaryFailure::Failed(
                                "the model called tools instead of writing the summary".to_string(),
                            ));
                        }
                        correction = context_compaction::reject_tool_calls(step.message);
                        continue;
                    }
                    if step.finish_reason == Some(FinishReason::Length) {
                        // Less to summarize makes a shorter summary.
                        let less = shrink(&messages).filter(|_| !exhausted);
                        let Some(less) = less else {
                            return Err(SummaryFailure::Failed(format!(
                                "the summary was cut off by the output limit ({attempts} attempts)"
                            )));
                        };
                        messages = less;
                        correction.clear();
                        continue;
                    }
                    let text = step.message.text_content().trim().to_string();
                    if !text.is_empty() {
                        return Ok(Summary {
                            text,
                            unread: whole - messages.len(),
                        });
                    }
                    if exhausted {
                        return Err(SummaryFailure::Failed(format!(
                            "the summary came back empty ({attempts} attempts)"
                        )));
                    }
                    None
                }
                Err(LlmError::Cancelled) => return Err(SummaryFailure::Cancelled),
                Err(e) if e.is_context_overflow() => {
                    let less = shrink(&messages).filter(|_| !exhausted);
                    let Some(less) = less else {
                        return Err(SummaryFailure::TooLarge(e.to_string()));
                    };
                    messages = less;
                    correction.clear();
                    continue;
                }
                Err(e) if !exhausted && !e.is_fatal() && llm.is_retryable_error(&e) => {
                    e.retry_after()
                }
                Err(e) => return Err(SummaryFailure::Failed(e.to_string())),
            };
            transient_retries += 1;
            let delay = Duration::from_secs_f64(crate::agent_loop::retry::chosen_delay(
                transient_retries,
                retry_after,
            ));
            tokio::select! {
                () = tokio::time::sleep(delay) => {}
                () = inputs.cancel.cancelled() => return Err(SummaryFailure::Cancelled),
            }
        }
    }

    /// The most tokens, by Rusta's estimate, a request for a summary may hold.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn summary_input_budget(&self) -> u64 {
        let window = self.budget.max_tokens();
        let room = window.saturating_sub(COMPACTION_OUTPUT_RESERVE.min(window / 16));
        let ratio = if self.token_scale.is_some() {
            COMPACTION_INPUT_RATIO
        } else {
            COMPACTION_UNCOUNTED_INPUT_RATIO
        };
        self.as_estimated((room as f64 * ratio) as u64)
    }

    /// The records-file lines a compaction starting now replaces, when this
    /// session keeps records: all but those of the last `kept` messages.
    async fn records_window(&self, kept: usize) -> Option<RecordsWindow> {
        let records = self.records.as_ref()?;
        let path = records.path();
        let last_line = count_lines(path).await?.saturating_sub(kept);
        // The current conversation's lines: one before it is not summarized.
        let begins_after = usize::try_from(records.conversation_line()).unwrap_or(usize::MAX);
        let first_line = self.compacted_through_line.max(begins_after) + 1;
        (last_line >= first_line).then(|| RecordsWindow {
            path: path.to_path_buf(),
            first_line,
            last_line,
            blob_dir: self.blob_dir().map(Path::to_path_buf),
        })
    }

    /// Removes the oldest messages until the estimate is at most
    /// `target_tokens`, and returns how many went.
    ///
    /// Never removes the first or the latest message the user wrote, a
    /// compaction summary, or the last message; an assistant tool call goes
    /// together with its results, and a block holding a protected message
    /// stays.
    pub fn evict_protected(&mut self, target_tokens: u64) -> usize {
        let mut chars = self.system_prompt.len() + self.messages_chars();
        let mut removed = 0;
        while chars / 4 > target_tokens as usize && self.messages.len() > MIN_PRESERVED_MESSAGES {
            let first_user = self
                .messages
                .iter()
                .position(context_compaction::is_real_user_input);
            let last_user = self
                .messages
                .iter()
                .rposition(context_compaction::is_real_user_input);
            let last = self.messages.len() - 1;
            let protected = |i: usize, m: &Message| {
                Some(i) == first_user
                    || Some(i) == last_user
                    || i == last
                    || context_compaction::is_compaction_summary_message(m)
            };
            let mut idx = 0;
            let block = loop {
                if idx >= self.messages.len() {
                    break None;
                }
                let end = self.block_end(idx);
                if (idx..end).any(|i| protected(i, &self.messages[i])) {
                    idx = end;
                    continue;
                }
                break Some((idx, end));
            };
            let Some((start, end)) = block else {
                break;
            };
            let evicted: Vec<Message> = self.messages.drain(start..end).collect();
            for message in &evicted {
                chars = chars.saturating_sub(self.message_chars(message));
            }
            removed += evicted.len();
        }
        removed
    }

    /// Replace the oldest inline media in the history with notes — half of it
    /// by size, at least one item — after the provider rejected a request as
    /// too large. A note names the file when the media's caption did. Returns
    /// how many items were replaced; `0` means there was no media to drop.
    pub fn omit_oldest_media(&mut self) -> usize {
        let mut inline = Vec::new();
        for (m, message) in self.messages.iter().enumerate() {
            for (p, part) in message.content.iter().enumerate() {
                if let Some(url) = lm_bridge::media::media_url(part)
                    .filter(|url| lm_bridge::media::is_data_url(url))
                {
                    inline.push((m, p, url.len()));
                }
            }
        }
        let total: usize = inline.iter().map(|(_, _, len)| len).sum();
        let mut remaining = total;
        let mut omitted = 0;
        for (m, p, len) in inline {
            if omitted > 0 && remaining <= total / 2 {
                break;
            }
            let content = &self.messages[m].content;
            let kind = lm_bridge::media::media_kind(&content[p]);
            let path = content[..p].iter().rev().find_map(|part| match part {
                ContentPart::Text { text } => {
                    crate::tools::builtin::read_media::caption_path(text).map(str::to_string)
                }
                _ => None,
            });
            let note = match path {
                Some(path) => format!("[{kind} omitted to fit the request size limit — {path}]"),
                None => format!("[{kind} omitted to fit the request size limit]"),
            };
            self.messages[m].content[p] = ContentPart::text(note);
            remaining -= len;
            omitted += 1;
        }
        omitted
    }

    /// Synthesize error tool results for tool calls that were abandoned before
    /// a result could be recorded (e.g. the turn was interrupted or tool
    /// execution failed en masse). This prevents orphan assistant tool_calls
    /// from bricking subsequent provider requests.
    pub fn close_abandoned_tool_calls(&mut self, tool_calls: &[lm_bridge::message::ToolCall]) {
        for tc in tool_calls {
            self.push(Message::tool_result(
                &tc.id,
                format!(
                    "Error: tool exchange abandoned before a result was received for {}({}).",
                    tc.name,
                    tc.arguments.as_deref().unwrap_or("{}")
                ),
            ));
        }
    }

    /// Remove all non-system messages, along with anything not yet written.
    /// Drop the history this process holds, to be replayed from the records
    /// again. Nothing is recorded: the records already hold it.
    pub fn clear_messages(&mut self) {
        self.messages.clear();
        self.unwritten.clear();
        self.last_compacted_tokens = None;
    }

    /// End the conversation and begin a new one (`/new`, `/clear`): the
    /// history goes, and the records say so, so that a resume continues the
    /// new conversation, not the old one, which stays in the file.
    pub fn start_new_conversation(&mut self) {
        self.messages.clear();
        self.last_compacted_tokens = None;
        // A compaction's pointer covers the new conversation's lines alone.
        self.compacted_through_line = 0;
        if self.records.is_some() {
            self.unwritten.push(RecordEvent::NewConversation);
            self.prompt_recorded = false;
        }
    }

    /// Undo the last user/assistant turn.
    ///
    /// Removes the most recent message the user wrote and every message added
    /// after it — injected reminders and notifications do not count as the
    /// start of a turn. Returns the number of messages removed.
    pub fn undo_last_turn(&mut self) -> usize {
        self.undo_turns(1).unwrap_or(0)
    }

    /// How many turns [`undo_turns`](Self::undo_turns) can remove right now:
    /// the count of messages in the conversation that start a turn.
    #[must_use]
    pub fn undoable_turns(&self) -> usize {
        self.messages
            .iter()
            .filter(|m| context_compaction::is_real_user_input(m))
            .count()
    }

    /// Undo the last `count` user/assistant turns.
    ///
    /// Like [`undo_last_turn`](Self::undo_last_turn), the cut lands on the
    /// `count`-th most recent message the user wrote, and every message added
    /// after it goes — injected reminders and notifications do not count as
    /// the start of a turn. A count that exceeds what can be undone is an
    /// error and removes nothing.
    ///
    /// Returns the number of messages removed.
    pub fn undo_turns(&mut self, count: usize) -> Result<usize, UndoError> {
        let removed = self.cut_turns(count)?;
        // Recorded after what the turns wrote, so that a resume takes them
        // away again.
        if removed > 0 && self.records.is_some() {
            self.unwritten.push(RecordEvent::Undo { turns: count });
        }
        Ok(removed)
    }

    /// Remove the last `count` turns from the history, as
    /// [`undo_turns`](Self::undo_turns) does, without recording it.
    fn cut_turns(&mut self, count: usize) -> Result<usize, UndoError> {
        if count == 0 {
            return Ok(0);
        }
        let original_len = self.messages.len();
        let mut seen = 0usize;
        let mut cut = None;
        for (i, message) in self.messages.iter().enumerate().rev() {
            if context_compaction::is_real_user_input(message) {
                seen += 1;
                if seen == count {
                    cut = Some(i);
                    break;
                }
            }
        }
        let Some(idx) = cut else {
            return Err(UndoError::Insufficient {
                requested: count,
                undoable: seen,
            });
        };
        self.messages.truncate(idx);
        self.last_compacted_tokens = None;
        Ok(original_len - idx)
    }

    /// The tokens the system prompt and the conversation hold, as the model
    /// counts them once a reply has taught Rusta how it does
    /// ([`Self::calibrate`]), and by four characters a token before.
    #[must_use]
    pub fn estimate_tokens(&self) -> u64 {
        self.as_counted(self.raw_estimate_tokens())
    }

    /// The system prompt and the conversation at four characters a token:
    /// cheap enough to run on every step.
    fn raw_estimate_tokens(&self) -> u64 {
        let total_chars: usize = self
            .system_prompt
            .len()
            .saturating_add(self.messages_chars());
        (total_chars / 4) as u64
    }

    fn messages_chars(&self) -> usize {
        self.messages.iter().map(|m| self.message_chars(m)).sum()
    }

    fn message_chars(&self, message: &Message) -> usize {
        let content: usize = message
            .content
            .iter()
            .map(|p| match p {
                ContentPart::Text { text } => {
                    if let Some(store) = &self.blob_store {
                        expand_blob_refs(text, store).len()
                    } else {
                        text.len()
                    }
                }
                ContentPart::Think { think } => think.len(),
                ContentPart::ReasoningDetails { details } => {
                    serde_json::Value::from(details.clone()).to_string().len()
                }
                _ => 0,
            })
            .sum();
        let tools: usize = message
            .tool_calls
            .iter()
            .map(|tc| {
                tc.name.len()
                    + tc.arguments.as_ref().map_or(0, std::string::String::len)
                    + tc.id.len()
            })
            .sum();
        content + tools
    }
}

/// Expand all `<blob id="..."/>` markers in `text` using `store`.
fn expand_blob_refs(text: &str, store: &BlobStore) -> String {
    crate::blob::MARKER_RE
        .replace_all(text, |caps: &regex::Captures| {
            let id = &caps[1];
            match store.read(id) {
                Some(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
                None => format!("[blob {id} missing]"),
            }
        })
        .into_owned()
}

fn estimate_messages(messages: &[Message]) -> u64 {
    messages
        .iter()
        .map(context_compaction::estimate_tokens_for_message)
        .sum()
}

/// The most recent messages whose estimate fits `budget`, without a leading
/// tool result whose call was cut away. Empty when not even the last fits.
fn keep_recent_within(messages: &[Message], budget: u64) -> Vec<Message> {
    let mut start = messages.len();
    let mut used = 0u64;
    for (i, message) in messages.iter().enumerate().rev() {
        let tokens = context_compaction::estimate_tokens_for_message(message);
        if used + tokens > budget {
            break;
        }
        used += tokens;
        start = i;
    }
    let mut kept = messages[start..].to_vec();
    let leading_results = kept.iter().take_while(|m| m.role == Role::Tool).count();
    kept.drain(..leading_results);
    kept
}

/// Lines in `path` (a final line without a newline counts), or `None` when it
/// cannot be read.
async fn count_lines(path: &Path) -> Option<usize> {
    let mut file = tokio::fs::File::open(path).await.ok()?;
    let mut buf = vec![0u8; 64 * 1024];
    let mut lines = 0usize;
    let mut last = b'\n';
    loop {
        let n = file.read(&mut buf).await.ok()?;
        if n == 0 {
            break;
        }
        lines += buf[..n].iter().filter(|&&b| b == b'\n').count();
        last = buf[n - 1];
    }
    if last != b'\n' {
        lines += 1;
    }
    Some(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lm_bridge::message::ToolCall;

    /// The first exchange is the user's first prompt, past the reminders
    /// before it, and the last text the model gave before the next prompt.
    /// The provider's count of each request teaches how the model counts:
    /// the first report sets the ratio, later ones move it part of the way,
    /// and the estimates follow it until another model is attached.
    #[test]
    fn the_estimate_follows_how_the_model_counts() {
        let mut ctx = ContextMemory::new("s".repeat(40_000), 100_000);
        let raw = ctx.estimate_tokens();
        assert_eq!(raw, 10_000);
        assert_eq!(ctx.token_scale(), None);

        ctx.calibrate(10_000, 12_000);
        assert_eq!(ctx.token_scale(), Some(1.2));
        assert_eq!(ctx.estimate_tokens(), 12_000);
        assert_eq!(ctx.as_counted(1_000), 1_200);

        // A later report moves the ratio by a share of the difference.
        ctx.calibrate(10_000, 22_000);
        let scale = ctx.token_scale().unwrap();
        assert!((scale - 1.5).abs() < 1e-9, "{scale}");

        // A small request, a report of nothing and an implausible ratio
        // teach nothing.
        for (estimated, reported) in [
            (1_000, 3_000),
            (10_000, 0),
            (10_000, 31_000),
            (10_000, 4_000),
        ] {
            ctx.calibrate(estimated, reported);
            assert!((ctx.token_scale().unwrap() - 1.5).abs() < 1e-9);
        }

        ctx.forget_model();
        assert_eq!(ctx.token_scale(), None);
        assert_eq!(ctx.estimate_tokens(), raw);
    }

    /// Compaction starts where the window fills by the model's count: a
    /// conversation under the trigger by Rusta's estimate is over it once
    /// the model has shown it counts more.
    #[test]
    fn compaction_starts_where_the_model_counts_the_window_full() {
        let mut ctx = ContextMemory::new("system", 10_000);
        ctx.add_user_message("x".repeat(32_000));
        assert!(!ctx.needs_proactive_compaction(&[]));
        ctx.calibrate(8_000, 10_000);
        assert!(ctx.needs_proactive_compaction(&[]));
    }

    /// The tool table takes its part of the window, so it counts towards the
    /// trigger; and what a compaction cannot free does not bring the next one
    /// on at once.
    #[test]
    fn compaction_starts_where_the_whole_request_fills_the_window() {
        let mut ctx = ContextMemory::new("system", 10_000);
        ctx.add_user_message("x".repeat(32_000));
        let tools = [Tool::new(
            "search",
            "x".repeat(6_000),
            serde_json::json!({}),
        )];
        assert!(!ctx.needs_proactive_compaction(&[]));
        assert!(ctx.needs_proactive_compaction(&tools));
        ctx.last_compacted_tokens = Some(ctx.estimate_tokens());
        assert!(!ctx.needs_proactive_compaction(&tools));
        ctx.add_user_message("y".repeat(2_000));
        assert!(ctx.needs_proactive_compaction(&tools));
    }

    /// The tool table is part of what a reply counts, so the estimate it is
    /// compared with carries it.
    #[test]
    fn a_request_estimate_carries_the_tool_table() {
        let ctx = ContextMemory::new("s".repeat(4_000), 100_000);
        let tool = Tool::new("probe", "d".repeat(400), serde_json::json!({}));
        assert_eq!(
            ctx.request_estimate(std::slice::from_ref(&tool)),
            1_000 + context_compaction::estimate_tool_tokens(&tool)
        );
        assert_eq!(ctx.request_estimate(&[]), 1_000);
    }

    #[test]
    fn the_first_exchange_is_the_first_prompt_and_its_answer() {
        let mut context = ContextMemory::new("sys", 100_000);
        context
            .add_user_message("<system-reminder>\nToday's date is 2026-10-19.\n</system-reminder>");
        context.add_user_message("Fix the login test.");
        assert_eq!(context.first_exchange(), None, "no answer yet");
        context.add_message(Message::assistant_text("Looking at it."));
        context.add_message(Message::assistant_tool_calls(vec![ToolCall::new(
            "tc", "bash",
        )]));
        context.add_message(Message::tool_result("tc", "ok"));
        context.add_message(Message::assistant_text("Fixed: the cookie was renamed."));
        context.add_user_message("Now the docs.");
        context.add_message(Message::assistant_text("Docs updated."));
        assert_eq!(
            context.first_exchange(),
            Some((
                "Fix the login test.".to_string(),
                "Fixed: the cookie was renamed.".to_string()
            ))
        );
    }

    /// The date is announced once per day; a compaction or a clear that drops
    /// the reminder leads to a new one, and a replayed history keeps its own.
    #[test]
    fn the_date_is_announced_once_per_day() {
        let day = |d| chrono::NaiveDate::from_ymd_opt(2026, 9, d).unwrap();
        let mut ctx = ContextMemory::new("system", 100_000);

        assert!(ctx.announce_date(day(24)));
        assert!(!ctx.announce_date(day(24)), "already announced");
        ctx.add_user_message("hello");
        assert!(
            !ctx.announce_date(day(24)),
            "a later message does not hide it"
        );
        assert!(ctx.announce_date(day(25)), "a new day is announced");
        let reminders = ctx
            .fork_snapshot()
            .iter()
            .filter(|m| crate::prompt::parse_date_reminder(&m.text_content()).is_some())
            .count();
        assert_eq!(reminders, 2);

        // The projection merges the reminder into the next user message, at
        // its start.
        let first = ctx
            .build_history()
            .into_iter()
            .find(|m| m.role == Role::User)
            .expect("a user message")
            .text_content();
        assert!(
            first.starts_with(&crate::prompt::date_reminder(day(24))),
            "{first}"
        );

        ctx.clear_messages();
        assert!(
            ctx.announce_date(day(25)),
            "a cleared context is told again"
        );

        // A resumed session replays its records, where the reminder is a
        // message of its own.
        let mut resumed = ContextMemory::new("system", 100_000);
        resumed.replay_messages(ctx.fork_snapshot());
        assert!(
            !resumed.announce_date(day(25)),
            "the replayed reminder counts"
        );
    }
    use async_trait::async_trait;

    use crate::agent_loop::types::StepResult;
    use lm_bridge::usage::TokenUsage;

    fn text_step(text: &str, finish_reason: FinishReason) -> StepResult {
        StepResult {
            message: Message::assistant_text(text),
            usage: TokenUsage::empty(),
            finish_reason: Some(finish_reason),
            response_id: None,
            stop_reason: None,
        }
    }

    /// A summarizer that plays back a script of results and records what it
    /// was asked.
    struct ScriptedSummarizer {
        script: std::sync::Mutex<Vec<Result<StepResult, LlmError>>>,
        requests: std::sync::Mutex<Vec<(Vec<Message>, Vec<Tool>)>>,
    }

    impl ScriptedSummarizer {
        fn new(script: Vec<Result<StepResult, LlmError>>) -> Self {
            Self {
                script: std::sync::Mutex::new(script),
                requests: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn answering(summary: &str) -> Self {
            Self::new(vec![Ok(text_step(summary, FinishReason::Stop))])
        }

        fn requests(&self) -> Vec<(Vec<Message>, Vec<Tool>)> {
            self.requests.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl Llm for ScriptedSummarizer {
        fn model_name(&self) -> &str {
            "scripted-summarizer"
        }

        async fn chat(
            &self,
            _messages: Vec<Message>,
            _tools: Vec<Tool>,
            _callbacks: crate::agent_loop::llm::LlmCallbacks,
            _cancel: &CancellationToken,
        ) -> Result<StepResult, LlmError> {
            panic!("compaction must use summarize, not chat");
        }

        async fn summarize(
            &self,
            messages: Vec<Message>,
            tools: Vec<Tool>,
            _max_output_tokens: Option<u32>,
            _cancel: &CancellationToken,
        ) -> Result<StepResult, LlmError> {
            self.requests.lock().unwrap().push((messages, tools));
            let mut script = self.script.lock().unwrap();
            if script.is_empty() {
                Err(LlmError::ApiConnection("script exhausted".into()))
            } else {
                script.remove(0)
            }
        }
    }

    fn inputs<'a>(
        llm: Option<&'a dyn Llm>,
        tools: &'a [Tool],
        todo: Option<&str>,
        cancel: &'a CancellationToken,
    ) -> CompactionInputs<'a> {
        CompactionInputs {
            llm,
            tools,
            todo: todo.map(str::to_string),
            instruction: None,
            requested: false,
            cancel,
            ledger: None,
        }
    }

    /// A small window holding a task statement, many large tool results, and a
    /// latest request — the shape proactive compaction meets in practice.
    fn crowded_context() -> ContextMemory {
        let mut ctx = ContextMemory::new("system", 4_000);
        ctx.add_user_message("the task: port the parser to Rust");
        for i in 0..12 {
            let id = format!("tc{i}");
            ctx.add_message(Message::assistant_tool_calls(vec![ToolCall::new(
                &id, "bash",
            )]));
            ctx.add_message(Message::tool_result(&id, "log line\n".repeat(150)));
        }
        ctx.add_user_message("now also add tests");
        ctx.add_message(Message::assistant_tool_calls(vec![ToolCall::new(
            "last", "bash",
        )]));
        ctx.add_message(Message::tool_result("last", "ok"));
        ctx
    }

    fn texts(ctx: &ContextMemory) -> Vec<String> {
        ctx.messages.iter().map(Message::text_content).collect()
    }

    #[test]
    fn test_context_budget_threshold_is_ninety_percent() {
        let budget = ContextBudget::new(1000);
        assert_eq!(budget.max_tokens(), 1000);
        assert_eq!(budget.proactive_threshold(), 900);
    }

    #[test]
    fn test_context_budget_block_threshold_is_fifty_percent() {
        let budget = ContextBudget::new(1000);
        assert_eq!(budget.block_threshold(), 500);
    }

    /// A model that reserves output compacts before the context grows into
    /// it: DeepSeek's 256K of a 1M window moves the trigger to 786,432.
    #[test]
    fn an_output_reservation_lowers_the_proactive_threshold() {
        let deepseek = ContextBudget::reserving_output(1_048_576, Some(262_144));
        assert_eq!(deepseek.proactive_threshold(), 786_432);
        assert_eq!(deepseek.block_threshold(), 524_288);
        // A reservation inside the 10 % margin changes nothing.
        assert_eq!(
            ContextBudget::reserving_output(1000, Some(50)).proactive_threshold(),
            900
        );
        // One that would leave less than the compaction target holds at it.
        assert_eq!(
            ContextBudget::reserving_output(1000, Some(900)).proactive_threshold(),
            500
        );
        assert_eq!(
            ContextBudget::reserving_output(1000, None).proactive_threshold(),
            900
        );
    }

    /// `compaction_threshold` sets the fraction of the window at which
    /// compaction starts: within 0.50–0.99, a value outside and no value keep
    /// the default 90 %, and the model's output reservation still caps it.
    #[test]
    fn a_compaction_threshold_sets_the_proactive_trigger() {
        let at = |ratio| ContextBudget::with_threshold_ratio(1000, None, ratio);
        assert_eq!(at(Some(0.75)).proactive_threshold(), 750);
        assert_eq!(at(Some(0.5)).proactive_threshold(), 500);
        assert_eq!(at(Some(0.99)).proactive_threshold(), 990);
        assert_eq!(at(None).proactive_threshold(), 900);
        assert_eq!(at(Some(0.49)).proactive_threshold(), 900);
        assert_eq!(at(Some(1.0)).proactive_threshold(), 900);
        assert_eq!(at(Some(f64::NAN)).proactive_threshold(), 900);
        // The reservation still lowers the threshold, and never below the
        // block threshold.
        assert_eq!(
            ContextBudget::with_threshold_ratio(1000, Some(400), Some(0.8)).proactive_threshold(),
            600
        );
        assert_eq!(
            ContextBudget::with_threshold_ratio(1000, Some(900), Some(0.8)).proactive_threshold(),
            500
        );
    }

    /// Proactive compaction keeps the first and the latest user message and
    /// the latest step, writes the summary, and ends with the continuation
    /// anchor.
    #[tokio::test]
    async fn proactive_compaction_summarizes_and_anchors() {
        let mut ctx = crowded_context();
        assert!(ctx.needs_proactive_compaction(&[]));
        let llm = ScriptedSummarizer::answering("Ported the lexer; tests remain.");
        let tools = [Tool::new("bash", "Run a command", serde_json::json!({}))];
        let cancel = CancellationToken::new();

        let notice = ctx
            .compact(
                inputs(Some(&llm), &tools, Some("[ ] 1: write tests"), &cancel),
                ctx.budget.block_threshold(),
            )
            .await
            .unwrap();

        assert!(
            matches!(notice, CompactionNotice::Summarized { tokens_before, tokens_after } if tokens_after < tokens_before),
            "{notice:?}"
        );
        let texts = texts(&ctx);
        assert_eq!(texts[0], "the task: port the parser to Rust");
        assert_eq!(texts[1], "now also add tests");
        assert!(texts[2].starts_with(context_compaction::COMPACTION_SUMMARY_PREFIX));
        assert!(texts[2].contains("Ported the lexer; tests remain."));
        assert!(texts[2].contains("## TODO list\n[ ] 1: write tests"));
        assert!(texts[2].contains(context_compaction::KEPT_STEP_NOTE));
        assert_eq!(ctx.messages[3].tool_calls[0].id, "last");
        assert_eq!(texts[4], "ok");
        assert_eq!(texts[5], context_compaction::COMPACTION_CONTINUATION_TEXT);
        assert_eq!(texts.len(), 6);
        assert!(!ctx.needs_proactive_compaction(&[]));

        // The summarizer saw the real conversation but for the step that is
        // kept, the conversation's tools, and the handoff instruction last.
        let (request, request_tools) = &llm.requests()[0];
        assert_eq!(request[0].role, Role::System);
        assert!(request.iter().any(|m| m.role == Role::Tool));
        assert!(
            request
                .last()
                .unwrap()
                .text_content()
                .starts_with("You are about to run out of context.")
        );
        assert_eq!(request_tools, &tools);
        assert_eq!(
            request[request.len() - 2].text_content(),
            "now also add tests"
        );
    }

    /// When no summary can be had, the oldest messages go — but never the
    /// first or the latest user message — and a notice says what happened.
    #[tokio::test]
    async fn failed_summaries_fall_back_to_protected_eviction() {
        let mut ctx = crowded_context();
        let llm = ScriptedSummarizer::new(vec![Err(LlmError::Config("bad model".into()))]);
        let cancel = CancellationToken::new();

        let notice = ctx
            .compact(
                inputs(Some(&llm), &[], None, &cancel),
                ctx.budget.block_threshold(),
            )
            .await
            .unwrap();

        let CompactionNotice::Evicted {
            removed, reason, ..
        } = notice
        else {
            panic!("expected an eviction, got {notice:?}");
        };
        assert!(removed > 0);
        assert!(reason.contains("bad model"));
        let texts = texts(&ctx);
        assert_eq!(texts[0], "the task: port the parser to Rust");
        assert!(texts[1].starts_with(&format!(
            "<system-reminder>\n{removed} earlier messages were removed to free context"
        )));
        assert!(texts.contains(&"now also add tests".to_string()));
        assert_eq!(texts.last().unwrap(), "ok");
        assert!(ctx.estimate_tokens() <= ctx.budget.block_threshold());
        // Every tool result that remains still follows its call.
        for (i, message) in ctx.messages.iter().enumerate() {
            if let Some(id) = &message.tool_call_id {
                assert!(
                    ctx.messages[..i]
                        .iter()
                        .any(|m| m.tool_calls.iter().any(|tc| &tc.id == id)),
                    "tool result {id} lost its call"
                );
            }
        }
    }

    /// Without a model, compaction still frees space by eviction.
    #[tokio::test]
    async fn without_a_model_compaction_evicts() {
        let mut ctx = crowded_context();
        let cancel = CancellationToken::new();
        let notice = ctx
            .compact(
                inputs(None, &[], None, &cancel),
                ctx.budget.block_threshold(),
            )
            .await
            .unwrap();
        assert!(
            matches!(notice, CompactionNotice::Evicted { .. }),
            "{notice:?}"
        );
    }

    /// A step that calls a tool, saying `text` beside the call.
    fn calling_step(text: &str) -> StepResult {
        let mut step = text_step(text, FinishReason::ToolCalls);
        step.message.tool_calls =
            vec![ToolCall::new("call-1", "bash").with_arguments(r#"{"command": "cargo te"#)];
        step
    }

    /// A model that goes on with the work instead of summarizing it is told,
    /// after the same conversation, that no tool runs; its words beside the
    /// call are not the summary.
    #[tokio::test]
    async fn a_reply_that_calls_tools_is_not_the_summary() {
        let mut ctx = crowded_context();
        let llm = ScriptedSummarizer::new(vec![
            Ok(calling_step("Let me run the tests.")),
            Ok(text_step("the real summary", FinishReason::Stop)),
        ]);
        let cancel = CancellationToken::new();
        let notice = ctx
            .compact(
                inputs(Some(&llm), &[], None, &cancel),
                ctx.budget.block_threshold(),
            )
            .await
            .unwrap();
        assert!(
            matches!(notice, CompactionNotice::Summarized { .. }),
            "{notice:?}"
        );
        let texts = texts(&ctx);
        assert!(texts.iter().any(|t| t.contains("the real summary")));
        assert!(!texts.iter().any(|t| t.contains("Let me run the tests.")));

        let requests = llm.requests();
        let (first, second) = (&requests[0].0, &requests[1].0);
        assert_eq!(&second[..first.len()], first.as_slice());
        let [call, answer] = &second[first.len()..] else {
            panic!("expected the call and its answer: {second:?}");
        };
        // Cut-off arguments are not sent back as they came.
        assert_eq!(call.tool_calls[0].arguments.as_deref(), Some("{}"));
        assert_eq!(answer.tool_call_id.as_deref(), Some("call-1"));
        assert!(answer.text_content().contains("Do not call any tools"));
    }

    /// A model that calls tools a second time writes no summary: the history
    /// is kept and trimmed rather than replaced by what it said.
    #[tokio::test]
    async fn a_model_that_keeps_calling_tools_writes_no_summary() {
        let mut ctx = crowded_context();
        let llm = ScriptedSummarizer::new(vec![
            Ok(calling_step("one")),
            Ok(calling_step("two")),
            Ok(text_step("too late", FinishReason::Stop)),
        ]);
        let cancel = CancellationToken::new();
        let notice = ctx
            .compact(
                inputs(Some(&llm), &[], None, &cancel),
                ctx.budget.block_threshold(),
            )
            .await
            .unwrap();
        let CompactionNotice::Evicted { reason, .. } = notice else {
            panic!("expected an eviction, got {notice:?}");
        };
        assert!(reason.contains("called tools"), "{reason}");
        assert_eq!(llm.requests().len(), 2);
    }

    /// An overflowing summarizer request is retried on less history.
    #[tokio::test]
    async fn an_overflowing_summary_request_is_retried_smaller() {
        let mut ctx = crowded_context();
        let llm = ScriptedSummarizer::new(vec![
            Err(LlmError::ApiContextOverflow),
            Ok(text_step("summary", FinishReason::Stop)),
        ]);
        let cancel = CancellationToken::new();
        let notice = ctx
            .compact(
                inputs(Some(&llm), &[], None, &cancel),
                ctx.budget.block_threshold(),
            )
            .await
            .unwrap();
        assert!(
            matches!(notice, CompactionNotice::Summarized { .. }),
            "{notice:?}"
        );
        let requests = llm.requests();
        assert_eq!(requests.len(), 2);
        assert!(requests[1].0.len() < requests[0].0.len());
    }

    /// An empty summary is asked for again as it was, and one cut off by the
    /// output limit on less history; the attempt budget bounds the whole
    /// compaction.
    #[tokio::test(start_paused = true)]
    async fn empty_and_cut_off_summaries_are_retried_within_the_budget() {
        let mut ctx = crowded_context();
        let llm = ScriptedSummarizer::new(vec![
            Ok(text_step("", FinishReason::Stop)),
            Ok(text_step("half a summ", FinishReason::Length)),
            Ok(text_step("a real summary", FinishReason::Stop)),
        ]);
        let cancel = CancellationToken::new();
        let notice = ctx
            .compact(
                inputs(Some(&llm), &[], None, &cancel),
                ctx.budget.block_threshold(),
            )
            .await
            .unwrap();
        assert!(
            matches!(notice, CompactionNotice::Summarized { .. }),
            "{notice:?}"
        );
        assert!(texts(&ctx).iter().any(|t| t.contains("a real summary")));
        let requests = llm.requests();
        assert_eq!(requests[1].0, requests[0].0);
        assert!(requests[2].0.len() < requests[1].0.len());

        let mut ctx = crowded_context();
        ctx.set_compaction_max_attempts(2);
        let llm = ScriptedSummarizer::new(vec![
            Ok(text_step("", FinishReason::Stop)),
            Ok(text_step("", FinishReason::Stop)),
            Ok(text_step("too late", FinishReason::Stop)),
        ]);
        let notice = ctx
            .compact(
                inputs(Some(&llm), &[], None, &cancel),
                ctx.budget.block_threshold(),
            )
            .await
            .unwrap();
        assert!(
            matches!(notice, CompactionNotice::Evicted { .. }),
            "{notice:?}"
        );
        assert_eq!(llm.requests().len(), 2);
    }

    /// Once three compactions in a row got no summary, the next ones evict
    /// without asking for one, until one the user requests gets it or another
    /// model is attached.
    #[tokio::test]
    async fn summaries_pause_after_repeated_failures() {
        let cancel = CancellationToken::new();
        let refused = || Err(LlmError::Config("no such model".into()));
        let written = || Ok(text_step("summary", FinishReason::Stop));
        let llm = ScriptedSummarizer::new(vec![
            refused(),
            refused(),
            refused(),
            written(),
            written(),
            Err(LlmError::ApiContextOverflow),
            Err(LlmError::ApiContextOverflow),
            Err(LlmError::ApiContextOverflow),
            Err(LlmError::ApiContextOverflow),
            written(),
        ]);
        let mut ctx = crowded_context();
        let full = ctx.messages.clone();
        let mut compact = async |requested: bool, forget: bool| {
            ctx.messages.clone_from(&full);
            if forget {
                ctx.forget_model();
            }
            let mut inputs = inputs(Some(&llm), &[], None, &cancel);
            inputs.requested = requested;
            let target = ctx.budget.block_threshold();
            let notice = ctx.compact(inputs, target).await.unwrap();
            let summarized = matches!(notice, CompactionNotice::Summarized { .. });
            (summarized, llm.requests().len())
        };
        assert_eq!(compact(false, false).await, (false, 1));
        assert_eq!(compact(false, false).await, (false, 2));
        assert_eq!(compact(false, false).await, (false, 3));
        assert_eq!(compact(false, false).await, (false, 3), "paused");
        assert_eq!(compact(true, false).await, (true, 4));
        assert_eq!(compact(false, false).await, (true, 5), "asked for again");
        // One that cannot be made to fit will not fit next time either.
        assert_eq!(compact(false, false).await, (false, 9));
        assert_eq!(compact(false, false).await, (false, 9), "paused");
        assert_eq!(compact(false, true).await, (true, 10), "another model");
    }

    /// A step too large to stand beside the summary is summarized with the
    /// rest of the conversation.
    #[tokio::test]
    async fn a_step_without_room_is_summarized() {
        let mut ctx = crowded_context();
        ctx.messages.pop();
        ctx.add_message(Message::tool_result("last", "log line\n".repeat(900)));
        let llm = ScriptedSummarizer::answering("summary");
        let cancel = CancellationToken::new();
        ctx.compact(
            inputs(Some(&llm), &[], None, &cancel),
            ctx.budget.block_threshold(),
        )
        .await
        .unwrap();
        assert!(ctx.messages.iter().all(|m| m.role == Role::User));
        assert!(!texts(&ctx)[2].contains(context_compaction::KEPT_STEP_NOTE));
    }

    /// The summarizer is asked right after the conversation as the provider
    /// last had it, so that its prompt cache serves the request: nothing is
    /// trimmed from a conversation that fits the window by the model's count.
    #[tokio::test]
    async fn the_summary_request_continues_the_cached_conversation() {
        let mut ctx = ContextMemory::new("system", 100_000);
        ctx.add_user_message("the task");
        for i in 0..45 {
            let id = format!("tc{i}");
            ctx.add_message(Message::assistant_tool_calls(vec![ToolCall::new(
                &id, "bash",
            )]));
            ctx.add_message(Message::tool_result(&id, "x".repeat(8_000)));
        }
        let last_request = {
            let mut before_step = ctx.build_history();
            before_step.truncate(before_step.len() - 2);
            before_step
        };
        ctx.calibrate(90_000, 90_000);
        assert!(ctx.needs_proactive_compaction(&[]));
        let llm = ScriptedSummarizer::answering("summary");
        let cancel = CancellationToken::new();
        let target = ctx.compaction_target();
        ctx.compact(inputs(Some(&llm), &[], None, &cancel), target)
            .await
            .unwrap();
        let (request, _) = &llm.requests()[0];
        assert_eq!(&request[..request.len() - 1], last_request.as_slice());
    }

    /// A transient failure is retried after a backoff.
    #[tokio::test(start_paused = true)]
    async fn transient_summary_failures_are_retried() {
        let mut ctx = crowded_context();
        let llm = ScriptedSummarizer::new(vec![
            Err(LlmError::ApiConnection("reset".into())),
            Ok(text_step("summary", FinishReason::Stop)),
        ]);
        let cancel = CancellationToken::new();
        let notice = ctx
            .compact(
                inputs(Some(&llm), &[], None, &cancel),
                ctx.budget.block_threshold(),
            )
            .await
            .unwrap();
        assert!(
            matches!(notice, CompactionNotice::Summarized { .. }),
            "{notice:?}"
        );
    }

    /// The summarizer's input is trimmed to the window before the first
    /// request, oldest messages first.
    #[tokio::test]
    async fn the_summary_request_is_fitted_to_the_window() {
        let mut ctx = ContextMemory::new("system", 8_000);
        ctx.add_user_message("the task");
        for i in 0..20 {
            let id = format!("tc{i}");
            ctx.add_message(Message::assistant_tool_calls(vec![ToolCall::new(
                &id, "bash",
            )]));
            ctx.add_message(Message::tool_result(&id, "x".repeat(2_000)));
        }
        let history_tokens = estimate_messages(&ctx.messages);
        assert!(history_tokens > 8_000, "{history_tokens}");
        let llm = ScriptedSummarizer::answering("summary");
        let cancel = CancellationToken::new();
        ctx.compact(inputs(Some(&llm), &[], None, &cancel), 4_000)
            .await
            .unwrap();
        let (request, _) = &llm.requests()[0];
        let tokens = estimate_messages(request);
        assert!(tokens < 8_000, "{tokens}");
        // The newest exchanges are the ones kept, up to the step the context
        // itself keeps, and trimming never leaves a tool result without its
        // call.
        assert_eq!(
            request[request.len() - 2].tool_call_id.as_deref(),
            Some("tc18")
        );
        assert_ne!(request[1].role, Role::Tool);
        assert_eq!(ctx.messages[2].tool_calls[0].id, "tc19");
        // What the summary could not be told, it says.
        let unread = 1 + 2 * 19 - (request.len() - 2);
        let summary = ctx.messages[1].text_content();
        assert!(
            summary.contains(&format!("The {unread} oldest messages did not fit")),
            "{summary}"
        );
    }

    /// With records, the summary points back into them and is itself recorded;
    /// replaying the records reproduces the compacted history.
    #[tokio::test]
    async fn compaction_points_into_the_records_and_replays() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("records.jsonl");
        let mut ctx = crowded_context().with_records(Records::new(&path));
        // `crowded_context` added messages before the records were attached;
        // write them as a session would have.
        for message in ctx.messages.clone() {
            Records::new(&path).append(&message).await.unwrap();
        }
        let before_lines = ctx.messages.len();
        let llm = ScriptedSummarizer::answering("summary text");
        let cancel = CancellationToken::new();
        ctx.compact(
            inputs(Some(&llm), &[], None, &cancel),
            ctx.budget.block_threshold(),
        )
        .await
        .unwrap();
        let summary = texts(&ctx)[2].clone();
        assert!(summary.contains(&path.display().to_string()), "{summary}");
        assert!(
            summary.contains(&format!("lines 1–{}", before_lines - 2)),
            "{summary}"
        );

        ctx.add_user_message("after compaction");
        ctx.persist().await.unwrap();

        let mut replayed = ContextMemory::new("system", 4_000);
        replayed.replay_messages(Records::new(&path).load().await.unwrap());
        assert_eq!(texts(&replayed), texts(&ctx));
    }

    /// Compaction rewrites the history; persisting afterwards neither panics
    /// nor loses or repeats a message.
    #[tokio::test]
    async fn persisting_after_compaction_writes_each_message_once() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("records.jsonl");
        let mut ctx = ContextMemory::new("system", 400).with_records(Records::new(&path));
        for i in 0..30 {
            ctx.add_user_message(format!("message {i} {}", "pad ".repeat(20)));
        }
        ctx.persist().await.unwrap();
        ctx.evict_protected(0);
        ctx.add_user_message("new");
        ctx.persist().await.unwrap();

        let recorded = Records::new(&path).load().await.unwrap();
        assert_eq!(recorded.len(), 31);
        assert_eq!(recorded.last().unwrap().text_content(), "new");
    }

    #[test]
    fn test_small_contexts_need_no_compaction() {
        let mut ctx = ContextMemory::new("system", 1000);
        ctx.add_user_message("hi");
        assert!(!ctx.needs_proactive_compaction(&[]));
    }

    #[test]
    fn dropping_tool_results_keeps_the_rest() {
        let mut ctx = ContextMemory::new("system", 1000);
        ctx.add_user_message("user");
        ctx.add_assistant_text("ok");
        ctx.add_message(Message::tool_result("tc1", "result"));
        ctx.add_message(Message::tool_result("tc2", "result"));
        assert_eq!(ctx.drop_tool_results(0), 2);
        assert_eq!(texts(&ctx), ["user", "ok"]);
    }

    fn image_result(id: &str, path: &str, bytes: usize) -> Message {
        let mut message = Message::tool_result(id, "");
        message.content = vec![
            ContentPart::text(format!(
                "<system>Image file: {path}\nimage/png, {bytes} bytes.</system>"
            )),
            ContentPart::ImageUrl {
                image_url: lm_bridge::message::ImageUrl {
                    url: format!("data:image/png;base64,{}", "A".repeat(bytes)),
                    id: None,
                },
            },
        ];
        message
    }

    /// The oldest half of the inline media goes, each note naming its file.
    #[test]
    fn test_omit_oldest_media_names_the_file() {
        let mut ctx = ContextMemory::new("system", 1_000_000);
        ctx.add_user_message("look");
        ctx.add_message(image_result("tc1", "/shots/one.png", 1_000));
        ctx.add_message(image_result("tc2", "/shots/two.png", 1_000));
        ctx.add_message(image_result("tc3", "/shots/three.png", 1_000));

        assert_eq!(ctx.omit_oldest_media(), 2);
        assert_eq!(
            ctx.messages[1].content[1].clone(),
            ContentPart::text("[image omitted to fit the request size limit — /shots/one.png]")
        );
        assert!(matches!(
            ctx.messages[3].content[1],
            ContentPart::ImageUrl { .. }
        ));
        assert_eq!(ctx.omit_oldest_media(), 1);
        assert_eq!(ctx.omit_oldest_media(), 0, "nothing left to drop");
    }

    #[test]
    fn test_evict_protected_keeps_first_and_latest_user_messages() {
        let mut ctx = ContextMemory::new("system", 1_000);
        ctx.add_user_message("first");
        for i in 0..10 {
            ctx.add_user_message(format!("middle {i}"));
            ctx.add_assistant_text("reply ".repeat(50));
        }
        ctx.add_user_message("latest");
        ctx.add_assistant_text("working on it");
        let removed = ctx.evict_protected(0);
        assert!(removed > 0);
        assert_eq!(texts(&ctx), ["first", "latest", "working on it"]);
    }

    #[test]
    fn test_undo_last_turn_removes_user_and_after() {
        let mut ctx = ContextMemory::new("system", 1000);
        ctx.add_user_message("first");
        ctx.add_assistant_text("answer one");
        ctx.add_user_message("second");
        ctx.add_assistant_text("answer two");
        ctx.add_message(Message::tool_result("tc", "result"));

        let removed = ctx.undo_last_turn();
        assert_eq!(removed, 3);
        assert_eq!(ctx.messages.len(), 2);
        assert_eq!(ctx.messages[0].text_content(), "first");
        assert_eq!(ctx.messages[1].text_content(), "answer one");
    }

    /// An injected reminder is not the start of a turn.
    #[test]
    fn test_undo_skips_injected_reminders() {
        let mut ctx = ContextMemory::new("system", 1000);
        ctx.add_user_message("request");
        ctx.add_assistant_text("answer");
        ctx.add_user_message("<system-reminder>\nnote\n</system-reminder>");
        ctx.add_assistant_text("more");
        assert_eq!(ctx.undo_last_turn(), 4);
        assert!(ctx.messages.is_empty());
    }

    /// `/undo <count>` removes that many turns: the cut lands on the
    /// count-th most recent user message, and everything after it goes.
    #[test]
    fn test_undo_turns_removes_several_turns() {
        let mut ctx = ContextMemory::new("system", 1000);
        ctx.add_user_message("first");
        ctx.add_assistant_text("answer one");
        ctx.add_user_message("second");
        ctx.add_assistant_text("answer two");
        ctx.add_user_message("third");
        ctx.add_assistant_text("answer three");

        assert_eq!(ctx.undoable_turns(), 3);
        // The cut lands on "first", the third user message from the end;
        // everything after it goes.
        let removed = ctx.undo_turns(3).unwrap();
        assert_eq!(removed, 6);
        assert!(ctx.messages.is_empty());
        assert_eq!(ctx.undoable_turns(), 0);
    }

    /// No argument keeps the single-turn behaviour.
    #[test]
    fn test_undo_turns_one_matches_undo_last_turn() {
        let mut ctx = ContextMemory::new("system", 1000);
        ctx.add_user_message("first");
        ctx.add_assistant_text("answer one");
        ctx.add_user_message("second");
        ctx.add_assistant_text("answer two");

        assert_eq!(ctx.undo_turns(1).unwrap(), 2);
        assert_eq!(ctx.messages.len(), 2);
        assert_eq!(ctx.messages[0].text_content(), "first");
        assert_eq!(ctx.messages[1].text_content(), "answer one");
    }

    /// `/undo <count>`: a count past what can be undone is an error, not a
    /// clamp, and nothing is removed.
    #[test]
    fn test_undo_turns_past_the_available_turns_errors() {
        let mut ctx = ContextMemory::new("system", 1000);
        ctx.add_user_message("first");
        ctx.add_assistant_text("answer one");
        ctx.add_user_message("second");
        ctx.add_assistant_text("answer two");

        let err = ctx.undo_turns(3).unwrap_err();
        assert_eq!(
            err,
            UndoError::Insufficient {
                requested: 3,
                undoable: 2
            }
        );
        assert_eq!(
            err.to_string(),
            "Nothing to undo: only 2 of 3 requested turn(s) available"
        );
        // The precheck ran before anything was cut.
        assert_eq!(ctx.messages.len(), 4);
        assert_eq!(ctx.undoable_turns(), 2);

        let mut empty = ContextMemory::new("system", 1000);
        assert_eq!(
            empty.undo_turns(1),
            Err(UndoError::Insufficient {
                requested: 1,
                undoable: 0
            })
        );
    }

    /// Two cancels in a row leave a single interruption reminder: the second
    /// sees the first as the newest message and skips it.
    #[test]
    fn interruption_reminder_is_added_once() {
        let mut ctx = ContextMemory::new("system", 1000);
        ctx.add_user_message("request");
        ctx.add_interruption_reminder();
        ctx.add_interruption_reminder();
        let reminders = ctx
            .messages
            .iter()
            .filter(|m| crate::prompt::is_interruption_reminder(&m.text_content()))
            .count();
        assert_eq!(reminders, 1);
    }

    /// The interruption reminder belongs to the turn it closes: undoing the
    /// turn takes it away with the interrupted request.
    #[test]
    fn undo_removes_the_interruption_reminder() {
        let mut ctx = ContextMemory::new("system", 1000);
        ctx.add_user_message("request");
        ctx.add_interruption_reminder();
        assert_eq!(ctx.undo_last_turn(), 2);
        assert!(ctx.messages.is_empty());
    }

    /// A partial, empty assistant message is not "the last message" for the
    /// once-only guard: what a cancelled turn leaves behind is skipped.
    #[test]
    fn interruption_reminder_ignores_trailing_partial_assistant() {
        let mut ctx = ContextMemory::new("system", 1000);
        ctx.add_user_message("request");
        ctx.add_interruption_reminder();
        let mut partial = Message::assistant_text("");
        partial.partial = true;
        ctx.add_message(partial);
        ctx.add_interruption_reminder();
        let reminders = ctx
            .messages
            .iter()
            .filter(|m| crate::prompt::is_interruption_reminder(&m.text_content()))
            .count();
        assert_eq!(reminders, 1);
    }

    #[tokio::test]
    async fn test_blob_store_offloads_large_tool_result() {
        let temp = tempfile::tempdir().unwrap();
        let blob_store = BlobStore::new(temp.path().join("blobs")).unwrap();
        let mut ctx = ContextMemory::new("system", 10_000).with_blob_store(blob_store);

        ctx.add_user_message("read big file");
        ctx.add_message(Message::assistant_tool_calls(vec![ToolCall::new(
            "tc1",
            "read_file",
        )]));
        let payload = "x".repeat(5_000);
        ctx.add_message_with_blob(Message::tool_result("tc1", payload.clone()))
            .await
            .unwrap();

        // The in-memory message holds the small marker.
        assert!(ctx.messages[0].text_content().contains("read big file"));
        assert!(ctx.messages[2].text_content().starts_with("<blob id="));

        // build_history expands the marker back to the original payload.
        let history = ctx.build_history();
        assert_eq!(history.len(), 4);
        assert_eq!(history[3].text_content(), payload);
    }

    #[tokio::test]
    async fn test_persist_keeps_blob_marker() {
        let temp = tempfile::tempdir().unwrap();
        let records = Records::new(temp.path().join("records.jsonl"));
        let mut ctx = ContextMemory::new("system", 10_000).with_records(records);

        let payload = "x".repeat(5_000);
        ctx.add_message_with_blob(Message::tool_result("tc1", payload))
            .await
            .unwrap();
        ctx.persist().await.unwrap();

        let raw = tokio::fs::read_to_string(temp.path().join("records.jsonl"))
            .await
            .unwrap();
        assert!(raw.contains(r#"<blob id=\""#));
        assert!(!raw.contains("xxxx"));
    }

    #[test]
    fn test_build_repaired_history_drops_orphan_tool_results() {
        let mut ctx = ContextMemory::new("system", 1000);
        ctx.add_user_message("call a tool");
        ctx.add_assistant_text("I will not call a tool.");
        ctx.add_message(Message::tool_result("orphan", "result"));

        let full = ctx.build_history();
        // Standard projection drops the orphan tool result.
        assert_eq!(full.len(), 3);

        let repaired = ctx.build_repaired_history();
        assert_eq!(repaired.len(), 3);
        assert!(
            !repaired.iter().any(|m| m.role == Role::Tool),
            "orphan tool result should be removed"
        );
    }

    #[test]
    fn test_build_repaired_history_keeps_matched_tool_exchange() {
        let mut ctx = ContextMemory::new("system", 1000);
        ctx.add_user_message("read it");
        ctx.add_message(Message::assistant_tool_calls(vec![ToolCall::new(
            "tc1",
            "read_file",
        )]));
        ctx.add_message(Message::tool_result("tc1", "contents"));

        let repaired = ctx.build_repaired_history();
        assert_eq!(repaired.len(), 4);
        assert!(repaired.iter().any(|m| m.role == Role::Tool));
    }

    #[test]
    fn test_close_abandoned_tool_calls_appends_error_results() {
        let mut ctx = ContextMemory::new("system", 1000);
        let calls = vec![
            ToolCall::new("tc1", "read_file"),
            ToolCall::new("tc2", "bash"),
        ];
        ctx.close_abandoned_tool_calls(&calls);

        assert_eq!(ctx.messages.len(), 2);
        assert_eq!(ctx.messages[0].tool_call_id.as_deref(), Some("tc1"));
        assert_eq!(ctx.messages[1].tool_call_id.as_deref(), Some("tc2"));
        assert!(
            ctx.messages[0]
                .text_content()
                .contains("abandoned before a result was received")
        );
    }

    /// A context replayed from `path`'s records, with `prompt` built from
    /// `fingerprint`.
    async fn resumed(path: &Path, prompt: &str, fingerprint: &str) -> ContextMemory {
        let records = Records::new(path);
        let events = records.load_events().await.unwrap();
        let mut ctx = ContextMemory::new(prompt, 4_000).with_records(records);
        ctx.set_prompt_fingerprint(Some(fingerprint.to_string()));
        ctx.replay_events(events);
        ctx
    }

    /// `/new` ends the conversation in the records too: a resume continues
    /// the new one, and the old one stays in the file.
    #[tokio::test]
    async fn a_resume_continues_the_conversation_new_began() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("records.jsonl");
        let mut ctx = ContextMemory::new("system", 4_000).with_records(Records::new(&path));
        ctx.add_user_message("the old task");
        ctx.add_assistant_text("done");
        ctx.persist().await.unwrap();
        ctx.start_new_conversation();
        ctx.add_user_message("the new task");
        ctx.persist().await.unwrap();

        let resumed = resumed(&path, "system", "f").await;
        assert_eq!(texts(&resumed), ["the new task"]);
        let all = Records::new(&path).load().await.unwrap();
        assert_eq!(all.len(), 3, "the old conversation is kept in the file");

        // A `/new` with nothing after it still ends the conversation.
        let mut ctx = resumed;
        ctx.start_new_conversation();
        ctx.persist().await.unwrap();
        assert!(texts(&resumed_again(&path).await).is_empty());
    }

    async fn resumed_again(path: &Path) -> ContextMemory {
        resumed(path, "system", "f").await
    }

    /// An undone turn stays undone across a resume, also when what it
    /// wrote was still queued when it was undone.
    #[tokio::test]
    async fn an_undone_turn_stays_undone_after_a_resume() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("records.jsonl");
        let mut ctx = ContextMemory::new("system", 4_000).with_records(Records::new(&path));
        ctx.add_user_message("one");
        ctx.add_assistant_text("first answer");
        ctx.add_user_message("two");
        ctx.add_assistant_text("second answer");
        ctx.persist().await.unwrap();
        ctx.add_user_message("three");
        ctx.add_assistant_text("third answer");
        assert_eq!(ctx.undo_turns(2).unwrap(), 4);
        ctx.add_user_message("four");
        ctx.persist().await.unwrap();

        let resumed = resumed(&path, "system", "f").await;
        assert_eq!(texts(&resumed), texts(&ctx));
        assert_eq!(texts(&resumed), ["one", "first answer", "four"]);
    }

    /// A resumed conversation is sent its recorded prompt when this run's was
    /// built from the same — a fresh folder listing aside — and this run's
    /// own when it was built from something else, which is recorded then.
    #[tokio::test]
    async fn a_resume_sends_the_recorded_prompt_when_built_from_the_same() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("records.jsonl");
        let mut ctx =
            ContextMemory::new("rules\nnotes.txt (11B)", 4_000).with_records(Records::new(&path));
        ctx.set_prompt_fingerprint(Some("rules".to_string()));
        ctx.add_user_message("hello");
        ctx.persist().await.unwrap();

        let same = resumed(&path, "rules\nnotes.txt (17B)", "rules").await;
        assert_eq!(same.system_prompt(), "rules\nnotes.txt (11B)");

        let mut other = resumed(&path, "new rules\nnotes.txt (17B)", "new rules").await;
        assert_eq!(other.system_prompt(), "new rules\nnotes.txt (17B)");
        other.add_user_message("again");
        other.persist().await.unwrap();
        let again = resumed(&path, "new rules\nnotes.txt (20B)", "new rules").await;
        assert_eq!(
            again.system_prompt(),
            "new rules\nnotes.txt (17B)",
            "the prompt the conversation went on with was recorded"
        );

        // A prompt recorded without a fingerprint is never taken for another.
        let unknown = temp.path().join("unknown.jsonl");
        Records::new(&unknown)
            .append_events(&[RecordEvent::SystemPrompt(RecordedPrompt {
                text: "old".to_string(),
                fingerprint: None,
            })])
            .await
            .unwrap();
        assert_eq!(
            resumed(&unknown, "current", "f").await.system_prompt(),
            "current"
        );
    }

    /// The prompt is recorded once per conversation, after the conversation
    /// begins, and again when it changes.
    #[tokio::test]
    async fn the_prompt_is_recorded_once_per_conversation_and_on_change() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("records.jsonl");
        let mut ctx = ContextMemory::new("p1", 4_000).with_records(Records::new(&path));
        ctx.add_user_message("a");
        ctx.persist().await.unwrap();
        ctx.add_user_message("b");
        ctx.persist().await.unwrap();
        ctx.set_system_prompt("p2");
        ctx.add_user_message("c");
        ctx.start_new_conversation();
        ctx.add_user_message("d");
        ctx.persist().await.unwrap();

        let prompt = |text: &str| {
            RecordEvent::SystemPrompt(RecordedPrompt {
                text: text.to_string(),
                fingerprint: None,
            })
        };
        let message = |text: &str| RecordEvent::Message(Message::user(text));
        assert_eq!(
            Records::new(&path).load_events().await.unwrap(),
            [
                prompt("p1"),
                message("a"),
                message("b"),
                message("c"),
                RecordEvent::NewConversation,
                prompt("p2"),
                message("d"),
            ]
        );
    }

    /// A compaction's pointer into the records covers the current
    /// conversation's lines, not the ones before it.
    #[tokio::test]
    async fn a_compactions_pointer_begins_with_the_conversation() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("records.jsonl");
        let records = Records::new(&path);
        for text in ["an earlier conversation", "its answer"] {
            records.append(&Message::user(text)).await.unwrap();
        }
        let fresh = Records::new(&path);
        fresh.start_fresh();
        let mut ctx = crowded_context().with_records(fresh);
        ctx.unwritten = ctx
            .messages
            .iter()
            .cloned()
            .map(RecordEvent::Message)
            .collect();
        let llm = ScriptedSummarizer::answering("summary text");
        let cancel = CancellationToken::new();
        ctx.compact(
            inputs(Some(&llm), &[], None, &cancel),
            ctx.budget.block_threshold(),
        )
        .await
        .unwrap();
        // Lines 1–2: the earlier conversation; 3: the mark; 4: the prompt;
        // 5–32: the 28 messages, the last two of which are kept.
        let summary = texts(&ctx)
            .into_iter()
            .find(|text| text.starts_with(context_compaction::COMPACTION_SUMMARY_PREFIX))
            .unwrap();
        assert!(summary.contains("lines 4–30"), "{summary}");
    }
}
