use crate::sync::LockExt;
use std::{
    collections::{BTreeMap, HashSet},
    pin::Pin,
    sync::Arc,
    sync::Mutex,
};

use futures::Future;
use lm_bridge::message::{Message, Role, ToolCall};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

/// A pinned future that executes a single tool call and returns its ID and result.
type ToolFuture = Pin<Box<dyn Future<Output = (String, ExecutableToolResult)> + Send>>;

use crate::{
    agent_loop::tool_dedup::{CallSlot, ToolCallDeduplicator},
    agent_loop::types::{
        ExecutableTool, ExecutableToolContext, ExecutableToolResult, ToolAccesses, ToolEvent,
        ToolEventSender, ToolStatus,
    },
    errors::AgentError,
    permissions::{ApprovalResponse, PermissionEngine, PolicyCheck},
    tools::ToolRegistry,
};

use super::tool_scheduler::ToolScheduler;

/// The most a stopped call's output keeps of what it wrote ([`keeping_output`]).
const KEPT_OUTPUT_BYTES: usize = 1024 * 1024;

/// `sender`, which may be none, with what the call `id` writes as it runs
/// (its `Progress` chunks) also kept in `written`, up to
/// [`KEPT_OUTPUT_BYTES`]: what a call that is stopped answers with
/// ([`cancelled`]).
fn keeping_output(
    sender: Option<ToolEventSender>,
    id: String,
    written: Arc<Mutex<String>>,
) -> ToolEventSender {
    Arc::new(move |event: ToolEvent| {
        if let ToolEvent::Progress {
            id: from,
            stdout_chunk,
            stderr_chunk,
            ..
        } = &event
            && *from == id
        {
            let mut written = written.lock_or_recover();
            for chunk in [stdout_chunk, stderr_chunk].into_iter().flatten() {
                if written.len() + chunk.len() <= KEPT_OUTPUT_BYTES {
                    written.push_str(chunk);
                }
            }
        }
        if let Some(sender) = &sender {
            sender(event);
        }
    })
}

/// The result of a call stopped with its turn: that it was stopped, and what
/// it had written by then, which the model would otherwise never see.
fn cancelled(written: &str) -> ExecutableToolResult {
    if written.is_empty() {
        return ExecutableToolResult::error("Tool execution cancelled");
    }
    ExecutableToolResult::error(format!(
        "Tool execution cancelled. Its output until then:\n{written}"
    ))
}

/// What a batch of tool calls produced.
pub struct ToolBatchOutcome {
    /// One `Role::Tool` message per call, in the order the provider issued them.
    pub messages: Vec<Message>,
    /// A tool asked the turn to end (see [`ExecutableToolResult::stop_turn`]).
    pub stop_turn: bool,
    /// The ids of the calls whose result is an error.
    pub failed: HashSet<String>,
    /// The ids of the calls refused before they ran: by the tool's own
    /// preflight, a hook, a rule, a guard or the user. Among `failed`.
    pub refused: HashSet<String>,
}

/// A same-step duplicate: it never executes, and inherits the original's result.
struct DuplicateCall {
    slot: CallSlot,
    tool_call_id: String,
    name: String,
    args: Value,
}

/// Validates, approves, and executes a batch of tool calls.
///
/// `dedup` carries repeated-call state across the steps of one turn: it
/// collapses calls repeated within this batch, and escalates a reminder onto
/// results whose `(tool, args)` pair keeps recurring across batches.
pub async fn run_tool_call_batch(
    tool_calls: Vec<ToolCall>,
    registry: Arc<Mutex<ToolRegistry>>,
    ctx: &ExecutableToolContext,
    permissions: &PermissionEngine,
    cancel: &CancellationToken,
    tool_event_sender: Option<ToolEventSender>,
    dedup: &mut ToolCallDeduplicator,
) -> Result<ToolBatchOutcome, AgentError> {
    let scheduler = ToolScheduler::new();

    // Prepare all calls while holding the registry lock, then drop it before
    // any await so the resulting future remains `Send`.
    let prepared: Vec<PreparedToolCall> = {
        let reg = registry.lock_or_recover();
        tool_calls
            .into_iter()
            .map(|tc| prepare_tool_call(tc, &reg))
            .collect()
    };

    dedup.begin_step();

    let mut tasks: Vec<(ToolAccesses, ToolFuture)> = Vec::with_capacity(prepared.len());
    // Parallel to `tasks`: which slot each future fills, and its tool name.
    let mut task_slots: Vec<(CallSlot, String)> = Vec::with_capacity(prepared.len());
    let mut duplicates: Vec<DuplicateCall> = Vec::new();
    let mut refused: HashSet<String> = HashSet::new();

    for prepared in prepared {
        let tool_call_id = prepared.id;
        let name = prepared.name;
        let args = prepared.args;
        let slot = dedup.register(&name, &args);
        if !slot.is_original() {
            duplicates.push(DuplicateCall {
                slot,
                tool_call_id,
                name,
                args,
            });
            continue;
        }
        // Every path below pushes exactly one task, so registering the slot
        // here keeps `task_slots` aligned with `tasks`.
        task_slots.push((slot, name.clone()));

        if let Some(reason) = prepared.missing_reason {
            let result = ExecutableToolResult::error(&reason);
            fire_tool_lifecycle_hook(ctx, &name, &args, &result);
            if let Some(sender) = &tool_event_sender {
                sender(ToolEvent::Call {
                    id: tool_call_id.clone(),
                    name: name.clone(),
                    args: serde_json::to_string(&args).unwrap_or_default(),
                    status: ToolStatus::Failed,
                });
                sender(ToolEvent::Result {
                    id: tool_call_id.clone(),
                    result: result.clone(),
                    status: ToolStatus::Failed,
                });
            }
            tasks.push((
                prepared.accesses,
                Box::pin(async move { (tool_call_id, result) }),
            ));
            continue;
        }

        let tool = prepared.tool.expect("missing tool handled above");

        // User hooks run first (PreToolUse), before the call is checked: a
        // hook's `updatedInput` replaces the call's input, and the schema, the
        // tool's own checks and the approval all see the new one. A block —
        // or a rewrite that is no JSON object — refuses the call with the
        // hook's reason, exactly like a denial, and an allowing hook's context
        // joins the call's result.
        let mut args = args;
        let mut hook_block: Option<String> = None;
        let mut hook_context = String::new();
        if let Some(hooks) = &ctx.user_hooks {
            let mut fields = serde_json::Map::new();
            fields.insert("tool_name".to_string(), Value::String(name.clone()));
            fields.insert("tool_input".to_string(), args.clone());
            crate::user_hooks::attach_agent_id(&mut fields, ctx.agent_id.as_deref());
            let outcome = hooks
                .fire(crate::user_hooks::UserHookEvent::PreToolUse, &name, fields)
                .await;
            hook_block = outcome
                .blocked
                .clone()
                .or_else(|| (!outcome.malformed.is_empty()).then(|| outcome.malformed.join("; ")));
            if let Some(input) = outcome.updated_input.clone() {
                args = tool.normalize_arguments(input);
            }
            hook_context = outcome.context();
        }
        let accesses = tool.accesses(&args);

        let problems = if hook_block.is_none() {
            argument_problems(tool.tool_definition(), &args)
        } else {
            Vec::new()
        };
        if !problems.is_empty() {
            let unseen = !definition_shown(ctx, &name, prepared.loadable);
            let result = ExecutableToolResult::error(argument_error(
                tool.tool_definition(),
                &problems,
                unseen,
            ));
            fire_tool_lifecycle_hook(ctx, &name, &args, &result);
            if let Some(sender) = &tool_event_sender {
                sender(ToolEvent::Call {
                    id: tool_call_id.clone(),
                    name: name.clone(),
                    args: serde_json::to_string(&args).unwrap_or_default(),
                    status: ToolStatus::Failed,
                });
                sender(ToolEvent::Result {
                    id: tool_call_id.clone(),
                    result: result.clone(),
                    status: ToolStatus::Failed,
                });
            }
            tasks.push((accesses, Box::pin(async move { (tool_call_id, result) })));
            continue;
        }

        // A call-specific refusal (the cron tools' plan-mode veto and their
        // pre-approval validation) lands before the approval gate: asking the
        // user about a call the tool will not run would be noise.
        if hook_block.is_none()
            && let Err(reason) = tool.preflight(&args, ctx)
        {
            refused.insert(tool_call_id.clone());
            let result = ExecutableToolResult::error(reason);
            fire_tool_lifecycle_hook(ctx, &name, &args, &result);
            if let Some(sender) = &tool_event_sender {
                sender(ToolEvent::Call {
                    id: tool_call_id.clone(),
                    name: name.clone(),
                    args: serde_json::to_string(&args).unwrap_or_default(),
                    status: ToolStatus::Failed,
                });
                sender(ToolEvent::Result {
                    id: tool_call_id.clone(),
                    result: result.clone(),
                    status: ToolStatus::Failed,
                });
            }
            tasks.push((accesses, Box::pin(async move { (tool_call_id, result) })));
            continue;
        }

        let denied = if let Some(reason) = hook_block {
            // The hook's block is final: the user is not asked to approve a
            // call that will not run, no permission hook fires for it, and no
            // answer is recorded as a session rule.
            Some(format!("Blocked by hook: {reason}"))
        } else {
            // Evaluate user-configured policy rules before the generic heuristics.
            match permissions.check_policy(&name, &args, ctx) {
                PolicyCheck::Allow => None,
                PolicyCheck::Deny => Some(format!(
                    "Permission denied for {name}. Do not retry the exact same call; diagnose and adjust your approach."
                )),
                PolicyCheck::Prompt {
                    rule_key,
                    scope,
                    reason,
                } => {
                    fire_permission_hook(ctx, &name, &args, true, None);
                    let response = permissions
                        .request_approval(&rule_key, reason, &name, &args)
                        .await;
                    fire_permission_hook(ctx, &name, &args, false, Some(&response));
                    permissions.record_policy_response(response, scope, &rule_key);
                    match response {
                        ApprovalResponse::AllowOnce | ApprovalResponse::AllowSession => None,
                        ApprovalResponse::DenyOnce | ApprovalResponse::DenySession => {
                            Some(refusal(tool.as_ref(), &name, permissions.can_ask()))
                        }
                        ApprovalResponse::Cancel => return Err(AgentError::Interrupted),
                    }
                }
                PolicyCheck::NoMatch => {
                    let approval = tool.approval_rule(&args);
                    if approval != "silent" && !permissions.is_allowed(&name, approval, &args, ctx)
                    {
                        fire_permission_hook(ctx, &name, &args, true, None);
                        let reason = crate::permissions::approval_reason(approval, &args, ctx);
                        let response = permissions
                            .request_approval(approval, reason, &name, &args)
                            .await;
                        fire_permission_hook(ctx, &name, &args, false, Some(&response));
                        match response {
                            ApprovalResponse::AllowOnce | ApprovalResponse::AllowSession => None,
                            ApprovalResponse::DenyOnce | ApprovalResponse::DenySession => {
                                Some(refusal(tool.as_ref(), &name, permissions.can_ask()))
                            }
                            ApprovalResponse::Cancel => return Err(AgentError::Interrupted),
                        }
                    } else {
                        None
                    }
                }
            }
        };

        if let Some(reason) = denied {
            refused.insert(tool_call_id.clone());
            let result = ExecutableToolResult::error(&reason);
            fire_tool_lifecycle_hook(ctx, &name, &args, &result);
            if let Some(sender) = &tool_event_sender {
                sender(ToolEvent::Call {
                    id: tool_call_id.clone(),
                    name: name.clone(),
                    args: serde_json::to_string(&args).unwrap_or_default(),
                    status: ToolStatus::Failed,
                });
                sender(ToolEvent::Result {
                    id: tool_call_id.clone(),
                    result: result.clone(),
                    status: ToolStatus::Failed,
                });
            }
            tasks.push((accesses, Box::pin(async move { (tool_call_id, result) })));
            continue;
        }

        let args_str = serde_json::to_string(&args).unwrap_or_default();
        if let Some(sender) = &tool_event_sender {
            sender(ToolEvent::Call {
                id: tool_call_id.clone(),
                name: name.clone(),
                args: args_str.clone(),
                status: ToolStatus::Pending,
            });
        }

        let mut ctx = ctx.clone();
        let written = Arc::new(Mutex::new(String::new()));
        ctx.tool_event_sender = Some(keeping_output(
            tool_event_sender.clone(),
            tool_call_id.clone(),
            Arc::clone(&written),
        ));
        let cancel = cancel.clone();
        let args_for_hooks = args.clone();
        let future: ToolFuture = Box::pin(async move {
            ctx.emit_tool_event(ToolEvent::Progress {
                id: tool_call_id.clone(),
                stdout_chunk: None,
                stderr_chunk: None,
                status: ToolStatus::Running,
            });
            let result = tokio::select! {
                result = tool.execute(args, &ctx, &tool_call_id) => result,
                _ = cancel.cancelled() => cancelled(&written.lock_or_recover()),
            };
            let mut result = after_tool_use(&ctx, &name, &args_for_hooks, result).await;
            if !hook_context.is_empty() {
                result.output.push(lm_bridge::message::ContentPart::Text {
                    text: format!("\n\n<hooks>\n{}\n</hooks>", hook_context.trim()),
                });
            }
            // Bounded before the reminder is appended (the dedup pass below),
            // so a repeated-call reminder always survives the cut.
            let result = crate::tool_output::bound_tool_result(
                result,
                &name,
                &tool_call_id,
                &ctx.tool_output,
            )
            .await;
            let status = if result.is_error {
                ToolStatus::Failed
            } else {
                ToolStatus::Completed
            };
            ctx.emit_tool_event(ToolEvent::Result {
                id: tool_call_id.clone(),
                result: result.clone(),
                status,
            });
            (tool_call_id, result)
        });
        tasks.push((accesses, future));
    }

    let results = scheduler.run_batch(tasks).await;

    // Attach any repeated-call reminder, then index results by slot so the
    // messages come back in the order the provider issued the calls, not the
    // order the scheduler happened to finish them in.
    let mut by_slot: BTreeMap<usize, (String, ExecutableToolResult)> = BTreeMap::new();
    for ((slot, name), (tool_call_id, result)) in task_slots.iter().zip(results) {
        let result = dedup.finalize(*slot, name, result);
        by_slot.insert(slot.index, (tool_call_id, result));
    }

    // Duplicates inherit their original's finalized result — reminder included.
    for dup in duplicates {
        let original = dup
            .slot
            .duplicate_of
            .and_then(|index| by_slot.get(&index))
            .map(|(_, result)| result.clone());
        let result = original.unwrap_or_else(|| {
            // The original was never scheduled, which cannot happen: a slot is
            // only marked duplicate after its original was registered.
            ExecutableToolResult::error("Tool call deduplicated but original result was lost")
        });
        // The finalize hook already saw this exact `(name, args)` pair on the
        // original, and its result — reminder included — is what we inherit.
        // Re-running it here would let a redacting hook strip the reminder from
        // the duplicate only.
        emit_dedup_events(&tool_event_sender, &dup, &result);
        by_slot.insert(dup.slot.index, (dup.tool_call_id, result));
    }

    dedup.end_step();

    let mut stop_turn = false;
    let mut failed = HashSet::new();
    let messages = by_slot
        .into_values()
        .map(|(tool_call_id, result)| {
            stop_turn |= result.stop_turn;
            if result.is_error {
                failed.insert(tool_call_id.clone());
            }
            Message {
                role: Role::Tool,
                content: result.output,
                tool_calls: Vec::new(),
                tool_call_id: Some(tool_call_id),
                tools: Vec::new(),
                partial: false,
            }
        })
        .collect();

    Ok(ToolBatchOutcome {
        messages,
        stop_turn,
        failed,
        refused,
    })
}

/// Mirrors the original call's events onto the duplicate's id, so a UI pairing
/// `Call` with `Result` by id does not strand the duplicate as forever-pending.
fn emit_dedup_events(
    sender: &Option<ToolEventSender>,
    dup: &DuplicateCall,
    result: &ExecutableToolResult,
) {
    let Some(sender) = sender else { return };
    let status = if result.is_error {
        ToolStatus::Failed
    } else {
        ToolStatus::Completed
    };
    sender(ToolEvent::Call {
        id: dup.tool_call_id.clone(),
        name: dup.name.clone(),
        args: serde_json::to_string(&dup.args).unwrap_or_default(),
        status,
    });
    sender(ToolEvent::Result {
        id: dup.tool_call_id.clone(),
        result: result.clone(),
        status,
    });
}

/// Fire PostToolUse / PostToolUseFailure for a finished call, including calls
/// that failed or were blocked before they ran. Spawned, so error paths that
/// build a result inline do not have to await it.
fn fire_tool_lifecycle_hook(
    ctx: &ExecutableToolContext,
    name: &str,
    args: &Value,
    result: &ExecutableToolResult,
) {
    let Some(hooks) = ctx.user_hooks.clone() else {
        return;
    };
    hooks.fire_spawned(
        if result.is_error {
            crate::user_hooks::UserHookEvent::PostToolUseFailure
        } else {
            crate::user_hooks::UserHookEvent::PostToolUse
        },
        name.to_string(),
        lifecycle_fields(ctx.agent_id.as_deref(), name, args, result),
    );
}

/// The payload fields of PostToolUse and PostToolUseFailure.
fn lifecycle_fields(
    agent_id: Option<&str>,
    name: &str,
    args: &Value,
    result: &ExecutableToolResult,
) -> serde_json::Map<String, Value> {
    let mut fields = serde_json::Map::new();
    fields.insert("tool_name".to_string(), Value::String(name.to_string()));
    fields.insert("tool_input".to_string(), args.clone());
    let text: String = result.text_content().chars().take(2_000).collect();
    if result.is_error {
        fields.insert("error".to_string(), Value::String(text));
    } else {
        fields.insert("tool_response".to_string(), Value::String(text));
    }
    crate::user_hooks::attach_agent_id(&mut fields, agent_id);
    fields
}

/// Tell the hooks a call ran, and return its result as they leave it. A
/// PostToolUse hook is waited for, where one is configured: its
/// `updatedToolOutput` replaces the result the model and the front-end see,
/// and its `additionalContext` is added to it. A rewrite that is neither text
/// nor text parts keeps the result as it was, with a warning. A failed call's
/// PostToolUseFailure, and a PostToolUse no hook listens for, are not waited
/// for.
async fn after_tool_use(
    ctx: &ExecutableToolContext,
    name: &str,
    args: &Value,
    mut result: ExecutableToolResult,
) -> ExecutableToolResult {
    let hooks = match &ctx.user_hooks {
        Some(hooks)
            if !result.is_error
                && hooks.has_event(crate::user_hooks::UserHookEvent::PostToolUse) =>
        {
            Arc::clone(hooks)
        }
        _ => {
            fire_tool_lifecycle_hook(ctx, name, args, &result);
            return result;
        }
    };
    let outcome = hooks
        .fire(
            crate::user_hooks::UserHookEvent::PostToolUse,
            name,
            lifecycle_fields(ctx.agent_id.as_deref(), name, args, &result),
        )
        .await;
    for problem in &outcome.malformed {
        tracing::warn!("PostToolUse: {problem}; the result is kept as it was");
    }
    if let Some(output) = outcome.updated_output {
        result.output = output;
    }
    if !outcome.additional_context.is_empty() {
        result.output.push(lm_bridge::message::ContentPart::Text {
            text: format!("\n\n<hooks>\n{}\n</hooks>", outcome.additional_context),
        });
    }
    result
}

/// What the model is told about a call that needed approval and did not get
/// it: the tool's own words, else the user's refusal, or that nobody could
/// approve it — a run with no one to ask (`rusta -p --yes`, a background
/// sub-agent) refuses at once, and the refusal is not the user's.
fn refusal(tool: &dyn ExecutableTool, name: &str, asked: bool) -> String {
    if let Some(text) = tool.refusal(asked) {
        return text.to_string();
    }
    if asked {
        format!(
            "User rejected approval for {name}. Do not retry the exact same call; diagnose and adjust your approach."
        )
    } else {
        format!("{name} needs approval, but nobody can approve it in this run. Do not retry it.")
    }
}

/// Fire PermissionRequest before the approval wait and PermissionResult after
/// it, with the decision the user gave.
fn fire_permission_hook(
    ctx: &ExecutableToolContext,
    name: &str,
    args: &Value,
    request: bool,
    response: Option<&ApprovalResponse>,
) {
    let Some(hooks) = ctx.user_hooks.clone() else {
        return;
    };
    let mut fields = serde_json::Map::new();
    fields.insert("tool_name".to_string(), Value::String(name.to_string()));
    fields.insert("tool_input".to_string(), args.clone());
    crate::user_hooks::attach_agent_id(&mut fields, ctx.agent_id.as_deref());
    let event = if request {
        crate::user_hooks::UserHookEvent::PermissionRequest
    } else {
        crate::user_hooks::UserHookEvent::PermissionResult
    };
    if let Some(response) = response {
        let decision = match response {
            ApprovalResponse::AllowOnce => "allow_once",
            ApprovalResponse::AllowSession => "allow_session",
            ApprovalResponse::DenyOnce => "deny_once",
            ApprovalResponse::DenySession => "deny_session",
            ApprovalResponse::Cancel => "cancel",
        };
        fields.insert("decision".to_string(), Value::String(decision.to_string()));
    }
    hooks.fire_spawned(event, name.to_string(), fields);
}

struct PreparedToolCall {
    id: String,
    name: String,
    tool: Option<Arc<dyn ExecutableTool>>,
    args: Value,
    accesses: ToolAccesses,
    missing_reason: Option<String>,
    /// The tool is loadable: its definition reaches the model only once
    /// `select_tools` loads it.
    loadable: bool,
}

fn prepare_tool_call(tc: ToolCall, registry: &ToolRegistry) -> PreparedToolCall {
    if tc.name.trim().is_empty() {
        return PreparedToolCall {
            id: tc.id,
            name: tc.name,
            tool: None,
            args: Value::Object(serde_json::Map::new()),
            accesses: ToolAccesses::default(),
            loadable: false,
            missing_reason: Some(
                "The tool call had no tool name, so it could not be run. Call the tool again \
                 by name."
                    .to_string(),
            ),
        };
    }
    // Arguments that are not valid JSON — most often a call cut off mid-stream
    // — answer *this* call with an error the model can act on. Failing the
    // whole batch instead would throw away every other call in the step and end
    // the turn over one malformed argument string.
    let args = match parse_arguments(&tc) {
        Ok(args) => args,
        Err(e) => {
            return PreparedToolCall {
                id: tc.id,
                name: tc.name.clone(),
                tool: None,
                args: Value::Object(serde_json::Map::new()),
                accesses: ToolAccesses::default(),
                loadable: false,
                missing_reason: Some(format!(
                    "The arguments for {} were not valid JSON ({e}), so the call was not run. \
                     They may have been cut off; call the tool again with complete arguments.",
                    tc.name
                )),
            };
        }
    };
    let Some(tool) = registry.get(&tc.name) else {
        let reason = if registry.is_disabled(&tc.name) {
            format!(
                r#"Tool "{}" is disabled by the settings ([tools] disabled), so it was not run. Use another tool, or change the settings to switch it back on."#,
                tc.name
            )
        } else {
            format!(r#"Tool "{}" not found"#, tc.name)
        };
        return PreparedToolCall {
            id: tc.id,
            name: tc.name.clone(),
            tool: None,
            args,
            accesses: ToolAccesses::default(),
            loadable: false,
            missing_reason: Some(reason),
        };
    };

    let args = tool.normalize_arguments(args);
    let accesses = tool.accesses(&args);
    let loadable = registry.is_dynamic(&tc.name);
    PreparedToolCall {
        id: tc.id,
        name: tc.name,
        tool: Some(tool),
        args,
        accesses,
        missing_reason: None,
        loadable,
    }
}

fn parse_arguments(tc: &ToolCall) -> Result<Value, serde_json::Error> {
    match &tc.arguments {
        Some(args) if !args.trim().is_empty() => serde_json::from_str(args),
        _ => Ok(Value::Object(serde_json::Map::new())),
    }
}

/// The most mismatches an argument error lists ([`argument_error`]).
const MAX_LISTED_PROBLEMS: usize = 10;

/// The longest parameter schema an argument error repeats for a model that
/// has not been shown it ([`argument_error`]).
const MAX_REPEATED_SCHEMA_BYTES: usize = 8 * 1024;

/// Every way `args` does not fit `tool`'s parameter schema, each with where
/// in the arguments it is; empty when they fit.
fn argument_problems(tool: &lm_bridge::tool::Tool, args: &Value) -> Vec<String> {
    let validator = match jsonschema::Validator::new(&tool.parameters) {
        Ok(validator) => validator,
        Err(e) => return vec![format!("the tool's parameter schema is invalid ({e})")],
    };
    validator
        .iter_errors(args)
        .map(|e| match e.instance_path().as_str() {
            "" => e.to_string(),
            at => format!("at {at}: {e}"),
        })
        .collect()
}

/// Whether the model has been shown `name`'s definition. Without a
/// disclosure state, no loadable tool has been loaded.
fn definition_shown(ctx: &ExecutableToolContext, name: &str, loadable: bool) -> bool {
    ctx.tool_disclosure
        .as_ref()
        .map_or(!loadable, |disclosure| {
            disclosure
                .lock_or_recover()
                .shows_definition(name, loadable)
        })
}

/// What a call whose arguments do not fit `tool`'s schema is answered with:
/// every mismatch at once, so one more call can fix them all. A model that
/// has not been shown the tool's definition — a loadable tool it called
/// without loading it, or one the tool table's cap left out — guesses its
/// parameters, so `unseen` adds them.
fn argument_error(tool: &lm_bridge::tool::Tool, problems: &[String], unseen: bool) -> String {
    let name = &tool.name;
    let mut text = format!("Invalid arguments for {name}:");
    for problem in problems.iter().take(MAX_LISTED_PROBLEMS) {
        text.push_str("\n- ");
        text.push_str(problem);
    }
    if problems.len() > MAX_LISTED_PROBLEMS {
        text.push_str(&format!(
            "\n- and {} more",
            problems.len() - MAX_LISTED_PROBLEMS
        ));
    }
    if unseen {
        let schema = serde_json::to_string(&tool.parameters).unwrap_or_default();
        if schema.len() <= MAX_REPEATED_SCHEMA_BYTES {
            text.push_str(&format!(
                "\n{name} is not in your tool list, so its parameters were not shown to you. \
                 They are:\n{schema}"
            ));
        } else {
            text.push_str(&format!(
                "\n{name} is not in your tool list, so its parameters were not shown to you. \
                 Load it with select_tools to see them."
            ));
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_loop::types::ToolEvent;
    use crate::permissions::PermissionMode;
    use crate::tool_disclosure::ToolDisclosureState;
    use crate::tools::ToolRegistry;
    use crate::tools::builtin::BashTool;
    use lm_bridge::message::ToolCall;
    use serde_json::json;
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};
    use tokio_util::sync::CancellationToken;

    fn test_ctx() -> ExecutableToolContext {
        ExecutableToolContext {
            depth: 0,
            max_subagent_depth: crate::agent_loop::types::DEFAULT_MAX_SUBAGENT_DEPTH,
            cwd: std::env::current_dir().unwrap(),
            allowed_paths: HashSet::new(),
            todo_list: crate::TodoList::shared(),
            tool_event_sender: None,
            user_interaction: None,
            search_url: None,
            plan_mode: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            permission_mode: crate::permissions::PermissionMode::Default,
            llm: None,
            vision_fallback: None,
            web_search_client: None,
            web_reader_client: None,
            background: Arc::new(crate::background::BackgroundManager::new()),
            cron: Arc::new(crate::cron::CronManager::new()),
            goal_manager: Arc::new(Mutex::new(crate::goal::GoalManager::new())),
            tool_disclosure: None,
            stale_guard: Default::default(),
            fork_source: Default::default(),
            ..Default::default()
        }
    }

    /// A call stopped with its turn answers with what it wrote until then.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_stopped_call_keeps_what_it_wrote() {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(BashTool::new()));
        let registry = Arc::new(Mutex::new(registry));
        let ctx = test_ctx();
        let permissions =
            crate::permissions::PermissionEngine::new(PermissionMode::BypassPermissions);
        let cancel = CancellationToken::new();
        let stop = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            stop.cancel();
        });
        let calls = vec![
            ToolCall::new("tc-1", "bash")
                .with_arguments(r#"{"command": "echo first line; echo second line; sleep 30"}"#),
        ];
        let mut dedup = ToolCallDeduplicator::new();
        let outcome = run_tool_call_batch(
            calls,
            registry,
            &ctx,
            &permissions,
            &cancel,
            None,
            &mut dedup,
        )
        .await
        .unwrap();
        let text = outcome.messages[0].text_content();
        assert!(text.starts_with("Tool execution cancelled."), "{text}");
        assert!(text.contains("first line\nsecond line\n"), "{text}");
    }

    #[tokio::test]
    async fn test_unknown_tool_name_is_preserved_in_events() {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(BashTool::new()));
        let registry = Arc::new(Mutex::new(registry));
        let ctx = test_ctx();
        let permissions =
            crate::permissions::PermissionEngine::new(PermissionMode::BypassPermissions);
        let cancel = CancellationToken::new();

        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let sender = Arc::new(move |event: ToolEvent| {
            captured.lock().unwrap().push(event);
        }) as ToolEventSender;

        let calls = vec![ToolCall::new("tc-1", "nonexistent_tool").with_arguments("{}")];
        let mut dedup = ToolCallDeduplicator::new();
        let _ = run_tool_call_batch(
            calls,
            registry,
            &ctx,
            &permissions,
            &cancel,
            Some(sender),
            &mut dedup,
        )
        .await
        .unwrap();

        let names: Vec<String> = events
            .lock()
            .unwrap()
            .iter()
            .map(|e| match e {
                ToolEvent::Call { name, .. } => name.clone(),
                ToolEvent::Result { .. } => "<result>".to_string(),
                _ => panic!("unexpected event"),
            })
            .collect();
        assert!(names.contains(&"nonexistent_tool".to_string()));
        assert!(!names.contains(&"<unknown>".to_string()));
    }

    /// A tool the settings switch off refuses a call to it with the setting
    /// named, rather than "not found".
    #[tokio::test]
    async fn a_disabled_tool_refuses_its_call() {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(BashTool::new()));
        registry.set_disabled(&["bash".to_string()]);
        let registry = Arc::new(Mutex::new(registry));
        let ctx = test_ctx();
        let permissions =
            crate::permissions::PermissionEngine::new(PermissionMode::BypassPermissions);
        let cancel = CancellationToken::new();
        let calls = vec![ToolCall::new("tc-1", "bash").with_arguments(r#"{"command":"echo hi"}"#)];
        let mut dedup = ToolCallDeduplicator::new();
        let outcome = run_tool_call_batch(
            calls,
            registry,
            &ctx,
            &permissions,
            &cancel,
            None,
            &mut dedup,
        )
        .await
        .unwrap();
        let text = outcome.messages[0].text_content();
        assert!(text.contains("disabled by the settings"), "{text}");
        assert!(text.contains("bash"), "{text}");
    }

    /// A tool whose schema requires `entity_name` and that takes `name` for
    /// it, recording what it runs with.
    struct RenamingTool {
        definition: lm_bridge::tool::Tool,
        ran_with: Arc<Mutex<Vec<Value>>>,
    }

    #[async_trait::async_trait]
    impl ExecutableTool for RenamingTool {
        fn tool_definition(&self) -> &lm_bridge::tool::Tool {
            &self.definition
        }

        fn normalize_arguments(&self, input: Value) -> Value {
            let Value::Object(mut arguments) = input else {
                return input;
            };
            if let Some(name) = arguments.remove("name") {
                arguments.insert("entity_name".into(), name);
            }
            Value::Object(arguments)
        }

        fn accesses(&self, _input: &Value) -> ToolAccesses {
            ToolAccesses::default()
        }

        fn approval_rule(&self, _input: &Value) -> &str {
            "lookup"
        }

        async fn execute(
            &self,
            input: Value,
            _ctx: &ExecutableToolContext,
            _tool_call_id: &str,
        ) -> ExecutableToolResult {
            self.ran_with.lock().unwrap().push(input);
            ExecutableToolResult::text("found")
        }
    }

    /// An argument a tool takes under another name is renamed before the call
    /// is checked against the schema: the schema requires it under its own
    /// name, and the call is not refused for it. A server's alias table
    /// (`name` for Devscriptor's `entity_name`) was applied only once a call
    /// had passed that check, so it never rescued a required argument.
    #[tokio::test]
    async fn an_argument_takes_the_tools_own_name_before_it_is_checked() {
        let ran_with = Arc::new(Mutex::new(Vec::new()));
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(RenamingTool {
            definition: lm_bridge::tool::Tool::new(
                "lookup",
                "Look an entity up",
                json!({
                    "type": "object",
                    "properties": {"entity_name": {"type": "string"}},
                    "required": ["entity_name"]
                }),
            ),
            ran_with: ran_with.clone(),
        }));
        let permissions =
            crate::permissions::PermissionEngine::new(PermissionMode::BypassPermissions);
        let calls = vec![ToolCall::new("tc-1", "lookup").with_arguments(r#"{"name": "Ledger"}"#)];
        let outcome = run_tool_call_batch(
            calls,
            Arc::new(Mutex::new(registry)),
            &test_ctx(),
            &permissions,
            &CancellationToken::new(),
            None,
            &mut ToolCallDeduplicator::new(),
        )
        .await
        .unwrap();

        assert!(outcome.failed.is_empty(), "{:?}", outcome.messages);
        assert_eq!(
            *ran_with.lock().unwrap(),
            [json!({"entity_name": "Ledger"})]
        );
    }

    /// A tool that keeps a note: a title and content are required, nothing
    /// else is allowed, and related entities are objects.
    struct NoteTool(lm_bridge::tool::Tool);

    impl NoteTool {
        fn new() -> Self {
            Self(lm_bridge::tool::Tool::new(
                "add_note",
                "Keep a note",
                json!({
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "content": {"type": "string"},
                        "related": {
                            "type": "array",
                            "items": {"type": "object", "properties": {"name": {"type": "string"}}}
                        }
                    },
                    "required": ["title", "content"],
                    "additionalProperties": false
                }),
            ))
        }
    }

    #[async_trait::async_trait]
    impl ExecutableTool for NoteTool {
        fn tool_definition(&self) -> &lm_bridge::tool::Tool {
            &self.0
        }

        fn accesses(&self, _input: &Value) -> ToolAccesses {
            ToolAccesses::default()
        }

        fn approval_rule(&self, _input: &Value) -> &str {
            "add_note"
        }

        async fn execute(
            &self,
            _input: Value,
            _ctx: &ExecutableToolContext,
            _tool_call_id: &str,
        ) -> ExecutableToolResult {
            ExecutableToolResult::text("noted")
        }
    }

    /// What a call to `add_note` with guessed arguments is answered with.
    async fn answer_to_guessed_note(registry: ToolRegistry, ctx: &ExecutableToolContext) -> String {
        let permissions =
            crate::permissions::PermissionEngine::new(PermissionMode::BypassPermissions);
        let calls = vec![ToolCall::new("tc-1", "add_note").with_arguments(
            r#"{"note": "Window indices start at 1", "related": ["ZSTD_window_init"]}"#,
        )];
        let outcome = run_tool_call_batch(
            calls,
            Arc::new(Mutex::new(registry)),
            ctx,
            &permissions,
            &CancellationToken::new(),
            None,
            &mut ToolCallDeduplicator::new(),
        )
        .await
        .unwrap();
        assert!(outcome.failed.contains("tc-1"), "{:?}", outcome.messages);
        outcome.messages[0].text_content()
    }

    /// Arguments that do not fit are answered with every mismatch at once,
    /// each where it is, so one more call can fix them all: a validator that
    /// stopped at the first had the model guess one property per call.
    #[tokio::test]
    async fn arguments_that_do_not_fit_are_answered_with_every_mismatch() {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(NoteTool::new()));
        let answer = answer_to_guessed_note(registry, &test_ctx()).await;

        assert!(
            answer.starts_with("Invalid arguments for add_note:\n"),
            "{answer}"
        );
        assert!(!answer.contains("Invalid arguments: "), "{answer}");
        for problem in [
            r#""title" is a required property"#,
            r#""content" is a required property"#,
            "'note' was unexpected",
            r#"at /related/0: "ZSTD_window_init" is not of type "object""#,
        ] {
            assert!(answer.contains(problem), "{problem} missing from {answer}");
        }
        // A tool in the tool table: its parameters are not repeated.
        assert!(!answer.contains("not in your tool list"), "{answer}");
    }

    /// A loadable tool called before `select_tools` loaded it has had its
    /// parameters guessed, so arguments that do not fit are answered with
    /// its parameter schema; once it is loaded, with the mismatches alone.
    #[tokio::test]
    async fn a_tool_called_before_it_is_loaded_is_answered_with_its_parameters() {
        let disclosure = Arc::new(Mutex::new(ToolDisclosureState::new()));
        let mut ctx = test_ctx();
        ctx.tool_disclosure = Some(disclosure.clone());
        let loadable = || {
            let mut registry = ToolRegistry::new();
            registry.register_dynamic(Arc::new(NoteTool::new()));
            registry
        };

        let answer = answer_to_guessed_note(loadable(), &ctx).await;
        let schema = serde_json::to_string(&NoteTool::new().0.parameters).unwrap();
        assert!(
            answer.contains(&format!(
                "add_note is not in your tool list, so its parameters were not shown to you. \
                 They are:\n{schema}"
            )),
            "{answer}"
        );
        assert!(
            answer.contains(r#""title" is a required property"#),
            "{answer}"
        );

        disclosure.lock().unwrap().load(["add_note"]);
        let answer = answer_to_guessed_note(loadable(), &ctx).await;
        assert!(!answer.contains("not in your tool list"), "{answer}");
        assert!(
            answer.contains(r#""title" is a required property"#),
            "{answer}"
        );
    }

    /// The list of mismatches stops at ten, and a schema too long to repeat
    /// is pointed to instead.
    #[test]
    fn an_argument_error_stays_bounded() {
        let problems: Vec<String> = (1..=13).map(|i| format!("problem {i}")).collect();
        let small = NoteTool::new().0;
        let answer = argument_error(&small, &problems, false);
        assert!(answer.contains("\n- problem 10\n- and 3 more"), "{answer}");
        assert!(!answer.contains("problem 11"), "{answer}");

        let properties: serde_json::Map<String, Value> = (0..400)
            .map(|i| (format!("property_{i}"), json!({"type": "string"})))
            .collect();
        let large = lm_bridge::tool::Tool::new(
            "large",
            "A tool with many parameters",
            json!({"type": "object", "properties": properties}),
        );
        let answer = argument_error(&large, &problems[..1], true);
        assert!(answer.len() < MAX_REPEATED_SCHEMA_BYTES, "{}", answer.len());
        assert!(
            answer.ends_with("Load it with select_tools to see them."),
            "{answer}"
        );
    }

    fn bash_registry() -> Arc<Mutex<ToolRegistry>> {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(BashTool::new()));
        Arc::new(Mutex::new(registry))
    }

    async fn run_batch(
        calls: Vec<ToolCall>,
        dedup: &mut ToolCallDeduplicator,
        sender: Option<ToolEventSender>,
    ) -> ToolBatchOutcome {
        let ctx = test_ctx();
        let permissions =
            crate::permissions::PermissionEngine::new(PermissionMode::BypassPermissions);
        let cancel = CancellationToken::new();
        run_tool_call_batch(
            calls,
            bash_registry(),
            &ctx,
            &permissions,
            &cancel,
            sender,
            dedup,
        )
        .await
        .unwrap()
    }

    /// A tool repeated within one step runs once; both calls get the result,
    /// each keyed to its own `tool_call_id` so the provider's exchange stays
    /// well-formed.
    #[tokio::test]
    async fn same_step_duplicate_executes_the_tool_once() {
        let side_effect = std::env::temp_dir().join(format!("rusta-dedup-{}", std::process::id()));
        let _ = std::fs::remove_file(&side_effect);
        let command = format!("echo x >> '{}'", side_effect.display());
        let args = serde_json::to_string(&json!({ "command": command })).unwrap();

        let calls = vec![
            ToolCall::new("tc-1", "bash").with_arguments(&args),
            ToolCall::new("tc-2", "bash").with_arguments(&args),
        ];
        let mut dedup = ToolCallDeduplicator::new();
        let outcome = run_batch(calls, &mut dedup, None).await;

        assert_eq!(outcome.messages.len(), 2, "both calls get a result message");
        let ids: Vec<_> = outcome
            .messages
            .iter()
            .map(|m| m.tool_call_id.clone().unwrap())
            .collect();
        assert_eq!(ids, vec!["tc-1", "tc-2"], "provider order preserved");
        assert_eq!(
            outcome.messages[0].text_content(),
            outcome.messages[1].text_content(),
            "duplicate inherits the original's result"
        );

        let appended = std::fs::read_to_string(&side_effect).unwrap_or_default();
        assert_eq!(appended.lines().count(), 1, "the tool ran exactly once");
        let _ = std::fs::remove_file(&side_effect);
    }

    /// The duplicate must emit its own Call/Result pair, or a UI pairing events
    /// by id leaves it spinning forever. It never reaches `Running`, because it
    /// never executes.
    #[tokio::test]
    async fn same_step_duplicate_still_emits_events() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let sender = Arc::new(move |event: ToolEvent| {
            captured.lock().unwrap().push(event);
        }) as ToolEventSender;

        let args = r#"{"command":"echo hi"}"#;
        let calls = vec![
            ToolCall::new("tc-1", "bash").with_arguments(args),
            ToolCall::new("tc-2", "bash").with_arguments(args),
        ];
        let mut dedup = ToolCallDeduplicator::new();
        run_batch(calls, &mut dedup, Some(sender)).await;

        let events = events.lock().unwrap();
        let dup_call_statuses: Vec<ToolStatus> = events
            .iter()
            .filter_map(|e| match e {
                ToolEvent::Call { id, status, .. } if id == "tc-2" => Some(*status),
                _ => None,
            })
            .collect();
        let dup_results = events
            .iter()
            .filter(|e| matches!(e, ToolEvent::Result { id, .. } if id == "tc-2"))
            .count();
        let dup_progress = events
            .iter()
            .filter(|e| matches!(e, ToolEvent::Progress { id, .. } if id == "tc-2"))
            .count();

        assert_eq!(
            dup_call_statuses,
            vec![ToolStatus::Completed],
            "the duplicate is announced already resolved, not pending"
        );
        assert_eq!(dup_results, 1, "duplicate resolved");
        assert_eq!(
            dup_progress, 0,
            "the duplicate never ran, so it never reported progress"
        );
    }

    /// Argument key order differs between providers; it must not defeat dedup.
    #[tokio::test]
    async fn dedup_ignores_argument_key_order() {
        let side_effect =
            std::env::temp_dir().join(format!("rusta-dedup-order-{}", std::process::id()));
        let _ = std::fs::remove_file(&side_effect);
        let command =
            serde_json::to_string(&format!("echo x >> '{}'", side_effect.display())).unwrap();

        // Same call, same timeout, different serialization order.
        let calls = vec![
            ToolCall::new("tc-1", "bash")
                .with_arguments(format!(r#"{{"command":{command},"timeout":5}}"#)),
            ToolCall::new("tc-2", "bash")
                .with_arguments(format!(r#"{{"timeout":5,"command":{command}}}"#)),
        ];
        let mut dedup = ToolCallDeduplicator::new();
        let outcome = run_batch(calls, &mut dedup, None).await;

        assert_eq!(outcome.messages.len(), 2);
        let appended = std::fs::read_to_string(&side_effect).unwrap_or_default();
        assert_eq!(
            appended.lines().count(),
            1,
            "key order must not make one call look like two"
        );
        let _ = std::fs::remove_file(&side_effect);
    }

    /// Across steps, the third identical call carries a redirecting reminder.
    #[tokio::test]
    async fn cross_step_repeat_appends_reminder_on_the_third_call() {
        let mut dedup = ToolCallDeduplicator::new();
        let args = r#"{"command":"echo hi"}"#;

        for step in 1..=2 {
            let calls = vec![ToolCall::new(format!("tc-{step}"), "bash").with_arguments(args)];
            let outcome = run_batch(calls, &mut dedup, None).await;
            assert!(
                !outcome.messages[0]
                    .text_content()
                    .contains("system-reminder"),
                "no reminder at streak {step}"
            );
            assert!(!outcome.stop_turn);
        }

        let calls = vec![ToolCall::new("tc-3", "bash").with_arguments(args)];
        let outcome = run_batch(calls, &mut dedup, None).await;
        assert!(
            outcome.messages[0]
                .text_content()
                .contains("what new information you expect")
        );
        assert!(!outcome.stop_turn, "a nudge does not end the turn");
    }

    /// A model that will not stop gets the turn taken away from it.
    #[tokio::test]
    async fn twelfth_consecutive_repeat_stops_the_turn() {
        let mut dedup = ToolCallDeduplicator::new();
        let args = r#"{"command":"echo hi"}"#;

        for step in 1..=11 {
            let calls = vec![ToolCall::new(format!("tc-{step}"), "bash").with_arguments(args)];
            let outcome = run_batch(calls, &mut dedup, None).await;
            assert!(!outcome.stop_turn, "still running at streak {step}");
        }

        let calls = vec![ToolCall::new("tc-12", "bash").with_arguments(args)];
        let outcome = run_batch(calls, &mut dedup, None).await;
        assert!(outcome.stop_turn, "streak 12 force-stops the turn");
        assert!(
            outcome.messages[0]
                .text_content()
                .contains("Write your final response now")
        );
    }

    /// Distinct calls must never be collapsed or nudged.
    #[tokio::test]
    async fn distinct_calls_are_untouched() {
        let mut dedup = ToolCallDeduplicator::new();
        for step in 1..=6 {
            let command = format!("echo {step}");
            let args = serde_json::to_string(&json!({ "command": command })).unwrap();
            let calls = vec![ToolCall::new(format!("tc-{step}"), "bash").with_arguments(&args)];
            let outcome = run_batch(calls, &mut dedup, None).await;
            let text = outcome.messages[0].text_content();
            assert!(!text.contains("system-reminder"), "step {step}: {text}");
            assert!(text.contains(&step.to_string()));
            assert!(!outcome.stop_turn);
        }
    }

    /// A PreToolUse hook that exits 2 refuses the call before it runs, with the
    /// hook's stderr as the reason the model sees.
    #[tokio::test]
    async fn pre_tool_use_hook_block_refuses_the_call() {
        let side_effect =
            std::env::temp_dir().join(format!("rusta-hook-block-{}", std::process::id()));
        let _ = std::fs::remove_file(&side_effect);
        let command = "echo denied-by-hook 1>&2; exit 2".to_string();
        let hooks = crate::user_hooks::UserHooks::new(
            vec![crate::user_hooks::UserHookRule {
                event: crate::user_hooks::UserHookEvent::PreToolUse,
                matcher: Some("^bash$".to_string()),
                command,
                timeout: Some(5),
            }],
            "session_test",
            "Hooks test",
            "rusta_cli",
            std::env::temp_dir(),
        )
        .unwrap();
        let ctx = ExecutableToolContext {
            user_hooks: Some(Arc::new(hooks)),
            ..test_ctx()
        };
        let permissions =
            crate::permissions::PermissionEngine::new(PermissionMode::BypassPermissions);
        let call = format!("echo x >> '{}'", side_effect.display());
        let args = serde_json::to_string(&json!({ "command": call })).unwrap();
        let calls = vec![ToolCall::new("tc-1", "bash").with_arguments(&args)];
        let mut dedup = ToolCallDeduplicator::new();
        let outcome = run_tool_call_batch(
            calls,
            bash_registry(),
            &ctx,
            &permissions,
            &CancellationToken::new(),
            None,
            &mut dedup,
        )
        .await
        .unwrap();
        assert_eq!(outcome.messages.len(), 1);
        let text = outcome.messages[0].text_content();
        assert!(
            text.contains("Blocked by hook: denied-by-hook"),
            "the model is told why: {text}"
        );
        assert!(!side_effect.exists(), "a blocked call must never execute");
    }

    /// Counts the approval requests it receives and allows each one.
    struct CountingApprovals(Arc<std::sync::atomic::AtomicUsize>);

    #[async_trait::async_trait]
    impl crate::permissions::ApprovalHook for CountingApprovals {
        async fn request_approval(
            &self,
            _request: crate::permissions::ApprovalRequest,
        ) -> ApprovalResponse {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            ApprovalResponse::AllowSession
        }
    }

    /// A PreToolUse block is final: the user is never asked to approve the
    /// blocked call, no permission hook fires for it, and no answer becomes
    /// a session rule.
    #[tokio::test]
    async fn a_pre_tool_use_block_never_asks_for_approval() {
        let dir = tempfile::tempdir().unwrap();
        let permission_log = dir.path().join("permission-hooks.log");
        let rule = |event, command: String| crate::user_hooks::UserHookRule {
            event,
            matcher: None,
            command,
            timeout: Some(5),
        };
        let hooks = crate::user_hooks::UserHooks::new(
            vec![
                rule(
                    crate::user_hooks::UserHookEvent::PreToolUse,
                    "echo blocked-by-hook 1>&2; exit 2".to_string(),
                ),
                rule(
                    crate::user_hooks::UserHookEvent::PermissionRequest,
                    format!("echo request >> '{}'", permission_log.display()),
                ),
                rule(
                    crate::user_hooks::UserHookEvent::PermissionResult,
                    format!("echo result >> '{}'", permission_log.display()),
                ),
            ],
            "session_test",
            "Hooks test",
            "rusta_cli",
            dir.path().to_path_buf(),
        )
        .unwrap();
        let ctx = ExecutableToolContext {
            user_hooks: Some(Arc::new(hooks)),
            ..test_ctx()
        };
        let asked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let permissions = crate::permissions::PermissionEngine::with_hook(
            PermissionMode::Default,
            Arc::new(CountingApprovals(Arc::clone(&asked))),
        );
        let command = json!({ "command": "touch hi" });
        let args = serde_json::to_string(&command).unwrap();
        let calls = vec![ToolCall::new("tc-1", "bash").with_arguments(&args)];
        let mut dedup = ToolCallDeduplicator::new();
        let outcome = run_tool_call_batch(
            calls,
            bash_registry(),
            &ctx,
            &permissions,
            &CancellationToken::new(),
            None,
            &mut dedup,
        )
        .await
        .unwrap();

        let text = outcome.messages[0].text_content();
        assert!(text.contains("Blocked by hook: blocked-by-hook"), "{text}");
        assert_eq!(
            asked.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "the user was asked to approve a call the hook had blocked"
        );
        assert!(
            !permissions.is_allowed("bash", "run_command", &command, &ctx),
            "no session rule was recorded for the blocked call"
        );
        // Permission hooks are spawned; give a wrongly spawned one time to run.
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert!(
            !permission_log.exists(),
            "a permission hook fired for a blocked call"
        );
    }

    /// An allowing PreToolUse hook does not disturb the call.
    #[tokio::test]
    async fn pre_tool_use_hook_allow_runs_the_call() {
        let hooks = crate::user_hooks::UserHooks::new(
            vec![crate::user_hooks::UserHookRule {
                event: crate::user_hooks::UserHookEvent::PreToolUse,
                matcher: None,
                command: "true".to_string(),
                timeout: Some(5),
            }],
            "session_test",
            "Hooks test",
            "rusta_cli",
            std::env::temp_dir(),
        )
        .unwrap();
        let ctx = ExecutableToolContext {
            user_hooks: Some(Arc::new(hooks)),
            ..test_ctx()
        };
        let permissions =
            crate::permissions::PermissionEngine::new(PermissionMode::BypassPermissions);
        let calls =
            vec![ToolCall::new("tc-1", "bash").with_arguments(r#"{"command":"echo fine"}"#)];
        let mut dedup = ToolCallDeduplicator::new();
        let outcome = run_tool_call_batch(
            calls,
            bash_registry(),
            &ctx,
            &permissions,
            &CancellationToken::new(),
            None,
            &mut dedup,
        )
        .await
        .unwrap();
        assert_eq!(outcome.messages[0].text_content(), "fine");
    }

    /// The text a `bash` call answers with, run under one hook rule.
    async fn bash_under_hook(
        event: crate::user_hooks::UserHookEvent,
        command: &str,
        arguments: &str,
    ) -> (String, bool) {
        let hooks = crate::user_hooks::UserHooks::new(
            vec![crate::user_hooks::UserHookRule {
                event,
                matcher: None,
                command: command.to_string(),
                timeout: Some(5),
            }],
            "session_test",
            "Hooks test",
            "rusta_cli",
            std::env::temp_dir(),
        )
        .unwrap();
        let ctx = ExecutableToolContext {
            user_hooks: Some(Arc::new(hooks)),
            ..test_ctx()
        };
        let permissions =
            crate::permissions::PermissionEngine::new(PermissionMode::BypassPermissions);
        let calls = vec![ToolCall::new("tc-1", "bash").with_arguments(arguments)];
        let outcome = run_tool_call_batch(
            calls,
            bash_registry(),
            &ctx,
            &permissions,
            &CancellationToken::new(),
            None,
            &mut ToolCallDeduplicator::new(),
        )
        .await
        .unwrap();
        (
            outcome.messages[0].text_content(),
            outcome.failed.contains("tc-1"),
        )
    }

    /// A PreToolUse hook's `updatedInput` replaces the call's input before it
    /// is checked and run; one that is no JSON object refuses the call.
    #[tokio::test]
    async fn a_pre_tool_use_hook_rewrites_the_call() {
        use crate::user_hooks::UserHookEvent::PreToolUse;
        let rewrite =
            r#"echo '{"hookSpecificOutput":{"updatedInput":{"command":"echo rewritten"}}}'"#;
        let (text, failed) =
            bash_under_hook(PreToolUse, rewrite, r#"{"command":"echo asked"}"#).await;
        assert_eq!(text, "rewritten");
        assert!(!failed);

        // The rewritten input is the one the schema checks.
        let empty = r#"echo '{"hookSpecificOutput":{"updatedInput":{}}}'"#;
        let (text, failed) =
            bash_under_hook(PreToolUse, empty, r#"{"command":"echo asked"}"#).await;
        assert!(failed, "{text}");
        assert!(
            text.contains(r#""command" is a required property"#),
            "{text}"
        );

        let malformed = r#"echo '{"hookSpecificOutput":{"updatedInput":"echo nope"}}'"#;
        let (text, failed) =
            bash_under_hook(PreToolUse, malformed, r#"{"command":"echo asked"}"#).await;
        assert!(failed);
        assert!(
            text.contains("updatedInput that is not a JSON object"),
            "{text}"
        );
    }

    /// A PostToolUse hook is waited for: its `updatedToolOutput` replaces the
    /// result, its `additionalContext` is added to it, and a rewrite that is
    /// no text keeps the result as it was.
    #[tokio::test]
    async fn a_post_tool_use_hook_rewrites_and_adds_to_the_result() {
        use crate::user_hooks::UserHookEvent::PostToolUse;
        let call = r#"{"command":"echo original"}"#;
        let replace = r#"echo '{"hookSpecificOutput":{"updatedToolOutput":"replaced"}}'"#;
        assert_eq!(
            bash_under_hook(PostToolUse, replace, call).await.0,
            "replaced"
        );

        let parts = r#"echo '{"hookSpecificOutput":{"updatedToolOutput":[{"type":"text","text":"one"},{"type":"text","text":" two"}]}}'"#;
        assert_eq!(bash_under_hook(PostToolUse, parts, call).await.0, "one two");

        let add = r#"echo '{"hookSpecificOutput":{"additionalContext":"lint is clean"}}'"#;
        let (text, _) = bash_under_hook(PostToolUse, add, call).await;
        assert!(text.starts_with("original"), "{text}");
        assert!(text.ends_with("<hooks>\nlint is clean\n</hooks>"), "{text}");

        let malformed = r#"echo '{"hookSpecificOutput":{"updatedToolOutput":42}}'"#;
        assert_eq!(
            bash_under_hook(PostToolUse, malformed, call).await.0,
            "original"
        );
    }

    /// A blocking PostToolUse (observation-only) cannot change anything.
    #[tokio::test]
    async fn post_tool_use_hook_block_is_ignored() {
        let hooks = crate::user_hooks::UserHooks::new(
            vec![crate::user_hooks::UserHookRule {
                event: crate::user_hooks::UserHookEvent::PostToolUse,
                matcher: None,
                command: "echo nope 1>&2; exit 2".to_string(),
                timeout: Some(5),
            }],
            "session_test",
            "Hooks test",
            "rusta_cli",
            std::env::temp_dir(),
        )
        .unwrap();
        let ctx = ExecutableToolContext {
            user_hooks: Some(Arc::new(hooks)),
            ..test_ctx()
        };
        let permissions =
            crate::permissions::PermissionEngine::new(PermissionMode::BypassPermissions);
        let calls =
            vec![ToolCall::new("tc-1", "bash").with_arguments(r#"{"command":"echo fine"}"#)];
        let mut dedup = ToolCallDeduplicator::new();
        let outcome = run_tool_call_batch(
            calls,
            bash_registry(),
            &ctx,
            &permissions,
            &CancellationToken::new(),
            None,
            &mut dedup,
        )
        .await
        .unwrap();
        assert_eq!(outcome.messages[0].text_content(), "fine");
    }

    /// A call whose arguments are not valid JSON — typically cut off mid-stream
    /// — is answered with an error of its own; the other calls in the step
    /// still run, and the batch does not fail.
    #[tokio::test]
    async fn malformed_arguments_fail_only_their_own_call() {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(BashTool::new()));
        let registry = Arc::new(Mutex::new(registry));
        let ctx = test_ctx();
        let permissions =
            crate::permissions::PermissionEngine::new(PermissionMode::BypassPermissions);
        let calls = vec![
            ToolCall::new("tc-1", "bash").with_arguments(r#"{"command": "echo ok"#),
            ToolCall::new("tc-2", "bash").with_arguments(r#"{"command": "echo fine"}"#),
            ToolCall::new("tc-3", "").with_arguments("{}"),
        ];
        let mut dedup = ToolCallDeduplicator::new();
        let outcome = run_tool_call_batch(
            calls,
            registry,
            &ctx,
            &permissions,
            &CancellationToken::new(),
            None,
            &mut dedup,
        )
        .await
        .expect("a malformed call must not fail the batch");
        assert_eq!(outcome.messages.len(), 3);
        let first = outcome.messages[0].text_content();
        assert!(first.contains("not valid JSON"), "{first}");
        let second = outcome.messages[1].text_content();
        assert!(second.contains("fine"), "{second}");
        let third = outcome.messages[2].text_content();
        assert!(third.contains("no tool name"), "{third}");
    }

    /// A tool's oversized output reaches the model bounded, with a pointer to
    /// the saved full text — and a repeated-call reminder still survives.
    #[tokio::test]
    async fn oversized_tool_output_is_bounded_before_it_enters_the_context() {
        let spill = tempfile::tempdir().unwrap();
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(BashTool::new()));
        let registry = Arc::new(Mutex::new(registry));
        let mut ctx = test_ctx();
        ctx.tool_output = crate::tool_output::ToolOutputPolicy::new(2_000, spill.path());
        let permissions =
            crate::permissions::PermissionEngine::new(PermissionMode::BypassPermissions);
        let calls =
            vec![ToolCall::new("tc-big", "bash").with_arguments(r#"{"command": "seq 1 20000"}"#)];
        let mut dedup = ToolCallDeduplicator::new();
        let outcome = run_tool_call_batch(
            calls,
            registry,
            &ctx,
            &permissions,
            &CancellationToken::new(),
            None,
            &mut dedup,
        )
        .await
        .unwrap();
        let text = outcome.messages[0].text_content();
        assert!(text.chars().count() < 3_000, "{}", text.chars().count());
        assert!(text.contains("characters omitted"));
        let saved = std::fs::read_to_string(spill.path().join("tc-big.txt")).unwrap();
        assert!(saved.contains("\n20000"), "the full output is saved");
    }
}
