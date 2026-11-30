use crate::sync::LockExt;
use async_trait::async_trait;
use lm_bridge::tool::Tool;
use serde_json::json;

use crate::agent_loop::types::{
    ExecutableTool, ExecutableToolContext, ExecutableToolResult, ToolAccesses,
};
use crate::goal::{Goal, GoalStatus};

/// How often the goal judge may send the model back to work on a goal it
/// marked complete; the claim after that is taken.
const MAX_COMPLETION_REFUSALS: u32 = 2;

/// The longest the goal judge's answer may be, reasoning included.
const JUDGE_MAX_OUTPUT_TOKENS: u32 = 16_384;

pub struct UpdateGoalTool {
    tool: Tool,
}

impl UpdateGoalTool {
    pub fn new() -> Self {
        Self {
            tool: Tool::new(
                "update_goal",
                "Set the status of the active goal. This is how you resume, complete, or block \
                 an autonomous goal. Most goal turns should not call this tool: if you finish a \
                 slice of work and more remains, just end the turn and you will be prompted to \
                 continue. Call `complete` only when all required work is done and validated — \
                 never after only a plan, summary, or partial result: the claim is checked \
                 against the conversation first, and sent back when the evidence for it is \
                 missing. Call `blocked` only for an impossible, unsafe, or contradictory \
                 objective, or after the same blocking condition repeats across at least 3 \
                 consecutive goal turns.",
                json!({
                    "type": "object",
                    "properties": {
                        "status": {
                            "type": "string",
                            // `paused` is deliberately absent: pausing is the
                            // user's call, or a runtime failure. A model that
                            // can pause its own goal will pause it instead of
                            // finishing it.
                            "enum": ["active", "blocked", "complete"],
                            "description": "New status for the active goal"
                        }
                    },
                    "required": ["status"]
                }),
            ),
        }
    }
}

impl Default for UpdateGoalTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ExecutableTool for UpdateGoalTool {
    fn tool_definition(&self) -> &Tool {
        &self.tool
    }

    fn accesses(&self, _input: &serde_json::Value) -> ToolAccesses {
        ToolAccesses::none()
    }

    fn approval_rule(&self, _input: &serde_json::Value) -> &str {
        "silent"
    }

    async fn execute(
        &self,
        args: serde_json::Value,
        ctx: &ExecutableToolContext,
        _tool_call_id: &str,
    ) -> ExecutableToolResult {
        let status_str = args.get("status").and_then(|v| v.as_str()).unwrap_or("");
        let status = match status_str {
            "active" => GoalStatus::Active,
            "blocked" => GoalStatus::Blocked,
            "complete" => GoalStatus::Complete,
            // Reachable only if the schema is bypassed; `paused` belongs to the
            // user and to runtime failures, never to the model.
            "paused" => {
                return ExecutableToolResult::error(
                    "a goal cannot be paused by the model; use `blocked` if you cannot proceed",
                );
            }
            _ => return ExecutableToolResult::error(format!("unknown status: {status_str}")),
        };

        let mut note = None;
        if status == GoalStatus::Complete && ctx.goal_judge {
            let goal = ctx.goal_manager.lock_or_recover().active_goal().cloned();
            if let Some(goal) = goal {
                if goal.completion_refusals >= MAX_COMPLETION_REFUSALS {
                    note = Some(format!(
                        "The goal judge doubted it {MAX_COMPLETION_REFUSALS} times; this \
                         claim is taken."
                    ));
                } else {
                    match judge(ctx, &goal).await {
                        Verdict::Met => {}
                        Verdict::NotMet(missing) => {
                            if let Err(e) = ctx
                                .goal_manager
                                .lock_or_recover()
                                .record_completion_refusal()
                            {
                                return ExecutableToolResult::error(e);
                            }
                            return ExecutableToolResult::text(format!(
                                "The goal is not complete yet, so it stays active. Checked \
                                 against the conversation: {missing}\nKeep working on it, and \
                                 call update_goal with `complete` once it is done and verified."
                            ));
                        }
                        Verdict::Unknown(why) => {
                            note = Some(format!("The goal judge could not check it: {why}."));
                        }
                    }
                }
            }
        }
        let mut manager = ctx.goal_manager.lock_or_recover();
        match manager.update(status) {
            Ok(id) => {
                let mut text = format!("Goal {id} updated to {status}.");
                if let Some(note) = note {
                    text.push(' ');
                    text.push_str(&note);
                }
                ExecutableToolResult::text(text)
            }
            Err(e) => ExecutableToolResult::error(e),
        }
    }
}

/// What the goal judge found.
#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    /// Every part of the goal is done and verified in the conversation.
    Met,
    /// Something is not done, or not verified: what.
    NotMet(String),
    /// No verdict could be had: why. The claim is taken.
    Unknown(String),
}

/// Check the model's claim that `goal` is complete against the conversation:
/// the conversation as its requests carry it, the same tools declared, so
/// the provider's prompt cache serves it, and an instruction to look for
/// evidence, not claims. The request counts toward the session's usage and
/// the turn's, as a sub-agent's step does.
async fn judge(ctx: &ExecutableToolContext, goal: &Goal) -> Verdict {
    let Some(llm) = ctx.llm.clone() else {
        return Verdict::Unknown("no model is attached".to_string());
    };
    let Some(source) = ctx.fork_source.lock_or_recover().clone() else {
        return Verdict::Unknown("the conversation could not be read".to_string());
    };
    let mut messages = vec![lm_bridge::message::Message::system(&source.system_prompt)];
    messages.extend(crate::context_projector::project(
        &source.history,
        &crate::context_projector::ProjectOptions::standard(),
    ));
    messages.push(lm_bridge::message::Message::user(judge_instruction(goal)));
    let tools = super::subagent::caller_tool_table(ctx);
    let cancel = tokio_util::sync::CancellationToken::new();
    match llm
        .summarize(messages, tools, Some(JUDGE_MAX_OUTPUT_TOKENS), &cancel)
        .await
    {
        Ok(step) => {
            ctx.usage_ledger.record(llm.model_name(), &step.usage);
            ctx.unreported_usage.lock_or_recover().add(&step.usage);
            parse_verdict(&step.message.text_content())
        }
        Err(e) => Verdict::Unknown(e.to_string()),
    }
}

/// What the judge is asked.
fn judge_instruction(goal: &Goal) -> String {
    let criterion = goal
        .completion_criterion
        .as_deref()
        .unwrap_or("the objective is fully achieved");
    format!(
        "<system-reminder>\nThe update_goal call above marks the goal complete. Before it is, \
         check that claim against this conversation. You are checking the work, not doing it: \
         call no tools.\n\nThe goal: {objective}\nDone when: {criterion}\n\nThe goal is met \
         only when every part of it was done and verified here: changes made, and shown to work \
         by commands whose output is in the conversation (tests, builds, runs). A plan, a \
         summary, or a statement that something works is not evidence. Answer with JSON alone: \
         {{\"met\": true}} when it is met, or {{\"met\": false, \"missing\": \"what is not done or \
         not verified, in a sentence or two\"}}.\n</system-reminder>",
        objective = goal.objective
    )
}

/// The judge's verdict in `answer`: the JSON object in it.
fn parse_verdict(answer: &str) -> Verdict {
    let json = answer
        .find('{')
        .zip(answer.rfind('}'))
        .filter(|(start, end)| start < end)
        .and_then(|(start, end)| {
            serde_json::from_str::<serde_json::Value>(&answer[start..=end]).ok()
        });
    let Some(json) = json else {
        return Verdict::Unknown("the judge's answer was not the JSON asked for".to_string());
    };
    match json.get("met").and_then(serde_json::Value::as_bool) {
        Some(true) => Verdict::Met,
        Some(false) => Verdict::NotMet(
            json.get("missing")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|missing| !missing.is_empty())
                .unwrap_or("the judge did not say what")
                .to_string(),
        ),
        None => Verdict::Unknown("the judge's answer did not say whether it is met".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn ctx() -> ExecutableToolContext {
        ExecutableToolContext {
            depth: 0,
            max_subagent_depth: crate::agent_loop::types::DEFAULT_MAX_SUBAGENT_DEPTH,
            cwd: std::env::current_dir().unwrap(),
            allowed_paths: std::collections::HashSet::new(),
            todo_list: crate::TodoList::shared(),
            tool_event_sender: None,
            user_interaction: None,
            search_url: None,
            plan_mode: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            permission_mode: crate::permissions::PermissionMode::Default,
            llm: None,
            vision_fallback: None,
            web_search_client: None,
            web_reader_client: None,
            background: std::sync::Arc::new(crate::background::BackgroundManager::new()),
            cron: std::sync::Arc::new(crate::cron::CronManager::new()),
            goal_manager: std::sync::Arc::new(std::sync::Mutex::new(
                crate::goal::GoalManager::new(),
            )),
            tool_disclosure: None,
            stale_guard: Default::default(),
            fork_source: Default::default(),
            ..Default::default()
        }
    }

    fn status_enum() -> Vec<String> {
        let tool = UpdateGoalTool::new();
        tool.tool_definition().parameters["properties"]["status"]["enum"]
            .as_array()
            .expect("status must be an enum")
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect()
    }

    /// A model that can pause its own goal will pause it rather than finish it.
    /// Pausing belongs to the user (`/goal pause`) and to runtime failures.
    #[test]
    fn the_model_cannot_pause_a_goal() {
        let statuses = status_enum();
        assert!(
            !statuses.contains(&"paused".to_string()),
            "`paused` must not be offered to the model, got {statuses:?}"
        );
        assert_eq!(statuses, vec!["active", "blocked", "complete"]);
    }

    /// The schema rejects `paused`, and so does the executor — a tool call that
    /// slipped past validation must not quietly pause the goal.
    #[tokio::test]
    async fn executing_a_paused_update_is_an_error() {
        let tool = UpdateGoalTool::new();
        let validator =
            jsonschema::Validator::new(&tool.tool_definition().parameters).expect("valid schema");
        let paused: Value = serde_json::json!({"status": "paused"});
        assert!(
            validator.validate(&paused).is_err(),
            "schema must reject `paused`"
        );

        let result = tool.execute(paused, &ctx(), "tc-1").await;
        assert!(result.is_error);
        assert!(
            result
                .text_content()
                .contains("cannot be paused by the model"),
            "got {}",
            result.text_content()
        );
    }

    /// A model that answers every request with `answer`, and keeps the last
    /// request it was sent.
    struct Judge {
        answer: String,
        asked: std::sync::Mutex<Vec<lm_bridge::message::Message>>,
    }

    #[async_trait]
    impl crate::agent_loop::Llm for Judge {
        fn model_name(&self) -> &str {
            "judge"
        }

        async fn chat(
            &self,
            messages: Vec<lm_bridge::message::Message>,
            _tools: Vec<Tool>,
            _callbacks: crate::agent_loop::LlmCallbacks,
            _cancel: &tokio_util::sync::CancellationToken,
        ) -> Result<crate::agent_loop::types::StepResult, lm_bridge::errors::LlmError> {
            *self.asked.lock().unwrap() = messages;
            Ok(crate::agent_loop::types::StepResult {
                message: lm_bridge::message::Message::assistant_text(&self.answer),
                usage: lm_bridge::usage::TokenUsage {
                    input_tokens: 1_000,
                    output_tokens: 20,
                    total_tokens: 1_020,
                    ..lm_bridge::usage::TokenUsage::empty()
                },
                finish_reason: Some(lm_bridge::provider::FinishReason::Stop),
                response_id: None,
                stop_reason: None,
            })
        }
    }

    /// A context with an active goal, the conversation for the judge to read,
    /// and `judge` as its model.
    fn judged(judge: Option<std::sync::Arc<Judge>>) -> ExecutableToolContext {
        let ctx = ExecutableToolContext {
            llm: judge.map(|judge| judge as std::sync::Arc<dyn crate::agent_loop::Llm>),
            goal_judge: true,
            ..ctx()
        };
        ctx.goal_manager
            .lock()
            .unwrap()
            .create("Port the parser", Some("its tests pass".to_string()), false)
            .unwrap();
        *ctx.fork_source.lock().unwrap() = Some(crate::agent_loop::types::ForkSource {
            system_prompt: "You are Rusta.".to_string(),
            history: vec![
                lm_bridge::message::Message::user("Port the parser."),
                lm_bridge::message::Message::assistant_text("Done, it all works."),
            ],
        });
        ctx
    }

    fn status(ctx: &ExecutableToolContext) -> Option<GoalStatus> {
        let manager = ctx.goal_manager.lock().unwrap();
        manager.active_goal().map(|goal| goal.status)
    }

    #[test]
    fn verdicts_are_read_from_the_judges_json() {
        assert_eq!(parse_verdict(r#"{"met": true}"#), Verdict::Met);
        assert_eq!(
            parse_verdict(
                "Checked.\n```json\n{\"met\": false, \"missing\": \"no tests ran\"}\n```"
            ),
            Verdict::NotMet("no tests ran".to_string())
        );
        assert_eq!(
            parse_verdict(r#"{"met": false}"#),
            Verdict::NotMet("the judge did not say what".to_string())
        );
        assert!(matches!(
            parse_verdict("it looks done"),
            Verdict::Unknown(_)
        ));
        assert!(matches!(
            parse_verdict(r#"{"done": true}"#),
            Verdict::Unknown(_)
        ));
    }

    /// A claim the judge finds unsupported leaves the goal active, with what
    /// is missing; the claim after the last refusal is taken.
    #[tokio::test]
    async fn the_judge_sends_an_unsupported_claim_back_and_gives_way_in_the_end() {
        let judge = std::sync::Arc::new(Judge {
            answer: r#"{"met": false, "missing": "The tests were never run."}"#.to_string(),
            asked: std::sync::Mutex::default(),
        });
        let ctx = judged(Some(judge.clone()));
        let tool = UpdateGoalTool::new();
        let complete = serde_json::json!({"status": "complete"});
        for _ in 0..MAX_COMPLETION_REFUSALS {
            let result = tool.execute(complete.clone(), &ctx, "tc").await;
            assert!(!result.is_error);
            assert!(
                result.text_content().contains("The tests were never run."),
                "{}",
                result.text_content()
            );
            assert_eq!(status(&ctx), Some(GoalStatus::Active));
        }
        let asked = judge.asked.lock().unwrap().clone();
        assert_eq!(asked[0].text_content(), "You are Rusta.");
        let instruction = asked.last().unwrap().text_content();
        assert!(instruction.contains("Port the parser"), "{instruction}");
        assert!(instruction.contains("its tests pass"), "{instruction}");

        let result = tool.execute(complete, &ctx, "tc").await;
        assert!(
            result.text_content().contains("this claim is taken"),
            "{}",
            result.text_content()
        );
        assert_eq!(status(&ctx), None, "no active goal: it is complete");
    }

    /// A claim the judge finds supported completes the goal; with no judge
    /// to ask, or the judge turned off, the claim is taken.
    #[tokio::test]
    async fn a_supported_claim_completes_and_an_unchecked_one_is_taken() {
        let tool = UpdateGoalTool::new();
        let complete = serde_json::json!({"status": "complete"});
        let met = std::sync::Arc::new(Judge {
            answer: r#"{"met": true}"#.to_string(),
            asked: std::sync::Mutex::default(),
        });
        let ctx = judged(Some(met));
        let result = tool.execute(complete.clone(), &ctx, "tc").await;
        assert!(
            result.text_content().ends_with("updated to complete."),
            "{}",
            result.text_content()
        );
        // The check is a request of the session's, and of the turn's.
        assert_eq!(ctx.usage_ledger.summary().requests, 1);
        assert_eq!(ctx.unreported_usage.lock().unwrap().input_tokens, 1_000);

        let ctx = judged(None);
        let result = tool.execute(complete.clone(), &ctx, "tc").await;
        assert!(
            result.text_content().contains("could not check it"),
            "{}",
            result.text_content()
        );
        assert_eq!(status(&ctx), None);

        let refusing = std::sync::Arc::new(Judge {
            answer: r#"{"met": false, "missing": "x"}"#.to_string(),
            asked: std::sync::Mutex::default(),
        });
        let ctx = ExecutableToolContext {
            goal_judge: false,
            ..judged(Some(refusing))
        };
        tool.execute(complete, &ctx, "tc").await;
        assert_eq!(status(&ctx), None, "the judge is off");
    }
}
