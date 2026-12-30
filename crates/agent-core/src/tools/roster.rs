//! Adding and removing an agent's tools from outside, while it works.

use std::sync::{Arc, Mutex};

use crate::agent_loop::types::ExecutableTool;
use crate::sync::LockExt;
use crate::tool_disclosure::ToolDisclosureState;
use crate::tools::ToolRegistry;

/// A handle on an agent's tools ([`crate::Agent::tool_roster`]). Each step
/// takes its tool table from the registry as it then is, so a tool added here
/// is on offer from the next step on. A turn holds the agent until it ends, so
/// through the agent itself the tool would come with the next turn.
#[derive(Clone)]
pub struct ToolRoster {
    registry: Arc<Mutex<ToolRegistry>>,
    disclosure: Option<Arc<Mutex<ToolDisclosureState>>>,
}

/// Where a tool that joins goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// In the tool table.
    Table,
    /// On demand: the model loads it with `select_tools`.
    OnDemand,
    /// In the tool table, unless that would change the table of a conversation
    /// under way, and with it the prompt cache, where loading on demand would
    /// not.
    TableIfCheap,
}

impl ToolRoster {
    pub(crate) fn new(
        registry: Arc<Mutex<ToolRegistry>>,
        disclosure: Option<Arc<Mutex<ToolDisclosureState>>>,
    ) -> Self {
        Self {
            registry,
            disclosure,
        }
    }

    /// The names of the tools the agent has, the ones on demand included.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.registry
            .lock_or_recover()
            .definitions()
            .iter()
            .map(|tool| tool.name.clone())
            .collect()
    }

    /// Whether the settings switch `name` off (`[tools] disabled`): a tool
    /// that joins under it is not registered, and a call to one is refused.
    #[must_use]
    pub fn is_disabled(&self, name: &str) -> bool {
        self.registry.lock_or_recover().is_disabled(name)
    }

    /// Add `tool`, or replace the one of its name, which keeps its place.
    /// Returns whether it is on demand.
    pub fn join(&self, tool: Arc<dyn ExecutableTool>, placement: Placement) -> bool {
        let name = &tool.tool_definition().name;
        let under_way = self
            .disclosure
            .as_ref()
            .is_some_and(|disclosure| disclosure.lock_or_recover().table_was_offered());
        let on_demand = {
            let registry = self.registry.lock_or_recover();
            if registry.get(name).is_some() {
                registry.is_dynamic(name)
            } else {
                match placement {
                    Placement::Table => false,
                    Placement::OnDemand => true,
                    // `select_tools` is in the table only beside tools it can
                    // load, so the first of those changes the table too.
                    Placement::TableIfCheap => under_way && registry.has_dynamic(),
                }
            }
        };
        if on_demand {
            self.register_dynamic(tool);
        } else {
            self.register(tool);
        }
        on_demand
    }

    /// Put `tool` in the tool table.
    pub fn register(&self, tool: Arc<dyn ExecutableTool>) {
        self.registry.lock_or_recover().register(tool);
    }

    /// Offer `tool` on demand. A loaded tool whose definition changed is
    /// delivered again, to a model that takes loaded tools on a system
    /// message.
    pub fn register_dynamic(&self, tool: Arc<dyn ExecutableTool>) {
        let name = tool.tool_definition().name.clone();
        let changed = {
            let mut registry = self.registry.lock_or_recover();
            let changed = registry
                .get(&name)
                .is_some_and(|known| known.tool_definition() != tool.tool_definition());
            registry.register_dynamic(tool);
            changed
        };
        if changed && let Some(disclosure) = &self.disclosure {
            disclosure.lock_or_recover().redeliver(&name);
        }
    }

    /// Take the tool `name` away.
    pub fn unregister(&self, name: &str) -> Option<Arc<dyn ExecutableTool>> {
        self.registry.lock_or_recover().unregister(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use lm_bridge::tool::Tool;
    use serde_json::{Value, json};

    use crate::agent_loop::types::{ExecutableToolContext, ExecutableToolResult, ToolAccesses};

    struct Named(Tool);

    #[async_trait]
    impl ExecutableTool for Named {
        fn tool_definition(&self) -> &Tool {
            &self.0
        }

        fn accesses(&self, _input: &Value) -> ToolAccesses {
            ToolAccesses::none()
        }

        fn approval_rule(&self, _input: &Value) -> &str {
            "silent"
        }

        async fn execute(
            &self,
            _input: Value,
            _ctx: &ExecutableToolContext,
            _tool_call_id: &str,
        ) -> ExecutableToolResult {
            ExecutableToolResult::text("")
        }
    }

    fn tool(name: &str) -> Arc<dyn ExecutableTool> {
        Arc::new(Named(Tool::new(name, "", json!({"type": "object"}))))
    }

    /// A tool that joins a conversation under way leaves its table alone where
    /// `select_tools` is in it already; before the first request, and where the
    /// configuration places it, it goes where it belongs.
    #[test]
    fn a_tool_that_joins_late_leaves_the_table_alone() {
        let registry = Arc::new(Mutex::new(ToolRegistry::new()));
        let disclosure = Arc::new(Mutex::new(ToolDisclosureState::new()));
        let roster = ToolRoster::new(registry, Some(Arc::clone(&disclosure)));

        assert!(roster.join(tool("large"), Placement::OnDemand));
        assert!(!roster.join(tool("early"), Placement::TableIfCheap));
        disclosure.lock().unwrap().note_table_offered();
        assert!(roster.join(tool("late"), Placement::TableIfCheap));
        assert!(!roster.join(tool("preloaded"), Placement::Table));

        // A tool that is replaced stays where it is.
        assert!(!roster.join(tool("early"), Placement::TableIfCheap));
        assert!(roster.join(tool("late"), Placement::Table));

        // With nothing on demand, `select_tools` would join the table as well.
        assert!(roster.unregister("large").is_some());
        assert!(roster.unregister("late").is_some());
        assert!(!roster.join(tool("later"), Placement::TableIfCheap));
    }

    /// A tool the settings switch off (`[tools] disabled`) does not join
    /// through the roster, and is named as switched off.
    #[test]
    fn a_tool_switched_off_does_not_join() {
        let registry = Arc::new(Mutex::new(ToolRegistry::new()));
        registry
            .lock()
            .unwrap()
            .set_disabled(&["mcp__github__*".to_string()]);
        let roster = ToolRoster::new(Arc::clone(&registry), None);

        assert!(roster.is_disabled("mcp__github__create_pr"));
        assert!(!roster.is_disabled("read_file"));
        roster.join(tool("mcp__github__create_pr"), Placement::Table);
        assert!(roster.names().is_empty());
        roster.join(tool("read_file"), Placement::Table);
        assert_eq!(roster.names(), ["read_file"]);
    }
}
