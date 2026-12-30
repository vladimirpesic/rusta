use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Status of a single todo item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TodoStatus {
    Pending,
    Done,
}

/// A single task in the todo list.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TodoItem {
    pub id: u64,
    pub description: String,
    pub status: TodoStatus,
}

/// Shared todo list for a single agent session.
#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct TodoList {
    items: Vec<TodoItem>,
    next_id: u64,
    #[serde(skip)]
    persist_path: Option<PathBuf>,
}

impl TodoList {
    /// Create an empty todo list.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Wrap the list in an `Arc<Mutex<_>>` for sharing across tool calls.
    #[must_use]
    pub fn shared() -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self::new()))
    }

    /// Set the path used to persist the todo list.
    pub fn set_persist_path(&mut self, path: impl Into<PathBuf>) {
        self.persist_path = Some(path.into());
    }

    /// Add a new item and return its ID.
    pub fn add(&mut self, description: impl Into<String>) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.items.push(TodoItem {
            id,
            description: description.into(),
            status: TodoStatus::Pending,
        });
        let _ = self.persist();
        id
    }

    /// Mark an item as done. Returns `true` if the ID existed.
    pub fn mark_done(&mut self, id: u64) -> bool {
        if let Some(item) = self.items.iter_mut().find(|i| i.id == id) {
            item.status = TodoStatus::Done;
            let _ = self.persist();
            true
        } else {
            false
        }
    }

    /// Return all items.
    #[must_use]
    pub fn list(&self) -> &[TodoItem] {
        &self.items
    }

    /// Remove all items.
    pub fn clear(&mut self) {
        self.items.clear();
        self.next_id = 0;
        let _ = self.persist();
    }

    /// Whether the list has no pending items.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Format the list as human-readable text.
    #[must_use]
    pub fn format(&self) -> String {
        if self.items.is_empty() {
            return "No todos.".to_string();
        }
        self.items
            .iter()
            .map(|i| {
                let marker = match i.status {
                    TodoStatus::Pending => "[ ]",
                    TodoStatus::Done => "[x]",
                };
                format!("{marker} {}: {}", i.id, i.description)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Persist the todo list to the configured sidecar path, if any.
    pub fn persist(&self) -> Result<(), crate::errors::AgentError> {
        let Some(path) = &self.persist_path else {
            return Ok(());
        };
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| crate::errors::AgentError::Config(e.to_string()))?;
        crate::private_fs::write(path, json)
            .map_err(|e| crate::errors::AgentError::Config(e.to_string()))
    }

    /// Load the todo list from a sidecar file, and persist later changes to
    /// it.
    ///
    /// A missing file is a session with no todos yet: the list starts empty
    /// and creates the file at its first change.
    pub fn load(path: &Path) -> Result<Self, crate::errors::AgentError> {
        let mut list = if path.exists() {
            let content = std::fs::read_to_string(path)
                .map_err(|e| crate::errors::AgentError::Config(e.to_string()))?;
            serde_json::from_str(&content)
                .map_err(|e| crate::errors::AgentError::Config(e.to_string()))?
        } else {
            Self::new()
        };
        list.persist_path = Some(path.to_path_buf());
        Ok(list)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_and_list() {
        let mut list = TodoList::new();
        let id = list.add("write tests");
        assert_eq!(list.list().len(), 1);
        assert_eq!(list.list()[0].id, id);
        assert!(matches!(list.list()[0].status, TodoStatus::Pending));
    }

    #[test]
    fn test_mark_done() {
        let mut list = TodoList::new();
        let id = list.add("write tests");
        assert!(list.mark_done(id));
        assert!(matches!(list.list()[0].status, TodoStatus::Done));
        assert!(!list.mark_done(999));
    }

    #[test]
    fn test_clear() {
        let mut list = TodoList::new();
        list.add("a");
        list.add("b");
        list.clear();
        assert!(list.is_empty());
    }

    #[test]
    fn test_format() {
        let mut list = TodoList::new();
        list.add("task one");
        let id2 = list.add("task two");
        list.mark_done(id2);
        let text = list.format();
        assert!(text.contains("[ ] 0: task one"));
        assert!(text.contains("[x] 1: task two"));
    }

    #[test]
    fn test_persist_and_load() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("todos.json");

        {
            let mut list = TodoList::new();
            list.set_persist_path(&path);
            list.add("persist me");
            list.mark_done(0);
        }

        let loaded = TodoList::load(&path).unwrap();
        assert_eq!(loaded.list().len(), 1);
        assert!(matches!(loaded.list()[0].status, TodoStatus::Done));
    }

    /// A sidecar that does not exist yet loads empty, and the first change
    /// creates it.
    #[test]
    fn a_missing_sidecar_is_created_at_the_first_change() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("todos.json");

        let mut list = TodoList::load(&path).unwrap();
        assert!(list.is_empty());
        list.add("persist me");

        let loaded = TodoList::load(&path).unwrap();
        assert_eq!(loaded.list().len(), 1);
        assert_eq!(loaded.list()[0].description, "persist me");
    }
}
