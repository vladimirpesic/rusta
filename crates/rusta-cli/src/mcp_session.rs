//! The session's MCP servers: which ones it has, how their tools reach the
//! agent, and how both follow the config files while the session runs.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use agent_core::tools::roster::{Placement, ToolRoster};
use mcp_client::manager::{McpChanges, McpConnectionManager, McpEvent, McpStatus};
use mcp_client::{McpDefaults, McpServerConfig};
use tokio::sync::Mutex;
use tokio::sync::mpsc::UnboundedReceiver;
use tracing::{info, warn};

use crate::cli::Cli;
use crate::config::Config;
use crate::{devscriptor, endpoints, settings, trust, vision_mcp, zai_mcp};

/// How long an interactive session waits for its servers before it starts
/// without the ones still connecting, unless `startup_wait_ms` says otherwise.
const DEFAULT_STARTUP_WAIT: Duration = Duration::from_secs(2);

/// How often the config files are looked at for a change.
const FOLLOW_INTERVAL: Duration = Duration::from_secs(2);

/// The provider the session's servers are chosen for: the one named, else the
/// default.
pub(crate) fn session_provider(cli: &Cli) -> String {
    cli.provider
        .clone()
        .or_else(|| endpoints::env_non_empty("RUSTA_PROVIDER"))
        .unwrap_or_else(|| "kimi".to_string())
}

/// Complete `config`'s servers: the `[mcp]` settings applied, and the servers
/// Rusta configures itself added — an installed Devscriptor, and Z.AI's for a
/// GLM session.
pub(crate) fn configure_servers(cli: &Cli, config: &mut Config) {
    // The global timeouts come first: the injectors read them, and every
    // configured server that left its own unset is filled from them.
    config.apply_mcp_env_overrides();
    config.apply_mcp_timeout_defaults();

    devscriptor::normalize_server_cwds(&mut config.mcp_servers, &cli.cwd);
    if let Some(command) =
        devscriptor::inject_devscriptor_server(&mut config.mcp_servers, &cli.cwd, &config.mcp)
    {
        info!(
            "[mcp:{}] auto-detected: {command}",
            devscriptor::SERVER_NAME
        );
    }
    // Devscriptor's most-used tools sit in the tool table from the first
    // request, whether Rusta configured the server or the user did; a model
    // that must load a tool first mostly searches with `grep` instead.
    devscriptor::preload_main_tools(&mut config.mcp_servers);

    let provider = session_provider(cli);
    let api_key = cli
        .api_key
        .clone()
        .or_else(|| endpoints::env_non_empty("RUSTA_ZAI_API_KEY"))
        .or_else(|| endpoints::env_non_empty("ZAI_API_KEY"))
        .or_else(|| endpoints::env_non_empty("RUSTA_API_KEY"));
    zai_mcp::inject_zai_mcp_servers(
        &provider,
        cli.billing.unwrap_or_default(),
        api_key.as_deref(),
        cli.region.unwrap_or_default(),
        &mut config.mcp_servers,
        &config.mcp,
    );
    // The GLM models this session may run: the main one and the sub-agent
    // pool's. The Vision MCP server is started only if one of them needs it.
    let session_models = vision_mcp::session_models(cli, &provider, &config.subagent);
    vision_mcp::inject_zai_vision_server(
        &provider,
        cli.billing.unwrap_or_default(),
        api_key.as_deref(),
        cli.region.unwrap_or_default(),
        &session_models,
        &mut config.mcp_servers,
        &config.mcp,
    );
}

/// The session's MCP servers, kept in line with the config files.
pub(crate) struct McpSession {
    manager: McpConnectionManager,
    roster: ToolRoster,
    source: ServerSource,
    followed: Mutex<Followed>,
}

/// Where the servers come from while the session runs.
pub(crate) struct ServerSource {
    /// The files that say so.
    files: Vec<PathBuf>,
    /// Reads them.
    read: Box<ReadServers>,
}

type ReadServers =
    dyn Fn(&mut trust::Gate) -> anyhow::Result<(Vec<McpServerConfig>, McpDefaults)> + Send + Sync;

impl ServerSource {
    /// The config files of `cli`'s run, and what trust is recorded in. The
    /// servers are completed as `config`'s were, whose other settings stay.
    pub(crate) fn config_files(cli: Cli, config: Config) -> Self {
        let configs = settings::config_sources(&cli)
            .into_iter()
            .map(|(_, path)| path);
        Self {
            files: configs.chain(trust::TrustStore::default_path()).collect(),
            read: Box::new(move |gate| {
                let read = settings::read_config(&cli, gate)?;
                let mut config = Config {
                    mcp_servers: read.mcp_servers,
                    mcp: read.mcp,
                    ..config.clone()
                };
                configure_servers(&cli, &mut config);
                Ok((config.mcp_servers, config.mcp))
            }),
        }
    }

    /// No servers, whatever is configured on the machine the tests run on.
    #[cfg(test)]
    pub(crate) fn none() -> Self {
        Self {
            files: Vec::new(),
            read: Box::new(|_| Ok(Default::default())),
        }
    }

    /// The files as they are now.
    fn stamps(&self) -> Vec<Stamp> {
        self.files.iter().map(|path| stamp(path)).collect()
    }
}

/// The servers as last read.
struct Followed {
    gate: trust::Gate,
    /// The files as they were then.
    seen: Vec<Stamp>,
    servers: Vec<McpServerConfig>,
    defaults: McpDefaults,
    /// What the user should know about the last reading: a file that cannot
    /// be read, or settings that wait for trust.
    note: Option<String>,
}

/// What a file is recognized as unchanged by: when it was written, and how
/// long it is. `None` for one that is not there.
type Stamp = Option<(Option<SystemTime>, u64)>;

/// What reading the config files again brought.
pub(crate) struct Reloaded {
    /// The servers now configured, and the `[mcp]` section.
    pub servers: Vec<McpServerConfig>,
    pub defaults: McpDefaults,
    pub changes: McpChanges,
    pub note: Option<String>,
}

impl McpSession {
    /// A session that starts with `servers`, as `source` has them now. Their
    /// tools go to `roster`. `gate` is what the project's settings were
    /// trusted through.
    pub(crate) fn new(
        servers: Vec<McpServerConfig>,
        defaults: McpDefaults,
        source: ServerSource,
        gate: trust::Gate,
        roster: ToolRoster,
    ) -> Self {
        let (manager, events) = McpConnectionManager::new(servers.clone(), defaults);
        tokio::spawn(forward_events(events, roster.clone()));
        let followed = Followed {
            gate: gate.following(),
            seen: source.stamps(),
            servers,
            defaults,
            note: None,
        };
        Self {
            manager,
            roster,
            source,
            followed: Mutex::new(followed),
        }
    }

    pub(crate) fn manager(&self) -> &McpConnectionManager {
        &self.manager
    }

    /// Start every server, and wait for their tools: `wait` long, or, without
    /// one, until each server has connected or failed. Returns the servers
    /// still connecting, whose tools join the session when they are ready.
    pub(crate) async fn start(&self, wait: Option<Duration>) -> Vec<String> {
        self.manager.start_all().await;
        // A server gives up within its own startup timeout; the margin is for
        // listing its tools.
        let wait = match wait {
            Some(wait) => wait,
            None => {
                let servers = &self.followed.lock().await.servers;
                let enabled = servers.iter().filter(|server| !server.disabled);
                let slowest = enabled.map(McpServerConfig::startup_timeout).max();
                slowest.unwrap_or_default() + Duration::from_secs(5)
            }
        };
        let deadline = tokio::time::Instant::now() + wait;
        loop {
            let starting = self.starting().await;
            if starting.is_empty() || tokio::time::Instant::now() >= deadline {
                return starting;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// The servers that are still connecting, or whose tools the agent does
    /// not have yet: a server counts as connected before its tools arrive.
    async fn starting(&self) -> Vec<String> {
        let held = self.roster.names();
        let mut starting = Vec::new();
        for (name, status) in self.manager.statuses().await {
            let ready = match status {
                McpStatus::Pending => false,
                McpStatus::Connected => match self.manager.get(&name) {
                    Some(server) => server
                        .qualified_tool_names()
                        .await
                        .iter()
                        .all(|tool| held.contains(tool)),
                    None => true,
                },
                McpStatus::Failed(_) | McpStatus::Disabled | McpStatus::NeedsAuth => true,
            };
            if !ready {
                starting.push(name);
            }
        }
        starting
    }

    /// Apply what changes in the config files for as long as the process
    /// runs. A change is applied once the files have been still for one look:
    /// an editor may write a file in several steps.
    pub(crate) async fn follow_config(self: Arc<Self>) {
        let mut last = self.followed.lock().await.seen.clone();
        loop {
            tokio::time::sleep(FOLLOW_INTERVAL).await;
            let now = self.source.stamps();
            let settled = now == last;
            last = now;
            if settled && self.followed.lock().await.seen != last {
                let reloaded = self.reload().await;
                if let Some(note) = &reloaded.note {
                    warn!("{note}");
                }
                if !reloaded.changes.is_empty() {
                    info!("MCP servers changed: {}", describe(&reloaded.changes));
                }
            }
        }
    }

    /// Read the config files again and bring the servers in line with them.
    /// Nobody is asked anything: project settings that need trust wait for it.
    pub(crate) async fn reload(&self) -> Reloaded {
        let mut followed = self.followed.lock().await;
        followed.seen = self.source.stamps();
        let mut changes = McpChanges::default();
        followed.note = match (self.source.read)(&mut followed.gate) {
            Ok((servers, defaults)) => {
                changes = self.manager.apply(servers.clone(), defaults).await;
                followed.servers = servers;
                followed.defaults = defaults;
                followed.gate.report().and_then(waiting_for_trust)
            }
            Err(e) => Some(format!(
                "The config cannot be read, so the MCP servers stay as they are: {e:#}"
            )),
        };
        Reloaded {
            servers: followed.servers.clone(),
            defaults: followed.defaults,
            changes,
            note: followed.note.clone(),
        }
    }

    /// What the user should know about the config files as last read.
    pub(crate) async fn note(&self) -> Option<String> {
        self.followed.lock().await.note.clone()
    }

    /// End every connection because Rusta exits.
    pub(crate) async fn shutdown(&self) {
        self.manager.shutdown().await;
    }
}

/// How long the session waits for its servers at startup: as configured, else
/// [`DEFAULT_STARTUP_WAIT`]. `None` waits for all of them, as a headless run
/// does: it answers one prompt, and a tool that comes later is one it never
/// had.
pub(crate) fn startup_wait(defaults: &McpDefaults, headless: bool) -> Option<Duration> {
    match defaults.startup_wait_ms {
        Some(ms) => Some(Duration::from_millis(ms)),
        None if headless => None,
        None => Some(DEFAULT_STARTUP_WAIT),
    }
}

/// `changes` in a line: `added docs; restarted web, db`.
pub(crate) fn describe(changes: &McpChanges) -> String {
    [
        ("added", &changes.added),
        ("restarted", &changes.restarted),
        ("removed", &changes.removed),
    ]
    .into_iter()
    .filter(|(_, names)| !names.is_empty())
    .map(|(what, names)| format!("{what} {}", names.join(", ")))
    .collect::<Vec<_>>()
    .join("; ")
}

/// The note for project settings that wait for trust.
fn waiting_for_trust(report: &trust::Report) -> Option<String> {
    (!report.outcome.applies()).then(|| {
        format!(
            "{} has settings this folder is not trusted for, which are left out. Review and trust \
             them with `rusta trust` in this folder; its MCP servers then start here too.",
            report.path.display()
        )
    })
}

fn stamp(path: &Path) -> Stamp {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.modified().ok(), meta.len()))
}

/// Bring the tools of the servers' `events` to the agent.
async fn forward_events(mut events: UnboundedReceiver<McpEvent>, roster: ToolRoster) {
    while let Some(event) = events.recv().await {
        match event {
            McpEvent::Status {
                server,
                status,
                message,
            } => {
                let msg = message.as_deref().unwrap_or("");
                match status {
                    McpStatus::Connected => info!("[mcp:{server}] connected"),
                    McpStatus::Failed(_) => warn!("[mcp:{server}] failed: {msg}"),
                    McpStatus::NeedsAuth => warn!("[mcp:{server}] needs authentication"),
                    McpStatus::Pending => info!("[mcp:{server}] connecting"),
                    McpStatus::Disabled => info!("[mcp:{server}] disabled"),
                }
            }
            McpEvent::ToolsAdded {
                server,
                tools,
                deferred,
                in_table,
            } => {
                for tool in tools {
                    let name = tool.tool_definition().name.clone();
                    if roster.is_disabled(&name) {
                        info!(
                            "[mcp:{server}] tool {name} is switched off in the settings; not registered"
                        );
                        continue;
                    }
                    let placement = if in_table.contains(&name) {
                        Placement::Table
                    } else if deferred {
                        Placement::OnDemand
                    } else {
                        Placement::TableIfCheap
                    };
                    let on_demand = roster.join(tool, placement);
                    info!("[mcp:{server}] registered tool {name} (on demand: {on_demand})");
                }
            }
            McpEvent::ToolsRemoved { server, tools } => {
                for name in tools {
                    roster.unregister(&name);
                    info!("[mcp:{server}] removed tool {name}");
                }
            }
            McpEvent::AuthRequired { server, tool } => {
                // Always in the tool table: a rejected call tells the model to
                // call it, so it must not first have to be loaded.
                let name = tool.tool_definition().name.clone();
                if roster.is_disabled(&name) {
                    info!(
                        "[mcp:{server}] auth tool {name} is switched off in the settings; not registered"
                    );
                    continue;
                }
                roster.register(tool);
                info!("[mcp:{server}] registered auth tool {name}");
            }
            McpEvent::OAuthUrl { server, url } => {
                println!(
                    "MCP server '{server}' needs authorization. Open this URL in your browser:\n{url}"
                );
            }
        }
    }
}
