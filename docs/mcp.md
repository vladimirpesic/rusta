# MCP servers

Rusta is an MCP client: it connects to servers over child-process stdio or
streamable HTTP/SSE and offers their tools to the model beside its own.
Devscriptor is detected and connected automatically; other servers are listed
in the config.

- [Configuring servers](#configuring-servers)
- [Starting and stopping](#starting-and-stopping)
- [Tool names](#tool-names)
- [On-demand loading](#on-demand-loading)
- [Approvals](#approvals)
- [Results](#results)
- [Authentication](#authentication)
- [Devscriptor](#devscriptor)

## Configuring servers

```toml
[[mcp_servers]]
name = "http-tools"
url = "http://localhost:8000/mcp"

[[mcp_servers]]
name = "backend-tools"
command = "my-mcp-server"
args = ["--stdio"]
cwd = "backend"                      # relative to the session's --cwd
env = { API_TOKEN = "..." }          # only for this server's process
```

| Field | Meaning |
| --- | --- |
| `name` | Unique name; it prefixes the server's tools |
| `command`, `args`, `cwd`, `env` | A server spawned over stdio. On Windows a bare command is resolved through `PATH` × `PATHEXT`, so `npx` finds `npx.cmd`. Without `cwd` the server inherits Rusta's own directory, not the session's. It inherits Rusta's environment without the variables Rusta reads its keys from ([Keys stay with Rusta](permissions.md#keys-stay-with-rusta)); `env` sets variables on top, any of those included |
| `url`, `token` | A server reached over streamable HTTP/SSE, with an optional bearer token |
| `startup_timeout_ms`, `tool_timeout_ms` | This server's budgets, over the `[mcp]` and `RUSTA_MCP_*` defaults (30 s / 60 s built in) |
| `deferred` | Load the tools on demand (`true`) or keep them in the tool table (`false`) |
| `preload` | Tools of a deferred server to keep in the tool table all the same, as the server names them (`["semantic_search"]`); the others load on demand |
| `read_only` | Treat every tool as read-only, though the server does not declare it |
| `disabled` | Skip the server |
| `oauth` | Sign in with OAuth (below) |

Project servers in `.rusta.toml` start only in a trusted folder; see
[Workspace trust](permissions.md#workspace-trust). `/mcp` lists the servers and
their state, and `rusta doctor` checks that each one connects.

## Starting and stopping

An interactive session waits two seconds for its servers and then starts; the
tools of a server that takes longer, such as an `npx` cold start, join when it is
ready, in the middle of a turn too. A headless run waits until every server has
connected or failed. `startup_wait_ms` under `[mcp]` (or
`RUSTA_MCP_STARTUP_WAIT_MS`) sets the wait for both, and `0` does not wait. The
session's start names the servers it does not wait for.

The tools of a server that joins later go where they belong
([On-demand loading](#on-demand-loading)), with one exception: once the
conversation has begun, a small server's tools load on demand if the session has
such tools already. Adding them to the tool table would make the model's
provider process the whole conversation again instead of reading it from the
prompt cache. `deferred = false` puts them in the table all the same.

**Changing the configuration.** Rusta follows the config files while it runs, and
`/reload` reads them at once. A server that is added starts, one whose entry
changed is restarted, and one that is removed or `disabled` stops, with its
tools; the others are left alone. A config that cannot be read changes nothing,
and `/mcp` says so. Settings of a project's `.rusta.toml` that need trust apply
once you have trusted them with `rusta trust`; until then, what was trusted
before stays. The system prompt's guidance on Devscriptor follows with
`/reload`.

**A lost connection** is made again, after one second at first and up to thirty
when it keeps failing. The server's tools stay on offer meanwhile, and a call
waits for the connection; they go when it cannot be made.

**Exit.** A spawned server runs in a process group of its own, so Ctrl+C in the
terminal does not reach it. When Rusta exits it closes the server's input, which
tells the server to end. On Linux and macOS, what still runs after a second, the
processes the server started included, is sent SIGTERM.

**Message size.** One message from a spawned server may be 32 MiB.
`max_stdio_message_bytes` under `[mcp]` (or
`RUSTA_MCP_MAX_STDIO_MESSAGE_BYTES`) sets another limit. A longer message fails
the call it answers and leaves the connection up.

## Tool names

MCP tools are namespaced `mcp__<server>__<tool>`, in the characters every model
API accepts (`[a-zA-Z0-9_-]`, at most 64): any other character becomes `_`, a
longer name is cut and ends with a short stable hash, and two names that would
come out the same are told apart the same way. Calls still reach the server's
own tool name. A server whose name had to change is named in a warning at
startup. Arguments the model names differently from the tool's schema (`path`
for `file_path`, `top_k` for `limit`, …) are mapped onto the schema's own names.

## On-demand loading

A server's tools sit in the tool table like built-ins unless the server is
large. With more than ten tools they are *deferred*: announced by name and the
lead of the description — up to the end of its first sentence or clause, at most
140 characters — and loaded with `select_tools`, which gives the model the whole
definition, when it needs them. That keeps the tool table, and with it the prompt
cache's prefix and every request, small.

- `deferred = true` or `false` on the server entry overrides the size rule.
- `preload` names the tools of a deferred server that sit in the tool table from
  the first request; the rest stay deferred. A model reaches first for the tools
  it holds, and a tool it must load first often goes unused, so a large server's
  most-used tools belong here. A name the server does not list is skipped, and
  `rusta doctor` reports it.
- `default_deferred = true` under `[mcp]` (or `RUSTA_MCP_DEFAULT_DEFERRED`) defers
  every server's tools by default; a server can still opt out with its own
  `deferred = false`, which always wins. A global `false` keeps even large
  servers inline.
- **Where loaded tools go.** Kimi models whose model list marks
  `supports_dynamic_tools` — K3.2 Flash, K3.1 Pro and K3, on the Coding Plan and
  on the platform — take tools mid-conversation: a tool loaded with
  `select_tools` arrives on a system message, and the request's tool list stays
  unchanged. Other models get loaded tools in the tool list itself.
- **Announcements.** Changes to the set of loadable tools are announced in
  `<tools_added>` / `<tools_removed>` messages; when nothing is loadable, that is
  said once. A name that keeps failing selection, and a run of calls that load
  nothing, draw a warning to stop guessing.
- **A tool called before it is loaded** still runs when its arguments fit. A
  model that calls one has not seen its parameters, so when they do not fit, the
  answer gives the tool's parameter schema beside the mismatches, and the next
  call can fit it.

## Approvals

A tool its server declares read-only (MCP's `readOnlyHint`), or whose server
entry sets `read_only = true`, runs without asking, as `read_file` and `grep` do,
within the same path limits. One the server declares as changing something is
asked about as a write, or as a command when it runs one. For a tool the server
says nothing about, Rusta goes by its name and description: searches and fetches
run without asking, anything else asks. The read-only tools are also the ones the
`explore` and `plan` sub-agents get.

## Results

Results keep everything the server sent:

- text blocks are joined by newlines, and `structuredContent` is added unless a
  text block already carries the same JSON;
- images, such as a browser screenshot, reach vision models the way `read_media`
  sends a file, with the original saved to the spill directory;
- resource links become `[resource: <name> <uri>]`;
- audio and binary resources are saved there and named in the result.

A server that says its tools changed (`notifications/tools/list_changed`) is
listed again at once: new tools are added and announced, dropped ones are
reported removed, and a tool whose definition or annotations changed is
replaced. When the model has loaded that tool and takes loaded tools on a system
message, the new definition is sent again. A server that answers a call with
"method not found" is listed again the same way.

A server whose connection drops is reconnected, and the next call waits for that.
A call under way when it drops may have done its work already, so Rusta repeats
it only for a tool the server declares read-only or idempotent (`readOnlyHint`,
`idempotentHint`), or one of a `read_only` server. For any other tool, the model
is told that the outcome is not known and to check before calling again.

## Authentication

```toml
[[mcp_servers]]
name = "hosted-tools"
url = "https://mcp.example.com/mcp"

[mcp_servers.oauth]
client_id = "my-client"
scopes = "tools:read"
# auth_url, token_url, client_secret and redirect_port are optional.
```

When a server with `[mcp_servers.oauth]` rejects the connection, Rusta runs a
PKCE sign-in in the browser. `auth_url` and `token_url` are discovered when not
configured (RFC 9728, then RFC 8414 or OpenID discovery), and `offline_access`
is requested when the authorization server offers it, so the grant includes a
refresh token. The grant is saved under `<config dir>/rusta/credentials/mcp/`.
It is refreshed two minutes before it expires, and again when the server rejects
it. The browser returns to a listener on `127.0.0.1:<redirect_port>` (8765 by
default); servers that share a port sign in one after another.

Discovered endpoints are the server's word, so the requests they lead to are
checked. An origin other than the server's own must resolve to public
addresses, or to internal ones of the kind the server's own host resolves to: a
server on `localhost` may name an authorization server on `localhost`, and a
server on a private network one on a private network. Anything else is refused
before a connection is made, every redirect is checked the same way, and the
connection goes only to the checked addresses. Metadata and token responses are
read up to 1 MiB. Endpoints you configure yourself are not restricted.

When a tool call is refused with 401 mid-session, Rusta first refreshes and
retries the call. If that is not possible, it forgets the rejected token, marks
the server as needing authorization, and restarts the sign-in (or, without
OAuth, offers `mcp__<server>__authenticate`). The model is told to retry once
that is done.

## Devscriptor

[Devscriptor](https://devscriptor.com) is a code-intelligence MCP server: search
and analysis over a persistent index of the codebase, LSP-backed navigation, and
a durable Context Graph. Rusta detects an installed Devscriptor and registers it
as the `devscriptor` server with no configuration. Its guidance for the model
needs **Devscriptor 1.0.0 or newer**, which keeps its index current by itself:
it watches the workspace and re-checks the files behind every answer, and its
LSP results carry a 1-based `cite` (`path:line:col`) for the model to quote.

Discovery order:

1. `$DEVSCRIPTOR_BIN` — an explicit path to the `devscriptor` executable;
2. `$PATH`;
3. the platform install directories:
   - Linux / macOS: `/usr/local/bin`, `/usr/bin`, `/opt/homebrew/bin`,
     `~/.local/bin`, `~/bin`, `~/.devscriptor/bin`;
   - Windows: `devscriptor` and `Programs\devscriptor` under each of
     `%LOCALAPPDATA%`, `%ProgramFiles%` and `%ProgramW6432%`, then
     `%USERPROFILE%\.devscriptor\bin`.

The server is started as `devscriptor mcp` with a 60 s startup timeout and a
180 s per-tool timeout, unless the global `[mcp]` timeouts say otherwise. It is
spawned **in the session's `--cwd`** and handed an explicit absolute
`--database`, so the index it opens and the paths it resolves belong to the
workspace rather than to wherever Rusta was launched from. If the workspace has
no `devscriptor.db`, an existing index further up the same repository is used,
so a session inside a monorepo package reads the repository-wide index instead
of creating an empty one. `$DEVSCRIPTOR_DB` overrides the choice. An explicit
`[[mcp_servers]]` entry named `devscriptor` always wins over auto-detection.

Devscriptor has 76 tools, so they are deferred, but its six most-used ones are
preloaded: `semantic_search`, `search_functions`, `search_classes`,
`get_file_context`, `get_entity_details` and `get_references`. The model
therefore holds what it needs to find code from its first request, and loads the
rest — relationships, the other language-server tools, analyses, the Context
Graph, refactoring — with `select_tools`. A model that had to load every
Devscriptor tool first mostly searched with `grep` and read files instead. The
table is sent with every request, so it holds no more than these. The preloaded
tools apply to an entry you configure yourself too, unless it sets its own
`preload`; `preload = []` loads every tool on demand.

When Devscriptor is connected, the system prompt carries its workflow: find code
with it before `grep` or reading files, navigate with it, quote the language
servers' positions as given, record durable notes in the Context Graph, and
handle its failures by the errors it actually returns. It tells the model which
tools it already holds. It does not send the model to check the index or the
notes before every task: Devscriptor 1.0.7 and newer say in an answer when the
workspace is not indexed (`notice`) and which notes match a search
(`context_notes`), and the model acts on that only when it is said. The first
prompt of every conversation that has the tools, a sub-agent's included, comes
with a short reminder to find code with Devscriptor first, naming the search and
navigation tools to start with; it comes again after a compaction. A model
weighs what comes with its task over a long system prompt. Given eight coding
tasks each, three models called Devscriptor in 5 of their 24 runs when every
Devscriptor tool was on demand and the workflow was in the system prompt alone,
and in 19 with the main tools preloaded and the reminder. The guidance comes in
a full form and a read-only form, for sub-agents that get only its read-only
tools. [devscriptor-mcp-guide.md](devscriptor-mcp-guide.md) explains how to get
the most out of Devscriptor from any MCP-capable agent.

Each file `write_file` or `edit_file` changes is checked with Devscriptor's
`get_diagnostics`, and the errors the change brought come with the call's
result, those the file had before it only counted (see [Tools](tools.md#files));
`diagnostics_after_edit = false` turns that off. With
Devscriptor 1.1.0 or newer, a Rust file's check includes what rust-analyzer's
`cargo check` finds, type errors among them; an older Devscriptor reports the
language server's own analysis alone. Devscriptor 1.2.0 and newer leave
rust-analyzer's own analysis out, syntax errors apart, when the toolchain has no
`rust-src`, without which it reports valid code wrong.
