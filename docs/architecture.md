# Architecture

Rusta is a Rust workspace of four crates. This page describes how they fit
together, how a turn runs, and the design decisions behind them.

- [Crates](#crates)
- [A turn](#a-turn)
- [The system prompt](#the-system-prompt)
- [Context management](#context-management)
- [Reliability](#reliability)
- [Persistence](#persistence)
- [Design decisions](#design-decisions)

## Crates

```text
crates/
├── lm-bridge/    # Provider abstraction and the Kimi, GLM, DeepSeek and OpenAI-compatible providers
├── agent-core/   # Agent, turn loop, tools, permissions, context, records
├── mcp-client/   # MCP connections, tool adaptation, OAuth
└── rusta-cli/    # The `rusta` binary: CLI, config, front-ends, setup and diagnostics
```

- **`lm-bridge`** normalizes messages, tools and streams across providers. Its
  `generate()` assembler turns a provider's stream into a step, routing parallel
  tool-call deltas to their calls. Each provider owns its wire format: request
  fields, model metadata (from the live `GET /models` catalogue where the vendor
  serves one, cached on disk for a day, with a built-in fallback table), error
  classification, usage extraction and media policy. It also builds every HTTP
  client, with one TLS configuration.
- **`agent-core`** holds the `Agent`: its context memory, the turn loop, the tool
  registry and the 26 built-in tools, the tool scheduler, the permission engine,
  background tasks, sub-agents and profiles, scheduled prompts, goals, user
  hooks, and the JSONL records a session is persisted in.
- **`mcp-client`** connects to MCP servers over stdio or streamable HTTP/SSE,
  keeps them connected and in line with the config, adapts their tools into the
  agent's tool interface (names, schemas, results, argument aliases), and runs
  OAuth sign-ins.
- **`rusta-cli`** is the binary: argument and config handling, workspace trust,
  the endpoint table, the headless, REPL and TUI front-ends, slash commands,
  `init` and `doctor`, Devscriptor discovery, the providers' native web and
  vision clients, and the session store.

## A turn

A prompt starts a turn, and a turn is a loop of model steps:

1. **The request** is built from the conversation, projected into a form the
   provider accepts (see [Context management](#context-management)), and the tool
   table: the tools that can work in this session, in a fixed order.
2. **The response streams**: answer and reasoning text reach the front-end as
   they arrive, and tool calls are assembled from their deltas.
3. **The step is recorded** — text, reasoning and tool calls together — and
   written to disk before the next request, so a process killed mid-turn keeps
   the steps it took, and Preserved Thinking has the reasoning to replay.
4. **The tool calls run.** Each is validated against its schema — arguments
   that do not fit are answered with every mismatch at once, and, for a tool
   the model called without loading it, with its parameters — passed through
   the user's hooks and the permission engine, and scheduled: calls whose
   resource accesses do not conflict (two reads of one file, or edits of
   different files) run concurrently, and results keep the order of the calls.
   Identical calls in one step run once. Every result is bounded before it
   enters the context. Where Devscriptor is connected, each file `write_file`
   and `edit_file` changed is checked by its language server, and the errors
   ride the call's result (see [Tools](tools.md#files)).
5. The loop continues until the model answers without calling a tool, or a
   [stop condition](agents.md#stopped-turns) hands the work back. A language
   server's check still running then is waited for, 15 seconds at most, and
   errors it finds keep the turn going.

Between steps the loop adds what the model should know: steered input from the
TUI, instruction files under directories the tools touched, announcements of
loadable tools, changes to the
files it read or wrote that it did not make (see
[Write safety](permissions.md#write-safety)), the language server's answers for
files it changed that came after their results, and the completion of
background tasks. Each reply's token count teaches Rusta how the model counts
(see [Context management](#context-management)), and the session's
[usage](usage.md#usage-and-cost) is recorded.

## The system prompt

The session's prompt is
[`system_prompt.md`](../crates/rusta-cli/src/system_prompt.md), filled in at
startup and again on `/reload`. It contains:

- **Working rules:** how to communicate, use tools, write code, handle risky
  actions, deliver and verify work, and what compaction keeps.
- **The environment:** the OS, the shell `bash` uses (`sh -c`, which is Git Bash
  on Windows), and the working directory and its listing. Any `--add-dir`
  directories come with their own listings.
- **The project's instruction files,** within `project_context_budget_tokens`
  (default 8,192). A file that does not fit is cut and named in a warning. They
  are collected, in this order, from the user config directory, the working
  directory and its parents, `--add-dir` directories, and
  `--project-context-file`.
- **Session options:** a `--profile`'s prompt as the session's role, and the
  Devscriptor workflow when its server is configured.

The prompt is recorded with the conversation, with a fingerprint of what it was
built from, the folder listings left out. A resume whose prompt would have the
same fingerprint sends the recorded one, byte for byte, so the provider's prompt
cache still holds the conversation (see [Sessions](usage.md#sessions)).

Instruction files deeper in the tree are not loaded up front. When a tool touches
a subdirectory that has its own `AGENTS.md`, `CLAUDE.md` or `.rusta/AGENTS.md`,
and the prompt does not already carry that file, the next request names it in a
reminder. The file tools count, and `bash` through its `cwd`. If the reminder is
compacted away, it comes back until the file has been read. Sub-agents' prompts
carry the session's instruction files, so they too are told only about deeper
ones.

The date is not in the prompt: putting it there would change the prompt daily
and defeat prompt caching. Instead, each agent gets `Today's date is …` in a
reminder at its first prompt, again when the date changes, and again after a
compaction. An agent that holds Devscriptor's tools gets a reminder of where to
start with them at its first prompt, and again after a compaction: the workflow
is in the system prompt, but a model weighs what comes with its task. Reminders
arrive as `<system-reminder>` text, which the prompt tells
the model to follow as the harness's own; web content can never carry one (see
[Web tools](tools.md#web-tools)).

## Context management

**Projection.** Before every request the recorded history is projected into a
list the provider accepts. An assistant message that would serialize to nothing
— empty text, or only reasoning, which a turn interrupted mid-thought leaves
behind — is dropped, since Moonshot and Z.AI reject an empty assistant message
on every resend, which would wedge the session. A tool call left without a
result is answered, and duplicate tool-call ids are made unique.

**Compaction.** When the next request — system prompt, tool table and
conversation — would pass 90 % of the model's context window (or the share
`compaction_threshold` sets, 0.50–0.99), Rusta compacts the
conversation first instead of waiting for the provider to reject the request. A model that keeps part of its window free for output compacts
before the conversation grows into that part: DeepSeek keeps 256K, so it
compacts at 786,432 tokens of its 1M window. The conversation is measured as
the model counts it: Rusta estimates four characters a token, and every reply
reports how many tokens the request held, so Rusta learns the ratio between the
two and scales its estimates by it (a request under 2,000 estimated tokens, or
a ratio outside 0.5–3, teaches nothing; another model starts over). `/context`
shows what the next request holds, part by part, and how far the conversation
is from that point.

- **The model writes a handoff summary.** The request carries the conversation as
  the provider last had it, so its prompt cache serves it, and only one that does
  not fit the window is trimmed, from the oldest end. It asks for the goals,
  standing preferences and constraints in force, decisions made, commands run and
  files changed across the whole conversation (with exact identifiers and error
  lines), which checks a later change left unverified, what is still unknown, and
  the remaining plan in order. `/compact <instruction>` adds a focus hint. A reply
  that calls tools is refused and asked for again; it is never taken for the
  summary.
- **The compacted history** keeps your own messages: the first and the latest
  request whole, each up to an eighth of the window, and of those in between the
  oldest and the most recent that fit whole in 20,000 tokens. It then holds the
  summary, with the live todo list and a pointer to the replaced lines in the
  session's records file attached below it, and after it the latest step as it
  was, with its tool results, when that fits half the window with the rest.
  Unless a request of yours waits for its answer, a reminder to continue the work
  in progress comes last, so the model resumes it rather than reading the summary
  as an answer. `read_file` and `grep` can open the records file and its blob
  directory, although they lie outside the allowed paths.
- **Background tasks still running** are named in a reminder, so that the model
  neither forgets them nor starts them again.
- **The files it was working with come back** after that reminder, as they are
  now, so the model need not read them again: the ones it read or wrote last, up
  to five, each within 10,000 tokens, together within half the room the
  compaction made, half the room left below where compaction starts, and 30,000
  tokens. Files that do not fit are named instead. Only files of up to 256 KiB of
  UTF-8 text, whose text Rusta kept when the agent saw them, can come back.
- **If no summary can be had** after `compaction_max_attempts` model requests
  (default 5; retries and shrinks count), the oldest messages are removed
  instead. The first and the latest message you wrote are always kept, and a
  note records how many messages went and where they can still be read. After
  three compactions in a row without a summary, or one whose request could not be
  made to fit the window, Rusta stops asking the model for one until `/compact`
  gets one or the model changes.
- **Progress is reported:** `[compaction] …` on stderr in headless mode, a line
  in the REPL and the TUI, and `compaction` events (`started`, then
  `summarized`, `evicted` or `unchanged`) with `--stream-json`.

If the provider still reports a context overrun (including Z.AI's `1261`), the
same compaction runs. Tool results are dropped next, and a final protected
eviction follows before the error surfaces. A resumed session replays recorded
summaries, so it starts from the compacted history, not the full transcript.

## Reliability

- **Retries.** A failing model call is retried up to 10 times
  (`max_attempts_per_step`), with exponential backoff from 0.5 s, doubling to a
  32 s cap, plus up to 25 % jitter; a server's `Retry-After` is honoured.
  `--infinite-retry` retries without limit for unattended runs. A context
  overrun, a malformed request, a content-filter refusal or a local
  configuration error is never retried; a content-filter refusal is
  deterministic, so retrying it would only delay the notice.
- **Broken streams.** A stream that dies mid-response — a reset connection, a
  proxy hanging up, the idle timeout firing (`idle_timeout`, 300 s by default),
  or a body that closes without a finish reason — is retried, and the
  front-end marks the partial output as superseded. So is a generation the
  provider says it cut short (DeepSeek's `insufficient_system_resource` and
  `aborted`, Z.AI's `network_error`): nothing it streamed is kept, and no tool
  call in it runs.
- **Reasoning without an answer.** A reply that stopped short with only
  reasoning is a reply cut short, and is retried. One that finished normally is
  kept, and the model is asked once a turn for the answer it did not write; a
  second such reply ends the turn.
- **Cut-off tool calls** — by the output limit or a content filter — are never
  run: a truncated `write_file` can be valid JSON and still be half a file. The
  model is told to re-issue smaller calls, and three cut-off steps in a row end
  the turn. Malformed arguments fail only their own call, not the whole step.

## Persistence

A session is a JSONL records file (`~/.local/share/rusta/records/<id>.jsonl` by
default) with sidecars beside it: the todo list, goals, active skills, the files
the agent has read, scheduled prompts, and each sub-agent's profile and model.
The records are only ever appended to. Besides the messages, a line can mark
where a new conversation begins (a run without `--resume`, `/new`, `/clear`),
record how many turns `/undo` took back, or hold the system prompt the
conversation was sent with. A resume replays the lines after the last mark.
Large tool results are stored once as blobs and referenced from the records.
`records/index.json` lists the sessions. A session is written by one process at a
time, under a lock file beside its records (see [Sessions](usage.md#sessions)).
Tool output spill files live under `<data dir>/rusta/spill/<session>/`, and Kimi
upload ids under `<data dir>/rusta/media-cache/`; both are pruned after seven
days.

## Design decisions

**Each provider's documented contract, exactly.** A request carries only the
fields its endpoint documents and accepts, and nothing it would silently ignore.
Kimi fixes temperature and top-p, so they are never sent; GLM-5.3 and newer
always think, so "off" becomes their lowest effort; DeepSeek's low default
output cap would cut long reasoning, so an explicit cap is always sent. Model
capabilities come from the vendors' live catalogues, so a new model needs no
release, with built-in tables for a machine that has never reached the
endpoint.

**Keep the prompt cache warm.** The system prompt and the tool table are the
cached prefix of every request, so they change only when they must: the date
travels in reminders, tools keep a fixed order, tools loaded on demand arrive on
a system message where the model takes them there, `agent_swarm` stays listed
outside swarm mode, `/reload` replaces tools in place, and a forked sub-agent
repeats its caller's exact prefix. A watch on the providers' cache figures says
when a regression breaks this anyway (see
[Usage and cost](usage.md#usage-and-cost)). When a session sat idle past the
life of its cache, the REPL and the TUI say so before the next prompt goes out,
and `idle_compaction` (experimental) compacts a large conversation just before
its cache ends.

**Progressive tool disclosure.** A large MCP server would crowd the tool table
and every request with definitions the model rarely needs. Its tools are
announced by name and description instead, and loaded with `select_tools` when
needed, except the ones its `preload` keeps in the table. A model reaches for
the tools it holds, so a server's most-used tools are preloaded: Devscriptor's
search tools and its symbol references are there from the first request. Every
tool in the table is sent with every request, so only those are.

**The user's machine is not the model's to run freely.** Every call passes the
permission engine; secrets and history-rewriting git commands ask even in
bypass mode; dangerous shell commands ask outside it; a command runs unasked
outside bypass only when Rusta can tell that it reads and nothing else, inside
the workspace; an answer for the session covers that command or that tool, no
wider; no command, hook or MCP
server sees the variables Rusta reads its keys from; a cloned repository's
config cannot start servers or redirect requests until its folder is trusted,
and cannot declare hooks at all; `fetch` refuses private and metadata
addresses, and an MCP server's sign-in reaches no internal network the server is
not on itself; and web content cannot pose as the harness.

**Writes from a current picture.** `write_file` overwrites only a file the agent
has read and that has not changed since, per agent; `edit_file` needs its text to
match exactly once. Hooks fail open, so a broken script never blocks work, which
is also why they are not a security boundary.

**Bounded delegation.** Sub-agents nest one level by default and inherit the
session's permissions, so delegation never widens what is allowed. The model is
told what a sub-agent costs and when it pays, and K3.1 Pro, which delegates too
readily, to launch one only when asked. A sub-agent that writes while others do
can work in a git worktree of its own and merge its work back, and Rusta can run
a check it must pass, sending it back to fix what fails (see
[Worktrees and checks](agents.md#worktrees-and-checks)).

**One portable binary.** TLS is rustls with `ring` and bundled root
certificates — no OpenSSL, and no C toolchain hazards — and archives are
written with Deflate alone, so Linux builds can target glibc 2.17 with
`cargo-zigbuild` (see [Building](building.md)).
