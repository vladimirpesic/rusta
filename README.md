# Rusta

<p align="center">
  <img src="assets/logo.png" alt="Rusta logo" width="200">
</p>

A lean, native Rust coding agent for the terminal, built for **Kimi**,
**GLM** and **DeepSeek** models, with first-class
[Devscriptor](docs/mcp.md#devscriptor) code intelligence over MCP.

- **Native providers** for Kimi (Moonshot AI), GLM (Z.AI), DeepSeek, and any
  OpenAI-compatible endpoint — each request shaped to what its endpoint
  documents, with live model catalogues, Preserved Thinking and prompt-cache
  awareness.
- **Three front-ends:** headless runs for scripts and CI (with a JSON event
  stream), an interactive REPL, and an optional terminal UI.
- **Agentic tooling:** file, shell, web and media tools; background tasks;
  sub-agents and agent swarms, each optionally in a git worktree of its own and
  held to a check command; scheduled prompts; goals, checked against the
  conversation before they count as done; skills; plan mode; hooks.
- **Code intelligence that watches the edits:** with Devscriptor, the language
  server's errors in each file the agent writes come with the write's result,
  and a turn does not end on a file it broke unawares.
- **MCP client** for stdio and HTTP servers, with OAuth and progressive tool
  disclosure: a large server's most-used tools are at hand from the start, and
  the rest load on demand instead of flooding the tool table.
- **Safety by default:** permission modes and rules, guards for dangerous
  commands and secrets, API keys withheld from the environment of every command
  and server it starts, a write guard, and workspace trust for project config.
  Commands that can only read the workspace run without asking.
- **Durable sessions:** JSONL records; resume, with the prompt the conversation
  was sent, so the provider's cache still serves it; fork, export, a git
  worktree of its own (`-w`), and automatic context compaction, measured as the
  model counts tokens, that brings back the files the agent was working with.
  The agent is told of the changes made to its files behind its back.
- **Usage and cost:** `/usage` shows the session's tokens, what the prompt cache
  served, the cost at the provider's published prices, and what the plan's
  windows or the account's balance have left; a cache that keeps missing is
  reported.
- A **single self-contained binary** for Linux, macOS and Windows.

## Install

Download the archive for your platform from the
[latest release](https://github.com/vladimirpesic/rusta/releases/latest): Linux
x64 and ARM64 (glibc 2.17 or newer), macOS on Apple Silicon and Intel (macOS 11
or newer), Windows x64. Each has a `.sha256` beside it. The archive holds a
folder, `rusta-<version>-<target>/`, with `rusta` (`rusta.exe` on Windows) and
the `LICENSE` in it; put `rusta` on your `PATH`:

```bash
sha256sum -c rusta-1.4.0-x86_64-unknown-linux-gnu.tar.gz.sha256   # macOS: shasum -a 256 -c
tar -xzf rusta-1.4.0-x86_64-unknown-linux-gnu.tar.gz
sudo install rusta-1.4.0-x86_64-unknown-linux-gnu/rusta /usr/local/bin/
```

Each archive also has a build provenance attestation: GitHub's signed record that
the release workflow built it from the commit of the release's tag. Check it with
the [GitHub CLI](https://cli.github.com/):

```bash
gh attestation verify rusta-1.4.0-x86_64-unknown-linux-gnu.tar.gz --repo vladimirpesic/rusta
```

The macOS binaries are not signed, so the first launch may need
`xattr -d com.apple.quarantine "$(command -v rusta)"`.

Or build from source with Rust 1.89 or newer:

```bash
git clone https://github.com/vladimirpesic/rusta.git rusta && cd rusta
cargo build --release -p rusta-cli      # target/release/rusta
```

Add `--features tui` for the terminal UI. See [Building](docs/building.md) for
portable release builds and the supported platforms.

## Quick start

```bash
rusta init                              # pick a provider, plan and key; verified and saved
rusta                                   # interactive REPL
rusta -p "Explain this repository"      # one headless prompt
```

Or configure the provider from the environment and skip `init`:

```bash
export KIMI_API_KEY=sk-...              # Kimi Coding Plan, the default provider
rusta -p "List the files in this directory" --yes

export ZAI_API_KEY=...                  # GLM / Z.AI
rusta --provider glm

export DEEPSEEK_API_KEY=sk-...          # DeepSeek
rusta --provider deepseek
```

`rusta doctor` checks the setup: provider, endpoint, key, model, MCP servers and
Devscriptor.

## Providers

| `--provider` | `--billing` | Default model | Base URL |
| --- | --- | --- | --- |
| `kimi` | `subscription` *(default)* | `kimi-for-coding` | `https://api.kimi.com/coding/v1` |
| `kimi` | `api` | `kimi-k3.1-pro` | `https://api.moonshot.ai/v1` |
| `glm` (`zai`) | `subscription` *(default)* | `glm-5.4` | `https://api.z.ai/api/coding/paas/v4` |
| `glm` (`zai`) | `api` | `glm-5.3` | `https://api.z.ai/api/paas/v4` |
| `deepseek` | — | `deepseek-flash` | `https://api.deepseek.com` |
| `openai` | — | `gpt-4o-mini` | `https://api.openai.com/v1` |

A Coding Plan key and a pay-per-token key are not interchangeable, so
`--billing` picks the endpoint that accepts yours; `--region china` selects the
mainland deployments. See [Providers](docs/providers.md) for the models, effort
levels, caching and each vendor's specifics.

## Documentation

| Guide | What it covers |
| --- | --- |
| [Usage](docs/usage.md) | Setup, headless runs and `--stream-json`, the REPL and the TUI, slash commands, sessions, subcommands |
| [Providers](docs/providers.md) | Kimi, GLM, DeepSeek and OpenAI-compatible endpoints: models, effort, thinking, caching |
| [Configuration](docs/configuration.md) | Config files and layering, a complete example, environment variables |
| [Permissions and safety](docs/permissions.md) | Permission modes and rules, dangerous commands, guardrails, plan mode, write safety, workspace trust |
| [Tools](docs/tools.md) | The built-in tools, web and media handling, scheduled prompts, output limits |
| [Sub-agents](docs/agents.md) | Profiles, delegation, forks, agent swarms, the model pool, stopped turns |
| [MCP servers](docs/mcp.md) | Configuring servers, on-demand tools, approvals, OAuth, Devscriptor |
| [Hooks](docs/hooks.md) | Running your own commands on session, turn and tool events |
| [Architecture](docs/architecture.md) | The crates, how a turn runs, context management, and the design decisions |
| [Building](docs/building.md) | Building from source, tests, release builds |
| [Devscriptor MCP guide](docs/devscriptor-mcp-guide.md) | Getting the most out of Devscriptor from any MCP-capable agent |

## Project structure

```text
crates/
├── lm-bridge/    # Provider abstraction and the Kimi, GLM, DeepSeek and OpenAI-compatible providers
├── agent-core/   # Agent, turn loop, tools, permissions, context, records
├── mcp-client/   # MCP connections, tool adaptation, OAuth
└── rusta-cli/    # The `rusta` binary
```

## Development

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for what a pull request passes, and
[SECURITY.md](SECURITY.md) for reporting a vulnerability privately.

## Sponsor

Rusta is free software, funded by the people and companies who use it.
Sponsorship is optional: it pays for maintenance, signed builds, CI and the
benchmark runs, and it changes no license — GPL-3.0-only is the same for
everyone, sponsor or not.

- Monthly tiers from $5, and one-time sponsorships:
  <https://github.com/sponsors/vladimirpesic>
- Tiers, what the money funds and the corporate (invoiced) path:
  <https://devscriptor.com/sponsor/>
- Corporate sponsorship by email: <contact@devscriptor.com>
- Sponsors are listed in [SPONSORS.md](SPONSORS.md), with their permission.

## License

Copyright (C) 2026 Vladimir Pesic

Rusta is free software: you can redistribute it and/or modify it under the terms
of the GNU General Public License, version 3, as published by the Free Software
Foundation (GPL-3.0-only). It is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](LICENSE) for the full text.

Rusta is not affiliated with or endorsed by the Rust Foundation or the Rust
Project.
