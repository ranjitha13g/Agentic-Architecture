# Session 6 — Agentic Architecture (EAG V3)

A 4-role agentic system built for Session 6 of the EAG V3 course (The School of AI).  
Roles: **Memory → Perception → Decision → Action** — each a strict boundary with Pydantic v2 contracts.  
All LLM calls go through **LLM Gateway V3**. All tools go through **MCP** (stdio transport).

---

## Architecture

```
User Query
    │
    ▼
┌─────────────┐    keyword search    ┌──────────────────┐
│   Memory    │◄────────────────────►│ state/memory.json│
│  (memory.py)│    LLM classify      └──────────────────┘
└──────┬──────┘
       │ hits (MemoryItem[])
       ▼
┌─────────────┐    Gemini structured  ┌──────────────────┐
│ Perception  │──────────────────────►│  Goal list        │
│(perception.py)  temp=1.0, json_schema  (Observation)   │
└──────┬──────┘                       └──────────────────┘
       │ next unfinished Goal + attached artifact bytes
       ▼
┌─────────────┐    auto_route=decision  ┌──────────────────┐
│  Decision   │────────────────────────►│ answer OR tool   │
│(decision.py)│    tools=mcp_tools      │  (DecisionOutput)│
└──────┬──────┘                         └──────────────────┘
       │ ToolCall
       ▼
┌─────────────┐    MCP stdio            ┌──────────────────┐
│   Action    │────────────────────────►│  mcp_server.py   │
│ (action.py) │    session.call_tool    │  9 tools         │
└─────────────┘                         └──────────────────┘
```

**Safety nets:**
- Artifact handles (`art:…`) blocked from tool arguments
- Sticky-done: completed goals never revert
- Integer `attach_artifact_index` prevents LLM from hallucinating handles
- Tool outputs >4 KB stored as content-addressable artifacts

---

## Prerequisites

| Requirement | Version |
|---|---|
| Python | ≥ 3.11 (tested on 3.14) |
| [uv](https://docs.astral.sh/uv/) | latest |
| Gemini API key | required (Perception is Gemini-pinned) |
| At least one other LLM key | for Decision routing |
| Playwright Chromium | for `fetch_url` tool |

---

## Setup

### 1. Clone / download the project

```
Session6/
├── agent6.py          # Main orchestrator
├── perception.py      # Goal tracking (Gemini, temp=1.0)
├── decision.py        # Next-step chooser (auto_route)
├── action.py          # MCP tool dispatcher
├── memory.py          # Keyword + LLM memory service
├── artifacts.py       # Content-addressable artifact store
├── schemas.py         # Pydantic v2 contracts
├── mcp_server.py      # MCP stdio server (9 tools)
├── pyproject.toml
├── .env.example       ← copy to .env and fill in keys
└── llm_gatewayv3/     # LLM Gateway V3 (subproject)
    └── llm_gatewayV3/
        ├── main.py
        ├── client.py
        └── requirements.txt
```

### 2. Install dependencies

```bash
uv sync
```

> **Windows / Python 3.14 note:** `crawl4ai` requires `lxml` which has no
> pre-built wheel for CPython 3.14. Install it manually after `uv sync`:
> ```bash
> uv pip install lxml --pre
> uv pip install crawl4ai --override lxml_override.txt --prerelease=allow
> # where lxml_override.txt contains:  lxml>=5.3
> uv run playwright install chromium
> ```
> Skip this if you don't need `fetch_url`. The agent falls back to plain
> httpx for URL fetching when crawl4ai is unavailable.

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env — add your API keys (see .env.example for all options)
```

### 4. Install Gateway dependencies

```bash
cd llm_gatewayv3/llm_gatewayV3
pip install -r requirements.txt
```

### 5. Start LLM Gateway V3

```bash
# In a dedicated terminal — keep it running
cd llm_gatewayv3/llm_gatewayV3
python main.py
# Gateway starts on http://localhost:8101
# Dashboard: http://localhost:8101/static/dashboard.html
```

### 6. Run the agent

```bash
# From Session6/ root
uv run python agent6.py "What is the current time in Tokyo?"
```

---

## Target Queries (Assignment)

All four must pass within 2× the expected iteration count.

### Query A — Artifact attach test (~3 iterations)
```bash
uv run python agent6.py "Fetch https://en.wikipedia.org/wiki/Claude_Shannon and tell me his birth date, death date, and three key contributions to information theory."
```

### Query B — Multi-goal with weather (~6 iterations)
```bash
uv run python agent6.py "Find 3 family-friendly things to do in Tokyo this weekend. Check Saturday's weather forecast there and tell me which one is most appropriate."
```

### Query C — Durable memory across runs (~4 + 2 iterations)
```bash
# Run 1: store the fact
uv run python agent6.py "My mom's birthday is 15 May 2026. Remember that and give me a calendar reminder for two weeks before and on the day."

# Run 2: retrieve from memory (no tools needed)
uv run python agent6.py "When is mom's birthday?"
```

### Query D — Multi-source synthesis (~5–7 iterations)
```bash
uv run python agent6.py "Search for 'Python asyncio best practices', read the top 3 results, and give me a short numbered list of the advice they agree on."
```

---

## MCP Tools (mcp_server.py)

| Tool | Description |
|---|---|
| `web_search` | Tavily (primary) + DuckDuckGo fallback, max 5 results |
| `fetch_url` | crawl4ai headless Chromium → clean markdown; httpx fallback |
| `get_time` | Current time in any IANA timezone |
| `currency_convert` | Live FX via frankfurter.dev |
| `read_file` | Read from `./sandbox/` |
| `list_dir` | List `./sandbox/` directory |
| `create_file` | Create file in `./sandbox/` |
| `update_file` | Overwrite file in `./sandbox/` |
| `edit_file` | Find-and-replace in `./sandbox/` |

---

## State Management

| Path | Purpose | Reset |
|---|---|---|
| `state/memory.json` | Persistent memory items (facts, preferences, tool outcomes) | Delete file or set to `[]` |
| `state/artifacts/` | Large tool outputs >4 KB (content-addressable by SHA-256) | Delete directory |
| `sandbox/` | Files created/modified by MCP file tools | Delete contents |
| `usage.json` | Monthly Tavily API call counter | Delete file |

To wipe all state between test runs:
```bash
# PowerShell
Set-Content state\memory.json "[]"
Remove-Item -Recurse -Force state\artifacts -ErrorAction SilentlyContinue
Remove-Item -Force sandbox\* -ErrorAction SilentlyContinue
Remove-Item -Force usage.json -ErrorAction SilentlyContinue
```

---

## Troubleshooting

| Error | Fix |
|---|---|
| `502 Bad Gateway` on first run | Gateway loaded with wrong `.env` — restart it after editing `.env` |
| `No time zone found with key UTC` | `tzdata` not installed: `uv sync` |
| `Connection closed` (MCP) | `mcp_server.py` crashed at import — check for missing packages |
| `lxml` build failure | No CPython 3.14 wheel — see Setup §2 note above |
| Gateway port 8101 in use | Kill stale process: `Get-NetTCPConnection -LocalPort 8101 \| Stop-Process -Id {$_.OwningProcess} -Force` |
