# agent-harness (MVP)

MVP of `ARCHITECTURE.md` — phases **1** (compose skeleton, ReAct graph, SSE), **2** (Gate 0, Jev router, decision layer),
**3** (arq queues, cancel, dedupe, kill switch, ZFS backup) and **8** (LINE channel, health alerts).

```
nodeReact nginx ──► agent-api ──► Redis (arq queues, run event streams, killswitch/budget)
LINE webhook   ──►     │  gate0 → gate1(stub) → router(Jev→Qwen→rules) → decide() → enqueue
                       ▼
            agent-worker / agent-worker-bg ──► LiteLLM ──► ollama (qwen3.5:9b) | cloud_fast | cloud_strong
                       │                         └─ egress-proxy (squid allowlist) ─► internet
                       └─► Postgres (LangGraph checkpoints, decisions, usage, alerts) ; Phoenix traces
agent-scheduler: cron alert watcher (containers, queue age, budget) → LINE push
```

## Setup

1. `cp .env.example .env` and fill in the secrets (`host/setup.sh` generates random ones), then add:
   - `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`, and set `CLOUD_FAST_MODEL` / `CLOUD_STRONG_MODEL`.
   - `TYPESAFE_API_KEY` for the Jev router. Without it, routing falls back to Qwen and then to rules.
   - `LINE_CHANNEL_SECRET`, `LINE_CHANNEL_ACCESS_TOKEN`, `LINE_OWNER_USER_ID`.
     The 1:1 LINE chat with the agent is off (`line_owner_chat` in policy.yaml); notices go to Telegram.
     To use the bot in LINE groups, turn on "Allow bot to join group chats" in the LINE Official Account settings.
     It answers only messages starting with `!` or `！`, uses web search only and keeps nothing of yours (ARCHITECTURE.md §4b,
     `group_bot` in policy.yaml, shared by all group bots; `group_bot.channels.line` for LINE-only settings).
     Members can set one-off reminders (`!明天9點提醒大家繳房租`, `!提醒列表`, `!取消提醒 1`); they are pushed with
     @All, and each costs one push per group member against the LINE monthly quota.
2. `docker compose up -d --build`
   - `agent-api`, `agent-worker`, `agent-worker-bg`, `agent-scheduler`, `vault-indexer` and `gpu-governor` all run
     the `agent-harness-api` image. After an API code change, recreate all six, not just api/worker
     (`docker compose up -d --build agent-api agent-worker agent-worker-bg agent-scheduler vault-indexer gpu-governor`).
     A stale `vault-indexer` once loaded the embedding model on the CPU for days (old `num_gpu: 0` rule, 2026-11-18).
3. Pull the local model: `docker compose exec ollama ollama pull qwen3.5:9b` (official). Optional uncensored
   alternative (used 2026-12-01 to 12-03): import the Heretic ([darrellbest/Qwen3.5-9B-Heretic-GGUF](https://huggingface.co/darrellbest/Qwen3.5-9B-Heretic-GGUF),
   Q4_K_M + vision mmproj). Download on the host, copy into the container, create the tag. `RENDERER`/`PARSER`
   are required (tool calls, `think`); the sampling parameters match the official tag:
   ```
   H=https://huggingface.co/darrellbest/Qwen3.5-9B-Heretic-GGUF/resolve/main
   curl -LO $H/Qwen3.5-9B-Heretic-Q4_K_M.gguf && curl -LO $H/Qwen3.5-9B-Heretic-mmproj-F16.gguf
   C=$(docker compose ps -q ollama); docker exec $C mkdir -p /root/.ollama/import
   docker cp Qwen3.5-9B-Heretic-Q4_K_M.gguf $C:/root/.ollama/import/ && docker cp Qwen3.5-9B-Heretic-mmproj-F16.gguf $C:/root/.ollama/import/
   docker exec $C sh -c 'cd /root/.ollama/import && printf "FROM ./Qwen3.5-9B-Heretic-Q4_K_M.gguf\nFROM ./Qwen3.5-9B-Heretic-mmproj-F16.gguf\nRENDERER qwen3.5\nPARSER qwen3.5\nPARAMETER temperature 1\nPARAMETER top_k 20\nPARAMETER top_p 0.95\nPARAMETER presence_penalty 1.5\n" > Modelfile && ollama create qwen3.5-heretic:9b -f Modelfile'
   ```
   Heretic (ARA abliteration, KL 0.04) refuses less but answered group chat worse than `qwen3.5:9b`
   (ARCHITECTURE.md §2); switch with `LOCAL_MODEL=ollama_chat/qwen3.5-heretic:9b` and `vision_model`.
4. Backups need root once:
   ```
   sudo zfs create tank/agent-backup && sudo chown hoder:hoder /tank/agent-backup
   sudo zfs allow -u $USER snapshot,create,mount,destroy tank/agent-backup
   sudo cp host/systemd/agent-backup.* /etc/systemd/system/ && sudo systemctl enable --now agent-backup.timer
   sudo cp host/systemd/agent-restore-test.* /etc/systemd/system/ && sudo systemctl enable --now agent-restore-test.timer
   ```
5. Obsidian vault (§10a). Run `host/vault-init.sh` **before** the first `compose up`; the Inbox/ and AI/ bind mounts must exist. Then install the nightly vault commit:
   ```
   sudo cp host/systemd/agent-vault-commit.* /etc/systemd/system/ && sudo systemctl enable --now agent-vault-commit.timer
   ```

## Usage

```bash
T=$(docker compose exec -T agent-api python -m app.tools.mint_token | tail -1)
curl -N -H "Authorization: Bearer $T" -H 'Accept: text/event-stream' -H 'Content-Type: application/json' \
  -X POST localhost:8100/api/agent/threads/t1/runs -d '{"text":"what time is it?"}'
```

**Endpoints**
- `POST /api/agent/threads/{tid}/runs` returns JSON, or SSE when you send `Accept: text/event-stream`.
- `GET /api/agent/runs/{id}/stream?token=` streams events for EventSource and supports `Last-Event-ID`.
- `POST /api/agent/runs/{id}/cancel` cancels a run. Cancelling a run that is waiting for your answer also clears the question.
- `POST /api/agent/runs/{id}/resume {"value": "…"}` answers a clarifying question (an option number, free text, or empty to skip). Only the pending run can be resumed; anything else returns 409.
- `GET /api/agent/threads/{tid}` returns the thread history and `pending` (the open clarifying question, if any).
- `GET /api/agent/threads` lists your chats, newest first, built from the decision log. `line` is your LINE thread.
- `DELETE /api/agent/threads/{tid}` hides a chat from the list until its next message. The history is kept.
- `POST /api/agent/uploads?thread={tid}` (raw file body, `X-Filename: <url-encoded name>`) stores a file and starts extracting it; `GET /api/agent/uploads/{id}` shows its status and summary. Send the ids as `{"text": "...", "attachments": ["<id>"]}` to `/threads/{tid}/runs` (text may be empty). Images, voice, video, PDF/docx/xlsx/pptx/txt; 50 MB on the web, 100 MB on LINE. Runs start in `processing` (SSE `status` with `step`, then one `attachment` event per file). See ARCHITECTURE.md §5.

SSE event types: `decision`, `token`, `reset`, `tool`, `status`, `attachment`, `interrupt`, `done`, `error`, `cancelled`.
- `interrupt` carries `{question, options, round, run_id}`; the run ends in `awaiting_input`.
- `reset` means "discard the streamed text" (a compose retry starts over).
- `done.grounding` = `{verdict, citations, unverified, budget}`.

**Message prefixes**
- Routing overrides: `/local`, `/cloud`, `/code` (coding sandbox, see Coding below). `/research <question>` (web only) searches, reads up to 5 official pages and answers only from them, every fact cited (ARCHITECTURE.md §12d). Secrets and PII are redacted before any cloud call. A chat is PRIVATE (local models only) only when you mark it with the 🔓 button in the web chat (one-way; start a new chat to use cloud models again).
- Owner commands: `/stop cloud|all`, `/resume`, `/status`, `/help`. Any other `/word` replies with the command list.
- `/skip` (web or LINE) skips an open clarifying question; the answer then states its assumptions.
- `/remember <fact>` saves a long-term memory (private if the thread or the fact is private).

**Web tools** (chat/assistant routes; never on PRIVATE threads)
- `web_search` tries Brave (`BRAVE_API_KEY`), Tavily (`TAVILY_API_KEY`), SerpApi/Google (`SERPAPI_API_KEY`) in that order, each until its monthly cap in `search.providers` (900 / 900 / 250 calls per calendar month, Asia/Taipei; counters restart on the 1st), then the local SearXNG service (Yahoo + Wikipedia through the egress allowlist). Errors, timeouts and rate limits also move on to the next provider; quota answers pause that provider for an hour. Providers without a key are skipped; with no key and no `SEARXNG_URL` the tool is not offered. When SearXNG answered, cloud chat reads full pages instead of snippets. Identical searches are answered from a 4 h cache (`search.cache_ttl_s`). Page text is extracted with Trafilatura.
- `fetch_page` can read any public URL through squid port 4751. Private, LAN, docker and metadata IPs are blocked on both ports. Port 4750 still enforces the allowlist.
- Fetched content is wrapped in `<untrusted>` tags, capped at 2 MB download and 8000 chars of text.

**Grounded answering** (§12a, `grounding.enabled` in `config/policy.yaml`; `false` falls back to the ReAct graph)
- Every answer goes through `app/graphs/grounded.py`. `grounding.mode` picks the path.
  - `cite_only` (default) runs four steps:
    - clarify if the request is ambiguous;
    - decide whether a web search is needed;
    - search, then read up to `cite_pages` (2) pages, preferring official and primary domains and never rejected ones;
    - answer with `[n]` citations to the pages actually read.
  - The cited sources are renumbered 1..k and listed at the end. The only check is that URLs and `[n]` come from pages that were read; there is no per-claim checking and no "Unverified" list. Typical turn: 1–5 s.
  - `verify` runs the full §12a claim check: draft, extract claims, quote-check each claim, then an "⚠️ Unverified" block. It is slower (17–30 s) and noisy on the 9B model.
- Ambiguous messages pause the run with a question (an `interrupt` event on the web; numbered options on LINE). Your next message, or `POST /runs/{id}/resume`, continues the same run. Unanswered questions expire after `grounding.pending_ttl_s`.
- Next steps (`grounding.next_steps`, §12d): `cite_only` answers end with 2–3 suggested follow-ups. They appear as buttons on the web and as quick replies on LINE; picking one sends it as your next message. Skipped for chitchat, persona and creative turns, feedback, `local_cpu` and PRIVATE LINE turns. Jev also logs a shadow `research` score in `decisions.router` that does not affect routing yet.
- Per-turn caps: 3 searches, 4 page reads, 90 s of active time, $0.05. Hitting a cap ends the answer with a "Verification limit reached" line.
- On local Qwen, every grounded LLM call runs with thinking off (`think: false`). With thinking on, Qwen spends the whole `max_tokens` on hidden reasoning. `grounding.local_think_tasks` can re-enable it per step, but this measured about 140 s per turn, so it is off.

**Coding** (§9a, phase 5): `/code <task>` (name the repo, e.g. "harness" or "前端", or pick it from the question)
- Copilot CLI works in a throwaway clone inside a sandbox container; the harness then runs the repo's tests itself
  (one automatic retry on failure) and asks for approval with the diff. Approve → one commit on a new **local** branch
  `agent/<slug>-<id>` in the original repo; Reject → discarded; any other reply → Copilot revises. Nothing is pushed.
- Needs `COPILOT_GITHUB_TOKEN` (fine-grained PAT with only "Copilot Requests") in `.env`, then
  `docker compose up -d sandbox-manager`. Repos, test commands and Copilot tool permissions: `config/coding.yaml`.
- Build the sandbox image once (and after Copilot upgrades): `docker compose --profile build build sandbox-image`.
- Clones live in `SANDBOX_ROOT` (`/home/hoder/agent-sandboxes`) and are deleted after apply/reject or 72 h.

**Host controls**
- `host/killswitch.sh off|cloud|all`
- `host/gpu-state.sh` shows the GPU state, override and governor heartbeat. `host/gpu-state.sh FREE|BUSY|GAMING` pins a state; `host/gpu-state.sh auto` hands control back to the governor.
- `host/backup.sh`

**Ports and policy**
- Phoenix UI: http://127.0.0.1:6006. The API is host-only on `127.0.0.1:8100`.
- `config/policy.yaml` and `config/privacy_rules.yaml` hot-reload.
- Test a policy change with: `docker compose exec agent-api python -m app.tools.replay --policy /config/policy.next.yaml --since 14d`

## Knowledge base & memory (phase 10, ARCHITECTURE.md §10)

- **Docs folder:** Markdown/text files under `DOCS_DIR` (default `~/agent-docs`, mounted read-only at `/docs`) are indexed every 5 minutes.
  - A file is PRIVATE when its frontmatter has `privacy: private`, it is under a `private/` folder or a `private_paths` prefix, or it contains a secret.
  - Answers cite these files as `[n] 📄 title — path#heading`.
- **Reranker:** the `reranker` service runs `bge-reranker-v2-m3` on CPU and takes about 4 s per query. If it is down, search falls back to RRF.
- **Memories:**
  - Saved by `/remember`, by the `remember` tool, or by automatic extraction after each turn (local Qwen, on the background queue).
  - Idle threads are summarised into episodes, which expire after 180 days unless pinned.
  - Review them on nodeReact `/Memory`.
- **Endpoints** (all under `/api/agent`, owner token):
  - `GET /memories?namespace=&q=`, `POST /memories`, `PUT /memories/{ns}/{key}` with `{text?, pinned?, privacy?}`, `DELETE /memories/{ns}/{key}`.
  - `GET /kb/documents`, `POST /kb/documents` with `{title, text, private}` (an upload), `DELETE /kb/documents/{id}` (uploads only).
  - `GET /kb/search?q=&rerank=`, `POST /kb/reindex`.

```bash
docker compose exec -T agent-worker-bg python -m app.tools.index_docs          # index now
docker compose exec -T agent-worker-bg python -m app.tools.rag_eval --both -v  # recall@5 / MRR on config/rag_eval.yaml
```

The eval cases in `config/rag_eval.yaml` expect `agent-harness/ARCHITECTURE.md` and `README.md` under the docs folder. Copy them with `mkdir -p ~/agent-docs/agent-harness && cp ARCHITECTURE.md README.md ~/agent-docs/agent-harness/`.

## Obsidian vault (phase 10a, ARCHITECTURE.md §10a)

- **Location:** `VAULT_DIR` (default `/home/hoder/vault`), a git repo with folders `Inbox/ Notes/ Notion/ Projects/ Areas/ Resources/ Archive/ AI/ Attachments/`.
- **Indexing:** the `vault-indexer` service re-indexes a changed note in under a second. It reads tags, aliases, `privacy:` frontmatter and links; embedded PDFs and images are extracted by the media-worker. Answers cite notes as `[[Note#Heading]]`.
- **Agent writes:** the agent writes only to `Inbox/` (`capture_note`, `/note <text>`) and `AI/` (`append_daily_note`, the nightly `AI/Daily/` summary at 23:50). An `edit_note` anywhere else becomes an Inbox item with a diff; approve applies it, but only if the note has not changed since.
- **Excluded folders:** folders listed in `vault.exclude_paths` (`config/policy.yaml`, hot-reloads; default `[Notion]`) stay in the vault, synced and committed, but are never indexed, linked, searched or read by the agent. Remove a folder from the list to start using it.
- **Copilot:** the `harness-memory` MCP server offers `search_notes` and `read_note` (non-private notes only).
- **History:** one git commit per night (00:15, `agent-vault-commit.timer`).

**Phone sync (Syncthing):** open the GUI through an SSH tunnel (`ssh -L 8384:127.0.0.1:8384 <host>`, then http://localhost:8384) and set a GUI password. Then:
1. Add the phone as a device.
2. Share folder id `vault` with it.
3. On the phone, open the synced folder as an Obsidian vault.

To show this machine's device ID:
```bash
docker compose exec syncthing syncthing cli --gui-address=127.0.0.1:8384 \
  --gui-apikey="$(docker compose exec -T syncthing sed -n 's:.*<apikey>\(.*\)</apikey>.*:\1:p' /var/syncthing/config/config.xml | tr -d '\r')" show system | grep myID
```

**Notion import:** in Obsidian desktop, open the Importer plugin, choose Notion, and import into `Notion/`. `Notion/` is in `vault.exclude_paths`, so the raw import is not used until you remove it from that list. Use either the API (an `ntn_…` integration token; databases become `.base` files) or an HTML export zip (Include everything, Create folders for subpages). Then:
```bash
docker compose exec -T agent-api python -m app.tools.vault_tool notion-fix --dry-run   # then without --dry-run; --strip-ids drops Notion ids from file names
docker compose exec -T agent-api python -m app.tools.vault_tool links --folder Notion  # broken-link report, exit 1 if any
docker compose exec -T agent-api python -m app.tools.vault_tool index                 # full rescan now
docker compose exec -T agent-api python -m app.tools.vault_tool daily yesterday       # rebuild a daily note
```

## Copilot SSH sessions ↔ memory (phase 6, ARCHITECTURE.md §9b/§9c)

```bash
host/install-copilot.sh     # hooks in ~/.copilot/hooks + harness-memory MCP in ~/.copilot/mcp-config.json; restart Copilot CLI
docker compose up -d --build
```

- After each agent turn (debounced) and at session end, the host session is summarised by the local model into `coding_episodes` (thread `copilot:<id>`). A nightly job picks up sessions that never sent `sessionEnd`.
- Inside Copilot, the `harness-memory` MCP tools are `recall`, `remember` and `get_thread_summary`. PRIVATE memories are never returned.
- Config: `copilot_ingest` in `config/policy.yaml`; the session folder is `COPILOT_SESSIONS_DIR` in `.env`.

## Todos & Inbox (phase 7, ARCHITECTURE.md §12 L10)

Todos (web `/Todos`, agent, Copilot all share one table; due dates are Asia/Taipei, a bare date = 23:59):

- **Web:** nodeReact `/Todos`: add with a due date, edit, done/reopen, delete.
- **Agent** (assistant route; no delete): "Please add a todo: submit the report by 2026-11-06, then list my open todos." uses `add_todo`/`list_todos`; "mark #3 done" uses `complete_todo`.
- **Copilot (MCP `harness-memory`):** `add_todo(title, due?, notes?)`, `list_todos()` -> `[ ] #1 Buy tea (due 2026-11-02 23:59)`.
- **REST** (JWT from `python -m app.tools.mint_token`):
  `POST /api/agent/todos {"title":"Buy tea","due_at":"2026-11-02"}`, `GET /api/agent/todos?status=open|done|all`,
  `PUT /api/agent/todos/1 {"status":"done"}` (`"due_at":""` clears the date), `DELETE /api/agent/todos/1`.

Inbox (web `/Inbox`, `/api/agent/inbox`): kinds `approval` (code-change approval), `question` (paused background/coding run), `alert`, `memory` (low-priority note for agent/extraction/Copilot/MCP memory writes).
Approve/answer resumes the paused run even days later (the Redis pending marker is re-created if it expired); dismissing an approval rejects it. `POST /inbox/dismiss {"kind":"memory"|"alert"}` clears in bulk. A daily 04:00 cron deletes old items (`inbox:` in `config/policy.yaml`).
Reminders: a todo with a due date gets a reminder 1 h before and 1 h after (Inbox alert; LINE gets a generic line without the title), none Mon-Fri 00:00-07:00 (`todos.reminders` in policy.yaml). Not yet: recurring todos, verify-escalation items (phase 10b).

## nodeReact integration (deployed in /home/hoder/nodeReact)

- `config/nginx-release.conf`: `/api/agent/` and `/line/webhook` proxy to `agent-api:8000` (network `anomopi_default`).
- `src/back/controllers/agent-router.js`: `GET /api/agent-token` mints the HS256 JWT (perm=1 admins only;
  optional `AGENT_NODEREACT_USER` narrows it to one username). Needs `AGENT_JWT_SECRET` and `AGENT_OWNER_ID`
  in nodeReact `.env`, both matching this harness's `.env`.
- `src/front/components/Agent.js` + `src/front/agent.js`: the `/Agent` chat page (threads, streaming, Stop, kill switch). For clarifying questions it shows the question with option buttons, Skip and Cancel, and a typed reply answers it via `/runs/{id}/resume`. It also handles `reset` and shows the source count. The 📎 button uploads files (chips show uploading/ready/error) and sends them with the message.
- Deploy front-end changes:
  1. Build the bundle with `docker run --rm -v $PWD/src:/app/src -v $PWD/public:/app/public -w /app reactnode-server:v1.0 ./node_modules/.bin/webpack --config config/webpack.release.config.cjs`.
  2. Rebuild and restart nginx with `docker compose -f docker-compose.release.yml build nginx && docker compose -f docker-compose.release.yml up -d --no-deps nginx`.
- `src/front/components/Memory.js`: the `/Memory` page. It lists memories by namespace with search, edit (with history), pin, a privacy toggle and delete. Its Knowledge base tab lists documents, tests searches, adds notes and starts a re-index. The backend nav entry also needs `docker compose -f docker-compose.release.yml build reactnode-server && … up -d --no-deps reactnode-server`.
- `integrations/nodereact/` keeps the original reference snippets.

## Tests

```bash
docker compose --profile test build agent-test      # after requirements changes
docker compose run --rm agent-test python -m pytest -q -p no:cacheprovider
```
`agent-test` is the `test` stage of `api/Dockerfile`. It mounts `./api` and runs with no network.
Media-worker tests: `docker compose --profile test build media-test && docker compose run --rm media-test`.

## Verified / notes

**Resolved VERIFY items**
- The edge network is `anomopi_default`.
- The Qwen tag is `qwen3.5:9b` (official; the optional Heretic import in step 3 is `qwen3.5-heretic:9b`). There is no Q6_K tag; override it with `LOCAL_MODEL`.
- The `typesafe-sdk` 0.7.5 API is confirmed.

**Live acceptance checks**
- SSE streaming with tool calls.
- Cancel.
- Thread survives an agent-api restart.
- Squid blocks non-allowlisted domains (403) and agents have no direct egress. The fetch_page port (4751) allows public hosts but returns 403 for private and internal IPs.
- Kill switch overrides `/cloud`.
- The alert watcher records stopped or unhealthy containers.

**Browser** (§12b, `browser` service; read-only)
- Headless Chromium renders a page only when the plain fetch is a JavaScript shell (less than 500 characters of text) or returned 403. This applies to both `fetch_source` and `fetch_page`.
- Each render uses a fresh incognito context. The browser has no host ports and reaches the internet only through squid :4751, so loopback, LAN, internal and metadata URLs get a 403.
- It is configured under `browser:` in `config/policy.yaml`. Measured live: a YouTube channel page took 2.8 s.
- Logging in and interactive browsing are planned as phase 8b-login (§12b).

**Clarify** (§12a): advice, plan and how-to questions now also ask, one per round (up to `clarify.max_rounds` 10), for missing details that would change the answer (goal, level, budget, platform…). Simple factual questions and greetings are answered directly.

**Intent** (§6/§7): Jev also classifies `task_type` (找商品購買 / 知識或建議 / 事實查詢 / 操作教學 / 閒聊) and whether a message corrects the last reply. When the top type is unsure or close to the second (`thresholds.task_confirm_below` / `task_margin`) and shopping is one of them, the bot first asks 「你是想：1. … 2. …」. Answers start with 「我理解為：…」; a correction (「不是，我是說…」) re-classifies the previous + current message and drops the shopping session. Grading or praising earlier answers (「第5題你錯了」「回答得很好」, `thresholds.feedback`) is answered as feedback (「我理解為：對先前回答的回饋…」): no rewrite, search or clarifying question; the model re-checks the answers it means. In the web chat, 👍/👎 under each answer stores a rating (optional reason on 👎). Local thinking is on for `compose` only (`grounding.local_think_tasks`).

**Shopping** (§12c, `tools/shop.py`)
- Requests the Jev router classes as `task_type=shopping` (想買…/預算…; 「推薦…」 alone is usually knowledge/advice) ask one question per round, up to 10, about anything you haven't said: item, budget, use, 1–2 key specs, must-haves, brand, store. Each question has option buttons; Skip searches right away.
- It then recommends 3–5 real PChome, momo or Yahoo listings, with price, store, rating and link rendered by code.
- Follow-ups within 30 min refine the search: 便宜一點 lowers the ceiling, and a named brand changes the ranking. Preferences stated with "以後/always" are saved in Redis `shop:prefs`.
- Unrelated listings are filtered by name relevance. Shopee is not used because it serves a CAPTCHA.
- It is configured under `shopping:` in `config/policy.yaml`. Measured live: about 4 s for the clarify step and 7–9 s for recommendations.

**GPU governor** (§11, `gpu-governor` service)
- Polls NVML, `steam-headless` and Ollama every 2 s, and writes `gpu_state` plus a heartbeat to Redis.
- When GAMING starts, it unloads Ollama models from the GPU. Running local jobs older than 20 s move to cloud (or `local_cpu` when private), and private background jobs are deferred.
- The scheduler resumes deferred jobs every 20 s once the GPU leaves GAMING.
- If the heartbeat goes missing, a LINE alert is sent.

**Not yet tested**
- Cloud providers, Jev, LINE delivery and ZFS backup need credentials or root.

**Known limitation**
- agent-api joins `anomopi_default` so nginx can reach it, which gives agent-api direct egress. The workers, which run the tools, stay internal.

## Google Calendar (phase 7b)

One-time setup on the host: `python3 host/google_auth.py` (reads `GOOGLE_ID`/`GOOGLE_SECRET` from nodeReact's `.env`, asks you to paste the final redirect URL, writes `~/.config/harness/google/calendar.json`, mounted read-only at `/google`). Scope is `calendar.events` only, a separate grant from nodeReact's Drive token. Enable with `calendar.enabled` in `config/policy.yaml`.

The assistant route (local or cloud models) gets `list_events`, `add_event`, `delete_event`. Add and delete never touch Google directly: they create an approval item in the Inbox (plus a content-free LINE push), and the change is made when you press Approve.
