# The web console

Project Elysium serves a chat-first 3-view web shell at the server's address: **Chat** (`/`), **Console** (`/console`; `/console/` issues a `308` redirect), and **Requests** (`/api-monitor`; `/api-monitor/` issues a `308` redirect). The live telemetry charts and tabs on `/console` are described in [the stats page](running.md#the-stats-page); this page covers the top bar, the Precision & Purity pill, the Connect popover, the Chat landing view, the console assistant, the 2-tab Settings modal, Benchmark, the purity-stamped Share card, pricing and totals, and the Requests page. With `--web-port`, the web shell answers on the page's own port, not the API's ([its own port](running.md#the-page-on-its-own-port---web-port)).

## The top bar

From the left: the Project Elysium wordmark and build version, the three view links (**Chat**, **Console**, and **Requests** with a count of running requests), the interactive **Precision & Purity pill**, the **model control**, the **Connect** button, then the tools: Chat drawer toggle (on Console/Requests), Share, the cogwheel (Settings), and the `...` menu.

- **The Precision & Purity pill** displays co-resident runtime purity aggregated across all loaded, swapping, and pooled models (`serve/purity.py`, `serve/router_status.py`). Exact pill labels:
  - `Lossless · Ozaki-S3` — `INFO purity=certified` with zero active lossy flags (native FP16 KV on `qwen35`/`qwen35moe`).
  - `Fast · Lossy FP4` — `--lossy-fp4-prefill` is the sole active lossy flag.
  - `LOSSY: <flags>` — one or more other lossy flags are active.
  - `Exact Defaults · Unverified Arch` — `INFO purity=unverified-upstream` with zero active lossy flags.
  - `LOSSY KV` — `INFO purity=lossy-kv` (quantized KV cache on `qwen35`/`qwen35moe`).
  - `Loading` — engine is starting, loading, or swapping models.
  - `UNVERIFIED PURITY` — fail-closed fallback when engine purity metadata has not been reported.
  - Clicking the pill opens a precision switcher popover. On supported architectures (the `6` `--lossy-fp4-prefill` models in `data/flags.toml`, when `--diag-w4a16-prefill` is not active), toggling between **Lossless · Ozaki-S3** and **Fast · Lossy FP4** posts to the local-only `POST /api/precision` endpoint. Switching to the already-active mode is an idempotent no-op with zero KV cache wipe; switching while a request is running or queued returns `409` (`model_busy`).
- **The model control** names the active model with its state as the colour of its outline; its menu lists every configured model with power (load/unload) and sleep icons ([start-up](running.md#start-up)), plus a **"Discovered on This PC"** section populated from read-only local discovery (`GET /api/discovered`, loaded via `POST /api/models/load-discovered`) showing size, fit tag (`VRAM`, `VRAM+RAM`, `3-Tier NVMe`), and format (`direct-hf` or `basalt`). Each configured row shows context, GPUs, and image/video icons, with KV type and slots in its tooltip; click a name to copy it. Unload and Sleep are disabled while a model has a request running or queued. With several models loaded, the control counts them.
- **The Connect button** opens the 1-click **Connect** popover (`serve/web/connect.js`) with tabs for **Claude Code**, **Codex**, **OpenAI / curl**, and **OpenCode**. It generates copyable commands and config snippets relative to the browser's current origin/subpath (reverse-proxy and trailing-slash safe), never interpolates raw `--api-key` secrets into the DOM or generated snippets, and includes a live **Verify** button that runs a protocol-native streaming probe (disabling thinking where supported and surfacing mid-stream SSE errors).
- **The cogwheel** opens the 2-tab [Settings modal](#the-config-editor). A yellow restart arrow beside it indicates the config file on disk differs from what the server started with; it clears after restart or when the file is reverted.
- **`...`:** the server's address (with copy button) and the language switcher across all `10` console locales. Changing language updates every UI label without altering what the model reads.
- **The API key:** a server started with `api-key` shows a lock screen until the key is entered; the console keeps it for the browser tab and sends it in the `Authorization` header, never in the URL.

The footer displays the running token and request totals (below).

## The chat

**Chat** (`/`) is the default full-view landing page (and also opens as a slide-over drawer from Console or Requests via the Chat toolbar button). It runs one conversation streamed from `POST /v1/chat/completions`. Enter sends, Shift+Enter starts a new line, Stop cancels a reply, `+` starts a new chat, and Escape closes the drawer on non-Chat views. The conversation and both toggles persist for the browser tab.

- **Idle discovery cards:** when the server starts with zero models loaded (for example via zero-arg `basalt serve --open`), Chat displays **"Discovered on This PC"** cards with `Direct-HF` / `.basalt` badges, architecture, size, and hardware fit tags (`VRAM`, `VRAM+RAM`, `3-Tier NVMe`), each with a **Load & Chat** action.
- **Loaded empty state:** once a model is loaded, Chat offers quick-start prompts and a direct shortcut to the **Connect** popover.
- **Thinking on or off:** sends `enable_thinking` to the chat template; off also sends `reasoning_effort: "none"`. A reply's thinking folds into a Thinking row above the answer.
- **Assistant on or off:** the built-in read-only inspection assistant (below). Off, a request carries no system message and no tools, only the conversation's user and assistant text.
- **The context meter:** `~used / context`, a rough estimate from the characters of the conversation, the draft, and (with the assistant on) its prompt and tools.
- **Several models loaded:** the header is a menu of them. Chat talks to the selected model while it stays loaded, else the first loaded awake model; an asleep model wakes for the request, and a model parked in RAM is not offered.
- Each reply ends with its token count, decode rate, and time to first token.

## The Console Assistant

The web console includes an optional built-in assistant that queries the running server and searches `docs/` before answering. It runs on the loaded model itself and exposes four read-only/proposal tools (none of which writes files directly):

- **`live_state`:** the server as the console sees it now. The version and commit; each GPU with its VRAM used and how much of it is experts and KV cache; every configured model with its status (loaded, asleep, parked in RAM, unloaded, failed), its cards, context, slots and own decode rate; the model the chat talks to; the shown model's context and slots, recent and best decode and prefill, the last prompt and its cache hit, and where the last request's expert lookups were served (VRAM, a peer card, CPU and RAM, the SSD); the last Benchmark run in this tab; and the `--config` file as written and the command line, with the value of every secret hidden (`GET /api/salty/config`), the machine's cards, in use or not, and the model files beside yours that the config does not use.
- **`search_docs`:** the best-matching sections of `docs/` for a query, each with a short snippet (`GET /api/docs/search?q=`). A section needs one of the words; one that matches more of them, or matches in its heading or file name, ranks first.
- **`read_doc`:** one page, or the section under one heading (`GET /api/docs/read?path=&section=`); a long one is cut.
- **`suggest_config`:** a change to one block of the config file, a model entry, `engine` or `server`, shown to you as a card ([below](#changing-the-config)).

The assistant prompt checks `live_state` before answering about the server, its model, or its speed, and searches `docs/` before explaining a feature or suggesting a setting. Config changes appear as a proposal card rather than raw JSON.

It cannot apply a change, load or unload a model, read the console log, or inspect other requests' text.

It gets a fixed number of rounds of tool calls per question, and calls several tools in a round when possible. Tool calls fold into a Worked row above the answer, each expandable to inspect arguments and results.

With the assistant enabled, the header shows the added prompt/tool token count. It requires the `docs/` folder beside `serve/`; without it, the toggle is disabled.

### Changing the config

Ask for a change ("use both cards", "give Mistral more context") and the answer ends with a card, one per block: the settings that change, old and new, and Apply. Its tooltip names the model, or the `engine` or `server` block, it is for. Apply opens the change in the [Settings modal](#the-config-editor) (**Raw Config** tab), marked in its place in the file, and nothing is written until you press Save there.

- **What Save does:** the server makes the edit in the file itself, so comments, order and formatting stay, after the checks a start makes. If the file changed since the card was drawn, the card and the editor show the change against the new file and wait for another press.
- **When it takes effect:** at the server's next start. The file is read at start only; unloading, loading, sleeping or waking a model keeps the settings the server started with. A flag on the command line wins over the file, and the card says so.
- **Going back:** the file from before is kept beside it as `basalt_config.prev.json` (the config's name with `.prev.json`), with the same permissions. Several changes in a row keep the version from before the first of them, and an edit you make by hand in between is what the next change keeps. If the server does not start with a change, put that file back.
- **What can change:** every setting of a model or of `engine`, the models themselves (add one, from the model files beside yours or a path you give; rename, move to another file, remove) and the ordinary `server` settings. A value has to be of the setting's kind, a card has to be one the machine has, and a wrong name is answered with the closest real one.
- **What the assistant can't change:** who may use the server (API keys, hosts, CORS, image access), programs, files that get written over, and debug or diagnostic flags: the flags marked `by_hand` in `data/flags.toml`. An API key's value is hidden too.
- **Who can apply a change:** the server's own page only. With an [API key](configuration/index.md#server), whoever has the key. **Without one, everybody on the same private network can change these settings**, from a browser that opens the server by its address or a name it answers to. From a public address or through a reverse proxy the card shows the lines to paste instead. A proxy, a port forward or a container network that hides the real client makes a visitor from the internet look like one of the network: give a server that is reachable from outside an API key.
- **No config file, or one the server cannot write:** the card shows what to add to the command line or the file.

The page calls `POST /api/salty/propose` (`target`, `changes` or `remove`; writes nothing) and `POST /api/salty/save` (the same and the `revision` the proposal named; 409 when the file is another one by now).

## The config editor

The cogwheel in the top bar opens the 2-tab Settings modal:

- **Quick Controls:** exposes a live **Precision** toggle (`Lossless · Ozaki-S3` vs. `Fast · Lossy FP4` via `POST /api/precision`, usable even when the server was launched without a `--config` file), plus guided controls for context length, KV format, and GPU selection / split settings that validate and merge non-destructively into `basalt_config.json` through `POST /api/config/check` and `POST /api/config/merge`.
- **Raw Config:** opens the server's `--config` JSONC file directly as text. A change is marked where it is made: the new line with a `+`, the old one dim above it. Save writes the file, and the line beside it says how things stand. X, Escape, or a click outside closes the modal, prompting first when there is an unsaved edit.
- **Checks while you type:** the ones a start makes, each with its line, and the closest real name for an unknown key. Key names complete as you type them. Save is disabled while something is wrong.
- **Proposed changes:** Apply on an assistant card opens **Raw Config** with the proposed lines marked, keeping the assistant chat open beside it on `/console` when the window has room for both. Save writes them. Closing leaves the file untouched and keeps the card in chat. With an unsaved edit in the editor, the change is merged onto it, and Save writes both.
- **The file changed meanwhile:** an unsaved edit is merged onto the new file. Where both changed the same lines, you pick which to keep. A save never overwrites a file you have not seen.
- **Saving:** the file from before is kept as `basalt_config.prev.json`, by the same rule as [above](#changing-the-config), and the server uses the new one at its next start.
- **Who can edit:** whoever can apply assistant proposals. Flags marked `by_hand` in `data/flags.toml` change only in a browser on the server's own machine: who may use the server, programs, files that get written over, debug and diagnostic flags. A browser that may not edit sees the settings without comments. A value that may be a secret shows as dots, and a save keeps it.
- **On a phone** the editor shows the file and applies proposed changes; typing needs a wider screen.

The page calls `POST /api/config/read`, `check`, `merge` and `save`, all only from the server's own page.

## Benchmark

Share, then Benchmark, measures the loaded model's decode and prefill speed: fixed prompts, run once, with thinking off.

| Fixture | Prompt | Output |
| --- | --- | --- |
| Conversation | a technical explanation | decode rate, sampled |
| Structured JSON | a long JSON array | decode rate, greedy |
| Prose | an essay | decode rate, sampled |
| Prefill | a long fixed prompt and one question | the prompt read rate; the reply is a few tokens |

The order is fixed: the drafter's proposal width carries over from one request to the next, so a single fixture or another order does not compare. The prefill prompt starts with a fresh nonce, so the prompt cache never serves it. The run needs an idle server. A generation row reports decode tokens a second and, with a drafter, the acceptance and the tokens per verify pass; rates come from the server's `timings`, else from the wall clock, and the panel says so.

It is one pass, a quick look at this machine. For reproducible benchmark rows, use `bin/basalt-bench` ([Benchmarks](elysium/benchmarks.md)). The result stays with the tab (alongside the conservative worst-case purity observed during the run) and is included in `live_state`.

## Share card

Share in the top bar draws a share card, a PNG to post, over the Project Elysium obsidian/prism terrain, of two kinds:

- **Best this session:** the best decode and best prefill since the server started, with the model, cards, CPU, engine build, and a fail-closed purity pill stamped onto the card. It needs a loaded model with a measured speed.
- **Bench:** the Benchmark's results with the conservative worst-case purity observed during that benchmark run, plus Run again.

Copy image needs HTTPS or `localhost`; Download works anywhere. The card is always in English, whatever the console's language.

## Pricing and totals

The footer counts the work done: requests, prompt tokens and output tokens, and with prices set, what an API would have charged for it. Its tooltip splits the prompt tokens into new and reused (from cache) and gives the time spent reading and generating. A click opens Pricing and totals: type the API prices to compare against, in US dollars per million tokens (input, output, and optionally cache write and cache hit), and the dialog shows the dollar figure as you type. Save keeps them.

The figure is new prompt tokens at the cache-write price, reused ones at the cache-hit price and output tokens at the output price; an empty cache price charges like input, as an API without prompt caching would. It counts this server's tokens, so it is what the same work would have cost at those prices, not a bill: roughly the money running it here saved against that API, before the cost of the hardware and its power.

The counts and prices are kept in a totals file beside the config (with several models, one per model), so they survive a restart; with no config file and no `totals-file` they last until the server stops. Reset totals starts the count fresh and keeps the old file as `.prev.json`. The same prices can be set at start, where the command line wins over the saved ones, or changed with `POST /api/pricing`: the `cost-*` and `totals-*` [settings](configuration/index.md).

If access to the totals file is denied, the server warns once and tries again after each completed request. The next successful save includes the counts accumulated while the file was unavailable.

## The Requests page

Requests in the top bar (`/api-monitor`) is the request monitor: the recent API calls, with a count of those running. Pick one to read it:

- **Read:** the conversation as sent, then the thinking, the answer and any tool calls, with a line for its timing (time to first token, how much of it went to reading the prompt, the tokens from cache, then the decode rate).
- **Tools:** the tools the request offered, with their parameters.
- **Request:** the body as it arrived.
- **Response:** the JSON body the server replied with; a streamed reply has none, its text is under Read.

Keys: `j`/`k` or the arrows step through the list, the number keys pick the view, `c` copies it, `/` filters by id, path or model. All, Active and Errors filter the list. The server keeps each model's recent requests in memory until it restarts, long fields cut; Clear all empties it.
