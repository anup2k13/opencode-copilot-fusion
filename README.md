# opencode-copilot-fusion

GitHub Copilot Fusion for [OpenCode](https://opencode.ai) v2. Pick **Copilot Fusion** and an effort level
(**Standard**, **High**, **Max**), and each prompt is routed to the right models and execution pattern
(**Single**, **Cascade** or **Critique**) across the models in your GitHub Copilot subscription. You see
every model it uses while it works and under every answer.

You can also add picker entries that keep the main pass on a model of your choice, for example
**Copilot Fusion · GPT-6.2 Sol** and **Copilot Fusion · Claude Opus 5.5**, while Fusion still picks the
workflow and the reviewers.

> Not affiliated with GitHub. This plugin reimplements Copilot Fusion's documented behavior on top of the
> Copilot API with your own Copilot account. See [What is and isn't the same](#parity-with-copilot-fusion).

## Install

```bash
opencode plugin add opencode-copilot-fusion
```

Or from a checkout:

```bash
git clone https://github.com/<you>/opencode-copilot-fusion && cd opencode-copilot-fusion && npm install
```

then add the directory to `plugins` in `opencode.jsonc`:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [
    {
      "package": "/path/to/opencode-copilot-fusion",
      "options": {
        "anchors": ["gpt-6.2-sol#high", "claude-opus-5.5#high"]
      }
    }
  ]
}
```

Sign in to GitHub Copilot in OpenCode (`opencode auth`, GitHub Copilot). The plugin uses that connection.
Alternatively set `COPILOT_GITHUB_TOKEN` to a fine-grained personal access token with the **Copilot Requests**
permission.

## Use

The **GitHub Copilot Fusion** provider adds:

| Picker entry | Main pass | Variants |
| --- | --- | --- |
| `copilot-fusion/fusion` · Copilot Fusion | Fusion chooses | `#standard`, `#high`, `#max` |
| `copilot-fusion/fusion-gpt-6.2-sol` · Copilot Fusion · GPT-6.2 Sol (high) | GPT-6.2 Sol at high effort | same |
| `copilot-fusion/fusion-claude-opus-5.5` · Copilot Fusion · Claude Opus 5.5 (high) | Claude Opus 5.5 at high effort | same |

The variants are Fusion's effort levels. Your Copilot plan decides which appear: High and Max need Copilot
Pro+, Max, Business or Enterprise. When Copilot advertises its routing preferences for your account (Auto tier
metadata), a level it disables or hides is not offered either. Max is hidden when none of its frontier models are
enabled for you.

```bash
opencode run -m "copilot-fusion/fusion#max" "Find the root cause of the deadlock in src/db/pool.ts and fix it"
```

### Seeing the models

- **While it works**, progress for every step streams as reasoning (shown with `--thinking`, or by expanding
  "Thinking" in the TUI), using the same labels as VS Code:
  ```
  Copilot Fusion · Choosing a Copilot Fusion workflow...
  Copilot Fusion · Selected Critique workflow · First pass: Claude Opus 5.5 · Critique pass: GPT-6.2 Sol, Gemini 3.8 Flash · Revision pass: Claude Opus 5.5
  Copilot Fusion · First pass running · Claude Opus 5.5 (high effort)
  Copilot Fusion · Critique pass completed · GPT-6.2 Sol · Duration: 14s
  Copilot Fusion · Changes requested · Score: 3/5 · Also cover the timeout path. · Issue: pool.ts — timeout unhandled
  Copilot Fusion · Revision pass running · Claude Opus 5.5 (high effort)
  ```
- **Under every answer**, a footer lists the models used, their role, review verdicts, and whether each call
  was Copilot-routed:
  ```
  Copilot Fusion Max · Critique · Claude Opus 5.5 (first pass, Copilot-routed) → GPT-6.2 Sol (critique pass: changes requested, Copilot-routed) → …
  ```
  The footer is removed from the history the models see.
- **`/fusion`** (in the TUI) shows the session's recent turns with each model's tokens and cost: the charge
  Copilot reported for the call, in AI credits, or an estimate from published token prices (marked `~`) when it
  reported none.
  `/fusion models` lists the pool, `/fusion pin <model>[#effort]` pins this session's main pass,
  `/fusion unpin` lets Fusion choose again. Fusion answers these itself, without a model call.

## How it works

For each prompt Fusion scores four capability signals (reasoning, code generation, debugging, tool use).
Copilot's router returns these as `hydra_scores` on `POST /auto`; when the router is not reachable the plugin
estimates them locally. A policy rule for the effort level then picks the pattern and the models:

| Effort level | Priority (GitHub) | Patterns the plugin uses |
| --- | --- | --- |
| Standard | Balances cost, quality, and latency. One model for each task. | Single: an efficient, versatile or capable model by task |
| High | Balanced orchestration with moderate token savings. | Single for simple prompts; Cascade (versatile drafts, capable judge from another family, stronger model repairs); Critique for hard reasoning or debugging |
| Max | Frontier capability while still considering token efficiency. | Single for simple prompts; Cascade with frontier judge and repair; Critique with a frontier drafter and two critics from other families |
| Fast | Only for VS Code inline chat; not selectable. | Used here for titles |

- **Single**: one model completes the task, as an ordinary streaming turn.
- **Cascade**: the primary model works the task. Its tool calls run in OpenCode as usual, and its final answer
  is held back. A judge reviews it in an isolated, read-only scope and either accepts it or escalates to a
  stronger model, which continues the task with the judge's feedback.
- **Critique**: the drafting model works the task; critics from other model families review the draft in
  parallel; their feedback is aggregated and the drafting model revises.

Reviewers receive only the context they need (the task, the actions taken this turn, the draft) and return
Copilot's verdict shape: `assessment` (approve or revise), `score` out of 5, `feedback`, and `defect`. Only the
final response is shown. Edits a discarded draft already made in your workspace are not undone; review them
before you commit.

A first pass is committed without review, as Copilot does, when it only read (`read_only_first_pass`), when
you changed the effort level while it ran (`selection_changed`), or when it left background work running
(`awaiting_background_work`: a background shell, a subagent, a Code Mode script or a media generation that the
turn started is still running in OpenCode's job list, so the work's completion continues the conversation). Interrupting a turn, or sending a new message while it works, ends it as cancelled
(`user_halted`).

Between prompts, Fusion keeps the conversation on the same model whenever possible, so the prompt cache stays
warm. A Single route is reused for follow-ups until the task's capability profile drifts. An orchestrated route
is evaluated again on the next prompt, and keeps the previous root model when the new rule allows it. When the
new rule does not, Fusion may run the workflow of a stronger rule of the same level that admits that model
(sticky root routing; the plan names it as `selectedRuleId`). It never keeps a weaker model for a harder task.
Compaction is routed as its own turn: it stays on the conversation's model, which holds the cache, unless the
last route recommended rerouting compaction or the model no longer fits; the next prompt routes again.
Subagent sessions run Single: Fusion works separately from subagents and doesn't start them.

A failing model is cooled down (real-time health), and a failed phase degrades once to the deterministic
fallback model (the LTS model, GPT-5.3-Codex, when available). When Copilot's router cannot route a turn, the
fallback model runs the turn instead (`session.fusion_route_failed` names it).

## Billing and the Fusion discount

Copilot bills each model Fusion uses at that model's rate. Through December 31, 2026, paid plans get 30% off
model costs **when using Copilot Fusion**. The discount is applied by GitHub, not by this plugin. A request
is billed at the Auto/Fusion rate when it carries a session token from Copilot's router (`POST /auto`, sent as
`Copilot-Session-Token`), which the router mints for the model *it* selected. That is how Copilot's own
clients work, and the plugin does the same.

So "always my model" and "always discounted" cannot both be guaranteed. Choose with `billing`:

| `billing` | Main pass on a model of choice (anchor, pin, preference) | Other roles | When Copilot's router is down |
| --- | --- | --- | --- |
| `"discount"` (default) | Runs when the router picks it, or a legacy Auto session (`POST /models/session`) covers it. Otherwise the router's pick runs, and the footer says so. | Every role is bound to a router-picked model before the workflow is announced; reviewers are chosen around the router's main-pass pick | Runs the fallback model when a legacy Auto session covers it; otherwise fails the request rather than send an unrouted one |
| `"choice"` | Always runs. Copilot-routed only when the router happened to pick it; otherwise standard rate. | Fusion's policy picks | Falls back to local routing |

The plugin never sends a session token with a model other than the one it was minted for, or with another
effort level's calls than the one it was minted under. The footer marks each call `Copilot-routed` or
`standard rate`, so check a few requests against your GitHub billing page. `/fusion` shows the charge Copilot
reports with each response (`copilot_usage.total_nano_aiu`, as AI credits at $0.01 each), which already includes
any discount. For a call that reports none, it estimates from published token prices, less the promotion Copilot
attaches to the effort level (from its `/meta` service messages) on routed calls, or the documented 30% for paid
plans.

`scripts/probe-discount.ts` checks your account without billing anything (no chat requests). It reports which
models are in your Fusion pool, the tiers and promotions your account sees, which models each tier's router
token discounts, and whether the legacy Auto session lists your models:

```bash
COPILOT_GITHUB_TOKEN=$(gh auth token) bun scripts/probe-discount.ts gpt-6.2-sol claude-opus-5.5
```

## Options

```jsonc
{
  "defaultTier": "standard",          // effort level when no variant is selected
  "billing": "discount",              // "discount" | "choice", see above
  "anchors": ["gpt-6.2-sol#high"],    // extra picker entries with a fixed main-pass model (#effort optional)
  "models": ["gpt-6.2-sol#high", "claude-opus-5.5#high"],  // restrict the pool to these models
  // or: "models": { "include": ["gemini-4-neon"], "exclude": ["gpt-6-luna"] }
  "prefer": ["gpt-6.2-sol#high"],     // ranked first for any role whose rule allows their class
  "pins": { "max": { "judge": "claude-opus-5.5", "critics": ["gpt-6.2-sol"] } },  // per effort level and role
  "display": { "progress": true, "footer": true },
  "review": { "judgeThreshold": 4, "skipReadOnly": true, "reviseWhenAllApprove": false, "maxCritics": 2 },
  "followUp": { "driftThreshold": 0.3 },
  "endpoint": "auto",                 // "auto" | "chat" | "responses" | "messages"
  "plan": "pro_plus",                 // override plan detection
  "local": { "baseURL": "http://127.0.0.1:11434/v1", "models": ["qwen3.8-flash-next-local"] }  // Standard only
}
```

Administrators' model policies still apply: models disabled for you are not in `/models` and are never used.

## Parity with Copilot Fusion

Sources: GitHub's documentation, VS Code's open-source Copilot client (`microsoft/vscode`, agent host and
`extensions/copilot`), and the `@microsoft/copilot-sdk` type definitions. GitHub's router and phase runtime
are server-side and closed source, so where the docs describe behavior but not the algorithm, the plugin
implements the documented behavior.

| Copilot Fusion behavior | This plugin |
| --- | --- |
| Effort levels Standard, High, Max; Fast for inline chat only | Same. Picker variants; Fast only for titles |
| Effort levels by plan (High/Max: Pro+, Max, Business, Enterprise) | Same, from `copilot_internal/user`, narrowed by the server's Auto tier metadata from `GET /meta` (enabled, picker-visible), with the server's reason when a level is unavailable |
| Effort level bound to a server routing preference (High: `hydrafusion`, falling back to Auto `intelligence`) | The server's bindings from its Auto tier metadata when advertised, else the built-in ones; the plan's `policy` names the routing ID that answered |
| Max unavailable when its frontier models are disabled | Max hidden when the pool has no frontier model |
| Execution patterns Single, Cascade, Critique, chosen per prompt | Same, with Copilot's phase kinds (primary, judge, repair, draft, critic, revision, follow-up) |
| Capability signals: reasoning, code generation, debugging, tool use | Router `hydra_scores` when available, local estimate otherwise |
| Routing on real-time health and availability | Cooldown for failing models; deterministic fallback phase; fallback model when routing fails |
| Routing along cache boundaries; main conversation kept on one model | Follow-up reuse, sticky root model (with workflow substitution, `selectedRuleId`), compaction on the conversation's model, reroute after compaction or complexity drift |
| HydraFusion session events (`@microsoft/copilot-sdk`) | Same names and fields: Single reports completed, failed or cancelled; staged patterns report failures and cancellations per phase; phase activity (`model_output`, `tool_started`, `tool_completed`) without content; judge and critic verdicts; token totals; `totalNanoAiu` and `aiCreditsStatus` from Copilot's reported charges |
| First pass committed unreviewed: `read_only_first_pass`, `selection_changed`, `awaiting_background_work`, `user_halted` | Same reasons; background work from OpenCode's job list |
| Server-reported charge per call, in AI credits | Read from `copilot_usage` on each response; `complete`, `partial` or `unavailable` like Copilot's `aiCreditsStatus` |
| Assisting models get only the context they need | Reviewers get task, actions and draft, no tools |
| Progress of each step and its model; only the final response shown | Progress as reasoning; drafts held back; discarded drafts not shown |
| Hover the effort level to see the models used | Footer under every answer, and `/fusion` |
| Context window: the most conservative among its models | Same |
| Billed per model at its rate; 30% promotion on paid plans through 2026-12-31 | Billed by GitHub; Copilot-routed calls carry the router's session token, kept per effort level; promotions from the server's `/meta` service messages when advertised |
| Model pool from Copilot, changes over time, excludes policy-disabled models | Pool from `/models` (`billing.auto_discount` marks the Fusion pool), refreshed every 30 minutes |
| Local models (MAI-Code-1.1-Flash, Qwen3.8 Flash Next) for Standard only | `local` option, Standard only |
| `--model fusion --fusion-tier <tier>`; managed `fusionTier` | `-m copilot-fusion/fusion#<tier>`; `defaultTier` option |
| Works separately from subagents | Subagent sessions run Single |
| Discarded drafts' workspace edits are not undone | Same |

Differences to know about:

- **The routing policy is local.** Copilot's HydraFusion plan comes from GitHub's service, which isn't
  documented. The plugin uses GitHub's router for the model and capability scores. The pattern rules (which
  pattern for which score, how many critics) are the plugin's, written from GitHub's descriptions of each level.
- **Billing attribution of review phases.** How Copilot's own runtime attaches session tokens to judge and critic
  calls is not public. In `discount` mode the plugin asks the router for each role, so every call carries a
  token for its own model.
- **Models of choice** (anchors, pins, preferences, allowlists) are an addition; Copilot Fusion has no such option.
- **Charges come from Copilot when it reports them.** A call that reports no `copilot_usage` (a local model, or an
  endpoint that leaves it out) is estimated from published token prices, and the turn's `aiCreditsStatus` says
  `partial` or `unavailable`.
- **Background work** comes from OpenCode's job list (`experimental.job.updated`, corrected when a session goes
  idle). On an OpenCode without the job stream, a subagent call or a tool call with `background: true` stands in
  for it; that cannot see a command that moved to the background when its timeout ran out.
- **Auto tier metadata** is read from `GET /meta` (`auto` and `service_messages`, API version `2026-09-21`), as the
  Copilot CLI runtime reads it; without it, the built-in bindings and the plan table apply.
- **`/fusion` is a TUI command.** `opencode run` does not run slash commands.

## Development

```bash
npm install
bun test                     # unit tests: router, workflows, billing modes, event contract, charges, tiers, jobs, history cleaning
npx tsc --noEmit
OPENCODE_BIN=$(which opencode) test/e2e/run.sh "copilot-fusion/fusion#max" "find the root cause of the deadlock"
```

`test/e2e/run.sh` runs the real OpenCode CLI with this plugin against `test/e2e/mock-copilot.ts`, a stand-in
for the Copilot API, and prints the requests it received. `COPILOT_FUSION_DEBUG=<file>` writes every Fusion
event (`session.fusion_resolved`, `assistant.fusion_phase_completed`, …) as JSON lines.

## License

MIT
