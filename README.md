# Metaculus Forecasting Bot

An automated forecasting bot for the [Metaculus FutureEval](https://www.metaculus.com/futureeval/)
AI benchmark tournaments: the seasonal bot tournament (Fall 2026) and the
biweekly MiniBench. It finds open questions, researches them, forecasts, and
publishes each forecast with its reasoning. Built on Metaculus's
[forecasting-tools](https://github.com/Metaculus/forecasting-tools) library.

## How it works

For each open question (when publishing, questions it has already forecast are
skipped):

1. **Research.** Several independent search providers run in parallel and
   their results are combined into one briefing, each block labeled with its
   source: GPT-5.6 Sol web search, Claude web search, and AskNews,
   Exa or Perplexity when their API keys are set. The pages and data files
   named in the resolution criteria are also downloaded by code, without an
   LLM (`resolution_fetch.py`), so the forecasters see the source itself.
   A page that downloads blocked or almost empty, because JavaScript builds
   it, is read through a rendering reader with its menus and consent
   notices removed (`rendered_fetch.py`).
   An optional last call (`EVIDENCE_PACKET=1`) turns all of it into an
   evidence packet: how the question resolves, up to 12 dated items with what
   each establishes and what it does not, conflicts and missing facts
   (`evidence_packet.py`). It is off: it helped with Claude Sonnet 5 as a
   member and slightly hurt with Sonnet 5.5 on two replayed rounds.
   Questions on a market series (two assets' return gap, the VIX's maximum,
   a yield or a credit spread over a window) also get a statistical baseline
   computed from market data (`market_baseline.py`). Questions on a single
   series ("will X close above K on D", "what will X close at on D") get the
   same kind of baseline, recorded as a shadow forecast only: a low-effort
   call names the series and code does the rest (`market_query.py`). On 96
   past MiniBench questions Claude tied it and showing it did not help.
2. **Forecast.** Two forecasters answer every question. Claude Sonnet 5.5
   reads the briefing. The agentic forecaster (`agent_forecaster.py`, Claude
   Sonnet 5.5 with web search, page reading and code execution) reads the
   same briefing and then researches on its own: the resolution source,
   anything newer, primary documents, data it can compute on. A third model,
   GPT-6.1 Sol, answers as a reserve: it is recorded on every question and
   joins the pool only when fewer than two forecasters answer (the agent
   runs on the bot maker's Anthropic credit and has a time limit). When the
   Anthropic API refuses the agent for credit, the same agent on the Claude
   Code CLI takes its seat for the rest of the run's iteration, on the bot
   maker's Claude subscription (`AGENT_FALLBACK`); the reserve covers the
   seat when Claude Code cannot answer either. With `AGENT_ALONE=1`, a
   question whose agent answer comes from an Opus agent (on the API, or its
   Claude Code stand-in in the agent form) is published from that answer
   alone, by the same path as a single member, numeric CDF steps and market
   blend included, and its comment says so. The other members and the
   reserve are still asked: the members' answers are recorded with the role
   `benched`, the reserve's as a shadow, so the pool keeps being scored
   (`live_score.py`, `shadow_board.py`). When the agent fails, its answer
   cannot be read or it is not Opus, the pool below is published. Binary
   probabilities are averaged in log-odds, multiple-choice probabilities are averaged per
   option, and numeric and discrete distributions are combined by the
   pointwise median of their CDFs (each model's percentiles are read by code
   from its final answer block, with a parser model as the fallback). This
   setup is chosen with repository variables (`ENSEMBLE_MODELS`,
   `AGENT_MEMBER`, `RESERVE_MODEL`); without them the bot runs GPT-6.1 Sol
   and Sonnet 5.5 on the briefing alone, the pair it published until
   2026-11-14. On
   market-series questions the published
   CDF is 80% the statistical baseline and 20% the models: on 96 resolved
   Market Pulse questions the baseline alone beat Claude's own forecasts
   (`market_backtest.py`).
3. **Calibrate.** Optional Platt scaling on binary forecasts (off by default).
4. **Publish.** The forecast is submitted together with a private comment
   containing each model's forecast and reasoning.

Every model's forecast is also appended to `logs/forecasts.jsonl`, so each
model can be scored separately once questions resolve. The record of an
agent member also says what the first line of its answer reports about the
resolution source: `source_opened` is `true` for "(opened: yes)", `false`
for "(opened: no, <reason>)" and `null` when the line says neither.

**How the agent became a member.** It ran as a shadow first: recorded after
each forecast was published, never pooled. The rule written before the data
(at least +1.0 tournament points per question over the published pair, with
the 90% interval above zero) passed on 2026-11-14: +1.99 (+0.73 to +3.28)
over 171 questions, 113 replayed as of their forecast time
(`timetravel_agent.py`) and 58 live (`live_score.py`). On the same questions
the pool of Sonnet 5.5 and the agent, without GPT-6.1 Sol, scored +3.80
(+1.93 to +5.66), and GPT-6.1 Sol alone 3.6 points per question below the
pair. Leaving it out was decided after seeing the live results and then
checked on the replayed rounds, so it stays on record as the reserve and
`live_score.py` keeps scoring the pool with and without it, under rules
written down before those questions resolve. Most of the agent's gain came
from distributions that were narrower where the evidence allowed it, not
from better medians; it never opened Metaculus in the audited calls, and the
web tools now block that domain.

**Experiments recorded as shadows.** After a run's forecasts are published,
slower candidates can answer the same questions and are only recorded, to be
scored against the published forecast once questions resolve. Both use the
Anthropic API (`ANTHROPIC_API_KEY`), never the OpenRouter key, and both are
off.

- Gap-fill (`gap_fill.py`, `GAP_FILL=1`): a second research pass that checks
  the two or three claims of the briefing a forecast would lean on hardest
  against primary sources, reads the resolution source, and fills what is
  missing; it reports dated, sourced facts only. The members then answer
  again on the briefing plus those findings (recorded as `gapfill+<member>`).
- Supervisor (`supervisor.py`, `SUPERVISOR=1`): reads every analysis of the
  question (the members, the agent, the gap-fill answers), sorts their
  disagreements into factual and judgment, checks the factual ones with the
  web tools, and gives a final forecast without averaging by habit
  (recorded as `supervisor/<model>`).

Neither met its rule: gap-fill moved the pair by +1.8 per question on the
replayed rounds with the interval across zero and more questions worse than
better, and the supervisor reached +1.9 (-1.0 to +4.6) over 162 questions.

**Forecasters on the Claude Code CLI.** `cc_forecaster.py` runs the Claude
Code command-line program without its interface as a forecaster, so its calls
draw on the bot maker's Claude subscription instead of API credit. It has two
forms:

- `claudecode/<model>@<effort>` reads the forecast prompt and answers, like a
  member on the API;
- `claudecode-agent/<model>@<effort>` searches the web and reads pages first,
  with no shell and no file access, for example
  `claudecode-agent/claude-opus-5-5@xhigh`.

Named in `SHADOW_MODELS` they run as shadows, in a last phase: after the
run's forecasts are published and after the deferred shadows, every queued
call starts, `CC_MAX_PARALLEL` at a time, and each answer is recorded and
never pooled. With `+<variant>` after the spec, for example
`claudecode/claude-sonnet-5-5@high+escape`, the shadow is asked with the
prompt changed by that variant of `prompt_variants.py` and recorded under the
whole name; the same spec without the variant is its control. `escape`
(numeric and discrete questions) has the forecaster state, before the
percentiles, its central range, the surprise scenarios that would take the
outcome outside it and the mass it gives below and above it; `market` and
`admin` add the block built by `market_block.py` and by `admin_notes.py` to
the research. On a question where a variant has nothing to change, that
shadow is left out.

Named in `ENSEMBLE_MODELS` as `claudecode/<model>@<effort>|<fallback model>`,
for example
`claudecode/claude-fable-5-2@high|openrouter/anthropic/claude-sonnet-5.5`,
the first form is a member: it answers before the forecast is published and
is pooled. Whenever Claude Code does not answer (no CLI or credential, a
usage limit, the run's deadline, `CC_MEMBER_TIME_LIMIT` seconds spent on the
question, an error, a reply without the answer block), the fallback model
answers in the same call, and the record and the comment name the one that
answered. An entry that cannot run as written (no fallback model, the agent
form, a fallback that is another member or `RESERVE_MODEL`, the same member
twice) gets a warning when the bot starts, and its fallback model takes the
seat alone; no one does when that fallback is missing or not a model on an
API, already answers as another member or is `RESERVE_MODEL`. The run goes
on either way.

Every call ends
before `RUN_DEADLINE_S`: one that starts late gets a shorter time limit, and
one with too little time left is skipped. On GitHub Actions
the CLI is installed, at a pinned version, only when the repository has the
secret `CLAUDE_CODE_OAUTH_TOKEN`, a token created with `claude setup-token`;
on a personal machine the CLI's own login is used. Without the CLI or a
credential the bot logs one line and goes on. The CLI process gets that
token and no other key of the bot. When the CLI reports that the
subscription's usage limit was reached, or that requests are billing to
usage credits (also on a call that then times out or fails), the calls still
waiting are skipped and `alerts.py` opens an issue; a limit that names one
model family (Fable, Opus, Sonnet) stops the calls on that family only. Until
one CLI call of a process has ended, the calls start one at a time, so a
plan whose allowance ran out is seen on one call, not on `CC_MAX_PARALLEL` of
them. When it rejects its credential (a revoked, expired or invalid token),
every Claude Code call stops and `alerts.py` opens an issue
that says how to replace the token. Either way the hold file
(`logs/cc_hold.json` on GitHub Actions) keeps the later iterations of the
same run from calling again, until the reset time when the CLI gives one; a
new run starts without it, and `CC_NOT_BEFORE` holds every run.

**Claude Code when the Anthropic credit runs out.** The monthly API credit
ran out on 2026-11-03 and came back on the 21st: the agent did not answer
in between, and Market Pulse had no forecast from 2026-11-04 to 11-19. Two
seats now go to Claude Code when the Anthropic API refuses a call for credit
(its message "credit balance is too low", the phrase `alerts.py` reads, or a
`billing_error`; `anthropic_credit.py`):

- the agent's seat (`AGENT_FALLBACK`): the agent on Claude Code,
  `claudecode-agent/<model>@<effort>` with the API agent's model and effort
  unless `AGENT_FALLBACK_SPEC` names another, with
  `AGENT_FALLBACK_TIME_LIMIT` seconds per question. It also answers any
  single question on which the API agent fails for another reason (an
  outage, its time limit, a reply without an answer block);
- in `--claude-only` runs, each Claude member (`CLAUDE_ONLY_FALLBACK`): the
  same model as `claudecode/<model>@<REASONING_EFFORT>`, with
  `CC_MEMBER_TIME_LIMIT` seconds. Those runs still never call OpenRouter or
  AskNews; their research keeps the free sections (the resolution source
  and the market statistics), and binary answers are read by code because
  the parser model is also on the Anthropic API.

After the first refusal, the rest of that process asks Claude Code directly,
without calling the API again. Records and comments name the forecaster that
answered. When Claude Code cannot answer (no CLI or credential, its usage
limit or hold file, the deadline, its time limit, an error), the seat fails as
before: the reserve covers the agent, and a Claude-only member is missing.
Nothing changes while the credit lasts: the CLI is not even started. Other
`--claude-only` runs use no Claude Code forecaster.

OpenAI and Anthropic models are called through OpenRouter. Without an
OpenRouter key the bot falls back to the Metaculus LLM proxy, authenticated
with `METACULUS_TOKEN`.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
```

Fill in `.env`:

- `METACULUS_TOKEN`: create a bot account under
  [account settings](https://www.metaculus.com/accounts/settings/) >
  "My Forecasting Bots" and copy its API key.
- `OPENROUTER_API_KEY`: tournament participants can request free credits
  through [this form](https://forms.gle/aQdYMq9Pisrf1v7d8), or create a key at
  [openrouter.ai](https://openrouter.ai/keys).
- Optional: `ASKNEWS_API_KEY`, `EXA_API_KEY`, `PERPLEXITY_API_KEY` to add
  research providers.

## Usage

```bash
# Dry run on the Metaculus bot testing area (nothing is published)
uv run python main.py --mode test

# Dry run on the live tournaments. The rules forbid changing the bot after
# seeing its forecast on an open or upcoming tournament question, so rehearse
# changes in the testing area or on closed questions instead
uv run python main.py --mode tournament

# Forecast and publish
uv run python main.py --mode tournament --publish
```

Without `--publish` the bot runs the full pipeline but submits nothing.

| Flag | Meaning |
|---|---|
| `--mode` | `test`, `tournament` (seasonal tournament + MiniBench), `minibench`, `cup`, `market_pulse`, `animal_futures` |
| `--publish` | submit forecasts and comments to Metaculus |
| `--limit N` | forecast at most N questions, alternating question types |
| `--samples N` | run the forecast step N times per question (default 1) |
| `--claude-only` | use only the Anthropic API and free sources (the resolution source download, market data), never the OpenRouter key or the sponsored AskNews plan: Claude Sonnet 5 researches with its web search tool, Sonnet 5.5 and Opus 5.5 forecast; without Anthropic credit the same two models answer on the Claude Code CLI (`CLAUDE_ONLY_FALLBACK`) |

In `market_pulse` and `animal_futures`, tournaments where bots compete with people and may update, the bot forecasts new questions and refreshes old forecasts. Market Pulse scores only the forecast standing at each question's spot time (the API's `spot_scoring_time`, usually the close), so there the models forecast once, in the last `REFRESH_FINAL_HOURS` (default 12) before the spot. On the questions the market baseline covers, the opening forecast and a refresh after each new market close are the baseline alone, with no model and no credit, so a failed final refresh leaves a forecast on the latest close standing. In `animal_futures`, scored over time, it refreshes a forecast older than `REFRESH_DAYS` (default 14), or older than 12 hours within 2 days of the close.

In those modes the open questions are listed twice. The library's listing asks for posts with status open and builds each group of subquestions at once, so one subquestion it cannot parse takes its open siblings out of the list with nothing in the log. The second listing reads the posts with no status filter and takes every question whose schedule says it is open now, one by one. A question the API calls open and the first list missed is added. A question the schedule calls open and the API does not is only reported in the log, unless `OPEN_BY_TIME_HOURS` is set.

## Configuration

All optional; defaults live in `main.py`. See `.env.example`.

| Variable | Default | Purpose |
|---|---|---|
| `FORECAST_MODEL` | `openrouter/openai/gpt-6.1-sol` | forecasting model when the ensemble is off |
| `RESEARCH_MODEL` | `openrouter/openai/gpt-5.6-sol:online` | primary research model (web search); `none` leaves this source out of the briefing, and the other sources still run |
| `PARSER_MODEL` | `openrouter/openai/gpt-6-luna` | extracts structured values from model output |
| `REASONING_EFFORT` | `high` | reasoning effort for forecasting models |
| `RESEARCH_REASONING` | `low` | reasoning effort for research calls |
| `ENSEMBLE_MODELS` | GPT-6.1 Sol, Claude Sonnet 5.5 | comma-separated ensemble of models that forecast from the briefing; the tournament runs set it to `openrouter/anthropic/claude-sonnet-5.5`; an entry `claudecode/<model>@<effort>\|<fallback model>` is a member on the Claude Code CLI whose fallback answers when it does not |
| `RESERVE_MODEL` | none | a model asked on every question, recorded as a shadow, and pooled only when fewer than two members answer; the tournament runs set it to `openrouter/openai/gpt-6.1-sol` |
| `ENSEMBLE` | on | `0` disables the ensemble |
| `SHADOW_MODELS` | none | models that forecast every question but are only recorded, never published, as `model[@effort]`, e.g. `openrouter/openai/gpt-5.4`; `claudecode/...` and `claudecode-agent/...` entries run on the Claude Code CLI, and `+<variant>` after one asks it with a prompt variant of `prompt_variants.py` (`escape`, `market`, `admin`) |
| `RESEARCH_PROVIDERS` | auto | force a provider list, e.g. `asknews,anthropic-search` |
| `RESOLUTION_FETCH` | on | `0` turns off downloading the resolution sources |
| `MARKET_BASELINE` | on | `0` turns off the market statistics block in the research |
| `MARKET_BASELINE_WEIGHT` | `0.8` | share of the statistical baseline in the published CDF of market-series questions; `0` publishes the models' forecast only |
| `MARKET_BASELINE_ALONE` | `1` | when every model fails on a market-series question, publish the statistical baseline alone instead of nothing; `0` turns it off |
| `IMPLIED_VOL` | on | `0` turns off recording the option-implied volatility (Yahoo) on the close of one stock, ETF or index, a `data` record for the shadow `implied_vol_width` (`implied_vol.py`); never changes the published forecast |
| `MARKET_QUERY` | on (off with `--claude-only`) | `0` turns off the baseline for single-series market questions (a shadow record) |
| `MARKET_QUERY_BLOCK` | off | `1` also shows that baseline to the forecasters |
| `MARKET_QUERY_MODEL` | `openrouter/openai/gpt-5.6-sol` | model that names the series of a single-series question, at low effort |
| `BINARY_POOL` | `logodds` | how binary members are combined: `logodds` (the mean in log-odds) or `mean` |
| `EVIDENCE_PACKET` | off | `1` adds one call per question that sorts, dates and grades the research before the forecasters read it (`evidence_packet.py`) |
| `PACKET_MODEL` | `openrouter/openai/gpt-5.6-sol` | model that writes the evidence packet, at low effort |
| `ANTHROPIC_API_KEY` | none | when set, Claude ensemble members are called through the Anthropic API first, with OpenRouter as the fallback |
| `DIRECT_ANTHROPIC` | on | `0` sends Claude members through OpenRouter only |
| `ANTHROPIC_FALLBACK` | on | `0` makes a failed direct Claude call fail instead of retrying through OpenRouter (set by `--claude-only`); a call the API refuses for credit then goes to Claude Code (`CLAUDE_ONLY_FALLBACK`) |
| `CLAUDE_ONLY_FALLBACK` | on | where `ANTHROPIC_FALLBACK=0` (the `--claude-only` runs), a Claude member the Anthropic API refuses for credit answers as the same model on the Claude Code CLI, `claudecode/<model>@<REASONING_EFFORT>`, with `CC_MEMBER_TIME_LIMIT` seconds, and later calls of the process skip the API; `0` makes the member fail instead |
| `REFRESH_DAYS` | `14` | age at which a forecast is refreshed in `animal_futures` |
| `REFRESH_FINAL_HOURS` | `12` | in `market_pulse`, how long before a question's spot time the single refresh with the models happens |
| `MP_BASELINE_INSURANCE` | `1` | in `market_pulse`, publish the market baseline alone, with no model, once after each market close that is later than our last forecast and earlier than the spot; `0` turns it off |
| `MP_OPEN_BASELINE_ONLY` | `1` | in `market_pulse`, a question the market baseline covers gets the baseline alone as its opening forecast, with no research and no model; `0` asks the models |
| `REFRESH_MAX_PER_RUN` | `8` | most questions forecast by the models per run in those modes, soonest close first (the baseline-only ones are not capped) |
| `OPEN_BY_TIME` | on | `0` turns off the second listing of those modes, the one that reads each question's schedule |
| `OPEN_BY_TIME_HOURS` | `0` | hours after its opening during which a question the API does not call open is still forecast; `0` only reports it in the log |
| `RENDERED_FETCH` | on | `0` turns off the rendering reader for pages whose direct download is blocked or almost empty |
| `HIDDEN_DATA` | on | `0` stops the resolution-source block from adding the data a page carries in its code (chart series, Next.js data, long tables, data links: `embedded_data.py`) and the current CSV of each Datawrapper chart |
| `DEFERRED_MAX_PER_RUN` | `4` | most questions given deferred shadow work (the agent, gap-fill, supervisor) per run |
| `DEFERRED_BUDGET_S` | `900` | seconds after which no further question gets deferred shadow work in a run |
| `GAP_FILL` | off | `1` runs the gap-fill experiment (`gap_fill.py`); `GAP_FILL_MODEL`, `GAP_FILL_EFFORT`, `GAP_FILL_TOOLS`, `GAP_FILL_TIME` tune it (defaults `claude-sonnet-5-5`, `xhigh`, 12 searches plus fetches, 240 s) |
| `SUPERVISOR` | off | `1` runs the supervisor experiment (`supervisor.py`); `SUPERVISOR_MODEL`, `SUPERVISOR_EFFORT`, `SUPERVISOR_TOOLS`, `SUPERVISOR_TIME` tune it (defaults `claude-sonnet-5-5`, `high`, 6, 300 s) |
| `AGENT_MEMBER` | off | `1` makes the agentic forecaster an ensemble member, run before publishing and pooled with the others (`AGENT_MEMBER_SPEC`, default `agent/claude-sonnet-5-5@xhigh`; needs `ANTHROPIC_API_KEY`); on in the tournament runs, never in `--claude-only` runs |
| `AGENT_MEMBER_SPEC` | `agent/claude-sonnet-5-5@xhigh` | which agent takes that seat: `agent/<model>@<effort>` on the Anthropic API, or `claudecode-agent/<model>@<effort>` on the Claude Code CLI (needs the CLI and its credential instead of `ANTHROPIC_API_KEY`; without them there is no agent member and the reserve covers the seat) |
| `AGENT_MEMBER_SPEC_FALL` | none (the same as `AGENT_MEMBER_SPEC`) | another agent for the questions of the Fall tournament (project 33121) alone, written like `AGENT_MEMBER_SPEC`, e.g. `agent/claude-opus-5-5@xhigh`; the other questions (MiniBench) keep `AGENT_MEMBER_SPEC`. The tournament is read from each question's projects; when this agent cannot run, the Fall questions get `AGENT_MEMBER_SPEC` |
| `AGENT_ALONE` | off | `1` publishes the agent's forecast alone on a question where the agent that answered is Opus (`agent/` or `claudecode-agent/` with `opus` in the name); the other members are still asked and recorded as `benched`, the reserve as a shadow; with no answer from an Opus agent the members are pooled as usual; never in `--claude-only` runs |
| `AGENT_TWICE` | off | `1` (with `AGENT_ALONE`) asks the agent a second, independent time on numeric and discrete questions; when both runs are Opus agents that answered, their CDFs are combined like two members (for two, their average, whose log score is never below the mean of the two runs' scores) and the second is recorded as `<agent>#2`; a second run that fails leaves the first published alone. Measured: two runs pooled minus one, +1.27 per numeric question [+0.40; +2.1] on 39 |
| `BINARY_BASE_RATE_AB` | `1` | the base-rate lines of the binary prompt: `1` gives odd post ids the counted lines (the reference class as "N of D", with our own tournaments' rates where nothing can be counted: 36% Yes overall, "by date X" 38%, thresholds 44%; no "overconfident" warning) and even ones the old lines ("overconfident ... only about 35% ... resolve Yes"), so the tournament measures the change (`bot.binary_base_rate_arm`); `all` counted everywhere, `0` the old line everywhere |
| `PROMPT_V3_AB` | `1` | the v3 prompt lines (`bot.prompt_v3_arm`), put just before the final-answer line: a map of primary-record APIs (SEC, FRED and ALFRED, Federal Register, CourtListener, Treasury) and the exact series on every type, the deadline check on binaries, and building a numeric outcome from its parts with explicit tails; `1` gives them to posts whose id has its second bit set, independent of the parity the other A/Bs use, `all` to every question, `0` to none; the old arm is the prompt as before, byte for byte |
| `AGENT_FALLBACK` | on | when the Anthropic API refuses the agent member for credit, the agent on the Claude Code CLI answers in its seat, and later questions of the process go to it directly; any other failure of the agent sends that one question to it; `credit` keeps it for the credit only, `0` leaves the API agent alone (the reserve covers it) |
| `AGENT_FALLBACK_SPEC` | `claudecode-agent/<model>@<effort>` of the API agent | which Claude Code forecaster stands in for the agent: `claudecode-agent/...` or `claudecode/...` |
| `AGENT_FALLBACK_TIME_LIMIT` | `420` | seconds the stand-in has for one question, the wait for a CLI slot included, before the reserve covers the seat; its CLI call is stopped 10 seconds earlier, and every call still ends before `RUN_DEADLINE_S` |
| `CLAUDE_CODE_OAUTH_TOKEN` | none | GitHub Actions secret: the token of a Claude subscription (`claude setup-token`) for the `claudecode/` and `claudecode-agent/` forecasters; with it the workflow installs the Claude Code CLI |
| `RUN_DEADLINE_S` | `1320` | seconds after the start of `main.py` by which every Claude Code call has ended (the workflow stops the main call of an iteration at 1500); `0` sets no deadline; `--claude-only` runs use `720` (the workflow stops them at 900) |
| `CC_MAX_PARALLEL` | `4` | Claude Code CLI processes running at once |
| `CC_NOT_BEFORE` | none | ISO time (UTC without an offset) before which no Claude Code call is made, e.g. the reset of the subscription's weekly limit |
| `CC_MEMBER_TIME_LIMIT` | `240` | seconds a Claude Code member (`ENSEMBLE_MODELS`) has for one question before its fallback model answers; its CLI call is stopped 10 seconds earlier; a value that is not a number of seconds below 86400 seats the fallback model instead |
| `CC_CODE_TOOL` | off | `1` gives the agent on the Claude Code CLI (`claudecode-agent/`, the stand-in once the API credit runs out included) the two tools of `cc_code_tool.py`: `fetch_raw` downloads a public file as it is and `run_python` computes on it in a Docker container with no network; the workflow checks the sandbox first (`--selftest`) and leaves the tools off for the run when it fails |
| `CC_HOLD_FILE` | `logs/cc_hold.json` on GitHub Actions, none elsewhere | file through which a usage limit, billing to usage credits or a rejected credential stops the Claude Code calls of the later iterations of the run |
| `PANEL_SHARE` | `1` | share of questions, chosen by post id, that get the gap-fill and supervisor experiments |
| `EXTRA_MODES` | none | GitHub Actions repository variable: modes run with `--claude-only` after each scheduled iteration, e.g. `market_pulse` |
| `ALERTS` | off | GitHub Actions repository variable: `1` runs `alerts.py` at the end of each production run and lets `watch.yml` open its alerts (they are issues, which are public in a public repository); without it the watch still starts a forecast run when one is missing |
| `ALERT_KEY_BELOW` | `40` | GitHub Actions repository variable: `alerts.py` opens an issue when the OpenRouter key has less than this many dollars left |
| `MAX_COST_PER_RUN` | `5.00` | cost cap per run in USD (web search cost is not tracked) |
| `CALIBRATION_A`, `CALIBRATION_B` | `1.0`, `0.0` | Platt scaling coefficients of the final binary forecast; production sets `CALIBRATION_A=1.1` since 2026-12-09 (the shadow board's `extremize_1.1`, +0.70 per question on 24 binaries, P 0.68; on all 165 resolved binaries the best fit is about 1.4 and a fit on the older half gains +1.46 on the newer half) |
| `BINARY_CLIP` | `0.02` | Publish band of a binary forecast after calibration, `BINARY_CLIP` to 1 minus it (2026-12-10, the clip the leaders advise; before the 1.1 extremize no published binary went past it) |
| `NUMERIC_CDF` | `pchip` | how percentiles become the numeric CDF: `pchip`, `pchip-body` or `linear` (the library's) |
| `NUMERIC_WIDEN` | `1.05` | stretch of the percentiles from the median before building the CDF; `1` leaves them as given (1.15 until 2026-12-09, when the shadow board promoted 1.05) |
| `NUMERIC_STEPS` | on | counts asked on a continuous axis ("How many people...", buckets narrower than one unit) get a CDF in steps at the integers (`numeric_cdf.is_count_question`); `0` turns it off |
| `NUMERIC_POOL_PASSES` | `2` | passes of the library's standardization over the pooled CDF of a numeric or discrete question that two or more members answered: `2` is the library's path (once when the samples are aggregated, once at publishing); `1` keeps only the pass at publishing, as a single answer gets (`numeric_cdf.PooledDistribution`); on the 78 questions of the 2026-11-24 review, `1` scored +0.25 per question |
| `OPENROUTER_FALLBACK_KEY` | none | an OpenRouter key of your own, used instead of `OPENROUTER_API_KEY` when that key has less than `FALLBACK_BELOW` dollars left |
| `FALLBACK_BELOW` | `3` | remaining balance, in USD, below which the fallback key takes over |

Cumulative counts carry a floor. The numeric prompt asks for a "Floor: XX" line when the outcome is a running total that can only rise and its latest official figure is known. When the stated floor is at or below the answer's own lowest percentile, the CDF keeps no mass below the grid point just under it (`numeric_cdf.cut_below`); a floor above that percentile is ignored as a contradiction or a unit slip. The floor is written in the record, and `live_score.py`, `variants.py` and the shadow board apply it when they rebuild the forecast. On 22 past cumulative counts it would have gained +2.02 per count and never cost anything.

## Running on GitHub Actions

`.github/workflows/forecast.yml` runs the bot on a schedule. Each scheduled
run checks for new questions every 20 minutes for about five and a half hours
and publishes to the seasonal tournament and MiniBench. Each production run
queues the next one when it starts, so a new run takes over as soon as it ends,
with the schedule as a backup; disable the workflow to stop the bot. Add
`METACULUS_TOKEN` and `OPENROUTER_API_KEY` (plus any optional
provider keys) as repository secrets. Calibration coefficients go in as
repository variables. Manual runs from the Actions tab let you choose the mode
and whether to publish. The optional secret `CLAUDE_CODE_OAUTH_TOKEN` adds one
step, which installs the Claude Code CLI; the token goes to the step that runs
the bot and to no other.

`.github/workflows/watch.yml` runs `watch.py` every 30 minutes, while the
questions still take forecasts: it lists the questions of the seasonal
tournament and MiniBench open for over 40 minutes without a forecast of ours.
When there is one it opens an issue (with `ALERTS=1`) and, if no forecast run
is in progress or queued, starts one with the production inputs (mode
`tournament`, publish, loop); a run in progress for over 330 minutes gets an
alert, never a cancel. It reads the `METACULUS_TOKEN` secret, makes a few
Metaculus API calls per check (one every 2 seconds at most, 5 pages per
listing at most) and no LLM call, and does nothing while `forecast.yml` is
disabled by hand. Manual runs can be dry runs, which only print what the
watch would do.

## Measuring results

```bash
uv run python analyze_results.py                    # uses the Metaculus API only, no LLM cost
uv run python analyze_results.py --fetch-artifacts  # also scores shadow models from Actions runs
```

For every resolved question the bot forecast, it scores the published
forecast and each model separately (Brier for binary and multiple choice,
10th-90th percentile coverage for numeric), shows the Metaculus scores, and
writes `logs/calibration.csv`.

```bash
uv run python numeric_replay.py         # resolved numeric and discrete questions
uv run python numeric_replay.py --all   # also open and closed ones: rebuild check only
```

It rebuilds the published numeric CDFs from the recorded percentiles with
the library's linear interpolation and with the alternatives in
`numeric_cdf.py` (monotone cubic PCHIP, percentiles stretched from the
median), checks that the linear rebuild matches what was published, and
scores each alternative against linear at the outcome.

## Calibration

```bash
uv run python calibration.py logs/calibration.csv [--since YYYY-MM-DD]
```

It fits the Platt coefficients and recommends them only when they beat the
raw forecasts in two held-out tests: leave-one-out, and a fit on the older
questions scored on the newest 30%. It needs at least 30 resolved binary
questions, and around 100 to detect a real miscalibration. `--since` keeps
only forecasts made after a date, such as the last change of models.

## Evaluation scripts

These spend API credits and publish nothing.

| Script | What it measures |
|---|---|
| `eval_post_cutoff.py` | Brier score on post-training-cutoff questions from the [BTF-3](https://huggingface.co/datasets/BTF-2/BTF-3) dataset, with and without research |
| `memorization_probe.py` | whether a model remembers the outcomes of past questions |
| `research_settings_check.py` | cost and content of the research step under different reasoning settings |

## Files

| File | Contents |
|---|---|
| `bot.py` | the bot: research, forecasting for each question type, aggregation |
| `main.py` | command line, model configuration, tournament selection, cost reporting |
| `calibration.py` | Platt scaling and coefficient fitting |
| `numeric_cdf.py` | alternative ways to build a numeric CDF from percentiles |
| `resolution_fetch.py` | downloads the pages and data files named in the resolution criteria |
| `rendered_fetch.py` | reads a page through the r.jina.ai reader when the direct download is blocked or almost empty; only the page URL is sent |
| `series_cards.py` | cards for recurring question series (CDC travel notices, El Nino RONI, Falcon 9 launches, Lake Mead, Swiss drought, WastewaterSCAN, mass shootings): source, past instances and the trap, put before the final-answer line of a matching question on both prompt arms; `SERIES_CARDS=0` turns them off (`test_series_cards.py`) |
| `market_baseline.py` | statistical baselines for market-series questions (filtered historical simulation on Yahoo Finance and FRED data); a two-stock window holding a results release of Nvidia, Apple or Microsoft 1.25 times wider (known reaction days in `EARNINGS_DAYS` or the `MARKET_EARNINGS_DAYS` variable, else last year's day 52 weeks on; `test_market_earnings_width.py`) |
| `market_query.py` | the same for single-series questions (a value on a date, a threshold on a date or in a window) |
| `evidence_packet.py` | optional step that turns the research into a dated evidence packet |
| `claude_search.py` | Claude's web research through the Anthropic API, with the sources it found; stops at 240 s and keeps what it has; the OpenRouter route is the fallback |
| `agent_forecaster.py` | agentic forecaster on the Anthropic API (web search, page reading, code execution): a member with `AGENT_MEMBER=1`, or a shadow that runs after the forecasts are published with `SHADOW_MODELS=agent/claude-sonnet-5-5@xhigh` (at `high`, Sonnet 5.5 barely searched) |
| `cc_forecaster.py` | forecaster on the Claude Code CLI and a Claude subscription: `claudecode/<model>@<effort>` (prompt only) and `claudecode-agent/<model>@<effort>` (web search and page reading), run as shadows after everything else or, with a fallback model, as a member |
| `page_decode.py` | the text of a downloaded page in the encoding it really uses: many statistics offices declare it only inside the page; used by `resolution_fetch.py` and `fetch_raw`. Standard library only |
| `embedded_data.py` | the data a web page carries in its code but not in its text (the series behind a Highcharts or similar chart, `__NEXT_DATA__` and the Next.js stream, JSON-LD, `data-*` JSON, long tables) and its links to data files, with Datawrapper charts linked by the version-free CSV route; used by `resolution_fetch.py` and `fetch_raw`. Standard library only |
| `cc_code_tool.py` | MCP server the Claude Code agent gets with `CC_CODE_TOOL=1`: `fetch_raw` (one public http(s) file, checked to a public address, no login, size and time limits; on an HTML page it lists the data found in the page's code, then shows the visible text) and `run_python` (the program in a throwaway Docker container with no network, mount or host variable, the downloaded files in `data/`); `--selftest` checks the sandbox, `--cli-check` one real call |
| `prompt_variants.py` | prompt variants for the Claude Code shadows (`<spec>+<variant>` in `SHADOW_MODELS`) |
| `agent_test.py` | dry-run test of the agentic forecaster on recent questions |
| `gap_fill.py` | second research pass that verifies the briefing against primary sources (a shadow experiment) |
| `supervisor.py` | supervisor that reconciles the independent analyses of a question (a shadow experiment) |
| `analyze_results.py` | scores resolved forecasts, overall and per model |
| `numeric_replay.py` | compares the numeric CDF constructions on the bot's own questions |
| `forecast_replay.py` | replays the forecast step with frozen research on resolved questions, to compare models and prompt variants |
| `timetravel_agent.py` | the agentic forecaster with tools that only see the world before a question's forecast time (Google News before that day, Internet Archive captures, market data), so research can be replayed on resolved questions (`forecast_replay.py` model `tt55x`) |
| `claude_direct_replay.py` | the same replay with Claude models on the Anthropic API (batch, effort levels) |
| `reconcile_replay.py` | tests a reconciler step that settles member disagreements, on the same replay |
| `numeric_rules_replay.py` | tests numeric prompt rules (floors, more percentiles) on the same replay |
| `forecastbench_calibration.py` | measures calibration and the value of a market price in the prompt on resolved ForecastBench questions |
| `market_backtest.py` | scores the market baseline, and Claude with and without it, on resolved Market Pulse questions |
| `market_query_backtest.py` | the same for the single-series market questions of past MiniBench rounds |
| `market_calibration.py` | walk-forward calibration of `market_query.py` on past dates of several series, without LLM calls |
| `seats_replay.py` | scores ensembles of different sizes and aggregation rules from recorded replay answers, without new calls |
| `live_score.py` | scores the recorded forecasts of production (members, the reserve, shadows) against the published pool on resolved questions, without model or API calls |
| `variants.py` | the forecast each free variant (one standardization pass, the agent or Sonnet alone, the agent alone on numeric questions with B2's guards, other widenings, extremized binaries, the agent weighted 2 to 1, the agent alone on binaries when it opened the source, the members' pool where `AGENT_ALONE` published the agent alone) would publish, each step added to the forecast standing on what production publishes now (the board's titulars), rebuilt from the member records with production's pooling and CDF code, and the mechanism each one acts on in each question group |
| `shadow_board.py` | scores every variant of `variants.py` against the titular of each question group on resolved questions, offline, checks first that the rebuilt titular equals the published forecast, and proposes promote, keep or demote per variant and group by a skeptical posterior, one promotion per mechanism and per group, from 12 resolved questions for a free variant and 20 for a paid one, and only when neither the largest single win nor the largest single loss exceeds half the total gain; each challenger reads from the later of its own and the titular's clean date; a later `--titular` on the same group follows the earlier one, and each question is rebuilt with the titular in effect when it was published (`--titular NAME[:GROUP,...]@DATE` names what production publishes; `test_shadow_board.py` tests it on synthetic records) |
| `panel_score.py` | scores the offline panel experiments (the replayed agent, gap-fill, supervisor) against the pair |
| `coverage_check.py` | lists recently closed questions the bot did not forecast (runs at the end of each Actions run); with `--open MINUTES`, the questions open now for longer than that without a forecast |
| `watch.py` | the watch run by `watch.yml`: questions open without a forecast get an alert and, when no forecast run is in progress or queued, a new run |
| `test_base_rate_ab.py` | offline checks of `BINARY_BASE_RATE_AB`: which post ids get which base-rate lines, and that the binary prompt carries them at its own margin with the rest unchanged |
| `test_agent_alone.py` | offline checks of `AGENT_ALONE`, with doubles of every model: who is published and how each answer is recorded when the agent answers, fails, times out, cannot be parsed, is refused for credit or is not Opus; the publication path of each question type; `AGENT_TWICE`'s second run on numeric questions; and that `live_score.py` and `shadow_board.py` rebuild the published forecast from the new records (reads the cache of a prepared round, `logs/replay_r5` by default) |
| `test_watch.py` | offline tests of the watch, with doubles of the Metaculus API and of `gh` |
| `alerts.py` | opens a GitHub issue, assigned to the repository owner, when a run hides a problem: Anthropic credit exhausted, OpenRouter key low, a mode failing on every question, the Claude subscription's usage limit reached, the Claude Code credential rejected, questions closed without a forecast; and for the watch, questions open without a forecast and a forecast run past 330 minutes |
| `.github/workflows/forecast.yml` | scheduled runs |
| `.github/workflows/watch.yml` | the watch, every 30 minutes |

## License

MIT. See [LICENSE](LICENSE).
