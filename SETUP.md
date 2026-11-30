# Claude Code setup for this project

## 1. Drop the kit into your repo
Copy these into the root of `inference-server/`:
```
CLAUDE.md                     # project memory: commands, rules, learning mode
docs/SPEC.md                  # the refined spec (v2)
.claude/settings.json         # permissions + hooks (commit this; team-shared)
.claude/hooks/*.sh            # ruff-on-edit, fast-tests-on-stop
.claude/agents/*.md           # concurrency-reviewer, bench-analyst subagents
.claude/skills/*/SKILL.md     # /phase, /bench, /k8s-up, /quiz-me
```
Then run `chmod +x .claude/hooks/*.sh`, and create an empty `docs/DESIGN.md` and `docs/LEARNING.md`.
The hooks need `uv` and `python3` on your PATH.

## 2. Plugins (run inside Claude Code)
```
/plugin install context7@claude-plugins-official           # current docs for FastAPI, transformers, k8s
/plugin install pyright-lsp@claude-plugins-official        # type errors right after each edit (needs `pyright` binary: `uv tool install pyright` or `npm i -g pyright`)
/plugin install learning-output-style@claude-plugins-official   # Claude asks YOU to write key pieces
/plugin install commit-commands@claude-plugins-official    # /commit-commands:commit, push, PR
/plugin install pr-review-toolkit@claude-plugins-official  # multi-agent review before you merge
/plugin install security-guidance@claude-plugins-official  # flags vulns as code is written
/plugin install github@claude-plugins-official            # optional: issues/PRs from Claude
```
Use **learning-output-style** during phases 2–4 (batching, backpressure, registry). Switch to
**explanatory-output-style** for the infrastructure phases, where you want explanations without having
to write every line. Disable one with `/plugin disable <name>@claude-plugins-official`.

If `claude-plugins-official` isn't found, run `/plugin marketplace add anthropics/claude-plugins-official` first.

## 3. Daily workflow
1. `/phase 1`. Claude plans; you approve; it builds with tests. Use **Shift+Tab → plan mode** if you
   want to iterate on the plan before any edits.
2. Write the `TODO(human)` parts yourself. Claude reviews them.
3. Run the `concurrency-reviewer` subagent after any async change (Claude usually does this automatically).
4. `/quiz-me` at the end of each phase.
5. `/clear` between phases to keep context clean. CLAUDE.md and SPEC.md reload automatically.
6. `/bench E1` … `/bench E4`, then `/k8s-up demo` for E5. The `bench-analyst` subagent writes the README tables.

## 4. What each piece does for you
| Piece | Resume value | Learning value |
|---|---|---|
| CLAUDE.md hard rules | Keeps the code idiomatic (no blocking loop, env config, honest numbers) | Rules come with their reasons |
| ruff hook + pyright-lsp | Clean, typed code | Immediate feedback |
| Stop hook (fast tests) | Claude can't say "done" while tests are red | — |
| concurrency-reviewer | Catches the bugs interviewers probe for | Teaches failure modes |
| /bench + bench-analyst | Reproducible, defensible numbers | Teaches benchmarking hygiene |
| /phase + learning style | Steady, committed progress | You write the core yourself |
| /quiz-me | — | Interview rehearsal on your own code |

## 5. Optional: GitHub
Create the repo and push after phase 1. CI comes in phase 8, but adding it early is fine. Pin the README to show
the Grafana screenshot and the E1/E2 charts near the top.
