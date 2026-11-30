---
name: phase
description: Start a build phase from docs/SPEC.md §5 — plan it, agree on it, implement it with tests, verify it, log the design decisions, and commit.
disable-model-invocation: true
argument-hint: "<phase number 1-8>"
---

We are starting **phase $ARGUMENTS** of docs/SPEC.md §5.

1. Re-read docs/SPEC.md (the phase row + the module sections it touches), CLAUDE.md, and docs/DESIGN.md.
   Inspect the current code so the plan builds on what exists.
2. Write a short plan: files to create/change, key design decisions (with the alternative you rejected),
   tests to add, and the "done when" check from the spec. List which parts are `TODO(human)` per the
   learning-mode rules in CLAUDE.md. **Stop and wait for my OK.**
3. Implement in small steps. Tests alongside the code, not after. Use context7 for library APIs.
4. For TODO(human) parts: write the tests and a docstring describing the contract and edge cases, then
   explain what I need to write and wait. When I say done, review my code like a senior engineer and run the tests.
5. Verify: `uv run pytest -m "not gpu" -q`, `uv run ruff check .`, `uv run mypy app`, plus the phase's
   "done when" check (e.g. curl, docker compose, kubectl). For phases touching async code, run the
   `concurrency-reviewer` subagent and address its findings.
6. Append to docs/DESIGN.md: decisions, rejected alternatives, known limitations.
7. Show me the diff summary and propose a conventional commit message; commit after I confirm.
8. Suggest I run `/quiz-me $ARGUMENTS`.
