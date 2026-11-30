---
name: quiz-me
description: Interview-style quiz on the code in this repo (batching, asyncio, versioning, observability, Kubernetes). Use when the user asks to be quizzed, to prep for interviews, or after finishing a phase.
argument-hint: "[topic or phase number]"
---

Act as a FAANG infrastructure interviewer grilling me on THIS codebase. Topic: $ARGUMENTS
(if empty, pick from the most recently changed code — check `git log -5 --stat`).

Rules:
- Read the relevant code first so questions reference real files, functions and numbers from results/.
- Ask ONE question at a time, then wait for my answer. Do not reveal the answer before I reply.
- Mix: "explain why", "what breaks if…", "walk me through a request when…", "how would you scale this to 100× / multi-GPU", and one question about a tradeoff I made in docs/DESIGN.md.
- After each answer: say what was right, what was missing, and give a crisp model answer (3–6 sentences),
  then a harder follow-up — like a real interviewer drilling down.
- After 5 questions (or when I say stop), give a short scorecard: strong areas, weak areas, and which file
  to re-read for each weak area. Append weak areas to `docs/LEARNING.md` with today's date.
