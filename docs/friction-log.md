# Friction log

Honest, specific snags hit while building the Chinook support agent — what broke,
what surfaced it, and the lesson. (ADR T10.3 / narrative artifact.)

---

## 1. The HITL approval pauses, but Studio shows no Accept/Reject buttons

**Symptom.** Wired HITL write-gating with `HumanInTheLoopMiddleware(interrupt_on={"update_account": True})`.
Asking the agent to change an address **correctly paused** the run — but LangGraph
Studio showed **no approve/reject buttons**, just a generic resume-value box.

**What surfaced it.** I chased this hard: tried the standard middleware's interrupt
schema, then a hand-rolled middleware emitting the older `HumanInterrupt` schema
(the one the "Agent Inbox" widget is built for), as both a single object and a
list. **None** rendered buttons. Verifying via the `langgraph dev` API showed the
interrupt payload was exactly the documented shape, and that we were already on the
**latest** langgraph server stack — so it is *not* a version gap. The clickable
Accept/Reject widget is an **Agent Inbox** feature, not part of the local
`langgraph dev` Studio interrupt panel.

**Fix / lesson.** Keep the **standard `HumanInTheLoopMiddleware`** — idiomatic,
less code, and sync+async correct (the hand-rolled version introduced an
async-hook bug *and* a resume-parsing bug, both of which the official middleware
handles for free). Don't hand-roll HITL to chase a frontend feature the agent
can't control. Approve in Studio by entering the resume value in the box:
`{"decisions": [{"type": "approve"}]}` (reject: `{"decisions": [{"type": "reject"}]}`).
Meta-lesson: I burned hours chasing a button the Studio version simply doesn't
render — the right move was to confirm the payload is correct and move on.

---

## 2. After a refactor, the agent went silent in Studio

**Symptom.** Right after a HITL change and a `git pull`, the agent "returned
nothing" in Studio — no answer to even a simple read question.

**What surfaced it.** Booting a fresh `langgraph dev` printed
`WARNING: Port 2024 is already in use, using port 58883 instead` — a **stale
`langgraph dev` server was still running** from before the pull. A direct
programmatic invoke of the same graph answered perfectly ("You have 7 invoices"),
which isolated the problem to the *running server*, not the code. The structural
change that broke its hot-reload: a module had been turned into a **package**
(`middleware.py` → `middleware/`) — file-watchers handle that swap poorly.

**Fix / lesson.** After any **structural** change (files added/removed, a module
turned into a package), **fully restart `langgraph dev`** — don't trust hot-reload.
If state looks wrong, clear the local dev store (`rm -rf .langgraph_api/` — gitignored
pickles of threads/checkpoints) and start a fresh thread; old threads were written
against the previous graph and won't resume cleanly. Captured as the `just
studio-fresh` recipe. The tell was the port-in-use warning + "works
programmatically, fails in the server."

---

## 3. A typo in the HITL resume box poisons the thread irrecoverably

**Symptom.** At the address-change approval, I fat-fingered the resume value —
`{"decisions": [{"type": "blabla"}]}` — and got `Unexpected human decision`.
Fine, expected. But then **every** valid follow-up (`reject`, then `approve`) hit
the *same* error, still naming `blabla`. The thread was wedged: my corrections
were never evaluated.

**What surfaced it.** Reproduced it in a 20-line graph. The decision is consumed
by `HumanInTheLoopMiddleware._process_decision`, which **`raise`s a `ValueError`
for any unrecognized type** — *after* `interrupt()` has already returned, i.e.
after LangGraph committed my resume value to the checkpoint. So on the next
resume the stored `blabla` replays and raises again; the new value is never
looked at. The smoking gun: resuming with a valid `approve` still errored
`Unexpected human decision: blabla`. Time-travel doesn't fully save you either —
forking from the *interrupt* checkpoint replays the poison; only forking from the
**earliest** (`__start__`) checkpoint and re-running the input clears it. In
Studio the only reliable move is **start a new thread** (or `just studio-fresh`).

**Fix / lesson.** For the demo: nothing to change. This state is reachable *only*
via a malformed **human decision payload** typed into the raw resume box — itself
an artifact of the buttonless `langgraph dev` Studio (friction #1). A real HITL
frontend (Agent Inbox) emits structured approve/reject from buttons, so a human
can't type `blabla` in the first place. Note the scope precisely: a bug *in the
agent or in `update_account`* does **not** wedge the thread this way — that's an
ordinary tool error in a later node, retryable. Only an exception thrown
*between* `interrupt()` returning and the node completing (here: decision
validation) gets the resume value stuck. If we ever wanted belt-and-suspenders,
wrap the middleware to coerce/re-interrupt on an invalid decision instead of
raising — but that's code for a path a proper UI already prevents. Meta-lesson:
"unrecoverable thread" was really "one bad resume value is sticky"; the fix is a
new thread, and the production answer is buttons, not a textbox.