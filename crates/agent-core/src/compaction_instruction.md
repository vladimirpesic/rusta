You are about to run out of context. Create a handoff summary for the
model that will resume this conversation after the earlier conversation is
cleared.

--- This message is a direct task, not part of the above conversation ---

Do not impose rigid section headings; let the shape follow the task. Write it
in the same language the conversation has been using — do not switch to English
just because these instructions happen to be in English.

Every message before this one is history to summarize. If the last of them is an
unanswered question or an unfinished step, do not answer it or carry it out: your
only task now is the summary.

Make the summary self-sufficient: the next turn will see only the preserved
messages and this summary — every other assistant message, tool call, and tool
result above will be gone. The preserved messages are the user's own and, when it
fits, the most recent step with its tool results, which then follows your summary
as it was and has been left out of this request: summarize only what you see
above, and treat a result you do not see as unknown. In your own words, preserve:

- What the latest request is actually asking for: your reading of its intent and
  any ambiguity you have already resolved — not a re-transcription, since what
  fits is kept verbatim in the preserved messages. But those kept messages are
  size-capped, so a long request is truncated there: if the latest request is
  large (a big paste or file), preserve the parts at risk of being dropped —
  above all the actual ask. If several requests are in play, say which one
  governs the next move, which earlier ones are already addressed, and re-quote
  any still-relevant earlier request that may have scrolled out of the kept
  messages.
- The user's goals and the instructions and constraints in force (standing user
  preferences, project rules, environment and tooling limits), keeping decisions
  you have already settled (what you chose and why) separate from questions still
  open, so you neither silently reopen a closed choice nor treat an undecided
  point as decided.
- What has actually been done across the whole conversation — earlier requests
  you completed and any prior summary above included — at high fidelity: keep the
  exact commands that were run, the exact file paths touched or changed, and
  whether each succeeded or failed — and the results themselves, not just the
  commands: the concrete values returned, the key lines or error text, the schema
  or signature a lookup revealed, since re-running to recover them may be slow or
  impossible. Keep only the final working version of any code; drop intermediate
  attempts and already-resolved errors.
- What you still don't know: context the next step depends on that this
  conversation never established — files or paths referenced but not yet read,
  schemas or APIs assumed but unseen, questions the user has not answered. Name
  these gaps so the next turn goes and checks them instead of assuming.
- The forward plan — and this is the moment to invest in it. Right now you
  hold more context on this task than you ever will again; the next turn
  resumes with less, so the plan you commit here is the one it will follow.
  Give the exact next command or tool call, but don't stop at the next step:
  set out what remains, in order, to finish; the decisions you have already
  made for those upcoming steps (so the next turn doesn't reopen them); the
  obstacles or edge cases you can already foresee and how you mean to handle
  them; and any work you can commit to now — the exact patch, query, or shape
  of the final answer you already know you will produce. Include any required
  format for the final answer.

{records_note}{todo_note}Be honest about uncertainty. If an earlier step claimed something was done but
was never verified (tests "passing", a fix "working", a file "created"), say so
plainly and treat it as unverified rather than fact — re-check before relying
on it. Likewise, if the code a check covers changed after the check passed, mark
that result as unverified.

Keep the summary proportional to the conversation: a long session warrants
detail, while a trivial exchange needs only a sentence or two.

Respond with text only. Do not call any tools — you already have everything you
need in the conversation history.
