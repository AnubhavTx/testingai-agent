"""PII redaction middleware (T5.3, D7) — the compliance beat.

Masks personally-identifiable information so it never reaches the trace. The
demo shows a LangSmith trace where the customer's email comes back from
``get_profile`` as ``[REDACTED_EMAIL]`` instead of the raw value — redaction as
an off-the-shelf middleware, not bespoke log-scrubbing glue.

We use LangChain v1's built-in :class:`~langchain.agents.middleware.PIIMiddleware`
(the ADR's "use a built-in if available"), which handles ``email`` natively.
Scope is deliberately kept to email: it's the cleanest, most recognisable PII for
the demo, and a single middleware instance keeps the Studio graph tidy. Other
types (phone, etc.) are a one-line add — another ``PIIMiddleware`` instance, or a
custom ``detector`` callable on this one — if real coverage is ever needed.

**What we redact, and why only tool results.** Redaction is applied to
``tool_results`` (where the stored PII enters the conversation — e.g.
``get_profile``) but **not** to user input. Redacting input would also scrub the
new email out of "change my email to …", breaking the HITL write flow (T5.1) —
the model would never see the value to write. Tool-result redaction is the
surface the compliance beat actually demonstrates, and it leaves the write path
intact. ``before_model`` (where ``PIIMiddleware`` redacts tool results) rewrites
the message *in agent state*, so the masked value is what gets traced. See
``middleware/__init__.py`` for where this sits in the composed stack, and why
(T5.6 ordering rationale).
"""

from langchain.agents.middleware import PIIMiddleware

# Applied to tool results only (not input — see module docstring): masks the email
# that flows back from tools such as ``get_profile`` before it lands in the trace,
# while leaving the user's message intact so the HITL write flow can read it.
pii_email_middleware = PIIMiddleware(
    "email",
    strategy="redact",
    apply_to_input=False,
    apply_to_tool_results=True,
)
