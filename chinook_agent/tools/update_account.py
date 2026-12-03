"""``update_account`` — a real, scoped write on the disposable copy (D4, D6).

The one tool that **mutates**, and the payoff for the human-in-the-loop demo
(the approval gate itself is added in T5.1; this ticket delivers the working
write). Like every account tool, identity comes from runtime context and is
**never** a model-fillable argument — the model supplies only the new field
*values*, never *whose* row is changed. The ``WHERE CustomerId = ?`` scoping
makes a cross-customer write impossible by construction (D5).

The ``UPDATE`` lands on a **disposable copy** of the database (D6,
:func:`chinook_agent.db.disposable_connection`); the canonical
``data/chinook.sqlite`` is only ever read, so demo runs reset cleanly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from chinook_agent import db
from chinook_agent.context import current_customer_id

# Editable profile fields, exposed to the model as snake_case argument names and
# mapped to their Customer columns. Deliberately excludes ``CustomerId`` (the
# identity — owned by runtime context, see D5) and ``SupportRepId`` (an internal
# assignment, not self-serve), so neither can be changed through this tool.
FIELD_COLUMNS: dict[str, str] = {
    "first_name": "FirstName",
    "last_name": "LastName",
    "company": "Company",
    "address": "Address",
    "city": "City",
    "state": "State",
    "country": "Country",
    "postal_code": "PostalCode",
    "phone": "Phone",
    "fax": "Fax",
    "email": "Email",
}


def _apply_update(
    customer_id: int,
    updates: dict[str, Any],
    *,
    dest: str | Path | None = None,
    source: str | Path | None = None,
) -> dict[str, Any]:
    """Apply ``updates`` to ``customer_id``'s row on the disposable copy (D6).

    ``updates`` maps snake_case field names (a subset of :data:`FIELD_COLUMNS`)
    to their new values. The write is scoped ``WHERE CustomerId = ?`` and runs
    against the disposable copy only — the canonical database is never touched.

    ``customer_id`` is an explicit argument so the scoping is unit-testable
    without a live runtime; the :func:`update_account` tool supplies it from
    runtime context, never from the model. Returns a before/after confirmation
    for exactly the changed fields.
    """
    if not updates:
        raise ValueError("no fields to update — provide at least one profile field")

    unknown = set(updates) - set(FIELD_COLUMNS)
    if unknown:
        raise ValueError(f"unknown profile field(s): {', '.join(sorted(unknown))}")

    columns = [FIELD_COLUMNS[field] for field in updates]
    select_cols = ", ".join(columns)

    with db.disposable_connection(dest, source=source) as conn:
        before = conn.execute(
            f"SELECT {select_cols} FROM Customer WHERE CustomerId = ?",  # noqa: S608 - columns are allowlisted
            [customer_id],
        ).fetchone()
        # Fail closed: a context customer that does not exist gets no write,
        # rather than a silently empty UPDATE reported as success.
        if before is None:
            raise PermissionError(f"no Customer row for customer_id={customer_id} (D5 fail-closed)")

        set_clause = ", ".join(f"{col} = ?" for col in columns)
        conn.execute(
            f"UPDATE Customer SET {set_clause} WHERE CustomerId = ?",  # noqa: S608 - columns are allowlisted
            [*updates.values(), customer_id],
        )
        conn.commit()

        after = conn.execute(
            f"SELECT {select_cols} FROM Customer WHERE CustomerId = ?",  # noqa: S608 - columns are allowlisted
            [customer_id],
        ).fetchone()

    return {
        "customer_id": customer_id,
        "updated_fields": list(updates),
        "before": {field: before[col] for field, col in zip(updates, columns, strict=True)},
        "after": {field: after[col] for field, col in zip(updates, columns, strict=True)},
    }


@tool
def update_account(
    first_name: str | None = None,
    last_name: str | None = None,
    company: str | None = None,
    address: str | None = None,
    city: str | None = None,
    state: str | None = None,
    country: str | None = None,
    postal_code: str | None = None,
    phone: str | None = None,
    fax: str | None = None,
    email: str | None = None,
) -> dict[str, Any]:
    """Update the signed-in customer's own profile (contact details).

    Pass only the fields to change; omit the rest. Updatable fields are the
    customer's name, company, mailing address (address, city, state, country,
    postal code), phone, fax, and email. Returns a before/after confirmation of
    exactly what changed. This is a write — there is no way to change another
    customer's record, and the customer being updated is always the signed-in
    one. Cannot change the customer id or assigned support rep.
    """
    # Collect only the fields the caller actually supplied; identity comes from
    # runtime context (current_customer_id), never from an argument.
    updates = {
        field: value
        for field, value in (
            ("first_name", first_name),
            ("last_name", last_name),
            ("company", company),
            ("address", address),
            ("city", city),
            ("state", state),
            ("country", country),
            ("postal_code", postal_code),
            ("phone", phone),
            ("fax", fax),
            ("email", email),
        )
        if value is not None
    }
    return _apply_update(current_customer_id(), updates)
