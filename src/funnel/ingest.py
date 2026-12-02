"""The `ingest` run: fetch every enabled source, store what is new, then let each source tidy up.

A service, not a CLI body, so the transaction boundaries are visible in one place. The rule they
follow is the one `replies/scan.py` follows: **no transaction is open across a call to a source.**
`ingest` used to fetch every source inside one session, so a connection and a transaction stayed
open for the whole run — minutes of HTTP and Gmail — and the first database error after the
twentieth source rolled back the nineteen before it. Now, per source:

1. **Fetch**, with no transaction open. The sources themselves were read up front in one
   snapshot and are handled as plain values (`SourceRef`), not as rows of a live session.
2. **Store**, in a transaction of its own: the source row is re-read `FOR KEY SHARE` — it cannot
   be deleted under the insert, and a source the human disabled or deleted while it was being
   fetched stores nothing — and the postings go in with `INSERT … ON CONFLICT (content_hash) DO
   NOTHING RETURNING`, so a second `ingest` running alongside cannot make this one fail on the
   unique key (it used to: "known" was read first and inserted after).
3. **After the commit**, the adapter's `on_committed` hook — Gmail's alert Trash, the one
   irreversible side effect on a source — and only for a source whose postings did commit.

One source failing, at any of the three steps, is reported and does not stop the others.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from funnel import adapters
from funnel.db import session_scope, snapshot_scope
from funnel.models import Job, Source, detect_apply_channel

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from sqlalchemy import Select

    from funnel.schemas import NormalizedJob

#: Rows per INSERT. A Gmail run fetches ~1,300 postings and Postgres caps one statement at
#: 65,535 bind parameters; at eleven columns a row that is ~5,900 rows, so this leaves headroom.
_CHUNK = 1000


@dataclass(frozen=True)
class SourceRef:
    """What a run needs of a `Source` row, detached from any session."""

    id: int
    name: str
    config: dict[str, Any]


type Status = Literal["stored", "not_implemented", "failed", "gone", "store_failed"]


@dataclass
class SourceOutcome:
    """One source's run. `note` is the post-commit hook's report, or why the hook failed."""

    name: str
    status: Status
    fetched: int = 0
    new: int = 0
    error: str | None = None
    note: str | None = None
    note_failed: bool = False


def enabled_sources() -> list[SourceRef]:
    with snapshot_scope() as session:
        return [
            SourceRef(id=s.id, name=s.name, config=dict(s.config))
            for s in session.scalars(
                select(Source).where(Source.enabled.is_(True)).order_by(Source.id)
            )
        ]


def store_postings(source_id: int, fetched: Sequence[NormalizedJob]) -> int | None:
    """Insert the postings this source does not have yet, in one transaction.

    Returns how many were new, or None when the source was deleted or disabled while it was
    being fetched — the human's later decision wins over the fetch that started before it.
    """
    rows = _rows(source_id, fetched)
    with session_scope() as session:
        enabled = session.scalar(_lock_source(source_id))
        if not enabled:
            return None
        new = 0
        for start in range(0, len(rows), _CHUNK):
            inserted = session.scalars(
                insert(Job)
                .values(rows[start : start + _CHUNK])
                .on_conflict_do_nothing(index_elements=[Job.content_hash])
                .returning(Job.id)
            )
            new += len(inserted.all())
        return new


def _lock_source(source_id: int) -> Select[tuple[bool]]:
    """The source's `enabled`, read `FOR KEY SHARE`: it cannot be deleted under the insert.

    `read=True` is what makes this KEY SHARE. `key_share=True` alone renders FOR NO KEY UPDATE,
    which would block the admin from toggling the source for as long as the insert runs —
    measured on Postgres 18, and pinned by a test on the rendered SQL.
    """
    return (
        select(Source.enabled)
        .where(Source.id == source_id)
        .with_for_update(read=True, key_share=True)
    )


def _rows(source_id: int, fetched: Sequence[NormalizedJob]) -> list[dict[str, Any]]:
    """One insert row per distinct posting — a source can repeat a posting within one batch.

    A Core insert skips the ORM's `before_insert` hooks, so both derived columns are filled here
    with the same functions the hooks use: the content hash (what dedup keys on) and the apply
    channel, which an adapter may know better than the URL does (Telegram), so it is derived
    only when the adapter left it empty.
    """
    rows: dict[str, dict[str, Any]] = {}
    for item in fetched:
        content_hash = item.content_hash_for(source_id)
        if content_hash in rows:
            continue
        url = str(item.url)
        rows[content_hash] = {
            "source_id": source_id,
            "external_id": item.external_id,
            "url": url,
            "company": item.company,
            "title": item.title,
            "description": item.description,
            "location": item.location,
            "is_remote": item.is_remote,
            "posted_at": item.posted_at,
            "apply_channel": item.apply_channel or detect_apply_channel(url),
            "content_hash": content_hash,
        }
    return list(rows.values())


def _error(exc: Exception) -> str:
    # The type as well as the text: an httpx timeout stringifies to "", and "teletype: ERROR"
    # on five runs running said nothing about why.
    return f"{type(exc).__name__}: {exc}"


def run_ingest(
    *,
    sources: Callable[[], list[SourceRef]] = enabled_sources,
    store: Callable[[int, Sequence[NormalizedJob]], int | None] = store_postings,
    build: Callable[[SourceRef], adapters.BaseAdapter] = adapters.get_adapter,
) -> list[SourceOutcome]:
    """Every enabled source, one at a time. Collaborators are injected so a test can fake them."""
    outcomes: list[SourceOutcome] = []
    for ref in sources():
        outcomes.append(outcome := SourceOutcome(name=ref.name, status="stored"))
        try:
            adapter = build(ref)
            fetched = asyncio.run(adapter.fetch())
        except NotImplementedError as exc:
            outcome.status, outcome.error = "not_implemented", str(exc)
            continue
        except Exception as exc:  # one broken source must not sink the whole run
            outcome.status, outcome.error = "failed", _error(exc)
            continue
        outcome.fetched = len(fetched)

        try:
            # Even when nothing was fetched: the store is also what learns whether the source is
            # still enabled, and the hook that follows can Trash mail.
            new = store(ref.id, fetched)
        except Exception as exc:  # rolled back: this source only, and its hook does not run
            outcome.status, outcome.error = "store_failed", _error(exc)
            continue
        if new is None:
            outcome.status = "gone"
            continue
        outcome.new = new

        # Only because the store committed: this is where an adapter may have a side effect on
        # its source that a rollback could not take back (BaseAdapter.on_committed).
        try:
            outcome.note = asyncio.run(adapter.on_committed())
        except Exception as exc:  # housekeeping must not fail a run whose postings are saved
            outcome.note, outcome.note_failed = str(exc), True
    return outcomes


__all__ = ["SourceOutcome", "SourceRef", "enabled_sources", "run_ingest", "store_postings"]
