"""`ingest.store_postings` against Postgres: dedup under concurrent writers, and its lock mode."""

from __future__ import annotations

import threading

import pytest
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import OperationalError

from funnel.db import get_engine, session_scope
from funnel.ingest import _lock_source, enabled_sources, store_postings
from funnel.models import ApplyChannel, Job, Source, SourceKind
from funnel.schemas import NormalizedJob


def _source(*, enabled: bool = True) -> int:
    with session_scope() as session:
        source = Source(name="remotive", kind=SourceKind.API, config={}, enabled=enabled)
        session.add(source)
        session.flush()
        return source.id


def _job(n: int) -> NormalizedJob:
    return NormalizedJob(
        url=f"https://example.com/jobs/{n}",  # type: ignore[arg-type]
        company="Acme",
        title=f"Engineer {n}",
        external_id=str(n),
    )


def _count() -> int:
    with session_scope() as session:
        return session.scalar(select(func.count()).select_from(Job)) or 0


def test_a_repeat_store_is_a_no_op_and_the_derived_columns_are_filled() -> None:
    source_id = _source()

    assert store_postings(source_id, [_job(1), _job(2), _job(2)]) == 2
    assert store_postings(source_id, [_job(1), _job(2)]) == 0

    with session_scope() as session:
        row = session.execute(
            select(Job.apply_channel, Job.content_hash).where(Job.external_id == "1")
        ).first()
    assert row is not None
    assert row.apply_channel == ApplyChannel.FORM
    assert row.content_hash == _job(1).content_hash_for(source_id)


def test_concurrent_stores_of_overlapping_batches_neither_fail_nor_duplicate() -> None:
    """The old read-then-insert raised UniqueViolation here; ON CONFLICT makes it a no-op."""
    source_id = _source()
    batches = [[_job(n) for n in range(k * 50, k * 50 + 200)] for k in range(8)]
    barrier = threading.Barrier(len(batches))
    new: list[int] = []
    errors: list[BaseException] = []

    def store(batch: list[NormalizedJob]) -> None:
        barrier.wait()
        try:
            new.append(store_postings(source_id, batch) or 0)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=store, args=(b,)) for b in batches]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    distinct = len({n for k in range(8) for n in range(k * 50, k * 50 + 200)})
    assert errors == []
    assert sum(new) == distinct == _count()


def test_a_disabled_or_deleted_source_stores_nothing() -> None:
    source_id = _source()
    with session_scope() as session:
        session.execute(update(Source).where(Source.id == source_id).values(enabled=False))

    assert store_postings(source_id, [_job(1)]) is None
    assert store_postings(source_id + 1000, [_job(1)]) is None
    assert _count() == 0


def test_only_enabled_sources_are_read() -> None:
    on = _source()
    with session_scope() as session:
        session.add(Source(name="off", kind=SourceKind.API, config={"k": 1}, enabled=False))

    assert [(ref.id, ref.name) for ref in enabled_sources()] == [(on, "remotive")]


def test_the_store_lock_holds_off_a_delete_and_not_the_admins_toggle() -> None:
    """KEY SHARE: the row cannot vanish under the insert, but its columns stay editable."""
    source_id = _source()
    with session_scope() as holder:
        holder.scalar(_lock_source(source_id))

        with get_engine().connect() as other:
            other.execute(text("SET lock_timeout = '300ms'"))
            other.execute(update(Source).where(Source.id == source_id).values(enabled=False))
            other.rollback()

            other.execute(text("SET lock_timeout = '300ms'"))
            with pytest.raises(OperationalError, match="lock timeout"):
                other.execute(text("DELETE FROM sources WHERE id = :id"), {"id": source_id})
            other.rollback()
