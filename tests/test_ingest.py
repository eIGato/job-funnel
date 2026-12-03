"""The `ingest` run's boundaries: fetch with no transaction open, store per source, hook after.

Hermetic like the rest of the suite: the database half (`enabled_sources`, `store_postings`) is
injected, so what is pinned here is the order of the steps and what each failure does to the
ones after it. The SQL itself is tested against Postgres in `tests/db/test_ingest_db.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from funnel import adapters
from funnel.ingest import SourceRef, _lock_source, _rows, run_ingest
from funnel.models import ApplyChannel, Job, _fill_apply_channel, _fill_content_hash
from funnel.schemas import NormalizedJob

if TYPE_CHECKING:
    from collections.abc import Sequence


def _job(n: int, **kw: object) -> NormalizedJob:
    return NormalizedJob(
        url=f"https://example.com/jobs/{n}",  # type: ignore[arg-type]
        company="Acme",
        title=f"Engineer {n}",
        **kw,  # type: ignore[arg-type]
    )


class _Adapter(adapters.BaseAdapter):
    name = "fake"

    def __init__(
        self, ref: SourceRef, log: list[str], *, fetch_error: bool = False, hook_error: bool = False
    ) -> None:
        super().__init__(ref.config)
        self.ref, self.log = ref, log
        self.fetch_error, self.hook_error = fetch_error, hook_error

    async def fetch(self) -> list[NormalizedJob]:
        self.log.append(f"fetch {self.ref.name}")
        if self.fetch_error:
            raise TimeoutError("board down")
        return [_job(1), _job(2)]

    async def on_committed(self) -> str | None:
        self.log.append(f"hook {self.ref.name}")
        if self.hook_error:
            raise RuntimeError("quota")
        return f"tidied {self.ref.name}"


def _refs(*names: str) -> list[SourceRef]:
    return [SourceRef(id=i, name=name, config={}) for i, name in enumerate(names, 1)]


def test_each_source_is_fetched_then_stored_then_hooked_in_turn() -> None:
    """Store is its own step per source, so the hook only ever follows that source's commit."""
    log: list[str] = []

    def store(source_id: int, fetched: Sequence[NormalizedJob]) -> int:
        log.append(f"store {source_id} ({len(fetched)})")
        return len(fetched)

    outcomes = run_ingest(
        sources=lambda: _refs("a", "b"), store=store, build=lambda ref: _Adapter(ref, log)
    )

    assert log == ["fetch a", "store 1 (2)", "hook a", "fetch b", "store 2 (2)", "hook b"]
    assert [(o.name, o.status, o.fetched, o.new, o.note) for o in outcomes] == [
        ("a", "stored", 2, 2, "tidied a"),
        ("b", "stored", 2, 2, "tidied b"),
    ]


def test_a_failed_store_skips_that_sources_hook_and_not_the_next_source() -> None:
    """The hook may Trash the mail the postings came from, so it must never follow a rollback."""
    log: list[str] = []

    def store(source_id: int, fetched: Sequence[NormalizedJob]) -> int:
        if source_id == 1:
            raise RuntimeError("deadlock detected")
        return 1

    outcomes = run_ingest(
        sources=lambda: _refs("a", "b"), store=store, build=lambda ref: _Adapter(ref, log)
    )

    assert "hook a" not in log and "hook b" in log
    assert (outcomes[0].status, outcomes[0].error) == (
        "store_failed",
        "RuntimeError: deadlock detected",
    )
    assert outcomes[1].status == "stored"


def test_a_source_disabled_during_its_fetch_stores_nothing_and_is_not_hooked() -> None:
    log: list[str] = []

    outcomes = run_ingest(
        sources=lambda: _refs("a"), store=lambda *_: None, build=lambda ref: _Adapter(ref, log)
    )

    assert log == ["fetch a"]
    assert (outcomes[0].status, outcomes[0].fetched, outcomes[0].new) == ("gone", 2, 0)


def test_a_failed_fetch_stores_nothing_and_the_run_goes_on() -> None:
    log: list[str] = []
    stored: list[int] = []

    def build(ref: SourceRef) -> adapters.BaseAdapter:
        return _Adapter(ref, log, fetch_error=ref.name == "a")

    outcomes = run_ingest(
        sources=lambda: _refs("a", "b"),
        store=lambda source_id, _f: stored.append(source_id) or 0,
        build=build,
    )

    assert stored == [2]
    assert (outcomes[0].status, outcomes[0].error) == ("failed", "TimeoutError: board down")


def test_an_empty_fetch_still_goes_through_the_store() -> None:
    """The store is what learns the source is still enabled, and the hook can Trash mail."""
    seen: list[int] = []

    class _Empty(_Adapter):
        async def fetch(self) -> list[NormalizedJob]:
            return []

    run_ingest(
        sources=lambda: _refs("a"),
        store=lambda source_id, fetched: seen.append(len(fetched)) or None,
        build=lambda ref: _Empty(ref, []),
    )

    assert seen == [0]


def test_a_failed_hook_keeps_the_stored_count() -> None:
    outcomes = run_ingest(
        sources=lambda: _refs("a"),
        store=lambda _s, fetched: len(fetched),
        build=lambda ref: _Adapter(ref, [], hook_error=True),
    )

    assert (outcomes[0].status, outcomes[0].new) == ("stored", 2)
    assert (outcomes[0].note, outcomes[0].note_failed) == ("quota", True)


def test_insert_rows_fill_what_the_orm_hooks_would() -> None:
    """A Core insert skips `before_insert`, so the rows must carry the same derived values."""
    telegram = _job(3, apply_channel=ApplyChannel.EMAIL)
    rows = _rows(7, [_job(1), _job(1), telegram])

    assert len(rows) == 2, "a posting repeated within one batch is one row"
    orm = Job(source_id=7, company="Acme", title="Engineer 1", url="https://example.com/jobs/1")
    _fill_content_hash(None, None, orm)
    _fill_apply_channel(None, None, orm)
    assert rows[0]["content_hash"] == orm.content_hash
    assert rows[0]["apply_channel"] == orm.apply_channel == ApplyChannel.FORM
    assert rows[1]["apply_channel"] == ApplyChannel.EMAIL, "an adapter's channel is kept"


def test_the_source_is_locked_key_share_and_not_no_key_update() -> None:
    """FOR NO KEY UPDATE would block the admin's toggle of the source for the whole insert."""
    from sqlalchemy.dialects import postgresql

    sql = str(_lock_source(1).compile(dialect=postgresql.dialect()))

    assert sql.rstrip().endswith("FOR KEY SHARE")
