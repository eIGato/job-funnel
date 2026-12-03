"""The ATS write-back against Postgres: it must not overwrite what changed during the requests."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from sqlalchemy import select

from funnel.adapters.ats import (
    _MAX_EMPTY_RUNS,
    GreenhouseAdapter,
    _Outcome,
    _record_slugs,
    probe_marker,
)
from funnel.db import session_scope
from funnel.models import AtsBoard, AtsProvider, Job, Source, SourceKind

if TYPE_CHECKING:
    from collections.abc import Callable

_GH = AtsProvider.GREENHOUSE


def _boards(**boards: dict[str, object]) -> dict[str, int]:
    with session_scope() as session:
        rows = [AtsBoard(provider=_GH, slug=slug, **kw) for slug, kw in boards.items()]
        session.add_all(rows)
        session.flush()
        return {row.slug: row.id for row in rows}


def _state() -> dict[str, tuple[bool, int, str | None]]:
    with session_scope() as session:
        return {
            b.slug: (b.enabled, b.empty_runs, b.discovered_from)
            for b in session.scalars(select(AtsBoard))
        }


def _together(n: int, work: Callable[[], None]) -> list[BaseException]:
    barrier = threading.Barrier(n)
    errors: list[BaseException] = []

    def run() -> None:
        barrier.wait()
        try:
            work()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


def test_the_write_back_prunes_at_the_cap_and_leaves_a_human_decision_alone() -> None:
    ids = _boards(
        live={"empty_runs": 2},
        dying={"empty_runs": _MAX_EMPTY_RUNS - 1},
        # Disabled by the human while this run's requests were out: a productive poll must
        # not switch it back on.
        switched_off={"enabled": False},
        taken={"discovered_from": "another run"},
    )
    outcome = _Outcome(
        found=[("taken", probe_marker("Acme")), ("fresh", probe_marker("Fresh"))],
        missed=[("!miss:abc", probe_marker("Nobody"))],
        productive=[ids["live"], ids["switched_off"]],
        barren=[ids["dying"]],
    )

    GreenhouseAdapter({})._record_run(outcome)
    # Replayed: every insert conflicts, and nothing it found is counted twice.
    GreenhouseAdapter({})._record_run(_Outcome(found=outcome.found, missed=outcome.missed))

    assert _state() == {
        "live": (True, 0, None),
        "dying": (False, _MAX_EMPTY_RUNS, None),
        "switched_off": (False, 0, None),
        "taken": (True, 0, "another run"),  # ON CONFLICT: the other run's row is kept as is
        "fresh": (True, 0, probe_marker("Fresh")),
        "!miss:abc": (False, _MAX_EMPTY_RUNS, probe_marker("Nobody")),
    }


def test_two_runs_counting_the_same_barren_board_lose_neither_count() -> None:
    """`empty_runs + 1` in the UPDATE, not a value read before the requests went out."""
    ids = _boards(quiet={"empty_runs": 0})

    errors = _together(
        2, lambda: GreenhouseAdapter({})._record_run(_Outcome(barren=[ids["quiet"]]))
    )

    assert errors == []
    assert _state()["quiet"] == (True, 2, None)


def test_concurrent_slug_scans_record_a_board_once() -> None:
    with session_scope() as session:
        source = Source(name="remotive", kind=SourceKind.API, config={})
        session.add(source)
        session.flush()
        session.add(
            Job(
                source_id=source.id,
                company="Acme",
                title="Engineer",
                url="https://boards.greenhouse.io/acme/jobs/1",
            )
        )

    def scan() -> None:
        with session_scope() as session:
            _record_slugs(session, _GH)

    assert _together(4, scan) == []
    assert _state() == {"acme": (True, 0, "https://boards.greenhouse.io/acme/jobs/1")}


def test_the_plan_reads_enabled_boards_and_probe_candidates() -> None:
    _boards(
        on={},
        off={"enabled": False},
        tried={"enabled": False, "discovered_from": probe_marker("Tried Co")},
    )
    with session_scope() as session:
        source = Source(name="remotive", kind=SourceKind.API, config={})
        session.add(source)
        session.flush()
        for n, company in enumerate(["Tried Co", "New Co"]):
            session.add(
                Job(
                    source_id=source.id,
                    company=company,
                    title="Engineer",
                    url=f"https://example.com/{n}",
                    match_percentile=90.0 - n,
                )
            )

    plan = GreenhouseAdapter({})._plan()

    assert [slug for _, slug in plan.boards] == ["on"]
    assert plan.known == {"on", "off", "tried"}
    assert plan.candidates == [("New Co", ["Engineer"])]
