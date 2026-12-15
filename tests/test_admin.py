"""The admin's local-time layer: storage stays UTC, the human reads and types his own clock.

Hermetic — the zone is monkeypatched rather than read from `.env`, so these assert the
conversion and not whichever machine runs them.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy.orm import Session
from wtforms import Form

from funnel import admin as admin_module
from funnel.admin import LocalDateTimeField, LocalTimeView, _local_datetime

ZONE = ZoneInfo("Europe/Podgorica")  # +02:00 in summer, +01:00 in winter


@pytest.fixture(autouse=True)
def _fixed_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(admin_module, "admin_zone", lambda: ZONE)


class _Form(Form):
    sent_at = LocalDateTimeField()


class _FormData(dict[str, str]):
    """The slice of the multidict protocol wtforms actually calls."""

    def getlist(self, key: str) -> list[str]:
        return [self[key]] if key in self else []


def _typed(value: str) -> datetime | None:
    data: Any = _Form(formdata=_FormData({"sent_at": value})).sent_at.data
    return data


def test_a_stored_instant_renders_as_the_local_wall_clock() -> None:
    form = _Form(data={"sent_at": datetime(2026, 8, 6, 19, 0, tzinfo=UTC)})
    assert form.sent_at._value() == "2026-08-06 21:00:00"


def test_a_typed_wall_clock_is_stored_as_the_instant_it_names() -> None:
    """The bug in one assertion: 21:00 on the human's watch is 19:00 UTC, not 21:00 UTC."""
    assert _typed("2026-08-06 21:00:00") == datetime(2026, 8, 6, 19, 0, tzinfo=UTC)


def test_the_round_trip_is_lossless() -> None:
    stored = datetime(2026, 8, 6, 19, 0, tzinfo=UTC)
    rendered = _Form(data={"sent_at": stored}).sent_at._value()
    assert _typed(rendered) == stored


def test_the_offset_follows_the_zone_not_a_constant() -> None:
    """Winter is +01:00 there. A hardcoded +02:00 would be wrong for half the year."""
    assert _typed("2026-12-06 21:00:00") == datetime(2026, 12, 6, 20, 0, tzinfo=UTC)


def test_a_naive_stored_value_is_read_as_utc() -> None:
    """As stored: every writer in the pipeline writes UTC, tzinfo or not."""
    form = _Form(data={"sent_at": datetime(2026, 8, 6, 19, 0)})
    assert form.sent_at._value() == "2026-08-06 21:00:00"


def test_the_list_view_spells_out_the_zone() -> None:
    """A bare "21:00" beside a UTC one elsewhere is how this bug started."""
    assert _local_datetime(datetime(2026, 8, 6, 19, 0, tzinfo=UTC)) == "2026-08-06 21:00 CEST"
    assert _local_datetime(datetime(2026, 12, 6, 19, 0, tzinfo=UTC)) == "2026-12-06 20:00 CET"


def test_every_registered_view_speaks_local_time() -> None:
    """One view left out would put two different clocks in front of the same human."""
    assert admin_module.admin.views
    for view in admin_module.admin.views:
        assert isinstance(view, LocalTimeView), f"{type(view).__name__} is not a LocalTimeView"


@pytest.mark.parametrize(
    "typed",
    [
        "2026-08-06 21:00",  # typed by hand, no seconds
        "2026-08-06 21:00 CEST",  # pasted from the detail view
        "2026-08-06T21:00",  # the HTML datetime-local shape
        " 2026-08-06 21:00:00 ",
    ],
)
def test_a_wall_clock_without_seconds_is_accepted(typed: str) -> None:
    """The detail view drops seconds; what it shows must survive a trip back through the form."""
    assert _typed(typed) == datetime(2026, 8, 6, 19, 0, tzinfo=UTC)


def test_what_the_detail_view_shows_parses_back_to_the_same_minute() -> None:
    stored = datetime(2026, 12, 6, 19, 0, tzinfo=UTC)
    assert _typed(_local_datetime(stored)) == stored


def test_a_zone_that_contradicts_the_date_is_refused() -> None:
    """CET in August is a typo; guessing which half was meant is how sent_at went wrong before."""
    form = _Form(formdata=_FormData({"sent_at": "2026-08-06 21:00 CET"}))
    assert form.sent_at.data is None
    assert not form.validate()
    assert "CEST" in form.sent_at.errors[0]


def test_the_form_offers_a_now_button_in_the_admin_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The button fills the zone the form parses, not whatever zone the browser is in."""
    monkeypatch.setattr(
        admin_module, "get_settings", lambda: type("S", (), {"admin_timezone": ZONE.key})()
    )
    html = str(_Form().sent_at())
    assert ">Now</button>" in html
    assert 'data-role="datetimepicker"' in html
    assert "&#34;Europe/Podgorica&#34;" in html
    assert ">Now</button>" not in str(_Form().sent_at(readonly=True))


class _RecordingSession:
    """Stands in for the admin's sessionmaker: records every statement a form runs, returns nothing."""

    class_ = Session  # sqladmin's sync/async switch reads this
    statements: list[Any]

    def __init__(self) -> None:
        self.statements = []

    def __call__(self, **_: Any) -> _RecordingSession:
        return self

    def __enter__(self) -> _RecordingSession:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, statement: Any) -> Any:
        self.statements.append(statement)
        return type(
            "R",
            (),
            {"scalars": lambda _: type("S", (), {"unique": lambda s: s, "all": lambda _: []})()},
        )()


def test_no_form_loads_the_postings_table_into_a_dropdown(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plain relationship field is filled with `SELECT * FROM <target>`, every row.

    For `jobs` that is 112k rows with an embedding and a description each: the Application form
    cost 8 s and +2.2 GB per open, and the admin grew to 4.4 GB over days (2026-12-15). A form
    may point at a posting, but only through `form_ajax_refs`, which loads a page at a time.
    """
    for view in admin_module.admin.views:
        recorder = _RecordingSession()
        monkeypatch.setattr(view, "session_maker", recorder)
        monkeypatch.setattr(view, "form", None)
        asyncio.run(view.scaffold_form())
        tables = {table.name for stmt in recorder.statements for table in stmt.get_final_froms()}
        assert "jobs" not in tables, f"{type(view).__name__} loads every posting into its form"


def test_the_posting_search_runs_and_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search behind the Application form's posting field returns a page, not the table.

    Also the regression that shipped with it: an `order_by` given as a bare clause made every
    lookup a 500, because sqladmin tests it for truth.
    """
    view = next(v for v in admin_module.admin.views if type(v).__name__ == "ApplicationAdmin")
    recorder = _RecordingSession()
    monkeypatch.setattr(
        view, "_run_query_sync", lambda stmt: recorder.statements.append(stmt) or []
    )
    asyncio.run(view._form_ajax_refs["job"].get_list("python"))
    (statement,) = recorder.statements
    assert statement._limit_clause is not None
