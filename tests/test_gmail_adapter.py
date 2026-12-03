"""Parser tests for the Gmail alert adapter.

These run fully offline against redacted .eml fixtures (real board markup, synthetic
postings, no personal data). The `parse_message`/`parse_raw_email` seam is pure, so the
OAuth flow and the Gmail network calls in `fetch()` are never touched here.

The point the fixtures guard: parsing keys on the job-link shapes and the per-card layout,
never on the subject or greeting. The LinkedIn fixture keeps the one-off "has been created"
subject on purpose — a later "new jobs" email must parse the same way.
"""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path

import pytest

from funnel.adapters import registry
from funnel.adapters.gmail import GmailAlertsAdapter, parse_message, parse_raw_email

FIXTURES = Path(__file__).parent / "fixtures" / "emails"


def _jobs(name: str):
    return parse_raw_email((FIXTURES / f"{name}.eml").read_bytes())


def test_hh_extracts_company_location_and_skips_salary() -> None:
    jobs = _jobs("hh")
    assert len(jobs) == 2
    first = jobs[0]
    assert first.title == "Senior Python Developer"
    assert first.company == "Acme Robotics"  # the salary lines above it were skipped
    assert first.location is not None and first.location.startswith("Belgrade")
    assert first.is_remote is True
    assert str(first.url) == "https://hh.ru/vacancy/100000001"  # query stripped
    assert first.external_id == "100000001"
    # The second posting has no salary block and is not marked remote.
    assert jobs[1].company == "Globex LLC"
    assert jobs[1].is_remote is False


def test_habr_reads_labelled_fields_and_decodes_the_tracking_link() -> None:
    jobs = _jobs("habr")
    assert len(jobs) == 2
    first = jobs[0]
    assert first.company == "Raft Digital"
    assert first.location == "Moscow, Saint Petersburg"
    assert first.is_remote is True
    assert "Golang" in first.description  # skills line becomes the description
    assert str(first.url) == "https://career.habr.com/vacancies/1000200001"
    # A remote-only posting carries no city.
    assert jobs[1].location is None
    assert jobs[1].is_remote is True


def test_linkedin_splits_company_and_reads_remote_from_location() -> None:
    jobs = _jobs("linkedin")
    assert len(jobs) == 2
    first = jobs[0]
    assert first.company == "Gurtam"
    assert first.location == "Poland"
    assert first.is_remote is False
    assert str(first.url) == "https://www.linkedin.com/jobs/view/4400000001"
    # The empty logo anchor shares the job id; it must not create a second, title-less card.
    assert jobs[1].company == "Helprise"
    assert jobs[1].is_remote is True  # "Remote (Europe)"


def test_wellfound_reads_the_plaintext_body_not_the_opaque_html_links() -> None:
    # Wellfound's HTML wraps each posting in a link-less tracking redirect; the real URL and id
    # live only in text/plain. Parsing must come from there.
    jobs = _jobs("wellfound")
    assert len(jobs) == 3
    first = jobs[0]
    assert first.title == "Senior Python Engineer"
    # Title and company share a line in this layout, separated by nothing but two spaces.
    assert first.company == "Nimbus Labs"
    assert first.is_remote is True
    assert first.location == "Berlin, Lisbon, Remote"  # "Remote only, " prefix stripped
    assert str(first.url) == "https://wellfound.com/jobs/4468480-senior-python-engineer"
    assert first.external_id == "4468480"
    # The per-recipient `?utm_content=` tracking is cut off rather than stored.
    assert "utm_content" not in str(first.url)
    # A single-city, non-remote posting keeps its city and is not flagged remote. Its pay is
    # quoted in rupees and its equity as a percentage; neither may leak into the location, and
    # neither may Wellfound's "Our take" blurb, which sits in the same card.
    assert jobs[1].company == "Orbital Freight"
    assert jobs[1].location == "Amsterdam"
    assert jobs[1].is_remote is False
    # A card with no location at all yields none, rather than the years-of-experience segment.
    assert jobs[2].company == "District Cyber"
    assert jobs[2].location is None
    # The slug names the posting this one was cloned from and disagrees with the title on the
    # card. It is kept as sent: the page resolves on the id, and guessing a slug is worse.
    assert str(jobs[2].url) == "https://wellfound.com/jobs/4507438-senior-ml-engineer-clone"
    assert jobs[2].external_id == "4507438"


def test_wellfound_still_reads_the_layout_it_used_before_august_2026() -> None:
    """Both templates are in circulation from the same address, interleaved by date.

    Wellfound began rolling the new one out on 2026-08-05 and was still sending the old one on
    08-19. The parser read only the old shape until 2026-08-22, so nine alerts back to 07-23
    yielded nothing; this pins the old shape down so fixing that did not trade one for the other.
    """
    jobs = _jobs("wellfound_legacy")
    assert len(jobs) == 2
    first = jobs[0]
    assert first.title == "Senior Python Engineer"
    assert first.company == "Nimbus Labs"  # taken from the "Company / N Employees" line
    assert first.is_remote is True
    assert first.location == "Berlin, Lisbon, Remote"
    assert (
        str(first.url)
        == "https://wellfound.com/jobs?job_listing_slug=4468480-senior-python-engineer"
    )
    assert first.external_id == "4468480"
    assert jobs[1].company == "Orbital Freight"
    assert jobs[1].location == "Amsterdam"
    assert jobs[1].is_remote is False


def test_glassdoor_reads_the_card_anchor_and_builds_a_stable_url() -> None:
    jobs = _jobs("glassdoor")
    assert len(jobs) == 3  # the trailing "See more jobs" link is not a jobListing anchor
    first = jobs[0]
    assert first.title == "Senior Python Developer (m/w/d)"
    assert first.company == "Acme Analytics"  # the " 4.5 ★" employer rating was stripped
    assert first.location == "Berlin"  # salary / Easy Apply / age lines were skipped
    assert first.is_remote is False
    # The URL is a stable canonical built from jobListingId, not the volatile tracking href.
    assert str(first.url) == "https://www.glassdoor.com/job-listing/j?jl=1010200000001"
    assert first.external_id == "1010200000001"
    # Remote is read from the title text.
    assert jobs[1].title.startswith("Backend Engineer") and jobs[1].title.endswith("Remote")
    assert jobs[1].is_remote is True


def test_indeed_counts_the_card_in_from_both_ends_past_the_localized_middle() -> None:
    # The salary / "Aktiver Arbeitgeber" / "Schnellbewerbung" lines sit between the head and the
    # tail of a card and are localized to the country site; the parser must skip them by
    # position, not by label. The stored URL is rebuilt from the job key: every link in the
    # mail is a per-recipient tracking URL.
    jobs = _jobs("indeed")
    assert len(jobs) == 3  # the header and the two footer blocks are not cards
    first = jobs[0]
    assert first.title == "Senior Python Developer"
    assert first.company == "Acme Robotics"
    assert first.location == "Remote"
    assert first.is_remote is True
    assert str(first.url) == "https://de.indeed.com/viewjob?jk=0cbc44a1c73f2ecc"
    assert first.external_id == "0cbc44a1c73f2ecc"
    assert first.description is not None and first.description.startswith("Strong Python")
    # The long middle: company and location still come off the head, the snippet off the tail.
    assert jobs[1].company == "Globex Systems GmbH"
    assert jobs[1].location == "Berlin"
    assert jobs[1].description is not None and jobs[1].description.startswith("Sehr gute")
    # A card with no " - " on its second line is all company, no location.
    assert jobs[2].company == "Initech"
    assert jobs[2].location is None


def test_efinancialcareers_reads_the_plaintext_links_and_finds_the_title_by_its_slug() -> None:
    # The HTML links are opaque `spmailtechnolo.com` redirects; the text/plain body carries the
    # real posting URL. The work-mode line is a slot that is sometimes blank, so blank lines do
    # not delimit a card and the title is found from the slug in the link instead.
    jobs = _jobs("efinancialcareers")
    assert len(jobs) == 4  # the fifth card repeats the first one's id
    first = jobs[0]
    assert first.title == "Senior Python Developer"
    assert first.company == "Acme Capital"
    assert first.location == "London, United Kingdom"
    assert first.is_remote is False
    # The per-recipient `stlt=` token and the UTM tags are cut off.
    assert (
        str(first.url)
        == "https://www.efinancialcareers.co.uk/jobs-UK-London-Senior_Python_Developer.id25000001"
    )
    assert first.external_id == "25000001"
    # A percent-encoded en dash in the slug, and the board's own word for a hidden employer.
    assert jobs[1].title == "Backend Engineer \u2013 Market Data"
    assert jobs[1].company == "Non-disclosed"
    # The company also ends the slug and a dashed city sits in front of it: the title is still
    # the title, and "Stoke-on-Trent" is not mistaken for part of the country/city prefix.
    assert jobs[2].title == "Platform Engineer - Globex"
    assert jobs[2].company == "Globex"
    assert jobs[2].location == "Stoke-on-Trent, United Kingdom"
    # Under a second section header, on another country host, with the work mode "Remote".
    assert jobs[3].title == "C# Developer | Hedge Fund"
    assert jobs[3].location == "Frankfurt, Germany"
    assert jobs[3].is_remote is True
    assert str(jobs[3].url).startswith("https://www.efinancialcareers.com/")


def test_efinancialcareers_drops_a_card_whose_title_does_not_match_its_slug() -> None:
    text = (
        "Recommended jobs based on your activity\n\n"
        "Senior Python Developer\nAcme Capital\nLondon, United Kingdom\n\nCompetitive\n\n"
        "\t\tApply now: https://www.efinancialcareers.co.uk/jobs-UK-London-Data_Engineer.id1\n"
    )
    assert parse_message("emails@efinancialcareers.com", "", text) == []


def test_landing_jobs_decodes_the_click_redirect_and_splits_title_from_company() -> None:
    # Every href is an opaque per-recipient `ahoy` redirect; the posting path only exists in
    # its `url` param. One posting matching two subscriptions is listed twice and must not
    # become two jobs.
    jobs = _jobs("landing.jobs")
    assert len(jobs) == 2
    first = jobs[0]
    assert first.title == "Senior Python Engineer"
    assert first.company == "Acme Robotics"
    assert str(first.url) == "https://landing.jobs/at/acme-robotics/senior-python-engineer"
    assert first.external_id == "acme-robotics/senior-python-engineer"
    assert first.location is None  # the alert carries no location at all
    assert first.is_remote is False
    assert jobs[1].title == "Backend Developer (Remote)"
    assert jobs[1].is_remote is True
    # The "here" / "change your settings" / logo links are not postings.
    assert all("/at/" in str(job.url) for job in jobs)


def test_justjoin_counts_the_card_in_from_both_ends_in_either_language() -> None:
    # justjoin mails the identical card layout in English (no-reply@) and in Polish
    # (jobs@hello.), so the fields are taken by position: head company/city/title, tail work
    # mode/contract/seniority/days/apply. The salary line between them is optional, which is
    # what counting from both ends absorbs.
    jobs = _jobs("justjoin")
    assert len(jobs) == 3  # the banner and the "Show job offers" / unsubscribe links are not cards
    first = jobs[0]
    assert first.company == "Acme Robotics"
    assert first.title == "Senior Python Engineer"
    assert first.location == "Warszawa"
    assert first.is_remote is True  # the "Remote" chip, not the title
    # The stored URL drops the tracking query — justjoin concatenates two of them onto one href.
    assert str(first.url) == (
        "https://justjoin.it/job-offer/acme-robotics-senior-python-engineer-warszawa-python"
    )
    assert first.external_id == "acme-robotics-senior-python-engineer-warszawa-python"
    # Polish card: "Praca hybrydowa" is not remote, and the localized labels are never read.
    assert jobs[1].company == "Globex Systems"
    assert jobs[1].location == "Kraków"
    assert jobs[1].is_remote is False
    # A card with no salary line is one shorter; the tail still lands on the work mode.
    assert jobs[2].company == "Initech"
    assert jobs[2].is_remote is True  # "Praca w pełni zdalna"


def test_pracuj_groups_anchors_by_offer_id_and_recovers_the_city() -> None:
    # A pracuj card is several anchors on the *same* offer link: title, an optional pay line,
    # then the employer. The city is in neither — it is appended to the company name in the
    # rendered text and subtracted back off here.
    jobs = _jobs("pracuj")
    assert len(jobs) == 3
    first = jobs[0]
    assert first.title == "Senior Python Engineer"  # the "!" badge chip was stripped
    assert first.company == "Acme Robotics"  # not the pay line above it
    assert first.location == "Warszawa"
    assert str(first.url) == (
        "https://pracuj.pl/praca/senior-python-engineer-warszawa,oferta,1004994023"
    )
    assert first.external_id == "1004994023"
    # A card with no pay anchor at all: the employer is still the last text.
    assert jobs[1].company == "Globex | Elavon"
    assert jobs[1].location == "Warszawa (Mokotów)"
    # Same employer twice in one mail: the second card takes its *own* line, not the first's.
    assert jobs[2].company == "Acme Robotics"
    assert jobs[2].location == "Kraków"
    assert jobs[2].is_remote is True  # nothing but the title says so; the alert has no work mode


def test_a_justjoin_application_receipt_is_indistinguishable_to_the_parser() -> None:
    """The receipt is held out by the Gmail query, never by the parser — this pins down why.

    `no-reply@justjoin.it` sends both the daily alert and the "You applied for X" receipt, and
    the receipt carries a "similar offers" block in the identical card markup. So the parser
    reads postings out of it and the message would become trash-eligible; the exclusion has to
    live in the source query (`seeds.py`), and this test fails the day someone tries to move it
    into the parser instead.
    """
    html = (FIXTURES / "justjoin.eml").read_text(encoding="utf-8").split("\n\n", 1)[1]
    receipt = "<p>Your application has been sent!</p>" + html
    assert len(parse_message("no-reply@justjoin.it", receipt)) == 3


def test_pracuj_is_keyed_on_the_alert_host_not_the_domain() -> None:
    """`noreply@aplikacje.pracuj.pl` mails per-application news with a card block under it.

    Parsing that on the domain would turn one acknowledgement into a dozen postings and — with
    `GMAIL_TRASH_PARSED_ALERTS` on — Trash it. Only `wysylka.pracuj.pl` is an alert host.
    """
    html = (FIXTURES / "pracuj.eml").read_text(encoding="utf-8").split("\n\n", 1)[1]
    assert len(parse_message("rekomendacje@wysylka.pracuj.pl", html)) == 3
    assert parse_message("noreply@aplikacje.pracuj.pl", html) == []


def test_content_hashes_are_distinct_within_a_message() -> None:
    for name in (
        "hh",
        "habr",
        "linkedin",
        "wellfound",
        "wellfound_legacy",
        "wellfound_wrapped",
        "wellfound_single",
        "glassdoor",
        "indeed",
        "landing.jobs",
        "justjoin",
        "pracuj",
        "efinancialcareers",
    ):
        jobs = _jobs(name)
        hashes = [j.content_hash_for(1) for j in jobs]
        assert len(set(hashes)) == len(hashes)


def test_unknown_sender_yields_nothing() -> None:
    assert parse_message("newsletter@unknown-board.example", "<a href='/x'>Job</a>") == []


def test_parsing_ignores_the_subject_wording() -> None:
    """A board's confirmation wording must not gate extraction (see the LinkedIn fixture)."""
    html = (FIXTURES / "linkedin.eml").read_text(encoding="utf-8").split("\n\n", 1)[1]
    assert len(parse_message("jobalerts-noreply@linkedin.com", html)) == 2


def test_adapter_is_registered_under_its_name() -> None:
    assert registry()["gmail-alerts"] is GmailAlertsAdapter


# --------------------------------------------------------------------------------------
# OAuth token handling. These drive `get_credentials`, which WRITES the token file, so the
# settings it reads must be redirected at `funnel.config.get_settings` — the module
# `gmail.get_settings` is a function-local import and patching it there silently does
# nothing. `_real_secrets_untouched` is the seatbelt: an early version of this test patched
# the wrong target and overwrote the developer's actual Gmail token with a stub.
# --------------------------------------------------------------------------------------


@pytest.fixture
def gmail_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    """Point Gmail's token/secret paths into tmp, and prove the real ones stay untouched."""
    import funnel.config
    from funnel.config import Settings

    token, secret = tmp_path / "token.json", tmp_path / "client.json"
    secret.write_text("{}", encoding="utf-8")
    real = Settings()
    before = [
        (p, p.read_bytes() if p.exists() else None)
        for p in (real.gmail_token_path, real.gmail_credentials_path)
    ]

    # No raising=False: if this attribute ever stops existing, the test must fail loudly
    # rather than quietly fall through to the real settings again.
    monkeypatch.setattr(
        funnel.config,
        "get_settings",
        lambda: Settings(gmail_token_path=token, gmail_credentials_path=secret),
    )
    yield token, secret

    for path, content in before:
        now = path.read_bytes() if path.exists() else None
        assert now == content, f"the test wrote to a real secrets file: {path}"


class _DeadCreds:
    """A token Google has revoked: it still looks refreshable, but refreshing fails."""

    valid = False
    expired = True
    refresh_token = "stale"

    def has_scopes(self, _scopes: list[str]) -> bool:
        """Granted the scopes asked for; this stub is about revocation, not scope drift."""
        return True

    def refresh(self, _request: object) -> None:
        from google.auth.exceptions import RefreshError

        raise RefreshError("invalid_grant: Token has been expired or revoked.")

    def to_json(self) -> str:
        return '{"token": "fresh"}'


class _FreshCreds(_DeadCreds):
    valid = True

    def refresh(self, _request: object) -> None:  # pragma: no cover - must never be called
        raise AssertionError("a freshly minted token must not need refreshing")


def _mock_browser_flow(monkeypatch: pytest.MonkeyPatch, reached: list[bool]) -> None:
    class _Flow:
        @staticmethod
        def from_client_secrets_file(*_a: object, **_kw: object) -> _Flow:
            return _Flow()

        def run_local_server(self, **_kw: object) -> _FreshCreds:
            reached.append(True)
            return _FreshCreds()

    monkeypatch.setattr("google_auth_oauthlib.flow.InstalledAppFlow", _Flow)


def test_a_revoked_token_does_not_block_reauthorization(
    monkeypatch: pytest.MonkeyPatch, gmail_paths: tuple[Path, Path]
) -> None:
    """Regression: `auth-gmail` could not run while the token it exists to replace was on disk.

    Google revokes a refresh token on a password change, a "remove access", or six months of
    disuse. `creds.refresh()` then raises RefreshError, which used to propagate straight out of
    get_credentials — so the browser flow below it was never reached and the command appeared to
    do nothing at all ("the browser doesn't open").
    """
    from funnel.adapters import gmail

    token, _ = gmail_paths
    token.write_text('{"refresh_token": "stale"}', encoding="utf-8")
    monkeypatch.setattr(
        "google.oauth2.credentials.Credentials.from_authorized_user_file",
        staticmethod(lambda *_a, **_kw: _DeadCreds()),
    )
    reached: list[bool] = []
    _mock_browser_flow(monkeypatch, reached)

    creds = gmail.get_credentials(interactive=True)

    assert reached == [True], "the browser flow was never reached"
    assert creds.valid is True
    assert token.read_text(encoding="utf-8") == '{"token": "fresh"}'


def test_a_malformed_token_file_does_not_block_reauthorization(
    monkeypatch: pytest.MonkeyPatch, gmail_paths: tuple[Path, Path]
) -> None:
    """An empty or truncated token file raises ValueError out of google-auth's loader.

    Same stance as the revoked token: the file that is broken must not be what stops the
    command that replaces it.
    """
    from funnel.adapters import gmail

    token, _ = gmail_paths
    token.write_text("{}", encoding="utf-8")  # what google-auth rejects outright
    reached: list[bool] = []
    _mock_browser_flow(monkeypatch, reached)

    creds = gmail.get_credentials(interactive=True)

    assert reached == [True], "a malformed token file blocked re-authorization"
    assert creds.valid is True


def test_a_malformed_token_is_reported_clearly_when_non_interactive(
    gmail_paths: tuple[Path, Path],
) -> None:
    """The pipeline path must not open a browser; it points at `auth-gmail` instead."""
    from funnel.adapters import gmail

    token, _ = gmail_paths
    token.write_text("{}", encoding="utf-8")

    with pytest.raises(RuntimeError, match="auth-gmail"):
        gmail.get_credentials(interactive=False)


# --------------------------------------------------------------------------------------
# Trashing parsed alerts. The whole risk here is deleting an email whose postings never
# reached the database, so these drive the two halves of that: which ids `fetch` marks as
# eligible, and whether `on_committed` acts on them at all.
# --------------------------------------------------------------------------------------

_JUNK_EMAIL = (
    b"From: newsletter@example.com\r\nSubject: Sale\r\n"
    b'Content-Type: text/html; charset="utf-8"\r\n\r\n<p>50% off</p>\r\n'
)


class _Call:
    """A googleapiclient request object: everything is deferred until `.execute()`."""

    def __init__(self, result: dict[str, object]) -> None:
        self._result = result

    def execute(self) -> dict[str, object]:
        return self._result


class _FakeMessages:
    def __init__(self, raws: dict[str, bytes]) -> None:
        self._raws = raws
        self.trashed: list[str] = []
        #: Gmail queries that select a subset. Anything not listed here matches everything,
        #: which is what the fetch tests want; the discard tests need a query that does not.
        self.by_query: dict[str, list[str]] = {}

    def list(self, *, q: str = "", **_kw: object) -> _Call:
        ids = self.by_query.get(q, list(self._raws))
        return _Call({"messages": [{"id": key} for key in ids]})

    def get(self, *, id: str, **_kw: object) -> _Call:
        return _Call({"id": id, "raw": base64.urlsafe_b64encode(self._raws[id]).decode()})

    def trash(self, *, id: str, **_kw: object) -> _Call:
        self.trashed.append(id)
        return _Call({})


@pytest.fixture
def fake_gmail(monkeypatch: pytest.MonkeyPatch) -> _FakeMessages:
    """A Gmail service serving one parseable alert and one message that parses to nothing."""
    messages = _FakeMessages({"alert-1": (FIXTURES / "hh.eml").read_bytes(), "junk-1": _JUNK_EMAIL})

    class _Service:
        @staticmethod
        def users() -> _Service:
            return _Service()

        @staticmethod
        def messages() -> _FakeMessages:
            return messages

    monkeypatch.setattr("funnel.adapters.gmail.gmail_service", lambda: _Service())
    return messages


def _with_trashing(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """Redirect the settings `on_committed` reads (a function-local import of funnel.config)."""
    import funnel.config
    from funnel.config import Settings

    monkeypatch.setattr(
        funnel.config, "get_settings", lambda: Settings(gmail_trash_parsed_alerts=enabled)
    )


def test_only_messages_that_yielded_postings_are_eligible(fake_gmail: _FakeMessages) -> None:
    """A message parsed into nothing may be a board that changed its markup, not junk."""
    adapter = GmailAlertsAdapter({"query": "in:inbox"})

    jobs = asyncio.run(adapter.fetch())

    assert len(jobs) == 2  # both postings in the hh fixture
    assert adapter.parsed_message_ids == ["alert-1"]


def test_trashing_is_off_by_default(
    monkeypatch: pytest.MonkeyPatch, fake_gmail: _FakeMessages
) -> None:
    _with_trashing(monkeypatch, enabled=False)
    adapter = GmailAlertsAdapter({"query": "in:inbox"})
    asyncio.run(adapter.fetch())

    assert asyncio.run(adapter.on_committed()) is None
    assert fake_gmail.trashed == []


def test_trashing_touches_only_the_parsed_alerts(
    monkeypatch: pytest.MonkeyPatch, fake_gmail: _FakeMessages
) -> None:
    _with_trashing(monkeypatch, enabled=True)
    adapter = GmailAlertsAdapter({"query": "in:inbox"})
    asyncio.run(adapter.fetch())

    note = asyncio.run(adapter.on_committed())

    assert fake_gmail.trashed == ["alert-1"], "the unparsed message must stay in the mailbox"
    assert note is not None and "1" in note
    # Idempotent: a second call has nothing left to act on, so a retry cannot double-trash.
    assert asyncio.run(adapter.on_committed()) is None
    assert fake_gmail.trashed == ["alert-1"]


def test_nothing_is_discarded_without_a_discard_query(
    monkeypatch: pytest.MonkeyPatch, fake_gmail: _FakeMessages
) -> None:
    """Empty is the default and the only safe one: this is the query that discards mail unread."""
    _with_trashing(monkeypatch, enabled=True)
    adapter = GmailAlertsAdapter({"query": "in:inbox"})
    asyncio.run(adapter.fetch())

    asyncio.run(adapter.on_committed())

    assert fake_gmail.trashed == ["alert-1"]


def test_the_discard_query_trashes_mail_that_was_never_parsed(
    monkeypatch: pytest.MonkeyPatch, fake_gmail: _FakeMessages
) -> None:
    """The one path that Trashes a message without having got anything out of it.

    `junk-1` parses to nothing, so the parsed-alerts rule deliberately leaves it alone (see
    `test_only_messages_that_yielded_postings_are_eligible`). Naming its sender in
    `discard_query` is the explicit override — a standing decision about an address, not an
    inference this code makes per message.
    """
    _with_trashing(monkeypatch, enabled=True)
    fake_gmail.by_query["from:newsletter@example.com"] = ["junk-1"]
    adapter = GmailAlertsAdapter(
        {"query": "in:inbox", "discard_query": "from:newsletter@example.com"}
    )
    asyncio.run(adapter.fetch())

    note = asyncio.run(adapter.on_committed())

    assert sorted(fake_gmail.trashed) == ["alert-1", "junk-1"]
    assert note is not None and "1 parsed" in note and "1 discarded unread" in note


def test_the_discard_query_is_still_gated_on_the_setting(
    monkeypatch: pytest.MonkeyPatch, fake_gmail: _FakeMessages
) -> None:
    """One consent switch for everything this system does to the mailbox, not two."""
    _with_trashing(monkeypatch, enabled=False)
    fake_gmail.by_query["from:newsletter@example.com"] = ["junk-1"]
    adapter = GmailAlertsAdapter(
        {"query": "in:inbox", "discard_query": "from:newsletter@example.com"}
    )
    asyncio.run(adapter.fetch())

    assert asyncio.run(adapter.on_committed()) is None
    assert fake_gmail.trashed == []


def test_a_stuck_id_does_not_keep_the_others_in_the_inbox(
    monkeypatch: pytest.MonkeyPatch, fake_gmail: _FakeMessages
) -> None:
    _with_trashing(monkeypatch, enabled=True)
    adapter = GmailAlertsAdapter()
    adapter.parsed_message_ids = ["boom", "alert-1"]

    real_trash = fake_gmail.trash

    def _trash(*, id: str, **_kw: object) -> _Call:
        if id == "boom":
            raise RuntimeError("503")
        return real_trash(id=id)

    monkeypatch.setattr(fake_gmail, "trash", _trash)

    note = asyncio.run(adapter.on_committed())

    assert fake_gmail.trashed == ["alert-1"]
    assert note is not None and "1 failed (RuntimeError: 503 x1)" in note


def test_a_token_missing_the_new_scope_is_refused(
    monkeypatch: pytest.MonkeyPatch, gmail_paths: tuple[Path, Path]
) -> None:
    """Turning on trashing widens the scope; the old token cannot be upgraded in place.

    Google answers a call the token has no scope for with a bare 403 insufficientPermissions,
    at whichever call happens to need it first. Catching the mismatch here turns that into the
    one instruction that fixes it.
    """
    import funnel.config
    from funnel.adapters import gmail
    from funnel.config import Settings

    token, secret = gmail_paths
    monkeypatch.setattr(
        funnel.config,
        "get_settings",
        lambda: Settings(
            gmail_token_path=token, gmail_credentials_path=secret, gmail_trash_parsed_alerts=True
        ),
    )
    token.write_text('{"refresh_token": "fine"}', encoding="utf-8")

    class _NarrowCreds(_FreshCreds):
        def has_scopes(self, _scopes: list[str]) -> bool:
            return False  # minted for gmail.readonly

    monkeypatch.setattr(
        "google.oauth2.credentials.Credentials.from_authorized_user_file",
        staticmethod(lambda *_a, **_kw: _NarrowCreds()),
    )

    with pytest.raises(RuntimeError, match="auth-gmail"):
        gmail.get_credentials(interactive=False)


def test_trash_failures_are_grouped_by_cause_not_by_message() -> None:
    """An HttpError's text embeds the URL, and so the message id; the note must not."""
    import httplib2
    from googleapiclient.errors import HttpError

    from funnel.adapters.gmail import failure_reason

    def _error(message_id: str) -> HttpError:
        resp = httplib2.Response({"status": "400"})
        body = b'{"error": {"code": 400, "message": "Precondition check failed."}}'
        return HttpError(resp, body, uri=f"https://gmail.googleapis.com/m/{message_id}/trash")

    assert failure_reason(_error("a")) == failure_reason(_error("b"))
    assert failure_reason(_error("a")) == "HTTP 400 Precondition check failed."


def _http_error(status: int, message: str, reason: str = "") -> Exception:
    import httplib2
    from googleapiclient.errors import HttpError

    errors = f', "errors": [{{"reason": "{reason}"}}]' if reason else ""
    body = f'{{"error": {{"code": {status}, "message": "{message}"{errors}}}}}'.encode()
    return HttpError(httplib2.Response({"status": str(status)}), body, uri="https://x/m/1")


class _Flaky:
    """A request object failing with `errors` in turn before it answers."""

    def __init__(self, *errors: Exception) -> None:
        self._errors = list(errors)
        self.calls = 0

    def execute(self) -> dict[str, object]:
        self.calls += 1
        if self._errors:
            raise self._errors.pop(0)
        return {"ok": True}


_QUOTA = "Quota exceeded for quota metric 'Total Query Cost' and limit 'Units per minute per user'"


def test_the_per_minute_quota_is_waited_out() -> None:
    """The failure that kept every parsed alert in the inbox from 2026-09-18 to 10-17."""
    from funnel.adapters.gmail import execute

    request = _Flaky(_http_error(403, _QUOTA), _http_error(429, "Too many requests"))
    slept: list[float] = []

    assert execute(request, sleep=slept.append) == {"ok": True}
    assert request.calls == 3
    assert len(slept) == 2 and all(0 <= s <= 60 for s in slept)


def test_a_rate_limit_reason_is_retried_whatever_the_message_says() -> None:
    from funnel.adapters.gmail import execute

    request = _Flaky(_http_error(403, "Slow down", reason="userRateLimitExceeded"))

    assert execute(request, sleep=lambda _s: None) == {"ok": True}


def test_a_forbidden_call_is_not_retried() -> None:
    """A 403 for a missing scope will be a 403 in a minute too; waiting only hides it."""
    from googleapiclient.errors import HttpError

    from funnel.adapters.gmail import execute

    request = _Flaky(_http_error(403, "Insufficient Permission", reason="insufficientPermissions"))

    with pytest.raises(HttpError):
        execute(request, sleep=lambda _s: pytest.fail("must not wait"))
    assert request.calls == 1


def test_retries_give_up_and_raise() -> None:
    from googleapiclient.errors import HttpError

    from funnel.adapters.gmail import execute

    request = _Flaky(*[_http_error(503, "Backend Error") for _ in range(5)])

    with pytest.raises(HttpError):
        execute(request, attempts=3, sleep=lambda _s: None)
    assert request.calls == 3


def test_either_trash_switch_asks_for_the_modify_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    import funnel.config
    from funnel.adapters.gmail import GMAIL_MODIFY_SCOPE, GMAIL_READONLY_SCOPE, gmail_scopes
    from funnel.config import Settings

    for alerts, rejections, expected in (
        (False, False, GMAIL_READONLY_SCOPE),
        (True, False, GMAIL_MODIFY_SCOPE),
        (False, True, GMAIL_MODIFY_SCOPE),
    ):
        settings = Settings(gmail_trash_parsed_alerts=alerts, gmail_trash_rejections=rejections)
        monkeypatch.setattr(funnel.config, "get_settings", lambda s=settings: s)
        assert gmail_scopes() == [expected]


def test_the_backlog_drops_the_window_and_reads_every_page(
    monkeypatch: pytest.MonkeyPatch, fake_gmail: _FakeMessages
) -> None:
    """The source's sender list, any age: what the 30-day `fetch` can no longer see."""
    from funnel.adapters.gmail import alert_backlog

    #: Gmail's parameter is camelCase, so the fake takes it by keyword dict.
    pages = {
        None: {"messages": [{"id": "alert-1"}], "nextPageToken": "p2"},
        "p2": {"messages": [{"id": "junk-1"}]},
    }
    asked: list[tuple[object, object]] = []

    def _list(**kw: object) -> _Call:
        asked.append((kw["q"], kw.get("pageToken")))
        return _Call(pages[kw.get("pageToken")])  # type: ignore[index]

    monkeypatch.setattr(fake_gmail, "list", _list)

    backlog = list(alert_backlog({"query": "newer_than:30d (from:hh.ru OR from:x.com)"}))

    assert [(m, len(jobs), failure) for m, jobs, failure in backlog] == [
        ("alert-1", 2, None),
        ("junk-1", 0, None),
    ]
    query = "in:inbox (from:hh.ru OR from:x.com)"
    assert asked == [(query, None), (query, "p2")]


def test_wellfound_reads_a_title_that_wrapped_and_a_company_with_no_headcount() -> None:
    """Both shapes yielded nothing until 2026-10-19: two of three alerts sat in the inbox.

    The wrapped title comes in both of its encodings — the boundary's spaces left at the end of
    the line, and the next line opening with one after the decoder stripped the trailing one.
    """
    jobs = _jobs("wellfound_wrapped")

    assert [(j.title, j.company) for j in jobs] == [
        (
            "Senior FastAPI Backend Developer - Contract Role with Opportunity for Full-Time",
            "Genie Labs",
        ),
        ("Backend Engineer | Remote", "https://crossing.example.com/"),
        (
            "Agentic Systems Architect - Contract Role with Opportunity for Full-Time",
            "Genie Labs",
        ),
    ]
    # A wrapped location is one location; the line break is not a field boundary.
    assert jobs[0].location == "Bengaluru, Bangalore Rural"
    assert jobs[0].is_remote is False
    assert jobs[1].is_remote is True  # said in the title, not in a location run
    assert [j.external_id for j in jobs] == ["4791870", "4819009", "4683445"]


def test_wellfound_reads_a_single_posting_alert_whose_card_is_split_by_a_blank_line() -> None:
    """The "New job: X at Y" alert puts the head and the "Our take" tail in two paragraphs.

    The link is in the tail, so the tail was read as a card of its own — "Our take" as the
    title, the blurb as the company — and the blurb overran the company column. That one
    ValidationError failed the whole `gmail-alerts` source from 2026-11-23 until 12-02.
    """
    jobs = _jobs("wellfound_single")

    assert [(j.title, j.company, j.location) for j in jobs] == [
        ("Staff Backend Engineer", "Verdant Bio", "Menlo Park")
    ]
    assert jobs[0].is_remote is False
    assert jobs[0].external_id == "5000001"
    assert str(jobs[0].url) == "https://wellfound.com/jobs/5000001-staff-backend-engineer"


_CRASHING_EMAIL = b"From: alerts@example.com\r\nSubject: crash\r\n\r\nbody\r\n"


@pytest.fixture
def crashing_alert(monkeypatch: pytest.MonkeyPatch, fake_gmail: _FakeMessages) -> None:
    """A third message, on which the parser raises — a template no parser has seen yet."""
    import funnel.adapters.gmail as gmail

    real = gmail.parse_raw_email

    def _parse(raw: bytes) -> list:  # type: ignore[type-arg]
        if raw == _CRASHING_EMAIL:
            raise ValueError("unexpected card")
        return real(raw)

    monkeypatch.setattr(gmail, "parse_raw_email", _parse)
    fake_gmail._raws["crash-1"] = _CRASHING_EMAIL


@pytest.mark.usefixtures("crashing_alert")
def test_one_email_a_parser_crashes_on_does_not_fail_the_source(
    monkeypatch: pytest.MonkeyPatch, fake_gmail: _FakeMessages
) -> None:
    """The other alerts are still read and Trashed; the crashed one is kept and named."""
    _with_trashing(monkeypatch, enabled=True)
    adapter = GmailAlertsAdapter({"query": "in:inbox"})

    jobs = asyncio.run(adapter.fetch())

    assert len(jobs) == 2  # the hh alert's postings
    assert adapter.parsed_message_ids == ["alert-1"]
    note = asyncio.run(adapter.on_committed())
    assert fake_gmail.trashed == ["alert-1"], "a crashed alert is the next parser's input"
    assert note is not None
    assert "1 alerts failed to parse" in note and "crash-1 (ValueError: unexpected card)" in note


@pytest.mark.usefixtures("crashing_alert")
def test_a_parse_failure_is_reported_with_trashing_off(
    monkeypatch: pytest.MonkeyPatch, fake_gmail: _FakeMessages
) -> None:
    _with_trashing(monkeypatch, enabled=False)
    adapter = GmailAlertsAdapter({"query": "in:inbox"})
    asyncio.run(adapter.fetch())

    note = asyncio.run(adapter.on_committed())

    assert note is not None and "crash-1" in note
    assert fake_gmail.trashed == []
    assert asyncio.run(adapter.on_committed()) is None  # reported once, not every call


@pytest.mark.usefixtures("crashing_alert")
def test_the_backlog_names_a_crash_instead_of_raising(fake_gmail: _FakeMessages) -> None:
    from funnel.adapters.gmail import alert_backlog

    backlog = {m: (len(jobs), failure) for m, jobs, failure in alert_backlog({"query": "x"})}

    assert backlog == {
        "alert-1": (2, None),
        "junk-1": (0, None),
        "crash-1": (0, "ValueError: unexpected card"),
    }
