"""Adapters: self-growing ATS boards (Phase 3.5 D).

Five vendors: Greenhouse, Lever, Ashby, Recruitee, SmartRecruiters.

No hand-kept slug list. Each run first **scans postings already ingested** for links to its own
ATS, records the company slugs it finds, and then polls those boards through their public,
no-auth APIs. A slug spotted once in an aggregator posting keeps paying out afterwards, with
full descriptions — which is what Phase 5 needs.

Discovery lives here rather than in ingest on purpose: the pipeline must not learn about
specific sources (a new source is a new adapter, nothing else moves). Each adapter owns both
halves of its own lifecycle.

The set stays bounded: a board that 404s or returns nothing for `_MAX_EMPTY_RUNS` consecutive
runs is disabled, so a dead slug costs one request and then nothing.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar

from sqlalchemy import and_, select, update
from sqlalchemy.dialects.postgresql import insert

from funnel.adapters.base import BaseAdapter, register
from funnel.adapters.util import clip, from_iso, get_json, strip_html
from funnel.db import session_scope, snapshot_scope
from funnel.models import AtsBoard, AtsProvider, Job
from funnel.schemas import NormalizedJob

if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlalchemy import Select
    from sqlalchemy.orm import Session

#: Consecutive barren runs before a board is switched off. Four is roughly a day and a half at
#: 3 runs/day: long enough to ride out an empty-but-live board, short enough to stop wasting
#: requests on a dead one.
_MAX_EMPTY_RUNS = 4

#: How many recently-fetched postings to re-scan for slugs each run. Discovery only needs to
#: see a link once, and the boards it finds are remembered, so there is no value in walking the
#: whole table every time.
_SCAN_LIMIT = 400

#: Name-based probing, per provider per run. Each company costs up to three requests, so this
#: caps a run at ~60 outbound calls per provider — a handful of pages a day, which is what
#: invariant 9 allows. Companies are taken in rank order, so the cap always spends itself on
#: the postings nearest the shortlist.
_PROBE_COMPANIES = 20
#: How deep into the ranking to look for those companies.
_PROBE_SCAN = 300
#: Marks an AtsBoard row created by name probing rather than by seeing a link. The company name
#: goes in `discovered_from`, which is what makes "have we already tried this one?" answerable.
_BY_NAME = "name-probe:"
#: A remembered miss. Not a real slug — it occupies the (provider, slug) unique key so the row
#: can exist, and it is disabled so nothing ever polls it.
_MISS_PREFIX = "!miss:"


def _probe_key(company: str) -> str:
    """The one identity a company has in this module. Both probe keys are built from it.

    There are two of them — the `name-probe:<key>` marker that answers "have we tried this?"
    and the `!miss:<digest>` slug that occupies the unique key — and they **must fold the same
    way**. They did not between 2026-08-03 and 2026-08-18: the marker used the raw company
    name and the digest used the casefolded one, so `Flohealth` and `flohealth` (both in the
    table, from different boards) counted as two companies for the "already tried" test and as
    one for the slug. The second spelling was therefore probed on every run and every run tried
    to insert a `!miss:` row that already existed. That IntegrityError took the whole ingest
    transaction with it, so **all five ATS adapters returned nothing for 8 consecutive runs**
    while the log said only "duplicate key". `Reddit`/`reddit` and `Connectis `/`Connectis`
    were queued behind it.
    """
    return company.strip().casefold()


def _miss_slug(company: str) -> str:
    """A unique, never-pollable placeholder recording that this company was tried.

    Keyed on a digest rather than on the folded name. `_identity` transliterates to ASCII and
    drops what will not survive, which for a Cyrillic name like "Реактив" is everything — so a
    folded key gave every Russian company the same slug `!miss:`, the second one violated
    `uq_ats_boards_provider_slug`, and the IntegrityError took the whole ingest transaction
    with it. A digest cannot collide except for the same name.
    """
    return f"{_MISS_PREFIX}{hashlib.sha256(_probe_key(company).encode()).hexdigest()[:24]}"


def probe_marker(company: str) -> str:
    """The `discovered_from` value recording that this company has been probed.

    Also used to read the existing ones back, so a row written before the folding was made
    consistent still answers "already tried" for whatever spelling shows up next.
    """
    return f"{_BY_NAME}{_probe_key(company)}"


#: A slug is the company identifier in an ATS board URL. Kept strict — a greedy pattern would
#: happily record "jobs" or a tracking token as a company and then poll it forever.
_SLUG = r"([A-Za-z0-9][A-Za-z0-9_-]{1,78}[A-Za-z0-9])"
_PATTERNS: dict[AtsProvider, tuple[re.Pattern[str], ...]] = {
    AtsProvider.GREENHOUSE: (
        re.compile(rf"(?:job-)?boards\.greenhouse\.io/{_SLUG}", re.I),
        re.compile(rf"boards\.eu\.greenhouse\.io/{_SLUG}", re.I),
        re.compile(rf"https?://{_SLUG}\.greenhouse\.io", re.I),
    ),
    AtsProvider.LEVER: (re.compile(rf"jobs\.(?:eu\.)?lever\.co/{_SLUG}", re.I),),
    AtsProvider.ASHBY: (re.compile(rf"jobs\.ashbyhq\.com/{_SLUG}", re.I),),
    AtsProvider.RECRUITEE: (re.compile(rf"https?://{_SLUG}\.recruitee\.com", re.I),),
    AtsProvider.SMARTRECRUITERS: (
        re.compile(rf"jobs\.smartrecruiters\.com/{_SLUG}", re.I),
        re.compile(rf"careers\.smartrecruiters\.com/{_SLUG}", re.I),
    ),
}

#: Path segments that are never a company. Without this, "boards.greenhouse.io/embed/job_board"
#: becomes a board called "embed".
_NOT_A_SLUG = frozenset({
    "embed", "jobs", "job", "board", "boards", "api", "www", "search", "apply", "careers",
    "job_board", "job-boards", "static", "assets", "images", "css", "js", "s", "c",
})  # fmt: skip


def discover_slugs(provider: AtsProvider, text: str) -> set[str]:
    """Every company slug for `provider` mentioned in a blob of text. Pure; no network."""
    found: set[str] = set()
    for pattern in _PATTERNS[provider]:
        for match in pattern.finditer(text or ""):
            slug = match.group(1).lower()
            if slug not in _NOT_A_SLUG:
                found.add(slug)
    return found


#: Words that are not part of a company's identity on an ATS. A board is registered as
#: "eurocert", never "eurocertspzoo", and "Rose International" is as likely to be "rose" as
#: "roseinternational" — hence candidates, plural.
_LEGAL_FORM = re.compile(
    r"\b(?:sp\.?\s*z\s*o\.?\s*o\.?|s\.?\s?a\.?|gmbh|mbh|ag|ltd\.?|limited|inc\.?|llc|corp\.?|"
    r"co\.?|plc|b\.?v\.?|n\.?v\.?|oy|ab|a/s|kft|s\.?r\.?l\.?|pvt\.?|private|sdn\.?\s*bhd\.?|"
    r"e\.?\s?v\.?|holding|group|technologies|technology|solutions|services|consulting|"
    r"software|systems|labs|international|global|digital)\b",
    re.IGNORECASE,
)


def slug_candidates(company: str) -> list[str]:
    """Plausible ATS slugs for a company name, best guess first. Pure; no network.

    Transliterates to ASCII (`Fundacja Szkoła` has no slug with an ł in it), drops the legal
    form and the generic tail, then offers the joined and hyphenated spellings — the two an ATS
    actually uses. At most three, because every candidate is a request per provider and the
    third guess is already speculative.
    """
    folded = unicodedata.normalize("NFKD", company).encode("ascii", "ignore").decode()
    stripped = _LEGAL_FORM.sub(" ", folded)
    words = re.sub(r"[^A-Za-z0-9]+", " ", stripped).split()
    if not words:
        return []
    out = ["".join(words).lower()]
    if len(words) > 1:
        out.append("-".join(words).lower())
        out.append(words[0].lower())
    seen: set[str] = set()
    unique: list[str] = []
    for candidate in out:
        if 2 <= len(candidate) <= 60 and candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique[:3]


def _identity(text: str) -> str:
    """Fold a name or title to compare two spellings of the same thing."""
    return re.sub(
        r"[^a-z0-9]+",
        "",
        unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower(),
    )


def board_confirms(
    company: str, slug: str, our_titles: Iterable[str], postings: list[NormalizedJob]
) -> bool:
    """True when a probed board really belongs to `company`, rather than sharing its slug.

    A guessed slug is a claim, not a fact, and the failure mode is silent: `ashby/clera` returns
    301 postings, `ashby/augustus` 13, and neither payload names its company — so "the slug
    resolved" is worth nothing on its own. Two independent confirmations, either sufficient:

    - the board names the company itself and it matches ours (Recruitee and SmartRecruiters
      carry a real name);
    - the board carries a posting we already hold for this company, matched on a folded title.

    **A company name equal to the slug proves nothing** and is rejected. Greenhouse and Lever
    expose no company name, so their adapters fall back to `company=slug` — and the slug was
    derived from the company name in the first place, which would make the first test confirm
    every board that returns anything at all. When a company genuinely is named after its slug
    the title test still speaks for it; a false negative there costs one unregistered board,
    a false positive costs a wrong apply link.

    The title test is strict for the same reason. A loose one — token overlap — confirmed
    "(Senior) DevOps Engineer (f/m/d)" against "Account Manager (f/m/d)" during the 2026-08-03
    probe, because both end in the same gender marker.
    """
    wanted, guessed = _identity(company), _identity(slug)
    for posting in postings:
        named = _identity(posting.company)
        if named and named == wanted and named != guessed:
            return True
    ours = {_identity(t) for t in our_titles if t}
    return any(_identity(p.title) in ours for p in postings)


def _record_slugs(session: Session, provider: AtsProvider) -> int:
    """Scan recent postings for this provider's boards and remember any new ones."""
    rows = session.execute(
        select(Job.url, Job.description).order_by(Job.id.desc()).limit(_SCAN_LIMIT)
    ).all()
    known = set(session.scalars(select(AtsBoard.slug).where(AtsBoard.provider == provider)).all())
    found: dict[str, str] = {}
    for url, description in rows:
        for slug in discover_slugs(provider, f"{url}\n{description}"):
            if slug not in known:
                found.setdefault(slug, url)
    if not found:
        return 0
    # ON CONFLICT: a run alongside this one scans the same postings and finds the same slugs.
    inserted = session.scalars(
        insert(AtsBoard)
        .values([{"provider": provider, "slug": s, "discovered_from": u} for s, u in found.items()])
        .on_conflict_do_nothing(constraint="uq_ats_boards_provider_slug")
        .returning(AtsBoard.id)
    )
    return len(inserted.all())


def probe_candidates(scan: int = _PROBE_SCAN) -> Select[tuple[str, str]]:
    """(company, title) rows to draw probe candidates from, best first. A pure query builder.

    Two orderings, and they are not the same one: the *window* is the top `scan` postings by
    rank, and within it the unapplyable ones come first. Ranking by `apply_blocked` in a single
    ORDER BY would put a dead-end posting at rank 900 ahead of a live one at rank 2 and spend
    the run's whole request budget below the shortlist.
    """
    ranked = (
        select(Job.company, Job.title, Job.apply_blocked, Job.match_percentile)
        .where(Job.match_percentile.isnot(None))
        .order_by(Job.match_percentile.desc())
        .limit(scan)
        .subquery()
    )
    return select(ranked.c.company, ranked.c.title).order_by(
        ranked.c.apply_blocked.desc(), ranked.c.match_percentile.desc()
    )


def _companies_worth_probing(
    session: Session, limit: int, already_tried: set[str]
) -> list[tuple[str, list[str]]]:
    """(company, its titles) for the best-ranked companies nobody has probed yet.

    Bounded by rank, not by table: probing every company would be thousands of requests for a
    hit rate that is only good among *employers*. Companies that reach the shortlist are the
    ones worth an apply route, and there are tens of them a day.

    **Companies whose links are dead ends go first** (`matching/apply_route.py`). For an
    ordinary posting the probe buys a fuller description and a nicer link; for one whose only
    URL is geo-blocked or paywalled, the employer's own board is the *only* automatic route to
    applying at all, and nothing else in the funnel will find it. This reorders the window, it
    does not widen it — the rows are still the top `_PROBE_SCAN` by rank, so an unapplyable
    posting at rank 800 is still not worth a request.

    **`already_tried` is applied before the limit**, which is the whole of why this function
    takes it. Taking the top `limit` and skipping the tried ones inside the caller's loop reads
    the same but does the opposite: the tried companies keep their rank, keep their slots, and
    the second run probes nothing at all. `cli.shortlist_select` had exactly this bug and it
    made `draft` a silent no-op for days — same shape, same fix, written down here so the next
    reader does not have to rediscover it.

    Grouping is on `_probe_key`, not on the name as stored: `Reddit` and `reddit` are one
    company and must not spend two slots — nor two rounds of requests to learn the same miss
    twice. The first spelling seen is the one handed back, because `board_confirms` compares it
    against what a board calls itself and the board's own capitalization is the better guess.
    """
    rows = session.execute(probe_candidates()).all()
    grouped: dict[str, list[str]] = {}
    spellings: dict[str, str] = {}
    for company, title in rows:
        key = _probe_key(company)
        if probe_marker(company) in already_tried:
            continue
        spellings.setdefault(key, company)
        grouped.setdefault(key, []).append(title)
        if len(grouped) > limit:
            grouped.pop(key)
            spellings.pop(key)
            break
    return [(spellings[key], titles) for key, titles in grouped.items()]


@dataclass(frozen=True)
class _Plan:
    """What a run decided to do, read in one snapshot before any request goes out."""

    #: Every slug this provider already has a row for, misses included.
    known: frozenset[str]
    #: (company, its titles) to guess slugs for — `_companies_worth_probing`.
    candidates: list[tuple[str, list[str]]]
    #: (id, slug) of the boards to poll.
    boards: list[tuple[int, str]]


@dataclass
class _Outcome:
    """What the requests found, written back in one transaction by `_record_run`."""

    #: (slug, probe marker) of boards a name probe confirmed. Already polled: their postings
    #: are in the run, so they go in with a fresh `last_run_at` and are not fetched twice.
    found: list[tuple[str, str]] = field(default_factory=list)
    #: (miss slug, probe marker) of companies no guess confirmed.
    missed: list[tuple[str, str]] = field(default_factory=list)
    productive: list[int] = field(default_factory=list)
    barren: list[int] = field(default_factory=list)


class _AtsAdapter(BaseAdapter):
    """Shared shape: record slugs, poll each enabled board, prune the barren ones.

    **No transaction is open while a request is out.** A run is three steps: the database work
    that needs no request (`_record_slugs`, then the plan, read in one snapshot); the requests
    (name probes and board polls, up to ~60 a provider); and one transaction that writes back
    what they found. The fetch used to hold a session from the first request to the last, which
    is minutes of open connection — and the first IntegrityError rolled back every board polled
    in it (8 runs from 2026-08-15, see `_probe_key`).

    The write-back cannot be invalidated by what changed while the requests were out, because
    every statement in it is self-contained: a new board goes in `ON CONFLICT DO NOTHING` (a
    concurrent run, or the human, may have added the same slug), and a polled board is updated
    by id with expressions over its own current row — `empty_runs + 1`, and `enabled` only ever
    switched off, so a board the human disabled meanwhile stays disabled and a deleted one is a
    no-op. Nothing read in the plan is written back as a value.
    """

    provider: ClassVar[AtsProvider]

    async def _probe(self, plan: _Plan, outcome: _Outcome) -> list[NormalizedJob]:
        """Guess slugs from company names; return the postings of the boards that confirm.

        The other half of discovery. `_record_slugs` only ever finds a board an aggregator
        linked to, and the aggregators that matter link to themselves: Adzuna's redirect lands
        back on Adzuna (18 of 18 checked), so its postings — which are largely staffing
        agencies anyway — never yield a slug. This half starts from the company name instead.

        A miss is recorded as a disabled board so it is probed once and never again; that is
        what keeps this bounded as the table grows. `board_confirms` decides what counts as a
        hit, because a slug that merely resolves is not evidence of anything.
        """
        known = set(plan.known)
        jobs: list[NormalizedJob] = []
        for company, titles in plan.candidates:
            marker = probe_marker(company)
            hit = False
            for slug in slug_candidates(company):
                if slug in known:
                    hit = True  # already watching it, nothing to record
                    break
                try:
                    postings = await self.fetch_board(slug)
                except Exception:
                    continue  # a 404 is the expected answer to a guess
                if postings and board_confirms(company, slug, titles, postings):
                    hit = True
                    known.add(slug)
                    outcome.found.append((slug, marker))
                    jobs.extend(postings)
                    break
            if not hit:
                # Remember the miss, not the guess: a disabled row keyed on the company so the
                # next run does not spend the same requests to learn the same nothing. Checked
                # against `known` so one run does not try to record the same miss twice; the
                # insert's ON CONFLICT is what makes a collision with another run harmless.
                miss = _miss_slug(company)
                if miss not in known:
                    known.add(miss)
                    outcome.missed.append((miss, marker))
        return jobs

    def _plan(self) -> _Plan:
        """Record the slugs seen in postings, then read the run's plan in one snapshot."""
        with session_scope() as session:
            _record_slugs(session, self.provider)
        with snapshot_scope() as session:
            known = frozenset(
                session.scalars(
                    select(AtsBoard.slug).where(AtsBoard.provider == self.provider)
                ).all()
            )
            # Re-folded on the way in (`probe_marker`), so rows written before the two probe
            # keys agreed still answer for whichever spelling of the company turns up now.
            probed = {
                probe_marker(marker.removeprefix(_BY_NAME))
                for marker in session.scalars(
                    select(AtsBoard.discovered_from).where(
                        AtsBoard.provider == self.provider,
                        AtsBoard.discovered_from.like(f"{_BY_NAME}%"),
                    )
                ).all()
                if marker
            }
            candidates = _companies_worth_probing(session, _PROBE_COMPANIES, probed)
            boards = [
                (board_id, slug)
                for board_id, slug in session.execute(
                    select(AtsBoard.id, AtsBoard.slug)
                    .where(AtsBoard.provider == self.provider, AtsBoard.enabled.is_(True))
                    .order_by(AtsBoard.id)
                ).all()
            ]
        return _Plan(known=known, candidates=candidates, boards=boards)

    def _record_run(self, outcome: _Outcome) -> None:
        """Write back what the requests found, in one transaction (see the class docstring)."""
        now = datetime.now(tz=UTC)
        new_boards = [
            {
                "provider": self.provider,
                "slug": slug,
                "discovered_from": marker,
                "enabled": True,
                "empty_runs": 0,
                "last_run_at": now,
            }
            for slug, marker in outcome.found
        ] + [
            {
                "provider": self.provider,
                "slug": slug,
                "discovered_from": marker,
                "enabled": False,
                "empty_runs": _MAX_EMPTY_RUNS,
                "last_run_at": None,
            }
            for slug, marker in outcome.missed
        ]
        with session_scope() as session:
            if new_boards:
                session.execute(
                    insert(AtsBoard)
                    .values(new_boards)
                    .on_conflict_do_nothing(constraint="uq_ats_boards_provider_slug")
                )
            if outcome.productive:
                session.execute(
                    update(AtsBoard)
                    .where(AtsBoard.id.in_(outcome.productive))
                    .values(empty_runs=0, last_run_at=now)
                )
            if outcome.barren:
                session.execute(
                    update(AtsBoard)
                    .where(AtsBoard.id.in_(outcome.barren))
                    .values(
                        empty_runs=AtsBoard.empty_runs + 1,
                        # SET reads the old row, so this is the count being written.
                        enabled=and_(AtsBoard.enabled, AtsBoard.empty_runs + 1 < _MAX_EMPTY_RUNS),
                        last_run_at=now,
                    )
                )

    async def fetch(self) -> list[NormalizedJob]:
        plan = self._plan()
        outcome = _Outcome()
        jobs = await self._probe(plan, outcome)
        for board_id, slug in plan.boards:
            try:
                postings = await self.fetch_board(slug)
            except Exception:
                # A dead or renamed slug is the expected failure here, not an incident.
                # Treat it as a barren run and let the pruning counter deal with it.
                postings = []
            (outcome.productive if postings else outcome.barren).append(board_id)
            jobs.extend(postings)
        self._record_run(outcome)
        return jobs

    async def fetch_board(self, slug: str) -> list[NormalizedJob]:
        raise NotImplementedError


@register
class GreenhouseAdapter(_AtsAdapter):
    """Greenhouse job boards. `content=true` is what returns the full description."""

    name = "greenhouse"
    provider = AtsProvider.GREENHOUSE

    async def fetch_board(self, slug: str) -> list[NormalizedJob]:
        payload = await get_json(
            f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs", {"content": "true"}
        )
        return [j for j in (self._one(slug, raw) for raw in payload.get("jobs", [])) if j]

    @staticmethod
    def _one(slug: str, raw: dict[str, Any]) -> NormalizedJob | None:
        url, title = raw.get("absolute_url"), raw.get("title")
        if not url or not title:
            return None
        location = (raw.get("location") or {}).get("name")
        return NormalizedJob(
            url=url,
            company=slug,
            title=title,
            description=clip(strip_html(raw.get("content"))),
            location=location,
            is_remote=bool(location and "remote" in location.lower()),
            posted_at=from_iso(raw.get("updated_at")),
            external_id=str(raw.get("id")) if raw.get("id") else None,
        )


@register
class LeverAdapter(_AtsAdapter):
    """Lever postings. `mode=json` returns the full description inline."""

    name = "lever"
    provider = AtsProvider.LEVER

    async def fetch_board(self, slug: str) -> list[NormalizedJob]:
        payload = await get_json(f"https://api.lever.co/v0/postings/{slug}", {"mode": "json"})
        return [j for j in (self._one(slug, raw) for raw in payload or []) if j]

    @staticmethod
    def _one(slug: str, raw: dict[str, Any]) -> NormalizedJob | None:
        url, title = raw.get("hostedUrl"), raw.get("text")
        if not url or not title:
            return None
        categories = raw.get("categories") or {}
        location = categories.get("location")
        workplace = str(categories.get("commitment") or "") + str(raw.get("workplaceType") or "")
        posted = raw.get("createdAt")
        return NormalizedJob(
            url=url,
            company=slug,
            title=title,
            description=clip(strip_html(raw.get("descriptionPlain") or raw.get("description"))),
            location=location,
            is_remote="remote" in f"{location} {workplace}".lower(),
            posted_at=datetime.fromtimestamp(int(posted) / 1000, tz=UTC) if posted else None,
            external_id=str(raw.get("id")) if raw.get("id") else None,
        )


@register
class AshbyAdapter(_AtsAdapter):
    """Ashby job boards. The posting API is public and needs no key."""

    name = "ashby"
    provider = AtsProvider.ASHBY

    async def fetch_board(self, slug: str) -> list[NormalizedJob]:
        payload = await get_json(
            f"https://api.ashbyhq.com/posting-api/job-board/{slug}",
            {"includeCompensation": "false"},
        )
        return [j for j in (self._one(slug, raw) for raw in payload.get("jobs", [])) if j]

    @staticmethod
    def _one(slug: str, raw: dict[str, Any]) -> NormalizedJob | None:
        url, title = raw.get("jobUrl"), raw.get("title")
        if not url or not title:
            return None
        return NormalizedJob(
            url=url,
            company=raw.get("companyName") or slug,
            title=title,
            description=clip(strip_html(raw.get("descriptionHtml") or raw.get("descriptionPlain"))),
            location=raw.get("location"),
            is_remote=bool(raw.get("isRemote")),
            posted_at=from_iso(raw.get("publishedAt")),
            external_id=str(raw.get("id")) if raw.get("id") else None,
        )


@register
class RecruiteeAdapter(_AtsAdapter):
    """Recruitee boards, served from a per-company subdomain.

    `follow_redirects` is off for a reason that cost a false positive during the 2026-08-03
    feasibility probe: `justplay.recruitee.com` 302s to `goodrec.recruitee.com`, a different
    company entirely. Followed, an unregistered subdomain resolves to whoever inherited it and
    reports a confident wrong answer; unfollowed it is the miss it actually is.
    """

    name = "recruitee"
    provider = AtsProvider.RECRUITEE

    async def fetch_board(self, slug: str) -> list[NormalizedJob]:
        payload = await get_json(
            f"https://{slug}.recruitee.com/api/offers/", follow_redirects=False
        )
        return [j for j in (self._one(slug, raw) for raw in payload.get("offers", [])) if j]

    @staticmethod
    def _one(slug: str, raw: dict[str, Any]) -> NormalizedJob | None:
        url = raw.get("careers_apply_url") or raw.get("careers_url")
        title = raw.get("title")
        if not url or not title:
            return None
        location = raw.get("location") or raw.get("city")
        return NormalizedJob(
            url=url,
            company=raw.get("company_name") or slug,
            title=title,
            description=clip(strip_html(raw.get("description") or raw.get("requirements"))),
            location=location,
            is_remote=str(raw.get("remote")).lower() == "true",
            posted_at=from_iso((raw.get("published_at") or "").replace(" UTC", "+00:00")),
            external_id=str(raw.get("id")) if raw.get("id") else None,
        )


@register
class SmartRecruitersAdapter(_AtsAdapter):
    """SmartRecruiters postings.

    The list endpoint carries no description — SmartRecruiters serves that from a per-posting
    resource, which would be one extra request per row. We take the list only and let the
    posting stand on its title, location and company: `matching/filters.py` never had a
    minimum-description rule, and `drafting/screen.py` declines what it cannot judge. A thin
    row that ranks is still a pointer to a real employer's own apply page, which is the whole
    reason this vendor is here.
    """

    name = "smartrecruiters"
    provider = AtsProvider.SMARTRECRUITERS

    async def fetch_board(self, slug: str) -> list[NormalizedJob]:
        payload = await get_json(f"https://api.smartrecruiters.com/v1/companies/{slug}/postings")
        return [j for j in (self._one(slug, raw) for raw in payload.get("content", [])) if j]

    @staticmethod
    def _one(slug: str, raw: dict[str, Any]) -> NormalizedJob | None:
        title, posting_id = raw.get("name"), raw.get("id")
        if not title or not posting_id:
            return None
        company = (raw.get("company") or {}).get("identifier") or slug
        location = raw.get("location") or {}
        return NormalizedJob(
            url=f"https://jobs.smartrecruiters.com/{company}/{posting_id}",
            company=(raw.get("company") or {}).get("name") or slug,
            title=title,
            description=clip(
                strip_html(
                    raw.get("jobAd", {}).get("sections", {}).get("jobDescription", {}).get("text")
                )
            ),
            location=location.get("fullLocation") or location.get("city"),
            is_remote=bool(location.get("remote")),
            posted_at=from_iso(raw.get("releasedDate")),
            external_id=str(posting_id),
        )


def known_boards(providers: Iterable[AtsProvider] | None = None) -> list[tuple[str, str, bool]]:
    """(provider, slug, enabled) for `funnel doctor` and manual inspection."""
    wanted = list(providers or list(AtsProvider))
    with session_scope() as session:
        rows = session.execute(
            select(AtsBoard.provider, AtsBoard.slug, AtsBoard.enabled)
            .where(AtsBoard.provider.in_(wanted))
            .order_by(AtsBoard.provider, AtsBoard.slug)
        ).all()
        return [(str(p), s, e) for p, s, e in rows]
