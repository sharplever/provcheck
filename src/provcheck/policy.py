"""The publication policy: per provider, whether a public report may name it.

TOML, `version = 1`, `reviewed_on = <date>`, then `[providers.<name>]` tables. Unknown keys and
statuses are refused; so is a policy whose review, or any `named`/`permission` entry's reading
of the terms, is older than 90 days or in the future. Unknown providers are `anonymised`.
No error message repeats a value from the file.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from provcheck.errors import InputError, RefusedError
from provcheck.io import PathLike, read_text

VERSION = 1
MAX_AGE_DAYS = 90
STATUSES = ("named", "anonymised", "permission", "do-not-publish", "do-not-probe")
NAMING = frozenset({"named", "permission"})
WITHHOLD = frozenset({"do-not-publish", "do-not-probe"})  # do-not-probe: not published either
ANONYMISED = "anonymised"

# Higher is more restrictive; ties go to the earlier name in STATUSES order below.
_RESTRICTIVENESS = {
    "named": 0,
    "permission": 0,
    "anonymised": 1,
    "do-not-probe": 2,
    "do-not-publish": 2,
}
_TIE_ORDER = ("do-not-publish", "do-not-probe", "anonymised", "permission", "named")
_TOP_KEYS = frozenset({"version", "reviewed_on", "providers"})
_ENTRY_KEYS = frozenset(
    {"status", "aliases", "tags", "terms_url", "read_on", "clause", "reviewer", "permission_ref"}
)
_TEXT_KEYS = ("terms_url", "clause", "reviewer", "permission_ref")


def normalise(name: str) -> str:
    return name.strip().casefold()


@dataclass(frozen=True)
class ProviderEntry:
    status: str
    aliases: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()  # exact endpoint tags a report may print; none listed: none approved
    terms_url: str | None = None
    read_on: date | None = None
    clause: str | None = None
    reviewer: str | None = None
    permission_ref: str | None = None


def _is_date(value: Any) -> bool:
    # `datetime` is a subclass of `date`; a timestamp is not a date.
    return isinstance(value, date) and not isinstance(value, datetime)


def _check_age(day: date, today: date, what: str) -> None:
    if day > today:
        raise RefusedError(f"policy: {what} is in the future")
    if (today - day).days > MAX_AGE_DAYS:
        raise RefusedError(f"policy: {what} is older than {MAX_AGE_DAYS} days; review it again")


def _entry(raw: Any, where: str) -> ProviderEntry:
    if not isinstance(raw, dict):
        raise InputError(f"policy: {where} is not a table")
    if set(raw) - _ENTRY_KEYS:
        raise InputError(f"policy: {where} has an unknown key")
    status = raw.get("status")
    if status not in STATUSES:
        raise InputError(f"policy: {where} has no status or an unknown one")
    aliases = raw.get("aliases", [])
    if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
        raise InputError(f"policy: {where} aliases must be a list of strings")
    tags = raw.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) and t for t in tags):
        raise InputError(f"policy: {where} tags must be a list of non-empty strings")
    for key in _TEXT_KEYS:
        if key in raw and not isinstance(raw[key], str):
            raise InputError(f"policy: {where} {key} must be a string")
    read_on = raw.get("read_on")
    if read_on is not None and not _is_date(read_on):
        raise InputError(f"policy: {where} read_on must be a date (YYYY-MM-DD, unquoted)")
    if status == "permission" and not raw.get("permission_ref", "").strip():
        # A blank reference names no permission: it must never authorise naming.
        raise InputError(f"policy: {where} has status permission but no permission_ref")
    if status != "permission" and "permission_ref" in raw:
        raise InputError(f"policy: {where} has a permission_ref but status is not permission")
    if status in NAMING and read_on is None:
        raise RefusedError(f"policy: {where} names a provider but has no read_on date")
    return ProviderEntry(
        status=status,
        aliases=tuple(normalise(a) for a in aliases),
        tags=tuple(tags),
        terms_url=raw.get("terms_url"),
        read_on=read_on,
        clause=raw.get("clause"),
        reviewer=raw.get("reviewer"),
        permission_ref=raw.get("permission_ref"),
    )


def most_restrictive(statuses: set[str]) -> str:
    top = max(_RESTRICTIVENESS[s] for s in statuses)
    return next(s for s in _TIE_ORDER if s in statuses and _RESTRICTIVENESS[s] == top)


@dataclass(frozen=True)
class Policy:
    version: int
    reviewed_on: date
    providers: dict[str, ProviderEntry] = field(default_factory=dict)  # normalised name

    @classmethod
    def load(cls, path: PathLike, *, today: date) -> Policy:
        text = read_text(path, label="policy")
        try:
            data = tomllib.loads(text)
        # ValueError covers TOMLDecodeError and an integer too long to convert.
        except (ValueError, RecursionError):
            raise InputError("policy: not valid TOML") from None
        return cls.from_dict(data, today=today)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, today: date) -> Policy:
        if set(data) - _TOP_KEYS:
            raise InputError("policy: unknown top-level key")
        version = data.get("version")
        if isinstance(version, bool) or version != VERSION:
            raise InputError(f"policy: version must be {VERSION}")
        reviewed_on = data.get("reviewed_on")
        if not isinstance(reviewed_on, date) or isinstance(reviewed_on, datetime):
            raise InputError("policy: reviewed_on must be a date (YYYY-MM-DD, unquoted)")
        raw_providers = data.get("providers", {})
        if not isinstance(raw_providers, dict):
            raise InputError("policy: providers must be a table of provider tables")
        providers: dict[str, ProviderEntry] = {}
        for index, (name, raw) in enumerate(raw_providers.items(), start=1):
            where = f"provider entry {index}"
            key = normalise(name)
            if not key or key in providers:
                raise InputError(f"policy: {where} repeats a provider name or is empty")
            providers[key] = _entry(raw, where)
        policy = cls(version=VERSION, reviewed_on=reviewed_on, providers=providers)
        policy.check_fresh(today)
        return policy

    def check_fresh(self, today: date) -> None:
        """Refuse a stale or future-dated review, or a stale reading of named terms."""
        _check_age(self.reviewed_on, today, "reviewed_on")
        for index, entry in enumerate(self.providers.values(), start=1):
            if entry.status in NAMING and entry.read_on is not None:
                _check_age(entry.read_on, today, f"read_on of provider entry {index}")

    def _entries(self, name: str) -> list[ProviderEntry]:
        """The entries a normalised name matches: by provider key or by alias."""
        return [
            entry for key, entry in self.providers.items() if name == key or name in entry.aliases
        ]

    def _lookup(self, name: str) -> str:
        """The most restrictive status of the entries `name` matches; unmatched: anonymised."""
        matched = {entry.status for entry in self._entries(name)}
        return most_restrictive(matched) if matched else ANONYMISED

    @staticmethod
    def _names(provider: str | None, tag: str | None) -> set[str]:
        """The normalised names a record provider and a tag prefix look up (see `status_of`)."""
        names = set()
        if provider is not None and normalise(provider):
            names.add(normalise(provider))
        # The tag prefix; a tag without "/" is looked up whole (never fail open).
        if tag is not None and normalise(tag.split("/", 1)[0]):
            names.add(normalise(tag.split("/", 1)[0]))
        return names

    def status_of(self, provider: str | None, tag: str | None) -> str:
        """Status for a record provider and an endpoint tag (`provider/variant`).

        Both the provider and the tag prefix are looked up; each one that matches no entry
        counts as `anonymised`, and the most restrictive result wins (fail closed: a named
        provider does not name a tag owned by an unknown one)."""
        names = self._names(provider, tag)
        if not names:
            return ANONYMISED
        return most_restrictive({self._lookup(n) for n in names})

    def probe_forbidden(self, provider: str | None, tag: str | None) -> bool:
        """True when any entry matched by the provider, the tag prefix or an alias is
        `do-not-probe`; independent of `most_restrictive`, so a `do-not-publish` entry of the
        same provider cannot hide it."""
        return any(
            entry.status == "do-not-probe"
            for name in self._names(provider, tag)
            for entry in self._entries(name)
        )

    def approved_tag(self, provider: str | None, tag: str | None) -> bool:
        """True only when a `named`/`permission` entry matching the tag's prefix lists this
        exact tag (case-sensitive, whole string). `tags` absent or empty approves nothing."""
        if not tag or not normalise(tag.split("/", 1)[0]):
            return False
        prefix = normalise(tag.split("/", 1)[0])
        return self.status_of(provider, tag) in NAMING and any(
            entry.status in NAMING and tag in entry.tags
            for key, entry in self.providers.items()
            if prefix == key or prefix in entry.aliases
        )
