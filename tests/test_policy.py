from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from provcheck import cli
from provcheck.errors import InputError, RefusedError
from provcheck.policy import Policy

TODAY = date(2026, 3, 1)
ROOT = Path(__file__).resolve().parent.parent


def ago(days: int) -> str:
    return (TODAY - timedelta(days=days)).isoformat()


def write(tmp_path: Path, text: str, name: str = "policy.toml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def named(name: str, read_on: str, **extra: str) -> str:
    lines = [
        f"[providers.{name}]",
        'status = "named"',
        'terms_url = "https://example.invalid/terms"',
        f"read_on = {read_on}",
        'clause = "benchmarks may be published"',
        'reviewer = "R"',
    ]
    lines += [f'{k} = "{v}"' for k, v in extra.items()]
    return "\n".join(lines) + "\n"


def head(reviewed: int = 0) -> str:
    return f"version = 1\nreviewed_on = {ago(reviewed)}\n"


def test_empty_policy_everyone_is_anonymised(tmp_path: Path) -> None:
    policy = Policy.load(write(tmp_path, head()), today=TODAY)
    assert policy.status_of("acme", "acme/fp8") == "anonymised"
    assert policy.status_of(None, None) == "anonymised"


def test_named_entry_at_90_days_passes_and_at_91_is_refused(tmp_path: Path) -> None:
    fresh = head() + named("acme", ago(1))
    ok = Policy.load(write(tmp_path, fresh + named("bravo", ago(90))), today=TODAY)
    assert ok.status_of("bravo", "bravo/x") == "named"
    with pytest.raises(RefusedError):
        Policy.load(write(tmp_path, fresh + named("bravo", ago(91))), today=TODAY)


def test_reviewed_on_older_than_90_days_is_refused(tmp_path: Path) -> None:
    Policy.load(write(tmp_path, head(90)), today=TODAY)
    with pytest.raises(RefusedError):
        Policy.load(write(tmp_path, head(91)), today=TODAY)


def test_future_dates_are_refused(tmp_path: Path) -> None:
    with pytest.raises(RefusedError):
        Policy.load(write(tmp_path, head(-1)), today=TODAY)
    with pytest.raises(RefusedError):
        Policy.load(write(tmp_path, head() + named("acme", ago(-1))), today=TODAY)


def test_stale_anonymised_entry_is_not_refused(tmp_path: Path) -> None:
    text = head() + f'[providers.acme]\nstatus = "anonymised"\nread_on = {ago(400)}\n'
    assert Policy.load(write(tmp_path, text), today=TODAY).status_of("acme", None) == "anonymised"


def test_permission_needs_a_reference_and_a_fresh_read(tmp_path: Path) -> None:
    entry = named("acme", ago(3)).replace('"named"', '"permission"')
    with pytest.raises(InputError):
        Policy.load(write(tmp_path, head() + entry), today=TODAY)
    policy = Policy.load(write(tmp_path, head() + entry + 'permission_ref = "L-1"\n'), today=TODAY)
    assert policy.status_of("acme", None) == "permission"


@pytest.mark.parametrize("ref", ['""', '"   "', '"\\t\\n"'])
def test_a_blank_permission_reference_is_refused(
    tmp_path: Path, ref: str, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = named("acme", ago(3)).replace('"named"', '"permission"')
    path = write(tmp_path, head() + entry + f"permission_ref = {ref}\n")
    with pytest.raises(InputError, match="permission_ref"):
        Policy.load(path, today=TODAY)
    # Refused before any result is read: the result file does not even exist.
    code = cli.main(["report", str(tmp_path / "missing.json"), "--public", "--policy", str(path)])
    assert code == 2
    assert "permission_ref" in capsys.readouterr().err


def test_named_without_read_on_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RefusedError):
        Policy.load(write(tmp_path, head() + '[providers.acme]\nstatus = "named"\n'), today=TODAY)


@pytest.mark.parametrize(
    "text",
    [
        head() + '[providers.acme]\nstatus = "famous"\n',
        head() + '[providers.acme]\nstatus = "named"\nshoe_size = 9\n',
        head() + "colour = 1\n",
        "version = 2\n" + f"reviewed_on = {ago(0)}\n",
        "version = true\n" + f"reviewed_on = {ago(0)}\n",
        "version = 1\n",
        'version = 1\nreviewed_on = "2026-03-01"\n',
        f"version = 1\nreviewed_on = {TODAY.isoformat()}T10:00:00\n",
        head() + '[providers.acme]\nstatus = "anonymised"\naliases = "acme inc"\n',
        head() + '[providers.acme]\nstatus = "anonymised"\npermission_ref = "L-1"\n',
        head() + '[providers.acme]\nstatus = "anonymised"\n[providers.ACME]\nstatus = "named"\n',
        head() + "providers = 3\n",
        "this is = not toml [",
    ],
)
def test_malformed_policies_are_input_errors(tmp_path: Path, text: str) -> None:
    with pytest.raises(InputError):
        Policy.load(write(tmp_path, text), today=TODAY)


def test_errors_echo_nothing_from_the_file(tmp_path: Path) -> None:
    path = write(tmp_path, head() + '[providers.CANARY-ACME]\nstatus = "CANARY-STATUS"\n')
    with pytest.raises(InputError) as info:
        Policy.load(path, today=TODAY)
    assert "CANARY" not in str(info.value)


def test_names_and_aliases_are_normalised(tmp_path: Path) -> None:
    text = head() + named("acme", ago(2)) + 'aliases = ["  Acme Inc ", "ACME-CLOUD"]\n'
    policy = Policy.load(write(tmp_path, text), today=TODAY)
    assert policy.status_of(" ACME ", None) == "named"
    assert policy.status_of("acme inc", None) == "named"
    assert policy.status_of(None, "Acme-Cloud/fp8") == "named"
    assert policy.status_of("Acme Inc", "acme/fp8") == "named"


def test_tag_prefix_matches_a_do_not_publish_entry(tmp_path: Path) -> None:
    text = head() + '[providers.acme]\nstatus = "do-not-publish"\n'
    policy = Policy.load(write(tmp_path, text), today=TODAY)
    assert policy.status_of("Acme Inc", "acme/fp8") == "do-not-publish"


def test_most_restrictive_match_wins(tmp_path: Path) -> None:
    text = head() + named("acme", ago(2)) + '[providers.bravo]\nstatus = "do-not-probe"\n'
    text += '[providers.cirrus]\nstatus = "anonymised"\naliases = ["acme"]\n'
    policy = Policy.load(write(tmp_path, text), today=TODAY)
    assert policy.status_of("acme", None) == "anonymised"  # name and alias both match
    assert policy.status_of("acme", "bravo/x") == "do-not-probe"


def test_unmatched_half_of_provider_and_tag_fails_closed(tmp_path: Path) -> None:
    # A named entry for the record provider does not name a tag owned by an unknown provider.
    policy = Policy.load(write(tmp_path, head() + named("acme", ago(2))), today=TODAY)
    assert policy.status_of("acme", "acme/fp8") == "named"
    assert policy.status_of("acme", "zulu/fp8") == "anonymised"


def test_example_policy_loads_and_is_empty() -> None:
    text = (ROOT / "examples" / "policy.toml").read_text(encoding="utf-8")
    assert "reviewed_on" in text and "[providers." in text  # commented entries
    reviewed = next(line for line in text.splitlines() if line.startswith("reviewed_on"))
    # The day after its review, injected: never the system date.
    day = date.fromisoformat(reviewed.split("=", 1)[1].strip()) + timedelta(days=1)
    policy = Policy.load(ROOT / "examples" / "policy.toml", today=day)
    assert policy.providers == {}


def test_stale_policy_exits_2_on_the_command_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The CLI uses the system date; a policy reviewed in 2000 is stale on any run of this test.
    path = write(tmp_path, "version = 1\nreviewed_on = 2000-01-01\n")
    code = cli.main(["report", str(path), "--public", "--policy", str(path)])
    out, err = capsys.readouterr()
    assert code == 2 and out == ""
    assert "90 days" in err and str(tmp_path) not in err


@pytest.mark.parametrize(
    "entry",
    [
        '[providers.acme]\nstatus = "anonymised"\nread_on = "2026-03-01"\n',
        '[providers.acme]\nstatus = "anonymised"\nclause = 3\n',
        "[providers]\nacme = 1\n",
    ],
)
def test_malformed_entries_are_input_errors(tmp_path: Path, entry: str) -> None:
    with pytest.raises(InputError):
        Policy.load(write(tmp_path, head() + entry), today=TODAY)


def test_a_tag_without_a_slash_is_looked_up_whole(tmp_path: Path) -> None:
    text = head() + '[providers.acme]\nstatus = "do-not-publish"\n'
    policy = Policy.load(write(tmp_path, text), today=TODAY)
    assert policy.status_of("Acme Inc", "acme") == "do-not-publish"
    assert policy.status_of(None, " ACME ") == "do-not-publish"


def test_approved_tag_needs_the_exact_listed_tag(tmp_path: Path) -> None:
    body = head() + named(
        "acme",
        ago(1),
    ).replace('status = "named"', 'status = "named"\ntags = ["acme/fp8"]\naliases = ["acme inc"]')
    policy = Policy.load(write(tmp_path, body), today=TODAY)
    assert policy.approved_tag("acme", "acme/fp8")
    assert policy.approved_tag(None, "acme/fp8")
    for tag in ("acme/FP8", "acme/fp8 ", "acme/fp", "acme", "", None, "bravo/fp8"):
        assert not policy.approved_tag("acme", tag)
    assert not policy.approved_tag("bravo", "acme/fp8")  # an unknown provider fails closed


def test_tags_are_not_approved_by_a_non_naming_entry(tmp_path: Path) -> None:
    body = head() + '[providers.acme]\nstatus = "anonymised"\ntags = ["acme/fp8"]\n'
    assert not Policy.load(write(tmp_path, body), today=TODAY).approved_tag("acme", "acme/fp8")


def test_entry_without_tags_approves_nothing(tmp_path: Path) -> None:
    policy = Policy.load(write(tmp_path, head() + named("acme", ago(1))), today=TODAY)
    assert policy.providers["acme"].tags == ()
    assert not policy.approved_tag("acme", "acme/fp8")


@pytest.mark.parametrize("value", ["'acme/fp8'", "[1]", "['']", "{a = 1}"])
def test_malformed_tags_are_input_errors(tmp_path: Path, value: str) -> None:
    body = head() + f'[providers.acme]\nstatus = "anonymised"\ntags = {value}\n'
    with pytest.raises(InputError) as err:
        Policy.load(write(tmp_path, body), today=TODAY)
    assert "acme" not in str(err.value)
