"""Tests for requirements-lock.txt: the package versions the recorded experiments ran on.

requirements.txt names four packages without versions. Every protocol.json that records an environment says which versions the run used, so the lock file
is not a guess: these tests compare it, pin by pin, with that record (all of it, not one protocol), and with the README line that points to it.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "requirements-lock.txt"
REQUIREMENTS = ROOT / "requirements.txt"
README = ROOT / "README.md"
EXPERIMENTS = ROOT / "phonebook" / "experiments"

PINS = {"matplotlib": "3.10.9", "numpy": "2.1.3", "pytest": "9.1.0", "torch": "2.12.0"}   # as recorded in the protocols, read 2026-12-02
PYTHON = "3.12.10"
TORCH_BUILD = "2.12.0+cpu"
PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==(\d+(?:\.\d+)*)$")


def parse_lock(text: str) -> dict[str, str]:
    """{package: version} of a lock file; a line must be blank, a comment, or exactly name==version, and a package may be pinned once."""
    pins: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = PIN.fullmatch(line)
        assert match, f"line {number} is not an exact pin (name==version): {line!r}"
        name = match.group(1).lower()
        assert name not in pins, f"line {number}: {name} is pinned twice"
        pins[name] = match.group(2)
    return pins


def lock_text() -> str:
    assert LOCK.is_file(), "requirements-lock.txt is missing"
    return LOCK.read_text(encoding="utf-8")


def names_in_requirements() -> set[str]:
    lines = (line.strip() for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines())
    return {line.lower() for line in lines if line and not line.startswith("#")}


def recorded_environments() -> list[tuple[str, dict]]:
    """(protocol path, environment block) of every protocol.json under the experiments folder that has one."""
    found = []
    for path in sorted(EXPERIMENTS.rglob("protocol.json")):
        environment = json.loads(path.read_text(encoding="utf-8")).get("environment")
        if environment is not None:
            found.append((path.relative_to(EXPERIMENTS).as_posix(), environment))
    return found


# --- the parser itself

def test_parse_lock_reads_pins_and_skips_comments_and_blank_lines():
    assert parse_lock("# note\n\nnumpy==2.1.3\n  torch==2.12.0  \r\nmatplotlib==3.10.9\n") == {"numpy": "2.1.3", "torch": "2.12.0", "matplotlib": "3.10.9"}


@pytest.mark.parametrize("line", ["numpy", "numpy>=2.1.3", "numpy~=2.1", "numpy==2.1.*", "numpy==", "==2.1.3", "numpy == 2.1.3", "numpy==2.1.3 # note",
                                  "numpy==2.1.3; python_version>'3'", "--index-url https://example.org", "-r requirements.txt", "numpy===2.1.3", "numpy==2.1.3rc1"])
def test_parse_lock_refuses_a_line_that_is_not_an_exact_pin(line):
    with pytest.raises(AssertionError, match="not an exact pin"):
        parse_lock(line + "\n")


def test_parse_lock_refuses_the_same_package_twice_even_in_another_case():
    with pytest.raises(AssertionError, match="pinned twice"):
        parse_lock("numpy==2.1.3\nNumPy==2.1.3\n")


# --- the lock file

def test_the_lock_file_pins_each_package_to_exactly_one_version():
    assert parse_lock(lock_text()) == PINS


def test_the_lock_file_names_the_packages_of_requirements_txt_and_no_others():
    assert set(parse_lock(lock_text())) == names_in_requirements()


def test_the_lock_file_says_which_python_and_which_torch_build_it_goes_with():
    comments = [line for line in lock_text().splitlines() if line.startswith("#")]
    assert any(f"Python {PYTHON}" in line for line in comments)
    assert any(TORCH_BUILD in line for line in comments)


def line_end_problem(raw: bytes) -> str | None:
    """Why the bytes of a file are not "one kind of line ending and one newline at the end" (None when they are).
    Both kinds are accepted: pip reads either, and a Windows checkout with core.autocrlf=true holds the file with CRLF."""
    unified = raw.replace(b"\r\n", b"\n")
    if b"\r" in unified:
        return "a carriage return that is not part of a CRLF line ending"
    if raw.count(b"\r\n") not in (0, raw.count(b"\n")):
        return "a mix of LF and CRLF line endings"
    if not unified.endswith(b"\n"):
        return "no newline at the end"
    if unified.endswith(b"\n\n"):
        return "a blank line at the end"
    return None


@pytest.mark.parametrize("raw", [b"numpy==2.1.3\ntorch==2.12.0\n", b"numpy==2.1.3\r\ntorch==2.12.0\r\n"], ids=["LF", "CRLF"])
def test_the_line_ending_check_accepts_a_file_with_lf_or_with_crlf_endings(raw):
    assert line_end_problem(raw) is None


@pytest.mark.parametrize(("raw", "problem"), [
    (b"numpy==2.1.3\r\ntorch==2.12.0\n", "mix"),
    (b"numpy==2.1.3\ntorch==2.12.0\r\n", "mix"),
    (b"numpy==2.1.3\rtorch==2.12.0\n", "carriage return"),
    (b"numpy==2.1.3\r\rtorch==2.12.0\n", "carriage return"),
    (b"numpy==2.1.3\r\ntorch==2.12.0\r", "carriage return"),
    (b"numpy==2.1.3\ntorch==2.12.0", "no newline"),
    (b"numpy==2.1.3\r\ntorch==2.12.0", "no newline"),
    (b"", "no newline"),
    (b"numpy==2.1.3\ntorch==2.12.0\n\n", "blank line"),
    (b"numpy==2.1.3\r\ntorch==2.12.0\r\n\r\n", "blank line"),
], ids=["CRLF then LF", "LF then CRLF", "lone CR", "CR before a CRLF", "CR at the end", "no newline LF", "no newline CRLF", "empty", "blank line LF", "blank line CRLF"])
def test_the_line_ending_check_rejects_a_mix_a_lone_carriage_return_and_a_bad_end(raw, problem):
    assert problem in (line_end_problem(raw) or "")


def test_the_lock_file_has_one_kind_of_line_ending_and_ends_with_one_newline():
    lock_text()   # fails with a clear message when the file is missing
    assert line_end_problem(LOCK.read_bytes()) is None


# --- the record it is compared with

def test_the_experiments_folder_holds_recorded_environments_to_compare_with():
    assert len(recorded_environments()) >= 70   # 79 on 2026-12-02; an empty or tiny set would make the comparisons below mean nothing


def test_the_pins_equal_the_package_versions_of_every_recorded_environment():
    pins = parse_lock(lock_text())
    differing = [(path, environment["packages"]) for path, environment in recorded_environments() if environment["packages"] != pins]
    assert not differing, f"{len(differing)} protocols record other versions, first: {differing[0]}"


def test_every_recorded_environment_ran_the_python_and_torch_build_of_the_lock_file():
    for path, environment in recorded_environments():
        assert environment["python"].split()[0] == PYTHON, path
        assert environment["torch_version"] == TORCH_BUILD, path


def test_the_torch_build_is_the_pinned_torch_with_the_cpu_tag():
    assert TORCH_BUILD == f"{PINS['torch']}+cpu"


# --- the README line

def readme_line() -> str:
    lines = [line for line in README.read_text(encoding="utf-8").splitlines() if "requirements-lock.txt" in line]
    assert len(lines) == 1, f"the README should point to requirements-lock.txt once, it does {len(lines)} times"
    return lines[0]


def test_the_readme_points_to_the_lock_file_once():
    readme_line()


def test_the_readme_line_names_the_python_and_the_four_versions_of_the_lock_file():
    line = readme_line()
    assert f"Python {PYTHON}" in line
    for name, version in parse_lock(lock_text()).items():
        assert f"{name} {version}" in line, name


def test_the_readme_still_points_to_requirements_txt_for_other_versions():
    assert "pip install -r requirements.txt" in README.read_text(encoding="utf-8")
