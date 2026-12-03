r"""Check that every number on a poster is also in the report (gate G10b): a wrong digit on the poster must not go unnoticed.

    python -m report.poster_numbers_check poster.pdf report.pdf [--allow NUMBER ...]

The text of both PDFs comes from pdftotext (as in report.gate). A number is a run of digits with optional thousands groups and decimals ("4,000", "0.9754",
"3.12.10"), or a decimal without its integer part (".5"), with an optional minus sign ("-" or U+2212). Digits that belong to a label are not numbers: the 6 of "E6",
the 64 of "w64", the 560 of "COMP560" (a number may not follow a letter, a digit or a point). A sign right after a digit or a letter is a dash, so "10-20" holds 10 and
20. Thousands separators are ignored ("4,000" is 4000); everything else is compared as written: "0.50" is not "0.5", "-15.5" is not "15.5", "64" is not part of
"640". A plus sign, a percent sign and units are not part of a number. Numbers that cannot be in the report (the year, the course number, the poster's size) are
named with --allow.

Exit status: 0 when every number on the poster is in the report; 1 when some are not, or when the poster text holds no numbers at all (which usually means its text
is outlined or cannot be extracted, and then nothing was checked); 2 when the check could not run (pdftotext is missing or failed, or a file does not exist).

Needs pdftotext on PATH; MiKTeX ships it.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from report import gate
from report.check_pdf import plural

_NUMBER = re.compile(r"(?<![A-Za-z_\d.])[-−]?(?:\d+(?:,\d{3})*(?:\.\d+)*|\.\d+)(?!\d)")


@dataclass
class Result:
    problems: list[str]
    poster_count: int      # numbers on the poster, repeats counted
    poster_distinct: int
    report_distinct: int
    poster_pages: int


def _normal(token: str) -> str:
    return token.replace(",", "").replace("−", "-")


def numbers_in(text: str) -> list[str]:
    """Every number in the text, in order and repeats included, in one normal form (no thousands separators, an ASCII minus sign)."""
    return [_normal(match.group(0)) for match in _NUMBER.finditer(text)]


def number_token(text: str) -> str:
    """The normal form of a text that is exactly one number; ValueError for anything else."""
    if _NUMBER.fullmatch(text) is None:
        raise ValueError(f"not a single number: {text!r}")
    return _normal(text)


def missing_numbers(poster_pages: Sequence[str], report_pages: Sequence[str], allowed: Iterable[str] = ()) -> list[tuple[str, list[int]]]:
    """The numbers of the poster that are not in the report and not allowed, each with the poster pages (from 1) that hold it, in order of first appearance.

    Each allowed text must be exactly one number, written as on the poster ("4,000" and a Unicode minus are fine); anything else is a ValueError.
    """
    known = {number for page in report_pages for number in numbers_in(page)} | {number_token(number) for number in allowed}
    pages_of: dict[str, list[int]] = {}
    for page_number, text in enumerate(poster_pages, start=1):
        for number in numbers_in(text):
            if number not in known:
                pages = pages_of.setdefault(number, [])
                if not pages or pages[-1] != page_number:
                    pages.append(page_number)
    return list(pages_of.items())


def check(poster: Path, report: Path, allowed: Iterable[str] = (), run: gate.Run = subprocess.run, which: gate.Which = shutil.which) -> Result:
    """Compare the numbers of two PDFs; raises gate.GateError when the check cannot run."""
    for path in (poster, report):
        if not path.is_file():
            raise gate.GateError(f"no such file: {path}")
    poster_pages = gate.pdf_pages(poster, run, which)
    report_pages = gate.pdf_pages(report, run, which)
    found = [number for page in poster_pages for number in numbers_in(page)]
    problems = [] if found else ["the poster text holds no numbers, so there is nothing to check (is its text extractable?)"]
    for number, pages in missing_numbers(poster_pages, report_pages, allowed):
        problems.append(f"{number} on the poster ({'page' if len(pages) == 1 else 'pages'} {', '.join(map(str, pages))}) is not in the report")
    report_numbers = {number for page in report_pages for number in numbers_in(page)}
    return Result(problems, len(found), len(set(found)), len(report_numbers), len(poster_pages))


def _allowed_number(text: str) -> str:
    try:
        return number_token(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def main(argv: Sequence[str] | None = None, run: gate.Run = subprocess.run, which: gate.Which = shutil.which, stdout=None, stderr=None) -> int:
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    for stream in (stdout, stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # a console that cannot show a character must not turn into a crash
    parser = argparse.ArgumentParser(prog="python -m report.poster_numbers_check", description="Check that every number in the poster PDF's text is also in the report PDF's text.")
    parser.add_argument("poster", type=Path, help="the poster PDF")
    parser.add_argument("report", type=Path, help="the report PDF")
    parser.add_argument("--allow", nargs="+", type=_allowed_number, default=[], metavar="NUMBER",
                        help="numbers that may be on the poster without being in the report (the year, the course number, the poster's size)")
    args = parser.parse_args(argv)
    try:
        result = check(args.poster, args.report, args.allow, run, which)
    except gate.GateError as error:
        print(f"poster_numbers_check could not run: {error}", file=stderr)
        return 2
    print(f"{args.poster}: {plural(result.poster_count, 'number')} ({result.poster_distinct} distinct) on {plural(result.poster_pages, 'page')}; "
          f"{args.report}: {plural(result.report_distinct, 'distinct number')}", file=stdout)
    if args.allow:
        print(f"allowed without a check: {', '.join(args.allow)}", file=stdout)
    if result.problems:
        print(f"FAIL: {plural(len(result.problems), 'problem')}", file=stdout)
        for problem in result.problems:
            print(f"  - {problem}", file=stdout)
        return 1
    print("PASS: every number on the poster is in the report", file=stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
