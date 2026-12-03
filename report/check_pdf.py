r"""Check a finished PDF before it is handed in: page size, embedded fonts and extractable text.

    python -m report.check_pdf report.pdf --kind report
    python -m report.check_pdf poster.pdf --kind poster

Every page of a report must be 612 x 792 pt (US letter) and every page of a poster 2160 x 2880 pt (30 x 40 in), each within 1 pt, as a viewer shows the page (a page
turned by 90 or 270 degrees with /Rotate counts with its width and height swapped, as pdflscape makes one). Every font the file
lists must be embedded. Every page must give some text back to pdftotext, and none may hold a glyph that pdftotext could not map to a character
("(cid:N)" or U+FFFD). A report that gate.py passes can still fail here: the gate reads the text of the pages, not their size or their fonts.

Exit status: 0 when every check passed; 1 when the checks ran and found problems; 2 when they could not run (a tool is missing, a tool did not finish or
failed, which includes a file that is not a PDF, or the file does not exist).

Needs pdfinfo, pdffonts and pdftotext on PATH; MiKTeX ships all three.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from report import gate

PAGE_SIZES = {"report": (612.0, 792.0), "poster": (2160.0, 2880.0)}   # (width, height) in points
SIZE_TOLERANCE_PT = 1.0
LAST_PAGE = 100_000   # pdfinfo -l: it stops at the last page the file has
TOOLS = ("pdfinfo", "pdffonts", "pdftotext")

_PAGES = re.compile(r"^Pages:\s+(\d+)\s*$", re.M)
_PAGE_SIZE = re.compile(r"^Page\s+(\d+)\s+size:\s+([0-9.]+) x ([0-9.]+) pts", re.M)
_PAGE_ROTATION = re.compile(r"^Page\s+(\d+)\s+rot:\s+(-?\d+)\s*$", re.M)
# name, type (may hold a space: "CID TrueType"), encoding, then the columns emb, sub, uni and the object number and generation
_FONT_LINE = re.compile(r"^(?P<name>\S+)\s+(?P<type>.+?)\s+(?P<encoding>\S+)\s+(?P<emb>yes|no)\s+(?P<sub>yes|no)\s+(?P<uni>yes|no)\s+\d+\s+\d+$")
_UNMAPPED = re.compile(r"\(cid:\d+\)|�")


@dataclass(frozen=True)
class Font:
    name: str
    type: str
    embedded: bool


@dataclass
class Result:
    problems: list[str]
    sizes: list[tuple[float, float]] = field(default_factory=list)
    fonts: list[Font] = field(default_factory=list)
    pages: list[str] = field(default_factory=list)


def plural(count: int, word: str) -> str:
    """'1 page', '2 pages', '0 pages' (also used by report.poster_numbers_check)."""
    return f"{count} {word}{'' if count == 1 else 's'}"


def _pt(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _kind_size(kind: str) -> tuple[float, float]:
    if kind not in PAGE_SIZES:
        raise ValueError(f"kind must be one of {sorted(PAGE_SIZES)}, not {kind!r}")
    return PAGE_SIZES[kind]


def parse_page_sizes(pdfinfo_text: str) -> list[tuple[float, float]]:
    """The (width, height) in points of every page as a viewer shows it, from `pdfinfo -f 1 -l N`; output that does not list exactly the pages the file has is an error.

    pdfinfo prints the size of the page before it is turned and the turn on a line of its own ("Page 1 rot: 90"), so a page turned by 90 or 270 degrees has its
    width and height swapped here; a rotation line is required for every page, and a turn that is not a multiple of 90 degrees is an error.
    """
    match = _PAGES.search(pdfinfo_text)
    if match is None:
        raise gate.GateError("pdfinfo printed no Pages line")
    found = _PAGE_SIZE.findall(pdfinfo_text)
    if not found:
        raise gate.GateError("pdfinfo printed no page size")
    numbers = [int(number) for number, _, _ in found]
    if numbers != list(range(1, len(found) + 1)):
        raise gate.GateError(f"pdfinfo listed the sizes of pages {numbers}, not of pages 1 to {len(found)}")
    if int(match.group(1)) != len(found):
        raise gate.GateError(f"pdfinfo says the file has {plural(int(match.group(1)), 'page')} but listed {plural(len(found), 'page size')}")
    turns = _PAGE_ROTATION.findall(pdfinfo_text)
    turned_numbers = [int(number) for number, _ in turns]
    if turned_numbers != numbers:
        raise gate.GateError(f"pdfinfo listed the rotation of pages {turned_numbers}, but the sizes of pages {numbers}")
    shown = []
    for number, ((_, width, height), (_, turn)) in enumerate(zip(found, turns), start=1):
        degrees = int(turn)
        if degrees % 90 != 0:
            raise gate.GateError(f"pdfinfo says page {number} is turned by {degrees} degrees, which is not a multiple of 90")
        shown.append((float(height), float(width)) if degrees % 180 == 90 else (float(width), float(height)))
    return shown


def size_problems(sizes: Sequence[tuple[float, float]], kind: str, tolerance: float = SIZE_TOLERANCE_PT) -> list[str]:
    want_width, want_height = _kind_size(kind)
    if not sizes:
        return ["the PDF has no pages"]
    return [f"page {number} is {_pt(width)} x {_pt(height)} pt, but a {kind} page is {_pt(want_width)} x {_pt(want_height)} pt"
            for number, (width, height) in enumerate(sizes, start=1)
            if abs(width - want_width) > tolerance or abs(height - want_height) > tolerance]


def parse_fonts(pdffonts_text: str) -> list[Font]:
    """The fonts in the table that pdffonts prints; a line that is not a font line is an error, never skipped (it could be a font that is not embedded)."""
    lines = [line.rstrip() for line in pdffonts_text.splitlines()]
    if len(lines) < 2 or not lines[0].startswith("name") or set(lines[1].replace(" ", "")) != {"-"}:
        raise gate.GateError("pdffonts printed no table of fonts (a line of column names, then a line of dashes)")
    fonts = []
    for line in lines[2:]:
        if not line.strip():
            continue
        match = _FONT_LINE.match(line)
        if match is None:
            raise gate.GateError(f"could not read this line of the pdffonts table: {line!r}")
        fonts.append(Font(match["name"], match["type"], match["emb"] == "yes"))
    return fonts


def font_problems(fonts: Sequence[Font]) -> list[str]:
    return [f"font {font.name} ({font.type}) is not embedded" for font in fonts if not font.embedded]


def text_problems(pages: Sequence[str]) -> list[str]:
    """A page needs at least one letter or digit, and no glyph that text extraction could not map to a character."""
    if not pages:
        return ["the PDF has no pages"]
    problems = []
    for number, text in enumerate(pages, start=1):
        if not re.search(r"\w", text):
            problems.append(f"page {number} has no extractable text")
        elif _UNMAPPED.search(text):
            problems.append(f"page {number} has glyphs that do not extract as text ((cid:N) or U+FFFD)")
    return problems


def _tool_output(tool: str, arguments: list[str], run: gate.Run, which: gate.Which) -> str:
    done = gate._run([gate.find_tool(tool, which), *arguments], None, run)
    if done.returncode != 0:
        raise gate.GateError(f"{tool} failed (exit status {done.returncode}): {done.stderr.strip()}")
    return done.stdout


def check_pdf(pdf: Path, kind: str, run: gate.Run = subprocess.run, which: gate.Which = shutil.which) -> Result:
    """Run the three checks on a PDF; raises ValueError for an unknown kind and gate.GateError when the checks cannot run."""
    _kind_size(kind)
    if not pdf.is_file():
        raise gate.GateError(f"no such file: {pdf}")
    for tool in TOOLS:   # all three before any runs, so that a missing tool never leaves a half-made check
        gate.find_tool(tool, which)
    sizes = parse_page_sizes(_tool_output("pdfinfo", ["-f", "1", "-l", str(LAST_PAGE), str(pdf)], run, which))
    fonts = parse_fonts(_tool_output("pdffonts", [str(pdf)], run, which))
    pages = gate.pdf_pages(pdf, run, which)
    return Result(size_problems(sizes, kind) + font_problems(fonts) + text_problems(pages), sizes, fonts, pages)


def _summary(pdf: Path, result: Result) -> str:
    distinct = list(dict.fromkeys(result.sizes))
    if len(distinct) == 1:
        pages = f"{plural(len(result.sizes), 'page')} of {_pt(distinct[0][0])} x {_pt(distinct[0][1])} pt"
    else:
        pages = f"{plural(len(result.sizes), 'page')}; sizes " + ", ".join(f"{_pt(w)} x {_pt(h)} pt" for w, h in distinct)
    loose = sum(1 for font in result.fonts if not font.embedded)
    if not result.fonts:
        fonts = "no fonts"
    else:
        fonts = plural(len(result.fonts), "font") + (", all embedded" if loose == 0 else f", {loose} not embedded")
    bad_text = len(text_problems(result.pages))
    text = "text found on every page" if bad_text == 0 else f"{plural(bad_text, 'page')} with text problems"
    return f"{pdf}: {pages}; {fonts}; {text}"


def main(argv: Sequence[str] | None = None, run: gate.Run = subprocess.run, which: gate.Which = shutil.which, stdout=None, stderr=None) -> int:
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    for stream in (stdout, stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # a console that cannot show a character must not turn into a crash
    parser = argparse.ArgumentParser(prog="python -m report.check_pdf", description="Check the page size, the fonts and the text of a report or a poster PDF.")
    parser.add_argument("pdf", type=Path, help="the PDF file")
    parser.add_argument("--kind", required=True, choices=sorted(PAGE_SIZES), help="report: letter pages, 612 x 792 pt; poster: 2160 x 2880 pt pages")
    args = parser.parse_args(argv)
    try:
        result = check_pdf(args.pdf, args.kind, run, which)
    except gate.GateError as error:
        print(f"check_pdf could not run: {error}", file=stderr)
        return 2
    print(_summary(args.pdf, result), file=stdout)
    if result.problems:
        print(f"FAIL: {plural(len(result.problems), 'problem')}", file=stdout)
        for problem in result.problems:
            print(f"  - {problem}", file=stdout)
        return 1
    print(f"PASS: the PDF is a good {args.kind}", file=stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
