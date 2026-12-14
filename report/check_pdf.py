r"""Check a finished PDF before it is handed in: page size, embedded fonts, extractable text and no text drawn off the page.

    python -m report.check_pdf report.pdf --kind report
    python -m report.check_pdf poster.pdf --kind poster

Every page of a report must be 612 x 792 pt (US letter) and every page of a poster 2160 x 2880 pt (30 x 40 in), each within 1 pt, as a viewer shows the page (a page
turned by 90 or 270 degrees with /Rotate counts with its width and height swapped, as pdflscape makes one). Every font the file
lists must be embedded. Every page must give some text back to pdftotext, and none may hold a glyph that pdftotext could not map to a character
("(cid:N)" or U+FFFD). No page may draw text outside itself: pdfTeX with microtype's font expansion once moved a line of the report 15,164 pt off
the page, where no viewer and no text extraction shows it (see off_page_text). gate.py runs these checks on every report it builds; run this
module by hand for the poster or for a PDF made some other way.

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
import zlib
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


# ---- where the text is drawn ----------------------------------------------------------------------------------------------------------------
# pdfTeX with microtype's font expansion once wrote a move of -15,164 pt in the middle of a paragraph of the report, so one line was drawn far to the left
# of the page: invisible, missing from pdftotext's output, and passed by every other check. The reader below follows each page's content stream the
# way a viewer places text (the graphics state with q, Q and cm; the text matrix with BT, Td, TD, Tm, TL, T*, ' and ") and finds every piece of text
# that starts outside the page. It does not measure glyph widths, so a line that starts on the page and runs off its edge is not found (LaTeX warns
# about those as overfull boxes), and it reads only the pages' own content, not figures drawn as form XObjects.
PLACEMENT_TOLERANCE_PT = 1.0
TEXT_SHOWN_MAX = 80
Box = tuple[float, float, float, float]          # x0, y0, x1, y1 in points
Matrix = tuple[float, float, float, float, float, float]
_IDENTITY: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
_WHITESPACE = b" \t\r\n\f\x00"
_DELIMITERS = b"()<>[]{}/%"
_NUMBER = re.compile(rb"[+-]?(?:\d+\.?\d*|\.\d+)")
_ESCAPES = {ord("n"): b"\n", ord("r"): b"\r", ord("t"): b"\t", ord("b"): b"\b", ord("f"): b"\f"}
_INLINE_IMAGE_END = re.compile(rb"\sEI(?=\s|$)")


def _times(first: Matrix, then: Matrix) -> Matrix:
    """The matrix that applies `first` and then `then` (PDF writes points as rows, so this is first x then)."""
    a, b, c, d, e, f = first
    A, B, C, D, E, F = then
    return (a * A + b * C, a * B + b * D, c * A + d * C, c * B + d * D, e * A + f * C + E, e * B + f * D + F)


def _literal_string(data: bytes, start: int) -> tuple[bytes, int]:
    """The bytes of the literal string that opens at data[start] ('('), with its escapes and balanced parentheses, and the index after it."""
    out, depth, i = bytearray(), 1, start + 1
    while i < len(data):
        byte = data[i]
        if byte == 0x5C:   # backslash
            i += 1
            if i >= len(data):
                break
            byte = data[i]
            if byte in _ESCAPES:
                out += _ESCAPES[byte]
                i += 1
            elif 0x30 <= byte <= 0x37:   # up to three octal digits
                end = i
                while end < len(data) and end < i + 3 and 0x30 <= data[end] <= 0x37:
                    end += 1
                out.append(int(data[i:end], 8) & 0xFF)
                i = end
            elif byte in b"\r\n":   # a backslash at the end of a line continues the string
                i += 2 if data[i:i + 2] == b"\r\n" else 1
            else:
                out.append(byte)
                i += 1
            continue
        if byte == 0x28:
            depth += 1
        elif byte == 0x29:
            depth -= 1
            if depth == 0:
                return bytes(out), i + 1
        out.append(byte)
        i += 1
    raise gate.GateError("a text string in the content never ends")


def _tokens(data: bytes):
    """The tokens of a content stream as (kind, value): "num" float, "str" bytes, "[" and "]", "name" bytes, "op" bytes; dictionaries are skipped."""
    i, n = 0, len(data)
    while i < n:
        byte = data[i]
        if byte in _WHITESPACE:
            i += 1
        elif byte == 0x25:   # % comment to the end of the line
            while i < n and data[i] not in b"\r\n":
                i += 1
        elif byte == 0x28:
            text, i = _literal_string(data, i)
            yield "str", text
        elif data.startswith(b"<<", i) or data.startswith(b">>", i):
            i += 2
        elif byte == 0x3C:   # <hex string>
            end = data.find(b">", i)
            if end < 0:
                raise gate.GateError("a hex string in the content never ends")
            digits = re.sub(rb"\s", b"", data[i + 1:end])
            try:
                yield "str", bytes.fromhex((digits + b"0" * (len(digits) % 2)).decode("ascii"))
            except ValueError as error:
                raise gate.GateError(f"the content holds a hex string that is not hex: {data[i:end + 1][:40]!r}") from error
            i = end + 1
        elif byte in b"[]":
            yield chr(byte), None
            i += 1
        elif byte == 0x2F:   # /Name
            end = i + 1
            while end < n and data[end] not in _WHITESPACE and data[end] not in _DELIMITERS:
                end += 1
            yield "name", data[i:end]
            i = end
        elif byte in _DELIMITERS:   # a stray ), > or brace
            i += 1
        else:
            end = i
            while end < n and data[end] not in _WHITESPACE and data[end] not in _DELIMITERS:
                end += 1
            word = data[i:end]
            i = end
            if _NUMBER.fullmatch(word):
                yield "num", float(word)
                continue
            yield "op", word
            if word == b"ID":   # inline image data runs to EI, whatever bytes it holds
                match = _INLINE_IMAGE_END.search(data, i + 1)
                if match is None:
                    raise gate.GateError("an inline image in the content never ends")
                i = match.end()


def _shown_text(operand) -> str:
    """The text a Tj, ', " or TJ operand shows, as far as it reads (a kern of 200 or more thousandths of an em to the right is a space)."""
    parts = []
    for item in operand if isinstance(operand, list) else [operand]:
        if isinstance(item, bytes):
            parts.append("".join(ch if ch.isprintable() else "?" for ch in item.decode("latin-1")))
        elif isinstance(item, float) and item <= -200:
            parts.append(" ")
    return "".join(parts)


def _shorten(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= TEXT_SHOWN_MAX else text[:TEXT_SHOWN_MAX - 3].rstrip() + "..."


def off_page_text(content: bytes, box: Box) -> list[tuple[float, float, str]]:
    """Where each run of text that starts outside the box is drawn, and what it says: (x, y, text) in points.

    A run is the text shown from the first piece that starts outside the box to the next piece that starts inside it. Positions are where a line or
    a piece of text starts; glyph widths are not measured. Pieces shown one after another on the same line (pdfTeX starts a new TJ at a change of
    font, and keeps word spaces as kerns inside the TJ) join without a space; a piece after a move to another position starts with one. Raises
    gate.GateError for a content stream it cannot read.
    """
    x0, y0, x1, y1 = box
    runs: list[list] = []
    in_run, moved = False, False
    ctm, saved, tm, leading = _IDENTITY, [], _IDENTITY, 0.0
    operands: list = []
    array: list | None = None

    def numbers(count: int) -> list[float] | None:
        found = operands[-count:]
        return found if len(found) == count and all(isinstance(v, float) for v in found) else None

    def next_line() -> None:
        nonlocal tm, moved
        tm = _times((1.0, 0.0, 0.0, 1.0, 0.0, -leading), tm)
        moved = True

    def show(operand) -> None:
        nonlocal in_run, moved
        x = tm[4] * ctm[0] + tm[5] * ctm[2] + ctm[4]
        y = tm[4] * ctm[1] + tm[5] * ctm[3] + ctm[5]
        tol = PLACEMENT_TOLERANCE_PT
        if x0 - tol <= x <= x1 + tol and y0 - tol <= y <= y1 + tol:
            in_run = False
        elif in_run:
            runs[-1][2].append((" " if moved else "") + _shown_text(operand))
        else:
            runs.append([x, y, [_shown_text(operand)]])
            in_run = True
        moved = False

    for kind, value in _tokens(content):
        if kind == "[":
            array = []
            continue
        if kind == "]":
            operands.append(array if array is not None else [])
            array = None
            continue
        if kind != "op":
            (array if array is not None else operands).append(value)
            continue
        op, array = value, None
        if op == b"q":
            saved.append(ctm)
        elif op == b"Q":
            ctm = saved.pop() if saved else ctm
        elif op == b"cm" and (m := numbers(6)):
            ctm = _times(tuple(m), ctm)
        elif op == b"BT":
            tm, moved = _IDENTITY, True   # the text line matrix and the text matrix start again; this reader keeps them as one (it does not advance by glyph widths)
        elif op in (b"Td", b"TD") and (m := numbers(2)):
            tm, moved = _times((1.0, 0.0, 0.0, 1.0, m[0], m[1]), tm), True
            if op == b"TD":
                leading = -m[1]
        elif op == b"Tm" and (m := numbers(6)):
            tm, moved = tuple(m), True
        elif op == b"TL" and (m := numbers(1)):
            leading = m[0]
        elif op == b"T*":
            next_line()
        elif op in (b"Tj", b"TJ") and operands:
            show(operands[-1])
        elif op in (b"'", b'"') and operands:
            next_line()
            show(operands[-1])
        operands = []
    return [(x, y, _shorten("".join(parts))) for x, y, parts in runs]


# ---- the pages of a PDF file ----------------------------------------------------------------------------------------------------------------
_OBJECT = re.compile(rb"(?<![0-9])(\d+)\s+\d+\s+obj\b")
_STREAM = re.compile(rb"stream(?:\r\n|\n|\r)")
_REF = re.compile(rb"(\d+)\s+\d+\s+R\b")


def _objects(data: bytes) -> dict[int, tuple[bytes, bytes | None]]:
    """Every object in the file as {number: (dictionary or body, stream data or None)}, the objects kept in object streams included.

    Reads the objects in file order (a later copy of an object, from an incremental update, wins) and skips what lies inside stream data, so that
    bytes in a stream that look like PDF structure are not read as such. A stream with a direct /Length is cut by it, any other at "endstream".
    """
    objects: dict[int, tuple[bytes, bytes | None]] = {}
    position = 0
    for match in _OBJECT.finditer(data):
        if match.start() < position:
            continue
        number, start = int(match.group(1)), match.end()
        end_object = data.find(b"endobj", start)
        stream = _STREAM.search(data, start)
        if stream is not None and (end_object < 0 or stream.start() < end_object):
            head = data[start:stream.start()]
            length = re.search(rb"/Length\s+(\d+)(?!\s+\d+\s+R)", head)
            body_end = stream.end() + int(length.group(1)) if length else -1
            if length is None or not data[body_end:body_end + 12].lstrip().startswith(b"endstream"):
                body_end = data.find(b"endstream", stream.end())
                if body_end < 0:
                    raise gate.GateError(f"object {number} of the PDF holds a stream that never ends")
                body_end -= 2 if data[body_end - 2:body_end] == b"\r\n" else 1 if data[body_end - 1:body_end] in (b"\r", b"\n") else 0
            objects[number] = (head, data[stream.end():body_end])
            position = body_end
        elif end_object >= 0:
            objects[number] = (data[start:end_object], None)
            position = end_object
    for number, (head, body) in list(objects.items()):
        if body is not None and re.search(rb"/Type\s*/ObjStm\b", head):
            _read_object_stream(number, head, body, objects)
    return objects


def _read_object_stream(number: int, head: bytes, body: bytes, objects: dict[int, tuple[bytes, bytes | None]]) -> None:
    data = _decode(head, body, f"object stream {number}")
    count, first = re.search(rb"/N\s+(\d+)", head), re.search(rb"/First\s+(\d+)", head)
    if count is None or first is None:
        raise gate.GateError(f"object stream {number} has no /N or no /First")
    numbers = [int(v) for v in data[:int(first.group(1))].split()]
    if len(numbers) != 2 * int(count.group(1)):
        raise gate.GateError(f"object stream {number} lists {len(numbers) // 2} objects, but its /N says {int(count.group(1))}")
    starts = [int(first.group(1)) + offset for offset in numbers[1::2]] + [len(data)]
    for index, kept in enumerate(numbers[0::2]):
        objects.setdefault(kept, (data[starts[index]:starts[index + 1]], None))   # an object written out in the open is the newer copy


def _decode(head: bytes, body: bytes, what: str) -> bytes:
    match = re.search(rb"/Filter\s*(?:\[([^\]]*)\]|(/\w+))", head)
    names = re.findall(rb"/(\w+)", (match.group(1) or match.group(2))) if match else []
    for name in names:
        if name != b"FlateDecode":
            raise gate.GateError(f"{what} uses the {name.decode('ascii')} filter, which check_pdf cannot read")
        try:
            body = zlib.decompressobj().decompress(body)
        except zlib.error as error:
            raise gate.GateError(f"could not inflate {what}: {error}") from error
    return body


def _box(head: bytes, objects: dict[int, tuple[bytes, bytes | None]]) -> Box | None:
    match = re.search(rb"/MediaBox\s*(?:\[([^\]]*)\]|(\d+)\s+\d+\s+R)", head)
    if match is None:
        return None
    text = match.group(1) if match.group(1) is not None else objects.get(int(match.group(2)), (b"",))[0].strip(b" \r\n[]")
    values = [float(v) for v in text.split()]
    if len(values) != 4:
        raise gate.GateError(f"a /MediaBox does not hold four numbers: {text[:60]!r}")
    return (min(values[0], values[2]), min(values[1], values[3]), max(values[0], values[2]), max(values[1], values[3]))


def page_contents(data: bytes) -> list[tuple[bytes, Box]]:
    """The content of every page of a PDF file, its content streams decoded and joined, with its media box, in page order.

    Follows the page tree from the catalog, as a viewer does; a page tree that cannot be followed, a /Count that differs from the pages it lists, or
    content in a form it cannot decode is a gate.GateError, never a page skipped.
    """
    objects = _objects(data)
    catalogs = [head for head, body in objects.values() if body is None and re.search(rb"/Type\s*/Catalog\b", head)]
    root = re.search(rb"/Pages\s+(\d+)\s+\d+\s+R", catalogs[-1]) if catalogs else None
    if root is None:
        raise gate.GateError("found no page tree in the PDF (no catalog that points to one)")
    pages: list[tuple[int, bytes, Box | None]] = []
    seen: set[int] = set()

    def walk(number: int, box: Box | None) -> None:
        if number in seen:
            raise gate.GateError(f"the page tree of the PDF goes round in a loop at object {number}")
        seen.add(number)
        if number not in objects:
            raise gate.GateError(f"the page tree of the PDF points to object {number}, which is not in the file")
        head = objects[number][0]
        box = _box(head, objects) or box
        if re.search(rb"/Type\s*/Pages\b", head):
            kids = re.search(rb"/Kids\s*\[([^\]]*)\]", head)
            for kid in _REF.findall(kids.group(1) if kids else b""):
                walk(int(kid), box)
        elif re.search(rb"/Type\s*/Page\b", head):
            pages.append((number, head, box))
        else:
            raise gate.GateError(f"object {number} in the page tree of the PDF is neither a page nor a node of pages")

    top = int(root.group(1))
    walk(top, None)
    count = re.search(rb"/Count\s+(\d+)", objects[top][0])
    if count is None or int(count.group(1)) != len(pages):
        said = "no /Count" if count is None else f"{int(count.group(1))} pages"
        raise gate.GateError(f"the page tree of the PDF says it has {said} but lists {plural(len(pages), 'page')}")
    result = []
    for index, (number, head, box) in enumerate(pages, start=1):
        if box is None:
            raise gate.GateError(f"page {index} of the PDF has no /MediaBox")
        match = re.search(rb"/Contents\s*(?:\[([^\]]*)\]|(\d+)\s+\d+\s+R)", head)
        refs = [int(v) for v in _REF.findall(match.group(1))] if match and match.group(1) is not None else [int(match.group(2))] if match else []
        if len(refs) == 1 and refs[0] in objects and objects[refs[0]][1] is None:   # /Contents may point to an array of streams
            refs = [int(v) for v in _REF.findall(objects[refs[0]][0])]
        streams = []
        for ref in refs:
            if ref not in objects or objects[ref][1] is None:
                raise gate.GateError(f"the content of page {index} points to object {ref}, which is not a stream in the file")
            stream_head, body = objects[ref]
            streams.append(_decode(stream_head, body, f"the content of page {index}"))
        result.append((b"\n".join(streams), box))
    return result


def placement_problems(pages: Sequence[tuple[bytes, Box]]) -> list[str]:
    """One problem for each run of text that a page draws outside itself (see off_page_text)."""
    problems = []
    for number, (content, box) in enumerate(pages, start=1):
        try:
            found = off_page_text(content, box)
        except gate.GateError as error:
            raise gate.GateError(f"page {number}: {error}") from error
        width, height = box[2] - box[0], box[3] - box[1]
        problems += [f'page {number} draws text off the page at ({_pt(x + 0.0)}, {_pt(y + 0.0)}) pt, on a page of {_pt(width)} x {_pt(height)} pt: "{text}"'
                     for x, y, text in found]
    return problems


def _tool_output(tool: str, arguments: list[str], run: gate.Run, which: gate.Which) -> str:
    done = gate._run([gate.find_tool(tool, which), *arguments], None, run)
    if done.returncode != 0:
        raise gate.GateError(f"{tool} failed (exit status {done.returncode}): {done.stderr.strip()}")
    return done.stdout


def check_pdf(pdf: Path, kind: str, run: gate.Run = subprocess.run, which: gate.Which = shutil.which) -> Result:
    """Run the four checks on a PDF; raises ValueError for an unknown kind and gate.GateError when the checks cannot run."""
    _kind_size(kind)
    if not pdf.is_file():
        raise gate.GateError(f"no such file: {pdf}")
    for tool in TOOLS:   # all three before any runs, so that a missing tool never leaves a half-made check
        gate.find_tool(tool, which)
    sizes = parse_page_sizes(_tool_output("pdfinfo", ["-f", "1", "-l", str(LAST_PAGE), str(pdf)], run, which))
    fonts = parse_fonts(_tool_output("pdffonts", [str(pdf)], run, which))
    pages = gate.pdf_pages(pdf, run, which)
    try:
        data = pdf.read_bytes()
    except OSError as error:
        raise gate.GateError(f"cannot read {pdf}: {error}") from error
    contents = page_contents(data)
    if len(contents) != len(sizes):
        raise gate.GateError(f"pdfinfo counts {plural(len(sizes), 'page')}, but the page tree of the file lists {len(contents)}")
    problems = size_problems(sizes, kind) + font_problems(fonts) + text_problems(pages) + placement_problems(contents)
    return Result(problems, sizes, fonts, pages)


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
