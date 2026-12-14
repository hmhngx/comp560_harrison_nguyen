"""Tests for the PDF package check (report/check_pdf.py): page size, embedded fonts and extractable text of a report or a poster.

The tests in the first half run against FakePoppler, which stands in for subprocess.run and prints what pdfinfo, pdffonts and pdftotext print, so they need
no PDF tools. The integration tests at the end make real PDFs (matplotlib, a hand-written PDF with a font that is not embedded, and the lab template built with
the installed TeX) and run the real tools; like the gate's integration tests they must FAIL, not skip, when a tool is missing.
"""
from __future__ import annotations

import io
import re
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from report import check_pdf as cp
from report import gate

ROOT = Path(__file__).resolve().parents[1]

# ---- what the three tools print -------------------------------------------------------------------------------------------------------------
FONT_HEADER = (
    "name                                 type              encoding         emb sub uni object ID\n"
    "------------------------------------ ----------------- ---------------- --- --- --- ---------\n"
)
EMBEDDED_FONT = "BMQQDV+DejaVuSans                    CID TrueType      Identity-H       yes yes yes     21  0\n"
PLAIN_FONT = "Helvetica                            Type 1            WinAnsi          no  no  no       5  0\n"
TEXT_OF_TWO_PAGES = "Capacity of the model 640\n\fNext page 4000\n\f"


def pdfinfo_out(sizes: list[tuple[str, str]], pages: int | None = None, rotations: list[int] | None = None) -> str:
    lines = ["Producer:        pdfTeX-1.40.26", "Tagged:          no", f"Pages:           {len(sizes) if pages is None else pages}", "Encrypted:       no"]
    for number, (width, height) in enumerate(sizes, start=1):
        turn = 0 if rotations is None else rotations[number - 1]
        lines += [f"Page {number:4d} size:  {width} x {height} pts", f"Page {number:4d} rot:   {turn}"]
    return "\n".join(lines + ["File size:       14708 bytes", "PDF version:     1.5", ""])


LETTER_TWICE = [("612", "792"), ("612", "792")]


class FakePoppler:
    """Stands in for subprocess.run: records every command and prints a canned answer per tool."""

    def __init__(self, info=None, fonts=FONT_HEADER + EMBEDDED_FONT, text=TEXT_OF_TWO_PAGES, codes=None):
        self.out = {"pdfinfo": pdfinfo_out(LETTER_TWICE) if info is None else info, "pdffonts": fonts, "pdftotext": text}
        self.codes = {"pdfinfo": 0, "pdffonts": 0, "pdftotext": 0, **(codes or {})}
        self.calls: list[list[str]] = []

    def __call__(self, command, **kwargs):
        self.calls.append(list(command))
        tool = Path(command[0]).name
        if tool not in self.out:
            raise AssertionError(f"unexpected command {command}")
        return subprocess.CompletedProcess(command, self.codes[tool], self.out[tool], f"{tool} complaint\n")   # the real tools end their messages with a newline

    def tools(self) -> list[str]:
        return [Path(command[0]).name for command in self.calls]


def which_everything(name: str) -> str:
    return f"/fake/bin/{name}"


def which_except(*missing: str):
    return lambda name: None if name in missing else which_everything(name)


@pytest.fixture
def pdf(tmp_path) -> Path:
    return hand_pdf(tmp_path / "report.pdf", [(612, 792, "Capacity"), (612, 792, "Next")])   # a real file: check_pdf reads where its text is drawn


@pytest.fixture
def one_page_pdf(tmp_path) -> Path:
    return hand_pdf(tmp_path / "one.pdf", [(612, 792, "Capacity")])


# ---- page sizes -----------------------------------------------------------------------------------------------------------------------------
def test_parse_page_sizes_reads_every_page_in_order():
    assert cp.parse_page_sizes(pdfinfo_out([("612", "792"), ("595.276", "841.89"), ("396", "273.6")])) == [(612.0, 792.0), (595.276, 841.89), (396.0, 273.6)]


def test_parse_page_sizes_ignores_the_size_names_after_the_numbers():
    text = "Pages:           1\nPage    1 size:  612 x 792 pts (letter)\nPage    1 rot:   0\n"
    assert cp.parse_page_sizes(text) == [(612.0, 792.0)]


@pytest.mark.parametrize("rotation, shown", [
    (0, (612.0, 792.0)), (90, (792.0, 612.0)), (180, (612.0, 792.0)), (270, (792.0, 612.0)),
    (-90, (792.0, 612.0)), (-180, (612.0, 792.0)), (-270, (792.0, 612.0)), (360, (612.0, 792.0)), (450, (792.0, 612.0)),
])
def test_parse_page_sizes_gives_the_size_a_viewer_shows_so_a_page_turned_by_90_or_270_degrees_has_width_and_height_swapped(rotation, shown):
    """pdfinfo prints the size of the page before it is turned and the turn on a line of its own ("Page 1 rot: 90"); a viewer shows the page turned."""
    assert cp.parse_page_sizes(pdfinfo_out([("612", "792")], rotations=[rotation])) == [shown]


def test_parse_page_sizes_turns_each_page_by_its_own_rotation_not_by_the_first_ones():
    sizes = [("612", "792"), ("792", "612"), ("612", "792"), ("595", "842")]
    assert cp.parse_page_sizes(pdfinfo_out(sizes, rotations=[0, 90, 180, 270])) == [(612.0, 792.0), (612.0, 792.0), (612.0, 792.0), (842.0, 595.0)]


def test_parse_page_sizes_refuses_output_without_a_rotation_line_for_every_page():
    text = "Pages:           2\nPage    1 size:  612 x 792 pts\nPage    1 rot:   0\nPage    2 size:  612 x 792 pts\n"
    with pytest.raises(gate.GateError, match=r"rotation of pages \[1\].*sizes of pages \[1, 2\]"):
        cp.parse_page_sizes(text)
    with pytest.raises(gate.GateError, match="rotation"):
        cp.parse_page_sizes("Pages:           1\nPage    1 size:  612 x 792 pts (letter)\n")


def test_parse_page_sizes_refuses_rotation_lines_for_other_pages_than_the_sizes():
    text = "Pages:           2\nPage    1 size:  612 x 792 pts\nPage    2 size:  612 x 792 pts\nPage    2 rot:   0\nPage    3 rot:   0\n"
    with pytest.raises(gate.GateError, match="rotation"):
        cp.parse_page_sizes(text)


@pytest.mark.parametrize("rotation", [45, 91, -1, 135, 30, 60, 120, 225])
def test_parse_page_sizes_refuses_a_rotation_that_is_not_a_multiple_of_90_degrees(rotation):
    with pytest.raises(gate.GateError, match=rf"page 1.*{rotation} degrees.*multiple of 90"):
        cp.parse_page_sizes(pdfinfo_out([("612", "792")], rotations=[rotation]))


def test_a_report_page_turned_to_landscape_is_a_size_problem_and_a_landscape_page_turned_upright_is_not():
    turned = cp.parse_page_sizes(pdfinfo_out([("612", "792")], rotations=[90]))
    upright = cp.parse_page_sizes(pdfinfo_out([("792", "612")], rotations=[90]))
    assert cp.size_problems(turned, "report") == ["page 1 is 792 x 612 pt, but a report page is 612 x 792 pt"]
    assert cp.size_problems(upright, "report") == []


def test_parse_page_sizes_without_any_page_size_is_an_error():
    with pytest.raises(gate.GateError, match="page size"):
        cp.parse_page_sizes("Pages:           0\nEncrypted:       no\n")


def test_parse_page_sizes_refuses_output_that_lists_fewer_pages_than_the_file_has():
    with pytest.raises(gate.GateError, match="3 pages"):
        cp.parse_page_sizes(pdfinfo_out(LETTER_TWICE, pages=3))


def test_parse_page_sizes_refuses_output_that_lists_more_pages_than_the_file_has():
    with pytest.raises(gate.GateError, match="1 page"):
        cp.parse_page_sizes(pdfinfo_out(LETTER_TWICE, pages=1))


def test_parse_page_sizes_refuses_a_list_that_does_not_start_at_page_one_and_count_up():
    """The rotation lines name the same pages as the size lines here, so that only the numbering of the pages is wrong."""
    text = "Pages:           2\nPage    2 size:  612 x 792 pts\nPage    2 rot:   0\nPage    3 size:  612 x 792 pts\nPage    3 rot:   0\n"
    with pytest.raises(gate.GateError, match=r"sizes of pages \[2, 3\], not of pages 1 to 2"):
        cp.parse_page_sizes(text)


def test_parse_page_sizes_without_a_pages_line_is_an_error():
    with pytest.raises(gate.GateError, match="Pages"):
        cp.parse_page_sizes("Page    1 size:  612 x 792 pts\n")


def test_the_page_sizes_of_the_two_kinds():
    assert cp.PAGE_SIZES == {"report": (612.0, 792.0), "poster": (2160.0, 2880.0)}


@pytest.mark.parametrize("kind, size", [("report", (612.0, 792.0)), ("poster", (2160.0, 2880.0))])
def test_a_page_of_exactly_the_size_of_its_kind_is_fine(kind, size):
    assert cp.size_problems([size, size], kind) == []


def test_a_page_of_another_size_is_named_with_its_number_and_both_sizes():
    assert cp.size_problems([(612.0, 792.0), (595.276, 841.89)], "report") == ["page 2 is 595.28 x 841.89 pt, but a report page is 612 x 792 pt"]


def test_a_landscape_page_is_not_a_portrait_page():
    assert cp.size_problems([(792.0, 612.0)], "report") == ["page 1 is 792 x 612 pt, but a report page is 612 x 792 pt"]


def test_a_report_sized_page_is_wrong_for_a_poster_and_the_other_way_round():
    assert cp.size_problems([(612.0, 792.0)], "poster") == ["page 1 is 612 x 792 pt, but a poster page is 2160 x 2880 pt"]
    assert cp.size_problems([(2160.0, 2880.0)], "report") == ["page 1 is 2160 x 2880 pt, but a report page is 612 x 792 pt"]


@pytest.mark.parametrize("size", [(613.0, 792.0), (611.0, 792.0), (612.0, 793.0), (612.0, 791.0), (612.4, 791.6)])
def test_the_size_may_be_off_by_one_point_and_no_more(size):
    assert cp.size_problems([size], "report") == []


@pytest.mark.parametrize("size", [(613.01, 792.0), (610.9, 792.0), (612.0, 793.01), (612.0, 790.9)])
def test_a_size_off_by_more_than_one_point_in_either_direction_is_a_problem(size):
    assert len(cp.size_problems([size], "report")) == 1


def test_every_wrong_page_is_listed():
    assert len(cp.size_problems([(600.0, 700.0)] * 3, "report")) == 3


def test_an_unknown_kind_is_an_error_not_a_pass():
    with pytest.raises(ValueError, match="kind"):
        cp.size_problems([(612.0, 792.0)], "banner")


def test_no_pages_at_all_is_a_problem_not_a_pass():
    assert cp.size_problems([], "report") == ["the PDF has no pages"]


# ---- fonts ----------------------------------------------------------------------------------------------------------------------------------
def test_parse_fonts_reads_name_type_and_whether_it_is_embedded():
    fonts = cp.parse_fonts(FONT_HEADER + EMBEDDED_FONT + PLAIN_FONT)
    assert [(f.name, f.type, f.embedded) for f in fonts] == [("BMQQDV+DejaVuSans", "CID TrueType", True), ("Helvetica", "Type 1", False)]


def test_parse_fonts_of_a_pdf_without_fonts_is_an_empty_list():
    assert cp.parse_fonts(FONT_HEADER) == []


@pytest.mark.parametrize("line, kind", [
    ("ABCDEF+CMR10                         Type 1C           Builtin          yes yes no       7  0\n", "Type 1C"),
    ("ABCDEF+Foo                           Type 3            Custom           yes no  no      12  0\n", "Type 3"),
    ("Foo                                  TrueType          WinAnsi          no  no  yes      4  0\n", "TrueType"),
    ("Foo                                  CID Type 0C       Identity-H       yes yes yes     90  0\n", "CID Type 0C"),
    ("[none]                               Type 3            Custom           yes no  no      12  0\n", "Type 3"),
])
def test_parse_fonts_reads_each_type_the_tool_prints_including_ones_with_a_space(line, kind):
    assert [f.type for f in cp.parse_fonts(FONT_HEADER + line)] == [kind]


def test_parse_fonts_reads_a_name_longer_than_its_column():
    long_name = "ABCDEF+" + "VeryLongFontNameThatPushesTheOtherColumnsToTheRight" * 1
    line = f"{long_name} CID TrueType      Identity-H       no  no  yes     21  0\n"
    assert [(f.name, f.embedded) for f in cp.parse_fonts(FONT_HEADER + line)] == [(long_name, False)]


def test_parse_fonts_reads_the_embedded_column_not_the_other_two_yes_no_columns():
    only_subset = "Foo                                  Type 1            WinAnsi          no  yes yes      5  0\n"
    only_unicode = "Bar                                  Type 1            WinAnsi          no  no  yes      6  0\n"
    assert [f.embedded for f in cp.parse_fonts(FONT_HEADER + only_subset + only_unicode)] == [False, False]
    all_but_embedded = "Baz                                  Type 1            WinAnsi          yes no  no       7  0\n"
    assert [f.embedded for f in cp.parse_fonts(FONT_HEADER + all_but_embedded)] == [True]


def test_parse_fonts_accepts_windows_line_endings():
    text = (FONT_HEADER + EMBEDDED_FONT + PLAIN_FONT).replace("\n", "\r\n")
    assert [f.embedded for f in cp.parse_fonts(text)] == [True, False]


def test_parse_fonts_ignores_spaces_at_the_end_of_a_line():
    assert [f.embedded for f in cp.parse_fonts(FONT_HEADER + EMBEDDED_FONT.rstrip("\n") + "    \n" + PLAIN_FONT.rstrip("\n") + " \t\n")] == [True, False]


def test_parse_fonts_ignores_blank_lines_after_the_table():
    assert len(cp.parse_fonts(FONT_HEADER + EMBEDDED_FONT + "\n\n")) == 1


def test_parse_fonts_refuses_a_line_it_cannot_read_instead_of_skipping_it():
    with pytest.raises(gate.GateError, match="pdffonts"):
        cp.parse_fonts(FONT_HEADER + EMBEDDED_FONT + "this is not a font line\n")


def test_parse_fonts_refuses_output_without_the_table_header():
    with pytest.raises(gate.GateError, match="pdffonts"):
        cp.parse_fonts("")
    with pytest.raises(gate.GateError, match="pdffonts"):
        cp.parse_fonts(EMBEDDED_FONT)


def test_parse_fonts_refuses_a_first_line_that_is_not_the_column_names_and_a_second_line_that_is_not_dashes():
    with pytest.raises(gate.GateError, match="pdffonts"):
        cp.parse_fonts("some other tool's output\n------------\n" + EMBEDDED_FONT)
    with pytest.raises(gate.GateError, match="pdffonts"):
        cp.parse_fonts("name type emb\n" + EMBEDDED_FONT + PLAIN_FONT)


def test_parse_fonts_reads_fonts_after_a_blank_line_inside_the_table():
    assert [f.embedded for f in cp.parse_fonts(FONT_HEADER + EMBEDDED_FONT + "\n" + PLAIN_FONT)] == [True, False]


@pytest.mark.parametrize("text", [FONT_HEADER.splitlines()[0] + "\n", FONT_HEADER.splitlines()[0], "name\n"])
def test_parse_fonts_refuses_a_header_line_with_no_line_of_dashes_after_it(text):
    with pytest.raises(gate.GateError, match="pdffonts"):
        cp.parse_fonts(text)


@pytest.mark.parametrize("line", [
    "Foo                                  Type 1            WinAnsi          no  no  no\n",        # no object columns at all
    "Foo                                  Type 1            WinAnsi          no  no  no       5\n",  # no generation column
    "Foo                                  Type 1            WinAnsi          no  no  no       5  0 extra\n",   # something after them
    "Foo                                  Type 1            WinAnsi          no  no  no       5  x\n",
    "Foo                                  Type 1            WinAnsi          no  no       5  0\n",        # a yes/no column missing
])
def test_parse_fonts_refuses_a_font_line_whose_columns_are_not_the_ones_it_knows(line):
    with pytest.raises(gate.GateError, match="could not read this line of the pdffonts table"):
        cp.parse_fonts(FONT_HEADER + line)


def test_parse_fonts_reads_a_font_name_that_holds_a_space_as_one_font_with_the_right_embedded_flag():
    # the name is cut at its first space (the rest lands in the type column), which only changes how the font is named in a message, never the verdict
    fonts = cp.parse_fonts(FONT_HEADER + "My Font                              Type 1            WinAnsi          no  no  no       5  0\n")
    assert len(fonts) == 1 and fonts[0].embedded is False


def test_font_problems_names_each_font_that_is_not_embedded():
    fonts = cp.parse_fonts(FONT_HEADER + EMBEDDED_FONT + PLAIN_FONT)
    assert cp.font_problems(fonts) == ["font Helvetica (Type 1) is not embedded"]


def test_font_problems_of_embedded_fonts_and_of_no_fonts_is_empty():
    assert cp.font_problems(cp.parse_fonts(FONT_HEADER + EMBEDDED_FONT)) == []
    assert cp.font_problems([]) == []


def test_font_problems_lists_every_unembedded_font_once_each():
    two = cp.parse_fonts(FONT_HEADER + PLAIN_FONT + PLAIN_FONT.replace("Helvetica", "Times-Roman"))
    assert cp.font_problems(two) == ["font Helvetica (Type 1) is not embedded", "font Times-Roman (Type 1) is not embedded"]


# ---- extractable text -----------------------------------------------------------------------------------------------------------------------
def test_pages_with_words_have_extractable_text():
    assert cp.text_problems(["Capacity 640\n", "4000"]) == []


@pytest.mark.parametrize("page", ["", "\n", "   \n\t \r\n", " . , ; "])
def test_a_page_without_a_letter_or_digit_has_no_extractable_text(page):
    assert cp.text_problems(["Capacity", page, "More text"]) == ["page 2 has no extractable text"]


def test_every_page_without_text_is_listed():
    assert cp.text_problems(["", "words", "", ""]) == ["page 1 has no extractable text", "page 3 has no extractable text", "page 4 has no extractable text"]


@pytest.mark.parametrize("bad", ["(cid:12)", "word (cid:3) word", "�", "Capac�ty"])
def test_a_page_with_glyphs_that_text_extraction_could_not_map_is_a_problem(bad):
    assert cp.text_problems(["fine", f"Capacity {bad} 640"]) == ["page 2 has glyphs that do not extract as text ((cid:N) or U+FFFD)"]


def test_a_page_that_holds_only_one_unmapped_glyph_gets_one_problem_not_two():
    assert cp.text_problems(["�"]) == ["page 1 has no extractable text"]
    assert cp.text_problems(["(cid:5)"]) == ["page 1 has glyphs that do not extract as text ((cid:N) or U+FFFD)"]


def test_a_cid_number_of_any_length_counts_as_an_unmapped_glyph():
    for number in ("7", "42", "1234"):
        assert len(cp.text_problems([f"word (cid:{number})"])) == 1
    assert cp.text_problems(["a (cid) and (cid:x) and cid:7"]) == []


def test_a_page_without_text_and_with_no_pages_at_all():
    assert cp.text_problems([]) == ["the PDF has no pages"]


# ---- check_pdf ------------------------------------------------------------------------------------------------------------------------------
def test_check_pdf_of_a_good_report_has_no_problems_and_reports_the_measurements(pdf):
    result = cp.check_pdf(pdf, "report", FakePoppler(), which_everything)
    assert (result.problems, result.sizes, [f.name for f in result.fonts], len(result.pages)) == ([], [(612.0, 792.0)] * 2, ["BMQQDV+DejaVuSans"], 2)


def test_check_pdf_asks_each_tool_about_this_file_with_all_pages(pdf):
    fake = FakePoppler()
    cp.check_pdf(pdf, "report", fake, which_everything)
    assert fake.tools() == ["pdfinfo", "pdffonts", "pdftotext"]
    assert [command[0] for command in fake.calls] == ["/fake/bin/pdfinfo", "/fake/bin/pdffonts", "/fake/bin/pdftotext"]   # the paths which found, not a second search
    info, fonts, text = fake.calls
    assert info[1:] == ["-f", "1", "-l", str(cp.LAST_PAGE), str(pdf)]
    assert fonts[1:] == [str(pdf)]
    assert text[-2:] == [str(pdf), "-"] and "UTF-8" in text


def test_check_pdf_finds_every_kind_of_problem_in_one_run(pdf):
    fake = FakePoppler(info=pdfinfo_out([("612", "792"), ("595", "842")]), fonts=FONT_HEADER + PLAIN_FONT, text="words\f\f")
    problems = cp.check_pdf(pdf, "report", fake, which_everything).problems
    assert problems == ["page 2 is 595 x 842 pt, but a report page is 612 x 792 pt", "font Helvetica (Type 1) is not embedded", "page 2 has no extractable text"]


def test_check_pdf_checks_the_page_size_of_the_kind_it_is_given(pdf):
    assert cp.check_pdf(pdf, "poster", FakePoppler(), which_everything).problems == [
        "page 1 is 612 x 792 pt, but a poster page is 2160 x 2880 pt", "page 2 is 612 x 792 pt, but a poster page is 2160 x 2880 pt"]


def test_check_pdf_with_an_unknown_kind_is_an_error_before_any_tool_runs(pdf):
    fake = FakePoppler()
    with pytest.raises(ValueError, match="kind"):
        cp.check_pdf(pdf, "banner", fake, which_everything)
    assert fake.calls == []


@pytest.mark.parametrize("missing", ["pdfinfo", "pdffonts", "pdftotext"])
def test_check_pdf_with_a_tool_missing_is_a_gate_error_naming_the_tool_and_runs_no_tool_first(pdf, missing):
    fake = FakePoppler()
    with pytest.raises(gate.GateError, match=f"{missing} not found on PATH"):
        cp.check_pdf(pdf, "report", fake, which_except(missing))
    assert fake.calls == []


def test_check_pdf_of_a_file_that_does_not_exist_is_a_gate_error_and_runs_nothing(tmp_path):
    fake = FakePoppler()
    with pytest.raises(gate.GateError, match="no such file"):
        cp.check_pdf(tmp_path / "missing.pdf", "report", fake, which_everything)
    assert fake.calls == []


def test_check_pdf_of_a_folder_is_a_gate_error(tmp_path):
    with pytest.raises(gate.GateError, match="no such file"):
        cp.check_pdf(tmp_path, "report", FakePoppler(), which_everything)


def test_a_pdfinfo_that_fails_is_a_gate_error_with_the_tools_message_and_no_other_tool_runs(pdf):
    fake = FakePoppler(codes={"pdfinfo": 1})
    with pytest.raises(gate.GateError, match=r"pdfinfo failed \(exit status 1\): pdfinfo complaint"):
        cp.check_pdf(pdf, "report", fake, which_everything)
    assert fake.tools() == ["pdfinfo"]


@pytest.mark.parametrize("tool", ["pdffonts", "pdftotext"])
def test_a_tool_that_fails_after_pdfinfo_is_a_gate_error_with_the_tools_message(pdf, tool):
    with pytest.raises(gate.GateError, match=rf"{tool} failed \(exit status 1\): {tool} complaint"):
        cp.check_pdf(pdf, "report", FakePoppler(codes={tool: 1}), which_everything)


def test_a_tool_that_does_not_finish_is_a_gate_error(pdf):
    def hangs(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 1)
    with pytest.raises(gate.GateError, match="did not finish"):
        cp.check_pdf(pdf, "report", hangs, which_everything)


# ---- text placed off the page ---------------------------------------------------------------------------------------------------------------
LETTER_BOX = (0.0, 0.0, 612.0, 792.0)
# shortened from what pdfTeX wrote on page 7 of the report on 2026-12-13: font expansion turned one line's move into -15,164 pt, so the line was
# drawn off the page; the spaces are kerns inside the TJ arrays, and a change of font on the same line starts a new TJ without a move
GLITCH = (b"BT /F92 9.9626 Tf 108 280.84 Td [(Capacity)]TJ/F92 9.9626 Tf -15163.875 0 Td [(is)-250(limited)-250(by)-250(\\050)]TJ/F103 9.9626 Tf "
          b"[(Supported)]TJ/F92 9.9626 Tf [-27(;)-250(not)]TJ/F92 9.9626 Tf/F92 9.9626 Tf 1.02 0 0 1 108 263.088 Tm [(64\\051,)-256(and)]TJ ET")


def test_text_inside_the_page_is_not_off_the_page():
    assert cp.off_page_text(b"BT /F1 10 Tf 108 700 Td [(Capacity)-250(of)]TJ 0 -12 Td (the model) Tj ET", LETTER_BOX) == []


def test_the_line_that_pdftex_moved_off_the_page_is_found_with_its_position_and_its_text():
    assert cp.off_page_text(GLITCH, LETTER_BOX) == [(-15055.875, 280.84, "is limited by (Supported; not")]


@pytest.mark.parametrize("move, where", [(b"0 -2000 Td", (108.0, -1300.0)), (b"0 900 Td", (108.0, 1600.0)), (b"700 0 Td", (808.0, 700.0))])
def test_text_moved_below_above_or_right_of_the_page_is_found(move, where):
    assert cp.off_page_text(b"BT 108 700 Td " + move + b" (gone) Tj ET", LETTER_BOX) == [(*where, "gone")]


def test_a_move_off_the_page_and_back_with_no_text_drawn_out_there_is_fine():
    assert cp.off_page_text(b"BT 108 700 Td -20000 0 Td 20000 -12 Td (back) Tj ET", LETTER_BOX) == []


def test_each_run_of_text_off_the_page_is_one_entry_and_text_back_on_the_page_ends_it():
    content = b"BT 108 700 Td -20000 0 Td (a) Tj (b) Tj 0 -12 Td (c) Tj 20000 -12 Td (on) Tj -20000 0 Td (d) Tj ET"
    assert cp.off_page_text(content, LETTER_BOX) == [(-19892.0, 700.0, "ab c"), (-19892.0, 676.0, "d")]


def test_pieces_of_text_on_one_line_join_without_a_space_and_a_new_line_or_a_kern_of_a_word_space_adds_one():
    assert cp.off_page_text(b"BT -500 9 Td [(par)]TJ [(t)-333(one)]TJ [(two)]TJ T* (three) Tj (four) ' ET", LETTER_BOX) == [(-500.0, 9.0, "part onetwo three four")]


def test_a_new_text_object_starts_again_at_the_origin():
    assert cp.off_page_text(b"BT -50000 0 Td ET BT 100 100 Td (fine) Tj ET", LETTER_BOX) == []


def test_tm_sets_the_position_instead_of_moving_it():
    assert cp.off_page_text(b"BT 5000 0 Td 1 0 0 1 100 100 Tm (fine) Tj 1 0 0 1 100 900 Tm (high) Tj ET", LETTER_BOX) == [(100.0, 900.0, "high")]


def test_t_star_and_the_quote_operators_move_down_by_the_leading_from_tl_or_td():
    assert cp.off_page_text(b"BT 14 TL 100 20 Td (a) Tj T* (b) Tj (c) ' ET", LETTER_BOX) == [(100.0, -8.0, "c")]
    assert cp.off_page_text(b"BT 100 100 Td 0 -60 TD (a) Tj T* (b) Tj ET", LETTER_BOX) == [(100.0, -20.0, "b")]
    assert cp.off_page_text(b"BT 14 TL 100 5 Td 1 2 (d) \" ET", LETTER_BOX) == [(100.0, -9.0, "d")]


def test_the_graphics_state_moves_the_text_and_q_and_cap_q_save_and_restore_it():
    assert cp.off_page_text(b"q 1 0 0 1 0 -1000 cm BT 100 100 Td (low) Tj ET Q BT 100 100 Td (fine) Tj ET", LETTER_BOX) == [(100.0, -900.0, "low")]
    assert cp.off_page_text(b"q 2 0 0 2 0 0 cm BT 100 200 Td (big) Tj ET Q", LETTER_BOX) == []
    assert cp.off_page_text(b"q 2 0 0 2 0 0 cm BT 100 500 Td (big) Tj ET Q", LETTER_BOX) == [(200.0, 1000.0, "big")]


@pytest.mark.parametrize("x, off", [(-0.5, False), (-1.0, False), (-1.5, True), (612.9, False), (613.5, True)])
def test_text_may_start_up_to_one_point_outside_the_page(x, off):
    assert bool(cp.off_page_text(b"BT %.1f 100 Td (x) Tj ET" % x, LETTER_BOX)) is off


def test_the_box_of_the_page_is_used_not_a_fixed_size():
    assert cp.off_page_text(b"BT 50 50 Td (in) Tj 100 0 Td (out) Tj ET", (10.0, 10.0, 100.0, 100.0)) == [(150.0, 50.0, "out")]


def test_numbers_and_operators_inside_strings_are_text_not_moves():
    content = b"BT 100 100 Td (-50000 0 Td \\(T*\\) a \\(b\\) c) Tj (x (nested) y) Tj [(T) 120 (d)] TJ <48656c6c6f> Tj ET"
    assert cp.off_page_text(content, LETTER_BOX) == []
    assert cp.off_page_text(b"BT -5000 0 Td [<48656c6c6f> -333 (\\101\\(b\\))] TJ ET", LETTER_BOX) == [(-5000.0, 0.0, "Hello A(b)")]


def test_an_inline_image_does_not_confuse_the_reader():
    assert cp.off_page_text(b"BI /W 2 /H 1 /BPC 8 /CS /G ID \x00\xff Td 9 EI BT 100 100 Td (fine) Tj ET", LETTER_BOX) == []


def test_text_off_the_page_is_cut_to_a_readable_length():
    [(_, _, text)] = cp.off_page_text(b"BT -5000 0 Td (" + b"word " * 40 + b") Tj ET", LETTER_BOX)
    assert len(text) <= 80 and text.endswith("...")


def content_pdf(contents: list[bytes | list[bytes]], *, compress: bool = False, object_stream: bool = False, box_on_parent: bool = False,
                count: int | None = None, filter_name: str | None = None) -> bytes:
    """A PDF file as bytes with the given content stream(s) on each page, for the reader of page contents (no xref table: it does not use one)."""
    objects: dict[int, bytes] = {1: b"<< /Type /Catalog /Pages 2 0 R >>"}
    in_stream: dict[int, bytes] = {}
    kids, number = [], 3
    box = b"/MediaBox [0 0 612 792]"
    for page in contents:
        streams = page if isinstance(page, list) else [page]
        refs = []
        page_number, number = number, number + 1
        for body in streams:
            data = zlib.compress(body) if compress else body
            name = filter_name or ("FlateDecode" if compress else None)
            filter_entry = f" /Filter /{name}".encode() if name else b""
            objects[number] = b"<< /Length %d%s >>\nstream\n" % (len(data), filter_entry) + data + b"\nendstream"
            refs.append(b"%d 0 R" % number)
            number += 1
        target = b"[" + b" ".join(refs) + b"]" if len(refs) > 1 else refs[0]
        dictionary = b"<< /Type /Page /Parent 2 0 R " + (b"" if box_on_parent else box) + b" /Contents " + target + b" >>"
        (in_stream if object_stream else objects)[page_number] = dictionary
        kids.append(b"%d 0 R" % page_number)
    objects[2] = (b"<< /Type /Pages /Kids [" + b" ".join(kids) + b"] /Count %d " % (len(kids) if count is None else count)
                  + (box if box_on_parent else b"") + b" >>")
    if in_stream:
        header = b" ".join(b"%d %d" % (n, sum(len(v) + 1 for v in list(in_stream.values())[:i])) for i, n in enumerate(in_stream))
        body = header + b"\n" + b"".join(v + b"\n" for v in in_stream.values())
        data = zlib.compress(body)
        objects[number] = b"<< /Type /ObjStm /N %d /First %d /Length %d /Filter /FlateDecode >>\nstream\n" % (len(in_stream), len(header) + 1, len(data)) + data + b"\nendstream"
    out = bytearray(b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n")
    for n in sorted(objects):
        out += b"%d 0 obj\n" % n + objects[n] + b"\nendobj\n"
    return bytes(out + b"trailer\n<< /Root 1 0 R >>\n%%EOF\n")


def test_page_contents_gives_each_pages_content_and_box_in_page_order():
    assert cp.page_contents(content_pdf([b"BT (one) Tj ET", b"BT (two) Tj ET"])) == [(b"BT (one) Tj ET", LETTER_BOX), (b"BT (two) Tj ET", LETTER_BOX)]


def test_page_contents_inflates_compressed_streams_and_joins_a_pages_streams_in_order():
    pages = cp.page_contents(content_pdf([[b"BT 100 100 Td", b"(two parts) Tj ET"]], compress=True))
    assert [content for content, _ in pages] == [b"BT 100 100 Td\n(two parts) Tj ET"]


def test_page_contents_reads_pages_kept_in_an_object_stream_and_a_box_set_on_the_parent():
    assert cp.page_contents(content_pdf([b"(a) Tj", b"(b) Tj"], object_stream=True, box_on_parent=True)) == [(b"(a) Tj", LETTER_BOX), (b"(b) Tj", LETTER_BOX)]


def test_page_contents_does_not_read_endstream_or_obj_inside_binary_stream_data_as_structure():
    tricky = b"BT (endstream 9 0 obj << /Type /Page >> endobj) Tj ET"
    assert cp.page_contents(content_pdf([tricky, b"BT (b) Tj ET"])) == [(tricky, LETTER_BOX), (b"BT (b) Tj ET", LETTER_BOX)]


@pytest.mark.parametrize("data, said", [
    (b"this is not a PDF", "no page tree"),
    (content_pdf([b"(a) Tj", b"(b) Tj"], count=3), "says it has 3 pages but"),
    (content_pdf([b"(a) Tj"], filter_name="DCTDecode"), "DCTDecode"),
    (content_pdf([b"(a) Tj"], filter_name="FlateDecode"), "could not inflate"),
])
def test_page_contents_that_it_cannot_read_is_an_error_not_a_pass(data, said):
    with pytest.raises(gate.GateError, match=re.escape(said)):
        cp.page_contents(data)


def test_placement_problems_names_the_page_the_position_and_the_text():
    pages = [(b"BT 100 700 Td (fine) Tj ET", LETTER_BOX), (GLITCH, LETTER_BOX)]
    assert cp.placement_problems(pages) == ['page 2 draws text off the page at (-15055.88, 280.84) pt, on a page of 612 x 792 pt: "is limited by (Supported; not"']


def test_check_pdf_finds_text_drawn_off_the_page_after_the_other_problems(tmp_path):
    path = tmp_path / "glitch.pdf"
    path.write_bytes(content_pdf([b"BT 100 700 Td (fine) Tj ET", GLITCH], compress=True))
    fake = FakePoppler(fonts=FONT_HEADER + PLAIN_FONT)
    assert cp.check_pdf(path, "report", fake, which_everything).problems == [
        "font Helvetica (Type 1) is not embedded",
        'page 2 draws text off the page at (-15055.88, 280.84) pt, on a page of 612 x 792 pt: "is limited by (Supported; not"']


def test_check_pdf_whose_page_tree_lists_other_pages_than_pdfinfo_counts_is_a_gate_error(one_page_pdf):
    with pytest.raises(gate.GateError, match="pdfinfo counts 2 pages, but the page tree of the file lists 1"):
        cp.check_pdf(one_page_pdf, "report", FakePoppler(), which_everything)   # the fake pdfinfo says 2 pages


def test_main_exits_with_status_2_when_it_cannot_read_where_the_text_is(tmp_path):
    path = tmp_path / "odd.pdf"
    path.write_bytes(b"%PDF-1.4 with no page tree")
    code, out, err = run_main([str(path), "--kind", "report"])
    assert (code, out) == (2, "") and err.startswith("check_pdf could not run: ") and "no page tree" in err


# ---- main -----------------------------------------------------------------------------------------------------------------------------------
def run_main(argv, fake=None, which=which_everything):
    out, err = io.StringIO(), io.StringIO()
    code = cp.main(argv, fake or FakePoppler(), which, out, err)
    return code, out.getvalue(), err.getvalue()


def test_main_passes_with_exit_status_0_and_prints_the_measurements(pdf):
    code, out, err = run_main([str(pdf), "--kind", "report"])
    assert (code, err) == (0, "")
    assert out.splitlines() == [f"{pdf}: 2 pages of 612 x 792 pt; 1 font, all embedded; text found on every page", "PASS: the PDF is a good report"]


def test_main_reports_the_size_a_viewer_shows_for_a_turned_page(one_page_pdf):
    pdf = one_page_pdf
    code, out, err = run_main([str(pdf), "--kind", "report"], FakePoppler(info=pdfinfo_out([("612", "792")], rotations=[90]), text="words\f"))
    assert (code, err) == (1, "")
    assert out.splitlines() == [f"{pdf}: 1 page of 792 x 612 pt; 1 font, all embedded; text found on every page", "FAIL: 1 problem",
                                "  - page 1 is 792 x 612 pt, but a report page is 612 x 792 pt"]


def test_main_exits_with_status_2_when_pdfinfo_gives_no_rotation_lines(pdf):
    code, out, err = run_main([str(pdf), "--kind", "report"], FakePoppler(info="Pages:           1\nPage    1 size:  612 x 792 pts (letter)\n"))
    assert (code, out) == (2, "") and err.startswith("check_pdf could not run: pdfinfo listed the rotation")


def test_main_says_poster_for_a_poster(one_page_pdf):
    pdf = one_page_pdf
    code, out, _ = run_main([str(pdf), "--kind", "poster"], FakePoppler(info=pdfinfo_out([("2160", "2880")]), text="words\f"))
    assert code == 0 and out.splitlines()[-1] == "PASS: the PDF is a good poster"


def test_main_says_page_and_font_in_the_singular_and_names_the_size_of_every_page(one_page_pdf):
    pdf = one_page_pdf
    _, out, _ = run_main([str(pdf), "--kind", "report"], FakePoppler(info=pdfinfo_out([("612", "792")]), text="words\f"))
    assert out.splitlines()[0] == f"{pdf}: 1 page of 612 x 792 pt; 1 font, all embedded; text found on every page"


def test_main_lists_the_sizes_when_the_pages_differ(pdf):
    _, out, _ = run_main([str(pdf), "--kind", "report"], FakePoppler(info=pdfinfo_out([("612", "792"), ("595", "842")])))
    assert out.splitlines()[0].startswith(f"{pdf}: 2 pages; sizes 612 x 792 pt, 595 x 842 pt;")


def test_main_with_no_fonts_says_so(pdf):
    _, out, _ = run_main([str(pdf), "--kind", "report"], FakePoppler(fonts=FONT_HEADER))
    assert "no fonts" in out.splitlines()[0]


@pytest.mark.parametrize("fonts, said", [(EMBEDDED_FONT + PLAIN_FONT, "2 fonts, 1 not embedded"), (PLAIN_FONT + PLAIN_FONT + EMBEDDED_FONT, "3 fonts, 2 not embedded"),
                                         (PLAIN_FONT, "1 font, 1 not embedded")])
def test_main_summary_counts_the_fonts_and_the_fonts_that_are_not_embedded(pdf, fonts, said):
    _, out, _ = run_main([str(pdf), "--kind", "report"], FakePoppler(fonts=FONT_HEADER + fonts))
    assert out.splitlines()[0] == f"{pdf}: 2 pages of 612 x 792 pt; {said}; text found on every page"


@pytest.mark.parametrize("text, said", [("words\f\f", "1 page with text problems"), ("\f\f", "2 pages with text problems"), ("words\fmore\f", "text found on every page")])
def test_main_summary_counts_the_pages_with_text_problems(pdf, text, said):
    _, out, _ = run_main([str(pdf), "--kind", "report"], FakePoppler(text=text))
    assert out.splitlines()[0] == f"{pdf}: 2 pages of 612 x 792 pt; 1 font, all embedded; {said}"


@pytest.mark.parametrize("count, word, said", [(0, "page", "0 pages"), (1, "page", "1 page"), (2, "page", "2 pages"), (11, "font", "11 fonts"), (1, "distinct number", "1 distinct number")])
def test_plural_adds_an_s_unless_the_count_is_one(count, word, said):
    assert cp.plural(count, word) == said


def test_main_fails_with_exit_status_1_and_lists_every_problem(pdf):
    fake = FakePoppler(info=pdfinfo_out([("595", "842")] * 2), fonts=FONT_HEADER + PLAIN_FONT, text="words\f\f")
    code, out, err = run_main([str(pdf), "--kind", "report"], fake)
    assert (code, err) == (1, "")
    assert out.splitlines()[-5:] == [   # the summary line comes first, then the count, then each problem in the order size, font, text
        "FAIL: 4 problems",
        "  - page 1 is 595 x 842 pt, but a report page is 612 x 792 pt",
        "  - page 2 is 595 x 842 pt, but a report page is 612 x 792 pt",
        "  - font Helvetica (Type 1) is not embedded",
        "  - page 2 has no extractable text",
    ]


def test_main_says_problem_in_the_singular_for_one_problem(pdf):
    code, out, _ = run_main([str(pdf), "--kind", "report"], FakePoppler(fonts=FONT_HEADER + PLAIN_FONT))
    assert code == 1 and "FAIL: 1 problem\n" in out


def test_main_with_a_missing_tool_exits_with_status_2_and_explains_on_stderr(pdf):
    code, out, err = run_main([str(pdf), "--kind", "report"], which=which_except("pdffonts"))
    assert (code, out) == (2, "") and err.startswith("check_pdf could not run: pdffonts not found on PATH")


def test_main_with_a_pdf_the_tools_cannot_read_exits_with_status_2(pdf):
    code, out, err = run_main([str(pdf), "--kind", "report"], FakePoppler(codes={"pdfinfo": 1}))
    assert (code, out) == (2, "") and err == "check_pdf could not run: pdfinfo failed (exit status 1): pdfinfo complaint\n"


def test_main_with_a_missing_file_exits_with_status_2(tmp_path):
    code, out, err = run_main([str(tmp_path / "missing.pdf"), "--kind", "report"])
    assert (code, out) == (2, "") and "no such file" in err


def test_main_without_the_kind_or_with_an_unknown_kind_exits_with_status_2(pdf, capsys):
    for argv in ([str(pdf)], [str(pdf), "--kind", "banner"], []):
        with pytest.raises(SystemExit) as stop:
            cp.main(argv, FakePoppler(), which_everything, io.StringIO(), io.StringIO())
        assert stop.value.code == 2
    assert "--kind" in capsys.readouterr().err


def test_main_does_not_crash_on_characters_the_console_cannot_show(pdf):
    class Narrow(io.TextIOWrapper):
        pass
    narrow = Narrow(io.BytesIO(), encoding="ascii", errors="strict")
    fake = FakePoppler(fonts=FONT_HEADER + PLAIN_FONT.replace("Helvetica", "CaféFont"))
    assert cp.main([str(pdf), "--kind", "report"], fake, which_everything, narrow, io.StringIO()) == 1


def test_the_module_runs_with_dash_m_and_shows_its_usage():
    done = subprocess.run([sys.executable, "-m", "report.check_pdf", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0 and "--kind" in done.stdout and "report" in done.stdout and "poster" in done.stdout


def test_the_module_run_without_arguments_exits_with_status_2():
    done = subprocess.run([sys.executable, "-m", "report.check_pdf"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 2 and "usage" in done.stderr


def test_report_readme_documents_the_pdf_check():
    text = (ROOT / "report" / "README.md").read_text(encoding="utf-8")
    for needle in ("check_pdf.py", "python -m report.check_pdf", "--kind report", "--kind poster", "test_report_pdf.py", "pdfinfo", "pdffonts"):
        assert needle in text, needle
    assert "as a viewer shows it" in text and "turned by 90 or 270 degrees" in text and "`/Rotate`" in text
    assert "off the page" in text and "font expansion" in text


# ---- real PDFs, real tools ------------------------------------------------------------------------------------------------------------------
def matplotlib_pdf(path: Path, width_in: float, height_in: float, text: str | None = "Capacity 640 of 4000") -> Path:
    import matplotlib
    from matplotlib.figure import Figure
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        figure = Figure(figsize=(width_in, height_in))
        if text:
            figure.text(0.1, 0.5, text)
        figure.savefig(path, format="pdf")
    return path


def hand_pdf(path: Path, pages: list[tuple[int, int, str]], rotations: list[int] | None = None) -> Path:
    """A PDF written by hand: one page per (width, height, text), the text in Helvetica, one of the 14 standard fonts, which a PDF does not have to embed.

    rotations: the /Rotate of each page (a viewer shows the page turned by that many degrees); none by default.
    """
    objects: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"]
    kids = []
    for index, (width, height, text) in enumerate(pages):
        number = len(objects) + 1
        kids.append(f"{number} 0 R")
        body = f"BT /F1 24 Tf 72 400 Td ({text}) Tj ET".encode("latin-1") if text else b""
        turn = f" /Rotate {rotations[index]}" if rotations is not None else ""
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}]{turn} /Contents {number + 1} 0 R /Resources << /Font << /F1 3 0 R >> >> >>".encode())
        objects.append(b"<< /Length %d >>\nstream\n" % len(body) + body + b"\nendstream")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>".encode()
    data, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(data))
        data += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(data)
    data += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    data += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(data))
    return path


@pytest.mark.integration
def test_a_letter_page_with_embedded_fonts_and_text_is_a_good_report(tmp_path):
    result = cp.check_pdf(matplotlib_pdf(tmp_path / "r.pdf", 8.5, 11), "report")
    assert result.problems == [] and result.sizes == [(612.0, 792.0)] and len(result.fonts) >= 1 and all(f.embedded for f in result.fonts)


@pytest.mark.integration
def test_a_30_by_40_inch_page_is_a_good_poster_and_a_bad_report(tmp_path):
    path = matplotlib_pdf(tmp_path / "p.pdf", 30, 40)
    assert cp.check_pdf(path, "poster").problems == []
    assert cp.check_pdf(path, "report").problems == ["page 1 is 2160 x 2880 pt, but a report page is 612 x 792 pt"]


@pytest.mark.integration
def test_an_a4_page_is_not_a_report_page(tmp_path):
    assert cp.check_pdf(matplotlib_pdf(tmp_path / "a4.pdf", 8.27, 11.69), "report").problems == ["page 1 is 595.44 x 841.68 pt, but a report page is 612 x 792 pt"]


@pytest.mark.integration
def test_a_font_that_is_not_embedded_is_found_in_a_real_pdf(tmp_path):
    result = cp.check_pdf(hand_pdf(tmp_path / "h.pdf", [(612, 792, "Capacity 640")]), "report")
    assert result.problems == ["font Helvetica (Type 1) is not embedded"] and [f.embedded for f in result.fonts] == [False]


@pytest.mark.integration
def test_a_second_page_of_another_size_is_found_in_a_real_pdf(tmp_path):
    result = cp.check_pdf(hand_pdf(tmp_path / "h.pdf", [(612, 792, "page one"), (595, 842, "page two")]), "report")
    assert [p for p in result.problems if "page" in p and "pt" in p] == ["page 2 is 595 x 842 pt, but a report page is 612 x 792 pt"]


def size_lines(problems: list[str]) -> list[str]:
    return [p for p in problems if " pt, but a " in p]


@pytest.mark.integration
@pytest.mark.parametrize("rotation, size_problem", [
    (0, []), (180, []),
    (90, ["page 1 is 792 x 612 pt, but a report page is 612 x 792 pt"]),
    (270, ["page 1 is 792 x 612 pt, but a report page is 612 x 792 pt"]),
])
def test_a_letter_page_that_a_viewer_turns_to_landscape_is_a_bad_report_page_in_a_real_pdf(tmp_path, rotation, size_problem):
    result = cp.check_pdf(hand_pdf(tmp_path / "h.pdf", [(612, 792, "Capacity 640")], rotations=[rotation]), "report")
    assert size_lines(result.problems) == size_problem


@pytest.mark.integration
def test_a_landscape_page_that_a_viewer_turns_upright_is_a_good_report_page_in_a_real_pdf(tmp_path):
    """The MediaBox is 792 x 612 and /Rotate 90 turns the page to 612 x 792, which is what a viewer and a printer show."""
    result = cp.check_pdf(hand_pdf(tmp_path / "h.pdf", [(792, 612, "Capacity 640")], rotations=[90]), "report")
    assert size_lines(result.problems) == [] and result.sizes == [(612.0, 792.0)]


@pytest.mark.integration
def test_a_poster_page_turned_to_landscape_is_a_bad_poster_page_in_a_real_pdf(tmp_path):
    path = hand_pdf(tmp_path / "h.pdf", [(2160, 2880, "Capacity 640")], rotations=[90])
    assert size_lines(cp.check_pdf(path, "poster").problems) == ["page 1 is 2880 x 2160 pt, but a poster page is 2160 x 2880 pt"]


@pytest.mark.integration
def test_only_the_turned_page_of_a_real_pdf_is_reported(tmp_path):
    result = cp.check_pdf(hand_pdf(tmp_path / "h.pdf", [(612, 792, "one"), (612, 792, "two"), (612, 792, "three")], rotations=[0, 90, 0]), "report")
    assert size_lines(result.problems) == ["page 2 is 792 x 612 pt, but a report page is 612 x 792 pt"]


@pytest.mark.integration
def test_a_page_without_text_is_found_in_a_real_pdf(tmp_path):
    assert cp.check_pdf(matplotlib_pdf(tmp_path / "blank.pdf", 8.5, 11, text=None), "report").problems == ["page 1 has no extractable text"]
    result = cp.check_pdf(hand_pdf(tmp_path / "h.pdf", [(612, 792, "Capacity"), (612, 792, "")]), "report")
    assert "page 2 has no extractable text" in result.problems and "page 1 has no extractable text" not in result.problems


@pytest.mark.integration
def test_a_file_that_is_not_a_pdf_is_a_gate_error_from_the_real_pdfinfo(tmp_path):
    path = tmp_path / "fake.pdf"
    path.write_text("this is not a PDF", encoding="utf-8")
    with pytest.raises(gate.GateError, match="pdfinfo failed"):
        cp.check_pdf(path, "report")


@pytest.mark.integration
def test_the_lab_template_built_with_tex_is_a_good_report(tmp_path):
    template = ROOT / "report" / "template"
    for name in ("dnu-report.tex", "dnu.sty"):
        shutil.copy(template / name, tmp_path / name)
    build = gate.build_pdf(tmp_path / "dnu-report.tex", tmp_path / "build")
    assert build.pdf is not None
    result = cp.check_pdf(build.pdf, "report")
    assert result.problems == [] and len(result.sizes) == len(result.pages) >= 1 and set(result.sizes) == {(612.0, 792.0)}


@pytest.mark.integration
def test_text_that_pdftex_draws_off_the_page_is_found_in_a_real_pdf(tmp_path):
    (tmp_path / "off.tex").write_text("\\documentclass{article}\n\\usepackage[letterpaper]{geometry}\n\\begin{document}\nCapacity\\hspace*{-16000pt}is limited by training time.\n\n"
                                      "Second paragraph stays on the page.\n\\end{document}\n", encoding="utf-8")
    build = gate.build_pdf(tmp_path / "off.tex", tmp_path / "build")
    assert build.pdf is not None
    [problem] = cp.check_pdf(build.pdf, "report").problems
    assert problem.startswith("page 1 draws text off the page at (") and '"is limited by training time."' in problem
    assert "is limited" not in "".join(gate.pdf_pages(build.pdf))   # the text extraction the gate reads does not see it


@pytest.mark.integration
def test_text_drawn_off_the_page_is_found_in_a_real_pdf_made_without_tex(tmp_path):
    unembedded = "font Helvetica (Type 1) is not embedded"   # hand_pdf uses Helvetica, which a PDF need not embed
    assert cp.check_pdf(hand_pdf(tmp_path / "h.pdf", [(612, 792, "Capacity"), (612, 792, "Next")]), "report").problems == [unembedded]
    data = hand_pdf(tmp_path / "base.pdf", [(612, 792, "Capacity")]).read_bytes()
    assert data.count(b"72 400 Td") == 1
    path = tmp_path / "off.pdf"
    path.write_bytes(data.replace(b"72 400 Td", b"-7 400 Td"))   # same length, so the stream /Length and the xref offsets stay right
    assert cp.check_pdf(path, "report").problems == [unembedded, 'page 1 draws text off the page at (-7, 400) pt, on a page of 612 x 792 pt: "Capacity"']
