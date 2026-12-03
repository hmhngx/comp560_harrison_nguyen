"""Tests for the poster numbers check (report/poster_numbers_check.py, gate G10b): every number in the text of the poster PDF must also be in the text of the
report PDF.

The tests in the first half run against FakeText, which stands in for subprocess.run and prints canned pdftotext output, so they need no PDF tools. The
integration tests at the end make real PDFs with matplotlib and run the real pdftotext; like the gate's integration tests they must FAIL, not skip, when it is missing.
"""
from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import pytest

from report import gate
from report import poster_numbers_check as pn

ROOT = Path(__file__).resolve().parents[1]


# ---- numbers_in: what counts as a number ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, expected", [
    ("640 entries", ["640"]),
    ("4,000 epochs", ["4000"]),
    ("1,234,567 rows", ["1234567"]),
    ("0.9754 and 32.575 bits", ["0.9754", "32.575"]),
    ("accuracy 15% to 20 %", ["15", "20"]),
    ("Python 3.12.10 and torch 2.12.0", ["3.12.10", "2.12.0"]),
    ("a gain of -15.5 updates", ["-15.5"]),
    ("a gain of −15.5 updates", ["-15.5"]),
    ("(-3) and (−3)", ["-3", "-3"]),
    ("10-20 epochs", ["10", "20"]),
    ("10 – 20 and 30 — 40", ["10", "20", "30", "40"]),
    ("x-1 and a-3", ["1", "3"]),
    ("10 - 3", ["10", "3"]),
    ("E6 w64 s1 d16 n640 CL4 COMP560 v2.0", []),
    ("E61 and n_640 and w_64 and fig.5", []),
    ("in E6 at width 64", ["64"]),
    ("1,2,3 and 12,34", ["1", "2", "3", "12", "34"]),
    ("1,2345 and 12,345,6789", ["1", "2345", "12345", "6789"]),
    ("in 2026.", ["2026"]),
    ("(637) $5 #3 ~640 ≈0.97 ×2", ["637", "5", "3", "640", "0.97", "2"]),
    ("40x faster, 3rd run, 2D", ["40", "3", "2"]),
    (".5 and 0.5", [".5", "0.5"]),
    ("3:1 at 10:30", ["3", "1", "10", "30"]),
    ("page 1\n2\r\n3", ["1", "2", "3"]),
    ("4,000 4000 04000", ["4000", "4000", "04000"]),
    ("", []),
    ("no digits here", []),
])
def test_numbers_in_reads_each_number_in_order_in_one_normal_form(text, expected):
    assert pn.numbers_in(text) == expected


def test_numbers_in_keeps_repeats():
    assert pn.numbers_in("64 and 64 and 64") == ["64", "64", "64"]


@pytest.mark.parametrize("text, expected", [("4,000", "4000"), ("−15.5", "-15.5"), ("0.50", "0.50"), ("+3", None), ("1 2", None), ("abc", None), ("", None), ("-", None)])
def test_number_token_accepts_exactly_one_number(text, expected):
    if expected is None:
        with pytest.raises(ValueError, match="number"):
            pn.number_token(text)
    else:
        assert pn.number_token(text) == expected


# ---- missing_numbers: the comparison --------------------------------------------------------------------------------------------------------
def test_every_number_of_the_poster_found_in_the_report_means_nothing_is_missing():
    assert pn.missing_numbers(["Capacity 640 of 4000 at 0.97"], ["we find 0.97 and 640 and 4,000 and 12"]) == []


def test_a_planted_wrong_digit_is_missing_and_names_its_page():
    assert pn.missing_numbers(["page one 640", "page two 0.98"], ["640 and 0.97"]) == [("0.98", [2])]


def test_a_number_is_compared_whole_not_as_a_piece_of_a_longer_number():
    assert pn.missing_numbers(["64"], ["640 and 164 and 6.4 and 64.5 and 1,064"]) == [("64", [1])]
    assert pn.missing_numbers(["640"], ["64 and 6400"]) == [("640", [1])]


def test_a_number_that_is_in_the_report_only_inside_a_label_is_missing():
    assert pn.missing_numbers(["64"], ["width w64 of E6"]) == [("64", [1])]


def test_a_different_number_of_decimals_is_a_different_number():
    assert pn.missing_numbers(["0.50"], ["0.5"]) == [("0.50", [1])]
    assert pn.missing_numbers(["0.5"], ["0.50"]) == [("0.5", [1])]
    assert pn.missing_numbers([".5"], ["0.5"]) == [(".5", [1])]


def test_a_minus_sign_matters():
    assert pn.missing_numbers(["-15.5"], ["15.5"]) == [("-15.5", [1])]
    assert pn.missing_numbers(["15.5"], ["-15.5"]) == [("15.5", [1])]
    assert pn.missing_numbers(["−15.5"], ["gain -15.5"]) == []


def test_thousands_separators_do_not_matter():
    assert pn.missing_numbers(["4,000 and 1234"], ["4000 and 1,234"]) == []


def test_the_missing_numbers_come_in_the_order_of_their_first_appearance_with_every_page_once():
    poster = ["7 and 9", "9 and 7 and 8 and 8", "7"]
    assert pn.missing_numbers(poster, ["nothing"]) == [("7", [1, 2, 3]), ("9", [1, 2]), ("8", [2])]


def test_an_allowed_number_is_never_missing_and_the_others_still_are():
    assert pn.missing_numbers(["2026 and 560 and 641"], ["only text"], allowed=["2026", "560"]) == [("641", [1])]


def test_allowed_numbers_are_compared_in_normal_form():
    assert pn.missing_numbers(["4,000 and −3"], [""], allowed=["4000", "-3"]) == []


def test_allowed_numbers_may_be_written_with_a_thousands_separator_or_a_unicode_minus():
    assert pn.missing_numbers(["4000 and -3 and 12"], [""], allowed=["4,000", "−3"]) == [("12", [1])]


def test_an_allowed_text_that_is_not_one_number_is_refused_not_ignored():
    for bad in ("12 13", "E6", "", "4,00", "1.2.x"):
        with pytest.raises(ValueError, match="not a single number"):
            pn.missing_numbers(["12 13"], [""], allowed=[bad])


def test_only_numbers_that_the_poster_has_can_be_missing():
    assert pn.missing_numbers(["words only"], ["1 2 3"]) == []


def test_pages_are_counted_from_one():
    assert pn.missing_numbers(["", "", "5"], ["1"]) == [("5", [3])]


# ---- check -----------------------------------------------------------------------------------------------------------------------------------
class FakeText:
    """Stands in for subprocess.run: prints the canned pdftotext text of whichever PDF is asked for."""

    def __init__(self, texts: dict[Path, str], code: int = 0):
        self.texts, self.code = texts, code
        self.calls: list[list[str]] = []

    def __call__(self, command, **kwargs):
        self.calls.append(list(command))
        assert Path(command[0]).name == "pdftotext", command
        return subprocess.CompletedProcess(command, self.code, self.texts[Path(command[-2])], "pdftotext complaint\n")


def which_everything(name: str) -> str:
    return f"/fake/bin/{name}"


@pytest.fixture
def files(tmp_path):
    poster, report = tmp_path / "poster.pdf", tmp_path / "report.pdf"
    poster.write_bytes(b"%PDF-fake")
    report.write_bytes(b"%PDF-fake")
    return poster, report


def test_check_of_a_poster_whose_numbers_are_all_in_the_report_has_no_problems_and_counts(files):
    poster, report = files
    result = pn.check(poster, report, run=FakeText({poster: "640 of 4000\f640 again\f", report: "640 4000 17 and 0.5"}), which=which_everything)
    assert (result.problems, result.poster_count, result.poster_distinct, result.report_distinct, result.poster_pages) == ([], 3, 2, 4, 2)


def test_check_names_each_missing_number_and_its_pages(files):
    poster, report = files
    result = pn.check(poster, report, run=FakeText({poster: "640 0.98\f0.98 and 7\f", report: "640"}), which=which_everything)
    assert result.problems == ["0.98 on the poster (pages 1, 2) is not in the report", "7 on the poster (page 2) is not in the report"]


def test_check_reads_both_files_with_pdftotext_poster_first(files):
    poster, report = files
    fake = FakeText({poster: "1", report: "1"})
    pn.check(poster, report, run=fake, which=which_everything)
    assert [command[-2] for command in fake.calls] == [str(poster), str(report)] and all("UTF-8" in command for command in fake.calls)


def test_check_with_a_poster_that_holds_no_numbers_is_a_problem_not_a_pass(files):
    poster, report = files
    result = pn.check(poster, report, run=FakeText({poster: "words only\f", report: "1 2 3"}), which=which_everything)
    assert result.problems == ["the poster text holds no numbers, so there is nothing to check (is its text extractable?)"]


def test_check_with_a_poster_of_only_allowed_numbers_still_has_numbers_to_check(files):
    poster, report = files
    result = pn.check(poster, report, allowed=["2026"], run=FakeText({poster: "2026", report: "x"}), which=which_everything)
    assert result.problems == []


def test_check_with_a_poster_with_no_text_at_all_is_a_problem(files):
    poster, report = files
    assert len(pn.check(poster, report, run=FakeText({poster: "", report: "1"}), which=which_everything).problems) == 1


@pytest.mark.parametrize("which_file", [0, 1])
def test_check_of_a_file_that_does_not_exist_is_a_gate_error_and_runs_nothing(files, which_file):
    poster, report = files
    [poster, report][which_file].unlink()
    fake = FakeText({poster: "1", report: "1"})
    with pytest.raises(gate.GateError, match="no such file"):
        pn.check(poster, report, run=fake, which=which_everything)
    assert fake.calls == []


def test_check_of_a_folder_is_a_gate_error(files, tmp_path):
    poster, report = files
    with pytest.raises(gate.GateError, match="no such file"):
        pn.check(tmp_path, report, run=FakeText({}), which=which_everything)
    with pytest.raises(gate.GateError, match="no such file"):
        pn.check(poster, tmp_path, run=FakeText({}), which=which_everything)


def test_check_with_pdftotext_missing_is_a_gate_error(files):
    poster, report = files
    with pytest.raises(gate.GateError, match="pdftotext not found on PATH"):
        pn.check(poster, report, run=FakeText({}), which=lambda name: None)


def test_check_with_a_pdftotext_that_fails_is_a_gate_error(files):
    poster, report = files
    with pytest.raises(gate.GateError, match=r"pdftotext failed \(exit status 1\): pdftotext complaint"):
        pn.check(poster, report, run=FakeText({poster: "1", report: "1"}, code=1), which=which_everything)


# ---- main ------------------------------------------------------------------------------------------------------------------------------------
def run_main(argv, texts, files, which=which_everything):
    poster, report = files
    out, err = io.StringIO(), io.StringIO()
    code = pn.main([str(poster), str(report), *argv], FakeText({poster: texts[0], report: texts[1]}), which, out, err)
    return code, out.getvalue(), err.getvalue()


def test_main_passes_with_exit_status_0_and_prints_the_counts(files):
    poster, report = files
    code, out, err = run_main([], ("640 of 4000 and 640\f", "640 4000 5"), files)
    assert (code, err) == (0, "")
    assert out.splitlines() == [f"{poster}: 3 numbers (2 distinct) on 1 page; {report}: 3 distinct numbers", "PASS: every number on the poster is in the report"]


def test_main_says_pages_in_the_plural(files):
    poster, _ = files
    _, out, _ = run_main([], ("1\f2\f3\f", "1 2 3"), files)
    assert out.splitlines()[0] == f"{poster}: 3 numbers (3 distinct) on 3 pages; {files[1]}: 3 distinct numbers"


def test_main_fails_with_exit_status_1_and_lists_each_missing_number(files):
    code, out, err = run_main([], ("640 0.98 7\f", "640"), files)
    assert (code, err) == (1, "")
    assert out.splitlines()[-3:] == ["FAIL: 2 problems", "  - 0.98 on the poster (page 1) is not in the report", "  - 7 on the poster (page 1) is not in the report"]


def test_main_says_problem_in_the_singular_for_one_problem(files):
    code, out, _ = run_main([], ("640 7\f", "640"), files)
    assert code == 1 and "FAIL: 1 problem\n" in out


def test_main_allow_lets_numbers_through_and_says_which(files):
    code, out, _ = run_main(["--allow", "2026", "4,000"], ("640 2026 4000\f", "640"), files)
    assert code == 0 and out.splitlines()[-2:] == ["allowed without a check: 2026, 4000", "PASS: every number on the poster is in the report"]


def test_main_says_which_numbers_it_allowed_when_it_fails_too(files):
    code, out, _ = run_main(["--allow", "2026"], ("2026 7\f", "x"), files)
    assert code == 1 and out.splitlines()[1:4] == ["allowed without a check: 2026", "FAIL: 1 problem", "  - 7 on the poster (page 1) is not in the report"]


def test_main_prints_no_allowed_line_without_allow(files):
    _, out, _ = run_main([], ("1\f", "1"), files)
    assert "allowed without a check" not in out


def test_main_allow_without_a_number_exits_with_status_2(files):
    poster, report = files
    with pytest.raises(SystemExit) as stop:
        pn.main([str(poster), str(report), "--allow"], FakeText({}), which_everything, io.StringIO(), io.StringIO())
    assert stop.value.code == 2


def test_main_lists_the_allowed_numbers_in_the_order_given(files):
    _, out, _ = run_main(["--allow", "560", "2026"], ("1\f", "1"), files)
    assert "allowed without a check: 560, 2026\n" in out


def test_main_allow_takes_the_minus_sign_in_either_form(files):
    code, _, _ = run_main(["--allow", "−3"], ("-3\f", "x"), files)
    assert code == 0


def test_main_allow_with_something_that_is_not_one_number_exits_with_status_2(files, capsys):
    poster, report = files
    for bad in ("abc", "1 2", ""):
        with pytest.raises(SystemExit) as stop:
            pn.main([str(poster), str(report), "--allow", bad], FakeText({}), which_everything, io.StringIO(), io.StringIO())
        assert stop.value.code == 2
    assert "not a single number" in capsys.readouterr().err


def test_main_with_a_missing_tool_exits_with_status_2_and_explains_on_stderr(files):
    code, out, err = run_main([], ("1", "1"), files, which=lambda name: None)
    assert (code, out) == (2, "") and err.startswith("poster_numbers_check could not run: pdftotext not found on PATH")


def test_main_with_a_missing_file_exits_with_status_2(tmp_path):
    out, err = io.StringIO(), io.StringIO()
    code = pn.main([str(tmp_path / "a.pdf"), str(tmp_path / "b.pdf")], FakeText({}), which_everything, out, err)
    assert (code, out.getvalue()) == (2, "") and "no such file" in err.getvalue()


def test_main_does_not_crash_on_characters_the_console_cannot_show(tmp_path):
    class Narrow(io.TextIOWrapper):
        pass
    poster, report = tmp_path / "pöster.pdf", tmp_path / "report.pdf"   # the file name is printed, and an ASCII console cannot show the o with two dots
    poster.write_bytes(b"%PDF-fake")
    report.write_bytes(b"%PDF-fake")
    narrow = Narrow(io.BytesIO(), encoding="ascii", errors="strict")
    assert pn.main([str(poster), str(report)], FakeText({poster: "7\f", report: "1"}), which_everything, narrow, io.StringIO()) == 1


def test_main_needs_both_files(files, capsys):
    poster, _ = files
    for argv in ([], [str(poster)]):
        with pytest.raises(SystemExit) as stop:
            pn.main(argv, FakeText({}), which_everything, io.StringIO(), io.StringIO())
        assert stop.value.code == 2


def test_the_module_runs_with_dash_m_and_shows_its_usage():
    done = subprocess.run([sys.executable, "-m", "report.poster_numbers_check", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0 and "--allow" in done.stdout and "poster" in done.stdout and "report" in done.stdout


def test_the_module_run_without_arguments_exits_with_status_2():
    done = subprocess.run([sys.executable, "-m", "report.poster_numbers_check"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 2 and "usage" in done.stderr


def test_report_readme_documents_the_poster_numbers_check():
    text = (ROOT / "report" / "README.md").read_text(encoding="utf-8")
    for needle in ("poster_numbers_check.py", "python -m report.poster_numbers_check", "--allow", "test_report_poster_numbers.py", "pdftotext"):
        assert needle in text, needle


# ---- real PDFs, real pdftotext ---------------------------------------------------------------------------------------------------------------
def pdf_with_text(path: Path, lines: list[str], width_in: float = 8.5, height_in: float = 11) -> Path:
    import matplotlib
    from matplotlib.figure import Figure
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        figure = Figure(figsize=(width_in, height_in))
        for number, line in enumerate(lines):
            figure.text(0.05, 0.95 - 0.04 * number, line)
        figure.savefig(path, format="pdf")
    return path


REPORT_LINES = ["We trained 640 entries for 4,000 epochs.", "Width 64 recalled 637, 638 and 636 entries at best.", "The paired gain is -15.5 updates (p = 0.04).", "Python 3.12.10 on 2026-12-02."]


@pytest.mark.integration
def test_a_poster_whose_numbers_are_all_in_the_report_passes_on_real_pdfs(tmp_path):
    report = pdf_with_text(tmp_path / "report.pdf", REPORT_LINES)
    poster = pdf_with_text(tmp_path / "poster.pdf", ["Capacity: 640 entries", "Best of 638 of 640, 4000 epochs", "Gain -15.5 (p = 0.04)"], 30, 40)
    result = pn.check(poster, report)
    assert result.problems == [] and result.poster_count == 6   # 640, 638, 640, 4000, -15.5, 0.04


@pytest.mark.integration
def test_a_planted_wrong_digit_on_the_poster_is_caught_on_real_pdfs(tmp_path):
    report = pdf_with_text(tmp_path / "report.pdf", REPORT_LINES)
    poster = pdf_with_text(tmp_path / "poster.pdf", ["Capacity: 640 entries", "Best of 639 of 640"], 30, 40)
    assert pn.check(poster, report).problems == ["639 on the poster (page 1) is not in the report"]


@pytest.mark.integration
def test_the_command_exits_with_status_1_and_names_the_wrong_number_on_real_pdfs(tmp_path):
    report = pdf_with_text(tmp_path / "report.pdf", REPORT_LINES)
    poster = pdf_with_text(tmp_path / "poster.pdf", ["Width 64: best 637", "Gain -15.6"], 30, 40)
    done = subprocess.run([sys.executable, "-m", "report.poster_numbers_check", str(poster), str(report)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 1 and "  - -15.6 on the poster (page 1) is not in the report" in done.stdout


@pytest.mark.integration
def test_an_outlined_poster_without_text_is_not_a_pass_on_real_pdfs(tmp_path):
    report = pdf_with_text(tmp_path / "report.pdf", REPORT_LINES)
    poster = pdf_with_text(tmp_path / "poster.pdf", [], 30, 40)
    assert len(pn.check(poster, report).problems) == 1
