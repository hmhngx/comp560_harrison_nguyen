"""Tests for three places in phonebook/RESULTS.md that state a number the data decide or point to files.

1. The E5 sentence about k = 9 (finding 3) must give the paired median gain, the number of phonebooks in which k = 9 was slower, and the two medians,
   all read here from results/e5_analysis.json. (It used to say "15 updates slower": the paired median is 15.5 and the medians differ by 14.0.)
2. The Limits section must say how many gradient updates an epoch holds for a book of each size, with the figures the protocols record (the values
   in report/numbers.tex, which tests/test_report_numbers.py ties to the protocol files).
3. Finding 6 (E7) must end with a paragraph that points to the E7 table and the two report figures and adds no number, and every relative link of the
   file must point to something that exists.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHONEBOOK = ROOT / "phonebook"
RESULTS = PHONEBOOK / "RESULTS.md"
FINDING_6 = "6. **What stops the wide models from holding 100% (E7).**"
LINK = re.compile(r"\[[^\]]*\]\([^)]*\)")


def raw() -> str:
    return RESULTS.read_text(encoding="utf-8")


def flat(text: str) -> str:
    """The text with every run of white space (a line break included) as one space, so that a sentence may wrap."""
    return " ".join(text.split())


def between(text: str, start: str, end: str) -> str:
    assert text.count(start) == 1 and text.count(end) == 1, (start, end)
    first, last = text.index(start), text.index(end)
    assert first < last, (start, end)
    return text[first:last]


def report_numbers() -> dict[str, str]:
    text = (ROOT / "report" / "numbers.tex").read_text(encoding="utf-8")
    return dict(re.findall(r"^\\reportnumdef\{([^}]+)\}\{([^}]*)\}$", text, flags=re.M))


def epochs(n: dict[str, str], key: str) -> str:
    """An epoch count as RESULTS.md writes it, without the thousands separator that report/numbers.tex prints for the report ("1000", not "1,000")."""
    return n[key].replace(",", "")


# ---- the E5 sentence about k = 9 ---------------------------------------------------------------------------------------------------------------
def test_the_k9_sentence_gives_the_paired_gain_the_count_of_phonebooks_and_both_medians():
    data = json.loads((PHONEBOOK / "results" / "e5_analysis.json").read_text(encoding="utf-8"))["lr"]["0.001"]
    paired, medians, books = data["paired"]["9"], data["median_stable_joint"], len(data["phonebook_medians"])
    assert paired["median_gain"] < 0 < paired["slower"]   # the sentence says "slower"; if the data change, the sentence must be rewritten
    expected = (f"k = 9 is slower in {paired['slower']} of {books} phonebooks, by a median of {-paired['median_gain']:.1f} updates "
                f"(the medians, {medians['9']:.1f} and {medians['1']:.1f}, differ by {medians['9'] - medians['1']:.1f})")
    assert expected in flat(raw())


def test_the_old_wording_of_the_k9_gap_is_gone():
    assert "15 updates slower" not in flat(raw())


# ---- updates per epoch in Limits ---------------------------------------------------------------------------------------------------------------
def test_limits_say_how_many_updates_an_epoch_holds_with_the_figures_of_the_protocols():
    n = report_numbers()
    limits = flat(between(raw(), "## Limits", "## Next steps"))
    expected = (f"An epoch is one pass over the book, so a fixed epoch budget is more gradient updates for a bigger book: in E4's {epochs(n, 'design.epochs.e4')} epochs a "
                f"{n['e4.cap.w8.b1000']}-entry book gets {n['e4.updates.w8']} updates ({n['e4.upe.w8']} per epoch) and a {n['e4.cap.w64.b1000']}-entry book "
                f"{n['e4.updates.w64']} ({n['e4.upe.w64']} per epoch), and in the {epochs(n, 'design.epochs.e6')} epochs of E6 and E7 a {n['e6.n.w64']}-entry book gets "
                f"{n['e6.updates.w64']} ({n['design.upe.n640']} per epoch).")
    assert expected in limits


def test_limits_say_which_comparisons_the_updates_per_epoch_touch():
    limits = flat(between(raw(), "## Limits", "## Next steps"))
    assert ("Capacities compared across widths at the same epoch budget (finding 5) therefore partly compare numbers of updates, which grow with the book; "
            "a rung compared with itself at more epochs (E6 against E4) has the same book and the same updates per epoch, so only the training time differs. "
            "The updates per epoch of every run are in its `protocol.json`.") in limits


def test_the_updates_per_epoch_in_limits_rise_with_the_book_as_the_sentence_says():
    n = report_numbers()
    sizes = {int(key.removeprefix("design.upe.n")): int(value) for key, value in n.items() if key.startswith("design.upe.n")}
    ordered = [sizes[size] for size in sorted(sizes)]
    assert ordered == sorted(ordered) and sizes[int(n["e4.cap.w8.b1000"])] == 1 and sizes[int(n["e4.cap.w64.b1000"])] == 8


# ---- the paragraph under finding 6 and the links -----------------------------------------------------------------------------------------------
def finding_6_paragraphs() -> list[str]:
    block = between(raw(), FINDING_6, "## Claims and evidence")
    return [paragraph.strip() for paragraph in block.split("\n\n") if paragraph.strip()]


def test_finding_6_ends_with_a_figure_and_table_paragraph_inside_its_own_list_item():
    paragraphs = finding_6_paragraphs()
    assert len(paragraphs) == 2 and paragraphs[1].startswith("**Figure and table.**"), paragraphs[1:]
    block = between(raw(), FINDING_6, "## Claims and evidence")
    assert re.findall(r"^\d+\. ", block, flags=re.M) == ["6. "]                     # no further list item starts after finding 6 inside this block
    last_paragraph_lines = block.rstrip("\n").split("\n\n")[-1].split("\n")
    assert all(line.startswith("   ") for line in last_paragraph_lines)             # indented under the item, so Markdown keeps it in finding 6


def test_the_figure_and_table_paragraph_points_to_the_e7_table_and_both_report_figures():
    paragraph = finding_6_paragraphs()[1]
    targets = [target for target in re.findall(r"\]\(([^)]*)\)", paragraph)]
    assert targets == ["results/fig_e7_curves.csv", "../report/figures/fig_e7_curves.pdf", "../report/figures/fig_capacity.pdf"]


def test_the_figure_and_table_paragraph_names_the_script_that_draws_the_figures_and_does_not_refer_to_an_undefined_the_report():
    """RESULTS.md says nowhere what "the report" is, and a finished report need not contain these figures: the files are drawn by report/figures.py."""
    paragraph = finding_6_paragraphs()[1]
    assert "`report/figures.py` draws them" in paragraph and "The report draws" not in paragraph and "the report" not in paragraph.lower().replace("`report/figures.py`", "")


def test_the_figure_and_table_paragraph_adds_no_number_and_no_claim_words():
    paragraph = LINK.sub("", finding_6_paragraphs()[1])
    assert not re.search(r"\d", re.sub(r"\bE\d\b", "", paragraph)), paragraph      # experiment labels (E6, E7) are not numbers
    assert "This adds no claim and no number." in paragraph


def test_every_relative_link_of_results_md_points_to_something_that_exists():
    targets = [target.split("#")[0] for target in re.findall(r"\]\(([^)\s]+)\)", raw())]
    local = [target for target in targets if target and not re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", target)]
    assert len(local) > 30, "the link pattern found too few links to mean anything"
    assert [target for target in local if not (PHONEBOOK / target).exists()] == []
