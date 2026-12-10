"""Build chartdata.json and facts.json for the briefing page, entirely from RAW logs (via the verification scripts' loaders).

Every number the page prints comes out of FACTS below; the template can only use keys that exist here.
Run with plain `python` (it imports the four verification scripts with runpy)."""
import contextlib, csv, io, json, math, os, runpy, statistics
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = os.path.join(REPO, "phonebook", "results")
EXP = os.path.join(REPO, "phonebook", "experiments")


def load(name):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ns = runpy.run_path(os.path.join(HERE, name))
    ns["_stdout"] = buf.getvalue()
    return ns


cap = load("verify_capacity.py")
rep = load("verify_replay.py")
pil = load("verify_pilot.py")
par = load("verify_partial.py")
for nm, ns in (("capacity", cap), ("replay", rep), ("pilot", pil), ("partial", par)):
    assert not ns["problems"], (nm, ns["problems"])

V1 = json.load(open(os.path.join(HERE, "verified_capacity.json"), encoding="utf-8"))
V2 = json.load(open(os.path.join(HERE, "verified_replay.json"), encoding="utf-8"))
runs = cap["runs"]
RUNG = {8: 20, 16: 160, 32: 320, 64: 640}
FACTS = {}
problems = []


def fact(key, value, label, src, how):
    assert key not in FACTS, key
    FACTS[key] = dict(v=str(value), label=label, src=src, how=how)


def comma(n):
    return f"{n:,}"


def rng(a, b, sep=" to "):
    return str(a) if a == b else f"{a}{sep}{b}"


def lst(xs, sep=", "):
    return sep.join(str(x) for x in xs)


# =====================================================================================================================
# chart data
# =====================================================================================================================
CD = {}
# ---- headline curves: recalled entries at each logged epoch (10, 20, ..., 4000) -------------------------------------
curves = {}
for arm_key, arm_name in (("E6", "E6"), ("W", "E7W"), ("S", "E7S")):
    for d in (16, 32, 64):
        for s in (1, 2, 3):
            rows = runs[(arm_name, d, s, RUNG[d])]["rows"]
            assert [r["epoch"] for r in rows] == list(range(10, 4001, 10))
            curves.setdefault(arm_key, {}).setdefault(str(d), {})[str(s)] = [r["rec"] for r in rows]
CD["curves"] = curves
CD["rung"] = {str(d): RUNG[d] for d in (16, 32, 64)}

# ---- per-run table (27 runs + the 3 E6 width-8 runs) ---------------------------------------------------------------
def run_summary(arm_key, arm_name, d, s):
    n = RUNG[d]
    rows = runs[(arm_name, d, s, n)]["rows"]
    fp = next((r["epoch"] for r in rows if r["rec"] == n), None)
    last = [r for r in rows if 3001 <= r["epoch"] <= 4000]
    late = sum(1 for r in last if r["rec"] == n)
    at100 = sum(1 for r in rows if r["rec"] == n)
    best = max(rows, key=lambda r: (r["rec"], -r["epoch"]))
    ps = V1[{"E6": "E6", "E7W": "E7W", "E7S": "E7S"}[arm_name]][str(d)]["per_seed"][str(s)]
    assert ps["first_perfect"] == fp and ps["late100"] == late and ps["logged_at_100"] == at100 and ps["rec_at_4000"] == rows[-1]["rec"]
    return dict(arm=arm_key, d=d, seed=s, n=n, first=fp, final=rows[-1]["rec"], late100=late, logged100=at100,
                best=best["rec"], best_epoch=best["epoch"], holds=late >= 50, dips=ps["dips"], settled_from=ps["settled_from"],
                loss2000=ps["loss_2000"], loss4000=ps["loss_4000"], params=ps["params"])


RUNTAB = []
for arm_key, arm_name in (("E6", "E6"), ("W", "E7W"), ("S", "E7S")):
    for d in (16, 32, 64):
        for s in (1, 2, 3):
            RUNTAB.append(run_summary(arm_key, arm_name, d, s))
CD["runs"] = RUNTAB

# ---- E4 capacity by budget ---------------------------------------------------------------------------------------------
CD["e4"] = {str(d): dict(cap={str(b): V1["E4"][str(d)]["cap_by_budget"][str(b)] for b in (100, 300, 500, 1000)},
                         params=V1["E4"][str(d)]["params_median"], bpp=V1["E4"][str(d)]["bits_per_param"])
            for d in (8, 16, 32, 64)}

# ---- E1: plain vs replay, scenario d0_seed42 (A and B recalled per update) ------------------------------------------------
series = rep["series"]
e1root = os.path.join(EXP, "week_2026-10-07", "e1_matched_lr", "d0_seed42")
pl = series(os.path.join(e1root, "plain", "metrics.csv"), 0, 1)
rp = series(os.path.join(e1root, "replay_a1b1", "metrics.csv"), 1, 1)
UPD = 100
CD["e1"] = dict(
    plain=dict(A=[[u, a] for u, a, b in pl if u <= UPD], B=[[u, b] for u, a, b in pl if u <= UPD]),
    replay=dict(A=[[u, a] for u, a, b in rp if u <= UPD], B=[[u, b] for u, a, b in rp if u <= UPD]))
e12 = rep["e12"]
s42 = e12["E1"][("d0_seed42", "plain")]
r42 = e12["E1"][("d0_seed42", "replay_a1b1")]
CD["e1_marks"] = dict(plain_min_a=s42["min_a"], plain_min_a_at=s42["ep_min_a"], plain_first_b=s42["first_b"],
                      replay_min_a=r42["min_a"], replay_min_a_at=r42["ep_min_a"], replay_first_joint=r42["first_joint"])

# ---- L2-SP trade-off grid: (A, B) counts over 180 readouts ---------------------------------------------------------------
cells = rep["cells"]
grid = defaultdict(lambda: dict(n=0, lams=set(), src=Counter()))
for label, key, budget, A, B in cells:
    scen, cond = key
    lam = cond.split("lam")[-1] if "lam" in cond else cond
    g = grid[(A, B)]
    g["n"] += 1
    g["lams"].add(lam)
    g["src"][label] += 1
CD["l2sp_grid"] = [dict(A=a, B=b, n=g["n"], lams=sorted(g["lams"], key=lambda x: float(x) if x.replace('.', '', 1).isdigit() else 0),
                        src=dict(g["src"])) for (a, b), g in sorted(grid.items())]
assert sum(g["n"] for g in grid.values()) == len(cells) == 180

# replay and plain endpoints for the grid (E1 + E2 at 100 and 300 updates; all identical)
def endpoint_set(cond):
    pts = set()
    for lab in ("E1", "E2"):
        for (scen, c), v in e12[lab].items():
            if c == cond:
                pts.add((v["A100"], v["B100"]))
                pts.add((v["A300"], v["B300"]))
    return sorted(pts)

CD["endpoints"] = dict(replay=endpoint_set("replay_a1b1"), plain=endpoint_set("plain"))
assert CD["endpoints"]["replay"] == [(10, 10)] and CD["endpoints"]["plain"] == [(0, 10)]
CD["endpoints"] = dict(replay=[10, 10], plain=[0, 10])

# ---- E5: per-phonebook medians by k (lr 0.001) ----------------------------------------------------------------------------
e5 = rep["e5"]
PBS, INITS, KS = (2, 4, 7, 8, 9, 12), (42, 123, 999), (1, 2, 3, 4, 5, 9)


def pbmed(pb, k, field):
    return statistics.median([e5[(pb, i, 0.001, k)][field] for i in INITS])


CD["e5"] = dict(ks=list(KS), pbs=list(PBS),
                updates={str(pb): [pbmed(pb, k, "stable_joint") for k in KS] for pb in PBS},
                dip={str(pb): [pbmed(pb, k, "min_a") for k in KS] for pb in PBS},
                med_updates=[statistics.median([pbmed(pb, k, "stable_joint") for pb in PBS]) for k in KS],
                med_dip=[statistics.median([pbmed(pb, k, "min_a") for pb in PBS]) for k in KS])
assert CD["e5"]["med_updates"] == [V2["E5_median_stable_joint"][str(k)] for k in KS]

json.dump(CD, open(os.path.join(HERE, "chartdata.json"), "w", encoding="utf-8"), separators=(",", ":"))

# =====================================================================================================================
# facts (every number the page prints)
# =====================================================================================================================
SRC_E4 = "phonebook/results/e4_cells.csv, e4_capacity.json"
SRC_E6 = "phonebook/results/e6_cells.csv, e6_extension.json, fig_e6_curves.csv"
SRC_E7 = "phonebook/results/e7w_cells.csv, e7s_cells.csv, e7w_extension.json, e7s_extension.json, fig_e7_curves.csv"
RAWCAP = "recomputed from the raw per-epoch logs (phonebook/experiments/week_2026-10-31 and week_2026-11-13, metrics.csv)"
RAWREP = "recomputed from the raw per-update logs (phonebook/experiments/week_2026-10-07 and week_2026-10-31, metrics.csv)"

E6, E7W, E7S, E4 = V1["E6"], V1["E7W"], V1["E7S"], V1["E4"]


def ps(block, d, field, seeds=(1, 2, 3)):
    return [block[str(d)]["per_seed"][str(s)][field] for s in seeds]


# ---- counts ----------------------------------------------------------------------------------------------------------------
fact("bits_entry", f"{V1['bits_per_entry']:.3f}", "Bits in one phone number", "phonebook/create_phonebook.py; defense sheet C01",
     "log2(800 x 800 x 10,000) = 32.575 bits")
fact("n_cap_runs", V1["runs_total"], "Capacity runs recomputed from raw logs", "phonebook/experiments/week_2026-10-31 and week_2026-11-13",
     "E4 96 + E6 12 + E7 18 runs, all read from metrics.csv")
fact("ctrl_max", V1["control_max_recall_over_all_runs"], "Most control entries ever recalled in any capacity run", SRC_E4 + ", " + SRC_E7,
     RAWCAP + ": the 20-entry control book scored 0 in every one of 126 runs")
fact("ctrl_n", 20, "Entries in the control book", "phonebook/inputs/capacity_seed1_control.txt", "count of lines")
fact("e4_runs", 96, "E4 runs", SRC_E4, RAWCAP)
fact("e6_runs", 12, "E6 runs (widths 8, 16, 32, 64 x 3 seeds)", SRC_E6, RAWCAP)
fact("e7_runs", 18, "E7 runs (2 arms x 3 widths x 3 seeds)", SRC_E7, RAWCAP)
fact("e6_wide_runs", 9, "E6 runs at widths 16, 32, 64", SRC_E6, RAWCAP)
fact("e7_arm_runs", 9, "Runs per E7 arm", SRC_E7, RAWCAP)
fact("strict_n", len(V1["strict_generation_final"]), "Runs whose strict generation was recounted", "phonebook/experiments/*/**/d*.evaluation.json",
     "greedy generation count equals the logged recall at epoch 4000 and the teacher-forced count in all 30 E6/E7 runs; control generated 0 of 20 in all")
fact("prefix_e6_e4", V1["prefix_E6_equals_E4_first_1000_epochs_runs"], "E6 runs whose first 1000 epochs equal E4's", SRC_E6, RAWCAP + "; every logged recall count equal")
fact("prefix_s_e6", V1["prefix_E7S_equals_E6_first_2000_epochs_runs"], "Arm S runs whose first 2000 epochs equal E6's", SRC_E7, RAWCAP + "; every logged recall count equal")
fact("upd_epoch_640", 10, "Updates per epoch at 640 entries", "defense sheet C45; batch size 64", "640 entries / batch 64 = 10")
fact("upd_640_4000", comma(40000), "Updates in 4000 epochs at 640 entries", "defense sheet C45", "10 per epoch x 4000 epochs")
fact("lr", "0.001", "Base learning rate of every capacity run", "each run's protocol.json (126 runs)", "read from the protocol.json of every capacity run; no mismatch")
fact("wd_default", "0.1", "AdamW weight decay in E4, E6 and arm S", "each run's protocol.json (126 runs); train.py default", "read from the protocol.json of the 96 E4, 12 E6 and 9 arm S runs; no mismatch")
fact("step_shrink", "0.0001", "Per-step shrink of every weight at lr 0.001 and weight decay 0.1", "AdamW's decoupled decay (weights are multiplied by 1 - lr x weight decay each step)", "learning rate x weight decay = 0.001 x 0.1")
fact("step_shrink_s", "0.00001", "Per-step shrink in arm S after epoch 2000", "completion_core/schedule.py + each arm S protocol.json", "0.0001 x 0.1 = 0.00001 (learning rate cut to a tenth, weight decay unchanged)")

# ---- E4 ----------------------------------------------------------------------------------------------------------------------
for d in (8, 16, 32, 64):
    e = E4[str(d)]
    fact(f"cap{d}", e["cap_by_budget"]["1000"], f"E4 capacity at 1000 epochs, width {d} (entries)", SRC_E4, RAWCAP + "; largest rung with 2 of 3 seeds perfect, all smaller rungs passing")
    fact(f"params{d}", comma(e["params_median"]), f"Parameters at the width-{d} capacity rung (median over seeds)", SRC_E4, RAWCAP)
    fact(f"bpp{d}", f"{e['bits_per_param']:.3f}", f"Bits per parameter at the width-{d} E4 capacity", SRC_E4, f"{e['cap_by_budget']['1000']} x 32.575 / {comma(e['params_median'])}")
    f10 = e["first_perfect_10_entries"]
    fact(f"fp10_{d}", rng(min(f10), max(f10)), f"First epoch at which all 10 entries are recalled, width {d} (range over 3 seeds)", SRC_E4, RAWCAP)
    for b in (100, 300, 500, 1000):
        v = e["cap_by_budget"][str(b)]
        fact(f"cap{d}_{b}", "none" if v is None else v, f"E4 capacity at {b} epochs, width {d}", SRC_E4, RAWCAP)
fact("e4_top_rung", "905", "Largest rung on the width-64 ladder", SRC_E4, "rungs 10, 20, 40, 80, 160, 226, 320, 453, 640, 905")
fact("e4_boundary_moving", sum(1 for d in (8, 16, 32, 64) if E4[str(d)]["boundary"] == "moving"), "Widths (of 4) whose E4 boundary was still moving", SRC_E4,
     "capacity at 500 epochs differs from capacity at 1000")
fact("bpp_lo", f"{min(E4[str(d)]['bits_per_param'] for d in (8, 16, 32, 64)):.2f}", "Lowest E4 bits per parameter", SRC_E4, "min over widths")
fact("bpp_hi", f"{max(E4[str(d)]['bits_per_param'] for d in (8, 16, 32, 64)):.2f}", "Highest E4 bits per parameter", SRC_E4, "max over widths")

# ---- E6 ----------------------------------------------------------------------------------------------------------------------
for d in (8, 16, 32, 64):
    fact(f"n{d}", RUNG[d], f"Entries in the E6/E7 rung at width {d}", SRC_E6, "first rung that failed in E4 at width " + str(d))
    blk = E6[str(d)]
    fact(f"e6_first_{d}", lst([("never" if x is None else x) for x in ps(E6, d, "first_perfect")], " / "), f"E6 first epoch at 100%, width {d}, seeds 1/2/3", SRC_E6, RAWCAP)
    fact(f"e6_end_{d}", lst(ps(E6, d, "rec_at_4000"), " / "), f"E6 entries recalled at epoch 4000, width {d}, seeds 1/2/3", SRC_E6, RAWCAP)
    fact(f"e6_pass_{d}", "yes" if blk["passes_at_4000"] else "no", f"E6 rung passes by epoch 4000, width {d}", SRC_E6, RAWCAP + "; 2 of 3 seeds reach 100% on some logged epoch")
    fact(f"e6_passbud_{d}", blk["first_passing_budget"] if blk["first_passing_budget"] else "none", f"E6 first passing budget, width {d}", SRC_E6, RAWCAP)
fact("e6_best_d64", lst(ps(E6, 64, "best"), " / "), "E6 width 64: best recall at any logged epoch, seeds 1/2/3", SRC_E6, RAWCAP)
fact("e6_best_d64_rng", rng(min(ps(E6, 64, "best")), max(ps(E6, 64, "best"))), "E6 width 64: range of best recall", SRC_E6, RAWCAP)
fact("e6_best_d64_dash", rng(min(ps(E6, 64, "best")), max(ps(E6, 64, "best")), "\u2013"), "E6 width 64: range of best recall (tile)", SRC_E6, RAWCAP)
fact("e6_mean_a_64", f"{E6['64']['mean_1001_2000']:.4f}", "E6 width 64: mean share recalled, epochs 1001-2000", SRC_E6, RAWCAP + "; mean over 3 seeds x 100 logged epochs")
fact("e6_mean_b_64", f"{E6['64']['mean_3001_4000']:.4f}", "E6 width 64: mean share recalled, epochs 3001-4000", SRC_E6, RAWCAP)
fact("e6_mean_b_64_pct", f"{E6['64']['mean_3001_4000']*100:.1f}", "E6 width 64: mean percent recalled, epochs 3001-4000", SRC_E6, RAWCAP)
fact("e6_gain_64_pts", f"{E6['64']['gain']*100:.1f}", "E6 width 64: rise in percentage points between those windows", SRC_E6, "difference of the two means x 100")
lo100 = min(x for d in (16, 32) for x in ps(E6, d, "logged_at_100") if x > 0)
hi100 = max(x for d in (16, 32) for x in ps(E6, d, "logged_at_100"))
fact("e6_iso_lo", lo100, "E6 widths 16/32: fewest logged epochs at 100% (of 400) among seeds that reach it", SRC_E6, RAWCAP)
fact("e6_iso_hi", hi100, "E6 widths 16/32: most logged epochs at 100% (of 400)", SRC_E6, RAWCAP)
fact("e6_end16", lst(ps(E6, 16, "rec_at_4000"), ", "), "E6 width 16 recall at epoch 4000, seeds 1/2/3 (of 160)", SRC_E6, RAWCAP)
fact("e6_end32", lst(ps(E6, 32, "rec_at_4000"), ", "), "E6 width 32 recall at epoch 4000, seeds 1/2/3 (of 320)", SRC_E6, RAWCAP)
fact("e6_end64", lst(ps(E6, 64, "rec_at_4000"), ", "), "E6 width 64 recall at epoch 4000, seeds 1/2/3 (of 640)", SRC_E6, RAWCAP)
fact("e6_end16_rng", rng(min(ps(E6, 16, "rec_at_4000")), max(ps(E6, 16, "rec_at_4000")), " to "), "E6 width 16 recall at epoch 4000 (range)", SRC_E6, RAWCAP)
fact("e6_end32_rng", rng(min(ps(E6, 32, "rec_at_4000")), max(ps(E6, 32, "rec_at_4000")), " to "), "E6 width 32 recall at epoch 4000 (range)", SRC_E6, RAWCAP)
fact("e6_end100_wide", sum(E6[str(d)]["at_100_at_epoch_4000"] for d in (16, 32, 64)), "E6 runs (widths 16, 32, 64) at 100% at epoch 4000", SRC_E6, RAWCAP)
fact("e6_hold_wide", sum(E6[str(d)]["holds"] for d in (16, 32, 64)), "E6 runs (widths 16, 32, 64) that hold 100%", SRC_E6, RAWCAP + "; hold = at least 50 of the last 100 logged epochs at 100%")
fact("e6_hold8", E6["8"]["holds"], "E6 width-8 runs that hold 100%", SRC_E6, RAWCAP)
fact("e6_closest32", "319 of 320 at epoch 740", "E6 width 32 seed 3: closest to 100%", SRC_E6, RAWCAP)
loss64 = ps(E6, 64, "loss_4000")
fact("e6_loss64", rng(f"{min(loss64):.4f}", f"{max(loss64):.4f}"), "E6 width 64: training loss at epoch 4000 (range over seeds)", SRC_E6 + "; metrics.csv", RAWCAP + "; Train Loss column, 4 decimals as logged")

# ---- E7 ----------------------------------------------------------------------------------------------------------------------
for arm, blk, nm in (("w", E7W, "arm W"), ("s", E7S, "arm S")):
    for d in (16, 32, 64):
        fact(f"e7{arm}_first_{d}", lst(ps(blk, d, "first_perfect"), " / "), f"E7 {nm} first epoch at 100%, width {d}, seeds 1/2/3", SRC_E7, RAWCAP)
        fact(f"e7{arm}_late_{d}", lst(ps(blk, d, "late100"), " / "), f"E7 {nm} logged epochs at 100% among the last 100, width {d}, seeds 1/2/3", SRC_E7, RAWCAP)
        fact(f"e7{arm}_passbud_{d}", blk[str(d)]["first_passing_budget"], f"E7 {nm} first passing budget, width {d}", SRC_E7, RAWCAP)
    fact(f"e7{arm}_end100", sum(blk[str(d)]["at_100_at_epoch_4000"] for d in (16, 32, 64)), f"E7 {nm} runs at 100% at epoch 4000", SRC_E7, RAWCAP)
    fact(f"e7{arm}_hold", sum(blk[str(d)]["holds"] for d in (16, 32, 64)), f"E7 {nm} runs that hold 100%", SRC_E7, RAWCAP + "; at least 50 of the last 100 logged epochs at 100%")
fact("e7_end100", V1["E7W"]["16"]["at_100_at_epoch_4000"] + 0 + sum(E7W[str(d)]["at_100_at_epoch_4000"] for d in (32, 64)) + sum(E7S[str(d)]["at_100_at_epoch_4000"] for d in (16, 32, 64)),
     "E7 runs (both arms) at 100% at epoch 4000", SRC_E7, RAWCAP)
fact("e7_hold", sum(E7W[str(d)]["holds"] for d in (16, 32, 64)) + sum(E7S[str(d)]["holds"] for d in (16, 32, 64)), "E7 runs (both arms) that hold 100%", SRC_E7, RAWCAP)
fact("e7w_d64_first_max", max(ps(E7W, 64, "first_perfect")), "E7 arm W width 64: latest first epoch at 100% over the 3 seeds", SRC_E7, RAWCAP)
fact("e7w_d64_first_min", min(ps(E7W, 64, "first_perfect")), "E7 arm W width 64: earliest first epoch at 100%", SRC_E7, RAWCAP)
fact("e7s_at2010", sum(1 for blk in (E7S,) for d in (16, 32, 64) for x in ps(blk, d, "first_perfect") if x == 2010), "E7 arm S runs that first reach 100% at epoch 2010", SRC_E7, RAWCAP)
fact("e7s_d64_first", 2010, "E7 arm S width 64: first epoch at 100% in all 3 seeds", SRC_E7, RAWCAP)
assert ps(E7S, 64, "first_perfect") == [2010, 2010, 2010]
fact("e7_d64_end", "640", "Entries recalled at epoch 4000 by every E7 width-64 run", SRC_E7, RAWCAP)
loss_w = ps(E7W, 64, "loss_4000")
loss_s = ps(E7S, 64, "loss_4000")
fact("e7w_loss64", rng(f"{min(loss_w):.4f}", f"{max(loss_w):.4f}"), "E7 arm W width 64: training loss at epoch 4000 (range)", SRC_E7 + "; metrics.csv", RAWCAP + "; Train Loss column")
fact("e7s_loss64", rng(f"{min(loss_s):.4f}", f"{max(loss_s):.4f}"), "E7 arm S width 64: training loss at epoch 4000 (range)", SRC_E7 + "; metrics.csv", RAWCAP + "; Train Loss column")
lw2 = ps(E7S, 64, "loss_2000")
fact("e7s_loss64_2000", rng(f"{min(lw2):.4f}", f"{max(lw2):.4f}"), "E7 arm S width 64: training loss at epoch 2000, just before the step-down (range)", SRC_E7 + "; metrics.csv", RAWCAP + "; Train Loss column")
# dips
dp = E7W["64"]["per_seed"]
assert dp["1"]["dips"] == [dict(start=3700, end=3740, min=390)] and dp["2"]["dips"] == [dict(start=3900, end=3990, min=25)]
fact("dip1_min", 390, "E7 arm W width 64 seed 1: lowest recall during its dip (of 640)", SRC_E7, RAWCAP)
fact("dip1_span", "3700 to 3740", "E7 arm W width 64 seed 1: epochs of the dip", SRC_E7, RAWCAP)
fact("dip2_min", 25, "E7 arm W width 64 seed 2: lowest recall during its dip (of 640)", SRC_E7, RAWCAP)
fact("dip2_span", "3900 to 3990", "E7 arm W width 64 seed 2: epochs of the dip", SRC_E7, RAWCAP)
fact("dip_settled_gt", 2000, "Epochs both width-64 arm W runs had been at 100% before their dip (at least)",
     SRC_E7, f"first dip epoch minus settled_from: {3700 - dp['1']['settled_from']} and {3900 - dp['2']['settled_from']} epochs")
assert 3700 - dp["1"]["settled_from"] > 2000 and 3900 - dp["2"]["settled_from"] > 2000
fact("w16s1_late", E7W["16"]["per_seed"]["1"]["late100"], "E7 arm W width 16 seed 1: logged epochs at 100% among the last 100", SRC_E7, RAWCAP)
fact("w_mean_a_64", f"{E7W['64']['mean_1001_2000']:.4f}", "E7 arm W width 64: mean share recalled, epochs 1001-2000", SRC_E7, RAWCAP)
fact("w_mean_b_64", f"{E7W['64']['mean_3001_4000']:.4f}", "E7 arm W width 64: mean share recalled, epochs 3001-4000", SRC_E7, RAWCAP)
fact("w_hold16", E7W["16"]["holds"], "E7 arm W width 16: seeds (of 3) that hold 100%", SRC_E7, RAWCAP)
fact("w_hold32", E7W["32"]["holds"], "E7 arm W width 32: seeds that hold 100%", SRC_E7, RAWCAP)
fact("w_hold64", E7W["64"]["holds"], "E7 arm W width 64: seeds that hold 100%", SRC_E7, RAWCAP)
fact("bpp64_e7", "0.188", "Bits per parameter at width 64 after E7 (lower bound)", SRC_E7, f"640 x 32.575 / {comma(V1['E7W']['64']['per_seed']['1']['params'])} (median params 110,656) = {640*V1['bits_per_entry']/110656:.3f}")
assert abs(640 * V1["bits_per_entry"] / 110656 - 0.188) < 0.0006

# ---- scores (derived by the repo's scoring scripts, read here, not recomputed) -----------------------------------------------
def load_json(p):
    return json.load(open(os.path.join(RES, p), encoding="utf-8"))


SC = {nm: load_json(f) for nm, f in (("e7", "e7_scores.json"), ("e4", "e4_prediction_scores.json"),
                                      ("e6", "e6_prediction_scores.json"), ("e5", "e5_prediction_scores.json"))}


def tally(lst):
    hits = sum(1 for x in lst if x["result"].startswith("HIT"))
    exact = sum(1 for x in lst if x["result"] == "HIT (exact)")
    miss = sum(1 for x in lst if x["result"] == "MISS")
    return hits, exact, miss


SCF = "phonebook/results/e7_scores.json, e4_prediction_scores.json, e6_prediction_scores.json, e5_prediction_scores.json"
for nm in ("e7", "e4", "e6", "e5"):
    h, ex, ms = tally(SC[nm])
    fact(f"{nm}_pred_hit", h, f"{nm.upper()}: pre-registered predictions that hit", f"phonebook/results/{ {'e7':'e7_scores','e4':'e4_prediction_scores','e6':'e6_prediction_scores','e5':'e5_prediction_scores'}[nm] }.json",
         "count of result = HIT or HIT (exact) (the repo's own mechanical scorer output; read, not recomputed)")
    fact(f"{nm}_pred_n", h + ms, f"{nm.upper()}: pre-registered predictions scored", f"phonebook/results/{ {'e7':'e7_scores','e4':'e4_prediction_scores','e6':'e6_prediction_scores','e5':'e5_prediction_scores'}[nm] }.json",
         "hits + misses (trend lines, checks, tripwires and the story line are reported, not scored)")
    fact(f"{nm}_pred_exact", ex, f"{nm.upper()}: predictions that hit exactly", f"phonebook/results/{ {'e7':'e7_scores','e4':'e4_prediction_scores','e6':'e6_prediction_scores','e5':'e5_prediction_scores'}[nm] }.json", "count of result = HIT (exact)")
    fact(f"{nm}_pred_miss", ms, f"{nm.upper()}: predictions that missed", f"phonebook/results/{ {'e7':'e7_scores','e4':'e4_prediction_scores','e6':'e6_prediction_scores','e5':'e5_prediction_scores'}[nm] }.json", "count of result = MISS")
assert [tally(SC[n]) for n in ("e7", "e4", "e6", "e5")] == [(41, 25, 3), (23, 13, 0), (17, 8, 0), (13, 4, 2)], [tally(SC[n]) for n in ("e7", "e4", "e6", "e5")]
tw = [x for x in SC["e7"] if x["result"].startswith("TRIPWIRE")]
fact("e7_tw_n", len(tw), "E7: pre-registered tripwires", "phonebook/results/e7_scores.json", "count of entries with result TRIPWIRE FIRED or TRIPWIRE NOT FIRED")
fact("e7_tw_fired", sum(1 for x in tw if x["result"] == "TRIPWIRE FIRED"), "E7: tripwires that fired", "phonebook/results/e7_scores.json", "count of result = TRIPWIRE FIRED (w_d64_passes, both_large)")
assert {x["what"] for x in tw if x["result"] == "TRIPWIRE FIRED"} == {"w_d64_passes", "both_large"}
fact("e7_pred_hit_ratio", f"{41} of {44}", "E7 predictions hit", "phonebook/results/e7_scores.json", "41 hits of 44 scored")
# the hits that carry the pass / hold / first-budget / ends-at-100 questions
fact("e7_pred_seed_lines_hit", "24 of 24", "E7: the 24 scored lines on seeds perfect, passing, first budget and ending at 100% all hit", "phonebook/results/e7_scores.json",
     "all lines whose 'what' starts with seeds perfect / passes / first passing budget / seeds at 100 percent at epoch 4000 are HIT; recomputed below")
_cat = [x for x in SC["e7"] if x["q"] in ("Q1", "Q2", "Q3", "Q5")]
assert len(_cat) == 24 and all(x["result"].startswith("HIT") for x in _cat)
assert sorted(x["what"] for x in SC["e7"] if x["result"] == "MISS") == sorted([
    "seeds that hold 100 percent, arm W, d=16", "d=64 arm W mean accuracy, epochs 3001-4000", "d=16: arm with more holding seeds"])
assert sum(1 for x in SC["e7"] if x["q"] in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9")) == 44

# ---- E1 / E2 ---------------------------------------------------------------------------------------------------------------
def span(lst_):
    return rng(min(lst_), max(lst_))


R1 = {lab: {sc: (e12[lab][(sc, "plain")], e12[lab][(sc, "replay_a1b1")]) for sc in sorted({k[0] for k in e12[lab]})} for lab in ("E1", "E2")}
for lab in ("E1", "E2"):
    lw = lab.lower()
    rps = [R1[lab][sc][1] for sc in R1[lab]]
    pls = [R1[lab][sc][0] for sc in R1[lab]]
    fact(f"{lw}_replay_joint", span([x["first_joint"] for x in rps]), f"{lab}: update at which both books are first recalled together (replay), range over 3 scenarios", f"phonebook/results/{lw}_endpoints.csv", RAWREP)
    fact(f"{lw}_replay_dip", span([x["min_a"] for x in rps]), f"{lab}: fewest entries of A recalled during replay (range over 3 scenarios)", f"phonebook/results/{lw}_endpoints.csv", RAWREP)
    fact(f"{lw}_plain_b", span([x["first_b"] for x in pls]), f"{lab}: update at which plain fine-tuning first recalls all of B (range)", f"phonebook/results/{lw}_endpoints.csv", RAWREP)
    fact(f"{lw}_plain_a0", span([x["ep_min_a"] for x in pls]), f"{lab}: update by which plain fine-tuning has lost all of A (range)", f"phonebook/results/{lw}_endpoints.csv", RAWREP)
    assert all(x["A100"] == 10 and x["B100"] == 10 and x["A300"] == 10 and x["B300"] == 10 for x in rps)
    assert all(x["A100"] == 0 and x["B100"] == 10 and x["A300"] == 0 and x["B300"] == 10 for x in pls)
    assert all(x["min_a"] == 0 for x in pls)
fact("e12_scen", 6, "Scenarios in which replay recalled 10 of 10 of both books at 100 and 300 updates (E1 3 + E2 3)", "phonebook/results/e1_endpoints.csv, e2_endpoints.csv", RAWREP)
fact("e1_seed42_plain_b", CD["e1_marks"]["plain_first_b"], "Chart scenario (E1, checkpoint seed 42): update at which plain fine-tuning first recalls all of B", "phonebook/experiments/week_2026-10-07/e1_matched_lr/d0_seed42/plain/metrics.csv", RAWREP)
fact("e1_seed42_plain_a0", CD["e1_marks"]["plain_min_a_at"], "Chart scenario: update by which plain fine-tuning has lost all of A", "same", RAWREP)
fact("e1_seed42_replay_joint", CD["e1_marks"]["replay_first_joint"], "Chart scenario: update at which replay first has both books at 10 of 10", "phonebook/experiments/week_2026-10-07/e1_matched_lr/d0_seed42/replay_a1b1/metrics.csv", RAWREP)
fact("e1_seed42_replay_dip", CD["e1_marks"]["replay_min_a"], "Chart scenario: fewest entries of A recalled during replay", "same", RAWREP)
fact("e1_seed42_replay_dip_at", CD["e1_marks"]["replay_min_a_at"], "Chart scenario: update at which replay's A dips lowest", "same", RAWREP)

# L2-SP trade-off
T = V2["L2SP_tradeoff"]
fact("l2_readouts", T["readouts"], "L2-SP (run, budget) readouts in E1, E1b, E2", "phonebook/results/e1_endpoints.csv, e1b_endpoints.csv, e2_endpoints.csv", RAWREP + "; E1 54 + E2 54 + E1b 72")
fact("l2_a8", T["A8_count"], "L2-SP readouts that kept at least 8 of A's 10 entries", "same", RAWREP)
fact("l2_b8", T["B8_count"], "L2-SP readouts that learned at least 8 of B's 10 entries", "same", RAWREP)
fact("l2_b8_maxA", T["B8_max_A"], "Most entries of A kept by any L2-SP readout that learned at least 8 of B", "same", RAWREP)
fact("l2_both5", T["both_ge5"], "L2-SP readouts with at least 5 of A and at least 5 of B", "same", RAWREP)
best_sum = V2["E1"]["best_l2sp_sum"]
fact("l2_best_sum_hi", max(max(V2["E1"]["best_l2sp_sum"].values()), max(V2["E2"]["best_l2sp_sum"].values())), "Best L2-SP A+B total at 100 or 300 updates in any E1/E2 scenario (replay: 20)", "phonebook/results/e1_endpoints.csv, e2_endpoints.csv", RAWREP)

# ---- E3 / E5 -------------------------------------------------------------------------------------------------------------------
E5M = V2["E5_median_stable_joint"]
fact("e5_med", lst([f"{E5M[str(k)]:.1f}" for k in KS]), "E5 median updates to stable joint recall, k = 1, 2, 3, 4, 5, 9 (lr 0.001)", "phonebook/results/e5_cells.csv", RAWREP + "; median of 3 inits per phonebook, then median over 6 phonebooks")
for k in KS:
    fact(f"e5_med_{k}", f"{E5M[str(k)]:.1f}", f"E5 median updates to stable joint recall at k = {k}", "phonebook/results/e5_cells.csv", RAWREP)
for k in (2, 3, 4, 5, 9):
    fact(f"e5_faster_{k}", V2["E5_faster_phonebooks"][str(k)], f"E5: phonebooks (of 6) where k = {k} is faster than k = 1", "phonebook/results/e5_cells.csv", RAWREP)
    g = V2["E5_median_gain"][str(k)]
    fact(f"e5_gain_{k}", f"{g:+.1f}".replace("-", "\u2212") if g < 0 else f"{g:.1f}", f"E5: median updates saved by k = {k} against k = 1 (negative = slower)", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_gain9_abs", f"{abs(V2['E5_median_gain']['9']):.1f}", "E5: median extra updates at k = 9 against k = 1", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_k9_slower", 6 - V2["E5_faster_phonebooks"]["9"], "E5: phonebooks (of 6) where k = 9 is slower than k = 1", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_dip", lst([f"{V2['E5_dip'][str(k)]:.1f}" for k in KS]), "E5 median fewest entries of A recalled (the dip), k = 1, 2, 3, 4, 5, 9", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_dip_1", f"{V2['E5_dip']['1']:.1f}", "E5 dip at k = 1", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_dip_9", f"{V2['E5_dip']['9']:.1f}", "E5 dip at k = 9", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_seq", lst([comma(int(V2['E5_sequences'][str(k)])) for k in KS]), "E5 sequences processed to stable joint recall, k = 1, 2, 3, 4, 5, 9", "phonebook/results/e5_cells.csv", RAWREP + "; median updates x (10 + 10k)")
fact("e5_seq_1", comma(int(V2["E5_sequences"]["1"])), "E5 sequences processed at k = 1", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_seq_2", comma(int(V2["E5_sequences"]["2"])), "E5 sequences processed at k = 2", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_k2_gains", lst([str(int(g)).replace("-", "\u2212") for g in [CD['e5']['updates'][str(pb)][0] - CD['e5']['updates'][str(pb)][1] for pb in PBS]]),
     "E5: updates saved by k = 2 in each phonebook (2, 4, 7, 8, 9, 12)", "phonebook/results/e5_cells.csv", RAWREP)
for k in (2, 3, 9):
    r = V2[f"E5_single_runs_k{k}"]
    fact(f"e5_single_k{k}", f"{r['faster']} faster, {r['tied']} tied, {r['slower']} slower", f"E5 single runs (18 pairs): k = {k} against k = 1", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_single_k2_faster", V2["E5_single_runs_k2"]["faster"], "E5 single runs where k = 2 is faster than k = 1 (of 18)", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_plain_a0", V2["E5_plain"]["A0"], "E5 plain fine-tuning runs (of 18) that end with A at 0 of 10", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_plain_joint", V2["E5_plain"]["joint"], "E5 plain fine-tuning runs that ever reach joint recall", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_noise", V2["E5_noise"]["max_spread"], "E5 largest spread of stable_joint among runs that differ only in the shuffle seed", "phonebook/results/e5_cells.csv", RAWREP + "; 6 configurations x 6 shuffle seeds")
fact("e5_noise_cfg", V2["E5_noise"]["configurations"], "E5 noise-arm configurations", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_phonebooks", 6, "Independent phonebooks in E5", "phonebook/results/e5_cells.csv", "phonebooks 2, 4, 7, 8, 9, 12")
fact("e5_binom", "7/64 = 0.109", "Chance of at least 5 faster phonebooks out of 6 if there were no effect (fair coin)", "arithmetic", "(C(6,5) + C(6,6)) / 2^6 = 7/64")
fact("e5_main_runs", 270, "E5 main runs", "phonebook/results/e5_cells.csv", RAWREP)
E3M = V2["E3_medians"]
fact("e3_runs", 60, "E3 runs (3 checkpoints x 5 values of k x 4 learning rates)", "phonebook/results/e3_cells.csv", RAWREP)
fact("e3_med_lr001", lst([int(x) for x in E3M["0.001"]]), "E3 median updates to stable joint recall at lr 0.001, k = 1, 2, 3, 5, 9", "phonebook/results/e3_cells.csv", RAWREP)
fact("e5_lr_k1", lst([f"{statistics.median([pbmed(pb, 1, 'stable_joint') for pb in PBS]):.1f}"] ), "E5 k = 1 median at lr 0.001", "phonebook/results/e5_cells.csv", RAWREP)
for lr, key in ((0.003, "e5_lr_k1_003"), (0.001, "e5_lr_k1_001"), (0.0003, "e5_lr_k1_0003")):
    v = statistics.median([statistics.median([e5[(pb, i, lr, 1)]["stable_joint"] for i in INITS]) for pb in PBS])
    fact(key, f"{v:.1f}", f"E5 median updates to stable joint recall at k = 1, lr {lr}", "phonebook/results/e5_cells.csv", RAWREP)

# ---- September and October pilots -------------------------------------------------------------------------------------------------
P1 = pil["part1"]
fact("sep_lr1e4_exact", int(round(P1["out_lr_0.0001"]["val_seq"] * 10)), "September: entries of A kept exactly (of 10) after adapting to B at lr 0.0001 for 100 epochs", "phonebook/sweep_lr/out_lr_0.0001/metrics.csv", "final-epoch Val Seq Acc x 10")
fact("sep_lr1e4_tok", f"{P1['out_lr_0.0001']['val_tok']*100:.2f}", "September: token accuracy on A at lr 0.0001, 100 epochs (percent)", "phonebook/sweep_lr/out_lr_0.0001/metrics.csv", "final-epoch Val Token Acc")
fact("sep_lr3e4_exact", int(round(P1["out_lr_0.0003"]["val_seq"] * 10)), "September: entries of A kept exactly at lr 0.0003, 100 epochs", "phonebook/sweep_lr/out_lr_0.0003/metrics.csv", "final-epoch Val Seq Acc x 10")
fact("sep_hi_lr_exact", max(int(round(P1[k]["val_seq"] * 10)) for k in ("out_lr_0.0003", "out_lr_0.001", "out_lr_0.003", "out_lr_0.01")), "September: most entries of A kept at any learning rate of 0.0003 or higher (100 epochs)", "phonebook/sweep_lr/out_lr_*/metrics.csv", "max over the four runs")
sm = V3_sm = pil["V"]["L2SP_smallest_lambda_full_retention"]
fact("sep_l2_lams", f"{sm['seed42']:g} / {sm['seed123']:g} / {sm['seed999']:g}", "September: smallest tested L2-SP strength keeping all 10 of A, for Phase-A checkpoints seed 42 / 123 / 999", "phonebook/sweep_lr/seeded/*/metrics.csv", "first lambda on each tested grid with final Val Seq Acc = 100%")
PL = pil["pilot"]
fact("pil_l2_B", f"{PL['run_2026-10-04/historical_l2sp_lambda2']['B']} of 10", "Sept 30 week: entries of B recalled exactly by L2-SP (lambda 2, seed 42)", "phonebook/experiments/week_2026-09-30/run_2026-10-04/summary.csv", "strict generation count from historical_l2sp_lambda2.evaluation.json")
fact("pil_l2_tok", f"{PL['run_2026-10-04/historical_l2sp_lambda2']['B_tok']*100:.2f}", "Sept 30 week: B token accuracy of L2-SP lambda 2 (percent)", "same", "token_correct / token_total in the evaluation file")
fact("pil_k1_B", f"{PL['run_2026-10-04/historical_replay_k1']['B']} of 10", "Sept 30 week: entries of B recalled exactly by replay k = 1 (the September run)", "same", "strict generation count")
fact("pil_k1_tok", f"{PL['run_2026-10-04/historical_replay_k1']['B_tok']*100:.2f}", "Sept 30 week: B token accuracy of replay k = 1 (percent)", "same", "token_correct / token_total")
fact("pil_lr1e4_100", "0 / 1 / 0", "Replay at lr 0.0001, 100 updates: entries of B recalled exactly, Phase-A checkpoints seed 42 / 123 / 999",
     "phonebook/experiments/week_2026-09-30/*/summary.csv",
     f"strict generation counts {PL['run_2026-10-04/replay_lr0.0001_ep100']['B']} / {PL['replication_phaseA_seed123/replay_lr0.0001_ep100']['B']} / {PL['replication_phaseA_seed999/replay_lr0.0001_ep100']['B']}")
assert (PL["run_2026-10-04/replay_lr0.0001_ep100"]["B"], PL["replication_phaseA_seed123/replay_lr0.0001_ep100"]["B"], PL["replication_phaseA_seed999/replay_lr0.0001_ep100"]["B"]) == (0, 1, 0)
fact("pil_lr1e3_100", "10 / 10 / 10", "Replay at lr 0.001, 100 updates: entries of B recalled exactly, checkpoints seed 42 / 123 / 999", "phonebook/experiments/week_2026-09-30/*/summary.csv", "strict generation counts")
assert all(PL[k]["B"] == 10 and PL[k]["A"] == 10 for k in ("run_2026-10-04/replay_lr0.001_ep100", "replication_phaseA_seed123/replay_lr0.001_ep100", "replication_phaseA_seed999/replay_lr0.001_ep100"))
fact("pil_lr1e4_500", f"{PL['run_2026-10-04/replay_lr0.0001_ep500']['A']} and {PL['run_2026-10-04/replay_lr0.0001_ep500']['B']} of 10", "Replay at lr 0.0001, 500 updates (seed 42): entries of A and B recalled exactly", "phonebook/experiments/week_2026-09-30/run_2026-10-04/summary.csv", "strict generation counts")
fact("pil_joint", f"{PL['run_2026-10-04/joint_lr0.001_ep100']['A']} and {PL['run_2026-10-04/joint_lr0.001_ep100']['B']} of 10", "Fresh joint training from scratch (lr 0.001, 100 updates): entries of A and B recalled", "same", "strict generation counts")
PV = par["V"]
for c, nm in (("plain_b", "b_only"), ("partial_m1_seed1701", "m1"), ("partial_m2_seed1701", "m2"), ("partial_m5_seed1701", "m5"), ("full_replay", "full")):
    fact(f"par_{nm}_B", f"{PV[c]['B'][0]} of {PV[c]['B'][1]}", f"Partial-replay pilot ({nm}): entries of B recalled at 300 updates", "phonebook/experiments/partial_replay_development_v1/prepared/*/evaluation-0300.json", "strict generation counts")
    ur = PV[c]["A_unreplayed"]
    fact(f"par_{nm}_unrep", f"{ur[0]} of {ur[1]}" if ur and ur[1] else "n/a", f"Partial-replay pilot ({nm}): unreplayed entries of A recalled at 300 updates", "same", "strict generation counts")
    rpl = PV[c]["A_replayed"]
    fact(f"par_{nm}_rep", f"{rpl[0]} of {rpl[1]}" if rpl and rpl[1] else "n/a", f"Partial-replay pilot ({nm}): replayed entries of A recalled", "same", "strict generation counts")
    pr = PV[c]["A_probe"]
    fact(f"par_{nm}_probe", f"{pr[0]} of {pr[1]}", f"Partial-replay pilot ({nm}): fixed probe entries recalled", "same", "strict generation counts")

# ---- misc counts verified from the repo -------------------------------------------------------------------------------------------------
fact("audit_runs", 609, "Training runs audited (weeks of Oct 7, Nov 3, Nov 13)", "phonebook/RESULTS.md 'Checking this'; counted: 159 + 432 + 18 metrics.csv files", "counted metrics.csv files per week folder: 159 (Oct 7), 432 (Oct 31 folder, run the week of Nov 3), 18 (Nov 13); the audit statement itself is the repo's")
fact("sept_runs", 8, "Runs of the Sept 30 week", "phonebook/experiments/week_2026-09-30", "counted metrics.csv files")

# =====================================================================================================================
# additions: run settings read from every run's protocol.json, E3/E5 detail, capacity ratios, incidents
# =====================================================================================================================
from math import comb

CFG = json.load(open(os.path.join(HERE, "verified_config.json"), encoding="utf-8"))
assert not CFG["problems"] and {g: CFG["summary"][g]["runs"] for g in CFG["summary"]} == {"E4": 96, "E6": 12, "E7W": 9, "E7S": 9}
SRC_CFG = "each run's protocol.json under phonebook/experiments/week_2026-10-31 and week_2026-11-13"
HOW_CFG = "read from the protocol.json of every capacity run: 96 E4 + 12 E6 + 18 E7 = 126 runs, no mismatch"
fact("cfg_runs", 126, "Capacity runs whose training settings were read from their own protocol.json", SRC_CFG, HOW_CFG)
fact("layers", 2, "Transformer layers in every capacity run", SRC_CFG, HOW_CFG)
fact("heads", 2, "Attention heads in every capacity run", SRC_CFG, HOW_CFG)
fact("batch", 64, "Batch size of every capacity run", SRC_CFG, HOW_CFG)
fact("epochs_e4", 1000, "Epochs of every E4 run", SRC_CFG, HOW_CFG)
fact("epochs_e6", 4000, "Epochs of every E6 and E7 run", SRC_CFG, HOW_CFG)
fact("log_every", 10, "Epochs between logged recall counts (epochs 10, 20, ..., 4000: 400 logged epochs)", "metrics.csv of every E6/E7 run", "asserted: the logged epochs are exactly 10, 20, ..., 4000 in all 30 runs")
fact("n_logged", 400, "Logged epochs per E6/E7 run", "metrics.csv of every E6/E7 run", "4000 epochs / 10")
fact("cut_epoch", 2000, "Epoch after which arm S multiplies the learning rate by 0.1", SRC_CFG, "lr_schedule = step:2000:0.1 in all 9 arm S runs")
fact("cut_first_logged", 2010, "First logged epoch after the cut (epochs 1-2000 use the base rate)", "completion_core/schedule.py", "milestones counted strictly below the epoch")
fact("cut_factor", "0.1", "Factor applied to the learning rate in arm S after epoch 2000", SRC_CFG, "lr_schedule = step:2000:0.1")
fact("wd_w", "0.0", "AdamW weight decay in arm W", SRC_CFG, "per-run weight_decay = 0.0 in all 9 arm W runs; the optimizer-level default of 0.1 is overridden")
fact("clip", "1.0", "Gradient clip of every capacity run", SRC_CFG, HOW_CFG)
fact("params64_640", "110,592 to 110,656", "Parameters of the width-64 models at the 640-entry rung (E6 and E7, 3 book seeds)", "phonebook/results/e6_cells.csv, e7w_cells.csv; protocol.json",
     f"{ps(E6, 64, 'params')} identical in E6, arm W and arm S")
assert ps(E6, 64, "params") == ps(E7W, 64, "params") == ps(E7S, 64, "params") == [110656, 110656, 110592]
# bits per parameter lower bounds after E6 and E7 (entries x 32.575 / median parameters of that rung)
BITS = V1["bits_per_entry"]
for d in (8, 16, 32):
    med = statistics.median(ps(E6, d, "params"))
    v = RUNG[d] * BITS / med
    fact(f"bpp_lb{d}", f"{v:.3f}", f"Bits per parameter lower bound after E6, width {d}", SRC_E6, f"{RUNG[d]} x 32.575 / {comma(int(med))} (median parameters of the E6 runs)")
assert [FACTS[f"bpp_lb{d}"]["v"] for d in (8, 16, 32)] == ["0.213", "0.566", "0.339"], [FACTS[f"bpp_lb{d}"]["v"] for d in (8, 16, 32)]
assert abs(RUNG[64] * BITS / statistics.median(ps(E7W, 64, "params")) - 0.188) < 0.0006
# capacity growth ratios
cr1 = E4["32"]["cap_by_budget"]["1000"] / E4["16"]["cap_by_budget"]["1000"]
cr2 = E4["64"]["cap_by_budget"]["1000"] / E4["32"]["cap_by_budget"]["1000"]
pr1 = E4["32"]["params_median"] / E4["16"]["params_median"]
pr2 = E4["64"]["params_median"] / E4["32"]["params_median"]
fact("cap_ratio", f"{cr1:.2f} and {cr2:.2f}", "E4 capacity ratios when the width doubles (16 to 32, 32 to 64)", SRC_E4, "226/113 and 453/226")
fact("par_ratio", f"{pr1:.2f} and {pr2:.2f}", "E4 parameter ratios when the width doubles (16 to 32, 32 to 64)", SRC_E4, "30,720/9,216 and 110,656/30,720")
assert (f"{cr1:.2f}", f"{cr2:.2f}", f"{pr1:.2f}", f"{pr2:.2f}") == ("2.00", "2.00", "3.33", "3.60")
# E4 next-rung recall at epoch 1000, every width
for d in (8, 16, 32, 64):
    fact(f"e4_next{d}_n", E4[str(d)]["next_rung"], f"E4: first rung that failed at width {d} (entries)", SRC_E4, RAWCAP)
    fact(f"e4_next{d}_at1000", lst(E4[str(d)]["recall_at_1000_next_rung"], " / "), f"E4: entries recalled at epoch 1000 by that rung, width {d}, seeds 1/2/3", SRC_E4, RAWCAP)
assert [E4[str(d)]["next_rung"] for d in (8, 16, 32, 64)] == [20, 160, 320, 640]
pl = [x / E4[str(d)]["next_rung"] for d in (32, 64) for x in E4[str(d)]["recall_at_1000_next_rung"]]
fact("e4_plateau", f"{round(min(pl)*100)}% to {round(max(pl)*100)}%", "E4 widths 32 and 64: share of the next rung's entries recalled at epoch 1000 (range over 6 runs)", SRC_E4, RAWCAP)
assert (round(min(pl) * 100), round(max(pl) * 100)) == (96, 99)
# E4 incident, as disclosed by the repo
fact("e4_int_specs", 7, "E4 specs cut off by the one interruption (of 24)", "phonebook/experiments/week_2026-10-31/README.md, Incidents", "7 `__interrupted` folders counted on disk; the README says 7 of 24 specs")
fact("e4_int_repro", 21, "Runs finished before the interruption that reproduced exactly in the rerun", "phonebook/experiments/week_2026-10-31/README.md, Incidents", "stated by the repo; not recomputed here")

# E3: best k per learning rate, and the exploratory sign tests
E3 = rep["e3"]
KS3 = (1, 2, 3, 5, 9)
best = {}
for lr_s in ("0.003", "0.001", "0.0003", "0.0001"):
    meds = E3M[lr_s]
    i = min(range(5), key=lambda j: (meds[j], KS3[j]))
    best[lr_s] = (KS3[i], meds[0] - meds[i], (meds[0] - meds[i]) / meds[0] * 100)
assert [(best[l][0], int(best[l][1]), round(best[l][2])) for l in ("0.003", "0.001", "0.0003", "0.0001")] == [(3, 4, 18), (3, 2, 5), (5, 6, 6), (5, 22, 8)], best
fact("e3_bestk", "3, 3, 5, 5", "E3: k with the smallest median time at lr 0.003, 0.001, 0.0003, 0.0001", "phonebook/results/e3_cells.csv", RAWREP + "; ties go to the smaller k")
fact("e3_saved", "4, 2, 6, 22", "E3: updates saved against k = 1 at those four learning rates", "phonebook/results/e3_cells.csv", RAWREP)
fact("e3_saved_pct", "18%, 5%, 6%, 8%", "E3: the same savings as a share of the k = 1 median", "phonebook/results/e3_cells.csv", RAWREP + "; 4/22, 2/41, 6/103, 22/263")
fact("e3_saved_lo", 2, "E3: smallest saving in updates", "phonebook/results/e3_cells.csv", RAWREP)
fact("e3_saved_hi", 22, "E3: largest saving in updates", "phonebook/results/e3_cells.csv", RAWREP)


def sign_p(f, s):
    n = f + s
    m = min(f, s)
    return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)


for k in (2, 9):
    f = t = s_ = 0
    for (scen, lr, kk), v in E3.items():
        if kk != k:
            continue
        base = E3[(scen, lr, 1)]["stable_joint"]
        if v["stable_joint"] < base:
            f += 1
        elif v["stable_joint"] == base:
            t += 1
        else:
            s_ += 1
    p = sign_p(f, s_)
    fact(f"e3_sign_k{k}", f"{f} faster, {t} tied, {s_} slower of 12 pairs; p = {p:.4f}", f"E3 (exploratory): k = {k} against k = 1 over 3 checkpoints x 4 learning rates, two-sided sign test", "phonebook/results/e3_cells.csv", RAWREP + "; ties dropped from the sign test")
assert FACTS["e3_sign_k2"]["v"].endswith("p = 0.0063") and FACTS["e3_sign_k9"]["v"].endswith("p = 0.3877"), (FACTS["e3_sign_k2"]["v"], FACTS["e3_sign_k9"]["v"])
assert FACTS["e3_sign_k2"]["v"].startswith("11 faster, 0 tied, 1 slower") and FACTS["e3_sign_k9"]["v"].startswith("4 faster, 0 tied, 8 slower")

# E5: run counts and other learning rates and the two clocks
c5 = Counter(("plain" if kk == "plain" else "k", lr) for (pb, init, lr, kk) in rep["e5"])
assert dict(c5) == {("k", 0.001): 108, ("k", 0.003): 72, ("k", 0.0003): 72, ("plain", 0.001): 18}, dict(c5)
fact("e5_runs_lr001", 108, "E5 runs at lr 0.001 (6 phonebooks x 3 inits x 6 values of k)", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_runs_other", 72, "E5 runs at each of the other two learning rates (6 x 3 x 4 values of k)", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_plain_runs", 18, "E5 plain fine-tuning control runs (no copy of A)", "phonebook/results/e5_cells.csv", RAWREP)
assert 108 + 72 + 72 + 18 == FACTS["e5_main_runs"]["v"] == 270 or int(FACTS["e5_main_runs"]["v"]) == 270
FACTS["e5_main_runs"]["label"] = "E5 main grid: 108 (lr 0.001) + 72 + 72 (other learning rates) + 18 plain controls"
FACTS["e5_main_runs"]["how"] = RAWREP + "; counted by (phonebook, init, lr, k) key"
for lr_s, key in (("0.003", "e5_lr003"), ("0.0003", "e5_lr0003")):
    blk = V2[f"E5_lr{lr_s}"]
    fact(f"{key}_med", lst([f"{x:.1f}" for x in blk["medians"]]), f"E5 median updates at lr {lr_s}, k = 1, 2, 3, 5", "phonebook/results/e5_cells.csv", RAWREP)
    fact(f"{key}_faster", lst([blk["faster"][str(k)] for k in (2, 3, 5)]), f"E5 phonebooks (of 6) faster than k = 1 at lr {lr_s}, k = 2, 3, 5", "phonebook/results/e5_cells.csv", RAWREP)
    fact(f"{key}_gain", lst([(f"{blk['gains'][str(k)]:.1f}".replace("-", "−") if blk['gains'][str(k)] < 0 else f"+{blk['gains'][str(k)]:.1f}") for k in (2, 3, 5)]), f"E5 median updates saved at lr {lr_s}, k = 2, 3, 5", "phonebook/results/e5_cells.csv", RAWREP)
assert FACTS["e5_lr003_med"]["v"] == "19.0, 17.5, 19.0, 25.5" and FACTS["e5_lr0003_med"]["v"] == "96.5, 93.5, 91.5, 96.5"
assert FACTS["e5_lr003_faster"]["v"] == "5, 1, 0" and FACTS["e5_lr0003_faster"]["v"] == "5, 5, 3"
TC = V2["E5_two_clocks"]
fact("e5_bclock", lst([f"{TC['b_saving'][str(k)]:.1f}" for k in (2, 3, 4, 5, 9)]), "E5 (exploratory) B clock: median updates sooner than k = 1 that B is first fully recalled, k = 2, 3, 4, 5, 9", "phonebook/experiments/week_2026-10-31/", RAWREP)
fact("e5_aclock", lst([f"{TC['a_clock'][str(k)]:.1f}" for k in KS]), "E5 (exploratory) A clock: median update from which A stays fully recalled, k = 1, 2, 3, 4, 5, 9", "phonebook/experiments/week_2026-10-31/", RAWREP)
fact("e5_alater", lst([TC["a_later"][str(k)] for k in KS]), "E5 (exploratory): runs (of 18) in which A's return is later than B's first full recall, k = 1, 2, 3, 4, 5, 9", "phonebook/experiments/week_2026-10-31/", RAWREP)
fact("e5_bclock_2", f"{TC['b_saving']['2']:.1f}", "E5 B clock saving at k = 2", "same", RAWREP)
fact("e5_bclock_9", f"{TC['b_saving']['9']:.1f}", "E5 B clock saving at k = 9", "same", RAWREP)
fact("e5_aclock_1", f"{TC['a_clock']['1']:.1f}", "E5 A clock at k = 1", "same", RAWREP)
fact("e5_aclock_9", f"{TC['a_clock']['9']:.1f}", "E5 A clock at k = 9", "same", RAWREP)
fact("e5_alater_1", TC["a_later"]["1"], "E5 runs (of 18) where A is the later clock at k = 1", "same", RAWREP)
fact("e5_alater_9", TC["a_later"]["9"], "E5 runs (of 18) where A is the later clock at k = 9", "same", RAWREP)
assert FACTS["e5_bclock"]["v"] == "2.0, 3.0, 3.5, 4.0, 4.5" and FACTS["e5_aclock"]["v"] == "18.0, 30.0, 36.0, 39.5, 44.0, 56.0" and FACTS["e5_alater"]["v"] == "1, 2, 9, 12, 15, 18"
fact("e5_updates_per_seq", "10 + 10k", "Sequences in one update at k copies of B (one copy of A = 10 entries; one copy of B = 10 entries)", "phonebook/docs/defense/replay-ratio-e3-e5.md R17", "median updates x (10 + 10k) reproduces the sequences row")

# partial-replay pilot: sequences processed (arithmetic)
for nm, seq in (("b_only", 300 * 10), ("m1", 300 * 11), ("m2", 300 * 12), ("m5", 300 * 15), ("full", 300 * 20)):
    fact(f"par_{nm}_seq", comma(seq), f"Partial-replay pilot ({nm}): sequences processed in 300 updates", "phonebook/docs/review-2026-10-20/partial-replay-execution.md", "arithmetic: 300 updates x (10 entries of B + replayed entries of A)")
assert [FACTS[f"par_{n}_seq"]["v"] for n in ("b_only", "m1", "m2", "m5", "full")] == ["3,000", "3,300", "3,600", "4,500", "6,000"]

# =====================================================================================================================
# additions 2: rule constants, replay endpoints, quotes from the scoring files, and the checks behind the page text
# =====================================================================================================================
import re as _re


def read_text(*parts):
    return open(os.path.join(REPO, *parts), encoding="utf-8").read()


# ---- seeds, pass rule, hold rule, settle rule (all fixed before the runs) -------------------------------------------------
assert {k[2] for k in runs} == {1, 2, 3}
RULESRC = "phonebook/preregistration/e7_predictions.json (definitions); phonebook/RESULTS.md claims 14, 17, 18"
fact("seeds", 3, "Book seeds per rung (1, 2, 3; the training seed equals the book seed)", SRC_CFG, "seeds 1, 2, 3 in every one of the 126 capacity runs")
fact("pass_need", 2, "Seeds (of 3) that must reach 100% at some logged epoch for a rung to pass", RULESRC, "rule fixed before the runs: at least 2 of 3 book seeds perfect at some logged epoch within the budget")
fact("hold_need", 50, "Logged epochs (of the last 100) that must be at 100% for a run to hold", RULESRC, "rule fixed before the runs: at least 50 of the 100 logged epochs in 3001-4000 have every entry recalled")
fact("hold_of", 100, "Logged epochs in the holding window (3001 to 4000)", RULESRC, "100 logged epochs, every 10th")
fact("hold_from", 3001, "First epoch of the holding window", RULESRC, "rule fixed before the runs")
fact("hold_to", 4000, "Last epoch of the holding window", RULESRC, "rule fixed before the runs")
fact("settle_need", 50, "Consecutive logged epochs at 100% after which a run counts as settled (used to define a dip)",
     "phonebook/docs/defense/capacity-e4-e6.md C37 and glossary; week_2026-11-13/README.md", "the repo's definition; verify_capacity.py uses the same 50")

# ---- E7 details ---------------------------------------------------------------------------------------------------------------
fact("dip2_end", dp["2"]["dips"][0]["end"], "E7 arm W width 64 seed 2: last logged epoch of its dip", SRC_E7, RAWCAP)
w64_end = [runs[(a, 64, s, 640)]["rows"][-1]["rec"] for a in ("E7W", "E7S") for s in (1, 2, 3)]
assert w64_end == [640] * 6
fact("e7_w64_runs", len(w64_end), "E7 width-64 runs (2 arms x 3 seeds); every one recalls 640 of 640 at epoch 4000", SRC_E7, RAWCAP)
assert {E7W[str(d)]["first_passing_budget"] for d in (16, 32, 64)} == {2000}
assert {E7S[str(d)]["first_passing_budget"] for d in (16, 32, 64)} == {3000}
fact("e7w_passbud", 2000, "E7 arm W: first passing budget at every width (epochs)", SRC_E7, RAWCAP)
fact("e7s_passbud", 3000, "E7 arm S: first passing budget at every width (epochs)", SRC_E7, RAWCAP)
assert all(min(x["rec"] for x in runs[("E7S", 64, s, 640)]["rows"] if x["epoch"] >= 2010) == 640 for s in (1, 2, 3))   # arm S width 64 stays at 640 from epoch 2010 to 4000
lr_cut = float(FACTS["lr"]["v"]) * float(FACTS["cut_factor"]["v"])
assert abs(lr_cut - 0.0001) < 1e-12
fact("lr_cut", "0.0001", "Learning rate of arm S after epoch 2000", SRC_CFG, "0.001 x 0.1")

# ---- E7 scoring lines (read from the repo's scorer output) ---------------------------------------------------------------------------
E7SC = "phonebook/results/e7_scores.json"
HOWSC = "the repo's own scorer output; read, not recomputed"
q4 = [x for x in SC["e7"] if x["q"] == "Q4"]
assert len(q4) == 6 and sum(1 for x in q4 if x["result"].startswith("HIT")) == 5
fact("e7_hold_lines", len(q4), "E7: locked prediction lines on seeds that hold 100% (3 widths x 2 arms)", E7SC, HOWSC)
fact("e7_hold_lines_hit", 5, "E7: those lines that hit", E7SC, HOWSC)
fact("e7_seed_lines_n", len(_cat), "E7: locked lines on seeds perfect, passing, first passing budget and ending at 100%", E7SC, HOWSC + "; all hit")
assert sum(1 for x in _cat if x["result"] == "HIT (exact)") == 18
fact("e7_pred_exact_seed_lines", 18, "E7: how many of those lines hit exactly", E7SC, HOWSC + "; the repo's claim 17 says 18 exactly")


def one_miss(what):
    ms = [x for x in SC["e7"] if x["what"] == what]
    assert len(ms) == 1 and ms[0]["result"] == "MISS", what
    return ms[0]


m4 = one_miss("seeds that hold 100 percent, arm W, d=16")
assert m4["predicted"] == "3 [3, 3]" and m4["actual"] == 2
fact("q4_pred", 3, "E7 miss: predicted seeds that hold 100%, arm W width 16", E7SC, HOWSC)
fact("q4_act", 2, "E7 miss: actual seeds that hold 100%, arm W width 16", E7SC, HOWSC + "; also recomputed (w_hold16)")
assert int(FACTS["q4_act"]["v"]) == int(FACTS["w_hold16"]["v"])
m6 = one_miss("d=64 arm W mean accuracy, epochs 3001-4000")
lo_, hi_ = _re.search(r"\[([\d.]+), ([\d.]+)\]", m6["predicted"]).groups()
assert abs(float(m6["actual"]) - float(FACTS["w_mean_b_64"]["v"])) < 5e-5
fact("q6_range", f"{float(lo_):.4f} to {float(hi_):.4f}", "E7 miss: locked range for arm W width-64 mean share recalled, epochs 3001-4000", E7SC, HOWSC)
m9 = one_miss("d=16: arm with more holding seeds")
assert m9["predicted"] == "tie" and m9["actual"] == "S"

# ---- replay endpoints and counts -----------------------------------------------------------------------------------------------------
assert endpoint_set("replay_a1b1") == [(10, 10)] and endpoint_set("plain") == [(0, 10)]
REPEND = "phonebook/results/e1_endpoints.csv, e2_endpoints.csv"
fact("book_n", 10, "Entries in each replay-experiment book (A and B)", REPEND, "every recount asserts that A and B counts are whole numbers out of 10 (Val Seq Acc x 10, Train Seq Acc x (10 a + 10 b))")
fact("replay_a_end", 10, "Replay: entries of A recalled at 100 and at 300 updates, every scenario", REPEND, RAWREP)
fact("replay_b_end", 10, "Replay: entries of B recalled at 100 and at 300 updates, every scenario", REPEND, RAWREP)
fact("replay_sum", 20, "Replay: A plus B recalled", REPEND, "10 + 10")
fact("plain_a_end", 0, "Plain fine-tuning: entries of A recalled at 100 and at 300 updates, every scenario", REPEND, RAWREP)
fact("plain_b_end", 10, "Plain fine-tuning: entries of B recalled at 100 and at 300 updates, every scenario", REPEND, RAWREP)
n_ref = sum(2 for lab in ("E1", "E2") for (scen, c) in e12[lab] if c == "replay_a1b1")
assert n_ref == sum(2 for lab in ("E1", "E2") for (scen, c) in e12[lab] if c == "plain") == 12
fact("l2_ref_n", n_ref, "Readouts of replay (and of plain fine-tuning) shown in the L2-SP chart: 6 scenarios x 100 and 300 updates", REPEND, RAWREP)

# ---- E3 / E5 additions -----------------------------------------------------------------------------------------------------------
fact("e3_ckpts", len({scen for (scen, lr_, kk) in E3}), "Phase-A checkpoints in E3 (one phonebook)", "phonebook/results/e3_cells.csv", RAWREP + "; 60 runs = 3 checkpoints x 5 values of k x 4 learning rates")
assert FACTS["e3_ckpts"]["v"] == "3"
fact("e5_pairs", len(PBS) * len(INITS), "E5 single-run pairs against k = 1 (6 phonebooks x 3 inits)", "phonebook/results/e5_cells.csv", RAWREP)
fact("e5_single_k9_slower", V2["E5_single_runs_k9"]["slower"], "E5 single runs (of 18) where k = 9 is slower than k = 1", "phonebook/results/e5_cells.csv", RAWREP)
assert V2["E5_noise"]["runs_per_configuration"] == [6]
fact("e5_noise_seeds", 5, "Other shuffle seeds per E5 noise configuration (6 runs per configuration: shuffle seeds 1, 2, 3, 4, 5 and the main 42)", "phonebook/results/e5_cells.csv; docs/defense/replay-ratio-e3-e5.md R07", RAWREP)
sl9 = sum(1 for pb in PBS if CD["e5"]["updates"][str(pb)][5] > CD["e5"]["updates"][str(pb)][0])     # strictly slower, no ties
assert sl9 == 6 - V2["E5_faster_phonebooks"]["9"] == int(FACTS["e5_k9_slower"]["v"]) == 5
f2 = sum(1 for pb in PBS if CD["e5"]["updates"][str(pb)][1] < CD["e5"]["updates"][str(pb)][0])
assert f2 == V2["E5_faster_phonebooks"]["2"] == 5

# ---- d1: the logging-interval check (comparison files of the repo, counted here) --------------------------------------------------------
D1 = os.path.join(EXP, "week_2026-10-07", "d1_logging_interval")
c1b = json.load(open(os.path.join(D1, "compare_with_e1b.json"), encoding="utf-8"))
c1 = json.load(open(os.path.join(D1, "compare_with_e1.json"), encoding="utf-8"))
assert [v["compared_epochs"] for v in c1b.values()] == [20, 20, 20] and [v["compared_epochs"] for v in c1.values()] == [20, 20, 20]
assert all(not v["mismatches"] for v in c1b.values())
m1 = [len(v["mismatches"]) for v in c1.values()]
D1SRC = "phonebook/experiments/week_2026-10-07/d1_logging_interval/compare_with_e1b.json, compare_with_e1.json"
fact("d1_shared", 20, "d1: shared logged updates compared per run", D1SRC, "compared_epochs in the repo's comparison file; counted here, runs not repeated")
fact("d1_mism_e1b", 0, "d1: mismatching cells against the E1b runs (3 runs)", D1SRC, "length of the mismatch lists, counted here")
fact("d1_mism_e1", f"{m1[0]}, {m1[1]} and {m1[2]}", "d1: mismatching cells against the E1 runs (checkpoints 42, 123, 999)", D1SRC, "length of the mismatch lists, counted here")
assert FACTS["d1_mism_e1"]["v"] == "32, 9 and 32", FACTS["d1_mism_e1"]["v"]

# ---- example data line ----------------------------------------------------------------------------------------------------------------
ex_line = open(os.path.join(REPO, "phonebook", "inputs", "capacity_seed1_n14.txt"), encoding="utf-8").readline().strip()
assert _re.fullmatch(r"[A-Z][a-z]+ [A-Z][a-z]+=\d{3}-\d{3}-\d{4}", ex_line), ex_line
fact("example_line", ex_line, "First line of the 14-entry book (book seed 1)", "phonebook/inputs/capacity_seed1_n14.txt", "read from the file")

# ---- E4 ladders -----------------------------------------------------------------------------------------------------------------------
ratios = [E4[str(d)]["rungs"][i + 1] / E4[str(d)]["rungs"][i] for d in (8, 16, 32, 64) for i in range(len(E4[str(d)]["rungs"]) - 1)]
assert all(r == 2.0 or 1.39 <= r <= 1.43 for r in ratios), ratios
fact("rung_spacing", "a factor of 2 at the small end and about 1.4 higher up", "Spacing of the rungs on each width's ladder", SRC_E4, "ratios of consecutive rungs: exactly 2.0, or between 1.40 and 1.43 (square root of 2, rounded to whole entries)")
nxt = [E4[str(d)]["rungs"][E4[str(d)]["rungs"].index(RUNG[d]) + 1] for d in (16, 32, 64)]
assert nxt == [226, 453, 905]
fact("e7_next_up", "226, 453 and 905", "Next rung above E7's passes on the ladders of widths 16, 32 and 64 (entries)", SRC_E4 + "; phonebook/RESULTS.md next steps", "ladders read from the E4 runs; the same numbers are in RESULTS.md")
fpc8, fpc16 = E4["8"]["first_perfect_at_capacity"], E4["16"]["first_perfect_at_capacity"]
assert fpc8 == [1000, None, 730] and fpc16 == [970, 1000, 920]
fact("fp_cap8", "1000 / never / 730", "E4 width 8: first epoch at 100% at the 14-entry capacity rung, seeds 1/2/3", SRC_E4, RAWCAP)
fact("fp_cap16", "970 / 1000 / 920", "E4 width 16: first epoch at 100% at the 113-entry capacity rung, seeds 1/2/3", SRC_E4, RAWCAP)
upe = [math.ceil(E4[str(d)]["cap_by_budget"]["1000"] / 64) for d in (8, 16, 32, 64)]
assert upe == [1, 2, 4, 8]
fact("upe_list", "1, 2, 4 and 8", "Updates per epoch at the E4 capacity rungs of widths 8, 16, 32, 64 (14, 113, 226, 453 entries)", "defense sheet C45; train.py DataLoader (batch 64, no drop_last)", "ceil(entries / 64)")
fact("upd_list", "1,000, 2,000, 4,000 and 8,000", "Updates in 1000 epochs at those rungs", "defense sheet C45", "updates per epoch x 1000")
assert [64 * u for u in upe] and [math.ceil(n_ / 64) for n_ in (14, 113, 226, 453, 640)] == [1, 2, 4, 8, 10]

# ---- counts read from the repo and recounted ---------------------------------------------------------------------------------------------------
res_txt = read_text("phonebook", "RESULTS.md")
assert "(400 answers)" in res_txt and "37,602 generated answers" in res_txt and "609 training runs" in res_txt
fact("sept_answers", 400, "Generated answers in the 8 runs of the week of September 30, audited by that week's own script", "phonebook/RESULTS.md, Checking this", "read from the repo; not recomputed")
fact("audit_answers", "37,602", "Generated answers covered by the separate audit of the weeks of October 7, November 3 and November 13", "phonebook/RESULTS.md, Checking this", "read from the repo; not recomputed")


def count_metrics(week):
    n = 0
    for root, dirs, files in os.walk(os.path.join(EXP, week)):
        if "__interrupted" in root:
            continue
        if "metrics.csv" in files:
            n += 1
    return n


assert [count_metrics(w) for w in ("week_2026-10-07", "week_2026-10-31", "week_2026-11-13", "week_2026-09-30")] == [159, 432, 18, 8]
fact("audit_split", "159 + 432 + 18", "metrics.csv files counted in the weeks of October 7, November 3 (folder week_2026-10-31) and November 13", "phonebook/experiments/", "counted on disk, leaving out the 7 interrupted E4 spec folders; the sum is 609")
assert 159 + 432 + 18 == int(FACTS["audit_runs"]["v"])
dp90 = read_text("phonebook", "docs", "next-step-decision-2026-10-21.md")
assert "90-run" in dp90
fact("par_matrix_runs", 90, "Runs in the provisional partial-replay confirmation design (not run)", "phonebook/docs/next-step-decision-2026-10-21.md", "read from the decision note")

# ---- cross-checks against the derived tables, parsed from the verification scripts' own output --------------------------------------------------
xs = _re.findall(r"(\d+) (?:rows |points )?compared[^,\n]*, (\d+) mismatching", cap["_stdout"] + "\n" + rep["_stdout"])
assert len(xs) == 11, xs
assert sum(int(b) for a, b in xs) == 0
fact("xcheck_n", len(xs), "Derived tables and curve files of the repo compared with the recomputed values", "phonebook/results/*.csv", "E4, E6, E7 arm W and arm S cell tables; the E6 and E7 curve files; the E1, E1b, E2, E3 and E5 tables")
fact("xcheck_rows", comma(sum(int(a) for a, b in xs)), "Rows compared in those tables", "phonebook/results/*.csv", "sum of the rows each comparison printed")
fact("xcheck_bad", 0, "Mismatches found in those comparisons", "phonebook/results/*.csv", "sum of the mismatch counts each comparison printed; asserted 0")

json.dump(FACTS, open(os.path.join(HERE, "facts.json"), "w", encoding="utf-8"), indent=1)
print("facts:", len(FACTS))
print("PROBLEMS:", problems if problems else "none")
