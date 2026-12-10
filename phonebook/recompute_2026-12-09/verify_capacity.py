"""Independent recompute of the capacity story (E4, E6, E7) from the RAW per-epoch logs.

Reads only: phonebook/experiments/*/**/metrics.csv  and  *.evaluation.json (raw evidence)
Cross-checks against: phonebook/results/*.csv (derived tables) -- those are NOT used to compute anything.
Stdlib only. Writes verified_capacity.json next to this script.
"""
import csv, glob, json, math, os, re, statistics, sys
from collections import defaultdict

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
EXP = os.path.join(REPO, "phonebook", "experiments")
RES = os.path.join(REPO, "phonebook", "results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verified_capacity.json")
BITS = math.log2(800 * 800 * 10000)
CONTROL_N = 20
problems = []


def check(cond, msg):
    if not cond:
        problems.append(msg)
        print("  !! PROBLEM:", msg)


def read_metrics(path, n):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            acc = row["Train Seq Acc"]
            if acc == "N/A":
                continue
            a = float(acc)
            rec = round(a * n)
            check(abs(rec / n - a) < 6e-5, f"non-integer recall {path} ep {row['Epoch']} acc {acc} n {n}")
            c = float(row["Val Seq Acc"])
            crec = round(c * CONTROL_N)
            check(abs(crec / CONTROL_N - c) < 6e-5, f"non-integer control recall {path} ep {row['Epoch']}")
            rows.append(dict(epoch=int(row["Epoch"]), rec=rec, crec=crec,
                             loss=float(row["Train Loss"]), params=int(row["Param Count"])))
    return rows


def discover():
    runs = {}
    pats = [
        ("E4", os.path.join(EXP, "week_2026-10-31", "e4_capacity_d*_seed*_*", "s*_n*", "d*", "metrics.csv"),
         re.compile(r"e4_capacity_d(\d+)_seed(\d+)_([a-d])[\\/]s(\d+)_n(\d+)[\\/]d(\d+)[\\/]metrics\.csv$")),
        ("E6", os.path.join(EXP, "week_2026-10-31", "e6_extend_d*_seed*", "s*_n*", "d*", "metrics.csv"),
         re.compile(r"e6_extend_d(\d+)_seed(\d+)[\\/]s(\d+)_n(\d+)[\\/]d(\d+)[\\/]metrics\.csv$")),
        ("E7", os.path.join(EXP, "week_2026-11-13", "e7_*_d*_seed*", "s*_n*", "d*", "metrics.csv"),
         re.compile(r"e7_([ws])_d(\d+)_seed(\d+)[\\/]s(\d+)_n(\d+)[\\/]d(\d+)[\\/]metrics\.csv$")),
    ]
    for exp, pat, rx in pats:
        for p in sorted(glob.glob(pat)):
            if "interrupted" in p:
                continue
            m = rx.search(p)
            if not m:
                check(False, f"unparsed path {p}")
                continue
            g = m.groups()
            if exp == "E4":
                d, seed, chunk, s2, n, d2 = g
                arm = "E4"
            elif exp == "E6":
                d, seed, s2, n, d2 = g
                arm = "E6"
            else:
                arm, d, seed, s2, n, d2 = g
                arm = "E7" + arm.upper()
            d, seed, n = int(d), int(seed), int(n)
            check(int(s2) == seed and int(d2) == d, f"name mismatch {p}")
            key = (arm, d, seed, n)
            check(key not in runs, f"duplicate run {key}")
            runs[key] = dict(path=p, rows=read_metrics(p, n), n=n)
    return runs


def first_perfect(rows, n):
    for r in rows:
        if r["rec"] == n:
            return r["epoch"]
    return None


def rec_at(rows, epoch):
    for r in rows:
        if r["epoch"] == epoch:
            return r["rec"]
    return None


def capacity(runs, arm, d, budget):
    rungs = sorted({k[3] for k in runs if k[0] == arm and k[1] == d})
    cap = None
    for rung in rungs:
        seeds = sorted(k[2] for k in runs if k[0] == arm and k[1] == d and k[3] == rung)
        ok = 0
        for s in seeds:
            fp = first_perfect(runs[(arm, d, s, rung)]["rows"], rung)
            if fp is not None and fp <= budget:
                ok += 1
        if ok >= 2:
            cap = rung
        else:
            break
    return cap, rungs


print("Discovering runs ...")
runs = discover()
counts = defaultdict(int)
for k in runs:
    counts[k[0]] += 1
print("runs found:", dict(counts))
check(counts["E4"] == 96, f"E4 expected 96 runs, found {counts['E4']}")
check(counts["E6"] == 12, f"E6 expected 12 runs, found {counts['E6']}")
check(counts["E7W"] == 9 and counts["E7S"] == 9, f"E7 expected 9+9 runs, found {counts['E7W']}+{counts['E7S']}")

V = {"bits_per_entry": BITS}

# ---- control book never recalled, parameter counts constant within a run -------------------------------------
for k, r in runs.items():
    mx = max(x["crec"] for x in r["rows"])
    check(mx == 0, f"control recalled in {k}: max {mx}")
    check(len({x["params"] for x in r["rows"]}) == 1, f"param count varies in run {k}")
V["control_max_recall_over_all_runs"] = max(max(x["crec"] for x in r["rows"]) for r in runs.values())
V["runs_total"] = len(runs)

# ---- E4 ------------------------------------------------------------------------------------------------------
e4 = {}
for d in (8, 16, 32, 64):
    caps = {}
    for b in (100, 300, 500, 1000):
        c, rungs = capacity(runs, "E4", d, b)
        caps[b] = c
    # params at the 1000-epoch capacity rung: median over the seeds
    cap = caps[1000]
    ps = [runs[("E4", d, s, cap)]["rows"][0]["params"] for s in (1, 2, 3)]
    params_med = statistics.median(ps)
    fp10 = [first_perfect(runs[("E4", d, s, 10)]["rows"], 10) for s in (1, 2, 3)]
    fp_cap = [first_perfect(runs[("E4", d, s, cap)]["rows"], cap) for s in (1, 2, 3)]
    next_rung = rungs[rungs.index(cap) + 1]
    rec_next_1000 = [rec_at(runs[("E4", d, s, next_rung)]["rows"], 1000) for s in (1, 2, 3)]
    e4[d] = dict(rungs=rungs, cap_by_budget=caps, params_at_cap=ps, params_median=params_med,
                 bits_per_param=cap * BITS / params_med,
                 boundary="stable" if caps[500] == caps[1000] else "moving",
                 first_perfect_10_entries=fp10, first_perfect_at_capacity=fp_cap,
                 next_rung=next_rung, recall_at_1000_next_rung=rec_next_1000)
V["E4"] = e4
print("\nE4 capacities (by budget 100/300/500/1000):")
for d in (8, 16, 32, 64):
    x = e4[d]
    print(f"  d={d:>2} rungs={x['rungs']} caps={x['cap_by_budget']} boundary={x['boundary']} "
          f"params(med)={x['params_median']} bits/param={x['bits_per_param']:.3f}")
    print(f"        first full recall of 10 entries (seeds 1,2,3)={x['first_perfect_10_entries']}; "
          f"at capacity rung={x['first_perfect_at_capacity']}; next rung {x['next_rung']} recall@1000={x['recall_at_1000_next_rung']}")

# ---- E6 / E7 -------------------------------------------------------------------------------------------------
RUNG = {8: 20, 16: 160, 32: 320, 64: 640}


def summarize(arm, widths):
    out = {}
    for d in widths:
        n = RUNG[d]
        per_seed = {}
        for s in (1, 2, 3):
            rows = runs[(arm, d, s, n)]["rows"]
            check(len(rows) == 400 and rows[-1]["epoch"] == 4000, f"{arm} d{d} s{s}: expected 400 logged rows to epoch 4000")
            fp = first_perfect(rows, n)
            at100 = sum(1 for x in rows if x["rec"] == n)
            last100 = [x for x in rows if 3001 <= x["epoch"] <= 4000]
            check(len(last100) == 100, "last-100 window size")
            late100 = sum(1 for x in last100 if x["rec"] == n)
            best = max(rows, key=lambda x: (x["rec"], -x["epoch"]))
            # settled = first epoch of a stretch of >= 50 consecutive logged epochs at 100%
            settled_from, run = None, 0
            for x in rows:
                if x["rec"] == n:
                    run += 1
                    if run == 50 and settled_from is None:
                        settled_from = x["epoch"] - 49 * 10
                else:
                    run = 0
            dips = []
            if settled_from is not None:
                after = [x for x in rows if x["epoch"] > settled_from]
                cur = None
                for x in after:
                    if x["rec"] < n:
                        if cur is None:
                            cur = dict(start=x["epoch"], end=x["epoch"], min=x["rec"])
                        else:
                            cur["end"] = x["epoch"]
                            cur["min"] = min(cur["min"], x["rec"])
                    else:
                        if cur is not None:
                            dips.append(cur)
                            cur = None
                if cur is not None:
                    dips.append(cur)
            per_seed[s] = dict(first_perfect=fp, logged_at_100=at100, late100=late100,
                               rec_at_1000=rec_at(rows, 1000), rec_at_2000=rec_at(rows, 2000),
                               rec_at_3000=rec_at(rows, 3000), rec_at_4000=rows[-1]["rec"],
                               best=best["rec"], best_epoch=best["epoch"],
                               settled_from=settled_from, dips=dips, params=rows[0]["params"],
                               loss_2000=[x["loss"] for x in rows if x["epoch"] == 2000][0],
                               loss_4000=rows[-1]["loss"])
        def window_mean(lo, hi):
            vals = [x["rec"] / n for s in (1, 2, 3) for x in runs[(arm, d, s, n)]["rows"] if lo <= x["epoch"] <= hi]
            check(len(vals) == 300, f"{arm} d{d} window {lo}-{hi}: {len(vals)} values")
            return sum(vals) / len(vals)
        m1, m3 = window_mean(1001, 2000), window_mean(3001, 4000)
        perfect_by = {b: sum(1 for s in (1, 2, 3) if per_seed[s]["first_perfect"] is not None and per_seed[s]["first_perfect"] <= b)
                      for b in (1000, 2000, 3000, 4000)}
        passes = {b: perfect_by[b] >= 2 for b in perfect_by}
        first_pass = next((b for b in (1000, 2000, 3000, 4000) if passes[b]), None)
        out[d] = dict(n=n, per_seed=per_seed, mean_1001_2000=m1, mean_3001_4000=m3, gain=m3 - m1,
                      trend=("rising" if m3 - m1 >= 0.005 else "falling" if m3 - m1 <= -0.005 else "flat"),
                      perfect_by=perfect_by, passes_at_4000=passes[4000], first_passing_budget=first_pass,
                      holds=sum(1 for s in (1, 2, 3) if per_seed[s]["late100"] >= 50),
                      at_100_at_epoch_4000=sum(1 for s in (1, 2, 3) if per_seed[s]["rec_at_4000"] == n))
    return out


e6 = summarize("E6", (8, 16, 32, 64))
e7w = summarize("E7W", (16, 32, 64))
e7s = summarize("E7S", (16, 32, 64))
V["E6"], V["E7W"], V["E7S"] = e6, e7w, e7s

for name, blk in (("E6 (wd 0.1, constant lr)", e6), ("E7 arm W (wd 0.0)", e7w), ("E7 arm S (lr x0.1 after 2000)", e7s)):
    print(f"\n{name}")
    for d, x in blk.items():
        ps = x["per_seed"]
        print(f"  d={d:>2} rung={x['n']:>3}  first100%={[ps[s]['first_perfect'] for s in (1,2,3)]}  "
              f"rec@4000={[ps[s]['rec_at_4000'] for s in (1,2,3)]}  best={[ps[s]['best'] for s in (1,2,3)]}  "
              f"late100={[ps[s]['late100'] for s in (1,2,3)]}  logged@100={[ps[s]['logged_at_100'] for s in (1,2,3)]}")
        print(f"        perfect_by={x['perfect_by']} passes@4000={x['passes_at_4000']} first_pass={x['first_passing_budget']} "
              f"holds={x['holds']}/3 end@100%={x['at_100_at_epoch_4000']}/3  mean {x['mean_1001_2000']:.4f}->{x['mean_3001_4000']:.4f} "
              f"gain {x['gain']:+.4f} {x['trend']}")
        print(f"        train loss @2000={[ps[s]['loss_2000'] for s in (1,2,3)]} @4000={[ps[s]['loss_4000'] for s in (1,2,3)]}")
        for s in (1, 2, 3):
            if ps[s]["dips"] or ps[s]["settled_from"] is None:
                print(f"        seed {s}: settled_from={ps[s]['settled_from']} dips={ps[s]['dips']}")

# ---- prefix checks: E6 first 1000 epochs == E4 ; E7 arm S first 2000 epochs == E6 ------------------------------
pref_e6_e4 = 0
for d in (8, 16, 32, 64):
    for s in (1, 2, 3):
        n = RUNG[d]
        a = {x["epoch"]: x["rec"] for x in runs[("E4", d, s, n)]["rows"]}
        b = {x["epoch"]: x["rec"] for x in runs[("E6", d, s, n)]["rows"] if x["epoch"] <= 1000}
        if a == b and len(a) == 100:
            pref_e6_e4 += 1
        else:
            check(False, f"E6 first 1000 epochs differ from E4: d{d} s{s}")
V["prefix_E6_equals_E4_first_1000_epochs_runs"] = pref_e6_e4
pref_s_e6 = 0
for d in (16, 32, 64):
    for s in (1, 2, 3):
        n = RUNG[d]
        a = {x["epoch"]: x["rec"] for x in runs[("E6", d, s, n)]["rows"] if x["epoch"] <= 2000}
        b = {x["epoch"]: x["rec"] for x in runs[("E7S", d, s, n)]["rows"] if x["epoch"] <= 2000}
        if a == b and len(a) == 200:
            pref_s_e6 += 1
        else:
            check(False, f"E7 arm S first 2000 epochs differ from E6: d{d} s{s}")
# also: do arm W runs differ from E6 early? (they should, since decay differs from epoch 1)
w_vs_e6_equal_prefix = 0
for d in (16, 32, 64):
    for s in (1, 2, 3):
        n = RUNG[d]
        a = {x["epoch"]: x["rec"] for x in runs[("E6", d, s, n)]["rows"] if x["epoch"] <= 100}
        b = {x["epoch"]: x["rec"] for x in runs[("E7W", d, s, n)]["rows"] if x["epoch"] <= 100}
        if a == b:
            w_vs_e6_equal_prefix += 1
V["prefix_E7S_equals_E6_first_2000_epochs_runs"] = pref_s_e6
V["E7W_identical_to_E6_through_epoch_100_runs"] = w_vs_e6_equal_prefix
print(f"\nprefix checks: E6 == E4 for first 1000 epochs in {pref_e6_e4}/12 runs; E7 arm S == E6 for first 2000 epochs in {pref_s_e6}/9 runs")

# ---- strict greedy generation at the end of training (evaluation.json) --------------------------------------
gen = {}
for k, r in runs.items():
    arm, d, s, n = k
    if arm not in ("E6", "E7W", "E7S"):
        continue
    evp = r["path"].replace(os.sep + "d" + str(d) + os.sep + "metrics.csv", os.sep + "d" + str(d) + ".evaluation.json")
    check(os.path.exists(evp), f"missing evaluation json for {k}")
    ev = json.load(open(evp, encoding="utf-8"))
    A, B = ev["books"]["A"]["generation"], ev["books"]["B"]["generation"]
    tf = ev["books"]["A"]["teacher_forced"]
    final_rec = r["rows"][-1]["rec"]
    gen[f"{arm}_d{d}_s{s}"] = dict(train_total=A["total"], train_generated_exactly=A["correct"],
                                   teacher_forced_correct=tf["sequence_correct"], control_total=B["total"],
                                   control_generated_exactly=B["correct"], metrics_final=final_rec)
    check(A["total"] == n and A["correct"] == final_rec == tf["sequence_correct"],
          f"strict generation != teacher-forced final recall for {k}: gen {A['correct']} tf {tf['sequence_correct']} log {final_rec}")
    check(B["correct"] == 0, f"control generated exactly in {k}")
V["strict_generation_final"] = gen
print(f"strict-generation files checked: {len(gen)} (each equals the logged final recall)")

# ---- cross-check against the derived CSV tables -----------------------------------------------------------------
def to_int(x):
    return None if x in ("", "None", "none", "never") else int(float(x))


def cross(csv_name, arm, budgets, extra_prefix_epochs=False):
    path = os.path.join(RES, csv_name)
    n_rows = bad = 0
    for row in csv.DictReader(open(path, encoding="utf-8", newline="")):
        d, s, n = int(row["model_d"]), int(row["seed"]), int(row["n"])
        r = runs[(arm, d, s, n)]
        fp = first_perfect(r["rows"], n)
        n_rows += 1
        ok = (to_int(row["first_perfect"]) == fp and int(row["params"]) == r["rows"][0]["params"]
              and int(row["final"]) == r["rows"][-1]["rec"]
              and (row["perfect_at_end"] == "True") == (r["rows"][-1]["rec"] == n)
              and int(row["max_control"]) == max(x["crec"] for x in r["rows"]))
        for b in budgets:
            ok = ok and int(row[f"recall_at_{b}"]) == rec_at(r["rows"], b)
            ok = ok and ((row[f"perfect_by_{b}"] == "True") == (fp is not None and fp <= b))
        if not ok:
            bad += 1
            print("   mismatch:", csv_name, row)
    return n_rows, bad


for name, arm, budgets in (("e4_cells.csv", "E4", (100, 300, 500, 1000)), ("e6_cells.csv", "E6", (1000, 2000, 3000, 4000)),
                           ("e7w_cells.csv", "E7W", (1000, 2000, 3000, 4000)), ("e7s_cells.csv", "E7S", (1000, 2000, 3000, 4000))):
    n_rows, bad = cross(name, arm, budgets)
    print(f"derived table {name}: {n_rows} rows compared to raw logs, {bad} mismatching")
    check(bad == 0, f"{name} mismatches")
    V[f"crosscheck_{name}"] = dict(rows=n_rows, mismatches=bad)

# ---- also cross-check fig_e6_curves.csv and fig_e7_curves.csv against raw logs --------------------------------
def cross_curves(csv_name, has_arm):
    n_rows = bad = 0
    armmap = {"E6": "E6", "W": "E7W", "S": "E7S"}
    for row in csv.DictReader(open(os.path.join(RES, csv_name), encoding="utf-8", newline="")):
        d, n, s, ep, rec = int(row["model_d"]), int(row["entries"]), int(row["seed"]), int(row["epoch"]), int(row["recalled"])
        if has_arm:
            a = row["arm"]
            arm = armmap.get(a, None)
            if arm is None:
                arm = {"arm W": "E7W", "arm S": "E7S"}.get(a, a)
        else:
            arm = "E6"
        key = (arm, d, s, n)
        n_rows += 1
        if key not in runs:
            bad += 1
            print("   unknown run in curves csv:", row)
            continue
        if rec_at(runs[key]["rows"], ep) != rec:
            bad += 1
    return n_rows, bad


for name, has_arm in (("fig_e6_curves.csv", False), ("fig_e7_curves.csv", True)):
    n_rows, bad = cross_curves(name, has_arm)
    print(f"derived curve table {name}: {n_rows} points compared, {bad} mismatching")
    check(bad == 0, f"{name} mismatches")

V["problems"] = problems
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(V, f, indent=1, default=str)
print("\nPROBLEMS:", problems if problems else "none")
print("wrote", OUT)
