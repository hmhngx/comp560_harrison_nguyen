"""Independent recompute of the forgetting / replay results (E1, E1b, E2, E3, E5) from RAW per-update logs.

Raw inputs: phonebook/experiments/**/metrics.csv (trainer log), Train Seq Acc = fraction of the training sequences recalled,
Val Seq Acc = fraction of book A recalled. Derived tables in phonebook/results/*.csv are only used as a cross-check.
Stdlib only.
"""
import csv, glob, json, math, os, re, statistics, sys
from collections import defaultdict

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
EXP = os.path.join(REPO, "phonebook", "experiments")
RES = os.path.join(REPO, "phonebook", "results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verified_replay.json")
problems = []


def check(cond, msg):
    if not cond:
        problems.append(msg)
        print("  !! PROBLEM:", msg)


def series(path, a_copies, b_copies):
    """-> list of (epoch, A_correct(0..10), B_correct(0..10)) from one metrics.csv"""
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["Train Seq Acc"] == "N/A" or row["Val Seq Acc"] == "N/A":
                continue
            ep = int(row["Epoch"])
            va = float(row["Val Seq Acc"])
            A = round(va * 10)
            check(abs(A / 10 - va) < 6e-5, f"A not integer {path} {ep} {va}")
            n_train = 10 * a_copies + 10 * b_copies
            ta = float(row["Train Seq Acc"])
            total = round(ta * n_train)
            check(abs(total / n_train - ta) < 6e-5, f"train acc not integer {path} {ep} {ta} n={n_train}")
            if a_copies == 0:
                B = total
                check(B % b_copies == 0, f"B copies not integral {path} {ep}")
                B = B // b_copies
            else:
                rest = total - A * a_copies
                check(rest % b_copies == 0 and rest >= 0, f"B copies not integral {path} {ep}: total {total} A {A} k {b_copies}")
                B = rest // b_copies
            out.append((ep, A, B))
    return out


def at(s, epoch):
    for ep, A, B in s:
        if ep == epoch:
            return A, B
    return None


def summarize(s):
    first_b = next((ep for ep, A, B in s if B == 10), None)
    first_joint = next((ep for ep, A, B in s if A == 10 and B == 10), None)
    stable = None
    for i in range(len(s) - 1, -1, -1):
        if s[i][1] == 10 and s[i][2] == 10:
            stable = s[i][0]
        else:
            break
    min_a = min(A for ep, A, B in s)
    ep_min = next(ep for ep, A, B in s if A == min_a)
    # A clock: first epoch from which A stays 10/10 to the end
    a_stay = None
    for i in range(len(s) - 1, -1, -1):
        if s[i][1] == 10:
            a_stay = s[i][0]
        else:
            break
    return dict(first_b=first_b, first_joint=first_joint, stable_joint=stable, min_a=min_a, ep_min_a=ep_min,
                a_stay=a_stay, final_A=s[-1][1], final_B=s[-1][2])


def ival(x):
    return None if x in ("", "None") else int(float(x))


V = {}

# ============================ E1 / E2 / E1b ======================================================================
def conds(root, scen_glob):
    for scen in sorted(glob.glob(os.path.join(root, scen_glob))):
        if not os.path.isdir(scen):
            continue
        for cdir in sorted(glob.glob(os.path.join(scen, "*"))):
            m = os.path.join(cdir, "metrics.csv")
            if os.path.isfile(m):
                yield os.path.basename(scen), os.path.basename(cdir), m


def a_b_copies(cond):
    if cond == "replay_a1b1":
        return 1, 1
    return 0, 1  # plain and every l2sp condition train on book B only


e12 = {}
for label, root, sg in (("E1", os.path.join(EXP, "week_2026-10-07", "e1_matched_lr"), "d0_seed*"),
                        ("E2", os.path.join(EXP, "week_2026-10-07", "e2_heldout_phonebooks"), "ds*")):
    rows = {}
    for scen, cond, m in conds(root, sg):
        a, b = a_b_copies(cond)
        s = series(m, a, b)
        sm = summarize(s)
        sm["A100"], sm["B100"] = at(s, 100)
        sm["A300"], sm["B300"] = at(s, 300)
        rows[(scen, cond)] = sm
    e12[label] = rows
    print(f"{label}: {len(rows)} runs read from raw logs (expected 33)")
    check(len(rows) == 33, f"{label} expected 33 runs")

    # cross-check against the derived endpoints csv
    path = os.path.join(RES, f"{label.lower()}_endpoints.csv")
    bad = n = 0
    for r in csv.DictReader(open(path, encoding="utf-8", newline="")):
        key = (r["scenario"], r["condition"])
        sm = rows[key]
        n += 1
        ok = (int(r["A_at_100"]) == sm["A100"] and int(r["B_at_100"]) == sm["B100"]
              and int(r["A_at_300"]) == sm["A300"] and int(r["B_at_300"]) == sm["B300"]
              and ival(r["first_b_complete"]) == sm["first_b"] and ival(r["first_joint"]) == sm["first_joint"]
              and ival(r["stable_joint"]) == sm["stable_joint"] and int(r["min_a"]) == sm["min_a"]
              and int(r["epoch_of_min_a"]) == sm["ep_min_a"])
        if not ok:
            bad += 1
            print("   mismatch:", key, r["A_at_100"], r["B_at_100"], r["A_at_300"], r["B_at_300"], r["first_b_complete"], r["first_joint"], r["stable_joint"], r["min_a"], r["epoch_of_min_a"], "vs", sm)
    print(f"   derived {label.lower()}_endpoints.csv: {n} rows compared, {bad} mismatching")
    check(bad == 0, f"{label} endpoint mismatches")

# E1b
e1b = {}
for scen, cond, m in conds(os.path.join(EXP, "week_2026-10-07", "e1b_fine_grid_long_horizon"), "d0_seed*"):
    s = series(m, 0, 1)
    sm = summarize(s)
    sm["A100"], sm["B100"] = at(s, 100)
    sm["A300"], sm["B300"] = at(s, 300)
    sm["A1000"], sm["B1000"] = at(s, 1000)
    e1b[(scen, cond)] = sm
print(f"E1b: {len(e1b)} runs read (expected 24)")
check(len(e1b) == 24, "E1b expected 24 runs")
bad = n = 0
for r in csv.DictReader(open(os.path.join(RES, "e1b_endpoints.csv"), encoding="utf-8", newline="")):
    n += 1
    key = (r["scenario"], r["condition"])
    if key not in e1b:
        bad += 1
        print("   e1b key not found", key)
        continue
    sm = e1b[key]
    cols = {c: r[c] for c in r}
    ok = True
    for c, v in (("A_at_100", sm["A100"]), ("B_at_100", sm["B100"]), ("A_at_300", sm["A300"]), ("B_at_300", sm["B300"])):
        if c in cols and cols[c] != "":
            ok = ok and int(cols[c]) == v
    if not ok:
        bad += 1
        print("   mismatch e1b", key)
print(f"   derived e1b_endpoints.csv: {n} rows compared, {bad} mismatching")
check(bad == 0, "E1b endpoint mismatches")

# --- headline checks for E1 and E2
for label in ("E1", "E2"):
    rows = e12[label]
    scen = sorted({k[0] for k in rows})
    replay_ok_100 = all(rows[(s, "replay_a1b1")]["A100"] == 10 and rows[(s, "replay_a1b1")]["B100"] == 10 for s in scen)
    replay_ok_300 = all(rows[(s, "replay_a1b1")]["A300"] == 10 and rows[(s, "replay_a1b1")]["B300"] == 10 for s in scen)
    plain_100 = [(rows[(s, "plain")]["A100"], rows[(s, "plain")]["B100"]) for s in scen]
    plain_300 = [(rows[(s, "plain")]["A300"], rows[(s, "plain")]["B300"]) for s in scen]
    lam_runs = [(k, v) for k, v in rows.items() if k[1].startswith("l2sp_lam")]
    any_match = any((v["A100"] >= 9 and v["B100"] == 10) or (v["A300"] >= 9 and v["B300"] == 10) for k, v in lam_runs)
    best_sum = defaultdict(int)
    for k, v in lam_runs:
        best_sum[(k[0], 100)] = max(best_sum[(k[0], 100)], v["A100"] + v["B100"])
        best_sum[(k[0], 300)] = max(best_sum[(k[0], 300)], v["A300"] + v["B300"])
    print(f"\n{label}: replay 10/10 both books at 100 updates in all {len(scen)} scenarios? {replay_ok_100}; at 300? {replay_ok_300}")
    print(f"   plain fine-tuning (A,B) at 100: {plain_100}; at 300: {plain_300}")
    print(f"   any L2-SP run with A>=9 and B==10 at 100 or 300? {any_match}")
    print(f"   best L2-SP A+B per scenario/budget: {dict(best_sum)}  (replay = 20)")
    rp = [rows[(s, 'replay_a1b1')] for s in scen]
    pl = [rows[(s, 'plain')] for s in scen]
    print(f"   replay: both books first complete at update {[x['first_joint'] for x in rp]}; lowest A {[x['min_a'] for x in rp]} at updates {[x['ep_min_a'] for x in rp]}")
    print(f"   plain : B first complete at update {[x['first_b'] for x in pl]}; lowest A {[x['min_a'] for x in pl]} at updates {[x['ep_min_a'] for x in pl]}")
    V[label] = dict(replay_both_10_at_100=replay_ok_100, replay_both_10_at_300=replay_ok_300, plain_100=plain_100,
                    plain_300=plain_300, any_l2sp_matches=any_match, best_l2sp_sum={f"{k[0]}@{k[1]}": v for k, v in best_sum.items()},
                    replay_first_joint=[x["first_joint"] for x in rp], replay_min_a=[x["min_a"] for x in rp],
                    replay_ep_min_a=[x["ep_min_a"] for x in rp], plain_first_b=[x["first_b"] for x in pl],
                    plain_min_a=[x["min_a"] for x in pl], plain_ep_min_a=[x["ep_min_a"] for x in pl])
    check(replay_ok_100 and replay_ok_300 and not any_match, f"{label} headline failed")

# --- the L2-SP "trade-off" statement over E1 + E1b + E2: A>=8 only with B==0 ; B>=8 only with A<=4
cells = []
for label in ("E1", "E2"):
    for k, v in e12[label].items():
        if k[1].startswith("l2sp_lam"):
            cells.append((label, k, 100, v["A100"], v["B100"]))
            cells.append((label, k, 300, v["A300"], v["B300"]))
for k, v in e1b.items():
    for b in (100, 300, 1000):
        cells.append(("E1b", k, b, v[f"A{b}"], v[f"B{b}"]))
a8 = [(c[0], c[1], c[2], c[3], c[4]) for c in cells if c[3] >= 8]
b8 = [(c[0], c[1], c[2], c[3], c[4]) for c in cells if c[4] >= 8]
a8_all_b0 = all(c[4] == 0 for c in a8)
b8_max_a = max((c[3] for c in b8), default=None)
a5b5 = [c for c in cells if c[3] >= 5 and c[4] >= 5]
print(f"\nL2-SP trade-off over {len(cells)} (run, budget) readouts from E1+E1b+E2: A>=8 in {len(a8)} readouts, all with B==0? {a8_all_b0};  "
      f"B>=8 in {len(b8)} readouts, max A among them = {b8_max_a};  readouts with A>=5 and B>=5: {len(a5b5)}")
V["L2SP_tradeoff"] = dict(readouts=len(cells), A8_count=len(a8), A8_all_B0=a8_all_b0, B8_count=len(b8), B8_max_A=b8_max_a, both_ge5=len(a5b5))
check(a8_all_b0 and b8_max_a is not None and b8_max_a <= 4, "L2-SP trade-off statement does not hold")

# ============================ E3 =================================================================================
e3 = {}
for scen, cond, m in conds(os.path.join(EXP, "week_2026-10-07", "e3_replay_ratio"), "d0_seed*"):
    mm = re.match(r"k(\d+)_lr([0-9.]+)$", cond)
    if not mm:
        continue
    k, lr = int(mm.group(1)), mm.group(2)
    s = series(m, 1, k)
    sm = summarize(s)
    sm["A100"], sm["B100"] = at(s, 100)
    e3[(scen, lr, k)] = sm
print(f"\nE3: {len(e3)} runs read (expected 60)")
check(len(e3) == 60, "E3 expected 60 runs")
bad = n = 0
for r in csv.DictReader(open(os.path.join(RES, "e3_cells.csv"), encoding="utf-8", newline="")):
    n += 1
    lr = r["lr"]
    key = (r["scenario"], lr, int(r["k"]))
    if key not in e3:
        # try formatting variants
        alt = [kk for kk in e3 if kk[0] == key[0] and kk[2] == key[2] and float(kk[1]) == float(lr)]
        key = alt[0] if alt else key
    sm = e3.get(key)
    if sm is None or not (ival(r["first_joint"]) == sm["first_joint"] and ival(r["stable_joint"]) == sm["stable_joint"]
                          and int(r["min_a"]) == sm["min_a"] and int(r["epoch_of_min_a"]) == sm["ep_min_a"]
                          and int(r["A_at_100"]) == sm["A100"] and int(r["B_at_100"]) == sm["B100"]
                          and int(r["final_A"]) == sm["final_A"] and int(r["final_B"]) == sm["final_B"]):
        bad += 1
        print("   mismatch e3", r)
print(f"   derived e3_cells.csv: {n} rows compared, {bad} mismatching")
check(bad == 0, "E3 mismatches")
lrs = sorted({float(k[1]) for k in e3}, reverse=True)
med = {}
for lr in lrs:
    for k in (1, 2, 3, 5, 9):
        vals = [e3[(s, lrs_s, kk)]["stable_joint"] for (s, lrs_s, kk) in e3 if float(lrs_s) == lr and kk == k]
        med[(lr, k)] = statistics.median(vals)
print("   E3 median stable_joint by lr (rows) and k=1,2,3,5,9:")
for lr in lrs:
    print(f"     lr={lr}: {[med[(lr, k)] for k in (1, 2, 3, 5, 9)]}")
V["E3_medians"] = {f"{lr}": [med[(lr, k)] for k in (1, 2, 3, 5, 9)] for lr in lrs}
e3_censored = sum(1 for v in e3.values() if v["stable_joint"] is None)
e3_all_end_10 = all(v["final_A"] == 10 and v["final_B"] == 10 for v in e3.values())
print(f"   E3 censored runs: {e3_censored} of 60; every run ends A=10 and B=10: {e3_all_end_10}")
V["E3_censored"] = e3_censored

# ============================ E5 =================================================================================
e5 = {}
for root in sorted(glob.glob(os.path.join(EXP, "week_2026-10-31", "e5_main_pb*"))):
    pb = int(re.search(r"e5_main_pb(\d+)$", root).group(1))
    for scen_dir in sorted(glob.glob(os.path.join(root, "pb*_s*"))):
        init = int(re.search(r"_s(\d+)$", scen_dir).group(1))
        for cdir in sorted(glob.glob(os.path.join(scen_dir, "*_lr*"))):
            cond = os.path.basename(cdir)
            m = os.path.join(cdir, "metrics.csv")
            if not os.path.isfile(m):
                continue
            mm = re.match(r"(plain|k(\d+))_lr([0-9.]+)$", cond)
            if not mm:
                continue
            plain = mm.group(1) == "plain"
            k = 1 if plain else int(mm.group(2))
            lr = float(mm.group(3))
            s = series(m, 0 if plain else 1, 1 if plain else k)
            sm = summarize(s)
            e5[(pb, init, lr, "plain" if plain else k)] = sm
print(f"\nE5 main: {len(e5)} runs read (expected 270)")
check(len(e5) == 270, "E5 main expected 270 runs")

# cross-check against e5_cells.csv (main rows: noise rows have seed != init? compare on main only)
cells_csv = list(csv.DictReader(open(os.path.join(RES, "e5_cells.csv"), encoding="utf-8", newline="")))
main_rows = [r for r in cells_csv if r["phonebook"] != ""]
bad = n = 0
for r in cells_csv:
    cond = r["condition"]
    mm = re.match(r"(plain|k(\d+))_lr([0-9.]+)$", cond)
    plain = mm.group(1) == "plain"
    kk = "plain" if plain else int(mm.group(2))
    key = (int(r["phonebook"]), int(r["init"]), float(mm.group(3)), kk)
    # main run: shuffle seed equals 42 (default); noise rows have other shuffle seeds -> not in e5 dict
    if int(r["seed"]) != 42:
        continue
    n += 1
    sm = e5.get(key)
    if sm is None or not (ival(r["stable_joint"]) == sm["stable_joint"] and ival(r["first_joint"]) == sm["first_joint"]
                          and int(r["min_a"]) == sm["min_a"] and int(r["epoch_of_min_a"]) == sm["ep_min_a"]
                          and int(r["final_A"]) == sm["final_A"] and int(r["final_B"]) == sm["final_B"]):
        bad += 1
        if bad <= 5:
            print("   mismatch e5", r, sm)
print(f"   derived e5_cells.csv main rows (shuffle seed 42): {n} compared, {bad} mismatching")
check(bad == 0, "E5 main mismatches")
check(n == 270, f"E5 main rows in cells csv expected 270, got {n}")

PBS = (2, 4, 7, 8, 9, 12)
INITS = (42, 123, 999)
KS = (1, 2, 3, 4, 5, 9)


def pb_median(pb, k, lr, field):
    return statistics.median([e5[(pb, i, lr, k)][field] for i in INITS])


print("\nE5 lr=0.001: per-phonebook median (of 3 inits) of updates to stable joint recall:")
med_by_k = {}
for k in KS:
    per = [pb_median(pb, k, 0.001, "stable_joint") for pb in PBS]
    med_by_k[k] = statistics.median(per)
    print(f"   k={k}: per-phonebook {per} -> median over 6 phonebooks {med_by_k[k]}")
V["E5_median_stable_joint"] = {str(k): med_by_k[k] for k in KS}

faster = {}
gain_med = {}
for k in KS[1:]:
    gains = [pb_median(pb, 1, 0.001, "stable_joint") - pb_median(pb, k, 0.001, "stable_joint") for pb in PBS]
    faster[k] = sum(1 for g in gains if g > 0)
    gain_med[k] = statistics.median(gains)
    print(f"   k={k}: gains per phonebook {gains}; faster in {faster[k]} of 6; median gain {gain_med[k]}")
V["E5_faster_phonebooks"] = {str(k): faster[k] for k in faster}
V["E5_median_gain"] = {str(k): gain_med[k] for k in gain_med}

dip = {}
for k in KS:
    per = [pb_median(pb, k, 0.001, "min_a") for pb in PBS]
    dip[k] = statistics.median(per)
print("   dip (fewest A entries recalled), median over phonebooks:", {k: dip[k] for k in KS})
V["E5_dip"] = {str(k): dip[k] for k in KS}

# single-run paired comparisons (18 pairs: phonebook x init)
for k in (2, 3, 9):
    f = t = sl = 0
    gs = []
    for pb in PBS:
        for i in INITS:
            g = e5[(pb, i, 0.001, 1)]["stable_joint"] - e5[(pb, i, 0.001, k)]["stable_joint"]
            gs.append(g)
            if g > 0:
                f += 1
            elif g == 0:
                t += 1
            else:
                sl += 1
    print(f"   single runs k={k} vs k=1: faster {f}, tied {t}, slower {sl}; mean gain {sum(gs)/len(gs):.2f}")
    V[f"E5_single_runs_k{k}"] = dict(faster=f, tied=t, slower=sl, mean_gain=sum(gs) / len(gs))

# updates saved by k=2 in each phonebook
print("   k=2 gain per phonebook (2,4,7,8,9,12):", [pb_median(pb, 1, 0.001, "stable_joint") - pb_median(pb, 2, 0.001, "stable_joint") for pb in PBS])

# plain control
plain_runs = [e5[(pb, i, 0.001, "plain")] for pb in PBS for i in INITS]
print(f"   plain fine-tuning (no copy of A): {len(plain_runs)} runs; final A==0 in {sum(1 for r in plain_runs if r['final_A']==0)}; "
      f"final B==10 in {sum(1 for r in plain_runs if r['final_B']==10)}; joint recall ever reached in {sum(1 for r in plain_runs if r['first_joint'] is not None)}")
V["E5_plain"] = dict(runs=len(plain_runs), A0=sum(1 for r in plain_runs if r["final_A"] == 0),
                     B10=sum(1 for r in plain_runs if r["final_B"] == 10), joint=sum(1 for r in plain_runs if r["first_joint"] is not None))

# sequences processed
print("   sequences processed (median updates x (10+10k)):", {k: med_by_k[k] * (10 + 10 * k) for k in KS})
V["E5_sequences"] = {str(k): med_by_k[k] * (10 + 10 * k) for k in KS}

# other learning rates
for lr, ks in ((0.003, (1, 2, 3, 5)), (0.0003, (1, 2, 3, 5))):
    ms = [statistics.median([pb_median(pb, k, lr, "stable_joint") for pb in PBS]) for k in ks]
    fs = {k: sum(1 for pb in PBS if pb_median(pb, 1, lr, "stable_joint") > pb_median(pb, k, lr, "stable_joint")) for k in ks[1:]}
    gs = {k: statistics.median([pb_median(pb, 1, lr, "stable_joint") - pb_median(pb, k, lr, "stable_joint") for pb in PBS]) for k in ks[1:]}
    print(f"   lr={lr}: medians {ms}; faster than k=1 in {fs}; median gains {gs}")
    V[f"E5_lr{lr}"] = dict(medians=ms, faster=fs, gains=gs)

# two clocks (exploratory)
bsave = {}
for k in KS[1:]:
    per = [pb_median(pb, 1, 0.001, "first_b") - pb_median(pb, k, 0.001, "first_b") for pb in PBS]
    bsave[k] = statistics.median(per)
aclock = {k: statistics.median([e5[(pb, i, 0.001, k)]["a_stay"] for pb in PBS for i in INITS]) for k in KS}
alater = {k: sum(1 for pb in PBS for i in INITS if e5[(pb, i, 0.001, k)]["a_stay"] > e5[(pb, i, 0.001, k)]["first_b"]) for k in KS}
print(f"   B-clock saving vs k=1 (median over phonebooks): {bsave}")
print(f"   A-clock (median over 18 runs): {aclock}")
print(f"   A later than B first complete in (of 18): {alater}")
V["E5_two_clocks"] = dict(b_saving={str(k): bsave[k] for k in bsave}, a_clock={str(k): aclock[k] for k in aclock}, a_later={str(k): alater[k] for k in alater})

# noise arm: runs that differ only in shuffle seed
noise = defaultdict(list)
for root in sorted(glob.glob(os.path.join(EXP, "week_2026-10-31", "e5_noise_seed*"))):
    sd = int(re.search(r"seed(\d+)$", root).group(1))
    for scen_dir in sorted(glob.glob(os.path.join(root, "pb*_s*"))):
        pb = int(re.search(r"pb(\d+)_s", scen_dir).group(1))
        init = int(re.search(r"_s(\d+)$", scen_dir).group(1))
        for cdir in sorted(glob.glob(os.path.join(scen_dir, "k*_lr0.001"))):
            k = int(re.match(r"k(\d+)_", os.path.basename(cdir)).group(1))
            s = series(os.path.join(cdir, "metrics.csv"), 1, k)
            noise[(pb, init, k)].append(summarize(s)["stable_joint"])
for (pb, init, k), v in list(noise.items()):
    noise[(pb, init, k)].append(e5[(pb, init, 0.001, k)]["stable_joint"])  # the main run (shuffle seed 42)
spreads = {key: (max(v) - min(v), len(v)) for key, v in noise.items()}
print(f"   noise arm: {len(spreads)} configurations, runs per configuration {sorted({n for _, n in spreads.values()})}, "
      f"largest spread of stable_joint {max(s for s, _ in spreads.values())}")
V["E5_noise"] = dict(configurations=len(spreads), max_spread=max(s for s, _ in spreads.values()),
                     runs_per_configuration=sorted({n for _, n in spreads.values()}))

# E5 anchor reproduces E3? (compare_with_e3.json written by the runner)
cmp = os.path.join(EXP, "week_2026-10-31", "e5_anchor_e3", "compare_with_e3.json")
if os.path.exists(cmp):
    j = json.load(open(cmp, encoding="utf-8"))
    print("   anchor compare_with_e3.json keys:", list(j)[:8] if isinstance(j, dict) else type(j))
    V["E5_anchor_compare"] = {k: (v if not isinstance(v, (list, dict)) else f"<{type(v).__name__} {len(v)}>") for k, v in j.items()} if isinstance(j, dict) else None

V["problems"] = problems
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(V, f, indent=1, default=str)
print("\nPROBLEMS:", problems if problems else "none")
print("wrote", OUT)
