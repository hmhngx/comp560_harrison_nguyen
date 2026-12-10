"""Recompute the September numbers (sweep_lr Part 1 and Part 7, and the week-of-Sept-30 bounded replay pilot) from RAW files.

Raw: sweep_lr/*/metrics.csv (final row), week_2026-09-30/**/*.evaluation.json (strict generation counts).
Derived (cross-check only): week_2026-09-30/**/summary.csv. Stdlib only.
"""
import csv, glob, json, os

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SW = os.path.join(REPO, "phonebook", "sweep_lr")
WK = os.path.join(REPO, "phonebook", "experiments", "week_2026-09-30")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verified_pilot.json")
problems = []
V = {}


def check(c, m):
    if not c:
        problems.append(m)
        print("  !! PROBLEM:", m)


def last_row(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    return rows


# ---- sweep_lr Part 1: the 12 original runs (final logged epoch) ----------------------------------------------
part1 = {}
for d in ("out_lr_0.0001", "out_lr_0.0003", "out_lr_0.001", "out_lr_0.003", "out_lr_0.01", "diag_lr_0.0001_e500",
          "fine_lr_0.00012", "fine_lr_0.00015", "fine_lr_0.00018", "fine_lr_0.00021", "fine_lr_0.00025", "fine_lr_0.0003"):
    rows = last_row(os.path.join(SW, d, "metrics.csv"))
    rows = [r for r in rows if r["Val Seq Acc"] != "N/A"]
    r = rows[-1]
    part1[d] = dict(epoch=int(r["Epoch"]), val_tok=float(r["Val Token Acc"]), val_seq=float(r["Val Seq Acc"]))
    print(f"{d:>22}: epoch {r['Epoch']:>4}  Val Token Acc {float(r['Val Token Acc'])*100:6.2f}%  Val Seq Acc {float(r['Val Seq Acc'])*100:6.2f}%")
V["part1"] = part1
expect = {"out_lr_0.0001": (93.85, 50.0), "out_lr_0.0003": (64.62, 0.0), "out_lr_0.001": (41.54, 0.0),
          "out_lr_0.003": (30.77, 0.0), "out_lr_0.01": (22.31, 0.0), "diag_lr_0.0001_e500": (65.38, 0.0),
          "fine_lr_0.00012": (65.38, 0.0), "fine_lr_0.00015": (63.85, 0.0), "fine_lr_0.00018": (60.0, 0.0),
          "fine_lr_0.00021": (58.46, 0.0), "fine_lr_0.00025": (57.69, 0.0), "fine_lr_0.0003": (56.92, 0.0)}
for d, (tok, seq) in expect.items():
    check(abs(part1[d]["val_tok"] * 100 - tok) < 0.006 and abs(part1[d]["val_seq"] * 100 - seq) < 0.006, f"Part 1 table mismatch for {d}")
print("Part 1 table (12 runs) matches the README: ", not problems)

# ---- sweep_lr/seeded: L2-SP full retention thresholds per checkpoint (lr 0.0001, 100 epochs) ----------------------
seeded = {}
for p in sorted(glob.glob(os.path.join(SW, "seeded", "lr0.0001_ep100_seed42*_l2sp*", "metrics.csv"))):
    name = os.path.basename(os.path.dirname(p))
    lam = float(name.split("_l2sp")[1].split("_")[0])
    ck = "seed42"
    if "phaseA_seed123" in name:
        ck = "seed123"
    elif "phaseA_seed999" in name:
        ck = "seed999"
    rows = [r for r in last_row(p) if r["Val Seq Acc"] != "N/A"]
    r = rows[-1]
    seeded[(ck, lam, "finegrained" in name)] = dict(epoch=int(r["Epoch"]), val_seq=float(r["Val Seq Acc"]), train_tok=float(r["Train Token Acc"]))
# add baselines (lambda = 0) for each checkpoint
for ck, nm in (("seed42", "lr0.0001_ep100_seed42"), ("seed123", "lr0.0001_ep100_seed123")):
    p = os.path.join(SW, "seeded", nm, "metrics.csv")
    if os.path.exists(p):
        rows = [r for r in last_row(p) if r["Val Seq Acc"] != "N/A"]
        seeded[(ck, 0.0, False)] = dict(epoch=int(rows[-1]["Epoch"]), val_seq=float(rows[-1]["Val Seq Acc"]), train_tok=float(rows[-1]["Train Token Acc"]))
by_ck = {}
for (ck, lam, fine), v in seeded.items():
    by_ck.setdefault(ck, {})[lam] = v
smallest_full = {}
for ck, dd in by_ck.items():
    lams = sorted(dd)
    print(f"{ck}: " + ", ".join(f"{l:g}->{dd[l]['val_seq']*100:.0f}%" for l in lams))
    full = [l for l in lams if abs(dd[l]["val_seq"] - 1.0) < 1e-9]
    smallest_full[ck] = full[0] if full else None
print("smallest lambda with 100% exact retention of A (tested grid):", smallest_full)
V["L2SP_smallest_lambda_full_retention"] = {k: v for k, v in smallest_full.items()}
V["L2SP_val_seq_by_ckpt"] = {ck: {str(l): dd[l]["val_seq"] for l in sorted(dd)} for ck, dd in by_ck.items()}

# ---- week of Sept 30: strict generation counts from raw evaluation.json files -----------------------------------------
def gen_counts(path):
    ev = json.load(open(path, encoding="utf-8"))
    A = ev["books"]["A"]
    B = ev["books"]["B"]
    tfB = B["teacher_forced"]
    return dict(A=A["generation"]["correct"], A_total=A["generation"]["total"], B=B["generation"]["correct"],
                B_total=B["generation"]["total"],
                B_tok=tfB["token_correct"] / tfB["token_total"])


pilot = {}
for sub in ("run_2026-10-04", "replication_phaseA_seed123", "replication_phaseA_seed999"):
    sm = {r["condition"]: r for r in csv.DictReader(open(os.path.join(WK, sub, "summary.csv"), newline="", encoding="utf-8"))}
    for cond, r in sm.items():
        ep = os.path.join(WK, sub, cond + ".evaluation.json")
        check(os.path.exists(ep), f"missing evaluation file {ep}")
        g = gen_counts(ep)
        ok = (g["A"] == int(r["A_generation_correct"]) and g["B"] == int(r["B_generation_correct"])
              and g["A_total"] == int(r["A_total"]) and g["B_total"] == int(r["B_total"])
              and abs(g["B_tok"] - float(r["B_token_accuracy"])) < 1e-9)
        check(ok, f"summary.csv disagrees with raw evaluation for {sub}/{cond}: {g} vs {r}")
        pilot[f"{sub}/{cond}"] = g
for k, g in pilot.items():
    print(f"{k:>62}: A {g['A']}/{g['A_total']}  B {g['B']}/{g['B_total']}  B token acc {g['B_tok']*100:.2f}%")
V["pilot"] = pilot

# the replay pilot runs' own metrics.csv (Train Seq Acc = all 20 training sequences)
for sub, cond in (("run_2026-10-04", "replay_lr0.0001_ep100"), ("run_2026-10-04", "replay_lr0.0001_ep500"),
                  ("run_2026-10-04", "replay_lr0.001_ep100"), ("run_2026-10-04", "joint_lr0.001_ep100")):
    rows = [r for r in last_row(os.path.join(WK, sub, cond, "metrics.csv")) if r["Train Seq Acc"] != "N/A"]
    print(f"  metrics.csv {cond}: final epoch {rows[-1]['Epoch']}, Train Seq Acc {rows[-1]['Train Seq Acc']}, Val Seq Acc {rows[-1]['Val Seq Acc']}")

V["problems"] = problems
json.dump(V, open(OUT, "w", encoding="utf-8"), indent=1, default=str)
print("\nPROBLEMS:", problems if problems else "none")
print("wrote", OUT)
