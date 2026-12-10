"""Recompute the October partial-replay development table (300 updates) from RAW evaluation-0300.json files.
Cross-check against docs/review-2026-10-20/partial-replay-results-v2/endpoints.csv (derived). Stdlib only."""
import csv, json, os

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ROOT = os.path.join(REPO, "phonebook", "experiments", "partial_replay_development_v1", "prepared")
EP = os.path.join(REPO, "phonebook", "docs", "review-2026-10-20", "partial-replay-results-v2", "endpoints.csv")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verified_partial.json")
problems = []
V = {}
conds = ["plain_b", "partial_m1_seed1701", "partial_m2_seed1701", "partial_m5_seed1701", "full_replay", "fresh_joint"]
for c in conds:
    d = json.load(open(os.path.join(ROOT, c, "evaluation-0300.json"), encoding="utf-8"))
    parts = d["evaluation"]["partitions"]
    def g(name):
        if name not in parts:
            return None
        gen = parts[name]["generation"]
        return (gen["correct"], gen["total"])
    row = dict(updates=d["work"]["updates"], seqs=d["work"]["training_sequences"], A_all=g("A_all"), A_replayed=g("A_replayed"),
               A_unreplayed=g("A_unreplayed"), A_probe=g("A_probe"), B=g("B"), probe_exposed=d["evaluation"]["probe_exposed"])
    V[c] = row
    print(f"{c:>22}: updates {row['updates']} seqs {row['seqs']}  A_all {row['A_all']}  replayed {row['A_replayed']}  unreplayed {row['A_unreplayed']}  probe {row['A_probe']}  B {row['B']}  probe_exposed {row['probe_exposed']}")

# cross-check with endpoints.csv primary rows
bad = 0
for r in csv.DictReader(open(EP, newline="", encoding="utf-8")):
    if r["endpoint"] != "primary":
        continue
    row = V[r["condition"]]
    def pair(c, t):
        return None if r[c] == "" and r[t] in ("", "0") and False else (int(r[c]), int(r[t])) if r[c] != "" else None
    ok = (row["updates"] == int(r["updates"]) and row["seqs"] == int(r["training_sequences"])
          and row["A_all"] == (int(r["A_all_correct"]), int(r["A_all_total"]))
          and row["B"] == (int(r["B_correct"]), int(r["B_total"]))
          and row["A_probe"] == (int(r["A_probe_correct"]), int(r["A_probe_total"])))
    if r["A_unreplayed_total"] not in ("", "0"):
        ok = ok and row["A_unreplayed"] == (int(r["A_unreplayed_correct"]), int(r["A_unreplayed_total"]))
    if r["A_replayed_total"] not in ("", "0"):
        ok = ok and row["A_replayed"] == (int(r["A_replayed_correct"]), int(r["A_replayed_total"]))
    if not ok:
        bad += 1
        print("  !! mismatch", r["condition"], r, row)
        problems.append("mismatch " + r["condition"])
print("endpoints.csv primary rows compared:", len(conds), "mismatches:", bad)
V["problems"] = problems
json.dump(V, open(OUT, "w", encoding="utf-8"), indent=1, default=str)
print("PROBLEMS:", problems if problems else "none")
