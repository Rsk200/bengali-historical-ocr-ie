#!/usr/bin/env python3
"""
Computes official Independent Reviewer Audit metrics once the human reviewer
fills in the 'reviewer_decision' column (ACCEPT / MODIFY_BOUNDARY / MODIFY_TYPE / REJECT)
in random_sample_10pages_audit.csv.
"""
import json
from pathlib import Path
import sys
import pandas as pd

AUDIT_CSV = Path(__file__).resolve().parent / "random_sample_10pages_audit.csv"


def main():
    csv_p = Path(sys.argv[1]) if len(sys.argv) > 1 else AUDIT_CSV
    df = pd.read_csv(csv_p, encoding="utf-8-sig")
    dec = df["reviewer_decision"].fillna("").astype(str).str.strip().str.upper()
    reviewed = df[dec != ""].copy()

    if reviewed.empty:
        print("Notice: No rows filled yet in 'reviewer_decision'. Fill ACCEPT / MODIFY_BOUNDARY / MODIFY_TYPE / REJECT and re-run.")
        return

    reviewed["dec_norm"] = dec[dec != ""]
    n_total = len(reviewed)
    n_accept = int((reviewed["dec_norm"] == "ACCEPT").sum())
    n_mod_b = int((reviewed["dec_norm"] == "MODIFY_BOUNDARY").sum())
    n_mod_t = int((reviewed["dec_norm"] == "MODIFY_TYPE").sum())
    n_reject = int((reviewed["dec_norm"] == "REJECT").sum())

    exact_acc = round(100.0 * n_accept / n_total, 2)
    relaxed_acc = round(100.0 * (n_accept + n_mod_b) / n_total, 2)

    by_cat = {}
    for cat, g in reviewed.groupby("annotation_level"):
        c_tot = len(g)
        c_acc = int((g["dec_norm"] == "ACCEPT").sum())
        by_cat[cat] = {"audited": c_tot, "accepted_exact": c_acc, "exact_validity_pct": round(100.0 * c_acc / c_tot, 2)}

    summary = {
        "n_pages_audited": int(reviewed["page_id"].nunique()),
        "n_items_audited": n_total,
        "accepted_exact": n_accept,
        "modified_boundary": n_mod_b,
        "modified_type": n_mod_t,
        "rejected": n_reject,
        "exact_audit_validity_pct": exact_acc,
        "relaxed_audit_validity_pct": relaxed_acc,
        "by_annotation_level": by_cat,
    }
    out_json = csv_p.parent / "independent_audit_results.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
