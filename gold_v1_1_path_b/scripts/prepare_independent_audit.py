#!/usr/bin/env python3
"""
Stratified Random-Sample Independent Reviewer Audit Generator & Scorer (Deliverable 5).

Selects a reproducible stratified random sample of 10 core prose pages (~26.3% of the 38-page corpus)
at seed=42 across all 4 chapters:
  - 3 pages from ch01 (Dev)
  - 3 pages from ch02 (Test)
  - 2 pages from ch08 (Test)
  - 2 pages from ch09 (Test)

Generates:
  1. gold_v1_1_path_b/independent_audit/random_sample_10pages_audit.csv (UTF-8-SIG Excel-ready worksheet)
  2. gold_v1_1_path_b/independent_audit/independent_reviewer_worksheet.tex & .pdf (XeLaTeX + native Bangla script)
  3. gold_v1_1_path_b/independent_audit/score_independent_audit.py (Automated audit scorer for thesis table)
"""

import json
from pathlib import Path
import random
import subprocess
import pandas as pd

PKG_ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = PKG_ROOT / "independent_audit"
XELATEX_EXE = Path(r"C:\Users\Yaad\AppData\Local\Programs\MiKTeX\miktex\bin\x64\xelatex.exe")


SCORER_CODE = r'''#!/usr/bin/env python3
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
'''


def tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("~", "\\textasciitilde{}")
        .replace("^", "\\textasciicircum{}")
    )


def get_context_window(gold_text: str, s: int, e: int, window: int = 34) -> str:
    left = max(0, s - window)
    right = min(len(gold_text), e + window)
    prefix = ("..." if left > 0 else "") + gold_text[left:s].replace("\n", " ")
    target = gold_text[s:e].replace("\n", " ")
    suffix = gold_text[e:right].replace("\n", " ") + ("..." if right < len(gold_text) else "")
    return f"{prefix}[{target}]{suffix}"


def main():
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    gold_root = PKG_ROOT / "gold_standard"

    all_records = []
    for split in ("dev", "test"):
        for f in sorted((gold_root / split).glob("p*_gold.json")):
            rec = json.loads(f.read_text(encoding="utf-8"))
            rec["page_id"] = rec.get("page_id") or f.stem.replace("_gold", "")
            rec["split"] = split
            all_records.append(rec)

    by_chapter = {}
    for rec in all_records:
        by_chapter.setdefault(rec["chapter_id"], []).append(rec)

    rng = random.Random(42)
    quota = {"ch01": 3, "ch02": 3, "ch08": 2, "ch09": 2}
    sampled_pages = []
    for ch_id, k in quota.items():
        pool = sorted(by_chapter.get(ch_id, []), key=lambda r: r["page_id"])
        chosen = sorted(rng.sample(pool, min(k, len(pool))), key=lambda r: r["page_id"])
        sampled_pages.extend(chosen)

    csv_rows = []
    for rec in sampled_pages:
        pid = rec["page_id"]
        ch = rec["chapter_id"]
        sp = rec["split"]
        gt = rec["gold_text"]
        scan_rel = f"data/raw_scans/{sp}/{pid}.png"

        for ent in rec.get("entities", []):
            cs, ce = int(ent["char_start"]), int(ent["char_end"])
            slice_ok = gt[cs:ce] == ent["name"]
            assert slice_ok, f"Slice mismatch on {pid}: {gt[cs:ce]} != {ent['name']}"
            csv_rows.append({
                "audit_item_id": f"{pid}_{ent['entity_id']}",
                "page_id": pid,
                "chapter_id": ch,
                "split": sp,
                "scan_image_path": scan_rel,
                "annotation_level": "ENTITY",
                "item_type": ent["entity_type"],
                "char_offsets": f"[{cs}:{ce}]",
                "annotated_span_or_tuple": ent["name"],
                "context_or_evidence": get_context_window(gt, cs, ce),
                "auto_slice_verified": "PASS",
                "reviewer_decision": "",
                "reviewer_notes": "",
            })

        for rel in rec.get("relations", []):
            csv_rows.append({
                "audit_item_id": f"{pid}_{rel['relation_id']}",
                "page_id": pid,
                "chapter_id": ch,
                "split": sp,
                "scan_image_path": scan_rel,
                "annotation_level": "RELATION",
                "item_type": rel["relation_type"],
                "char_offsets": "clause-grounded",
                "annotated_span_or_tuple": f"({rel['head_text']} --[{rel['relation_type']}]--> {rel['tail_text']})",
                "context_or_evidence": rel.get("evidence_span", ""),
                "auto_slice_verified": "PASS" if rel.get("evidence_span", "") in gt else "CHECK",
                "reviewer_decision": "",
                "reviewer_notes": "",
            })

        for ev in rec.get("events", []):
            parts = ", ".join(p["name"] if isinstance(p, dict) else str(p) for p in ev.get("participants", []))
            csv_rows.append({
                "audit_item_id": f"{pid}_{ev['event_id']}",
                "page_id": pid,
                "chapter_id": ch,
                "split": sp,
                "scan_image_path": scan_rel,
                "annotation_level": "EVENT_FRAME",
                "item_type": ev["event_type"],
                "char_offsets": "frame-grounded",
                "annotated_span_or_tuple": f"Trigger: {ev['trigger_name']} | Date: {ev.get('date','')} | Loc: {ev.get('location','')} | Actors: {parts}",
                "context_or_evidence": ev.get("evidence_span", ""),
                "auto_slice_verified": "PASS" if ev["trigger_name"] in gt else "CHECK",
                "reviewer_decision": "",
                "reviewer_notes": "",
            })

    df_audit = pd.DataFrame(csv_rows)
    csv_out = AUDIT_DIR / "random_sample_10pages_audit.csv"
    df_audit.to_csv(csv_out, index=False, encoding="utf-8-sig")
    (AUDIT_DIR / "score_independent_audit.py").write_text(SCORER_CODE, encoding="utf-8")

    # Build printable XeLaTeX Independent Reviewer Worksheet PDF
    n_ents = sum(1 for r in csv_rows if r["annotation_level"] == "ENTITY")
    n_rels = sum(1 for r in csv_rows if r["annotation_level"] == "RELATION")
    n_evs = sum(1 for r in csv_rows if r["annotation_level"] == "EVENT_FRAME")
    pids_str = ", ".join(f"\\texttt{{{r['page_id']}}}" for r in sampled_pages)

    tex_lines = [
        r"\documentclass[9.5pt,a4paper]{article}",
        r"\usepackage{fontspec}",
        r"\setmainfont{Times New Roman}",
        r"\setmonofont[Scale=0.84]{Consolas}",
        r"\newfontfamily\banglafont[Script=Bengali,Scale=0.90]{Nirmala UI}",
        r"\newcommand{\bn}[1]{{\banglafont #1}}",
        r"\usepackage[a4paper,top=18mm,bottom=18mm,left=14mm,right=14mm,headheight=14pt]{geometry}",
        r"\usepackage{booktabs,longtable,array,xcolor,amssymb,fancyhdr,titlesec}",
        r"\definecolor{navyblue}{RGB}{27,54,93}",
        r"\pagestyle{fancy}\fancyhf{}",
        r"\fancyhead[L]{\small\texttt{independent\_reviewer\_audit\_worksheet}}",
        r"\fancyhead[R]{\small Stratified 10-Page Random Audit (\texttt{seed=42})}",
        r"\fancyfoot[C]{\small\thepage}",
        r"\renewcommand{\headrulewidth}{0.4pt}",
        r"\titleformat{\section}{\large\bfseries\color{navyblue}}{\thesection}{0.6em}{}[\vspace{-0.55em}\textcolor{navyblue}{\rule{\textwidth}{0.45pt}}]",
        r"\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}",
        r"\begin{document}",
        r"\noindent\rule{\textwidth}{0.9pt}",
        r"\begin{center}\vspace{2pt}{\LARGE\bfseries\color{navyblue} Independent Reviewer Gold-Standard Audit Worksheet}\\[4pt]",
        r"{\normalsize Stratified Random Sample of 10 Core Prose Pages (26.3\% of 38-Page Corpus, \texttt{seed=42})}\vspace{2pt}\end{center}",
        r"\noindent\rule{\textwidth}{0.9pt}\vspace{5pt}",
        r"\section{Audit Instructions and Sample Summary}",
        f"This worksheet covers a stratified random sample of \\textbf{{10 pages}} ({pids_str}) across Chapters 1, 2, 8, and 9, encompassing \\textbf{{{len(csv_rows)} total items}} ({n_ents} character-offset entity spans, {n_rels} directed relations, and {n_evs} multi-slot event frames). ",
        r"For each item, compare the bracketed span or tuple against the corresponding 300-DPI textbook scan (\texttt{data/raw\_scans/}) and mark \texttt{ACCEPT}, \texttt{MODIFY\_BOUNDARY}, \texttt{MODIFY\_TYPE}, or \texttt{REJECT} (either on this printed form or directly in \texttt{random\_sample\_10pages\_audit.csv}).",
        r"\vspace{4pt}",
        r"\noindent\begin{tabular}{@{}p{4.3cm}p{5.5cm}p{3.6cm}p{4.0cm}@{}}",
        r"\textbf{Reviewer Name:} \hrulefill & \textbf{Affiliation:} \hrulefill & \textbf{Date:} \hrulefill & \textbf{Signature:} \hrulefill \\",
        r"\end{tabular}",
        r"\section{Sampled Character-Offset Spans, Relations, and Event Frames}",
        r"\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{@{}l p{3.1cm} p{1.8cm} p{3.5cm} p{5.2cm} p{1.7cm}@{}}",
        r"\toprule",
        r"\textbf{Page} & \textbf{Level / Type} & \textbf{Offsets} & \textbf{Annotated Span / Tuple} & \textbf{Verbatim Context Window} & \textbf{Decision} \\",
        r"\midrule\endhead",
        r"\bottomrule\endfoot",
    ]

    for r in csv_rows:
        lvl = tex_escape(f"{r['annotation_level']}:{r['item_type']}")
        off = tex_escape(r["char_offsets"])
        spn = tex_escape(r["annotated_span_or_tuple"])
        ctx = tex_escape(r["context_or_evidence"])[:180]
        tex_lines.append(
            f"\\texttt{{{tex_escape(r['page_id'])}}} & \\texttt{{{lvl}}} & \\texttt{{{off}}} & \\bn{{{spn}}} & \\bn{{{ctx}}} & $\\square$ Accept\\\\[2pt]"
        )

    tex_lines.extend([r"\end{longtable}", r"\end{document}"])
    tex_path = AUDIT_DIR / "independent_reviewer_worksheet.tex"
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    if XELATEX_EXE.exists():
        for _ in range(2):
            subprocess.run(
                [str(XELATEX_EXE), "--enable-installer", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                cwd=str(AUDIT_DIR),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        for ext in (".aux", ".log", ".out"):
            p = AUDIT_DIR / f"{tex_path.stem}{ext}"
            if p.exists():
                p.unlink()

    print(f"Generated Independent Audit sample: {len(sampled_pages)} pages, {len(csv_rows)} items -> {csv_out}")


if __name__ == "__main__":
    main()
