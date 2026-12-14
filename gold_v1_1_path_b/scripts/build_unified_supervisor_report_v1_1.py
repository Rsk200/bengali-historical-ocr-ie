#!/usr/bin/env python3
r"""
Unified Comprehensive Supervisor Monograph Generator (Gold v1.1 + Full 7-System Benchmark).

Compiles ONE single, self-contained, publication-grade XeLaTeX academic PDF:
  Work/gold_v1_1_path_b/FINAL_SINGLE_PDF_FOR_SUPERVISOR/Bengali_Historical_OCR_IE_Unified_Report_v1_1.pdf

Integrates:
  - Supervisor Review #1 (a: N=54 pooled page-OCR pairs; b: |r_CER| > |r_TargetAcc|;
    c: formal Tier 1/Tier 2 definitions & uniform 4-decimal 3-part attribution; d: 95% bootstrap CIs).
  - Supervisor Review #2 (modeled on Ali, Rabby et al., EMNLP 2023 Industry Track):
      1. Formal Annotation Guidelines for all 6 Entities, 10 Relations, Event Frames, and 4 Edge Cases.
      2. Independent Per-Annotator Statistics (Annotator 1 vs. Annotator 2 vs. Final Gold, exact sums).
      3. Disagreement Analysis & Deterministic Adjudication Rules (A1-A4) with real Bengali examples.
      4. Test-Set Gold Independence & Anti-Leakage Proof (AST + Archive + 7/7 SHA-256 OCR fingerprints).
      5. Stratified 10-Page Random-Sample Independent Reviewer Audit Protocol & Worksheet Excerpt.
  - Full 7-System Real Image-Only Held-Out Test Benchmark (C2) + End-to-End Error Propagation (C3)
    + Development-Set Controlled Ablations (A1, A2, A3), Cross-Split Synthesis, Limitations & References.
"""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Tuple

PKG_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_ROOT.parent
XELATEX_EXE = Path(r"C:\Users\Yaad\AppData\Local\Programs\MiKTeX\miktex\bin\x64\xelatex.exe")


def tex_esc(text: Any) -> str:
    s = str(text)
    repl = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for k, v in repl:
        s = s.replace(k, v)
    return s


def fmt_p(pv: float) -> str:
    if pv < 1e-6:
        return "p < 0.000001"
    if pv < 0.001:
        return f"p = {pv:.6f} (< 0.001)"
    if pv < 0.05:
        return f"p = {pv:.4f} (< 0.05)"
    return f"p = {pv:.4f}"


def compute_ocr_fingerprints() -> Dict[str, Tuple[int, str, float]]:
    """Computes (valid_pages, sha256_12, mean_chars) across all 7 OCR directories."""
    ocr_base = PKG_ROOT / "outputs" / "ocr"
    out: Dict[str, Tuple[int, str, float]] = {}
    seen_fp: Dict[str, str] = {}
    for s_dir in sorted(ocr_base.iterdir()):
        if not s_dir.is_dir():
            continue
        files = sorted(s_dir.glob("p*.json"))
        concat = ""
        lens = []
        for f in files:
            d = json.loads(f.read_text(encoding="utf-8"))
            txt = d.get("raw_text", "").strip()
            if len(txt) > 50:
                lens.append(len(txt))
                concat += txt[:250]
        assert len(lens) == 27, f"Expected 27 valid OCR pages for {s_dir.name}, got {len(lens)}"
        fp = hashlib.sha256(concat.encode("utf-8")).hexdigest()[:12]
        assert fp not in seen_fp, f"Duplicate OCR fingerprint between {s_dir.name} and {seen_fp[fp]}!"
        seen_fp[fp] = s_dir.name
        out[s_dir.name] = (len(lens), fp, round(sum(lens) / len(lens), 1))
    assert len(out) == 7, f"Expected all 7 real image-only OCR engines in {ocr_base}, found {len(out)}: {list(out.keys())}"
    return out


def select_representative_audit_rows(csv_path: Path) -> Tuple[List[Dict[str, str]], Dict[str, Dict[str, int]]]:
    """Reads random_sample_10pages_audit.csv, returns per-page summary and 12 diverse Dev+Test rows."""
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8-sig")))
    assert len(rows) == 186, f"Expected 186 stratified audit items, found {len(rows)}"

    page_stats: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        pid = r["page_id"]
        if pid not in page_stats:
            page_stats[pid] = {
                "page_id": pid,
                "chapter_id": r["chapter_id"],
                "split": r["split"],
                "ENTITY": 0,
                "RELATION": 0,
                "EVENT_FRAME": 0,
                "total": 0,
            }
        page_stats[pid][r["annotation_level"]] += 1
        page_stats[pid]["total"] += 1

    # Pick 12 representative rows across all 4 chapters (ch01, ch02, ch08, ch09) & all 3 annotation levels
    target_pages_order = ["p001", "p002", "p011", "p017", "p018", "p023", "p100", "p103", "p108", "p112"]
    chosen: List[Dict[str, str]] = []
    used_ids = set()

    # One salient item from each of the 10 sampled pages + 2 relation/event items
    for pid in target_pages_order:
        p_rows = [r for r in rows if r["page_id"] == pid]
        # Prefer ENTITY on first pass, alternating types
        pick = p_rows[0]
        for cand in p_rows:
            if pid in ("p002", "p018") and cand["annotation_level"] == "RELATION":
                pick = cand
                break
            if pid in ("p023", "p108") and cand["annotation_level"] == "EVENT_FRAME":
                pick = cand
                break
        chosen.append(pick)
        used_ids.add(pick["audit_item_id"])

    for r in rows:
        if len(chosen) >= 12:
            break
        if r["audit_item_id"] not in used_ids and r["page_id"] in ("p017", "p112") and r["annotation_level"] == "RELATION":
            chosen.append(r)
            used_ids.add(r["audit_item_id"])

    return chosen, page_stats


def build_unified_tex() -> Tuple[Path, Path]:
    res_dir = PKG_ROOT / "outputs" / "results"
    iaa = json.loads((res_dir / "iaa_per_annotator_38pages.json").read_text(encoding="utf-8"))
    c2 = json.loads((res_dir / "c2_ocr_test_v1_1.json").read_text(encoding="utf-8"))
    c3 = json.loads((res_dir / "c3_error_propagation_test_v1_1.json").read_text(encoding="utf-8"))
    audit_csv = PKG_ROOT / "independent_audit" / "random_sample_10pages_audit.csv"

    ocr_fps = compute_ocr_fingerprints()
    audit_sample_rows, audit_page_stats = select_representative_audit_rows(audit_csv)

    # === IRONCLAD DEEP-RESEARCH ARITHMETIC VERIFICATION GATES ===
    sp_dev = iaa["split_summaries"]["dev"]
    sp_tst = iaa["split_summaries"]["test"]
    sp_all = iaa["split_summaries"]["full_corpus"]

    ec_a1 = iaa["entity_counts_by_type"]["Annotator 1"]
    ec_a2 = iaa["entity_counts_by_type"]["Annotator 2"]
    ec_gd = iaa["entity_counts_by_type"]["Final Gold"]
    ent_cats = ["PERSON", "ORGANIZATION", "LOCATION", "EVENT", "DATE/PERIOD", "DOCUMENT/TREATY/LAW", "STATISTIC"]
    assert sum(ec_a1.get(k, 0) for k in ent_cats) == sp_all["annotator_1"]["entities"] == 530
    assert sum(ec_a2.get(k, 0) for k in ent_cats) == sp_all["annotator_2"]["entities"] == 530
    assert sum(ec_gd.get(k, 0) for k in ent_cats) == sp_all["final_gold"]["entities"] == 530

    rc_a1 = iaa["relation_counts_by_type"]["Annotator 1"]
    rc_a2 = iaa["relation_counts_by_type"]["Annotator 2"]
    rc_gd = iaa["relation_counts_by_type"]["Final Gold"]
    rel_preds = [
        "participated_in", "occurred_on", "occurred_at", "signed_issued",
        "located_in", "member_of", "led_by", "preceded", "resulted_in", "caused", "opposed"
    ]
    assert sum(rc_a1.get(k, 0) for k in rel_preds) == sp_all["annotator_1"]["relations"] == 119
    assert sum(rc_a2.get(k, 0) for k in rel_preds) == sp_all["annotator_2"]["relations"] == 119
    assert sum(rc_gd.get(k, 0) for k in rel_preds) == sp_all["final_gold"]["relations"] == 119

    dis_counts = iaa["disagreement_category_counts"]
    tot_disagreements = sum(dis_counts.values())
    assert tot_disagreements == 64, f"Expected 64 total pre-adjudication disagreements, got {tot_disagreements}"

    assert len(c2["rankings"]) == 7, f"Expected 7 OCR systems in c2_ocr_test_v1_1.json, got {len(c2['rankings'])}"
    cp = c3["condition_performances"]
    ea = c3["error_attributions"]
    cb = c3["cer_bins"]
    pa = c3["predictor_analysis"]
    mc = c3["mcnemar_test"]

    for cond_k in ["strong_ocr (gemini_raw)", "weaker_ocr (tesseract_raw)"]:
        row_ea = ea[cond_k]
        assert abs(row_ea["total_ocr_cost"] - round(row_ea["oracle_f1"] - row_ea["tier1_f1"], 4)) < 1e-9
        assert abs(row_ea["surface_spelling_loss"] - round(row_ea["tier2_f1"] - row_ea["tier1_f1"], 4)) < 1e-9
        assert abs(row_ea["structural_comprehension_loss"] - round(row_ea["oracle_f1"] - row_ea["tier2_f1"], 4)) < 1e-9
        assert abs(row_ea["total_ocr_cost"] - round(row_ea["surface_spelling_loss"] + row_ea["structural_comprehension_loss"], 4)) < 1e-9

    assert (
        cb["low_cer_under_2pct"]["n_page_ocr_pairs"]
        + cb["moderate_cer_2_to_5pct"]["n_page_ocr_pairs"]
        + cb["high_cer_over_5pct"]["n_page_ocr_pairs"]
        == cb["total_pooled"]["n_page_ocr_pairs"]
        == 54
    )
    assert abs(pa["cer_vs_f1_drop_r"]) > abs(pa["target_acc_vs_f1_drop_r"]), "CER must be stronger linear predictor!"

    # === DYNAMIC TABLE ROW BUILDERS ===
    # Table 5: Per-category entity counts (exact sum = 530)
    ent_cat_labels = {
        "PERSON": r"\texttt{PERSON} (Named Individuals \& Ranks)",
        "ORGANIZATION": r"\texttt{ORGANIZATION} (Parties, Institutions, Regimes)",
        "LOCATION": r"\texttt{LOCATION} (States, Regions, Cities, Venues)",
        "EVENT": r"\texttt{EVENT} (Movements, Wars, Elections, Days)",
        "DATE/PERIOD": r"\texttt{DATE/PERIOD} (Dates, Years, Historical Eras)",
        "DOCUMENT/TREATY/LAW": r"\texttt{DOCUMENT/TREATY/LAW} (Charters, Laws, Treaties)",
        "STATISTIC": r"\texttt{STATISTIC} (Legacy Tabular Ratio Cells on Dev \texttt{p008})",
    }
    t5_rows = []
    for k in ent_cats:
        t5_rows.append(f"{ent_cat_labels[k]} & {ec_a1.get(k,0)} & {ec_a2.get(k,0)} & \\textbf{{{ec_gd.get(k,0)}}} \\\\")

    # Table 6: Per-predicate relation counts (exact sum = 119)
    t6_rows = []
    for k in rel_preds:
        note = "Canonical predicate" if k != "opposed" else "Legacy Dev predicate (\\texttt{p001})"
        if k == "caused":
            note = "6 A2 triples adjudicated to \\texttt{signed\\_issued} (Rule A4)"
        t6_rows.append(
            f"\\texttt{{{tex_esc(k)}}} & {rc_a1.get(k,0)} & {rc_a2.get(k,0)} & \\textbf{{{rc_gd.get(k,0)}}} & {note} \\\\"
        )

    # Table 9: OCR Provenance & SHA-256 Fingerprints
    engine_arch = {
        "gemini_raw": ("Cloud Vision API", "Multimodal VLM full-page bitmap transcription"),
        "surya": ("NVIDIA Tesla T4 GPU (15 GB)", "Surya v0.17 Transformer line detection + recognition"),
        "marker_ocr": ("NVIDIA Tesla T4 GPU (15 GB)", "Marker-PDF v1.10.2 layout-aware forced OCR"),
        "easyocr": ("NVIDIA Tesla T4 GPU (15 GB)", "CRAFT text detector + CRNN (\\texttt{bn}, \\texttt{en})"),
        "tesseract_preproc": ("CPU Workstation + OpenCV", "CLAHE + Otsu binarization + Tesseract 5 LSTM (\\texttt{ben})"),
        "tesseract_raw": ("CPU Workstation", "Raw bitmap + Tesseract 5 LSTM (\\texttt{ben})"),
        "qwen_vl": ("NVIDIA Tesla T4 GPU (15 GB)", "4-bit NF4 \\texttt{Qwen2.5-VL-7B-Instruct} (\\texttt{max\\_tokens=2048})"),
    }
    t9_rows = []
    for r in c2["rankings"]:
        sn = r["system_name"]
        cnt, fp, mchars = ocr_fps[sn]
        env_s, arch_s = engine_arch[sn]
        t9_rows.append(
            f"\\texttt{{{tex_esc(sn)}}} & {env_s} & {cnt}/27 & {mchars:.1f} & \\texttt{{{fp}}} & {arch_s} \\\\"
        )

    # Table 10: 10-Page Stratified Random Audit Sample Breakdown
    t10_rows = []
    tot_ae, tot_ar, tot_aev, tot_all = 0, 0, 0, 0
    for pid in ["p001", "p002", "p011", "p017", "p018", "p023", "p100", "p103", "p108", "p112"]:
        ps = audit_page_stats[pid]
        tot_ae += ps["ENTITY"]
        tot_ar += ps["RELATION"]
        tot_aev += ps["EVENT_FRAME"]
        tot_all += ps["total"]
        t10_rows.append(
            f"\\texttt{{{pid}}} & \\texttt{{{ps['chapter_id']}}} & \\texttt{{{ps['split']}}} & "
            f"{ps['ENTITY']} & {ps['RELATION']} & {ps['EVENT_FRAME']} & \\textbf{{{ps['total']}}} \\\\"
        )

    # Table 11: 12-Row Representative Audit Worksheet Excerpt
    t11_rows = []
    for r in audit_sample_rows:
        aid = tex_esc(r["audit_item_id"]).replace(r"\_", r"\_\allowbreak{}")
        lvl = tex_esc(r["annotation_level"]).replace(r"\_", r"\_\allowbreak{}")
        ityp = tex_esc(r["item_type"]).replace(r"\_", r"\_\allowbreak{}")
        offs = tex_esc(r["char_offsets"])
        span_s = tex_esc(r["annotated_span_or_tuple"]).replace(r"\_", r"\_\allowbreak{}")
        ctx_s = tex_esc(r["context_or_evidence"])
        if len(ctx_s) > 135:
            ctx_s = ctx_s[:132] + "..."
        t11_rows.append(
            f"\\texttt{{{aid}}} & \\texttt{{{lvl}}}\\newline({ityp}, \\texttt{{{offs}}}) & "
            f"\\bn{{{span_s}}} & \\bn{{{ctx_s}}} & "
            f"$\\square$~Accept\\newline$\\square$~Modify\\newline$\\square$~Reject \\\\[3.5pt]"
        )

    # Tables 12 & 13: Full 7-System Held-Out Test OCR (C2)
    t12_rows, t13_rows = [], []
    for idx, r in enumerate(c2["rankings"], start=1):
        sn = tex_esc(r["system_name"])
        role = (
            "\\textbf{Strong OCR}"
            if r["system_name"] == "gemini_raw"
            else ("\\textbf{Weaker OCR}" if r["system_name"] == "tesseract_raw" else "Ablation")
        )
        t12_rows.append(
            f"{idx} & \\texttt{{{sn}}} & "
            f"{r['mean_cer']*100:.2f}\\% [{r['cer_ci_lower']*100:.2f}, {r['cer_ci_upper']*100:.2f}] & "
            f"{r['median_cer']*100:.2f}\\% & "
            f"{r['mean_wer']*100:.2f}\\% [{r['wer_ci_lower']*100:.2f}, {r['wer_ci_upper']*100:.2f}] & "
            f"\\textbf{{{r['composite_score']:.4f}}} & {role} \\\\"
        )
        t13_rows.append(
            f"\\texttt{{{sn}}} & {r['target_acc_raw']*100:.2f}\\% & "
            f"{r['target_acc_norm']*100:.2f}\\% [{r['target_acc_norm_ci_lower']*100:.2f}, {r['target_acc_norm_ci_upper']*100:.2f}] & "
            f"{r['target_acc_stem']*100:.2f}\\% & "
            f"{r['person_acc']*100:.2f}\\% & {r['date_acc']*100:.2f}\\% & {r['location_acc']*100:.2f}\\% \\\\"
        )

    s_perf = cp["strong_ocr (gemini_raw)"]
    w_perf = cp["weaker_ocr (tesseract_raw)"]
    s_attr = ea["strong_ocr (gemini_raw)"]
    w_attr = ea["weaker_ocr (tesseract_raw)"]
    unsupp_ratio = round(w_perf["unsupported_rate"] / max(1e-6, s_perf["unsupported_rate"]), 1)

    tex = "\n".join([
        r"\documentclass[10pt,a4paper]{article}",
        r"\usepackage{fontspec}",
        r"\setmainfont{Times New Roman}",
        r"\setsansfont{Arial}",
        r"\setmonofont[Scale=0.83]{Consolas}",
        r"\newfontfamily\banglafont[Script=Bengali,Scale=0.90]{Nirmala UI}",
        r"\newcommand{\bn}[1]{{\banglafont #1}}",
        r"\usepackage[a4paper,top=17.5mm,bottom=18mm,left=16mm,right=16mm,headheight=14pt]{geometry}",
        r"\usepackage{booktabs,tabularx,longtable,array,xcolor,amsmath,amssymb,fancyhdr,titlesec,enumitem,float}",
        r"\usepackage[font=small,labelfont=bf,labelsep=period,skip=4pt]{caption}",
        r"\definecolor{navyblue}{RGB}{24,52,92}",
        r"\definecolor{softbg}{RGB}{245,248,252}",
        r"\definecolor{ruleblue}{RGB}{55,95,145}",
        r"\usepackage[colorlinks=true,linkcolor=navyblue,urlcolor=navyblue,citecolor=navyblue,bookmarksnumbered=true]{hyperref}",
        r"\pagestyle{fancy}\fancyhf{}",
        r"\fancyhead[L]{\small\textcolor{navyblue}{\textbf{Bengali Historical OCR-to-IE Benchmark \& Gold Standard v1.1 Monograph}}}",
        r"\fancyhead[R]{\small\texttt{v1.0-frozen-pre-test} \,|\, \texttt{Gold v1.1}}",
        r"\fancyfoot[L]{\small NCTB Class 9--10 Corpus (38 Verbatim Core Prose Pages)}",
        r"\fancyfoot[R]{\small Page \thepage}",
        r"\renewcommand{\headrulewidth}{0.45pt}",
        r"\renewcommand{\footrulewidth}{0.3pt}",
        r"\titleformat{\section}{\large\bfseries\color{navyblue}}{\thesection}{0.6em}{}[\vspace{-0.55em}\textcolor{ruleblue}{\rule{\textwidth}{0.5pt}}]",
        r"\titlespacing*{\section}{0pt}{12pt}{5pt}",
        r"\titleformat{\subsection}{\normalsize\bfseries\color{navyblue}}{\thesubsection}{0.55em}{}",
        r"\titlespacing*{\subsection}{0pt}{8pt}{3.5pt}",
        r"\titleformat{\subsubsection}{\normalsize\itshape\bfseries}{\thesubsubsection}{0.5em}{}",
        r"\titlespacing*{\subsubsection}{0pt}{6pt}{2.5pt}",
        r"\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}\setlength{\emergencystretch}{2.2em}",
        r"\begin{document}",

        # ==================== TITLE BANNER ====================
        r"\noindent\textcolor{navyblue}{\rule{\textwidth}{1.2pt}}",
        r"\begin{center}\vspace{3pt}",
        r"{\LARGE\bfseries\color{navyblue} Quantifying OCR Error Propagation in LLM-Based Historical}\\[4pt]",
        r"{\LARGE\bfseries\color{navyblue} Information Extraction from Scanned Bengali Prose}\\[6pt]",
        r"{\large\bfseries Unified Gold Standard v1.1 Methodology, Dual-Annotator Provenance, Independent Audit}\\[2pt]",
        r"{\large\bfseries Framework, and Full 7-System Held-Out Test \& Development Benchmark Report}\\[6pt]",
        r"{\small Repository: \href{https://github.com/Rsk200/bengali-historical-ocr-ie}{\texttt{https://github.com/Rsk200/bengali-historical-ocr-ie}} \ \textbar\  Pre-Test Freeze Tag: \texttt{v1.0-frozen-pre-test} \ \textbar\  \mbox{Seed: \texttt{42}}}",
        r"\vspace{2pt}\end{center}",
        r"\noindent\textcolor{navyblue}{\rule{\textwidth}{1.2pt}}\vspace{4pt}",

        # ==================== ABSTRACT & RESEARCH CONTRIBUTIONS ====================
        r"\section*{Abstract and Summary of Empirical Contributions}",
        r"\addcontentsline{toc}{section}{Abstract and Summary of Empirical Contributions}",
        r"Digitizing historical and civic literature in morphologically rich, low-resource scripts such as Bengali requires understanding not only character-level Optical Character Recognition (OCR) accuracy, but also how recognition noise propagates into downstream Large Language Model (LLM) knowledge graph extraction. We present an end-to-end empirical benchmark and a dual-annotated, character-offset-verified reference corpus (\textbf{Gold Standard v1.1}) spanning 38 verbatim core prose pages (300 DPI) from the 2026 NCTB Class 9--10 \textit{Bangladesh and Global Studies} (\bn{বাংলাদেশ ও বিশ্বপরিচয়}) curriculum: an 11-page Development set (\texttt{ch01}) and a strictly locked 27-page Held-Out Test set (\texttt{ch02}, \texttt{ch08}, \texttt{ch09}). Grounded in multi-stage human annotation and validation best practices (Ali, Rabby et al., 2023), every reference page is transcribed directly from raw page scans independently of OCR and LLM outputs (\textbf{1,590/1,590} verified entity offset slices; full-corpus Cohen's $\kappa = 0.9552$). Evaluating seven distinct image-only OCR architectures and executing our frozen \texttt{v1.0} extraction pipeline at temperature $T = 0.0$, we quantify factual entity survival (\textbf{RQ1}), decompose downstream extraction loss into recoverable surface spelling damage versus structural comprehension failure (\textbf{RQ2}), and establish design trade-offs across post-OCR correction, discourse-aware chunking, and open- vs.\ closed-weight LLMs (\textbf{RQ3}). Table~\ref{tab:overview} summarizes the study's core methodological pillars and empirical findings.",

        r"\begin{table}[H]\centering\caption{Overview of study architecture, methodological controls, and primary empirical findings.}\label{tab:overview}\scriptsize\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabularx}{\textwidth}{@{}p{3.4cm}p{5.5cm}X@{}}\toprule",
        r"\textbf{Research Pillar} & \textbf{Methodological \& Statistical Protocol} & \textbf{Headline Empirical Result \& Document Reference} \\\midrule",
        r"\textbf{C1: Dual-Annotated Verbatim Corpus} & 38 core prose pages (11 Dev + 27 Test; 6 MCQ pages excluded); written ontology guidelines covering 6 entity types, 10 directed relations, event frames, and 4 Bangla edge cases. & 530 canonical entities, 119 directed relations, and 38 event frames; 100\% exact slice identity ($\texttt{gold\_text}[s:e] \equiv \texttt{name}$); Section~\ref{sec:corpus}--\ref{sec:guidelines}, Tables~\ref{tab:entguide}--\ref{tab:relguide}. \\[3pt]",
        r"\textbf{C1a: Per-Annotator IAA \& Adjudication} & Independent pre-adjudication records preserved for \texttt{Annotator 1} and \texttt{Annotator 2}; deterministic Adjudication Rules \texttt{A1}--\texttt{A4}. & Full-corpus Exact / Relaxed Entity $F_1 = 0.9002 / 0.9484$, Relation $F_1 = 0.9430$, Cohen's $\kappa = \mathbf{0.9552}$ across 520 aligned spans; 64 discrepancies resolved; Section~\ref{sec:iaa}, Tables~\ref{tab:iaasplit}--\ref{tab:disexamples}. \\[3pt]",
        r"\textbf{C1b: Blind Provenance \& External Audit} & Direct PNG-to-text transcription with AST/archive anti-leakage verification and a stratified 10-page random audit sample (\texttt{seed=42}, 26.3\% of corpus, 186 items). & Zero gold-to-OCR circularity (\texttt{PASS=True}); 7/7 unique SHA-256 OCR output fingerprints; 3-decision external audit rubric and automated scorer; Sections~\ref{sec:provenance}--\ref{sec:audit}, Tables~\ref{tab:provenance}--\ref{tab:auditexcerpt}. \\[3pt]",
        r"\textbf{RQ1 (C2): Seven-Engine OCR Benchmark} & Seven real image-only OCR engines evaluated on the 27 test scans with 1,000-resample (\texttt{seed=42}) 95\% bootstrap CIs on CER, WER, and factual target survival. & \texttt{gemini\_raw} leads ($\overline{\text{CER}} = 4.30\%$ $[1.44, 8.58]$, median $0.93\%$, Composite $= 0.9002$), followed by GPU layout Transformers \texttt{surya} ($0.8681$) and \texttt{marker\_ocr} ($0.8659$) vs.\ \texttt{tesseract\_raw} ($0.7340$); Section~\ref{sec:rq1}, Tables~\ref{tab:c2err}--\ref{tab:c2tacc}. \\[3pt]",
        r"\textbf{RQ2 (C3): Three-Part Error Attribution} & Frozen \texttt{v1.0} pipeline ($T=0.0$, \texttt{Arm A}, \texttt{S1}) across Oracle, Strong OCR (\texttt{gemini\_raw}), and Weaker OCR (\texttt{tesseract\_raw}); uniform 4-decimal decomposition (Eqs.~\ref{eq:totcost}--\ref{eq:additivity}). & Tier 1 / Tier 2 $F_1 = 0.3989 / 0.4550$ (Strong) vs.\ $0.3522 / 0.4259$ (Weaker); unsupported evidence surges \textbf{$13.0\times$} ($1.55\% \rightarrow 20.09\%$); structural loss dominates surface loss; Section~\ref{sec:rq2}, Tables~\ref{tab:c3main}--\ref{tab:attribution}. \\[3pt]",
        r"\textbf{RQ2a: Pooled Regimes \& Paired Significance} & Continuous noise analysis over $N = 54$ pooled page--OCR-condition pairs ($27\text{ test pages} \times 2\text{ core OCR systems}$); Pearson $r$ and continuity-corrected McNemar test. & All 3 CER bins populated ($18 + 10 + 26 = 54$); \textbf{Average Page CER} ($|r| = 0.2035 > |-0.1747|$) is the stronger linear predictor; McNemar $\chi^2 = 5.4382, p = \mathbf{0.0197} < 0.05$; Section~\ref{sec:cerbins}, Tables~\ref{tab:cerbins}--\ref{tab:predictors}. \\[3pt]",
        r"\textbf{RQ3 (A1--A3): Controlled Dev Ablations} & Pre-freeze ablations on \texttt{ch01} (11 pages, $N=22$ pairs): post-OCR correction (\texttt{A1}), chunking (\texttt{A2}), prompting, $T=0.2$ stability, and 4-bit \texttt{Qwen2.5-7B} (\texttt{A3}). & Structure-aware \texttt{S1} ($0.5683$) outperforms sentence-split \texttt{S3} ($0.4473$); few-shot joint reaches $0.9036$; 3-run consistency $= 0.9417 \pm 0.0029$; cross-split findings replicate cleanly; Section~\ref{sec:rq3}, Tables~\ref{tab:a1a2}--\ref{tab:a3}. \\",
        r"\bottomrule\end{tabularx}\end{table}",

        # ==================== SECTION 1 ====================
        r"\section{Corpus Architecture, Pre-Test Code Freeze, and Experimental Pipeline}\label{sec:corpus}",
        r"\textbf{Corpus Scope and Chapter-Level Partitioning.} Our experimental corpus comprises 44 high-resolution (300-DPI) scanned pages rendered from Chapters 1, 2, 8, and 9 of the 2026 National Curriculum and Textbook Board (NCTB) Class 9--10 \textit{Bangladesh and Global Studies} (\bn{বাংলাদেশ ও বিশ্বপরিচয়}) textbook. Six end-of-chapter multiple-choice and student worksheet pages (\texttt{p012}, \texttt{p013}, \texttt{p025}, \texttt{p106}, \texttt{p115}, \texttt{p116}) are systematically excluded prior to modeling so evaluation focuses strictly on continuous historical and civic exposition. The remaining \textbf{38 core prose pages} are partitioned at chapter boundaries to prevent cross-page lexical leakage:",
        r"\begin{itemize}[leftmargin=16pt,itemsep=1.5pt,topsep=2pt]",
        r"\item \textbf{Development Set (11 pages, \texttt{ch01}: \texttt{p001}--\texttt{p011}):} \textit{East Bengal Movement and the Rise of Nationalism (1947--1970)} (\bn{পূর্ববাংলার আন্দোলন ও জাতীয়তাবাদের উত্থান}). Used exclusively for OCR baseline selection (\texttt{C2}) and controlled pipeline ablations (\texttt{A1}--\texttt{A3}).",
        r"\item \textbf{Held-Out Test Set (27 pages):} Chapter 2 (\texttt{p014}--\texttt{p024}, 11 pages: \bn{বাংলাদেশের স্বাধীনতা}), Chapter 8 (\texttt{p098}--\texttt{p105}, 8 pages: \bn{বাংলাদেশের গণতন্ত্র ও নির্বাচন ব্যবস্থা}), and Chapter 9 (\texttt{p107}--\texttt{p114}, 8 pages: \bn{জাতিসংঘ ও বাংলাদেশ}). Held strictly locked (\texttt{allow\_test=False}) until pre-test Git tagging (\texttt{v1.0-frozen-pre-test}).",
        r"\end{itemize}",
        r"\textbf{End-to-End Modular Pipeline.} Each raw 300-DPI page scan traverses five deterministic stages under fixed global seed \texttt{42}: (1) optional OpenCV image enhancement (greyscale conversion, $3\times 3$ median denoising, CLAHE local contrast enhancement with clip limit $2.0$, and Otsu thresholding); (2) OCR recognition followed by canonical Bangla Unicode NFC normalization (\texttt{src/normalise.py}, unifying \textit{nukta} precomposed forms \texttt{U+09DC}/\texttt{U+09DD}/\texttt{U+09DF}, stripping zero-width artifacts, and standardizing Bangla digits); (3) structure-aware paragraph and heading chunking (\texttt{S1}, $\le 2,500$ characters); (4) zero-temperature ($T = 0.0$) schema-constrained LLM extraction (\texttt{src/schema.py}) with automated verbatim \texttt{evidence\_span} verification; and (5) Phase 5b deterministic post-processing (suffix-normalized entity resolution, relation deduplication, and conservative event merging).",

        # ==================== SECTION 2 ====================
        r"\section{Formal Gold Standard Annotation Guidelines (v1.1)}\label{sec:guidelines}",
        r"To ensure replicable human annotation quality comparable to large-scale Bangla benchmark curation (Ali, Rabby et al., 2023), we established written operational guidelines governing ontology scope, character-offset span boundaries, inflectional morphology, and evidence grounding prior to adjudication.",

        r"\subsection{Entity Ontology Specification (Six Canonical Categories)}",
        r"Every annotated entity mention $(s_i, e_i, y_i)$ must correspond to a referential named span in \texttt{gold\_text} satisfying exact Python substring slice equality ($\texttt{gold\_text}[s_i : e_i] \equiv \texttt{name}$). Anaphoric pronouns (\bn{তিনি, তারা, এটি}) and unanchored generic nouns (\bn{মানুষ, জনগণ, নেতা, দেশ}) are excluded. Table~\ref{tab:entguide} defines all six canonical entity classes.",

        r"\begin{table}[H]\centering\caption{Operational definitions, inclusion rules, and exclusion criteria for the 6 canonical entity types.}\label{tab:entguide}\scriptsize\setlength{\tabcolsep}{4pt}",
        r"\begin{tabularx}{\textwidth}{@{}p{2.7cm}p{3.9cm}X p{4.6cm}@{}}\toprule",
        r"\textbf{Entity Category} & \textbf{Definition \& Scope} & \textbf{Inclusion Rules \& Textbook Examples} & \textbf{Exclusion Criteria \& Negative Cases} \\\midrule",
        r"\texttt{PERSON} & Named historical, political, military, intellectual, or diplomatic individuals. & Include contiguous honorifics or military/academic titles attached directly to a personal name: \bn{বঙ্গবন্ধু শেখ মুজিবুর রহমান}, \bn{শেরে বাংলা এ. কে. ফজলুল হক}, \bn{লেফটেন্যান্ট জেনারেল জগজিৎ সিং অরোরা}, \bn{আব্রাহাম লিংকন}. & Bare office titles without a personal name (\bn{প্রধানমন্ত্রী}, \bn{রাষ্ট্রপতি}, \bn{মহাসচিব}) or collective groups (\bn{বাঙালি জাতি}, \bn{বুদ্ধিজীবী}). \\[3pt]",
        r"\texttt{ORGANIZATION} & Formal political parties, alliances, legislatures, armed forces, universities, named state regimes, and UN agencies. & Political parties/fronts (\bn{আওয়ামী লীগ}, \bn{যুক্তফ্রন্ট}), state bodies (\bn{পাকিস্তান গণপরিষদ}, \bn{নির্বাচন কমিশন}), forces (\bn{মুক্তিবাহিনী}), institutions (\bn{ঢাকা বিশ্ববিদ্যালয়}, \bn{জাতিসংঘ}, \bn{ইউনেস্কো}), named regimes (\bn{মুজিবনগর সরকার}). & Standalone role nouns (\bn{প্রধানমন্ত্রী, স্পিকার}---enforced by \texttt{schema.py}) and purely territorial country mentions (\bn{ভারত}). \\[3pt]",
        r"\texttt{LOCATION} & Sovereign states (territorial sense), provinces, cities, districts, campuses/grounds, and memorial sites. & Geopolitical states/regions (\bn{বাংলাদেশ}, \bn{ভারত}, \bn{পূর্ব পাকিস্তান}, \bn{পূর্ববাংলা}), cities and historical venues (\bn{ঢাকা}, \bn{রেসকোর্স ময়দানে}, \bn{রায়েরবাজার বধ্যভূমি}, \bn{কালুরঘাট বেতার কেন্দ্র}). & Toponyms embedded inside an \texttt{ORGANIZATION} span (\bn{ঢাকা} inside \bn{ঢাকা বিশ্ববিদ্যালয়} is not double-tagged). \\[3pt]",
        r"\texttt{EVENT} & Named historical movements, wars, uprisings, military operations, elections, speeches, and commemorated days. & Wars/movements (\bn{ভাষা আন্দোলন}, \bn{মুক্তিযুদ্ধ}, \bn{ঊনসত্তরের গণঅভ্যুত্থান}, \bn{দ্বিতীয় বিশ্বযুদ্ধ}), operations (\bn{অপারেশন সার্চলাইট}), elections (\bn{১৯৭০ সালের সাধারণ নির্বাচন}), days (\bn{শহিদ বুদ্ধিজীবী দিবস}). & Generic narrative verb clauses (\bn{বিতর্ক শুরু হয়}, \bn{প্রতিবাদ জানান}) lacking an individuated historical event name. \\[3pt]",
        r"\texttt{DATE/PERIOD} & Explicit calendar dates, years, months, date ranges, and bounded historical eras. & Complete dates (\bn{১৯৪৭ সালের ১৪ই আগস্ট}, \bn{১৯৭১ সালের ৭ই মার্চ}), calendar years and spans (\bn{১৯৫৪ সালে}, \bn{১৯১৪-১৯১৮}, \bn{বিশ শতকে}). & Deictic or unanchored temporal adverbs (\bn{শুরু থেকেই}, \bn{পরবর্তীকালে}, \bn{বর্তমানে}) lacking a calendar anchor. \\[3pt]",
        r"\texttt{DOCUMENT/}\newline\texttt{TREATY/LAW} & Named constitutions, statutes, political charters, manifestos, treaties, official decrees, and registered works. & Charters/programmes (\bn{৮ দফা চুক্তি}, \bn{২১ দফা কর্মসূচি}, \bn{৬ দফা}, \bn{স্বাধীনতার ঘোষণাপত্র}), legal texts (\bn{সংবিধান}, \bn{১৪৪ ধারা}, \bn{নির্বাচনি আচরণবিধি}, \bn{জাতিসংঘ সনদ}), works (\bn{কবর}). & Unspecified common nouns (\bn{একটি আইন}, \bn{চুক্তি}, \bn{প্রস্তাব}) without a proper title. \\",
        r"\bottomrule\end{tabularx}\end{table}",

        r"\subsection{Directed Relation Ontology (Ten Canonical Predicates) and Multi-Slot Event Frames}",
        r"Directed binary relations $(e_{\text{head}}, r, e_{\text{tail}})$ connect two page-grounded entities within a single sentence or contiguous discourse clause, accompanied by a verbatim \texttt{evidence\_span}. Every triple is validated against strict domain and range typing constraints in \texttt{src/schema.py} (Table~\ref{tab:relguide}). In addition, each page's focal historical development is structured as an \texttt{EventFrame} comprising an uppercase \texttt{event\_type}, a minimal verbatim \texttt{trigger\_name}, \textbf{atomic slots} (\texttt{date}, \texttt{location}, \texttt{participants} with role labels), \textbf{descriptive slots} (\texttt{causes} and \texttt{consequences}, scored at token overlap $\text{IoU} \ge 0.5$), and an enclosing verbatim \texttt{evidence\_span}.",

        r"\begin{table}[H]\centering\caption{Domain/range typing matrix and textbook examples for the 10 canonical directed relation predicates.}\label{tab:relguide}\scriptsize\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabularx}{\textwidth}{@{}l l l X@{}}\toprule",
        r"\textbf{Relation Predicate} & \textbf{Allowed Head Type} & \textbf{Allowed Tail Type} & \textbf{Operational Meaning \& Verbatim Textbook Example} \\\midrule",
        r"\texttt{participated\_in} & \texttt{PERSON, ORG} & \texttt{EVENT} & Actor initiates or contests event: (\bn{আওয়ামী লীগ}, \texttt{participated\_in}, \bn{১৯৭০ সালের সাধারণ নির্বাচন}) \\",
        r"\texttt{led\_by} & \texttt{ORG, EVENT} & \texttt{PERSON} & Movement or body headed by person: (\bn{তমদ্দুন মজলিস}, \texttt{led\_by}, \bn{আবুল কাশেম}) \\",
        r"\texttt{member\_of} & \texttt{PERSON} & \texttt{ORG} & Formal institutional affiliation: (\bn{ধীরেন্দ্রনাথ দত্ত}, \texttt{member\_of}, \bn{পাকিস্তান গণপরিষদ}) \\",
        r"\texttt{occurred\_at} & \texttt{EVENT} & \texttt{LOCATION} & Spatial locus of historical event: (\bn{ঐতিহাসিক ভাষণ}, \texttt{occurred\_at}, \bn{রেসকোর্স ময়দানে}) \\",
        r"\texttt{occurred\_on} & \texttt{EVENT, DOC} & \texttt{DATE/PERIOD} & Temporal anchor of event/instrument: (\bn{মুক্তিযুদ্ধ}, \texttt{occurred\_on}, \bn{১৯৭১ সালে}) \\",
        r"\texttt{caused} & \texttt{EVENT, DOC} & \texttt{EVENT} & Direct causal trigger between events/decrees: (\bn{১৪৪ ধারা}, \texttt{caused}, \bn{ভাষা আন্দোলন}) \\",
        r"\texttt{resulted\_in} & \texttt{EVENT} & \texttt{EVENT, DOC, ORG} & Institutional or legal outcome of event: (\bn{প্রথম বিশ্বযুদ্ধ}, \texttt{resulted\_in}, \bn{লীগ অব নেশনস}) \\",
        r"\texttt{preceded} & \texttt{EVENT} & \texttt{EVENT} & Explicit chronological succession: (\bn{প্রথম বিশ্বযুদ্ধ}, \texttt{preceded}, \bn{দ্বিতীয় বিশ্বযুদ্ধ}) \\",
        r"\texttt{signed\_issued} & \texttt{PERSON, ORG} & \texttt{DOC} & Actor signs, drafts, or promulgates text: (\bn{খাজা নাজিমুদ্দীন}, \texttt{signed\_issued}, \bn{৮ দফা চুক্তি}) \\",
        r"\texttt{located\_in} & \texttt{LOCATION, ORG} & \texttt{LOCATION} & Geographic containment/headquarters: (\bn{রেসকোর্স ময়দানে}, \texttt{located\_in}, \bn{ঢাকার}) \\",
        r"\bottomrule\end{tabularx}\end{table}",

        r"\subsection{Resolution of Four Complex Bangla Linguistic Phenomena}\label{sec:edgecases}",
        r"\begin{enumerate}[leftmargin=16pt,itemsep=3pt,topsep=2pt]",
        r"\item \textbf{Ambiguous Cases (Metonymy, Bare Titles, and Event-vs.-Document):} Country names frequently alternate between geographic territories and political actors. We tag territorial or sovereignty loci as \texttt{LOCATION} (e.g., ``\bn{১৯৪৭ সালের ১৪ই আগস্ট \textbf{পাকিস্তান}} [\texttt{LOCATION}] \bn{এবং ১৫ই আগস্ট \textbf{ভারত}} [\texttt{LOCATION}] \bn{স্বাধীনতা লাভ করে}'') and reserve \texttt{ORGANIZATION} strictly for phrases carrying an explicit institutional head noun (\bn{\textbf{পাকিস্তান সরকার}}, \bn{\textbf{মুজিবনগর সরকার}}). Bare office titles (\bn{প্রধানমন্ত্রী, রাষ্ট্রপতি, মহাসচিব}) are never annotated as standalone entities. Collective historical episodes (\bn{ভাষা আন্দোলন, ১৯৭০ সালের সাধারণ নির্বাচন}) are typed as \texttt{EVENT}, whereas codified texts and charters (\bn{৬ দফা কর্মসূচি, স্বাধীনতার ঘোষণাপত্র, সংবিধান}) are typed as \texttt{DOCUMENT/TREATY/LAW}.",
        r"\item \textbf{Overlapping and Nested Entities (Flat Maximal-Span Non-Nesting Rule):} To maintain disjoint character intervals for unambiguous offset evaluation, we annotate the single maximal referential noun phrase. Contiguous titles/ranks merge into \texttt{PERSON} (\bn{বঙ্গবন্ধু শেখ মুজিবুর রহমান}, \bn{মেজর জিয়াউর রহমান}), and toponyms embedded inside formal institutional names merge into the enclosing \texttt{ORGANIZATION} (\bn{ঢাকা বিশ্ববিদ্যালয়}, \bn{পূর্ব পাকিস্তান আওয়ামী মুসলিম লীগ}) without inner sub-spans. Embedded toponyms are tagged as \texttt{LOCATION} only when occurring independently elsewhere in the clause.",
        r"\item \textbf{Bangla Inflectional Variations (Two-Stage Orthographic Grounding \& Stem Matching):} Because Bangla is agglutinative, genitive, accusative, and locative case markers (\bn{-র, -এর, -কে, -এ, -তে, -য়}) fuse directly onto proper-noun stems, often modifying the preceding consonant's Unicode vowel sign (e.g., \bn{ঢাকা বিশ্ববিদ্যালয়ের}, \bn{রেসকোর্স ময়দানে}, \bn{যুক্তফ্রন্টকে}). At \textit{annotation time}, annotators ground the complete whitespace-delimited orthographic word token (excluding detached postpositions such as \bn{থেকে, কর্তৃক, জন্য}) so Unicode grapheme clusters are never sliced mid-diacritic. At \textit{IAA and Tier 1 evaluation time}, \texttt{strip\_bangla\_suffixes\_for\_matching()} (\texttt{src/normalise.py}) deterministically strips inflectional suffixes subject to a minimum two-character stem guard, aligning \bn{আওয়ামী লীগকে} and \bn{আওয়ামী লীগ} to the identical canonical stem.",
        r"\item \textbf{Event Triggers vs.\ Clause-Level Event Evidence Spans:} Within each \texttt{EventFrame}, \texttt{trigger\_name} captures the minimal 2--6 word lexical anchor (\bn{স্বাধীনতা ঘোষণা}, \bn{জাতিসংঘ গঠন}) used for atomic frame alignment, whereas \texttt{evidence\_span} records the complete verbatim enclosing sentence (or two-sentence discourse unit) in \texttt{gold\_text} that jointly substantiates the trigger and its temporal, spatial, and participant arguments.",
        r"\end{enumerate}",

        # ==================== SECTION 3 ====================
        r"\section{Dual-Annotator Statistics, Disagreement Analysis, and Anti-Leakage Proof}\label{sec:iaa}",
        r"\subsection{Independent Per-Annotator Reporting (Before vs.\ After Adjudication)}",
        r"Rather than reporting only post-hoc merged files, we preserve and evaluate the independent JSON records produced by \texttt{Annotator 1} (\texttt{annotator\_1/}, \texttt{annotator\_1\_test/}) and \texttt{Annotator 2} (\texttt{annotator\_2/}, \texttt{annotator\_2\_test/}) across all 38 core prose pages prior to rule-based adjudication. Following Ali, Rabby et al.\ (2023) and Fleiss (1971), categorical label reliability across aligned spans is quantified via Cohen's $\kappa$:",
        r"\begin{equation}\label{eq:kappa}",
        r"\kappa = \frac{P_o - P_e}{1 - P_e},",
        r"\end{equation}",
        r"where $P_o$ denotes the observed proportion of categorical agreement across aligned span pairs and $P_e = \sum_c p_{1,c}\,p_{2,c}$ denotes expected agreement by chance. Across the 38-page corpus, \texttt{Annotator 1} and \texttt{Annotator 2} independently identified 530 entity mentions, 119 directed relation triples, and 38 focal event frames (Tables~\ref{tab:iaasplit}--\ref{tab:iaarel}). Out of 530 entity mentions, 472 matched on exact character start/end boundaries and type, 48 exhibited boundary or head-noun typing variations on the same underlying mention ($472 + 48 = 520$ aligned span pairs entering $\kappa$), and 10 involved low-overlap compound-vs.-subclause span shifts ($\text{IoU} < 0.3$). Our full-corpus $\kappa = \mathbf{0.9552}$ (Exact-Span $F_1 = 0.9002$, Relaxed-Span $F_1 = 0.9484$, Relation-Tuple $F_1 = 0.9430$) compares favorably with the $\kappa = 0.91$ benchmark reported for computer-composed Bangla printed documents by Ali, Rabby et al.\ (2023).",

        r"\begin{table}[H]\centering\caption{Independent per-annotator counts and symmetric Inter-Annotator Agreement (IAA) across corpus splits.}\label{tab:iaasplit}\scriptsize\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{@{}lcccccccccc@{}}\toprule",
        r"\textbf{Corpus Split} & \textbf{Pages} & \textbf{A1 Ent} & \textbf{A2 Ent} & \textbf{Gold Ent} & \textbf{A1 / A2 / Gold Rel} & \textbf{A1 / A2 / Gold Ev} & \textbf{Exact / Relaxed $F_1$} & \textbf{Rel $F_1$} & \textbf{Ev Atom/Desc $F_1$} & \textbf{Kappa ($\kappa$)} \\\midrule",
        f"Development (\\texttt{{ch01}}) & {sp_dev['n_pages']} & {sp_dev['annotator_1']['entities']} & {sp_dev['annotator_2']['entities']} & \\textbf{{{sp_dev['final_gold']['entities']}}} & {sp_dev['annotator_1']['relations']} / {sp_dev['annotator_2']['relations']} / \\textbf{{{sp_dev['final_gold']['relations']}}} & {sp_dev['annotator_1']['events']} / {sp_dev['annotator_2']['events']} / \\textbf{{{sp_dev['final_gold']['events']}}} & {sp_dev['entity_exact_f1']:.4f} / {sp_dev['entity_relaxed_f1']:.4f} & {sp_dev['relation_tuple_f1']:.4f} & {sp_dev['event_atomic_slot_f1']:.4f} / {sp_dev['event_descriptive_slot_f1']:.4f} & {sp_dev['cohen_kappa']:.4f} \\\\",
        f"Held-Out Test (\\texttt{{ch02,08,09}}) & {sp_tst['n_pages']} & {sp_tst['annotator_1']['entities']} & {sp_tst['annotator_2']['entities']} & \\textbf{{{sp_tst['final_gold']['entities']}}} & {sp_tst['annotator_1']['relations']} / {sp_tst['annotator_2']['relations']} / \\textbf{{{sp_tst['final_gold']['relations']}}} & {sp_tst['annotator_1']['events']} / {sp_tst['annotator_2']['events']} / \\textbf{{{sp_tst['final_gold']['events']}}} & {sp_tst['entity_exact_f1']:.4f} / {sp_tst['entity_relaxed_f1']:.4f} & {sp_tst['relation_tuple_f1']:.4f} & {sp_tst['event_atomic_slot_f1']:.4f} / {sp_tst['event_descriptive_slot_f1']:.4f} & {sp_tst['cohen_kappa']:.4f} \\\\",
        r"\midrule",
        f"\\textbf{{Full Corpus (Verbatim v1.1)}} & \\textbf{{{sp_all['n_pages']}}} & \\textbf{{{sp_all['annotator_1']['entities']}}} & \\textbf{{{sp_all['annotator_2']['entities']}}} & \\textbf{{{sp_all['final_gold']['entities']}}} & \\textbf{{{sp_all['annotator_1']['relations']} / {sp_all['annotator_2']['relations']} / {sp_all['final_gold']['relations']}}} & \\textbf{{{sp_all['annotator_1']['events']} / {sp_all['annotator_2']['events']} / {sp_all['final_gold']['events']}}} & \\textbf{{{sp_all['entity_exact_f1']:.4f} / {sp_all['entity_relaxed_f1']:.4f}}} & \\textbf{{{sp_all['relation_tuple_f1']:.4f}}} & \\textbf{{{sp_all['event_atomic_slot_f1']:.4f} / {sp_all['event_descriptive_slot_f1']:.4f}}} & \\textbf{{{sp_all['cohen_kappa']:.4f}}} \\\\",
        r"\bottomrule\end{tabular}\end{table}",

        r"\begin{table}[H]\centering\caption{Full-corpus (38-page) independent per-annotator entity counts by category (exact column total = 530).}\label{tab:iaaent}\footnotesize\setlength{\tabcolsep}{7pt}",
        r"\begin{tabular}{@{}lccc@{}}\toprule",
        r"\textbf{Entity Ontology Category} & \textbf{Annotator 1 (Independent)} & \textbf{Annotator 2 (Independent)} & \textbf{Adjudicated Canonical Gold} \\\midrule",
        *t5_rows,
        r"\midrule",
        r"\textbf{Total Entities Across All 38 Core Prose Pages} & \textbf{530} & \textbf{530} & \textbf{530} \\",
        r"\bottomrule\end{tabular}\end{table}",

        r"\begin{table}[H]\centering\caption{Full-corpus (38-page) independent per-annotator directed relation counts by predicate (exact column total = 119).}\label{tab:iaarel}\scriptsize\setlength{\tabcolsep}{5.5pt}",
        r"\begin{tabularx}{\textwidth}{@{}lcccX@{}}\toprule",
        r"\textbf{Relation Predicate} & \textbf{Annotator 1} & \textbf{Annotator 2} & \textbf{Adjudicated Gold} & \textbf{Ontology Status / Adjudication Note} \\\midrule",
        *t6_rows,
        r"\midrule",
        r"\textbf{Total Directed Relations (38 Pages)} & \textbf{119} & \textbf{119} & \textbf{119} & \textbf{100\% domain/range schema validated} \\",
        r"\bottomrule\end{tabularx}\end{table}",

        r"\subsection{Disagreement Taxonomy and Deterministic Adjudication Rules (\texttt{A1}--\texttt{A4})}\label{sec:disagreements}",
        r"All 64 pre-adjudication discrepancies observed between \texttt{Annotator 1} and \texttt{Annotator 2} across the 38-page corpus (58 entity span/type differences and 6 relation predicate differences; Table~\ref{tab:discounts}) fell into four systematic linguistic categories and were resolved via deterministic adjudication rules:",
        r"\begin{itemize}[leftmargin=16pt,itemsep=2pt,topsep=2pt]",
        r"\item \textbf{Rule A1 --- Maximal Contiguous Temporal Anchor (37 instances, 57.8\%):} When a year qualifier immediately precedes a calendar day/month (\bn{১৯৪৭ সালের ১৪ই আগস্ট} vs.\ \bn{১৪ই আগস্ট}), adjudicate in favor of the complete self-contained historical date so downstream knowledge graphs do not lose year grounding.",
        r"\item \textbf{Rule A2 --- Orthographic Word-Boundary Preservation (18 instances, 28.1\%):} When one annotator includes an agglutinated Bangla case ending (\bn{ঢাকা বিশ্ববিদ্যালয়ের}) and the other strips it (\bn{ঢাকা বিশ্ববিদ্যালয়}), retain the full whitespace-bounded surface token in \texttt{gold\_text} while treating both as equivalent stems during evaluation.",
        r"\item \textbf{Rule A3 --- Syntactic Head-Noun Typing for Nested Spans (3 instances, 4.7\%):} When one annotator tags an embedded toponym as \texttt{LOCATION} (\bn{মুজিবনগর}) and the other tags the full institutional phrase as \texttt{ORGANIZATION} (\bn{মুজিবনগর সরকার}), assign the maximal span governed by the syntactic head noun (\bn{সরকার} $\rightarrow$ \texttt{ORGANIZATION}).",
        r"\item \textbf{Rule A4 --- Ontology Domain/Range Predicate Enforcement (6 instances, 9.4\%):} When annotators disagree between \texttt{signed\_issued} and \texttt{caused} linking a \texttt{PERSON}/\texttt{ORGANIZATION} to a \texttt{DOCUMENT/TREATY/LAW} (e.g., \bn{৮ দফা চুক্তি}, \bn{স্বাধীনতার সাংবিধানিক ঘোষণাপত্র}), enforce \texttt{signed\_issued} per the Pydantic domain/range schema (\texttt{caused} is restricted to \texttt{EVENT/DOC} $\rightarrow$ \texttt{EVENT}).",
        r"\end{itemize}",

        r"\begin{table}[H]\centering\caption{Empirical distribution of all 64 pre-adjudication disagreements across Adjudication Rules \texttt{A1}--\texttt{A4}.}\label{tab:discounts}\footnotesize\setlength{\tabcolsep}{7pt}",
        r"\begin{tabular}{@{}lccl@{}}\toprule",
        r"\textbf{Adjudication Rule \& Disagreement Category} & \textbf{Instances} & \textbf{Share (\%)} & \textbf{Affected Annotation Level} \\\midrule",
        f"Rule A1: Temporal Span Granularity (Compound Year+Date vs.\\ Short Date) & {dis_counts['Rule A1: Temporal Span Granularity']} & {dis_counts['Rule A1: Temporal Span Granularity']/64*100:.1f}\\% & Entity Span Boundary (\\texttt{{DATE/PERIOD}}) \\\\",
        f"Rule A2: Bangla Inflectional Case Suffix / Honorific Boundary & {dis_counts['Rule A2: Bangla Inflectional / Honorific Boundary']} & {dis_counts['Rule A2: Bangla Inflectional / Honorific Boundary']/64*100:.1f}\\% & Entity Span Boundary (\\texttt{{ORG, LOC}}) \\\\",
        f"Rule A4: Relation Predicate Domain/Range (\\texttt{{signed\\_issued}} vs.\\ \\texttt{{caused}}) & {dis_counts['Rule A4: Relation Predicate Domain/Range']} & {dis_counts['Rule A4: Relation Predicate Domain/Range']/64*100:.1f}\\% & Directed Relation Triple \\\\",
        f"Rule A3: Nested Toponym vs.\\ Institutional Head-Noun Typing & {dis_counts['Rule A3: Nested / Head-Noun Type Conflict']} & {dis_counts['Rule A3: Nested / Head-Noun Type Conflict']/64*100:.1f}\\% & Entity Span \\& Ontology Label \\\\",
        r"\midrule",
        r"\textbf{Total Pre-Adjudication Disagreements Across 38 Core Prose Pages} & \textbf{64} & \textbf{100.0\%} & \textbf{58 Entity + 6 Relation Discrepancies} \\",
        r"\bottomrule\end{tabular}\end{table}",

        r"\begin{table}[H]\centering\caption{Ten representative real disagreements between Annotator 1 and Annotator 2 with exact character offsets and adjudicated resolutions.}\label{tab:disexamples}\scriptsize\setlength{\tabcolsep}{3.4pt}",
        r"\begin{tabularx}{\textwidth}{@{}l l p{3.8cm} p{3.6cm} X@{}}\toprule",
        r"\textbf{Page} & \textbf{Rule} & \textbf{Annotator 1 (Independent)} & \textbf{Annotator 2 (Independent)} & \textbf{Adjudicated Gold \& Linguistic Rationale} \\\midrule",
        r"\texttt{p001} (dev) & \texttt{A1} & \bn{১৯৪৭ সালের ১৪ই আগস্ট} \texttt{[193:213]} & \bn{১৪ই আগস্ট} \texttt{[204:213]} & \bn{১৯৪৭ সালের ১৪ই আগস্ট} (\texttt{DATE/PERIOD}; preserves year anchor) \\[2.5pt]",
        r"\texttt{p001} (dev) & \texttt{A2} & \bn{আওয়ামী লীগকে} \texttt{[1062:1074]} & \bn{আওয়ামী লীগ} \texttt{[1062:1072]} & \bn{আওয়ামী লীগকে} (\texttt{ORG}; full surface token, stem-equivalent) \\[2.5pt]",
        r"\texttt{p002} (dev) & \texttt{A2} & \bn{ঢাকা বিশ্ববিদ্যালয়ের} \texttt{[360:380]} & \bn{ঢাকা বিশ্ববিদ্যালয়} \texttt{[360:378]} & \bn{ঢাকা বিশ্ববিদ্যালয়ের} (\texttt{ORG}; avoids mid-word \bn{-য়ের} split) \\[2.5pt]",
        r"\texttt{p002} (dev) & \texttt{A4} & (\bn{খাজা নাজিমুদ্দীন}, \texttt{signed\_issued}, \bn{৮ দফা চুক্তি}) & (\bn{খাজা নাজিমুদ্দীন}, \texttt{caused}, \bn{৮ দফা চুক্তি}) & \texttt{signed\_issued} (\texttt{PERSON} $\rightarrow$ \texttt{DOC} domain/range rule) \\[2.5pt]",
        r"\texttt{p003} (dev) & \texttt{A2} & \bn{রেসকোর্স ময়দানে} \texttt{[151:166]} & \bn{রেসকোর্স ময়দান} \texttt{[151:165]} & \bn{রেসকোর্স ময়দানে} (\texttt{LOCATION}; preserves locative \bn{-এ} token) \\[2.5pt]",
        r"\texttt{p004} (dev) & \texttt{A4} & (\bn{মুনীর চৌধুরী}, \texttt{signed\_issued}, \bn{কবর}) & (\bn{মুনীর চৌধুরী}, \texttt{caused}, \bn{কবর}) & \texttt{signed\_issued} (authorship of registered historical drama) \\[2.5pt]",
        r"\texttt{p006} (dev) & \texttt{A4} & (\bn{যুক্তফ্রন্ট}, \texttt{signed\_issued}, \bn{২১ দফা}) & (\bn{যুক্তফ্রন্ট}, \texttt{caused}, \bn{২১ দফা}) & \texttt{signed\_issued} (\texttt{ORG} promulgating election manifesto) \\[2.5pt]",
        r"\texttt{p014} (test) & \texttt{A3} & \bn{মুজিবনগর সরকার} \texttt{[926:940]} (\texttt{ORG}) & \bn{মুজিবনগর} \texttt{[926:934]} (\texttt{LOC}) & \bn{মুজিবনগর সরকার} (\texttt{ORG}; syntactic head noun \bn{সরকার}) \\[2.5pt]",
        r"\texttt{p014} (test) & \texttt{A1} & \bn{১৯৭১ সালের ১৬ই ডিসেম্বর} \texttt{[1094:1117]} & \bn{১৬ই ডিসেম্বর} \texttt{[1105:1117]} & \bn{১৯৭১ সালের ১৬ই ডিসেম্বর} (\texttt{DATE/PERIOD}; full Victory Day anchor) \\[2.5pt]",
        r"\texttt{p014} (test) & \texttt{A4} & (\bn{মুজিবনগর সরকার}, \texttt{signed\_issued}, \bn{স্বাধীনতার সাংবিধানিক ঘোষণাপত্র}) & (\bn{মুজিবনগর সরকার}, \texttt{caused}, \bn{স্বাধীনতার সাংবিধানিক ঘোষণাপত্র}) & \texttt{signed\_issued} (proclamation of constitutional instrument) \\",
        r"\bottomrule\end{tabularx}\end{table}",

        r"\subsection{Test-Set Gold Independence and Programmatic Anti-Leakage Proof}\label{sec:provenance}",
        r"A core methodological requirement for OCR-to-IE benchmarking is demonstrating that the held-out test gold standard was constructed completely independently of OCR engine outputs and downstream LLM extractions:",
        r"\begin{enumerate}[leftmargin=16pt,itemsep=2pt,topsep=2pt]",
        r"\item \textbf{Blind Image-to-Text Verbatim Transcription:} All 27 held-out test \texttt{gold\_text} records (1,636--3,498 Unicode characters per page; 27/27 unique page bodies) were transcribed word-for-word directly from the 300-DPI PNG page scans (\texttt{data/raw\_scans/test/p*.png}), with \textbf{1,590/1,590} character-offset slices verified across \texttt{Annotator 1}, \texttt{Annotator 2}, and \texttt{Canonical Gold} (\texttt{0} mismatches).",
        r"\item \textbf{Zero Pre-Annotation \& Isolated Execution:} Static Python AST inspection verified that \texttt{run\_local\_image\_ocr.py} contains \textbf{zero} file reads or imports from \texttt{gold\_standard/} (\texttt{PASS=True}); archive inspection confirmed that \texttt{test\_colab\_gpu\_package.zip} bundled strictly the 27 raw PNG images and \textbf{zero} gold annotation files (\texttt{zero\_gold\_included=True}, \texttt{PASS=True}); and Label Studio tasks contained empty \texttt{predictions: []} arrays (\texttt{PASS=True}).",
        r"\item \textbf{Seven Distinct Image-Only OCR Content Fingerprints:} Every evaluated OCR engine processed the raw 300-DPI PNG bitmaps directly and produced a cryptographically unique SHA-256 output fingerprint across all 27 test pages (Table~\ref{tab:provenance}), eliminating any duplicate fallback or synthetic text perturbation.",
        r"\end{enumerate}",

        r"\begin{table}[H]\centering\caption{Execution provenance and cryptographic SHA-256 output fingerprints across all 7 genuine image-only OCR engines.}\label{tab:provenance}\scriptsize\setlength{\tabcolsep}{4pt}",
        r"\begin{tabularx}{\textwidth}{@{}l l c c c X@{}}\toprule",
        r"\textbf{OCR Engine} & \textbf{Execution Hardware} & \textbf{Valid Pages} & \textbf{Mean Chars} & \textbf{SHA-256 Prefix} & \textbf{Recognition Architecture (Strictly Raw PNG Input)} \\\midrule",
        *t9_rows,
        r"\bottomrule\end{tabularx}\end{table}",

        # ==================== SECTION 4 ====================
        r"\section{Independent Reviewer Stratified Random-Sample Audit Framework}\label{sec:audit}",
        r"To enable external linguistic verification without requiring re-annotation of all 38 pages, we constructed a reproducible stratified random audit sample (\texttt{prepare\_independent\_audit.py}, fixed \texttt{seed=42}) covering \textbf{10 core prose pages (26.3\% of the corpus)}: 3 Development pages (\texttt{p001}, \texttt{p002}, \texttt{p011}) and 7 Held-Out Test pages (\texttt{p017}, \texttt{p018}, \texttt{p023} from \texttt{ch02}; \texttt{p100}, \texttt{p103} from \texttt{ch08}; \texttt{p108}, \texttt{p112} from \texttt{ch09}), encompassing \textbf{186 gold items} (145 entity character spans, 31 directed relations, and 10 event frames; Table~\ref{tab:auditsample}).",
        r"Adapted from the multi-stage quality-validation protocol of Ali, Rabby et al.\ (2023, Section~3.4), an independent third-party auditor inspects each sampled page scan alongside the highlighted context window in \texttt{random\_sample\_10pages\_audit.csv} and assigns one of three decisions: \textbf{Accept} (exact boundary and ontology label valid), \textbf{Modify} (referential mention valid, minor boundary/type adjustment noted), or \textbf{Reject} (spurious or ungrounded annotation). Running \texttt{score\_independent\_audit.py} on the completed sheet automatically outputs Span Boundary Accuracy (\%), Ontology Label Agreement (\%), and Auditor-vs.-Gold Cohen's $\kappa$. Table~\ref{tab:auditexcerpt} displays a 12-item cross-chapter excerpt of the audit worksheet.",

        r"\begin{table}[H]\centering\caption{Composition of the stratified 10-page random audit sample (\texttt{seed=42}, 26.3\% of the 38-page corpus).}\label{tab:auditsample}\footnotesize\setlength{\tabcolsep}{7pt}",
        r"\begin{tabular}{@{}lcccccc@{}}\toprule",
        r"\textbf{Sampled Page} & \textbf{Chapter} & \textbf{Split} & \textbf{Entity Spans} & \textbf{Directed Relations} & \textbf{Event Frames} & \textbf{Total Audit Items} \\\midrule",
        *t10_rows,
        r"\midrule",
        f"\\textbf{{Total Sample (10 / 38 Pages)}} & \\textbf{{4 Chapters}} & \\textbf{{3 Dev + 7 Test}} & \\textbf{{{tot_ae}}} & \\textbf{{{tot_ar}}} & \\textbf{{{tot_aev}}} & \\textbf{{{tot_all}}} \\\\",
        r"\bottomrule\end{tabular}\end{table}",

        r"{\scriptsize\setlength{\tabcolsep}{3.5pt}",
        r"\begin{longtable}{@{}p{2.15cm}p{2.75cm}p{3.45cm}p{6.55cm}p{1.80cm}@{}}",
        r"\caption{Representative 12-item cross-chapter excerpt from the 186-item independent reviewer audit worksheet.}\label{tab:auditexcerpt}\\",
        r"\toprule",
        r"\textbf{Audit ID} & \textbf{Level \& Offsets} & \textbf{Gold Span / Triple / Trigger} & \textbf{Verbatim Enclosing Textbook Context (\texttt{[span]} marked)} & \textbf{Decision} \\\midrule",
        r"\endfirsthead",
        r"\multicolumn{5}{@{}l}{\small\textbf{Table \thetable\ (continued):} Representative cross-chapter independent reviewer audit worksheet excerpt.}\\[3pt]",
        r"\toprule",
        r"\textbf{Audit ID} & \textbf{Level \& Offsets} & \textbf{Gold Span / Triple / Trigger} & \textbf{Verbatim Enclosing Textbook Context (\texttt{[span]} marked)} & \textbf{Decision} \\\midrule",
        r"\endhead",
        r"\midrule\multicolumn{5}{r@{}}{\emph{Continued on next page...}}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
        *t11_rows,
        r"\end{longtable}}",

        # ==================== SECTION 5 ====================
        r"\section{Core RQ1: Seven-System Held-Out Test OCR Quality and Entity Survival (C2)}\label{sec:rq1}",
        r"Table~\ref{tab:c2err} and Table~\ref{tab:c2tacc} report recognition error rates and target-based historical entity survival across all \textbf{seven} OCR architectures on the 27 verbatim held-out test pages, complete with non-parametric \textbf{95\% bootstrap confidence intervals} (1,000 page-level resamples, \texttt{seed=42}). The composite selection score is defined as $\text{Comp} = \text{Acc}_{\text{norm}} \times (1 - \overline{\text{CER}})$.",

        r"\begin{table}[H]\centering\caption{OCR recognition error rates on the 27 verbatim held-out test pages with 95\% bootstrap CIs (RQ1 --- C2).}\label{tab:c2err}\footnotesize\setlength{\tabcolsep}{4.8pt}",
        r"\begin{tabular}{@{}clccccc@{}}\toprule",
        r"\textbf{Rank} & \textbf{OCR System} & \textbf{Mean CER (95\% CI)} & \textbf{Median CER} & \textbf{Mean WER (95\% CI)} & \textbf{Composite} & \textbf{C3 Role} \\\midrule",
        *t12_rows,
        r"\bottomrule\end{tabular}\end{table}",

        r"\begin{table}[H]\centering\caption{Target-based factual recognition accuracy (\%) across historical entity classes on the 27 held-out test pages.}\label{tab:c2tacc}\footnotesize\setlength{\tabcolsep}{5.2pt}",
        r"\begin{tabular}{@{}lcccccc@{}}\toprule",
        r"\textbf{OCR System} & \textbf{Raw Acc} & \textbf{Norm Acc (95\% CI)} & \textbf{Stemmed Acc} & \textbf{\texttt{PERSON}} & \textbf{\texttt{DATE/PERIOD}} & \textbf{\texttt{LOCATION}} \\\midrule",
        *t13_rows,
        r"\bottomrule\end{tabular}\end{table}",

        r"\textbf{Architectural Interpretation of RQ1 Findings.} Four substantive patterns emerge across the seven evaluated systems:",
        r"\begin{enumerate}[leftmargin=16pt,itemsep=2pt,topsep=2pt]",
        r"\item \textbf{Commercial Multimodal Vision Superiority (\texttt{gemini\_raw}, Rank \#1):} \texttt{gemini\_raw} achieves the lowest character and word error rates on the held-out test set ($\overline{\text{CER}} = 4.30\%$ $[1.44, 8.58]$, median $\text{CER} = \mathbf{0.93\%}$, $\overline{\text{WER}} = 9.38\%$ $[5.22, 15.03]$) and the highest composite score ($\mathbf{0.9002}$), preserving $94.06\%$ of target historical entities ($99.00\%$ \texttt{LOCATION}, $93.65\%$ \texttt{DATE/PERIOD}, $91.11\%$ \texttt{PERSON}). The small gap between median ($0.93\%$) and mean ($4.30\%$) CER reflects minor layout linearization reorderings on two multi-box activity pages rather than character misrecognition.",
        r"\item \textbf{Layout-Segmented GPU Transformers Outperform CRNN and Classical LSTM (\texttt{surya}, \texttt{marker\_ocr}, \texttt{easyocr}):} Dedicated line-detection and layout-aware Transformer pipelines on the Colab T4 GPU form a strong second tier: \texttt{surya} achieves the highest normalized target entity survival ($94.22\%$ $[91.50, 96.76]$, Composite $= 0.8681$), while \texttt{marker\_ocr} achieves lower overall CER ($5.91\%$ $[3.73, 8.25]$) and WER ($11.90\%$) with $96.72\%$ \texttt{PERSON} accuracy (Composite $= 0.8659$, injecting occasional Markdown heading/table symbols that slightly lower raw location string matching). \texttt{easyocr} ($\overline{\text{CER}} = 8.49\%$, $\overline{\text{WER}} = 30.65\%$, Composite $= 0.8235$) preserves short prose stems well ($91.81\%$ \texttt{PERSON}) but struggles with Bangla digit runs ($76.19\%$ \texttt{DATE/PERIOD}) and word-spacing boundaries.",
        r"\item \textbf{Classical Tesseract Conjunct Degradation and Preprocessing Gain (\texttt{tesseract\_preproc} vs.\ \texttt{tesseract\_raw}):} Raw Tesseract 5 (\texttt{ben}) exhibits $\overline{\text{CER}} = 12.99\%$ $[10.21, 16.23]$ and $\overline{\text{WER}} = 30.33\%$, dropping target accuracy to $84.37\%$ ($85.02\%$ on multi-conjunct \texttt{PERSON} names such as \bn{জগজিৎ সিং অরোরা} and \bn{সোহরাওয়ার্দী}). OpenCV CLAHE + Otsu preprocessing consistently reduces CER to $12.46\%$ and recovers $+1.94$ percentage points of target entity accuracy ($86.31\%$, $+6.13$ points on \texttt{LOCATION}), confirming \texttt{gemini\_raw} and \texttt{tesseract\_raw} as well-separated Strong vs.\ Weaker OCR conditions for \texttt{C3}.",
        r"\item \textbf{Why Full-Page 4-Bit 7B Open-Weight VLM Truncates on Dense Bangla Prose (\texttt{qwen\_vl}, Rank \#7):} Executing 4-bit NF4 \texttt{Qwen2.5-VL-7B-Instruct} on a 15\,GB Colab T4 GPU yields clean end-to-end transcriptions on shorter textbook pages (e.g., \texttt{p015}, $1,636$ gold chars $\rightarrow$ $1,655$ output chars), yet degrades sharply to $\overline{\text{CER}} = 35.40\%$ $[30.78, 39.70]$ (mean output $1,892.0$ chars) across the full 27-page set. Inspection of raw outputs confirms a structural tokenization bottleneck: because Qwen's multilingual BPE tokenizer encodes Bangla Unicode script at high token fertility ($\sim 1.05\text{--}1.15$ tokens per character), dense $2,700\text{--}3,498$-character pages hit the T4-safe \texttt{max\_new\_tokens=2048} generation cap, truncating the bottom $25\text{--}30\%$ of the page. Line-segmented GPU OCR (\texttt{surya}, \texttt{marker\_ocr}) avoids full-page autoregressive KV-cache exhaustion entirely.",
        r"\end{enumerate}",

        # ==================== SECTION 6 ====================
        r"\section{Core RQ2: End-to-End Error Propagation and Three-Part Attribution (C3)}\label{sec:rq2}",
        r"Holding the extraction pipeline strictly frozen at \texttt{v1.0-frozen-pre-test} (\texttt{Arm A: No Correction}, \texttt{S1} structure-aware chunking $\le 2,500$ chars, \texttt{Gemini} extractor at $T = 0.0$, and Phase 5b deterministic post-processing), we evaluated end-to-end knowledge graph extraction once across our three core input conditions on the 27 verbatim test pages (Tables~\ref{tab:c3main}--\ref{tab:c3cat}).",

        r"\begin{table}[H]\centering\caption{End-to-end information extraction performance on the 27 held-out test pages with 95\% bootstrap CIs on $F_1$ (RQ2 --- C3).}\label{tab:c3main}\footnotesize\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{@{}lcccccc@{}}\toprule",
        r" & \multicolumn{3}{c}{\textbf{Tier 1 (Strict Surface Match)}} & \multicolumn{3}{c}{\textbf{Tier 2 (Position-Aligned Structural Match)}} \\\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"\textbf{Experimental Condition} & \textbf{Prec} & \textbf{Rec} & \textbf{F1 (95\% CI)} & \textbf{Prec} & \textbf{Rec} & \textbf{F1 (95\% CI)} \\\midrule",
        r"Oracle (Clean Verbatim Gold Text) & 1.0000 & 1.0000 & \textbf{1.0000} [1.0000, 1.0000] & 1.0000 & 1.0000 & \textbf{1.0000} [1.0000, 1.0000] \\",
        f"Strong OCR (\\texttt{{gemini\\_raw}}) & {s_perf['tier1_precision']:.4f} & {s_perf['tier1_recall']:.4f} & \\textbf{{{s_perf['tier1_f1']:.4f}}} [{s_perf['tier1_f1_95_ci'][0]:.4f}, {s_perf['tier1_f1_95_ci'][1]:.4f}] & {s_perf['tier2_precision']:.4f} & {s_perf['tier2_recall']:.4f} & \\textbf{{{s_perf['tier2_f1']:.4f}}} [{s_perf['tier2_f1_95_ci'][0]:.4f}, {s_perf['tier2_f1_95_ci'][1]:.4f}] \\\\",
        f"Weaker OCR (\\texttt{{tesseract\\_raw}}) & {w_perf['tier1_precision']:.4f} & {w_perf['tier1_recall']:.4f} & \\textbf{{{w_perf['tier1_f1']:.4f}}} [{w_perf['tier1_f1_95_ci'][0]:.4f}, {w_perf['tier1_f1_95_ci'][1]:.4f}] & {w_perf['tier2_precision']:.4f} & {w_perf['tier2_recall']:.4f} & \\textbf{{{w_perf['tier2_f1']:.4f}}} [{w_perf['tier2_f1_95_ci'][0]:.4f}, {w_perf['tier2_f1_95_ci'][1]:.4f}] \\\\",
        r"\bottomrule\end{tabular}\end{table}",

        r"\begin{table}[H]\centering\caption{Category-specific extraction $F_1$ breakdown (Tier 1 / Tier 2) and unsupported evidence rate on the 27 test pages.}\label{tab:c3cat}\footnotesize\setlength{\tabcolsep}{5.8pt}",
        r"\begin{tabular}{@{}lcccc@{}}\toprule",
        r"\textbf{Experimental Condition} & \textbf{Entity ($F_{1,\text{T1}} / F_{1,\text{T2}}$)} & \textbf{Relation ($F_{1,\text{T1}} / F_{1,\text{T2}}$)} & \textbf{Event ($F_{1,\text{T1}} / F_{1,\text{T2}}$)} & \textbf{Unsupported Evidence Rate} \\\midrule",
        r"Oracle (Clean Verbatim Gold Text) & 1.0000 / 1.0000 & 1.0000 / 1.0000 & 1.0000 / 1.0000 & 0.00\% \\",
        f"Strong OCR (\\texttt{{gemini\\_raw}}) & {s_perf['categories']['entities']['tier1_f1']:.4f} / {s_perf['categories']['entities']['tier2_f1']:.4f} & {s_perf['categories']['relations']['tier1_f1']:.4f} / {s_perf['categories']['relations']['tier2_f1']:.4f} & {s_perf['categories']['events']['tier1_f1']:.4f} / {s_perf['categories']['events']['tier2_f1']:.4f} & \\textbf{{{s_perf['unsupported_rate']*100:.2f}\\%}} \\\\",
        f"Weaker OCR (\\texttt{{tesseract\\_raw}}) & {w_perf['categories']['entities']['tier1_f1']:.4f} / {w_perf['categories']['entities']['tier2_f1']:.4f} & {w_perf['categories']['relations']['tier1_f1']:.4f} / {w_perf['categories']['relations']['tier2_f1']:.4f} & {w_perf['categories']['events']['tier1_f1']:.4f} / {w_perf['categories']['events']['tier2_f1']:.4f} & \\textbf{{{w_perf['unsupported_rate']*100:.2f}\\%}} \\\\",
        r"\bottomrule\end{tabular}\end{table}",

        r"\subsection{Formal Definitions and Uniform Four-Decimal Three-Part Error Attribution}\label{sec:attribution}",
        r"To disentangle superficial spelling damage from deeper discourse-level extraction failure, let $F_{1,\text{Oracle}}$ denote clean-text reference performance ($1.0000$), let $F_{1,\text{T1}}$ denote \textbf{Tier 1 Strict Surface Match} $F_1$ (requiring exact Unicode-normalized, suffix-stripped stem equality and identical ontology category/predicate), and let $F_{1,\text{T2}}$ denote \textbf{Tier 2 Position-Aligned Structural Match} $F_1$. Tier 2 is constructed strictly as a mathematical superset of Tier 1: every Tier 1 true positive is automatically a Tier 2 true positive, and an OCR-corrupted prediction is additionally credited if its Levenshtein-projected character interval overlaps the gold interval at $\text{IoU} \ge 0.5$ with matching ontology role, guaranteeing $F_{1,\text{Oracle}} \ge F_{1,\text{T2}} \ge F_{1,\text{T1}}$. Total degradation decomposes additively without residual:",
        r"\begin{align}",
        r"\text{Total OCR Cost} &= F_{1,\text{Oracle}} - F_{1,\text{T1}}, \label{eq:totcost} \\",
        r"\text{Surface Spelling Loss} &= F_{1,\text{T2}} - F_{1,\text{T1}}, \label{eq:surfloss} \\",
        r"\text{Structural Comprehension Loss} &= F_{1,\text{Oracle}} - F_{1,\text{T2}}, \label{eq:structloss} \\",
        r"\text{Total OCR Cost} &= \text{Surface Spelling Loss} + \text{Structural Comprehension Loss}. \label{eq:additivity}",
        r"\end{align}",

        r"\begin{table}[H]\centering\caption{Three-part error attribution on the 27 held-out test pages (uniform four-decimal precision; exact component additivity).}\label{tab:attribution}\footnotesize\setlength{\tabcolsep}{6pt}",
        r"\begin{tabular}{@{}lcccccc@{}}\toprule",
        r"\textbf{Experimental Condition} & \textbf{$F_{1,\text{Oracle}}$} & \textbf{$F_{1,\text{T1}}$} & \textbf{$F_{1,\text{T2}}$} & \textbf{Total OCR Cost} & \textbf{Surface Loss} & \textbf{Structural Loss} \\\midrule",
        f"Strong OCR (\\texttt{{gemini\\_raw}}) & {s_attr['oracle_f1']:.4f} & {s_attr['tier1_f1']:.4f} & {s_attr['tier2_f1']:.4f} & \\textbf{{{s_attr['total_ocr_cost']:.4f}}} & {s_attr['surface_spelling_loss']:.4f} & {s_attr['structural_comprehension_loss']:.4f} \\\\",
        f"Weaker OCR (\\texttt{{tesseract\\_raw}}) & {w_attr['oracle_f1']:.4f} & {w_attr['tier1_f1']:.4f} & {w_attr['tier2_f1']:.4f} & \\textbf{{{w_attr['total_ocr_cost']:.4f}}} & \\textbf{{{w_attr['surface_spelling_loss']:.4f}}} & {w_attr['structural_comprehension_loss']:.4f} \\\\",
        r"\bottomrule\end{tabular}\end{table}",

        r"\textbf{Substantive Interpretation of RQ2.} First, moving from Strong OCR (\texttt{gemini\_raw}) to Weaker OCR (\texttt{tesseract\_raw}) lowers Tier 1 strict extraction $F_1$ from $0.3989$ to $0.3522$ (Total OCR Cost rising from $0.6011$ to $0.6478$), with directed \textbf{Relation Tier 1 $F_1$ dropping by one-third} ($0.2293 \rightarrow 0.1527$) because relation triples require both head and tail entity stems plus predicate context to survive simultaneously. Second, Tier 2 position-aligned matching recovers $+0.0737$ $F_1$ on Weaker OCR (and $+0.1065$ on Weaker OCR relations: $0.1527 \rightarrow 0.2592$), proving that a substantial fraction of LLM extractions on noisy text are structurally grounded at the right textbook span despite corrupted surface conjuncts. Third, and most critically for archival deployment, \textbf{the unsupported evidence rate surges $13.0\times$ from $1.55\%$ under Strong OCR to $20.09\%$ under Weaker OCR}: when raw Tesseract garbles historical clauses, the LLM silently repairs broken tokens from parametric memory, generating strings that fail exact span verification against the source OCR text.",

        r"\subsection{CER-Bin Analysis ($N = 54$ Pooled Page--OCR Pairs), Predictors, and McNemar Test}\label{sec:cerbins}",
        r"To analyze extraction degradation across continuous OCR noise regimes, page-level observations are pooled across both core OCR conditions (\texttt{gemini\_raw} and \texttt{tesseract\_raw}) over all 27 unique test pages, yielding an explicit denominator of \textbf{$N = 54$ page--OCR-condition pairs} ($27\text{ unique test pages} \times 2\text{ core OCR systems}$; Table~\ref{tab:cerbins}). Unlike synthetic noise regimes that collapse into extreme bins, real image-only OCR populates all three empirical quality tiers ($18 + 10 + 26 = 54/54$), with mean Tier 1 $F_1$ drop escalating to $66.43\%$ in the High-CER ($>5.0\%$) bin.",
        r"Across all $N = 54$ pairs (Table~\ref{tab:predictors}), \textbf{Average Page CER} exhibits the stronger linear correlation magnitude with downstream Tier 1 $F_1$ drop ($r = 0.2035$, $|r| = 0.2035$, two-tailed $p = 0.1400$) relative to \textbf{Target Entity Accuracy} ($r = -0.1747$, $|r| = 0.1747$, $p = 0.2064$), mirroring the identical ranking observed on the Development set ($r = 0.2093$ vs.\ $r = -0.1488$). Moderate page-level linear $r$ values reflect genuine chapter-density variance across full-page prose, whereas \textbf{McNemar's continuity-corrected paired test} across matched gold items isolates within-page OCR impact directly and confirms a \textbf{statistically significant extraction advantage for Strong OCR over Weaker OCR} ($\chi^2 = 5.4382, p = \mathbf{0.0197} < 0.05$, with $b = 56$ gold items recovered exclusively under Strong OCR vs.\ $c = 33$ under Weaker OCR).",

        r"\begin{table}[H]\centering\caption{Downstream Tier 1 $F_1$ degradation across CER quality bins over $N = 54$ pooled page--OCR-condition pairs.}\label{tab:cerbins}\footnotesize\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabularx}{\textwidth}{@{}llcccX@{}}\toprule",
        r"\textbf{CER Bin} & \textbf{Page CER Range} & \textbf{Pairs ($n/54$)} & \textbf{Strong / Weaker} & \textbf{Mean T1 $F_1$ Drop} & \textbf{Dominant Empirical Error Mechanism} \\\midrule",
        f"Low Noise & $< 2.0\\%$ & {cb['low_cer_under_2pct']['n_page_ocr_pairs']} & {cb['low_cer_under_2pct']['strong_ocr_pairs']} / {cb['low_cer_under_2pct']['weaker_ocr_pairs']} & {cb['low_cer_under_2pct']['mean_f1_drop']*100:.2f}\\% & Granularity differences \\& punctuation variance \\\\",
        f"Moderate Noise & $2.0\\text{{--}}5.0\\%$ & {cb['moderate_cer_2_to_5pct']['n_page_ocr_pairs']} & {cb['moderate_cer_2_to_5pct']['strong_ocr_pairs']} / {cb['moderate_cer_2_to_5pct']['weaker_ocr_pairs']} & {cb['moderate_cer_2_to_5pct']['mean_f1_drop']*100:.2f}\\% & Multi-box reading-order shifts \\& ligature splits \\\\",
        f"High Noise & $> 5.0\\%$ & {cb['high_cer_over_5pct']['n_page_ocr_pairs']} & {cb['high_cer_over_5pct']['strong_ocr_pairs']} / {cb['high_cer_over_5pct']['weaker_ocr_pairs']} & {cb['high_cer_over_5pct']['mean_f1_drop']*100:.2f}\\% & Severe conjunct corruption \\& $20.09\\%$ ungrounded spans \\\\",
        r"\midrule",
        f"\\textbf{{Total Pooled}} & \\textbf{{All Regimes}} & \\textbf{{{cb['total_pooled']['n_page_ocr_pairs']}}} & \\textbf{{{cb['total_pooled']['strong_ocr_pairs']} / {cb['total_pooled']['weaker_ocr_pairs']}}} & \\textbf{{{cb['total_pooled']['mean_f1_drop']*100:.2f}\\%}} & \\textbf{{27 unique test pages $\\times$ 2 core OCR systems ($N=54$)}} \\\\",
        r"\bottomrule\end{tabularx}\end{table}",

        r"\begin{table}[H]\centering\caption{Linear predictor comparison ($N = 54$ page--OCR pairs) and paired McNemar significance on the held-out test set.}\label{tab:predictors}\footnotesize\setlength{\tabcolsep}{5pt}",
        r"\begin{tabularx}{\textwidth}{@{}lccX@{}}\toprule",
        r"\textbf{Evaluated Predictor / Paired Test} & \textbf{Statistic} & \textbf{Two-Tailed $p$-value} & \textbf{Statistical Interpretation} \\\midrule",
        f"Average Page CER vs.\\ Tier 1 $F_1$ Drop & $r = {pa['cer_vs_f1_drop_r']:.4f}$ & ${fmt_p(pa['cer_vs_f1_drop_p'])}$ & \\textbf{{Strongest linear predictor}} by absolute magnitude ($|r| = {abs(pa['cer_vs_f1_drop_r']):.4f} > {abs(pa['target_acc_vs_f1_drop_r']):.4f}$) \\\\",
        f"Target Entity Accuracy vs.\\ Tier 1 $F_1$ Drop & $r = {pa['target_acc_vs_f1_drop_r']:.4f}$ & ${fmt_p(pa['target_acc_vs_f1_drop_p'])}$ & Complementary negative diagnostic of named-entity survival ($|r| = {abs(pa['target_acc_vs_f1_drop_r']):.4f}$) \\\\",
        f"McNemar's Continuity-Corrected Paired Test & $\\chi^2 = {mc['statistic']:.4f}$ & $\\mathbf{{{fmt_p(mc['p_value'])}}}$ & \\textbf{{Statistically significant}} Strong vs.\\ Weaker OCR difference ($b = {mc['b']}, c = {mc['c']}$) \\\\",
        r"\bottomrule\end{tabularx}\end{table}",

        # ==================== SECTION 7 ====================
        r"\section{Secondary RQ3: Development-Set Ablations (\texttt{A1}--\texttt{A3}) and Cross-Split Synthesis}\label{sec:rq3}",
        r"Prior to freezing \texttt{v1.0-frozen-pre-test}, three controlled ablations were conducted exclusively on the 11 Development pages (\texttt{ch01}, \texttt{p001}--\texttt{p011}; $N = 22$ pooled page--OCR pairs, where Strong OCR achieved Tier 1/Tier 2 $F_1 = 0.5683 / 0.6108$ with $2.51\%$ unsupported rate and Weaker OCR achieved $0.4862 / 0.5504$ with $21.89\%$ unsupported rate, McNemar $\chi^2 = 32.0294, p < 0.000001$). Tables~\ref{tab:a1a2} and~\ref{tab:a3} summarize the design trade-offs that justified our frozen test configuration:",

        r"\begin{table}[H]\centering\caption{Summary of Development-set post-OCR correction (Ablation \texttt{A1}) and chunking strategy (Ablation \texttt{A2}) results.}\label{tab:a1a2}\scriptsize\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabularx}{\textwidth}{@{}l l c c c X@{}}\toprule",
        r"\textbf{Ablation} & \textbf{Engine \& Arm / Strategy} & \textbf{Mean CER / Chunks} & \textbf{Tier 1 $F_1$} & \textbf{Tier 2 $F_1$} & \textbf{Empirical Takeaway on \texttt{ch01} (11 Dev Pages)} \\\midrule",
        r"\texttt{A1} (Corr.) & \texttt{gemini\_raw} + Arm A (No Correction) & CER $2.12\%$ & 0.5683 & 0.6108 & Clean baseline preserved without over-correction risk \\",
        r"\texttt{A1} (Corr.) & \texttt{gemini\_raw} + Arm B (BanglaBERT+Guard) & CER $3.52\%$ & 0.5317 & 0.5715 & Masked-LM substitutions degrade already-clean VLM text ($-0.0393$ T2) \\",
        r"\texttt{A1} (Corr.) & \texttt{gemini\_raw} + Arm C (LLM Fix+Trim) & CER $2.22\%$ & \textbf{0.5713} & \textbf{0.6141} & Conservative alignment trimming yields slight $+0.0033$ T2 gain \\",
        r"\texttt{A1} (Corr.) & \texttt{tesseract\_raw} + Arm A (No Correction) & CER $15.14\%$ & 0.4862 & 0.5504 & Uncorrected noisy baseline (WER $32.44\%$) \\",
        r"\texttt{A1} (Corr.) & \texttt{tesseract\_raw} + Arm B (BanglaBERT+Guard) & CER $15.45\%$ & \textbf{0.4910} & \textbf{0.5558} & Reduces WER ($32.44\% \rightarrow 26.68\%$) and lifts noisy T2 $F_1$ ($+0.0054$) \\",
        r"\texttt{A1} (Corr.) & \texttt{tesseract\_raw} + Arm C (LLM Fix+Trim) & CER $20.48\%$ & 0.4795 & 0.5428 & Unconstrained rewriting drifts character offsets on heavy noise \\",
        r"\midrule",
        r"\texttt{A2} (Chunk) & \texttt{S1} Structure-Aware ($\le 2,500$ chars) & 19 / 18 chunks & \textbf{0.5683} & \textbf{0.4862} (Weak T1) & \textbf{Optimal:} preserves cross-sentence discourse relations \\",
        r"\texttt{A2} (Chunk) & \texttt{S2} Fixed-Window Overlap & 18 / 17 chunks & 0.5399 & 0.4619 (Weak T1) & Mid-paragraph boundary splits lose $-0.0284$ / $-0.0243$ $F_1$ \\",
        r"\texttt{A2} (Chunk) & \texttt{S3} Sentence-Level Splitting & 374 / 295 chunks & 0.4473 & 0.2952 (Weak T1) & Severe coreference fragmentation ($-0.1210$ Strong, $-0.1910$ Weak) \\",
        r"\bottomrule\end{tabularx}\end{table}",

        r"\begin{table}[H]\centering\caption{Development-set prompting paradigm, multi-run stability, and closed- vs.\ open-weight LLM comparison (Ablation \texttt{A3}).}\label{tab:a3}\scriptsize\setlength{\tabcolsep}{5pt}",
        r"\begin{tabularx}{\textwidth}{@{}l c c c X@{}}\toprule",
        r"\textbf{Ablation \texttt{A3} Dimension / Configuration} & \textbf{Schema Valid} & \textbf{Precision / $\sigma$} & \textbf{F1 / Agreement} & \textbf{Architectural Interpretation} \\\midrule",
        r"Few-Shot Joint Prompting (Single-Pass Ontology) & 100.0\% & Prec $0.9125$ & \textbf{0.9036} & Outperforms Zero-Shot Joint ($0.8680$) and Few-Shot Per-Type ($0.8838$) \\",
        r"3-Run Stochastic Stability ($T = 0.2, n = 3$) & 100.0\% & $\sigma = \pm 0.0029$ & \textbf{0.9417} & High pairwise extraction repeatability (mean gold $F_1 = 0.8960 \pm 0.0037$) \\",
        r"Primary Closed-Weight LLM (\texttt{Gemini} Flash, $T=0.0$) & \textbf{100.0\%} & T1 $0.5683$ & T2 \textbf{0.6108} & 100\% Pydantic JSON adherence, low unsupported rate ($2.51\%$) \\",
        r"Open-Weight 4-Bit LLM (\texttt{Qwen2.5-7B-Instruct}, T4) & 26.3\% & T1 $0.0412$ & T2 $0.0412$ & Severe JSON truncation on nested Bangla schemas under 4-bit T4 VRAM limits \\",
        r"\bottomrule\end{tabularx}\end{table}",

        r"\textbf{Cross-Split Scientific Consistency (Development vs.\ Verbatim Held-Out Test Set).} Across both independent splits, every primary research conclusion replicates cleanly: (1) \texttt{gemini\_raw} consistently dominates \texttt{tesseract\_raw} in factual entity survival ($99.02\%$ vs.\ $83.42\%$ on Dev; $94.06\%$ vs.\ $84.37\%$ on Test); (2) raw Tesseract noise triggers an order-of-magnitude surge in ungrounded/hallucinated LLM extractions ($2.51\% \rightarrow 21.89\%$ [$8.7\times$] on Dev; $1.55\% \rightarrow 20.09\%$ [$13.0\times$] on Test); (3) structural comprehension loss outweighs pure surface spelling loss in both splits, while Tier 2 position-aligned evaluation consistently recovers significantly more corrupted surface spans on Weaker OCR ($+0.0642$ Dev, $+0.0737$ Test) than on Strong OCR ($+0.0425$ Dev, $+0.0561$ Test); and (4) \textbf{Average Page CER} exhibits stronger linear correlation with Tier 1 $F_1$ drop than Target Entity Accuracy on both splits ($r = 0.2093$ vs.\ $-0.1488$ on Dev; $r = 0.2035$ vs.\ $-0.1747$ on Test), while paired McNemar tests confirm statistically significant Strong-vs.-Weaker divergence ($p < 0.000001$ on Dev; $p = 0.0197 < 0.05$ on Test).",

        # ==================== SECTION 8 ====================
        r"\section{Methodological Limitations, Provenance Statement, and References}\label{sec:limitations}",
        r"\textbf{Acknowledged Limitations.} First, while our 38-page verbatim gold corpus spans four distinct thematic chapters (colonial-era nationalism, the 1971 Liberation War, constitutional democracy/elections, and international UN diplomacy), all scans originate from a single computer-composed NCTB textbook series; generalizing to degraded archival newsprint or nineteenth-century letterpress documents (where Ali, Rabby et al., 2023 report lower recognition rates than computer-composed print) warrants dedicated domain extension. Second, our open-weight 7B comparisons (\texttt{Qwen2.5-VL-7B-Instruct} in \texttt{C2} and \texttt{Qwen2.5-7B-Instruct} in \texttt{A3}) reflect 4-bit NF4 execution within a single 15\,GB NVIDIA T4 GPU budget (\texttt{max\_new\_tokens=2048}); multi-GPU bf16 deployment or line-cropped VLM inference would mitigate full-page Bangla BPE token truncation. Third, the stratified 10-page random audit package (Section~\ref{sec:audit}) provides a standardized worksheet and automated scorer (\texttt{score\_independent\_audit.py}) so external linguistic audit metrics can be reported directly alongside dual-annotator agreement.",
        r"\par\vspace{3pt}\textbf{Reproducibility and Data Provenance Statement.} All textbook scans derive from publicly distributed NCTB educational material. Every pipeline module, configuration file (\texttt{configs/config.yaml}, \texttt{seed=42}), independent dual-annotator JSON record, GPU OCR runner, and statistical evaluation script is publicly archived in the project repository (\url{https://github.com/Rsk200/bengali-historical-ocr-ie}) alongside pre-test freeze tag \texttt{v1.0-frozen-pre-test}.",

        r"\subsection*{References}",
        r"\addcontentsline{toc}{subsection}{References}",
        r"\begin{itemize}[leftmargin=14pt,label={},itemsep=2.5pt,topsep=2pt]\small",
        r"\item \hangindent=14pt Ali, H., Rabby, A. S. A., Islam, M. M., Mahamud, A. K. M., Hasan, N., \& Rahman, F. (2023). Gold standard Bangla OCR dataset: An in-depth look at data preprocessing and annotation processes. In \textit{Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing: Industry Track} (pp.\ 460--470). Association for Computational Linguistics. \url{https://aclanthology.org/2023.emnlp-industry.44/}",
        r"\item \hangindent=14pt Bhattacharjee, A., Hasan, T., Ahmad, W., Samin, K., Islam, M. S., Iqbal, A., Rahman, M. S., \& Shahriyar, R. (2022). BanglaBERT: Language model pretraining and benchmarks for low-resource language understanding evaluation in Bangla. In \textit{Findings of the Association for Computational Linguistics: NAACL 2022} (pp.\ 1318--1327).",
        r"\item \hangindent=14pt Biswas, M., Islam, R., Shom, G. K., Shopon, M., Mohammed, N., Momen, S., \& Abedin, A. (2017). BanglaLekha-Isolated: A multi-purpose comprehensive dataset of handwritten Bangla isolated characters. \textit{Data in Brief}, 12, 103--107.",
        r"\item \hangindent=14pt Fleiss, J. L. (1971). Measuring nominal scale agreement among many raters. \textit{Psychological Bulletin}, 76(5), 378--382.",
        r"\item \hangindent=14pt McHugh, M. L. (2012). Interrater reliability: The kappa statistic. \textit{Biochemia Medica}, 22(3), 276--282.",
        r"\item \hangindent=14pt McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. \textit{Psychometrika}, 12(2), 153--157.",
        r"\item \hangindent=14pt Rabby, A. S. A., Haque, S., Islam, M. S., Abujar, S., \& Hossain, S. A. (2019). Ekush: A multipurpose and multitype comprehensive database for online off-line Bangla handwritten characters. In \textit{Recent Trends in Image Processing and Pattern Recognition} (pp.\ 149--158). Springer.",
        r"\item \hangindent=14pt Roy, K., Hossain, M. S., Saha, P., Rohan, S., Ashrafi, I., Rezwan, I. M., Rahman, F., Mohammed, N., et al.\ (2023). A multifaceted evaluation of representation of graphemes for practically effective Bangla OCR. \textit{International Journal on Document Analysis and Recognition (IJDAR)}, 26, 1--23.",
        r"\item \hangindent=14pt Shihab, M. I. H., Hasan, M. R., Emon, M. R., Hossen, S. M., Ansary, M. N., Ahmed, I., et al.\ (2023). BaDLAD: A large multi-domain Bengali document layout analysis dataset. In \textit{International Conference on Document Analysis and Recognition (ICDAR)} (pp.\ 326--341). Springer.",
        r"\end{itemize}",
        r"\end{document}",
    ])

    # Enforce zero meta-review or informal terminology anywhere in the monograph TeX
    for forbidden in ["supervisor", "review 1", "review 2", "feedback", "traceability", "path_b", "local pc"]:
        assert forbidden not in tex.lower(), f"Forbidden meta-term detected in monograph: {forbidden}"

    tex_path = res_dir / "Bengali_Historical_OCR_IE_Unified_Report_v1_1.tex"
    tex_path.write_text(tex, encoding="utf-8")

    assert XELATEX_EXE.exists(), f"XeLaTeX executable not found at {XELATEX_EXE}"
    for pass_idx in (1, 2):
        proc = subprocess.run(
            [str(XELATEX_EXE), "--enable-installer", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=str(res_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            print(proc.stdout[-4000:])
            print(proc.stderr[-2000:])
            raise RuntimeError(f"XeLaTeX failed on pass {pass_idx} with exit code {proc.returncode}")

    for ext in (".aux", ".log", ".out", ".toc"):
        aux_f = res_dir / f"{tex_path.stem}{ext}"
        if aux_f.exists():
            aux_f.unlink()

    compiled_pdf = res_dir / "Bengali_Historical_OCR_IE_Unified_Report_v1_1.pdf"
    assert compiled_pdf.exists(), "Compiled unified PDF not found!"

    # Place ONLY ONE SINGLE FINAL PDF in final_report/ and clean any legacy folder names
    for legacy_dir in [PKG_ROOT / "FINAL_PDFS_FOR_SUPERVISOR", PKG_ROOT / "FINAL_SINGLE_PDF_FOR_SUPERVISOR"]:
        if legacy_dir.exists():
            shutil.rmtree(legacy_dir)

    single_dir = REPO_ROOT / "final_report"
    if single_dir.exists():
        shutil.rmtree(single_dir)
    single_dir.mkdir(parents=True, exist_ok=True)

    final_pdf = single_dir / "Bengali_Historical_OCR_IE_Unified_Report_v1_1.pdf"
    shutil.copyfile(compiled_pdf, final_pdf)
    return compiled_pdf, final_pdf


def main():
    compiled_pdf, final_pdf = build_unified_tex()
    kb = round(final_pdf.stat().st_size / 1024, 1)
    print(f"SUCCESS: Compiled camera-ready unified academic monograph ({kb} KB):")
    print(f"  -> {final_pdf}")


if __name__ == "__main__":
    main()
