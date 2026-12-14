#!/usr/bin/env python3
"""
Promotes and synchronizes verified Gold Standard v1.1 (Path B), 7-system real image-only
Test OCR & frozen extraction artifacts, documentation, independent reviewer audit package,
and the single unified monograph PDF into the canonical repository tree while preserving
the pre-test Git tag v1.0-frozen-pre-test intact.
"""

import json
from pathlib import Path
import shutil

PKG_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_ROOT.parent


def sync_gold_standard():
    src_gs = PKG_ROOT / "gold_standard"
    dst_gs = REPO_ROOT / "data" / "gold_standard"

    subdirs = ["dev", "test", "annotator_1", "annotator_2", "annotator_1_test", "annotator_2_test"]
    for sd in subdirs:
        target = dst_gs / sd
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        for jf in sorted((src_gs / sd).glob("p*.json")):
            shutil.copyfile(jf, target / jf.name)

    # Rebuild Label Studio blind tasks (strictly empty predictions: []) for all 38 verbatim pages
    ls_dir = dst_gs / "label_studio_tasks"
    if ls_dir.exists():
        shutil.rmtree(ls_dir)
    ls_dir.mkdir(parents=True, exist_ok=True)

    all_tasks = []
    by_chapter = {"ch01": [], "ch02": [], "ch08": [], "ch09": []}
    for split in ("dev", "test"):
        for gf in sorted((dst_gs / split).glob("p*_gold.json")):
            rec = json.loads(gf.read_text(encoding="utf-8"))
            pid = rec["page_id"]
            ch = rec["chapter_id"]
            task = {
                "data": {
                    "page_id": pid,
                    "chapter_id": ch,
                    "split": split,
                    "book_page": rec.get("book_page"),
                    "image": f"data/raw_scans/{split}/{pid}.png",
                    "text": rec["gold_text"],
                },
                "predictions": [],
            }
            all_tasks.append(task)
            if ch in by_chapter:
                by_chapter[ch].append(task)

    (dst_gs / "label_studio_tasks.json").write_text(
        json.dumps(all_tasks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for ch, tlist in by_chapter.items():
        (ls_dir / f"{ch}_tasks.json").write_text(
            json.dumps(tlist, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    # Also write the 4-week schedule task partitions (strictly empty predictions: [])
    (ls_dir / "week1_pilot_p001_p005.json").write_text(
        json.dumps(by_chapter["ch01"][:5], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ls_dir / "week2_dev_p006_p011.json").write_text(
        json.dumps(by_chapter["ch01"][5:], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ls_dir / "week3_test_ch02_p014_p024.json").write_text(
        json.dumps(by_chapter["ch02"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ls_dir / "week4_test_ch08_ch09.json").write_text(
        json.dumps(by_chapter["ch08"] + by_chapter["ch09"], ensure_ascii=False, indent=2), encoding="utf-8"
    )


def sync_docs_audit_and_results():
    unified_pdf = PKG_ROOT / "FINAL_SINGLE_PDF_FOR_SUPERVISOR" / "Bengali_Historical_OCR_IE_Unified_Report_v1_1.pdf"
    unified_tex = PKG_ROOT / "outputs" / "results" / "Bengali_Historical_OCR_IE_Unified_Report_v1_1.tex"
    assert unified_pdf.exists(), f"Missing unified PDF: {unified_pdf}"

    # Remove intermediate standalone draft PDFs inside gold_v1_1_path_b so ONLY ONE PDF exists
    for old_pdf in [
        PKG_ROOT / "docs" / "annotation_guidelines.pdf",
        PKG_ROOT / "docs" / "disagreement_and_provenance_report.pdf",
        PKG_ROOT / "independent_audit" / "independent_reviewer_worksheet.pdf",
        PKG_ROOT / "outputs" / "results" / "final_test_benchmark_report_v1_1.pdf",
    ]:
        if old_pdf.exists():
            old_pdf.unlink()

    # 1. Top-level docs/
    docs_dir = REPO_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PKG_ROOT / "docs" / "ANNOTATION_GUIDELINES.md", docs_dir / "ANNOTATION_GUIDELINES.md")
    shutil.copyfile(
        PKG_ROOT / "docs" / "DISAGREEMENT_AND_PROVENANCE_REPORT.md",
        docs_dir / "DISAGREEMENT_AND_PROVENANCE_REPORT.md",
    )
    shutil.copyfile(unified_pdf, docs_dir / "Bengali_Historical_OCR_IE_Unified_Report_v1_1.pdf")

    # 2. Top-level independent_audit/
    aud_dir = REPO_ROOT / "independent_audit"
    aud_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        PKG_ROOT / "independent_audit" / "random_sample_10pages_audit.csv",
        aud_dir / "random_sample_10pages_audit.csv",
    )
    shutil.copyfile(
        PKG_ROOT / "independent_audit" / "score_independent_audit.py",
        aud_dir / "score_independent_audit.py",
    )

    # 3. Notebooks
    nb_dir = REPO_ROOT / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        PKG_ROOT / "colab_package" / "test_colab_gpu_ocr_runner.ipynb",
        nb_dir / "test_colab_gpu_ocr_runner.ipynb",
    )

    # 4. outputs/results/test/
    src_res = PKG_ROOT / "outputs" / "results"
    dst_test_res = REPO_ROOT / "outputs" / "results" / "test"
    dst_test_res.mkdir(parents=True, exist_ok=True)

    pairs = [
        ("c2_ocr_test_v1_1.csv", "c2_ocr_test_v1_1.csv"),
        ("c2_ocr_test_v1_1.json", "c2_ocr_test_v1_1.json"),
        ("c2_ocr_test_v1_1.csv", "c2_ocr_test_selection.csv"),
        ("c2_ocr_test_v1_1.json", "c2_ocr_test_selection.json"),
        ("c3_error_propagation_test_v1_1.json", "c3_error_propagation_test_v1_1.json"),
        ("c3_error_propagation_test_v1_1.json", "c3_error_propagation_test.json"),
        ("iaa_per_annotator_38pages.csv", "iaa_per_annotator_38pages.csv"),
        ("iaa_per_annotator_38pages.json", "iaa_per_annotator_38pages.json"),
        ("iaa_per_annotator_38pages.json", "iaa_summary_full_corpus.json"),
    ]
    for s_name, d_name in pairs:
        if (src_res / s_name).exists():
            shutil.copyfile(src_res / s_name, dst_test_res / d_name)

    shutil.copyfile(unified_pdf, dst_test_res / "Bengali_Historical_OCR_IE_Unified_Report_v1_1.pdf")
    shutil.copyfile(unified_tex, dst_test_res / "Bengali_Historical_OCR_IE_Unified_Report_v1_1.tex")

    # Also copy unified single PDF to parent thesis folder for easy user access
    parent_thesis_dir = REPO_ROOT.parent
    if parent_thesis_dir.exists():
        shutil.copyfile(unified_pdf, parent_thesis_dir / "Bengali_Historical_OCR_IE_Unified_Report_v1_1.pdf")


def verify_synced_repo():
    dst_gs = REPO_ROOT / "data" / "gold_standard"
    md_files = list(dst_gs.rglob("*.md"))
    dup_ann = list(dst_gs.rglob("*_annotated.json"))
    assert len(md_files) == 0, f"Found unexpected .md templates: {md_files}"
    assert len(dup_ann) == 0, f"Found duplicate *_annotated.json files: {dup_ann}"

    slice_checks = 0
    json_files = 0
    for sd in ["dev", "test", "annotator_1", "annotator_2", "annotator_1_test", "annotator_2_test"]:
        jfs = sorted((dst_gs / sd).glob("p*.json"))
        json_files += len(jfs)
        for jf in jfs:
            rec = json.loads(jf.read_text(encoding="utf-8"))
            gt = rec["gold_text"]
            for ent in rec.get("entities", []):
                assert gt[ent["char_start"]:ent["char_end"]] == ent["name"], f"Mismatch in {jf}"
                slice_checks += 1

    assert json_files == 114, f"Expected 114 clean gold/annotator JSON files, found {json_files}"
    assert slice_checks == 1590, f"Expected 1590 verified character-offset slices, got {slice_checks}"
    print(f"VERIFIED: {json_files} gold/annotator JSONs | 0 empty .md templates | {slice_checks}/1590 exact slices!")


def main():
    sync_gold_standard()
    sync_docs_audit_and_results()
    verify_synced_repo()
    print("Repository synchronization complete.")


if __name__ == "__main__":
    main()
