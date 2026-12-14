#!/usr/bin/env python3
r"""
One-Command Colab GPU OCR Importer & Final Report Packager for Gold v1.1 (Path B).

Usage:
    .\.venv\Scripts\python.exe gold_v1_1_path_b\scripts\import_colab_and_finalize_v1_1.py [optional_path_to_zip]

Automatically searches for test_colab_ocr_export.zip across:
  - Explicit CLI argument (if provided)
  - Work/gold_v1_1_path_b/colab_package/test_colab_ocr_export.zip
  - Work/outputs/test_colab_ocr_export.zip
  - Work/test_colab_ocr_export.zip
  - C:\Users\Yaad\Downloads\test_colab_ocr_export.zip
Imports easyocr, surya, marker_ocr, and qwen_vl (27 pages each), re-runs C2 & C3 evaluation,
recompiles final_test_benchmark_report_v1_1.pdf, and collects all 4 supervisor-ready PDFs into:
  Work/gold_v1_1_path_b/FINAL_PDFS_FOR_SUPERVISOR/
"""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

PKG_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_ROOT.parent


def locate_export_zip(cli_arg: str = None) -> Path:
    candidates = []
    if cli_arg:
        candidates.append(Path(cli_arg))
    candidates.extend([
        PKG_ROOT / "colab_package" / "test_colab_ocr_export.zip",
        PKG_ROOT / "test_colab_ocr_export.zip",
        REPO_ROOT / "outputs" / "test_colab_ocr_export.zip",
        REPO_ROOT / "test_colab_ocr_export.zip",
        Path(r"C:\Users\Yaad\Downloads\test_colab_ocr_export.zip"),
    ])
    for c in candidates:
        if c.exists():
            return c
    return None


def collect_final_pdfs():
    out_folder = PKG_ROOT / "FINAL_PDFS_FOR_SUPERVISOR"
    out_folder.mkdir(parents=True, exist_ok=True)

    mapping = [
        (PKG_ROOT / "docs" / "annotation_guidelines.pdf", "1_annotation_guidelines_v1_1.pdf"),
        (PKG_ROOT / "docs" / "disagreement_and_provenance_report.pdf", "2_disagreement_and_provenance_report_v1_1.pdf"),
        (PKG_ROOT / "independent_audit" / "independent_reviewer_worksheet.pdf", "3_independent_reviewer_audit_worksheet_10pages.pdf"),
        (PKG_ROOT / "outputs" / "results" / "final_test_benchmark_report_v1_1.pdf", "4_final_test_benchmark_report_v1_1.pdf"),
        (REPO_ROOT / "outputs" / "results" / "dev" / "final_dev_benchmark_report.pdf", "5_final_dev_benchmark_report.pdf"),
    ]
    copied = []
    for src, dst_name in mapping:
        if src.exists():
            dst = out_folder / dst_name
            shutil.copyfile(src, dst)
            copied.append((dst_name, round(dst.stat().st_size / 1024, 1)))
    print("\nCollected Supervisor-Ready PDFs in:", out_folder)
    for name, kb in copied:
        print(f"  - {name} ({kb} KB)")


def verify_distinct_ocr_fingerprints():
    ocr_base = PKG_ROOT / "outputs" / "ocr"
    print("\n=== Verifying Distinct Image-Only OCR Systems ===")
    seen = {}
    for s_dir in sorted(ocr_base.iterdir()):
        if not s_dir.is_dir():
            continue
        files = sorted(s_dir.glob("p*.json"))
        concat = ""
        non_empty = 0
        for f in files:
            d = json.loads(f.read_text(encoding="utf-8"))
            txt = d.get("raw_text", "").strip()
            if len(txt) > 50:
                non_empty += 1
                concat += txt[:250]
        fp = hashlib.sha256(concat.encode("utf-8")).hexdigest()[:12] if concat else "EMPTY"
        print(f"  {s_dir.name:<18}: {non_empty}/27 valid pages | fingerprint={fp}")
        if fp != "EMPTY":
            assert fp not in seen, f"Duplicate OCR output detected between {s_dir.name} and {seen[fp]}!"
            seen[fp] = s_dir.name


def main():
    cli_arg = sys.argv[1] if len(sys.argv) > 1 else None
    py_exe = sys.executable

    zip_p = locate_export_zip(cli_arg)
    if zip_p:
        print(f"Found Colab GPU export zip: {zip_p}")
        subprocess.run(
            [py_exe, str(PKG_ROOT / "scripts" / "run_local_image_ocr.py"), "--skip-tesseract", "--skip-gemini", "--import-colab-zip", str(zip_p)],
            check=True,
        )
    else:
        print("Notice: test_colab_ocr_export.zip not imported yet; evaluating currently available local OCR systems.")

    verify_distinct_ocr_fingerprints()
    subprocess.run(
        [py_exe, str(PKG_ROOT / "scripts" / "run_frozen_test_benchmark_v1_1.py"), "--eval-only"],
        check=True,
    )
    subprocess.run(
        [py_exe, str(PKG_ROOT / "scripts" / "build_unified_supervisor_report_v1_1.py")],
        check=True,
    )


if __name__ == "__main__":
    main()
