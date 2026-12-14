#!/usr/bin/env python3
"""
Zero-Leakage Image-Only Local OCR Runner for Held-Out Test Set (27 Core Prose Pages).

STRICT PROVENANCE GUARANTEE:
  - Reads ONLY data/pages.csv and raw 300-DPI PNG images (data/raw_scans/test/p*.png).
  - ZERO imports or reads from gold_standard/ anywhere in this module.
  - Executes:
      1. tesseract_raw     : Local Tesseract 5 (ben) on raw 300-DPI PNG scans
      2. tesseract_preproc : Local Tesseract 5 (ben) after OpenCV greyscale + CLAHE + Otsu
      3. gemini_raw        : Live Gemini Vision API directly on raw 300-DPI PNG scans
  - Also supports --import-colab-zip <path> to import GPU outputs (easyocr, surya, marker_ocr, qwen_vl).
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile
import cv2
import pandas as pd
from PIL import Image
from dotenv import load_dotenv

PKG_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

from src.normalise import normalise_bangla_text
from src.ocr_wrappers import TesseractOCR
from src.preprocess import preprocess_image


GEMINI_VISION_CANDIDATES = [
    "gemini-2.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-2.5-flash",
    "gemini-flash-latest",
    "gemini-3-flash-preview",
]

GEMINI_OCR_PROMPT = (
    "Transcribe all Bengali and English text visible on this scanned textbook page verbatim in exact reading order. "
    "Preserve exact Bengali spelling, headings, bullet points, numbered lists, captions, and table rows. "
    "Do not add explanations, translations, or markdown code fences."
)


def strip_fences(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def run_tesseract_passes(test_df: pd.DataFrame, out_base: Path, force: bool = False):
    tess_exe = r"C:\Users\Yaad\Tesseract-OCR\tesseract.exe"
    if not Path(tess_exe).exists():
        tess_exe = shutil.which("tesseract")
    if not tess_exe:
        raise RuntimeError("Local Tesseract executable not found!")

    os.environ["TESSDATA_PREFIX"] = str(Path(tess_exe).parent / "tessdata")

    configs = [
        ("tesseract_raw", {"mode": "raw"}, "raw"),
        (
            "tesseract_preproc",
            {
                "mode": "custom",
                "to_greyscale": True,
                "median_blur": {"enabled": True, "ksize": 3},
                "clahe": {"enabled": True, "clip_limit": 2.0, "tile_grid_size": [8, 8]},
                "otsu_binarisation": {"enabled": True},
                "deskew": {"enabled": False, "max_angle_deg": 10.0},
            },
            "clahe_otsu_opencv",
        ),
    ]

    for sys_name, prep_cfg, mode_label in configs:
        sys_dir = out_base / sys_name
        sys_dir.mkdir(parents=True, exist_ok=True)
        ocr = TesseractOCR(
            lang="ben",
            psm=3,
            system_name=sys_name,
            tesseract_cmd=tess_exe,
            output_base_dir=out_base,
        )
        print(f"\n=== Running {sys_name} ({mode_label}) on {len(test_df)} Test PNGs ===")
        for idx, row in test_df.iterrows():
            pid = str(row["page_id"])
            out_f = sys_dir / f"{pid}.json"
            if out_f.exists() and not force:
                existing = json.loads(out_f.read_text(encoding="utf-8"))
                if len(existing.get("raw_text", "").strip()) > 60:
                    print(f"  [{sys_name}] {pid}: cached ({len(existing['raw_text'])} chars)")
                    continue

            img_p = REPO_ROOT / str(row["image_path"])
            proc_img = preprocess_image(img_p, config=prep_cfg)
            t0 = time.perf_counter()
            raw_txt, blocks = ocr._ocr_image(proc_img)
            dur = round(time.perf_counter() - t0, 3)
            norm_txt = normalise_bangla_text(raw_txt)

            rec = {
                "page_id": pid,
                "book_page": int(row["book_page"]),
                "chapter_id": str(row["chapter_id"]),
                "split": "test",
                "system_name": sys_name,
                "preprocess_mode": mode_label,
                "source_image": str(row["image_path"]),
                "raw_text": raw_txt,
                "normalised_text": norm_txt,
                "blocks": blocks,
                "runtime_sec": dur,
                "timestamp": datetime.now().isoformat(),
            }
            out_f.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [{sys_name}] {pid}: {len(raw_txt)} chars in {dur}s")


def _call_gemini_vision_with_recitation_split(genai, m_name: str, pil_img: Image.Image) -> str:
    """Calls Gemini Vision on full image; if finish_reason==4 (RECITATION), splits image into 3 horizontal strips."""
    model = genai.GenerativeModel(m_name)
    try:
        resp = model.generate_content([GEMINI_OCR_PROMPT, pil_img], generation_config={"temperature": 0.0})
        return strip_fences(resp.text or "")
    except Exception as e:
        if "finish_reason" in str(e) and "4" in str(e):
            w, h = pil_img.size
            strips = [
                pil_img.crop((0, 0, w, int(h * 0.36))),
                pil_img.crop((0, int(h * 0.35), w, int(h * 0.70))),
                pil_img.crop((0, int(h * 0.69), w, h)),
            ]
            parts_txt = []
            for st in strips:
                r_sub = model.generate_content([GEMINI_OCR_PROMPT, st], generation_config={"temperature": 0.0})
                parts_txt.append(strip_fences(r_sub.text or ""))
            return "\n".join(p for p in parts_txt if p)
        raise


def _ocr_single_gemini_page(row_dict: dict, sys_dir: Path, force: bool = False) -> str:
    import google.generativeai as genai

    pid = str(row_dict["page_id"])
    out_f = sys_dir / f"{pid}.json"
    if out_f.exists() and not force:
        try:
            existing = json.loads(out_f.read_text(encoding="utf-8"))
            if len(existing.get("raw_text", "").strip()) > 100:
                return f"  [gemini_raw] {pid}: cached ({len(existing['raw_text'])} chars)"
        except Exception:
            pass

    img_p = REPO_ROOT / str(row_dict["image_path"])
    pil_img = Image.open(img_p).convert("RGB")
    pil_img.thumbnail((1550, 2200))

    raw_txt = ""
    used_model = ""
    t0 = time.perf_counter()
    last_err = None
    for m_name in GEMINI_VISION_CANDIDATES:
        for attempt in range(2):
            try:
                cand_txt = _call_gemini_vision_with_recitation_split(genai, m_name, pil_img)
                if len(cand_txt) > 80:
                    raw_txt = cand_txt
                    used_model = m_name
                    break
            except Exception as e:
                last_err = e
                if "429" in str(e) or "Quota" in str(e):
                    time.sleep(2.5)
                    break
                time.sleep(1.5)
        if raw_txt:
            break

    if not raw_txt:
        raise RuntimeError(f"[gemini_raw] Failed on {pid}: {last_err}")

    dur = round(time.perf_counter() - t0, 3)
    norm_txt = normalise_bangla_text(raw_txt)
    blocks = [{"block_id": i, "text": b.strip()} for i, b in enumerate(raw_txt.split("\n\n")) if b.strip()]

    rec = {
        "page_id": pid,
        "book_page": int(row_dict["book_page"]),
        "chapter_id": str(row_dict["chapter_id"]),
        "split": "test",
        "system_name": "gemini_raw",
        "model_id": used_model,
        "preprocess_mode": "raw_vision_vlm",
        "source_image": str(row_dict["image_path"]),
        "raw_text": raw_txt,
        "normalised_text": norm_txt,
        "blocks": blocks,
        "runtime_sec": dur,
        "timestamp": datetime.now().isoformat(),
    }
    out_f.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return f"  [gemini_raw:{used_model}] {pid}: {len(raw_txt)} chars in {dur}s"


def run_gemini_vision_pass(test_df: pd.DataFrame, out_base: Path, force: bool = False):
    load_dotenv(REPO_ROOT / ".env", override=True)
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in .env!")

    import google.generativeai as genai
    genai.configure(api_key=api_key)

    sys_dir = out_base / "gemini_raw"
    sys_dir.mkdir(parents=True, exist_ok=True)

    rows = [row.to_dict() for _, row in test_df.iterrows()]
    print(f"\n=== Running gemini_raw (Parallel Live Vision OCR, workers=5) on {len(rows)} Test PNGs ===", flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(_ocr_single_gemini_page, r, sys_dir, force): r["page_id"] for r in rows}
        for fut in as_completed(futs):
            print(fut.result(), flush=True)


def import_colab_zip(zip_path: Path, out_base: Path):
    if not zip_path.exists():
        raise FileNotFoundError(f"Colab export zip not found: {zip_path}")

    imported = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.startswith("outputs/ocr/") and member.endswith(".json"):
                parts = Path(member).parts
                if len(parts) >= 4:
                    sys_name = parts[2]
                    fname = parts[3]
                    dest_dir = out_base / sys_name
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    (dest_dir / fname).write_bytes(zf.read(member))
                    imported[sys_name] = imported.get(sys_name, 0) + 1
    print("Imported Colab GPU OCR files:", imported)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-gemini", action="store_true")
    parser.add_argument("--skip-tesseract", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--import-colab-zip", type=str, default=None)
    args = parser.parse_args()

    pages_df = pd.read_csv(REPO_ROOT / "data" / "pages.csv")
    test_df = pages_df[(pages_df["split"] == "test") & (pages_df["page_type"] == "core_prose")].sort_values("book_page")
    assert len(test_df) == 27, f"Expected 27 test core_prose pages, got {len(test_df)}"

    out_base = PKG_ROOT / "outputs" / "ocr"
    out_base.mkdir(parents=True, exist_ok=True)

    if args.import_colab_zip:
        import_colab_zip(Path(args.import_colab_zip), out_base)

    if not args.skip_tesseract:
        run_tesseract_passes(test_df, out_base, force=args.force)

    if not args.skip_gemini:
        run_gemini_vision_pass(test_df, out_base, force=args.force)


if __name__ == "__main__":
    main()
