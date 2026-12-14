#!/usr/bin/env python3
"""
Builds the self-contained, zero-leakage Google Colab T4 GPU OCR package for the
27 Held-Out Test Set core prose pages (ch02: p014-p024, ch08: p098-p105, ch09: p107-p114).

Outputs created inside Work/gold_v1_1_path_b/colab_package/:
  1. test_colab_gpu_ocr_runner.ipynb  (Upload & open directly in Google Colab)
  2. test_colab_gpu_package.zip       (Contains ONLY the 27 test PNG scans, manifest, normaliser, and 4 isolated GPU runners; ZERO gold_standard files included)

Design guarantees:
  - Each of the 4 GPU OCR models (easyocr, surya, marker_ocr, qwen_vl) runs in its own
    separate Python subprocess so OS/CUDA frees 100% of T4 15GB VRAM between models.
  - Zero gold_text or gold_standard files are bundled (strict anti-leakage by construction).
  - Resumable per-page JSON caching + automatic verification & browser download of test_colab_ocr_export.zip.
"""

import json
from pathlib import Path
import shutil
import zipfile
import pandas as pd


RUNNER_EASYOCR = r'''#!/usr/bin/env python3
"""Isolated Subprocess 1/4: EasyOCR (bn, en) on 27 Held-Out Test PNG Scans."""
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import pandas as pd
import torch

WORK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK_DIR))
from src.normalise import normalise_bangla_text


def sort_easyocr_boxes_reading_order(results, line_tol_px: float = 28.0):
    """Groups EasyOCR word/phrase boxes into top-to-bottom, left-to-right lines."""
    items = []
    for bbox, text, conf in results:
        if not str(text).strip():
            continue
        ys = [pt[1] for pt in bbox]
        xs = [pt[0] for pt in bbox]
        y_mid = sum(ys) / len(ys)
        x_min = min(xs)
        items.append({"y": y_mid, "x": x_min, "bbox": bbox, "text": str(text).strip(), "conf": float(conf)})
    items.sort(key=lambda d: (d["y"], d["x"]))

    lines = []
    cur_line = []
    cur_y = None
    for it in items:
        if cur_y is None or abs(it["y"] - cur_y) <= line_tol_px:
            cur_line.append(it)
            cur_y = it["y"] if cur_y is None else (0.7 * cur_y + 0.3 * it["y"])
        else:
            cur_line.sort(key=lambda d: d["x"])
            lines.append(" ".join(x["text"] for x in cur_line))
            cur_line = [it]
            cur_y = it["y"]
    if cur_line:
        cur_line.sort(key=lambda d: d["x"])
        lines.append(" ".join(x["text"] for x in cur_line))
    return lines, items


def main():
    import easyocr

    df = pd.read_csv(WORK_DIR / "data" / "test_pages_manifest.csv")
    out_dir = WORK_DIR / "outputs" / "ocr" / "easyocr"
    out_dir.mkdir(parents=True, exist_ok=True)

    use_gpu = torch.cuda.is_available()
    print(f"[EasyOCR] Initializing Reader(['bn', 'en'], gpu={use_gpu}) on {len(df)} test pages...")
    reader = easyocr.Reader(["bn", "en"], gpu=use_gpu)

    for idx, row in df.iterrows():
        pid = str(row["page_id"])
        out_f = out_dir / f"{pid}.json"
        if out_f.exists():
            try:
                existing = json.loads(out_f.read_text(encoding="utf-8"))
                if len(existing.get("raw_text", "").strip()) > 80:
                    print(f"  [EasyOCR] ({idx+1}/{len(df)}) {pid}: cached ({len(existing['raw_text'])} chars)")
                    continue
            except Exception:
                pass

        img_p = WORK_DIR / str(row["image_path"])
        t0 = time.perf_counter()
        raw_res = reader.readtext(str(img_p), detail=1, paragraph=False)
        dur = round(time.perf_counter() - t0, 3)

        ordered_lines, ordered_items = sort_easyocr_boxes_reading_order(raw_res)
        raw_txt = "\n".join(ordered_lines)
        norm_txt = normalise_bangla_text(raw_txt)
        blocks = [
            {
                "block_id": i,
                "text": it["text"],
                "confidence": round(it["conf"], 4),
                "bbox": [[round(float(c[0]), 1), round(float(c[1]), 1)] for c in it["bbox"]],
            }
            for i, it in enumerate(ordered_items)
        ]

        rec = {
            "page_id": pid,
            "book_page": int(row["book_page"]),
            "chapter_id": str(row["chapter_id"]),
            "split": "test",
            "system_name": "easyocr",
            "preprocess_mode": "raw_craft_crnn_gpu",
            "raw_text": raw_txt,
            "normalised_text": norm_txt,
            "blocks": blocks,
            "runtime_sec": dur,
            "timestamp": datetime.now().isoformat(),
        }
        out_f.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [EasyOCR] ({idx+1}/{len(df)}) {pid}: {len(raw_txt)} chars, {len(ordered_lines)} lines in {dur}s")

    print("[EasyOCR] Completed all 27 test pages cleanly.")


if __name__ == "__main__":
    main()
'''


RUNNER_SURYA = r'''#!/usr/bin/env python3
"""Isolated Subprocess 2/4: Surya OCR on 27 Held-Out Test PNG Scans (supports Surya v0.6-v0.14+)."""
from datetime import datetime
import inspect
import json
from pathlib import Path
import sys
import time
import pandas as pd
from PIL import Image

WORK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK_DIR))
from src.normalise import normalise_bangla_text


def build_surya_runner():
    """Returns a callable(pil_img) -> list_of_text_lines supporting both modern and legacy Surya APIs."""
    # 1. Try Surya >= 0.13 (FoundationPredictor + RecognitionPredictor + DetectionPredictor)
    try:
        from surya.foundation import FoundationPredictor
        from surya.recognition import RecognitionPredictor
        from surya.detection import DetectionPredictor

        print("[Surya] Detected modern Surya API (FoundationPredictor + RecognitionPredictor).")
        foundation = FoundationPredictor()
        rec_pred = RecognitionPredictor(foundation)
        det_pred = DetectionPredictor()
        sig = inspect.signature(rec_pred.__call__)

        def _run_modern(img: Image.Image):
            try:
                preds = rec_pred([img], det_predictor=det_pred)
            except TypeError:
                kwargs = {"det_predictor": det_pred}
                if "langs" in sig.parameters:
                    kwargs["langs"] = [["bn", "en"]]
                preds = rec_pred([img], **kwargs)
            return preds[0].text_lines

        return _run_modern, "surya_modern_foundation"
    except Exception as e:
        print(f"[Surya] Modern API note: {e}")

    # 2. Try Surya 0.8 - 0.12 (RecognitionPredictor + DetectionPredictor without FoundationPredictor)
    try:
        from surya.recognition import RecognitionPredictor
        from surya.detection import DetectionPredictor

        print("[Surya] Detected Surya Predictor API (RecognitionPredictor + DetectionPredictor).")
        rec_pred = RecognitionPredictor()
        det_pred = DetectionPredictor()
        sig = inspect.signature(rec_pred.__call__)

        def _run_mid(img: Image.Image):
            if "langs" in sig.parameters:
                preds = rec_pred([img], [["bn", "en"]], det_pred)
            else:
                preds = rec_pred([img], det_predictor=det_pred)
            return preds[0].text_lines

        return _run_mid, "surya_predictor_api"
    except ImportError:
        pass

    # 3. Legacy Surya <= 0.6 (surya.ocr.run_ocr)
    from surya.ocr import run_ocr
    from surya.model.detection.model import load_model as load_det_model, load_processor as load_det_proc
    from surya.model.recognition.model import load_model as load_rec_model, load_processor as load_rec_proc

    print("[Surya] Detected legacy Surya API (surya.ocr.run_ocr).")
    det_proc, det_model = load_det_proc(), load_det_model()
    rec_proc, rec_model = load_rec_proc(), load_rec_model()

    def _run_legacy(img: Image.Image):
        preds = run_ocr([img], [["bn", "en"]], det_model, det_proc, rec_model, rec_proc)
        return preds[0].text_lines

    return _run_legacy, "surya_legacy_api"


def main():
    df = pd.read_csv(WORK_DIR / "data" / "test_pages_manifest.csv")
    out_dir = WORK_DIR / "outputs" / "ocr" / "surya"
    out_dir.mkdir(parents=True, exist_ok=True)

    surya_fn, api_tag = build_surya_runner()

    for idx, row in df.iterrows():
        pid = str(row["page_id"])
        out_f = out_dir / f"{pid}.json"
        if out_f.exists():
            try:
                existing = json.loads(out_f.read_text(encoding="utf-8"))
                if len(existing.get("raw_text", "").strip()) > 80:
                    print(f"  [Surya] ({idx+1}/{len(df)}) {pid}: cached ({len(existing['raw_text'])} chars)")
                    continue
            except Exception:
                pass

        img_p = WORK_DIR / str(row["image_path"])
        pil_img = Image.open(img_p).convert("RGB")
        t0 = time.perf_counter()
        text_lines = surya_fn(pil_img)
        dur = round(time.perf_counter() - t0, 3)

        lines = []
        blocks = []
        for i, tl in enumerate(text_lines):
            txt = str(getattr(tl, "text", "")).strip()
            if not txt:
                continue
            lines.append(txt)
            bbox = getattr(tl, "bbox", None)
            conf = getattr(tl, "confidence", None)
            blocks.append({
                "block_id": i,
                "text": txt,
                "bbox": list(bbox) if bbox is not None else None,
                "confidence": round(float(conf), 4) if conf is not None else None,
            })

        raw_txt = "\n".join(lines)
        norm_txt = normalise_bangla_text(raw_txt)
        rec = {
            "page_id": pid,
            "book_page": int(row["book_page"]),
            "chapter_id": str(row["chapter_id"]),
            "split": "test",
            "system_name": "surya",
            "preprocess_mode": api_tag,
            "raw_text": raw_txt,
            "normalised_text": norm_txt,
            "blocks": blocks,
            "runtime_sec": dur,
            "timestamp": datetime.now().isoformat(),
        }
        out_f.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [Surya] ({idx+1}/{len(df)}) {pid}: {len(raw_txt)} chars, {len(lines)} lines in {dur}s")

    print("[Surya] Completed all 27 test pages cleanly.")


if __name__ == "__main__":
    main()
'''


RUNNER_MARKER = r'''#!/usr/bin/env python3
"""Isolated Subprocess 3/4: Real Marker-PDF Layout-Aware GPU OCR on 27 Held-Out Test PNG Scans."""
from datetime import datetime
import json
from pathlib import Path
import re
import sys
import tempfile
import time
import pandas as pd
from PIL import Image

WORK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK_DIR))
from src.normalise import normalise_bangla_text


def clean_html_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


def build_marker_runner():
    """Builds real Marker-PDF single-page converter (supports Marker v1.x and v0.2/0.3)."""
    try:
        from marker.converters.pdf import PdfConverter
        from marker.models import create_model_dict
        from marker.output import text_from_rendered

        print("[Marker] Loading Marker v1.x PdfConverter models on GPU...")
        artifacts = create_model_dict()
        cfg_dict = None
        try:
            from marker.config.parser import ConfigParser
            cp = ConfigParser({"force_ocr": True, "output_format": "markdown", "languages": "bn,en"})
            converter = PdfConverter(
                config=cp.generate_config_dict(),
                artifact_dict=artifacts,
                processor_list=cp.get_processors(),
                renderer=cp.get_renderer(),
            )
        except Exception:
            converter = PdfConverter(artifact_dict=artifacts)

        def _run_v1(pdf_path: Path) -> str:
            rendered = converter(str(pdf_path))
            txt, _, _ = text_from_rendered(rendered)
            return clean_html_tags(txt).strip()

        return _run_v1, "marker_v1_pdf_converter_force_ocr"
    except ImportError:
        from marker.convert import convert_single_pdf
        from marker.models import load_all_models

        print("[Marker] Loading Marker legacy models on GPU...")
        model_lst = load_all_models()

        def _run_legacy(pdf_path: Path) -> str:
            full_text, _, _ = convert_single_pdf(str(pdf_path), model_lst, langs=["bn", "en"])
            return clean_html_tags(full_text).strip()

        return _run_legacy, "marker_legacy_convert_single_pdf"


def main():
    df = pd.read_csv(WORK_DIR / "data" / "test_pages_manifest.csv")
    out_dir = WORK_DIR / "outputs" / "ocr" / "marker_ocr"
    out_dir.mkdir(parents=True, exist_ok=True)

    marker_fn, api_tag = build_marker_runner()
    tmp_pdf_dir = Path(tempfile.mkdtemp(prefix="marker_test_pdfs_"))

    for idx, row in df.iterrows():
        pid = str(row["page_id"])
        out_f = out_dir / f"{pid}.json"
        if out_f.exists():
            try:
                existing = json.loads(out_f.read_text(encoding="utf-8"))
                if len(existing.get("raw_text", "").strip()) > 80:
                    print(f"  [Marker] ({idx+1}/{len(df)}) {pid}: cached ({len(existing['raw_text'])} chars)")
                    continue
            except Exception:
                pass

        img_p = WORK_DIR / str(row["image_path"])
        pdf_p = tmp_pdf_dir / f"{pid}.pdf"
        Image.open(img_p).convert("RGB").save(pdf_p, "PDF", resolution=300.0)

        t0 = time.perf_counter()
        md_text = marker_fn(pdf_p)
        dur = round(time.perf_counter() - t0, 3)

        norm_txt = normalise_bangla_text(md_text)
        blocks = [{"block_id": i, "text": b.strip()} for i, b in enumerate(md_text.split("\n\n")) if b.strip()]

        rec = {
            "page_id": pid,
            "book_page": int(row["book_page"]),
            "chapter_id": str(row["chapter_id"]),
            "split": "test",
            "system_name": "marker_ocr",
            "preprocess_mode": api_tag,
            "raw_text": md_text,
            "normalised_text": norm_txt,
            "blocks": blocks,
            "runtime_sec": dur,
            "timestamp": datetime.now().isoformat(),
        }
        out_f.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [Marker] ({idx+1}/{len(df)}) {pid}: {len(md_text)} chars, {len(blocks)} blocks in {dur}s")

    print("[Marker] Completed all 27 test pages cleanly.")


if __name__ == "__main__":
    main()
'''


RUNNER_QWEN_VL = r'''#!/usr/bin/env python3
"""
Isolated Subprocess 4/4: Qwen2.5-VL-7B-Instruct / Qwen2-VL-7B-Instruct (4-bit NF4) on 27 Test PNGs.
Caps max_pixels=1280*28*28 so 300-DPI A4 textbook pages stay under ~6.5 GB VRAM on a 15 GB Colab T4 GPU.
"""
from datetime import datetime
import gc
import json
from pathlib import Path
import sys
import time
import pandas as pd
import torch

WORK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK_DIR))
from src.normalise import normalise_bangla_text


PROMPT = (
    "Transcribe all Bengali and English text visible on this scanned textbook page verbatim in exact reading order. "
    "Preserve exact Bengali spelling, headings, bullet points, numbered lists, and table rows. "
    "Do not add explanations, translations, or commentary."
)


def load_qwen_vl():
    from transformers import AutoProcessor, BitsAndBytesConfig

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    min_pixels = 256 * 28 * 28
    max_pixels = 1280 * 28 * 28

    candidates = [
        ("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen2_5_VLForConditionalGeneration"),
        ("Qwen/Qwen2-VL-7B-Instruct", "Qwen2VLForConditionalGeneration"),
        ("Qwen/Qwen2.5-VL-3B-Instruct", "Qwen2_5_VLForConditionalGeneration"),
        ("Qwen/Qwen2-VL-2B-Instruct", "Qwen2VLForConditionalGeneration"),
    ]

    import transformers
    last_err = None
    for model_id, cls_name in candidates:
        model_cls = getattr(transformers, cls_name, None)
        if model_cls is None:
            continue
        try:
            print(f"[Qwen-VL] Loading {model_id} in 4-bit NF4 (max_pixels={max_pixels})...")
            processor = AutoProcessor.from_pretrained(model_id, min_pixels=min_pixels, max_pixels=max_pixels)
            model = model_cls.from_pretrained(
                model_id,
                quantization_config=bnb_cfg,
                device_map="auto",
                torch_dtype=torch.float16,
            )
            model.eval()
            print(f"[Qwen-VL] Successfully loaded {model_id}!")
            return model, processor, model_id
        except Exception as e:
            last_err = e
            print(f"[Qwen-VL] Could not load {model_id}: {e}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raise RuntimeError(f"All Qwen-VL candidates failed to load: {last_err}")


def strip_markdown_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def main():
    from qwen_vl_utils import process_vision_info

    df = pd.read_csv(WORK_DIR / "data" / "test_pages_manifest.csv")
    out_dir = WORK_DIR / "outputs" / "ocr" / "qwen_vl"
    out_dir.mkdir(parents=True, exist_ok=True)

    model, processor, loaded_model_id = load_qwen_vl()

    for idx, row in df.iterrows():
        pid = str(row["page_id"])
        out_f = out_dir / f"{pid}.json"
        if out_f.exists():
            try:
                existing = json.loads(out_f.read_text(encoding="utf-8"))
                if len(existing.get("raw_text", "").strip()) > 80:
                    print(f"  [Qwen-VL] ({idx+1}/{len(df)}) {pid}: cached ({len(existing['raw_text'])} chars)")
                    continue
            except Exception:
                pass

        img_p = (WORK_DIR / str(row["image_path"])).resolve()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": f"file://{img_p}"},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]

        t0 = time.perf_counter()
        text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text_prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.inference_mode():
            gen_ids = model.generate(**inputs, max_new_tokens=2048, do_sample=False)

        trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
        raw_out = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        raw_txt = strip_markdown_fences(raw_out)
        norm_txt = normalise_bangla_text(raw_txt)
        dur = round(time.perf_counter() - t0, 3)

        del inputs, gen_ids, trimmed, image_inputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        blocks = [{"block_id": i, "text": ln.strip()} for i, ln in enumerate(raw_txt.splitlines()) if ln.strip()]
        rec = {
            "page_id": pid,
            "book_page": int(row["book_page"]),
            "chapter_id": str(row["chapter_id"]),
            "split": "test",
            "system_name": "qwen_vl",
            "model_id": loaded_model_id,
            "preprocess_mode": "4bit_nf4_vlm_max1280px",
            "raw_text": raw_txt,
            "normalised_text": norm_txt,
            "blocks": blocks,
            "runtime_sec": dur,
            "timestamp": datetime.now().isoformat(),
        }
        out_f.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [Qwen-VL] ({idx+1}/{len(df)}) {pid}: {len(raw_txt)} chars in {dur}s")

    print(f"[Qwen-VL] Completed all 27 test pages cleanly with {loaded_model_id}.")


if __name__ == "__main__":
    main()
'''


def build_notebook_dict() -> dict:
    def md_cell(lines):
        return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}

    def code_cell(lines):
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [l + "\n" for l in lines[:-1]] + [lines[-1]],
        }

    cells = [
        md_cell([
            "# Held-Out Test Set (27 Core Prose Pages) — OOM-Safe GPU OCR Runner",
            "",
            "**Zero-Leakage Protocol:** This package contains **only** the 27 held-out test `core_prose` 300-DPI PNG scans (`ch02`: `p014`–`p024`, `ch08`: `p098`–`p105`, `ch09`: `p107`–`p114`) and **zero** gold standard annotations.",
            "",
            "Each of the 4 GPU OCR engines runs in its **own isolated Python subprocess** so 100% of the T4 15 GB GPU VRAM is freed between models:",
            "1. `easyocr` (`bn`, `en` CRAFT + CRNN)",
            "2. `surya` (Transformer line detection & recognition)",
            "3. `marker_ocr` (Real `marker-pdf` layout-aware forced OCR)",
            "4. `qwen_vl` (`Qwen2.5-VL-7B-Instruct` / `Qwen2-VL-7B-Instruct` 4-bit NF4, resolution-capped for T4 safety)",
            "",
            "**How to run:** Set **Runtime -> Change runtime type -> T4 GPU**, click **Runtime -> Run all**, and upload `test_colab_gpu_package.zip` when prompted in Cell 1.",
        ]),
        md_cell(["## Cell 1: Verify T4 GPU & Upload/Extract `test_colab_gpu_package.zip`"]),
        code_cell([
            "!nvidia-smi",
            "",
            "import os, zipfile",
            "from pathlib import Path",
            "",
            "WORK_DIR = Path('/content/test_ocr_work')",
            "WORK_DIR.mkdir(parents=True, exist_ok=True)",
            "os.chdir(WORK_DIR)",
            "",
            "candidates = [",
            "    Path('/content/test_colab_gpu_package.zip'),",
            "    WORK_DIR / 'test_colab_gpu_package.zip',",
            "    Path('/content/drive/MyDrive/test_colab_gpu_package.zip'),",
            "]",
            "pkg_path = next((p for p in candidates if p.exists()), None)",
            "",
            "if not pkg_path:",
            "    print('Please select and upload test_colab_gpu_package.zip:')",
            "    from google.colab import files",
            "    uploaded = files.upload()",
            "    for fname in uploaded.keys():",
            "        if fname.endswith('.zip'):",
            "            for c in [Path(fname), WORK_DIR / fname, Path(f'/content/{fname}')]:",
            "                if c.exists():",
            "                    pkg_path = c",
            "                    break",
            "            break",
            "",
            "assert pkg_path and pkg_path.exists(), 'test_colab_gpu_package.zip was not found!'",
            "print(f'Extracting {pkg_path} into {WORK_DIR} ...')",
            "with zipfile.ZipFile(pkg_path, 'r') as zf:",
            "    zf.extractall(WORK_DIR)",
            "",
            "pngs = sorted((WORK_DIR / 'data/raw_scans/test').glob('p*.png'))",
            "print(f'Verified {len(pngs)} held-out test core_prose PNG scans (expected 27).')",
            "assert len(pngs) == 27, f'Expected 27 PNG scans, found {len(pngs)}'",
        ]),
        md_cell(["## Cell 2: Install OCR Dependencies for Steps 1–3 (`EasyOCR`, `Surya 0.17`, `Marker-PDF 1.10`)"]),
        code_cell([
            "!pip install -q easyocr \"marker-pdf==1.10.2\" \"surya-ocr>=0.14.0,<0.18.0\" \"transformers>=4.49.0,<5.0.0\" \"huggingface-hub>=0.34.0,<1.0.0\" pillow opencv-python-headless pandas",
            "import torch",
            "assert torch.cuda.is_available(), 'GPU is not enabled! Please switch Runtime -> Change runtime type -> T4 GPU.'",
            "print('GPU ready:', torch.cuda.get_device_name(0))",
        ]),
        md_cell(["## Cell 3: Subprocess 1/4 — Run `EasyOCR (bn, en)` on 27 Test PNGs"]),
        code_cell([
            "!python /content/test_ocr_work/colab_runners/run_easyocr.py",
        ]),
        md_cell(["## Cell 4: Subprocess 2/4 — Run `Surya OCR` on 27 Test PNGs (Fresh 15 GB VRAM)"]),
        code_cell([
            "!python /content/test_ocr_work/colab_runners/run_surya.py",
        ]),
        md_cell(["## Cell 5: Subprocess 3/4 — Run Real `Marker-PDF` OCR on 27 Test PNGs (Fresh 15 GB VRAM)"]),
        code_cell([
            "!python /content/test_ocr_work/colab_runners/run_marker.py",
        ]),
        md_cell(["## Cell 6: Subprocess 4/4 — Install 4-bit VLM Dependencies & Run `Qwen-VL` on 27 Test PNGs (Fresh 15 GB VRAM)"]),
        code_cell([
            "!pip install -q \"transformers>=4.49.0,<5.0.0\" \"huggingface-hub>=0.34.0,<1.0.0\" accelerate bitsandbytes qwen-vl-utils",
            "!python /content/test_ocr_work/colab_runners/run_qwen_vl.py",
        ]),
        md_cell(["## Cell 7: Verify All `108` JSON Files (`27 Pages x 4 GPU Systems`) & Download `test_colab_ocr_export.zip`"]),
        code_cell([
            "import hashlib, json, shutil, zipfile",
            "from datetime import datetime",
            "from pathlib import Path",
            "",
            "WORK_DIR = Path('/content/test_ocr_work')",
            "systems = ['easyocr', 'surya', 'marker_ocr', 'qwen_vl']",
            "summary = {}",
            "",
            "print(f\"{'System':<14} | {'Valid JSONs':<12} | {'Mean Chars':<12} | {'SHA256 Sample'}\")",
            "print('-' * 66)",
            "for s in systems:",
            "    s_dir = WORK_DIR / 'outputs' / 'ocr' / s",
            "    files = sorted(s_dir.glob('p*.json')) if s_dir.exists() else []",
            "    valid_lens = []",
            "    concat_txt = ''",
            "    for f in files:",
            "        d = json.loads(f.read_text(encoding='utf-8'))",
            "        txt = d.get('raw_text', '').strip()",
            "        if len(txt) > 50:",
            "            valid_lens.append(len(txt))",
            "            concat_txt += txt[:200]",
            "    digest = hashlib.sha256(concat_txt.encode('utf-8')).hexdigest()[:12] if concat_txt else 'EMPTY'",
            "    mean_c = round(sum(valid_lens) / len(valid_lens), 1) if valid_lens else 0.0",
            "    summary[s] = {'valid_files': len(valid_lens), 'mean_chars': mean_c, 'content_fingerprint': digest}",
            "    print(f\"{s:<14} | {str(len(valid_lens)) + '/27':<12} | {mean_c:<12} | {digest}\")",
            "",
            "# Check all 4 systems produced distinct recognitions (never cloned!)",
            "fingerprints = [v['content_fingerprint'] for v in summary.values() if v['content_fingerprint'] != 'EMPTY']",
            "print('\\nDistinct non-empty system fingerprints:', len(set(fingerprints)), 'of', len(fingerprints))",
            "",
            "export_zip = Path('/content/test_colab_ocr_export.zip')",
            "if export_zip.exists():",
            "    export_zip.unlink()",
            "",
            "manifest = {",
            "    'exported_at': datetime.now().isoformat(),",
            "    'split': 'test',",
            "    'n_core_prose_pages': 27,",
            "    'zero_gold_included': True,",
            "    'systems': summary,",
            "}",
            "manifest_path = WORK_DIR / 'outputs' / 'test_colab_run_manifest.json'",
            "manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')",
            "",
            "bundled_count = 0",
            "with zipfile.ZipFile(export_zip, 'w', zipfile.ZIP_DEFLATED) as zf:",
            "    zf.write(manifest_path, 'outputs/test_colab_run_manifest.json')",
            "    for s in systems:",
            "        s_dir = WORK_DIR / 'outputs' / 'ocr' / s",
            "        if s_dir.exists():",
            "            for jf in sorted(s_dir.glob('p*.json')):",
            "                zf.write(jf, f'outputs/ocr/{s}/{jf.name}')",
            "                bundled_count += 1",
            "",
            "print(f'\\nPackaged {bundled_count} OCR JSON files into {export_zip} ({export_zip.stat().st_size / 1024:.1f} KB).')",
            "",
            "if Path('/content/drive/MyDrive').exists():",
            "    shutil.copy2(export_zip, Path('/content/drive/MyDrive/test_colab_ocr_export.zip'))",
            "    print('Also backed up to Google Drive: /content/drive/MyDrive/test_colab_ocr_export.zip')",
            "",
            "from google.colab import files",
            "files.download(str(export_zip))",
        ]),
    ]

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main():
    repo_root = Path(__file__).resolve().parent.parent.parent
    pkg_dir = Path(__file__).resolve().parent.parent / "colab_package"
    staging_dir = pkg_dir / "_staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    # 1. Filter strictly the 27 Held-Out Test core_prose pages (exclude 4 exercise pages!)
    pages_df = pd.read_csv(repo_root / "data" / "pages.csv")
    test_core = pages_df[(pages_df["split"] == "test") & (pages_df["page_type"] == "core_prose")].sort_values("book_page").copy()
    assert len(test_core) == 27, f"Expected 27 test core_prose pages, got {len(test_core)}"

    (staging_dir / "data" / "raw_scans" / "test").mkdir(parents=True, exist_ok=True)
    for _, row in test_core.iterrows():
        src_png = repo_root / str(row["image_path"])
        assert src_png.exists(), f"Missing PNG scan: {src_png}"
        shutil.copyfile(src_png, staging_dir / "data" / "raw_scans" / "test" / src_png.name)

    test_core.to_csv(staging_dir / "data" / "test_pages_manifest.csv", index=False, encoding="utf-8")

    # 2. Copy ONLY src/normalise.py (zero gold_standard files!)
    (staging_dir / "src").mkdir(parents=True, exist_ok=True)
    (staging_dir / "src" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(repo_root / "src" / "normalise.py", staging_dir / "src" / "normalise.py")

    # 3. Write the 4 isolated subprocess runners
    runners_dir = staging_dir / "colab_runners"
    runners_dir.mkdir(parents=True, exist_ok=True)
    (runners_dir / "run_easyocr.py").write_text(RUNNER_EASYOCR, encoding="utf-8")
    (runners_dir / "run_surya.py").write_text(RUNNER_SURYA, encoding="utf-8")
    (runners_dir / "run_marker.py").write_text(RUNNER_MARKER, encoding="utf-8")
    (runners_dir / "run_qwen_vl.py").write_text(RUNNER_QWEN_VL, encoding="utf-8")

    # 4. Write the Colab notebook both inside pkg_dir (for direct Colab upload) and inside zip
    nb_dict = build_notebook_dict()
    nb_path = pkg_dir / "test_colab_gpu_ocr_runner.ipynb"
    nb_json = json.dumps(nb_dict, ensure_ascii=False, indent=1)
    nb_path.write_text(nb_json, encoding="utf-8")
    (staging_dir / "test_colab_gpu_ocr_runner.ipynb").write_text(nb_json, encoding="utf-8")

    # 5. Build test_colab_gpu_package.zip
    zip_path = pkg_dir / "test_colab_gpu_package.zip"
    if zip_path.exists():
        zip_path.unlink()

    all_staged = sorted([p for p in staging_dir.rglob("*") if p.is_file()])
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in all_staged:
            arc = f.relative_to(staging_dir).as_posix()
            assert "gold" not in arc.lower(), f"Anti-leakage violation: {arc}"
            zf.write(f, arc)

    shutil.rmtree(staging_dir)
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Created notebook : {nb_path} ({nb_path.stat().st_size / 1024:.1f} KB)")
    print(f"Created Colab zip: {zip_path} ({size_mb:.2f} MB, {len(all_staged)} files, 0 gold files)")


if __name__ == "__main__":
    main()
