#!/usr/bin/env python3
"""
Compiles benchmark reports into publication-ready academic PDFs.
Prefers MiKTeX pdflatex on .tex sources (producing booktabs academic PDFs matching supervisor format),
with automatic fallback to Microsoft Edge / Chrome headless HTML-to-PDF rendering.
Synchronizes compiled PDFs and Markdown sources across Work/outputs/results/,
the parent Thesis work OCR/ folder, and the conversation artifact directory.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys

ART_DIR = Path("C:/Users/Yaad/.gemini/antigravity/brain/741db29d-032f-4cf6-88f8-879ce460bd3a")


def locate_pdflatex():
    candidates = [
        shutil.which("pdflatex"),
        r"C:\Users\Yaad\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe",
        r"C:\Program Files\MiKTeX\miktex\bin\x64\pdflatex.exe",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    return None


def locate_browser():
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


def compile_tex_with_pdflatex(tex_path: Path, pdf_dest_path: Path, pdflatex_exe: str) -> bool:
    if not tex_path.exists():
        return False

    work_dir = tex_path.parent
    job_name = pdf_dest_path.stem

    for pass_num in (1, 2):
        cmd = [pdflatex_exe]
        if "miktex" in pdflatex_exe.lower():
            cmd.append("--enable-installer")
        cmd.extend([
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-jobname={job_name}",
            tex_path.name,
        ])
        res = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            print(f"[pdflatex pass {pass_num}] Failed on {tex_path.name} (code {res.returncode}):")
            print(res.stdout[-2000:])
            return False

    # Clean auxiliary files
    for ext in (".aux", ".log", ".out", ".toc"):
        aux_f = work_dir / f"{job_name}{ext}"
        if aux_f.exists():
            try:
                aux_f.unlink()
            except OSError:
                pass

    return pdf_dest_path.exists()


def clean_latex_for_html(md_content: str) -> str:
    return (
        md_content
        .replace(r"\ge", "≥")
        .replace(r"\le", "≤")
        .replace(r"\pm", "±")
        .replace(r"\kappa", "κ")
        .replace(r"\chi", "χ")
        .replace(r"\sigma", "σ")
        .replace(r"\times", "×")
        .replace(r"\mathbf", "")
        .replace(r"\text{Total OCR Cost}", "Total OCR Cost")
        .replace(r"\text{Surface Spelling Loss}", "Surface Spelling Loss")
        .replace(r"\text{Structural Comprehension Loss}", "Structural Comprehension Loss")
        .replace(r"$$", "")
        .replace(r"$", "")
    )


def compile_md_with_browser(md_path: Path, html_path: Path, pdf_path: Path, title: str, browser_exe: str) -> bool:
    import markdown
    md_content = md_path.read_text(encoding="utf-8")
    body = markdown.markdown(clean_latex_for_html(md_content), extensions=["tables", "fenced_code", "nl2br"])
    html_content = f"<!DOCTYPE html><html><head><meta charset='UTF-8'><title>{title}</title></head><body>{body}</body></html>"
    html_path.write_text(html_content, encoding="utf-8")

    cmd = [
        browser_exe,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        f"--print-to-pdf={pdf_path.resolve()}",
        str(html_path.resolve())
    ]
    subprocess.run(cmd, capture_output=True, text=True)
    return pdf_path.exists()


def main():
    root_dir = Path(__file__).resolve().parent.parent
    parent_thesis_dir = root_dir.parent
    pdflatex_exe = locate_pdflatex()
    browser_exe = locate_browser()

    print(f"LaTeX compiler: {pdflatex_exe or 'NOT FOUND'}")
    print(f"Browser fallback: {browser_exe or 'NOT FOUND'}")

    targets = [
        {
            "name": "dev",
            "tex": root_dir / "outputs" / "results" / "dev" / "final_dev_benchmark_report.tex",
            "md": root_dir / "outputs" / "results" / "dev" / "dev_benchmark_report.md",
            "html": root_dir / "outputs" / "results" / "dev" / "dev_benchmark_report.html",
            "pdf": root_dir / "outputs" / "results" / "dev" / "dev_benchmark_report.pdf",
            "parent_pdf": parent_thesis_dir / "final_dev_benchmark_report.pdf",
            "title": "Master Development Benchmark & Ablation Report (Dev Set: p001-p011)"
        },
        {
            "name": "test",
            "tex": root_dir / "outputs" / "results" / "test" / "final_test_benchmark_report.tex",
            "md": root_dir / "outputs" / "results" / "test" / "final_test_benchmark_report.md",
            "html": root_dir / "outputs" / "results" / "test" / "final_test_benchmark_report.html",
            "pdf": root_dir / "outputs" / "results" / "test" / "final_test_benchmark_report.pdf",
            "parent_pdf": parent_thesis_dir / "final_test_benchmark_report.pdf",
            "title": "Final Master Benchmark Report on Held-Out Test Set"
        }
    ]

    filter_arg = sys.argv[1].lower() if len(sys.argv) > 1 else None
    for t in targets:
        if filter_arg and filter_arg not in t["name"]:
            continue

        print(f"\n--- Compiling {t['name'].upper()} Report ---")
        compiled = False
        if pdflatex_exe and t["tex"].exists():
            compiled = compile_tex_with_pdflatex(t["tex"], t["pdf"], pdflatex_exe)
            if compiled:
                print(f"[pdflatex] Compiled academic LaTeX PDF: {t['pdf']} ({t['pdf'].stat().st_size / 1024:.1f} KB)")

        if not compiled:
            if not browser_exe:
                raise RuntimeError(f"Failed to compile {t['pdf']}: neither pdflatex nor headless browser succeeded.")
            compiled = compile_md_with_browser(t["md"], t["html"], t["pdf"], t["title"], browser_exe)
            print(f"[browser] Compiled HTML->PDF: {t['pdf']} ({t['pdf'].stat().st_size / 1024:.1f} KB)")

        if compiled and t["pdf"].exists():
            # Also save final_dev_benchmark_report.pdf alias if dev
            if t["name"] == "dev":
                alias_pdf = t["pdf"].parent / "final_dev_benchmark_report.pdf"
                shutil.copy2(t["pdf"], alias_pdf)
            # Sync to parent Thesis work OCR folder
            if parent_thesis_dir.exists():
                shutil.copy2(t["pdf"], t["parent_pdf"])
                print(f"Synchronized to parent thesis folder: {t['parent_pdf']}")
            # Sync PDF and MD to artifact directory
            if ART_DIR.exists():
                shutil.copy2(t["pdf"], ART_DIR / t["pdf"].name)
                if t["name"] == "dev":
                    shutil.copy2(t["pdf"], ART_DIR / "final_dev_benchmark_report.pdf")
                if t["md"].exists():
                    shutil.copy2(t["md"], ART_DIR / t["md"].name)
                print(f"Synchronized PDF & MD to artifact directory: {ART_DIR / t['pdf'].name}")


if __name__ == "__main__":
    main()
