# Dual-Annotator Reporting, Disagreement Analysis & Blind Provenance Verification (Gold v1.1)

- **Verified Character-Offset Slices (`gold_text[s:e] == name`):** `1590` across 38 pages (`0` mismatches)
- **Anti-Leakage AST & Archive Audit:** `{"local_ocr_script_ast_valid": true, "local_ocr_zero_gold_reads": true, "colab_package_zero_gold_files": true, "label_studio_zero_pre_annotations": true}`

## 1. Per-Annotator Independent Counts & IAA Summary

| Split (Pages) | A1 Ent | A2 Ent | Gold Ent | A1 Rel | A2 Rel | Gold Rel | Exact / Relaxed F1 | Rel F1 | Event Atomic / Desc F1 | Cohen's Kappa |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dev (11) | 192 | 192 | **192** | 28 | 28 | **28** | 0.7716 / 0.8779 | 0.8485 | 1.0000 / 0.9091 | **0.9930** |
| Test (27) | 338 | 338 | **338** | 91 | 91 | **91** | 0.9526 / 0.9772 | 0.9815 | 1.0000 / 1.0000 | **0.9816** |
| **Full Corpus (38)** | 530 | 530 | **530** | 119 | 119 | **119** | 0.9002 / 0.9484 | 0.9430 | 1.0000 / 0.9737 | **0.9552** |
