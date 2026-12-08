# ATBD PDF — LaTeX sources

LaTeX sources of the PDF version of the Algorithm Theoretical Basis Document
_Geophysical Calibration of Sentinel-1 WV Mode Observations_ (Ifremer, MPC
Sentinel-1), version 1.1 (2026-10-14).

| File               | Content                                   |
| ------------------ | ----------------------------------------- |
| `main.tex`         | document (pdfTeX, Ifremer-styled article) |
| `references.bib`   | bibliography (biblatex, `biber` backend)  |
| `logo-ifremer.jpg` | Ifremer logo for the title page           |

The document follows the structure of the original Word ATBD
(`S1_geophysical_calibration_WV_2026.docx`, Ifremer cloud, `Sentinel1/`), with
the v1.1 corrections (imagette vs SAFE granularity, wind azimuth computation).
The online, code-oriented ATBD is [`docs/atbd.md`](../atbd.md); keep both
consistent when the algorithm changes.

The working copy is edited on PLMlatex (CNRS Overleaf). To build locally:

```bash
cd docs/latex
latexmk -pdf main.tex   # or: pdflatex main && biber main && pdflatex main && pdflatex main
```

This directory is excluded from the Sphinx build (`exclude_patterns` in
`docs/conf.py`).
