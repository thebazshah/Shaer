# Presentation, December 2026

| File | What it is |
|---|---|
| `Verifier_Guided_Arabic_Poetry.pptx` | 36-slide deck (about 50 to 60 minutes), with speaker notes on every slide |
| `Handout.pdf` | printable handout, A4, 10 pages |
| `build/build_deck.js` | generator of the deck (pptxgenjs) |
| `build/build_handout.py`, `build/render_pdf.js` | generator of the handout (HTML, then PDF through Chromium) |

Numbers come from the reports saved on Google Drive (read on 2 December 2026): the baseline `summary.json` files (E0 to E3) and
`run_summary.json` (E3 training), `m0_report.md`, `m1_report.md`, `m3_report.md`, `m4_report.md` (eval and test) and `m5_report.md`
(2a partial, step 2000), plus the project paper draft (`prosody-verifier/paper/generated/results.json`) for the margin curve and the
background. Not generated yet, and described as pending: M2 (needs an expert), M6 (judge and human study), and M5 for 2b and 2c.
Two data notes are in the handout: the E2 numbers differ between the 18 November baseline summary and the M0 report, and the M1
report on Drive validates 1,000 poems per split.

Rebuild:

```bash
# deck (needs pptxgenjs and the pptx skill's apply_theme.js)
NODE_PATH=<dir with pptxgenjs> PPTX_SKILL_DIR=<pptx skill dir> node build/build_deck.js Verifier_Guided_Arabic_Poetry.pptx
# handout
python3 build/build_handout.py && NODE_PATH=<global node_modules> node build/render_pdf.js
```
