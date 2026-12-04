# Presentation, December 2026

| File | What it is |
|---|---|
| `Verifier_Guided_Arabic_Poetry.pptx` | 43-slide deck (about 55 to 65 minutes), with speaker notes on every slide |
| `Handout.pdf` | printable handout, A4, 10 pages |
| `diagrams/` | the two method diagrams as images: idea 1 (verifier in the generation loop) and idea 2 (rhyme letter in the training prompt) |
| `build/build_deck.js` | generator of the deck (pptxgenjs) |
| `build/build_handout.py`, `build/render_pdf.js` | generator of the handout (HTML, then PDF through Chromium) |

Numbers come from the reports saved on Google Drive (read on 2 December 2026; M5 updated with the final 2a run): the baseline `summary.json` files (E0 to E3) and
`run_summary.json` (E3 training), `m0_report.md`, `m1_report.md`, `m3_report.md`, `m4_report.md` (eval and test) and `m5_report.md`
(2a final, step 2800 (633 shared prompts)), plus the project paper draft (`prosody-verifier/paper/generated/results.json`) for the margin curve and the
background. Scope of this presentation: the baseline (E0 to E3) and M0, M1, M3, M4 and M5 (variant 2a only). M2, M6 and M5 variant 2b
are left out; the planned 2c variant is mentioned as not run.
Data notes: E2 is taken from the 18 November baseline summary (the M0 report has a different E2 file, not used); the M1 report on
Drive validates 1,000 poems per split.

Rebuild:

```bash
# deck (needs pptxgenjs and the pptx skill's apply_theme.js)
NODE_PATH=<dir with pptxgenjs> PPTX_SKILL_DIR=<pptx skill dir> node build/build_deck.js Verifier_Guided_Arabic_Poetry.pptx
# handout
python3 build/build_handout.py && NODE_PATH=<global node_modules> node build/render_pdf.js
```
