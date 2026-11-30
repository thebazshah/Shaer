# Presentation, December 2026

| File | What it is |
|---|---|
| `Verifier_Guided_Arabic_Poetry.pptx` | 32-slide deck (about 45 to 55 minutes), with speaker notes on every slide |
| `Handout.pdf` | printable handout, A4, 9 pages |
| `build/build_deck.js` | generator of the deck (pptxgenjs) |
| `build/build_handout.py`, `build/render_pdf.js` | generator of the handout (HTML, then PDF through Chromium) |

Numbers come from the project paper draft (`prosody-verifier/paper/generated/results.json`) and the pre-registered reports in
`prosody-verifier/validation/`. The M4 and M5 "measured" cells are marked **insert / to insert**: fill them from
`MyDrive/shaer-prosody/m4/{eval,test}/m4_report.md` and `m5/test/m5_report.md`, in the deck (slides 24 and 27) and in the handout
(sections 8 and 9: edit `build/build_handout.py`, then run the two build commands).

Rebuild:

```bash
# deck (needs pptxgenjs and the pptx skill's apply_theme.js)
NODE_PATH=<dir with pptxgenjs> PPTX_SKILL_DIR=<pptx skill dir> node build/build_deck.js Verifier_Guided_Arabic_Poetry.pptx
# handout
python3 build/build_handout.py && NODE_PATH=<global node_modules> node build/render_pdf.js
```
