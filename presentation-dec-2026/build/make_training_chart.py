#!/usr/bin/env python3
"""Draws the 2a training curves (loss by step) as a PNG for the training slide: ../diagrams/m5_2a_training_curve.png.
Data: metrics.jsonl of the run on Drive (training loss: mean of the logged values per 200 steps; evaluation loss every 200 steps)."""
import re, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
src = (HERE / "build_handout.py").read_text(encoding="utf-8")
# reuse the SVG helper of the handout without running the whole handout build
head = src[: src.index("BAYT_SVG")]
ns: dict = {"__file__": str(HERE / "build_handout.py")}
exec(head, ns)
steps = [str(200 * i) for i in range(1, 16)]
train = [2.468, 2.266, 2.159, 2.03, 1.964, 1.904, 1.826, 1.786, 1.702, 1.617, 1.566, 1.513, 1.466, 1.396, 1.359]
ev = [2.4532, 2.4107, 2.3858, 2.3749, 2.3805, 2.3622, 2.3527, 2.3435, 2.3501, 2.334, 2.3423, 2.3349, 2.3234, 2.2955, 2.3006]
svg = ns["lines"]("Variant 2a: loss by training step (E3 best evaluation loss: 2.32)", steps,
                  [("training loss", train), ("evaluation loss", ev)], 1.2, 2.6,
                  [ns["GOLD"], ns["TEAL"]], w=400, h=282, labels_every=2)
html = f"<html><body style='margin:0;background:white'><div style='width:1200px'>{svg.replace('width=\"400\" height=\"282\"', 'width=\"1200\" height=\"846\"')}</div></body></html>"
(HERE / "training_chart.html").write_text(html, encoding="utf-8")
js = """const { chromium } = require('playwright'); const path = require('path');
(async () => { const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1200, height: 846 }, deviceScaleFactor: 1.5 });
await p.goto('file://' + path.resolve(__dirname, 'training_chart.html')); await p.screenshot({ path: path.resolve(__dirname, '..', 'diagrams', 'm5_2a_training_curve.png') }); await b.close(); })();"""
(HERE / "training_chart.js").write_text(js, encoding="utf-8")
