#!/usr/bin/env python3
"""Builds handout.html (A4, printable); render_pdf.js turns it into Handout.pdf. Numbers come from prosody-verifier/paper/generated/results.json
(the project paper draft) and the pre-registered reports in prosody-verifier/validation/."""
import html
from pathlib import Path

OUT = Path(__file__).resolve().parent / "handout.html"
INK, TEAL, GOLD, MUTED, RED, GREEN, AMBER, TINT = "#0F2A3D", "#1F6F78", "#D9A441", "#5B6B75", "#B5483C", "#2E7D5B", "#C77D1A", "#EAF2F4"


def e(t):
    return html.escape(t)


def bars(title, labels, values, vmax=100, color=TEAL, w=330, h=150, fmt="{:.1f}"):
    """Vertical bar chart as inline SVG."""
    n = len(values)
    pad_l, pad_b, pad_t = 28, 34, 22
    cw = (w - pad_l - 8) / n
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" xmlns="http://www.w3.org/2000/svg" font-family="Carlito, sans-serif">',
           f'<text x="{pad_l}" y="12" font-size="10" fill="{MUTED}">{e(title)}</text>']
    for g in range(0, 101, 25):
        y = h - pad_b - (h - pad_b - pad_t) * g / 100
        out.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - 4}" y2="{y:.1f}" stroke="#DDE6EA" stroke-width="0.6"/><text x="{pad_l - 4}" y="{y + 3:.1f}" font-size="8" text-anchor="end" fill="{MUTED}">{int(vmax * g / 100)}</text>')
    for i, (lab, v) in enumerate(zip(labels, values)):
        bh = (h - pad_b - pad_t) * v / vmax
        x = pad_l + i * cw + cw * 0.18
        out.append(f'<rect x="{x:.1f}" y="{h - pad_b - bh:.1f}" width="{cw * 0.64:.1f}" height="{bh:.1f}" fill="{color}"/>')
        out.append(f'<text x="{x + cw * 0.32:.1f}" y="{h - pad_b - bh - 3:.1f}" font-size="9" text-anchor="middle" fill="{INK}">{fmt.format(v)}</text>')
        out.append(f'<text x="{x + cw * 0.32:.1f}" y="{h - pad_b + 11:.1f}" font-size="8.5" text-anchor="middle" fill="{MUTED}">{e(lab)}</text>')
    out.append("</svg>")
    return "".join(out)


def lines(title, xs, series, vmin, vmax, colors, w=330, h=160, labels_every=1):
    pad_l, pad_b, pad_t = 30, 36, 22
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" xmlns="http://www.w3.org/2000/svg" font-family="Carlito, sans-serif">',
           f'<text x="{pad_l}" y="12" font-size="10" fill="{MUTED}">{e(title)}</text>']
    def X(i):
        return pad_l + (w - pad_l - 10) * i / max(1, len(xs) - 1)
    def Y(v):
        return h - pad_b - (h - pad_b - pad_t) * (v - vmin) / (vmax - vmin)
    steps = 4
    for g in range(steps + 1):
        v = vmin + (vmax - vmin) * g / steps
        out.append(f'<line x1="{pad_l}" y1="{Y(v):.1f}" x2="{w - 4}" y2="{Y(v):.1f}" stroke="#DDE6EA" stroke-width="0.6"/><text x="{pad_l - 4}" y="{Y(v) + 3:.1f}" font-size="8" text-anchor="end" fill="{MUTED}">{v:g}</text>')
    for i, xl in enumerate(xs):
        if i % labels_every == 0:
            out.append(f'<text x="{X(i):.1f}" y="{h - pad_b + 11}" font-size="8.5" text-anchor="middle" fill="{MUTED}">{e(str(xl))}</text>')
    for k, (name, vals) in enumerate(series):
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{colors[k]}" stroke-width="1.8"/>')
        for i, v in enumerate(vals):
            out.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="2" fill="{colors[k]}"/>')
        lx = pad_l + k * 105
        out.append(f'<rect x="{lx}" y="{h - 12}" width="8" height="8" fill="{colors[k]}"/><text x="{lx + 11}" y="{h - 5}" font-size="8.5" fill="{MUTED}">{e(name)}</text>')
    out.append("</svg>")
    return "".join(out)


def box_svg(items, w=700, h=64, colors=None):
    """A row of boxes joined by arrows."""
    n = len(items)
    bw = (w - (n - 1) * 22) / n
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Carlito, sans-serif"><defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="{MUTED}"/></marker></defs>']
    for i, t in enumerate(items):
        x = i * (bw + 22)
        c = (colors or [TEAL] * n)[i]
        out.append(f'<rect x="{x:.1f}" y="6" width="{bw:.1f}" height="{h - 12}" rx="6" fill="{c}"/>')
        parts = t.split("\n")
        for j, p in enumerate(parts):
            ty = h / 2 + 4 + (j - (len(parts) - 1) / 2) * 13
            out.append(f'<text x="{x + bw / 2:.1f}" y="{ty:.1f}" font-size="{10 if bw < 90 else 11}" fill="white" text-anchor="middle" font-weight="{700 if j == 0 else 400}">{e(p)}</text>')
        if i < n - 1:
            out.append(f'<line x1="{x + bw + 2:.1f}" y1="{h / 2}" x2="{x + bw + 19:.1f}" y2="{h / 2}" stroke="{MUTED}" stroke-width="1.6" marker-end="url(#a)"/>')
    out.append("</svg>")
    return "".join(out)


def table(rows, widths=None, cls=""):
    out = [f'<table class="{cls}">']
    if widths:
        out.append("<colgroup>" + "".join(f'<col style="width:{w}">' for w in widths) + "</colgroup>")
    for i, r in enumerate(rows):
        tag = "th" if i == 0 else "td"
        out.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in r) + "</tr>")
    out.append("</table>")
    return "".join(out)


BAYT_SVG = f'''<svg viewBox="0 0 700 150" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Carlito, sans-serif">
<rect x="355" y="4" width="340" height="44" rx="6" fill="{TINT}"/><rect x="5" y="4" width="340" height="44" rx="6" fill="{TINT}"/>
<text x="525" y="34" font-size="19" text-anchor="middle" fill="{INK}" font-family="DejaVu Sans" direction="rtl">قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ</text>
<text x="175" y="34" font-size="19" text-anchor="middle" fill="{INK}" font-family="DejaVu Sans" direction="rtl">بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ</text>
<text x="525" y="63" font-size="10" text-anchor="middle" fill="{MUTED}">ṣadr (first half, right)</text><text x="175" y="63" font-size="10" text-anchor="middle" fill="{MUTED}">ʿajuz (second half, left)</text>
''' + "".join(
    f'<rect x="{x0 + (3 - i) * 85}" y="76" width="78" height="30" rx="5" fill="{GOLD if i == 3 else TEAL}"/><text x="{x0 + (3 - i) * 85 + 39}" y="96" font-size="11" text-anchor="middle" fill="{INK if i == 3 else "white"}" font-weight="700">{f}</text>'
    for x0 in (355, 5) for i, f in enumerate(["faʿūlun", "mafāʿīlun", "faʿūlun", "mafāʿīlun"])
) + f'''<text x="394" y="124" font-size="11" text-anchor="middle" fill="{AMBER}" font-weight="700">ʿarūḍ</text><text x="44" y="124" font-size="11" text-anchor="middle" fill="{AMBER}" font-weight="700">ḍarb</text>
<text x="350" y="145" font-size="10" text-anchor="middle" fill="{MUTED}">Al-Ṭawīl: four feet per half, read right to left; gold = last foot of each half</text></svg>'''

CSS = f"""
@page {{ size: A4; margin: 14mm 14mm 14mm 14mm; }}
* {{ box-sizing: border-box; }}
body {{ font-family: Carlito, 'DejaVu Sans', sans-serif; font-size: 10pt; line-height: 1.32; color: #1E2A32; }}
h1 {{ font-family: Caladea, 'DejaVu Serif', serif; font-size: 20pt; color: {INK}; margin: 0 0 2mm; }}
h2 {{ font-family: Caladea, 'DejaVu Serif', serif; font-size: 13.5pt; color: {INK}; margin: 4mm 0 1.5mm; border-bottom: 1.2px solid {TEAL}; padding-bottom: 0.7mm; }}
h3 {{ font-size: 10.5pt; color: {TEAL}; margin: 2.5mm 0 0.8mm; }}
p {{ margin: 0 0 1.8mm; }}
ul {{ margin: 0 0 1.8mm 4mm; padding-left: 3mm; }} li {{ margin-bottom: 0.7mm; }}
table {{ border-collapse: collapse; width: 100%; font-size: 9pt; margin: 1.5mm 0 2.5mm; }}
th {{ background: {TEAL}; color: white; text-align: left; padding: 1.2mm 1.8mm; font-weight: 700; }}
td {{ border-bottom: 0.5px solid #C9D6DB; padding: 1mm 1.8mm; vertical-align: top; }}
tr:nth-child(even) td {{ background: {TINT}; }}
.ar {{ font-family: 'DejaVu Sans', sans-serif; direction: rtl; }}
.pg {{ display:none; }} h2, h3 {{ break-after: avoid; }} table, svg, .note, .pend, .two, ol {{ break-inside: avoid; }}
.two {{ display: flex; gap: 5mm; align-items: flex-start; }} .two > div {{ flex: 1; }}
.note {{ background: {TINT}; border-radius: 2mm; padding: 2mm 3mm; margin: 1.5mm 0 2.5mm; }}
.pend {{ background: #FBF1E0; border-radius: 2mm; padding: 2mm 3mm; margin: 1.5mm 0 2.5mm; }}
.tag {{ display: inline-block; padding: 0 2mm; border-radius: 2mm; color: white; font-size: 8.5pt; font-weight: 700; }}
.done {{ background: {GREEN}; }} .impl {{ background: {TEAL}; }} .pending {{ background: {AMBER}; }}
.small {{ font-size: 8.5pt; color: {MUTED}; }}
svg {{ display: block; margin: 1mm 0 2mm; }}
.foot {{ position: running(foot); }}
"""

H = []
H.append(f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>")

# ------------------------------------------------------------------ page 1
H.append(f"""
<h1>Verifier-guided Arabic poetry generation</h1>
<p class="small">Handout for the research presentation, December 2026. Auditing the Shaer model with a formal prosody verifier, and using the verifier to improve generation.</p>
<h2>1. At a glance</h2>
<p><b>Problem.</b> A classical Arabic poem follows exact rules: a fixed meter, one rhyme letter in every bayt, and the requested length. A language model learns from text and nothing forces it to obey them. The Shaer model (Yehia-7B-preview fine-tuned with QLoRA) is evaluated with a BiLSTM that answers "which meter is this line closest to?". For generated text that question nearly always has a confident answer, even when the line is broken.</p>
<p><b>Approach.</b> We reproduce the baseline (E0 to E3), build a rule-based <i>verifier</i> that can reject a line, explain why and point at the broken foot, re-score everything with it, and then use it in two ways: while the model writes (idea 1, M4) and to choose training data (idea 2, M5).</p>
{box_svg(["M0\nHeadroom audit", "M1\nProsody verifier", "M2\nExpert gold set", "M3\nStrict re-scoring", "M4\nGuided decoding", "M5\nSelf-training", "M6\nQuality study"], h=58, colors=[GREEN, GREEN, AMBER, GREEN, TEAL, TEAL, AMBER])}
<p class="small"><span class="tag done">finished</span> M0, M1, M3 &nbsp; <span class="tag impl">implemented, results being collected</span> M4, M5 &nbsp; <span class="tag pending">pending</span> M2 (needs a prosody expert), M6 (needs final systems, a paid judge and raters)</p>
{table([["Step", "Question", "Status", "Headline"],
  ["Baseline", "Can Shaer be reproduced?", "Done", "E0 and E2 reproduce; E1 and E3 reach 80.2% and 78.6% base-meter accuracy vs 95.2%"],
  ["M0", "Where do the released poems fail?", "Done", "Length (15.4% too long), rhyme (43.8% keep one letter vs 94.7% human)"],
  ["M1", "Can meter and rhyme be verified by rules?", "Done", "87.1% of human hemistichs accepted; 71.9% of broken copies rejected; 100% of planted rhyme breaks flagged"],
  ["M2", "Does an expert agree with the verifier?", "Pending", "Needs a prosodist: gold set, sign-off of rule tables"],
  ["M3", "How valid are the poems under strict rules?", "Done", "9.0% of released poems strictly valid vs 54.9% of human poems"],
  ["M4", "Does checking each half-line beat best-of-N?", "Runs executed", "Pre-registered; measured values from the M4 report to be inserted"],
  ["M5", "Does training on the rhyme letter and clean data help?", "In progress", "2a started; partial checkpoint (about 47%) used to check the pipeline"],
  ["M6", "Is quality preserved?", "Pending", "LLM judge, copying and diversity, blinded human study"]], ["9%", "31%", "12%", "48%"])}
<h2>2. Background: Arabic poetry and prosody</h2>
<p>Arabic prosody (<i>ʿilm al-ʿarūḍ</i>) describes a line as a sequence of <b>moving</b> letters (<i>mutaḥarrik</i>, carrying a short vowel, written 1) and <b>resting</b> letters (<i>sākin</i>, no vowel, written 0). It works on the <i>pronounced</i> text: the article before a sun letter disappears, a doubled letter (shadda) counts twice and nunation adds a final n.</p>
""")

# ------------------------------------------------------------------ page 2: background
H.append(f"""
{BAYT_SVG}
<div class="two"><div>
<h3>Building blocks</h3>
<ul>
<li><b>Sabab</b> (10 or 11) and <b>watad</b> (110 or 101) are the two small units.</li>
<li>They build eight <b>feet</b> (<i>tafāʿīl</i>): faʿūlun 11010 (watad 110 + sabab 10), mafāʿīlun 1101010 (110 + 10 + 10), mutafāʿilun 1110110 (11 + 101 + 10), and others.</li>
<li>A <b>meter</b> is a fixed sequence of feet in each half. Al-Ṭawīl, the commonest in the corpus: faʿūlun mafāʿīlun faʿūlun mafāʿīlun.</li>
<li>A <b>bayt</b> is one verse of two halves: the <b>ṣadr</b> (first) and the <b>ʿajuz</b> (second). The last foot of the ṣadr is the <b>ʿarūḍ</b>, that of the ʿajuz the <b>ḍarb</b>; each meter allows only certain pairs.</li>
</ul></div><div>
<h3>Permitted changes and forms</h3>
<ul>
<li><b>Zihāf</b>: a small change inside a foot, anywhere in the line and free to vary from bayt to bayt. Example: <i>qabḍ</i> turns mafāʿīlun 1101010 into mafāʿilun 110110.</li>
<li><b>ʿIlla</b>: a change at the end of a half. Binding: once chosen it is kept in every bayt.</li>
<li><b>Forms</b>: complete (<i>tamm</i>), or shortened such as <i>majzūʾ</i> (a foot fewer), <i>mukhallaʿ</i>, <i>aḥadhdh</i>. Shaer's 21 labels are combinations of 13 base meters and these forms.</li>
</ul></div></div>
<h3>Rhyme (qāfiya) vocabulary</h3>
{table([["Term", "Meaning"],
  ["Rawī", "The rhyme letter that ends every bayt (here ل in the example above)."],
  ["Majrā / iqwāʾ", "The vowel on the rawī; it must stay the same. Changing it is the fault called iqwāʾ."],
  ["Ridf / taʾsīs", "A long vowel just before the rawī (ridf), or an alif two letters before it (taʾsīs). It must be in every bayt or in none."],
  ["Waṣl / khurūj", "Letters that extend the rhyme after the rawī: a lengthening vowel, a pronoun hāʾ."],
  ["Muṭlaqa / muqayyada", "Rhyme whose rawī carries a vowel, or a resting rawī."],
  ["Īṭāʾ", "Repeating the same rhyme word within a few bayts (reported as a warning)."],
  ["Taṣrīʿ", "The first bayt rhymes in both halves."],
  ["Tadwīr", "A word is split across the two halves, so neither half scans alone; the bayt scans only as one connected line."],
  ["Hemistich / bayt", "Half-line (ṣadr or ʿajuz) / a full verse of two halves. A poem of n bayts has 2n hemistichs."]], ["20%", "80%"])}
<div class="note"><b>Why a language model struggles.</b> It predicts likely tokens from text it has seen. It does not see syllable weight, the pronounced vowels or a fixed rhyme, so it can write fluent lines that break the meter. Written vowel marks are often missing or wrong, so a line can be read in several ways.</div>
<h2>3. Baseline: Shaer and its reproduction (E0 to E3)</h2>
<p><b>Shaer.</b> Yehia-7B-preview (a 7B Arabic LLM, 4-bit) with a QLoRA adapter (rank 64, all linear layers; base weights frozen), trained 2 epochs (4,236 steps) on poems with descriptions. The prompt names the meter sub-form, the number of hemistichs and a topic. Evaluation: a BiLSTM meter classifier, exact length and count adherence. The authors release poems, adapters and reinforcement-learning adapters.</p>
""")

# ------------------------------------------------------------------ page 3: baseline results
H.append(f"""
<h3>Four runs on the same 3,481 test prompts</h3>
{table([["Run", "What it is"],
  ["E0", "The authors' released poems, re-scored with their evaluation code"],
  ["E1", "New poems from the authors' released adapter"],
  ["E2", "The untuned base model (the floor)"],
  ["E3", "Our re-training with the released recipe (QLoRA, 4,236 steps on Colab), then generation"]], ["8%", "92%"])}
<div class="two"><div>
{bars("Base-meter accuracy (%)", ["Paper", "E0", "E1", "E3", "E2"], [95.17, 95.17, 80.15, 78.63, 26.86], w=330, h=150)}
</div><div>
{table([["Run", "Acc. %", "Conf.", "Exact %", "Adh."],
  ["Shaer paper", "95.17", "0.9064", "83.40", "0.9792"],
  ["E0 released", "95.17", "0.9064", "83.40", "0.9792"],
  ["E1 adapter", "80.15", "0.6613", "82.07", "0.9764"],
  ["E3 re-trained", "78.63", "0.6324", "85.29", "0.9833"],
  ["Paper untuned", "26.49", "0.1494", "44.47", "0.7680"],
  ["E2 untuned", "26.86", "0.1435", "42.32", "0.7549"]], ["32%", "15%", "17%", "18%", "18%"])}
<p class="small">Acc. base-meter accuracy; Conf. meter conformity; Exact exact count accuracy; Adh. count adherence.</p>
</div></div>
<p><b>E0 and E2 reproduce</b> (E0 gives every published number exactly; E2 is within 0.4 points on base-meter accuracy). <b>E1 and E3 do not reproduce the meter numbers</b>: about 15 points lower, although their length metrics match. E1 and E3 agree with each other, so the cause is likely in the generation pipeline rather than the weights. Three candidates, not separated within our budget: (i) precision (the adapter was trained on a 4-bit base but generation used bf16), (ii) the inference engine and sampling details, (iii) the checkpoint behind the released poems. One detail: the published 95.17% is reproduced only by the prediction for the <i>first</i> bayt; a majority vote over all bayts gives 98.76%.</p>
<div class="two"><div>
{lines("Evaluation loss of E3 by step", [0, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 2800, 3000, 3200, 3400, 3600, 3800, 4000, 4200],
       [("eval loss", [3.0589, 2.4563, 2.4188, 2.4046, 2.3999, 2.3849, 2.3912, 2.4038, 2.3752, 2.3758, 2.3432, 2.3269, 2.3205, 2.3685, 2.3812, 2.3802, 2.3807, 2.4032, 2.4098, 2.4212, 2.4386, 2.4395])], 2.2, 3.1, [TEAL], labels_every=5)}
</div><div>
<p>Our best evaluation loss is <b>2.3205 at step 2,400</b> (paper: 2.2074 at step 3,000); test loss 2.3147 (paper 2.1932). Our training ran across several Colab sessions with resumption, which changes the data order and can change the optimiser state, and the paper reports no variance across seeds, so we cannot say whether this gap is unusual. We therefore treat E0 as the main sample and E1 and E3 as additional samples.</p>
</div></div>
<h2>4. M0: headroom audit</h2>
<p><b>Question:</b> how much room do the released poems leave? <b>Method:</b> only simple, transparent checks on the written text, run on E0, on every baseline run, and on the human poems of the same prompts (the ceiling). The repository's own scorer is used, batched on the CPU (identical output, checked on every run).</p>
<ul>
<li><b>Length:</b> exact, too short, too long, odd final hemistich, by requested length.</li>
<li><b>Meter:</b> the BiLSTM's verdict per bayt: share on the requested meter, poems with every bayt on it, poems whose bayts get more than one meter.</li>
<li><b>Rhyme:</b> a written-form <i>heuristic</i> of the rawī at the end of each bayt (not the verifier; read next to the same heuristic on human poems).</li>
<li><b>Diacritics:</b> share of letters carrying a vowel mark.</li>
</ul>
""")

# ------------------------------------------------------------------ page 4: M0 results + M1
H.append(f"""
<h3>M0 results</h3>
<div class="two"><div>
{bars("E0 exact length by requested length (%)", ["1-3", "4-6", "7-10", "11-20"], [98.44, 93.17, 75.26, 28.97], vmax=100, w=330, h=140)}
</div><div>
{table([["Finding", "E0", "Human"],
  ["Exact length", "83.4%", "100%"], ["Too long", "15.4%", "0%"],
  ["Poems with one rhyme letter (heuristic, 2+ bayts)", "43.8%", "94.7%"],
  ["Same, 11 to 20 bayts", "16.6%", "(see M0 report)"], ["Mean diacritic coverage", "0.42", "0.30"]], ["54%", "22%", "24%"])}
</div></div>
<p><b>Conclusion:</b> three problems (length, rhyme, diacritics). Rhyme is the largest <i>unmeasured</i> weakness, and meter needs a real check, because the BiLSTM only returns the closest class. That is M1.</p>

<h2>5. M1: the prosody verifier</h2>
{box_svg(["Poem +\nrequested meter", "Prosodic writing\nwhat is pronounced", "Readings + prior\nlexicon costs", "Scansion\nDP over patterns", "Verdicts\nhalf, bayt, poem"], h=54, colors=[MUTED, TEAL, TEAL, TEAL, GREEN])}
<ol style="margin:0 0 1.8mm 4mm;padding-left:3mm">
<li><b>Rule tables</b>: 8 feet, every zihāf and ʿilla as an operation, 16 meters, 26 forms, 1,867 hemistich patterns. All derived by the operations, none typed by hand.</li>
<li><b>Prosodic writing</b>: each word becomes the set of moving/resting readings its spelling allows (waṣl, sun letters, shadda, tanwīn, hidden long vowels). Written vowels are binding or ignored, depending on the mode.</li>
<li><b>Pronunciation prior</b>: bare text allows many readings, enough to force a line into several meters. The prior counts, from the <i>train</i> split only, how words are read when scanned in their labelled meter, and gives each reading a cost.</li>
<li><b>Scansion</b>: a dynamic programme over the words and a trie of all patterns of all meters. A hemistich is accepted in the requested meter if an analysis exists, costs at most 6.0, and costs at most the <b>margin (1.5)</b> more than the most plausible analysis in any meter. This stops an implausible reading from forcing a line into the meter.</li>
<li><b>Bayt and poem rules</b>: allowed ʿarūḍ and ḍarb pair, taṣrīʿ in the opening bayt, tadwīr (a split word) in both layouts, the ḍarb form kept in every bayt, exact length.</li>
<li><b>Rhyme</b>: rawī and its vowel (iqwāʾ, iṣrāf), ridf, taʾsīs, waṣl, khurūj, muṭlaqa/muqayyada, īṭāʾ within 7 bayts, and a refrain (radīf).</li>
</ol>
<h3>What it says (real output on the Muʿallaqa of Imruʾ al-Qays, 4 lines, requested al-Ṭawīl)</h3>
{table([["Case", "Verdict"],
  ["The poem as written", "meter OK (2/2 bayts), rhyme OK (rawī ل), length OK (4/4)"],
  ["One word broken", "bayt 1 fails: scans in no meter; nearest pattern 1 edit away, first in foot 3"],
  ["Requested al-Kāmil instead", "both bayts fail: not in kamil; scans as tawil"],
  ["Last word of bayt 2 changed", "meter OK; rhyme fails: iṣrāf in bayt 2 (rawī vowel 'i' expected)"]], ["26%", "74%"])}
""")

# ------------------------------------------------------------------ page 5: M1 validation, M2, M3
H.append(f"""
<h3>M1 validation</h3>
<div class="two"><div>
{lines("By margin: accepted vs rejected (%)", ["0.5", "1.0", "1.5", "2.0", "3.0", "none"],
       [("human hemistichs accepted", [85.7, 86.52, 87.1, 87.51, 88.61, 91.05]), ("broken copies rejected", [74.72, 72.87, 71.89, 71.04, 67.93, 59.8])], 50, 100, [TEAL, RED], w=330, h=160)}
</div><div>
<ul>
<li><b>Unit tests</b>: 52 textbook equalities, structural invariants, the mnemonic verse for each of the 16 meters, rhyme cases.</li>
<li><b>Cross-check</b> of the tables against two open-source implementations (Bohour, pyarud); their sources were read, not run.</li>
<li><b>Positives</b>: human poems of the eval split (tuning) and test split (report).</li>
<li><b>Negatives</b>: a letter dropped, a word dropped, added or swapped; planted rhyme breaks.</li>
<li><b>Against the BiLSTM</b>, bayt by bayt.</li>
</ul></div></div>
<p>On the test split (3,481 poems, 38,412 hemistichs, margin 1.5): <b>87.1%</b> of human hemistichs accepted; <b>71.9%</b> of broken copies rejected (word added 99.6%, swapped 80.5%, dropped 75.1%, letter dropped 24.4%: dropping a letter often drops a long vowel that zihāf licenses, so that row understates sensitivity); <b>100%</b> of planted rhyme breaks flagged. The margin was chosen on the eval split and is a compromise: with no margin a hemistich is readable in 2.4 other meters on average, at 1.5 only 0.33. <b>Caveats:</b> corpus labels are scraped and texts have typing errors, so acceptance on human poems is a lower bound; on bare text the margin rule can reject a metrical line when a more common reading of one word scans in another meter.</p>

<h2>6. M2 (pending): expert gold set and sign-off</h2>
<div class="pend"><span class="tag pending">pending</span> M2 needs a professional prosodist, which has not been recruited. The rule tables were checked only against textbook equalities and two open-source implementations. M2 would: (1) sign off the zihāf and ʿilla tables per meter and form, including the places where Bohour and pyarud disagree; (2) label a gold set of hemistichs and bayts from Shaer output and human poems (metrical or not, meter and form, broken foot); (3) rule on the rhyme decisions (rawī with a final hāʾ, ridf with a vowel after a fatḥa, the īṭāʾ window). Result: the verifier's precision and recall against expert labels, and a check of the margin. Until then every verifier number carries this caveat, and comparisons between systems are more reliable than absolute rates.</div>

<h2>7. M3: strict re-scoring of the baselines</h2>
<p>Every system (human poems, E0 to E3) and two controls are scored with the verifier. A poem is <b>strictly valid</b> if: every bayt is in the requested meter and form, the ḍarb (and ʿarūḍ) form is kept, the rhyme check passes, the length is exact and there is no odd hemistich. Two reading modes: <b>letters</b> (written vowels ignored, the conservative verdict) and <b>binding</b> (written vowels count). Margins 1.0, 1.5 (default), 3.0 and none are reported, with 95% bootstrap intervals over prompts and paired differences. <b>Controls</b> (from human poems): each poem judged against a wrong meter; and poems whose halves come from two poems with different rhymes. <b>Integrity checks</b> that must all be 0: line counts, BiLSTM alignment, margin recomputation, exact length.</p>
""")

# ------------------------------------------------------------------ page 6: M3 results
H.append(f"""
<h3>M3 results (letters mode, margin 1.5, 3,481 poems)</h3>
{table([["System", "BiLSTM bayts %", "Verifier bayts %", "No reading %", "Meter valid %", "Rhyme valid %", "Exact length %", "Strictly valid % [95% CI]", "Binding strict %"],
  ["Human", "97.30", "82.09", "5.18", "57.08", "93.13", "100.00", "54.93 [53.3, 56.5]", "52.48"],
  ["E0 released", "95.37", "53.78", "25.82", "15.51", "38.18", "83.40", "8.99 [8.0, 9.9]", "5.06"],
  ["E1 re-generated", "82.07", "44.20", "32.01", "8.91", "36.31", "82.07", "5.17 [4.4, 5.9]", "n/a"],
  ["Control: wrong meter", "-", "0.57", "83.57", "0.00", "93.13", "100.00", "0.00", "-"],
  ["Control: mixed rhyme", "-", "81.64", "5.43", "38.80", "0.27", "100.00", "0.00", "-"]], ["15%", "10%", "10%", "9%", "9%", "9%", "9%", "17%", "12%"])}
<p class="small">E2 and E3 were also re-scored on Colab; add their rows from MyDrive/shaer-prosody/m3/m3_report.md. The numbers above are those of the project paper draft.</p>
<div class="two"><div>
{bars("Strictly valid poems (%)", ["Human", "E0", "E1"], [54.93, 8.99, 5.17], vmax=100, w=240, h=140)}
</div><div>
{lines("Strictly valid by requested length (%)", ["1-3", "4-6", "7-10", "11-20"],
       [("Human", [70.5, 50.19, 41.44, 25.42]), ("E0", [17.51, 2.24, 0.63, 0.0]), ("E1", [10.13, 1.24, 0.21, 0.0])], 0, 80, [MUTED, TEAL, GOLD], w=330, h=140)}
</div></div>
<ul>
<li><b>The classifier hides the gap.</b> The BiLSTM accepts 95.4% of E0 bayts (human 97.3%); the verifier 53.8% (human 82.1%). The gap is 41.6 points for Shaer against 15.2 for human poems. Among poems that pass the paper's base criterion only 12.2% are strictly valid.</li>
<li><b>Strict validity.</b> 8.99% of E0 poems against 54.93% of human poems; paired difference -45.9 points [-47.7, -44.2]; McNemar χ² = 1,473.7, p &lt; 0.001. The same holds for E1.</li>
<li><b>Rhyme is the largest single weakness:</b> 38.2% of E0 poems pass vs 93.1% of human poems.</li>
<li><b>No reading at all.</b> 25.8% of E0 bayts have a hemistich with no reading in the requested meter, against 5.2% of human bayts; with the written vowels counted (binding) it is 50.1%: the vowels the model writes often contradict the meter.</li>
<li><b>Length.</b> E0 falls from 17.5% (1 to 3 bayts) to 0% (11 to 20); human poems keep 25.4%.</li>
<li><b>Controls.</b> Judged against a wrong meter, 0.00% of human poems pass the meter check; with mixed rhymes 0.27% pass the rhyme check. The verifier can say no.</li>
<li><b>Agreement.</b> BiLSTM vs verifier κ is below 0.3 for every system (the BiLSTM accepts almost every bayt); letters vs binding κ is high (0.66 for E0, 0.78 for human poems).</li>
</ul>
<h2>8. M4: verifier-guided decoding against best-of-N, at equal compute</h2>
<p>Both methods use the released Shaer adapter on Yehia-7B-preview with the paper's sampling (temperature 0.55, top-p 0.90, repetition penalty 1.08). Both keep the model's own <i>first acceptable</i> sample, so the verifier filters but never picks the "most metrical" line.</p>
""")

# ------------------------------------------------------------------ page 7: M4
H.append(f"""
<h3>The two methods</h3>
<div class="two"><div>
<h3>I1: best-of-N (I0 is N = 1, the paper's setting)</h3>
{box_svg(["Prompt", "N whole\npoems", "Verify\neach", "Keep first\nvalid"], w=340, h=50, colors=[MUTED, TEAL, TEAL, GREEN])}
</div><div>
<h3>I2: hemistich search</h3>
{box_svg(["Prompt +\nlines so far", "k candidates\nper round", "Verify vs\nthe poem", "Keep first\npassing"], w=340, h=50, colors=[MUTED, TEAL, TEAL, GREEN])}
<p class="small">Repeat for every hemistich, up to R rounds each; if none passes, keep the candidate adding the fewest defects. The poem has exactly the requested number of hemistichs.</p>
</div></div>
<ul>
<li><b>What counts as a defect:</b> a failing bayt, or one named by a consistency or rhyme issue (ʿarūḍ/ḍarb form change, wrong rawī or vowel, ridf, taʾsīs, refrain) and īṭāʾ (a rhyme word repeated within 7 bayts, which the search treats as a defect so it cannot fill a poem with one rhyme word). The first bayt fixes the rawī and the ḍarb. A ṣadr candidate is checked alone; an ʿajuz candidate completes a bayt and the poem so far is verified again; it passes if the defects with it are contained in those without it. The search verifier has no tadwīr search (it rejects only candidates the full scorer might accept); final poems are always scored by the full M3 pipeline.</li>
<li><b>Equal compute:</b> the budget is every generated token, rejected candidates included. Each search run is compared with best-of-N at the smallest N that used at least as many tokens, with paired bootstrap intervals and an exact McNemar test.</li>
<li><b>Self-check:</b> before the long runs, the cache logits are compared with a full forward pass (argmax must agree always; logit difference below 0.5) and greedy decoding hemistich by hemistich with one-shot decoding. A difference at a near-tie of two tokens' scores (a bf16 rounding effect) is explained, not failed; the search runs refuse to start unless it passes.</li>
</ul>
{table([["Run name", "Meaning"],
  ["i1_n16", "16 whole poems per prompt (gives I0 and best-of-2, 4, 8, 16); 400 eval prompts x 16 = 6,400 poems"],
  ["i2_k1_r4, i2_k1_r8", "1 candidate per round, up to 4 or 8 rounds"],
  ["i2_k4_r1, i2_k4_r2", "4 candidates per round, 1 or 2 rounds"],
  ["i2_k8_r1", "8 candidates, 1 round"],
  ["i2_k4_r2_b", "as k4_r2, but candidates checked in binding mode (the _b run)"]], ["24%", "76%"])}
<p><b>Design.</b> Development sweep on 400 seeded eval prompts (one 16-sample run and six search runs); the test configuration is chosen by a rule fixed in advance (among letters-mode search runs within the budget of best-of-4, the highest strict validity); the test runs use all 3,481 prompts. Poems are sorted by requested length, so the longest ones come last and the progress bar slows near the end. Scoring uses both modes: letters (selection and headline) and binding, plus the paper's BiLSTM metric (binding, no margin), and repetition, diversity and copying from training poems.</p>
<h3>Pre-registered predictions (written before any GPU run) and the measured values</h3>
{table([["Quantity (letters, margin 1.5)", "Predicted", "Measured"],
  ["I0 strictly valid (eval)", "5 to 14% (E0 on test: 8.99%)", "to insert"],
  ["Best-of-2 / 4 / 8 / 16", "11-17% / 15-28% / 18-40% / 20-51%", "to insert"],
  ["Search, 4 tries per hemistich", "25 to 75%", "to insert"],
  ["Search, 8 tries per hemistich", "50 to 96%", "to insert"],
  ["Search minus matched best-of-N", "positive, interval above 0; +25 to +70 points for the chosen run", "to insert"],
  ["BiLSTM bayts on target", "search 96 to 99% vs I0 about 95%", "to insert"],
  ["Quality: distinct-2, repeated, copied lines", "within a few points of I0", "to insert"]], ["34%", "46%", "20%"])}
<div class="pend"><span class="tag impl">status</span> The development sweep and test runs were executed on Colab. The measured column comes from <code>m4_report.md</code> (eval and test) under MyDrive/shaer-prosody/m4/ and is to be inserted before presenting. <b>A negative result is allowed:</b> if the chosen search run does not beat the matched best-of-N with a 95% interval above 0, the gate is not met and that is reported. Cost on an A100: sample run about 2 h (400 prompts x 16 samples); test search run about 1.5 h; best-of-N about 1.5 h per sample; an L4 is 3 to 5 times slower.</div>
""")

# ------------------------------------------------------------------ page 8: M5, M6
H.append(f"""
<h2>9. M5: self-training on verifier-approved poems (idea 2)</h2>
<p>The released model is never told which rhyme to keep, and rhyme is where it fails most (38% of its test poems pass the rhyme check; 93% of human poems). M5 trains new adapters with the baseline's recipe unchanged, so only the data changes.</p>
{table([["Variant", "Data", "Starts from"],
  ["2a", "The Shaer SFT corpus; every prompt gets the line <span class='ar'>حرف الروي: ر</span> (the verifier's rawī of its own poem) before the topic line", "fresh LoRA, like E3"],
  ["2b", "2a, train split limited to poems the verifier accepts (meter with no margin, and rhyme), about 70% of the corpus; eval and test as 2a", "fresh LoRA"],
  ["2c (round n)", "Poems the previous model wrote with M4's hemistich search for 4,000 seeded train prompts, kept by the quality gate, mixed 1:1 with original rows; one epoch", "previous best checkpoint"]], ["12%", "68%", "20%"])}
{box_svg(["Relabel corpus\nwith the verifier", "Build training set\n(hashed folder)", "QLoRA training\nverified checkpoints", "One sample per\ntest prompt", "Strict re-scoring\nand report"], h=54, colors=[TEAL, TEAL, TEAL, TEAL, GREEN])}
<div class="two"><div>
<h3>2c quality gate: keep a poem only if</h3>
<ul><li>the search finished without a forced hemistich;</li><li>exact requested length;</li><li>strictly valid (letters, margin 1.5);</li><li>the requested rawī;</li><li>no repeated hemistich;</li><li>no hemistich copied from training poems;</li><li>at least 3 words per hemistich.</li></ul>
</div><div>
<h3>Training recipe (baseline's, unchanged)</h3>
<ul><li>Yehia-7B-preview, 4-bit NF4 + LoRA r=64, alpha 128, rsLoRA, dropout 0.05, all linear layers</li><li>paged 8-bit AdamW, 8e-5, cosine, 3% warm-up, clip 1.0, bf16</li><li>1 sequence x 16 accumulation, packed to 1,024 tokens; loss on the poem tokens only; 2 epochs (2c: 1)</li><li>Evaluation every 200 steps; the lowest eval loss defines the best checkpoint</li></ul>
</div></div>
<p><b>Checkpointing.</b> Written to the VM's disk, uploaded to Google Drive through the Drive API and verified by MD5; a resume checkpoint every 10 minutes and every 200 steps; only the latest and the best are kept; a stopped or crashed run writes a partial <code>run_summary.json</code>, so generation can use the best (else the most recent) checkpoint of an unfinished run, stored under a separate system name.</p>
<p><b>Evaluation.</b> One ordinary sample per test prompt (no search, no selection), paired against E3 (the same recipe without the rhyme field), scored as in M3. <b>Decision rule (fixed in advance):</b> go on to 2b and 2c only if 2a's strict validity or rhyme pass rate beats the baseline with a 95% interval above 0 and quality is not worse (distinct-2 within 3 points, repeated hemistichs at most 1 point higher, copied lines at most twice the baseline's).</p>
{table([["Quantity", "2a minus E3 (predicted)", "2c round 1 minus 2a (predicted)", "Measured"],
  ["Rawī as requested", "+45 to +80 points (2a: 60 to 90%)", "+0 to +10", "to insert"],
  ["Rhyme check passes", "+5 to +25", "+3 to +15", "to insert"],
  ["Strictly valid", "+1 to +8", "+3 to +15", "to insert"],
  ["Bayts on meter", "within 3 points (meter not targeted)", "+2 to +10", "to insert"],
  ["Distinct-2", "within 3 points", "-5 to +1", "to insert"]], ["24%", "30%", "30%", "16%"])}
<div class="pend"><span class="tag impl">status</span> Labels and the 2a data are built; 2a training was started on an L4 GPU and stopped at about 47% to check the pipeline on a partial checkpoint. Cost (A100): 12 to 20 h per training run, a test generation about 1.5 h, a 2c round a few hours; an L4 is several times slower.</div>

<h2>10. M6 (pending): quality of the final systems</h2>
<div class="pend"><span class="tag pending">pending</span> Optimising against the verifier can make poems valid and worse. M6 measures what the verifier cannot, on the final systems (M4 test conditions, M5 models, human poems of the same prompts): (a) the paper's <b>LLM judge</b> (five metrics, 1 to 5: description adherence, meaning, fluency, coherence, poeticness; a paid API, 5 calls per poem; dry run first, then a cost cap); (b) <b>copying and diversity</b> (lines copied from training poems, repeated lines, distinct n-grams, distinct rhyme words); (c) a <b>blinded human study</b> (shuffled poems under item codes, a separate key; raters score overall, meaning, fluency and meter by ear). Predictions: search and best-of-N within 0.15 of one sample on every judge metric; 2a within 0.2 of E3; a larger drop for 2c would argue against more rounds.</div>
""")

# ------------------------------------------------------------------ page 9: engineering + summary
H.append(f"""
<h2>11. Engineering: making long Colab runs safe</h2>
<p>Several steps take many hours on Colab, where a disconnection loses work and Drive's mount uploads lazily. Measures added after real losses of work:</p>
{box_svg(["VM disk\nwhere work happens", "Background uploader\nDrive API", "Verify\nMD5 + size", "Google Drive\nlatest + best only"], h=54, colors=[TEAL, TEAL, GREEN, INK])}
<ul>
<li><b>Saving.</b> Checkpoints and results are written to the VM's disk and uploaded through the Drive API with each file verified; a checkpoint is uploaded as <code>checkpoint-N.uploading</code> and renamed only after every file verifies; old copies go to the Trash only after the new one is verified; only complete JSONL lines are uploaded; Drive's request quota is waited out with backoff.</li>
<li><b>Resuming.</b> Only the newest <i>complete</i> checkpoint is used; a new session restores from Drive first; a silent fresh start is refused when steps were trained but no complete checkpoint exists; generation, labelling and scoring continue after the rows already saved.</li>
<li><b>Stopping.</b> A stop uploads the newest checkpoint or results first, flushes Drive, stops the child process and halts Run all; a release step ends the Colab session only after everything is on Drive.</li>
<li><b>Recovering.</b> A stall watcher stops a step that is silent and idle; hung steps restart automatically and crashed runs restart from the last checkpoint or saved poems; out-of-memory fallbacks; version checks, a hardware report at each start, and a self-check that must pass before the search runs.</li>
</ul>
<h2>12. Summary: what is established and what is pending</h2>
{table([["", "Claim", "Status"],
  ["R1, R2", "E0 and E2 reproduce the published numbers", "<b style='color:#2E7D5B'>Reproduced</b>"],
  ["R3, R4", "E1 and E3 do not reproduce the meter numbers (80.2% and 78.6% vs 95.2%); length metrics match", "<b style='color:#B5483C'>Not reproduced</b>"],
  ["H1", "The verifier-classifier gap is 41.6 points for Shaer vs 15.2 for human poems; 25.8% vs 5.2% of bayts have no reading", "<b style='color:#2E7D5B'>Supported</b>"],
  ["H2", "9.0% of released poems are strictly valid vs 54.9% of human poems; McNemar p &lt; 0.001", "<b style='color:#2E7D5B'>Supported</b>"],
  ["H3", "Validity falls with requested length, much faster for generated poems", "<b style='color:#2E7D5B'>Supported</b>"],
  ["H4, H5", "Search beats matched best-of-N; the gain holds under the BiLSTM and binding mode", "<b style='color:#C77D1A'>Pending: M4 analysis</b>"],
  ["H6, H7", "2a raises rhyme; 2c adds strict validity", "<b style='color:#C77D1A'>Pending: M5</b>"],
  ["H8", "Quality (judge, diversity, copying) within bounds", "<b style='color:#C77D1A'>Pending: M6</b>"]], ["9%", "67%", "24%"])}
<div class="two"><div>
<h3>Limitations</h3>
<ul><li>No expert sign-off of the rule tables (M2); absolute strict rates are lower bounds.</li><li>Corpus noise (typing errors, wrong labels); the margin rule can reject a correct line on bare text.</li><li>M0 rhyme figures are a heuristic, not the verifier.</li><li>The E1 and E3 meter gap is unexplained.</li><li>The verifier's rule tables and the sweep settings are this project's design; the ideas behind them (best-of-N, step-level verification, rejection-sampling fine-tuning) are established.</li></ul>
</div><div>
<h3>Next steps</h3>
<ul><li>Analyse M4: search against matched best-of-N, with intervals.</li><li>Finish 2a training; test generation and report; then decide on 2b and 2c.</li><li>Recruit a prosodist for M2.</li><li>M6: judge dry run, then the paid run; human study.</li><li>Write up the reproduction note, the validity audit and the improvements.</li></ul>
</div></div>
<h3>Where the material is</h3>
<p class="small">Code and validation reports: <code>prosody-verifier/</code> on branch <code>dev</code> (README, <code>validation/M1_report.md</code> to <code>M6_report.md</code>, paper draft in <code>paper/</code>). Results on Google Drive: <code>MyDrive/shaer-prosody/</code> (m0, m3, m4, m5, m6 folders; <code>export/</code> folders hold every poem with its prompt and scores) and <code>MyDrive/shaer-repro-yehia/</code> (baseline runs). Numbers in this handout come from the project paper draft and the pre-registered reports; the "to insert" cells are to be filled from the M4 and M5 reports.</p>
""")
H.append("</body></html>")
OUT.write_text("".join(H), encoding="utf-8")
print("wrote", OUT)
