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
@page {{ size: A4; margin: 12mm 13mm 13mm 13mm; }}
* {{ box-sizing: border-box; }}
body {{ font-family: Carlito, 'DejaVu Sans', sans-serif; font-size: 9.7pt; line-height: 1.28; color: #1E2A32; }}
h1 {{ font-family: Caladea, 'DejaVu Serif', serif; font-size: 20pt; color: {INK}; margin: 0 0 2mm; }}
h2 {{ font-family: Caladea, 'DejaVu Serif', serif; font-size: 13.5pt; color: {INK}; margin: 4mm 0 1.5mm; border-bottom: 1.2px solid {TEAL}; padding-bottom: 0.7mm; }}
h3 {{ font-size: 10.5pt; color: {TEAL}; margin: 2.5mm 0 0.8mm; }}
p {{ margin: 0 0 1.8mm; }}
ul {{ margin: 0 0 1.8mm 4mm; padding-left: 3mm; }} li {{ margin-bottom: 0.7mm; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.7pt; margin: 1.2mm 0 2mm; }}
th {{ background: {TEAL}; color: white; text-align: left; padding: 1.2mm 1.8mm; font-weight: 700; }}
td {{ border-bottom: 0.5px solid #C9D6DB; padding: 0.8mm 1.6mm; vertical-align: top; }}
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
<p><b>Approach.</b> We reproduce the baseline (E0 to E3), build a rule-based <i>verifier</i> that can reject a line, explain why and point at the broken foot, re-score everything with it, and then use it in two ways: while the model writes (idea 1, M4) and to teach the model to follow a requested rhyme (idea 2, M5).</p>
{box_svg(["M0\nHeadroom audit", "M1\nProsody verifier", "M3\nStrict re-scoring", "M4\nGuided decoding", "M5\nSelf-training (2a)"], h=58, colors=[GREEN, GREEN, GREEN, GREEN, TEAL])}
<p class="small"><span class="tag done">finished</span> M0, M1, M3, M4 &nbsp; <span class="tag impl">partial</span> M5 (variant 2a, trained to about 47%)</p>
{table([["Step", "Question", "Status", "Headline"],
  ["Baseline", "Can Shaer be reproduced?", "Done", "E0 and E2 reproduce; E1 and E3 reach 80.2% and 78.6% base-meter accuracy vs 95.2%"],
  ["M0", "Where do the released poems fail?", "Done", "Length (15.4% of E0 too long), rhyme (about 43% keep one letter vs 94.7% human)"],
  ["M1", "Can meter and rhyme be verified by rules?", "Done", "87.9% of human test hemistichs accepted; 71.5% of broken copies rejected; 100% of planted rhyme breaks flagged"],
    ["M3", "How valid are the poems under strict rules?", "Done", "9.0% of released poems strictly valid vs 54.9% of human poems; E1 5.2%, E3 5.3%"],
  ["M4", "Does checking each half-line beat best-of-N?", "Done", "Search 67.3% strictly valid vs best-of-4 16.2% (test, 3,481 prompts), with half the tokens: +51.2 points [49.3, 53.0]"],
  ["M5", "Does training on the rhyme letter and clean data help?", "Partial", "2a at step 2000 (47%): requested rhyme letter followed 80.4% vs 35.9% (E3); rhyme pass +5.9 points; strict validity unchanged; diversity lower"]], ["9%", "31%", "12%", "48%"])}
<h2>2. Background: Arabic poetry and prosody</h2>
<p>Arabic prosody (<i>ʿilm al-ʿarūḍ</i>) describes a line as a sequence of <b>moving</b> letters (<i>mutaḥarrik</i>, carrying a short vowel, written 1) and <b>resting</b> letters (<i>sākin</i>, no vowel, written 0). It works on the <i>pronounced</i> text: the article before a sun letter disappears, a doubled letter (shadda) counts twice and nunation adds a final n.</p>
<p><b>What prosody is and how a poet uses it.</b> Prosody is the study of the rhythm of verse; in Arabic it is <i>ʿilm al-ʿarūḍ</i>, systematised in the 8th century by al-Khalīl ibn Aḥmad al-Farāhīdī (fifteen meters; a sixteenth was added by his student al-Akhfash). A poet (1) chooses a meter and a form, (2) composes words whose pattern of moving and resting letters fits the feet, (3) <b>scans</b> the line (<i>taqṭīʿ</i>: write what is pronounced, mark each letter 1 or 0, cut the pattern into feet, compare with the meter), (4) fixes what breaks (a word, a vowel, a permitted change), and (5) keeps the rhyme letter and its vowel the same in every bayt. Example, a complete bayt from the human poems of the test split (prompt 000022), al-Ṭawīl, scanned by our verifier:</p>
<table><tr><th style="width:9%">Half</th><th style="width:32%">Text</th><th>Pattern and feet (read from the right: the first foot is the rightmost)</th></tr>
<tr><td>ṣadr</td><td class="ar">وَلاحَت لَنا أَبياتُ آلِ مُحَرِّقٍ</td><td><code>11010 | 1101010 | 1101 | 110110</code> &nbsp; faʿūlun | mafāʿīlun | faʿūlu (qabḍ) | mafāʿilun (qabḍ)</td></tr>
<tr><td>ʿajuz</td><td class="ar">بِها اللُؤمُ ثاوٍ لا يَروحُ وَلا يَغدو</td><td><code>11010 | 110110 | 1101 | 1101010</code> &nbsp; faʿūlun | mafāʿilun (qabḍ) | faʿūlu (qabḍ) | mafāʿīlun</td></tr></table>
<p class="small">1 = moving letter, 0 = resting letter. Qabḍ (a permitted zihāf) shortens a foot; the last foot of the ṣadr is the ʿarūḍ, that of the ʿajuz the ḍarb. Both bayts of the poem end in the rhyme letter د (rawī).</p>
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
<p><b>Data.</b> The corpus behind Shaer is <b>116,032 classical Arabic poems</b> from the Ashaar collection, each with at most 20 bayts and a <b>topic description written by a language model</b>. It is split about 94/3/3 into 109,070 training poems and 3,481 evaluation and 3,481 test poems, stratified by meter, form and length, so the test set has the make-up of the training set. Each prompt states the base meter, the form, the number of hemistichs and the topic. The poems are classical metrical verse (bayts of two hemistichs with one rhyme letter) in 13 base meters and four forms. The meter and form labels were scraped, so some are wrong; the texts carry few vowel marks (mean diacritic coverage 0.30 in the test poems).</p>
{table([["Property", "Share of the training poems (the test split has the same make-up)"],
  ["Meters (%)", "Ṭawīl 24.2 · Kāmil 18.7 · Basīṭ 15.2 · Wāfir 9.8 · Khafīf 8.5 · Sarīʿ 6.2 · Mutaqārib 4.5 · Ramal 4.0 · Rajaz 4.0 · Munsariḥ 2.4 · Mujtath 1.8 · Hazaj 0.5 · Madīd 0.5"],
  ["Forms (%)", "complete (tamm) 95.6 · majzūʾ 3.6 · mukhallaʿ 0.6 · aḥadhdh 0.3"],
  ["Length (bayts)", "1-3: 47.9% (the commonest length is 2 bayts, 29%) · 4-6: 23.2% · 7-10: 13.6% · 11-20: 15.4%"]], ["16%", "84%"])}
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
<p><b>E0 and E2 reproduce</b> (E0 gives every published number exactly; E2 is within 0.4 points on base-meter accuracy). <b>E1 and E3 do not reproduce the meter numbers</b>: about 15 points lower, although their length metrics match. E1 and E3 agree with each other, so the cause is likely in the generation pipeline rather than the weights. Three candidates, not separated within our budget: (i) precision (the adapter was trained on a 4-bit base but generation used bf16), (ii) the inference engine and sampling details, (iii) the checkpoint behind the released poems. One detail: the published 95.17% is reproduced only by the prediction for the <i>first</i> bayt; a majority vote over all bayts gives 98.76%.</p><div class="pend"><b>Data note (E2).</b> E2 (the untuned base model) is taken from the 18 November baseline summary, which matches the paper (26.86% base-meter accuracy, conformity 0.1435, exact length 42.32%). The M0 report on Drive has a different E2 column (exact length 12.21%, system named <code>e2_allam_base</code>); it is not used here, so the E2 column of the M0 table shows only the figures the baseline summary has.</div>
<div class="two"><div>
{lines("Evaluation loss of E3 by step", [0, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 2800, 3000, 3200, 3400, 3600, 3800, 4000, 4200],
       [("eval loss", [3.0589, 2.4563, 2.4188, 2.4046, 2.3999, 2.3849, 2.3912, 2.4038, 2.3752, 2.3758, 2.3432, 2.3269, 2.3205, 2.3685, 2.3812, 2.3802, 2.3807, 2.4032, 2.4098, 2.4212, 2.4386, 2.4395])], 2.2, 3.1, [TEAL], labels_every=5)}
</div><div>
<p>Our best evaluation loss is <b>2.3205 at step 2,400</b> (paper: 2.2074 at step 3,000); test loss 2.3147 (paper 2.1932); initial evaluation loss 3.079; 4,236 steps took 30,704 s of training time (about 8.5 h) spread over several Colab sessions. Our training ran across several Colab sessions with resumption, which changes the data order and can change the optimiser state, and the paper reports no variance across seeds, so we cannot say whether this gap is unusual. We therefore treat E0 as the main sample and E1 and E3 as additional samples.</p>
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
<h3>M0 results (from the M0 report on Drive)</h3>
<div class="two"><div>
{bars("Poems keeping one rhyme letter (heuristic, %)", ["Human", "E0", "E1", "E3"], [94.73, 43.81, 42.0, 42.59], vmax=100, w=330, h=140)}
</div><div>
<p class="small">Rhyme figures are written-form heuristics, not the verifier. E2 has no rhyme figure in the baseline summary.</p>
</div></div>
{table([["% of poems", "Human", "E0", "E1", "E3", "E2"],
  ["Exact length", "100", "83.4", "82.07", "85.29", "42.32"], ["Too short", "0", "1.24", "0.92", "3.3", "-"], ["Too long", "0", "15.37", "17.01", "11.4", "-"],
  ["Odd final hemistich", "0", "2.36", "2.7", "2.84", "-"], ["Meter conformity (BiLSTM, mean)", "0.9482", "0.9064", "0.6613", "0.6324", "0.1435"],
  ["Bayts on target (BiLSTM)", "97.3", "95.37", "82.07", "79.6", "-"], ["Every bayt on target", "94.34", "84.29", "52.4", "48.75", "-"],
  ["More than one meter across bayts", "3.94", "15.51", "45.25", "48.66", "-"], ["One rawī (heuristic)", "94.73", "43.81", "42.0", "42.59", "-"],
  ["One rawī vowel (heuristic)", "97.21", "69.92", "68.33", "70.95", "-"], ["Opening bayt rhymes (taṣrīʿ)", "36.83", "20.68", "21.55", "20.11", "-"],
  ["Diacritic coverage (mean)", "0.2979", "0.4208", "0.4203", "0.4108", "-"], ["Strict form, heuristic", "90.06", "40.42", "26.17", "25.45", "-"]], ["34%", "11%", "11%", "11%", "11%", "11%"])}
<p><b>Conclusion:</b> three problems (length, rhyme, diacritics). E0, E1 and E3 break the length in 15 to 19% of poems (too long), keep one rhyme letter in only about 43% (human 94.7%), and the generated poems carry more vowel marks than the human ones. The BiLSTM puts every bayt on target in 84% of E0 poems but only about half of E1 and E3. Rhyme is the largest <i>unmeasured</i> weakness, and meter needs a real check, because the BiLSTM only returns the closest class. That is M1.</p>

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
<p><b>Results (M1 report on Drive: 1,000 eval and 1,000 test poems; margin 1.5).</b> Test split: <b>87.94%</b> of human hemistichs accepted in their labelled meter and form (eval: 86.72%); <b>71.49%</b> of broken copies rejected (eval 72.09%; word added 99.67%, swapped 80.04%, dropped 74.61%, letter dropped 24.08%: dropping a letter often drops a long vowel that zihāf licenses, so that row understates sensitivity); <b>100%</b> of planted rhyme breaks flagged; <b>92.57%</b> of human poems pass the rhyme check (eval 90.59%); 52.5% of human poems have every bayt accepted. On average 0.33 other meters also accept a hemistich. The curve above is from the full test split of the repository validation (3,481 poems, 38,412 hemistichs). <b>Caveats:</b> corpus labels are scraped and texts have typing errors, so acceptance on human poems is a lower bound; on bare text the margin rule can reject a metrical line when a more common reading of one word scans in another meter.</p>
<h3>Verifier against the BiLSTM (M1 report, bayts of released E0 poems and of human poems)</h3>
{table([["Poems", "Bayts", "BiLSTM", "Verifier (any form)", "κ", "BiLSTM-accepted, no reading in the meter"],
  ["E0, written vowels binding", "5,601", "95.55%", "42.53%", "0.054", "47.38%"], ["E0, vowels ignored (bare)", "5,601", "95.55%", "55.65%", "0.082", "24.29%"],
  ["Human, binding", "5,408", "96.73%", "84.36%", "0.170", "8.43%"], ["Human, bare", "5,408", "96.73%", "85.19%", "0.185", "4.26%"]], ["25%", "9%", "11%", "18%", "8%", "29%"])}
<p>Why the verifier rejects bayts the BiLSTM accepts (E0, 2,990 bayts, binding): a hemistich with no reading in any meter (ʿajuz 38.5%, ṣadr 31.4%); scans only in another meter or form (ʿajuz 19.2%, ṣadr 13.2%); in the meter, but another meter is far more natural (about 5%); the ʿarūḍ and ḍarb are not a permitted pair (1.6%).</p>

<h2>6. M3: strict re-scoring of the baselines</h2>
<p>Every system (human poems, E0 to E3) and two controls are scored with the verifier. A poem is <b>strictly valid</b> if: every bayt is in the requested meter and form, the ḍarb (and ʿarūḍ) form is kept, the rhyme check passes, the length is exact and there is no odd hemistich. Two reading modes: <b>letters</b> (written vowels ignored, the conservative verdict) and <b>binding</b> (written vowels count). Margins 1.0, 1.5 (default), 3.0 and none are reported, with 95% bootstrap intervals over prompts and paired differences. <b>Controls</b> (from human poems): each poem judged against a wrong meter; and poems whose halves come from two poems with different rhymes. <b>Integrity checks</b> that must all be 0: line counts, BiLSTM alignment, margin recomputation, exact length.</p>
""")

# ------------------------------------------------------------------ page 6: M3 results
H.append(f"""
<h3>M3 results (letters mode, margin 1.5, 3,481 poems)</h3>
{table([["System", "BiLSTM bayts %", "Verifier bayts %", "No reading %", "Meter valid %", "Rhyme valid %", "Exact length %", "Strictly valid % [95% CI]", "Binding strict %"],
  ["Human", "97.30", "82.09", "5.18", "57.08", "93.13", "100.00", "54.93 [53.3, 56.5]", "52.48"],
  ["E0 released", "95.37", "53.78", "25.82", "15.51", "38.18", "83.40", "8.99 [8.0, 9.9]", "5.06"],
  ["E1 re-generated", "82.07", "44.20", "32.01", "8.91", "36.31", "82.07", "5.17 [4.4, 5.9]", "3.1"],
  ["E3 re-trained", "79.6", "41.9", "31.3", "8.9", "37.5", "85.3", "5.3 [4.5, 6.0]", "3.2"],
  ["Control: wrong meter", "-", "0.57", "83.57", "0.00", "93.13", "100.00", "0.00", "-"],
  ["Control: mixed rhyme", "-", "81.64", "5.43", "38.80", "0.27", "100.00", "0.00", "-"]], ["15%", "10%", "10%", "9%", "9%", "9%", "9%", "17%", "12%"])}
<p class="small">Source: m3_report.md on Drive (1,000 bootstrap resamples). The M3 report does not include E2 (the untuned base).</p>
<div class="two"><div>
{bars("Strictly valid poems (%)", ["Human", "E0", "E1", "E3"], [54.93, 8.99, 5.17, 5.3], vmax=100, w=240, h=140)}
</div><div>
{lines("Strictly valid by requested length (%)", ["1-3", "4-6", "7-10", "11-20"],
       [("Human", [70.5, 50.19, 41.44, 25.42]), ("E0", [17.51, 2.24, 0.63, 0.0]), ("E1", [10.13, 1.24, 0.21, 0.0]), ("E3", [10.19, 1.61, 0.0, 0.0])], 0, 80, [MUTED, TEAL, GOLD, RED], w=330, h=140)}
</div></div>
<ul>
<li><b>The classifier hides the gap.</b> The BiLSTM accepts 95.4% of E0 bayts (human 97.3%); the verifier 53.8% (human 82.1%). The gap is 41.6 points for Shaer against 15.2 for human poems. Among poems that pass the paper's base criterion only 12.2% are strictly valid.</li>
<li><b>Strict validity.</b> 8.99% of E0 poems against 54.93% of human poems; paired difference -45.9 points [-47.7, -44.2]; McNemar χ² = 1,473.7, p &lt; 0.001. Our own generation is lower still: E1 5.17% (-49.8 [-51.4, -48.2]) and E3 5.3% (-49.7 [-51.3, -48.0]); E1 and E3 are almost identical on every verifier measure. Margin sensitivity (E0): 8.4% at margin 1.0, 9.0% at 1.5, 11.9% at 3.0, 13.6% with no margin; human 51.0 to 69.7%.</li>
<li><b>Rhyme is the largest single weakness:</b> 38.2% of E0 poems pass (E1 36.3%, E3 37.5%) vs 93.1% of human poems. Most common rhyme issues in E0: wrong rawī 52.1%, ridf inconsistency 29.9%, ta\u02bcs\u012bs 13.0%; length errors 16.6%, ḍarb form changes 8.1%.</li>
<li><b>No reading at all.</b> 25.8% of E0 bayts (E1 32.0%, E3 31.3%) have a hemistich with no reading in the requested meter, against 5.2% of human bayts; with the written vowels counted (binding) it is 50.1% (E1 57.0%, E3 58.5%): the vowels the model writes often contradict the meter.</li>
<li><b>Length.</b> E0 falls from 17.5% (1 to 3 bayts) to 0% (11 to 20); human poems keep 25.4%.</li>
<li><b>Controls.</b> Judged against a wrong meter, 0.00% of human poems pass the meter check; with mixed rhymes 0.27% pass the rhyme check. The verifier can say no.</li>
<li><b>By meter.</b> E0 strict validity is highest for al-Ṭawīl (14.6%) and al-Kāmil (7.4%); several meters are near zero (al-Madīd 0%, al-Ramal 2.2%); human poems range from 25% (al-Ramal) to 66% (al-Ṭawīl). <b>Integrity checks</b> are all 0 for every system and mode.</li>
</ul>
<h3>M3 detail: margin sensitivity, rhyme faults and meters (m3_report.md)</h3>
<div class="two"><div>
{table([["Strict / on meter %", "1.0", "1.5", "3.0", "none"],
  ["Human", "51.0/80.1", "54.9/82.1", "66.0/87.0", "69.7/88.9"], ["E0", "8.4/51.7", "9.0/53.8", "11.9/61.3", "13.6/65.5"],
  ["E1", "4.9/42.3", "5.2/44.2", "6.9/51.3", "8.9/56.1"], ["E3", "4.6/39.6", "5.3/41.9", "7.8/49.8", "9.6/55.0"],
  ["Wrong-meter control", "0.0/0.5", "0.0/0.6", "0.5/2.0", "1.7/6.1"]], ["28%", "18%", "18%", "18%", "18%"])}
<p class="small">Margin sensitivity (letters). Even with no margin E0 reaches only 13.6% strictly valid (human 69.7%): the margin is not what fails the generated poems.</p>
</div><div>
{table([["% of poems with the fault", "Human", "E0", "E1", "E3"],
  ["Wrong rhyme letter (rawī)", "3.5", "52.1", "54.0", "53.3"], ["Ridf inconsistent", "3.3", "29.9", "34.8", "31.7"], ["Taʾsīs inconsistent", "2.6", "13.0", "13.2", "13.7"],
  ["Iṣrāf (vowel change)", "0.7", "8.7", "7.9", "7.4"], ["Īṭāʾ (repeated rhyme word)", "4.2", "7.7", "7.4", "8.2"], ["Ḍarb form changes", "1.4", "8.1", "8.9", "8.9"],
  ["Wrong length", "0", "16.6", "17.9", "14.7"]], ["40%", "15%", "15%", "15%", "15%"])}
</div></div>
{table([["Strictly valid %, letters", "Ṭawīl", "Kāmil", "Basīṭ", "Wāfir", "Khafīf", "Sarīʿ", "Mutaqārib", "Ramal", "Rajaz"],
  ["Poems in the test split", "841", "649", "529", "340", "295", "216", "156", "138", "137"],
  ["Human", "65.6", "59.5", "61.3", "60.9", "50.9", "39.4", "34.0", "25.4", "27.0"], ["E0 released", "14.6", "7.4", "9.1", "9.4", "7.8", "5.1", "7.7", "2.2", "5.8"],
  ["E1 adapter", "9.3", "3.2", "6.6", "5.0", "4.8", "1.9", "1.9", "1.5", "2.2"], ["E3 re-trained", "9.3", "4.0", "6.4", "4.7", "2.7", "2.3", "5.1", "1.5", "2.2"]], ["22%", "8.5%", "8.5%", "8.5%", "8.5%", "8.5%", "8.5%", "9.5%", "8.5%", "8.5%"])}
<p class="small">Smaller meters (al-Mujtath 61 poems, al-Munsariḥ 84, al-Hazaj 18, al-Madīd 17) have very few poems, so their rates are noisy; three meters (al-Muḍāriʿ, al-Muqtaḍab, al-Mutadārik) occur only in the controls.</p>
<h2>7. M4: verifier-guided decoding against best-of-N, at equal compute</h2>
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
<h3>M4 results on the test split (m4_report.md on Drive: 3,481 prompts, letters mode, margin 1.5, 95% intervals)</h3>
<div class="two"><div>
{bars("Strictly valid poems, test split (%)", ["I0", "Best-of-2", "Best-of-4", "Search k1 R8"], [5.6, 10.0, 16.2, 67.3], vmax=80, w=330, h=140)}
</div><div>
{table([["Test", "I0", "Best-of-2", "Best-of-4", "Search"],
  ["Tokens per prompt", "162", "324", "646", "325"], ["GPU s per prompt", "2.26", "4.53", "9.08", "11.87"],
  ["Exact length %", "81.5", "86.0", "88.5", "100"], ["Meter valid %", "9.1", "14.9", "21.8", "80.8"], ["Rhyme valid %", "36.9", "47.1", "56.9", "81.6"],
  ["BiLSTM bayts %", "81.8", "84.8", "87.4", "94.1"], ["Strict, no margin %", "9.5", "14.7", "22.1", "74.0"], ["Strict, binding %", "2.9", "5.1", "8.2", "19.3"]], ["34%", "13%", "17%", "18%", "18%"])}
</div></div>
<ul>
<li><b>Search against matched best-of-N.</b> The pre-registered rule chose the search run k = 1, R = 8. Against best-of-4 (which used 1.99 times the tokens) it is <b>+51.2 points</b> strictly valid [49.3, 53.0], meter +59.0, rhyme +24.6, BiLSTM bayts +6.7; McNemar 1,867 poems only the search gets right vs 86 only best-of-4 (p &lt; 1e-300). Against best-of-2 (budget ratio 0.997): +57.3 points [55.6, 59.0]. Against the single sample: +61.8 points [60.0, 63.4].</li>
<li><b>By length (strictly valid, 1-3 / 4-6 / 7-10 / 11-20 bayts).</b> I0: 10.6 / 1.7 / 0.6 / 0.0%; best-of-4: 30.2 / 6.0 / 2.1 / 0.2%; search: 70.0 / 63.5 / 65.8 / 66.2%. The search does not collapse for long poems.</li>
<li><b>Cost.</b> The search generates half the tokens of best-of-4 but needs more GPU time (11.9 s vs 9.1 s per prompt) because it re-encodes the context for every hemistich (3,588 context tokens per prompt vs 731); prefix caching would remove most of this. 59.6% of first candidates pass; 93.5% of hemistichs end with a passing candidate; 34.4% of the search poems contain a hemistich where no candidate passed (those are not valid).</li>
<li><b>Quality and copying.</b> Distinct-2 82.4 (I0 82.6, best-of-4 82.4); repeated hemistichs 0.80% (I0 1.03%); copied from the training poems 0.12% for all. Integrity checks are all 0.</li>
</ul>
<h3>Development sweep (400 eval prompts), and predictions against measurements</h3>
{table([["Run", "Gen. tokens", "Strict %", "Rhyme %", "Predicted", "Result"],
  ["I0 (1 of 16 samples)", "157", "5.5 [3.5, 8.0]", "38.8", "5 to 14%", "held"], ["Best-of-2 / 4", "308 / 614", "11.0 / 16.0", "51.8 / 60.5", "11-17 / 15-28%", "held (edge)"],
  ["Best-of-8 / 16", "1,225 / 2,457", "25.5 / 36.8", "65.2 / 70.0", "18-40 / 20-51%", "held"],
  ["Search k1 R4 / k4 R1", "271 / 586", "45.0 / 41.2", "73.0 / 69.0", "25 to 75%", "held"],
  ["Search k1 R8 (chosen)", "318", "66.5 [62.0, 71.2]", "80.8", "50 to 96%", "held"], ["Search k4 R2 / k8 R1", "656 / 1,196", "68.0 / 68.2", "81.8 / 83.5", "50 to 96%", "held"],
  ["Search k4 R2, checked in binding mode", "673", "letters 41.0; binding 50.5", "78.5", "binding above the letters runs", "held"],
  ["BiLSTM bayts, search runs", "-", "91.8 to 94.7", "-", "96 to 99%", "below"]], ["24%", "13%", "19%", "11%", "19%", "14%"])}
<p><b>Reading.</b> All search runs with eight tries per hemistich reach 66 to 68%, whichever way the tries are split (rounds or candidates), at very different budgets (318 to 1,196 tokens), so sequential rounds with one candidate are the cheapest way. The binding-mode run trades letters validity (41.0%) for binding validity (50.5%, against 22.5% for the same settings checked in letters mode): the checking mode is what is optimised. <b>H4 and H5 are supported</b>: the gain holds under the paper's BiLSTM metric, with no margin (74.0% vs 22.1%) and in binding mode (19.3% vs 8.2%). The BiLSTM bayts of the search runs are below the predicted 96 to 99%.</p>
<div class="pend"><span class="tag impl">status</span> M4 is complete (development sweep and test). Cost on an A100: sample run about 2 h; test runs about 1.5 h per sample; an L4 is 3 to 5 times slower.</div>
""")

# ------------------------------------------------------------------ page 8: M5, M6
H.append(f"""
<h2>8. M5: teaching the model to follow a rhyme (idea 2)</h2>
<p>The released model is never told which rhyme to keep, and rhyme is where it fails most (38% of its test poems pass the rhyme check; 93% of human poems). M5 trains a new adapter with the baseline's recipe unchanged, so only the data changes. The first variant, 2a, is trained and evaluated (partly); a later variant, 2c, is described but not run.</p>
{table([["Variant", "Data", "Starts from"],
  ["2a", "The Shaer SFT corpus; every prompt gets the line <span class='ar'>حرف الروي: ر</span> (the verifier's rawī of its own poem) before the topic line", "fresh LoRA, like E3"],
  ["2c (planned, not run)", "Poems the 2a model writes with M4's hemistich search for 4,000 seeded train prompts, kept by a quality gate, mixed 1:1 with original rows; one epoch", "the 2a best checkpoint"]], ["12%", "68%", "20%"])}
{box_svg(["Relabel corpus\nwith the verifier", "Build training set\n(hashed folder)", "QLoRA training\nverified checkpoints", "One sample per\ntest prompt", "Strict re-scoring\nand report"], h=54, colors=[TEAL, TEAL, TEAL, TEAL, GREEN])}
<div class="two"><div>
<h3>Planned 2c quality gate: keep a poem only if</h3>
<ul><li>the search finished without a forced hemistich;</li><li>exact requested length;</li><li>strictly valid (letters, margin 1.5);</li><li>the requested rawī;</li><li>no repeated hemistich;</li><li>no hemistich copied from training poems;</li><li>at least 3 words per hemistich.</li></ul>
</div><div>
<h3>Training recipe (baseline's, unchanged)</h3>
<ul><li>Yehia-7B-preview, 4-bit NF4 + LoRA r=64, alpha 128, rsLoRA, dropout 0.05, all linear layers</li><li>paged 8-bit AdamW, 8e-5, cosine, 3% warm-up, clip 1.0, bf16</li><li>1 sequence x 16 accumulation, packed to 1,024 tokens; loss on the poem tokens only; 2 epochs (2c: 1)</li><li>Evaluation every 200 steps; the lowest eval loss defines the best checkpoint</li></ul>
</div></div>
<p><b>Checkpointing.</b> Written to the VM's disk, uploaded to Google Drive through the Drive API and verified by MD5; a resume checkpoint every 10 minutes and every 200 steps; only the latest and the best are kept; a stopped or crashed run writes a partial <code>run_summary.json</code>, so generation can use the best (else the most recent) checkpoint of an unfinished run, stored under a separate system name.</p>
<p><b>Evaluation.</b> One ordinary sample per test prompt (no search, no selection), paired against E3 (the same recipe without the rhyme field), scored as in M3. <b>Decision rule (fixed in advance):</b> go on to 2c only if 2a's strict validity or rhyme pass rate beats the baseline with a 95% interval above 0 and quality is not worse (distinct-2 within 3 points, repeated hemistichs at most 1 point higher, copied lines at most twice the baseline's).</p>
<h3>Training of 2a so far (metrics.jsonl and run summaries on Drive)</h3>
<div class="two"><div>
{lines("Variant 2a: loss by step", ['200', '400', '600', '800', '1000', '1200', '1400', '1600', '1800', '2000', '2200', '2400', '2600', '2800', '3000'],
       [("training loss", [2.468, 2.266, 2.159, 2.03, 1.964, 1.904, 1.826, 1.786, 1.702, 1.617, 1.566, 1.513, 1.466, 1.396, 1.359]), ("evaluation loss", [2.4532, 2.4107, 2.3858, 2.3749, 2.3805, 2.3622, 2.3527, 2.3435, 2.3501, 2.334, 2.3423, 2.3349, 2.3234, 2.2955, 2.3006])], 1.2, 2.6, [GOLD, TEAL], w=330, h=150, labels_every=2)}
</div><div>
{table([["Item", "Variant 2a"],
  ["Recipe", "QLoRA r=64, LR 8e-5 cosine, 16 sequences per step, 2 epochs = 4,328 steps (34,631 packed sequences of 1,024 tokens per epoch)"],
  ["Stopped at 47%", "step 2,046; best eval loss 2.3340 at step 2000 (the tested checkpoint)"],
  ["Latest", "step 3,184 (73.6%); best eval loss 2.2955 at step 2800"],
  ["Eval loss", "3.057 at step 0, 2.453 at step 200, 2.334 at step 2000 (E3 best: 2.3205)"],
  ["Probe, 26 prompts", "BiLSTM meter score 0.41 to 0.63, count adherence 0.95 to 1.0 (steps 2200 to 3000); too small to read much from"],
  ["Pace", "about 26.5 s per step; one evaluation about 21 min every 200 steps; 7 sessions"]], ["26%", "74%"])}
</div></div>
<h3>M5 results so far (m5_report.md on Drive): 2a at step 2000 (about 47% of training), 3,481 test prompts, one sample each</h3>
<div class="two"><div>
{bars("Rawī as requested (%)", ["E1", "E3", "2a (s2000)"], [37.2, 35.9, 80.4], vmax=100, w=240, h=140)}
</div><div>
{table([["System", "Strict %", "Rhyme %", "Rawī %", "Meter %", "BiLSTM %"],
  ["E1 released", "5.2", "36.3", "37.2", "8.9", "82.1"], ["E3 re-trained", "5.3", "37.5", "35.9", "8.9", "79.6"], ["2a, step 2000", "5.6", "43.4", "80.4", "7.8", "78.1"]], ["28%", "13%", "13%", "13%", "13%", "20%"])}
<p class="small">Rawī %: poems that use the requested rhyme letter.</p>
</div></div>
{table([["2a minus E3 (points)", "Predicted", "Measured [95% CI]", "Verdict"],
  ["Rawī as requested", "+45 to +80", "+44.5 [42.5, 46.3]", "at the lower edge"], ["Rhyme check passes", "+5 to +25", "+5.9 [4.0, 7.8]", "held"],
  ["Strictly valid", "+1 to +8", "+0.3 [-0.6, 1.2]", "not significant"], ["Bayts on meter / meter", "within 3 points", "meter -1.1 [-2.3, 0.2]", "held"],
  ["BiLSTM bayts", "within 1.5 points", "-1.5 [-2.8, -0.3]", "edge"], ["Distinct-2 (decision rule: within 3 points)", "within 3 points", "76.8 vs 82.1 (-5.3)", "missed"],
  ["Repeated hemistichs (rule: at most +1 point)", "-", "3.28% vs 1.53% (+1.75)", "missed"], ["Copied from train (rule: at most twice E3's)", "-", "0.11% vs 0.08%", "held"]], ["31%", "17%", "30%", "22%"])}
<ul>
<li><b>The rhyme-letter control works.</b> Naming the rawī moves the share of poems with the requested letter from 35.9% (E3) to 80.4%. The rhyme check rises by 5.9 points, less than the letter itself, because the vowel, ridf and taʾsīs checks still apply. By length, the rhyme pass rate rises from 54.6 to 63.4% (1-3 bayts) and from 16.3 to 23.5% (7-10 bayts), with no gain at 11-20 bayts (9.4 to 8.4%).</li>
<li><b>Validity does not move</b> (5.6% vs 5.3%), as expected: 2a does not target meter or length. E1 and E3 are again indistinguishable (strict -0.1 [-1.0, 0.8], McNemar p = 0.9).</li>
<li><b>The cost is diversity.</b> Distinct-2 falls and repeated hemistichs double. By the decision rule fixed in advance (quality within 3 points of distinct-2 and at most 1 point more repeated hemistichs) this partial 2a would <b>not</b> go on to 2c; the run is unfinished (the tested checkpoint is step 2000 of 4,328, 46%, with the learning rate still at about 57% of its peak), so this is a partial result. Three test prompts have no rawī label.</li>
</ul>
<div class="pend"><span class="tag impl">status</span> 2a is partial (tested at step 2000 of 4,328; training stopped at step 2,046, later resumed to step 3,184); the finished 2a and 2c are pending. Cost (A100): 12 to 20 h per training run, a test generation about 1.5 h; an L4 is several times slower.</div>

<h2>9. Engineering: making long Colab runs safe</h2>
<p>Several steps take many hours on Colab, where a disconnection loses work and Drive's mount uploads lazily. Measures added after real losses of work:</p>
{box_svg(["VM disk\nwhere work happens", "Background uploader\nDrive API", "Verify\nMD5 + size", "Google Drive\nlatest + best only"], h=54, colors=[TEAL, TEAL, GREEN, INK])}
<ul>
<li><b>Saving.</b> Checkpoints and results are written to the VM's disk and uploaded through the Drive API with each file verified; a checkpoint is uploaded as <code>checkpoint-N.uploading</code> and renamed only after every file verifies; old copies go to the Trash only after the new one is verified; only complete JSONL lines are uploaded; Drive's request quota is waited out with backoff.</li>
<li><b>Resuming.</b> Only the newest <i>complete</i> checkpoint is used; a new session restores from Drive first; a silent fresh start is refused when steps were trained but no complete checkpoint exists; generation, labelling and scoring continue after the rows already saved.</li>
<li><b>Stopping.</b> A stop uploads the newest checkpoint or results first, flushes Drive, stops the child process and halts Run all; a release step ends the Colab session only after everything is on Drive.</li>
<li><b>Recovering.</b> A stall watcher stops a step that is silent and idle; hung steps restart automatically and crashed runs restart from the last checkpoint or saved poems; out-of-memory fallbacks; version checks, a hardware report at each start, and a self-check that must pass before the search runs.</li>
</ul>
<h2>10. Summary: what the results show</h2>
{table([["", "Claim", "Status"],
  ["R1, R2", "E0 and E2 reproduce the published numbers", "<b style='color:#2E7D5B'>Reproduced</b>"],
  ["R3, R4", "E1 and E3 do not reproduce the meter numbers (80.2% and 78.6% vs 95.2%); length metrics match", "<b style='color:#B5483C'>Not reproduced</b>"],
  ["H1", "The verifier-classifier gap is 41.6 points for Shaer vs 15.2 for human poems; 25.8% vs 5.2% of bayts have no reading", "<b style='color:#2E7D5B'>Supported</b>"],
  ["H2", "9.0% of released poems are strictly valid vs 54.9% of human poems; McNemar p &lt; 0.001", "<b style='color:#2E7D5B'>Supported</b>"],
  ["H3", "Validity falls with requested length, much faster for generated poems", "<b style='color:#2E7D5B'>Supported</b>"],
  ["H4", "Search 67.3% vs best-of-4 16.2% strictly valid at half the tokens: +51.2 points [49.3, 53.0], McNemar 1,867 vs 86", "<b style='color:#2E7D5B'>Supported</b>"],
  ["H5", "Gain also under the BiLSTM (94.1 vs 87.4%), with no margin (74.0 vs 22.1%) and in binding mode (19.3 vs 8.2%)", "<b style='color:#2E7D5B'>Supported</b>"],
  ["H6", "2a raises rhyme: rawī followed 80.4 vs 35.9%, rhyme pass +5.9 points; quality bounds missed (2a at 47% of training)", "<b style='color:#C77D1A'>Partly supported (partial run)</b>"]], ["9%", "67%", "24%"])}
<div class="two"><div>
<h3>Limitations</h3>
<ul><li>The rule tables are not signed off by a prosodist; absolute strict rates are lower bounds.</li><li>Corpus noise (typing errors, wrong labels); the margin rule can reject a correct line on bare text.</li><li>M0 rhyme figures are a heuristic, not the verifier.</li><li>The E1 and E3 meter gap is unexplained; the M0 report has a different E2 file (the 18 November summary is used).</li><li>The verifier's rule tables and the sweep settings are this project's design; the ideas behind them (best-of-N, step-level verification, rejection-sampling fine-tuning) are established.</li></ul>
</div><div>
<h3>Next steps</h3>
<ul><li>Write up M4 (done: search against matched best-of-N, with intervals).</li><li>Finish 2a training (at 47%); regenerate, re-score and report its test poems; then decide on a variant such as 2c.</li><li>Write up the reproduction note, the validity audit and the improvements.</li></ul>
</div></div>
<h3>Where the material is</h3>
<p class="small">Code and validation reports: <code>prosody-verifier/</code> on branch <code>dev</code> (README, <code>validation/M1_report.md</code> to <code>M5_report.md</code>, paper draft in <code>paper/</code>). Results on Google Drive: <code>MyDrive/shaer-prosody/</code> (m0, m1, m3, m4, m5 folders; <code>export/</code> folders hold every poem with its prompt and scores) and <code>MyDrive/shaer-repro-yehia/</code> (baseline runs). Numbers in this handout come from the reports saved on Drive (baseline summaries, M0, M1, M3, M4, M5), the project paper draft and the pre-registered reports; reports read from Drive: m0, m1, m3, m4 (eval and test) and m5 (2a, partial).</p>
""")
H.append("</body></html>")
OUT.write_text("".join(H), encoding="utf-8")
print("wrote", OUT)
