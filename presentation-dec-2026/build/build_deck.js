// Builds presentation-dec-2026/Verifier_Guided_Arabic_Poetry.pptx
// Run:  NODE_PATH=<dir with pptxgenjs> node build_deck.js
const pptxgen = require("pptxgenjs");
const path = require("path");
const SKILL = process.env.PPTX_SKILL_DIR;
const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));

// ------------------------------------------------------------------ theme
const THEME = {
  name: "Ink and Gold",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1E2A32", lt1: "FFFFFF", dk2: "0F2A3D", lt2: "EAF2F4",
    accent1: "1F6F78", accent2: "D9A441", accent3: "B5483C", accent4: "2E7D5B", accent5: "C77D1A", accent6: "5B6B75",
    hlink: "1F6F78", folHlink: "5B6B75",
  },
};
const INK = "0F2A3D", TEAL = "1F6F78", GOLD = "D9A441", TINT = "EAF2F4", TEXT = "1E2A32", MUTED = "5B6B75";
const RED = "B5483C", GREEN = "2E7D5B", AMBER = "C77D1A", WHITE = "FFFFFF", LINE = "C9D6DB";
const HF = "Cambria", BF = "Calibri", AR = "Arial";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";           // 10 x 5.625 in
pres.theme = { headFontFace: HF, bodyFontFace: BF };
pres.title = "Verifier-guided Arabic poetry generation";
pres.author = "Research presentation, December 2026";

pres.defineSlideMaster({
  title: "CONTENT", background: { color: WHITE },
  objects: [
    { text: { text: "Verifier-guided Arabic poetry generation  |  December 2026", options: { x: 0.5, y: 5.28, w: 7, h: 0.25, fontFace: BF, fontSize: 10, color: MUTED, margin: 0 } } },
  ],
  slideNumber: { x: 9.1, y: 5.28, w: 0.4, h: 0.25, fontFace: BF, fontSize: 10, color: MUTED, align: "right" },
});
pres.defineSlideMaster({ title: "DARK", background: { color: INK } });

// ------------------------------------------------------------------ helpers
const SECTIONS = new Set();
function ensureSection(t) { if (t && !SECTIONS.has(t)) { SECTIONS.add(t); pres.addSection({ title: t }); } }
function content(title, notes, section) {
  ensureSection(section);
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { x: 0.5, y: 0.28, w: 9, h: 0.7, fontFace: HF, fontSize: 26, bold: true, color: INK, margin: 0, valign: "middle", isTextBox: true, objectName: "Title" });
  if (notes) s.addNotes(notes);
  return s;
}
function dark(notes, section) {
  ensureSection(section);
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: section });
  if (notes) s.addNotes(notes);
  return s;
}
function box(s, x, y, w, h, text, o = {}) {
  s.addShape(o.round ? pres.ShapeType.roundRect : pres.ShapeType.rect, {
    x, y, w, h, fill: { color: o.fill || TINT }, line: { color: o.line || o.fill || TINT, width: o.lw || 1 }, rectRadius: o.round ? 0.08 : undefined, objectName: o.name || "Box",
  });
  if (text !== undefined && text !== "") {
    s.addText(text, { x: x + 0.05, y, w: w - 0.1, h, fontFace: o.font || BF, fontSize: o.size || 13, bold: !!o.bold, color: o.color || TEXT, align: o.align || "center", valign: o.valign || "middle", margin: o.margin === undefined ? 2 : o.margin, isTextBox: true, rtlMode: !!o.rtl });
  }
}
function arrow(s, x1, y1, x2, y2, color) {
  const dx = x2 - x1, dy = y2 - y1;
  s.addShape(pres.ShapeType.line, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(dx), h: Math.abs(dy), flipH: dx < 0, flipV: dy < 0, line: { color: color || MUTED, width: 1.75, endArrowType: "triangle" }, objectName: "Arrow" });
}
function text(s, t, x, y, w, h, o = {}) {
  s.addText(t, { x, y, w, h, fontFace: o.font || BF, fontSize: o.size || 14, color: o.color || TEXT, bold: !!o.bold, italic: !!o.italic, align: o.align || "left", valign: o.valign || "top", margin: 0, isTextBox: true, paraSpaceAfter: o.gap === undefined ? 0 : o.gap, rtlMode: !!o.rtl, charSpacing: o.cs });
}
function bullets(s, items, x, y, w, h, o = {}) {
  const arr = items.map((it, i) => {
    const isArr = Array.isArray(it);
    return { text: isArr ? it : it, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1, fontSize: o.size || 14, color: o.color || TEXT } };
  });
  // flatten: allow [{text,options}] runs by passing objects
  const out = [];
  items.forEach((it, i) => {
    if (typeof it === "string") out.push({ text: it, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1, fontSize: o.size || 14, color: o.color || TEXT, paraSpaceAfter: o.gap === undefined ? 5 : o.gap } });
    else out.push({ text: it.text, options: Object.assign({ bullet: { indent: 14 }, breakLine: i < items.length - 1, fontSize: o.size || 14, color: o.color || TEXT, paraSpaceAfter: o.gap === undefined ? 5 : o.gap }, it.options || {}) });
  });
  s.addText(out, { x, y, w, h, fontFace: BF, valign: "top", margin: 0, isTextBox: true });
}
function pill(s, x, y, w, label, color) {
  box(s, x, y, w, 0.3, label, { fill: color, line: color, color: WHITE, size: 11, bold: true, round: true });
}
function statBoxFn(s, x, y, w, big, small, color) {
  box(s, x, y, w, 1.15, "", { fill: TINT, round: true });
  text(s, big, x + 0.1, y + 0.08, w - 0.2, 0.6, { size: 30, bold: true, color: color || TEAL, font: HF, align: "center" });
  text(s, small, x + 0.12, y + 0.7, w - 0.24, 0.42, { size: 11, color: MUTED, align: "center" });
}
function table(s, rows, x, y, w, colW, o = {}) {
  const body = rows.map((r, ri) => r.map((c, ci) => {
    const cell = typeof c === "object" && c !== null && c.text !== undefined ? c : { text: String(c) };
    const base = { fontFace: BF, fontSize: o.size || 12, color: ri === 0 ? WHITE : TEXT, bold: ri === 0, fill: { color: ri === 0 ? TEAL : (ri % 2 ? WHITE : TINT) }, align: ci === 0 ? "left" : (o.align || "center"), valign: "middle", margin: [2, 5, 2, 5] };
    return { text: cell.text, options: Object.assign(base, cell.options || {}) };
  }));
  s.addTable(body, { x, y, w, colW, rowH: o.rowH || 0.32, border: { type: "solid", color: LINE, pt: 0.75 }, autoPage: false });
}
const chartBase = () => ({ catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, catAxisLabelFontFace: BF, valAxisLabelFontFace: BF, valGridLine: { color: "DDE6EA", size: 0.5 }, catGridLine: { style: "none" }, dataLabelFontSize: 11, dataLabelFontFace: BF, dataLabelColor: TEXT, legendFontSize: 11, legendFontFace: BF, legendColor: MUTED, titleFontFace: BF, titleFontSize: 12, titleColor: MUTED });

let n = 0;

// ================================================================== 1 title
{
  const s = dark("Welcome. This talk covers a research line on top of Shaer, a model that writes classical Arabic poetry. I will first explain the poetry and prosody terms, then the baseline we reproduced, and then the techniques we built: M0 the audit, M1 the verifier, M3 strict re-scoring, M4 verifier-guided decoding and M5 self-training. M2 and M6 are pending work and are described at the end.", "Opening");
  s.addText("Verifier-guided Arabic poetry generation", { x: 0.6, y: 1.35, w: 8.8, h: 1.2, fontFace: HF, fontSize: 38, bold: true, color: WHITE, margin: 0, isTextBox: true, objectName: "Title" });
  s.addText("Auditing Shaer with a formal prosody verifier, and using it to improve generation", { x: 0.6, y: 2.65, w: 8.2, h: 0.8, fontFace: BF, fontSize: 18, color: "CADCE3", margin: 0, isTextBox: true });
  s.addText("Research presentation  |  December 2026", { x: 0.6, y: 4.55, w: 8, h: 0.4, fontFace: BF, fontSize: 14, color: GOLD, margin: 0, isTextBox: true });
  s.addText("قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", { x: 4.6, y: 3.65, w: 4.8, h: 0.6, fontFace: AR, fontSize: 20, color: GOLD, align: "right", margin: 0, isTextBox: true, rtlMode: true });
}

// ================================================================== 2 roadmap
{
  const s = content("The study in one picture", "The study is a chain of steps, M0 to M6. M0, M1, M3 are finished. M4 and M5 are implemented and their GPU runs have been executed or started; the analysis is still to be written up. M2 and M6 are pending: M2 needs a human expert, M6 needs the paid judge and human raters.", "Opening");
  const steps = [["M0", "Headroom audit", GREEN], ["M1", "Prosody verifier", GREEN], ["M2", "Expert gold set", AMBER], ["M3", "Strict re-scoring", GREEN], ["M4", "Verifier-guided decoding", TEAL], ["M5", "Self-training", TEAL], ["M6", "Quality study", AMBER]];
  const w = 1.15, gap = 0.158;
  steps.forEach((st, i) => {
    const x = 0.5 + i * (w + gap);
    box(s, x, 1.35, w, 1.55, "", { fill: TINT, round: true });
    box(s, x + 0.15, 1.5, w - 0.3, 0.42, st[0], { fill: st[2], line: st[2], color: WHITE, bold: true, size: 16, round: true });
    text(s, st[1], x + 0.1, 2.05, w - 0.2, 0.8, { size: 13, align: "center", bold: true });
    if (i < steps.length - 1) arrow(s, x + w, 2.1, x + w + gap, 2.1);
  });
  pill(s, 0.5, 3.2, 1.5, "Finished", GREEN); pill(s, 2.2, 3.2, 2.7, "Implemented, results being collected", TEAL); pill(s, 5.1, 3.2, 1.6, "Pending", AMBER);
  bullets(s, [
    "Baseline first: reproduce Shaer (E0 to E3) and check what its metric measures",
    "Idea 1: use the verifier while the model writes (M4)",
    "Idea 2: train the model on verifier-approved data (M5)",
  ], 0.5, 3.75, 9, 1.4, { size: 14 });
}

// ================================================================== 3 why hard
{
  const s = content("Why classical Arabic poetry is hard to generate", "A classical Arabic poem is a sequence of bayts. Each bayt has two halves, called hemistichs. A good poem follows a fixed meter, one rhyme letter in every bayt, and a requested length. A language model sees only text, and nothing in its training objective enforces these rules. So a poem can read well and still be metrically broken.", "Background");
  box(s, 0.5, 1.2, 4.3, 3.7, "", { fill: TINT, round: true });
  text(s, "A poem is rule-bound on three levels", 0.7, 1.32, 3.9, 0.4, { size: 16, bold: true, color: INK, font: HF });
  bullets(s, [
    { text: "Meter: every half-line follows a pattern of long and short syllables", options: {} },
    { text: "Rhyme: the same final letter and vowel ends every bayt", options: {} },
    { text: "Length: the number of half-lines that was asked for", options: {} },
  ], 0.7, 1.85, 3.9, 2.0, { size: 14 });
  text(s, "Rules are exact. A line either scans or it does not.", 0.7, 4.1, 3.9, 0.6, { size: 13, italic: true, color: TEAL });
  // right: question cards
  const cards = [["What a language model does", "Predicts likely next tokens from text it has seen"], ["What it does not see", "Syllable weight, pronounced vowels, a fixed rhyme"], ["The consequence", "Fluent lines that can still break the meter"]];
  cards.forEach((c, i) => {
    const y = 1.2 + i * 1.28;
    box(s, 5.1, y, 4.4, 1.12, "", { fill: WHITE, line: LINE, round: true });
    text(s, c[0], 5.3, y + 0.1, 4.0, 0.3, { size: 14, bold: true, color: TEAL });
    text(s, c[1], 5.3, y + 0.46, 4.0, 0.6, { size: 13 });
  });
}

// ================================================================== 4 bayt anatomy (diagram)
{
  const s = content("Anatomy of a bayt", "This is the opening bayt of the Muallaqa of Imru al-Qays, written in the meter al-Tawil. A bayt is one verse of two halves. The first half is the sadr and the second is the ajuz. The last foot of the sadr is called the arud, and the last foot of the ajuz is called the darb. Each meter allows only certain pairs of arud and darb. In the first bayt the two halves often rhyme with each other; this is called tasri.", "Background");
  // Arabic is read right to left: the ṣadr is the RIGHT half, the ʿajuz the LEFT half
  box(s, 5.15, 1.25, 4.35, 0.75, "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", { fill: TINT, font: AR, size: 18, color: INK, round: true, rtl: true });
  box(s, 0.5, 1.25, 4.35, 0.75, "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ", { fill: TINT, font: AR, size: 18, color: INK, round: true, rtl: true });
  text(s, "ṣadr (first half, on the right)", 5.15, 2.05, 4.35, 0.3, { size: 12, color: MUTED, align: "center" });
  text(s, "ʿajuz (second half, on the left)", 0.5, 2.05, 4.35, 0.3, { size: 12, color: MUTED, align: "center" });
  text(s, "Feet are read from right to left too: the first foot is on the right, the last foot (ʿarūḍ or ḍarb) on the left of each half", 0.5, 2.38, 9, 0.3, { size: 11, color: MUTED, italic: true, align: "center" });
  const feet = ["faʿūlun", "mafāʿīlun", "faʿūlun", "mafāʿīlun"];
  [5.15, 0.5].forEach((x0) => feet.forEach((f, i) => box(s, x0 + (3 - i) * 1.09, 2.85, 1.0, 0.5, f, { fill: i === 3 ? GOLD : TEAL, line: i === 3 ? GOLD : TEAL, color: i === 3 ? INK : WHITE, size: 12, bold: true, round: true })));
  text(s, "ʿarūḍ", 5.15, 3.4, 1.0, 0.3, { size: 12, bold: true, color: AMBER, align: "center" });
  text(s, "ḍarb", 0.5, 3.4, 1.0, 0.3, { size: 12, bold: true, color: AMBER, align: "center" });
  bullets(s, [
    "Meter al-Ṭawīl: four feet per half; each foot a fixed pattern of moving and resting letters",
    "ʿArūḍ and ḍarb (last feet): only certain pairs are allowed, and the ḍarb form must stay the same in every bayt",
    "Rhyme letter (rawī): the last letter, here ل, ends every bayt of the poem",
  ], 0.5, 3.85, 9, 1.35, { size: 13, gap: 3 });
}

// ================================================================== 5 building blocks
{
  const s = content("From letters to feet: moving and resting", "Prosody works on the pronounced text. A moving letter carries a short vowel and a resting letter does not. We write 1 for moving and 0 for resting. Two small units, the sabab and the watad, combine into the eight feet. A meter is a fixed sequence of these feet in each half.", "Background");
  // level 1
  box(s, 0.5, 1.2, 2.6, 1.0, "", { fill: TINT, round: true });
  text(s, "Letters", 0.65, 1.28, 2.3, 0.3, { size: 14, bold: true, color: TEAL });
  text(s, "Moving (mutaḥarrik) = 1, carries a short vowel\nResting (sākin) = 0, no vowel", 0.65, 1.6, 2.35, 0.6, { size: 11 });
  arrow(s, 3.1, 1.7, 3.5, 1.7);
  box(s, 3.5, 1.2, 2.6, 1.0, "", { fill: TINT, round: true });
  text(s, "Units", 3.65, 1.28, 2.3, 0.3, { size: 14, bold: true, color: TEAL });
  text(s, "Sabab: 10 or 11\nWatad: 110 or 101", 3.65, 1.6, 2.35, 0.6, { size: 12 });
  arrow(s, 6.1, 1.7, 6.5, 1.7);
  box(s, 6.5, 1.2, 3.0, 1.0, "", { fill: TINT, round: true });
  text(s, "Feet (tafāʿīl): 8", 6.65, 1.28, 2.7, 0.3, { size: 14, bold: true, color: TEAL });
  text(s, "Built from watad and sabab; a meter is a fixed sequence of feet", 6.65, 1.6, 2.75, 0.6, { size: 11 });
  table(s, [["Foot", "Pattern", "Built from"], ["faʿūlun", "11010", "watad 110 + sabab 10"], ["mafāʿīlun", "1101010", "watad 110 + sabab 10 + sabab 10"], ["mutafāʿilun", "1110110", "sabab 11 + watad 101 + sabab 10"]], 0.5, 2.6, 5.6, [1.6, 1.4, 2.6], { size: 12, rowH: 0.34 });
  box(s, 6.4, 2.6, 3.1, 1.36, "", { fill: INK, round: true });
  text(s, "Al-Ṭawīl, each half:", 6.55, 2.68, 2.8, 0.3, { size: 13, bold: true, color: GOLD });
  text(s, "faʿūlun  mafāʿīlun  faʿūlun  mafāʿīlun", 6.55, 3.05, 2.85, 0.85, { size: 14, color: WHITE, font: BF });
  bullets(s, [
    "Scansion works on the pronounced text: the article before a sun letter disappears, a doubled letter (shadda) counts twice, nunation adds a final n",
  ], 0.5, 4.25, 9, 0.9, { size: 13 });
}

// ================================================================== 6 zihaf/illa
{
  const s = content("Meters, permitted changes and forms", "Real lines rarely match the ideal feet exactly. Permitted changes called zihaf may quieten or drop the second letter of a sabab anywhere in the line. A change called illa acts on the last foot of a half and, once chosen, must be kept in every bayt. Shaer uses 13 base meters that expand into 21 labels once forms such as the shortened majzu form are included.", "Background");
  const colW = 2.9, gap = 0.15;
  const cols = [
    ["Zihāf", TEAL, "A small change inside a foot", ["Anywhere in the line", "May vary from bayt to bayt", "Example: qabḍ turns mafāʿīlun 1101010 into mafāʿilun 110110"]],
    ["ʿIlla", AMBER, "A change at the end of a half", ["Only on the last foot", "Binding: once chosen, kept in every bayt", "Sets the allowed ʿarūḍ and ḍarb pairs"]],
    ["Forms", GREEN, "A meter in shortened shapes", ["Complete (tamm), or a foot fewer (majzūʾ)", "Other forms: mukhallaʿ, aḥadhdh", "21 Shaer labels = 13 base meters x forms"]],
  ];
  cols.forEach((c, i) => {
    const x = 0.5 + i * (colW + gap);
    box(s, x, 1.2, colW, 3.75, "", { fill: TINT, round: true });
    box(s, x + 0.2, 1.35, 1.3, 0.38, c[0], { fill: c[1], line: c[1], color: WHITE, bold: true, size: 14, round: true });
    text(s, c[2], x + 0.2, 1.85, colW - 0.4, 0.5, { size: 14, bold: true, color: INK });
    bullets(s, c[3], x + 0.2, 2.5, colW - 0.4, 2.3, { size: 14 });
  });
}

// ================================================================== 7 rhyme glossary
{
  const s = content("Rhyme (qāfiya) vocabulary used in this study", "The rhyme rules are as exact as the meter rules. The rawi is the rhyme letter. Its vowel, the majra, must stay the same, and changing it is the fault called iqwa. If there is a long vowel before the rawi, the ridf, or an alif two letters before it, the taasis, it must appear in every bayt or in none. Tasri means the first bayt rhymes in both halves. Tadwir means a word is split across the two halves, so neither half scans alone.", "Background");
  const items = [
    ["Rawī", "The rhyme letter that ends every bayt"], ["Majrā", "The vowel on the rawī; it must not change (iqwāʾ if it does)"],
    ["Ridf / taʾsīs", "A long vowel before the rawī, or an alif two letters before; present in every bayt or in none"], ["Waṣl / khurūj", "Letters that extend the rhyme: a lengthening vowel, a pronoun hāʾ"],
    ["Muṭlaqa / muqayyada", "Rhyme with a vowel on the rawī, or a resting rawī"], ["Īṭāʾ", "Repeating the same rhyme word within a few bayts"],
    ["Taṣrīʿ", "The first bayt rhymes in both halves"], ["Tadwīr", "A word is split across the two halves; the bayt scans only as one line"],
  ];
  items.forEach((it, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.5 + col * 4.6, y = 1.2 + row * 0.95;
    box(s, x, y, 4.4, 0.85, "", { fill: i % 3 === 0 ? TINT : WHITE, line: LINE, round: true });
    text(s, it[0], x + 0.15, y + 0.07, 4.1, 0.3, { size: 14, bold: true, color: TEAL });
    text(s, it[1], x + 0.15, y + 0.4, 4.1, 0.45, { size: 12 });
  });
}

// ================================================================== 8 Shaer baseline
{
  const s = content("The baseline: Shaer", "Shaer is our base paper. It takes Yehia-7B-preview, an Arabic language model, and fine-tunes it with QLoRA on poems with descriptions. The prompt names a meter sub-form, a number of half-lines and a topic. The authors evaluate meter with a BiLSTM classifier from earlier work, and they release adapters, including some trained with reinforcement learning against that same classifier.", "Baseline");
  const items = [
    ["Model", "Yehia-7B-preview (7B Arabic LLM), loaded in 4-bit"], ["Adapter", "QLoRA, rank 64, all linear layers; the base weights are frozen"],
    ["Prompt", "Meter, form, number of half-lines and a topic description"], ["Training", "2 epochs, 4,236 steps, completion-only loss, packed 1,024-token sequences"],
    ["Evaluation", "BiLSTM meter classifier, exact length, count adherence"], ["Released", "Poems, adapters, and reinforcement-learning adapters"],
  ];
  items.forEach((it, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.5 + col * 4.6, y = 1.2 + row * 1.0;
    box(s, x, y, 4.4, 0.9, "", { fill: TINT, round: true });
    text(s, it[0], x + 0.15, y + 0.08, 1.2, 0.3, { size: 14, bold: true, color: TEAL });
    text(s, it[1], x + 1.3, y + 0.08, 3.0, 0.78, { size: 13 });
  });
  box(s, 0.5, 4.3, 9, 0.7, "Research questions: can we reproduce it (RQ1), is its metric valid (RQ2), and can a rule-based verifier improve it (RQ3)?", { fill: INK, color: WHITE, size: 14, round: true });
}

// ================================================================== 9 reproduction setup
{
  const s = content("Reproduction setup: four runs, E0 to E3", "We ran four things. E0 is the poems that the authors released, which we only re-score. E1 is new poems from the released adapter. E2 is the untuned base model, as a floor. E3 is our own re-training with the released recipe. All four are scored by the same code on the same 3,481 test prompts.", "Baseline");
  const runs = [["E0", "Released poems", "Re-score the authors' own poems with their evaluation code", TEAL], ["E1", "Released adapter", "Generate new poems with the authors' adapter", TEAL], ["E2", "Untuned base", "Yehia-7B-preview without any adapter: the floor", MUTED], ["E3", "Re-trained", "Our QLoRA training with the released recipe, then generate", GOLD]];
  runs.forEach((r, i) => {
    const x = 0.5 + i * 2.28;
    box(s, x, 1.25, 2.13, 2.2, "", { fill: TINT, round: true });
    box(s, x + 0.15, 1.4, 0.8, 0.4, r[0], { fill: r[3], line: r[3], color: r[3] === GOLD ? INK : WHITE, bold: true, size: 15, round: true });
    text(s, r[1], x + 0.15, 1.9, 1.85, 0.35, { size: 14, bold: true, color: INK });
    text(s, r[2], x + 0.15, 2.3, 1.85, 1.1, { size: 12 });
  });
  box(s, 0.5, 3.75, 9, 0.5, "Same 3,481 test prompts, same scorer: base-meter accuracy, meter conformity, exact count, count adherence", { fill: INK, color: WHITE, size: 13, round: true });
  text(s, "Hardware: Colab, QLoRA training about 12 to 20 hours on an A100; checkpoints saved to Google Drive.", 0.5, 4.45, 9, 0.5, { size: 12, color: MUTED });
}

// ================================================================== 10 reproduction results (chart)
{
  const s = content("E0 and E2 reproduce; E1 and E3 do not", "The released poems E0 reproduce the published numbers exactly, so the evaluation code and the BiLSTM behave as described. The untuned model E2 lands within half a point of the paper on base-meter accuracy. But new poems from the released adapter, E1, and our re-training, E3, score about 15 points lower on base-meter accuracy, while their length metrics match the paper. E1 and E3 agree with each other, which points to the generation pipeline and not the weights. We name three candidates: precision, inference engine, and checkpoint.", "Baseline");
  s.addChart(pres.charts.BAR, [{ name: "Base-meter accuracy (%)", labels: ["Shaer paper", "E0 released", "E1 adapter", "E3 re-trained", "E2 untuned"], values: [95.17, 95.17, 80.15, 78.63, 26.86] }], Object.assign(chartBase(), {
    x: 0.4, y: 1.15, w: 5.6, h: 3.9, barDir: "col", chartColors: [TEAL], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMaxVal: 100, valAxisMinVal: 0, showLegend: false,
    showTitle: true, title: "Base-meter accuracy (%), 3,481 test prompts", barGapWidthPct: 60,
  }));
  table(s, [["Run", "Conformity", "Exact (%)"], ["Paper", "0.9064", "83.40"], ["E0", "0.9064", "83.40"], ["E1", "0.6613", "82.07"], ["E3", "0.6324", "85.29"], ["E2", "0.1435", "42.32"]], 6.2, 1.3, 3.3, [1.0, 1.2, 1.1], { size: 12, rowH: 0.3 });
  text(s, "E1 and E3 agree with each other and differ from E0 only on meter: the generation pipeline, not the weights, is the likely cause (precision, engine, checkpoint).", 6.2, 3.4, 3.3, 1.5, { size: 12, color: MUTED });
}

// ================================================================== 11 training curve
{
  const s = content("Our re-training: loss curve and best checkpoint", "This is the evaluation loss of our E3 training. The loss falls quickly, reaches its best value of 2.3205 at step 2,400 and then rises slowly. The paper reports 2.2074 at step 3,000. Our run was spread over several Colab sessions with resumes, which changes the data order. The paper does not report variance across seeds, so we cannot say whether this gap is unusual. We treat E0 as the main sample, because it is what the paper's numbers describe.", "Baseline");
  const steps = [0, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 2800, 3000, 3200, 3400, 3600, 3800, 4000, 4200];
  const loss = [3.0589, 2.4563, 2.4188, 2.4046, 2.3999, 2.3849, 2.3912, 2.4038, 2.3752, 2.3758, 2.3432, 2.3269, 2.3205, 2.3685, 2.3812, 2.3802, 2.3807, 2.4032, 2.4098, 2.4212, 2.4386, 2.4395];
  s.addChart(pres.charts.LINE, [{ name: "Evaluation loss", labels: steps.map(String), values: loss }], Object.assign(chartBase(), {
    x: 0.4, y: 1.15, w: 6.0, h: 3.9, chartColors: [TEAL], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 5, showLegend: false, valAxisMinVal: 2.2, valAxisMaxVal: 3.1, valAxisLabelFormatCode: "0.0",
    showTitle: true, title: "Evaluation loss by optimiser step (E3)", catAxisLabelFontSize: 10,
  }));
  statBoxFn(s, 6.7, 1.25, 2.8, "2.3205", "best eval loss, step 2,400 (paper: 2.2074 at 3,000)", TEAL);
  statBoxFn(s, 6.7, 2.6, 2.8, "4,236", "steps in both runs", GOLD);
  text(s, "Resumed across Colab sessions, so data order and optimiser state differ from the paper.", 6.7, 3.95, 2.8, 1.0, { size: 12, color: MUTED });
}

// ================================================================== 12 gap & approach
{
  const s = content("The gap and our two ideas", "Shaer's metric is a classifier that answers: which meter is this line closest to? For generated text that question always has a confident answer, even when the line is broken. So we ask whether the metric is valid, and we build a rule-based verifier that can say no, explain why, and point to the broken foot. Idea one uses it while the model writes, idea two uses it to choose training data.", "Method overview");
  box(s, 0.5, 1.2, 4.3, 1.55, "", { fill: TINT, round: true });
  text(s, "The gap", 0.7, 1.3, 3.9, 0.3, { size: 15, bold: true, color: RED });
  text(s, "A classifier picks the closest meter and almost always accepts. It cannot reject, explain, or locate an error.", 0.7, 1.68, 3.9, 1.0, { size: 13 });
  box(s, 5.2, 1.2, 4.3, 1.55, "", { fill: TINT, round: true });
  text(s, "A verifier instead", 5.4, 1.3, 3.9, 0.3, { size: 15, bold: true, color: GREEN });
  text(s, "Scans every half-line, checks the allowed ʿarūḍ and ḍarb, the rhyme and the length, and names the broken foot.", 5.4, 1.68, 3.9, 1.0, { size: 13 });
  box(s, 0.5, 3.05, 4.3, 1.9, "", { fill: WHITE, line: LINE, round: true });
  pill(s, 0.7, 3.17, 1.2, "Idea 1", TEAL);
  text(s, "Verifier-guided decoding (M4)", 0.7, 3.55, 3.9, 0.35, { size: 14, bold: true });
  text(s, "Check each half-line as the model writes it, and keep a line only if it adds no defect.", 0.7, 3.95, 3.9, 0.95, { size: 13 });
  box(s, 5.2, 3.05, 4.3, 1.9, "", { fill: WHITE, line: LINE, round: true });
  pill(s, 5.4, 3.17, 1.2, "Idea 2", GOLD);
  text(s, "Self-training (M5)", 5.4, 3.55, 3.9, 0.35, { size: 14, bold: true });
  text(s, "Name the rhyme letter in the prompt, train on verifier-approved poems, and repeat with the model's own good poems.", 5.4, 3.95, 3.9, 0.95, { size: 13 });
}

// ================================================================== 13 M0
{
  const s = content("M0: the headroom audit", "M0 asks how much room the released poems leave, using only simple and transparent checks on the written text. It checks the number of half-lines against the request, the share of bayts the BiLSTM puts in the requested meter, a written-form heuristic for the rhyme letter, and how many vowel marks the text carries. It found three problems: length, rhyme and diacritics. Note that the rhyme number here is a heuristic, not the verifier. It is read next to the same heuristic on human poems.", "M0");
  bullets(s, [
    "Length: exact, too short, too long, odd last half-line",
    "Meter: BiLSTM verdict per bayt",
    "Rhyme: a written-form heuristic of the rhyme letter (not the verifier)",
    "Diacritics: share of letters that carry vowel marks",
    "Systems: human poems, the released poems (E0), and every baseline run",
  ], 0.5, 1.2, 4.3, 3.6, { size: 13 });
  s.addChart(pres.charts.BAR, [{ name: "Exact length (%)", labels: ["1-3 bayts", "4-6", "7-10", "11-20"], values: [98.44, 93.17, 75.26, 28.97] }], Object.assign(chartBase(), {
    x: 5.0, y: 1.1, w: 4.6, h: 2.5, barDir: "col", chartColors: [TEAL], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMaxVal: 110, valAxisMinVal: 0, showLegend: false,
    showTitle: true, title: "E0: exact length by requested length (%)", barGapWidthPct: 50,
  }));
  statBoxFn(s, 5.0, 3.75, 2.2, "43.8%", "E0 poems keep one rhyme letter (human: 94.7%)", RED);
  statBoxFn(s, 7.35, 3.75, 2.15, "0.42", "mean diacritic coverage (human: 0.30)", AMBER);
}

// ================================================================== 14 M0 findings
{
  const s = content("M0 findings: three problems, and one conclusion", "Length: 83.4 percent of E0 poems have the exact length but 15.4 percent are too long, mostly by one or two extra bayts, and the exact rate falls to 29 percent for the longest poems. Rhyme: only 43.8 percent keep one rhyme letter against 94.7 percent of human poems. Diacritics: the model writes more vowel marks than the human poems, so its own marks can be checked against the meter. The conclusion is that rhyme is the largest unmeasured weakness, and that meter needs a real check.", "M0");
  const cards = [
    ["Length", RED, "83.4% exact; 15.4% too long; only 29% exact at 11 to 20 bayts"],
    ["Rhyme", RED, "43.8% of E0 poems keep one rhyme letter; human poems 94.7%; falls from 60.7% to 16.6% with length"],
    ["Diacritics", AMBER, "The model writes more vowels than humans (0.42 vs 0.30), so its marks can be tested against the meter"],
  ];
  cards.forEach((c, i) => {
    const x = 0.5 + i * 3.05;
    box(s, x, 1.2, 2.9, 2.5, "", { fill: TINT, round: true });
    box(s, x + 0.15, 1.35, 1.4, 0.4, c[0], { fill: c[1], line: c[1], color: WHITE, bold: true, size: 14, round: true });
    text(s, c[2], x + 0.15, 1.95, 2.6, 1.7, { size: 13 });
  });
  box(s, 0.5, 4.0, 9, 0.95, "Conclusion: rhyme is the largest unmeasured weakness, and a real prosodic check is needed for meter. That is M1.", { fill: INK, color: WHITE, size: 15, round: true });
}

// ================================================================== 15 M1 architecture (diagram)
{
  const s = content("M1: the prosody verifier", "The verifier is rule-based. A poem and a requested meter go in. The text is first turned into prosodic writing, which is what is pronounced. Bare text allows several readings of each word, so a pronunciation prior learned from the training split assigns a cost to each reading. A dynamic programme then scans every half-line against every pattern of every meter. On top come the bayt rules, the poem rules, the rhyme module and the length check. The output is a verdict for each half, each bayt and the whole poem, with the nearest valid pattern and the broken foot for failures.", "M1");
  const y = 1.3;
  const stages = [["Poem +\nrequested meter", MUTED], ["Prosodic writing\npronounced text", TEAL], ["Readings +\nprior (lexicon)", TEAL], ["Scansion\nDP over patterns", TEAL], ["Verdicts", GREEN]];
  stages.forEach((st, i) => {
    const x = 0.5 + i * 1.88;
    box(s, x, y, 1.62, 0.95, st[0], { fill: st[1], line: st[1], color: WHITE, size: 12, bold: true, round: true });
    if (i < stages.length - 1) arrow(s, x + 1.62, y + 0.47, x + 1.88, y + 0.47);
  });
  // rule tables
  box(s, 0.5, 2.55, 2.9, 2.4, "", { fill: TINT, round: true });
  text(s, "Rule tables", 0.65, 2.65, 2.6, 0.3, { size: 14, bold: true, color: TEAL });
  bullets(s, ["8 feet, every zihāf and ʿilla as an operation", "16 meters, 26 forms", "1,867 hemistich patterns, all derived, none typed"], 0.65, 3.0, 2.6, 1.9, { size: 13, gap: 3 });
  box(s, 3.55, 2.55, 2.9, 2.4, "", { fill: TINT, round: true });
  text(s, "Levels of verdict", 3.7, 2.65, 2.6, 0.3, { size: 14, bold: true, color: TEAL });
  bullets(s, ["Half-line: scans or not", "Bayt: allowed ʿarūḍ and ḍarb pair, taṣrīʿ, tadwīr", "Poem: same ḍarb form throughout, length"], 3.7, 3.0, 2.6, 1.9, { size: 12, gap: 3 });
  box(s, 6.6, 2.55, 2.9, 2.4, "", { fill: TINT, round: true });
  text(s, "Rhyme module", 6.75, 2.65, 2.6, 0.3, { size: 14, bold: true, color: TEAL });
  bullets(s, ["Rhyme letter and its vowel (iqwāʾ)", "Ridf, taʾsīs, waṣl, khurūj", "Refrain; īṭāʾ within 7 bayts"], 6.75, 3.0, 2.6, 1.9, { size: 12, gap: 3 });
}

// ================================================================== 16 M1 margin rule + example
{
  const s = content("M1: how a line is accepted, and what it says when it fails", "Bare text can often be read in more than one meter. So a hemistich is accepted in the requested meter only if its reading costs at most 6.0, and at most a margin of 1.5 more than the most plausible reading in any meter. This stops an implausible reading from forcing a line into the meter. The panels show real output of the verifier on the first bayts of the Muallaqa: the valid poem, one word broken, the right poem against the wrong meter, and a rhyme break. Failures name the nearest pattern and the foot where the first edit falls.", "M1");
  box(s, 0.5, 1.2, 3.1, 3.75, "", { fill: TINT, round: true });
  text(s, "Accept a half-line if", 0.65, 1.3, 2.8, 0.3, { size: 14, bold: true, color: TEAL });
  bullets(s, ["an analysis exists in the requested meter and form", "its cost is at most 6.0", "it is at most the margin (1.5) costlier than the most plausible analysis in any meter"], 0.65, 1.7, 2.8, 3.0, { size: 12, gap: 4 });
  const ex = [
    ["Valid poem (tawil, 4 lines)", GREEN, "meter OK 2/2 bayts, rhyme OK (rawī ل), length OK 4/4"],
    ["One word broken", RED, "bayt 1 fails: scans in no meter; nearest pattern 1 edit away, first in foot 3"],
    ["Wrong meter requested (kāmil)", RED, "both bayts fail: not in kamil; scans as tawil"],
    ["Rhyme broken (last word changed)", RED, "meter OK, rhyme fails: iṣrāf in bayt 2, rawī vowel 'i' expected"],
  ];
  ex.forEach((e, i) => {
    const y = 1.2 + i * 0.95;
    box(s, 3.8, y, 5.7, 0.86, "", { fill: WHITE, line: LINE, round: true });
    box(s, 3.9, y + 0.1, 0.12, 0.66, "", { fill: e[1], line: e[1] });
    text(s, e[0], 4.15, y + 0.06, 5.2, 0.3, { size: 13, bold: true });
    text(s, e[2], 4.15, y + 0.4, 5.25, 0.45, { size: 12, color: MUTED });
  });
}

// ================================================================== 17 M1 validation (chart)
{
  const s = content("M1 validation: acceptance and rejection", "We validated on human poems as positives and on systematically broken copies as negatives: a letter dropped, a word dropped, a word added, a word swapped. The margin trades acceptance of real poems against rejection of broken ones and against how many other meters also accept a hemistich. The curve has no sharp knee. We chose 1.5 on the eval split and report test numbers. Dropping a letter often drops a long vowel, which the permitted changes license, so that row understates the verifier's sensitivity.", "M1");
  s.addChart(pres.charts.LINE, [
    { name: "Human hemistichs accepted (%)", labels: ["0.5", "1.0", "1.5", "2.0", "3.0", "none"], values: [85.7, 86.52, 87.1, 87.51, 88.61, 91.05] },
    { name: "Broken copies rejected (%)", labels: ["0.5", "1.0", "1.5", "2.0", "3.0", "none"], values: [74.72, 72.87, 71.89, 71.04, 67.93, 59.8] },
  ], Object.assign(chartBase(), { x: 0.4, y: 1.15, w: 5.8, h: 3.9, chartColors: [TEAL, RED], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 6, valAxisMinVal: 50, valAxisMaxVal: 100, showLegend: true, legendPos: "b", showTitle: true, title: "By margin (test split, 3,481 poems, 38,412 hemistichs)" }));
  statBoxFn(s, 6.5, 1.2, 3.0, "87.1%", "human hemistichs accepted at margin 1.5", GREEN);
  statBoxFn(s, 6.5, 2.5, 3.0, "71.9%", "broken copies rejected", TEAL);
  statBoxFn(s, 6.5, 3.8, 3.0, "100%", "planted rhyme breaks flagged", GREEN);
}

// ================================================================== 18 M2 pending
{
  const s = content("M2 (pending): expert gold set and sign-off", "M2 is not done because it needs a professional prosodist. The rule tables were cross-checked against two open-source implementations and textbook equalities, but not signed off by an expert. M2 would have the expert sign off the tables, label a gold set of half-lines and bayts as metrical or not with the meter and the broken foot, and rule on the rhyme decisions. Then we can measure precision and recall of the verifier directly. Until then every verifier-based number is accompanied by a caveat, and the comparisons between systems are more reliable than the absolute rates.", "M2 (pending)");
  pill(s, 0.5, 1.15, 2.2, "Pending: needs an expert", AMBER);
  const cols = [["1  Sign off the rule tables", "Zihāf and ʿilla per meter and form; the cases where two open-source tables disagree"], ["2  Label a gold set", "Half-lines and bayts from Shaer output and human poems: metrical or not, meter and form, broken foot"], ["3  Rule on rhyme", "Rawī with a final hāʾ, ridf with a vowel after a fatḥa, the īṭāʾ window"]];
  cols.forEach((c, i) => {
    const x = 0.5 + i * 3.05;
    box(s, x, 1.65, 2.9, 2.1, "", { fill: TINT, round: true });
    text(s, c[0], x + 0.15, 1.75, 2.6, 0.5, { size: 14, bold: true, color: INK });
    text(s, c[1], x + 0.15, 2.3, 2.6, 1.4, { size: 12 });
  });
  box(s, 0.5, 4.0, 9, 0.95, "Result: precision and recall of the verifier against expert labels, and a check of the margin 1.5. Until then, absolute rates are lower bounds and comparisons between systems are more reliable.", { fill: INK, color: WHITE, size: 13, round: true });
}

// ================================================================== 19 M3 definition
{
  const s = content("M3: strict re-scoring of every system", "M3 applies the verifier to every poem: the human poems, E0, E1, E2 and E3, plus two controls built from human poems. A poem is strictly valid only if every bayt is in the requested meter and form, the darb form is kept, the rhyme check passes, the length is exact and there is no odd half-line. We report two reading modes: letters, where written vowels are ignored and which is the conservative verdict, and binding, where the written vowels count. Margins 1.0, 1.5, 3.0 and none are shown. The controls prove the verifier can say no.", "M3");
  box(s, 0.5, 1.2, 4.4, 3.75, "", { fill: TINT, round: true });
  text(s, "A poem is strictly valid when", 0.7, 1.3, 4.0, 0.3, { size: 14, bold: true, color: TEAL });
  bullets(s, ["every bayt is in the requested meter and form", "the ḍarb (and ʿarūḍ) form is kept", "the rhyme check passes", "the length is exact, no odd half-line"], 0.7, 1.7, 4.0, 1.9, { size: 13, gap: 4 });
  text(s, "Two reading modes", 0.7, 3.55, 4.0, 0.3, { size: 14, bold: true, color: TEAL });
  text(s, "Letters: written vowels ignored (conservative)\nBinding: written vowels count (strict)", 0.7, 3.9, 4.0, 0.9, { size: 13 });
  box(s, 5.1, 1.2, 4.4, 1.8, "", { fill: WHITE, line: LINE, round: true });
  text(s, "Control 1: wrong meter", 5.3, 1.3, 4.0, 0.3, { size: 14, bold: true, color: INK });
  text(s, "Each human poem is judged against a different meter. It should almost never pass.", 5.3, 1.7, 4.0, 1.2, { size: 13 });
  box(s, 5.1, 3.15, 4.4, 1.8, "", { fill: WHITE, line: LINE, round: true });
  text(s, "Control 2: mixed rhyme", 5.3, 3.25, 4.0, 0.3, { size: 14, bold: true, color: INK });
  text(s, "First half of one poem joined to the second half of another with a different rhyme. The rhyme check should fail.", 5.3, 3.65, 4.0, 1.25, { size: 13 });
}

// ================================================================== 20 M3 results chart
{
  const s = content("M3 results: the classifier hides the gap", "The BiLSTM accepts 95 percent of the released Shaer bayts, close to the 97 percent it accepts for human poems. The verifier accepts only 54 percent of the Shaer bayts against 82 percent of the human bayts. At poem level, only 9 percent of the released poems are strictly valid, against 55 percent of human poems. The paired difference is 46 points with a confidence interval that excludes zero, and McNemar's test rejects equality. The same pattern holds for our own generation E1. The controls behave as intended.", "M3");
  s.addChart(pres.charts.BAR, [
    { name: "BiLSTM bayts accepted", labels: ["Human", "E0 released", "E1 re-generated"], values: [97.30, 95.37, 82.07] },
    { name: "Verifier bayts accepted", labels: ["Human", "E0 released", "E1 re-generated"], values: [82.09, 53.78, 44.20] },
    { name: "Strictly valid poems", labels: ["Human", "E0 released", "E1 re-generated"], values: [54.93, 8.99, 5.17] },
  ], Object.assign(chartBase(), { x: 0.4, y: 1.1, w: 5.9, h: 3.95, barDir: "col", barGrouping: "clustered", chartColors: [MUTED, TEAL, GOLD], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", valAxisMaxVal: 110, valAxisMinVal: 0, showLegend: true, legendPos: "b", showTitle: true, title: "Letters mode, margin 1.5 (%)", barGapWidthPct: 40 }));
  statBoxFn(s, 6.5, 1.2, 3.0, "-45.9 pts", "strict validity, E0 minus human; interval [-47.7, -44.2]", RED);
  statBoxFn(s, 6.5, 2.5, 3.0, "25.8%", "E0 bayts with no reading at all in the requested meter (human 5.2%)", AMBER);
  statBoxFn(s, 6.5, 3.8, 3.0, "38.2%", "E0 poems pass the rhyme check (human 93.1%)", RED);
}

// ================================================================== 21 M3 findings by length + controls
{
  const s = content("M3 findings: length, vowels, and the controls", "Strict validity falls with length for every system, but the generated poems collapse much faster: E0 goes from 17.5 percent for 1 to 3 bayts to zero for 11 to 20 bayts, while human poems keep 25 percent. In binding mode, where the model's own vowel marks count, half of E0's bayts have no reading at all. The controls pass: judged against the wrong meter, none of the human poems pass the meter check; with mixed rhymes, only 0.3 percent pass the rhyme check.", "M3");
  s.addChart(pres.charts.LINE, [
    { name: "Human", labels: ["1-3", "4-6", "7-10", "11-20"], values: [70.5, 50.19, 41.44, 25.42] },
    { name: "E0 released", labels: ["1-3", "4-6", "7-10", "11-20"], values: [17.51, 2.24, 0.63, 0.0] },
    { name: "E1 re-generated", labels: ["1-3", "4-6", "7-10", "11-20"], values: [10.13, 1.24, 0.21, 0.0] },
  ], Object.assign(chartBase(), { x: 0.4, y: 1.1, w: 5.2, h: 3.95, chartColors: [MUTED, TEAL, GOLD], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 6, valAxisMinVal: 0, valAxisMaxVal: 80, showLegend: true, legendPos: "b", showTitle: true, title: "Strictly valid poems by requested length (%)" }));
  table(s, [["Check", "Result"], ["Wrong-meter control: meter passes", "0.00%"], ["Mixed-rhyme control: rhyme passes", "0.27%"], ["E0 binding mode: strictly valid", "5.06%"], ["E0 binding: bayts with no reading", "50.1%"], ["E0 and human: letters vs binding agreement (κ)", "0.66 / 0.78"]], 5.8, 1.3, 3.7, [2.55, 1.15], { size: 11, rowH: 0.45 });
}

// ================================================================== 22 M4 idea (diagram)
{
  const s = content("M4: verifier-guided decoding against best-of-N", "Idea one. Both methods spend extra samples on one prompt. Best-of-N writes N complete poems and keeps the first strictly valid one, otherwise the one with the fewest defects. I0 is N equal to one, the paper's setting. The hemistich search writes the poem one half-line at a time. For each half-line it samples k candidates, in up to R rounds, and keeps the first that adds no new defect to the poem so far. Both keep the model's own first acceptable sample, so the verifier filters but never picks the most metrical line.", "M4");
  box(s, 0.5, 1.15, 4.4, 3.2, "", { fill: TINT, round: true });
  pill(s, 0.65, 1.27, 2.4, "I1: best-of-N whole poems", TEAL);
  ["Prompt", "N complete poems", "Verify each", "Keep first valid, else fewest defects"].forEach((t, i) => {
    box(s, 0.7, 1.75 + i * 0.62, 2.2, 0.5, t, { fill: WHITE, line: LINE, size: 12, round: true });
    if (i < 3) arrow(s, 1.8, 2.25 + i * 0.62, 1.8, 2.37 + i * 0.62);
  });
  text(s, "I0 is N = 1: the paper's setting", 3.05, 2.0, 1.75, 0.9, { size: 12, color: MUTED });
  box(s, 5.1, 1.15, 4.4, 3.2, "", { fill: TINT, round: true });
  pill(s, 5.25, 1.27, 2.6, "I2: hemistich search", GOLD);
  ["Prompt + accepted lines", "Sample k candidates per round", "Verify against the poem so far", "First passing line is kept (or fewest defects after R rounds)"].forEach((t, i) => {
    box(s, 5.3, 1.75 + i * 0.62, 2.55, 0.5, t, { fill: WHITE, line: LINE, size: 11, round: true });
    if (i < 3) arrow(s, 6.57, 2.25 + i * 0.62, 6.57, 2.37 + i * 0.62);
  });
  text(s, "repeat for every half-line, until exactly the requested number is written", 7.95, 1.75, 1.45, 2.4, { size: 11, color: MUTED });
  box(s, 0.5, 4.55, 9, 0.5, "Equal compute: budget = every generated token, including rejected candidates; compare search with the smallest N that used at least as many tokens", { fill: INK, color: WHITE, size: 12, round: true });
}

// ================================================================== 23 M4 details + setup
{
  const s = content("M4: what the search checks, and the setup", "A defect is a failing bayt, or a bayt named by a consistency or rhyme issue. The first bayt fixes the rhyme letter and the darb form. A rhyme word repeated within seven bayts also counts as a defect, so the search cannot fill a poem with one rhyme word. Run names encode the condition. The development sweep uses 400 seeded eval prompts, one run of 16 samples per prompt which gives best-of-2, 4, 8 and 16, and six search runs. The test configuration is chosen by a rule fixed in advance. Before the long runs a self-check compares the cache against a full forward pass.", "M4");
  box(s, 0.5, 1.15, 4.4, 3.8, "", { fill: TINT, round: true });
  text(s, "What counts as a defect", 0.7, 1.25, 4.0, 0.3, { size: 14, bold: true, color: TEAL });
  bullets(s, ["A failing bayt, or one named by a consistency or rhyme issue", "ʿArūḍ or ḍarb form changes", "Wrong rhyme letter or vowel; ridf, taʾsīs", "A rhyme word repeated within 7 bayts", "The first bayt fixes the rhyme letter and ḍarb"], 0.7, 1.65, 4.0, 3.2, { size: 14, gap: 4 });
  table(s, [["Run name", "Meaning"], ["i1_n16", "16 whole poems per prompt (gives I0 and best-of-2/4/8/16)"], ["i2_k1_r4 / r8", "1 candidate per round, up to 4 or 8 rounds"], ["i2_k4_r1 / r2", "4 candidates, 1 or 2 rounds"], ["i2_k8_r1", "8 candidates, 1 round"], ["i2_k4_r2_b", "as k4_r2, checked in binding mode"]], 5.1, 1.2, 4.4, [1.45, 2.95], { size: 11, rowH: 0.42, align: "left" });
  text(s, "Development: 400 seeded eval prompts. Test: 3,481 prompts, with the search run chosen by a pre-registered rule (best strict validity within the budget of best-of-4).", 5.1, 4.0, 4.4, 0.95, { size: 12, color: MUTED });
}

// ================================================================== 24 M4 predictions & status
{
  const s = content("M4: what was predicted, and what we will report", "These are the predictions that were written down before any GPU run, in the project repository. The runs for the development sweep and the test were executed on Colab. The measured values are produced by the report step, m4_report, for the eval and the test split. This slide has a column for them. A negative result is allowed: if the chosen search run does not beat the matched best-of-N with a confidence interval above zero, the gate is not met and we report it as such.", "M4");
  table(s, [["Quantity (letters, margin 1.5)", "Pre-registered prediction", "Measured"],
    ["I0 strictly valid (eval)", "5 to 14% (E0 test: 8.99%)", "insert from m4_report"],
    ["Best-of-2 / 4 / 8 / 16", "11-17% / 15-28% / 18-40% / 20-51%", "insert"],
    ["Search, 4 tries per half-line", "25 to 75%", "insert"],
    ["Search, 8 tries per half-line", "50 to 96%", "insert"],
    ["Search minus matched best-of-N", "positive; +25 to +70 points for the choice", "insert"],
    ["Quality: distinct-2, repeated, copied lines", "within a few points of I0", "insert"]], 0.5, 1.2, 9, [3.0, 3.8, 2.2], { size: 12, rowH: 0.42, align: "left" });
  box(s, 0.5, 4.3, 9, 0.65, "Status: development sweep and test runs executed; measured values to be taken from m4_report (eval and test) and inserted before presenting.", { fill: INK, color: WHITE, size: 13, round: true });
}

// ================================================================== 25 M5 idea (diagram)
{
  const s = content("M5: self-training on verifier-approved poems", "Idea two. The released model is never told which rhyme to keep, and rhyme is where it fails most: 38 percent of its test poems pass the rhyme check against 93 percent of human ones. Variant 2a puts the rhyme letter of the poem in every training prompt. Variant 2b trains 2a only on the poems the verifier accepts. Variant 2c is rejection-sampling fine-tuning: the model writes poems with the hemistich search, a quality gate keeps the strictly valid ones, and one epoch continues the adapter. All variants use the baseline's recipe unchanged, so only the data changes.", "M5");
  const v = [["2a", "Rhyme letter in the prompt", "Every training prompt gets 'rhyme letter: X' (the verifier's rawī of its poem)", TEAL], ["2b", "Clean data only", "2a, trained only on poems the verifier accepts (about 70% of the corpus)", GOLD], ["2c", "Self-generated poems", "Search poems for 4,000 train prompts, quality gate, mixed 1:1 with originals, one epoch", GREEN]];
  v.forEach((c, i) => {
    const x = 0.5 + i * 3.05;
    box(s, x, 1.2, 2.9, 2.4, "", { fill: TINT, round: true });
    box(s, x + 0.15, 1.33, 0.8, 0.4, c[0], { fill: c[3], line: c[3], color: c[3] === GOLD ? INK : WHITE, bold: true, size: 15, round: true });
    text(s, c[1], x + 0.15, 1.85, 2.6, 0.35, { size: 14, bold: true, color: INK });
    text(s, c[2], x + 0.15, 2.3, 2.6, 1.3, { size: 12 });
    if (i < 2) arrow(s, x + 2.9, 2.4, x + 3.05, 2.4);
  });
  const flow = ["Relabel corpus with the verifier", "Build training set", "QLoRA training", "One sample per test prompt", "Strict re-scoring"];
  flow.forEach((t, i) => {
    box(s, 0.5 + i * 1.84, 3.95, 1.66, 0.75, t, { fill: WHITE, line: LINE, size: 11, round: true });
    if (i < flow.length - 1) arrow(s, 0.5 + i * 1.84 + 1.66, 4.32, 0.5 + (i + 1) * 1.84, 4.32);
  });
  text(s, "Judged by ONE ordinary sample per test prompt (no search), paired against E3 (the same recipe without the rhyme field).", 0.5, 4.78, 9, 0.4, { size: 11, color: MUTED });
}

// ================================================================== 26 M5 gate
{
  const s = content("M5: the quality gate and the training recipe", "The gate for variant 2c keeps a self-written poem only if the search finished without a forced half-line, it has exactly the requested length, it is strictly valid, it uses the requested rhyme letter, no half-line repeats, no half-line is copied from a training poem, and every half-line has at least three words. The training recipe is the baseline's: QLoRA on Yehia-7B-preview, rank 64 with rank-stabilised scaling, paged 8-bit AdamW with a learning rate of 8e-5 and cosine schedule, 16 sequences per update, 2 epochs. Only the poem tokens count towards the loss.", "M5");
  box(s, 0.5, 1.15, 4.4, 3.8, "", { fill: TINT, round: true });
  text(s, "2c gate: keep a poem only if", 0.7, 1.25, 4.0, 0.3, { size: 14, bold: true, color: TEAL });
  bullets(s, ["the search had no forced half-line", "exact requested length", "strictly valid (letters, margin 1.5)", "the requested rhyme letter", "no repeated half-line", "no half-line copied from the training poems", "at least 3 words per half-line"], 0.7, 1.65, 4.0, 3.2, { size: 14, gap: 3 });
  table(s, [["Training recipe (unchanged)", ""], ["Model", "Yehia-7B-preview, 4-bit NF4"], ["Adapter", "LoRA r=64, alpha 128, all linear"], ["Optimiser", "paged 8-bit AdamW, 8e-5, cosine"], ["Batch", "1 x 16 accumulation, packed 1,024"], ["Loss", "poem tokens only"], ["Epochs", "2 (2c: 1)"]], 5.1, 1.2, 4.4, [1.35, 3.05], { size: 11, rowH: 0.4, align: "left" });
  text(s, "Checkpoint every 10 minutes and every 200 steps; the best one is kept by evaluation loss.", 5.1, 4.2, 4.4, 0.7, { size: 12, color: MUTED });
}

// ================================================================== 27 M5 status & predictions
{
  const s = content("M5: predictions and where the run stands", "These are the pre-registered predictions for M5, each against the baseline E3. The rhyme letter as requested should rise a lot because it is named in the prompt. The rhyme pass rate rises less, because the vowel, ridf and taasis checks still apply. Meter is not targeted, so bayts on meter should stay within a few points. The training of 2a on an L4 GPU is slow, and a partial checkpoint at about 47 percent can be used to verify the pipeline; its poems are then stored under a separate system name so they are never mistaken for the finished model.", "M5");
  table(s, [["Quantity", "2a minus E3", "2c round 1 minus 2a"], ["Rhyme letter as requested", "+45 to +80 points", "+0 to +10"], ["Rhyme check passes", "+5 to +25", "+3 to +15"], ["Strictly valid", "+1 to +8", "+3 to +15"], ["Bayts on meter", "within 3 points", "+2 to +10"], ["Diversity (distinct-2)", "within 3 points", "-5 to +1"]], 0.5, 1.2, 5.8, [2.4, 1.7, 1.7], { size: 12, rowH: 0.42 });
  box(s, 6.5, 1.2, 3.0, 3.75, "", { fill: TINT, round: true });
  text(s, "Status", 6.7, 1.3, 2.6, 0.3, { size: 15, bold: true, color: TEAL });
  bullets(s, ["Labels and 2a data built", "2a training started on an L4; stopped at about 47% to check the pipeline", "Partial checkpoints are usable and labelled as partial", "Full training and test results pending"], 6.7, 1.7, 2.65, 3.2, { size: 12, gap: 4 });
  text(s, "Decision rule: go on to 2b and 2c only if 2a beats E3 on strict validity or rhyme with a 95% interval above 0 and quality is not worse.", 0.5, 3.95, 5.8, 1.0, { size: 12, color: MUTED });
}

// ================================================================== 28 M6 pending
{
  const s = content("M6 (pending): is quality preserved?", "Optimising against the verifier can make poems valid and worse. M6 measures what the verifier cannot, on the final systems: the M4 test conditions, the M5 models and the human poems of the same prompts. It uses the paper's LLM judge, which scores five metrics from one to five and is a paid API, then copying and diversity statistics, and a blinded human study with a rating sheet in which poems are shuffled under item codes and the key is kept apart. It needs the final M4 and M5 systems, an API budget and human raters.", "M6 (pending)");
  pill(s, 0.5, 1.15, 3.3, "Pending: needs final systems and raters", AMBER);
  const cols = [["LLM judge", "The paper's judge, 5 metrics, 1 to 5: adherence, meaning, fluency, coherence, poeticness. Paid API; start with a dry run and a cost cap."], ["Copying and diversity", "Lines copied from the training poems, repeated lines, distinct n-grams, distinct rhyme words."], ["Blinded human study", "Shuffled poems under item codes; raters score overall, meaning, fluency, meter by ear; the key stays apart."]];
  cols.forEach((c, i) => {
    const x = 0.5 + i * 3.05;
    box(s, x, 1.65, 2.9, 2.3, "", { fill: TINT, round: true });
    text(s, c[0], x + 0.15, 1.75, 2.6, 0.35, { size: 14, bold: true, color: INK });
    text(s, c[1], x + 0.15, 2.2, 2.6, 1.7, { size: 12 });
  });
  box(s, 0.5, 4.15, 9, 0.8, "Predicted: search and best-of-N within 0.15 of one sample on every judge metric; 2a within 0.2 of E3; a larger drop for 2c would argue against more rounds.", { fill: INK, color: WHITE, size: 13, round: true });
}

// ================================================================== 29 reliability
{
  const s = content("Engineering: making long Colab runs safe", "Long runs on Colab lose work if the notebook or VM disappears, and Drive's mount uploads lazily. We changed the flow so that everything is written to the VM's disk first and then uploaded to Drive through the Drive API, with each file checked by MD5. A checkpoint is uploaded under a temporary name and only renamed after it verifies. On a stop, a final upload is made and Run all halts. A stall watcher restarts hung steps, crashes restart from the last checkpoint, and resume uses only complete checkpoints. These measures were added after real losses of work.", "Engineering");
  const stages = [["VM disk\nwork happens here", TEAL], ["Background uploader\nDrive API", TEAL], ["Verify\nMD5 + size", GREEN], ["Google Drive\nlatest + best only", INK]];
  stages.forEach((st, i) => {
    const x = 0.5 + i * 2.35;
    box(s, x, 1.25, 2.05, 0.95, st[0], { fill: st[1], line: st[1], color: WHITE, size: 12, bold: true, round: true });
    if (i < stages.length - 1) arrow(s, x + 2.05, 1.72, x + 2.35, 1.72);
  });
  const items = [["Saving", "Upload as checkpoint-N.uploading, rename after verification; keep only latest and best; quota backoff"], ["Resuming", "Newest complete checkpoint only; restore from Drive in a new session; refuse a silent fresh start"], ["Stopping", "Final upload, flush, and Run all halts; the child process stops too"], ["Recovering", "Stall watcher; restart after a hang or crash; out-of-memory fallbacks; a self-check gates the search"]];
  items.forEach((it, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.5 + col * 4.6, y = 2.55 + row * 1.2;
    box(s, x, y, 4.4, 1.08, "", { fill: TINT, round: true });
    text(s, it[0], x + 0.15, y + 0.08, 4.1, 0.3, { size: 14, bold: true, color: TEAL });
    text(s, it[1], x + 0.15, y + 0.42, 4.1, 0.65, { size: 11 });
  });
}

// ================================================================== 30 hypotheses summary
{
  const s = content("Summary: what is established and what is pending", "Three measurement hypotheses are supported: the verifier and the classifier disagree strongly on generated poems, the released poems are far less valid than human poems, and validity falls with length. The five improvement hypotheses are pending their runs, and their predictions are fixed in the repository. The reproduction of the published numbers is partial.", "Wrap-up");
  table(s, [["", "Claim", "Status"],
    ["R1, R2", "E0 and E2 reproduce the published numbers", { text: "Reproduced", options: { color: GREEN, bold: true } }],
    ["R3, R4", "E1 / E3 do not reproduce meter (80.2% / 78.6% vs 95.2%); lengths match", { text: "Not reproduced", options: { color: RED, bold: true } }],
    ["H1", "Verifier-classifier gap: 41.6 points (Shaer) vs 15.2 (human)", { text: "Supported", options: { color: GREEN, bold: true } }],
    ["H2", "Strictly valid: 9.0% vs 54.9% human, McNemar p < 0.001", { text: "Supported", options: { color: GREEN, bold: true } }],
    ["H3", "Validity falls with length; odds shrink at every bucket", { text: "Supported", options: { color: GREEN, bold: true } }],
    ["H4, H5", "Search beats matched best-of-N; gain holds under BiLSTM and binding", { text: "Pending (M4 analysis)", options: { color: AMBER, bold: true } }],
    ["H6, H7", "2a raises rhyme; 2c adds validity", { text: "Pending (M5)", options: { color: AMBER, bold: true } }],
    ["H8", "Quality within bounds (judge, diversity, copying)", { text: "Pending (M6)", options: { color: AMBER, bold: true } }]], 0.5, 1.15, 9, [0.9, 5.9, 2.2], { size: 12, rowH: 0.42, align: "left" });
}

// ================================================================== 31 limitations & next
{
  const s = content("Limitations and next steps", "The main limitations are that the rule tables have not been signed off by a prosodist, that the corpus contains typing errors and wrong labels, which makes strict rates on human poems lower bounds, and that the margin rule sometimes rejects a correct line when a more common reading of a word scans in another meter. The next steps are to analyse the M4 results, finish the 2a training and test generation, decide on 2b and 2c, recruit an expert for M2 and run the judge and the human study for M6.", "Wrap-up");
  box(s, 0.5, 1.15, 4.4, 3.8, "", { fill: TINT, round: true });
  text(s, "Limitations", 0.7, 1.25, 4.0, 0.3, { size: 15, bold: true, color: RED });
  bullets(s, ["No expert sign-off of the rule tables yet (M2)", "Corpus noise: typos, wrong labels; human rates are lower bounds", "The margin rule can reject a correct line on bare text", "Rhyme in M0 is a heuristic, not the verifier", "E1 / E3 meter gap unexplained"], 0.7, 1.65, 4.0, 3.2, { size: 14, gap: 4 });
  box(s, 5.1, 1.15, 4.4, 3.8, "", { fill: TINT, round: true });
  text(s, "Next steps", 5.3, 1.25, 4.0, 0.3, { size: 15, bold: true, color: GREEN });
  bullets(s, ["Analyse M4: search against matched best-of-N, with intervals", "Finish 2a training; test generation and report; then decide on 2b and 2c", "Recruit a prosodist for M2: gold set and sign-off", "M6: judge dry run, then paid run; human study", "Write up: reproduction note, validity audit, improvements"], 5.3, 1.65, 4.0, 3.2, { size: 14, gap: 4 });
}

// ================================================================== 32 closing
{
  const s = dark("To close: Shaer's published meter metric is faithful to its released poems but measures something weaker than metrical correctness. A rule-based verifier shows that fewer than one released poem in ten is fully correct, and long poems almost never are. The verifier opens the door to the two improvements, M4 and M5, which are being measured now. Thank you; questions.", "Close");
  s.addText("A classifier asks which meter is closest.", { x: 0.7, y: 1.3, w: 8.6, h: 0.7, fontFace: HF, fontSize: 28, color: WHITE, margin: 0, isTextBox: true, objectName: "Title" });
  s.addText("A verifier asks whether every half-line, rhyme and length is right, and says where it is not.", { x: 0.7, y: 2.2, w: 8.4, h: 1.2, fontFace: HF, fontSize: 24, color: GOLD, margin: 0, isTextBox: true });
  s.addText("Questions", { x: 0.7, y: 4.5, w: 4, h: 0.5, fontFace: BF, fontSize: 18, color: "CADCE3", margin: 0, isTextBox: true });
}

const OUT = process.argv[2] || "Verifier_Guided_Arabic_Poetry.pptx";
pres.writeFile({ fileName: OUT }).then(() => applyTheme(OUT, THEME)).then(() => console.log("written", OUT));
