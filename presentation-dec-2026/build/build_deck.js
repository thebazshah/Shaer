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
function poly(s, pts, color) {
  for (let i = 0; i < pts.length - 1; i++) {
    const [x1, y1] = pts[i], [x2, y2] = pts[i + 1];
    const last = i === pts.length - 2;
    s.addShape(pres.ShapeType.line, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipH: x2 < x1, flipV: y2 < y1, line: Object.assign({ color: color || MUTED, width: 1.75 }, last ? { endArrowType: "triangle" } : {}), objectName: "Arrow" });
  }
}
const GREYBOX = "D5DEE3";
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
  const s = dark("Welcome. This talk covers a research line on top of Shaer, a model that writes classical Arabic poetry. I will first explain the poetry and prosody terms, then the baseline we reproduced, and then the techniques we built, each with its setup and its results: M0 the audit, M1 the verifier, M3 strict re-scoring, M4 verifier-guided decoding and M5 self-training with its first variant, 2a.", "Opening");
  s.addText("Verifier-guided Arabic poetry generation", { x: 0.6, y: 1.35, w: 8.8, h: 1.2, fontFace: HF, fontSize: 38, bold: true, color: WHITE, margin: 0, isTextBox: true, objectName: "Title" });
  s.addText("Auditing Shaer with a formal prosody verifier, and using it to improve generation", { x: 0.6, y: 2.65, w: 8.2, h: 0.8, fontFace: BF, fontSize: 18, color: "CADCE3", margin: 0, isTextBox: true });
  s.addText("Research presentation  |  December 2026", { x: 0.6, y: 4.55, w: 8, h: 0.4, fontFace: BF, fontSize: 14, color: GOLD, margin: 0, isTextBox: true });
  s.addText("قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", { x: 4.6, y: 3.65, w: 4.8, h: 0.6, fontFace: AR, fontSize: 20, color: GOLD, align: "right", margin: 0, isTextBox: true, rtlMode: true });
}

// ================================================================== 2 roadmap
{
  const s = content("The study in one picture", "The study is a chain of steps. M0 is the headroom audit of the released poems. M1 is the prosody verifier. M3 re-scores every system with it. M4 uses it while the model writes. M5 uses it to choose training data; its first variant, 2a, is partly trained. M0, M1, M3 and M4 are finished, and M5 is partial. After the baseline reproduction, these are the five parts of this talk.", "Opening");
  const steps = [["M0", "Headroom audit", GREEN], ["M1", "Prosody verifier", GREEN], ["M3", "Strict re-scoring", GREEN], ["M4", "Verifier-guided decoding", GREEN], ["M5", "Self-training (2a)", TEAL]];
  const w = 1.65, gap = 0.19;
  steps.forEach((st, i) => {
    const x = 0.5 + i * (w + gap);
    box(s, x, 1.35, w, 1.55, "", { fill: TINT, round: true });
    box(s, x + 0.2, 1.5, w - 0.4, 0.42, st[0], { fill: st[2], line: st[2], color: WHITE, bold: true, size: 16, round: true });
    text(s, st[1], x + 0.1, 2.05, w - 0.2, 0.8, { size: 14, align: "center", bold: true });
    if (i < steps.length - 1) arrow(s, x + w, 2.1, x + w + gap, 2.1);
  });
  pill(s, 0.5, 3.2, 1.5, "Finished", GREEN); pill(s, 2.2, 3.2, 2.7, "Partial: M5 variant 2a", TEAL);
  bullets(s, [
    "Baseline first: reproduce Shaer (E0 to E3) and check what its metric measures",
    "Idea 1: use the verifier while the model writes (M4)",
    "Idea 2: train the model with the rhyme letter in the prompt (M5, variant 2a)",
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

// ================================================================== 3b what is prosody
{
  const s = content("What is prosody, and how does a poet use it?", "Prosody is the study of the rhythm of verse. In Arabic it is called ilm al-arud. It was systematised in the eighth century by al-Khalil ibn Ahmad al-Farahidi, who described fifteen meters, and a sixteenth was added by his student al-Akhfash. A poet uses it in four moves. First choose a meter and form. Then compose words whose pattern of moving and resting letters fits the feet of that meter. Then scan the line, which is called taqti, to check it: write what is pronounced, mark each letter moving or resting, cut the pattern into feet and compare with the meter. If a line does not scan, change a word, a vowel or use one of the permitted changes. Finally keep the rhyme letter and its vowel the same in every bayt. The example at the bottom is a complete bayt, a human poem from the test split, scanned by our verifier. Its first hemistich has the pattern 11010, 1101010, 1101, 110110: the third and fourth feet carry a permitted change called qabd. Ordinary poets learned the patterns by ear and by memorised verses; the rules are exact enough to be checked by a program, which is what the rest of the talk builds.", "Background");
  box(s, 0.5, 1.12, 4.4, 1.8, "", { fill: TINT, round: true });
  text(s, "Prosody", 0.7, 1.2, 4.0, 0.3, { size: 15, bold: true, color: TEAL });
  bullets(s, ["The study of the rhythm of verse; in Arabic ʿilm al-ʿarūḍ", "Systematised by al-Khalīl ibn Aḥmad al-Farāhīdī (8th century): fifteen meters, a sixteenth added by al-Akhfash", "It judges the pronounced rhythm, not the spelling"], 0.7, 1.55, 4.05, 1.35, { size: 12, gap: 2 });
  box(s, 5.1, 1.12, 4.4, 1.8, "", { fill: WHITE, line: LINE, round: true });
  text(s, "How a poet uses it", 5.3, 1.2, 4.0, 0.3, { size: 15, bold: true, color: INK });
  bullets(s, ["Choose a meter and a form", "Compose words that fit the feet", "Scan (taqṭīʿ) the line and fix what breaks: a word, a vowel, a permitted change", "Keep the rhyme letter in every bayt"], 5.3, 1.55, 4.05, 1.35, { size: 12, gap: 2 });
  box(s, 0.5, 3.05, 9, 2.1, "", { fill: INK, round: true });
  text(s, "Example bayt, scanned (al-Ṭawīl; a human poem of the test split)", 0.7, 3.1, 8.6, 0.28, { size: 13, bold: true, color: GOLD });
  const rows = [
    ["ṣadr", "وَلاحَت لَنا أَبياتُ آلِ مُحَرِّقٍ", [["11010", "faʿūlun"], ["1101010", "mafāʿīlun"], ["1101", "faʿūlu (qabḍ)"], ["110110", "mafāʿilun (qabḍ)"]]],
    ["ʿajuz", "بِها اللُؤمُ ثاوٍ لا يَروحُ وَلا يَغدو", [["11010", "faʿūlun"], ["110110", "mafāʿilun (qabḍ)"], ["1101", "faʿūlu (qabḍ)"], ["1101010", "mafāʿīlun"]]],
  ];
  rows.forEach((r, k) => {
    const y = 3.42 + k * 0.76;
    text(s, r[0], 0.7, y + 0.1, 0.55, 0.3, { size: 12, bold: true, color: WHITE });
    r[2].forEach((q, i) => {
      const x = 1.3 + (3 - i) * 1.3;                  // the first foot is on the right
      box(s, x, y, 1.2, 0.34, q[0], { fill: TEAL, line: TEAL, color: WHITE, size: 12, bold: true, round: true });
      text(s, q[1], x - 0.05, y + 0.36, 1.3, 0.25, { size: 10, color: "CADCE3", align: "center" });
    });
    text(s, r[1], 6.45, y + 0.02, 3.0, 0.45, { size: 13, color: WHITE, font: AR, align: "right", rtl: true });
  });
  text(s, "1 = moving letter, 0 = resting letter; feet are read from right to left; qabḍ is a permitted change (zihāf).", 0.7, 4.88, 8.6, 0.22, { size: 10, color: "CADCE3" });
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
  const s = content("The baseline: Shaer", "Shaer is our base paper. It takes Yehia-7B-preview, an Arabic language model, and fine-tunes it with QLoRA on poems with descriptions. The prompt names a meter sub-form, a number of half-lines and a topic. The authors evaluate meter with a BiLSTM classifier from earlier work, and they release their poems and adapters, including some trained with reinforcement learning against that same classifier. The training data is a corpus of 116,032 classical Arabic poems from the Ashaar collection, described on the next slide.", "Baseline");
  const items = [
    ["Model", "Yehia-7B-preview (7B Arabic LLM), loaded in 4-bit"], ["Adapter", "QLoRA, rank 64, all linear layers; the base weights are frozen"],
    ["Prompt", "Meter, form, number of half-lines and a topic description"], ["Training", "2 epochs, 4,236 steps, completion-only loss, packed 1,024-token sequences"],
    ["Evaluation", "BiLSTM meter classifier, exact length, count adherence"], ["Data", "116,032 classical Arabic poems (Ashaar), up to 20 bayts, each with an LLM-written topic description"],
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

// ================================================================== 8b dataset
{
  const s = content("The dataset: classical Arabic poems", "The data is the corpus behind Shaer: 116,032 classical Arabic poems from the Ashaar collection, each with at most twenty bayts and a topic description written by a language model. It was split about 94, 3 and 3 percent into 109,070 training poems and 3,481 evaluation and 3,481 test poems, stratified by meter, form and length, so the test set has the same make-up as the training set. Each prompt states the base meter, the form, the number of half-lines and the topic. There are 13 base meters and four forms: complete, tamm, in 96 percent of the poems, and the shortened majzu, mukhalla and ahadh forms. The poems are unequal in two ways. Three meters, al-Tawil, al-Kamil and al-Basit, make up 58 percent of the poems, while al-Hazaj and al-Madid have about half a percent each. And short poems dominate: 48 percent have one to three bayts, and the commonest length is two bayts, 29 percent. The texts are typed with few vowel marks: the mean share of letters with a vowel mark is 0.30 in the test poems. The meter and form labels were scraped, so some are wrong; this is why the acceptance rates of the verifier on human poems are lower bounds.", "Baseline");
  const stats = [["116,032", "classical Arabic poems (Ashaar collection)"], ["13 + 4", "base meters and forms"], ["1 to 20", "bayts per poem, topic description for each"], ["94 / 3 / 3", "% split: 109,070 train, 3,481 eval, 3,481 test"]];
  stats.forEach((q, i) => statBoxFn(s, 0.5 + i * 2.28, 1.1, 2.13, q[0], q[1], i === 0 ? TEAL : INK));
  s.addChart(pres.charts.BAR, [{ name: "Share of training poems (%)", labels: ["Tawil", "Kamil", "Basit", "Wafir", "Khafif", "Sari", "Mutaqarib", "Ramal", "Rajaz", "Munsarih", "Mujtath", "Hazaj", "Madid"], values: [24.2, 18.7, 15.2, 9.8, 8.5, 6.2, 4.5, 4.0, 4.0, 2.4, 1.8, 0.5, 0.5] }], Object.assign(chartBase(), {
    x: 0.4, y: 2.4, w: 5.7, h: 2.75, barDir: "col", chartColors: [TEAL], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 9, catAxisLabelFontSize: 9, valAxisMaxVal: 30, valAxisMinVal: 0, showLegend: false,
    showTitle: true, title: "Meters in the training split (% of 109,070 poems)", barGapWidthPct: 40,
  }));
  box(s, 6.3, 2.4, 3.2, 2.75, "", { fill: TINT, round: true });
  text(s, "What kind of poetry", 6.45, 2.47, 2.9, 0.28, { size: 13, bold: true, color: TEAL });
  bullets(s, ["Classical metrical verse: bayts of two half-lines, one rhyme letter", "Mostly complete form (96%); majzūʾ 3.6%", "Short poems dominate: 48% have 1-3 bayts; 15% have 11-20", "Few vowel marks (coverage 0.30); labels scraped, so noisy"], 6.45, 2.8, 2.95, 2.3, { size: 11, gap: 3 });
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
  const s = content("E0 and E2 reproduce; E1 and E3 do not", "The released poems E0 reproduce the published numbers exactly, so the evaluation code and the BiLSTM behave as described. The untuned model E2 lands within half a point of the paper on base-meter accuracy. But new poems from the released adapter, E1, and our re-training, E3, score about 15 points lower on base-meter accuracy, while their length metrics match the paper. E1 and E3 agree with each other, which points to the generation pipeline and not the weights. We name three candidates: precision, inference engine, and checkpoint. E2 is the untuned base model from the baseline summary of 18 November, which matches the paper.", "Baseline");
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
  const s = content("The gap and our two ideas", "Shaer's metric is a classifier that answers: which meter is this line closest to? For generated text that question always has a confident answer, even when the line is broken. So we ask whether the metric is valid, and we build a rule-based verifier that can say no, explain why, and point to the broken foot. Idea one uses it while the model writes, idea two uses it to label the training data with the rhyme letter.", "Method overview");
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
  text(s, "Name the rhyme letter of each poem in its training prompt, so the model learns to follow a requested rhyme.", 5.4, 3.95, 3.9, 0.95, { size: 13 });
}

// ================================================================== 12b idea 1 diagram
{
  const s = content("Idea 1: the verifier inside the generation loop", "This diagram contrasts the released Shaer model with our change. At the top, the model reads the prompt and writes the whole poem in one pass; nothing checks the meter, the rhyme or the length. Below, the model is exactly the same: Yehia-7B-preview with the released Shaer adapter, in grey. What we add is in colour. The poem is written one half-line at a time. The prompt plus the lines accepted so far goes to the model, which samples a candidate half-line. Our verifier, from M1, checks the candidate against the whole poem so far: the meter and form, the allowed arud and darb pair, the same darb as the earlier bayts, the rhyme letter fixed by the first bayt, and no repeated rhyme word. If the candidate adds no new defect, it is accepted and appended to the poem, and the loop continues with the next half-line. If it does, the model samples again, up to R rounds; if no candidate passes, the one with the fewest defects is kept. After exactly the requested number of half-lines, the poem is finished. The model itself is never retrained.", "Method overview");
  text(s, "Shaer as released (E1)", 0.5, 1.05, 3.0, 0.28, { size: 12, bold: true, color: MUTED });
  box(s, 0.5, 1.35, 1.7, 0.62, "Prompt", { fill: GREYBOX, size: 12 });
  box(s, 2.5, 1.35, 2.3, 0.62, "Yehia-7B + Shaer adapter", { fill: GREYBOX, size: 12, bold: true });
  box(s, 5.1, 1.35, 1.9, 0.62, "Whole poem", { fill: GREYBOX, size: 12 });
  arrow(s, 2.2, 1.66, 2.5, 1.66); arrow(s, 4.8, 1.66, 5.1, 1.66);
  text(s, "One pass, no check: meter, rhyme and length can break", 7.2, 1.35, 2.3, 0.62, { size: 11, color: RED, valign: "middle" });
  box(s, 0.5, 2.1, 0.22, 0.2, "", { fill: GREYBOX }); text(s, "unchanged Shaer model", 0.8, 2.08, 2.0, 0.25, { size: 10, color: MUTED });
  box(s, 2.9, 2.1, 0.22, 0.2, "", { fill: TEAL }); text(s, "our addition (in colour)", 3.2, 2.08, 2.0, 0.25, { size: 10, color: MUTED });
  // ours: main row
  box(s, 0.5, 2.5, 1.7, 0.85, "Prompt + lines accepted so far", { fill: GOLD, size: 11, bold: true, color: INK });
  box(s, 2.5, 2.5, 1.9, 0.85, "Yehia-7B + same adapter (unchanged)", { fill: GREYBOX, size: 11, bold: true });
  box(s, 4.65, 2.5, 1.5, 0.85, "k candidate half-lines, sampled", { fill: GREYBOX, size: 11 });
  box(s, 6.45, 2.5, 3.05, 1.45, "", { fill: TEAL, round: true });
  text(s, "Verifier (M1)", 6.6, 2.55, 2.8, 0.28, { size: 13, bold: true, color: WHITE });
  text(s, "meter and form\narud / darb pair, same darb\nrhyme letter fixed by bayt 1\nno repeated rhyme word\nAdds no new defect?", 6.6, 2.85, 2.8, 1.05, { size: 11, color: WHITE });
  arrow(s, 2.2, 2.92, 2.5, 2.92); arrow(s, 4.4, 2.92, 4.65, 2.92); arrow(s, 6.15, 2.92, 6.45, 2.92);
  // outcomes
  box(s, 4.5, 4.25, 2.7, 0.75, "No: sample again (up to R rounds), then keep the fewest defects", { fill: AMBER, color: WHITE, size: 11, round: true });
  box(s, 7.5, 4.25, 2.0, 0.75, "Yes: keep the line, add it to the poem", { fill: GREEN, color: WHITE, size: 11, round: true });
  arrow(s, 7.0, 3.95, 7.0, 4.25, MUTED); arrow(s, 8.9, 3.95, 8.9, 4.25, MUTED);
  poly(s, [[4.5, 4.62], [3.45, 4.62], [3.45, 3.35]], AMBER);
  poly(s, [[8.5, 5.0], [8.5, 5.12], [1.35, 5.12], [1.35, 3.35]], GREEN);
  text(s, "next half-line, until exactly n are written", 1.5, 4.68, 2.4, 0.4, { size: 10, color: GREEN });
}

// ================================================================== 12c idea 2 diagram
{
  const s = content("Idea 2: the rhyme letter in the training prompt", "This diagram contrasts the released Shaer recipe with our change. At the top, the recipe that gave E3: the corpus poems with their prompts train a QLoRA adapter on Yehia-7B-preview, and at test time the prompt does not mention a rhyme. Below, the model, the recipe and the number of steps are exactly the same, in grey. What changes is the data, in colour. The verifier from M1 reads every poem of the corpus and finds its rhyme letter, the rawi. Every training prompt then gets one extra line, rhyme letter followed by that letter, before the topic line. The poem itself is unchanged. The training is the baseline recipe. At test time the prompt asks for the rhyme letter of the human poem written for the same prompt, and the model writes one ordinary sample, with no search and no selection. We compare it with E3 on the same 3,481 prompts, and measure how often the requested rhyme letter is followed. In this study it was trained to about 47 percent.", "Method overview");
  text(s, "Shaer recipe (E3)", 0.5, 1.05, 3.0, 0.28, { size: 12, bold: true, color: MUTED });
  const w = 1.64, g = 0.2;
  const top = ["Corpus poems with their prompts", "QLoRA training (baseline recipe)", "Adapter E3", "Test prompt, no rhyme requested", "One sample per prompt"];
  top.forEach((t, i) => { const x = 0.5 + i * (w + g); box(s, x, 1.35, w, 0.7, t, { fill: GREYBOX, size: 11, bold: i === 1 }); if (i < 4) arrow(s, x + w, 1.7, x + w + g, 1.7); });
  box(s, 0.5, 2.25, 0.22, 0.2, "", { fill: GREYBOX }); text(s, "unchanged: model, recipe, steps", 0.8, 2.23, 2.4, 0.25, { size: 10, color: MUTED });
  box(s, 3.4, 2.25, 0.22, 0.2, "", { fill: TEAL }); text(s, "our addition (in colour)", 3.7, 2.23, 2.0, 0.25, { size: 10, color: MUTED });
  text(s, "Idea 2: variant 2a", 0.5, 2.6, 3.0, 0.28, { size: 12, bold: true, color: TEAL });
  const bot = [["Corpus poems", GREYBOX, INK], ["Verifier (M1): rhyme letter (rawi) of each poem", TEAL, WHITE], ["Prompt + new line 'rhyme letter: X', same poem", GOLD, INK], ["Same QLoRA training and model (unchanged)", GREYBOX, INK], ["Adapter 2a", GREYBOX, INK]];
  bot.forEach((b, i) => { const x = 0.5 + i * (w + g); box(s, x, 2.95, w, 0.95, b[0], { fill: b[1], color: b[2], size: 11, bold: i === 1 || i === 2 }); if (i < 4) arrow(s, x + w, 3.42, x + w + g, 3.42); });
  poly(s, [[0.5 + 4 * (w + g) + w / 2, 3.9], [0.5 + 4 * (w + g) + w / 2, 4.15]], MUTED);
  box(s, 5.3, 4.15, 4.2, 0.62, "Test: the prompt asks for the rhyme letter of the human poem; one sample; compare with E3", { fill: GOLD, size: 11, color: INK, bold: true, round: true });
  box(s, 0.5, 4.15, 4.5, 0.62, "", { fill: INK, round: true });
  text(s, "The only change to the data, one added line:", 0.65, 4.18, 4.2, 0.25, { size: 10, color: "CADCE3" });
  text(s, "حرف الروي: ر", 0.65, 4.42, 4.2, 0.32, { size: 16, color: GOLD, font: AR, align: "right", rtl: true });
  text(s, "Same model and recipe, 2 epochs: only the training data changes", 0.5, 4.88, 9, 0.25, { size: 11, color: MUTED });
}

// ================================================================== 13 M0
{
  const s = content("M0: the headroom audit", "M0 asks how much room the released poems leave, using only simple and transparent checks on the written text. It checks the number of half-lines against the request, the share of bayts the BiLSTM puts in the requested meter, a written-form heuristic for the rhyme letter, and how many vowel marks the text carries. These are the results from the M0 report on Drive for the human poems and for E0, E1, E2 and E3. Rhyme is the clearest gap: about 43 percent of the generated poems keep one rhyme letter against 94.7 percent of human poems. E2, the untuned base model, is taken from the baseline summary of 18 November, which has no rhyme heuristic, so it is not in the chart.", "M0");
  bullets(s, [
    "Length: exact, too short, too long, odd last half-line",
    "Meter: BiLSTM verdict per bayt",
    "Rhyme: a written-form heuristic of the rhyme letter (not the verifier)",
    "Diacritics: share of letters that carry vowel marks",
    "Systems: human poems, E0, E1 and E3 (E2 only where the baseline summary has the figure)",
  ], 0.5, 1.2, 4.2, 3.6, { size: 13 });
  s.addChart(pres.charts.BAR, [{ name: "One rhyme letter (%)", labels: ["Human", "E0", "E1", "E3"], values: [94.73, 43.81, 42.0, 42.59] }], Object.assign(chartBase(), {
    x: 4.9, y: 1.1, w: 4.7, h: 2.55, barDir: "col", chartColors: [TEAL], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMaxVal: 110, valAxisMinVal: 0, showLegend: false,
    showTitle: true, title: "Poems keeping one rhyme letter (heuristic, %)", barGapWidthPct: 50,
  }));
  statBoxFn(s, 4.9, 3.8, 2.2, "15.4%", "E0 poems too long (E1 17.0%, E3 11.4%)", RED);
  statBoxFn(s, 7.25, 3.8, 2.25, "0.42", "mean diacritic coverage (human 0.30)", AMBER);
  text(s, "E2 (untuned base): exact length 42.3%, meter conformity 0.14 (18 November baseline summary)", 0.5, 4.95, 9, 0.25, { size: 10, color: MUTED });
}

// ================================================================== 14 M0 findings
{
  const s = content("M0 findings: three problems, and one conclusion", "Length: 83.4 percent of E0 poems have the exact length, 15.4 percent are too long. E1 and E3 are similar. E2, the untuned base model from the 18 November baseline summary, has the exact length in only 42 percent of poems and a conformity of 0.14. The M0 audit has no other figures for E2, so its other cells are empty. Rhyme: about 43 percent of generated poems keep one rhyme letter against 94.7 percent of human poems. Meter by the BiLSTM: 84 percent of E0 poems have every bayt on target but only about half for E1 and E3. Diacritics: the models write more vowel marks than the human poems, so their own marks can be tested against the meter. The conclusion is that rhyme is the largest unmeasured weakness and that meter needs a real check.", "M0");
  table(s, [["Per cent of poems", "Human", "E0", "E1", "E3", "E2"],
    ["Exact length", "100", "83.4", "82.1", "85.3", "42.3"],
    ["Too long", "0", "15.4", "17.0", "11.4", "-"],
    ["One rhyme letter (heuristic)", "94.7", "43.8", "42.0", "42.6", "-"],
    ["Meter conformity (BiLSTM, mean)", "0.95", "0.91", "0.66", "0.63", "0.14"],
    ["Every bayt on target (BiLSTM)", "94.3", "84.3", "52.4", "48.8", "-"],
    ["More than one meter across bayts", "3.9", "15.5", "45.3", "48.7", "-"],
    ["Strict form, heuristic", "90.1", "40.4", "26.2", "25.5", "-"],
    ["Diacritic coverage (mean)", "0.30", "0.42", "0.42", "0.41", "-"]], 0.5, 1.1, 9, [3.4, 1.12, 1.12, 1.12, 1.12, 1.12], { size: 12, rowH: 0.31 });
  box(s, 0.5, 4.1, 9, 0.62, "Conclusion: rhyme is the largest unmeasured weakness, and a real prosodic check is needed for meter. That is M1.", { fill: INK, color: WHITE, size: 15, round: true });
  text(s, "E2 is the untuned base model (18 November baseline summary); the M0 audit has no other figures for it", 0.5, 4.85, 9, 0.25, { size: 10, color: MUTED });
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
  const s = content("M1 validation: acceptance and rejection", "We validated on human poems as positives and on systematically broken copies as negatives: a letter dropped, a word dropped, a word added, a word swapped. The margin trades acceptance of real poems against rejection of broken ones and against how many other meters also accept a hemistich. The curve has no sharp knee. We chose 1.5 on the eval split and report test numbers. The stat boxes come from the M1 report on Drive, which validates 1,000 eval and 1,000 test poems: 86.7 percent of eval hemistichs and 87.9 percent of test hemistichs accepted; 72.1 and 71.5 percent of broken copies rejected; 100 percent of planted rhyme breaks flagged; 90.6 and 92.6 percent of human poems pass the rhyme check. The curve is from the full test split. The same report compares the verifier with the BiLSTM on released poems: the BiLSTM accepts 95.6 percent of E0 bayts, the verifier 55.7 percent with the vowels ignored and 42.5 percent with them counted, and 24 to 47 percent of the bayts the BiLSTM accepts have a hemistich with no reading at all in the meter; for human poems the figures are 96.7, 85.2 and 84.4 percent, and 4 to 8 percent. Dropping a letter often drops a long vowel, which the permitted changes license, so that row understates the verifier's sensitivity.", "M1");
  s.addChart(pres.charts.LINE, [
    { name: "Human hemistichs accepted (%)", labels: ["0.5", "1.0", "1.5", "2.0", "3.0", "none"], values: [85.7, 86.52, 87.1, 87.51, 88.61, 91.05] },
    { name: "Broken copies rejected (%)", labels: ["0.5", "1.0", "1.5", "2.0", "3.0", "none"], values: [74.72, 72.87, 71.89, 71.04, 67.93, 59.8] },
  ], Object.assign(chartBase(), { x: 0.4, y: 1.15, w: 5.8, h: 3.9, chartColors: [TEAL, RED], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 6, valAxisMinVal: 50, valAxisMaxVal: 100, showLegend: true, legendPos: "b", showTitle: true, title: "By margin (full test split, repository validation)" }));
  statBoxFn(s, 6.5, 1.2, 3.0, "87.9%", "human test hemistichs accepted (1,000 poems, margin 1.5)", GREEN);
  statBoxFn(s, 6.5, 2.5, 3.0, "71.5%", "broken copies rejected (word added 99.7%)", TEAL);
  statBoxFn(s, 6.5, 3.8, 3.0, "100%", "planted rhyme breaks flagged; 92.6% of human poems pass rhyme", GREEN);
}

// ================================================================== 17b M1 vs BiLSTM
{
  const s = content("M1 against the BiLSTM, bayt by bayt", "The M1 report on Drive compares the verifier with the BiLSTM on the bayts of released E0 poems and of human poems, with the written vowels ignored, called bare, and with them binding. The BiLSTM accepts 95.6 percent of the E0 bayts. The verifier accepts 55.7 percent with the vowels ignored and 42.5 percent with them counted, and the agreement is almost nil, kappa 0.05 to 0.08. Among the bayts the BiLSTM accepts, 24 percent, or 47 percent in binding mode, have a hemistich with no reading in the requested meter at all, whatever the margin. For human poems the BiLSTM and the verifier are close, 96.7 against 84 to 85 percent, and only 4 to 8 percent of the BiLSTM-accepted bayts have no reading. The right table lists why the verifier rejects the bayts that the BiLSTM accepts: mostly a hemistich with no reading in any meter, then one that scans only in another meter or form.", "M1");
  table(s, [["Poems", "Bayts", "BiLSTM", "Verifier", "Kappa", "No reading*"], ["E0, binding", "5,601", "95.6%", "42.5%", "0.054", "47.4%"], ["E0, bare", "5,601", "95.6%", "55.7%", "0.082", "24.3%"], ["Human, binding", "5,408", "96.7%", "84.4%", "0.170", "8.4%"], ["Human, bare", "5,408", "96.7%", "85.2%", "0.185", "4.3%"]], 0.5, 1.2, 5.0, [1.3, 0.7, 0.75, 0.75, 0.65, 0.85], { size: 11, rowH: 0.4 });
  text(s, "* share of the BiLSTM-accepted bayts with a hemistich that has no reading at all in the requested meter (any form, any cost; independent of the margin)", 0.5, 3.3, 5.0, 0.7, { size: 10, color: MUTED });
  table(s, [["Why the verifier rejects what the BiLSTM accepts (E0, binding)", "Share"], ["Ajuz: no reading in any meter", "38.5%"], ["Sadr: no reading in any meter", "31.4%"], ["Ajuz: scans only in another meter or form", "19.2%"], ["Sadr: scans only in another meter or form", "13.2%"], ["In the meter, but another meter is far more natural", "about 5%"], ["Arud and darb not a permitted pair", "1.6%"]], 5.7, 1.2, 3.8, [3.0, 0.8], { size: 11, rowH: 0.4, align: "left" });
  box(s, 0.5, 4.15, 9, 0.8, "The BiLSTM accepts almost every bayt; for released poems the verifier agrees on only 43 to 56%, and many of the rest have no reading at all in the meter.", { fill: INK, color: WHITE, size: 13, round: true });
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
  const s = content("M3 results: the classifier hides the gap", "The BiLSTM accepts 95 percent of the released Shaer bayts, close to the 97 percent it accepts for human poems. The verifier accepts only 54 percent of the Shaer bayts against 82 percent of the human bayts. At poem level, only 9 percent of the released poems are strictly valid, against 55 percent of human poems. The paired difference is 46 points with a confidence interval that excludes zero. Our own generation E1 and our re-training E3 are lower still: 5.2 and 5.3 percent strictly valid, 50 points below the human poems. The controls behave as intended. The M3 report on Drive does not include E2.", "M3");
  const L = ["Human", "E0 released", "E1 adapter", "E3 re-trained"];
  s.addChart(pres.charts.BAR, [
    { name: "BiLSTM bayts accepted", labels: L, values: [97.30, 95.37, 82.07, 79.6] },
    { name: "Verifier bayts accepted", labels: L, values: [82.09, 53.78, 44.20, 41.9] },
    { name: "Strictly valid poems", labels: L, values: [54.93, 8.99, 5.17, 5.3] },
  ], Object.assign(chartBase(), { x: 0.4, y: 1.1, w: 6.1, h: 3.95, barDir: "col", barGrouping: "clustered", chartColors: [MUTED, TEAL, GOLD], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", valAxisMaxVal: 110, valAxisMinVal: 0, showLegend: true, legendPos: "b", showTitle: true, title: "Letters mode, margin 1.5 (%)", barGapWidthPct: 35 }));
  statBoxFn(s, 6.7, 1.2, 2.8, "-45.9 pts", "strict validity, E0 minus human [-47.7, -44.2]", RED);
  statBoxFn(s, 6.7, 2.5, 2.8, "-49.7 pts", "strict validity, E3 minus human [-51.3, -48.0]", RED);
  statBoxFn(s, 6.7, 3.8, 2.8, "37.5%", "E3 poems pass the rhyme check (human 93.1%)", AMBER);
}

// ================================================================== 21 M3 findings by length + controls
{
  const s = content("M3 findings: length, vowels, and the controls", "Strict validity falls with length for every system, but the generated poems collapse much faster: E0 goes from 17.5 percent for 1 to 3 bayts to zero for 11 to 20 bayts, E3 from 10.2 to zero, while human poems keep 25 percent. In binding mode, where the model's own vowel marks count, half to 58 percent of generated bayts have no reading at all. The controls pass: judged against the wrong meter, none of the human poems pass the meter check; with mixed rhymes, only 0.3 percent pass the rhyme check. E1 and E3 are almost identical on every verifier measure.", "M3");
  s.addChart(pres.charts.LINE, [
    { name: "Human", labels: ["1-3", "4-6", "7-10", "11-20"], values: [70.5, 50.19, 41.44, 25.42] },
    { name: "E0 released", labels: ["1-3", "4-6", "7-10", "11-20"], values: [17.51, 2.24, 0.63, 0.0] },
    { name: "E1 adapter", labels: ["1-3", "4-6", "7-10", "11-20"], values: [10.13, 1.24, 0.21, 0.0] },
    { name: "E3 re-trained", labels: ["1-3", "4-6", "7-10", "11-20"], values: [10.19, 1.61, 0.0, 0.0] },
  ], Object.assign(chartBase(), { x: 0.4, y: 1.1, w: 5.2, h: 3.95, chartColors: [MUTED, TEAL, GOLD, RED], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 6, valAxisMinVal: 0, valAxisMaxVal: 80, showLegend: true, legendPos: "b", showTitle: true, title: "Strictly valid poems by requested length (%)" }));
  table(s, [["Check", "Result"], ["Wrong-meter control: meter passes", "0.00%"], ["Mixed-rhyme control: rhyme passes", "0.27%"], ["Binding mode, strictly valid: E0 / E1 / E3", "5.1 / 3.1 / 3.2%"], ["Binding mode, bayts with no reading: E0 / E1 / E3", "50.1 / 57.0 / 58.5%"], ["Human poems, binding: strictly valid", "52.5%"]], 5.8, 1.3, 3.7, [2.55, 1.15], { size: 11, rowH: 0.45 });
}

// ================================================================== 21b M3 margin + rhyme faults
{
  const s = content("M3: how the margin and the rhyme faults matter", "On the left, the margin changes the level but not the picture. Even with no margin at all, the most generous reading, E0 reaches only 13.6 percent strictly valid, E1 8.9 and E3 9.6, against 69.7 for human poems. The margin is therefore not what makes the generated poems fail. On the right are the rhyme and form faults as a share of poems. The wrong rhyme letter is by far the most common fault in the generated poems, 52 to 54 percent against 3.5 percent in human poems. Then come ridf and taasis inconsistencies, length errors, which are 15 to 18 percent, and darb form changes, about 8 to 9 percent, against 1.4 in human poems.", "M3");
  table(s, [["Strict % / bayts on meter %", "1.0", "1.5", "3.0", "none"], ["Human", "51.0 / 80.1", "54.9 / 82.1", "66.0 / 87.0", "69.7 / 88.9"], ["E0", "8.4 / 51.7", "9.0 / 53.8", "11.9 / 61.3", "13.6 / 65.5"], ["E1", "4.9 / 42.3", "5.2 / 44.2", "6.9 / 51.3", "8.9 / 56.1"], ["E3", "4.6 / 39.6", "5.3 / 41.9", "7.8 / 49.8", "9.6 / 55.0"], ["Wrong-meter control", "0.0 / 0.5", "0.0 / 0.6", "0.5 / 2.0", "1.7 / 6.1"]], 0.5, 1.2, 4.7, [1.5, 0.8, 0.8, 0.8, 0.8], { size: 10, rowH: 0.42 });
  text(s, "Margin sensitivity, letters mode: strictly valid poems / bayts on meter", 0.5, 3.8, 4.7, 0.4, { size: 11, color: MUTED });
  table(s, [["% of poems", "Human", "E0", "E1", "E3"], ["Wrong rhyme letter", "3.5", "52.1", "54.0", "53.3"], ["Ridf inconsistent", "3.3", "29.9", "34.8", "31.7"], ["Taasis inconsistent", "2.6", "13.0", "13.2", "13.7"], ["Israf (vowel change)", "0.7", "8.7", "7.9", "7.4"], ["Itaa (repeated rhyme word)", "4.2", "7.7", "7.4", "8.2"], ["Darb form changes", "1.4", "8.1", "8.9", "8.9"], ["Wrong length", "0", "16.6", "17.9", "14.7"]], 5.4, 1.15, 4.1, [1.65, 0.65, 0.6, 0.6, 0.6], { size: 10, rowH: 0.35 });
  box(s, 0.5, 4.3, 9, 0.65, "The margin is not what fails the generated poems: with no margin at all E0 reaches 13.6% (human 69.7%). The wrong rhyme letter is the commonest fault.", { fill: INK, color: WHITE, size: 13, round: true });
}

// ================================================================== 21c M3 by meter
{
  const s = content("M3 by meter: strictly valid poems", "By meter, the human poems are valid in 25 to 66 percent of poems, depending on the meter, with al-Tawil the easiest. The generated poems stay far below. E0, the released poems, reaches 14.6 percent for al-Tawil and 7.4 for al-Kamil; E3, our re-training, 9.3 and 4.0. For some of the smaller meters the numbers are tiny: al-Madid has 17 poems, al-Hazaj 18 and al-Mujtath 61, so their rates are noisy. The chart shows the eight largest meters. Three meters, al-Mudari, al-Muqtadab and al-Mutadarik, occur in the controls but not in the test poems.", "M3");
  const L = ["Tawil", "Kamil", "Basit", "Wafir", "Khafif", "Sari", "Mutaqarib", "Ramal"];
  s.addChart(pres.charts.BAR, [
    { name: "Human", labels: L, values: [65.64, 59.48, 61.25, 60.88, 50.85, 39.35, 33.97, 25.36] },
    { name: "E0 released", labels: L, values: [14.63, 7.4, 9.07, 9.41, 7.8, 5.09, 7.69, 2.17] },
    { name: "E3 re-trained", labels: L, values: [9.27, 4.01, 6.43, 4.71, 2.71, 2.31, 5.13, 1.45] },
  ], Object.assign(chartBase(), { x: 0.4, y: 1.1, w: 6.6, h: 3.9, barDir: "col", barGrouping: "clustered", chartColors: [MUTED, TEAL, RED], showValue: false, valAxisMaxVal: 80, valAxisMinVal: 0, showLegend: true, legendPos: "b", showTitle: true, title: "Strictly valid poems by meter, letters mode (%)", barGapWidthPct: 40 }));
  table(s, [["Meter", "Poems", "E0 bayts on meter %"], ["Tawil", "841", "71.4"], ["Kamil", "649", "53.1"], ["Basit", "529", "56.8"], ["Wafir", "340", "52.3"], ["Khafif", "295", "50.3"], ["Rajaz", "137", "31.9"], ["Madid", "17", "37.9"]], 7.2, 1.2, 2.3, [0.8, 0.6, 0.9], { size: 10, rowH: 0.4 });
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

// ================================================================== 24 M4 results (test)
{
  const s = content("M4 result: search beats best-of-N at equal compute", "These are the results on the full test split: 3,481 prompts, letters mode, margin 1.5. The search run is the one the pre-registered rule chose: one candidate per round, up to eight rounds. One sample from the model is strictly valid in 5.6 percent of poems; best-of-2 reaches 10.0 and best-of-4 16.2. The search reaches 67.3 percent, and it does so with about half of the tokens of best-of-4: 325 tokens per prompt against 646. The paired difference to best-of-4 is 51.2 points with an interval from 49.3 to 53.0, and McNemar counts 1,867 poems that only the search gets right against 86 that only best-of-4 gets right. The search also fixes the length by construction, 100 percent exact, and raises the rhyme pass rate from 37 to 82 percent. The BiLSTM metric of the paper agrees: bayts on target go from 81.8 to 94.1 percent. Best-of-2 is the matched budget (ratio 0.997): the difference is 57.3 points.", "M4");
  s.addChart(pres.charts.BAR, [{ name: "Strictly valid (%)", labels: ["I0 single", "Best-of-2", "Best-of-4", "Search k=1 R=8"], values: [5.6, 10.0, 16.2, 67.3] }], Object.assign(chartBase(), {
    x: 0.4, y: 1.1, w: 4.7, h: 3.2, barDir: "col", chartColors: [TEAL], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMaxVal: 80, valAxisMinVal: 0, showLegend: false,
    showTitle: true, title: "Strictly valid poems, test split (%)", barGapWidthPct: 50,
  }));
  table(s, [["Test, 3,481 prompts", "I0", "Best-of-4", "Search"], ["Tokens per prompt", "162", "646", "325"], ["Exact length %", "81.5", "88.5", "100"], ["Meter valid %", "9.1", "21.8", "80.8"], ["Rhyme valid %", "36.9", "56.9", "81.6"], ["BiLSTM bayts %", "81.8", "87.4", "94.1"], ["Strict, no margin %", "9.5", "22.1", "74.0"], ["Strict, binding %", "2.9", "8.2", "19.3"]], 5.3, 1.2, 4.2, [1.7, 0.7, 0.95, 0.85], { size: 11, rowH: 0.34 });
  box(s, 0.5, 4.45, 9, 0.55, "Against best-of-4: +51.2 points [49.3, 53.0] with half the tokens; McNemar 1,867 vs 86", { fill: INK, color: WHITE, size: 14, round: true });
}

// ================================================================== 24b M4 development sweep
{
  const s = content("M4 development sweep: 400 eval prompts", "The development sweep ran on 400 seeded eval prompts. The 16-sample run gives I0 and best-of-2, 4, 8 and 16. The six search runs differ in the number of candidates per round and the number of rounds. All search runs with eight tries per half-line, k1 r8, k4 r2 and k8 r1, reach 66 to 68 percent; four tries give 41 to 45 percent. The pre-registered rule takes the search run with the highest strict validity within the token budget of best-of-4. K4 r2 used 656 tokens, above the 614 of best-of-4, so the rule chose k1 r8, which used only 318. The run checked in binding mode, k4 r2 b, trades letters validity, 41 percent, for binding validity, 50.5 percent against 22.5 percent for the same settings checked in letters mode.", "M4");
  const labs = ["I0", "BoN-2", "BoN-4", "BoN-8", "BoN-16", "k1 r4", "k1 r8", "k4 r1", "k4 r2", "k8 r1", "k4 r2 b"];
  s.addChart(pres.charts.BAR, [
    { name: "Best-of-N", labels: labs, values: [5.5, 11.0, 16.0, 25.5, 36.8, 0, 0, 0, 0, 0, 0] },
    { name: "Hemistich search", labels: labs, values: [0, 0, 0, 0, 0, 45.0, 66.5, 41.2, 68.0, 68.2, 41.0] },
  ], Object.assign(chartBase(), { x: 0.4, y: 1.1, w: 6.2, h: 3.9, barDir: "col", barGrouping: "stacked", chartColors: [MUTED, TEAL], showValue: true, dataLabelPosition: "inEnd", dataLabelColor: WHITE, dataLabelFormatCode: "0;;;", valAxisMaxVal: 80, valAxisMinVal: 0, showLegend: true, legendPos: "b", showTitle: true, title: "Strictly valid, letters mode (%), 400 eval prompts", barGapWidthPct: 40 }));
  table(s, [["Run", "Tokens", "Strict %"], ["I0", "157", "5.5"], ["Best-of-4", "614", "16.0"], ["k1 r4", "271", "45.0"], ["k1 r8 (chosen)", "318", "66.5"], ["k4 r2", "656", "68.0"], ["k8 r1", "1,196", "68.2"], ["k4 r2 b: binding", "673", "50.5"]], 6.8, 1.2, 2.7, [1.4, 0.65, 0.65], { size: 11, rowH: 0.33 });
  text(s, "Chosen by the pre-registered rule: highest strict validity within the budget of best-of-4.", 6.8, 4.15, 2.7, 0.9, { size: 11, color: MUTED });
}

// ================================================================== 24c M4 length, quality, cost
{
  const s = content("M4: where search helps, what it costs, and quality", "By requested length, the single sample and best-of-4 fall to nearly zero for long poems: best-of-4 gets 0.2 percent of the 11 to 20 bayt poems right. The search stays at 66 percent for them, because it checks every half-line as it writes. The cost: the search needs 11.9 GPU seconds per prompt against 9.1 for best-of-4 and 2.3 for one sample, because it re-encodes the context for every half-line: 3,588 context tokens per prompt against 731. It generates half the tokens of best-of-4, so a production implementation with prefix caching would be cheaper. The quality measures do not change: distinct-2 82.4 against 82.4 to 82.6, repeated half-lines 0.8 against 1.0 percent, copying from the training poems 0.12 percent for all. About 34 percent of the search poems contain a half-line where no candidate passed, and those are not valid; the first candidate passes 60 percent of the time.", "M4");
  s.addChart(pres.charts.LINE, [
    { name: "I0", labels: ["1-3", "4-6", "7-10", "11-20"], values: [10.61, 1.74, 0.63, 0.0] },
    { name: "Best-of-4", labels: ["1-3", "4-6", "7-10", "11-20"], values: [30.22, 5.96, 2.11, 0.19] },
    { name: "Search k1 r8", labels: ["1-3", "4-6", "7-10", "11-20"], values: [70.02, 63.48, 65.75, 66.17] },
  ], Object.assign(chartBase(), { x: 0.4, y: 1.1, w: 4.9, h: 3.9, chartColors: [MUTED, GOLD, TEAL], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 6, valAxisMinVal: 0, valAxisMaxVal: 80, showLegend: true, legendPos: "b", showTitle: true, title: "Strictly valid by requested length, test (%)" }));
  table(s, [["Test split", "I0", "Best-of-4", "Search"], ["GPU s per prompt", "2.3", "9.1", "11.9"], ["Context tokens encoded", "183", "731", "3,588"], ["Distinct-2", "82.6", "82.4", "82.4"], ["Repeated half-lines %", "1.03", "0.79", "0.80"], ["Copied from train %", "0.12", "0.12", "0.12"], ["First candidate passes %", "-", "-", "59.6"], ["Poems with a forced half-line %", "-", "-", "34.4"]], 5.5, 1.2, 4.0, [1.75, 0.6, 0.85, 0.8], { size: 11, rowH: 0.38 });
}

// ================================================================== 24d M4 predicted vs measured
{
  const s = content("M4: what was predicted, and what was measured", "Most of the pre-registered predictions held. The single sample, best-of-N and the search runs all fall inside the predicted ranges, and the difference between the chosen search run and the matched best-of-N, 51.2 points, is inside the predicted plus 25 to plus 70 points. Best-of-2 on the eval subset is 11.0 percent, at the lower edge of 11 to 17. Two predictions did not hold exactly: the BiLSTM bayts on target for the search runs were predicted at 96 to 99 percent and were 91.8 to 94.7, and the single sample was predicted at about 95 percent but is 78 to 82, because the adapter generated here is E1, whose BiLSTM score is lower than the released poems. The quality measures stayed within the predicted bounds, and the repeated half-lines went down.", "M4");
  table(s, [["Quantity (letters, margin 1.5)", "Predicted", "Measured", ""],
    ["I0 strictly valid (eval)", "5 to 14%", "5.5%", { text: "held", options: { color: GREEN, bold: true } }],
    ["Best-of-2 / 4 / 8 / 16", "11-17 / 15-28 / 18-40 / 20-51%", "11.0 / 16.0 / 25.5 / 36.8%", { text: "held", options: { color: GREEN, bold: true } }],
    ["Search, 4 tries per half-line", "25 to 75%", "45.0% (k1 r4), 41.2% (k4 r1)", { text: "held", options: { color: GREEN, bold: true } }],
    ["Search, 8 tries per half-line", "50 to 96%", "66.5 / 68.0 / 68.2%", { text: "held", options: { color: GREEN, bold: true } }],
    ["Search minus matched best-of-N (test)", "+25 to +70 points", "+51.2 [49.3, 53.0]", { text: "held", options: { color: GREEN, bold: true } }],
    ["BiLSTM bayts on target, search", "96 to 99%", "91.8 to 94.7%", { text: "below", options: { color: RED, bold: true } }],
    ["Distinct-2, repeated, copied lines", "within a few points of I0", "within 0.4 points; 0.8 vs 1.0%; 0.12%", { text: "held", options: { color: GREEN, bold: true } }]], 0.5, 1.15, 9, [3.0, 2.2, 3.1, 0.7], { size: 12, rowH: 0.42, align: "left" });
  box(s, 0.5, 4.65, 9, 0.4, "H4 supported. H5 supported: the gain also holds under the BiLSTM metric, with no margin and in binding mode.", { fill: INK, color: WHITE, size: 13, round: true });
}

// ================================================================== 24e M4 against the Shaer baselines
{
  const s = content("The search against the Shaer baselines", "This table puts the search next to every Shaer baseline on the same 3,481 test prompts. The first four rows are our verifier, in letters mode with margin 1.5: strictly valid poems, meter, rhyme and exact length. The last three rows are Shaer's own metrics from the BiLSTM classifier. E0 is the poems the authors released. E1 is new poems from their released adapter, and E3 is our re-training. I0 is one sample per prompt from the released adapter, generated inside our M4 pipeline; it is the same setting as E1 and, as expected, gives almost the same numbers. The last column is the verifier-guided search with one candidate per round and up to eight rounds. The search is far ahead on every verifier measure, and always writes the exact length. On Shaer's own metrics it is clearly above E1, E3 and I0, but a little below the released poems E0: 91.8 against 95.2 percent base-meter accuracy, and 0.860 against 0.906 meter conformity. For reference, the human poems are 54.9 percent strictly valid, 57.1 percent meter valid, 93.1 percent rhyme valid, and 97.3 percent on the BiLSTM bayts. The verifier both selects and scores the search poems, and the numbers measure formal validity, not poetic quality.", "M4");
  const H = (t, last) => ({ text: t, options: last ? { fill: { color: GOLD }, color: INK } : {} });
  table(s, [
    ["", H("E0 released"), H("E1 adapter"), H("E3 re-trained"), H("Our one sample (I0)"), H("Search (67.3%)", true)],
    ["Strictly valid", "9.0%", "5.2%", "5.3%", "5.6%", { text: "67.3%", options: { fill: { color: "F8E9C4" }, bold: true } }],
    ["Meter valid", "15.5%", "8.9%", "8.9%", "9.1%", { text: "80.8%", options: { fill: { color: "F8E9C4" }, bold: true } }],
    ["Rhyme valid", "38.2%", "36.3%", "37.5%", "36.9%", { text: "81.6%", options: { fill: { color: "F8E9C4" }, bold: true } }],
    ["Exact length", "83.4%", "82.1%", "85.3%", "81.5%", { text: "100%", options: { fill: { color: "F8E9C4" }, bold: true } }],
    ["BiLSTM bayts on target", "95.4%", "82.1%", "79.6%", "81.8%", { text: "94.1%", options: { fill: { color: "F8E9C4" }, bold: true } }],
    ["Base-meter accuracy (Shaer's metric)", "95.2%", "80.1%", "78.6%", "80.1%", { text: "91.8%", options: { fill: { color: "F8E9C4" }, bold: true } }],
    ["Meter conformity (Shaer's metric)", "0.906", "0.661", "0.632", "0.654", { text: "0.860", options: { fill: { color: "F8E9C4" }, bold: true } }]], 0.5, 1.05, 9, [3.1, 1.15, 1.15, 1.2, 1.25, 1.15], { size: 12, rowH: 0.34 });
  box(s, 0.5, 4.35, 9, 0.55, "Against E1 and E3 the search is ahead on every measure. Against the released poems (E0) it is far ahead on the verifier, and slightly below on Shaer's BiLSTM measures (91.8% vs 95.2% base-meter accuracy).", { fill: INK, color: WHITE, size: 12, round: true });
  text(s, "Test split, 3,481 prompts. Verifier rows: letters mode, margin 1.5. I0: one sample per prompt from the released adapter in our M4 pipeline. Human poems: 54.9% strictly valid, 57.1% meter, 93.1% rhyme.", 0.5, 4.95, 9, 0.35, { size: 10, color: MUTED });
}

// ================================================================== 25 M5 idea (diagram)
{
  const s = content("M5: teaching the model to follow a rhyme (idea 2)", "Idea two. The released model is never told which rhyme to keep, and rhyme is where it fails most: 38 percent of its test poems pass the rhyme check against 93 percent of human ones. Variant 2a puts the rhyme letter of the poem in every training prompt, so that the model can be asked for a rhyme. The training uses the baseline's recipe unchanged, so only the data changes. At test time the model is asked for the rhyme letter of the human poem of the same prompt, and it is judged by one ordinary sample per prompt, against E3, the same recipe without the rhyme field. A later variant, 2c, would use the model's own verified poems; it has not been run yet.", "M5");
  const v = [["2a", "Rhyme letter in the prompt", "Every training prompt gets the line 'rhyme letter: X', the verifier's rawī of its own poem. The training text is the new prompt followed by the unchanged poem. A fresh LoRA adapter, like E3.", TEAL], ["2c", "Later: own verified poems", "Planned, not run yet: poems the 2a model writes with the hemistich search, kept by a quality gate, mixed with original rows for one more epoch.", MUTED]];
  v.forEach((c, i) => {
    const x = 0.5 + i * 4.6;
    box(s, x, 1.2, 4.4, 2.4, "", { fill: TINT, round: true });
    box(s, x + 0.2, 1.33, 0.8, 0.4, c[0], { fill: c[3], line: c[3], color: WHITE, bold: true, size: 15, round: true });
    text(s, c[1], x + 0.2, 1.85, 4.0, 0.35, { size: 15, bold: true, color: INK });
    text(s, c[2], x + 0.2, 2.3, 4.0, 1.25, { size: 13 });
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
  const s = content("M5: the training recipe, and the planned 2c gate", "The training recipe is the baseline's, which 2a uses. The gate for variant 2c, which is planned and not run, keeps a self-written poem only if the search finished without a forced half-line, it has exactly the requested length, it is strictly valid, it uses the requested rhyme letter, no half-line repeats, no half-line is copied from a training poem, and every half-line has at least three words. The training recipe is the baseline's: QLoRA on Yehia-7B-preview, rank 64 with rank-stabilised scaling, paged 8-bit AdamW with a learning rate of 8e-5 and cosine schedule, 16 sequences per update, 2 epochs. Only the poem tokens count towards the loss.", "M5");
  box(s, 0.5, 1.15, 4.4, 3.8, "", { fill: TINT, round: true });
  text(s, "Planned 2c gate: keep a poem only if", 0.7, 1.25, 4.0, 0.3, { size: 14, bold: true, color: TEAL });
  bullets(s, ["the search had no forced half-line", "exact requested length", "strictly valid (letters, margin 1.5)", "the requested rhyme letter", "no repeated half-line", "no half-line copied from the training poems", "at least 3 words per half-line"], 0.7, 1.65, 4.0, 3.2, { size: 14, gap: 3 });
  table(s, [["Training recipe (unchanged)", ""], ["Model", "Yehia-7B-preview, 4-bit NF4"], ["Adapter", "LoRA r=64, alpha 128, all linear"], ["Optimiser", "paged 8-bit AdamW, 8e-5, cosine"], ["Batch", "1 x 16 accumulation, packed 1,024"], ["Loss", "poem tokens only"], ["Epochs", "2 (2c: 1)"]], 5.1, 1.2, 4.4, [1.35, 3.05], { size: 11, rowH: 0.4, align: "left" });
  text(s, "Checkpoint every 10 minutes and every 200 steps; the best one is kept by evaluation loss.", 5.1, 4.2, 4.4, 0.7, { size: 12, color: MUTED });
}

// ================================================================== 26b M5 training of 2a
{
  const s = content("M5: training of variant 2a so far", "This is the training of variant 2a, from the metrics file on Drive. The training set has 34,631 packed sequences of 1,024 tokens per epoch, 16 sequences per step, 2 epochs, so 4,328 steps; this is more than the 4,236 of E3 because the added rhyme line makes the prompts longer. The evaluation loss, on the 3,481 evaluation poems and counting only the poem tokens, falls from 3.057 before training to 2.453 after 200 steps and 2.334 at step 2000, which is the checkpoint used for the test poems on the next slide. The training was stopped at step 2,046, 47.3 percent, and resumed on 1 December; the latest summary is step 3,184, 73.6 percent, with the best evaluation loss 2.2955 at step 2800. For reference, E3 had its best evaluation loss, 2.3205, at step 2400, and 2a has already passed it, although the prompts are not identical. The training loss is the average of the logged values in each 200 steps; it falls much faster than the evaluation loss, which is normal, and from step 2,164 the model sees the training poems a second time. The probe, 26 prompts generated at each save step and scored by the BiLSTM, gives a meter score between 0.41 and 0.63 with a count adherence of 0.95 to 1.0, but it is too small to read much from. The pace is about 26.5 seconds per step, and an evaluation takes about 21 minutes every 200 steps. The run was started seven times, because the Colab sessions were interrupted and resumed from checkpoints.", "M5");
  const C = ["200", "400", "600", "800", "1000", "1200", "1400", "1600", "1800", "2000", "2200", "2400", "2600", "2800", "3000"];
  s.addChart(pres.charts.LINE, [
    { name: "Training loss (mean per 200 steps)", labels: C, values: [2.468, 2.266, 2.159, 2.03, 1.964, 1.904, 1.826, 1.786, 1.702, 1.617, 1.566, 1.513, 1.466, 1.396, 1.359] },
    { name: "Evaluation loss", labels: C, values: [2.4532, 2.4107, 2.3858, 2.3749, 2.3805, 2.3622, 2.3527, 2.3435, 2.3501, 2.334, 2.3423, 2.3349, 2.3234, 2.2955, 2.3006] },
  ], Object.assign(chartBase(), { x: 0.4, y: 1.1, w: 5.5, h: 3.9, chartColors: [GOLD, TEAL], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 5, valAxisMinVal: 1.2, valAxisMaxVal: 2.6, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b", showTitle: true, title: "Variant 2a: loss by training step (E3 best eval loss: 2.32)", catAxisLabelFontSize: 9 }));
  table(s, [["", "Variant 2a"],
    ["Recipe", "QLoRA r=64, LR 8e-5 cosine, 16 sequences per step, 2 epochs = 4,328 steps"],
    ["Stopped at 47%", "step 2,046; best eval loss 2.3340 at step 2000 (the tested checkpoint)"],
    ["Latest", "step 3,184 (73.6%); best eval loss 2.2955 at step 2800"],
    ["Eval loss", "3.057 at step 0, 2.453 at 200, 2.334 at 2000"],
    ["Probe (26 prompts)", "BiLSTM meter score 0.41 to 0.63, count adherence 0.95 to 1.0 (steps 2200 to 3000)"],
    ["Pace", "about 26.5 s per step; 21 min per evaluation; 7 sessions"]], 6.1, 1.2, 3.4, [1.1, 2.3], { size: 10, rowH: 0.5, align: "left" });
}

// ================================================================== 27 M5 results (partial 2a)
{
  const s = content("M5 result so far: 2a at about 47% of training", "These are the results of variant 2a, evaluated on a checkpoint at step 2000, about 46 percent of the 4,328 steps, so the training is incomplete. The comparison is against E3, the same recipe without the rhyme field, on the same 3,481 test prompts with one sample each. The rhyme letter that is named in the prompt is followed: the share of poems with the requested rawi goes from 35.9 to 80.4 percent, a gain of 44.5 points with an interval from 42.5 to 46.3. The rhyme pass rate goes up by 5.9 points, from 37.5 to 43.4. Strict validity does not change: 5.6 against 5.3, difference 0.3 with an interval that includes zero, and the meter is slightly lower, as expected since meter is not targeted. The quality measures got worse than the bounds fixed in advance: distinct-2 fell by 5.3 points against a bound of 3 and repeated half-lines rose by 1.75 points against a bound of 1. By the decision rule fixed in advance, this partial 2a would not go on to 2c, but the training is incomplete, so this is a partial result.", "M5");
  s.addChart(pres.charts.BAR, [
    { name: "E1 released", labels: ["Requested rawi followed", "Rhyme check passes", "Strictly valid"], values: [37.2, 36.3, 5.2] },
    { name: "E3 re-trained", labels: ["Requested rawi followed", "Rhyme check passes", "Strictly valid"], values: [35.9, 37.5, 5.3] },
    { name: "2a (step 2000)", labels: ["Requested rawi followed", "Rhyme check passes", "Strictly valid"], values: [80.4, 43.4, 5.6] },
  ], Object.assign(chartBase(), { x: 0.4, y: 1.1, w: 5.2, h: 3.9, barDir: "col", barGrouping: "clustered", chartColors: [MUTED, GOLD, TEAL], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMaxVal: 100, valAxisMinVal: 0, showLegend: true, legendPos: "b", showTitle: true, title: "Test split, one sample per prompt (%)", barGapWidthPct: 40 }));
  table(s, [["2a minus E3 (points)", "Difference [95% CI]"], ["Requested rawi followed", "+44.5 [42.5, 46.3]"], ["Rhyme check passes", "+5.9 [4.0, 7.8]"], ["Strictly valid", "+0.3 [-0.6, 1.2]"], ["Meter", "-1.1 [-2.3, 0.2]"], ["BiLSTM bayts", "-1.5 [-2.8, -0.3]"], ["Distinct-2", "-5.3 (bound 3)"], ["Repeated half-lines", "+1.75 (bound 1)"]], 5.8, 1.2, 3.7, [2.0, 1.7], { size: 11, rowH: 0.36 });
}

// ================================================================== 27b M5 reading
{
  const s = content("M5: what the partial result says", "The first lesson is that naming the rhyme letter works as a control: the model follows it in 80 percent of poems, against 36 percent without the request. The second is that this helps rhyme mostly for short and medium poems. By length, the rhyme pass rate goes from 54.6 to 63.4 percent for 1 to 3 bayts and from 16.3 to 23.5 for 7 to 10 bayts, but not for the longest poems. The third is that strict validity does not improve, because meter and length are not targeted by 2a, which a later variant such as 2c is meant to change. The fourth is the price in diversity, which is probably linked to the unfinished training or to the added prompt line, and which needs to be watched. E1 and E3 are again indistinguishable, McNemar p 0.9. The numbers need the finished training before they can be compared to the pre-registered predictions.", "M5");
  const cards = [["Rhyme letter control works", GREEN, "80.4% of 2a poems use the requested rawi, against 35.9% for E3"], ["Rhyme gains are partial", AMBER, "Rhyme check: 54.6 to 63.4% (1-3 bayts), 16.3 to 23.5% (7-10 bayts), no gain at 11-20"], ["Validity does not move", RED, "Strictly valid 5.6% vs 5.3%: meter and length are not targeted by 2a"], ["Diversity drops", RED, "Distinct-2 76.8 vs 82.1; repeated half-lines 3.3% vs 1.5%"]];
  cards.forEach((c, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.5 + col * 4.6, y = 1.2 + row * 1.7;
    box(s, x, y, 4.4, 1.55, "", { fill: TINT, round: true });
    box(s, x + 0.15, y + 0.12, 2.6, 0.36, c[0], { fill: c[1], line: c[1], color: WHITE, bold: true, size: 12, round: true });
    text(s, c[2], x + 0.15, y + 0.6, 4.1, 0.9, { size: 13 });
  });
  box(s, 0.5, 4.65, 9, 0.4, "Test poems: checkpoint at step 2000 (46% of 4,328 steps). Training was stopped at step 2,046 (47%); the finished 2a and 2c are pending.", { fill: INK, color: WHITE, size: 13, round: true });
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
  const s = content("Summary: what the results show", "The measurement hypotheses and the first improvement idea are supported by data. H1 to H3: the verifier and the classifier disagree strongly on generated poems, the released poems are far less valid than human poems, and validity falls with length. H4 and H5: the hemistich search beats best-of-N at equal compute, also under the BiLSTM metric and in binding mode. H6 is partly supported by the partial 2a: the rhyme letter is followed and the rhyme pass rate rises, but the quality measures worsen. The reproduction of the published numbers is partial.", "Wrap-up");
  table(s, [["", "Claim", "Status"],
    ["R1, R2", "E0 and E2 reproduce the published numbers", { text: "Reproduced", options: { color: GREEN, bold: true } }],
    ["R3, R4", "E1 / E3 do not reproduce meter (80.2% / 78.6% vs 95.2%); lengths match", { text: "Not reproduced", options: { color: RED, bold: true } }],
    ["H1", "Verifier-classifier gap: 41.6 points (Shaer) vs 15.2 (human)", { text: "Supported", options: { color: GREEN, bold: true } }],
    ["H2", "Strictly valid: 9.0% vs 54.9% human; E1 5.2%, E3 5.3%; McNemar p < 0.001", { text: "Supported", options: { color: GREEN, bold: true } }],
    ["H3", "Validity falls with length, much faster for generated poems", { text: "Supported", options: { color: GREEN, bold: true } }],
    ["H4", "Search 67.3% vs best-of-4 16.2% at half the tokens: +51.2 points [49.3, 53.0]", { text: "Supported", options: { color: GREEN, bold: true } }],
    ["H5", "Gain also under BiLSTM (94.1 vs 87.4%), no margin (74.0 vs 22.1%), binding (19.3 vs 8.2%)", { text: "Supported", options: { color: GREEN, bold: true } }],
    ["H6", "2a: rawi followed 80.4 vs 35.9%, rhyme pass +5.9; quality bounds missed (partial run)", { text: "Partly (training at 47%)", options: { color: AMBER, bold: true } }]], 0.5, 1.15, 9, [0.9, 6.0, 2.1], { size: 12, rowH: 0.44, align: "left" });
}

// ================================================================== 31 limitations & next
{
  const s = content("Limitations and next steps", "The main limitations are that the rule tables have not been signed off by a prosodist, that the corpus contains typing errors and wrong labels, which makes strict rates on human poems lower bounds, and that the margin rule sometimes rejects a correct line when a more common reading of a word scans in another meter. The next steps are to write up the M4 results, to finish the training of 2a and regenerate and re-score its test poems, and to decide whether to go on to a variant such as 2c.", "Wrap-up");
  box(s, 0.5, 1.15, 4.4, 3.8, "", { fill: TINT, round: true });
  text(s, "Limitations", 0.7, 1.25, 4.0, 0.3, { size: 15, bold: true, color: RED });
  bullets(s, ["The rule tables are not signed off by a prosodist; absolute strict rates are lower bounds", "Corpus noise: typos, wrong labels", "The margin rule can reject a correct line on bare text", "Rhyme in M0 is a heuristic, not the verifier", "E1 / E3 meter gap unexplained; the M5 result is from a partly trained model"], 0.7, 1.65, 4.0, 3.2, { size: 14, gap: 4 });
  box(s, 5.1, 1.15, 4.4, 3.8, "", { fill: TINT, round: true });
  text(s, "Next steps", 5.3, 1.25, 4.0, 0.3, { size: 15, bold: true, color: GREEN });
  bullets(s, ["Write up M4: the search against best-of-N, with intervals", "Finish the 2a training (now at 47%); regenerate, re-score and report its test poems", "Decide on a later variant such as 2c", "Write up the reproduction note, the validity audit and the improvements"], 5.3, 1.65, 4.0, 3.2, { size: 14, gap: 4 });
}

// ================================================================== 32 closing
{
  const s = dark("To close: Shaer's published meter metric is faithful to its released poems but measures something weaker than metrical correctness. A rule-based verifier shows that fewer than one released poem in ten is fully correct, and long poems almost never are. The strictly valid share is 9.0 percent for the released poems, 5.2 and 5.3 percent for the poems our regeneration and our re-training produce, 5.6 percent for one sample in the study's own setting, and 16.2 percent for best-of-4. Used while the model writes, the verifier raises it to 67.3 percent, with the same model and half the tokens of best-of-4. This is formal validity, meter, rhyme and length, measured by our verifier; it says nothing yet about poetic quality, and on Shaer's own BiLSTM metric the search, at 91.8 percent base-meter accuracy, is below the released poems at 95.2 and above our regenerated ones at about 79 to 80. Training on the rhyme letter makes the model follow the requested rhyme, 80 against 36 percent, but that run is still partial. Thank you; questions.", "Close");
  s.addText("A classifier asks which meter is closest.", { x: 0.7, y: 0.55, w: 8.6, h: 0.7, fontFace: HF, fontSize: 28, color: WHITE, margin: 0, isTextBox: true, objectName: "Title" });
  s.addText("A verifier asks whether every half-line, rhyme and length is right, says where it is not, and can guide the model.", { x: 0.7, y: 1.35, w: 8.6, h: 0.9, fontFace: HF, fontSize: 20, color: GOLD, margin: 0, isTextBox: true });
  const cards = [["9.0%", "Shaer released poems (E0)", MUTED], ["5.2% / 5.3%", "Shaer adapter and our re-training (E1, E3)", MUTED], ["16.2%", "Best-of-4 samples, same model", MUTED], ["67.3%", "Verifier-guided search, same model, half the tokens", GOLD]];
  cards.forEach((c, i) => {
    const x = 0.7 + i * 2.17;
    s.addShape(pres.ShapeType.roundRect, { x, y: 2.55, w: 2.0, h: 1.55, fill: { color: i === 3 ? "1B3F57" : "163247" }, line: { color: i === 3 ? GOLD : "2C4D63", width: i === 3 ? 2 : 1 }, rectRadius: 0.08, objectName: "Card" });
    s.addText(c[0], { x: x + 0.05, y: 2.65, w: 1.9, h: 0.65, fontFace: HF, fontSize: i === 1 ? 22 : 30, bold: true, color: i === 3 ? GOLD : WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(c[1], { x: x + 0.1, y: 3.35, w: 1.8, h: 0.7, fontFace: BF, fontSize: 12, color: "CADCE3", align: "center", valign: "top", margin: 0, isTextBox: true });
    if (i < 3) s.addShape(pres.ShapeType.line, { x: x + 2.0, y: 3.33, w: 0.17, h: 0, line: { color: "CADCE3", width: 1.5, endArrowType: "triangle" }, objectName: "Arrow" });
  });
  s.addText("Strictly valid poems on the 3,481 test prompts: meter, rhyme and length all correct (our verifier, letters mode). Formal validity only, not poetic quality.", { x: 0.7, y: 4.3, w: 8.6, h: 0.5, fontFace: BF, fontSize: 12, color: "CADCE3", margin: 0, isTextBox: true });
  s.addText("Questions", { x: 0.7, y: 4.9, w: 4, h: 0.4, fontFace: BF, fontSize: 16, color: "CADCE3", margin: 0, isTextBox: true });
}

const OUT = process.argv[2] || "Verifier_Guided_Arabic_Poetry.pptx";
pres.writeFile({ fileName: OUT }).then(() => applyTheme(OUT, THEME)).then(() => console.log("written", OUT));
