const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/Users/danielgoldberg/.claude/skills/synced/7a8947fe-023e-4611-9d07-fad6feb2ef02_6b6760c8-a388-4b6d-b31d-db8f42b4bd32/pptx/scripts/apply_theme.js");
const OUT = "/Users/danielgoldberg/Documents/data-lab/Final_ML_Project/docs/F1_Project_Proposal.pptx";
const THEME = { name: "Pit Wall", headFontFace: "Arial", bodyFontFace: "Arial",
  colors: { dk1: "15151E", lt1: "FFFFFF", dk2: "4A4A55", lt2: "F1F1F4",
    accent1: "E10600", accent2: "15151E", accent3: "8A8A95", accent4: "C9C9D1", accent5: "B30500", accent6: "5A5A66",
    hlink: "E10600", folHlink: "B30500" } };
(async () => {
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "F1 Project Proposal";
const C = pres.SchemeColor;
pres.defineSlideMaster({ title: "ONE_PAGER", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.5, y: 0.3, w: 8, h: 0.35, fontSize: 14, bold: true, color: C.accent1, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.62, w: 12.3, h: 0.7, fontSize: 36, bold: true, color: C.text1, align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "byline", type: "body", x: 0.5, y: 1.32, w: 12.3, h: 0.35, fontSize: 14, color: C.text2, margin: 0 }, text: "" } },
  ] });
pres.addSection({ title: "Proposal" });
const s = pres.addSlide({ masterName: "ONE_PAGER", sectionTitle: "Proposal" });
s.addText("FINAL PROJECT PROPOSAL · TCDS27 ADVANCED DATA SCIENCE", { placeholder: "kicker" });
s.addText("How many laps will each tyre compound last?", { placeholder: "title" });
s.addText("Daniel Goldberg & Lior Sarid  ·  Data: OpenF1 API (openf1.org), Formula 1 races 2023–2026", { placeholder: "byline" });

const B = (t) => ({ text: t, options: { bold: true } });
const T = (t, br) => ({ text: t, options: br ? { breakLine: true } : {} });
const cards = [
 ["Decision, and who decides?",
  [T("Before each race, a team's race strategist sets the tyre plan: which compounds, how many stops, and on which laps to pit. Pitting too late loses time every lap; an extra stop costs ≈20\u00A0s.")]],
 ["Target, and when it's known",
  [T("Seconds a lap loses vs fresh tyres (fuel-corrected). Tyre life = the age at which that loss outweighs a pit stop. Known only after the lap is driven; the forecast is needed before the race.")]],
 ["Data, rows, columns, licence",
  [B("Source: "), T("OpenF1 API, our own script", true),
   B("Rows: "), T("≈90k clean laps from ≈95 races", true),
   B("Columns: "), T("12+ (compound, tyre age, circuit, team, weather)", true),
   B("Licence: "), T("CC BY-NC-SA 4.0")]],
 ["Split, and why?",
  [T("By time, grouped by race: train 2023–24, validate 2025 races 1–12, test 2025 races 13–24, locked today. Why: the strategist forecasts future races, and laps of one race share conditions, so a random split leaks.")]],
 ["Metric, and cost of errors",
  [T("MAE in s/lap on test races vs each compound's mean wear. Tyre life: an output with bootstrap CI, checked on long stints. Too high: car stays out on worn tyres. Too low: an early or extra stop, ≈20\u00A0s.")]],
 ["Biggest risk, and fallback",
  [T("Leakage: race-day data in the features. Noise: fuel, traffic, tyre saving and safety cars hide wear. Only pre-race features; noisy laps dropped (85% kept in our check). Fallback: one wear rate per stint.")]],
];
const x0 = 0.5, y0 = 1.95, gx = 0.3, gy = 0.3, w = (12.333 - 2 * gx) / 3, h = 2.35;
cards.forEach(([head, body], i) => {
  const x = x0 + (i % 3) * (w + gx), y = y0 + Math.floor(i / 3) * (h + gy);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 }, line: { type: "none" }, objectName: `card${i+1}` });
  s.addShape(pres.shapes.OVAL, { x: x + 0.22, y: y + 0.2, w: 0.42, h: 0.42, fill: { color: C.accent1 }, line: { type: "none" }, objectName: `num${i+1}` });
  s.addText(String(i + 1), { x: x + 0.22, y: y + 0.2, w: 0.42, h: 0.42, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addText(head, { x: x + 0.78, y: y + 0.2, w: w - 0.98, h: 0.42, fontSize: 15, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: `head${i+1}` });
  s.addText(body, { x: x + 0.22, y: y + 0.78, w: w - 0.44, h: h - 0.95, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: `body${i+1}` });
});
s.addText("Bahrain 2023 check: soft loses 0.11 s/lap, hard 0.08 s/lap · Plan: mean-wear and ridge baselines → random forest, LightGBM (Optuna) · SHAP · circuits clustered by wear", { x: 0.5, y: 7.15, w: 12.3, h: 0.25, fontSize: 10, italic: true, color: C.text2, margin: 0, isTextBox: true });
await pres.writeFile({ fileName: OUT });
await applyTheme(OUT, THEME);
console.log("ok");
})();
