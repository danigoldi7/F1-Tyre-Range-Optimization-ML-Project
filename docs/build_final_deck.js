// NOTE (6.12): this script builds the ORIGINAL 10-slide deck (+79%, before the leakage fix).
// docs/F1_Final_Presentation.pptx was updated by hand after the fix (11 slides, +81%).
// Do not run this over it.
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require("/Users/danielgoldberg/.claude/skills/synced/7a8947fe-023e-4611-9d07-fad6feb2ef02_6b6760c8-a388-4b6d-b31d-db8f42b4bd32/pptx/scripts/apply_theme.js");

const OUT = process.argv[2];
const THEME = { name: "Pit Wall", headFontFace: "Arial", bodyFontFace: "Arial",
  colors: { dk1: "15151E", lt1: "FFFFFF", dk2: "4A4A55", lt2: "F1F1F4",
    accent1: "E10600", accent2: "15151E", accent3: "8A8A95", accent4: "C9C9D1", accent5: "B30500", accent6: "5A5A66",
    hlink: "E10600", folHlink: "B30500" } };
const HEX = { red: "E10600", ink: "15151E", grey: "8A8A95", light: "C9C9D1", mid: "5A5A66", pale: "F1F1F4", text2: "4A4A55" };

async function icon(Comp, color) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";            // 13.33 x 7.5 in
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  pres.title = "Who boxes next? Predicting F1 pit stops from public data";
  pres.author = "Daniel Goldberg & Lior Sarid";
  const C = pres.SchemeColor;
  const FOOT = "Goldberg & Sarid  ·  TCDS27 Advanced Data Science  ·  6.12.2026";

  pres.defineSlideMaster({ title: "TITLE_DARK", background: { color: C.text1 },
    objects: [
      { placeholder: { options: { name: "kicker", type: "body", x: 0.7, y: 1.6, w: 11.5, h: 0.4, fontSize: 14, bold: true, color: C.accent1, margin: 0 }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 2.1, w: 11.5, h: 1.3, fontSize: 60, bold: true, color: C.background1, align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "subtitle", type: "body", x: 0.7, y: 3.45, w: 11.5, h: 0.6, fontSize: 24, color: C.accent4, margin: 0 }, text: "" } },
      { placeholder: { options: { name: "byline", type: "body", x: 0.7, y: 5.9, w: 11.5, h: 0.4, fontSize: 14, color: C.accent3, margin: 0 }, text: "" } },
    ] });
  pres.defineSlideMaster({ title: "CONTENT", background: { color: C.background1 },
    objects: [
      { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.35, w: 12, h: 0.3, fontSize: 12, bold: true, color: C.accent1, margin: 0 }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.65, w: 12.1, h: 1.0, fontSize: 28, bold: true, color: C.text1, align: "left", valign: "top", margin: 0 }, text: "" } },
      { text: { text: FOOT, options: { x: 0.6, y: 7.0, w: 9, h: 0.3, fontSize: 10, color: C.accent3, margin: 0 } } },
    ],
    slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent3, align: "right" } });
  pres.defineSlideMaster({ title: "CLOSING_DARK", background: { color: C.text1 },
    objects: [
      { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.35, w: 12, h: 0.3, fontSize: 12, bold: true, color: C.accent1, margin: 0 }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.65, w: 12.1, h: 1.0, fontSize: 28, bold: true, color: C.background1, align: "left", valign: "top", margin: 0 }, text: "" } },
    ],
    slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent3, align: "right" } });

  const IC = {
    flag: await icon(fa.FaFlagCheckered, "FFFFFF"),
    clock: await icon(fa.FaStopwatch, "FFFFFF"),
    rules: await icon(fa.FaClipboardList, "FFFFFF"),
    wave: await icon(fa.FaUsers, "FFFFFF"),
    lock: await icon(fa.FaLock, "FFFFFF"),
    pipe: await icon(fa.FaFilter, "FFFFFF"),
    check: await icon(fa.FaCheck, "FFFFFF"),
    cross: await icon(fa.FaTimes, "FFFFFF"),
    db: await icon(fa.FaDatabase, "FFFFFF"),
    user: await icon(fa.FaUserTie, "FFFFFF"),
    head: await icon(fa.FaHeadset, "FFFFFF"),
    warn: await icon(fa.FaExclamationTriangle, "FFFFFF"),
  };
  // the motif: a white icon in a filled circle
  const badge = (s, img, x, y, d, fill, name) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: name + " circle" });
    const p = d * 0.26;
    s.addImage({ data: img, x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, objectName: name + " icon", altText: name });
  };
  const text = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, valign: "top", ...o });
  const card = (s, x, y, w, h, fill, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE,
    { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
  const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
    legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };

  // 1 ---------------------------------------------------------------- Title
  pres.addSection({ title: "Opening" });
  let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Opening" });
  s.addText("FINAL PROJECT  ·  TCDS27 ADVANCED DATA SCIENCE", { placeholder: "kicker" });
  s.addText("Who boxes next?", { placeholder: "title" });
  s.addText("Predicting F1 pit stops, lap by lap, from public timing data", { placeholder: "subtitle" });
  s.addText("Daniel Goldberg & Lior Sarid  ·  Data: OpenF1, Pirelli, Open-Meteo  ·  F1 races 2023–2026", { placeholder: "byline" });
  badge(s, IC.flag, 10.6, 4.4, 1.4, HEX.red, "chequered flag");
  s.addNotes("Hi, we're Daniel and Lior. Our question: during a Formula 1 race, at the end of every lap, which cars will pit in the next three laps? We'll show how we got to this question, how we tested it honestly, the result on a season the model never saw, where it fails, and what a strategist and a director should do with it.");

  // 2 ---------------------------------------------------------------- The answer
  pres.addSection({ title: "The answer" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "The answer" });
  s.addText("THE ANSWER", { placeholder: "kicker" });
  s.addText("A ranked watch-list beats the tyre-life rule by 79% on a season it never saw", { placeholder: "title" });
  card(s, 0.6, 1.95, 4.6, 4.7, HEX.ink, "headline stat card");
  text(s, "+79%", { x: 0.95, y: 2.3, w: 4.0, h: 1.4, fontSize: 80, bold: true, color: C.accent1, fontFace: "Arial" });
  text(s, "better ranking of the coming pit stops than the tyre-life rule", { x: 0.95, y: 3.75, w: 3.9, h: 0.9, fontSize: 16, color: C.background1 });
  text(s, [{ text: "PR-AUC 0.29 vs 0.16", options: { bold: true, breakLine: true } },
           { text: "locked 2026 test, 19 races, new cars", options: { breakLine: true } },
           { text: "90% CI of the difference +0.09 to +0.18" }],
       { x: 0.95, y: 4.85, w: 3.9, h: 1.5, fontSize: 14, color: C.accent4, paraSpaceAfter: 4 });
  const rows2 = [
    [IC.head, "Decision", "The race strategist on the pit wall: is the car ahead about to box? Cover the undercut or stay out."],
    [IC.lock, "Evidence", "Card and test plan committed before any result; 2026 opened once; CI above zero."],
    [IC.user, "Recommendation", "Show the watch-list every lap. Don't invest in tyre-wear forecasts from public timing."],
  ];
  rows2.forEach(([img, h, b], i) => {
    const y = 2.05 + i * 1.55;
    badge(s, img, 5.75, y, 0.8, i === 2 ? HEX.red : HEX.ink, h);
    text(s, h, { x: 6.85, y: y - 0.02, w: 5.8, h: 0.4, fontSize: 18, bold: true, color: C.text1 });
    text(s, b, { x: 6.85, y: y + 0.4, w: 5.8, h: 0.9, fontSize: 15, color: C.text2 });
  });
  s.addNotes("The bottom line first. On the 2026 season, which we locked away and opened once at the end, our model ranks the coming pit stops 79% better than the rule strategists use today: how often a car on this compound and tyre age pits. PR-AUC 0.29 against 0.16, and the confidence interval of the difference is entirely above zero. The recommendation: a ranked watch-list on the pit wall every lap, and no investment in pre-race wear forecasts from public data.");

  // 3 ---------------------------------------------------------------- How we got here
  pres.addSection({ title: "Framing" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Framing" });
  s.addText("HOW WE GOT HERE", { placeholder: "kicker" });
  s.addText("Two tyre-wear questions failed their locked tests, so we asked what teams do", { placeholder: "title" });
  const steps = [
    ["Q1 · before the race", "How fast will each compound wear?", "No better than one median per compound; its stop plans lost 7.5 s per race vs 3.2 s", false],
    ["Q2 · during the race", "How fast for the rest of today?", "43% better in CV, but worse than the median on 2025 and on 2026", false],
    ["Side check", "Does an undercut from close behind work?", "The gap decides: 88% within 1 s, a third beyond 2 s; no model beat the gap rule", false],
    ["Q3 · the main result", "Will this car pit in the next 3 laps?", "+79% over the tyre-life rule on the locked 2026 season", true],
  ];
  steps.forEach(([k, q, r, ok], i) => {
    const x = 0.6 + i * 3.1, w = 2.85;
    card(s, x, 2.0, w, 3.9, ok ? HEX.ink : HEX.pale, k + " card");
    badge(s, ok ? IC.check : IC.cross, x + 0.3, 2.3, 0.65, ok ? HEX.red : HEX.mid, k);
    text(s, k.toUpperCase(), { x: x + 0.3, y: 3.15, w: w - 0.5, h: 0.3, fontSize: 11, bold: true, color: ok ? C.accent1 : C.accent6 });
    text(s, q, { x: x + 0.3, y: 3.5, w: w - 0.5, h: 0.95, fontSize: 17, bold: true, color: ok ? C.background1 : C.text1 });
    text(s, r, { x: x + 0.3, y: 4.5, w: w - 0.5, h: 1.3, fontSize: 14, color: ok ? C.accent4 : C.text2 });
  });
  text(s, [{ text: "Why the wear questions failed: ", options: { bold: true } },
           { text: "public lap times mix wear with tyre saving, fuel, track evolution and energy management. Pit stops are recorded exactly." }],
       { x: 0.6, y: 6.2, w: 12.1, h: 0.6, fontSize: 15, color: C.text2 });
  s.addNotes("We didn't start here. Our approved proposal was about tyre wear. Before the race, nothing beat one median per compound on the locked test. During the race, the model looked 43% better in cross-validation, but lost on 2025 and on 2026. A side check on undercuts showed the gap decides almost everything. The reason is the same each time: a lap time mixes wear with tyre saving, fuel and track evolution. So we switched from what the tyres do to what the teams do: when cars pit is recorded exactly, and it's what the pit wall watches every lap.");

  // 4 ---------------------------------------------------------------- Data and setup
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Framing" });
  s.addText("DATA AND AN HONEST TEST", { placeholder: "kicker" });
  s.addText("Real API data, split by time, and every test plan committed before the result", { placeholder: "title" });
  const stats = [["63,024", "car × lap rows, 2023–25 (plus the 2026 season)"], ["20", "inputs, all known at the end of lap L"], ["9.5%", "of rows: a stop follows within 3 laps"]];
  stats.forEach(([n, l], i) => {
    const y = 2.0 + i * 1.5;
    text(s, n, { x: 0.6, y, w: 3.4, h: 0.75, fontSize: 40, bold: true, color: i === 0 ? C.accent1 : C.text1 });
    text(s, l, { x: 0.6, y: y + 0.75, w: 3.6, h: 0.6, fontSize: 14, color: C.text2 });
  });
  // timeline of the split
  const segs = [["Train", "2023–24", 4.6, 3.3, HEX.mid], ["Validation", "2025", 8.0, 2.2, HEX.grey], ["Locked test", "2026 · opened once", 10.3, 2.4, HEX.red]];
  segs.forEach(([a, b, x, w, fill]) => {
    s.addShape(pres.shapes.RECTANGLE, { x, y: 2.15, w: w - 0.08, h: 0.95, fill: { color: fill }, line: { color: fill }, objectName: a + " segment" });
    text(s, [{ text: a, options: { bold: true, breakLine: true } }, { text: b }], { x: x + 0.15, y: 2.27, w: w - 0.3, h: 0.75, fontSize: 14, color: C.background1 });
  });
  text(s, "Whole races, in date order: a strategist predicts future races, so laps are never shuffled across races", { x: 4.6, y: 3.2, w: 8.1, h: 0.4, fontSize: 12, color: C.accent3, italic: true });
  const how = [
    [IC.db, "Collected by us", "OpenF1 API (laps, stints, pit stops, safety cars), Pirelli grades, Open-Meteo forecasts; licences documented"],
    [IC.pipe, "No leakage", "Imputation, scaling, encoding and clustering live inside one scikit-learn Pipeline, fitted on training folds"],
    [IC.lock, "Pre-registered", "Project card committed to git before the first model; 51 tests check no input sees the future"],
  ];
  how.forEach(([img, h, b], i) => {
    const y = 3.9 + i * 0.95;
    badge(s, img, 4.6, y, 0.6, HEX.ink, h);
    text(s, h, { x: 5.4, y: y - 0.02, w: 7.3, h: 0.35, fontSize: 15, bold: true, color: C.text1 });
    text(s, b, { x: 5.4, y: y + 0.32, w: 7.3, h: 0.55, fontSize: 13, color: C.text2 });
  });
  s.addNotes("The data: every Grand Prix lap from 2023 to 2026 from the OpenF1 API, which we collected and merged with Pirelli compound grades and weather forecasts. One row is one car at the end of one lap: 63 thousand rows for 2023 to 2025. The target is a stop on one of the next three laps, about 9.5% of rows, so it's imbalanced. We split by time, whole races: train 2023-24, validate 2025, and 2026 locked. Every learned step sits inside a pipeline, and we committed the project card to git before fitting anything.");

  // 5 ---------------------------------------------------------------- Models
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("FOUR MODELS, ONE RULE", { placeholder: "kicker" });
  s.addText("Every model beat the rule; LightGBM was chosen by a rule fixed in advance", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "Tyre-life rule", labels: ["CV 2023–24", "2023 → 2024", "Validation 2025"], values: [0.146, 0.145, 0.178] },
    { name: "Logistic (L2)", labels: ["CV 2023–24", "2023 → 2024", "Validation 2025"], values: [0.221, 0.194, 0.258] },
    { name: "Random forest", labels: ["CV 2023–24", "2023 → 2024", "Validation 2025"], values: [0.346, 0.334, 0.350] },
    { name: "LightGBM", labels: ["CV 2023–24", "2023 → 2024", "Validation 2025"], values: [0.353, 0.317, 0.332] },
  ], { x: 0.6, y: 1.9, w: 7.6, h: 4.85, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
       chartColors: [HEX.grey, HEX.light, HEX.mid, HEX.red],
       showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 10, dataLabelColor: HEX.text2,
       showLegend: true, legendPos: "t", legendFontSize: 12, legendColor: HEX.text2,
       showTitle: true, title: "PR-AUC (higher is better; random ≈ 0.10)", titleFontSize: 13, titleColor: HEX.text2,
       valAxisMinVal: 0, valAxisMaxVal: 0.4, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", valAxisLabelFontSize: 11, valAxisLabelColor: HEX.grey,
       catAxisLabelFontSize: 12, catAxisLabelColor: HEX.text2, valGridLine: { color: "E6E6EA", size: 0.75 }, catGridLine: { style: "none" },
       ...chartText });
  const notes5 = [
    ["Baselines", "the tyre-life rule, P(stop | compound, tyre age), and a regularised logistic regression"],
    ["Tuning", "grid search inside race-ordered CV; the same folds for every model"],
    ["Selection", "best CV PR-AUC among models that beat the rule on every compound"],
    ["Why trees", "inputs interact: tyre age means different things on SOFT and HARD"],
  ];
  notes5.forEach(([h, b], i) => {
    const y = 2.0 + i * 1.18;
    text(s, h, { x: 8.7, y, w: 4.0, h: 0.35, fontSize: 16, bold: true, color: i === 2 ? C.accent1 : C.text1 });
    text(s, b, { x: 8.7, y: y + 0.36, w: 4.0, h: 0.75, fontSize: 14, color: C.text2 });
  });
  s.addNotes("We compared four models: the tyre-life rule, a regularised logistic regression, a random forest and LightGBM, all tuned in the same race-ordered cross-validation. Our metric is PR-AUC, because stops are rare and a strategist reads a ranking; accuracy would reward never predicting a stop. Every model beats the rule in all three evaluations. The tree models are effectively tied; our pre-registered rule picked LightGBM on cross-validation, before we looked at 2025 or 2026.");

  // 6 ---------------------------------------------------------------- 2026 test
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("THE LOCKED TEST", { placeholder: "kicker" });
  s.addText("Opened once: 2026 confirms the gain, on new cars and power units", { placeholder: "title" });
  const big = [["PR-AUC", "0.29", "0.16", "+79%; 90% CI of the difference +0.09 to +0.18", true],
               ["ROC-AUC", "0.76", "0.68", "ranks a stop above a non-stop more often", false],
               ["Brier score", "0.079", "0.084", "lower is better: the probabilities are closer to reality", false]];
  big.forEach(([m, a, b, sub, hero], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.95, 3.85, 2.85, hero ? HEX.ink : HEX.pale, m + " card");
    text(s, m.toUpperCase(), { x: x + 0.35, y: 2.2, w: 3.2, h: 0.3, fontSize: 12, bold: true, color: hero ? C.accent1 : C.accent6 });
    text(s, [{ text: a, options: { bold: true, fontSize: 42, color: hero ? C.accent1 : C.text1 } },
             { text: "  vs " + b, options: { fontSize: 20, color: hero ? C.accent4 : C.text2 } }],
         { x: x + 0.35, y: 2.55, w: 3.3, h: 1.0 });
    text(s, sub, { x: x + 0.35, y: 3.75, w: 3.2, h: 0.85, fontSize: 13, color: hero ? C.accent4 : C.text2 });
  });
  text(s, "LightGBM vs the tyre-life rule, both fitted on 2023–25, scored on all 19 races of 2026", { x: 0.6, y: 4.95, w: 12.1, h: 0.3, fontSize: 12, italic: true, color: C.accent3 });
  const two = [["A ranking, not an alarm", "At the threshold fixed on training races, half the alerts are right but they catch only 9% of stops. The top of the list is right about twice as often as the rule."],
               ["Calibrated probabilities", "A sigmoid map chosen inside 2023–24 fixed over-confidence: a car shown at 30% pits within 3 laps about one time in three."]];
  two.forEach(([h, b], i) => {
    const x = 0.6 + i * 6.2;
    text(s, h, { x, y: 5.45, w: 5.9, h: 0.35, fontSize: 16, bold: true, color: C.text1 });
    text(s, b, { x, y: 5.83, w: 5.9, h: 0.95, fontSize: 14, color: C.text2 });
  });
  s.addNotes("Then we opened 2026, once, with the code that opens it committed beforehand. PR-AUC 0.29 against 0.16, ROC-AUC and Brier both better, and the confidence interval, resampling whole races, is above zero. 2026 has new cars and power units, so it's a hard test. Two honest caveats: as a yes/no alarm it's modest, it catches about one stop in ten at 50% precision, so we present it as a ranking. And we recalibrated the probabilities on 2023-25 only, so 30% means about one in three.");

  // 7 ---------------------------------------------------------------- SHAP
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("WHAT IT LEARNED (GLOBAL SHAP)", { placeholder: "kicker" });
  s.addText("It learned real strategy: the tyre clock, the race rules, and stops that come in waves", { placeholder: "title" });
  const drivers = [
    [IC.clock, "1  The tyre clock", "Laps into the stint and tyre age push the probability up as they grow; this is all the rule knows."],
    [IC.rules, "2  The race rules", "On the HARD, or once two compounds have been used (the mandatory rule is met), a stop is less likely."],
    [IC.wave, "3  Live signals the rule lacks", "A lap that falls off the stint's pace, and the share of the field that just stopped."],
  ];
  drivers.forEach(([img, h, b], i) => {
    const y = 2.05 + i * 1.55;
    badge(s, img, 0.6, y, 0.9, i === 2 ? HEX.red : HEX.ink, h);
    text(s, h, { x: 1.8, y: y + 0.0, w: 6.0, h: 0.4, fontSize: 18, bold: true, color: C.text1 });
    text(s, b, { x: 1.8, y: y + 0.42, w: 6.0, h: 0.9, fontSize: 15, color: C.text2 });
  });
  card(s, 8.4, 1.95, 4.3, 4.75, HEX.pale, "waves stat card");
  text(s, "STOPS COME IN WAVES", { x: 8.75, y: 2.25, w: 3.7, h: 0.3, fontSize: 12, bold: true, color: C.accent1 });
  text(s, "18.2%", { x: 8.75, y: 2.65, w: 3.7, h: 1.0, fontSize: 60, bold: true, color: C.accent1 });
  text(s, "of rows see a stop within 3 laps after the car directly ahead or behind just pitted", { x: 8.75, y: 3.7, w: 3.6, h: 1.0, fontSize: 15, color: C.text1 });
  text(s, "9.5%", { x: 8.75, y: 4.85, w: 3.7, h: 0.7, fontSize: 36, bold: true, color: C.accent6 });
  text(s, "of all rows (2023–24)", { x: 8.75, y: 5.55, w: 3.6, h: 0.5, fontSize: 15, color: C.text2 });
  s.addNotes("Did it learn something real or a shortcut? SHAP says real strategy. First the tyre clock, which is all the baseline knows. Then the rules of the race: on the hard tyre, or once both compounds have been used, a stop is less likely. Then live signals: a lap off the pace, and the field stopping. Teams react to each other: after the car directly ahead or behind pits, the stop rate nearly doubles, 18% against 9.5%.");

  // 8 ---------------------------------------------------------------- Where it fails
  pres.addSection({ title: "Judgement" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Judgement" });
  s.addText("WHERE IT FAILS (VALIDATION 2025)", { placeholder: "kicker" });
  s.addText("It is weakest when a safety car comes out and at multi-stop tracks", { placeholder: "title" });
  const cats = ["SC/VSC in next 3 laps", "No SC/VSC ahead", "Multi-stop tracks (2)", "Two-stop tracks (12)", "One-stop tracks (10)"];
  s.addChart(pres.charts.BAR, [
    { name: "Tyre-life rule", labels: cats, values: [0.36, 0.17, 0.17, 0.21, 0.17] },
    { name: "LightGBM", labels: cats, values: [0.42, 0.35, 0.27, 0.38, 0.32] },
  ], { x: 0.6, y: 1.9, w: 7.6, h: 4.85, barDir: "bar", barGrouping: "clustered", barGapWidthPct: 50,
       chartColors: [HEX.grey, HEX.red], catAxisOrientation: "maxMin",
       showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 10, dataLabelColor: HEX.text2,
       showLegend: true, legendPos: "t", legendFontSize: 12, legendColor: HEX.text2,
       showTitle: true, title: "PR-AUC by slice; track groups are k-means clusters", titleFontSize: 13, titleColor: HEX.text2,
       valAxisMinVal: 0, valAxisMaxVal: 0.5, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", valAxisLabelFontSize: 11, valAxisLabelColor: HEX.grey,
       catAxisLabelFontSize: 12, catAxisLabelColor: HEX.text2, valGridLine: { color: "E6E6EA", size: 0.75 }, catGridLine: { style: "none" },
       ...chartText });
  const fails = [
    ["Safety cars", "When one comes out in the next 3 laps, the edge falls from +105% to +15%. Nothing at lap L predicts it."],
    ["Multi-stop tracks", "Clustering circuits by strategy profile (k-means + PCA) found Lusail and Interlagos: stops follow the tyre clock the rule already knows."],
    ["Broken records", "40% of Montreal 2025's \"stops\" are phantom stints on the same tyres. Removing them moves the lift from +87% to +91%."],
  ];
  fails.forEach(([h, b], i) => {
    const y = 2.0 + i * 1.6;
    text(s, h, { x: 8.7, y, w: 4.0, h: 0.35, fontSize: 16, bold: true, color: C.text1 });
    text(s, b, { x: 8.7, y: y + 0.36, w: 4.0, h: 1.15, fontSize: 13, color: C.text2 });
  });
  s.addNotes("Where does it fail? We sliced the 2025 errors. Safety cars: when one comes in the next three laps, the stop rate doubles and the model's edge almost disappears, because nothing at lap L predicts a safety car. Our unsupervised layer clusters circuits by their strategy profile; the multi-stop group, Lusail and Interlagos, is where it's weakest. We also tried the cluster as an input; it added less than our pre-registered bar, so we dropped it. And we found a data problem: phantom stops in OpenF1, 40% of Montreal's. Removing them doesn't change the conclusion.");

  // 9 ---------------------------------------------------------------- Three cases
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Judgement" });
  s.addText("THREE CASES, EXPLAINED (LOCAL SHAP)", { placeholder: "kicker" });
  s.addText("A hit, a false alarm and a miss: each has a real reason, not a shortcut", { placeholder: "title" });
  const cases = [
    ["HIT", "p = 0.93  ·  rule 0.15", "Singapore 2025, car 18, lap 37 of 62", "SOFT 37 laps old, no stop yet, a lap 0.9 s off its pace, second compound still unused.", "Pitted on lap 38: the model read real wear and the race rules.", IC.check, HEX.red],
    ["FALSE ALARM", "p = 0.91  ·  rule 0.43", "Monza 2025, car 4, lap 35 of 53", "MEDIUM 35 laps old, P2, more than half the field already stopped.", "The team ran long and stopped on lap 46: a strategy call outside the data.", IC.warn, HEX.mid],
    ["MISS", "p ≈ 0.00  ·  rule 0.13", "Catalunya 2025, car 81, lap 53 of 66", "Leading on SOFTs 7 laps old, two stops made, late in the race.", "A safety car came out on lap 55 and it pitted: the blind spot.", IC.cross, HEX.mid],
  ];
  cases.forEach(([k, p, where, what, why, img, fill], i) => {
    const x = 0.6 + i * 4.1, w = 3.85;
    card(s, x, 1.95, w, 4.8, HEX.pale, k + " card");
    badge(s, img, x + 0.3, 2.25, 0.7, fill, k);
    text(s, k, { x: x + 1.15, y: 2.3, w: w - 1.4, h: 0.3, fontSize: 13, bold: true, color: i === 0 ? C.accent1 : C.accent6 });
    text(s, p, { x: x + 1.15, y: 2.62, w: w - 1.4, h: 0.3, fontSize: 13, color: C.text2 });
    text(s, where, { x: x + 0.3, y: 3.25, w: w - 0.6, h: 0.7, fontSize: 16, bold: true, color: C.text1 });
    text(s, what, { x: x + 0.3, y: 4.0, w: w - 0.6, h: 1.1, fontSize: 14, color: C.text2 });
    text(s, why, { x: x + 0.3, y: 5.2, w: w - 0.6, h: 1.3, fontSize: 14, bold: true, color: C.text1 });
  });
  s.addNotes("Three cases, picked by a fixed rule. The top hit: Singapore, a soft tyre 37 laps old, off the pace, second compound not yet used: it pitted the next lap. The top false alarm: Monza, everything said box, but McLaren ran long to lap 46, a strategy call no public data shows. The deepest miss: Catalunya, the leader on fresh softs with two stops done, then a safety car on lap 55 and it pitted. That's the blind spot from the previous slide.");

  // 10 --------------------------------------------------------------- Recommendation
  pres.addSection({ title: "Recommendation" });
  s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Recommendation" });
  s.addText("WHAT TO DO TOMORROW MORNING", { placeholder: "kicker" });
  s.addText("Put the watch-list on the pit wall; read the field, not the tyres", { placeholder: "title" });
  const cols = [
    [IC.head, "For the strategist", ["Watch the top of the list every lap", "Pair it with the gap: within 1 s, box first (88% of undercuts worked)", "Discount it under a safety car and at multi-stop tracks", "Read 30% as about one in three"]],
    [IC.user, "For the director", ["From public data, rivals' behaviour is predictable; tyre wear isn't", "Invest in live tools that read the field: stops, pace, gaps", "Wear forecasting needs team telemetry, not lap times"]],
  ];
  cols.forEach(([img, h, items], i) => {
    const x = 0.6 + i * 6.2;
    badge(s, img, x, 2.0, 0.8, HEX.red, h);
    text(s, h, { x: x + 1.0, y: 2.15, w: 5.0, h: 0.5, fontSize: 20, bold: true, color: C.background1 });
    text(s, items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1 } })),
         { x, y: 3.05, w: 5.8, h: 2.6, fontSize: 16, color: C.accent4, paraSpaceAfter: 8 });
  });
  text(s, [{ text: "Limits: ", options: { bold: true, color: HEX.red } },
           { text: "no team data (radio, telemetry, plans); a new tyre rule needs a refit; seconds saved not yet measured.  " },
           { text: "Next: ", options: { bold: true, color: HEX.red } },
           { text: "measure time saved when covering predicted undercuts; add traffic in the pit-loss window." }],
       { x: 0.6, y: 5.95, w: 12.1, h: 0.8, fontSize: 14, color: C.accent3 });
  s.addNotes("What to do tomorrow morning. For the strategist: watch the top of the list, pair it with the gap, and discount it under a safety car or at multi-stop tracks. For the director: from public data, behaviour is predictable and wear isn't, so invest in live tools that read the field. The limits: no team data, a rule change needs a refit, and we haven't yet measured the seconds saved; that's the next step. Thank you, we're happy to take questions.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
