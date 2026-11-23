// Builds presentation/attnres_deck.pptx (15-minute talk). Run:
//   NODE_PATH=<dir with pptxgenjs> node presentation/build_deck.js
// Figures are read from results/figures and qwen3_track/figs; every number is from results/TABLES.md or qwen3_track/*.md.
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const ROOT = path.resolve(__dirname, "..");
const F = (p) => path.join(ROOT, p);
const THEME = {
  name: "AttnRes Depth",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1B1B", lt1: "FFFFFF", dk2: "0E3B43", lt2: "E6EFEF",
    accent1: "0E7C86", accent2: "E07A5F", accent3: "3D405B", accent4: "81B29A",
    accent5: "F2CC8F", accent6: "5C6B73", hlink: "0E7C86", folHlink: "3D405B",
  },
};
const HEX = { teal: "0E7C86", coral: "E07A5F", dark: "0E3B43", grid: "D5DEDF", ink: "1B1B1B", muted: "4A5458" };

async function main() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
  pres.title = "Attention Residuals at Small Scale";
  pres.author = "CISC8006 team";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  pres.defineSlideMaster({
    title: "DARK",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.5, w: 8.8, h: 1.4, fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.05, w: 8.8, h: 1.6, fontSize: 18, color: C.background2, valign: "top", align: "left" }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: C.background1 },
    margin: [0.5, 0.5, 0.5, 0.5],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.25, w: 9.0, h: 0.75, fontSize: 30, bold: true, color: C.text2, valign: "middle", align: "left" }, text: "" } },
      { text: { text: "Attention Residuals at small scale · CISC8006", options: { x: 0.5, y: 5.25, w: 6, h: 0.25, fontSize: 9, color: C.accent6 } } },
    ],
    slideNumber: { x: 9.1, y: 5.25, w: 0.5, h: 0.25, fontSize: 9, color: C.accent6 },
  });

  const add = (master, section) => pres.addSlide({ masterName: master, sectionTitle: section });
  const txt = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, fontSize: 14, color: C.text1, valign: "top" }, o));
  const card = (s, x, y, w, h, name, fill) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background2 }, line: { color: fill || C.background2 }, objectName: name });
  const stat = (s, x, y, w, big, small, color, name) => {
    txt(s, big, { x, y, w, h: 0.7, fontSize: 34, bold: true, color: color || C.accent2, fontFace: "Cambria", margin: 0, objectName: name + "-big" });
    txt(s, small, { x, y: y + 0.7, w, h: 0.6, fontSize: 12, color: C.text1, margin: 0, objectName: name + "-label" });
  };
  const img = (s, file, x, y, w, ratio, name) => s.addImage({ path: F(file), x, y, w, h: w / ratio, objectName: name, altText: name });

  // ---------------------------------------------------------------- 1 title
  pres.addSection({ title: "Opening" });
  let s = add("DARK", "Opening");
  s.addText("Attention Residuals at small scale", { placeholder: "title" });
  s.addText([
    { text: "A two-track scaled-faithful reproduction and improvement study", options: { breakLine: true } },
    { text: "Member A (lwb) · Track S      Member B (junchang) · Track Q", options: { fontSize: 14 } },
  ], { placeholder: "body" });
  s.addNotes("Speaker: Member A. 30 s. Paper: Kimi Team, Attention Residuals (arXiv 2603.15031). We test one claim in two independent implementations.");

  // ---------------------------------------------------------------- 2 claim + method
  pres.addSection({ title: "Claim" });
  s = add("CONTENT", "Claim");
  s.addText("One claim, two independent tests", { placeholder: "title" });
  card(s, 0.5, 1.2, 4.3, 2.9, "method-card");
  txt(s, [
    { text: "PreNorm residual", options: { bold: true, breakLine: true } },
    { text: "input to layer l = e + f1 + … + f(l−1)", options: { fontSize: 13, breakLine: true } },
    { text: "fixed unit weights → stream grows with depth", options: { fontSize: 13, color: C.accent6, breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "Attention Residuals", options: { bold: true, color: C.accent1, breakLine: true } },
    { text: "h_l = Σ softmax(w_l · RMSNorm(v_i)) · v_i", options: { fontSize: 13, breakLine: true } },
    { text: "one learned pseudo-query per sublayer; Block = attend over ~8 block sums", options: { fontSize: 13, color: C.accent6 } },
  ], { x: 0.75, y: 1.35, w: 3.9, h: 2.7, objectName: "method-text" });
  txt(s, [
    { text: "Frozen claim", options: { bold: true, fontSize: 16, color: C.text2, breakLine: true } },
    { text: "AttnRes lowers causal-LM validation loss (H2)", options: { bullet: true, breakLine: true } },
    { text: "and bounds hidden-state growth across depth (H1)", options: { bullet: true, breakLine: true } },
    { text: "vs. a PreNorm baseline at identical hyperparameters", options: { bullet: true, breakLine: true } },
    { text: "Tier: scaled-faithful (~10³× fewer tokens)", options: { bullet: true, breakLine: true } },
    { text: "Paper: −0.020 to −0.026 nats (Table 2); Fig. 5b", options: { bullet: true } },
  ], { x: 5.1, y: 1.3, w: 4.4, h: 3.6, paraSpaceAfter: 6, objectName: "claim-text" });
  s.addNotes("Speaker: Member A. 1 min. Explain sublayers, pseudo-query initialised to zero, Block vs Full. State H1/H2 and the decision rule: a paired 95% CI entirely below zero = supported.");

  // ---------------------------------------------------------------- 3 tracks
  s = add("CONTENT", "Claim");
  s.addText("Two tracks, one question", { placeholder: "title" });
  const rows = [
    ["", "Track S (Member A)", "Track Q (Member B)"],
    ["model", "own decoder, 9.6M–113M", "Qwen3-shaped, 77M–441M"],
    ["data", "WikiText-103, FineWeb-Edu", "cosmopedia-v2"],
    ["tokens", "118M–590M", "0.54B–6.2B"],
    ["evidence", "pre-registered rules, ≥3 seeds, paired CIs", "depth ladder, removal tests"],
    ["focus", "scope beyond causal LM, collapse", "what AttnRes actually uses"],
  ];
  s.addTable(rows.map((r, i) => r.map((c, j) => ({ text: c, options: {
    bold: i === 0 || j === 0, color: i === 0 ? C.background1 : C.text1, fontSize: 14,
    fill: { color: i === 0 ? (j === 2 ? C.accent3 : C.accent1) : (i % 2 ? C.background2 : C.background1) } } }))),
    { x: 0.5, y: 1.25, w: 9.0, colW: [1.6, 3.7, 3.7], rowH: 0.5, border: { type: "none" }, objectName: "tracks-table" });
  txt(s, "Same paper equations, independently implemented; both found the same exact caching trick.", { x: 0.5, y: 4.45, w: 9, h: 0.5, fontSize: 13, italic: true, color: C.accent6, objectName: "tracks-note" });
  s.addNotes("Speaker: Member A (Track S row), Member B (Track Q row). 1 min. Replication across implementations, data, tokenizers and scales is stronger than a single rerun.");

  // ---------------------------------------------------------------- 4 H2
  pres.addSection({ title: "Reproduction" });
  s = add("CONTENT", "Reproduction");
  s.addText("Loss gain: everywhere, 2–3× the paper", { placeholder: "title" });
  const labels = ["S · M Block (3 seeds)", "S · M Full", "S · M test split", "S · XS 9.6M", "S · L 51M", "S · XL 113M",
    "S · FineWeb 590M tok", "Q · 0.15b (3 seeds)", "Q · 0.6B", "Q · 11 layers", "Q · 20 layers", "Q · 45 layers", "paper (Table 2)"];
  const vals = [0.067, 0.060, 0.080, 0.045, 0.080, 0.076, 0.072, 0.049, 0.042, 0.054, 0.067, 0.097, 0.023];
  s.addChart(pres.charts.BAR, [{ name: "gain (nats)", labels: labels.slice().reverse(), values: vals.slice().reverse() }], {
    x: 0.5, y: 1.1, w: 5.9, h: 4.05, barDir: "bar", chartColors: [HEX.teal],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 9, dataLabelColor: HEX.ink,
    catAxisLabelFontSize: 9, valAxisLabelFontSize: 9, catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
    valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" }, showLegend: false,
    showTitle: true, title: "Validation-loss gain of AttnRes over PreNorm (nats/token)", titleFontSize: 11, titleColor: HEX.ink, titleFontFace: "+mn-lt",
    valAxisMinVal: 0, valAxisMaxVal: 0.11, objectName: "h2-chart",
  });
  stat(s, 6.7, 1.3, 2.8, "−0.067", "Track S main, CI [−0.083, −0.051] → supported", C.accent2, "stat-s");
  stat(s, 6.7, 2.6, 2.8, "−0.080", "held-out test split (rerun), CI below 0", C.accent2, "stat-test");
  stat(s, 6.7, 3.9, 2.8, "1.28×", "Track Q: fewer steps to the baseline's loss (paper 1.25×)", C.accent1, "stat-q");
  s.addNotes("Speaker: Member A (S rows), Member B (Q rows). 1.5 min. Every setting supports H2. Gains are larger than the paper's; we come back to why on the discrepancy slide.");

  // ---------------------------------------------------------------- 5 H1
  s = add("CONTENT", "Reproduction");
  s.addText("Bounded magnitudes: real, but not the reason", { placeholder: "title" });
  img(s, "results/figures/fig1_training_dynamics_repro-v1.png", 0.5, 1.1, 9.0, 4.412, "fig-dynamics");
  card(s, 0.5, 3.35, 4.3, 1.75, "h1-card-a");
  txt(s, [
    { text: "Paper Fig. 5b reproduced (b)", options: { bold: true, breakLine: true } },
    { text: "baseline stream 2.1→7.5; Block resets every block; deep baseline layers must ‘shout’ (c)", options: { fontSize: 12 } },
  ], { x: 0.65, y: 3.45, w: 4.0, h: 1.55, objectName: "h1-text-a" });
  card(s, 5.2, 3.35, 4.3, 1.75, "h1-card-b");
  txt(s, [
    { text: "But", options: { bold: true, color: C.accent2, breakLine: true } },
    { text: "our pre-registered scalar said ‘not supported’ (flawed denominator) — kept, post-hoc metric added", options: { fontSize: 12, bullet: true, breakLine: true } },
    { text: "Track Q: a one-block model grows like the baseline and still gains", options: { fontSize: 12, bullet: true } },
  ], { x: 5.35, y: 3.45, w: 4.0, h: 1.55, objectName: "h1-text-b" });
  s.addNotes("Speaker: Member A, then Member B for the one-block result. 1.5 min. Be explicit: H1 verdict under the frozen rule is NOT supported for Block; overall claim = partially supported.");

  // ---------------------------------------------------------------- 6 discrepancies
  s = add("CONTENT", "Reproduction");
  s.addText("Where we differ from the paper — and why", { placeholder: "title" });
  const disc = [
    ["Gain 2–3× larger", "advantage is acquired early (gap 0.21–0.24 early, then flat); short training, deep-narrow shapes, AdamW"],
    ["No late widening", "paper's widening is in a WSD decay phase; we use cosine"],
    ["Embedding ‘persistence’", "15–57% of weight but <1% of signal; deleting it costs 0.0014 nats (Q)"],
    ["Gradient uniformity", "only for the hidden-state gradient; AdamW update sizes are flat anyway"],
    ["Sliding window", "0.42 nats worse than baseline (Q): it drops the early channel"],
    ["Paper ablation: static mixing", "reproduced: +0.029 [+0.017, +0.041] (S, 5 seeds); keeps 48% (Q)"],
  ];
  disc.forEach((d, i) => {
    const y = 1.15 + i * 0.66;
    card(s, 0.5, y, 9.0, 0.56, "disc-card-" + i, i === 5 ? "DDEFE5" : null);
    txt(s, d[0], { x: 0.65, y: y + 0.08, w: 2.7, h: 0.42, bold: true, fontSize: 13, color: C.text2, margin: 0, objectName: "disc-k-" + i });
    txt(s, d[1], { x: 3.4, y: y + 0.08, w: 6.0, h: 0.42, fontSize: 12, margin: 0, objectName: "disc-v-" + i });
  });
  s.addNotes("Speaker: Member B. 1.5 min. Diagnose, do not hide. The static-mixing row is a paper component claim we reproduce in both tracks.");

  // ---------------------------------------------------------------- 7 Q mechanism
  pres.addSection({ title: "Track Q" });
  s = add("CONTENT", "Track Q");
  s.addText("What AttnRes actually uses: one early channel", { placeholder: "title" });
  img(s, "qwen3_track/figs/insight/early_channel.png", 0.5, 1.1, 9.0, 3.684, "fig-early-channel");
  stat(s, 0.6, 3.75, 2.9, "1.0–1.7", "nats lost when block 1 is removed downstream", C.accent2, "stat-b1");
  stat(s, 3.7, 3.75, 2.9, "0.04–0.16", "nats for any other block", C.accent1, "stat-other");
  txt(s, "Read by typed readers: late attention takes block 1 through keys/values, not queries", { x: 6.8, y: 3.8, w: 2.7, h: 1.2, fontSize: 13, objectName: "q-reader" });
  s.addNotes("Speaker: Member B. 1.5 min. Removal experiments on trained 0.6B/0.15b checkpoints; weight maps overstate use.");

  // ---------------------------------------------------------------- 8 Q V2
  s = add("CONTENT", "Track Q");
  s.addText("V2: three sources match Block at every depth", { placeholder: "title" });
  img(s, "qwen3_track/figs/r2/gain_by_depth.png", 1.0, 1.1, 8.0, 3.214, "fig-gain-depth");
  stat(s, 0.6, 4.05, 2.6, "109%", "of Block's gain at 11/20/45 layers", C.accent2, "stat-v2");
  stat(s, 3.4, 4.05, 2.6, "6 / 7", "seed pairs below Block, p = 0.025", C.accent1, "stat-pairs");
  stat(s, 6.2, 4.05, 3.3, "3 vs 8–57", "sources per sublayer (V2 vs Block / Full)", C.accent3, "stat-sources");
  s.addNotes("Speaker: Member B. 1.5 min. V2 = [embedding, block 1, plain sum of the rest] with separate Q and K/V routers. No magnitude control, yet the largest gain: separates the paper's diagnostics from its gain. 0.6B margin is below seed noise: 'matches', not 'beats'.");

  // ---------------------------------------------------------------- 9 S failures
  pres.addSection({ title: "Track S improvements" });
  s = add("CONTENT", "Track S improvements");
  s.addText("Three failures with one cause: routing collapse", { placeholder: "title" });
  img(s, "results/figures/fig8_depth_entropy.png", 4.8, 1.1, 4.5, 1.16, "fig-entropy-dots");
  const fails = [
    ["A · input-dependent low-rank query", "worse in 9/9 runs; worse with rank"],
    ["B · recency bias", "pilot +0.107"],
    ["C · beyond causal LM", "MLM +0.67 nats; ViT −1.4 to −2.3 pp, not due to over-fitting"],
  ];
  fails.forEach((f, i) => {
    const y = 1.2 + i * 1.25;
    card(s, 0.5, y, 3.9, 1.05, "fail-card-" + i);
    txt(s, [{ text: f[0], options: { bold: true, breakLine: true } }, { text: f[1], options: { fontSize: 12, color: C.accent6 } }],
      { x: 0.65, y: y + 0.1, w: 3.6, h: 0.9, fontSize: 14, objectName: "fail-text-" + i });
  });
  s.addNotes("Speaker: Member A. 1.5 min. Pre-registered pilots and full test for A; de-confounding experiments for C. The common signature: depth-attention entropy collapses (right).");

  // ---------------------------------------------------------------- 10 D4
  s = add("CONTENT", "Track S improvements");
  s.addText("Fix D4: slow the pseudo-queries (LR ×0.1)", { placeholder: "title" });
  img(s, "results/figures/fig10_entropy_trajectories.png", 0.5, 1.05, 6.0, 3.056, "fig-entropy-traj");
  stat(s, 6.8, 1.1, 2.7, "−0.063", "MLM vs baseline, fresh seeds [−0.077, −0.049]", C.accent2, "stat-d4");
  stat(s, 6.8, 2.4, 2.7, "−0.057", "MLM size L, test split, CI below 0", C.accent2, "stat-d4L");
  stat(s, 6.8, 3.7, 2.7, "+0.027", "cost in causal LM vs Block (5 seeds)", C.accent3, "stat-d4cost");
  txt(s, "Collapse happens in the first 200 steps; selected by a pre-registered rule from 6 pilots, confirmed on disjoint seeds.", { x: 0.5, y: 3.15, w: 6.0, h: 0.6, fontSize: 12, italic: true, color: C.accent6, objectName: "d4-note" });
  card(s, 0.5, 3.85, 6.0, 1.2, "d4-insight-card", "FBE9E4");
  txt(s, [{ text: "Joint insight (S + Q): ", options: { bold: true } }, { text: "the speed of early depth routing is a key, setting-dependent knob — too fast collapses (MLM, input-dependent query), too slow loses the gain (Q warm-up, D4 cost in CLM)." }],
    { x: 0.65, y: 3.95, w: 5.7, h: 1.0, fontSize: 13, objectName: "d4-insight" });
  s.addNotes("Speaker: Member A. 2 min. Ablation x0.03/0.1/0.3; static mixing equally good in MLM; ViT recovers 1.2-1.6 pp but stays below baseline.");

  // ---------------------------------------------------------------- 11 agent workflow
  pres.addSection({ title: "Process" });
  s = add("CONTENT", "Process");
  s.addText("How we worked with the coding agent", { placeholder: "title" });
  const steps = [["Plan", "protocol + decision rules before any run"], ["Build", "tests vs paper equations; exact 3× speed-up"],
    ["Run", "pipelines apply pre-registered rules, log each decision"], ["Review", "own metric failed → kept verdict, added labelled post-hoc"]];
  steps.forEach((st, i) => {
    const x = 0.5 + i * 2.3;
    s.addShape(pres.shapes.OVAL, { x: x + 0.7, y: 1.2, w: 0.65, h: 0.65, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "step-dot-" + i });
    txt(s, String(i + 1), { x: x + 0.7, y: 1.2, w: 0.65, h: 0.65, align: "center", valign: "middle", bold: true, color: C.background1, fontSize: 18, margin: 0, objectName: "step-num-" + i });
    txt(s, [{ text: st[0], options: { bold: true, breakLine: true } }, { text: st[1], options: { fontSize: 12 } }],
      { x, y: 2.0, w: 2.1, h: 1.2, align: "left", objectName: "step-text-" + i });
  });
  card(s, 0.5, 3.35, 9.0, 1.3, "agent-card");
  txt(s, [
    { text: "Human checks that changed decisions", options: { bold: true, breakLine: true } },
    { text: "questioned an under-reported result (idea C) → two de-confounding experiments", options: { bullet: true, fontSize: 12, breakLine: true } },
    { text: "checked agent claims against teammate code before integration (Qwen vs own model)", options: { bullet: true, fontSize: 12, breakLine: true } },
    { text: "failures kept: killed runs, launch bugs, watchdog misfire → logs/incidents.jsonl", options: { bullet: true, fontSize: 12 } },
  ], { x: 0.65, y: 3.42, w: 8.7, h: 1.15, objectName: "agent-text" });
  s.addNotes("Speaker: Member A (Track S), Member B adds Track Q agent use. 1 min. Ledger: AI_USAGE.md; excerpts: logs/agents/.");

  // ---------------------------------------------------------------- 12 demo
  s = add("CONTENT", "Process");
  s.addText("Demo: from one command to any number", { placeholder: "title" });
  const demo = [["bash scripts/smoke.sh", "tests + 60-step runs → SMOKE CHECK PASSED"],
    ["python scripts/report_tables.py", "regenerates every Track S number from saved runs"],
    ["python scripts/demo_eval.py --split test", "loads a checkpoint, shows where each layer reads"],
    ["results/CLAIMS_TO_ARTIFACTS.md", "claim → group → runs → config → command"]];
  demo.forEach((d, i) => {
    const y = 1.2 + i * 0.95;
    card(s, 0.5, y, 9.0, 0.8, "demo-card-" + i, i % 2 ? null : "DDEAEC");
    txt(s, d[0], { x: 0.65, y: y + 0.12, w: 4.6, h: 0.56, fontFace: "Courier New", fontSize: 12, color: C.text2, margin: 0, objectName: "demo-cmd-" + i });
    txt(s, d[1], { x: 5.35, y: y + 0.12, w: 4.0, h: 0.56, fontSize: 12, margin: 0, objectName: "demo-what-" + i });
  });
  s.addNotes("Speaker: both. 1.5 min live (CPU is enough); recorded fallback allowed. See docs/DEMO.md.");

  // ---------------------------------------------------------------- 13 limits
  s = add("CONTENT", "Process");
  s.addText("Limitations", { placeholder: "title" });
  const lim = [["Scale", "≤441M params, ≤6.2B tokens; dense, AdamW, cosine — direction, not absolute numbers"],
    ["Noise", "seed and rerun noise ±0.01–0.015; 1-seed results are descriptive"],
    ["Post-hoc parts", "H1 ratio and §15 fixes labelled; selection and confirmation on disjoint seeds"],
    ["Track Q records", "raw logs, configs, data checksums still to be added (TRACEABILITY.md)"],
    ["Improvement D scope", "MLM (2 sizes) yes; ViT partial; small cost in causal LM"]];
  lim.forEach((l, i) => {
    const y = 1.15 + i * 0.78;
    txt(s, l[0], { x: 0.5, y, w: 2.4, h: 0.6, bold: true, color: C.accent2, fontSize: 15, objectName: "lim-k-" + i });
    txt(s, l[1], { x: 3.0, y, w: 6.5, h: 0.6, fontSize: 14, objectName: "lim-v-" + i });
  });
  s.addNotes("Speaker: Member B. 1 min.");

  // ---------------------------------------------------------------- 14 conclusion
  pres.addSection({ title: "Close" });
  s = add("DARK", "Close");
  s.addText("Partially supported — and a sharper picture", { placeholder: "title" });
  s.addText([
    { text: "Loss gain: supported in both tracks, every size and corpus", options: { bullet: true, breakLine: true } },
    { text: "Bounded magnitudes: real, but not needed for the gain", options: { bullet: true, breakLine: true } },
    { text: "Mechanism: one early channel (Q) · early routing speed (S+Q)", options: { bullet: true, breakLine: true } },
    { text: "Improvements: V2 matches Block with 3 sources; D4 makes AttnRes work for MLM", options: { bullet: true } },
  ], { placeholder: "body" });
  s.addNotes("Speaker: Member A. 30 s, then questions.");

  const out = path.join(__dirname, "attnres_deck.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
}
main().catch((e) => { console.error(e); process.exit(1); });
