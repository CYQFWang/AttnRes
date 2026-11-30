// Builds presentation/attnres_deck_generated.pptx — the generated base of the 15-minute team talk, three speakers.
// The presented deck, presentation/attnres_deck.pptx, is this output edited by hand on slides 1, 2, 4, 16, 17
// and 18 (title page, background slide, claim slide, agent slide, limitations/demo slide, speaker notes).
//   Speaker 1: background, claim, agent workflow, limitations, conclusion
//   Speaker 2: Track S (own GPT; pre-registered verdicts; improvement D4)
//   Speaker 3: Track Q (Qwen3-shaped; scale, depth, mechanism, V2) and the joint insight
// Run:  NODE_PATH=<dir with pptxgenjs, react, react-dom, react-icons, sharp> PPTX_SKILL=<pptx skill dir> node presentation/build_deck.js
// Slide figures: python presentation/make_slide_figs.py (Track S run data) before this script.
// Every number is from results/TABLES.md, docs/RESULTS.md, PROTOCOL.md or docs/TRACK_Q*.md.
//
// Colour semantics (never reused for anything else):
//   tracks   : Track S blue 2B63A6, Track Q purple 7B4AA0 (navigation, headers only)
//   models   : baseline grey 8C95A3, AttnRes orange E07B39, our variants teal 138A7E (charts, diagrams)
//   verdicts : outlined badges with a symbol: green ✓, red ✗, amber ~
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(path.join(process.env.PPTX_SKILL, "scripts/apply_theme.js"));

const ROOT = path.resolve(__dirname, "..");
const F = (p) => path.join(ROOT, p);
const OUT = F("presentation/attnres_deck_generated.pptx");
const FONT = "Arial";

const X = {
  ink: "1B2333", navy: "14213D", soft: "F3F5F8", line: "DDE2EA", muted: "5B6578", white: "FFFFFF",
  S: "2B63A6", Q: "7B4AA0",
  base: "8C95A3", attn: "E07B39", attnLight: "F6D2B5", ours: "138A7E",
  ok: "2F7D4F", no: "C0392B", part: "B7791F",
};
const THEME = {
  name: "AttnRes talk", headFontFace: FONT, bodyFontFace: FONT,
  colors: { dk1: X.ink, lt1: X.white, dk2: X.navy, lt2: X.soft, accent1: X.attn, accent2: X.ours, accent3: X.S,
    accent4: X.Q, accent5: X.base, accent6: X.part, hlink: X.S, folHlink: X.Q },
};

const M = 0.6, CW = 12.13; // margin, content width
const NAV = [["Claim", X.navy], ["Track S", X.S], ["Track Q", X.Q], ["Wrap-up", X.navy]];

async function icon(Comp, hex, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: String(size) }));
  return "image/png;base64," + (await sharp(Buffer.from(svg)).png().toBuffer()).toString("base64");
}

async function main() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
  pres.title = "Do Attention Residuals Really Help?";
  pres.author = "CISC8006 team";
  pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

  pres.defineSlideMaster({
    title: "TITLE_DARK", background: { color: X.navy },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.6, w: 7.4, h: 2.0, fontFace: FONT, fontSize: 44, bold: true, color: X.white, align: "left", valign: "bottom", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.8, w: 7.2, h: 1.1, fontFace: FONT, fontSize: 20, color: "D5DBE5", align: "left", valign: "top", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: X.white },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: M, y: 0.62, w: CW, h: 0.85, fontFace: FONT, fontSize: 30, bold: true, color: X.navy, align: "left", valign: "middle", margin: 0 }, text: "" } },
    ],
    slideNumber: { x: 12.25, y: 7.0, w: 0.5, h: 0.3, fontFace: FONT, fontSize: 11, color: X.muted, align: "right" },
  });

  // ---------- helpers ----------
  const T = (s, text, o) => s.addText(text, { fontFace: FONT, margin: 0, isTextBox: true, valign: "top", color: X.ink, ...o });
  const box = (s, x, y, w, h, fill, name, line) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1,
    fill: { color: fill }, line: line ? { color: line, width: 1 } : { color: fill, width: 0 }, objectName: name });
  const nav = (s, active) => {
    NAV.forEach(([label, col], i) => {
      const on = i === active;
      s.addText(label, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.14, x: 8.55 + i * 1.07, y: 0.2, w: 1.0, h: 0.32,
        fill: { color: on ? col : X.soft }, color: on ? X.white : "9AA3B2", fontFace: FONT, fontSize: 11, bold: on,
        align: "center", valign: "middle", margin: 0, objectName: "nav-" + i });
    });
  };
  const source = (s, text) => T(s, [{ text: "Source  ", options: { bold: true } }, { text }],
    { x: M, y: 7.0, w: 11.4, h: 0.3, fontSize: 11, color: X.muted, valign: "middle", objectName: "source" });
  const slide = (title, active) => {
    const s = pres.addSlide({ masterName: "CONTENT" });
    s.addText(title, { placeholder: "title" });
    nav(s, active);
    return s;
  };
  const VERDICT = { ok: ["✓", X.ok], no: ["✗", X.no], part: ["~", X.part] };
  const verdict = (s, kind, text, x, y, w, h = 0.5, fs = 16) => {
    const [sym, col] = VERDICT[kind];
    s.addText(sym + "  " + text, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.12, x, y, w, h, fill: { color: X.white },
      line: { color: col, width: 2 }, color: col, fontFace: FONT, fontSize: fs, bold: true, align: "center", valign: "middle", margin: 0,
      objectName: "verdict-" + kind });
  };
  const tag = (s, text, x, y, w, fill, fs = 13) => s.addText(text, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.12, x, y, w, h: 0.36,
    fill: { color: fill }, color: X.white, fontFace: FONT, fontSize: fs, bold: true, align: "center", valign: "middle", margin: 0 });
  const bullets = (s, items, o) => T(s, items.map((t, i) => ({ text: t, options: { bullet: { indent: 18 }, breakLine: i < items.length - 1 } })),
    { paraSpaceAfter: 10, ...o });
  const chartText = { catAxisLabelFontFace: FONT, valAxisLabelFontFace: FONT, dataLabelFontFace: FONT, legendFontFace: FONT,
    titleFontFace: FONT, catAxisLabelColor: X.ink, valAxisLabelColor: X.muted, catAxisLabelFontSize: 15, valAxisLabelFontSize: 13,
    dataLabelFontSize: 15, legendFontSize: 15, legendColor: X.ink, titleFontSize: 15, titleColor: X.ink,
    valGridLine: { color: X.line, size: 0.75 }, catGridLine: { style: "none" } };
  const circle = (s, img, x, y, d, fill, name) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: name });
    s.addImage({ data: img, x: x + d * 0.25, y: y + d * 0.25, w: d * 0.5, h: d * 0.5 });
  };
  const IC = {
    random: await icon(fa.FaRandom, "FFFFFF"), growth: await icon(fa.FaChartLine, "FFFFFF"), book: await icon(fa.FaBookOpen, "FFFFFF"),
    code: await icon(fa.FaCode, "FFFFFF"), flask: await icon(fa.FaFlask, "FFFFFF"), terminal: await icon(fa.FaTerminal, "FFFFFF"),
    warn: await icon(fa.FaExclamationTriangle, "FFFFFF"), key: await icon(fa.FaKey, "FFFFFF"),
  };

  // =====================================================================
  // 1. Title  (Speaker 1)
  {
    const s = pres.addSlide({ masterName: "TITLE_DARK" });
    s.addText("Do Attention Residuals Really Help?", { placeholder: "title" });
    s.addText("Reproducing one claim of the AttnRes paper in two different setups, then improving it", { placeholder: "body" });
    T(s, "CISC8006 course project  ·  Paper: Kimi Team, Attention Residuals, arXiv:2603.15031 (2026)",
      { x: 0.8, y: 5.25, w: 7.6, h: 0.65, fontSize: 14, color: "B8C2D3" });
    T(s, "Speaker 1  ·  Speaker 2  ·  Speaker 3", { x: 0.8, y: 6.05, w: 7.4, h: 0.4, fontSize: 18, bold: true, color: X.white });
    // motif: a layer reading a weighted mix of earlier layers (schematic)
    const bx = 9.0, bw = 1.9, bh = 0.5, ys = [5.6, 4.85, 4.1, 3.35, 2.6], wts = [0.25, 0.95, 0.2, 0.3, 0.6];
    ["embedding", "block 1", "block 2", "block 3", "current"].forEach((lab, i) => {
      s.addText(lab, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08, x: bx, y: ys[i], w: bw, h: bh, fill: { color: "24345A" },
        line: { color: "4A5B80", width: 0.75 }, color: X.white, fontFace: FONT, fontSize: 14, align: "center", valign: "middle", margin: 0 });
      s.addShape(pres.shapes.RECTANGLE, { x: bx + bw + 0.2, y: ys[i] + 0.11, w: 0.1 + wts[i] * 1.5, h: bh - 0.22, fill: { color: X.attn }, line: { color: X.attn, width: 0 } });
    });
    T(s, "learned weight on each source", { x: bx, y: 1.95, w: 3.8, h: 0.4, fontSize: 15, bold: true, color: X.attn });
    s.addNotes("Speaker 1 · ~15 s.\nGood morning. We tested one claim from a 2026 paper by the Kimi team, called Attention Residuals. We tested it in two different setups, and then we tried to improve it.");
  }

  // 2. Problem
  {
    const s = slide("A standard residual adds every layer with the same weight", 0);
    box(s, M, 1.65, 5.6, 5.05, X.soft, "stack-card");
    T(s, "input to layer l  =  e + f₁ + f₂ + … + f_(l−1)", { x: M + 0.3, y: 1.85, w: 5.1, h: 0.45, fontSize: 18, bold: true, color: X.navy });
    const names = ["embedding e", "layer 1", "layer 2", "layer 3", "layer 4"], sz = [0.45, 0.8, 1.2, 1.65, 2.2];
    names.forEach((n, i) => {
      const y = 5.65 - i * 0.78;
      s.addText(n, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08, x: M + 0.3, y, w: 1.9, h: 0.52, fill: { color: X.navy },
        color: X.white, fontFace: FONT, fontSize: 15, align: "center", valign: "middle", margin: 0 });
      s.addShape(pres.shapes.RECTANGLE, { x: M + 2.5, y: y + 0.1, w: sz[i], h: 0.32, fill: { color: X.base }, line: { color: X.base, width: 0 } });
    });
    T(s, "size of the running sum", { x: M + 2.5, y: 6.25, w: 2.9, h: 0.35, fontSize: 14, italic: true, color: X.muted });
    const rows = [
      [IC.random, "No choice", "Every layer reads the same equal-weight sum of all earlier outputs."],
      [IC.growth, "A growing sum", "The sum grows with depth: early information gets diluted, and late layers must write ever larger outputs."],
    ];
    rows.forEach(([img, h, d], i) => {
      const y = 1.85 + i * 2.0;
      circle(s, img, 6.75, y, 0.85, X.navy, "prob-" + i);
      T(s, [{ text: h, options: { bold: true, fontSize: 24, color: X.navy, breakLine: true } }, { text: d, options: { fontSize: 19, color: X.ink } }],
        { x: 7.85, y: y - 0.05, w: 4.85, h: 2.0, paraSpaceAfter: 6, objectName: "prob-text-" + i });
    });
    s.addText("Next: AttnRes lets each layer choose its own weights", { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.12, x: 6.75, y: 5.85, w: 5.98, h: 0.8,
      fill: { color: X.white }, line: { color: X.attn, width: 2 }, color: X.attn, fontFace: FONT, fontSize: 18, bold: true, align: "center", valign: "middle", margin: 0 });
    source(s, "AttnRes paper, Sec. 2 (PreNorm dilution)");
    s.addNotes("Speaker 1 · ~40 s.\nFirst, the problem. In a standard Transformer, each layer adds its output to one running sum. So every layer reads the same thing: all earlier outputs, added with equal weight.\nThis causes two problems. A layer cannot choose what to read. And the sum keeps growing with depth, so early information gets diluted, and late layers must write bigger outputs to be heard.");
  }

  // 3. Method
  {
    const s = slide("AttnRes: each layer reads a learned, weighted mix", 0);
    const panel = (x, title, col, wts, labels, foot) => {
      box(s, x, 1.65, 5.9, 3.3, X.soft, "panel-" + title);
      T(s, title, { x: x + 0.3, y: 1.8, w: 5.3, h: 0.45, fontSize: 21, bold: true, color: col === X.base ? X.navy : col });
      ["e", "f₁", "f₂", "f₃"].forEach((n, i) => {
        const y = 2.4 + i * 0.52;
        s.addText(n, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.06, x: x + 0.3, y, w: 0.8, h: 0.4, fill: { color: X.navy },
          color: X.white, fontFace: FONT, fontSize: 15, align: "center", valign: "middle", margin: 0 });
        s.addShape(pres.shapes.RECTANGLE, { x: x + 1.3, y: y + 0.07, w: 0.15 + wts[i] * 3.0, h: 0.26, fill: { color: col }, line: { color: col, width: 0 } });
        T(s, labels[i], { x: x + 1.45 + wts[i] * 3.0 + 0.1, y, w: 1.0, h: 0.4, fontSize: 15, color: X.ink, valign: "middle" });
      });
      T(s, foot, { x: x + 0.3, y: 4.5, w: 5.3, h: 0.4, fontSize: 16, color: X.ink, bold: true });
    };
    panel(M, "Standard residual", X.base, [0.6, 0.6, 0.6, 0.6], ["1", "1", "1", "1"], "next input = plain sum, fixed weights");
    panel(6.83, "Attention Residuals", X.attn, [0.12, 0.85, 0.2, 0.43], ["α₀", "α₁", "α₂", "α₃"], "next input = Σ α·source,  α sums to 1");
    const facts = [
      ["How", "α = depth weights: softmax over depth, scored by one learned vector per layer (pseudo-query)"],
      ["Start", "The vector starts at zero: equal weights, so training starts close to a normal residual"],
      ["Block AttnRes", "Practical version: group layers into blocks and mix ≈ 8 block summaries. This is what we test"],
    ];
    facts.forEach(([h, d], i) => {
      const x = M + i * 4.1;
      box(s, x, 5.2, 3.93, 1.55, X.white, "fact-" + i, X.line);
      T(s, [{ text: h, options: { bold: true, color: X.attn, fontSize: 18, breakLine: true } }, { text: d, options: { fontSize: 16, color: X.ink } }],
        { x: x + 0.2, y: 5.3, w: 3.6, h: 1.4 });
    });
    source(s, "AttnRes paper, Sec. 3 · our implementation: src/attnres/model.py (rebuilt from the paper; official code is pseudocode)");
    s.addNotes("Speaker 1 · ~50 s.\nAttention Residuals changes one thing. Instead of a plain sum, each layer takes a weighted mix of the earlier outputs. The weights come from a softmax over depth, scored by one small learned vector per layer, which the paper calls the pseudo-query. We call these weights the depth weights.\nThis vector starts at zero, so all weights start equal and training starts close to a normal residual.\nThe paper's practical version is Block AttnRes: layers are grouped into blocks, and each layer mixes about eight block summaries. This is the version we test.");
  }

  // 4. Claim + decision rules + tracks
  {
    const s = slide("The claim we test, and how we check it", 0);
    box(s, M, 1.65, CW, 0.95, X.navy, "claim-banner");
    T(s, "Claim: AttnRes keeps the hidden state from growing with depth and lowers language-model loss.",
      { x: M + 0.35, y: 1.65, w: CW - 0.7, h: 0.95, fontSize: 20, bold: true, color: X.white, valign: "middle" });
    const cards = [
      ["H1", "Bounded magnitude", "Paper: the standard residual grows with depth; AttnRes stays bounded", "Check: hidden-state size layer by layer, against the paper's figure"],
      ["H2", "Lower loss", "Paper: about −0.02 nats vs the standard residual", "Pass if: the 95% confidence interval of the loss difference is entirely below 0"],
    ];
    cards.forEach(([k, h, p, r], i) => {
      const x = M + i * 6.17;
      box(s, x, 2.85, 5.96, 2.65, X.soft, "h-card-" + i);
      tag(s, k, x + 0.3, 3.05, 0.7, X.navy, 15);
      T(s, h, { x: x + 1.15, y: 3.0, w: 4.6, h: 0.45, fontSize: 22, bold: true, color: X.navy });
      T(s, [{ text: p, options: { breakLine: true } }, { text: r, options: { bold: true } }], { x: x + 0.3, y: 3.65, w: 5.4, h: 1.8, fontSize: 17, paraSpaceAfter: 10 });
    });
    T(s, "Loss rule written before any run.", { x: M, y: 5.72, w: 3.25, h: 1.1, fontSize: 17, bold: true, color: X.navy, valign: "middle" });
    [[X.S, "Track S · small GPT, many seeds", "→ strict verdicts, many ideas tested", 4.0], [X.Q, "Track Q · larger, 50× more data", "→ does it hold at scale, and why?", 8.4]].forEach(([c, h, d, x]) => {
      s.addText([{ text: h, options: { bold: true, fontSize: 16, breakLine: true } }, { text: d, options: { fontSize: 15 } }], { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.12,
        x, y: 5.72, w: 4.33, h: 1.1, fill: { color: c }, color: X.white, fontFace: FONT, align: "center", valign: "middle", margin: 4 });
    });
    source(s, "PROTOCOL.md §1 (claim), §6 (metrics) · paper Fig. 5b, Table 2");
    s.addNotes("Speaker 1 · ~70 s.\nFrom the paper we test two things. H1: the hidden state stops growing with depth. H2: AttnRes gives lower loss; the paper reports about 0.02 nats.\nFor magnitude, we measure the size of the hidden state layer by layer and compare it with the paper's figure. For loss, we wrote down before running anything that the 95 percent confidence interval of the difference must be below zero.\nWe tested this in two complementary setups. Track S is small and fast, so it allows many seeds, strict rules and many ideas. Track Q is larger and closer to modern LLMs, so it shows whether the result holds at scale. Track S comes first.");
  }

  // =====================================================================
  // TRACK S  (Speaker 2)
  // 5. Setup
  {
    const s = slide("Track S: a small GPT with strict, pre-set rules", 1);
    box(s, M, 1.65, 6.6, 5.05, X.soft, "setup-card");
    const rows = [
      ["Model", "Own GPT-style decoder, rebuilt from the paper; 4 sizes, 9.6M – 113M (main: 28M)"],
      ["Data", "WikiText-103 (118M tokens); FineWeb-Edu as a second dataset"],
      ["Seeds", "3 paired seeds per comparison; 95% confidence intervals"],
      ["Fairness", "Learning rate tuned for the baseline only; test split used once, at the end"],
      ["GPU", "A100-80GB. One 28M run: baseline ≈ 12 min, Block ≈ 22 min"],
    ];
    rows.forEach(([k, v], i) => {
      const y = 1.85 + i * 0.97;
      T(s, k, { x: M + 0.3, y, w: 1.5, h: 0.9, fontSize: 17, bold: true, color: X.S });
      T(s, v, { x: M + 1.85, y, w: 4.55, h: 0.9, fontSize: 17 });
    });
    [["181", "finished runs"], ["70.2", "A100 GPU-hours"]].forEach(([n, d], i) => {
      const x = 7.5 + i * 2.65;
      box(s, x, 1.65, 2.5, 1.55, X.white, "stat-" + i, X.line);
      T(s, n, { x, y: 1.72, w: 2.5, h: 0.85, fontSize: 40, bold: true, color: X.S, align: "center", valign: "middle" });
      T(s, d, { x, y: 2.6, w: 2.5, h: 0.45, fontSize: 16, align: "center" });
    });
    T(s, "Where the GPU-hours went", { x: 7.5, y: 3.4, w: 5.23, h: 0.45, fontSize: 17, bold: true, color: X.navy });
    const gh = [["Reproduction: 4 sizes, FineWeb, reruns", 27.2], ["Masked LM: idea C + fix D", 19.8], ["Causal-LM ideas A, B + D check", 10.9],
      ["Paper ablations + LR sweeps", 8.2], ["ViT: idea C + D transfer", 4.1]];
    gh.forEach(([lab, h], i) => {
      const y = 3.9 + i * 0.57;
      T(s, lab, { x: 7.5, y, w: 3.3, h: 0.5, fontSize: 13.5, valign: "middle" });
      s.addShape(pres.shapes.RECTANGLE, { x: 10.85, y: y + 0.12, w: (h / 27.2) * 1.3, h: 0.26, fill: { color: X.S }, line: { color: X.S, width: 0 } });
      T(s, h.toFixed(1), { x: 10.85 + (h / 27.2) * 1.3 + 0.08, y, w: 0.6, h: 0.5, fontSize: 13.5, bold: true, valign: "middle" });
    });
    source(s, "configs/base.yaml · results/TABLES.md T10 (GPU-hours per run group) · PROTOCOL §4.6 (throughput)");
    s.addNotes("Speaker 2 · ~35 s.\nI will present Track S. We rebuilt the model from the paper's text, because the official code is only pseudocode. The main model has 28 million parameters and is trained on WikiText-103.\nEvery comparison uses three paired seeds. To be fair to the baseline, the learning rate was tuned only on the baseline, and the test split was used once, at the very end.");
  }

  // 6. H1
  {
    const s = slide("Magnitude: the paper's pattern reproduces", 1);
    box(s, M, 1.6, 6.75, 4.35, X.white, "fig-card", X.line);
    s.addImage({ path: F("presentation/assets/figS_magnitude.png"), x: M + 0.1, y: 1.68, w: 6.55, h: 6.55 * 1012 / 1628, objectName: "mag-img" });
    T(s, "Same pattern as the paper", { x: 7.65, y: 1.6, w: 5.1, h: 0.5, fontSize: 22, bold: true, color: X.navy });
    bullets(s, [
      "Baseline: the hidden state keeps growing with depth (2 → 7.5)",
      "Block AttnRes: resets at every block and stays bounded",
      "Layer outputs: baseline grows 0.29 → 1.35; AttnRes stays flat",
    ], { x: 7.65, y: 2.25, w: 5.1, h: 3.5, fontSize: 18 });
    verdict(s, "ok", "H1: REPRODUCED", 7.65, 6.05, 5.1, 0.6, 18);
    source(s, "results/figures/fig1_training_dynamics_repro-v1.png (panels b, c) · repro-v1, mean of 3 seeds");
    s.addNotes("Speaker 2 · ~35 s.\nFirst, magnitude. The picture matches the paper: in grey, the baseline's hidden state keeps growing with depth; in orange, Block AttnRes resets at every block and stays bounded. The layer outputs tell the same story: the baseline's grow with depth, AttnRes's stay flat.\nSo H1 reproduces.");
  }

  // 7. H2
  {
    const s = slide("Lower loss at every size and on both datasets", 1);
    const cats = ["XS · 9.6M", "M · 28M", "L · 51M", "XL · 113M", "M · test split", "FineWeb-Edu · 5× data", "Paper (Table 2)"];
    const ours = [0.045, 0.067, 0.080, 0.076, 0.080, 0.072, 0];
    const paper = [0, 0, 0, 0, 0, 0, 0.026];
    s.addChart(pres.charts.BAR, [{ name: "Block AttnRes (ours)", labels: cats, values: ours }, { name: "Paper", labels: cats, values: paper }], {
      x: M, y: 1.6, w: 7.5, h: 5.2, barDir: "bar", barGrouping: "stacked", barGapWidthPct: 40, catAxisOrientation: "maxMin",
      chartColors: [X.attn, X.base], showValue: true, dataLabelPosition: "inEnd", dataLabelColor: X.white, dataLabelFormatCode: "0.000;-0.000;;",
      valAxisMinVal: 0, valAxisMaxVal: 0.09, valAxisMajorUnit: 0.02, valAxisLabelFormatCode: "0.00", showLegend: false,
      showTitle: true, title: "Loss reduction vs baseline (nats per token, higher = better)", ...chartText, objectName: "h2-chart" });
    bullets(s, [
      "All 95% confidence intervals lie below 0",
      "Gain grows from XS to L and holds up to 113M",
      "2–3× the paper's gain: the gap is largest early in training, and we train on far fewer tokens",
    ], { x: 8.45, y: 1.7, w: 4.28, h: 3.0, fontSize: 17 });
    verdict(s, "ok", "H1 magnitude: REPRODUCED", 8.45, 5.2, 4.28, 0.6, 17);
    verdict(s, "ok", "H2 loss: SUPPORTED", 8.45, 5.95, 4.28, 0.6, 17);
    source(s, "results/TABLES.md T1–T4 (3 seeds each) · paper value: upper end of Table 2");
    s.addNotes("Speaker 2 · ~50 s.\nSecond, loss. Block AttnRes beats the baseline at all four model sizes, on the held-out test split, and on a second dataset with five times more data. Every confidence interval is below zero, so H2 is supported.\nOur gain is two to three times the paper's. One reason: the gap is largest early in training, and we train on far fewer tokens than the paper.\nSo in Track S, both parts of the claim reproduce.");
  }

  // 8. Beyond causal LM -> collapse
  {
    const s = slide("Outside causal LM, AttnRes hurts: depth weights collapse", 1);
    const st = [["+0.67", "worse loss on masked language modelling (5 seeds)"], ["−1.4 to −2.3", "points of accuracy on image classification (ViT, 3 recipes)"]];
    st.forEach(([n, d], i) => {
      const y = 1.65 + i * 1.85;
      box(s, M, y, 5.0, 1.7, X.soft, "scope-" + i);
      T(s, n, { x: M + 0.3, y: y + 0.12, w: 4.5, h: 0.8, fontSize: 36, bold: true, color: X.no });
      T(s, d, { x: M + 0.3, y: y + 0.92, w: 4.5, h: 0.75, fontSize: 16 });
    });
    box(s, 5.85, 1.6, 6.88, 4.3, X.white, "ent-card", X.line);
    s.addImage({ path: F("presentation/assets/figS_entropy.png"), x: 5.95, y: 1.68, w: 6.7, h: 6.7 * 1012 / 1628 * 0.98, objectName: "ent-img" });
    T(s, "Depth-weight spread: 1 = spread over all sources, low = locked onto a few", { x: M, y: 5.28, w: 5.0, h: 0.6, fontSize: 14, italic: true, color: X.muted });
    const ideas = [
      ["A", "per-token query", "worse on average in every test", "no"],
      ["B", "recency bias", "worse in the pilot (+0.11)", "no"],
      ["C", "beyond causal LM", "hurts MLM and ViT (left)", "no"],
      ["D", "slower weights", "tested on the next slide", "next"],
    ];
    ideas.forEach(([k, d, r, st2], i) => {
      const x = M + i * 3.07;
      const col = st2 === "no" ? X.no : X.ours;
      box(s, x, 5.98, 2.92, 0.92, X.white, "idea-" + i, col);
      T(s, [{ text: k + "  ", options: { bold: true, color: col } }, { text: d, options: { bold: true } },
        { text: st2 === "no" ? "  ✗" : "  →", options: { bold: true, color: col, breakLine: true } },
        { text: r, options: { fontSize: 13, color: X.muted } }],
        { x: x + 0.12, y: 5.98, w: 2.75, h: 0.92, fontSize: 15, valign: "middle" });
    });
    source(s, "results/TABLES.md T7, T8 · PROTOCOL §13, §16, §17 · figure: per-seed runs that logged depth-weight entropy");
    s.addNotes("Speaker 2 · ~65 s.\nNext, improvements. Before running anything, we wrote down four ideas, each with a prediction.\nIdea A lets the pseudo-query depend on each token, so every token can choose its own sources. Idea B adds a learned bias toward the most recent layer. Neither helped: both made the loss worse than Block AttnRes.\nIdea C asked whether AttnRes also helps outside next-word prediction. It does not: it hurts a masked language model and an image classifier.\nThe plot shows why. The solid orange lines are masked LM: within the first 200 steps, the depth weights lock onto a few sources and never recover. Idea A failed in the same way.\nSo idea D: slow down how fast the depth weights learn.");
  }

  // 9. D4
  {
    const s = slide("Fix D4: the pseudo-queries learn 10× slower", 1);
    const cats = ["Baseline", "Block AttnRes", "Block + D4"];
    s.addChart(pres.charts.BAR, [
      { name: "Baseline", labels: cats, values: [2.466, 0, 0] }, { name: "Block AttnRes", labels: cats, values: [0, 3.164, 0] },
      { name: "Block + D4", labels: cats, values: [0, 0, 2.409] },
    ], { x: M, y: 1.6, w: 6.3, h: 5.2, barDir: "col", barGrouping: "stacked", barGapWidthPct: 55, chartColors: [X.base, X.attn, X.ours],
      showValue: true, dataLabelPosition: "inEnd", dataLabelColor: X.white, dataLabelFormatCode: "0.000;-0.000;;", valAxisMinVal: 2.0, valAxisMaxVal: 3.4,
      valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0", showLegend: false, showTitle: true,
      title: "Masked LM test loss, size L, 3 seeds (lower = better)", ...chartText, objectName: "d4-chart" });
    T(s, [{ text: "The change: ", options: { bold: true } }, { text: "the pseudo-queries get 0.1× the learning rate. One line in the optimiser. Chosen from 6 pilots by a rule fixed in advance." }],
      { x: 7.2, y: 1.65, w: 5.55, h: 1.3, fontSize: 18 });
    const res = [
      ["ok", "vs baseline, fresh seeds: −0.063"],
      ["ok", "size L, test split: −0.057"],
      ["no", "cost on causal LM: +0.027 vs Block"],
    ];
    res.forEach(([k, t], i) => verdict(s, k, t, 7.2, 3.15 + i * 0.78, 5.55, 0.62, 17));
    T(s, "A targeted fix for tasks where the depth weights collapse, not a free general gain.", { x: 7.2, y: 5.6, w: 5.55, h: 1.0, fontSize: 18, bold: true, color: X.ours });
    source(s, "results/TABLES.md T9 (pilots, seeds 2–4), T11 (size L, test), T7 (causal LM) · logs/selected_fix_D.json");
    s.addNotes("Speaker 2 · ~55 s.\nWe tried six versions of this idea on two seeds, and a rule fixed in advance picked the winner. It is D4: the pseudo-queries get one tenth of the learning rate. That is a one-line change.\nOn fresh seeds it beats the baseline by 0.063. At a larger size, on the test split, it beats both the baseline and Block, as the chart shows.\nIt has a cost: on next-word prediction it is 0.027 worse than Block, though still better than the baseline. So D4 is a targeted fix, not a free improvement.");
  }

  // =====================================================================
  // TRACK Q  (Speaker 3)
  // 10. Setup + loss
  {
    const s = slide("Track Q: the loss gain holds on a larger Qwen3-style model", 2);
    box(s, M, 1.65, 5.3, 5.05, X.soft, "q-setup");
    const rows = [
      ["Model", "Qwen3-shaped decoder (GQA)"],
      ["Sizes", "77M (0.15B) and 441M (0.6B) parameters"],
      ["Data", "cosmopedia-v2, up to 6.2B tokens (≈50× Track S main runs)"],
      ["Seeds", "3 at 0.15B, 1 at 0.6B"],
    ];
    rows.forEach(([k, v], i) => {
      const y = 1.9 + i * 1.18;
      T(s, k, { x: M + 0.3, y, w: 1.3, h: 1.0, fontSize: 18, bold: true, color: X.Q });
      T(s, v, { x: M + 1.6, y, w: 3.5, h: 1.05, fontSize: 18 });
    });
    s.addChart(pres.charts.BAR, [
      { name: "Baseline", labels: ["0.15B · 3 seeds", "0.6B · 6.2B tokens"], values: [1.9152, 1.4272] },
      { name: "Block AttnRes", labels: ["0.15B · 3 seeds", "0.6B · 6.2B tokens"], values: [1.8664, 1.3851] },
    ], { x: 6.15, y: 1.6, w: 6.6, h: 3.85, barDir: "col", barGrouping: "clustered", barGapWidthPct: 70, chartColors: [X.base, X.attn],
      showValue: true, dataLabelPosition: "outEnd", dataLabelColor: X.ink, dataLabelFormatCode: "0.000", valAxisMinVal: 1.2, valAxisMaxVal: 2.0,
      valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b", showTitle: true,
      title: "Final validation loss (lower = better)", ...chartText, objectName: "q-loss" });
    bullets(s, [
      "Lower at all 24 evaluations at 0.6B",
      "Reaches the baseline's final loss with 1.28× fewer steps (paper: 1.25×)",
    ], { x: 6.25, y: 5.55, w: 6.5, h: 1.2, fontSize: 17 });
    source(s, "docs/TRACK_Q_REPRODUCTION.md §2, R1 · results/figures/qwen3/repro/repro_1_loss.png");
    s.addNotes("Speaker 3 · ~50 s.\nI will present Track Q. Here we use a larger, Qwen3-style model: up to 0.6 billion parameters and 6 billion tokens.\nDoes the loss gain survive at this scale? It does. Block AttnRes has lower loss at both sizes, and at 0.6B it is lower at all 24 evaluations. It reaches the baseline's final loss with 1.28 times fewer steps, close to the paper's 1.25.");
  }

  // 11. Depth
  {
    const s = slide("The deeper the model, the larger the gain", 2);
    s.addChart(pres.charts.BAR, [{ name: "Block AttnRes gain", labels: ["11 layers", "20 layers", "45 layers"], values: [0.054, 0.067, 0.097] }], {
      x: M, y: 1.6, w: 6.6, h: 5.2, barDir: "col", barGapWidthPct: 60, chartColors: [X.attn], showValue: true, dataLabelPosition: "outEnd",
      dataLabelColor: X.ink, dataLabelFormatCode: "0.000", valAxisMinVal: 0, valAxisMaxVal: 0.12, valAxisMajorUnit: 0.02, valAxisLabelFormatCode: "0.00",
      showLegend: false, showTitle: true, title: "Gain vs baseline, same parameters (77M)", ...chartText, objectName: "depth-chart" });
    const pts = [
      ["Depth", "From 11 to 45 layers, the gain almost doubles. Going deeper costs the baseline 0.100 nats, AttnRes only 0.057."],
      ["Block vs Full", "Block keeps 94% of Full AttnRes's gain. A single block keeps 31%, the same as the paper."],
      ["Magnitude", "The same bounded sawtooth as in Track S and the paper's figure."],
    ];
    pts.forEach(([h, d], i) => {
      const y = 1.65 + i * 1.48;
      box(s, 7.5, y, 5.23, 1.36, X.soft, "pt-" + i);
      T(s, [{ text: h, options: { bold: true, color: X.Q, fontSize: 18, breakLine: true } }, { text: d, options: { fontSize: 16 } }], { x: 7.7, y: y + 0.12, w: 4.9, h: 1.4 });
    });
    verdict(s, "ok", "Reproduced", 7.5, 6.2, 5.23, 0.55, 17);
    source(s, "docs/TRACK_Q_REPRODUCTION.md R2, R4, R7 · results/figures/qwen3/story/r7_depth.png");
    s.addNotes("Speaker 3 · ~45 s.\nThe paper also says AttnRes helps deeper models more. We kept the parameter count fixed and only changed the depth. The gain grows from 0.054 at 11 layers to 0.097 at 45 layers. Put differently, going deeper costs the baseline 0.1 nats, but AttnRes only about half of that.\nBlock also keeps 94 percent of Full AttnRes's gain, and one single block keeps 31 percent, exactly the paper's number.");
  }

  // 12. Removal test
  {
    const s = slide("Where the gain comes from: one early channel", 2);
    T(s, [{ text: "Removal test: ", options: { bold: true } }, { text: "on a trained 0.6B model, cut one source out of every later layer's mix, then measure how much the loss rises. No retraining." }],
      { x: M, y: 1.6, w: CW, h: 0.8, fontSize: 18 });
    const rows = [
      ["Remove block 1 (first 3–4 layers)", 1.7, "+1.0 to 1.7 nats", X.no, ""],
      ["Remove any other block", 0.16, "≤ +0.16 nats", X.base, ""],
      ["Remove the embedding", 0.0014, "+0.0014 nats", X.base, "although it gets 15–57% of the weight"],
    ];
    const bx = 4.75, maxW = 5.0;
    rows.forEach(([lab, v, txt, col, note], i) => {
      const y = 2.75 + i * 1.08;
      T(s, lab, { x: M, y, w: 4.0, h: 0.8, fontSize: 18, bold: true, valign: "middle", color: X.navy });
      s.addShape(pres.shapes.RECTANGLE, { x: bx, y: y + 0.15, w: Math.max(0.06, (v / 1.7) * maxW), h: 0.5, fill: { color: col }, line: { color: col, width: 0 } });
      T(s, txt, { x: bx + Math.max(0.06, (v / 1.7) * maxW) + 0.15, y, w: 2.6, h: 0.8, fontSize: 20, bold: true, color: col === X.no ? X.no : X.ink, valign: "middle" });
      if (note) T(s, note, { x: bx + 2.0, y, w: 5.3, h: 0.8, fontSize: 17, italic: true, color: X.muted, valign: "middle" });
    });
    box(s, M, 6.0, CW, 0.75, X.soft, "take");
    T(s, "One early channel carries the long-range reading, not the embedding.", { x: M + 0.3, y: 6.0, w: CW - 0.6, h: 0.75, fontSize: 19, bold: true, color: X.Q, valign: "middle" });
    source(s, "docs/TRACK_Q_REPRODUCTION.md R5 · results/figures/qwen3/insight/early_channel.png · 0.6B and 0.15B checkpoints");
    s.addNotes("Speaker 3 · ~55 s.\nNext we asked where the gain comes from. The weight maps suggest the embedding is read everywhere, so we checked with a removal test: on a trained model, we cut one source out of every later layer's mix, and measured how much the loss went up.\nRemoving the first block costs more than one nat. Any other block costs at most 0.16, and the embedding almost nothing, even though it gets up to 57 percent of the weight.\nSo the long-range reading goes through one early channel, which the weight maps alone do not show.");
  }

  // 13. V2
  {
    const s = slide("A simpler design that keeps the full gain", 2);
    T(s, "V2: after block 1, each layer mixes only", { x: M, y: 1.6, w: 6.0, h: 0.45, fontSize: 18, bold: true, color: X.navy });
    ["embedding", "block 1", "sum of the rest"].forEach((t, i) => {
      s.addText(t, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.1, x: M + i * 2.0, y: 2.15, w: 1.85, h: 0.7, fill: { color: X.ours },
        color: X.white, fontFace: FONT, fontSize: 16, bold: true, align: "center", valign: "middle", margin: 0 });
    });
    T(s, "3 sources instead of 7–9 (plus separate pseudo-queries for attention's query and key/value)", { x: M, y: 2.95, w: 6.0, h: 0.75, fontSize: 15, color: X.muted });
    bullets(s, [
      "109% of Block's gain at every depth; better than Block in 6 of 7 seed pairs",
      "0.6B: V2 1.382 ≈ Full 1.382 < Block 1.385 (1 seed: “matches”, not “beats”)",
      "Keeps the gain even though its hidden state grows like the baseline's: the early channel is what matters",
    ], { x: M, y: 3.85, w: 6.0, h: 2.9, fontSize: 17 });
    s.addChart(pres.charts.BAR, [
      { name: "Block AttnRes (7–9 sources)", labels: ["11 layers", "20 layers", "45 layers"], values: [0.054, 0.067, 0.097] },
      { name: "V2 (3 sources)", labels: ["11 layers", "20 layers", "45 layers"], values: [0.059, 0.073, 0.106] },
    ], { x: 6.85, y: 1.6, w: 5.9, h: 5.2, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: [X.attn, X.ours],
      showValue: true, dataLabelPosition: "outEnd", dataLabelColor: X.ink, dataLabelFormatCode: "0.000", dataLabelFontSize: 13, valAxisMinVal: 0, valAxisMaxVal: 0.12,
      valAxisMajorUnit: 0.02, valAxisLabelFormatCode: "0.00", showLegend: true, legendPos: "b", showTitle: true,
      title: "Loss reduction vs baseline, same parameters", ...chartText, dataLabelFontSize: 13, objectName: "v2-chart" });
    source(s, "docs/TRACK_Q_VARIANTS.md §2 (V2), §3, §4 · results/figures/qwen3/r2/gain_by_depth.png, confirm_0.6b.png");
    s.addNotes("Speaker 3 · ~50 s.\nIf one early channel does the work, we should not need eight sources. Our design V2 lets each layer mix only three: the embedding, block one, and the plain sum of everything else. We wrote the prediction before training.\nV2 gets 109 percent of Block's gain at all three depths, and beats Block in six of seven seed pairs. At 0.6B it matches Full AttnRes; with one seed we say 'matches', not 'beats'.\nV2 keeps this gain even though its hidden state grows like the baseline's, which again points to the early channel as the main source of the gain.");
  }

  // 14. Both tracks side by side: scale
  {
    const s = slide("The loss gain holds from 10M to 0.6B parameters", 3);
    const cats = ["9.6M", "28M", "51M", "77M", "113M", "441M", "Paper"];
    s.addChart(pres.charts.BAR, [
      { name: "Track S · own GPT, WikiText-103", labels: cats, values: [0.045, 0.067, 0.080, 0, 0.076, 0, 0] },
      { name: "Track Q · Qwen3-style, cosmopedia-v2", labels: cats, values: [0, 0, 0, 0.049, 0, 0.042, 0] },
      { name: "Paper (Table 2, upper end)", labels: cats, values: [0, 0, 0, 0, 0, 0, 0.026] },
    ], { x: M, y: 1.6, w: 7.7, h: 5.2, barDir: "col", barGrouping: "stacked", barGapWidthPct: 45, chartColors: [X.S, X.Q, X.base],
      showValue: true, dataLabelPosition: "inEnd", dataLabelColor: X.white, dataLabelFormatCode: "0.000;-0.000;;", dataLabelFontSize: 13,
      valAxisMinVal: 0, valAxisMaxVal: 0.09, valAxisMajorUnit: 0.02, valAxisLabelFormatCode: "0.00", showLegend: true, legendPos: "b",
      showTitle: true, title: "Loss reduction of Block AttnRes vs baseline, by model size", ...chartText, dataLabelFontSize: 13, objectName: "scale-chart" });
    verdict(s, "ok", "H2 holds at every size", 8.65, 1.75, 4.08, 0.6, 18);
    bullets(s, [
      "Lower loss at every size we tested, from 10M to 0.6B parameters",
      "Two different setups (model shape, data, scale) agree",
      "Gains of 0.04–0.08 nats vs the paper's 0.02–0.026, partly because we train for much shorter",
    ], { x: 8.65, y: 2.65, w: 4.08, h: 4.1, fontSize: 18 });
    source(s, "results/TABLES.md T3 (3 seeds each) · docs/TRACK_Q_REPRODUCTION.md R1 (77M: 3 seeds; 441M: 1 seed)");
    s.addNotes("Speaker 3 · ~35 s.\nNow let me put the two tracks side by side. From 10 million to 0.6 billion parameters, AttnRes lowers the loss at every size we tested, in two different setups with different models and data. Our gains are larger than the paper's, partly because we train for much shorter.");
  }

  // 15. Joint insight
  {
    const s = slide("One knob in both tracks: how fast depth weights form early", 3);
    const col = [
      [X.Q, "Track Q · next-word prediction", "Freeze the pseudo-queries for the first 24% of training", "Half of the gain is lost, for good", "→ they must form early"],
      [X.S, "Track S · masked LM", "Depth weights lock onto a few sources within 200 steps", "Slowing them 10× (D4) fixes the loss", "→ they must not form too fast"],
    ];
    col.forEach(([c, h, a, b, k], i) => {
      const x = M + i * 6.17;
      box(s, x, 1.65, 5.96, 3.35, X.soft, "col-" + i);
      s.addShape(pres.shapes.RECTANGLE, { x, y: 1.65, w: 5.96, h: 0.6, fill: { color: c }, line: { color: c, width: 0 } });
      T(s, h, { x: x + 0.3, y: 1.65, w: 5.4, h: 0.6, fontSize: 19, bold: true, color: X.white, valign: "middle" });
      T(s, [{ text: a, options: { breakLine: true } }, { text: b, options: { bold: true, breakLine: true } }, { text: k, options: { bold: true, color: c } }],
        { x: x + 0.3, y: 2.45, w: 5.4, h: 2.5, fontSize: 22, paraSpaceAfter: 14 });
    });
    box(s, M, 5.3, CW, 1.4, X.navy, "insight");
    circle(s, IC.key, M + 0.3, 5.57, 0.85, X.ours, "key");
    T(s, "How fast the depth weights form early is a key knob, and the right speed depends on the task.",
      { x: M + 1.4, y: 5.3, w: CW - 1.7, h: 1.4, fontSize: 22, bold: true, color: X.white, valign: "middle" });
    source(s, "docs/TRACK_Q_VARIANTS.md V5 (warm-up) · results/TABLES.md T7, T9 · figS_entropy");
    s.addNotes("Speaker 3 · ~45 s.\nBeyond loss, the two tracks also point to the same knob: how fast the depth weights form early in training.\nIn Track Q, if we freeze the pseudo-queries for the first quarter of training, half of the gain is lost for good. So for next-word prediction, the depth weights must form early.\nIn Track S, masked LM forms its depth weights too fast and gets stuck, and slowing them fixes this.\nSo the right speed depends on the task.");
  }

  // =====================================================================
  // WRAP-UP  (Speaker 1)
  // 15. Agent workflow
  {
    const s = slide("How we used the coding agent, and where we said no", 3);
    const ph = [[IC.book, "Plan", "Course rules → protocol and claim wording"], [IC.code, "Build & run", "Model code, tests, run pipeline, crash recovery"],
      [IC.flask, "Analyse", "Diagnoses from training curves, figures, tables"]];
    ph.forEach(([img, h, d], i) => {
      const y = 1.65 + i * 1.7;
      box(s, M, y, 5.4, 1.5, X.soft, "ph-" + i);
      circle(s, img, M + 0.25, y + 0.32, 0.85, X.navy, "phc-" + i);
      T(s, [{ text: h, options: { bold: true, fontSize: 20, color: X.navy, breakLine: true } }, { text: d, options: { fontSize: 16 } }], { x: M + 1.35, y: y + 0.18, w: 3.9, h: 1.2, valign: "middle" });
    });
    box(s, 6.3, 1.65, 6.43, 4.9, X.navy, "review");
    T(s, "Checked, not trusted", { x: 6.6, y: 1.85, w: 5.9, h: 0.5, fontSize: 22, bold: true, color: X.white });
    const ep = [
      ["Proof before speed-ups", "Its 3× faster rewrite of the model was accepted only after a test showed identical outputs and gradients."],
      ["Asked for more evidence", "A negative result it under-reported led to two extra pre-registered tests."],
      ["Checked against code", "Its description of the other track was checked against the real code before merging."],
    ];
    T(s, ep.flatMap(([h, d], i) => [{ text: h, options: { bold: true, color: "F2B27A", breakLine: true } }, { text: d, options: { color: "E6EAF0", breakLine: i < ep.length - 1 } }]),
      { x: 6.6, y: 2.45, w: 5.85, h: 4.0, fontSize: 16, paraSpaceAfter: 8 });
    source(s, "AI_USAGE.md (ledger and critical-review episodes) · logs/agents/ · Claude Code (Claude Opus 5.5)");
    s.addNotes("Speaker 1 · ~45 s.\nA word on how we worked. We used a coding agent, Claude Code, in every phase: planning, building and running the experiments, and analysis. Each important use is logged together with how we checked it.\nWe did not accept its output blindly. For example, when it proposed a three times faster rewrite of the model, we accepted it only after a test showed identical outputs and gradients.");
  }

  // 16. Limitations + demo
  {
    const s = slide("Limitations, and how to check any number", 3);
    box(s, M, 1.65, 5.9, 5.05, X.soft, "lim");
    circle(s, IC.warn, M + 0.3, 1.85, 0.7, X.navy, "limc");
    T(s, "Limitations", { x: M + 1.2, y: 1.85, w: 4.4, h: 0.7, fontSize: 22, bold: true, color: X.navy, valign: "middle" });
    bullets(s, [
      "Small scale (≤ 0.6B parameters): we test the direction of each claim, not the paper's exact numbers",
      "Not tested: the paper's optimiser (Muon), mixture-of-experts, its learning-rate schedule",
      "Some effects are close to run-to-run noise (±0.013)",
      "D4 helps masked LM but costs a little on next-word prediction",
    ], { x: M + 0.3, y: 2.8, w: 5.35, h: 3.8, fontSize: 17 });
    box(s, 6.8, 1.65, 5.93, 5.05, X.ink, "demo");
    circle(s, IC.terminal, 7.1, 1.85, 0.7, X.ours, "democ");
    T(s, "Demo (runs on CPU)", { x: 8.0, y: 1.85, w: 4.6, h: 0.7, fontSize: 22, bold: true, color: X.white, valign: "middle" });
    const cmds = [["$ bash scripts/smoke.sh", "unit tests + tiny training runs"], ["$ python scripts/report_tables.py", "rebuilds every table from the run registry"],
      ["table row → run_id → config → code version", "every number is traceable"]];
    T(s, cmds.flatMap(([c, d], i) => [{ text: c, options: { fontFace: "Courier New", bold: true, color: "F2B27A", breakLine: true } }, { text: d, options: { color: "E6EAF0", breakLine: i < cmds.length - 1 } }]),
      { x: 7.1, y: 2.85, w: 5.4, h: 3.7, fontSize: 17, paraSpaceAfter: 12 });
    source(s, "docs/DEMO.md · results/CLAIMS_TO_ARTIFACTS.md · frozen tag week12-freeze");
    s.addNotes("Speaker 1 · ~40 s.\nLimitations. Our models are small, so we test the direction of each claim, not the paper's exact numbers. We did not test the paper's optimiser, mixture-of-experts, or its schedule. And some effects are close to run-to-run noise.\nEverything can be checked. One script runs the tests on CPU, every table is rebuilt from the run registry, and each number links back to its config and code version. [Switch to the terminal if time allows.]");
  }

  // 17. Conclusion
  {
    const s = slide("What we can claim", 3);
    const H = (t, fill) => ({ text: t, options: { bold: true, color: X.white, fill: { color: fill } } });
    const V = (t, c) => ({ text: t, options: { bold: true, color: c } });
    const rows = [
      [H("", X.navy), H("Track S", X.S), H("Track Q", X.Q), H("Verdict", X.navy)],
      [V("H1 · bounded magnitude", X.navy), "✓ same pattern as the paper", "✓ same pattern as the paper", V("✓ REPRODUCED", X.ok)],
      [V("H2 · lower loss", X.navy), "✓ 4 sizes, 2 datasets, test split", "✓ 0.15B and 0.6B", V("✓ SUPPORTED", X.ok)],
      [V("Beyond the paper", X.navy), "D4: AttnRes now helps masked LM", "V2: 3 sources match Block", V("new findings", X.ours)],
    ];
    s.addTable(rows, { x: M, y: 1.65, w: CW, colW: [2.9, 3.45, 2.75, 3.03], fontFace: FONT, fontSize: 17, color: X.ink, valign: "middle",
      border: { type: "solid", pt: 1, color: X.line }, rowH: [0.55, 0.72, 0.72, 0.72], margin: [4, 10, 4, 10], objectName: "claims" });
    T(s, "Thank you · questions welcome", { x: M, y: 5.6, w: CW, h: 0.9, fontSize: 30, bold: true, color: X.navy, align: "center", valign: "middle" });
    source(s, "report/report.pdf · results/TABLES.md · docs/TRACK_Q*.md · frozen tag week12-freeze");
    s.addNotes("Speaker 1 · ~25 s.\nTo sum up. Both parts of the claim reproduce in both tracks: the hidden state stays bounded, as in the paper's figure, and the loss is lower. Beyond the paper, we found a fix that makes AttnRes work for masked language models, and a three-source design that matches Block. Thank you, we are happy to take questions.");
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });
