import csv
import datetime
import json
import os
import re
import sys

from bs4 import BeautifulSoup

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sentiment_arc as sa

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
TOPIC_REPORT = os.path.join(OUTPUT_DIR, "topic_model_report.html")


def gather_corpus():
    entries = sa.load_all_files(sa.CORPORA_DIRS)
    passages = []
    for folder, path, year in entries:
        fname = os.path.basename(path)
        for text in sa.read_passages(path):
            if text.strip():
                passages.append({
                    "folder": folder,
                    "year": year,
                    "file": fname,
                    "text": text,
                })
    with open(os.path.join(OUTPUT_DIR, "sentiment_arc.csv"),
              encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(passages), \
        f"arc CSV has {len(rows)} rows but corpus has {len(passages)} passages"
    for row, p in zip(rows, passages):
        p["n"] = int(row["passage_number"])
        p["score"] = float(row["score"])
    return entries, passages


def build_yearly(passages):
    yearly = {}
    for p in passages:
        s = yearly.setdefault(p["year"], [])
        s.append(p["score"])
    return [{"year": y, "mean": sum(v) / len(v), "count": len(v)}
            for y, v in sorted(yearly.items())]


def extract_topics():
    soup = BeautifulSoup(open(TOPIC_REPORT, encoding="utf-8").read(),
                         "html.parser")
    periods = []
    for section in soup.select("section.folder"):
        folder = section.h2.contents[0].strip()
        tagline = section.select_one(".tagline").get_text(strip=True)
        models = {}
        for panel in section.select(".panel"):
            k = 20 if panel.get("id", "").endswith("b") else 10
            meta = {}
            for span in panel.select(".meta span"):
                b = span.find("b")
                if b:
                    meta[span.get_text(strip=True).split(b.text)[0].strip()] \
                        = b.get_text(strip=True)
            topics = []
            for card in panel.select(".grid > .card"):
                npmi = float(card.select_one(".coh").get_text()
                             .replace("NPMI", "").strip())
                words = []
                for chip in card.select(".char-chip"):
                    words.append({
                        "w": chip.b.get_text(strip=True),
                        "pct": chip.i.get_text(strip=True),
                        "bar": re.search(
                            r"width:([\d.]+)%", chip.select_one(".chipbar")
                            .get("style")).group(1),
                    })
                reps = []
                for li in card.select(".reps li"):
                    meta_txt = li.select_one(".doc-meta").get_text(" ",
                                                                    strip=True)
                    theta = re.search(r"θ=([\d.]+)%", meta_txt)
                    reps.append({
                        "title": li.select_one(".doc-title")
                                   .get_text(strip=True),
                        "meta": meta_txt,
                        "theta": float(theta.group(1)) if theta else 0.0,
                        "preview": li.select_one(".doc-preview")
                                     .get_text(strip=True),
                    })
                topics.append({
                    "id": int(re.search(r"\d+", card.h3.get_text()).group()),
                    "npmi": npmi,
                    "words": words,
                    "reps": reps,
                })
            models[str(k)] = {"meta": meta, "topics": topics}
        periods.append({"folder": folder, "tagline": tagline,
                        "models": models})
    return periods


def html_escape(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def dump_json(data):
    return json.dumps(data, ensure_ascii=False).replace("</", "<\\/")


TEMPLATE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lu Xun Corpus — Sentiment Analysis</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2733;--muted:#66788a;--line:#dde4ec;
--pos:#2a9d8f;--neg:#d1495b;--accent:#3459a6}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.55 "Noto Sans SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif}
header{background:linear-gradient(120deg,#1d3557,#3459a6);color:#fff;padding:28px 32px 20px}
header h1{margin:0 0 4px;font-size:24px;font-weight:700}
header p{margin:0;color:#c8d6ee;font-size:13px}
.chips{display:flex;flex-wrap:wrap;gap:10px;margin-top:14px}
.chip{background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.25);
border-radius:8px;padding:6px 12px;font-size:13px}
.chip b{font-size:16px;margin-right:4px}
nav{display:flex;gap:6px;padding:10px 32px;background:var(--card);
border-bottom:1px solid var(--line);position:sticky;top:0;z-index:10;flex-wrap:wrap}
nav button{border:1px solid var(--line);background:#eef2f7;color:var(--ink);
padding:8px 16px;border-radius:8px;cursor:pointer;font-size:14px}
nav button.active{background:var(--accent);border-color:var(--accent);color:#fff}
main{padding:20px 32px 60px;max-width:1200px;margin:0 auto}
section{display:none}
section.active{display:block}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:18px;margin-bottom:18px}
.card h2{margin:0 0 12px;font-size:17px}
.card h2 small{color:var(--muted);font-weight:400;font-size:12px;margin-left:8px}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin-bottom:18px}
.metric{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;text-align:center}
.metric .v{font-size:26px;font-weight:700;color:var(--accent)}
.metric .l{font-size:12px;color:var(--muted);margin-top:2px}
.chartwrap{position:relative}
.chartwrap svg{width:100%;height:auto;display:block;cursor:crosshair;
background:#fcfdfe;border:1px solid var(--line);border-radius:8px}
.tooltip{position:fixed;pointer-events:none;background:#1c2733;color:#fff;
padding:8px 10px;border-radius:8px;font-size:12px;max-width:320px;line-height:1.4;
z-index:50;display:none;box-shadow:0 4px 14px rgba(0,0,0,.25)}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:8px 0}
.controls label{font-size:13px;color:var(--muted)}
.controls input,.controls select{border:1px solid var(--line);border-radius:8px;
padding:6px 10px;font-size:13px}
.controls button{border:1px solid var(--line);background:#eef2f7;border-radius:8px;
padding:6px 12px;cursor:pointer;font-size:13px}
.detail{border:1px solid var(--line);border-radius:10px;background:#fcfdfe;padding:14px;margin-top:12px}
.detail .hd{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;margin-bottom:8px}
.badge{display:inline-block;border-radius:999px;padding:2px 10px;font-size:12px;font-weight:600;color:#fff}
.badge.pos{background:var(--pos)}.badge.neg{background:var(--neg)}
.badge.neu{background:#8a97a5}
.detail .txt{white-space:pre-wrap;font-size:14px;line-height:1.8;max-height:320px;overflow:auto}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border-bottom:1px solid var(--line);padding:7px 10px;text-align:left}
th{background:#eef2f7;cursor:pointer;position:sticky;top:0;user-select:none}
th.nosort{cursor:default}
tr:hover td{background:#f2f6fb}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.bar{height:8px;border-radius:4px;display:inline-block;vertical-align:middle}
.zpos{background:#e0f2ef;color:#17756a}.zneg{background:#f9e3e7;color:#a4283a}
.grid2x{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:14px;margin-bottom:18px}
.tcard{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;cursor:pointer;transition:box-shadow .15s}
.tcard:hover{box-shadow:0 3px 12px rgba(30,50,80,.10)}
.tcard.open{border-color:var(--accent)}
.tcard .hd{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
.tcard .hd h3{font-size:15px;margin:0}
.cohb{font-size:11px;font-weight:700;border-radius:999px;padding:2px 10px}
.cohb.hi{background:#e0f2ef;color:#17756a}.cohb.mid{background:#eef2f7;color:#66788a}.cohb.lo{background:#f9e3e7;color:#a4283a}
.tword{display:flex;align-items:center;gap:8px;font-size:13px;padding:2px 0}
.tword b{min-width:5.5em}
.tword i{font-style:normal;color:var(--muted);font-size:11px;width:2.6em;text-align:right}
.tword .chipbar{height:6px;border-radius:3px;background:var(--accent);opacity:.55;flex:1;max-width:120px}
.tcard .reps{display:none;margin-top:10px;border-top:1px dashed var(--line);padding-top:8px}
.tcard.open .reps{display:block}
.tcard .reps .doc-title{font-weight:600;font-size:13px;display:block}
.tcard .reps .doc-meta{color:var(--muted);font-size:11px;display:block;margin:2px 0}
.tcard .reps .doc-preview{color:#44566b;font-size:12px;line-height:1.7;display:block;margin-bottom:8px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden}
.seg button{border:0;background:#eef2f7;padding:6px 14px;cursor:pointer;font-size:13px}
.seg button.on{background:var(--accent);color:#fff}
.scroll{max-height:420px;overflow:auto;border:1px solid var(--line);border-radius:8px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:900px){.grid2{grid-template-columns:1fr}}
.snippet{cursor:pointer}
.scorechip{font-variant-numeric:tabular-nums;font-weight:600}
.note{color:var(--muted);font-size:12px;margin-top:8px}
.legend{display:flex;gap:16px;font-size:12px;color:var(--muted);margin-top:6px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{width:18px;height:4px;border-radius:2px;display:inline-block}
.pcards{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}
.pcard{border:1px solid var(--line);border-radius:10px;padding:12px;cursor:pointer;background:#fcfdfe}
.pcard:hover{box-shadow:0 2px 10px rgba(30,50,80,.10)}
.pcard .hd{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}
.pmeta{font-size:12px;color:var(--muted);margin:5px 0}
.prow{display:flex;gap:8px;align-items:baseline;padding:6px 4px;border-bottom:1px dotted var(--line);
cursor:pointer;font-size:13px;border-radius:6px}
.prow:hover{background:#f2f6fb}
.prow .t{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
footer{color:var(--muted);font-size:12px;padding:0 32px 30px;max-width:1200px;margin:0 auto}
</style>
</head>
<body>
<header>
  <h1>魯迅 Corpus — Sentiment Arc Analysis</h1>
  <p>Chronological sentiment scoring of Lu Xun's writings (1907–1936) with a
  Douban-review logistic-regression classifier · score = P(positive) − P(negative)</p>
  <div class="chips">
    <div class="chip"><b>__N_PASS__</b> passages</div>
    <div class="chip"><b>__N_FILES__</b> files</div>
    <div class="chip"><b>__YEARS__</b> year range</div>
    <div class="chip"><b>__ACC__</b> model accuracy</div>
    <div class="chip"><b>__N_REV__</b> training reviews</div>
  </div>
</header>
<nav id="nav">
  <button data-tab="overview" class="active">Overview</button>
  <button data-tab="arc">Sentiment arc (whole corpus)</button>
  <button data-tab="periods">By period</button>
  <button data-tab="model">Classifier</button>
  <button data-tab="topics">Topic models</button>
  <button data-tab="explorer">Passage explorer</button>
</nav>
<main>
<section id="tab-overview" class="active">
  <div class="card"><h2>Mean sentiment by year
    <small>click a bar to open that year in the explorer</small></h2>
    <div class="chartwrap" id="yearly"></div>
  </div>
  <div class="card"><h2>Periods
    <small>click a period to open its full arc in the By-period tab</small></h2>
    <div id="ovPeriods"></div>
  </div>
  <div class="card"><h2>Extremes <small>3 highest &amp; 3 lowest scoring
    passages of the whole corpus — click one to read it in the explorer</small></h2>
    <div id="ovExtremes"></div>
  </div>
</section>

<section id="tab-arc">
  <div class="card">
    <h2>Sentiment arc — all passages in chronological order</h2>
    <div class="legend">
      <span><i class="sw" style="background:var(--pos)"></i>positive score</span>
      <span><i class="sw" style="background:var(--neg)"></i>negative score</span>
      <span><i class="sw" style="background:#3459a6"></i>10-passage moving average</span>
      <span>scroll = zoom · drag = pan · double-click = reset · click point = read passage</span>
    </div>
    <div class="chartwrap" id="arcFull"></div>
    <div id="arcFullDetail"></div>
  </div>
</section>

<section id="tab-periods">
  <div class="card"><h2>Corpora 07-18 <small id="pc1"></small></h2>
    <div class="chartwrap" id="arcP1"></div><div id="detP1"></div></div>
  <div class="card"><h2>Corpora 19-27 <small id="pc2"></small></h2>
    <div class="chartwrap" id="arcP2"></div><div id="detP2"></div></div>
  <div class="card"><h2>Corpora 28-36 <small id="pc3"></small></h2>
    <div class="chartwrap" id="arcP3"></div><div id="detP3"></div></div>
</section>

<section id="tab-model">
  <div class="metrics" id="modelCards"></div>
  <div class="grid2">
    <div class="card"><h2>Confusion matrix <small>rows = true, cols = predicted (0=neg, 1=pos)</small></h2>
      <table id="cm"></table>
      <div class="note" id="cmNote"></div></div>
    <div class="card"><h2>Dataset <small>Douban reviews (qhchina-data) + 400 hand-labelled reviews</small></h2>
      <table id="dsTable"></table></div>
  </div>
  <div class="grid2">
    <div class="card"><h2>Top 20 positive-weight words <small>coef · mean TF-IDF</small></h2>
      <table id="wPos"></table></div>
    <div class="card"><h2>Top 20 negative-weight words <small>coef · mean TF-IDF</small></h2>
      <table id="wNeg"></table></div>
  </div>
  <div class="card"><h2>200 most common words <small>frequency per 10k tokens per class and
    two-proportion z-score (positive − negative)</small></h2>
    <div class="controls"><input id="wSearch" placeholder="search word…"></div>
    <div class="scroll"><table id="wCommon"></table></div>
    <div class="note" id="wCount"></div></div>
</section>

<section id="tab-topics">
  <div class="card">
    <h2>LDA topic models <small>qhchina LDAGibbsSampler · jieba words ·
      punctuation + qhchina stopwords removed · top 10 words &amp; 2
      representative docs per topic</small></h2>
    <div class="controls">
      <div id="tPeriods"></div>
      <div id="tK"></div>
    </div>
    <div class="chips" id="tStats" style="margin:6px 0 4px"></div>
    <div class="note" id="tTagline"></div>
  </div>
  <div class="grid2x" id="topicGrid"></div>
  <div class="card"><h2>Topic mix per period <small>mean NPMI of each topic
    (10-topic models)</small></h2>
    <div class="chartwrap" id="topicNpmi"></div>
  </div>
</section>

<section id="tab-explorer">
  <div class="card">
    <h2>Passage explorer</h2>
    <div class="controls">
      <input id="q" placeholder="search text…" size="24">
      <select id="fPeriod"><option value="">all periods</option></select>
      <select id="fYear"><option value="">all years</option></select>
      <label>min <input id="fMin" type="number" step="0.1" min="-1" max="1" value="-1" style="width:70px"></label>
      <label>max <input id="fMax" type="number" step="0.1" min="-1" max="1" value="1" style="width:70px"></label>
      <button id="fReset">reset</button>
      <span class="note" id="exCount" style="margin:0"></span>
    </div>
    <div class="scroll" style="max-height:520px"><table id="exTable"></table></div>
    <div id="exDetail"></div>
  </div>
</section>
</main>
<footer>Built __GENERATED__ · data: outputs/sentiment_arc.csv, outputs/eval_metrics.json,
outputs/topic_model_report.html (word-level LDA incl. Corpora 1918) ·
model: outputs/sentiment_model.joblib (scikit-learn LogisticRegression on TF-IDF of jieba tokens)</footer>
<div class="tooltip" id="tip"></div>

<script id="data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById("data").textContent);
const P = DATA.passages;
const tip = document.getElementById("tip");
const $ = id => document.getElementById(id);
const fmt = v => (v >= 0 ? "+" : "") + v.toFixed(3);
const scoreClass = v => v > 0.05 ? "pos" : (v < -0.05 ? "neg" : "neu");
const esc = s => s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
const snip = (s, n) => s.length > n ? s.slice(0, n) + "…" : s;

function showTip(html, x, y){
  tip.innerHTML = html; tip.style.display = "block";
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(x + 14, innerWidth - w - 10) + "px";
  tip.style.top = (y - h - 12 < 8 ? y + 16 : y - h - 12) + "px";
}
function hideTip(){ tip.style.display = "none"; }

function movingAvg(scores, w){
  const out = new Array(scores.length).fill(null);
  let sum = 0;
  for (let i = 0; i < scores.length; i++){
    sum += scores[i];
    if (i >= w) sum -= scores[i - w];
    if (i >= w - 1) out[i] = sum / w;
  }
  return out;
}

function arcChart(el, data, detailEl, label){
  const N = data.length;
  const W = 900, H = 300, L = 44, R = 10, T = 10, B = 26;
  const svgNS = "http://www.w3.org/2000/svg";
  el.innerHTML = "";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  el.appendChild(svg);
  const state = {i0: 0, i1: N - 1, hover: -1, sel: -1};
  const yOf = v => T + (1 - (v + 1) / 2) * (H - T - B);
  const xOf = (i, i0, i1) => i1 === i0 ? L + (W - L - R) / 2 :
    L + (i - i0) / (i1 - i0) * (W - L - R);
  const iOf = (px, i0, i1) => i0 + Math.round((px - L) / (W - L - R) * (i1 - i0));

  function render(){
    svg.innerHTML = "";
    const {i0, i1} = state;
    const clip = document.createElementNS(svgNS, "clipPath");
    clip.id = "clip" + el.id;
    clip.innerHTML = `<rect x="${L}" y="${T}" width="${W-L-R}" height="${H-T-B}"/>`;
    svg.appendChild(clip);
    let ticks = "";
    for (const v of [-1, -0.5, 0, 0.5, 1]){
      const y = yOf(v);
      ticks += `<line x1="${L}" y1="${y}" x2="${W-R}" y2="${y}" stroke="${v===0?'#9aa7b5':'#e4eaf1'}" stroke-dasharray="${v===0?'5 4':''}"/>`;
      ticks += `<text x="${L-6}" y="${y+4}" font-size="10" fill="#66788a" text-anchor="end">${v}</text>`;
    }
    const step = Math.max(1, Math.ceil((i1 - i0) / 12));
    for (let i = Math.ceil(i0 / step) * step; i <= i1; i += step){
      const x = xOf(i, i0, i1);
      ticks += `<line x1="${x}" y1="${H-B}" x2="${x}" y2="${H-B+4}" stroke="#9aa7b5"/>`;
      ticks += `<text x="${x}" y="${H-B+16}" font-size="10" fill="#66788a" text-anchor="middle">${data[i].n}</text>`;
    }
    svg.innerHTML = ticks;
    const g = document.createElementNS(svgNS, "g");
    g.setAttribute("clip-path", `url(#clip${el.id})`);
    let dRaw = "", dNeg = "";
    let prev = null;
    for (let i = i0; i <= i1; i++){
      const s = data[i].score, x = xOf(i, i0, i1), y = yOf(s);
      if (!prev) dRaw += `M${x.toFixed(1)},${y.toFixed(1)}`;
      else dRaw += `L${x.toFixed(1)},${y.toFixed(1)}`;
      if (prev && (prev.s > 0) !== (s > 0)){
        const f = prev.s / (prev.s - s);
        const zx = prev.x + (x - prev.x) * f;
        dNeg += `<line x1="${zx.toFixed(1)}" y1="${yOf(0)}" x2="${zx.toFixed(1)}" y2="${yOf(0)}"/>`;
      }
      if (s < 0) dNeg += `<line x1="${x.toFixed(1)}" y1="${yOf(0)}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}"/>`;
      prev = {s, x};
    }
    g.innerHTML = `<path d="${dRaw}" fill="none" stroke="url(#grad${el.id})" stroke-width="1.4"/>`;
    const defs = document.createElementNS(svgNS, "defs");
    defs.innerHTML = `<linearGradient id="grad${el.id}" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#2a9d8f"/><stop offset="1" stop-color="#d1495b"/></linearGradient>`;
    svg.appendChild(defs);
    svg.appendChild(g);
    const negG = document.createElementNS(svgNS, "g");
    negG.innerHTML = dNeg;
    negG.setAttribute("stroke", "#d1495b"); negG.setAttribute("stroke-width", "1.4");
    svg.appendChild(negG);
    const ma = movingAvg(data.map(d => d.score), 10);
    let dMA = "";
    for (let i = i0; i <= i1; i++){
      if (ma[i] == null) continue;
      dMA += (dMA ? "L" : "M") + xOf(i, i0, i1).toFixed(1) + "," + yOf(ma[i]).toFixed(1);
    }
    const maP = document.createElementNS(svgNS, "path");
    maP.setAttribute("d", dMA); maP.setAttribute("fill", "none");
    maP.setAttribute("stroke", "#3459a6"); maP.setAttribute("stroke-width", "2");
    svg.appendChild(maP);
    if (state.sel >= 0 && state.sel >= i0 && state.sel <= i1){
      const c = document.createElementNS(svgNS, "circle");
      c.setAttribute("cx", xOf(state.sel, i0, i1));
      c.setAttribute("cy", yOf(data[state.sel].score));
      c.setAttribute("r", 4.5); c.setAttribute("fill", "#f4a511");
      c.setAttribute("stroke", "#fff"); c.setAttribute("stroke-width", "1.5");
      svg.appendChild(c);
    }
    if (state.hover >= i0 && state.hover <= i1){
      const c = document.createElementNS(svgNS, "circle");
      c.setAttribute("cx", xOf(state.hover, i0, i1));
      c.setAttribute("cy", yOf(data[state.hover].score));
      c.setAttribute("r", 3.5); c.setAttribute("fill", "#3459a6");
      svg.appendChild(c);
    }
  }

  let drag = null;
  svg.addEventListener("pointerdown", e => {
    drag = {x: e.clientX, i0: state.i0, i1: state.i1, moved: false};
    svg.setPointerCapture(e.pointerId);
  });
  svg.addEventListener("pointermove", e => {
    const r = svg.getBoundingClientRect();
    const px = (e.clientX - r.left) / r.width * W;
    if (drag && (e.buttons & 1)){
      if (Math.abs(e.clientX - drag.x) > 3) drag.moved = true;
      const di = Math.round((drag.x - e.clientX) / r.width * (drag.i1 - drag.i0));
      const span = drag.i1 - drag.i0;
      let i0 = Math.min(Math.max(0, drag.i0 + di), N - 1 - span);
      state.i0 = i0; state.i1 = i0 + span;
      render(); return;
    }
    const i = iOf(px, state.i0, state.i1);
    if (i >= 0 && i < N){
      state.hover = i; render();
      const d = data[i];
      showTip(`<b>${label} #${d.n}</b> · ${d.year}<br>score = <b>${fmt(d.score)}</b><br>${esc(snip(d.text, 90))}`, e.clientX, e.clientY);
    } else hideTip();
  });
  svg.addEventListener("pointerup", e => {
    if (drag && !drag.moved){
      const r = svg.getBoundingClientRect();
      const i = iOf((e.clientX - r.left) / r.width * W, state.i0, state.i1);
      if (i >= 0 && i < N){ state.sel = i; selectPassage(d, detailEl); }
      render();
    }
    drag = null;
  });
  svg.addEventListener("pointerleave", () => { state.hover = -1; render(); hideTip(); });
  svg.addEventListener("wheel", e => {
    e.preventDefault();
    const r = svg.getBoundingClientRect();
    const px = (e.clientX - r.left) / r.width * W;
    const focus = iOf(px, state.i0, state.i1);
    const k = e.deltaY > 0 ? 1.25 : 0.8;
    let span = Math.round((state.i1 - state.i0) * k);
    span = Math.min(Math.max(9, span), N - 1);
    let i0 = Math.round(focus - (focus - state.i0) * span / (state.i1 - state.i0));
    i0 = Math.min(Math.max(0, i0), N - 1 - span);
    state.i0 = i0; state.i1 = i0 + span;
    render();
  }, {passive: false});
  svg.addEventListener("dblclick", () => { state.i0 = 0; state.i1 = N - 1; state.sel = -1; render(); });
  render();
}

function passageHTML(d){
  return `<div class="hd">
    <b>${d.folder} · ${d.year}</b>
    <span style="color:var(--muted);font-size:12px">${esc(d.file)} · passage #${d.n}</span>
    <span class="badge ${scoreClass(d.score)}">${fmt(d.score)}</span></div>
    <div class="txt">${esc(d.text)}</div>`;
}
function selectPassage(d, el){ el.innerHTML = `<div class="detail">${passageHTML(d)}</div>`; }

function barChart(el, rows, onPick){
  const W = 900, H = 260, L = 44, R = 10, T = 14, B = 40;
  const svgNS = "http://www.w3.org/2000/svg";
  el.innerHTML = "";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  el.appendChild(svg);
  const maxAbs = Math.max(...rows.map(r => Math.abs(r.mean)), 0.05);
  const yOf = v => T + (1 - (v + maxAbs) / (2 * maxAbs)) * (H - T - B);
  const bw = (W - L - R) / rows.length;
  let html = "";
  for (const v of [maxAbs, maxAbs/2, 0, -maxAbs/2, -maxAbs]){
    const y = yOf(v);
    html += `<line x1="${L}" y1="${y}" x2="${W-R}" y2="${y}" stroke="${v===0?'#9aa7b5':'#e4eaf1'}" stroke-dasharray="${v===0?'5 4':''}"/>`;
    html += `<text x="${L-6}" y="${y+4}" font-size="10" fill="#66788a" text-anchor="end">${v.toFixed(2)}</text>`;
  }
  rows.forEach((r, i) => {
    const x = L + i * bw + bw * 0.15, w = bw * 0.7;
    const y0 = yOf(0), y1 = yOf(r.mean);
    html += `<rect class="yrbar" data-i="${i}" x="${x}" y="${Math.min(y0,y1)}" width="${w}"
      height="${Math.max(1, Math.abs(y1-y0))}" rx="2"
      fill="${r.mean >= 0 ? '#2a9d8f' : '#d1495b'}" opacity="0.85"/>`;
    if (rows.length <= 32 || i % Math.ceil(rows.length / 30) === 0)
      html += `<text x="${x + w/2}" y="${H-B+14}" font-size="10" fill="#66788a" text-anchor="middle">${r.year}</text>`;
  });
  svg.innerHTML = html;
  svg.addEventListener("mousemove", e => {
    const r = svg.getBoundingClientRect();
    const i = Math.floor(((e.clientX - r.left) / r.width * W - L) / bw);
    if (i >= 0 && i < rows.length){
      const d = rows[i];
      showTip(`<b>${d.year}</b> · ${d.count} passages<br>mean score = <b>${fmt(d.mean)}</b>`, e.clientX, e.clientY);
    } else hideTip();
  });
  svg.addEventListener("mouseleave", hideTip);
  svg.addEventListener("click", e => {
    const rect = e.target.closest ? e.target : null;
    if (rect && rect.dataset && rect.dataset.i !== undefined && onPick)
      onPick(rows[+rect.dataset.i].year.toString());
  });
}

function wordTable(el, rows, cols, opts){
  el.innerHTML = "<thead><tr>" + cols.map(c =>
    `<th class="${c.num ? 'num' : ''}" ${c.sort ? '' : 'class="nosort" data-nosort="1"'} data-k="${c.k}">${c.t}</th>`).join("") + "</tr></thead><tbody></tbody>";
  const tbody = el.tBodies[0];
  let state = {rows, sortK: cols[0].k, asc: true, q: ""};
  function render(){
    let rs = state.rows.filter(r => !state.q || r[opts.searchKey].includes(state.q));
    rs = rs.slice().sort((a, b) => {
      const x = a[state.sortK], y = b[state.sortK];
      const c = typeof x === "string" ? x.localeCompare(y) : x - y;
      return state.asc ? c : -c;
    });
    tbody.innerHTML = rs.map(r => "<tr>" + cols.map(c =>
      `<td class="${c.num ? 'num' : ''}">${c.fmt ? c.fmt(r) : r[c.k]}</td>`).join("") + "</tr>").join("");
    if (opts.note) opts.note(rs.length);
  }
  el.tHead.addEventListener("click", e => {
    const th = e.target.closest("th");
    if (!th || th.dataset.nosort) return;
    if (state.sortK === th.dataset.k) state.asc = !state.asc;
    else { state.sortK = th.dataset.k; state.asc = true; }
    render();
  });
  if (opts.search){
    opts.search.addEventListener("input", () => {
      state.q = opts.search.value.trim(); render();
    });
  }
  render();
  return state;
}

const PERIODS = [
  {folder: "Corpora 07-18", el: "arcP1", det: "detP1", count: "pc1"},
  {folder: "Corpora 19-27", el: "arcP2", det: "detP2", count: "pc2"},
  {folder: "Corpora 28-36", el: "arcP3", det: "detP3", count: "pc3"},
];

function initExplorer(prefillYear){
  const sel = document.getElementById("fYear");
  if (sel.options.length < 2){
    const years = [...new Set(P.map(p => p.year))].sort();
    for (const y of years) sel.add(new Option(y, y));
    const psel = document.getElementById("fPeriod");
    for (const c of ["Corpora 07-18", "Corpora 19-27", "Corpora 28-36"])
      psel.add(new Option(c, c));
    const tbl = document.getElementById("exTable");
    const cols = [
      {t: "#", k: "n", num: true},
      {t: "year", k: "year", num: true},
      {t: "period", k: "folder"},
      {t: "score", k: "score", num: true, fmt: r => `<span class="scorechip" style="color:${r.score>=0?'var(--pos)':'var(--neg)'}">${fmt(r.score)}</span>`},
      {t: "text", k: "text", fmt: r => `<span class="snippet">${esc(snip(r.text, 110))}</span>`},
    ];
    tbl._state = wordTable(tbl, P, cols, {
      search: document.getElementById("q"),
      searchKey: "text",
      note: n => document.getElementById("exCount").textContent = `${n} passages shown`,
    });
    const thead = tbl.tHead;
    const sortSel = document.createElement("span");
    thead.addEventListener("click", e => {
      const th = e.target.closest("th");
      if (th && !th.dataset.nosort)
        [...thead.rows[0].cells].forEach(c => c.textContent = c.textContent.replace(/ [▲▼]$/, "") + (c === th ? (th.textContent.endsWith(" ▲") ? " ▼" : " ▲") : ""));
    });
    ["q","fPeriod","fYear","fMin","fMax"].forEach(id =>
      $(id).addEventListener("input", applyFilters));
    $("fReset").addEventListener("click", () => {
      $("q").value = ""; $("fPeriod").value = ""; $("fYear").value = "";
      $("fMin").value = -1; $("fMax").value = 1; applyFilters();
    });
  }
  $("fYear").value = prefillYear || "";
  applyFilters();
}
function applyFilters(){
  const q = $("q").value.trim(), pe = $("fPeriod").value, ye = $("fYear").value;
  const mn = parseFloat($("fMin").value), mx = parseFloat($("fMax").value);
  const tbl = document.getElementById("exTable");
  const state = tbl._state;
  const rows = P.filter(p =>
    (!q || p.text.includes(q)) && (!pe || p.folder === pe) &&
    (!ye || p.year === +ye) && p.score >= mn && p.score <= mx);
  const cols = [
    {t: "#", k: "n", num: true},
    {t: "year", k: "year", num: true},
    {t: "period", k: "folder"},
    {t: "score", k: "score", num: true, fmt: r => `<span class="scorechip" style="color:${r.score>=0?'var(--pos)':'var(--neg)'}">${fmt(r.score)}</span>`},
    {t: "text", k: "text", fmt: r => `<span class="snippet">${esc(snip(r.text, 110))}</span>`},
  ];
  tbl._state = state;
  const sorted = rows.slice().sort((a,b) =>
    state.sortK === "text" ? 0 :
    (state.asc ? a[state.sortK] - b[state.sortK] : b[state.sortK] - a[state.sortK]));
  tbl.tBodies[0].innerHTML = sorted.slice(0, 300).map(r => "<tr>" + cols.map(c =>
    `<td class="${c.num?'num':''}">${c.fmt ? c.fmt(r) : r[c.k]}</td>`).join("") + "</tr>").join("");
  tbl.tBodies[0].querySelectorAll("tr").forEach((tr, i) =>
    tr.addEventListener("click", () => selectPassage(sorted[i], $("exDetail"))));
  document.getElementById("exCount").textContent = `${rows.length} passages${rows.length > 300 ? " (showing first 300)" : ""}`;
}

document.getElementById("nav").addEventListener("click", e => {
  const b = e.target.closest("button");
  if (!b) return;
  document.querySelectorAll("nav button").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  document.querySelectorAll("main section").forEach(s => s.classList.remove("active"));
  document.getElementById("tab-" + b.dataset.tab).classList.add("active");
});

const M = DATA.metrics;
$("modelCards").innerHTML = [
  ["Accuracy", (M.accuracy*100).toFixed(2) + "%"],
  ["Precision", M.precision.toFixed(4)],
  ["Recall", M.recall.toFixed(4)],
  ["F1", M.f1.toFixed(4)],
  ["Train reviews", M.n_train.toLocaleString()],
  ["Test reviews", M.n_test.toLocaleString()],
].map(([l, v]) => `<div class="metric"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");

const cm = M.confusion_matrix;
$("cm").innerHTML = `<thead><tr><th class="nosort"></th><th class="num">pred neg</th><th class="num">pred pos</th></tr></thead>
<tbody>
<tr><td>true neg</td><td class="num">${cm[0][0].toLocaleString()}</td><td class="num">${cm[0][1].toLocaleString()}</td></tr>
<tr><td>true pos</td><td class="num">${cm[1][0].toLocaleString()}</td><td class="num">${cm[1][1].toLocaleString()}</td></tr>
</tbody>`;
$("cmNote").textContent = `test n = ${M.n_test.toLocaleString()} · balanced classes (${M.n_neg.toLocaleString()} neg / ${M.n_pos.toLocaleString()} pos)`;
$("dsTable").innerHTML = `<tbody>
<tr><td>total labelled reviews</td><td class="num">${M.n_total.toLocaleString()}</td></tr>
<tr><td>positive (4–5 stars + Positive Reviews.txt)</td><td class="num">${M.n_pos.toLocaleString()}</td></tr>
<tr><td>negative (1–2 stars + Negative Reviews.txt)</td><td class="num">${M.n_neg.toLocaleString()}</td></tr>
<tr><td>train / test split</td><td class="num">80% / 20% (random_state=42)</td></tr>
</tbody>`;

const maxCoef = Math.max(...M.top_pos_words.map(w => Math.abs(w.coef)),
                         ...M.top_neg_words.map(w => Math.abs(w.coef)));
function wordRows(el, words, color){
  const maxT = Math.max(...words.map(w => w.mean_tfidf));
  $(el).innerHTML = `<thead><tr><th class="nosort">word</th><th class="num nosort">coef</th>
    <th class="num nosort">mean TF-IDF</th><th class="nosort"></th></tr></thead><tbody>` +
    words.map(w => `<tr><td><b>${esc(w.word)}</b></td><td class="num">${w.coef.toFixed(3)}</td>
      <td class="num">${w.mean_tfidf.toFixed(6)}</td>
      <td><span class="bar" style="width:${(w.mean_tfidf/maxT*100).toFixed(1)}%;background:${color}"></span></td></tr>`).join("");
}
wordRows("wPos", M.top_pos_words, "var(--pos)");
wordRows("wNeg", M.top_neg_words, "var(--neg)");
wordTable($("wCommon"), M.common_words, [
  {t: "rank", k: "rank", num: true},
  {t: "word", k: "word"},
  {t: "pos/10k", k: "pos_freq", num: true, fmt: r => r.pos_freq.toFixed(2)},
  {t: "neg/10k", k: "neg_freq", num: true, fmt: r => r.neg_freq.toFixed(2)},
  {t: "z", k: "z", num: true, fmt: r => `<span class="${r.z >= 0 ? 'zpos' : 'zneg'}" style="padding:1px 8px;border-radius:6px">${r.z.toFixed(2)}</span>`},
], {search: $("wSearch"), searchKey: "word",
    note: n => $("wCount").textContent = `${n} / ${M.common_words.length} words`});

barChart($("yearly"), DATA.yearly, y => {
  document.querySelector('[data-tab="explorer"]').click();
  initExplorer(y);
});
arcChart($("arcFull"), P, $("arcFullDetail"), "passage");

/* ---- overview: period cards + corpus extremes (1918 addition) ---- */
const ptitle = d => d.text.split("\\n")[0].trim() || "(untitled)";
const foldersAll = ["Corpora 07-18", "Corpora 19-27", "Corpora 28-36"];
$("ovPeriods").innerHTML = `<div class="pcards">` + foldersAll.map(f => {
  const sub = P.filter(p => p.folder === f);
  const mean = sub.reduce((a, p) => a + p.score, 0) / sub.length;
  const best = sub.reduce((a, p) => p.score > a.score ? p : a);
  const worst = sub.reduce((a, p) => p.score < a.score ? p : a);
  return `<div class="pcard" data-f="${esc(f)}">
    <div class="hd"><b>${esc(f)}</b>
      <span class="badge ${scoreClass(mean)}">${fmt(mean)} avg</span></div>
    <div class="pmeta">${sub.length} passages · ${sub[0].year}–${sub[sub.length - 1].year}</div>
    <div class="pmeta">↑ ${esc(snip(ptitle(best), 42))}
      <b class="scorechip" style="color:var(--pos)">${fmt(best.score)}</b></div>
    <div class="pmeta">↓ ${esc(snip(ptitle(worst), 42))}
      <b class="scorechip" style="color:var(--neg)">${fmt(worst.score)}</b></div>
  </div>`;
}).join("") + `</div>`;
document.querySelectorAll("#ovPeriods .pcard").forEach(c =>
  c.addEventListener("click", () => {
    document.querySelector('[data-tab="periods"]').click();
    document.getElementById("tab-periods").scrollIntoView({behavior: "smooth"});
  }));

const exSorted = P.slice().sort((a, b) => b.score - a.score);
const exRow = d => `<div class="prow" data-q="${esc(d.text.trimStart().slice(0, 12))}">
  <span class="badge ${scoreClass(d.score)}">${fmt(d.score)}</span>
  <span class="t">${esc(snip(ptitle(d), 54))}</span>
  <span style="color:var(--muted);font-size:11px">${d.year}</span></div>`;
$("ovExtremes").innerHTML = `<div class="grid2">
  <div><h3 style="font-size:14px;margin:0 0 6px;color:var(--pos)">Highest 3</h3>
    ${exSorted.slice(0, 3).map(exRow).join("")}</div>
  <div><h3 style="font-size:14px;margin:0 0 6px;color:var(--neg)">Lowest 3</h3>
    ${exSorted.slice(-3).reverse().map(exRow).join("")}</div></div>`;
document.querySelectorAll("#ovExtremes .prow").forEach(r =>
  r.addEventListener("click", () => {
    document.querySelector('[data-tab="explorer"]').click();
    $("q").value = r.dataset.q;
    initExplorer();
  }));

const TOPICS = DATA.topics;
let tFolder = 0, tK = "10";
function npmiClass(v){ return v >= 0.1 ? "hi" : (v >= 0 ? "mid" : "lo"); }
function renderTopics(){
  const per = TOPICS[tFolder], m = per.models[tK];
  $("tPeriods").innerHTML = `<div class="seg">` + TOPICS.map((t, i) =>
    `<button class="${i === tFolder ? 'on' : ''}" data-i="${i}">${t.folder.replace('Corpora ', '')}</button>`).join("") + `</div>`;
  $("tK").innerHTML = `<div class="seg">` + ["10", "20"].map(k =>
    `<button class="${k === tK ? 'on' : ''}" data-k="${k}">${k} topics</button>`).join("") + `</div>`;
  $("tTagline").textContent = per.tagline;
  const mm = m.meta;
  const statPairs = Object.entries(mm);
  $("tStats").innerHTML = statPairs.map(([k, v]) =>
    `<div class="chip" style="background:#eef2f7;border-color:var(--line);color:var(--ink)"><b>${v}</b> ${k}</div>`).join("");
  $("topicGrid").innerHTML = m.topics.map(t => `
    <div class="tcard" data-t="${t.id}">
      <div class="hd"><h3>Topic ${t.id}</h3>
        <span class="cohb ${npmiClass(t.npmi)}" title="NPMI coherence">NPMI ${t.npmi >= 0 ? '+' : ''}${t.npmi.toFixed(3)}</span></div>
      ${t.words.map(w => `<div class="tword"><b class="wlink" data-w="${esc(w.w)}">${esc(w.w)}</b>
        <span class="chipbar" style="width:${w.bar}%"></span><i>${w.pct}</i></div>`).join("")}
      <div class="reps">${t.reps.map(r => `
        <span class="doc-title">${esc(r.title)}</span>
        <span class="doc-meta">${esc(r.meta)} · θ in this topic = ${r.theta}%</span>
        <span class="doc-preview">${esc(r.preview)}</span>`).join("")}</div>
    </div>`).join("");
  $("topicGrid").querySelectorAll(".tcard").forEach(c => {
    c.addEventListener("click", e => {
      if (e.target.dataset.w){
        document.querySelector('[data-tab="explorer"]').click();
        $("q").value = e.target.dataset.w;
        initExplorer();
        return;
      }
      c.classList.toggle("open");
    });
  });
  $("tPeriods").querySelectorAll("button").forEach(b =>
    b.addEventListener("click", () => { tFolder = +b.dataset.i; renderTopics(); }));
  $("tK").querySelectorAll("button").forEach(b =>
    b.addEventListener("click", () => { tK = b.dataset.k; renderTopics(); }));
  const rows = [];
  TOPICS.forEach((t, i) => t.models["10"].topics.forEach(tp =>
    rows.push({year: `P${i + 1}·T${tp.id}`, mean: tp.npmi, count: 0})));
  barChart($("topicNpmi"), rows, null);
}
renderTopics();

PERIODS.forEach((pd, i) => {
  const sub = P.filter(p => p.folder === pd.folder)
    .map((p, j) => ({...p, n: j + 1}));
  $(pd.count).textContent = `${sub.length} passages · ${sub[0].year}–${sub[sub.length-1].year}`;
  arcChart($(pd.el), sub, $(pd.det), pd.folder);
});
initExplorer();
</script>
</body>
</html>
"""


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    entries, passages = gather_corpus()
    with open(os.path.join(OUTPUT_DIR, "eval_metrics.json"),
              encoding="utf-8") as f:
        metrics = json.load(f)

    data = {
        "passages": [
            {"n": p["n"], "score": round(p["score"], 4),
             "year": p["year"], "folder": p["folder"],
             "file": p["file"], "text": p["text"]}
            for p in passages
        ],
        "yearly": build_yearly(passages),
        "metrics": metrics,
        "topics": extract_topics(),
    }

    html = TEMPLATE
    html = html.replace("__DATA__", dump_json(data))
    html = html.replace("__N_PASS__", str(len(passages)))
    html = html.replace("__N_FILES__", str(len(entries)))
    html = html.replace("__YEARS__",
                        f"{passages[0]['year']}–{passages[-1]['year']}")
    html = html.replace("__ACC__", f"{metrics['accuracy']*100:.1f}%")
    html = html.replace("__N_REV__", f"{metrics['n_total']:,}")
    html = html.replace("__GENERATED__",
                        datetime.date.today().isoformat())

    out_path = os.path.join(BASE_DIR, "index.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Saved: {out_path}  ({os.path.getsize(out_path)/1e6:.1f} MB, "
          f"{len(passages)} passages)")


if __name__ == "__main__":
    main()
