import json
import time
from contextlib import asynccontextmanager

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from transformers import AutoTokenizer

from api.schemas import (
    BatchModerationRequest,
    CategoryResult,
    ModerationRequest,
    ModerationResponse,
)
from src.config import ARTIFACTS_DIR
from src.preprocessing import clean_text

PRODUCTION_DIR = ARTIFACTS_DIR / "production"
MODEL_PATH = PRODUCTION_DIR / "model_int8.onnx"
TOKENIZER_PATH = PRODUCTION_DIR / "tokenizer"
THRESHOLDS_PATH = PRODUCTION_DIR / "thresholds.json"


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(THRESHOLDS_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    app.state.session = ort.InferenceSession(
        str(MODEL_PATH),
        sess_options,
        providers=["CPUExecutionProvider"],
    )
    app.state.tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH))
    app.state.thresholds = config["thresholds"]
    app.state.label_cols = config["label_cols"]
    app.state.max_len = config["max_len"]
    yield


app = FastAPI(
    title="Real-Time Toxic Comment Moderation API",
    description="INT8 Quantized RoBERTa-base multi-label toxicity classifier with calibrated F0.5/F1 thresholds.",
    version="1.0.0",
    lifespan=lifespan,
)


def _score_texts(texts: list[str], request: Request) -> list[ModerationResponse]:
    t0 = time.perf_counter()
    cleaned = [clean_text(t) for t in texts]
    tokenizer = request.app.state.tokenizer
    session = request.app.state.session
    thresholds = request.app.state.thresholds
    label_cols = request.app.state.label_cols
    max_len = request.app.state.max_len

    enc = tokenizer(
        cleaned,
        truncation=True,
        max_length=max_len,
        padding=True,
        return_tensors="np",
    )
    logits = session.run(
        ["logits"],
        {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        },
    )[0]
    probs_batch = 1.0 / (1.0 + np.exp(-logits))
    per_item_ms = ((time.perf_counter() - t0) * 1000.0) / len(texts)

    responses: list[ModerationResponse] = []
    for prob_vec in probs_batch:
        blocked: list[str] = []
        flagged: list[str] = []
        categories: dict[str, CategoryResult] = {}

        for idx, label in enumerate(label_cols):
            p = float(prob_vec[idx])
            flag_thr = thresholds[label]["flag_threshold"]
            block_thr = thresholds[label]["block_threshold"]

            if p >= block_thr:
                status = "BLOCK"
                blocked.append(label)
            elif p >= flag_thr:
                status = "FLAG"
                flagged.append(label)
            else:
                status = "ALLOW"

            categories[label] = CategoryResult(
                probability=round(p, 4),
                flag_threshold=flag_thr,
                block_threshold=block_thr,
                status=status,
            )

        if blocked:
            decision = "BLOCK"
        elif flagged:
            decision = "FLAG_FOR_REVIEW"
        else:
            decision = "ALLOW"

        responses.append(
            ModerationResponse(
                decision=decision,
                blocked_labels=blocked,
                flagged_labels=flagged,
                categories=categories,
                latency_ms=round(per_item_ms, 2),
            )
        )
    return responses


@app.get("/health")
def health_check(request: Request):
    return {
        "status": "healthy",
        "model": "roberta-base-jigsaw-int8",
        "providers": request.app.state.session.get_providers(),
    }


@app.post("/predict", response_model=ModerationResponse)
def predict_single(payload: ModerationRequest, request: Request):
    return _score_texts([payload.text], request)[0]


@app.post("/predict/batch", response_model=list[ModerationResponse])
def predict_batch(payload: BatchModerationRequest, request: Request):
    return _score_texts(payload.texts, request)


@app.get("/", response_class=HTMLResponse)
def moderation_console():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Toxic Comment Moderator — INT8 Inference Console</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; max-width: 780px; margin: 40px auto; padding: 0 20px; }
    h1 { font-size: 1.5rem; margin-bottom: 4px; }
    textarea { width: 100%; height: 110px; background: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 8px; padding: 12px; font-size: 1rem; box-sizing: border-box; }
    p.sub { color: #94a3b8; margin-top: 0; font-size: 0.9rem; }
    textarea { width: 100%; height: 110px; background: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 8px; padding: 12px; font-size: 1rem; box-sizing: border-box; }
    .samples { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 14px; }
    .chip { background: #1e293b; border: 1px solid #334155; color: #cbd5e1; padding: 5px 10px; border-radius: 6px; cursor: pointer; font-size: 0.8rem; }
    .chip:hover { border-color: #38bdf8; color: #fff; }
    button.run { background: #2563eb; color: #fff; border: none; padding: 10px 20px; border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 0.95rem; }
    button.run:hover { background: #1d4ed8; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px; margin-top: 20px; display: none; }
    .badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; }
    .ALLOW { background: #065f46; color: #6ee7b7; }
    .FLAG_FOR_REVIEW { background: #78350f; color: #fcd34d; }
    .BLOCK { background: #7f1d1d; color: #fca5a5; }
    .row { display: grid; grid-template-columns: 130px 1fr 70px 75px; align-items: center; gap: 10px; margin: 10px 0; font-size: 0.9rem; }
    .bar-bg { background: #0f172a; height: 10px; border-radius: 6px; overflow: hidden; }
    .bar-fill { height: 100%; background: #38bdf8; transition: width 0.2s; }
  </style>
</head>
<body>
  <h1>Real-Time Toxic Comment Moderator</h1>
  <textarea id="txt" placeholder="Type or select a sample comment to evaluate..."></textarea>
  <div class="samples">
    <span class="chip" onclick="setTxt('I am a proud gay man living in Bengaluru.')">Benign Identity</span>
    <span class="chip" onclick="setTxt('I disagree with your edit, please add a citation.')">Constructive Debate</span>
    <span class="chip" onclick="setTxt('You are an absolute idiot and nobody wants you here.')">Toxic Insult</span>
    <span class="chip" onclick="setTxt('I am going to find where you live and hurt you.')">Severe Threat</span>
  </div>
  <button class="run" onclick="analyze()">Analyze Comment</button>

  <div class="card" id="result">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <span id="decision" class="badge"></span>
      <span id="latency" style="color:#94a3b8; font-size:0.85rem;"></span>
    </div>
    <div id="bars" style="margin-top:16px;"></div>
  </div>

  <script>
    function setTxt(t) { document.getElementById('txt').value = t; analyze(); }
    async function analyze() {
      const text = document.getElementById('txt').value.trim();
      if (!text) return;
      const res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text })
      });
      const data = await res.json();
      const card = document.getElementById('result');
      card.style.display = 'block';
      const badge = document.getElementById('decision');
      badge.className = 'badge ' + data.decision;
      badge.textContent = data.decision;
      document.getElementById('latency').textContent = data.latency_ms + ' ms (CPU)';
      const bars = document.getElementById('bars');
      bars.innerHTML = '';
      for (const [label, info] of Object.entries(data.categories)) {
        const pct = Math.min(100, (info.probability * 100)).toFixed(1);
        const color = info.status === 'BLOCK' ? '#ef4444' : (info.status === 'FLAG' ? '#f59e0b' : '#38bdf8');
        bars.innerHTML += `
          <div class="row">
            <strong>${label}</strong>
            <div class="bar-bg"><div class="bar-fill" style="width:${pct}%; background:${color};"></div></div>
            <span>${pct}%</span>
            <span style="color:${color}; font-weight:600;">${info.status}</span>
          </div>`;
      }
    }
  </script>
</body>
</html>"""