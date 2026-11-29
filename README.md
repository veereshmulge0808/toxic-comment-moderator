# ToxicGuard AI — Real-Time Toxic Comment Moderator

An end-to-end multi-label toxic comment moderation system trained on the Jigsaw Toxic Comment dataset across six toxicity categories (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, and `identity_hate`). It combines a calibrated `roberta-base` classifier compressed with ONNX Runtime dynamic INT8 quantization, a FastAPI inference service and web console, and a plug-and-play Discord moderation bot running in a single low-RAM container.

## Live Links

- **Live Web Console & API:** `https://toxic-comment-moderator-1.onrender.com`
- **Discord Server Invite Link:** 'https://discord.com/oauth2/authorize?client_id=1576649464066875562'

## Model Progression & Benchmarks

| Stage | Approach | Key Metric / Result | Notes |
| :--- | :--- | :--- | :--- |
| **Baseline** | TF-IDF + Logistic Regression | `0.98631` OOF ROC AUC (~`1.98 ms/msg`) | Fast linear baseline across all 6 labels |
| **Neural Sequence** | FastText 300d + BiGRU (masked dual pooling) | Sequence classification benchmark | Captures word order and context |
| **Transformer** | Fine-tuned `roberta-base` | `0.98832` Val OOF ROC AUC / `0.98482` Holdout ROC AUC | Strongest multi-label toxicity discrimination |
| **Optimization & Calibration** | Dynamic INT8 ONNX + $F_{0.5}$ / $F_1$ thresholds | `119.6 MB` model, ~`100.81 ms/msg` CPU, zero accuracy loss | Tiered `ALLOW`, `FLAG_FOR_REVIEW`, and `BLOCK` decisions |

## Architecture & Plug-and-Play Deployment

- **Decoupled Artifacts:** Model weights (`model_int8.onnx`), `thresholds.json`, and `tokenizer.json` are stored on Hugging Face Hub and baked into the Docker image during build so GitHub stays free of large binaries.
- **Low-RAM Runtime:** Uses `onnxruntime` (`CPUExecutionProvider`) and the standalone `tokenizers` library instead of full PyTorch/`transformers` overhead, fitting comfortably inside a 512 MB container.
- **Unified Microservice (`api/app.py` + `bot/discord_bot.py`):** Serves `/` (interactive web console), `/health`, `/predict`, and `/predict/batch` via FastAPI while running the Discord bot in-process (`on_message`, `on_message_edit`, `#mod-logs` embeds, and `/modcheck`).
- **24/7 Cloud Hosting:** Deployed via Docker on Render with an external 10-minute `/health` monitor on `cron-job.org` to prevent idle spin-down.
