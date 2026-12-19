"""Round 3 step F smoke test (CPU): 64 rows, max_length 128, 1 training step per model.

load_clf mirrors the notebook loader: AutoModelForSequenceClassification with
trust_remote_code; if that fails (jina-classification repo declares only
EuroBertModel in its auto_map), fall back to AutoModel + a late-pooling head
(dense -> GELU -> classifier per token, masked mean of logits), matching
EuroBertForSequenceClassification with clf_pooling='late'.
"""

import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import polars as pl
import torch
from torch import nn
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

MODELS = [
    "EuroBERT/EuroBERT-210m",
    "jinaai/jina-embeddings-v5-text-nano-classification",
    "chkla/parlbert-german-v2",
]


class LatePoolingHead(nn.Module):
    def __init__(self, encoder, hidden=768, num_labels=2):
        super().__init__()
        self.encoder = encoder
        self.dense = nn.Linear(hidden, hidden)
        self.activation = nn.GELU()
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kw):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **kw)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        logits = self.classifier(self.activation(self.dense(h)))
        if attention_mask is not None:
            m = attention_mask.unsqueeze(-1).to(logits.dtype)
            logits = (logits * m).sum(1) / m.sum(1).clamp_min(1)
        else:
            logits = logits.mean(1)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)
        return {"logits": logits, "loss": loss}


def load_clf(model_id):
    errors = []
    try:
        m = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2, trust_remote_code=True)
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        return m, tok, "AutoModelForSequenceClassification(trust_remote_code=True)"
    except Exception as e:
        errors.append(f"AutoModelForSequenceClassification failed: {type(e).__name__}: {e}")
    enc = AutoModel.from_pretrained(model_id, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    hidden = getattr(enc.config, "hidden_size", 768)
    m = LatePoolingHead(enc, hidden=hidden, num_labels=2)
    return m, tok, "fallback AutoModel + late-pooling head | " + " | ".join(errors)


def main() -> None:
    torch.manual_seed(0)
    df = pl.read_parquet(Path(__file__).resolve().parent / "colab_data.parquet").filter(pl.col("split") == "train").head(64)
    texts = df.get_column("text").to_list()
    labels = torch.tensor([0 if v == "left" else 1 for v in df.get_column("label").to_list()])
    results = {}
    for model_id in MODELS:
        t0 = time.time(); rec = {"model": model_id}
        try:
            model, tok, method = load_clf(model_id)
            rec["load_method"] = method
            rec["model_class"] = type(model).__name__
            enc = tok(texts[:8], padding=True, truncation=True, max_length=128, return_tensors="pt")
            opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
            model.train()
            out = model(input_ids=enc["input_ids"][:4], attention_mask=enc["attention_mask"][:4], labels=labels[:4])
            loss = out["loss"] if isinstance(out, dict) else out.loss
            loss.backward(); opt.step(); opt.zero_grad()
            rec.update({"status": "ok", "first_batch_loss": float(loss.detach()), "logits_shape": list(out["logits"].shape) if isinstance(out, dict) else list(out.logits.shape), "seconds": round(time.time() - t0, 1)})
        except Exception as e:
            rec.update({"status": "FAILED", "error": f"{type(e).__name__}: {e}", "traceback_tail": traceback.format_exc()[-1500:], "seconds": round(time.time() - t0, 1)})
        print(rec, flush=True)
        results[model_id] = rec
    out_path = Path(__file__).resolve().parent / "smoke_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
