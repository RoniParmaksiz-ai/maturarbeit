"""Generate diagnostics/round3/colab/finetune.ipynb (round 3 step F)."""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "colab" / "finetune.ipynb"
CELLS = []


def md(src):
    CELLS.append(("markdown", src))


def code(src):
    CELLS.append(("code", src))


md("""# Fine-tune left/right speech classifier (Maturarbeit round 3)

Trains one of three encoder models for binary left/right classification of Swiss parliamentary speeches, on `colab_data.parquet` (CLEAN, scrub v3 A). Benchmark to beat: TF-IDF word+char LR test macro F1 **0.689** (speaker-grouped test, round 3).

## Model loading findings (verified locally, CPU smoke test)

| model | loading | pooling in classification head |
|---|---|---|
| `EuroBERT/EuroBERT-210m` | `AutoModelForSequenceClassification(trust_remote_code=True)` works (auto_map → `EuroBertForSequenceClassification`) | `clf_pooling='late'` (EuroBertConfig default): per-token dense+GELU → classifier, masked **mean of logits** over tokens |
| `jinaai/jina-embeddings-v5-text-nano-classification` | `AutoModelForSequenceClassification` **fails** (repo auto_map declares only `EuroBertModel`; EuroBertConfig unrecognized for that auto class) → fallback `AutoModel` + late-pooling head (cell below). Checkpoint has encoder weights only (no head weights), so head is randomly initialized either way | `clf_pooling='late'` in its config: same late pooling as above |
| `chkla/parlbert-german-v2` | `AutoModelForSequenceClassification(trust_remote_code=True)` works (`BertForSequenceClassification`; pooler+classifier newly initialized) | [CLS] pooler (dense+tanh) → dropout → classifier; max 512 tokens → chunking (below)""")

code("""# --- CONFIG (edit these) ---
MODEL_ID = "EuroBERT/EuroBERT-210m"   # options: "EuroBERT/EuroBERT-210m",
                                      # "jinaai/jina-embeddings-v5-text-nano-classification",
                                      # "chkla/parlbert-german-v2"
DRIVE_ROOT = "/content/drive/MyDrive/maturarbeit"   # checkpoints + probs are written here
DATA_PATH = f"{DRIVE_ROOT}/colab_data.parquet"        # upload colab_data.parquet + middle_party_data.parquet here
MIDDLE_PATH = f"{DRIVE_ROOT}/middle_party_data.parquet"
EPOCHS = 3
LR_SWEEP = [2e-5, 3.6e-5, 6e-5]
PER_DEVICE_BATCH = 8
GRAD_ACCUM = 4          # effective batch = 8*4 = 32
MAX_LEN_LONG = 2048     # EuroBERT / jina
MAX_LEN_PARLBERT = 512  # ParlBERT (chunked, see below)
RESUME = True           # resume from per-epoch Drive checkpoints after a disconnect
SEED = 42
print("model:", MODEL_ID)""")

code("""# --- Mount Drive + load data ---
import os
try:
    from google.colab import drive
except ImportError:
    drive = None  # local Python: set the paths above to local files
if drive is not None:
    try:
        drive.mount('/content/drive')
    except Exception as e:
        raise RuntimeError(
            "Google Drive could not be mounted. If the mountpoint contains files, "
            "inspect /content/drive and preserve anything you need, then start a "
            "fresh Colab runtime and mount Drive before creating folders there."
        ) from e
import pandas as pd
missing = [p for p in (DATA_PATH, MIDDLE_PATH) if not os.path.isfile(p)]
if missing:
    raise FileNotFoundError(
        "Missing input files: " + ", ".join(missing) +
        "\\nUpload both Parquet files to Google Drive and check DRIVE_ROOT in CONFIG. "
        "Directory contents: " + repr(os.listdir(DRIVE_ROOT) if os.path.isdir(DRIVE_ROOT) else "directory missing")
    )
for _p in (DATA_PATH, MIDDLE_PATH):
    print(_p, "| size:", os.path.getsize(_p))
    with open(_p, 'rb') as _f:
        print("  first 4 bytes:", _f.read(4), "(expect b'PAR1')")
df = pd.read_parquet(DATA_PATH)
middle_df = pd.read_parquet(MIDDLE_PATH)
print(df.shape, middle_df.shape)
print(df.groupby(['split', 'label']).size())
assert set(df['split']) == {'train', 'val', 'test'}""")

code("""# --- Pin transformers/tokenizers to the versions smoke-tested locally (4.57.6 / 0.22.2) ---
# Newer transformers changed ROPE_INIT_FUNCTIONS keys ('default' removed), which breaks
# EuroBERT's remote modeling_eurobert.py with KeyError: 'default'. After this cell runs,
# restart the runtime (Runtime > Restart session) so the pinned versions are imported.
import subprocess, sys
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.6', 'tokenizers==0.22.2'])
print('pinned transformers==4.57.6 tokenizers==0.22.2 - now Runtime > Restart session, then rerun from the config cell')""")

code("""# --- Imports, device, model loading (with jina fallback) ---
import copy, json, math, os, random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BF16 = DEVICE == 'cuda' and torch.cuda.is_bf16_supported()
print('device', DEVICE, 'bf16', BF16)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
LABEL2ID = {'left': 0, 'right': 1}
IS_PARLBERT = 'parlbert' in MODEL_ID.lower()

class LatePoolingHead(nn.Module):
    \"\"\"EuroBertForSequenceClassification with clf_pooling='late': per-token dense+GELU -> classifier -> masked mean logits.\"\"\"
    def __init__(self, encoder, hidden=768, num_labels=2):
        super().__init__(); self.encoder = encoder
        self.dense = nn.Linear(hidden, hidden); self.activation = nn.GELU(); self.classifier = nn.Linear(hidden, num_labels)
    def forward(self, input_ids=None, attention_mask=None, labels=None, **kw):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **kw)
        h = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]
        logits = self.classifier(self.activation(self.dense(h)))
        m = attention_mask.unsqueeze(-1).to(logits.dtype)
        logits = (logits * m).sum(1) / m.sum(1).clamp_min(1)
        loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return {'logits': logits, 'loss': loss}

def load_clf(model_id):
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    try:
        m = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2, trust_remote_code=True)
        print('loaded via AutoModelForSequenceClassification:', type(m).__name__)
    except Exception as e:
        print('AutoModelForSequenceClassification failed, using AutoModel + LatePoolingHead:', type(e).__name__)
        enc = AutoModel.from_pretrained(model_id, trust_remote_code=True)
        m = LatePoolingHead(enc, hidden=getattr(enc.config, 'hidden_size', 768), num_labels=2)
    return m.to(DEVICE), tok""")

code("""# --- Dataset: truncation for long models; token-overflow chunking for ParlBERT (512) ---
class SpeechDataset(Dataset):
    def __init__(self, frame, tok, max_len, chunked):
        self.rows = []
        texts = frame['text'].tolist(); labels = [LABEL2ID[v] for v in frame['label']]; ids = frame['ID'].tolist()
        if not chunked:
            enc = tok(texts, truncation=True, max_length=max_len)
            for i, lab in enumerate(labels):
                self.rows.append({'input_ids': enc['input_ids'][i], 'attention_mask': enc['attention_mask'][i], 'label': lab, 'speech_id': ids[i], 'weight': 1.0})
        else:
            enc = tok(texts, truncation=True, max_length=max_len, return_overflowing_tokens=True, overflow_to_sample_mapping=True)
            counts = {}
            for s in enc['overflow_to_sample_mapping']:
                counts[s] = counts.get(s, 0) + 1
            for j, s in enumerate(enc['overflow_to_sample_mapping']):
                self.rows.append({'input_ids': enc['input_ids'][j], 'attention_mask': enc['attention_mask'][j], 'label': labels[s], 'speech_id': ids[s], 'weight': 1.0 / counts[s]})
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        return self.rows[i]

def collate(batch, pad_id):
    maxlen = max(len(b['input_ids']) for b in batch)
    input_ids, attn, labels, weights, sids = [], [], [], [], []
    for b in batch:
        n = len(b['input_ids']); pad = maxlen - n
        input_ids.append(b['input_ids'] + [pad_id] * pad); attn.append(b['attention_mask'] + [0] * pad)
        labels.append(b['label']); weights.append(b.get('weight', 1.0)); sids.append(b['speech_id'])
    return {'input_ids': torch.tensor(input_ids), 'attention_mask': torch.tensor(attn), 'labels': torch.tensor(labels), 'weights': torch.tensor(weights, dtype=torch.float32), 'speech_id': sids}""")

code("""# --- Evaluation (speech-level; ParlBERT averages chunk log-odds per speech) ---
@torch.no_grad()
def predict_speeches(model, frame, tok):
    max_len = MAX_LEN_PARLBERT if IS_PARLBERT else MAX_LEN_LONG
    ds = SpeechDataset(frame, tok, max_len, chunked=IS_PARLBERT)
    coll = lambda b: collate(b, tok.pad_token_id if tok.pad_token_id is not None else 0)
    dl = DataLoader(ds, batch_size=PER_DEVICE_BATCH, shuffle=False, collate_fn=coll)
    model.eval(); per_speech = {}
    for batch in dl:
        with torch.autocast(DEVICE, dtype=torch.bfloat16 if BF16 else torch.float16, enabled=(DEVICE == 'cuda')):
            out = model(input_ids=batch['input_ids'].to(DEVICE), attention_mask=batch['attention_mask'].to(DEVICE))
        logits = out['logits'] if isinstance(out, dict) else out.logits
        logodds = (logits[:, 1] - logits[:, 0]).float().cpu().numpy()
        for sid, lo in zip(batch['speech_id'], logodds):
            per_speech.setdefault(sid, []).append(float(lo))
    ids = frame['ID'].tolist()
    mean_lo = np.array([np.mean(per_speech[i]) for i in ids])
    p_right = 1 / (1 + np.exp(-mean_lo))
    return ids, p_right

def speech_f1(model, frame, tok):
    ids, p = predict_speeches(model, frame, tok)
    y = [LABEL2ID[v] for v in frame['label']]
    return float(f1_score(y, (p >= 0.5).astype(int), average='macro')), ids, p""")

code("""# --- Training one LR run (3 epochs, per-epoch Drive checkpoints + resume) ---
def train_one_lr(lr):
    run_dir = os.path.join(DRIVE_ROOT, 'runs', MODEL_ID.replace('/', '_'), f'lr{lr:g}')
    os.makedirs(run_dir, exist_ok=True)
    model, tok = load_clf(MODEL_ID)
    try:
        model.gradient_checkpointing_enable()
        print('gradient checkpointing enabled')
    except Exception as e:
        print('gradient checkpointing unavailable:', e)
    max_len = MAX_LEN_PARLBERT if IS_PARLBERT else MAX_LEN_LONG
    train_ds = SpeechDataset(df[df.split == 'train'], tok, max_len, chunked=IS_PARLBERT)
    coll = lambda b: collate(b, tok.pad_token_id if tok.pad_token_id is not None else 0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-5, weight_decay=0.1)
    steps_per_epoch = math.ceil(len(train_ds) / (PER_DEVICE_BATCH * GRAD_ACCUM))
    total_steps = steps_per_epoch * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(0.10 * total_steps), total_steps)
    start_epoch = 0
    ckpts = sorted([f for f in os.listdir(run_dir) if f.startswith('epoch_') and f.endswith('.pt')])
    if RESUME and ckpts:
        last = torch.load(os.path.join(run_dir, ckpts[-1]), map_location=DEVICE)
        model.load_state_dict(last['model']); opt.load_state_dict(last['optimizer']); sched.load_state_dict(last['scheduler'])
        start_epoch = last['epoch'] + 1
        print(f"resumed from epoch {last['epoch']} checkpoint")
    best = {'f1': -1.0, 'path': None}
    val_frame = df[df.split == 'val']
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        dl = DataLoader(train_ds, batch_size=PER_DEVICE_BATCH, shuffle=True, collate_fn=coll)
        opt.zero_grad()
        for i, batch in enumerate(dl):
            with torch.autocast(DEVICE, dtype=torch.bfloat16 if BF16 else torch.float16, enabled=(DEVICE == 'cuda')):
                out = model(input_ids=batch['input_ids'].to(DEVICE), attention_mask=batch['attention_mask'].to(DEVICE), labels=batch['labels'].to(DEVICE))
                logits = out['logits'] if isinstance(out, dict) else out.logits
                ce = nn.functional.cross_entropy(logits, batch['labels'].to(DEVICE), reduction='none')
                w = batch['weights'].to(DEVICE)
                loss = (ce * w).sum() / w.sum() / GRAD_ACCUM
            loss.backward()
            if (i + 1) % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
        val_f1, _, _ = speech_f1(model, val_frame, tok)
        cfg = {'model_id': MODEL_ID, 'lr': lr, 'epoch': epoch, 'val_macro_f1': val_f1, 'max_len': max_len, 'chunked': IS_PARLBERT}
        path = os.path.join(run_dir, f'epoch_{epoch:02d}.pt')
        torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'scheduler': sched.state_dict(), 'epoch': epoch, 'val_macro_f1': val_f1, 'config': cfg}, path)
        with open(os.path.join(run_dir, f'epoch_{epoch:02d}.scores.json'), 'w') as f:
            json.dump(cfg, f, indent=2)
        print(f"lr={lr:g} epoch {epoch+1}/{EPOCHS} val macroF1={val_f1:.4f} -> {path}")
        if val_f1 > best['f1']:
            best = {'f1': val_f1, 'path': path}
    return best""")

code("""# --- LR sweep: train each LR, keep best epoch per LR, pick best LR on val ---
results_by_lr = {}
for lr in LR_SWEEP:
    best = train_one_lr(lr)
    results_by_lr[lr] = best
    print(f"lr={lr:g} best val macroF1={best['f1']:.4f} at {best['path']}")
best_lr = max(results_by_lr, key=lambda k: results_by_lr[k]['f1'])
print('selected lr:', best_lr)""")

code("""# --- Save val/test/middle probabilities (per speech, by ID) for the selected run ---
model, tok = load_clf(MODEL_ID)
ckpt = torch.load(results_by_lr[best_lr]['path'], map_location=DEVICE)
model.load_state_dict(ckpt['model'])
out_dir = os.path.join(DRIVE_ROOT, 'runs', MODEL_ID.replace('/', '_'), f"lr{best_lr:g}", 'probs')
os.makedirs(out_dir, exist_ok=True)
for split_name in ('val', 'test'):
    frame = df[df.split == split_name]
    ids, p = predict_speeches(model, frame, tok)
    pd.DataFrame({'ID': ids, 'p_right': p}).to_csv(os.path.join(out_dir, f'{split_name}_probs.csv'), index=False)
    ytrue = [LABEL2ID[v] for v in frame['label']]
    print(split_name, 'macroF1=', float(f1_score(ytrue, (p >= 0.5).astype(int), average='macro')))
ids_mid, p_mid = predict_speeches(model, middle_df, tok)
pd.DataFrame({'ID': ids_mid, 'p_right': p_mid}).to_csv(os.path.join(out_dir, 'middle_probs.csv'), index=False)
with open(os.path.join(out_dir, 'selected_config.json'), 'w') as f:
    json.dump({'model_id': MODEL_ID, 'lr': best_lr, 'best_val_f1': results_by_lr[best_lr]['f1'], 'checkpoint': results_by_lr[best_lr]['path']}, f, indent=2)
print('saved probs to', out_dir)""")

md("""## Notes

- Benchmarks to beat (round 3, speaker-grouped test): TF-IDF word+char LR **0.689**, ablated TF-IDF word **0.672**, frozen jina embeddings LR **0.559**.
- After Colab finishes, download `*_probs.csv` + `selected_config.json` and run locally: `uv run python diagnostics/round3/compare_finetuned.py --probs <test_probs.csv> --middle-probs <middle_probs.csv>`.
- ParlBERT chunking: each 512-token chunk gets the speech label, loss weight `1/n_chunks`, evaluation averages chunk log-odds per speech.
- Disconnects: rerun the notebook with the same MODEL_ID/LR; per-epoch checkpoints in Drive (`runs/<model>/lr<lr>/epoch_XX.pt`) resume training (optimizer+scheduler restored).""")


def main() -> None:
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for typ, src in CELLS:
        cell = {"cell_type": typ, "source": src.splitlines(keepends=True), "metadata": {}}
        if typ == "code":
            cell.update({"execution_count": None, "outputs": []})
            compile(src, "<notebook-cell>", "exec")
        nb["cells"].append(cell)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print(f"wrote {OUT} with {len(CELLS)} cells (all code cells compile)")


if __name__ == "__main__":
    main()
