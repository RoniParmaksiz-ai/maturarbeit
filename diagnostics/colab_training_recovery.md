# Colab training interruption recovery

Check whether Colab is using a GPU:

```python
print("device:", DEVICE)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
```

In the round 3/4 fine-tuning notebook, with `RESUME = True`, completed epochs can be resumed, but the original `train_one_lr` forgets previous best scores. Replace `best = {'f1': -1.0, 'path': None}` in `train_one_lr` with:

```python
best = {'f1': -1.0, 'path': None}
if RESUME:
    for ckpt_name in ckpts:
        score_path = os.path.join(run_dir, ckpt_name.replace('.pt', '.scores.json'))
        if os.path.isfile(score_path):
            with open(score_path) as f:
                score = json.load(f)['val_macro_f1']
            if score > best['f1']:
                best = {'f1': score, 'path': os.path.join(run_dir, ckpt_name)}
```

Rerun the cell defining `train_one_lr`, then the sweep cell. Work in an interrupted epoch is lost. A checkpoint without its corresponding score file will not be included in best-score selection.
