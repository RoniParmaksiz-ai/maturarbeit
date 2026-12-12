"""Grouped 5-fold linear probe: new vs old embeddings vs TF-IDF vs shuffled.

All four feature sets are evaluated on the SAME rows (probe_sample.parquet)
with StratifiedGroupKFold by speaker (PersonNumber), so no politician is in
both train and test. Old embeddings are joined by transcript ID.
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline

CLASSES = ("left", "middle", "right")


def score(X, y, groups, cv, model) -> str:
    s = cross_val_score(model, X, y, groups=groups, cv=cv, scoring="f1_macro")
    return f"{s.mean():.3f} ± {s.std():.3f}   folds={np.round(s, 3).tolist()}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=Path("parlament_data/probe_sample.parquet"))
    parser.add_argument("--new-embeddings", type=Path, default=Path("parlament_data/probe_embeddings_v2.parquet"))
    parser.add_argument("--old-embeddings", type=Path, default=Path("parlament_data/transcript_embeddings.parquet"))
    args = parser.parse_args()

    sample = pl.read_parquet(args.sample)
    new = pl.read_parquet(args.new_embeddings).select("ID", pl.col("embedding").alias("emb_new"))
    old = pl.read_parquet(args.old_embeddings).select("ID", pl.col("embedding").alias("emb_old"))
    df = sample.join(new, on="ID", how="left").join(old, on="ID", how="left")
    missing_new = df.get_column("emb_new").is_null().sum()
    missing_old = df.get_column("emb_old").is_null().sum()
    print(f"Rows: {df.height}; missing new={missing_new}, missing old={missing_old}")
    if missing_new or missing_old:
        raise ValueError("ID join failed for some rows; refusing to probe misaligned data")

    texts = df.get_column("Text").to_list()
    speakers = df.get_column("PersonNumber").to_numpy()
    y = np.array([CLASSES.index(v) for v in df.get_column("label").to_list()])
    x_new = np.asarray(df.get_column("emb_new").to_list(), dtype=np.float32)
    x_old = np.asarray(df.get_column("emb_old").to_list(), dtype=np.float32)
    print(f"Class counts: {dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"Speakers: {len(np.unique(speakers))} unique for {len(y)} rows")
    print(f"Shapes: new={x_new.shape}, old={x_old.shape}")
    print(f"Mean |new-old| per row (cosine dist proxy): {np.abs(x_new - x_old).mean():.4f}")

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    lr = LogisticRegression(class_weight="balanced", max_iter=2000)
    tfidf = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=100_000),
        LogisticRegression(class_weight="balanced", max_iter=2000),
    )

    print("new emb  :", score(x_new, y, speakers, cv, clone(lr)))
    print("old emb  :", score(x_old, y, speakers, cv, clone(lr)))
    print("tf-idf   :", score(texts, y, speakers, cv, clone(tfidf)))
    shuffled = np.random.default_rng(0).permutation(y)
    print("shuffled :", score(x_new, shuffled, speakers, cv, clone(lr)))


if __name__ == "__main__":
    main()
