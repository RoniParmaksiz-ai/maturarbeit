"""Train a binary left/right classifier on transcript embeddings.

Splits are speaker-grouped (a speaker's speeches never cross train/val/test)
when speakers can be resolved (PersonNumber column, or fetched by transcript
ID and cached next to the input). Embeddings should come from text scrubbed
of party mentions (embed_v2.py --scrub-party-mentions); pass
--party-mentions-scrubbed to record that in checkpoints.
"""

import argparse
import copy
from datetime import datetime
from pathlib import Path
import shlex

import numpy as np
import polars as pl
import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from speaker_lookup import load_or_fetch_speakers
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

DEFAULT_DATA = Path("parlament_data/transcript_embeddings.parquet")
DEFAULT_CHECKPOINT_DIR = Path("model_checkpoints")
IDEOLOGY_CLASSES = ("left", "right")

# Broad, approximate grouping of the party abbreviations in this dataset.
# The full three-class mapping is kept for the probe scripts; the classifier
# itself is binary (left/right) and excludes middle parties.
PARTY_TO_CLASS_ALL = {
    "Al": "left",
    "AL": "left",
    "BastA": "left",
    "GB": "left",
    "GPS": "left",
    "GRÜNE": "left",
    "SP": "left",
    "BDP": "middle",
    "CSP": "middle",
    "CSPO": "middle",
    "CVP": "middle",
    "CVPO": "middle",
    "csp-ow": "middle",
    "EVP": "middle",
    "FDP": "middle",
    "FDP-Liberale": "middle",
    "GLiZ": "middle",
    "glp": "middle",
    "GLP": "middle",
    "LDP": "middle",
    "LPS": "middle",
    "M-E": "middle",  # Die Mitte
    "EDU": "right",
    "Lega": "right",
    "SD": "right",
    "SVP": "right",
}
PARTY_TO_CLASS = {
    party: label for party, label in PARTY_TO_CLASS_ALL.items() if label in IDEOLOGY_CLASSES
}
CLASS_TO_INDEX = {name: index for index, name in enumerate(IDEOLOGY_CLASSES)}


class NeuralNetwork(nn.Module):
    """A small feed-forward classifier for transcript embeddings."""

    def __init__(self, input_size: int, class_count: int = len(IDEOLOGY_CLASSES)) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, class_count),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a binary left/right classifier on transcript embeddings."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10_000,
        help="Random rows to use (default: 10000). Use --all-data to use every row.",
    )
    parser.add_argument(
        "--all-data",
        action="store_true",
        help="Use every embedding with a recognized party label instead of sampling.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Additional epochs to train.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--party-mentions-scrubbed",
        action="store_true",
        help="Assert the embeddings were embedded from party-mention-scrubbed text "
        "(embed_v2.py --scrub-party-mentions); recorded in checkpoints.",
    )
    parser.add_argument(
        "--allow-ungrouped-split",
        action="store_true",
        help="If speakers cannot be resolved, fall back to a random stratified "
        "split instead of failing (speaker leakage possible).",
    )
    parser.add_argument(
        "--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR
    )
    checkpoint_options = parser.add_mutually_exclusive_group()
    checkpoint_options.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Resume training from a saved epoch or best checkpoint.",
    )
    checkpoint_options.add_argument(
        "--evaluate-checkpoint",
        type=Path,
        default=None,
        help="Evaluate a saved checkpoint on its reproducible test split without training.",
    )
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be at least 1")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be greater than 0")
    return args


def load_sample(
    path: Path, sample_size: int | None, seed: int, allow_ungrouped: bool = False
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None]:
    if not path.is_file():
        raise FileNotFoundError(f"Embedding Parquet file not found: {path}")

    schema = pl.read_parquet_schema(path)
    required = ("embedding", "MemberPartyAbbreviation")
    missing = [column for column in required if column not in schema]
    if missing:
        raise ValueError(f"Embedding file is missing required columns: {missing}")

    source = pl.scan_parquet(path)
    extra_cols = [c for c in ("ID", "PersonNumber") if c in schema]
    rows_with_vectors = source.filter(pl.col("embedding").is_not_null()).select(
        pl.len()
    ).collect().item()
    data = (
        source.filter(
            pl.col("embedding").is_not_null()
            & pl.col("MemberPartyAbbreviation").is_not_null()
        )
        .select(
            "embedding",
            pl.col("MemberPartyAbbreviation")
            .cast(pl.String)
            .str.strip_chars()
            .alias("party"),
            *extra_cols,
        )
        .filter(pl.col("party").is_in(list(PARTY_TO_CLASS)))
        .collect()
    )
    excluded = rows_with_vectors - data.height
    if excluded:
        print(
            f"Ignoring {excluded:,} rows with missing, middle-party, independent, or unmapped labels."
        )
    if data.height == 0:
        raise ValueError("No embeddings with a recognized party label were found.")

    if sample_size is None:
        sample = data
        print(f"Using all {data.height:,} rows with recognized party labels.")
    else:
        if data.height < sample_size:
            raise ValueError(
                f"Requested {sample_size:,} rows, but only {data.height:,} rows have "
                "an embedding and a recognized party label."
            )
        sample = data.sample(
            n=sample_size, with_replacement=False, shuffle=True, seed=seed
        )

    try:
        features = np.asarray(sample.get_column("embedding").to_list(), dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("Embeddings must be numeric vectors of the same length.") from error
    if features.ndim != 2 or features.shape[1] == 0:
        raise ValueError(f"Expected a 2D array of embedding vectors; got {features.shape}.")
    if not np.isfinite(features).all():
        raise ValueError("Sampled embeddings contain NaN or infinite values.")

    parties = sample.get_column("party").to_list()
    targets = np.asarray(
        [CLASS_TO_INDEX[PARTY_TO_CLASS[party]] for party in parties], dtype=np.int64
    )
    class_counts = np.bincount(targets, minlength=len(IDEOLOGY_CLASSES))
    absent = [IDEOLOGY_CLASSES[i] for i, count in enumerate(class_counts) if count == 0]
    if absent:
        raise ValueError(
            f"The selected data has no examples for: {', '.join(absent)}. "
            "Use a larger sample or --all-data."
        )
    speakers: np.ndarray | None = None
    if "PersonNumber" in sample.columns and sample.get_column("PersonNumber").is_not_null().all():
        speakers = sample.get_column("PersonNumber").cast(pl.Int64).to_numpy()
    elif "ID" in sample.columns:
        ids = [int(i) for i in sample.get_column("ID").cast(pl.Int64).to_list()]
        cache_path = path.with_name(path.stem + ".speakers.parquet")
        mapping = load_or_fetch_speakers(ids, cache_path)
        keep = np.array([i in mapping for i in ids])
        if not keep.all():
            dropped = int((~keep).sum())
            if not allow_ungrouped:
                raise ValueError(
                    f"Could not resolve speakers for {dropped:,} sampled rows; "
                    "pass --allow-ungrouped-split to drop them / split ungrouped."
                )
            print(f"Dropping {dropped:,} rows without a resolvable speaker.")
            features, targets = features[keep], targets[keep]
            ids = [i for i, k in zip(ids, keep) if k]
        speakers = np.array([mapping[i] for i in ids], dtype=np.int64)
        print(f"Resolved speakers for {len(speakers):,} rows ({len(set(ids))} transcripts, {len(set(speakers.tolist()))} speakers).")
    elif allow_ungrouped:
        print("WARNING: no ID/PersonNumber column; falling back to an ungrouped split.")
    else:
        raise ValueError(
            "Input has no PersonNumber or ID column, so speakers cannot be resolved "
            "for a grouped split. Add one, or pass --allow-ungrouped-split."
        )
    return features, targets, list(IDEOLOGY_CLASSES), speakers


def split_data(
    features: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray | None,
    seed: int,
) -> tuple[np.ndarray, ...]:
    """70/15/15 split from combined stratified folds (speaker-grouped if groups given).

    A 20-fold StratifiedGroupKFold gives 20 disjoint stratified folds; the
    first folds covering ~15% become test, the next ~15% validation, the rest
    training. With groups=None a plain StratifiedKFold is used instead.
    """
    n = len(targets)
    class_counts = np.bincount(targets, minlength=len(IDEOLOGY_CLASSES))
    if (class_counts == 0).any():
        raise ValueError("Selected data is missing a class; increase --sample-size or use --all-data.")
    n_groups = len(np.unique(groups)) if groups is not None else n
    if groups is not None:
        per_class_groups = min(
            len(np.unique(groups[targets == c])) for c in range(len(IDEOLOGY_CLASSES))
        )
        n_folds = min(20, n_groups, per_class_groups)
    else:
        n_folds = min(20, n_groups, int(class_counts.min()))
    if n_folds < 3:
        raise ValueError(f"Need at least 3 speakers/folds for a grouped split, got {n_groups}.")
    if groups is not None:
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        fold_iter = cv.split(features, targets, groups)
    else:
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        fold_iter = cv.split(features, targets)
    folds = [test_idx for _, test_idx in fold_iter]
    test_indices: list[np.ndarray] = []
    val_indices: list[np.ndarray] = []
    train_indices: list[np.ndarray] = []
    for fold in folds:
        if len(np.concatenate(test_indices)) < 0.15 * n if test_indices else True:
            test_indices.append(fold)
        elif len(np.concatenate(val_indices)) < 0.15 * n if val_indices else True:
            val_indices.append(fold)
        else:
            train_indices.append(fold)
    if not (test_indices and val_indices and train_indices):
        raise ValueError("Could not build non-empty train/validation/test splits; increase --sample-size.")
    test_idx = np.concatenate(test_indices)
    val_idx = np.concatenate(val_indices)
    train_idx = np.concatenate(train_indices)
    if groups is not None:
        for name, a, b in (("train/test", train_idx, test_idx), ("train/val", train_idx, val_idx), ("val/test", val_idx, test_idx)):
            overlap = set(groups[a].tolist()) & set(groups[b].tolist())
            if overlap:
                raise AssertionError(f"Speaker leakage between {name}: {len(overlap)} speakers overlap.")
        print(
            f"Speaker-grouped split: train={len(set(groups[train_idx].tolist()))} speakers, "
            f"val={len(set(groups[val_idx].tolist()))}, test={len(set(groups[test_idx].tolist()))} (disjoint, verified)."
        )
    return (
        features[train_idx], targets[train_idx],
        features[val_idx], targets[val_idx],
        features[test_idx], targets[test_idx],
    )


def make_loader(
    features: np.ndarray, targets: np.ndarray, batch_size: int, shuffle: bool
) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(targets))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate(
    model: NeuralNetwork,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.inference_mode():
        for features, targets in loader:
            features, targets = features.to(device), targets.to(device)
            logits = model(features)
            total_loss += criterion(logits, targets).item() * targets.size(0)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            count += targets.size(0)
    return total_loss / count, correct / count


def report_per_class(
    model: NeuralNetwork, loader: DataLoader, device: torch.device
) -> str:
    model.eval()
    all_predictions: list[int] = []
    all_targets: list[int] = []
    with torch.inference_mode():
        for features, targets in loader:
            logits = model(features.to(device))
            all_predictions.extend(logits.argmax(dim=1).cpu().tolist())
            all_targets.extend(targets.tolist())
    return classification_report(
        all_targets,
        all_predictions,
        labels=list(range(len(IDEOLOGY_CLASSES))),
        target_names=list(IDEOLOGY_CLASSES),
        zero_division=0,
    )


def save_checkpoint(
    path: Path,
    *,
    epoch: int,
    model: NeuralNetwork,
    optimizer: torch.optim.Optimizer,
    best_model_state: dict[str, torch.Tensor],
    best_validation_loss: float,
    best_epoch: int,
    input_size: int,
    sample_size: int | None,
    seed: int,
    split_mode: str,
    party_mentions_scrubbed: bool,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_model_state_dict": best_model_state,
            "best_validation_loss": best_validation_loss,
            "best_epoch": best_epoch,
            "input_size": input_size,
            "class_names": list(IDEOLOGY_CLASSES),
            "sample_size": sample_size,
            "seed": seed,
            "split_mode": split_mode,
            "party_mentions_scrubbed": party_mentions_scrubbed,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    evaluation_checkpoint = None
    if args.evaluate_checkpoint is not None:
        evaluation_checkpoint = torch.load(
            args.evaluate_checkpoint, map_location="cpu", weights_only=True
        )
        if "seed" not in evaluation_checkpoint or "sample_size" not in evaluation_checkpoint:
            raise ValueError("This checkpoint does not contain the data settings needed for evaluation.")
        if "split_mode" not in evaluation_checkpoint or "party_mentions_scrubbed" not in evaluation_checkpoint:
            raise ValueError("This checkpoint predates binary/speaker-grouped training; cannot evaluate it with this script.")
        args.party_mentions_scrubbed = bool(evaluation_checkpoint["party_mentions_scrubbed"])
        args.allow_ungrouped_split = evaluation_checkpoint["split_mode"] != "speaker_grouped"
        # Recreate exactly the sample and split used when this checkpoint was trained.
        args.seed = evaluation_checkpoint["seed"]
        sample_size = evaluation_checkpoint["sample_size"]
    else:
        sample_size = None if args.all_data else args.sample_size

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    features, targets, class_names, speakers = load_sample(
        args.input, sample_size, args.seed, allow_ungrouped=args.allow_ungrouped_split
    )
    split_mode = "speaker_grouped" if speakers is not None else "ungrouped_random"
    if evaluation_checkpoint is not None and evaluation_checkpoint.get("split_mode") != split_mode:
        raise ValueError(
            f"Checkpoint split_mode={evaluation_checkpoint.get('split_mode')!r} but current run resolves to {split_mode!r}."
        )
    (
        train_x,
        train_y,
        validation_x,
        validation_y,
        test_x,
        test_y,
    ) = split_data(features, targets, speakers, args.seed)

    print(
        f"Rows: {len(targets):,}; splits: train={len(train_y):,}, "
        f"validation={len(validation_y):,}, test={len(test_y):,}."
    )
    print(f"Embedding dimensions: {features.shape[1]}; output classes: {', '.join(class_names)}")
    print(f"Split mode: {split_mode}; party mentions scrubbed: {args.party_mentions_scrubbed}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NeuralNetwork(features.shape[1], len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_validation_loss = float("inf")
    best_model_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    start_epoch = 1

    if args.resume_from is not None:
        checkpoint = torch.load(args.resume_from, map_location=device, weights_only=True)
        if checkpoint.get("input_size") != features.shape[1]:
            raise ValueError("Checkpoint embedding size does not match the input data.")
        if checkpoint.get("class_names") != class_names:
            raise ValueError("Checkpoint classes do not match the current binary left/right classes.")
        if checkpoint.get("split_mode") != split_mode or bool(checkpoint.get("party_mentions_scrubbed")) != args.party_mentions_scrubbed:
            raise ValueError("Checkpoint split_mode/party_mentions_scrubbed do not match this run; resume with the same settings.")
        if checkpoint.get("sample_size") != sample_size or checkpoint.get("seed") != args.seed:
            raise ValueError(
                "Checkpoint was trained with a different sample-size or seed. "
                "Use the same --sample-size/--all-data and --seed when resuming."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        best_model_state = checkpoint["best_model_state_dict"]
        best_validation_loss = checkpoint["best_validation_loss"]
        best_epoch = checkpoint["best_epoch"]
        start_epoch = checkpoint["epoch"] + 1
        print(
            f"Resuming from {args.resume_from} at epoch {checkpoint['epoch']} "
            f"(best validation epoch: {best_epoch})."
        )
    elif evaluation_checkpoint is not None:
        if evaluation_checkpoint.get("input_size") != features.shape[1]:
            raise ValueError("Checkpoint embedding size does not match the input data.")
        if evaluation_checkpoint.get("class_names") != class_names:
            raise ValueError("Checkpoint classes do not match the current binary left/right classes.")
        model.load_state_dict(
            evaluation_checkpoint.get(
                "best_model_state_dict", evaluation_checkpoint["model_state_dict"]
            )
        )

    train_loader = make_loader(train_x, train_y, args.batch_size, shuffle=True)
    validation_loader = make_loader(
        validation_x, validation_y, args.batch_size, shuffle=False
    )
    test_loader = make_loader(test_x, test_y, args.batch_size, shuffle=False)

    if evaluation_checkpoint is not None:
        test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)
        print(
            f"Checkpoint {args.evaluate_checkpoint} (best epoch "
            f"{evaluation_checkpoint.get('best_epoch', evaluation_checkpoint.get('epoch', '?'))}) "
            f"test loss={test_loss:.4f}, accuracy={test_accuracy:.2%}"
        )
        print("Per-class test metrics:")
        print(report_per_class(model, test_loader, device))
        return

    run_name = datetime.now().strftime("left_right_%Y%m%d_%H%M%S_%f")
    run_dir = args.checkpoint_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    end_epoch = start_epoch + args.epochs - 1

    for epoch in tqdm(range(start_epoch, end_epoch + 1), desc="Training", unit="epoch"):
        model.train()
        batch_progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}",
            unit="batch",
            leave=False,
        )
        for batch_features, batch_targets in batch_progress:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_features), batch_targets)
            loss.backward()
            optimizer.step()
            batch_progress.set_postfix(loss=f"{loss.item():.4f}")

        validation_loss, validation_accuracy = evaluate(
            model, validation_loader, criterion, device
        )
        improved = validation_loss < best_validation_loss
        if improved:
            best_validation_loss = validation_loss
            best_model_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            save_checkpoint(
                run_dir / "best.pt",
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                best_model_state=best_model_state,
                best_validation_loss=best_validation_loss,
                best_epoch=best_epoch,
                input_size=features.shape[1],
                sample_size=sample_size,
                seed=args.seed,
                split_mode=split_mode,
                party_mentions_scrubbed=args.party_mentions_scrubbed,
            )
        save_checkpoint(
            run_dir / f"epoch_{epoch:03d}.pt",
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            best_model_state=best_model_state,
            best_validation_loss=best_validation_loss,
            best_epoch=best_epoch,
            input_size=features.shape[1],
            sample_size=sample_size,
            seed=args.seed,
            split_mode=split_mode,
            party_mentions_scrubbed=args.party_mentions_scrubbed,
        )
        tqdm.write(
            f"Epoch {epoch:02d}: validation loss={validation_loss:.4f}, "
            f"accuracy={validation_accuracy:.2%}; checkpoint saved."
        )

    model.load_state_dict(best_model_state)
    test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)
    print(
        f"Test results for best validation epoch {best_epoch}: "
        f"loss={test_loss:.4f}, accuracy={test_accuracy:.2%}"
    )
    print(f"Checkpoints for this run: {run_dir}")
    latest_checkpoint = run_dir / f"epoch_{end_epoch:03d}.pt"
    resume_command = [
        "uv", "run", "--extra", "embeddings", "python", "test_model.py",
        "--resume-from", str(latest_checkpoint),
        "--epochs", "10",
        "--input", str(args.input),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate),
        "--seed", str(args.seed),
        "--checkpoint-dir", str(args.checkpoint_dir),
    ]
    if sample_size is None:
        resume_command.append("--all-data")
    else:
        resume_command.extend(("--sample-size", str(sample_size)))
    if args.party_mentions_scrubbed:
        resume_command.append("--party-mentions-scrubbed")
        evaluate_command_extra = ["--party-mentions-scrubbed"]
    else:
        evaluate_command_extra = []
    print("Copy this command to train 10 more epochs:")
    print(" ".join(shlex.quote(part) for part in resume_command))
    evaluate_command = [
        "uv", "run", "--extra", "embeddings", "python", "test_model.py",
        "--evaluate-checkpoint", str(run_dir / "best.pt"),
        "--input", str(args.input),
    ] + evaluate_command_extra
    print("Copy this command to show precision, recall, and F1 scores:")
    print(" ".join(shlex.quote(part) for part in evaluate_command))


if __name__ == "__main__":
    main()
