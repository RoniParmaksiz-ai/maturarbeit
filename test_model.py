"""Train a left/middle/right classifier on transcript embeddings."""

import argparse
import copy
from datetime import datetime
from pathlib import Path
import shlex

import numpy as np
import polars as pl
import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

DEFAULT_DATA = Path("parlament_data/transcript_embeddings.parquet")
DEFAULT_CHECKPOINT_DIR = Path("model_checkpoints")
IDEOLOGY_CLASSES = ("left", "middle", "right")

# Broad, approximate grouping of the party abbreviations in this dataset.
# FDP/LDP/LPS are placed in the broad middle class (center-right).
PARTY_TO_CLASS = {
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
CLASS_TO_INDEX = {name: index for index, name in enumerate(IDEOLOGY_CLASSES)}
MIN_CLASS_ROWS_FOR_HOLDOUT = 10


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
        description="Train a left/middle/right classifier on transcript embeddings."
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
    path: Path, sample_size: int | None, seed: int
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Embedding Parquet file not found: {path}")

    schema = pl.read_parquet_schema(path)
    required = ("embedding", "MemberPartyAbbreviation")
    missing = [column for column in required if column not in schema]
    if missing:
        raise ValueError(f"Embedding file is missing required columns: {missing}")

    source = pl.scan_parquet(path)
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
        )
        .filter(pl.col("party").is_in(list(PARTY_TO_CLASS)))
        .collect()
    )
    excluded = rows_with_vectors - data.height
    if excluded:
        print(
            f"Ignoring {excluded:,} rows with missing, independent, or unmapped party labels."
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
    return features, targets, list(IDEOLOGY_CLASSES)


def split_data(
    features: np.ndarray, targets: np.ndarray, seed: int
) -> tuple[np.ndarray, ...]:
    """Make stratified 70/15/15 splits; keep very small classes in training only."""
    indices = np.arange(len(targets))
    class_counts = np.bincount(targets, minlength=len(IDEOLOGY_CLASSES))
    rare_classes = np.flatnonzero(class_counts < MIN_CLASS_ROWS_FOR_HOLDOUT)
    rare_mask = np.isin(targets, rare_classes)
    rare_indices = indices[rare_mask]
    common_indices = indices[~rare_mask]

    if len(common_indices) == 0:
        raise ValueError(
            "No ideology class has enough examples for validation and testing. "
            "Increase --sample-size or use --all-data."
        )
    try:
        train_indices, remainder_indices = train_test_split(
            common_indices,
            test_size=0.30,
            random_state=seed,
            shuffle=True,
            stratify=targets[common_indices],
        )
        validation_indices, test_indices = train_test_split(
            remainder_indices,
            test_size=0.50,
            random_state=seed,
            shuffle=True,
            stratify=targets[remainder_indices],
        )
    except ValueError as error:
        raise ValueError(
            "Could not make stratified 70/15/15 splits. Increase --sample-size "
            "or use --all-data."
        ) from error

    if len(rare_indices):
        train_indices = np.concatenate((train_indices, rare_indices))
        np.random.default_rng(seed).shuffle(train_indices)
        print(
            f"Keeping {len(rare_indices)} rows from {len(rare_classes)} rare "
            "ideology class(es) in training only."
        )

    return (
        features[train_indices],
        targets[train_indices],
        features[validation_indices],
        targets[validation_indices],
        features[test_indices],
        targets[test_indices],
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
        # Recreate exactly the sample and split used when this checkpoint was trained.
        args.seed = evaluation_checkpoint["seed"]
        sample_size = evaluation_checkpoint["sample_size"]
    else:
        sample_size = None if args.all_data else args.sample_size

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    features, targets, class_names = load_sample(args.input, sample_size, args.seed)
    (
        train_x,
        train_y,
        validation_x,
        validation_y,
        test_x,
        test_y,
    ) = split_data(features, targets, args.seed)

    print(
        f"Rows: {len(targets):,}; splits: train={len(train_y):,}, "
        f"validation={len(validation_y):,}, test={len(test_y):,}."
    )
    print(f"Embedding dimensions: {features.shape[1]}; output classes: {', '.join(class_names)}")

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
            raise ValueError("Checkpoint classes do not match the current left/middle/right classes.")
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
            raise ValueError("Checkpoint classes do not match the current left/middle/right classes.")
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

    run_name = datetime.now().strftime("left_middle_right_%Y%m%d_%H%M%S_%f")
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
    print("Copy this command to train 10 more epochs:")
    print(" ".join(shlex.quote(part) for part in resume_command))
    evaluate_command = [
        "uv", "run", "--extra", "embeddings", "python", "test_model.py",
        "--evaluate-checkpoint", str(run_dir / "best.pt"),
        "--input", str(args.input),
    ]
    print("Copy this command to show precision, recall, and F1 scores:")
    print(" ".join(shlex.quote(part) for part in evaluate_command))


if __name__ == "__main__":
    main()
