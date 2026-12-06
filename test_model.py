"""Train a small party classifier on a random sample of transcript embeddings."""

import argparse
import copy
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_DATA = Path("parlament_data/transcript_embeddings.parquet")
DEFAULT_CHECKPOINT = Path("parlament_data/party_classifier.pt")


class NeuralNetwork(nn.Module):
    """A small feed-forward classifier for the transcript embeddings."""

    def __init__(self, input_size: int, class_count: int) -> None:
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
        description="Train and evaluate a classifier using transcript embeddings."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--label-column", default="MemberPartyAbbreviation")
    parser.add_argument("--sample-size", type=int, default=10_000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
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
    path: Path, label_column: str, sample_size: int, seed: int
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Embedding Parquet file not found: {path}")

    schema = pl.read_parquet_schema(path)
    missing = [column for column in ("embedding", label_column) if column not in schema]
    if missing:
        raise ValueError(f"Embedding file is missing required columns: {missing}")

    data = (
        pl.scan_parquet(path)
        .filter(pl.col(label_column).is_not_null() & pl.col("embedding").is_not_null())
        .select("embedding", label_column)
        .collect()
    )
    if data.height < sample_size:
        raise ValueError(
            f"Requested {sample_size:,} rows, but only {data.height:,} rows have "
            f"both an embedding and a '{label_column}' label."
        )
    sample = data.sample(n=sample_size, with_replacement=False, shuffle=True, seed=seed)

    try:
        features = np.asarray(sample.get_column("embedding").to_list(), dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("Embeddings must be numeric vectors of the same length.") from error
    if features.ndim != 2 or features.shape[1] == 0:
        raise ValueError(f"Expected a 2D array of embedding vectors; got {features.shape}.")
    if not np.isfinite(features).all():
        raise ValueError("Sampled embeddings contain NaN or infinite values.")

    labels = sample.get_column(label_column).cast(pl.String).to_numpy()
    class_names = sorted(set(labels.tolist()))
    class_to_index = {name: index for index, name in enumerate(class_names)}
    targets = np.asarray([class_to_index[label] for label in labels], dtype=np.int64)
    if len(class_names) < 2:
        raise ValueError("Classification requires at least two distinct label classes.")
    return features, targets, class_names


def split_data(
    features: np.ndarray, targets: np.ndarray, seed: int
) -> tuple[np.ndarray, ...]:
    """Make stratified 70/15/15 train/validation/test splits."""
    indices = np.arange(len(targets))
    try:
        train_indices, remainder_indices = train_test_split(
            indices,
            test_size=0.30,
            random_state=seed,
            shuffle=True,
            stratify=targets,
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
            "Could not make stratified 70/15/15 splits. Each label class needs "
            "enough sampled rows; increase --sample-size or use a more common label column."
        ) from error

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
    dataset = TensorDataset(
        torch.from_numpy(features), torch.from_numpy(targets)
    )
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


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    features, targets, class_names = load_sample(
        args.input, args.label_column, args.sample_size, args.seed
    )
    (
        train_x,
        train_y,
        validation_x,
        validation_y,
        test_x,
        test_y,
    ) = split_data(features, targets, args.seed)

    print(
        f"Sampled {len(targets):,} rows; splits: train={len(train_y):,}, "
        f"validation={len(validation_y):,}, test={len(test_y):,}."
    )
    print(f"Embedding dimensions: {features.shape[1]}; classes: {len(class_names)}")
    print(f"Labels: {', '.join(class_names)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NeuralNetwork(features.shape[1], len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    train_loader = make_loader(train_x, train_y, args.batch_size, shuffle=True)
    validation_loader = make_loader(
        validation_x, validation_y, args.batch_size, shuffle=False
    )
    test_loader = make_loader(test_x, test_y, args.batch_size, shuffle=False)

    best_validation_loss = float("inf")
    best_model_state = copy.deepcopy(model.state_dict())
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_features), batch_targets)
            loss.backward()
            optimizer.step()

        validation_loss, validation_accuracy = evaluate(
            model, validation_loader, criterion, device
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_model_state = copy.deepcopy(model.state_dict())
        print(
            f"Epoch {epoch:02d}/{args.epochs}: "
            f"validation loss={validation_loss:.4f}, "
            f"accuracy={validation_accuracy:.2%}"
        )

    model.load_state_dict(best_model_state)
    test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)
    print(f"Test loss: {test_loss:.4f}; test accuracy: {test_accuracy:.2%}")

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.cpu().state_dict(),
            "input_size": features.shape[1],
            "class_names": class_names,
            "label_column": args.label_column,
            "seed": args.seed,
        },
        args.checkpoint,
    )
    print(f"Saved best model to {args.checkpoint}")


if __name__ == "__main__":
    main()
