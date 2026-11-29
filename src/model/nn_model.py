from collections import Counter
import json
import hashlib
import random

import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, TensorDataset, WeightedRandomSampler
from matplotlib import pyplot as plt
from sklearn import metrics
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit

from src.config import N_SPLITS, RANDOM_STATE
from src.model.classical_model import get_best_result
from src.model.evaluation import make_sample_weights, majority_vote_prediction, soft_vote_predictions, split_by_work
from src.utils.paths import OUTPUT_DIR


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_class_weights(y_encoded, n_classes, device):
    counts = np.bincount(y_encoded, minlength=n_classes).astype(np.float64)
    weights = np.where(counts > 0, 1.0 / np.maximum(counts, 1.0), 0.0)
    if weights.sum() > 0:
        weights *= n_classes / weights.sum()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _spec_augment(x, freq_mask=20, time_mask=40, n_freq_masks=1, n_time_masks=1):
    x = x.copy()
    n_mels, t = x.shape
    fill = x.mean()

    for _ in range(n_freq_masks):
        f = np.random.randint(0, freq_mask)
        f0 = np.random.randint(0, max(1, n_mels - f))
        x[f0:f0 + f, :] = fill

    for _ in range(n_time_masks):
        w = np.random.randint(0, time_mask)
        t0 = np.random.randint(0, max(1, t - w))
        x[:, t0:t0 + w] = fill

    return x


class SpectrogramDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X = X
        self.y = y
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]

        if x.ndim == 2:
            if self.augment:
                x = _spec_augment(x)
            x = (x - x.mean()) / (x.std() + 1e-6)
            x = torch.from_numpy(x).unsqueeze(0).float()
        elif x.ndim == 3:
            # Multi-channel 2D inputs such as (3, 88, T) MIDI piano-rolls
            x = x.copy()
            if self.augment:
                _, f_dim, t_dim = x.shape
                w = np.random.randint(0, max(1, min(20, t_dim // 4)))
                t0 = np.random.randint(0, max(1, t_dim - w))
                x[:, :, t0:t0 + w] = 0.0
            x = torch.from_numpy(x).float()
        else:
            raise ValueError(f"Expected 2D or 3D item shape, got {x.shape}")

        return x, int(self.y[idx])


class ConvGRUNet(nn.Module):
    """Configurable CNN, optionally with a GRU over the time axis before pooling."""

    def __init__(self, n_classes, conv_channels=(16, 32, 64), gru_hidden=None, dropout=0.5, in_channels=1):
        super().__init__()
        layers = []
        in_ch = in_channels
        for out_ch in conv_channels:
            layers += [nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(), nn.MaxPool2d(2)]
            in_ch = out_ch
        self.features = nn.Sequential(*layers)

        self.gru_hidden = gru_hidden
        if gru_hidden:
            self.gru = nn.GRU(input_size=in_ch, hidden_size=gru_hidden, batch_first=True, bidirectional=True)
            fc_in = gru_hidden * 2
        else:
            self.pool = nn.AdaptiveAvgPool2d(1)
            fc_in = in_ch

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(fc_in, n_classes)

    def forward(self, x):
        x = self.features(x)  # (B, C, F, T)

        if self.gru_hidden:
            x = x.mean(dim=2)  # collapse frequency -> (B, C, T)
            x = x.transpose(1, 2)  # (B, T, C)
            x, _ = self.gru(x)
            x = x.mean(dim=1)  # average over time
        else:
            x = self.pool(x).flatten(1)

        x = self.dropout(x)
        return self.fc(x)


MODEL_REGISTRY = {
    "cnn_small": (ConvGRUNet, {"conv_channels": (8, 16), "dropout": 0.5}),
    "crnn_small": (ConvGRUNet, {"conv_channels": (8, 16), "gru_hidden": 32, "dropout": 0.5}),
}


# ============================================================
# Shared: used by both pipelines
# ============================================================

def plot_training_history(history, fold=None):

        epochs = range(
            1,
            len(history["train_loss"]) + 1
        )

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(14, 5)
        )

        # LOSS
        axes[0].plot(
            epochs,
            history["train_loss"],
            label="Train loss"
        )

        axes[0].plot(
            epochs,
            history["val_loss"],
            label="Validation loss"
        )

        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title(
            f"Fold {fold} - Loss"
            if fold is not None
            else "Loss"
        )
        axes[0].legend()
        axes[0].grid()


        # ACCURACY
        axes[1].plot(
            epochs,
            history["train_accuracy"],
            label="Train accuracy"
        )

        axes[1].plot(
            epochs,
            history["val_accuracy"],
            label="Validation accuracy"
        )

        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_title(
            f"Fold {fold} - Accuracy"
            if fold is not None
            else "Accuracy"
        )
        axes[1].legend()
        axes[1].grid()

        plt.tight_layout()
        plt.show()


# ============================================================
# Pipeline 1: 1D feature-vector input
# ============================================================

def train_and_evaluate_feature_model(
    model,
    train_loader,
    X_val,
    y_val,
    criterion,
    optimizer,
    device,
    epochs=60,
    print_every=5
):
    train_loss_history = []
    val_loss_history = []

    train_acc_history = []
    val_acc_history = []

    if not torch.is_tensor(X_val):
        X_val = torch.tensor(
            X_val,
            dtype=torch.float32
        )

    if not torch.is_tensor(y_val):
        y_val = torch.tensor(
            y_val,
            dtype=torch.long
        )

    X_val = X_val.to(device)
    y_val = y_val.to(device)

    for epoch in range(epochs):

        # =========================
        # TRAIN
        # =========================
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            logits = model(X_batch)

            loss = criterion(
                logits,
                y_batch
            )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            predictions = torch.argmax(
                logits,
                dim=1
            )

            correct += (
                predictions == y_batch
            ).sum().item()

            total += y_batch.size(0)

        train_loss = (
            running_loss /
            len(train_loader)
        )

        train_accuracy = (
            correct /
            total
        )


        # =========================
        # EVALUATION
        # =========================
        model.eval()

        with torch.no_grad():

            val_logits = model(X_val)

            val_loss = criterion(
                val_logits,
                y_val
            ).item()

            val_predictions = torch.argmax(
                val_logits,
                dim=1
            )

            val_accuracy = (
                val_predictions == y_val
            ).float().mean().item()


        # =========================
        # HISTORY
        # =========================
        train_loss_history.append(
            train_loss
        )

        val_loss_history.append(
            val_loss
        )

        train_acc_history.append(
            train_accuracy
        )

        val_acc_history.append(
            val_accuracy
        )


        # =========================
        # PRINT
        # =========================
        if (epoch + 1) % print_every == 0:

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"train_acc={train_accuracy:.4f} | "
                f"val_acc={val_accuracy:.4f}"
            )


    history = {
        "train_loss": train_loss_history,
        "val_loss": val_loss_history,
        "train_accuracy": train_acc_history,
        "val_accuracy": val_acc_history
    }

    return model, history


def _validate_feature_inputs(X, y, groups=None):
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
        raise ValueError("X must be a non-empty 2D matrix with one label per row")

    if groups is not None:
        groups = np.asarray(groups)
        if groups.ndim != 1 or len(groups) != len(y):
            raise ValueError("groups must contain one work ID per row")
        for work_id in np.unique(groups):
            if len(np.unique(y[groups == work_id])) != 1:
                raise ValueError(f"Work {work_id!r} has more than one class label")

    return X, y, groups


def _fit_and_predict_feature_fold(
    model_class,
    X,
    y,
    y_encoded,
    groups,
    train_idx,
    val_idx,
    n_classes,
    *,
    model_kwargs=None,
    epochs=20,
    batch_size=64,
    learning_rate=1e-3,
    weight_decay=0.0,
    label_smoothing=0.0,
    class_balanced=True,
    aggregation="soft",
    clip_z=None,
    device="cpu",
    print_every=5,
    seed=RANDOM_STATE,
):
    _set_seed(seed)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx])
    X_val = scaler.transform(X[val_idx])
    if clip_z is not None:
        X_train = np.clip(X_train, -clip_z, clip_z)
        X_val = np.clip(X_val, -clip_z, clip_z)
    y_train, y_val = y_encoded[train_idx], y_encoded[val_idx]

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )

    drop_last = len(train_dataset) > batch_size and (len(train_dataset) % batch_size == 1)

    if groups is not None and class_balanced:
        sample_weights = make_sample_weights(y[train_idx], groups[train_idx])
        generator = torch.Generator()
        generator.manual_seed(seed)
        sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator,
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, drop_last=drop_last)
        criterion = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    else:
        generator = torch.Generator()
        generator.manual_seed(seed)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator, drop_last=drop_last)
        loss_weights = _make_class_weights(y_train, n_classes, device) if class_balanced else None
        criterion = torch.nn.CrossEntropyLoss(weight=loss_weights, label_smoothing=label_smoothing)

    model = model_class(
        input_size=X.shape[1],
        num_classes=n_classes,
        **(model_kwargs or {}),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    model, history = train_and_evaluate_feature_model(
        model=model,
        train_loader=train_loader,
        X_val=X_val,
        y_val=y_val,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=epochs,
        print_every=print_every,
    )

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_val, dtype=torch.float32, device=device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        predictions = probs.argmax(axis=1)

    if groups is not None:
        if aggregation == "soft":
            fold_true, fold_pred = soft_vote_predictions(
                y_val, probs, groups[val_idx], np.arange(n_classes)
            )
        else:
            fold_true, fold_pred = majority_vote_prediction(y_val, predictions, groups[val_idx])
    else:
        fold_true, fold_pred = y_val, predictions

    return fold_true, fold_pred, history, model


def cross_validate_feature_model(
    model_class,
    X,
    y,
    groups=None,
    *,
    model_kwargs=None,
    n_splits=N_SPLITS,
    epochs=20,
    batch_size=64,
    learning_rate=1e-3,
    weight_decay=0.0,
    label_smoothing=0.0,
    class_balanced=True,
    aggregation="soft",
    clip_z=None,
    random_state=RANDOM_STATE,
    device=None,
    print_every=5,
    show_plots=True,
):
    """Train a fully connected network per fold and report held-out results.

    model_class must accept input_size and num_classes. X is a 2D feature matrix;
    y contains unencoded labels. With groups, use StratifiedGroupKFold and work-level
    aggregation (soft-vote or majority-vote) to score one prediction per work.
    """
    X, y, groups = _validate_feature_inputs(X, y, groups)
    if epochs < 1 or batch_size < 1 or print_every < 1:
        raise ValueError("epochs, batch_size and print_every must be positive")

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    n_classes = len(label_encoder.classes_)
    splitter_class = StratifiedGroupKFold if groups is not None else StratifiedKFold
    splitter = splitter_class(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = splitter.split(X, y_encoded, groups) if groups is not None else splitter.split(X, y_encoded)

    print(f"\n{model_class.__name__} | device: {device}")
    print("Classes:", label_encoder.classes_)
    fold_results = []
    all_true, all_pred = [], []

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        print(f"\n========== FOLD {fold} ==========")
        fold_true, fold_pred, history, _ = _fit_and_predict_feature_fold(
            model_class,
            X,
            y,
            y_encoded,
            groups,
            train_idx,
            val_idx,
            n_classes,
            model_kwargs=model_kwargs,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            label_smoothing=label_smoothing,
            class_balanced=class_balanced,
            aggregation=aggregation,
            clip_z=clip_z,
            device=device,
            print_every=print_every,
            seed=random_state + fold,
        )
        if show_plots:
            plot_training_history(history, fold=fold)

        accuracy = metrics.accuracy_score(fold_true, fold_pred)
        macro_f1 = metrics.f1_score(fold_true, fold_pred, average="macro", zero_division=0)
        fold_results.append({
            "fold": fold,
            "train_indices": train_idx,
            "val_indices": val_idx,
            "history": history,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
        })
        all_true.extend(fold_true)
        all_pred.extend(fold_pred)
        print(f"Fold {fold}: accuracy={accuracy:.4f}, macro F1={macro_f1:.4f}")

    y_true = label_encoder.inverse_transform(np.asarray(all_true, dtype=int))
    y_pred = label_encoder.inverse_transform(np.asarray(all_pred, dtype=int))
    mean_accuracy = float(np.mean([r["accuracy"] for r in fold_results]))
    mean_macro_f1 = float(np.mean([r["macro_f1"] for r in fold_results]))
    overall_accuracy = float(metrics.accuracy_score(y_true, y_pred))
    overall_macro_f1 = float(metrics.f1_score(y_true, y_pred, average="macro", zero_division=0))
    report = metrics.classification_report(
        y_true, y_pred, labels=label_encoder.classes_, output_dict=True, zero_division=0,
    )
    print("\n========== OVERALL RESULTS ==========")
    print(f"Overall work accuracy: {overall_accuracy:.4f} (mean fold: {mean_accuracy:.4f})")
    print(f"Overall work macro F1: {overall_macro_f1:.4f} (mean fold: {mean_macro_f1:.4f})")
    print(metrics.classification_report(y_true, y_pred, labels=label_encoder.classes_, zero_division=0))

    if show_plots:
        metrics.ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, labels=label_encoder.classes_, normalize="true",
        )
        plt.title(f"{model_class.__name__} — cross-validation")
        plt.tight_layout()
        plt.show()

    return {
        "model_name": model_class.__name__,
        "classes": label_encoder.classes_,
        "fold_results": fold_results,
        "mean_accuracy": mean_accuracy,
        "mean_macro_f1": mean_macro_f1,
        "overall_accuracy": overall_accuracy,
        "overall_macro_f1": overall_macro_f1,
        "y_true": y_true,
        "y_pred": y_pred,
        "classification_report": report,
    }


def nested_cv_feature_model(
    candidates,
    X,
    y,
    groups=None,
    *,
    outer_splits=N_SPLITS,
    inner_splits=4,
    random_state=RANDOM_STATE,
    device=None,
    aggregation="soft",
    class_balanced=True,
    clip_z=None,
    show_plots=True,
    title="Feature NN — nested cross-validation",
):
    """Nested cross-validation for selecting among candidate NN architectures/hyperparameters.

    Each entry in `candidates` is a dict containing at least:
      - name: str
      - model_class: nn.Module subclass taking (input_size, num_classes, **model_kwargs)
    Optional keys: model_kwargs, epochs, batch_size, learning_rate, weight_decay, label_smoothing.

    Outer folds estimate generalization without model-selection leakage; inner folds choose
    the best candidate per outer fold using pooled inner out-of-fold work metrics.
    """
    if not candidates:
        raise ValueError("candidates must be a non-empty list of candidate model configs")

    X, y, groups = _validate_feature_inputs(X, y, groups)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    n_classes = len(label_encoder.classes_)

    splitter_class = StratifiedGroupKFold if groups is not None else StratifiedKFold
    outer_cv = splitter_class(n_splits=outer_splits, shuffle=True, random_state=random_state)
    inner_cv = splitter_class(n_splits=inner_splits, shuffle=True, random_state=random_state)

    outer_iter = (
        outer_cv.split(X, y_encoded, groups)
        if groups is not None
        else outer_cv.split(X, y_encoded)
    )

    print(f"\nNested CV ({outer_splits} outer x {inner_splits} inner) | {len(candidates)} candidates | device: {device}")
    print("Classes:", label_encoder.classes_)

    fold_results = []
    all_true, all_pred = [], []

    for outer_fold, (train_idx, test_idx) in enumerate(outer_iter, start=1):
        print(f"\n========== OUTER FOLD {outer_fold}/{outer_splits} ==========")
        X_outer_train = X[train_idx]
        y_outer_train = y[train_idx]
        y_enc_outer_train = y_encoded[train_idx]
        groups_outer_train = groups[train_idx] if groups is not None else None

        inner_summary = []
        for cand_idx, cand in enumerate(candidates):
            inner_iter = (
                inner_cv.split(X_outer_train, y_enc_outer_train, groups_outer_train)
                if groups_outer_train is not None
                else inner_cv.split(X_outer_train, y_enc_outer_train)
            )
            inner_true, inner_pred = [], []
            epochs = cand.get("epochs", 20)
            for inner_fold, (in_tr, in_va) in enumerate(inner_iter, start=1):
                ft, fp, _, _ = _fit_and_predict_feature_fold(
                    cand["model_class"],
                    X_outer_train,
                    y_outer_train,
                    y_enc_outer_train,
                    groups_outer_train,
                    in_tr,
                    in_va,
                    n_classes,
                    model_kwargs=cand.get("model_kwargs"),
                    epochs=epochs,
                    batch_size=cand.get("batch_size", 64),
                    learning_rate=cand.get("learning_rate", 1e-3),
                    weight_decay=cand.get("weight_decay", 0.0),
                    label_smoothing=cand.get("label_smoothing", 0.0),
                    class_balanced=class_balanced,
                    aggregation=aggregation,
                    clip_z=clip_z,
                    device=device,
                    print_every=epochs + 1,
                    seed=random_state + outer_fold * 1000 + cand_idx * 10 + inner_fold,
                )
                inner_true.extend(ft)
                inner_pred.extend(fp)

            in_acc = float(metrics.accuracy_score(inner_true, inner_pred))
            in_f1 = float(metrics.f1_score(inner_true, inner_pred, average="macro", zero_division=0))
            inner_summary.append((cand, in_acc, in_f1))
            print(f"  [inner] {cand['name']}: accuracy={in_acc:.4f}, macro_f1={in_f1:.4f}")

        best_cand, best_in_acc, best_in_f1 = get_best_result(inner_summary)
        print(f"  -> Selected: {best_cand['name']} (inner acc={best_in_acc:.4f}, macro_f1={best_in_f1:.4f})")

        best_epochs = best_cand.get("epochs", 20)
        outer_true, outer_pred, history, _ = _fit_and_predict_feature_fold(
            best_cand["model_class"],
            X,
            y,
            y_encoded,
            groups,
            train_idx,
            test_idx,
            n_classes,
            model_kwargs=best_cand.get("model_kwargs"),
            epochs=best_epochs,
            batch_size=best_cand.get("batch_size", 64),
            learning_rate=best_cand.get("learning_rate", 1e-3),
            weight_decay=best_cand.get("weight_decay", 0.0),
            label_smoothing=best_cand.get("label_smoothing", 0.0),
            class_balanced=class_balanced,
            aggregation=aggregation,
            clip_z=clip_z,
            device=device,
            print_every=max(1, best_epochs // 4),
            seed=random_state + outer_fold * 10000,
        )

        outer_acc = float(metrics.accuracy_score(outer_true, outer_pred))
        outer_f1 = float(metrics.f1_score(outer_true, outer_pred, average="macro", zero_division=0))
        print(f"  -> Outer fold {outer_fold}: accuracy={outer_acc:.4f}, macro_f1={outer_f1:.4f}")

        fold_results.append({
            "fold": outer_fold,
            "best_candidate": best_cand["name"],
            "inner_accuracy": best_in_acc,
            "inner_macro_f1": best_in_f1,
            "inner_results": [
                {"name": c["name"], "accuracy": a, "macro_f1": f}
                for c, a, f in inner_summary
            ],
            "accuracy": outer_acc,
            "macro_f1": outer_f1,
            "history": history,
        })
        all_true.extend(outer_true)
        all_pred.extend(outer_pred)

        if show_plots:
            plot_training_history(history, fold=outer_fold)

    y_true = label_encoder.inverse_transform(np.asarray(all_true, dtype=int))
    y_pred = label_encoder.inverse_transform(np.asarray(all_pred, dtype=int))
    overall_accuracy = float(metrics.accuracy_score(y_true, y_pred))
    overall_macro_f1 = float(metrics.f1_score(y_true, y_pred, average="macro", zero_division=0))
    mean_accuracy = float(np.mean([r["accuracy"] for r in fold_results]))
    std_accuracy = float(np.std([r["accuracy"] for r in fold_results]))
    mean_macro_f1 = float(np.mean([r["macro_f1"] for r in fold_results]))
    std_macro_f1 = float(np.std([r["macro_f1"] for r in fold_results]))
    report = metrics.classification_report(
        y_true, y_pred, labels=label_encoder.classes_, output_dict=True, zero_division=0,
    )

    print("\n========== NESTED CV OVERALL RESULTS ==========")
    print("Selected per fold:", [r["best_candidate"] for r in fold_results])
    print(f"Overall work accuracy: {overall_accuracy:.4f} (fold mean: {mean_accuracy:.4f} ± {std_accuracy:.4f})")
    print(f"Overall work macro F1: {overall_macro_f1:.4f} (fold mean: {mean_macro_f1:.4f} ± {std_macro_f1:.4f})")
    print(metrics.classification_report(y_true, y_pred, labels=label_encoder.classes_, zero_division=0))

    if show_plots:
        metrics.ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, labels=label_encoder.classes_, normalize="true",
        )
        plt.title(title)
        plt.tight_layout()
        plt.show()

    return {
        "classes": label_encoder.classes_,
        "fold_results": fold_results,
        "overall_accuracy": overall_accuracy,
        "overall_macro_f1": overall_macro_f1,
        "mean_accuracy": mean_accuracy,
        "std_accuracy": std_accuracy,
        "mean_macro_f1": mean_macro_f1,
        "std_macro_f1": std_macro_f1,
        "y_true": y_true,
        "y_pred": y_pred,
        "classification_report": report,
    }


def save_feature_model(model_name, model_class, X, y, groups, cv_results, epochs=20,
                           batch_size=64, learning_rate=1e-3, weight_decay=0.0,
                           label_smoothing=0.0, model_kwargs=None, class_balanced=True,
                           clip_z=None, random_state=42, device=None):
    """Refit on (nearly) all data for the same number of epochs used in CV -
    then save it + cv_results (performance estimate)"""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    _set_seed(random_state)

    X, y, groups = _validate_feature_inputs(X, y, groups)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    n_classes = len(le.classes_)

    if groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=random_state)
        train_idx, val_idx = next(splitter.split(X, y_encoded, groups))
    else:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=random_state)
        train_idx, val_idx = next(splitter.split(X, y_encoded))

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx])
    X_val = scaler.transform(X[val_idx])
    if clip_z is not None:
        X_train = np.clip(X_train, -clip_z, clip_z)
        X_val = np.clip(X_val, -clip_z, clip_z)
    y_train, y_val = y_encoded[train_idx], y_encoded[val_idx]

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)
    )
    generator = torch.Generator()
    generator.manual_seed(random_state)
    drop_last = len(train_dataset) > batch_size and (len(train_dataset) % batch_size == 1)
    if groups is not None and class_balanced:
        sample_weights = make_sample_weights(y[train_idx], groups[train_idx])
        sampler = WeightedRandomSampler(
            sample_weights, num_samples=len(sample_weights), replacement=True, generator=generator
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, drop_last=drop_last)
        criterion = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator, drop_last=drop_last)
        loss_weights = _make_class_weights(y_train, n_classes, device) if class_balanced else None
        criterion = torch.nn.CrossEntropyLoss(weight=loss_weights, label_smoothing=label_smoothing)

    model = model_class(
        input_size=X.shape[1], num_classes=n_classes, **(model_kwargs or {})
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    model, history = train_and_evaluate_feature_model(
        model=model, train_loader=train_loader, X_val=X_val, y_val=y_val,
        criterion=criterion, optimizer=optimizer, device=device,
        epochs=epochs, print_every=max(1, epochs // 4),
    )

    run_key = {
        "model": model_class.__name__, "epochs": epochs, "batch_size": batch_size,
        "learning_rate": learning_rate, "weight_decay": weight_decay,
        "label_smoothing": label_smoothing, "clip_z": clip_z,
        "n_splits": len(cv_results["fold_results"]),
        "n_samples": int(len(X)), "n_features": int(X.shape[1]),
    }
    run_hash = hashlib.sha1(json.dumps(run_key, sort_keys=True, default=str).encode()).hexdigest()[:8]
    run_dir = OUTPUT_DIR / f"{model_name}_{run_hash}"
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)

    with open(run_dir / "config.json", "w") as f:
        json.dump(run_key, f, indent=2)

    metrics_out = {
        "accuracy": cv_results.get("overall_accuracy", cv_results["mean_accuracy"]),
        "macro_f1": cv_results.get("overall_macro_f1", cv_results["mean_macro_f1"]),
        "mean_fold_accuracy": cv_results["mean_accuracy"],
        "mean_fold_macro_f1": cv_results["mean_macro_f1"],
        "classification_report": cv_results["classification_report"],
        "fold_results": [
            {
                "fold": r["fold"],
                "best_candidate": r.get("best_candidate"),
                "accuracy": r["accuracy"],
                "macro_f1": r["macro_f1"],
            }
            for r in cv_results["fold_results"]
        ],
    }
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2, default=str)

    torch.save(model.state_dict(), run_dir / "model.pt")
    joblib.dump(scaler, run_dir / "scaler.joblib")
    joblib.dump(le, run_dir / "label_encoder.joblib")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("Loss")
    ax[0].legend()
    ax[1].plot(history["train_accuracy"], label="train")
    ax[1].plot(history["val_accuracy"], label="val")
    ax[1].set_title("Accuracy")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(run_dir / "plots" / "loss_curve.png")
    plt.close(fig)

    fig2 = plt.figure(figsize=(6, 5))
    metrics.ConfusionMatrixDisplay.from_predictions(
        cv_results["y_true"], cv_results["y_pred"], labels=cv_results["classes"],
        normalize="true", ax=fig2.gca(),
    )
    fig2.tight_layout()
    fig2.savefig(run_dir / "plots" / "confusion_matrix.png")
    plt.close(fig2)

    print(f"saved to {run_dir}  accuracy={metrics_out['accuracy']:.4f}  macro_f1={metrics_out['macro_f1']:.4f}")
    return str(run_dir)


def run_feature_experiment(model_name, model_class, X, y, groups, n_splits=5, epochs=20,
                               batch_size=64, learning_rate=1e-3, weight_decay=0.0,
                               random_state=42, device=None, print_every=5, show_plots=True,
                               save_model=True):
    """Runs cross_validate_feature_model for a single fixed architecture, then (if
    save_model) refits on (nearly) all data and saves under output/{model_name}_{hash}/."""
    cv_results = cross_validate_feature_model(
        model_class, X, y, groups, n_splits=n_splits, epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, weight_decay=weight_decay, random_state=random_state,
        device=device, print_every=print_every, show_plots=show_plots,
    )

    run_dir = None
    if save_model:
        run_dir = save_feature_model(
            model_name, model_class, X, y, groups, cv_results, epochs=epochs,
            batch_size=batch_size, learning_rate=learning_rate, weight_decay=weight_decay,
            random_state=random_state, device=device,
        )

    return cv_results, run_dir


def run_nested_feature_experiment(
    model_name,
    candidates,
    X,
    y,
    groups=None,
    *,
    outer_splits=N_SPLITS,
    inner_splits=4,
    random_state=RANDOM_STATE,
    device=None,
    aggregation="soft",
    class_balanced=True,
    clip_z=None,
    show_plots=True,
    save_model=True,
):
    """Full nested-CV pipeline for candidate feature MLPs.
    Runs nested_cv_feature_model for an unbiased estimate across candidate architectures/configs,
    then (if save_model=True) refits the most frequently selected candidate on nearly all data
    and saves model + scaler + label encoder + metrics under output/{model_name}_{hash}/."""
    cv_results = nested_cv_feature_model(
        candidates,
        X,
        y,
        groups,
        outer_splits=outer_splits,
        inner_splits=inner_splits,
        random_state=random_state,
        device=device,
        aggregation=aggregation,
        class_balanced=class_balanced,
        clip_z=clip_z,
        show_plots=show_plots,
        title=f"{model_name} — {outer_splits}×{inner_splits} nested CV",
    )

    run_dir = None
    if save_model:
        counts = Counter(r["best_candidate"] for r in cv_results["fold_results"])
        winner_name = counts.most_common(1)[0][0]
        winner = next(c for c in candidates if c["name"] == winner_name)
        print(f"\nFinal refit candidate (most selected across outer folds): {winner_name}")
        run_dir = save_feature_model(
            model_name,
            winner["model_class"],
            X,
            y,
            groups,
            cv_results,
            epochs=winner.get("epochs", 20),
            batch_size=winner.get("batch_size", 64),
            learning_rate=winner.get("learning_rate", 1e-3),
            weight_decay=winner.get("weight_decay", 0.0),
            label_smoothing=winner.get("label_smoothing", 0.0),
            model_kwargs=winner.get("model_kwargs"),
            class_balanced=class_balanced,
            clip_z=clip_z,
            random_state=random_state,
            device=device,
        )

    return cv_results, run_dir


# ============================================================
# Pipeline 2: 2D-matrix models (e.g. spectrograms & piano-rolls)
# ============================================================

def _train_conv_model(
    model,
    train_loader,
    val_loader,
    epochs=20,
    lr=1e-3,
    weight_decay=0.0,
    label_smoothing=0.0,
    device="cpu",
    print_every=5,
):
    """Shared train/eval loop for 2D-matrix-input models (e.g. spectrograms, piano-rolls)."""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(yb)

        train_loss, train_acc = total_loss / total, correct / total

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                loss = criterion(out, yb)

                val_loss += loss.item() * len(yb)
                val_correct += (out.argmax(1) == yb).sum().item()
                val_total += len(yb)

        val_loss, val_acc = val_loss / val_total, val_correct / val_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if (epoch + 1) % print_every == 0:
            print(
                f"epoch {epoch + 1}/{epochs}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

    return model, history


def _predict_probs_conv(model, dataset, device="cpu", batch_size=64):
    loader = DataLoader(dataset, batch_size=batch_size)
    model.eval()
    probs = []

    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            out = torch.softmax(model(xb), dim=1)
            probs.append(out.cpu().numpy())

    return np.concatenate(probs, axis=0)


def _fit_and_predict_conv_fold(
    model_name,
    X,
    y,
    y_encoded,
    groups,
    train_idx,
    val_idx,
    classes,
    *,
    epochs=20,
    batch_size=64,
    lr=1e-3,
    weight_decay=0.0,
    label_smoothing=0.0,
    device="cpu",
    print_every=5,
    seed=RANDOM_STATE,
    **arch_overrides,
):
    _set_seed(seed)
    builder, default_config = MODEL_REGISTRY[model_name]
    in_channels = X.shape[1] if X.ndim == 4 else 1
    config = {"in_channels": in_channels, **default_config, **arch_overrides}

    y_train, y_val = y_encoded[train_idx], y_encoded[val_idx]
    groups_train, groups_val = groups[train_idx], groups[val_idx]

    sample_weights = make_sample_weights(y[train_idx], groups_train)
    generator = torch.Generator()
    generator.manual_seed(seed)
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(sample_weights), replacement=True, generator=generator
    )

    train_ds = SpectrogramDataset(X[train_idx], y_train, augment=True)
    val_ds = SpectrogramDataset(X[val_idx], y_val, augment=False)

    drop_last = len(train_ds) > batch_size and (len(train_ds) % batch_size == 1)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, drop_last=drop_last)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = builder(n_classes=len(classes), **config)
    model, history = _train_conv_model(
        model,
        train_loader,
        val_loader,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        label_smoothing=label_smoothing,
        device=device,
        print_every=print_every,
    )

    probs = _predict_probs_conv(model, val_ds, device=device, batch_size=batch_size)
    fold_true, fold_pred = soft_vote_predictions(y[val_idx], probs, groups_val, classes)
    return fold_true, fold_pred, history, model


def cross_validate_conv_model(
    model_name,
    X,
    y,
    groups,
    n_splits=5,
    epochs=20,
    batch_size=64,
    lr=1e-3,
    weight_decay=0.0,
    label_smoothing=0.0,
    random_state=42,
    device=None,
    print_every=5,
    show_plots=True,
    **arch_overrides,
):
    """CV for 2D-matrix input (spectrograms or multi-channel piano-rolls):
    fresh seeded model per fold, augmentation + WeightedRandomSampler, work-level soft voting."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    print(f"\n{model_name} | device: {device}")
    print("Classes:", le.classes_)

    fold_results = []
    all_true, all_pred = [], []

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y_encoded, groups), start=1):
        print(f"\n========== FOLD {fold} ==========")
        fold_true, fold_pred, history, _ = _fit_and_predict_conv_fold(
            model_name,
            X,
            y,
            y_encoded,
            groups,
            train_idx,
            val_idx,
            le.classes_,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            label_smoothing=label_smoothing,
            device=device,
            print_every=print_every,
            seed=random_state + fold,
            **arch_overrides,
        )

        if show_plots:
            plot_training_history({
                "train_loss": history["train_loss"], "val_loss": history["val_loss"],
                "train_accuracy": history["train_acc"], "val_accuracy": history["val_acc"],
            }, fold=fold)

        accuracy = metrics.accuracy_score(fold_true, fold_pred)
        macro_f1 = metrics.f1_score(fold_true, fold_pred, average="macro", zero_division=0)
        fold_results.append({"fold": fold, "history": history, "accuracy": accuracy, "macro_f1": macro_f1})
        all_true.extend(fold_true)
        all_pred.extend(fold_pred)
        print(f"Fold {fold}: accuracy={accuracy:.4f}, macro F1={macro_f1:.4f}")

    all_true, all_pred = np.array(all_true), np.array(all_pred)
    overall_accuracy = float(metrics.accuracy_score(all_true, all_pred))
    overall_macro_f1 = float(metrics.f1_score(all_true, all_pred, average="macro", zero_division=0))
    mean_accuracy = float(np.mean([r["accuracy"] for r in fold_results]))
    mean_macro_f1 = float(np.mean([r["macro_f1"] for r in fold_results]))
    report = metrics.classification_report(
        all_true, all_pred, labels=le.classes_, output_dict=True, zero_division=0,
    )

    print("\n========== OVERALL RESULTS ==========")
    print(f"Overall work accuracy: {overall_accuracy:.4f} (mean fold: {mean_accuracy:.4f})")
    print(f"Overall work macro F1: {overall_macro_f1:.4f} (mean fold: {mean_macro_f1:.4f})")
    print(metrics.classification_report(all_true, all_pred, labels=le.classes_, zero_division=0))

    if show_plots:
        metrics.ConfusionMatrixDisplay.from_predictions(all_true, all_pred, labels=le.classes_, normalize="true")
        plt.title(f"{model_name} — cross-validation")
        plt.tight_layout()
        plt.show()

    return {
        "model_name": model_name,
        "classes": le.classes_,
        "fold_results": fold_results,
        "overall_accuracy": overall_accuracy,
        "overall_macro_f1": overall_macro_f1,
        "mean_accuracy": mean_accuracy,
        "mean_macro_f1": mean_macro_f1,
        "y_true": all_true,
        "y_pred": all_pred,
        "classification_report": report,
    }


def nested_cv_conv_model(
    candidates,
    X,
    y,
    groups,
    *,
    outer_splits=N_SPLITS,
    inner_splits=4,
    random_state=RANDOM_STATE,
    device=None,
    show_plots=True,
    title="Conv NN — nested cross-validation",
):
    """Nested group-aware CV for selecting among candidate 2D Conv/CRNN architectures/hyperparams.

    Each entry in `candidates` is a dict with:
      - name: str
      - model_name: key in MODEL_REGISTRY (e.g. 'cnn_small', 'crnn_small')
    Optional keys: epochs, batch_size, lr, weight_decay, label_smoothing, arch_overrides.
    """
    if not candidates:
        raise ValueError("candidates must be a non-empty list of candidate model configs")

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    outer_cv = StratifiedGroupKFold(n_splits=outer_splits, shuffle=True, random_state=random_state)
    inner_cv = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=random_state)

    print(f"\nNested Conv CV ({outer_splits} outer x {inner_splits} inner) | {len(candidates)} candidates | device: {device}")
    print("Classes:", le.classes_)

    fold_results = []
    all_true, all_pred = [], []

    for outer_fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y_encoded, groups), start=1):
        print(f"\n========== OUTER FOLD {outer_fold}/{outer_splits} ==========")
        X_outer_train = X[train_idx]
        y_outer_train = y[train_idx]
        y_enc_outer_train = y_encoded[train_idx]
        groups_outer_train = groups[train_idx]

        inner_summary = []
        for cand_idx, cand in enumerate(candidates):
            inner_true, inner_pred = [], []
            epochs = cand.get("epochs", 15)
            for inner_fold, (in_tr, in_va) in enumerate(
                inner_cv.split(X_outer_train, y_enc_outer_train, groups_outer_train), start=1
            ):
                ft, fp, _, _ = _fit_and_predict_conv_fold(
                    cand["model_name"],
                    X_outer_train,
                    y_outer_train,
                    y_enc_outer_train,
                    groups_outer_train,
                    in_tr,
                    in_va,
                    le.classes_,
                    epochs=epochs,
                    batch_size=cand.get("batch_size", 32),
                    lr=cand.get("lr", 1e-3),
                    weight_decay=cand.get("weight_decay", 0.0),
                    label_smoothing=cand.get("label_smoothing", 0.0),
                    device=device,
                    print_every=epochs + 1,
                    seed=random_state + outer_fold * 1000 + cand_idx * 10 + inner_fold,
                    **(cand.get("arch_overrides") or {}),
                )
                inner_true.extend(ft)
                inner_pred.extend(fp)

            in_acc = float(metrics.accuracy_score(inner_true, inner_pred))
            in_f1 = float(metrics.f1_score(inner_true, inner_pred, average="macro", zero_division=0))
            inner_summary.append((cand, in_acc, in_f1))
            print(f"  [inner] {cand['name']}: accuracy={in_acc:.4f}, macro_f1={in_f1:.4f}")

        best_cand, best_in_acc, best_in_f1 = get_best_result(inner_summary)
        print(f"  -> Selected: {best_cand['name']} (inner acc={best_in_acc:.4f}, macro_f1={best_in_f1:.4f})")

        best_epochs = best_cand.get("epochs", 15)
        outer_true, outer_pred, history, _ = _fit_and_predict_conv_fold(
            best_cand["model_name"],
            X,
            y,
            y_encoded,
            groups,
            train_idx,
            test_idx,
            le.classes_,
            epochs=best_epochs,
            batch_size=best_cand.get("batch_size", 32),
            lr=best_cand.get("lr", 1e-3),
            weight_decay=best_cand.get("weight_decay", 0.0),
            label_smoothing=best_cand.get("label_smoothing", 0.0),
            device=device,
            print_every=max(1, best_epochs // 3),
            seed=random_state + outer_fold * 10000,
            **(best_cand.get("arch_overrides") or {}),
        )

        outer_acc = float(metrics.accuracy_score(outer_true, outer_pred))
        outer_f1 = float(metrics.f1_score(outer_true, outer_pred, average="macro", zero_division=0))
        print(f"  -> Outer fold {outer_fold}: accuracy={outer_acc:.4f}, macro_f1={outer_f1:.4f}")

        fold_results.append({
            "fold": outer_fold,
            "best_candidate": best_cand["name"],
            "inner_accuracy": best_in_acc,
            "inner_macro_f1": best_in_f1,
            "accuracy": outer_acc,
            "macro_f1": outer_f1,
            "history": history,
        })
        all_true.extend(outer_true)
        all_pred.extend(outer_pred)

        if show_plots:
            plot_training_history({
                "train_loss": history["train_loss"], "val_loss": history["val_loss"],
                "train_accuracy": history["train_acc"], "val_accuracy": history["val_acc"],
            }, fold=outer_fold)

    all_true, all_pred = np.array(all_true), np.array(all_pred)
    overall_accuracy = float(metrics.accuracy_score(all_true, all_pred))
    overall_macro_f1 = float(metrics.f1_score(all_true, all_pred, average="macro", zero_division=0))
    mean_accuracy = float(np.mean([r["accuracy"] for r in fold_results]))
    std_accuracy = float(np.std([r["accuracy"] for r in fold_results]))
    mean_macro_f1 = float(np.mean([r["macro_f1"] for r in fold_results]))
    std_macro_f1 = float(np.std([r["macro_f1"] for r in fold_results]))
    report = metrics.classification_report(
        all_true, all_pred, labels=le.classes_, output_dict=True, zero_division=0,
    )

    print("\n========== NESTED CV OVERALL RESULTS ==========")
    print("Selected per fold:", [r["best_candidate"] for r in fold_results])
    print(f"Overall work accuracy: {overall_accuracy:.4f} (fold mean: {mean_accuracy:.4f} ± {std_accuracy:.4f})")
    print(f"Overall work macro F1: {overall_macro_f1:.4f} (fold mean: {mean_macro_f1:.4f} ± {std_macro_f1:.4f})")
    print(metrics.classification_report(all_true, all_pred, labels=le.classes_, zero_division=0))

    if show_plots:
        metrics.ConfusionMatrixDisplay.from_predictions(all_true, all_pred, labels=le.classes_, normalize="true")
        plt.title(title)
        plt.tight_layout()
        plt.show()

    return {
        "classes": le.classes_,
        "fold_results": fold_results,
        "overall_accuracy": overall_accuracy,
        "overall_macro_f1": overall_macro_f1,
        "mean_accuracy": mean_accuracy,
        "std_accuracy": std_accuracy,
        "mean_macro_f1": mean_macro_f1,
        "std_macro_f1": std_macro_f1,
        "y_true": all_true,
        "y_pred": all_pred,
        "classification_report": report,
    }


def save_conv_model(
    model_name,
    X,
    y,
    groups,
    cv_results,
    epochs=20,
    batch_size=64,
    lr=1e-3,
    weight_decay=0.0,
    label_smoothing=0.0,
    random_state=42,
    device=None,
    save_name=None,
    **arch_overrides,
):
    """Refit one final conv model on a stratified group split (~85-90% train) and save weights,
    label encoder, config, metrics, and plots under output/{save_name or model_name}_{hash}/."""
    _set_seed(random_state)
    builder, default_config = MODEL_REGISTRY[model_name]
    in_channels = X.shape[1] if X.ndim == 4 else 1
    config = {"in_channels": in_channels, **default_config, **arch_overrides}
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Stratified group holdout guarantees rare composers appear in validation
    work_classes = {}
    for comp, wid in zip(y, groups):
        work_classes[wid] = comp
    min_works = min(Counter(work_classes.values()).values())
    val_splits = max(2, min(8, min_works))
    sgkf = StratifiedGroupKFold(n_splits=val_splits, shuffle=True, random_state=random_state)
    train_idx, val_idx = next(sgkf.split(X, y_encoded, groups))

    sample_weights = make_sample_weights(y[train_idx], groups[train_idx])
    generator = torch.Generator()
    generator.manual_seed(random_state)
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(sample_weights), replacement=True, generator=generator
    )

    train_ds = SpectrogramDataset(X[train_idx], y_encoded[train_idx], augment=True)
    val_ds = SpectrogramDataset(X[val_idx], y_encoded[val_idx], augment=False)

    drop_last = len(train_ds) > batch_size and (len(train_ds) % batch_size == 1)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, drop_last=drop_last)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = builder(n_classes=len(le.classes_), **config)
    model, history = _train_conv_model(
        model,
        train_loader,
        val_loader,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        label_smoothing=label_smoothing,
        device=device,
    )

    run_key = {
        "model_name": model_name, **config, "epochs": epochs, "batch_size": batch_size,
        "lr": lr, "weight_decay": weight_decay, "label_smoothing": label_smoothing,
        "n_splits": len(cv_results["fold_results"]),
        "n_samples": int(len(X)),
    }
    run_hash = hashlib.sha1(json.dumps(run_key, sort_keys=True, default=str).encode()).hexdigest()[:8]
    run_dir = OUTPUT_DIR / f"{save_name or model_name}_{run_hash}"
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)

    with open(run_dir / "config.json", "w") as f:
        json.dump(run_key, f, indent=2, default=str)

    metrics_out = {
        "accuracy": cv_results.get("overall_accuracy", cv_results["mean_accuracy"]),
        "macro_f1": cv_results.get("overall_macro_f1", cv_results["mean_macro_f1"]),
        "mean_fold_accuracy": cv_results["mean_accuracy"],
        "mean_fold_macro_f1": cv_results["mean_macro_f1"],
        "classification_report": cv_results["classification_report"],
        "fold_results": [
            {
                "fold": r["fold"],
                "best_candidate": r.get("best_candidate"),
                "accuracy": r["accuracy"],
                "macro_f1": r["macro_f1"],
            }
            for r in cv_results["fold_results"]
        ],
    }
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2, default=str)

    torch.save(model.state_dict(), run_dir / "model.pt")
    joblib.dump(le, run_dir / "label_encoder.joblib")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("Loss")
    ax[0].legend()
    ax[1].plot(history["train_acc"], label="train")
    ax[1].plot(history["val_acc"], label="val")
    ax[1].set_title("Segment-level accuracy")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(run_dir / "plots" / "loss_curve.png")
    plt.close(fig)

    fig2 = plt.figure(figsize=(6, 5))
    metrics.ConfusionMatrixDisplay.from_predictions(
        cv_results["y_true"], cv_results["y_pred"], labels=cv_results["classes"],
        normalize="true", ax=fig2.gca(),
    )
    fig2.tight_layout()
    fig2.savefig(run_dir / "plots" / "confusion_matrix.png")
    plt.close(fig2)

    print(f"saved to {run_dir}  accuracy={metrics_out['accuracy']:.4f}  macro_f1={metrics_out['macro_f1']:.4f}")
    return str(run_dir)


def run_conv_experiment(
    model_name,
    X,
    y,
    groups,
    n_splits=5,
    epochs=20,
    batch_size=64,
    lr=1e-3,
    weight_decay=0.0,
    label_smoothing=0.0,
    random_state=42,
    device=None,
    save_model=True,
    **arch_overrides,
):
    """Runs cross_validate_conv_model for a single fixed conv architecture, then optionally saves."""
    cv_results = cross_validate_conv_model(
        model_name,
        X,
        y,
        groups,
        n_splits=n_splits,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        label_smoothing=label_smoothing,
        random_state=random_state,
        device=device,
        **arch_overrides,
    )

    run_dir = None
    if save_model:
        run_dir = save_conv_model(
            model_name,
            X,
            y,
            groups,
            cv_results,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            label_smoothing=label_smoothing,
            random_state=random_state,
            device=device,
            **arch_overrides,
        )

    return cv_results, run_dir


def run_nested_conv_experiment(
    experiment_name,
    candidates,
    X,
    y,
    groups,
    *,
    outer_splits=N_SPLITS,
    inner_splits=4,
    random_state=RANDOM_STATE,
    device=None,
    show_plots=True,
    save_model=True,
):
    """Full nested-CV pipeline for candidate 2D Conv/CRNN models."""
    cv_results = nested_cv_conv_model(
        candidates,
        X,
        y,
        groups,
        outer_splits=outer_splits,
        inner_splits=inner_splits,
        random_state=random_state,
        device=device,
        show_plots=show_plots,
        title=f"{experiment_name} — {outer_splits}×{inner_splits} nested CV",
    )

    run_dir = None
    if save_model:
        counts = Counter(r["best_candidate"] for r in cv_results["fold_results"])
        winner_name = counts.most_common(1)[0][0]
        winner = next(c for c in candidates if c["name"] == winner_name)
        print(f"\nFinal refit candidate (most selected across outer folds): {winner_name}")
        run_dir = save_conv_model(
            winner["model_name"],
            X,
            y,
            groups,
            cv_results,
            epochs=winner.get("epochs", 15),
            batch_size=winner.get("batch_size", 32),
            lr=winner.get("lr", 1e-3),
            weight_decay=winner.get("weight_decay", 0.0),
            label_smoothing=winner.get("label_smoothing", 0.0),
            random_state=random_state,
            device=device,
            save_name=experiment_name,
            **(winner.get("arch_overrides") or {}),
        )

    return cv_results, run_dir
