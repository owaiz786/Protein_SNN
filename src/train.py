import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, accuracy_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    WINDOW_SIZE,
    BATCH_SIZE,
    EPOCHS,
    LR,
    WEIGHT_DECAY,
    GRAD_CLIP_NORM,
    LR_SCHEDULER_PATIENCE,
    LR_SCHEDULER_FACTOR,
    EARLY_STOP_PATIENCE,
    DEVICE,
    SEED,
    FEATURE_DIM,
    LABEL_MAP,
    LABEL_NAMES,
    USE_AMP
)

from dataset import (
    load_protein_csv,
    protein_group_split,
    ProteinWindowDataset
)

from model import SNN, EnsembleSNN


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for x, y in loader:
            # DataLoader gives shape (batch, time, features)
            # Norse expects (time, batch, features)
            x = x.transpose(0, 1).to(DEVICE)
            y = y.to(DEVICE)

            logits = model(x)
            loss = criterion(logits, y)

            total_loss += loss.item() * y.size(0)

            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            all_labels.extend(y.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

    n = len(all_labels)
    avg_loss = total_loss / max(n, 1)
    acc = accuracy_score(all_labels, all_preds) if n > 0 else 0.0

    return avg_loss, acc, all_labels, all_preds, all_probs


class EarlyStopping:
    """Enhanced early stopping with patience and delta threshold."""
    
    def __init__(self, patience=10, delta=1e-4, verbose=True):
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, val_score, model, path):
        if self.best_score is None:
            self.best_score = val_score
            self.save_checkpoint(model, path)
            return False
            
        if val_score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
            return True
        else:
            self.best_score = val_score
            self.save_checkpoint(model, path)
            self.counter = 0
            return True
            
    def save_checkpoint(self, model, path):
        if self.verbose:
            print(f"Validation score improved. Saving model to {path}")
        torch.save(model.state_dict(), path)


def main():
    parser = argparse.ArgumentParser(
        description="Train an SNN for protein secondary structure prediction"
    )

    parser.add_argument("--csv", required=True, help="Path to CSV dataset")
    parser.add_argument("--seq-col", default=None, help="Sequence column name")
    parser.add_argument("--ss-col", default=None, help="Secondary structure column name")

    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-proteins", type=int, default=None)
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--ensemble", action="store_true", help="Use ensemble of models")

    args = parser.parse_args()

    set_seed(SEED)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sequences, structures = load_protein_csv(
        path=args.csv,
        seq_col=args.seq_col,
        ss_col=args.ss_col,
        max_proteins=args.max_proteins
    )

    train_idx, val_idx, test_idx = protein_group_split(
        sequences,
        seed=SEED
    )

    train_ds = ProteinWindowDataset(
        sequences=sequences,
        structures=structures,
        protein_indices=train_idx,
        window_size=WINDOW_SIZE,
        stride=args.stride
    )

    val_ds = ProteinWindowDataset(
        sequences=sequences,
        structures=structures,
        protein_indices=val_idx,
        window_size=WINDOW_SIZE,
        stride=args.stride
    )

    # Use stride=1 for final testing to evaluate all residues.
    test_ds = ProteinWindowDataset(
        sequences=sequences,
        structures=structures,
        protein_indices=test_idx,
        window_size=WINDOW_SIZE,
        stride=1
    )

    print(f"Proteins: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    print(f"Residue windows: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    # Class-weighted loss with smoothing
    train_labels = [
        LABEL_MAP[structures[p][center]]
        for p, center in train_ds.samples
    ]

    counts = np.bincount(train_labels, minlength=len(LABEL_NAMES)).astype(np.float64)
    # Add label smoothing to prevent extreme weights
    counts = counts + 1.0
    weights = counts.sum() / (len(counts) * counts + 1e-6)
    # Normalize weights
    weights = weights / weights.sum() * len(weights)

    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32).to(DEVICE),
        label_smoothing=0.1  # Add label smoothing for regularization
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True if DEVICE != "cpu" else False
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True if DEVICE != "cpu" else False
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True if DEVICE != "cpu" else False
    )

    # Create model
    if args.ensemble:
        model = EnsembleSNN(input_dim=FEATURE_DIM).to(DEVICE)
        model_name = "ensemble_snn_protein_ss"
    else:
        model = SNN(input_dim=FEATURE_DIM).to(DEVICE)
        model_name = "best_snn_protein_ss"

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999)
    )

    # Cosine annealing scheduler with warm restarts
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
        eta_min=1e-6
    )

    # Mixed precision training - FIXED DEPRECATION WARNING
    # Check if CUDA is available and AMP is enabled
    use_amp = USE_AMP and DEVICE != "cpu" and torch.cuda.is_available()
    
    # Use the new torch.amp API
    if use_amp:
        scaler = torch.amp.GradScaler('cuda')
        print("Mixed precision training enabled (CUDA)")
    else:
        scaler = None
        if USE_AMP and DEVICE == "cpu":
            print("Warning: AMP requested but CPU selected. AMP requires CUDA. Disabling AMP.")
        elif USE_AMP and not torch.cuda.is_available():
            print("Warning: AMP requested but CUDA not available. Disabling AMP.")

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": []
    }

    early_stopping = EarlyStopping(patience=EARLY_STOP_PATIENCE, delta=1e-4)

    for epoch in range(1, args.epochs + 1):
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            # Convert from (batch, time, features) to (time, batch, features)
            x = x.transpose(0, 1).to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()

            # Use the new torch.amp API for autocast
            if use_amp:
                with torch.amp.autocast('cuda'):
                    logits = model(x)
                    loss = criterion(logits, y)
            else:
                logits = model(x)
                loss = criterion(logits, y)

            if use_amp and scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                optimizer.step()

            running_loss += loss.item() * y.size(0)

            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"lr={current_lr:.2e}"
        )

        # Step scheduler
        scheduler.step()

        # Early stopping check
        if early_stopping(val_acc, model, out_dir / f"{model_name}.pt"):
            if early_stopping.early_stop:
                print(f"Early stopping triggered at epoch {epoch}")
                break

    # Load best model
    best_path = out_dir / f"{model_name}.pt"
    if best_path.exists():
        if args.ensemble:
            for model_i, model_file in enumerate(best_path):
                model.models[model_i].load_state_dict(
                    torch.load(model_file, map_location=DEVICE, weights_only=True)
                )
        else:
            model.load_state_dict(
                torch.load(best_path, map_location=DEVICE, weights_only=True)
            )

    # Final evaluation
    test_loss, test_acc, y_true, y_pred, y_probs = evaluate(
        model,
        test_loader,
        criterion
    )

    print("\n" + "="*50)
    print("TEST RESULTS")
    print("="*50)
    print(f"test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")
    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=LABEL_NAMES,
            digits=4,
            zero_division=0
        )
    )

    # Save predictions for analysis
    np.savez(
        out_dir / "test_predictions.npz",
        y_true=np.array(y_true),
        y_pred=np.array(y_pred),
        y_probs=np.array(y_probs)
    )

    # Plotting
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))

    axs[0, 0].plot(history["train_loss"], label="train")
    axs[0, 0].plot(history["val_loss"], label="val")
    axs[0, 0].set_title("Loss")
    axs[0, 0].set_xlabel("Epoch")
    axs[0, 0].legend()
    axs[0, 0].grid(True, alpha=0.3)

    axs[0, 1].plot(history["train_acc"], label="train")
    axs[0, 1].plot(history["val_acc"], label="val")
    axs[0, 1].set_title("Accuracy")
    axs[0, 1].set_xlabel("Epoch")
    axs[0, 1].legend()
    axs[0, 1].grid(True, alpha=0.3)

    axs[1, 0].plot(history["lr"])
    axs[1, 0].set_title("Learning Rate")
    axs[1, 0].set_xlabel("Epoch")
    axs[1, 0].set_yscale("log")
    axs[1, 0].grid(True, alpha=0.3)

    # Per-class accuracy
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    axs[1, 1].bar(LABEL_NAMES, per_class_acc)
    axs[1, 1].set_title("Per-Class Accuracy")
    axs[1, 1].set_ylabel("Accuracy")
    axs[1, 1].set_ylim([0, 1])
    axs[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close()

    print(f"\nSaved model and training curves to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()