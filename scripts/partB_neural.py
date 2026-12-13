import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train = train["cancelled"].to_numpy()
y_test = test["cancelled"].to_numpy()
COST_FN, COST_FP = 120, 15
report = ["# Part B, Stage 3: neural-network challenger", ""]


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def cost_per_1000(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    fn = int(((pred == 0) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    return (COST_FN * fn + COST_FP * fp) / len(y_true) * 1000


# The same fitted preprocessing as Stage 2 (build_features + imputation + scaling + encoding)
stage2 = joblib.load("models/cancel_pipeline.joblib")
preprocess = stage2[:-1]
X_all = np.asarray(preprocess.transform(train), dtype=np.float32)     # dense arrays
X_test = np.asarray(preprocess.transform(test), dtype=np.float32)
n_features = X_all.shape[1]

# 20 percent of the training set held out for validation (stratified, seed 42)
idx_tr, idx_val = train_test_split(np.arange(len(train)), test_size=0.2,
                                   stratify=y_train, random_state=SEED)
X_tr, y_tr = X_all[idx_tr], y_train[idx_tr]
X_val, y_val = X_all[idx_val], y_train[idx_val]
print(f"Features: {n_features}; train {len(X_tr)}, validation {len(X_val)}, test {len(X_test)}")


class CancelNet(nn.Module):
    """Two hidden layers (64, 32): Linear, BatchNorm, ReLU; one output logit."""

    def __init__(self, n_in):
        super().__init__()
        self.fc1 = nn.Linear(n_in, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)          # no batch norm and no ReLU after the output layer
        self.act = nn.ReLU()
        for layer in (self.fc1, self.fc2, self.out):      # He (Kaiming) initialisation
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)        # raw logits


model = CancelNet(n_features)
formula_linear = (n_features * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
formula_bn = 2 * 64 + 2 * 32                 # scale and shift of each batch-norm layer
formula_total = formula_linear + formula_bn
library_total = sum(p.numel() for p in model.parameters())
print(f"Parameter count by formula: {formula_linear} (linear) + {formula_bn} (batch norm) = "
      f"{formula_total}; by sum(p.numel()): {library_total}")
assert formula_total == library_total, "parameter counts differ"

pos_weight = torch.tensor((y_tr == 0).sum() / (y_tr == 1).sum(), dtype=torch.float32)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
                    batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(SEED))
Xv_t = torch.from_numpy(X_val)


def predict_logits(net, X):
    net.eval()
    with torch.no_grad():                      # evaluation without gradient tracking
        return net(X).numpy()


MAX_EPOCHS, PATIENCE = 60, 8
best_auc, best_epoch, bad_epochs, stopped_at = -1.0, 0, 0, None
history = []
os.makedirs("models", exist_ok=True)
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    running = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()                  # 1. zero the gradients
        logits = model(xb)                     # 2. forward pass
        loss = criterion(logits, yb)           # 3. loss
        loss.backward()                        # 4. backward pass
        optimizer.step()                       # 5. optimiser step
        running += loss.item() * len(xb)
    train_loss = running / len(X_tr)

    val_prob = 1 / (1 + np.exp(-predict_logits(model, Xv_t)))
    val_auc = float(average_precision_score(y_val, val_prob))
    lr_used = optimizer.param_groups[0]["lr"]  # learning rate used for this epoch
    history.append((epoch, train_loss, val_auc, lr_used))
    scheduler.step(val_auc)

    if val_auc > best_auc + 1e-6:
        best_auc, best_epoch, bad_epochs = val_auc, epoch, 0
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            stopped_at = epoch
            break
print(f"Best validation PR-AUC {best_auc:.4f} at epoch {best_epoch}; "
      f"{'early stopping triggered at epoch ' + str(stopped_at) if stopped_at else 'ran to the 60-epoch cap'}")

# Reload the best weights into a FRESH model and check that the logits match
fresh = CancelNet(n_features)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
model.load_state_dict(torch.load("models/cancel_mlp.pt"))
max_diff = float(np.abs(predict_logits(model, Xv_t) - predict_logits(fresh, Xv_t)).max())
assert max_diff < 1e-6, "reloaded weights give different logits"
print(f"Checkpoint reload check passed (largest logit difference {max_diff:.2e})")

# Network threshold: by cost on VALIDATION predictions (never on the test set)
val_prob = 1 / (1 + np.exp(-predict_logits(model, Xv_t)))
grid = np.round(np.arange(0.05, 0.95 + 1e-9, 0.01), 2)
nn_threshold = float(min(grid, key=lambda t: cost_per_1000(y_val, val_prob, t)))
test_prob_nn = 1 / (1 + np.exp(-predict_logits(model, torch.from_numpy(X_test))))

with open("models/cancel_threshold.json", encoding="utf-8") as fh:
    s2 = json.load(fh)
s2_threshold = float(s2["threshold"])
test_prob_s2 = stage2.predict_proba(test)[:, 1]


def summarise(name, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, pred).ravel())
    return {"name": name, "threshold": threshold,
            "pr_auc": float(average_precision_score(y_test, proba)),
            "recall": tp / (tp + fn), "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "cost": cost_per_1000(y_test, proba, threshold)}


s2_row = summarise(f"Stage 2: {s2['model']}", test_prob_s2, s2_threshold)
nn_row = summarise("Stage 3: neural network", test_prob_nn, nn_threshold)
for r in (s2_row, nn_row):
    print(f"{r['name']}: threshold {r['threshold']:.2f}, PR-AUC {r['pr_auc']:.3f}, "
          f"recall {r['recall']:.3f}, precision {r['precision']:.3f}, cost INR {r['cost']:.0f} per 1,000")

# Recommendation (at most 150 words), driven by the numbers
cost_gap = (nn_row["cost"] - s2_row["cost"]) / s2_row["cost"]
auc_gap = nn_row["pr_auc"] - s2_row["pr_auc"]
if nn_row["cost"] < s2_row["cost"] * 0.95 and auc_gap > 0.02:
    verdict = (f"Serve the neural network: it lowers cost by {-cost_gap:.0%} and ranks risk better "
               f"(PR-AUC {nn_row['pr_auc']:.3f} against {s2_row['pr_auc']:.3f}). The price is that it is a "
               "black box and needs PyTorch in production, so confirm the gain on fresh data first.")
else:
    verdict = (f"Serve the Stage 2 logistic regression. The network (PR-AUC {nn_row['pr_auc']:.3f}, "
               f"INR {nn_row['cost']:.0f} per 1,000 orders) does not beat the simpler model "
               f"({s2_row['pr_auc']:.3f}, INR {s2_row['cost']:.0f}). The linear model is fully interpretable "
               "(each coefficient and SHAP explanation can be shown to operations), cheap to run, and needs "
               "no PyTorch dependency, which lowers operating cost and risk. Accuracy does not justify "
               "the network's extra complexity.")
assert len(verdict.split()) <= 150, "recommendation is longer than 150 words"
print(f"Recommendation ({len(verdict.split())} words): {verdict}")

report += [
    "## Architecture", "",
    f"Input layer: {n_features} preprocessed features (the same fitted preprocessing as Stage 2, converted to "
    "dense float arrays). Hidden layers of 64 and 32 units, each: Linear, then BatchNorm1d, then ReLU "
    "(batch normalisation **before** the activation). Output: one Linear unit giving a logit, with no "
    "batch normalisation and no ReLU after it. All linear layers use He (Kaiming) normal initialisation "
    "with zero biases.", "", "```", str(model), "```", "",
    "**Parameter count, two ways**", "",
    f"- By formula: linear layers ({n_features} x 64 + 64) + (64 x 32 + 32) + (32 x 1 + 1) = {formula_linear}; "
    f"batch-norm scale and shift 2 x 64 + 2 x 32 = {formula_bn}; total **{formula_total}**.",
    f"- By `sum(p.numel() for p in model.parameters())`: **{library_total}**.",
    "- The two counts are equal (asserted). Batch-norm running means and variances are buffers, not "
    "trainable parameters, so they are not counted.", "",
    "## Training set-up", "",
    f"BCE-with-logits loss with the positive class weighted by {float(pos_weight):.2f} (negatives per positive "
    "in the training part), Adam (learning rate 0.001), mini-batches of 256 with shuffling, "
    "`ReduceLROnPlateau` on validation PR-AUC (halve after 3 epochs without improvement), early stopping "
    "on validation PR-AUC with patience 8 and a cap of 60 epochs. Validation set: 20 percent of the training "
    "set, stratified, seed 42. Each batch performs the five steps in order: zero gradients, forward, loss, "
    "backward, optimiser step. Evaluation runs under `torch.no_grad()` in `eval()` mode.", "",
    "## Epoch table", "",
] + table([[e, f"{l:.4f}", f"{a:.4f}", f"{lr:.6f}"] for e, l, a, lr in history],
          ["Epoch", "Training loss", "Validation PR-AUC", "Learning rate"]) + [
    "",
    (f"Early stopping triggered at epoch {stopped_at}: the best validation PR-AUC ({best_auc:.4f}) was reached at "
     f"epoch {best_epoch} and did not improve for {PATIENCE} epochs, so training stopped and the weights from "
     f"epoch {best_epoch} were kept.") if stopped_at else
    f"Training ran to the 60-epoch cap; best validation PR-AUC {best_auc:.4f} at epoch {best_epoch}.",
    "",
    "The learning-rate column shows the scheduler halving the rate whenever validation PR-AUC stalled.", "",
    f"Best weights were saved with `torch.save(model.state_dict(), \"models/cancel_mlp.pt\")` and reloaded into a "
    f"freshly constructed model; the validation logits match to {max_diff:.2e} (asserted below 1e-6).", "",
    "## Comparison on the test set", "",
    f"Thresholds: the Stage 2 model uses its saved cost-optimal threshold ({s2_threshold:.2f}, chosen on training "
    f"out-of-fold predictions); the network's threshold ({nn_threshold:.2f}) was chosen by the same cost rule on its "
    "validation predictions. Neither was chosen on the test set. (The validation set also steered early stopping, "
    "so the network's threshold is slightly optimistic and, with about 125 validation cancellations, noisy.)", "",
] + table([[r["name"], f"{r['threshold']:.2f}", f"{r['pr_auc']:.3f}", f"{r['recall']:.3f}",
            f"{r['precision']:.3f}", f"{r['cost']:.0f}"] for r in (s2_row, nn_row)],
          ["Model", "Threshold", "PR-AUC", "Recall", "Precision", "Cost (INR per 1,000 orders)"]) + [
    "", "## Recommendation", "", verdict, "",
]

os.makedirs("reports", exist_ok=True)
with open("reports/partB_neural_challenger.md", "w", encoding="utf-8") as fh:
    fh.write("\n".join(report) + "\n")
print("Wrote reports/partB_neural_challenger.md")
