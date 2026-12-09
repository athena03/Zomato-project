import os
import numpy as np
import pandas as pd

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train = train["delivery_time_min"]
y_test = test["delivery_time_min"]

# ---- Task 1: problem framing and the baseline ----
# Baseline: predict the training-set mean delivery time for every order.
baseline_pred = y_train.mean()
baseline_rmse = float(np.sqrt(((y_test - baseline_pred) ** 2).mean()))
target_rmse = 0.70 * baseline_rmse          # the model must cut RMSE by at least 30 percent

print(f"Training mean delivery time: {baseline_pred:.2f} min")
print(f"Baseline test RMSE: {baseline_rmse:.2f} min")
print(f"Success criterion: final test RMSE <= {target_rmse:.2f} min (at least 30% lower)")

os.makedirs("reports", exist_ok=True)
lines = [
    "# Part B, Stage 1: delivery-time (ETA) model",
    "",
    "## Problem framing",
    "",
    "- **Business brief:** show customers a delivery time they can trust.",
    "- **Target:** `delivery_time_min`, the minutes from order to delivery.",
    "- **Problem type:** supervised regression (predict a number).",
    "- **Success metric:** RMSE (root mean squared error), measured in minutes. "
    "It is the typical size of a prediction error and punishes big misses more than small ones.",
    f"- **Baseline:** predict the training-set mean ({baseline_pred:.2f} min) for every order. "
    f"Its test RMSE is **{baseline_rmse:.2f} min** (a reporting figure; nothing is chosen with it).",
    f"- **Success criterion:** the final model must reduce test RMSE by at least 30 percent, "
    f"that is to **{target_rmse:.2f} min or lower**.",
]
with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("Wrote reports/partB_eta_model.md")
