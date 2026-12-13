# Part B, Stage 3: neural-network challenger

## Architecture

Input layer: 30 preprocessed features (the same fitted preprocessing as Stage 2, converted to dense float arrays). Hidden layers of 64 and 32 units, each: Linear, then BatchNorm1d, then ReLU (batch normalisation **before** the activation). Output: one Linear unit giving a logit, with no batch normalisation and no ReLU after it. All linear layers use He (Kaiming) normal initialisation with zero biases.

```
CancelNet(
  (fc1): Linear(in_features=30, out_features=64, bias=True)
  (bn1): BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (fc2): Linear(in_features=64, out_features=32, bias=True)
  (bn2): BatchNorm1d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (out): Linear(in_features=32, out_features=1, bias=True)
  (act): ReLU()
)
```

**Parameter count, two ways**

- By formula: linear layers (30 x 64 + 64) + (64 x 32 + 32) + (32 x 1 + 1) = 4097; batch-norm scale and shift 2 x 64 + 2 x 32 = 192; total **4289**.
- By `sum(p.numel() for p in model.parameters())`: **4289**.
- The two counts are equal (asserted). Batch-norm running means and variances are buffers, not trainable parameters, so they are not counted.

## Training set-up

BCE-with-logits loss with the positive class weighted by 14.28 (negatives per positive in the training part), Adam (learning rate 0.001), mini-batches of 256 with shuffling, `ReduceLROnPlateau` on validation PR-AUC (halve after 3 epochs without improvement), early stopping on validation PR-AUC with patience 8 and a cap of 60 epochs. Validation set: 20 percent of the training set, stratified, seed 42. Each batch performs the five steps in order: zero gradients, forward, loss, backward, optimiser step. Evaluation runs under `torch.no_grad()` in `eval()` mode.

## Epoch table

| Epoch | Training loss | Validation PR-AUC | Learning rate |
| --- | --- | --- | --- |
| 1 | 1.3764 | 0.1225 | 0.001000 |
| 2 | 1.1920 | 0.2279 | 0.001000 |
| 3 | 1.1139 | 0.2646 | 0.001000 |
| 4 | 1.0728 | 0.2841 | 0.001000 |
| 5 | 1.0463 | 0.2872 | 0.001000 |
| 6 | 1.0209 | 0.2963 | 0.001000 |
| 7 | 1.0056 | 0.3014 | 0.001000 |
| 8 | 0.9898 | 0.3002 | 0.001000 |
| 9 | 0.9760 | 0.3005 | 0.001000 |
| 10 | 0.9612 | 0.3017 | 0.001000 |
| 11 | 0.9555 | 0.3027 | 0.001000 |
| 12 | 0.9426 | 0.2997 | 0.001000 |
| 13 | 0.9290 | 0.3017 | 0.001000 |
| 14 | 0.9188 | 0.3095 | 0.001000 |
| 15 | 0.9094 | 0.3150 | 0.001000 |
| 16 | 0.8988 | 0.3107 | 0.001000 |
| 17 | 0.8882 | 0.3101 | 0.001000 |
| 18 | 0.8771 | 0.3130 | 0.001000 |
| 19 | 0.8678 | 0.3166 | 0.001000 |
| 20 | 0.8562 | 0.3110 | 0.001000 |
| 21 | 0.8453 | 0.3022 | 0.001000 |
| 22 | 0.8404 | 0.3096 | 0.001000 |
| 23 | 0.8251 | 0.3218 | 0.001000 |
| 24 | 0.8109 | 0.3138 | 0.001000 |
| 25 | 0.8059 | 0.3080 | 0.001000 |
| 26 | 0.7898 | 0.3186 | 0.001000 |
| 27 | 0.7764 | 0.3116 | 0.001000 |
| 28 | 0.7613 | 0.3155 | 0.000500 |
| 29 | 0.7478 | 0.3211 | 0.000500 |
| 30 | 0.7438 | 0.3222 | 0.000500 |
| 31 | 0.7416 | 0.3212 | 0.000500 |
| 32 | 0.7336 | 0.3185 | 0.000500 |
| 33 | 0.7225 | 0.3201 | 0.000500 |
| 34 | 0.7218 | 0.3225 | 0.000500 |
| 35 | 0.7137 | 0.3232 | 0.000500 |
| 36 | 0.7032 | 0.3200 | 0.000500 |
| 37 | 0.7036 | 0.3182 | 0.000500 |
| 38 | 0.6944 | 0.3202 | 0.000500 |
| 39 | 0.6853 | 0.3237 | 0.000500 |
| 40 | 0.6750 | 0.3201 | 0.000500 |
| 41 | 0.6804 | 0.3229 | 0.000500 |
| 42 | 0.6721 | 0.3299 | 0.000500 |
| 43 | 0.6558 | 0.3230 | 0.000500 |
| 44 | 0.6498 | 0.3201 | 0.000500 |
| 45 | 0.6455 | 0.3257 | 0.000500 |
| 46 | 0.6400 | 0.3276 | 0.000500 |
| 47 | 0.6253 | 0.3274 | 0.000250 |
| 48 | 0.6240 | 0.3239 | 0.000250 |
| 49 | 0.6185 | 0.3217 | 0.000250 |
| 50 | 0.6199 | 0.3229 | 0.000250 |

Early stopping triggered at epoch 50: the best validation PR-AUC (0.3299) was reached at epoch 42 and did not improve for 8 epochs, so training stopped and the weights from epoch 42 were kept.

The learning-rate column shows the scheduler halving the rate whenever validation PR-AUC stalled.

Best weights were saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")` and reloaded into a freshly constructed model; the validation logits match to 0.00e+00 (asserted below 1e-6).

## Comparison on the test set

Thresholds: the Stage 2 model uses its saved cost-optimal threshold (0.13, chosen on training out-of-fold predictions); the network's threshold (0.67) was chosen by the same cost rule on its validation predictions. Neither was chosen on the test set. (The validation set also steered early stopping, so the network's threshold is slightly optimistic and, with about 125 validation cancellations, noisy.)

| Model | Threshold | PR-AUC | Recall | Precision | Cost (INR per 1,000 orders) |
| --- | --- | --- | --- | --- | --- |
| Stage 2: (a) Logistic regression, default | 0.13 | 0.339 | 0.516 | 0.248 | 5349 |
| Stage 3: neural network | 0.67 | 0.263 | 0.433 | 0.211 | 6058 |

## Recommendation

Serve the Stage 2 logistic regression. The network (PR-AUC 0.263, INR 6058 per 1,000 orders) does not beat the simpler model (0.339, INR 5349). The linear model is fully interpretable (each coefficient and SHAP explanation can be shown to operations), cheap to run, and needs no PyTorch dependency, which lowers operating cost and risk. Accuracy does not justify the network's extra complexity.

