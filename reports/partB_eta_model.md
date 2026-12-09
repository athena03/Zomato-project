# Part B, Stage 1: delivery-time (ETA) model

## Problem framing

- **Business brief:** show customers a delivery time they can trust.
- **Target:** `delivery_time_min`, the minutes from order to delivery.
- **Problem type:** supervised regression (predict a number).
- **Success metric:** RMSE (root mean squared error), measured in minutes. It is the typical size of a prediction error and punishes big misses more than small ones.
- **Baseline:** predict the training-set mean (53.92 min) for every order. Its test RMSE is **14.75 min** (a reporting figure; nothing is chosen with it).
- **Success criterion:** the final model must reduce test RMSE by at least 30 percent, that is to **10.32 min or lower**.
