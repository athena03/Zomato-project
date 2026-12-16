"""Monitoring: structured prediction logs, a counter, a gauge and a latency distribution."""
import json
import os
import threading
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = "logs/predictions.jsonl"
# The ONLY fields a log line may contain. No request body, no identifier, no key.
LOG_FIELDS = ("timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms")


class Monitor:
    """Thread-safe monitor. One instance lives for the lifetime of the API process."""

    def __init__(self, log_path=LOG_PATH, window=100, max_latencies=10000):
        self.log_path = log_path
        self.lock = threading.Lock()
        self.total_predictions = 0                  # counter: every successful prediction
        self.total_errors = 0                       # counter: every failed request (422 and 5xx)
        self.recent_flags = deque(maxlen=window)    # gauge source: last 100 cancel-risk flags
        self.latencies = deque(maxlen=max_latencies)  # latency distribution (milliseconds)

    def reset(self, delete_log=False):
        with self.lock:
            self.total_predictions = self.total_errors = 0
            self.recent_flags.clear()
            self.latencies.clear()
        if delete_log and os.path.exists(self.log_path):
            os.remove(self.log_path)

    def record_prediction(self, endpoint, model_version, prediction, confidence, latency_ms, flag=None):
        """Update the metrics and append exactly one JSON line to the prediction log."""
        line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "model_version": model_version, "endpoint": endpoint,
                "prediction": prediction, "confidence": confidence, "latency_ms": round(float(latency_ms), 3)}
        assert tuple(line) == LOG_FIELDS, "a log line must contain exactly the approved fields"
        with self.lock:
            self.total_predictions += 1
            self.latencies.append(float(latency_ms))
            if flag is not None:
                self.recent_flags.append(int(flag))
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(line) + "\n")

    def record_error(self):
        with self.lock:
            self.total_errors += 1

    def flagged_share(self):
        """Gauge: share of the last 100 cancel-risk predictions that were flagged (None before the first one)."""
        with self.lock:
            return float(np.mean(self.recent_flags)) if self.recent_flags else None

    def latency_percentiles(self):
        with self.lock:
            values = list(self.latencies)
        if not values:
            return {"p50_ms": None, "p95_ms": None, "p99_ms": None, "count": 0}
        p50, p95, p99 = np.percentile(values, [50, 95, 99])
        return {"p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99), "count": len(values)}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100": self.flagged_share(), "latency": self.latency_percentiles()}
