#!/usr/bin/env python3
"""
CNN-LSTM Binary Activity Classifier — Praying vs Non-Praying
=============================================================
Built for the actual sensor-file format:
    Filename  : {user_id}_{sensor}_{YYYY-MM-DD}_{HH-MM-SS}.txt
                e.g.  falah_acc_2026-03-07_19-19-44.txt
    Content   : no header, 4 comma-separated columns
                  datetime_timestamp , x , y , z
                e.g.  2026-03-07 19:19:45.120,992,68,184

Required directory layout:
    data/
      Praying/
          falah_acc_2026-03-07_19-19-44.txt
          falah_gyro_2026-03-07_19-19-44.txt
          ...
      Walking/
          falah_acc_2026-03-07_20-05-00.txt
          falah_gyro_2026-03-07_20-05-00.txt
          ...
      <any other activity folders>/

The parent folder name IS the activity label.
Files in the same folder that share the same (user_id, session_datetime)
are treated as simultaneous multi-sensor recordings and synchronized together.

Architecture:
    Conv1D(64,k=3,relu) → Conv1D(64,k=3,relu) → Dropout(0.5) → MaxPool1D(2)
    → Flatten → Reshape(1,·) → LSTM(100) → Dropout(0.5)
    → Dense(100,relu) → Dense(2,sigmoid)

Training:
    Stratified 5-fold CV | batch=128 | EarlyStopping(loss, patience=8, max=150)

Usage:
    python cnn_lstm_prayer.py                     # uses ./data/
    python cnn_lstm_prayer.py --data_dir /path/   # custom root
    python cnn_lstm_prayer.py --demo              # generate demo data then run
"""

import os
import re
import glob
import argparse
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from collections import defaultdict
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, roc_auc_score,
)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, LSTM, Dense,
    Dropout, Flatten, Reshape,
)
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")


# ══════════════════════════════════════════════════════════════════
# GLOBAL CONFIGURATION
# ══════════════════════════════════════════════════════════════════
CFG = {
    # ── Windowing ─────────────────────────────────────────────────
    "window_size":      200,          # time steps (~12.9 s at 15.5 Hz)
    "step_size":        10,           # 95% overlap
    "target_activity":  "Praying",    # binary positive class

    # ── Training ──────────────────────────────────────────────────
    "n_folds":          5,
    "batch_size":       128,
    "max_epochs":       150,
    "patience":         8,            # early-stopping on 'loss'
    "dropout_rate":     0.5,
    "random_seed":      42,

    # ── I/O ───────────────────────────────────────────────────────
    "data_dir":         "./data",
    "output_file":      "synchronized_data.csv",
}

np.random.seed(CFG["random_seed"])
tf.random.set_seed(CFG["random_seed"])

# Regex for the filename convention: {user}_{sensor}_{date}_{time}.txt
_FNAME_RE = re.compile(
    r"^(?P<user>[^_]+)_(?P<sensor>[^_]+)_"
    r"(?P<date>\d{4}-\d{2}-\d{2})_(?P<time>\d{2}-\d{2}-\d{2})\.txt$",
    re.IGNORECASE,
)


# ══════════════════════════════════════════════════════════════════
# SECTION 1 — LOADING
# ══════════════════════════════════════════════════════════════════
def parse_filename(path: str) -> dict | None:
    """
    Extract metadata from a filename matching the convention.

    falah_acc_2026-03-07_19-19-44.txt
      → {user_id='falah', sensor='acc',
         session='2026-03-07_19-19-44'}

    Returns None if the filename does not match the pattern.
    """
    stem = os.path.basename(path)
    m = _FNAME_RE.match(stem)
    if not m:
        return None
    return {
        "user_id":  m.group("user"),
        "sensor":   m.group("sensor").lower(),
        "session":  f"{m.group('date')}_{m.group('time')}",
    }


def load_txt_file(path: str) -> pd.DataFrame:
    """
    Load one sensor .txt file (no header, 4 columns).

    Input columns  : timestamp_str, x, y, z
    Output columns : timestamp_ms (int64 epoch-ms), x, y, z

    Note: Pandas 2.x stores datetimes in microseconds internally, so
    `.astype('int64') // 1_000_000` wrongly gives seconds.
    We subtract the epoch and use total_seconds() for pandas-version-safe
    millisecond conversion.
    """
    df = pd.read_csv(
        path,
        header=None,
        names=["timestamp", "x", "y", "z"],
        dtype={"x": np.float32, "y": np.float32, "z": np.float32},
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    _epoch = pd.Timestamp("1970-01-01")
    df["timestamp_ms"] = (
        (df["timestamp"] - _epoch).dt.total_seconds() * 1000
    ).astype(np.int64)
    df = df.drop(columns=["timestamp"]).sort_values("timestamp_ms").reset_index(drop=True)
    return df


def load_all_sessions(data_dir: str) -> pd.DataFrame:
    """
    Scan the directory tree for .txt files matching the naming convention.

    Expected layout
    ---------------
    data/
      <ActivityName>/
          {user}_{sensor}_{date}_{time}.txt
          ...

    The immediate parent folder of each file is its activity label.

    Returns
    -------
    A list of dicts, each describing one file:
        {activity, user_id, sensor, session, path}
    Raises FileNotFoundError / ValueError on problems.
    """
    all_txt = glob.glob(os.path.join(data_dir, "**", "*.txt"), recursive=True)
    if not all_txt:
        raise FileNotFoundError(
            f"No .txt files found under '{data_dir}'.\n"
            "Run with --demo to generate synthetic data, or check your path."
        )

    records = []
    skipped = []
    for path in sorted(all_txt):
        meta = parse_filename(path)
        if meta is None:
            skipped.append(os.path.basename(path))
            continue
        # Activity = immediate parent folder name
        activity = os.path.basename(os.path.dirname(path))
        if activity == os.path.basename(data_dir):
            skipped.append(os.path.basename(path))
            continue
        meta["activity"] = activity
        meta["path"]     = path
        records.append(meta)

    if not records:
        raise ValueError(
            "No files matched the naming pattern  '{user}_{sensor}_{YYYY-MM-DD}_{HH-MM-SS}.txt'\n"
            "inside activity sub-folders.  Expected structure:\n"
            "  data/Praying/falah_acc_2026-03-07_19-19-44.txt\n"
            "  data/Walking/falah_acc_2026-03-07_20-05-00.txt\n"
        )
    if skipped:
        print(f"  [WARN] {len(skipped)} file(s) skipped (name mismatch): {skipped[:5]}")

    return records


def print_inventory(records: list) -> None:
    """Pretty-print a breakdown of discovered files."""
    by_act = defaultdict(list)
    by_sensor = defaultdict(set)
    by_user = defaultdict(set)
    for r in records:
        by_act[r["activity"]].append(r)
        by_sensor[r["activity"]].add(r["sensor"])
        by_user[r["activity"]].add(r["user_id"])

    print(f"\n  Found {len(records)} file(s) across {len(by_act)} activit(ies):")
    " print to a file"
    with open("inventory.txt", "w") as f:
            f.write(f"\n  Found {len(records)} file(s) across {len(by_act)} activit(ies):\n")
    for act, recs in sorted(by_act.items()):
        users   = sorted({r['user_id'] for r in recs})
        sensors = sorted({r['sensor']  for r in recs})
        sessions = sorted({r['session'] for r in recs})
        print(f"    [{act}]  {len(recs)} files | "
              f"users={users} | sensors={sensors} | sessions={len(sessions)}")
        with open("inventory.txt", "a") as f:            f.write(f"    [{act}]  {len(recs)} files | "
                    f"users={users} | sensors={sensors} | sessions={len(sessions)}\n")
            
# ══════════════════════════════════════════════════════════════════
# SECTION 2 — Compilation without synchronization (for single-sensor data)
# ══════════════════════════════════════════════════════════════════
def compile_single_sensor_data(records: list) -> pd.DataFrame:
    """
    Directly load and concatenate single-sensor files without synchronization.

    A 'session_id' column is added to every row so that create_windows()
    can group by individual file — not by (user_id, activity) — preventing
    windows from crossing recording-session boundaries.

    Per-session z-score normalisation
    ----------------------------------
    Prayer recordings use raw ADC counts (x ≈ 900, y ≈ 68, z ≈ 184).
    WISDM recordings use m/s²            (x ≈ 0,   y ≈ 3,  z ≈ 6 ).

    When a single StandardScaler is fitted on the combined training data,
    these two distributions are almost perfectly separable by magnitude alone
    — the model achieves 100 % accuracy by detecting the data source, not
    the prayer activity.

    The fix: normalise each session file to zero mean / unit variance BEFORE
    concatenation.  This removes absolute scale from every file so the model
    is forced to learn temporal motion patterns (the Qiyam → Ruku → Sujood
    sequence) rather than sensor calibration differences.

    The per-fold StandardScaler in training still runs afterwards; it is now
    a minor fine-tuning step rather than the primary normaliser.
    """
    print("\n  Compiling accelerometer data...")
    all_frames = []
    n_skip = 0

    for r in records:
        df = load_txt_file(r["path"])

        # Skip files that are too short to form even one window
        if len(df) < CFG["window_size"]:
            n_skip += 1
            continue

        # ── Per-session z-score normalisation ─────────────────────────
        # Applied independently to each file so that ADC-count prayer data
        # and m/s² WISDM data occupy the same numeric range before mixing.
        for col in ("x", "y", "z"):
            mu    = df[col].mean()
            sigma = df[col].std()
            if sigma > 1e-8:                          # avoid division by zero
                df[col] = ((df[col] - mu) / sigma).astype(np.float32)

        # Unique identifier for this specific recording file.
        # Format: {user_id}__{activity}__{session_datetime}
        # The double underscore makes it unambiguous even if any field
        # contains a single underscore.
        session_id = f"{r['user_id']}__{r['activity']}__{r['session']}"

        df.insert(0, "session_id", session_id)
        df.insert(0, "activity",   r["activity"])
        df.insert(0, "user_id",    r["user_id"])

        all_frames.append(df)

    if not all_frames:
        raise RuntimeError("No valid data files found or all files were too short.")

    unified = pd.concat(all_frames, ignore_index=True)

    print(f"  Files processed: {len(all_frames)} | Skipped (too short): {n_skip}")
    print(f"  Unified shape  : {unified.shape[0]:,} rows × {unified.shape[1]} columns")

    return unified


# ══════════════════════════════════════════════════════════════════
# SECTION 3 — SLIDING WINDOW SEGMENTATION
# ══════════════════════════════════════════════════════════════════
def create_windows(
    df: pd.DataFrame,
    feature_cols: list,
    window_size: int = 200,
    step_size:   int = 10,
    target_activity: str = "Praying",
) -> tuple:
    """
    Slide a fixed-length window over the time series of each SESSION
    (one recording file) separately.

    Why session_id, not (user_id, activity)?
    -----------------------------------------
    Grouping by (user_id, activity) concatenates ALL files for that
    person+activity before windowing.  For a user with 464 prayer
    recordings that means windows cross file boundaries — mixing data
    from completely different sessions (different days, different states).

    Grouping by session_id (one file = one group) prevents this and also
    produces the 'groups' array required by StratifiedGroupKFold so that
    every window from the same file stays on the same side of every
    train/val split.

    Returns
    -------
    X      : (n_windows, window_size, n_features)  float32
    y      : (n_windows,)                          int32
    groups : (n_windows,)                          object  ← session_id per window
    """
    X_list, y_list, g_list = [], [], []

    for sess_id, grp in df.groupby("session_id", sort=False):
        data   = grp[feature_cols].values.astype(np.float32)
        labels = grp["activity"].values
        n      = len(data)

        if n < window_size:
            continue     # session too short for even one window

        for start in range(0, n - window_size + 1, step_size):
            end      = start + window_size
            win      = data[start:end]
            majority = pd.Series(labels[start:end]).mode().iloc[0]
            X_list.append(win)
            y_list.append(1 if majority == target_activity else 0)
            g_list.append(sess_id)   # all windows from this file share one group ID

    if not X_list:
        raise RuntimeError(
            f"No windows were created. Possible causes:\n"
            f"  • All sessions have fewer than {window_size} rows.\n"
            f"  • At ~2.5 Hz you need >{window_size / 2.5:.0f}s of data per session.\n"
            f"  • Use --demo to verify the pipeline on synthetic data."
        )

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list,  dtype=np.int32),
        np.array(g_list),                  # session IDs for StratifiedGroupKFold
    )


# ══════════════════════════════════════════════════════════════════
# SECTION 4 — CNN-LSTM MODEL
# ══════════════════════════════════════════════════════════════════
def build_cnn_lstm(input_shape: tuple, dropout_rate: float = 0.5) -> Sequential:
    """
    Build the CNN-LSTM model as specified.

    Architecture
    ────────────
    Input  (window_size, n_features)
      │
      ├─ Layer 1  Conv1D(64, kernel=3, relu, valid)   → (W-2,  64)
      ├─ Layer 2  Conv1D(64, kernel=3, relu, valid)   → (W-4,  64)
      ├─          Dropout(0.5)
      ├─ Layer 3  MaxPooling1D(pool=2)                → ((W-4)//2, 64)
      ├─          Flatten                             → ((W-4)//2 * 64,)
      ├─          Reshape(1, flat_dim)                → (1, flat_dim)
      ├─ Layer 4  LSTM(100)                           → (100,)
      ├─          Dropout(0.5)
      ├─ Layer 5  Dense(100, relu)                    → (100,)
      └─ Output   Dense(2,   sigmoid)                 → (2,)

    The Flatten → Reshape bridge converts the spatial CNN output into
    a single LSTM timestep, letting the LSTM act as a learned readout
    over the full spatial representation.
    """
    W, _ = input_shape
    flat_dim = ((W - 4) // 2) * 64    # e.g. (200-4)//2 * 64 = 6272

    model = Sequential([
        # ── CNN block ─────────────────────────────────────────────
        Conv1D(64, kernel_size=3, activation="relu",
               input_shape=input_shape, padding="valid", name="conv1"),
        Conv1D(64, kernel_size=3, activation="relu",
               padding="valid", name="conv2"),
        Dropout(dropout_rate, name="dropout_cnn"),
        MaxPooling1D(pool_size=2, name="maxpool"),

        # ── Bridge: spatial → sequential ──────────────────────────
        Flatten(name="flatten"),
        Reshape((1, flat_dim), name="reshape_for_lstm"),

        # ── LSTM block ────────────────────────────────────────────
        LSTM(100, name="lstm"),
        Dropout(dropout_rate, name="dropout_lstm"),

        # ── Classifier head ───────────────────────────────────────
        Dense(100, activation="relu",     name="dense"),
        Dense(2,   activation="sigmoid",  name="output"),
    ], name="CNN_LSTM_PrayerClassifier")

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ══════════════════════════════════════════════════════════════════
# SECTION 5 — STRATIFIED K-FOLD TRAINING
# ══════════════════════════════════════════════════════════════════
def train_kfold(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cfg: dict) -> list:
    """
    Stratified GROUP k-fold cross-validation.

    Why StratifiedGroupKFold, not StratifiedKFold?
    -----------------------------------------------
    With 95% window overlap, consecutive windows share 190/200 timesteps.
    Plain StratifiedKFold shuffles windows independently, so window_k (train)
    and window_k+1 (val) are near-identical — the model memorises the split
    instead of learning, giving artificially perfect accuracy.

    StratifiedGroupKFold uses 'groups' (= session_id per window) to guarantee
    that ALL windows from the same recording file land on the same side of
    every train/val split.  This is the standard Leave-One-Session-Out
    evaluation protocol for HAR with overlapping windows.

    Per fold:
      1. Fit StandardScaler on training windows only (no leakage).
      2. Build a fresh model.
      3. Train with EarlyStopping(monitor='loss', patience=8, max=150).
      4. Evaluate and collect metrics.

    Returns
    -------
    list[float]  per-fold accuracy scores
    """
    sgkf = StratifiedGroupKFold(n_splits=cfg["n_folds"])

    n_sessions = len(np.unique(groups))
    print(f"  Total sessions (files) : {n_sessions}")
    print(f"  Approx sessions / fold : ~{n_sessions // cfg['n_folds']}")

    fold_accs, fold_aucs = [], []
    all_true, all_pred, all_proba = [], [], []

    for fold, (tr_idx, val_idx) in enumerate(sgkf.split(X, y, groups), start=1):
        bar = "═" * 60
        # Show how many unique sessions are in each split
        tr_sess  = len(np.unique(groups[tr_idx]))
        val_sess = len(np.unique(groups[val_idx]))
        print(f"\n{bar}")
        print(f"  FOLD {fold}/{cfg['n_folds']}   "
              f"(train: {len(tr_idx):,} windows / {tr_sess} sessions  |  "
              f"val: {len(val_idx):,} windows / {val_sess} sessions)")
        print(bar)

        X_tr,  X_val = X[tr_idx],  X[val_idx]
        y_tr,  y_val = y[tr_idx],  y[val_idx]

        # ── Normalisation (per-fold, fit on train only — no leakage) ──
        n_tr, T, F = X_tr.shape
        n_val       = X_val.shape[0]
        scaler = StandardScaler()
        X_tr_sc  = scaler.fit_transform(X_tr.reshape(-1, F)).reshape(n_tr,  T, F)
        X_val_sc = scaler.transform(X_val.reshape(-1, F)).reshape(n_val, T, F)

        # ── Build model ───────────────────────────────────────────────
        model = build_cnn_lstm((T, F), dropout_rate=cfg["dropout_rate"])
        if fold == 1:
            model.summary()

        # ── Early stopping ────────────────────────────────────────────
        early_stop = EarlyStopping(
            monitor="loss",
            patience=cfg["patience"],
            restore_best_weights=True,
            verbose=1,
        )

        # ── Train ─────────────────────────────────────────────────────
        model.fit(
            X_tr_sc, y_tr,
            batch_size=cfg["batch_size"],
            epochs=cfg["max_epochs"],
            callbacks=[early_stop],
            verbose=1,
        )

        # ── Evaluate ──────────────────────────────────────────────────
        proba  = model.predict(X_val_sc, verbose=0)   # (n, 2)
        y_pred = np.argmax(proba, axis=1)
        y_pos  = proba[:, 1]                          # P(Praying)

        acc = accuracy_score(y_val, y_pred)
        try:
            auc = roc_auc_score(y_val, y_pos)
        except ValueError:
            auc = float("nan")

        fold_accs.append(acc)
        fold_aucs.append(auc)
        all_true.extend(y_val.tolist())
        all_pred.extend(y_pred.tolist())
        all_proba.extend(y_pos.tolist())

        print(f"\n  Fold {fold} — Accuracy: {acc:.4f}  |  AUC: {auc:.4f}")
        print(classification_report(
            y_val, y_pred,
            target_names=["Non-Praying", "Praying"],
            digits=4,
        ))

    # ── Aggregate results ─────────────────────────────────────────────
    bar = "═" * 60
    print(f"\n{bar}")
    print("  CROSS-VALIDATION SUMMARY")
    print(bar)
    print(f"  Fold accuracies : {[f'{a:.4f}' for a in fold_accs]}")
    print(f"  Mean Accuracy   : {np.mean(fold_accs):.4f}  ±  {np.std(fold_accs):.4f}")
    try:
        overall_auc = roc_auc_score(all_true, all_proba)
        print(f"  Mean AUC        : {np.mean(fold_aucs):.4f}  ±  {np.std(fold_aucs):.4f}")
        print(f"  Overall AUC     : {overall_auc:.4f}")
    except ValueError:
        pass
    print(f"\n  Overall Classification Report:")
    print(classification_report(
        all_true, all_pred,
        target_names=["Non-Praying", "Praying"],
        digits=4,
    ))
    cm = confusion_matrix(all_true, all_pred)
    print(f"  Confusion Matrix (rows=Actual, cols=Predicted):")
    print(f"               Non-Praying  Praying")
    print(f"  Non-Praying  {cm[0,0]:>11d}  {cm[0,1]:>7d}")
    print(f"  Praying      {cm[1,0]:>11d}  {cm[1,1]:>7d}")

    return fold_accs


# ══════════════════════════════════════════════════════════════════
# DEMO DATA GENERATOR
# ══════════════════════════════════════════════════════════════════
def generate_demo_data(
    data_dir: str  = "./data",
    n_users:  int  = 3,
    rows_per_session: int = 800,      # >200 needed for at least one window
) -> None:
    """
    Write synthetic .txt files matching the exact file format.

    Directory layout produced
    ─────────────────────────
    data/
      Praying/
          user1_acc_2026-01-01_08-00-00.txt
          user1_gyro_2026-01-01_08-00-00.txt
          ...
      Walking/
          user1_acc_2026-01-01_09-00-00.txt
          ...
      Sitting/
      Standing/
      Running/

    File format  : datetime_timestamp,x,y,z  (no header)
    Timestamps   : ~365 ms intervals (≈2.74 Hz), gyro offset by +20 ms
    Values       : integer ADC scale matching the uploaded sample
    """
    activities = ["Praying", "Walking", "Sitting", "Standing", "Running"]
    users      = [f"user{i+1}" for i in range(n_users)]
    sensors    = [("acc", 0), ("gyro", 20)]   # (name, ms_offset)

    # Activity-specific signal profiles (mean x,y,z in ADC units)
    profiles = {
        "Praying":  np.array([ 920., -480.,  -80.]),   # characteristic stable signal
        "Walking":  np.array([ 400.,  200.,  900.]),
        "Sitting":  np.array([ 100.,   50.,  980.]),
        "Standing": np.array([   0.,    0., 1000.]),
        "Running":  np.array([ 800., -600., 1400.]),
    }

    rng = np.random.default_rng(42)
    base_dt = datetime(2026, 1, 1, 8, 0, 0)

    for act_i, act in enumerate(activities):
        act_dir = os.path.join(data_dir, act)
        os.makedirs(act_dir, exist_ok=True)

        for u_i, user in enumerate(users):
            # Unique session start time per user+activity
            sess_dt = base_dt.replace(
                hour=(8 + act_i) % 24,
                minute=(u_i * 7) % 60,
            )
            sess_str = sess_dt.strftime("%Y-%m-%d_%H-%M-%S")

            for sensor_name, ms_offset in sensors:
                rows = []
                ts_ms = int(sess_dt.timestamp() * 1000) + ms_offset
                mu = profiles[act]
                if sensor_name == "gyro":
                    mu = mu * 0.15         # gyro has smaller ADC range

                for _ in range(rows_per_session):
                    xyz = rng.normal(mu, 80).astype(int)
                    dt_str = datetime.utcfromtimestamp(ts_ms / 1000).strftime(
                        "%Y-%m-%d %H:%M:%S.%f"
                    )[:-3]                 # millisecond precision
                    rows.append(f"{dt_str},{xyz[0]},{xyz[1]},{xyz[2]}")
                    ts_ms += int(rng.integers(330, 420))   # ~365 ms jitter

                fname = f"{user}_{sensor_name}_{sess_str}.txt"
                fpath = os.path.join(act_dir, fname)
                with open(fpath, "w") as fh:
                    fh.write("\n".join(rows) + "\n")

    total = n_users * len(activities) * len(sensors)
    print(f"  Generated {total} demo files in '{data_dir}/'")
    print(f"  Layout: {len(activities)} activities × {n_users} users × {len(sensors)} sensors")


# ══════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="CNN-LSTM Praying Classifier")
    parser.add_argument("--data_dir", default=CFG["data_dir"],
                        help="Root data directory containing activity sub-folders")
    parser.add_argument("--demo", action="store_true",
                        help="Generate synthetic demo data then run")
    args = parser.parse_args()
    CFG["data_dir"] = args.data_dir

    header = "═" * 60
    print(f"\n{header}")
    print("  CNN-LSTM: Praying vs Non-Praying Activity Classifier")
    print(f"{header}\n")

    # ── 0. Demo data ──────────────────────────────────────────────
    if args.demo:
        print("[INFO] Generating synthetic demo data …")
        generate_demo_data(CFG["data_dir"])

    # ── 1. Discover files ─────────────────────────────────────────
    print(f"\n[1/4] Scanning '{CFG['data_dir']}' …")
    records = load_all_sessions(CFG["data_dir"])
    print_inventory(records)
    
    # ── 2. Compile Data ───────────────────────────────────────────
    print("\n[2/4] Compiling data (Skipping sync for single-sensor) …")
    unified = compile_single_sensor_data(records)
    unified.to_csv(CFG["output_file"], index=False)
    print(f"\n      Saved unified file → '{CFG['output_file']}'")
    print(unified.head(3).to_string(index=False))

    # ── 3. Windowing ──────────────────────────────────────────────
    feature_cols = [
        c for c in unified.columns
        if c not in {"user_id", "activity", "timestamp_ms", "session_id"}
    ]
    print(f"\n[3/4] Sliding-window segmentation …")
    print(f"      window={CFG['window_size']}  step={CFG['step_size']}  "
          f"overlap={(1 - CFG['step_size'] / CFG['window_size']) * 100:.0f}%")
    print(f"      Feature columns ({len(feature_cols)}): {feature_cols}")

    X, y, groups = create_windows(
        unified, feature_cols,
        window_size=CFG["window_size"],
        step_size=CFG["step_size"],
        target_activity=CFG["target_activity"],
    )
    n_praying = int(np.sum(y == 1))
    n_other   = int(np.sum(y == 0))
    print(f"      Windows created : {len(X):,}  "
          f"(Praying={n_praying:,}  Non-Praying={n_other:,})")
    print(f"      X shape: {X.shape}  |  y shape: {y.shape}")

    if len(X) < CFG["n_folds"]:
        raise RuntimeError(
            f"Only {len(X)} windows — not enough for {CFG['n_folds']}-fold CV.\n"
            "Collect more data or reduce window_size."
        )

    # ── 4. Train ──────────────────────────────────────────────────
    print(f"\n[4/4] Training  (stratified group {CFG['n_folds']}-fold CV) …")
    fold_accs = train_kfold(X, y, groups, CFG)

    print(f"\n{'═'*60}")
    print(f"  Pipeline complete.  Mean CV accuracy: {np.mean(fold_accs):.4f}")
    print(f"{'═'*60}\n")
    return fold_accs


if __name__ == "__main__":
    main()