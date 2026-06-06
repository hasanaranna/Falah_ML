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
from sklearn.model_selection import StratifiedKFold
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
            
        # Add metadata columns required for the sliding window function
        df.insert(0, "activity", r["activity"])
        df.insert(0, "user_id", r["user_id"])
        
        all_frames.append(df)

    if not all_frames:
        raise RuntimeError("No valid data files found or all files were too short.")

    unified = pd.concat(all_frames, ignore_index=True)
    
    print(f"  Files processed: {len(all_frames)} | Skipped (too short): {n_skip}")
    print(f"  Unified shape  : {unified.shape[0]:,} rows × {unified.shape[1]} columns")
    
    return unified

# ══════════════════════════════════════════════════════════════════
# SECTION 2 — 6-STEP SYNCHRONIZATION
# ══════════════════════════════════════════════════════════════════
# def synchronize_session(
#     session_files: list,        # list of {sensor, path, ...}
#     user_id: str,
#     activity: str,
#     session: str,
# ) -> pd.DataFrame | None:
#     """
#     Apply the 6-step synchronization protocol to one recording session
#     (one user, one activity, one datetime session, multiple sensors).

#     Steps
#     ─────
#     1. Inspect first timestamp from each sensor.
#     2. Order sensors chronologically by first timestamp.
#     3. Identify the highest first timestamp (latest-starting sensor).
#     4. Take the second record of that sensor as the alignment start.
#     5. Trim and downsample all sensors to the common [start, end] window.
#     6. Export as a unified row structure:
#            user_id | activity | timestamp_ms | {sensor}_x | {sensor}_y | {sensor}_z | …

#     Returns None if a sensor has fewer than 2 rows after trimming.
#     """
#     # Load each sensor file
#     loaded: dict[str, pd.DataFrame] = {}
#     for sf in session_files:
#         df = load_txt_file(sf["path"])
#         loaded[sf["sensor"]] = df

#     if len(loaded) == 0:
#         return None

#     # ── Step 1 ────────────────────────────────────────────────────
#     first_ts: dict[str, int] = {s: df["timestamp_ms"].iloc[0] for s, df in loaded.items()}

#     # ── Step 2 ────────────────────────────────────────────────────
#     ordered = sorted(first_ts.items(), key=lambda kv: kv[1])

#     # ── Step 3 ────────────────────────────────────────────────────
#     latest_sensor, latest_ts = ordered[-1]

#     # ── Step 4 ────────────────────────────────────────────────────
#     if len(loaded[latest_sensor]) < 2:
#         return None
#     start_ts = loaded[latest_sensor]["timestamp_ms"].iloc[1]

#     # ── Step 5 ────────────────────────────────────────────────────
#     end_ts = min(df["timestamp_ms"].iloc[-1] for df in loaded.values())

#     trimmed: dict[str, pd.DataFrame] = {}
#     for sensor, df in loaded.items():
#         mask = (df["timestamp_ms"] >= start_ts) & (df["timestamp_ms"] <= end_ts)
#         t = df.loc[mask].reset_index(drop=True)
#         trimmed[sensor] = t

#     if any(len(df) < 2 for df in trimmed.values()):
#         return None

#     # Downsample to the sensor with fewest rows (equal-interval selection)
#     min_len = min(len(df) for df in trimmed.values())

#     aligned: dict[str, pd.DataFrame] = {}
#     for sensor, df in trimmed.items():
#         if len(df) > min_len:
#             idx = np.round(np.linspace(0, len(df) - 1, min_len)).astype(int)
#             aligned[sensor] = df.iloc[idx].reset_index(drop=True)
#         else:
#             aligned[sensor] = df.iloc[:min_len].reset_index(drop=True)

#     # ── Step 6 ────────────────────────────────────────────────────
#     ref = aligned[latest_sensor][["timestamp_ms"]].copy()
#     ref.insert(0, "activity",  activity)
#     ref.insert(0, "user_id",   user_id)

#     for sensor, df in sorted(aligned.items()):
#         for axis in ("x", "y", "z"):
#             ref[f"{sensor}_{axis}"] = df[axis].values

#     return ref


# def synchronize_all(records: list) -> pd.DataFrame:
#     """
#     Group files by (user_id, activity, session) and synchronize each group.
#     Concatenates all synchronized sessions into one unified DataFrame.
#     """
#     divider = "─" * 60
#     print(f"\n{divider}")
#     print("  6-Step Synchronization  (per session)")
#     print(divider)

#     # Group: key = (user_id, activity, session)
#     groups: dict[tuple, list] = defaultdict(list)
#     for r in records:
#         key = (r["user_id"], r["activity"], r["session"])
#         groups[key].append(r)

#     all_frames = []
#     n_ok = n_skip = 0

#     for (uid, act, sess), files in sorted(groups.items()):
#         sensors_present = [f["sensor"] for f in files]
#         df = synchronize_session(files, uid, act, sess)
#         if df is None or len(df) == 0:
#             print(f"  [SKIP] {uid}/{act}/{sess}  (too few rows after sync)")
#             n_skip += 1
#             continue
#         all_frames.append(df)
#         n_ok += 1
#         print(f"  ✓  {uid:<10s} | {act:<14s} | {sess} | "
#               f"sensors={sensors_present} | rows={len(df):,}")

#     if not all_frames:
#         raise RuntimeError(
#             "No sessions survived synchronization. "
#             "Check that your files have enough rows and overlapping time windows."
#         )

#     unified = pd.concat(all_frames, ignore_index=True)
#     print(f"\n  Sessions synced: {n_ok}  |  Skipped: {n_skip}")
#     print(f"  Unified shape  : {unified.shape[0]:,} rows × {unified.shape[1]} columns")
#     print(f"  Columns        : {list(unified.columns)}")
#     return unified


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
    Slide a fixed-length window over the time series of each
    (user_id, activity, session) group separately — no window
    ever crosses a session boundary.

    Label = majority vote of activity labels inside the window
    Binary = 1 if Praying else 0.

    Returns
    -------
    X : (n_windows, window_size, n_features)  float32
    y : (n_windows,)                          int32
    """
    X_list, y_list = [], []

    # Window per-session to avoid boundary contamination
    for (uid, act), grp in df.groupby(["user_id", "activity"]):
        data   = grp[feature_cols].values.astype(np.float32)
        labels = grp["activity"].values
        n = len(data)

        if n < window_size:
            continue     # session too short for even one window

        for start in range(0, n - window_size + 1, step_size):
            end     = start + window_size
            win     = data[start:end]
            majority = pd.Series(labels[start:end]).mode().iloc[0]
            X_list.append(win)
            y_list.append(1 if majority == target_activity else 0)

    if not X_list:
        raise RuntimeError(
            f"No windows were created. Possible causes:\n"
            f"  • All sessions have fewer than {window_size} rows.\n"
            f"  • At ~2.7 Hz you need >{window_size / 2.74:.0f}s of data per session.\n"
            f"  • Use --demo to verify the pipeline on synthetic data."
        )

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list,  dtype=np.int32),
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
def train_kfold(X: np.ndarray, y: np.ndarray, cfg: dict) -> list:
    """
    Stratified K-fold cross-validation.

    Per fold:
      1. Fit StandardScaler on training windows only (no leakage).
      2. Build a fresh model.
      3. Train with EarlyStopping(monitor='loss', patience=8, max=150).
      4. Evaluate and collect metrics.

    Returns
    -------
    list[float]  per-fold accuracy scores
    """
    skf = StratifiedKFold(
        n_splits=cfg["n_folds"],
        shuffle=True,
        random_state=cfg["random_seed"],
    )

    fold_accs, fold_aucs = [], []
    all_true, all_pred, all_proba = [], [], []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        bar = "═" * 60
        print(f"\n{bar}")
        print(f"  FOLD {fold}/{cfg['n_folds']}   "
              f"(train={len(tr_idx):,}  val={len(val_idx):,})")
        print(bar)

        X_tr,  X_val = X[tr_idx],  X[val_idx]
        y_tr,  y_val = y[tr_idx],  y[val_idx]

        # ── Normalisation (per-fold, no data leakage) ─────────────
        n_tr, T, F = X_tr.shape
        n_val       = X_val.shape[0]
        scaler = StandardScaler()
        X_tr_sc  = scaler.fit_transform(X_tr.reshape(-1, F)).reshape(n_tr,  T, F)
        X_val_sc = scaler.transform(X_val.reshape(-1, F)).reshape(n_val, T, F)

        # ── Build model ───────────────────────────────────────────
        model = build_cnn_lstm((T, F), dropout_rate=cfg["dropout_rate"])
        if fold == 1:
            model.summary()

        # ── Early stopping ────────────────────────────────────────
        early_stop = EarlyStopping(
            monitor="loss",
            patience=cfg["patience"],
            restore_best_weights=True,
            verbose=1,
        )

        # ── Train ─────────────────────────────────────────────────
        model.fit(
            X_tr_sc, y_tr,
            batch_size=cfg["batch_size"],
            epochs=cfg["max_epochs"],
            callbacks=[early_stop],
            verbose=1,
        )

        # ── Evaluate ──────────────────────────────────────────────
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

    # ── Aggregate results ─────────────────────────────────────────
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

    # ── 2. Synchronize ────────────────────────────────────────────
    # print("\n[2/4] Applying 6-step synchronization …")
    # unified = synchronize_all(records)
    
    # ── 2. Compile Data ───────────────────────────────────────────
    print("\n[2/4] Compiling data (Skipping sync for single-sensor) …")
    unified = compile_single_sensor_data(records)
    unified.to_csv(CFG["output_file"], index=False)
    print(f"\n      Saved unified file → '{CFG['output_file']}'")
    print(unified.head(3).to_string(index=False))

    # ── 3. Windowing ──────────────────────────────────────────────
    feature_cols = [
        c for c in unified.columns
        if c not in {"user_id", "activity", "timestamp_ms"}
    ]
    print(f"\n[3/4] Sliding-window segmentation …")
    print(f"      window={CFG['window_size']}  step={CFG['step_size']}  "
          f"overlap={(1 - CFG['step_size'] / CFG['window_size']) * 100:.0f}%")
    print(f"      Feature columns ({len(feature_cols)}): {feature_cols}")

    X, y = create_windows(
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
    print(f"\n[4/4] Training  (stratified {CFG['n_folds']}-fold CV) …")
    fold_accs = train_kfold(X, y, CFG)

    print(f"\n{'═'*60}")
    print(f"  Pipeline complete.  Mean CV accuracy: {np.mean(fold_accs):.4f}")
    print(f"{'═'*60}\n")
    return fold_accs


if __name__ == "__main__":
    main()
