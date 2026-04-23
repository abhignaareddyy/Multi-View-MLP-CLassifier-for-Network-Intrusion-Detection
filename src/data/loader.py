"""
data/loader.py
──────────────
Utilities for loading and preprocessing CICIDS2018 data.
Handles column standardization, label mapping, and feature extraction.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ── Label Mapping ─────────────────────────────────────────────────────────────
ATTACK_LABEL_MAP = {
    'Benign': 'Benign', 'BENIGN': 'Benign', 'benign': 'Benign',
    'FTP-BruteForce': 'FTP-BruteForce',
    'SSH-BruteForce': 'SSH-BruteForce',
    'FTP-Patator': 'FTP-BruteForce',
    'SSH-Patator': 'SSH-BruteForce',
    'DoS attacks-Hulk': 'DoS-Hulk',
    'DoS attacks-SlowHTTPTest': 'DoS-SlowHTTP',
    'DoS attacks-GoldenEye': 'DoS-GoldenEye',
    'DoS attacks-Slowloris': 'DoS-Slowloris',
    'DoS Hulk': 'DoS-Hulk',
    'DoS slowloris': 'DoS-Slowloris',
    'DoS Slowhttptest': 'DoS-SlowHTTP',
    'DoS GoldenEye': 'DoS-GoldenEye',
    'DDOS attack-LOIC-UDP': 'DDoS-UDP',
    'DDoS attacks-LOIC-HTTP': 'DDoS-HTTP',
    'DDOS attack-HOIC': 'DDoS-HOIC',
    'DDoS': 'DDoS-HTTP',
    'Brute Force -Web': 'WebAttack-BruteForce',
    'Brute Force -XSS': 'WebAttack-XSS',
    'SQL Injection': 'WebAttack-SQLi',
    'Web Attack \u2013 Brute Force': 'WebAttack-BruteForce',
    'Web Attack \u2013 XSS': 'WebAttack-XSS',
    'Web Attack \u2013 Sql Injection': 'WebAttack-SQLi',
    'Infilteration': 'Infiltration',
    'Infiltration': 'Infiltration',
    'Bot': 'Bot',
    'PortScan': 'PortScan',
    'Heartbleed': 'Heartbleed',
}

# ── Feature Groups ────────────────────────────────────────────────────────────
NETWORK_FEATURES = [
    'Destination Port', 'Protocol',
    'Fwd Packet Length Max', 'Fwd Packet Length Min',
    'Fwd Packet Length Mean', 'Fwd Packet Length Std',
    'Bwd Packet Length Max', 'Bwd Packet Length Min',
    'Bwd Packet Length Mean', 'Bwd Packet Length Std',
    'Packet Length Max', 'Packet Length Min',
    'Packet Length Mean', 'Packet Length Std',
    'Packet Length Variance',
    'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count',
    'PSH Flag Count', 'ACK Flag Count', 'URG Flag Count',
    'Down/Up Ratio', 'Average Packet Size',
    'Avg Fwd Segment Size', 'Avg Bwd Segment Size',
]

FLOW_FEATURES = [
    'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
    'Total Length of Fwd Packets', 'Total Length of Bwd Packets',
    'Flow Bytes/s', 'Flow Packets/s',
    'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
    'Fwd IAT Total', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min',
    'Bwd IAT Total', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min',
    'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags',
    'Fwd Header Length', 'Bwd Header Length',
    'Fwd Packets/s', 'Bwd Packets/s',
    'Min Packet Length', 'Max Packet Length',
    'Subflow Fwd Packets', 'Subflow Fwd Bytes',
    'Subflow Bwd Packets', 'Subflow Bwd Bytes',
    'Init_Win_bytes_forward', 'Init_Win_bytes_backward',
    'act_data_pkt_fwd', 'min_seg_size_forward',
    'Active Mean', 'Active Std', 'Active Max', 'Active Min',
    'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min',
]

LABEL_COL = 'Label'


def list_csv_files(directory: str):
    return sorted(Path(directory).rglob('*.csv'))


def load_cicids2018(data_dir: str, max_per_file: int = 50000, max_total: int = 200000) -> pd.DataFrame:
    """Load CICIDS2018 CSV files from directory with row limits."""
    dfs = []
    for f in list_csv_files(data_dir):
        try:
            chunk = pd.read_csv(f, nrows=max_per_file, low_memory=False)
            chunk.columns = chunk.columns.str.strip()
            dfs.append(chunk)
            if sum(len(d) for d in dfs) >= max_total:
                break
        except Exception as e:
            print(f"Warning: could not load {f.name}: {e}")
    return pd.concat(dfs, ignore_index=True)


def standardize_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw labels to canonical names; drop unknowns."""
    df = df.copy()
    # Detect label column
    if LABEL_COL not in df.columns:
        for alt in ['label', 'Label ', ' Label', 'Class', 'Attack']:
            if alt in df.columns:
                df = df.rename(columns={alt: LABEL_COL})
                break
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
    df[LABEL_COL] = df[LABEL_COL].map(lambda x: ATTACK_LABEL_MAP.get(x, x))
    known = set(ATTACK_LABEL_MAP.values())
    df = df[df[LABEL_COL].isin(known)].reset_index(drop=True)
    return df


def clean_features(df: pd.DataFrame, cols: list) -> np.ndarray:
    """Extract, clean and clip features."""
    X = df[cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    for col in X.columns:
        upper = X[col].quantile(0.995)
        X[col] = X[col].clip(upper=upper)
    return X.values.astype(np.float32)


def match_feature_cols(df: pd.DataFrame, feature_list: list) -> list:
    """Return intersection of desired features and available columns."""
    avail = set(df.columns)
    matched = [c for c in feature_list if c in avail]
    return matched


def prepare_views(df: pd.DataFrame):
    """
    Returns:
        X_net, X_flow  : raw numpy arrays (pre-scaling)
        y_raw           : integer encoded labels
        y_binary        : 0=Benign, 1=Attack
        le              : fitted LabelEncoder
        net_cols        : list of network feature columns used
        flow_cols       : list of flow feature columns used
        class_names     : list of class name strings
        benign_idx      : integer index of Benign class
    """
    net_cols  = match_feature_cols(df, NETWORK_FEATURES)
    flow_cols = match_feature_cols(df, FLOW_FEATURES)

    # Fallback if not enough named features found
    if len(net_cols) < 5 or len(flow_cols) < 5:
        numeric = [c for c in df.select_dtypes(include=[np.number]).columns if c != LABEL_COL]
        mid = len(numeric) // 2
        net_cols  = numeric[:mid]
        flow_cols = numeric[mid:]

    X_net  = clean_features(df, net_cols)
    X_flow = clean_features(df, flow_cols)

    le = LabelEncoder()
    y_raw = le.fit_transform(df[LABEL_COL])
    class_names = list(le.classes_)
    benign_idx  = class_names.index('Benign') if 'Benign' in class_names else 0
    y_binary    = (y_raw != benign_idx).astype(int)

    return X_net, X_flow, y_raw, y_binary, le, net_cols, flow_cols, class_names, benign_idx
