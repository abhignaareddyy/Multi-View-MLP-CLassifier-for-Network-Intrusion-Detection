"""
data/synthetic.py
─────────────────
Generate synthetic CICIDS2018-like data for testing without the real dataset.
Produces statistically realistic distributions per attack class.
"""

import numpy as np
import pandas as pd
from .loader import NETWORK_FEATURES, FLOW_FEATURES, LABEL_COL


ATTACK_DISTRIBUTION = [
    ('Benign',               0.38),
    ('FTP-BruteForce',       0.07),
    ('SSH-BruteForce',       0.06),
    ('DoS-Hulk',             0.09),
    ('DoS-SlowHTTP',         0.05),
    ('DoS-GoldenEye',        0.04),
    ('DDoS-UDP',             0.08),
    ('DDoS-HTTP',            0.05),
    ('WebAttack-BruteForce', 0.04),
    ('WebAttack-XSS',        0.04),
    ('WebAttack-SQLi',       0.03),
    ('Bot',                  0.04),
    ('Infiltration',         0.03),
]

# Per-class flow-level parameter overrides
_CLASS_PARAMS = {
    'DoS-Hulk':    dict(flow_dur=1e6, bytes_s=5e6, pkts_s=10000),
    'DoS-SlowHTTP':dict(flow_dur=5e6, bytes_s=500,  pkts_s=5),
    'DoS-GoldenEye':dict(flow_dur=2e6,bytes_s=3e6,  pkts_s=8000),
    'DDoS-UDP':    dict(flow_dur=1e5, bytes_s=8e6, pkts_s=20000),
    'DDoS-HTTP':   dict(flow_dur=5e4, bytes_s=6e6, pkts_s=15000),
    'FTP-BruteForce':dict(flow_dur=3e6, bytes_s=400, pkts_s=15),
    'SSH-BruteForce':dict(flow_dur=2e6, bytes_s=300, pkts_s=10),
    'WebAttack-BruteForce':dict(flow_dur=2e6, bytes_s=1500, pkts_s=20),
    'WebAttack-XSS':       dict(flow_dur=1e6, bytes_s=2500, pkts_s=30),
    'WebAttack-SQLi':      dict(flow_dur=5e5, bytes_s=3000, pkts_s=25),
    'Bot':         dict(flow_dur=5e6, bytes_s=800, pkts_s=12),
    'Infiltration':dict(flow_dur=4e6, bytes_s=1200, pkts_s=18),
    'Benign':      dict(flow_dur=5e5, bytes_s=2000, pkts_s=50),
}


def generate_synthetic_cicids2018(n_samples: int = 80000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic CICIDS2018-like DataFrame.

    Args:
        n_samples : Total number of rows
        seed      : Random seed

    Returns:
        DataFrame with all NETWORK_FEATURES, FLOW_FEATURES, and LABEL_COL columns
    """
    rng = np.random.default_rng(seed)
    all_cols = list(set(NETWORK_FEATURES + FLOW_FEATURES))
    chunks = []

    for label, frac in ATTACK_DISTRIBUTION:
        n = max(1, int(n_samples * frac))
        p = _CLASS_PARAMS.get(label, _CLASS_PARAMS['Benign'])
        is_attack = (label != 'Benign')

        chunk: dict = {}

        # Flow-level features with realistic distributions
        chunk['Flow Duration']   = rng.exponential(p['flow_dur'], n)
        chunk['Flow Bytes/s']    = rng.normal(p['bytes_s'], p['bytes_s'] * 0.2, n).clip(0)
        chunk['Flow Packets/s']  = rng.normal(p['pkts_s'], p['pkts_s'] * 0.2, n).clip(0)

        # Packet length features
        pkt_mean = rng.normal(600 if not is_attack else 200, 100, n).clip(40, 1500)
        chunk['Packet Length Mean']     = pkt_mean
        chunk['Packet Length Std']      = rng.normal(50, 20, n).clip(0)
        chunk['Packet Length Max']      = pkt_mean + rng.exponential(200, n)
        chunk['Packet Length Min']      = (pkt_mean - rng.exponential(100, n)).clip(0)
        chunk['Packet Length Variance'] = chunk['Packet Length Std'] ** 2
        chunk['Average Packet Size']    = pkt_mean

        # TCP Flag patterns
        chunk['SYN Flag Count'] = rng.poisson(2 if is_attack else 1, n)
        chunk['FIN Flag Count'] = rng.poisson(1, n)
        chunk['RST Flag Count'] = rng.poisson(3 if 'DoS' in label else 0, n)
        chunk['ACK Flag Count'] = rng.poisson(5, n)
        chunk['PSH Flag Count'] = rng.poisson(3, n)
        chunk['URG Flag Count'] = rng.poisson(0, n)

        # Fill remaining columns generically
        for col in all_cols:
            if col not in chunk:
                base = rng.exponential(5.0, n) if not is_attack else rng.normal(8.0, 3.0, n)
                chunk[col] = base.clip(-1e6, 1e9)

        chunk[LABEL_COL] = [label] * n
        chunks.append(pd.DataFrame(chunk))

    df = pd.concat(chunks, ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df
