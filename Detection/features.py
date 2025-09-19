import numpy as np
import pandas as pd
import networkx as nx
from scipy import stats
from scipy.fft import fft
from typing import Dict, List, Callable
from sklearn.preprocessing import StandardScaler

# Global references that will be set by run_pipeline.py before using features:
G: nx.DiGraph = None
transaction_dfs: Dict[str, pd.DataFrame] = {}
HIGH_RISK_CONTRACTS: List[str] = []

# ---------- Precomputed helpers ----------
def precompute_address_features():
    """Optional bulk cache if needed later."""
    pass

# ---------- Basic helpers ----------
def get_df(addr: str) -> pd.DataFrame:
    return transaction_dfs.get(addr, pd.DataFrame())

# ---------- Graph-based scores ----------
def compute_pagerank(alpha=0.9, max_iter=200):
    if G is None:
        return {}
    print("Computing PageRank...")
    return nx.pagerank(G, alpha=alpha, max_iter=200)

PAGERANK_SCORES = {}  # will be set in run_pipeline.py pipeline

def pagerank_feature(addr: str) -> float:
    return PAGERANK_SCORES.get(addr, 0.0)

def subgraph_density(addr: str) -> float:
    if G is None or addr not in G:
        return 0.0
    neighbors = list(G.neighbors(addr))
    filtered = [n for n in neighbors if n in G and G.degree(n) > 1]
    if not filtered:
        return 0.0
    subgraph = G.subgraph(filtered)
    return nx.density(subgraph)

def ego_net_ratio(addr: str) -> float:
    if G is None or addr not in G:
        return 0.0
    ego = nx.ego_graph(G, addr, radius=2)
    return len(ego.edges()) / len(G.edges()) if G.number_of_edges() > 0 else 0.0

# ---------- Temporal / behavior features ----------
def transaction_value_velocity(addr: str) -> float:
    df = get_df(addr)
    if len(df) < 3:
        return 0.0
    time_span = df['timeStamp'].max() - df['timeStamp'].min()
    return df['value'].sum() / (time_span + 1)

def temporal_surge_intensity(addr: str, window: int = 24) -> float:
    df = get_df(addr)
    if df.empty:
        return 0.0
    hours = (df['timeStamp'].values // 3600).astype(int)
    hours = hours - hours.min()
    counts = np.bincount(hours)
    if len(counts) < window:
        return 0.0
    rolling_sum = np.convolve(counts, np.ones(window), mode='valid')
    return float(rolling_sum.max() / rolling_sum.mean()) if rolling_sum.mean() > 0 else 0.0

def nighttime_activity_ratio(addr: str) -> float:
    df = get_df(addr)
    if df.empty:
        return 0.0
    hours = ((df['timeStamp'] % 86400) // 3600).astype(int)
    return float(((hours >= 0) & (hours <= 5)).mean())

def check_high_risk_contract_interaction(addr: str) -> float:
    df = get_df(addr)
    if df.empty or 'to' not in df.columns or 'from' not in df.columns:
        return 0.0
    risky_to = df['to'].isin(HIGH_RISK_CONTRACTS)
    risky_from = df['from'].isin(HIGH_RISK_CONTRACTS)
    return float((risky_to | risky_from).mean())

def amount_concentration(addr: str) -> float:
    df = get_df(addr)
    if len(df) < 2:
        return 0.0
    amounts = df['value'].astype(float).values
    diff_matrix = np.abs(np.subtract.outer(amounts, amounts))
    mean_diff = np.mean(diff_matrix)
    mean_val = np.mean(amounts)
    gini = mean_diff / (2 * mean_val) if mean_val > 0 else 0.0
    std_ratio = np.std(amounts) / mean_val if mean_val > 0 else 0.0
    return 0.6 * gini + 0.4 * std_ratio

def large_transaction_ratio(addr: str, threshold: float = 10.0) -> float:
    df = get_df(addr)
    if df.empty:
        return 0.0
    amounts = df['value'].astype(float)
    return float((amounts > threshold).mean())

def transaction_risk_score(addr: str) -> float:
    df = get_df(addr)
    if df.empty:
        return 0.0
    try:
        amounts = df['value'].astype(float).values
        amount_z = 0.0 if np.std(amounts) == 0 else float(np.abs(stats.zscore(amounts)).mean())
        night_txs = float(((df['timeStamp'] % 86400 // 3600).between(0, 5)).mean())
        risk_contract = float(df['to'].isin(HIGH_RISK_CONTRACTS).mean())
        return night_txs * 2.0 + risk_contract * 3.0 + amount_z
    except Exception:
        return 0.0

def transaction_amount_std_ratio(addr: str) -> float:
    df = get_df(addr)
    if df.empty:
        return 0.0
    amounts = df['value'].astype(float).values
    mean_val = float(np.mean(amounts))
    return float(np.std(amounts) / mean_val) if mean_val > 0 else 0.0

def hourly_distribution_kl(addr: str, baseline_hours=None) -> float:
    df = get_df(addr)
    if df.empty:
        return 0.0
    hours = ((df['timeStamp'] % 86400) // 3600).astype(int)
    count = np.bincount(hours, minlength=24) + 1e-9
    prob = count / count.sum()
    uniform = np.ones_like(prob) / len(prob) if baseline_hours is None else baseline_hours
    return float(stats.entropy(prob, uniform))

def amount_temporal_concentration(addr: str, window_days: int = 3) -> float:
    df = get_df(addr)
    if df.empty:
        return 0.0
    temp = df.copy()
    temp['datetime'] = pd.to_datetime(temp['timeStamp'], unit='s')
    temp.set_index('datetime', inplace=True)
    daily_sum = temp['value'].resample('D').sum()
    if daily_sum.empty:
        return 0.0
    peak_window = daily_sum.rolling(window=window_days).sum().max()
    total = daily_sum.sum()
    return float(peak_window / total) if total > 0 else 0.0

def inter_tx_interval_skewness(addr: str) -> float:
    df = get_df(addr)
    if len(df) < 3:
        return 0.0
    times = df['timeStamp'].sort_values().values
    intervals = np.diff(times)
    return float(stats.skew(intervals))

def temporal_burst_detection(addr: str) -> float:
    df = get_df(addr)
    if len(df) < 10:
        return 0.0
    diffs = np.diff(df['timeStamp'].sort_values())
    # Count transactions that occur within 60 seconds windows
    burst = int(np.sum(diffs < 60))
    return float(burst) / len(df)

def value_time_correlation(addr: str) -> float:
    df = get_df(addr)
    if len(df) < 5:
        return 0.0
    ordered = df.sort_values('timeStamp')['value'].values
    idx = np.arange(len(ordered))
    corr = np.corrcoef(idx, ordered)[0, 1]
    return float(corr)

def direction_bias(addr: str) -> float:
    df = get_df(addr)
    if df.empty:
        return 0.0
    out_tx = df[df['from'] == addr]
    in_tx  = df[df['to'] == addr]
    total = len(df)
    return float((len(out_tx) - len(in_tx)) / total) if total > 0 else 0.0

def counterparty_diversity(addr: str) -> float:
    df = get_df(addr)
    if df.empty:
        return 0.0
    out_addrs = df[df['from'] == addr]['to'].nunique()
    in_addrs  = df[df['to'] == addr]['from'].nunique()
    return float(out_addrs / (in_addrs + 1e-6))

def periodicity_score(addr: str) -> float:
    df = get_df(addr)
    if df.empty or len(df) < 10:
        return 0.0
    ts = df['timeStamp'].sort_values().values
    hours = (ts - ts.min()) // 3600
    count = np.bincount(hours - hours.min(), minlength=168)  # 168 hours = 1 week
    spectrum = np.abs(fft(count))
    spectrum[0] = 0
    top_freq = float(np.max(spectrum))
    return float(top_freq / np.sum(spectrum)) if np.sum(spectrum) > 0 else 0.0

def amount_in_out_balance(addr: str) -> float:
    df = get_df(addr)
    if df.empty:
        return 0.0
    in_sum = df[df['to'] == addr]['value'].sum()
    out_sum = df[df['from'] == addr]['value'].sum()
    total = in_sum + out_sum
    return float(abs(in_sum - out_sum) / total) if total > 0 else 0.0

def peak_tx_density(addr: str, window_sec: int = 3600) -> float:
    df = get_df(addr)
    if df.empty:
        return 0.0
    timestamps = df['timeStamp'].sort_values().values
    if len(timestamps) < 2:
        return 0.0
    max_count = 0
    for i in range(len(timestamps)):
        start = timestamps[i]
        end = start + window_sec
        count = int(np.sum((timestamps >= start) & (timestamps <= end)))
        max_count = max(max_count, count)
    return float(max_count / len(timestamps))

def risk_weighted_tx_density(addr: str) -> float:
    return transaction_risk_score(addr) * peak_tx_density(addr)

def risk_pagerank(addr: str) -> float:
    return transaction_risk_score(addr) * pagerank_feature(addr)

# ---------- Feature set + weighting ----------
feature_functions: List[Callable[[str], float]] = [
    peak_tx_density,
    direction_bias,
    transaction_amount_std_ratio,
    amount_in_out_balance,
    pagerank_feature,
    temporal_burst_detection,
    value_time_correlation,
    temporal_surge_intensity,
    inter_tx_interval_skewness,
    subgraph_density,
    transaction_value_velocity,
    nighttime_activity_ratio,
    amount_concentration,
    large_transaction_ratio,
    counterparty_diversity,
    periodicity_score,
    risk_weighted_tx_density,
    risk_pagerank,
    lambda addr: peak_tx_density(addr) * temporal_burst_detection(addr),            # burst_density_score
    lambda addr: direction_bias(addr) * amount_in_out_balance(addr),                # imbalance_direction_score
    lambda addr: pagerank_feature(addr) * transaction_amount_std_ratio(addr),       # pagerank_risk_score
    lambda addr: amount_temporal_concentration(addr) * value_time_correlation(addr),# temporal_amount_focus
    lambda addr: temporal_surge_intensity(addr) * inter_tx_interval_skewness(addr)  # surge_skewness_index
]

class FeatureScaler:
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names: List[str] = []

    def _validate_value(self, value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def fit_transform(self, X: List[List[float]], fns: List[Callable[[str], float]]):
        validated = [[self._validate_value(v) for v in row] for row in X]
        arr = np.array(validated, dtype=np.float64)
        self.feature_names = [getattr(f, "__name__", "fn") for f in fns]
        return self.scaler.fit_transform(arr)

    def transform(self, X: List[List[float]]):
        validated = [[self._validate_value(v) for v in row] for row in X]
        arr = np.array(validated, dtype=np.float64)
        return self.scaler.transform(arr)

def weighted_features(addr: str, important_indices: List[int]) -> List[float]:
    raw = [fn(addr) for fn in feature_functions]
    weights = [2.0 if i in important_indices else 1.0 for i in range(len(feature_functions))]
    return [v * w for v, w in zip(raw, weights)]
