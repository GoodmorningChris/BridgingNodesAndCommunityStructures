import os
import pandas as pd
from tqdm import tqdm
from typing import Dict, List, Set, Tuple
from config import TRANS_PATH, VALUE_IS_WEI, ETH_DIVISOR

DEFAULT_COLUMNS = ['timeStamp', 'value', 'from', 'to']

def load_addresses(label_file: str, normal_file: str) -> Tuple[list, list, list]:
    print("Loading addresses...")
    labeled = pd.read_csv(label_file)['address'].tolist()
    normal = pd.read_csv(normal_file)['address'].tolist()
    all_addresses = labeled + normal
    print("len:", len(labeled), len(normal))
    return labeled, normal, all_addresses

def load_transactions(all_addresses: List[str]) -> Dict[str, pd.DataFrame]:
    print("\nLoading transaction data:")
    tx_dfs: Dict[str, pd.DataFrame] = {}
    for addr in tqdm(all_addresses):
        file_path = os.path.join(TRANS_PATH, f"{addr}.csv")
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            # ensure required columns exist
            for c in DEFAULT_COLUMNS:
                if c not in df.columns:
                    df[c] = pd.NA
            df = df.astype({'timeStamp': 'int64', 'value': 'float64'})
            if VALUE_IS_WEI:
                df['value'] = df['value'] / ETH_DIVISOR   # normalize to ETH
            tx_dfs[addr] = df
        else:
            tx_dfs[addr] = pd.DataFrame(columns=DEFAULT_COLUMNS)
    return tx_dfs

def collect_seen_addresses(all_addresses: List[str], tx_dfs: Dict[str, pd.DataFrame]) -> Set[str]:
    all_seen: Set[str] = set(all_addresses)
    for df in tx_dfs.values():
        if df.empty:
            continue
        all_seen.update(df['from'].dropna().unique())
        all_seen.update(df['to'].dropna().unique())
    return all_seen
