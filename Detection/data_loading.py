import os
import pandas as pd
from tqdm import tqdm
from typing import Dict, List

DEFAULT_COLUMNS = ['timeStamp', 'value', 'from', 'to']

def load_addresses(label_file: str, normal_file: str):
    print("Loading addresses...")
    labeled = pd.read_csv(label_file)['address'].tolist()
    normal = pd.read_csv(normal_file)['address'].tolist()
    all_addresses = labeled + normal
    print("len:", len(labeled), len(normal))
    return labeled, normal, all_addresses

def load_transactions_for_addresses(all_addresses: List[str], trans_path: str) -> Dict[str, pd.DataFrame]:
    """
    Load <address>.csv transaction files.
    Ensures value is normalized to ETH (float) and timeStamp is int64.
    """
    print("\nLoading transaction data:")
    transaction_dfs: Dict[str, pd.DataFrame] = {}

    for addr in tqdm(all_addresses):
        file_path = os.path.join(trans_path, f"{addr}.csv")
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            # Ensure required columns exist; if missing, create them
            for col in DEFAULT_COLUMNS:
                if col not in df.columns:
                    df[col] = pd.NA
            df = df.astype({'timeStamp': 'int64', 'value': 'float64'})
            transaction_dfs[addr] = df
        else:
            transaction_dfs[addr] = pd.DataFrame(columns=DEFAULT_COLUMNS)

    return transaction_dfs
