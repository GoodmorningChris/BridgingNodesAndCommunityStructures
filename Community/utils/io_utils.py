import csv
import pandas as pd
from typing import Set
from config import ADDRESS_STATS_OUT

def write_address_stats(initial_count: int, neighbor_count: int, total_count: int, outfile: str = ADDRESS_STATS_OUT):
    with open(outfile, mode='w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["Type", "Count"])
        w.writerow(["Initial address count", initial_count])
        w.writerow(["Neighbor address count", neighbor_count])
        w.writerow(["Total address count", total_count])
    print(f"Address statistics saved to {outfile}")

def save_df(df: pd.DataFrame, path: str, msg: str):
    df.to_csv(path, index=False)
    print(msg)
