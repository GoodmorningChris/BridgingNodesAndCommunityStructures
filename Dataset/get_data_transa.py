from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import requests
from requests.exceptions import ChunkedEncodingError, SSLError, RequestException
import pandas as pd
from collections import Counter
import time
import json
import os
import setup
import csv

with open('/config.json', 'r') as file:
    config = json.load(file)
api_key = config['api_key'][0]
output_dir = config['output_dir']
csv_path = config['csv_path']

def get_transactions(address):
    url = f'https://api.etherscan.io/api?module=account&action=txlist&address={address}&startblock=0&endblock=99999999&sort=asc&apikey={api_key}'
    retries = 3
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=15)
            if response.status_code == 200 and response.content:
                try:
                    data = response.json()
                    if data['status'] == '1':
                        transactions_df = pd.DataFrame(data['result'])
                        transactions_df['address'] = address
                        return transactions_df
                    else:
                        print(f"Empty or invalid response for address {address}, status code: {response.status_code}")
                        time.sleep(2 ** attempt)
                        continue
                except json.JSONDecodeError as e:
                    print(f"JSON decode error for address {address}: {e}")
                    print("Response content:", response.content)
                    return None
            else:
                print(f"Empty or invalid response for address {address}, status code: {response.status_code}")
                return None
        except (ChunkedEncodingError, SSLError) as e:
            print(f"Network error for address {address}: {e}, attempt {attempt + 1}/{retries}")
            time.sleep(attempt ** 2)
        except RequestException as e:
            print(f"Other request error for address {address}: {e}")
            return None
    return pd.DataFrame()


def save_transactions_to_file(transactions_df, address):
    if isinstance(transactions_df, pd.DataFrame) and not transactions_df.empty:
        transactions_df.reset_index(inplace=True)
        transactions_df.rename(columns={'index': ''}, inplace=True)

        output_file = f'{address}.csv'
        output_path = os.path.join(output_dir, output_file)
        transactions_df.to_csv(output_path, index=False)
        print(f"Processed transactions for address {address}")

def get_features_to(data,main_address):
    data['value'] = pd.to_numeric(data['value'], errors='coerce')
    in_transactions = data[data['to'] == main_address]
    out_transactions = data[data['from'] == main_address]
    in_degree = len(in_transactions)
    out_degree = len(out_transactions)
    degree = len(data)
    in_strength = in_transactions['value'].sum()
    out_strength = out_transactions['value'].sum()
    strength = data['value'].sum()
    number_of_neighbors = in_transactions['from'].nunique() + out_transactions['to'].nunique()
    the_inverse_of_the_transaction_frequency = (int(data['timeStamp'].max())-int(data['timeStamp'].min())) / degree
    features = {
        'in_degree':in_degree,
        'out_degree':out_degree,
        'degree':degree,
        'in_strength':str(in_strength),
        'out_strength':str(out_strength),
        'strength':str(strength),
        'number_of_neighbors':number_of_neighbors,
        'the_inverse_of_the_transaction_frequency':the_inverse_of_the_transaction_frequency
    }

    return features

records = []

def save_transactions_to_1_db(transactions_df, address):
    if isinstance(transactions_df, pd.DataFrame) and not transactions_df.empty:
        transactions_df.reset_index(inplace=True)
        transactions_df.rename(columns={'index': ''}, inplace=True)
        features = get_features_to(transactions_df,address)
        records.append((address, features))
        print(f"Processed transactions for address {address}")

def get_percentage_of_neighbors(neighbors):
    if len(neighbors) == 0:
        return 0
    ctn = 0
    return 0

def process_file(file_path, file_index):
    df = pd.read_csv(file_path)
    addresses = df['address'].unique()

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(get_transactions, address): address for address in addresses}

        for future in as_completed(futures):
            address = futures[future]
            try:
                transactions_df = future.result()
                if transactions_df is not None and not transactions_df.empty:
                    save_transactions_to_file(transactions_df, address)
                else:
                    print(f"No transactions found for address {address}")
            except SSLError as e:
                print(f"SSL Error occurred for address {address}: {e}")
                time.sleep(5)
            except Exception as e:
                print(f"Error occurred for address {address}: {e}")

restart_file_index = setup.idx['cth5_start_index']
while restart_file_index < setup.idx['cth5_end_index']:
    file_name = f'other_{restart_file_index}.csv'
    file_path = os.path.join(csv_path, file_name)

    if not os.path.exists(file_path):
        break
    process_file(file_path, restart_file_index)
    print(f"Processed transactions for {file_name}")
    restart_file_index += 1
