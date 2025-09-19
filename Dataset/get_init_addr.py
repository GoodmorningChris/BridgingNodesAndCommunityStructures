import pandas as pd

df_a = pd.read_csv('AlphaHomora/accounts-hacker.csv')

heist_mask = df_a['label'] == 'heist'
heist_addresses = df_a[heist_mask][['address']]
heist_addresses.to_csv('UpbitHack/label.csv', index=False)

exclude_addresses = set(heist_addresses['address'])

remaining_a = df_a[~heist_mask][['address']]

df_b = pd.read_csv('UpbitHack/all-address.csv')

filtered_b = df_b[~df_b['address'].isin(exclude_addresses)][['address']]

pd.concat([remaining_a, filtered_b]).to_csv('UpbitHack/label.csv', index=False)