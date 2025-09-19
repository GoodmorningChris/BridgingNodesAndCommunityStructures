import pandas as pd
import numpy as np

# Read files
community_df = pd.read_csv('community_stats.csv')
shared_df = pd.read_csv('shared_outflow_targets.csv')
bridge_df = pd.read_csv('bridging_nodes.csv')

print("=== Community Structure Statistics ===")
total_communities = len(community_df)
avg_size = community_df['num_nodes'].mean()
max_size = community_df['num_nodes'].max()
min_size = community_df['num_nodes'].min()

avg_density = community_df['density'].mean()
avg_clustering = community_df['clustering_coeff'].mean()

print(f"Total number of communities: {total_communities}")
print(f"Average community size: {avg_size:.2f}, max: {max_size}, min: {min_size}")
print(f"Average community density: {avg_density:.4f}")
print(f"Average community clustering coefficient: {avg_clustering:.4f}")

print("\n=== Shared Outflow Address Statistics (≥3 laundering addresses jointly transfer) ===")
total_shared_targets = len(shared_df)
max_senders = shared_df['num_senders'].max()
mean_senders = shared_df['num_senders'].mean()

print(f"Number of shared outflow addresses: {total_shared_targets}")
print(f"Maximum number of senders: {max_senders}")
print(f"Average number of senders: {mean_senders:.2f}")

print("\n=== Bridging Node Statistics ===")
bridge_df = bridge_df.dropna(subset=['address'])  # Clean empty rows
total_bridges = len(bridge_df)
multi_comm_bridges = bridge_df['multi_community'].sum()
multi_comm_ratio = multi_comm_bridges / total_bridges if total_bridges else 0

print(f"Total number of bridging nodes: {total_bridges}")
print(f"Bridging nodes connecting multiple communities: {multi_comm_bridges}")
print(f"Proportion of multi-community bridging nodes: {multi_comm_ratio:.2%}")
