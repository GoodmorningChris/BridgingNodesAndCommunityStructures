# BridgingNodesAndCommunityStructures

Research codebase for detecting **bridging nodes** and analyzing **community structures** in Ethereum transaction networks, and for training a **laundering-address detector** with graph- and behavior-based features.

## Structure

Below is an annotated map of the repository layout:
# BridgingNodesAndCommunityStructures

Research codebase for detecting **bridging nodes** and analyzing **community structures** in Ethereum transaction networks, and for training a **laundering-address detector** with graph- and behavior-based features.

## Structure

Below is an annotated map of the repository layout:

```text
BridgingNodesAndCommunityStructures/
│
├── Community/                                # Community & bridge analysis (igraph-based)
│   ├── single_features/
│   │   ├── bridge_analysis.py                # Standalone bridge-node analysis utilities
│   │   ├── community_analysis.py             # Standalone community metrics utilities
│   │   └── shared_outflow.py                 # Standalone shared outflow target discovery
│   ├── utils/
│   │   └── io_utils.py                       # Common I/O helpers (CSV, paths, etc.)
│   ├── config.py                             # Paths, thresholds, and analysis settings
│   ├── data_loading.py                       # Load labeled/benign address lists and tx CSVs
│   ├── graph_build.py                        # Build igraph graphs and edge lists
│   ├── picture.py                            # Plotting/figure helpers (optional)
│   ├── print_result.py                       # Pretty-printing helpers for results
│   └── run_pipeline.py                       # Entry point: community detection + bridges + shared-outflow
│
├── Detection/                                # Laundering address detection pipeline (networkx + ML)
│   ├── config.py                             # Paths, model/training configs
│   ├── data_loading.py                       # Load address lists and per-address tx CSVs
│   ├── evalution.py                          # Evaluation metrics (AUC-PR / MCR / M)
│   ├── features.py                           # Feature functions (graph, temporal, behavioral)
│   ├── graph_build.py                        # Build NetworkX graphs and subgraphs
│   ├── model_train.py                        # Train/evaluate model; predict laundering nodes
│   └── run_pipeline.py                       # Entry point: train model + predict + structural comparison
│
├── Dataset/
│   ├── AlphaHomora/                          # Dataset placeholder
│   ├── CryptopiaHacker/                      # Dataset placeholder (contains label.csv/benign.csv)
│   └── PlusTokenPonzi/                       # Dataset placeholder
│   ├── config.json                           # Optional dataset configuration
│   ├── get_data_transa.py                    # Fetch and prepare per-address tx data
│   └── get_init_addr.py                      # Prepare initial address seeds
│
├── main.py                                   # Optional convenience launcher
└── venv/                                     # Local virtual environment (not required)
```

## What the Two Pipelines Do

- **Community/** (igraph):
  - Builds a transaction subgraph around labeled/benign seed addresses.
  - Detects **bridge candidates** (nodes connecting laundering ↔ non-laundering).
  - Runs **Louvain community detection** on the laundering+bridge subgraph.
  - Reports **community statistics** (density, average degree, clustering).
  - Detects **shared outflow targets** (targets with ≥ *k* distinct senders from laundering set).
  - Saves CSV reports: address stats, communities, shared outflows, bridge info.

- **Detection/** (NetworkX + ML):
  - Extracts graph, temporal, and behavioral **features** for addresses.
  - Trains a LightGBM-based model with class-imbalance handling (SMOTETomek).
  - Evaluates with classification metrics and custom metrics:
    - **AUC-PR (Average Precision)**  
    - **MCR** (number of correctly detected laundering addresses)  
    - **M** (ratio of detected laundering amount over total laundering amount)
  - Builds a **detected subgraph** and compares with the ground truth using structural similarity metrics.

## Data Expectations

- `Dataset/CryptopiaHacker/label.csv` — column `address` with laundering addresses  
- `Dataset/CryptopiaHacker/benign.csv` — column `address` with benign addresses  
- Per-address transaction CSVs stored in the configured dataset directory:
  - Required columns: `from`, `to`, `timeStamp`, `value`
  - `timeStamp` in seconds; `value` in Wei (or ETH if normalization is disabled)

## Configuration

Both pipelines use a `config.py` file to specify:
- Paths to input data
- ETH normalization flag (`divide by 1e18`)
- Thresholds (e.g. minimum senders for shared outflow detection)
- Output CSV filenames
- Model hyperparameters (Detection/)

## Outputs

Typical CSV outputs (Community/):
- `c_address_stats.csv` — counts of initial, neighbor, total addresses
- `a_community_stats.csv` — per-community density, degree, clustering coefficient
- `c2_shared_outflow_targets.csv` — shared outflow targets and sender counts
- `a_bridging_nodes.csv` — bridge candidates and whether they connect multiple communities

Detection/ additionally prints:
- Classification report (precision/recall/F1)
- Average Precision & ROC-AUC
- Custom metrics (AUC-PR / MCR / M)
- Subgraph similarity metrics (node/edge retention, LCC ratio, path length diff, degree KL-divergence, community NMI)

## Environment


### Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install pandas numpy tqdm python-igraph networkx scipy scikit-learn imbalanced-learn lightgbm

cd Community
python run_pipeline.py

cd Detection
python run_pipeline.py
