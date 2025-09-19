import warnings
from lightgbm import log_evaluation, early_stopping

warnings.filterwarnings('ignore')

# ====== Paths / Configuration ======
LABEL_FILE = 'CryptopiaHacker/label.csv'
NORMAL_FILE = 'CryptopiaHacker/benign.csv'
DATASET_DIR = "C_datasets"
TRANS_PATH = DATASET_DIR

# LightGBM callbacks
CALLBACKS = [log_evaluation(period=100), early_stopping(stopping_rounds=30)]

HIGH_RISK_CONTRACTS = [
    '0x7a3d5d49d64e57dbd6fbb21df7202bd3ee7a2253','0x77777feddddffc19ff86db637967013e6c6a116c',
    '0xdd4c48c0b24039969fc16d1cdf626eab821d3384','0xdd4c48c0b24039969fc16d1cdf626eab821d3384',
    '0x94a1b5cdb22c43faab4abeb5c74999895464ddaf','0x8589427373d6d84e98730d7795d8f6f8731fda16',
    '0xfeed25fc6eae234c5eefb3891ca18bd4312a746f','0x37341cbb14c5f128a70b149726ad8b2ce6f4c793',
    '0x910cbd523d972eb0a6f4cae4618ad62622b39dbf','0x47ce0c6ed5b0ce3d3a51fdb1c52dc66a7c3c2936',
    '0x12d66f87a04a9e220743712ce6d9bb1b5616b8fc','0x3efa30704d2b8bbac821307230376556cf8cc39e',
    '0xa160cdab225685da1d56aa342ad8841c3b53f291','0x722122df12d4e14e13ac3b6895a86e84145b6967',
    '0x905b63fff465b9ffbf41dea908ceb12478ec7601','0xdd4c48c0b24039969fc16d1cdf626eab821d3384',
]

IMPORTANT_FEATURE_INDICES = [0, 1, 9, 15, 17, 20]
