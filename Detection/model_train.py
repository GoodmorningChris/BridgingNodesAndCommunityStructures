from typing import List, Tuple, Dict
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
from sklearn.feature_selection import SelectFromModel
from sklearn.preprocessing import StandardScaler
from imblearn.combine import SMOTETomek

from features import feature_functions, FeatureScaler, weighted_features
from evaluation import evaluate_with_custom_metrics

def build_feature_matrix(addresses: List[str], important_indices: List[int]):
    X = [weighted_features(addr, important_indices) for addr in addresses]
    return X

def prepare_dataset(labeled: List[str], normal: List[str], important_indices: List[int]):
    print("Preparing dataset...")
    X, y, addr_list = [], [], []
    for addr in labeled:
        X.append(weighted_features(addr, important_indices))
        y.append(1)
        addr_list.append(addr)
    for addr in normal:
        X.append(weighted_features(addr, important_indices))
        y.append(0)
        addr_list.append(addr)

    scaler = FeatureScaler()
    X_scaled = scaler.fit_transform(X, feature_functions)  # standardize
    return np.array(X_scaled), np.array(y), addr_list, scaler

def train_model(X, y, addr_list, callbacks, pos_weight_scale: float):
    print("Training model...")
    X_train, X_test, y_train, y_test, addr_train, addr_test = train_test_split(
        X, y, addr_list, test_size=0.2, random_state=42, stratify=y
    )

    # Rebalance with SMOTETomek
    sampler = SMOTETomek(sampling_strategy={0: len(y_train), 1: int(len(y_train) * 1.5)})
    X_train_res, y_train_res = sampler.fit_resample(X_train, y_train)

    lgb_model = lgb.LGBMClassifier(
        boosting_type='goss',
        num_leaves=127,
        max_depth=9,
        learning_rate=0.005,
        n_estimators=2000,
        reg_alpha=1.5,
        reg_lambda=2.0,
        scale_pos_weight=pos_weight_scale,
        min_data_in_leaf=30,
        callbacks=callbacks,
        class_weight={0: 1, 1: int(pos_weight_scale)}
    )

    model = Pipeline([
        ('scaler', StandardScaler()),
        ('feature_selector', SelectFromModel(lgb.LGBMClassifier(n_estimators=50))),
        ('classifier', lgb_model)
    ])

    model.fit(X_train_res, y_train_res)

    print("\nModel Evaluation:")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    print("Average Precision:", average_precision_score(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_pred))
    y_scores = model.predict_proba(X_test)[:, 1]

    # Use the correct test address list here (addr_test)
    evaluate_with_custom_metrics(
        y_true=y_test,
        y_score=y_scores,
        address_list=addr_test,
        transaction_dfs=globals().get('transaction_dfs', {}),
        threshold=0.5
    )

    return model, y_scores, (X_test, y_test, addr_test)

def predict_ml_nodes(model, addresses: List[str], scaler: FeatureScaler, important_indices: List[int], threshold=0.5):
    print("Predicting laundering nodes...")
    feats = [weighted_features(addr, important_indices) for addr in addresses]
    feats_scaled = scaler.transform(feats)
    scores = model.predict_proba(feats_scaled)[:, 1]
    y_pred = (scores >= threshold).astype(int)
    ml_nodes = [addr for addr, pred in zip(addresses, y_pred) if pred == 1]
    print(f"Predicted laundering addresses: {len(ml_nodes)}")
    return ml_nodes, scores
