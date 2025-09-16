import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
import mlflow

def feature_importance_with_blocks(
    model, x1, x2, y_true, blocks, x2_feature_names=None, metric=accuracy_score
):
    """
    Compute feature importance (FI) for predefined blocks of x2 features
    by zeroing out each block and measuring drop in performance.

    Parameters
    ----------
    model : keras.Model
        Trained combined model.
    x1 : np.ndarray
        Input 1 (kept unchanged).
    x2 : np.ndarray
        Input 2, shape [B, T, F2].
    y_true : np.ndarray
        True labels.
    blocks : list of list of int
        Predefined feature blocks (lists of indices).
    x2_feature_names : list of str, optional
        Names of features for x2 (for printing).
    metric : callable, optional
        Function to evaluate predictions (default=accuracy_score).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ["Block", "Importance"], sorted descending by importance.
    """
    B, T, F2 = x2.shape
    print(f"X2 shape: (B={B}, T={T}, F2={F2})")

    # Print block info
    print(f"\nUsing {len(blocks)} predefined blocks:")
    for idx, block in enumerate(blocks):
        names = [x2_feature_names[f] if x2_feature_names else f"x2_feat{f}" for f in block]
        print(f"Block {idx+1}: {names}")

    # Compute baseline metric
    baseline_preds = model.predict([x1, x2])
    baseline_score = metric(y_true, np.argmax(baseline_preds, axis=1))
    print(f"\nBaseline score (no masking): {baseline_score:.4f}")

    results = []

    # Zero out each block one by one
    for idx, block in enumerate(blocks):
        x2_masked = x2.copy()
        x2_masked[:, :, block] = 0.0  # zero the features in the block

        y_pred = model.predict([x1, x2_masked])
        score = metric(y_true, np.argmax(y_pred, axis=1))
        drop = baseline_score - score

        block_name = f"Block_{idx+1}"
        results.append((block_name, drop))

        print(f"Block {idx+1} drop: {drop:.4f}")

    # Sort by importance descending
    results.sort(key=lambda x: x[1], reverse=True)
    df = pd.DataFrame(results, columns=["Block", "Importance"])
    print("\nTop blocks:")
    print(df.head(35).to_string(index=False))

    return df
