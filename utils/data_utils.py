import numpy as np
import h5py
import tensorflow as tf
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster

def load_data(seq_file, dist_file, train_ratio=0.8):
    """
    Load sequence features and QM-residue distances from HDF5 files,
    split into train and test using a ratio.

    Parameters
    ----------
    seq_file : str
        Path to the HDF5 file with sequence features.
    dist_file : str
        Path to the HDF5 file with distances and labels.
    train_ratio : float
        Ratio of training samples (default=0.8).

    Returns
    -------
    tuple
        (full_x1_data, full_x2_data,
         x1_train, x1_test,
         x2_train, x2_test,
         feature_names)
    """

    # --- Load sequence features ---
    with h5py.File(seq_file, 'r') as f:
        if 'trajectories' in f:
            full_x1_data = np.array(f['trajectories'])
        else:
            keys = list(f.keys())
            full_x1_data = np.array([f[k][:] for k in keys])

        print("full_x1_data shape:", full_x1_data.shape)

        n_samples = full_x1_data.shape[0]
        train_size = int(n_samples * train_ratio)

        x1_train = full_x1_data[:train_size]
        x1_test = full_x1_data[train_size:]

        print("x1_train shape:", x1_train.shape)
        print("x1_test shape:", x1_test.shape)

    # --- Load distances and labels ---
    with h5py.File(dist_file, 'r') as f:
        full_x2_data = f["distances"][:]
        print("full_x2_data shape:", full_x2_data.shape)

        x2_train = full_x2_data[:train_size]
        x2_test = full_x2_data[train_size:]

        print("x2_train shape:", x2_train.shape)
        print("x2_test shape:", x2_test.shape)

        # Labels
        pair_labels_f = f["labels"][:]
        feature_names = [
            label.decode() if isinstance(label, bytes) else label
            for label in pair_labels_f
        ]
        print("feature_names length:", len(feature_names))

    return (full_x1_data, full_x2_data,
            x1_train, x1_test,
            x2_train, x2_test,
            feature_names)
    
def cluster_and_aggregate_blocks_by_threshold(x2_data, feature_names, distance_threshold=0.2):
    """
    Cluster correlated features into blocks using hierarchical clustering
    and aggregate them into block-level features.

    Parameters
    ----------
    x2_data : np.ndarray
        Array of shape [N, T, F], where N is the number of samples,
        T is the number of time steps, and F is the number of features.
    feature_names : list of str
        List of feature names of length F.
    distance_threshold : float, optional (default=0.2)
        Correlation distance threshold for forming clusters. Lower values
        create more clusters, higher values create fewer clusters.

    Returns
    -------
    x2_blocks : np.ndarray
        Array of shape [N, T, n_blocks], where each block is the average
        of features grouped together by the clustering.
    blocks : list of list of int
        List of clusters, where each cluster is represented by a list
        of feature indices belonging to that block.
    """

    # Replace NaNs with 0.0
    x2_data = np.nan_to_num(x2_data, nan=0.0)

    B, T, F = x2_data.shape

    # Flatten to [samples, features]
    X_flat = x2_data.reshape(-1, F)

    # Compute correlation matrix
    corr_matrix = np.corrcoef(X_flat, rowvar=False)

    # Fill any remaining NaNs in corr_matrix
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

    # Convert correlation to distance
    distance_matrix = 1 - np.abs(corr_matrix)


    # Condensed distance matrix for linkage
    condensed_dist = squareform(distance_matrix, checks=False)

    # Hierarchical clustering
    Z = linkage(condensed_dist, method="average")

    # Cluster into blocks using distance threshold
    cluster_labels = fcluster(Z, t=distance_threshold, criterion='distance')

    blocks = []
    for block_id in np.unique(cluster_labels):
        indices = np.where(cluster_labels == block_id)[0].tolist()
        blocks.append(indices)

    print(f" Number of blocks: {len(blocks)}")
    for i, b in enumerate(blocks):
        block_feature_names = [feature_names[idx] for idx in b]
        print(f"Block {i}: {len(b)} features -> {block_feature_names}")

    # Aggregate: average each block over last axis
    block_features = []
    for block_feats in blocks:
        block_data = np.mean(x2_data[:, :, block_feats], axis=-1, keepdims=True)
        block_features.append(block_data)

    # Stack blocks [B, T, n_blocks]
    x2_blocks = np.concatenate(block_features, axis=-1)

    return x2_blocks, blocks
    
    
def compute_block_correlation(x2_blocks):
    """
    Compute the correlation matrix between block-aggregated features.

    Parameters
    ----------
    x2_blocks : np.ndarray
        Array of shape [N, T, n_blocks] containing aggregated block features.

    Returns
    -------
    corr_blocks : np.ndarray
        Correlation matrix of shape [n_blocks, n_blocks].
    """
    B, T, n_blocks = x2_blocks.shape
    X_flat = x2_blocks.reshape(-1, n_blocks)
    corr_blocks = np.corrcoef(X_flat, rowvar=False)
    return corr_blocks

def mask_zero_features(x1_data):
    """
    Mask features in x1_data that are entirely zero across all samples and timesteps.

    Parameters
    ----------
    x1_data : np.ndarray
        Array of shape [N, T, F], where N is the number of samples,
        T is the number of time steps, and F is the number of features.

    Returns
    -------
    masked_x1_input : np.ndarray
        Array of shape [N, T, F], where features that are entirely zero
        have been replaced with zeros, and non-zero features are retained.
    feature_mask : np.ndarray
        Boolean array of shape [F,] indicating which features are non-zero
        (True = feature kept, False = feature entirely zero).
    """

    # Step 1: Convert to tensor and compute mask
    x1_tensor = tf.convert_to_tensor(x1_data)
    mask_x1 = tf.reduce_all(tf.equal(x1_tensor, 0), axis=[0, 1])  # shape (features,)
    mask_x1 = tf.logical_not(mask_x1)  # keep non-zero features
    mask_x1 = tf.expand_dims(tf.expand_dims(mask_x1, 0), 0)  # shape (1, 1, features)

    # Step 2: Apply mask
    masked_x1_tensor = tf.where(mask_x1, x1_tensor, tf.zeros_like(x1_tensor))

    # Step 3: Convert back to NumPy
    masked_x1_input = masked_x1_tensor.numpy()

    return masked_x1_input, mask_x1.numpy().squeeze()

def aggregate_blocks_with_fixed_blocks(x2_data, blocks):
    """
    Aggregate features into predefined blocks by averaging over each block.

    Parameters
    ----------
    x2_data : np.ndarray
        Array of shape [N, T, F], where N is the number of samples,
        T is the number of time steps, and F is the number of features.
    blocks : list of list of int
        List of predefined blocks, where each block is a list of feature indices.

    Returns
    -------
    x2_blocks : np.ndarray
        Array of shape [N, T, n_blocks], where each block is the average
        of the features contained in that block.
    """
    block_features = []
    for block_feats in blocks:
        block_data = np.mean(x2_data[:, :, block_feats], axis=-1, keepdims=True)
        block_features.append(block_data)
    x2_blocks = np.concatenate(block_features, axis=-1)
    return x2_blocks
