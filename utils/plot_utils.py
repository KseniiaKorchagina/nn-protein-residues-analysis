import matplotlib
import matplotlib.pyplot as plt
import os
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import mlflow

def log_and_plot_correlations(x2_data, corr_blocks, run_id, output_dir="outputs", prefix="X2"):
    """
    Plot and log correlation matrices (block-averaged and raw features) to MLflow.

    Parameters
    ----------
    x2_data : np.ndarray
        Original data of shape [N, T, F], where F is the number of features.
    corr_blocks : np.ndarray
        Correlation matrix of block-averaged features, shape [n_blocks, n_blocks].
    run_id : str
        MLflow run ID for saving artifacts.
    output_dir : str, optional
        Directory to save plots and text files (default="outputs").
    prefix : str, optional
        Prefix for filenames of saved plots and text files (default="X2").
    """
    os.makedirs(output_dir, exist_ok=True)

    # --- Plot block correlation matrix ---
    plt.figure(figsize=(8, 6))
    plt.imshow(corr_blocks, cmap="viridis", aspect="auto")
    plt.colorbar()
    plt.title("Correlation Matrix of Block-Averaged Features")
    filename_blocks = os.path.join(output_dir, f"{prefix}_corr_blocks_{run_id}.png")
    plt.savefig(filename_blocks, dpi=300)
    plt.close()
    mlflow.log_artifact(filename_blocks)

    # --- Plot raw feature correlation matrix ---
    corr = np.corrcoef(x2_data.reshape(-1, x2_data.shape[-1]).T)
    plt.figure(figsize=(10, 8))
    plt.imshow(corr, cmap="viridis", aspect="auto")
    plt.colorbar()
    plt.title("Correlation Matrix of Raw Features")
    filename_raw = os.path.join(output_dir, f"{prefix}_corr_{run_id}.png")
    plt.savefig(filename_raw, dpi=300)
    plt.close()
    mlflow.log_artifact(filename_raw)

    # --- Save numeric correlation matrices ---
    txt_blocks = os.path.join(output_dir, f"{prefix}_corr_blocks_{run_id}.txt")
    txt_raw = os.path.join(output_dir, f"{prefix}_corr_{run_id}.txt")
    np.savetxt(txt_blocks, corr_blocks, fmt="%.6f")
    np.savetxt(txt_raw, corr, fmt="%.6f")
    mlflow.log_artifact(txt_blocks)
    mlflow.log_artifact(txt_raw)

    print(f"Correlation matrices and plots saved in '{output_dir}' and logged to MLflow")

def plot_correlation_matrix(matrix, title, output_dir="outputs", filename=None, run_id=None, cmap="viridis"):
    """
    Plot a correlation matrix and optionally log it to MLflow.

    Parameters
    ----------
    matrix : np.ndarray
        The correlation matrix to plot.
    title : str
        Title of the plot.
    output_dir : str, optional
        Directory to save the plot (default="outputs").
    filename : str, optional
        Filename for the saved plot. If None, a default name is generated.
    run_id : str or int, optional
        MLflow run ID to include in filename and for logging.
    cmap : str, optional
        Matplotlib colormap (default="viridis").
    """
    os.makedirs(output_dir, exist_ok=True)

    if filename is None:
        filename = f"correlation_matrix_{run_id}.png" if run_id else "correlation_matrix.png"
    full_path = os.path.join(output_dir, filename)

    plt.figure(figsize=(8, 6))
    plt.imshow(matrix, cmap=cmap, aspect="auto")
    plt.colorbar()
    plt.title(title)
    plt.savefig(full_path, dpi=300)
    plt.close()

    if run_id:
        mlflow.log_artifact(full_path)

    print(f"Correlation matrix plot saved: {full_path}")

def plot_train_val_metrics(history, output_dir="outputs", run_id=None):
    """
    Plot training and validation accuracy and loss on the same figure.

    Parameters
    ----------
    history : tensorflow.keras.callbacks.History
        History object returned by model.fit().
    output_dir : str, optional
        Directory to save the plot (default="outputs").
    run_id : str or int, optional
        Run identifier for filename uniqueness.
    """
    os.makedirs(output_dir, exist_ok=True)

    history_dict = history.history
    train_acc = history_dict.get('accuracy', [])
    val_acc = history_dict.get('val_accuracy', [])
    train_loss = history_dict.get('loss', [])
    val_loss = history_dict.get('val_loss', [])
    epochs = range(1, len(train_acc) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_acc, 'bo-', label='Training Accuracy')
    plt.plot(epochs, val_acc, 'b--', label='Validation Accuracy')
    plt.plot(epochs, train_loss, 'ro-', label='Training Loss')
    plt.plot(epochs, val_loss, 'r--', label='Validation Loss')
    plt.title('Training and Validation Accuracy & Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy / Loss')
    plt.ylim(0, 2)
    plt.legend()
    plt.grid(True)

    filename = f"train_val_metrics_{run_id}.png" if run_id else "train_val_metrics.png"
    full_path = os.path.join(output_dir, filename)
    plt.savefig(full_path, dpi=300)
    plt.close()

    # Log to MLflow
    mlflow.log_artifact(full_path)
    print(f"Training/validation metrics plot saved and logged: {full_path}")

def plot_block_fi(df_pfi, run_id=None, output_dir="outputs", top_n=15):
    """
    Plot the top block feature importances and log to MLflow.

    Parameters
    ----------
    df_pfi : pd.DataFrame
        DataFrame from `permutation_feature_importance_with_blocks` with columns ["Block", "Importance"].
    run_id : str or int, optional
        MLflow run ID for logging.
    output_dir : str, optional
        Directory to save the plot (default="outputs").
    top_n : int, optional
        Number of top blocks to plot.
    """
    os.makedirs(output_dir, exist_ok=True)

    df_top = df_pfi.head(top_n).copy()

    # Normalize importance for coloring
    norm = Normalize(vmin=df_top["Importance"].min(), vmax=df_top["Importance"].max())
    cmap = matplotlib.colormaps['coolwarm']
    colors = [cmap(norm(imp)) for imp in df_top["Importance"]]

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(df_top["Block"][::-1], df_top["Importance"][::-1], color=colors[::-1])
    ax.set_xlabel("Mean Decrease in Accuracy")
    ax.set_title(f"Top {top_n} Block Permutation Feature Importance")

    # Add colorbar
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label("Importance")

    plt.tight_layout()
    filename = f"block_importance_top{top_n}_{run_id}.png" if run_id else f"block_importance_top{top_n}.png"
    full_path = os.path.join(output_dir, filename)
    plt.savefig(full_path, dpi=300)
    plt.close()

    if run_id:
        mlflow.log_artifact(full_path)

    print(f"FI plot saved: {full_path}")
