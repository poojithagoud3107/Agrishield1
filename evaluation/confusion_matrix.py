"""Confusion matrix visualization and export module.

Academic Project: Crop and Fertilizer Recommendation Using Hidden Naive Bayes
Author / Role: Senior ML Engineer & Academic Mentor
"""

import os
from typing import List
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np


def plot_and_save_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: str,
    title: str = "Confusion Matrix",
    cmap: str = "Blues"
) -> str:
    """Plots a confusion matrix and saves it to a high-resolution PNG file.
    
    Args:
        cm: 2D numpy array confusion matrix.
        class_names: List of class labels.
        output_path: Target PNG file path.
        title: Title of the chart.
        cmap: Matplotlib colormap name.
        
    Returns:
        Absolute output file path.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cm = np.asarray(cm)
    n_classes = len(class_names)

    # Dynamic figure size depending on number of classes
    fig_size = max(7, min(14, n_classes * 0.6))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85), dpi=150)

    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Sample Count", rotation=-90, va="bottom", fontsize=10)

    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Class",
        xlabel="Predicted Class"
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=8 if n_classes > 12 else 9)
    plt.setp(ax.get_yticklabels(), fontsize=8 if n_classes > 12 else 9)

    # Annotate cells with counts
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(n_classes):
        for j in range(n_classes):
            val = int(cm[i, j])
            # Only annotate if non-zero or small matrix to avoid visual clutter
            if val > 0 or n_classes <= 8:
                ax.text(
                    j, i, f"{val}",
                    ha="center", va="center",
                    color="white" if val > thresh else "black",
                    fontsize=7 if n_classes > 15 else 9
                )

    fig.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    return os.path.abspath(output_path)
