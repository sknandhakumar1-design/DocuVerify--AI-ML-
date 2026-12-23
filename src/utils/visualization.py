"""
DocuGuard AI - Visualization Utilities
=======================================

Functions for plotting training curves, confusion matrices,
Grad-CAM overlays, and other visual outputs.

Usage:
    from src.utils.visualization import plot_training_history, plot_confusion_matrix
    
    plot_training_history(history, save_path="results/training_curves.png")
    plot_confusion_matrix(y_true, y_pred, labels=["Authentic", "Tampered"])
"""

import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (for servers/Colab)
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

# Set consistent style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (14, 5),
) -> None:
    """
    Plot training & validation loss and accuracy curves.
    
    Args:
        history: Dict with keys like 'train_loss', 'val_loss', 
                'train_acc', 'val_acc'. Each value is a list of 
                per-epoch values.
        save_path: Path to save the plot. If None, displays interactively.
        figsize: Figure size (width, height) in inches.
    
    Example:
        >>> history = {
        ...     'train_loss': [0.8, 0.5, 0.3],
        ...     'val_loss': [0.9, 0.6, 0.4],
        ...     'train_acc': [0.6, 0.75, 0.85],
        ...     'val_acc': [0.55, 0.7, 0.8],
        ... }
        >>> plot_training_history(history, save_path="training.png")
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    epochs = range(1, len(history.get('train_loss', [])) + 1)
    
    # --- Loss Plot ---
    ax1 = axes[0]
    if 'train_loss' in history:
        ax1.plot(epochs, history['train_loss'], 'b-o', label='Training Loss',
                 markersize=3, linewidth=1.5)
    if 'val_loss' in history:
        ax1.plot(epochs, history['val_loss'], 'r-o', label='Validation Loss',
                 markersize=3, linewidth=1.5)
    ax1.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # --- Accuracy Plot ---
    ax2 = axes[1]
    if 'train_acc' in history:
        ax2.plot(epochs, history['train_acc'], 'b-o', label='Training Accuracy',
                 markersize=3, linewidth=1.5)
    if 'val_acc' in history:
        ax2.plot(epochs, history['val_acc'], 'r-o', label='Validation Accuracy',
                 markersize=3, linewidth=1.5)
    ax2.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Training history plot saved to {save_path}")
    
    plt.close(fig)


def plot_confusion_matrix(
    y_true: Union[List, np.ndarray],
    y_pred: Union[List, np.ndarray],
    labels: List[str],
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (8, 6),
    normalize: bool = True,
) -> None:
    """
    Plot a confusion matrix heatmap.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        labels: Class names for axis labels.
        save_path: Path to save the plot.
        figsize: Figure size.
        normalize: If True, show percentages instead of counts.
    
    Example:
        >>> plot_confusion_matrix(
        ...     y_true=[0, 1, 1, 0, 1],
        ...     y_pred=[0, 1, 0, 0, 1],
        ...     labels=["Authentic", "Tampered"],
        ...     save_path="confusion_matrix.png"
        ... )
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm_display = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2%'
    else:
        cm_display = cm
        fmt = 'd'
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        cbar_kws={'shrink': 0.8},
    )
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {save_path}")
    
    plt.close(fig)


def overlay_heatmap(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = None,
) -> np.ndarray:
    """
    Overlay a Grad-CAM heatmap on the original image.
    
    This is used in the forgery detection module to show WHERE
    the model detected potential tampering in the document.
    
    Args:
        original_image: Original image (RGB, uint8).
        heatmap: Activation heatmap (single channel, float 0-1).
        alpha: Transparency of the heatmap overlay (0=invisible, 1=opaque).
        colormap: OpenCV colormap constant. Defaults to COLORMAP_JET.
    
    Returns:
        Blended image with heatmap overlay (RGB, uint8).
    
    Example:
        >>> overlay = overlay_heatmap(original, gradcam_output, alpha=0.4)
        >>> cv2.imwrite("explanation.jpg", overlay)
    """
    import cv2
    
    if colormap is None:
        colormap = cv2.COLORMAP_JET
    
    # Resize heatmap to match original image
    h, w = original_image.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    
    # Normalize heatmap to 0-255
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    
    # Apply colormap (creates a BGR image)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Blend original and heatmap
    if len(original_image.shape) == 2:
        original_image = cv2.cvtColor(original_image, cv2.COLOR_GRAY2RGB)
    
    blended = cv2.addWeighted(
        original_image, 1 - alpha,
        heatmap_colored, alpha,
        0,
    )
    
    return blended


def plot_ela_comparison(
    original_image: np.ndarray,
    ela_image: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (12, 5),
) -> None:
    """
    Plot original image side-by-side with its ELA (Error Level Analysis).
    
    ELA highlights regions with different compression levels,
    which may indicate tampering in a document.
    
    Args:
        original_image: Original image (RGB).
        ela_image: ELA-processed image (RGB or grayscale).
        save_path: Path to save the plot.
        figsize: Figure size.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    axes[0].imshow(original_image)
    axes[0].set_title('Original Image', fontsize=13, fontweight='bold')
    axes[0].axis('off')
    
    if len(ela_image.shape) == 2:
        axes[1].imshow(ela_image, cmap='hot')
    else:
        axes[1].imshow(ela_image)
    axes[1].set_title('Error Level Analysis (ELA)', fontsize=13, fontweight='bold')
    axes[1].axis('off')
    
    plt.suptitle(
        'Bright regions in ELA may indicate tampering',
        fontsize=11, style='italic', color='gray',
    )
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"ELA comparison saved to {save_path}")
    
    plt.close(fig)


def plot_anomaly_scores(
    scores: np.ndarray,
    threshold: float,
    labels: Optional[np.ndarray] = None,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (10, 5),
) -> None:
    """
    Plot anomaly scores with threshold line.
    
    Points above the threshold are flagged as anomalies.
    
    Args:
        scores: Array of anomaly scores.
        threshold: Decision threshold for anomaly classification.
        labels: Optional ground truth labels (0=normal, 1=anomaly).
        save_path: Path to save the plot.
        figsize: Figure size.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    x = range(len(scores))
    
    if labels is not None:
        # Color by ground truth
        normal_mask = labels == 0
        anomaly_mask = labels == 1
        ax.scatter(
            np.array(x)[normal_mask], scores[normal_mask],
            c='steelblue', alpha=0.6, s=20, label='Normal',
        )
        ax.scatter(
            np.array(x)[anomaly_mask], scores[anomaly_mask],
            c='crimson', alpha=0.8, s=30, label='Anomaly',
        )
    else:
        ax.scatter(x, scores, c='steelblue', alpha=0.6, s=20)
    
    # Threshold line
    ax.axhline(
        y=threshold, color='red', linestyle='--', linewidth=1.5,
        label=f'Threshold ({threshold:.3f})',
    )
    
    ax.set_xlabel('Transaction Index', fontsize=12)
    ax.set_ylabel('Anomaly Score', fontsize=12)
    ax.set_title('Anomaly Detection Results', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Anomaly scores plot saved to {save_path}")
    
    plt.close(fig)


def plot_roc_curve(
    y_true: Union[List, np.ndarray],
    y_scores: Union[List, np.ndarray],
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (8, 6),
) -> float:
    """
    Plot ROC curve and return AUC score.
    
    Args:
        y_true: Ground truth binary labels.
        y_scores: Predicted probabilities for the positive class.
        save_path: Path to save the plot.
        figsize: Figure size.
    
    Returns:
        AUC-ROC score (float between 0 and 1).
    """
    from sklearn.metrics import roc_curve, auc
    
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(
        fpr, tpr, 'b-', linewidth=2,
        label=f'ROC Curve (AUC = {roc_auc:.4f})',
    )
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random')
    ax.fill_between(fpr, tpr, alpha=0.1, color='blue')
    
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curve', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"ROC curve saved to {save_path} (AUC = {roc_auc:.4f})")
    
    plt.close(fig)
    
    return roc_auc
