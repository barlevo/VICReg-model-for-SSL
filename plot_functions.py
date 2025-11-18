"""
Plotting functions for visualizing VICReg training results and embeddings.
"""
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as mpatches


CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

def plot_VICReg_by_loss(train_objectives_losses, test_objectives_losses, title="Train and Test Losses Through Epochs"):
    """
    Plot VICReg training and test losses across epochs.
    
    Args:
        train_objectives_losses: List of tuples (total, inv, var, cov) for each epoch
        test_objectives_losses: List of tuples (total, inv, var, cov) for each epoch
        title: Overall plot title
    """
    number_of_epoch = len(train_objectives_losses)
    epochs_list = list(range(1, number_of_epoch + 1))
    titles = ["Total Loss", "Invariance Loss", "Variance Loss", "Covariance Loss"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for i in range(4):
        train_losses = [losses[i] for losses in train_objectives_losses]
        test_losses = [losses[i] for losses in test_objectives_losses]

        ax = axes[i]
        ax.plot(epochs_list, train_losses, label="Train", marker='o', color='blue')
        ax.plot(epochs_list, test_losses, label="Test", marker='x', color='red')

        ax.set_title(titles[i])
        ax.set_xlabel("Epoch")
        ax.set_ylabel(f"Average {titles[i]}")
        ax.grid(True)
        ax.legend(loc='upper right')

    fig.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

def plot_dimensionality_reduction(Y_reduced_pca, Y_reduced_tsne, labels, plot_path):
    """
    Plot PCA and t-SNE dimensionality reduction visualizations.
    
    Args:
        Y_reduced_pca: 2D PCA embeddings
        Y_reduced_tsne: 2D t-SNE embeddings
        labels: Class labels for coloring
        plot_path: Path to save the plot
    """
    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(14, 5))
    Y_reduced = [Y_reduced_pca, Y_reduced_tsne]
    titles = ['PCA of CIFAR10 Test Data', 't-SNE of CIFAR10 Test Data']
    for i in range(2):
        scatter = axs[i].scatter(Y_reduced[i][:, 0], Y_reduced[i][:, 1], c=labels, cmap='tab10', s=2)
        cbar = fig.colorbar(scatter, ax=axs[i], ticks=range(10))
        cbar.ax.set_yticklabels(CIFAR10_CLASSES)
        axs[i].set_xlabel('Component 1')
        axs[i].set_ylabel('Component 2')
        axs[i].set_title(titles[i])
    plt.savefig(plot_path, format='png')
    plt.show()
    plt.close()

    print(f"Plot saved as:'{plot_path}'")


def plot_embedding(embedding, labels, title):
    """
    Plot 2D embeddings colored by class labels.
    
    Args:
        embedding: 2D embedding array (N, 2)
        labels: Class labels for coloring (N,)
        title: Plot title
    """
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap='tab10', s=10)
    handles, _ = scatter.legend_elements()
    legend_labels = [CIFAR10_CLASSES[i] for i in range(10)]
    plt.legend(handles, legend_labels, title="Classes", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title(title)
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_linear_prober_accuracy(accuracies, title="Linear Prober Accuracy per Epoch"):
    """
    Plot linear probe training accuracy across epochs.
    
    Args:
        accuracies: List of accuracy values per epoch
        title: Plot title
    """
    epochs = range(1, len(accuracies) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, accuracies, marker='o', color='green')
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Train Accuracy (%)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_pca_novar(embedding, labels, title="PCA of VICReg w/o Variance Term"):
    """
    Plot PCA visualization for no-variance ablation study.
    
    Args:
        embedding: 2D PCA embedding array (N, 2)
        labels: Class labels for coloring (N,)
        title: Plot title
    """
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        embedding[:, 0], embedding[:, 1],
        c=labels, cmap='tab10', s=10
    )

    handles, _ = scatter.legend_elements()
    legend_labels = [CIFAR10_CLASSES[i] for i in range(10)]
    plt.legend(handles, legend_labels, title="Classes", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title(title)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_top_anomalies(scores, dataset, top_k=7, title="Top Anomalies"):
    """
    Plot the top_k most anomalous images from the dataset based on scores.

    Args:
        scores: Anomaly scores array (higher = more anomalous)
        dataset: Dataset of images
        top_k: Number of top anomalies to show
        title: Title of the plot
    """
    indices = np.argsort(scores)[-top_k:][::-1]

    plt.figure(figsize=(15, 2))
    for i, idx in enumerate(indices):
        image, _ = dataset[idx]
        img_np = image.permute(1, 2, 0).numpy()

        plt.subplot(1, top_k, i + 1)
        plt.imshow(img_np, cmap='gray' if img_np.shape[2] == 1 else None)
        plt.title(f"Score: {scores[idx]:.2f}")
        plt.axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_retrieval(dataset, query_idx, neighbors, title):
    """
    Plot retrieval results showing query image and retrieved neighbors.
    
    Args:
        dataset: Dataset containing images
        query_idx: Index of query image
        neighbors: List of neighbor indices
        title: Plot title
    """
    fig, axes = plt.subplots(1, len(neighbors) + 1, figsize=(12, 2))
    query_img, _ = dataset[query_idx]
    axes[0].imshow(np.transpose(query_img.numpy(), (1, 2, 0)))
    axes[0].set_title("Query")
    axes[0].axis("off")

    for i, idx in enumerate(neighbors):
        img, _ = dataset[idx]
        axes[i + 1].imshow(np.transpose(img.numpy(), (1, 2, 0)))
        axes[i + 1].set_title(f"Top {i+1}")
        axes[i + 1].axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()
