"""
Clustering evaluation for VICReg representations using KMeans and t-SNE visualization.
"""
from sklearn.cluster import KMeans, TSNE
from sklearn.metrics import silhouette_score 
import matplotlib.pyplot as plt
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
import torch
from config import ENCODER_DIM, DEVICE, ENCODER_Q1_PATH, ENCODER_Q5_PATH
from models import Encoder
from torchvision import transforms


def extract_representations(encoder, dataset, batch_size=256):
    """
    Extract feature representations from dataset using encoder.
    
    Args:
        encoder: Pre-trained encoder model
        dataset: Dataset to extract features from
        batch_size: Batch size for extraction
        
    Returns:
        Tensor of features with shape (N, D)
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    features = []

    encoder.eval()
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(DEVICE)
            z = encoder(x)
            features.append(z.cpu())

    return torch.cat(features, dim=0)


def plot_tsne_with_labels(features, cluster_labels, true_labels, cluster_centers, title_prefix):
    """
    Plot t-SNE visualization comparing cluster assignments vs true class labels.
    
    Args:
        features: Feature array (N, D)
        cluster_labels: Predicted cluster labels (N,)
        true_labels: True class labels (N,)
        cluster_centers: Cluster center coordinates (k, D)
        title_prefix: Prefix for plot titles
    """
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    features_2d = tsne.fit_transform(features)
    centers_2d = tsne.fit_transform(cluster_centers)

    fig, axs = plt.subplots(1, 2, figsize=(14, 5))

    axs[0].scatter(features_2d[:, 0], features_2d[:, 1], c=cluster_labels, cmap='tab10', s=5, alpha=0.7)
    axs[0].scatter(centers_2d[:, 0], centers_2d[:, 1], color='black', marker='x', s=100, label='Cluster Centers')
    axs[0].set_title(f'{title_prefix}: Cluster Labels')
    axs[0].legend()

    axs[1].scatter(features_2d[:, 0], features_2d[:, 1], c=true_labels, cmap='tab10', s=5, alpha=0.7)
    axs[1].scatter(centers_2d[:, 0], centers_2d[:, 1], color='black', marker='x', s=100, label='Cluster Centers')
    axs[1].set_title(f'{title_prefix}: True Class Labels')
    axs[1].legend()

    plt.tight_layout()
    plt.show()


def run_clustering_evaluation(encoder_q1_path=None, encoder_q5_path=None):
    """
    Run clustering evaluation comparing VICReg (Q1) and NoGenNeighbors (Q5) encoders.
    
    Args:
        encoder_q1_path: Path to Q1 encoder checkpoint (defaults to config path)
        encoder_q5_path: Path to Q5 encoder checkpoint (defaults to config path)
    """
    from config import ENCODER_Q1_PATH, ENCODER_Q5_PATH
    
    encoder_q1_path = encoder_q1_path or ENCODER_Q1_PATH
    encoder_q5_path = encoder_q5_path or ENCODER_Q5_PATH

    encoder_q1 = Encoder(D=ENCODER_DIM, device=DEVICE).to(DEVICE)
    encoder_q1.load_state_dict(torch.load(encoder_q1_path, map_location=DEVICE))
    encoder_q1.eval()

    encoder_q5 = Encoder(D=ENCODER_DIM, device=DEVICE).to(DEVICE)
    encoder_q5.load_state_dict(torch.load(encoder_q5_path, map_location=DEVICE))
    encoder_q5.eval()

    transform = transforms.ToTensor()
    cifar10_train = CIFAR10(root="./data", train=True, download=True, transform=transform)

    features_q1 = extract_representations(encoder_q1, cifar10_train)
    features_q5 = extract_representations(encoder_q5, cifar10_train)

    kmeans_q1 = KMeans(n_clusters=10, random_state=42).fit(features_q1.numpy())
    kmeans_q5 = KMeans(n_clusters=10, random_state=42).fit(features_q5.numpy())

    cluster_labels_q1 = kmeans_q1.labels_
    cluster_labels_q5 = kmeans_q5.labels_

    true_labels = [label for _, label in cifar10_train]

    plot_tsne_with_labels(features_q1.numpy(), cluster_labels_q1, true_labels, kmeans_q1.cluster_centers_, "VICReg (Q1)")
    plot_tsne_with_labels(features_q5.numpy(), cluster_labels_q5, true_labels, kmeans_q5.cluster_centers_, "NoGenNeighbors (Q5)")

    silhouette_q1 = silhouette_score(features_q1.numpy(), cluster_labels_q1)
    silhouette_q5 = silhouette_score(features_q5.numpy(), cluster_labels_q5)
    
    print(f"Silhouette Score (VICReg Q1): {silhouette_q1:.4f}")
    print(f"Silhouette Score (NoGen Q5): {silhouette_q5:.4f}")


if __name__ == "__main__":
    run_clustering_evaluation()