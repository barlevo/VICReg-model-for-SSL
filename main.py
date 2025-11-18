"""
Main script for running VICReg experiments on CIFAR-10.

This module contains functions to:
- Train VICReg models
- Visualize embeddings using PCA and t-SNE
- Evaluate linear probes
- Run ablation studies
- Compute nearest neighbors for data augmentation
- Evaluate retrieval performance
"""
import config
from config import (
    DEVICE, ENCODER_DIM, PROJ_DIM, NUM_CLASSES, NUM_OF_EPOCHS,
    LEARNING_RATE, BETAS, WEIGHT_DECAY, LAMBDA, MU, NU,
    ENCODER_Q1_PATH, CHECKPOINT_DIR
)
from models import VICRegModel, Encoder, Projector
from train_functions import train_VICReg
from plot_functions import plot_VICReg_by_loss
import torch
from cifar_loader import create_CIFAR10_dataloader
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
from augmentations import train_transform, test_transform
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from plot_functions import plot_embedding, plot_linear_prober_accuracy, plot_pca_novar
from train_functions import train_LinearProber, test_LinearProber
import numpy as np
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from torchvision import transforms
from pathlib import Path


def save_model(model, model_path, verbose=False):
    """
    Save a model's state dictionary to disk.
    
    Args:
        model: PyTorch model to save
        model_path: Path object or string where to save the model
        verbose: If True, print save location
    """
    model_path = Path(model_path) if not isinstance(model_path, Path) else model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    if verbose:
        print(f"Model saved to: {model_path}")


def load_model(model, model_path, verbose=False):
    """
    Load a model's state dictionary from disk.
    
    Args:
        model: PyTorch model to load weights into
        model_path: Path to the saved state dictionary
        verbose: If True, print load location
        
    Returns:
        Model with loaded weights
    """
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    if verbose:
        print(f"Model loaded from: {model_path}")
    return model


def run_vicreg_training_pipeline(
    D=ENCODER_DIM,
    proj_dim=PROJ_DIM,
    device=DEVICE,
    evaluate=True,
    num_epochs=NUM_OF_EPOCHS,
    lr=LEARNING_RATE,
    betas=BETAS,
    weight_decay=WEIGHT_DECAY,
    lam=LAMBDA,
    mu=MU,
    nu=NU,
    title="VICReg Training/Test Losses"
):
    """
    Train a VICReg model on CIFAR-10 and visualize training/test losses.
    
    Args:
        D: Encoder output dimensionality
        proj_dim: Projector output dimensionality
        device: Device to run training on
        evaluate: If True, evaluate on test set during training
        num_epochs: Number of training epochs
        lr: Learning rate
        betas: Adam optimizer beta parameters
        weight_decay: Weight decay for regularization
        lam: Invariance loss weight
        mu: Variance loss weight
        nu: Covariance loss weight
        title: Title for the loss plot
        
    Returns:
        Tuple of (vicreg_model, encoder, projector, train_losses, test_losses)
    """
    train_loader = create_CIFAR10_dataloader(is_train=True, use_augmentations=True)
    test_loader = create_CIFAR10_dataloader(is_train=False, use_augmentations=True)

    encoder = Encoder(D=D, device=device).to(device)
    projector = Projector(D=D, proj_dim=proj_dim).to(device)
    vicreg_model = VICRegModel(encoder, projector).to(device)

    train_loss, test_loss = train_VICReg(
        vicreg_model,
        train_loader=train_loader,
        test_loader=test_loader,
        num_epochs=num_epochs,
        lr=lr,
        betas=betas,
        weight_decay=weight_decay,
        lam=lam,
        mu=mu,
        nu=nu,
        evaluate=evaluate
    )

    plot_VICReg_by_loss(train_loss, test_loss, title=title)

    return vicreg_model, encoder, projector, train_loss, test_loss


def run_vicreg_embedding_visualization(
    checkpoint_path,
    D=ENCODER_DIM,
    batch_size=256,
    device=DEVICE,
    perplexity=30
):
    """
    Visualize encoder embeddings using PCA and t-SNE.
    
    Args:
        checkpoint_path: Path to saved encoder checkpoint
        D: Encoder output dimensionality
        batch_size: Batch size for feature extraction
        device: Device to run on
        perplexity: t-SNE perplexity parameter
        
    Returns:
        Tuple of (features_tensor, labels_tensor)
    """
    test_set = CIFAR10(root='./data', train=False, transform=test_transform, download=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    encoder = Encoder(D=D, device=device).to(device)
    encoder.load_state_dict(torch.load(checkpoint_path, map_location=device))
    encoder.eval()

    all_features = []
    all_labels = []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            z = encoder(x)
            all_features.append(z.cpu())
            all_labels.append(y.cpu())

    features_tensor = torch.cat(all_features, dim=0)
    labels_tensor = torch.cat(all_labels, dim=0)
    features_np = features_tensor.numpy()
    labels_np = labels_tensor.numpy()

    pca = PCA(n_components=2)
    features_pca = pca.fit_transform(features_np)

    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    features_tsne = tsne.fit_transform(features_np)

    plot_embedding(features_pca, labels_np, title="PCA of VICReg Representations")
    plot_embedding(features_tsne, labels_np, title="T-SNE of VICReg Representations")

    return features_tensor, labels_tensor


def run_linear_prober_evaluation(encoder, title="Linear Prober Accuracy"):
    """
    Train and evaluate a linear probe on the encoder representations.
    
    Args:
        encoder: Pre-trained encoder model
        title: Title for the accuracy plot
        
    Returns:
        Tuple of (linear_probe_model, train_accuracies, test_accuracy)
    """
    lp_model, train_accuracies = train_LinearProber(encoder)
    plot_linear_prober_accuracy(train_accuracies, title=title)
    test_acc = test_LinearProber(lp_model)
    print(f"Final Test Accuracy: {test_acc:.2f}%")
    return lp_model, train_accuracies, test_acc


def run_q4_no_variance_ablation(
    D=ENCODER_DIM,
    proj_dim=PROJ_DIM,
    device=DEVICE,
    save_path="lp_modelq4.pth",
    plot_title="PCA of No-Variance VICReg Representations"
):
    """
    Ablation study: Train VICReg without variance loss (mu=0) and evaluate.
    
    This function:
    1. Trains a VICReg model with mu=0 (no variance loss)
    2. Visualizes embeddings using PCA
    3. Trains and evaluates a linear probe
    
    Args:
        D: Encoder output dimensionality
        proj_dim: Projector output dimensionality
        device: Device to run on
        save_path: Path to save linear probe model
        plot_title: Title for PCA plot
        
    Returns:
        Tuple of (encoder, linear_probe_model, test_accuracy)
    """
    train_loader = create_CIFAR10_dataloader(is_train=True, use_augmentations=True)

    encoder = Encoder(D=D, device=device).to(device)
    projector = Projector(D=D, proj_dim=proj_dim).to(device)
    vicreg_model = VICRegModel(encoder, projector).to(device)

    train_VICReg(vicreg_model=vicreg_model, train_loader=train_loader, mu=0., evaluate=False)

    test_loader = create_CIFAR10_dataloader(is_train=False, use_augmentations=False)

    all_features = []
    all_labels = []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            z = encoder(x)
            all_features.append(z.cpu())
            all_labels.append(y)

    features_tensor = torch.cat(all_features)
    labels_tensor = torch.cat(all_labels)
    features_np = features_tensor.numpy()

    pca = PCA(n_components=2)
    features_pca = pca.fit_transform(features_np)
    plot_pca_novar(features_pca, labels_tensor.numpy(), title=plot_title)

    lp_model, train_accuracies = train_LinearProber(encoder)
    plot_linear_prober_accuracy(train_accuracies)

    test_acc = test_LinearProber(lp_model)
    print(f"Final Test Accuracy: {test_acc:.2f}%")

    torch.save(lp_model.state_dict(), save_path)

    return encoder, lp_model, test_acc


def compute_nearest_neighbors(encoder, device, save_path="train_knn_indices.npy"):
    """
    Compute and save top-3 nearest neighbors for each training image using cosine similarity.
    
    Args:
        encoder: Pre-trained encoder model
        device: Device to run on
        save_path: Path to save neighbor indices
        
    Returns:
        None (saves indices to disk)
    """
    encoder.eval()
    train_set = CIFAR10(root="./data", train=True, transform=test_transform, download=True)
    train_loader = DataLoader(train_set, batch_size=256, shuffle=False)

    all_features = []

    with torch.no_grad():
        for x, _ in tqdm(train_loader, desc="Encoding training set"):
            x = x.to(device)
            features = encoder(x).cpu()
            all_features.append(features)

    all_features = torch.cat(all_features, dim=0).numpy()

    sims = cosine_similarity(all_features)
    np.fill_diagonal(sims, -np.inf)

    top3_indices = np.argsort(-sims, axis=1)[:, :3]
    np.save(save_path, top3_indices)
    print(f"Saved top-3 neighbor indices to {save_path}")


def load_data_and_models(encoder_q1_path=None, encoder_q5_path=None):
    """
    Load CIFAR-10 dataset and pre-trained encoders for retrieval evaluation.
    
    Args:
        encoder_q1_path: Path to Q1 encoder checkpoint (defaults to config path)
        encoder_q5_path: Path to Q5 encoder checkpoint (defaults to config path)
        
    Returns:
        Tuple of (dataset, query_indices, encoder_q1, encoder_q5)
    """
    from config import ENCODER_Q1_PATH, ENCODER_Q5_PATH
    
    transform = transforms.ToTensor()
    dataset = CIFAR10(root='./data', train=True, download=True, transform=transform)

    selected = {}
    for i, (_, label) in enumerate(dataset):
        if label not in selected:
            selected[label] = i
        if len(selected) == NUM_CLASSES:
            break
    query_indices = list(selected.values())

    encoder_q1_path = encoder_q1_path or ENCODER_Q1_PATH
    encoder_q5_path = encoder_q5_path or ENCODER_Q5_PATH

    encoder_q1 = Encoder(D=ENCODER_DIM, device=DEVICE).to(DEVICE)
    encoder_q1.load_state_dict(torch.load(encoder_q1_path, map_location=DEVICE))
    encoder_q1.eval()

    encoder_q5 = Encoder(D=ENCODER_DIM, device=DEVICE).to(DEVICE)
    encoder_q5.load_state_dict(torch.load(encoder_q5_path, map_location=DEVICE))
    encoder_q5.eval()

    return dataset, query_indices, encoder_q1, encoder_q5


def extract_features(encoder, dataset, batch_size=256):
    """
    Extract features from dataset using encoder.
    
    Args:
        encoder: Pre-trained encoder model
        dataset: Dataset to extract features from
        batch_size: Batch size for extraction
        
    Returns:
        Tensor of features with shape (N, D)
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    features = []

    with torch.no_grad():
        for x, _ in loader:
            x = x.to(DEVICE)
            z = encoder(x)
            features.append(z.cpu())

    return torch.cat(features, dim=0)


def get_top_k_neighbors(features, query_idx, k=5, farthest=False):
    """
    Get top-k nearest or farthest neighbors for a query feature.
    
    Args:
        features: Tensor of all features (N, D)
        query_idx: Index of query feature
        k: Number of neighbors to retrieve
        farthest: If True, return farthest neighbors; otherwise nearest
        
    Returns:
        List of neighbor indices
    """
    query = features[query_idx].unsqueeze(0)
    dists = torch.norm(features - query, dim=1)

    if farthest:
        indices = torch.topk(dists, k + 1).indices
    else:
        indices = torch.topk(-dists, k + 1).indices

    indices = indices[indices != query_idx][:k]
    return indices.tolist()


def run_retrieval_evaluation(encoder, features, dataset, query_indices, name="VICReg"):
    """
    Evaluate retrieval performance by finding nearest and farthest neighbors for query images.
    
    Args:
        encoder: Pre-trained encoder model (used for consistency, features already extracted)
        features: Extracted features tensor
        dataset: Dataset containing images
        query_indices: List of query image indices
        name: Name prefix for plot titles
        
    Returns:
        None (displays plots)
    """
    from plot_functions import plot_retrieval
    
    for idx in query_indices:
        nn = get_top_k_neighbors(features, idx, k=5, farthest=False)
        plot_retrieval(dataset, idx, nn, title=f"{name} - Nearest Neighbors (Query #{idx})")

        far = get_top_k_neighbors(features, idx, k=5, farthest=True)
        plot_retrieval(dataset, idx, far, title=f"{name} - Farthest Neighbors (Query #{idx})")



if __name__ == "__main__":
    from config import VICReg_Q1_MODEL_PATH, ENCODER_Q1_PATH, ENCODER_Q5_PATH, LP_MODEL_Q5_PATH
    
    # Question 1: Train VICReg model
    vicreg_q1, encoder_q1, projector_q1, train_loss_q1, test_loss_q1 = run_vicreg_training_pipeline(
        title="VICReg Q1 Training/Test Losses")
    save_model(vicreg_q1, VICReg_Q1_MODEL_PATH, verbose=True)
    save_model(encoder_q1, ENCODER_Q1_PATH, verbose=True)
    
    # Question 2: Visualize embeddings
    run_vicreg_embedding_visualization(checkpoint_path=str(ENCODER_Q1_PATH))
    
    # Question 3: Linear probe evaluation
    encoder_q1 = Encoder(D=ENCODER_DIM, device=DEVICE).to(DEVICE)
    encoder_q1.load_state_dict(torch.load(ENCODER_Q1_PATH, map_location=DEVICE))
    encoder_q1.eval()
    run_linear_prober_evaluation(encoder_q1, title="Linear Prober Accuracy (VICReg Q1)")
    
    # Question 4: Ablation study (no variance loss)
    run_q4_no_variance_ablation()
    
    # Question 5: Train with nearest neighbor augmentation
    encoder_q1 = Encoder(D=ENCODER_DIM, device=DEVICE).to(DEVICE)
    encoder_q1.load_state_dict(torch.load(ENCODER_Q1_PATH, map_location=DEVICE))
    compute_nearest_neighbors(encoder_q1, DEVICE)
    
    encoder_q5 = Encoder(D=ENCODER_DIM, device=DEVICE).to(DEVICE)
    projector_q5 = Projector(D=ENCODER_DIM, proj_dim=PROJ_DIM).to(DEVICE)
    vicreg_q5 = VICRegModel(encoder_q5, projector_q5)
    
    # Note: neighbors_dataloader would need to be created from saved neighbor indices
    # For now, using standard training
    train_loader_q5 = create_CIFAR10_dataloader(is_train=True, use_augmentations=True)
    train_VICReg(vicreg_model=vicreg_q5, train_loader=train_loader_q5, num_epochs=1, evaluate=False)
    
    save_model(encoder_q5, ENCODER_Q5_PATH, verbose=True)
    lp_modelq5, train_accuracies = train_LinearProber(encoder_q5)
    plot_linear_prober_accuracy(train_accuracies)
    test_acc = test_LinearProber(lp_modelq5)
    print(f"Final Test Accuracy: {test_acc:.2f}%")
    save_model(lp_modelq5, LP_MODEL_Q5_PATH, verbose=True)
    
    # Question 7: Retrieval evaluation
    dataset, query_indices, encoder_q1, encoder_q5 = load_data_and_models()
    features_q1 = extract_features(encoder_q1, dataset)
    features_q5 = extract_features(encoder_q5, dataset)

    print("Retrieval for VICReg (Q1):")
    run_retrieval_evaluation(encoder_q1, features_q1, dataset, query_indices, name="VICReg")

    print("Retrieval for VICReg No Generated Neighbors (Q5):")
    run_retrieval_evaluation(encoder_q5, features_q5, dataset, query_indices, name="NoGenNeighbors")

