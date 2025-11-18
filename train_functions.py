"""
Training functions for VICReg and linear probe models.
"""
from config import DEVICE, EPSILON, PROJ_DIM, GAMMA, LAMBDA, MU, NU, NUM_OF_EPOCHS, LEARNING_RATE, BETAS, WEIGHT_DECAY
import torch
import torch.optim as optim
from tqdm import tqdm
from torch import nn
from models import VICRegModel, LinearProber
from cifar_loader import create_CIFAR10_dataloader
from config import ENCODER_DIM, LP_NUM_OF_EPOCHS


def compute_invariance_loss(z1, z2):
    """
    Compute invariance loss: MSE between two augmented views.
    
    Args:
        z1: Projected features from first view (batch_size, proj_dim)
        z2: Projected features from second view (batch_size, proj_dim)
        
    Returns:
        Invariance loss scalar
    """
    return torch.mean((z1 - z2) ** 2)


def compute_variance_loss(z):
    """
    Compute variance loss: encourages variance above threshold gamma.
    
    Args:
        z: Projected features (batch_size, proj_dim)
        
    Returns:
        Variance loss scalar
    """
    std = torch.sqrt(torch.var(z, dim=0) + EPSILON)
    return torch.mean(torch.relu(GAMMA - std))


def compute_covariance_loss(z):
    """
    Compute covariance loss: decorrelates features by penalizing off-diagonal covariance.
    
    Args:
        z: Projected features (batch_size, proj_dim)
        
    Returns:
        Covariance loss scalar
    """
    cov = torch.cov(z.T)
    diag_mask = torch.eye(PROJ_DIM, device=DEVICE).bool()
    off_diag = cov.masked_select(~diag_mask)
    return (1 / PROJ_DIM) * torch.sum(off_diag ** 2)


def compute_vicreg_losses(z1, z2):
    """
    Compute all three VICReg loss components.
    
    Args:
        z1: Projected features from first view
        z2: Projected features from second view
        
    Returns:
        Tuple of (invariance_loss, variance_loss, covariance_loss)
    """
    inv_loss = compute_invariance_loss(z1, z2)
    var_loss = compute_variance_loss(z1) + compute_variance_loss(z2)
    cov_loss = compute_covariance_loss(z1) + compute_covariance_loss(z2)
    return inv_loss, var_loss, cov_loss


def compute_VICReg_batch_losses(x1, x2, model):
    """
    Compute VICReg losses for a batch of image pairs.
    
    Args:
        x1: First augmented views (batch_size, channels, height, width)
        x2: Second augmented views (batch_size, channels, height, width)
        model: VICRegModel instance
        
    Returns:
        Tuple of (invariance_loss, variance_loss, covariance_loss)
    """
    z1 = model(x1)
    z2 = model(x2)
    return compute_vicreg_losses(z1, z2)


def accumulate_losses(losses, n_seen, new_loss):
    """
    Accumulate running average of losses.
    
    Args:
        losses: Current running average
        n_seen: Number of samples seen so far
        new_loss: New loss value to incorporate
        
    Returns:
        Updated running average
    """
    return (n_seen * losses + new_loss) / (n_seen + 1)


def test_VICReg(test_loader, model):
    """
    Evaluate VICReg model on test set.
    
    Args:
        test_loader: DataLoader for test set
        model: VICRegModel instance
        
    Returns:
        Tuple of (total_avg_loss, inv_avg, var_avg, cov_avg)
    """
    model.eval()
    inv_avg = var_avg = cov_avg = total_avg = 0.
    n = 0

    for x1, x2 in tqdm(test_loader):
        x1 = x1[0].to(DEVICE)
        x2 = x2[0].to(DEVICE)
        with torch.no_grad():
            inv, var, cov = compute_VICReg_batch_losses(x1, x2, model)
            loss = LAMBDA * inv + MU * var + NU * cov
            inv_avg = accumulate_losses(inv_avg, n, inv.item())
            var_avg = accumulate_losses(var_avg, n, var.item())
            cov_avg = accumulate_losses(cov_avg, n, cov.item())
            total_avg = accumulate_losses(total_avg, n, loss.item())
            n += 1

    return total_avg, inv_avg, var_avg, cov_avg


def train_VICReg(model, train_loader, test_loader=None, num_epochs=NUM_OF_EPOCHS,
                 lr=LEARNING_RATE, betas=BETAS, weight_decay=WEIGHT_DECAY,
                 lam=LAMBDA, mu=MU, nu=NU, evaluate=False):
    """
    Train a VICReg model.
    
    Args:
        model: VICRegModel instance
        train_loader: DataLoader for training set
        test_loader: DataLoader for test set (required if evaluate=True)
        num_epochs: Number of training epochs
        lr: Learning rate
        betas: Adam optimizer beta parameters
        weight_decay: Weight decay for regularization
        lam: Invariance loss weight
        mu: Variance loss weight
        nu: Covariance loss weight
        evaluate: If True, track and return train/test losses
        
    Returns:
        If evaluate=True: Tuple of (train_losses, test_losses)
        If evaluate=False: Tuple of empty lists ([], [])
    """
    assert not evaluate or test_loader is not None
    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, betas=betas, weight_decay=weight_decay)

    train_losses, test_losses = [], []

    for epoch in range(num_epochs):
        print(f"Train: Epoch {epoch + 1}")
        model.train()
        inv_avg = var_avg = cov_avg = total_avg = 0.
        n = 0

        for x1, x2 in tqdm(train_loader):
            x1 = x1[0].to(DEVICE)
            x2 = x2[0].to(DEVICE)

            inv, var, cov = compute_VICReg_batch_losses(x1, x2, model)
            loss = lam * inv + mu * var + nu * cov

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if evaluate:
                with torch.no_grad():
                    inv_avg = accumulate_losses(inv_avg, n, inv.item())
                    var_avg = accumulate_losses(var_avg, n, var.item())
                    cov_avg = accumulate_losses(cov_avg, n, cov.item())
                    total_avg = accumulate_losses(total_avg, n, loss.item())
                    n += 1

        if evaluate:
            train_losses.append((total_avg, inv_avg, var_avg, cov_avg))
            test_losses.append(test_VICReg(test_loader, model))

    return train_losses, test_losses


def train_LinearProber(encoder, num_epochs=LP_NUM_OF_EPOCHS, lr=LEARNING_RATE, betas=BETAS, weight_decay=WEIGHT_DECAY):
    """
    Train a linear probe on frozen encoder representations.
    
    Args:
        encoder: Pre-trained encoder (frozen during training)
        num_epochs: Number of training epochs
        lr: Learning rate
        betas: Adam optimizer beta parameters
        weight_decay: Weight decay for regularization
        
    Returns:
        Tuple of (trained_linear_probe_model, list_of_train_accuracies_per_epoch)
    """
    train_loader = create_CIFAR10_dataloader(is_train=True, use_augmentations=False)

    lp_model = LinearProber(encoder=encoder, D=ENCODER_DIM).to(DEVICE)
    for param in lp_model.encoder.parameters():
        param.requires_grad = False

    lp_model.train()
    lp_model.encoder.eval()

    optimizer = optim.Adam(lp_model.parameters(), lr=lr, betas=betas, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    epoch_accuracies = []

    for epoch in range(num_epochs):
        print(f"Train: Epoch {epoch + 1}")

        correct = 0
        total = 0

        for images, labels in tqdm(train_loader):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            pred_labels = lp_model(images)
            loss = criterion(pred_labels, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            preds = torch.argmax(pred_labels, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        accuracy = 100 * correct / total
        epoch_accuracies.append(accuracy)
        print(f"→ Train Accuracy: {accuracy:.2f}%")

    lp_model.eval()
    return lp_model, epoch_accuracies


def test_LinearProber(linear_prober_model):
    """
    Evaluate linear probe model on test set.
    
    Args:
        linear_prober_model: Trained LinearProber model
        
    Returns:
        Test accuracy as percentage
    """
    test_loader = create_CIFAR10_dataloader(is_train=False, use_augmentations=False)
    linear_prober_model.eval()

    num_of_correct_pred = 0
    num_of_seen_samples = 0
    for images, labels in tqdm(test_loader):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        batch_size = images.size(0)
        pred_labels = linear_prober_model(images)
        num_of_correct_pred += torch.sum(torch.argmax(pred_labels, dim=1) == labels).item()
        num_of_seen_samples += batch_size
    accuracy = 100 * (num_of_correct_pred / num_of_seen_samples)
    return accuracy
