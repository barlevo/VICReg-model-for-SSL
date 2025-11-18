import torch
import torch.nn.functional as F

def vicreg_loss(z, z_prime, gamma=1.0, eps=1e-4, lambda_=25.0, mu=25.0, nu=1.0):
    """
    Compute the full VICReg loss between two batches of projections: z and z_prime.
    Each of shape (batch_size, proj_dim)
    """

    inv_loss = F.mse_loss(z, z_prime)

    def variance_loss(z):
        std = torch.sqrt(z.var(dim=0) + eps)
        penalty = F.relu(gamma - std)
        return penalty.mean()

    var_loss = variance_loss(z) + variance_loss(z_prime)

    def covariance_loss(z):
        z = z - z.mean(dim=0)
        N, D = z.size()
        cov = (z.T @ z) / (N - 1)
        off_diag_mask = ~torch.eye(D, dtype=bool, device=z.device)
        cov_loss = cov[off_diag_mask].pow(2).sum() / D
        return cov_loss

    cov_loss = covariance_loss(z) + covariance_loss(z_prime)

    total_loss = lambda_ * inv_loss + mu * var_loss + nu * cov_loss

    return total_loss, inv_loss.item(), var_loss.item(), cov_loss.item()
