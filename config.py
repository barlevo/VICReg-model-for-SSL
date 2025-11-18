"""
Configuration file containing all hyperparameters and constants for VICReg training and evaluation.
"""
import torch
from pathlib import Path

# Device configuration
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Data configuration
BATCH_SIZE = 256
NUM_CLASSES = 10  # CIFAR-10 has 10 classes

# Model architecture
ENCODER_DIM = 128
PROJ_DIM = 512

# Training hyperparameters
NUM_OF_EPOCHS = 30
LP_NUM_OF_EPOCHS = 30  # Linear probe training epochs
LEARNING_RATE = 3e-4
LR = 3e-4  # Alias for backward compatibility
EPOCHS = 30  # Alias for backward compatibility
BETAS = (0.9, 0.999)
WEIGHT_DECAY = 1e-6

# VICReg loss hyperparameters
LAMBDA = 25.0  # Invariance loss weight
MU = 25.0      # Variance loss weight
NU = 1.0       # Covariance loss weight
GAMMA = 1.0    # Variance threshold
EPSILON = 1e-4  # Small constant for numerical stability

# Paths
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)
DATA_DIR = Path("./data")

# Model checkpoint paths (using relative paths instead of hardcoded Google Drive paths)
VICReg_Q1_MODEL_PATH = CHECKPOINT_DIR / "vicreg_q1.pth"
ENCODER_Q1_PATH = CHECKPOINT_DIR / "encoder_q1.pth"
PROJECTOR_Q1_PATH = CHECKPOINT_DIR / "projector_q1.pth"
ENCODER_Q4_PATH = CHECKPOINT_DIR / "encoder_q4.pth"
PROJECTOR_Q4_PATH = CHECKPOINT_DIR / "projector_q4.pth"
ENCODER_Q5_PATH = CHECKPOINT_DIR / "encoder_q5.pth"
PROJECTOR_Q5_PATH = CHECKPOINT_DIR / "projector_q5.pth"
LP_MODEL_Q5_PATH = CHECKPOINT_DIR / "lp_modelq5.pth"
LP_MODEL_Q4_PATH = CHECKPOINT_DIR / "lp_modelq4.pth"
