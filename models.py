"""
Neural network models for VICReg: encoder, projector, and linear probe.
"""
import torch
import torch.nn as nn
from torchvision.models import resnet18
import config
from config import ENCODER_DIM, NUM_OF_CLASSES, PROJ_DIM, GAMMA, LAMBDA, MU, NU, EPSILON


class VICRegModel(nn.Module):
    """
    VICReg model combining encoder and projector.
    
    The model takes an image and returns projected features:
    image -> encoder -> projector -> projected features
    """
    def __init__(self, encoder, projector):
        super(VICRegModel, self).__init__()
        self.encoder = encoder
        self.projector = projector

    def forward(self, x):
        """
        Forward pass through encoder and projector.
        
        Args:
            x: Input images (batch_size, channels, height, width)
            
        Returns:
            Projected features (batch_size, proj_dim)
        """
        y = self.encoder(x)
        z = self.projector(y)
        return z


class Encoder(nn.Module):
    """
    Encoder network based on ResNet18, modified for CIFAR-10.
    
    The encoder extracts 128-dimensional features from 32x32 CIFAR-10 images.
    """
    def __init__(self, D=128, device='cuda'):
        """
        Initialize encoder.
        
        Args:
            D: Output dimensionality (default: 128)
            device: Device to place model on
        """
        super(Encoder, self).__init__()
        self.resnet = resnet18(pretrained=False).to(device)
        # Modify for CIFAR-10: smaller conv1 kernel, remove maxpool
        self.resnet.conv1 = nn.Conv2d(3, 64, kernel_size=(3, 3), stride=1)
        self.resnet.maxpool = nn.Identity()
        self.resnet.fc = nn.Linear(512, 512)
        self.fc = nn.Sequential(nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Linear(512, D))

    def forward(self, x):
        """
        Forward pass through encoder.
        
        Args:
            x: Input images (batch_size, 3, 32, 32)
            
        Returns:
            Encoded features (batch_size, D)
        """
        x = self.resnet(x)
        x = self.fc(x)
        return x

    def encode(self, x):
        """Alias for forward pass."""
        return self.forward(x)


class Projector(nn.Module):
    """
    Projector network that maps encoder features to projection space.
    
    Three-layer MLP with batch normalization and ReLU activations.
    """
    def __init__(self, D, proj_dim=512):
        """
        Initialize projector.
        
        Args:
            D: Input dimensionality (encoder output size)
            proj_dim: Projection space dimensionality (default: 512)
        """
        super(Projector, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(D, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim)
        )

    def forward(self, x):
        """
        Forward pass through projector.
        
        Args:
            x: Encoder features (batch_size, D)
            
        Returns:
            Projected features (batch_size, proj_dim)
        """
        return self.model(x)


class LinearProber(nn.Module):
    """
    Linear probe for evaluating encoder representations.
    
    Consists of a frozen encoder followed by a trainable linear classifier.
    """
    def __init__(self, encoder, D=ENCODER_DIM):
        """
        Initialize linear probe.
        
        Args:
            encoder: Pre-trained encoder (will be frozen)
            D: Encoder output dimensionality
        """
        super(LinearProber, self).__init__()
        self.encoder = encoder
        self.fc = nn.Linear(D, NUM_OF_CLASSES)

    def forward(self, x):
        """
        Forward pass through encoder and linear classifier.
        
        Args:
            x: Input images (batch_size, channels, height, width)
            
        Returns:
            Class logits (batch_size, num_classes)
        """
        x = self.encoder(x)
        x = self.fc(x)
        return x
