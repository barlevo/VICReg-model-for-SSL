"""
Data loading utilities for CIFAR-10 with support for dual-view augmentation.
"""
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader, Dataset
from augmentations import train_transform, test_transform
import config


class TwoViewCIFAR10(CIFAR10):
    """
    CIFAR-10 dataset that returns two augmented views of each image.
    Used for contrastive learning with VICReg.
    """
    def __init__(self, **kwargs):
        """Initialize dataset with transform that will be applied twice."""
        self.user_transform = kwargs.pop("transform")
        super().__init__(transform=None, **kwargs)

    def __getitem__(self, index):
        """
        Get two augmented views of an image.
        
        Args:
            index: Image index
            
        Returns:
            Tuple of (view1, view2) - both transformed versions of the same image
        """
        img, _ = super().__getitem__(index)
        view1 = self.user_transform(img)
        view2 = self.user_transform(img)
        return view1, view2


class CIFAR10DataModule:
    """
    Data module for managing CIFAR-10 dataloaders.
    """
    def __init__(self, root='./data', batch_size=256, num_workers=4):
        """
        Initialize data module.
        
        Args:
            root: Root directory for data
            batch_size: Batch size for dataloaders
            num_workers: Number of worker processes
        """
        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers

    def get_loader(self, train=True, use_augmentation=True):
        """
        Get a DataLoader for CIFAR-10.
        
        Args:
            train: If True, use training set; otherwise test set
            use_augmentation: If True, use dual-view augmentation
            
        Returns:
            DataLoader instance
        """
        transform = train_transform if use_augmentation else test_transform

        if use_augmentation:
            dataset = TwoViewCIFAR10(
                root=self.root,
                train=train,
                download=True,
                transform=transform
            )
        else:
            dataset = CIFAR10(
                root=self.root,
                train=train,
                download=True,
                transform=transform
            )

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=train,
            num_workers=self.num_workers,
            drop_last=train
        )


class TwoViewDataSet(Dataset):
    """
    Dataset that pairs samples from two datasets for dual-view contrastive learning.
    """
    def __init__(self, dataset1, dataset2):
        """
        Initialize paired dataset.
        
        Args:
            dataset1: First dataset
            dataset2: Second dataset (should be same size as dataset1)
        """
        self.dataset1 = dataset1
        self.dataset2 = dataset2

    def __len__(self):
        return len(self.dataset1)

    def __getitem__(self, idx):
        """
        Get paired samples from both datasets.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (sample1, sample2)
        """
        sample1 = self.dataset1[idx]
        sample2 = self.dataset2[idx]
        return sample1, sample2


def create_CIFAR10_dataloader(is_train=True, use_augmentations=True, batch_size=config.BATCH_SIZE):
    """
    Create a DataLoader for CIFAR-10.
    
    Args:
        is_train: If True, use training set; otherwise test set
        use_augmentations: If True, return dual-view pairs; otherwise single views
        batch_size: Batch size for dataloader
        
    Returns:
        DataLoader instance
    """
    if use_augmentations:
        dataset1 = CIFAR10(root='./data', train=is_train, transform=train_transform, download=True)
        dataset2 = CIFAR10(root='./data', train=is_train, transform=train_transform, download=True)
        dataloader = DataLoader(TwoViewDataSet(dataset1, dataset2), batch_size=batch_size, shuffle=is_train, num_workers=4)
    else:
        dataset = CIFAR10(root='./data', train=is_train, transform=test_transform, download=True)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=is_train, num_workers=4)

    return dataloader