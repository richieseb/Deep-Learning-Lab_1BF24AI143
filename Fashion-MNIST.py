import copy
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transformation Pipelines
base_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

aug_transform = transforms.Compose([
    transforms.RandomCrop(28, padding=2, padding_mode="edge"),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

# Load Datasets
train_full = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=base_transform)
test_full = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=base_transform)

# Deterministic subsampling
torch.manual_seed(42)
train_indices = torch.randperm(len(train_full))[:6000]
val_indices = torch.randperm(len(train_full))[6000:7000]
test_indices = torch.randperm(len(test_full))[:2000]

train_set = Subset(train_full, train_indices)
val_set = Subset(train_full, val_indices)
test_set = Subset(test_full, test_indices)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader = DataLoader(val_set, batch_size=128, shuffle=False)
test_loader = DataLoader(test_set, batch_size=128, shuffle=False)
