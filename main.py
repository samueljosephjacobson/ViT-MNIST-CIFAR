import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import torchmetrics
from model import VisionTransformer

# Choose what dataset to use for VisionTransformer
ViT_dataset = "MNIST"

# Dictionary for settings of each dataset for model.
config = {
    "MNIST": {
        "data": datasets.MNIST,
        "train_split": 50000,
        "val_split": 10000

    },
    "CIFAR": {
        "data": datasets.CIFAR10,
        "train_split": 40000,
        "val_split": 10000
    }
}

# Selecting Device for Model

if torch.cuda.is_available(): device = torch.device('cuda')
else: device = torch.device('cpu')

# Creates datasets based on ViT_dataset, with a folder name for the dataset name.
fulltrain_dataset = config[ViT_dataset]["data"](ViT_dataset, train = True, download = True, transform = transforms.ToTensor())
test_dataset = config[ViT_dataset]["data"](ViT_dataset, train = False, download = True, transform = transforms.ToTensor())
train_dataset, val_dataset = random_split(fulltrain_dataset, [config[ViT_dataset]["train_split"], config[ViT_dataset]["val_split"]], generator=torch.Generator().manual_seed(20))

#Dataloaders for datasets
train_loader = DataLoader(train_dataset, batch_size=100, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size = 100, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size = 100, shuffle=False)