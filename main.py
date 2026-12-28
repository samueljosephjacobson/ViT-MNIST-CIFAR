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
assert ((ViT_dataset == "MNIST") or (ViT_dataset == "CIFAR")), "Dataset must be CIFAR or MNIST"

# Overfit Test
overfit_test = False


#Hyperparameters
learning_rate = 0.001
decay_adamw = 0.05


# Dictionary for settings of each dataset for model.
config = {
    "MNIST": {
        "data": datasets.MNIST,
        "train_split": 50000,
        "val_split": 10000,
        "img_size": 28,
        "patch_size": 4,
        "num_channels": 1

    },
    "CIFAR": {
        "data": datasets.CIFAR10,
        "train_split": 40000,
        "val_split": 10000,
        "img_size": 32,
        "patch_size": 4,
        "num_channels": 3
    }
}

cfg = config[ViT_dataset]
# Selecting Device for Model

if torch.cuda.is_available(): device = torch.device('cuda')
else: device = torch.device('cpu')

# Creates datasets based on ViT_dataset, with a folder name for the dataset name.
fulltrain_dataset = cfg["data"](ViT_dataset, train = True, download = True, transform = transforms.ToTensor())
test_dataset = cfg["data"](ViT_dataset, train = False, download = True, transform = transforms.ToTensor())
train_dataset, val_dataset = random_split(fulltrain_dataset, [cfg["train_split"], cfg["val_split"]], generator=torch.Generator().manual_seed(20))

#Dataloaders for datasets
train_loader = DataLoader(train_dataset, batch_size=100, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size = 100, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size = 100, shuffle=False)

#Model
torch.manual_seed(30)
ViT = VisionTransformer(img_size=cfg["img_size"], patch_size=cfg["patch_size"],d_model=256, num_heads=8, 
num_blocks=6, blk_dropout=0.1, emb_dropout=0.1, num_channels=cfg["num_channels"]).to(device)

# Loss Function and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(ViT.parameters(), lr=learning_rate, weight_decay=decay_adamw)

# Overfit Test
if overfit_test:
    image, label = next(iter(train_loader))
    image = image.to(device)
    label = label.to(device)
    ViT.train()
    for epoch in range(500):
        ViT.train()
        output = ViT(image)
        loss = criterion(output[0], label)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if epoch % 50 == 0: print(f"The loss is {loss:.4f}") 
    raise SystemExit("Overfit Test Completed")
