import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import datasets, transforms
from torchvision.transforms import v2
import torchmetrics
from model import VisionTransformer
import os
from matplotlib.ticker import MaxNLocator

# Choose what dataset to use for VisionTransformer
ViT_dataset = "CIFAR"
assert ((ViT_dataset == "MNIST") or (ViT_dataset == "CIFAR")), "Dataset must be CIFAR or MNIST"

# Overfit Test
overfit_test = False

# Image Augmentation Setting (For CIFAR-10 only)
img_aug = True
if img_aug:
    assert ViT_dataset == "CIFAR", "Image Augmentation only for CIFAR"
#Hyperparameters
learning_rate = 0.001
decay_adamw = 0.05
num_epochs = 400
dimension_model = 256
heads = 8
blocks = 6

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
print(f"Using {device}")

# Prepare output folder
os.makedirs(f"outputs", exist_ok=True)

# For transforming datasets only after random_split to ensure only training is augmented

class TransformDataset(Dataset):
    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        x, y = self.base_dataset[index]
        x = self.transform(x)
        return x, y

# Functions for transformations
aug_transform = v2.Compose([
    v2.ToImage(),
    v2.RandomCrop(size=32, padding=3),
    v2.RandomHorizontalFlip(p=0.5),
    v2.ToDtype(torch.float32, scale=True)
])

val_no_aug = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True)
])

# Creates datasets based on ViT_dataset, with a folder name for the dataset name.
fulltrain_dataset = cfg["data"](ViT_dataset, train = True, download = True, transform = None)
test_dataset = cfg["data"](ViT_dataset, train = False, download = True, transform = val_no_aug)
train_dataset, val_dataset = random_split(fulltrain_dataset, [cfg["train_split"], cfg["val_split"]], generator=torch.Generator().manual_seed(20))

train_dataset = TransformDataset(train_dataset, aug_transform) if img_aug else TransformDataset(train_dataset, val_no_aug)
val_dataset = TransformDataset(val_dataset, val_no_aug)
#Dataloaders for datasets
train_loader = DataLoader(train_dataset, batch_size=100, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size = 100, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size = 100, shuffle=False)

#Model
torch.manual_seed(30)
ViT = VisionTransformer(img_size=cfg["img_size"], patch_size=cfg["patch_size"],d_model=dimension_model, num_heads=heads, 
num_blocks=blocks, blk_dropout=0.1, emb_dropout=0.1, num_channels=cfg["num_channels"]).to(device)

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

# Accuracy Data
best_accuracy = 0
train_loss_list = []
val_loss_list = []
val_accuracy_list = []
metric = torchmetrics.Accuracy(task='multiclass', num_classes=10).to(device)

# Epoch loop
last_best = 0 # Keeps track of how many Epochs have passed since a better model
for epoch in range(num_epochs):
    # Training Loop
    ViT.train()
    training_loss = 0.0
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)
        output = ViT(images)
        loss = criterion(output[0], labels)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        training_loss += loss.item()

    train_loss = training_loss / len(train_loader)
    train_loss_list.append(train_loss)

    # Validation Loop
    ViT.eval()
    validation_loss = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            output = ViT(images)
            loss = criterion(output[0], labels)
            validation_loss += loss.item()
            metric.update(output[0], labels)
    val_loss = validation_loss / len(val_loader) #val_loss is loss avg, validation_loss is total loss across whole epoch.
    val_loss_list.append(val_loss)
    val_accuracy = metric.compute()
    val_accuracy_list.append(val_accuracy.item())
    metric.reset()

    if best_accuracy < val_accuracy:
        torch.save(ViT.state_dict(), f"vit_{ViT_dataset}_imgaug_{img_aug}.pt")
        best_accuracy = val_accuracy
        last_best = 0
    else: last_best += 1

    print(f"epoch: {epoch + 1}, train loss: {train_loss:.4f}, val loss: {val_loss:.4f}, val accuracy: {val_accuracy:.4f}")
    

    if last_best >= 10: #If there hasn't been a better model for 10 epochs, leaves for loop.
        break
            
#Testing Loop
ViT.load_state_dict(torch.load(f"vit_{ViT_dataset}_imgaug_{img_aug}.pt", weights_only=True, map_location=device))
ViT.eval()
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        output = ViT(images)
        metric.update(output[0], labels)
    test_accuracy = metric.compute()
    metric.reset()

print(f"Test accuracy: {test_accuracy.item()}")

# Saving Data as numpy arrays
np.savez(f"outputs/train_val_list_{ViT_dataset}_imgaug_{img_aug}.npz", train_loss=np.array(train_loss_list),
val_loss = np.array(val_loss_list), val_acc = np.array(val_accuracy_list), test_acc = test_accuracy.item())

# Graphing Training & Validation Loss on one graph, another graph with validation accuracy
fig, (ax1, ax2) = plt.subplots(figsize=(10, 4), nrows=1, ncols=2, layout="constrained")
ax1.plot(range(1, len(train_loss_list)+1), train_loss_list, label = "Training Loss")
ax1.plot(range(1, len(val_loss_list)+1), val_loss_list, label = "Validation Loss")
ax2.plot(range(1, len(val_accuracy_list)+1), val_accuracy_list)

ax1.set_title("Training and Validation Loss")
ax2.set_title("Validation Accuracy")

ax1.set_xlabel("Epochs")
ax2.set_xlabel("Epochs")

ax1.set_ylabel("Loss")
ax2.set_ylabel("Accuracy")

ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
ax2.xaxis.set_major_locator(MaxNLocator(integer=True))

ax1.legend()

fig.savefig(f'outputs/Training_Curves_{ViT_dataset}_imgaug_{img_aug}.png', dpi=200)
plt.show()