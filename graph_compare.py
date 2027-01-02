import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

with np.load("outputs/train_val_list_CIFAR_imgaug_True.npz") as data:
  aug_train_loss = data['train_loss']
  aug_val_loss = data['val_loss']
  aug_val_acc = data['val_acc']

with np.load("outputs/train_val_list_CIFAR_imgaug_False.npz") as data:
  noaug_train_loss = data['train_loss']
  noaug_val_loss = data['val_loss']
  noaug_val_acc = data['val_acc']

fig, (ax1, ax2) = plt.subplots(figsize=(10, 4), nrows=1, ncols=2, layout="constrained")

ax1.plot(range(1, len(aug_train_loss)+1), aug_train_loss, label = "Aug: Train", color='blue', linestyle="--")
ax1.plot(range(1, len(noaug_train_loss)+1), noaug_train_loss, label = "No Aug: Train", color='blue')

ax1.plot(range(1, len(aug_val_loss)+1), aug_val_loss, label = "Aug: Val", color='orange', linestyle="--")
ax1.plot(range(1, len(noaug_val_loss)+1), noaug_val_loss, label = "No Aug: Val", color='orange')

ax2.plot(range(1, len(aug_val_acc)+1), aug_val_acc, label = "Aug: Accuracy", color='orange', linestyle='--')
ax2.plot(range(1, len(noaug_val_acc)+1), noaug_val_acc, label = "No Aug: Accuracy", color='blue')

ax1.set_title("Training and Validation Loss")
ax2.set_title("Validation Accuracy")

ax1.set_xlabel("Epochs")
ax2.set_xlabel("Epochs")

ax1.set_ylabel("Loss")
ax2.set_ylabel("Accuracy")

ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
ax2.xaxis.set_major_locator(MaxNLocator(integer=True))

ax1.legend(fontsize='small')
ax2.legend(fontsize='small')

fig.suptitle("CIFAR-10: Data Augmentation Affect")
fig.savefig(f'outputs/Training_Curves_CIFAR_aug_comparison.png', dpi=200)