import datetime
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from models.Densenet import DenseNet
from models.Resnet import ResNet152
from datasets.generate_data import train_data, val_data, get_original_dataset, get_augmented_dataset
from .trainer import training_loop


# hyper parameters
date = datetime.datetime.strftime(datetime.datetime.now(), '%Y_%m_%d_%H_%M_%S')
epochs = 50
batch_size = 32
model = DenseNet(2, [6, 12, 48, 32], 3, 32)
train_dataloader = DataLoader(
    train_data,
    batch_size,
    shuffle=True
)
val_dataloader = DataLoader(
    val_data,
    batch_size,
    shuffle=False
)
loss_fn = nn.BCELoss()
optimizer = torch.optim.AdamW(model.parameters())

# for batch, (x, y) in enumerate(train_dataloader):
#     print(batch)
#     print(x.shape)


training_loop(
    model,
    train_dataloader,
    val_dataloader,
    loss_fn,
    optimizer,
    epochs,
    patience=10,
    save_path=f"model_weights/best_model_{date}.pth",
    pre_trained_weights=None,
    metrics=f1_score
)

