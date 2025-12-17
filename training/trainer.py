import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch import Tensor
from torch.optim import Optimizer
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score


def validation_loop(model: nn.Module, dataloader: DataLoader, metrics, **kwargs):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model.eval()
    size = 0
    pred = []
    true = []
    with torch.no_grad():
        for batch, (x, y) in enumerate(dataloader):
            y = y['label']  # only classification task
            x, y = x.to(device), y.to(device)
            batch_size = x.shape[0]
            pred.append(model(x))
            true.append(y)
            size += batch_size

    pred = torch.cat(pred, dim=0)
    true = torch.cat(true, dim=0)
    pred = (pred >= 0.5).to('cpu')
    true = true.to('cpu')
    total_score = metrics(true, pred, **kwargs)
    print(f"Current Score: {total_score:>.6f}\n")
    return total_score


def training_loop(model: nn.Module, train_data: DataLoader, val_data: DataLoader,
                  criterion: nn.Module, optimizer: Optimizer, epochs: int,
                  patience=10, save_path="model_weights/best_model.pth",
                  pre_trained_weights=None,
                  metrics=f1_score, **kwargs):
    """
    a training loop function
    :param model:
    :param train_data:
    :param val_data:
    :param criterion:
    :param optimizer:
    :param epochs:
    :param patience:
    :param save_path:
    :param pre_trained_weights:
    :param metrics:
    :return:
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    if pre_trained_weights is not None:
        model.load_state_dict(pre_trained_weights)

    # variables for early stopping
    best_score = 0
    epochs_no_improve = 0
    history_weights = []  # list buffer to store weights for rollback

    for epoch in range(epochs):
        # training part
        model.train()
        total_loss = 0
        size = 0

        for batch, (x, y) in enumerate(train_data):
            y = y['label']  # only classification task
            x, y = x.to(device), y.to(device)
            batch_size = x.shape[0]
            pred = model(x)
            loss = criterion(pred, y)
            total_loss += loss.item()
            size += batch_size

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if batch + 1 % 10 == 0:
                print(f"current batch: {batch + 1:>d}")

        avg_loss = total_loss/len(train_data)
        print(f"========= Epoch{epoch + 1}/{epochs} =========: \n")
        print(f"Average Loss: {avg_loss:>.6f}")

        # validation part
        val_score = validation_loop(model, val_data, metrics, **kwargs)

        # ====== 保存当前模型权重以备回滚 ======
        history_weights.append(model.state_dict())
        history_weights = history_weights[-patience:]

        # ====== 监测性能提升 ======
        if val_score > best_score:
            best_score = val_score
            epochs_no_improve = 0
            print(f"  -> Validation metrics score improved.")
        else:
            epochs_no_improve += 1
            print(f"  -> No improvement for {epochs_no_improve} epoch(s).")

        # ====== 检测是否触发回滚 ======
        if epochs_no_improve >= patience:
            rollback_epoch = epoch - patience + 1
            target_state_dict = history_weights[-patience]
            torch.save(target_state_dict, save_path)
            print(f"*** Performance dropped for {patience} epochs → "
                  f"rollback and save weights of epoch {rollback_epoch} to {save_path} ***")
            return  # 结束训练

    # 如果训练期间没有回滚也会保存最佳模型
    torch.save(model.state_dict(), save_path)
    print(f"Training completed. Best validation metrics score model saved to {save_path}.")

