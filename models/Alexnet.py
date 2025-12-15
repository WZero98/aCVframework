# Author: Wang Pengyu
# Create Date: 2025/11/19

import torch
import torch.nn as nn
import cv2
from collections import OrderedDict


class AlexNet(nn.Module):
    def __init__(self, num_classes: int = 1000, dropout: float = 0.5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=11, stride=4, padding=2),  # kernel_size = 11 is almost out of date in 2025
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(48, 128, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(128, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2)
        )
        # 原始模型是没有的，现代CNN常用，用于减少卷积特征变为1d时的参数量
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Linear(128 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, num_classes),
            nn.Softmax(dim=1)
        )

    def forward(self, x_in):
        x = self.features(x_in)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def parameters_sum(models: nn.Module):
    return sum(p.numel() for p in models.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AlexNet(num_classes=2).to(device)
    # model = VGGNet19(num_classes=2).to(device)
    x = cv2.imread('datasets/train/images/00054_145.jpg')
    # input = cv2.resize(input, dsize=(224, 224))
    input_t = torch.tensor(x, device=device, dtype=torch.float).permute(2, 0, 1).unsqueeze(0)
    output = model(input_t)
    print(output.shape)
    print(output)
    print(f"参数数：{parameters_sum(model)}")
