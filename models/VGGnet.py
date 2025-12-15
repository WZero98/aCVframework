import torch
import torch.nn as nn
import cv2
from collections import OrderedDict


class StackConv(nn.Module):
    def __init__(self,
                 nums_layer: int,
                 kernel_size,
                 in_channels: int,
                 out_channels: int,
                 stride,
                 padding) -> None:
        super().__init__()
        self.conv = nn.Sequential()
        self.layers = nn.Sequential(
            OrderedDict(
                [
                    ('conv', nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)),
                    ('relu', nn.ReLU(inplace=True))
                ]
            )
        )
        for i in range(nums_layer):
            self.conv.extend(self.layers)
            self.layers = nn.Sequential(
                OrderedDict(
                    [
                        ('conv', nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding)),
                        ('relu', nn.ReLU(inplace=True))
                    ]
                )
            )

    def forward(self, x_in):
        return self.conv(x_in)


class VGGNet19(nn.Module):
    def __init__(self, num_classes: int = 1000, dropout: float = 0.5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            OrderedDict(
                [
                    ('stackconv1', StackConv(2, 3, 3, 64, 1, 1)),
                    ('maxpool1', nn.MaxPool2d(2, 2)),
                    ('stackconv2', StackConv(2, 3, 64, 128, 1, 1)),
                    ('maxpool2', nn.MaxPool2d(2, 2)),
                    ('stackconv3', StackConv(4, 3, 128, 256, 1, 1)),
                    ('maxpool3', nn.MaxPool2d(2, 2)),
                    ('stackconv4', StackConv(4, 3, 256, 512, 1, 1)),
                    ('maxpool4', nn.MaxPool2d(2, 2)),
                    ('stackconv5', StackConv(4, 3, 512, 512, 1, 1)),
                    ('maxpool5', nn.MaxPool2d(2, 2))
                ]
            )
        )
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.fc = nn.Sequential(
            OrderedDict(
                [
                    ('fc1', nn.Linear(512*7*7, 4096)),
                    ('relu1', nn.ReLU(inplace=True)),
                    ('dropout1', nn.Dropout(p=dropout)),
                    ('fc2', nn.Linear(4096, 4096)),
                    ('relu2', nn.ReLU(inplace=True)),
                    ('dropout2', nn.Dropout(p=dropout)),
                    ('fc3', nn.Linear(4096, num_classes)),
                    ('softmax', nn.Softmax(dim=1))
                ]
            )
        )

    def forward(self, x_in):
        x = self.features(x_in)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        prob = self.fc(x)
        return prob


def parameters_sum(models: nn.Module):
    return sum(p.numel() for p in models.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = VGGNet19(num_classes=2).to(device)
    x = cv2.imread('datasets/train/images/00054_145.jpg')
    # input = cv2.resize(input, dsize=(224, 224))
    input_t = torch.tensor(x, device=device, dtype=torch.float).permute(2, 0, 1).unsqueeze(0)
    output = model(input_t)
    print(output.shape)
    print(output)
    print(f"参数数：{parameters_sum(model)}")
