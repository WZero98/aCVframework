import torch
import torch.nn as nn
from typing import List, Tuple, Optional
from torch import Tensor
import cv2
from collections import OrderedDict


def count_parameters(model: nn.Module):
    return sum([torch.numel(p) for p in model.parameters() if p.requires_grad])


class BottleneckBlock(nn.Module):
    def __init__(
            self,
            in_channels: int,
            out_channels: List[int] | Tuple[int],
            normalization_ly=nn.BatchNorm2d, normalization_ly_kwargs: Optional[dict] = None,
            activation_ly=nn.ReLU, activation_kwargs: Optional[dict] = None,
            down_sampling=False,
            projection=False
    ):
        """
        The bottleneck base blocks of ResNet50 101 and 152
        :param in_channels:
        :param out_channels:
        :param normalization_ly:
        :param normalization_ly_kwargs:
        :param activation_ly:
        :param activation_kwargs:
        :param down_sampling:
        :param projection:
        """
        super().__init__()
        # parameters
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalization_ly = normalization_ly
        self.normalization_ly_kwargs = normalization_ly_kwargs
        self.activation_ly = activation_ly
        self.activation_ly_kwargs = activation_kwargs
        self.down_sampling = down_sampling
        self.projection = projection

        # convolution layers
        self.ly_1 = nn.Conv2d(self.in_channels, self.out_channels[0], 1)
        # The bottleneck of TorchVision places the stride for downsampling to the second 3x3 convolution
        # while the original paper places it to the first 1x1 convolution.
        # This variant improves the accuracy and is known as ResNet V1.5.
        if self.down_sampling:
            self.ly_2 = nn.Conv2d(self.out_channels[0], self.out_channels[1], 3, stride=2, padding=1)
        else:
            self.ly_2 = nn.Conv2d(self.out_channels[0], self.out_channels[1], 3, padding=1)
        self.ly_3 = nn.Conv2d(self.out_channels[1], self.out_channels[2], 1)

        # normalization layers
        if self.normalization_ly_kwargs is not None:
            self.normalization_1 = self.normalization_ly(self.out_channels[0], **self.normalization_ly_kwargs)
            self.normalization_2 = self.normalization_ly(self.out_channels[1], **self.normalization_ly_kwargs)
            self.normalization_3 = self.normalization_ly(self.out_channels[2], **self.normalization_ly_kwargs)
        else:
            self.normalization_1 = self.normalization_ly(self.out_channels[0])
            self.normalization_2 = self.normalization_ly(self.out_channels[1])
            self.normalization_3 = self.normalization_ly(self.out_channels[2])

        # activation layers
        if self.activation_ly_kwargs is not None:
            self.activation_1 = self.activation_ly(**self.activation_ly_kwargs)
            self.activation_2 = self.activation_ly(**self.activation_ly_kwargs)
            self.activation_3 = self.activation_ly(**self.activation_ly_kwargs)
        else:
            self.activation_1 = self.activation_ly()
            self.activation_2 = self.activation_ly()
            self.activation_3 = self.activation_ly()

        # projection
        if self.projection and self.down_sampling:
            self.projection_ly = nn.Conv2d(self.in_channels, self.out_channels[2], 1, 2)
        elif self.projection and not self.down_sampling:
            self.projection_ly = nn.Conv2d(self.in_channels, self.out_channels[2], 1, 1)

    def forward(self, x_input: Tensor):
        identity_x = x_input

        out = self.ly_1(x_input)
        out = self.normalization_1(out)
        out = self.activation_1(out)

        out = self.ly_2(out)
        out = self.normalization_2(out)
        out = self.activation_2(out)

        out = self.ly_3(out)
        out = self.normalization_3(out)

        if self.projection:
            out = out + self.projection_ly(identity_x)
        else:
            out = out + identity_x

        out = self.activation_3(out)
        return out


class StackedConvs(nn.Module):
    def __init__(
            self,
            num_layers: int,
            in_channels: int,
            out_channels: List[int] | Tuple[int],
            normalization_ly=nn.BatchNorm2d, normalization_ly_kwargs: Optional[dict] = None,
            activation_ly=nn.ReLU, activation_kwargs: Optional[dict] = None,
            down_sampling=False,
            projection=False
    ):
        """
        The stacked bottleneck blocks
        :param num_layers:
        :param in_channels:
        :param out_channels:
        :param normalization_ly:
        :param normalization_ly_kwargs:
        :param activation_ly:
        :param activation_kwargs:
        :param down_sampling:
        :param projection:
        """
        super().__init__()
        # parameters
        self.num_layers = num_layers
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalization_ly = normalization_ly
        self.normalization_ly_kwargs = normalization_ly_kwargs
        self.activation_ly = activation_ly
        self.activation_ly_kwargs = activation_kwargs
        self.down_sampling = down_sampling
        self.projection = projection

        # modules
        # the first bottle neck layer may need down-sampling or projection
        self.stacked_bottlenecks = nn.Sequential(
            BottleneckBlock(
                self.in_channels, self.out_channels,
                self.normalization_ly, self.normalization_ly_kwargs,
                self.activation_ly, self.activation_ly_kwargs,
                down_sampling=self.down_sampling,
                projection=self.projection
            )
        )
        for i in range(1, num_layers):
            self.stacked_bottlenecks.append(
                BottleneckBlock(
                    self.out_channels[-1], self.out_channels,
                    self.normalization_ly, self.normalization_ly_kwargs,
                    self.activation_ly, self.activation_ly_kwargs
                )
            )

    def forward(self, x_input: Tensor):
        return self.stacked_bottlenecks(x_input)


class ResNet50(nn.Module):
    def __init__(
            self,
            num_classes: int,
            in_channels: int,
            normalization_ly=nn.BatchNorm2d, normalization_ly_kwargs: Optional[dict] = None,
            activation_ly=nn.ReLU, activation_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        # parameters
        if num_classes > 2:
            self.num_classes = num_classes
        else:
            self.num_classes = 1
        self.in_channels = in_channels
        self.normalization_ly = normalization_ly
        self.normalization_ly_kwargs = normalization_ly_kwargs
        self.activation_ly = activation_ly
        self.activation_ly_kwargs = activation_kwargs

        # layers
        if self.normalization_ly_kwargs is not None:
            normalization1 = self.normalization_ly(64, **self.normalization_ly_kwargs)
        else:
            normalization1 = self.normalization_ly(64)
        if self.activation_ly_kwargs is not None:
            activation1 = self.activation_ly(**self.activation_ly_kwargs)
        else:
            activation1 = self.activation_ly()

        self.conv1 = nn.Sequential(
            nn.Conv2d(self.in_channels, 64, 7, 2, 3, bias=False),
            normalization1,
            activation1
        )

        self.conv2 = nn.Sequential(
            OrderedDict([
                ('down-sampling', nn.MaxPool2d(3, 2, 1)),
                ('stacked_convs', StackedConvs(3, 64, [64, 64, 256],
                                               activation_kwargs={'inplace': True}, projection=True))
            ])
        )
        self.conv3 = StackedConvs(4, 256, [128, 128, 512],
                                  activation_kwargs={'inplace': True}, down_sampling=True, projection=True)
        self.conv4 = StackedConvs(6, 512, [256, 256, 1024],
                                  activation_kwargs={'inplace': True}, down_sampling=True, projection=True)
        self.conv5 = StackedConvs(3, 1024, [512, 512, 2048],
                                  activation_kwargs={'inplace': True}, down_sampling=True, projection=True)

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        if self.num_classes == 1:
            classfier_activation = nn.Sigmoid()
        else:
            classfier_activation = nn.Softmax(dim=1)
        self.classfier = nn.Sequential(
            nn.Linear(2048, self.num_classes),
            classfier_activation
        )

        # initial weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x_input):
        out = self.conv1(x_input)
        out = self.conv2(out)
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.conv5(out)
        out = self.avg_pool(out)
        flatten_x = torch.flatten(out, 1)
        out = self.classfier(flatten_x)
        return out


class ResNet101(nn.Module):
    def __init__(
            self,
            num_classes: int,
            in_channels: int,
            normalization_ly=nn.BatchNorm2d, normalization_ly_kwargs: Optional[dict] = None,
            activation_ly=nn.ReLU, activation_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        # parameters
        if num_classes > 2:
            self.num_classes = num_classes
        else:
            self.num_classes = 1
        self.in_channels = in_channels
        self.normalization_ly = normalization_ly
        self.normalization_ly_kwargs = normalization_ly_kwargs
        self.activation_ly = activation_ly
        self.activation_ly_kwargs = activation_kwargs

        # layers
        if self.normalization_ly_kwargs is not None:
            normalization1 = self.normalization_ly(64, **self.normalization_ly_kwargs)
        else:
            normalization1 = self.normalization_ly(64)
        if self.activation_ly_kwargs is not None:
            activation1 = self.activation_ly(**self.activation_ly_kwargs)
        else:
            activation1 = self.activation_ly()

        self.conv1 = nn.Sequential(
            nn.Conv2d(self.in_channels, 64, 7, 2, 3, bias=False),
            normalization1,
            activation1
        )

        self.conv2 = nn.Sequential(
            OrderedDict([
                ('down-sampling', nn.MaxPool2d(3, 2, 1)),
                ('stacked_convs', StackedConvs(3, 64, [64, 64, 256],
                                               activation_kwargs={'inplace': True}, projection=True))
            ])
        )
        self.conv3 = StackedConvs(4, 256, [128, 128, 512],
                                  activation_kwargs={'inplace': True}, down_sampling=True, projection=True)
        self.conv4 = StackedConvs(23, 512, [256, 256, 1024],
                                  activation_kwargs={'inplace': True}, down_sampling=True, projection=True)
        self.conv5 = StackedConvs(3, 1024, [512, 512, 2048],
                                  activation_kwargs={'inplace': True}, down_sampling=True, projection=True)

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        if self.num_classes == 1:
            classfier_activation = nn.Sigmoid()
        else:
            classfier_activation = nn.Softmax(dim=1)
        self.classfier = nn.Sequential(
            nn.Linear(2048, self.num_classes),
            classfier_activation
        )

        # initial weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x_input):
        out = self.conv1(x_input)
        out = self.conv2(out)
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.conv5(out)
        out = self.avg_pool(out)
        flatten_x = torch.flatten(out, 1)
        out = self.classfier(flatten_x)
        return out


class ResNet152(nn.Module):
    def __init__(
            self,
            num_classes: int,
            in_channels: int,
            normalization_ly=nn.BatchNorm2d, normalization_ly_kwargs: Optional[dict] = None,
            activation_ly=nn.ReLU, activation_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        # parameters
        if num_classes > 2:
            self.num_classes = num_classes
        else:
            self.num_classes = 1
        self.in_channels = in_channels
        self.normalization_ly = normalization_ly
        self.normalization_ly_kwargs = normalization_ly_kwargs
        self.activation_ly = activation_ly
        self.activation_ly_kwargs = activation_kwargs

        # layers
        if self.normalization_ly_kwargs is not None:
            normalization1 = self.normalization_ly(64, **self.normalization_ly_kwargs)
        else:
            normalization1 = self.normalization_ly(64)
        if self.activation_ly_kwargs is not None:
            activation1 = self.activation_ly(**self.activation_ly_kwargs)
        else:
            activation1 = self.activation_ly()

        self.conv1 = nn.Sequential(
            nn.Conv2d(self.in_channels, 64, 7, 2, 3, bias=False),
            normalization1,
            activation1
        )

        self.conv2 = nn.Sequential(
            OrderedDict([
                ('down-sampling', nn.MaxPool2d(3, 2, 1)),
                ('stacked_convs', StackedConvs(3, 64, [64, 64, 256],
                                               activation_kwargs={'inplace': True}, projection=True))
            ])
        )
        self.conv3 = StackedConvs(8, 256, [128, 128, 512],
                                  activation_kwargs={'inplace': True}, down_sampling=True, projection=True)
        self.conv4 = StackedConvs(36, 512, [256, 256, 1024],
                                  activation_kwargs={'inplace': True}, down_sampling=True, projection=True)
        self.conv5 = StackedConvs(3, 1024, [512, 512, 2048],
                                  activation_kwargs={'inplace': True}, down_sampling=True, projection=True)

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        if self.num_classes == 1:
            classfier_activation = nn.Sigmoid()
        else:
            classfier_activation = nn.Softmax(dim=1)
        self.classfier = nn.Sequential(
            nn.Linear(2048, self.num_classes),
            classfier_activation
        )

        # initial weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x_input):
        out = self.conv1(x_input)
        out = self.conv2(out)
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.conv5(out)
        out = self.avg_pool(out)
        flatten_x = torch.flatten(out, 1)
        out = self.classfier(flatten_x)
        return out


if __name__ == '__main__':
    x = torch.randn((1, 3, 25, 25))
    x_1 = torch.randn((1, 256, 25, 25))
    x_2 = torch.randn((1, 3, 512, 512))
    m = BottleneckBlock(3, [64, 64, 256], activation_kwargs={'inplace': True}, projection=True)
    m_1 = BottleneckBlock(3, [64, 64, 256], activation_kwargs={'inplace': True}, down_sampling=True, projection=True)
    m_2 = StackedConvs(3, 3, [64, 64, 256], activation_kwargs={'inplace': True}, projection=True)
    m_3 = StackedConvs(3, 3, [64, 64, 256], activation_kwargs={'inplace': True}, down_sampling=True, projection=True)
    print(m(x).shape)
    print(m_1(x).shape)
    print(m_2(x).shape)
    print(m_3(x).shape)

    m_4 = ResNet50(1000, 3, activation_kwargs={'inplace': True})
    print(m_4(x_2).shape)
    print(count_parameters(m_4))

    res101 = ResNet101(1000, 3, activation_kwargs={'inplace': True})
    print(res101(x_2).shape)
    print(count_parameters(res101))

    res152 = ResNet152(1000, 3, activation_kwargs={'inplace': True})
    print(res152(x_2).shape)
    print(count_parameters(res152))
