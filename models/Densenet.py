import torch
import torch.nn as nn
from typing import List, Tuple, Optional
from torch import Tensor
import cv2
from collections import OrderedDict
from .Resnet import count_parameters


class NormReLUConv(nn.Module):
    def __init__(
            self,
            in_channels: int, out_channels: int,
            kernel_size=3,
            stride=1, padding=1, dilation=1,
            norm_ly=nn.BatchNorm2d, norm_kwargs: Optional[dict] = None,
            use_bottleneck: bool = True
    ):
        super().__init__()
        # parameters
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.norm_ly = norm_ly
        self.norm_kwargs = norm_kwargs
        self.use_bottleneck = use_bottleneck

        # layers
        if self.norm_kwargs is not None:
            normalization1 = self.norm_ly(self.in_channels, **self.norm_kwargs)
            normalization2 = self.norm_ly(self.out_channels * 4, **self.norm_kwargs)
        else:
            normalization1 = self.norm_ly(self.in_channels)
            normalization2 = self.norm_ly(self.out_channels * 4)

        if self.use_bottleneck:
            self.norm_relu_conv = nn.Sequential(
                normalization1,
                nn.ReLU(inplace=True),
                nn.Conv2d(self.in_channels, self.out_channels * 4, 1, 1),
                normalization2,
                nn.ReLU(inplace=True),
                nn.Conv2d(self.out_channels * 4, self.out_channels, self.kernel_size, self.stride, self.padding,
                          self.dilation)
            )
        else:
            self.norm_relu_conv = nn.Sequential(
                normalization1,
                nn.ReLU(inplace=True),
                nn.Conv2d(self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding,
                          self.dilation)
            )

    def forward(self, x_input: Tensor) -> Tensor:
        return self.norm_relu_conv(x_input)


class ConvNormReLU(nn.Module):
    def __init__(
            self,
            in_channels: int, out_channels: int,
            kernel_size=3,
            stride=1, padding=0, dilation=1,
            norm_ly=nn.BatchNorm2d, norm_kwargs: Optional[dict] = None,
            use_bottleneck: bool = True
    ):
        super().__init__()
        # parameters
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.norm_ly = norm_ly
        self.norm_kwargs = norm_kwargs
        self.use_bottleneck = use_bottleneck

        # layers
        if self.norm_kwargs is not None:
            normalization1 = self.norm_ly(self.out_channels, **self.norm_kwargs)
            normalization2 = self.norm_ly(self.out_channels * 4, **self.norm_kwargs)
        else:
            normalization1 = self.norm_ly(self.out_channels)
            normalization2 = self.norm_ly(self.out_channels * 4)

        if self.use_bottleneck:
            self.conv_norm_relu = nn.Sequential(
                nn.Conv2d(self.in_channels, self.out_channels * 4, 1, 1),
                normalization1,
                nn.ReLU(inplace=True),
                nn.Conv2d(self.out_channels * 4, self.out_channels, self.kernel_size, self.stride, self.padding,
                          self.dilation),
                normalization2,
                nn.ReLU(inplace=True)
            )
        else:
            self.conv_norm_relu = nn.Sequential(
                nn.Conv2d(self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding,
                          self.dilation),
                normalization1,
                nn.ReLU(inplace=True)
            )

    def forward(self, x_input: Tensor) -> Tensor:
        return self.conv_norm_relu(x_input)


class Denseblock(nn.Module):
    def __init__(
            self,
            num_layers: int,
            in_channels: int, k: int,
            base_conv=NormReLUConv,
            base_conv_kwargs: Optional[dict] = None
    ):
        super().__init__()
        # parameters
        self.num_layers = num_layers
        self.in_channels = in_channels
        self.k = k
        self.base_conv = base_conv
        self.base_conv_kwargs = base_conv_kwargs

        # default base conv kwargs
        if self.base_conv_kwargs is None:
            self.base_conv_kwargs = {
                'kernel_size': 3,
                'stride': 1,
                'padding': 1,
                'dilation': 1
            }

        # layers
        # the in_channels and out_channels of the first layer
        in_c = self.in_channels
        out_c = self.k
        layers = {}
        for i in range(0, self.num_layers):
            layers[f'layer{i + 1}'] = self.base_conv(in_c, out_c, **self.base_conv_kwargs)
            # update the in_channels and out_channels of the next layer
            in_c += out_c

        self.layers = nn.ModuleDict(layers)

    def forward(self, x_input: Tensor):
        current_input = [x_input]
        out = None
        for name, layer in self.layers.items():
            cat_input = torch.cat(current_input, 1)
            # print(name)
            out = layer(cat_input)
            current_input.append(out)
        return torch.cat(current_input, 1)


class TransitionLayer(nn.Module):
    def __init__(
            self,
            in_channels: int, out_channels: int,
            norm_ly=nn.BatchNorm2d, norm_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        # parameters
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm_ly = norm_ly
        self.norm_kwargs = norm_kwargs

        # layers
        if self.norm_kwargs is not None:
            self.norm = self.norm_ly(self.in_channels, **self.norm_kwargs)
        else:
            self.norm = self.norm_ly(self.in_channels)

        self.Conv1_1 = nn.Conv2d(self.in_channels, self.out_channels, 1, 1)
        self.AvgPool2_2 = nn.AvgPool2d(2, 2, 0)

    def forward(self, x_input: Tensor):
        out = self.norm(x_input)
        out = self.Conv1_1(out)
        out = self.AvgPool2_2(out)
        return out


class DenseNet(nn.Module):
    def __init__(
            self,
            num_classes: int,
            num_layers_of_blocks: List[int] | Tuple[int],
            in_channels: int, k: int,
            base_conv=NormReLUConv,
            base_conv_kwargs: Optional[dict] = None
    ):
        """
        :param num_classes:
        :param num_layers_of_blocks: the number of dense blocks, and the number of layers of base convolution layers
            for example: [6, 12, 24, 16] means that there are 4 dense blocks. The 4 dense blocks have 6, 12, 24, 16
            base convolution layers respectively.
        :param in_channels:
        :param k: the Growth rate of DenseNet
        :param base_conv:
        """
        super().__init__()
        # parameters
        if num_classes > 2:
            self.num_classes = num_classes
        else:
            self.num_classes = 1
        self.num_layers_of_blocks = num_layers_of_blocks
        self.in_channels = in_channels
        self.k = k
        self.base_conv = base_conv
        self.base_conv_kwargs = base_conv_kwargs

        # default base conv kwargs
        if self.base_conv_kwargs is None:
            self.base_conv_kwargs = {
                'kernel_size': 3,
                'stride': 1,
                'padding': 1,
                'dilation': 1
            }

        # layers
        self.initial_conv = nn.Sequential(
            nn.Conv2d(self.in_channels, 2 * self.k, 7, 2, 3),
            nn.BatchNorm2d(2 * self.k),
            nn.ReLU(inplace=True)
        )
        self.initial_pool = nn.MaxPool2d(3, 2, 1)

        denseblocks = OrderedDict([])
        # the in_channels of the first dense blocks
        in_c = 2 * self.k
        for i, num in enumerate(self.num_layers_of_blocks):
            if i == 0:
                # the first dense blocks has 2 * k in_channels
                dense_transition_block = nn.Sequential(
                    Denseblock(num, in_c, self.k, self.base_conv, self.base_conv_kwargs),
                    TransitionLayer(self.k * num + in_c, (self.k * num + in_c) // 2)
                )
            elif i == (len(self.num_layers_of_blocks) - 1):
                # the last dense blocks do not have TransitionLayer
                dense_transition_block = Denseblock(num, in_c, self.k, self.base_conv, self.base_conv_kwargs)
            else:
                # the middle dense blocks has k in_channels
                dense_transition_block = nn.Sequential(
                    Denseblock(num, in_c, self.k, self.base_conv, self.base_conv_kwargs),
                    TransitionLayer(self.k * num + in_c, (self.k * num + in_c) // 2)
                )
            denseblocks[f'Denseblock{i + 1}'] = dense_transition_block
            # update the in_channels of the next dense blocks
            in_c = (self.k * num + in_c) // 2

        self.denseblocks = nn.Sequential(denseblocks)

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        if self.num_classes == 1:
            classfier_activation = nn.Sigmoid()
        else:
            classfier_activation = nn.Softmax(dim=1)

        self.classfier = nn.Sequential(
            nn.Linear(in_c * 2, self.num_classes),
            classfier_activation
        )

    def forward(self, x_input: Tensor):
        out = self.initial_conv(x_input)
        out = self.initial_pool(out)
        out = self.denseblocks(out)
        out = self.avg_pool(out)
        flatten_x = torch.flatten(out, 1)
        out = self.classfier(flatten_x)
        return out


if __name__ == '__main__':
    x_1 = torch.randn((1, 3, 512, 512))
    m_1 = Denseblock(5, 3, 40)
    transition_ly = TransitionLayer(3, 40)
    densenet_121 = DenseNet(2, [6, 12, 24, 16], 3, 32)
    densenet_169 = DenseNet(1000, [6, 12, 32, 32], 3, 32)
    densenet_201 = DenseNet(1000, [6, 12, 48, 32], 3, 32)
    densenet_161 = DenseNet(1000, [6, 12, 36, 24], 3, 48)
    print(m_1(x_1).shape)
    print(transition_ly(x_1).shape)
    print(densenet_201(x_1).shape)
    print(count_parameters(densenet_121))
    print(count_parameters(densenet_169))
    print(count_parameters(densenet_161))
    print(count_parameters(densenet_201))
    from torchvision.models import densenet121, densenet169, densenet161, densenet201
    model = densenet161()
    print(count_parameters(densenet121()))
    print(count_parameters(densenet169()))
    print(count_parameters(densenet161()))
    print(count_parameters(densenet201()))

