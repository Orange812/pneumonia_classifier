# src/models.py
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models.resnet import Bottleneck


# --- 1. 随机深度 (Stochastic Depth / DropPath) 模块 ---
def drop_path(x, drop_prob: float = 0., training: bool = False, scale_by_keep: bool = True):
    """
    Drop paths (Stochastic Depth) per sample.
    当应用于残差块的主路径时，按样本随机丢弃路径。
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # (B, 1, 1, 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self) -> str:
        return f'drop_prob={round(self.drop_prob, 3)}'


# --- 2. CBAM (Convolutional Block Attention Module) ---
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        x_cat = self.conv1(x_cat)
        return self.sigmoid(x_cat)


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.ca(x) * x
        x = self.sa(x) * x
        return x


# --- 3. 原始模型创建函数 (用于对比) ---
def create_resnet50_cbam(num_classes=2, pretrained=True, use_cbam=True, dropout_p=0.5):
    """创建带有或不带有 CBAM 和 Dropout 的 ResNet-50 模型"""
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)

    if use_cbam:
        print(" => Creating Standard ResNet-50 with CBAM at stage ends")
        model.layer1[-1].add_module("cbam", CBAM(256))
        model.layer2[-1].add_module("cbam", CBAM(512))
        model.layer3[-1].add_module("cbam", CBAM(1024))
        model.layer4[-1].add_module("cbam", CBAM(2048))
    else:
        print(" => Creating standard ResNet-50")

    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(num_ftrs, num_classes)
    )
    return model


# --- 4. 增强版模型模块与创建函数 ---
class EnhancedBottleneck(Bottleneck):
    """一个增强版的 ResNet Bottleneck 模块"""

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None, drop_path_prob=0.):
        super().__init__(inplanes, planes, stride, downsample, groups, base_width, dilation, norm_layer)
        self.cbam = CBAM(planes * self.expansion)
        self.drop_path = DropPath(drop_path_prob) if drop_path_prob > 0. else nn.Identity()

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out = self.cbam(out)
        out = self.drop_path(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


def create_advanced_resnet50(num_classes=2, pretrained=True, dropout_p=0.5, drop_path_rate=0.2):
    """创建一个使用 EnhancedBottleneck 的高级 ResNet-50 模型"""
    print(" => Creating Advanced ResNet-50 with deeply integrated CBAM and Stochastic Depth")
    base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)

    # 定义随机深度衰减规则
    dpr = [x.item() for x in torch.linspace(0, drop_path_rate, 16)]  # ResNet50有16个Bottleneck块: 3+4+6+3=16
    dpr_iter = iter(dpr)

    # 递归地替换所有 Bottleneck 模块
    def replace_bottlenecks(module):
        for name, child_module in module.named_children():
            if isinstance(child_module, Bottleneck):
                # 确定下一个 drop_path 概率
                current_dpr = next(dpr_iter, None)
                if current_dpr is None: current_dpr = drop_path_rate  # 以防万一

                # 获取原模块的参数
                inplanes = child_module.conv1.in_channels
                planes = child_module.conv2.out_channels // child_module.expansion
                stride = child_module.stride
                downsample = child_module.downsample

                setattr(module, name, EnhancedBottleneck(
                    inplanes, planes, stride, downsample, drop_path_prob=current_dpr
                ))
            else:
                replace_bottlenecks(child_module)

    replace_bottlenecks(base_model)

    num_ftrs = base_model.fc.in_features
    base_model.fc = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(num_ftrs, num_classes)
    )
    return base_model