# src/models.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models.resnet import Bottleneck
from torchvision.ops import FeaturePyramidNetwork
from collections import OrderedDict


# --- 1. 基础模块 (DropPath, CBAM) ---
# [这部分代码保持不变]
def drop_path(x, drop_prob: float = 0., training: bool = False, scale_by_keep: bool = True):
    if drop_prob == 0. or not training: return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep: random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__();
        self.drop_prob = drop_prob;
        self.scale_by_keep = scale_by_keep

    def forward(self, x): return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self) -> str: return f'drop_prob={round(self.drop_prob, 3)}'


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__();
        self.avg_pool = nn.AdaptiveAvgPool2d(1);
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False), nn.ReLU(),
                                nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x));
        max_out = self.fc(self.max_pool(x));
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__();
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False);
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True);
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1);
        x_cat = self.conv1(x_cat)
        return self.sigmoid(x_cat)


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__();
        self.ca = ChannelAttention(in_planes, ratio);
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.ca(x) * x;
        x = self.sa(x) * x
        return x


# --- 2. 为消融实验设计的、更灵活的模块 ---
class EnhancedBottleneck(Bottleneck):
    def __init__(self, inplanes, planes, stride=1, downsample=None, drop_path_prob=0., use_cbam=True):
        super().__init__(inplanes, planes, stride, downsample)
        self.use_cbam = use_cbam
        if self.use_cbam:
            self.cbam = CBAM(planes * self.expansion)
        self.drop_path = DropPath(drop_path_prob) if drop_path_prob > 0. else nn.Identity()

    def forward(self, x):
        identity = x
        out = self.conv1(x);
        out = self.bn1(out);
        out = self.relu(out)
        out = self.conv2(out);
        out = self.bn2(out);
        out = self.relu(out)
        out = self.conv3(out);
        out = self.bn3(out)
        if self.use_cbam:
            out = self.cbam(out)
        out = self.drop_path(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


def create_base_resnet_backbone(pretrained=True, drop_path_rate=0., use_cbam_in_block=False):
    base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)

    if drop_path_rate > 0. or use_cbam_in_block:
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, 16)]
        dpr_iter = iter(dpr)

        def replace_bottlenecks(module):
            for name, child_module in module.named_children():
                if isinstance(child_module, Bottleneck):
                    setattr(module, name, EnhancedBottleneck(
                        inplanes=child_module.conv1.in_channels,
                        planes=child_module.conv2.out_channels,
                        stride=child_module.stride,
                        downsample=child_module.downsample,
                        drop_path_prob=next(dpr_iter, drop_path_rate),
                        use_cbam=use_cbam_in_block
                    ))
                else:
                    replace_bottlenecks(child_module)

        replace_bottlenecks(base_model)

    base_model.fc = nn.Identity()
    return base_model


class FPNWrapper(nn.Module):
    def __init__(self, backbone, fpn_out_channels=256):
        super().__init__()
        self.backbone = backbone
        self.fpn = FeaturePyramidNetwork(in_channels_list=[256, 512, 1024, 2048], out_channels=fpn_out_channels)
        self.output_feature_dim = fpn_out_channels * 4

    def forward(self, x):
        features = OrderedDict()
        x = self.backbone.conv1(x);
        x = self.backbone.bn1(x);
        x = self.backbone.relu(x);
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x);
        features['0'] = x
        x = self.backbone.layer2(x);
        features['1'] = x
        x = self.backbone.layer3(x);
        features['2'] = x
        x = self.backbone.layer4(x);
        features['3'] = x
        fpn_features = self.fpn(features)
        pooled = [F.adaptive_avg_pool2d(feat, 1).flatten(1) for feat in fpn_features.values()]
        return torch.cat(pooled, dim=1)


# --- 此处为关键修改 ---
class StandardHeadWrapper(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        # 标准的torchvision ResNet在其forward函数中已经包含了avgpool和flatten
        # 所以我们不再需要额外的池化层。
        # self.pool = nn.AdaptiveAvgPool2d((1, 1)) # <-- 移除此行
        self.output_feature_dim = 2048

    def forward(self, x):
        # backbone的输出已经是 [batch_size, 2048] 的2D向量
        x = self.backbone(x)
        # x = self.pool(x) # <-- 移除此行
        # return x.flatten(1) # <-- backbone已经展平，此行也无需
        return x


# --- 3. 全新的“万能”模型创建函数 ---
def create_ablation_model(num_classes=2, pretrained=True, drop_path_rate=0.2, dropout_p=0.5,
                          use_fpn=True, use_cbam=True):
    print(
        f" => Creating Ablation Model with: FPN={'On' if use_fpn else 'Off'}, CBAM={'On' if use_cbam else 'Off'}, DropPath_Rate={drop_path_rate}")

    backbone = create_base_resnet_backbone(pretrained=pretrained, drop_path_rate=drop_path_rate,
                                           use_cbam_in_block=use_cbam)

    if use_fpn:
        feature_extractor = FPNWrapper(backbone)
    else:
        # 对于非FPN情况，我们直接使用backbone（它会输出展平的向量）
        feature_extractor = StandardHeadWrapper(backbone)

    classifier_head = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(feature_extractor.output_feature_dim, num_classes)
    )

    final_model = nn.Sequential(
        feature_extractor,
        classifier_head
    )

    return final_model