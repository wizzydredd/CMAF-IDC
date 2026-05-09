import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
import timm


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)

    def forward(self, x):
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * attn


class ResNet18SpatialBranch(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        base = resnet18(weights=weights)

        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.spatial_attention(x)
        x = F.adaptive_avg_pool2d(x, (7, 7))
        return x


class MobileViTContextBranch(nn.Module):
    def __init__(self, pretrained=True, out_channels=512):
        super().__init__()

        self.backbone = timm.create_model(
            "mobilevit_xxs",
            pretrained=pretrained,
            features_only=True,
            out_indices=(-1,),
        )
        in_channels = self.backbone.feature_info.channels()[-1]

        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        x = self.backbone(x)[-1]
        x = self.proj(x)
        x = F.adaptive_avg_pool2d(x, (7, 7))
        return x


class CrossModalAttentionFusion(nn.Module):
    def __init__(self, dim=512, heads=8, dropout=0.1):
        super().__init__()
        assert dim % heads == 0

        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.log_tau = nn.Parameter(torch.zeros(heads))
        self.dropout = nn.Dropout(dropout)

        self.gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1),
            nn.BatchNorm2d(dim),
            nn.Sigmoid(),
        )

    def forward(self, spatial_feat, context_feat):
        b, c, h, w = spatial_feat.shape
        n = h * w

        spatial_tokens = spatial_feat.flatten(2).transpose(1, 2)
        context_tokens = context_feat.flatten(2).transpose(1, 2)

        q = self.q_proj(spatial_tokens)
        k = self.k_proj(context_tokens)
        v = self.v_proj(context_tokens)

        q = q.view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.heads, self.head_dim).transpose(1, 2)

        tau = torch.exp(self.log_tau).view(1, self.heads, 1, 1)

        attn_logits = torch.matmul(q, k.transpose(-2, -1))
        attn_logits = attn_logits / ((self.head_dim ** 0.5) * tau)

        attn = torch.softmax(attn_logits, dim=-1)
        attn = self.dropout(attn)

        attended = torch.matmul(attn, v)
        attended = attended.transpose(1, 2).contiguous().view(b, n, c)
        attended = self.out_proj(attended)
        attended_map = attended.transpose(1, 2).view(b, c, h, w)

        gate = self.gate(torch.cat([spatial_feat, attended_map], dim=1))
        fused = gate * attended_map + (1.0 - gate) * spatial_feat

        attention_entropy = -(attn * torch.log(attn + 1e-8)).sum(dim=-1).mean()

        return fused, attention_entropy, torch.exp(self.log_tau)


class CMAFNetIDC(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()

        self.spatial_branch = ResNet18SpatialBranch(pretrained=pretrained)
        self.context_branch = MobileViTContextBranch(pretrained=pretrained, out_channels=512)
        self.cmaf = CrossModalAttentionFusion(dim=512, heads=8, dropout=0.1)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        fs = self.spatial_branch(x)
        ft = self.context_branch(x)
        fused, attention_entropy, tau = self.cmaf(fs, ft)
        logits = self.classifier(fused)
        return {
            "logits": logits,
            "attention_entropy": attention_entropy,
            "tau": tau,
        }
