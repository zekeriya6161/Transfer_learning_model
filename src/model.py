from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights,resnet18

class ResNetFPNDetector(nn.Module):
    def __init__(self, num_classes: int = 3, fpn_channels: int = 256, dropout: float = 0.2, pretrained: bool = True) -> None:
        super().__init__()
        self.num_classes = num_classes
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1  
        self.layer2 = backbone.layer2  
        self.layer3 = backbone.layer3  
        self.layer4 = backbone.layer4 

  
        self.lat_l4 = nn.Conv2d(512, fpn_channels, kernel_size=1, bias=False)
        self.lat_l3 = nn.Conv2d(256, fpn_channels, kernel_size=1, bias=False)
        self.lat_l2 = nn.Conv2d(128, fpn_channels, kernel_size=1, bias=False)

     
        self.fuse = nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_channels),
            nn.SiLU(inplace=True),
        )

       
        self.box_head = nn.Conv2d(fpn_channels, 4, kernel_size=1)
        self.obj_head = nn.Conv2d(fpn_channels, 1, kernel_size=1)
        nn.init.constant_(self.obj_head.bias, -4.59) 

        self.cls_head = nn.Conv2d(fpn_channels, self.num_classes, kernel_size=1)
        self.dropout2d = nn.Dropout2d(p=dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.layer1(x)
        c2 = self.layer2(x)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        p4 = self.lat_l4(c4)
        p3 = self.lat_l3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lat_l2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")

        feat = self.fuse(p2)
        B, _, H, W = feat.shape

        box_pred = F.softplus(self.box_head(feat).permute(0, 2, 3, 1).contiguous().view(B, H, W, 4))
        obj_pred = self.obj_head(feat).permute(0, 2, 3, 1).contiguous().view(B, H, W, 1)
        cls_pred = self.cls_head(self.dropout2d(feat)).permute(0, 2, 3, 1).contiguous().view(B, H, W, self.num_classes)

        return box_pred, obj_pred, cls_pred




        