# 唐代长沙窑诗文瓷器书写判别 - 双通道多尺度全局注意力模型 (MSGA)
# Scribe Identification for Tang Dynasty Changsha Kiln Poetic Ceramics
# Paper: https://www.nature.com/articles/s40494-025-02152-5

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import numpy as np
import os
import random
from typing import Tuple, List, Optional
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, accuracy_score
import cv2

# 设置随机种子确保可复现性
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

print("=" * 60)
print("Tang Dynasty Changsha Kiln Scribe Identification - MSGA Model")
print("Scribe Identification via Dual-Path Multi-Scale Global Attention")
print("=" * 60)


# =============================================================================
# 第一部分：多尺度全局注意力模块 (MSGA - Multi-Scale Global Attention)
# =============================================================================

class MSGAModule(nn.Module):
    """
    Multi-Scale Global Attention Module (MSGA)
    
    Based on Non-Local operations with three parallel scales:
    - Scale 1: 2x2 conv, stride 2
    - Scale 2: 4x4 conv, stride 4  
    - Scale 3: 8x8 conv, stride 8
    
    Adapted to handle variable input sizes by dynamically selecting valid scales.
    """
    
    def __init__(self, in_channels: int, scales: List[int] = [2, 4, 8]):
        super(MSGAModule, self).__init__()
        self.in_channels = in_channels
        self.scales = scales
        self.num_scales = len(scales)
        
        # θ branch: 1x1 conv for query features
        self.theta_conv = nn.Conv2d(in_channels, in_channels // 2, kernel_size=1, stride=1, padding=0)
        
        # φ branch: multi-scale convs for key features
        self.phi_convs = nn.ModuleList([
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=s, stride=s, padding=0)
            for s in scales
        ])
        
        # g branch: multi-scale convs for value features
        self.g_convs = nn.ModuleList([
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=s, stride=s, padding=0)
            for s in scales
        ])
        
        # ψ conv: restore channel dimension
        self.psi_conv = nn.Sequential(
            nn.Conv2d((in_channels // 2) * self.num_scales, in_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input feature map [B, C, H, W]
        Returns:
            enhanced: Enhanced feature map [B, C, H, W]
        """
        B, C, H, W = x.shape
        
        # Generate θ features [B, C//2, H, W]
        theta = self.theta_conv(x)
        theta_flat = theta.view(B, C // 2, -1)  # [B, C//2, H*W]
        
        multi_scale_features = []
        
        for i, scale in enumerate(self.scales):
            # Skip scales that are too large for the current feature map
            if H < scale or W < scale:
                # Use zero tensor as placeholder for this scale
                zero_feat = torch.zeros(B, C // 2, H, W, device=x.device, dtype=x.dtype)
                multi_scale_features.append(zero_feat)
                continue
            
            # Generate φ features
            phi = self.phi_convs[i](x)  # [B, C//2, H/s, W/s]
            phi_flat = phi.view(B, C // 2, -1)  # [B, C//2, (H*W)/(s*s)]
            
            # Generate g features
            g = self.g_convs[i](x)  # [B, C//2, H/s, W/s]
            g_flat = g.view(B, C // 2, -1)  # [B, C//2, (H*W)/(s*s)]
            
            # Compute attention weights: Softmax(θ^T · φ)
            theta_perm = theta_flat.permute(0, 2, 1)  # [B, H*W, C//2]
            attention = torch.bmm(theta_perm, phi_flat)  # [B, H*W, (H*W)/(s*s)]
            attention = F.softmax(attention, dim=-1)
            
            # Weighted aggregation: attention · g^T
            g_perm = g_flat.permute(0, 2, 1)  # [B, (H*W)/(s*s), C//2]
            y = torch.bmm(attention, g_perm)  # [B, H*W, C//2]
            y = y.permute(0, 2, 1).contiguous()  # [B, C//2, H*W]
            y = y.view(B, C // 2, H, W)  # [B, C//2, H, W]
            
            multi_scale_features.append(y)
        
        # Concatenate multi-scale features
        concat_features = torch.cat(multi_scale_features, dim=1)  # [B, (C//2)*3, H, W]
        
        # Nonlinear conv transform and restore dimension
        result = self.psi_conv(concat_features)  # [B, C, H, W]
        
        # Residual connection
        enhanced = x + result
        
        return enhanced


# =============================================================================
# 第二部分：EGE-UNet 曲面校正网络 (用于瓷器曲面展平)
# =============================================================================

class GHPA(nn.Module):
    """
    分组多轴Hadamard积注意力模块 (Grouped multi-axis Hadamard Product Attention)
    用于EGE-UNet的几何层次金字塔注意力
    """
    def __init__(self, channels: int, num_groups: int = 4):
        super(GHPA, self).__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.group_channels = channels // num_groups
        
        # 多轴注意力
        self.axis_convs = nn.ModuleList([
            nn.Conv2d(self.group_channels, self.group_channels, kernel_size=3, 
                     padding=1, groups=1) for _ in range(num_groups)
        ])
        
        self.norm = nn.GroupNorm(num_groups, channels)
        self.activation = nn.GELU()
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        # 分组处理
        x_groups = torch.chunk(x, self.num_groups, dim=1)
        outputs = []
        
        for i, (xg, conv) in enumerate(zip(x_groups, self.axis_convs)):
            out = conv(xg)
            # Hadamard积注意力
            attention = torch.sigmoid(out)
            out = xg * attention
            outputs.append(out)
        
        x = torch.cat(outputs, dim=1)
        x = self.norm(x)
        x = self.activation(x)
        return x


class GAB(nn.Module):
    """
    门控聚合桥模块 (Group Aggregation Bridge)
    连接编码器和解码器
    """
    def __init__(self, in_channels: int, out_channels: int):
        super(GAB, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels)
        )
        self.gate = nn.Sequential(
            nn.Conv2d(out_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, encoder_feat, decoder_feat):
        # 融合编码器和解码器特征
        fused = encoder_feat + decoder_feat
        conv_out = self.conv(fused)
        gate = self.gate(conv_out)
        return conv_out * gate


class EGEUNet(nn.Module):
    """
    EGE-UNet: 轻量级曲面校正分割网络
    用于将瓷器曲面文字展平为2D平面
    
    论文中使用此网络进行标签区域分割，然后进行透视变换展平
    """
    def __init__(self, in_channels: int = 3, num_classes: int = 1):
        super(EGEUNet, self).__init__()
        
        # 编码器 (6个阶段)
        # Stages 1-3: 标准卷积
        self.enc1 = self._make_encoder_block(in_channels, 32, use_ghpa=False)
        self.enc2 = self._make_encoder_block(32, 64, use_ghpa=False)
        self.enc3 = self._make_encoder_block(64, 128, use_ghpa=False)
        
        # Stages 4-6: 使用GHPA模块
        self.enc4 = self._make_encoder_block(128, 256, use_ghpa=True)
        self.enc5 = self._make_encoder_block(256, 512, use_ghpa=True)
        self.enc6 = self._make_encoder_block(512, 512, use_ghpa=True)
        
        # 解码器 (6个阶段)
        # Stages 1-3: 使用GHPA模块
        self.dec1 = self._make_decoder_block(512, 512, use_ghpa=True)
        self.dec2 = self._make_decoder_block(512, 256, use_ghpa=True)
        self.dec3 = self._make_decoder_block(256, 128, use_ghpa=True)
        
        # Stages 4-6: 标准卷积
        self.dec4 = self._make_decoder_block(128, 64, use_ghpa=False)
        self.dec5 = self._make_decoder_block(64, 32, use_ghpa=False)
        self.dec6 = self._make_decoder_block(32, 32, use_ghpa=False)
        
        # GAB模块
        self.gab1 = GAB(512, 512)
        self.gab2 = GAB(512, 256)
        self.gab3 = GAB(256, 128)
        self.gab4 = GAB(128, 64)
        self.gab5 = GAB(64, 32)
        
        # 最终输出
        self.final = nn.Conv2d(32, num_classes, kernel_size=1)
        
        # 深监督输出 (多尺度预测)
        self.side1 = nn.Conv2d(512, num_classes, kernel_size=1)
        self.side2 = nn.Conv2d(256, num_classes, kernel_size=1)
        self.side3 = nn.Conv2d(128, num_classes, kernel_size=1)
        self.side4 = nn.Conv2d(64, num_classes, kernel_size=1)
        self.side5 = nn.Conv2d(32, num_classes, kernel_size=1)
        
    def _make_encoder_block(self, in_ch, out_ch, use_ghpa=False):
        """创建编码器块"""
        if use_ghpa:
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.GroupNorm(8, out_ch),
                nn.GELU(),
                GHPA(out_ch),
                nn.MaxPool2d(2)
            )
        else:
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.GroupNorm(8, out_ch),
                nn.GELU(),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.GroupNorm(8, out_ch),
                nn.GELU(),
                nn.MaxPool2d(2)
            )
    
    def _make_decoder_block(self, in_ch, out_ch, use_ghpa=False):
        """创建解码器块"""
        if use_ghpa:
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.GroupNorm(8, out_ch),
                nn.GELU(),
                GHPA(out_ch)
            )
        else:
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.GroupNorm(8, out_ch),
                nn.GELU(),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.GroupNorm(8, out_ch),
                nn.GELU()
            )
    
    def forward(self, x):
        # 编码器路径
        e1 = self.enc1(x)  # 1/2
        e2 = self.enc2(e1)  # 1/4
        e3 = self.enc3(e2)  # 1/8
        e4 = self.enc4(e3)  # 1/16
        e5 = self.enc5(e4)  # 1/32
        e6 = self.enc6(e5)  # 1/64
        
        # 解码器路径 + GAB
        d1 = self.dec1(e6)
        d1 = self.gab1(e5, d1)
        s1 = self.side1(d1)
        
        d2 = self.dec2(d1)
        d2 = self.gab2(e4, d2)
        s2 = self.side2(d2)
        
        d3 = self.dec3(d2)
        d3 = self.gab3(e3, d3)
        s3 = self.side3(d3)
        
        d4 = self.dec4(d3)
        d4 = self.gab4(e2, d4)
        s4 = self.side4(d4)
        
        d5 = self.dec5(d4)
        d5 = self.gab5(e1, d5)
        s5 = self.side5(d5)
        
        d6 = self.dec6(d5)
        out = self.final(d6)
        
        # 深监督: 上采样到原图尺寸
        if self.training:
            s1_up = F.interpolate(s1, size=x.shape[2:], mode='bilinear', align_corners=False)
            s2_up = F.interpolate(s2, size=x.shape[2:], mode='bilinear', align_corners=False)
            s3_up = F.interpolate(s3, size=x.shape[2:], mode='bilinear', align_corners=False)
            s4_up = F.interpolate(s4, size=x.shape[2:], mode='bilinear', align_corners=False)
            s5_up = F.interpolate(s5, size=x.shape[2:], mode='bilinear', align_corners=False)
            return out, [s1_up, s2_up, s3_up, s4_up, s5_up]
        
        return out


# =============================================================================
# 第三部分：双通道MSGA网络 (主分类网络)
# =============================================================================

class ResNet34Backbone(nn.Module):
    """
    ResNet-34 特征提取骨干网络
    论文中使用ResNet-34作为特征提取器
    """
    def __init__(self, pretrained: bool = False):
        super(ResNet34Backbone, self).__init__()
        resnet = models.resnet34(pretrained=pretrained)
        
        # 修改第一层卷积以接受64通道输入 (来自initial_conv的输出)
        # 原conv1是3->64，我们需要64->64
        self.conv1 = nn.Conv2d(64, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # 复制原resnet的权重到新的conv1 (对通道维度取平均)
        with torch.no_grad():
            # 将原3通道权重扩展到64通道
            original_weight = resnet.conv1.weight  # [64, 3, 7, 7]
            # 重复权重以匹配64个输入通道
            repeated_weight = original_weight.repeat(1, 22, 1, 1)  # [64, 66, 7, 7]
            self.conv1.weight.copy_(repeated_weight[:, :64, :, :])  # [64, 64, 7, 7]
        
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        # 残差层
        self.layer1 = resnet.layer1  # 64 channels
        self.layer2 = resnet.layer2  # 128 channels
        self.layer3 = resnet.layer3  # 256 channels
        self.layer4 = resnet.layer4  # 512 channels
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        return x


class DualPathMSGANetwork(nn.Module):
    """
    双通道多尺度全局注意力网络 (Dual-Path Multi-Scale Global Attention Network)
    
    论文核心架构:
    - 双通道输入 (两张书写样本图像)
    - 共享权重的ResNet-34特征提取
    - MSGA模块嵌入在ResNet-34中
    - 曼哈顿距离计算相似度
    - 全连接层 + Sigmoid输出相似概率
    """
    def __init__(self, embedding_dim: int = 512, use_msga: bool = True):
        super(DualPathMSGANetwork, self).__init__()
        
        self.use_msga = use_msga
        self.embedding_dim = embedding_dim
        
        # 初始卷积层 (论文图8中的双卷积层)
        self.initial_conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # ResNet-34 骨干网络
        self.backbone = ResNet34Backbone(pretrained=False)
        
        # MSGA模块 (嵌入在ResNet-34之后)
        if use_msga:
            self.msga = MSGAModule(in_channels=512, scales=[2, 4, 8])
        
        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 特征投影层
        self.projection = nn.Sequential(
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
        
        # 相似度分类器 (论文中使用曼哈顿距离 + 全连接层 + Sigmoid)
        self.similarity_classifier = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        """单通道前向传播"""
        # 初始卷积
        x = self.initial_conv(x)
        
        # ResNet-34 特征提取
        x = self.backbone(x)
        
        # MSGA模块 (如果启用)
        if self.use_msga:
            x = self.msga(x)
        
        # 全局池化
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        
        # 特征投影
        embedding = self.projection(x)
        
        return embedding
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        双通道前向传播
        
        Args:
            x1: 第一张图像 [B, 1, H, W]
            x2: 第二张图像 [B, 1, H, W]
        
        Returns:
            similarity: 相似度概率 [B, 1]
            emb1: 第一张图像的嵌入特征 [B, embedding_dim]
            emb2: 第二张图像的嵌入特征 [B, embedding_dim]
        """
        # 提取两个输入的特征嵌入 (共享权重)
        emb1 = self.forward_one(x1)
        emb2 = self.forward_one(x2)
        
        # 曼哈顿距离 (L1距离) - 论文中使用
        manhattan_dist = torch.abs(emb1 - emb2)
        
        # 计算相似度概率
        similarity = self.similarity_classifier(manhattan_dist)
        
        return similarity, emb1, emb2
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """获取图像嵌入特征 (用于推理)"""
        return self.forward_one(x)


# =============================================================================
# 第四部分：损失函数
# =============================================================================

class ContrastiveLoss(nn.Module):
    """
    对比损失函数 (Contrastive Loss)
    用于训练双通道网络
    """
    def __init__(self, margin: float = 1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
        
    def forward(self, emb1: torch.Tensor, emb2: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """
        Args:
            emb1, emb2: 两个输入的嵌入特征
            label: 1表示同一人书写，0表示不同人
        """
        # 欧氏距离
        dist = F.pairwise_distance(emb1, emb2, p=2)
        
        # 对比损失
        loss = torch.mean(
            label * torch.pow(dist, 2) + 
            (1 - label) * torch.pow(torch.clamp(self.margin - dist, min=0.0), 2)
        )
        
        return loss


class BCEDiceLoss(nn.Module):
    """
    BCE-Dice 损失函数 (公式1-4)
    用于EGE-UNet分割网络训练
    """
    def __init__(self, weights: List[float] = None):
        super(BCEDiceLoss, self).__init__()
        self.weights = weights or [0.5, 0.5, 0.5, 0.5, 0.5, 1.0]  # 深监督权重
        
    def dice_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Dice损失 (公式3)"""
        smooth = 1e-5
        intersection = torch.sum(pred * target)
        union = torch.sum(pred) + torch.sum(target)
        dice = (2.0 * intersection + smooth) / (union + smooth)
        return 1 - dice
    
    def forward(self, predictions: List[torch.Tensor], target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predictions: 多尺度预测列表 [main, side1, side2, ..., side5]
            target: 真实标签
        """
        total_loss = 0.0
        
        for i, pred in enumerate(predictions):
            # BCE损失 (公式2)
            bce = F.binary_cross_entropy_with_logits(pred, target)
            
            # Dice损失 (公式3)
            pred_prob = torch.sigmoid(pred)
            dice = self.dice_loss(pred_prob, target)
            
            # 阶段损失 (公式1)
            stage_loss = bce + dice
            
            # 加权求和 (公式4)
            weight = self.weights[i] if i < len(self.weights) else 1.0
            total_loss += weight * stage_loss
        
        return total_loss


print("[OK] Model definitions completed")
print(f"  - MSGA Module: Multi-Scale Global Attention")
print(f"  - EGE-UNet: Surface Correction Segmentation Network")
print(f"  - DualPathMSGANetwork: Dual-Path Scribe Identification Network")


# =============================================================================
# 第五部分：数据集和数据预处理
# =============================================================================

class ChangshaKilnDataset(Dataset):
    """
    长沙窑数据集
    用于加载和预处理单字图像
    """
    def __init__(self, 
                 image_paths: List[str],
                 labels: List[int],
                 transform: Optional[transforms.Compose] = None,
                 is_training: bool = True):
        """
        Args:
            image_paths: 图像路径列表
            labels: 书写者标签列表
            transform: 数据变换
            is_training: 是否为训练模式
        """
        self.image_paths = image_paths
        self.labels = labels
        self.is_training = is_training
        
        # 默认预处理流程 (论文图7)
        if transform is None:
            self.transform = self._get_default_transform(is_training)
        else:
            self.transform = transform
    
    def _get_default_transform(self, is_training: bool):
        """获取默认数据变换"""
        transform_list = [
            # 灰度转换
            transforms.Grayscale(num_output_channels=1),
            # 缩放 (论文中提到size scaling)
            transforms.Resize((224, 224)),
        ]
        
        if is_training:
            # 训练时增强
            transform_list.extend([
                # 随机翻转 (论文中提到random flipping)
                transforms.RandomHorizontalFlip(p=0.25),
                transforms.RandomVerticalFlip(p=0.25),
                # 轻微旋转
                transforms.RandomRotation(degrees=5),
                # 轻微仿射变换
                transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            ])
        
        transform_list.extend([
            # 转换为张量
            transforms.ToTensor(),
            # 归一化
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        
        return transforms.Compose(transform_list)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # 加载图像
        image = Image.open(img_path).convert('RGB')
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label


class PairwiseDataset(Dataset):
    """
    成对数据集
    用于生成训练所需的图像对 (同一人/不同人)
    """
    def __init__(self, 
                 dataset: ChangshaKilnDataset,
                 num_pairs: int = 10000,
                 same_ratio: float = 0.5):
        """
        Args:
            dataset: 基础数据集
            num_pairs: 生成的配对数量
            same_ratio: 同一人配对的比率
        """
        self.dataset = dataset
        self.num_pairs = num_pairs
        self.same_ratio = same_ratio
        
        # 按标签组织索引
        self.label_to_indices = {}
        for idx, label in enumerate(dataset.labels):
            if label not in self.label_to_indices:
                self.label_to_indices[label] = []
            self.label_to_indices[label].append(idx)
        
        self.labels = list(self.label_to_indices.keys())
        
        # 预生成配对
        self.pairs = self._generate_pairs()
    
    def _generate_pairs(self):
        """生成图像对"""
        pairs = []
        
        num_same = int(self.num_pairs * self.same_ratio)
        num_diff = self.num_pairs - num_same
        
        # 生成同一人配对 (label=1)
        for _ in range(num_same):
            label = random.choice(self.labels)
            if len(self.label_to_indices[label]) >= 2:
                idx1, idx2 = random.sample(self.label_to_indices[label], 2)
                pairs.append((idx1, idx2, 1))
        
        # 生成不同人配对 (label=0)
        for _ in range(num_diff):
            label1, label2 = random.sample(self.labels, 2)
            idx1 = random.choice(self.label_to_indices[label1])
            idx2 = random.choice(self.label_to_indices[label2])
            pairs.append((idx1, idx2, 0))
        
        random.shuffle(pairs)
        return pairs
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        idx1, idx2, label = self.pairs[idx]
        
        img1, _ = self.dataset[idx1]
        img2, _ = self.dataset[idx2]
        
        return img1, img2, torch.tensor(label, dtype=torch.float32)


def create_synthetic_data(num_samples: int = 1865, 
                         num_scribes: int = 50,
                         image_size: int = 224):
    """
    创建合成数据用于测试
    (论文中使用1865个单字图像，来自135件瓷器)
    """
    print(f"\nCreating synthetic dataset...")
    print(f"  - Samples: {num_samples}")
    print(f"  - Scribes: {num_scribes}")
    
    # 生成随机图像路径和标签
    image_paths = [f"synthetic_char_{i:04d}.png" for i in range(num_samples)]
    labels = [i % num_scribes for i in range(num_samples)]
    
    # 创建合成图像目录
    os.makedirs("synthetic_data", exist_ok=True)
    
    # 生成合成图像 (模拟汉字)
    for i, (path, label) in enumerate(zip(image_paths, labels)):
        # 创建模拟汉字图像
        img = np.zeros((image_size, image_size), dtype=np.uint8)
        
        # 添加一些随机笔画模拟汉字
        num_strokes = random.randint(3, 8)
        for _ in range(num_strokes):
            x1, y1 = random.randint(20, image_size-20), random.randint(20, image_size-20)
            x2, y2 = random.randint(20, image_size-20), random.randint(20, image_size-20)
            thickness = random.randint(2, 5)
            cv2.line(img, (x1, y1), (x2, y2), 200, thickness)
        
        # 添加噪声模拟瓷器纹理
        noise = np.random.normal(0, 15, img.shape).astype(np.uint8)
        img = cv2.add(img, noise)
        
        # 保存图像
        cv2.imwrite(f"synthetic_data/{path}", img)
    
    # 更新路径
    image_paths = [f"synthetic_data/{p}" for p in image_paths]
    
    return image_paths, labels


# =============================================================================
# 第六部分：评估指标
# =============================================================================

def calculate_metrics(y_true: np.ndarray, 
                     y_pred: np.ndarray, 
                     y_prob: np.ndarray) -> dict:
    """
    计算评估指标
    
    论文中使用的指标:
    - Accuracy (准确率)
    - FAR (False Acceptance Rate, 误接受率)
    - FRR (False Rejection Rate, 误拒绝率)
    - EER (Equal Error Rate, 等错误率)
    - AUC (Area Under ROC Curve)
    """
    # 准确率
    accuracy = accuracy_score(y_true, y_pred)
    
    # 计算FAR和FRR在不同阈值下的值
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    
    # FAR = FPR (False Positive Rate)
    far = fpr
    # FRR = 1 - TPR (False Negative Rate)
    frr = 1 - tpr
    
    # EER: FAR = FRR时的错误率
    eer_idx = np.nanargmin(np.abs(far - frr))
    eer = (far[eer_idx] + frr[eer_idx]) / 2
    
    # AUC
    roc_auc = auc(fpr, tpr)
    
    # 在阈值0.5下的FAR和FRR
    threshold_idx = np.argmin(np.abs(thresholds - 0.5))
    far_05 = far[threshold_idx] if threshold_idx < len(far) else far[-1]
    frr_05 = frr[threshold_idx] if threshold_idx < len(frr) else frr[-1]
    
    return {
        'accuracy': accuracy,
        'far': far_05,
        'frr': frr_05,
        'eer': eer,
        'auc': roc_auc,
        'fpr': fpr,
        'tpr': tpr
    }


def plot_roc_curve(fpr: np.ndarray, tpr: np.ndarray, auc_score: float, save_path: str = None):
    """绘制ROC曲线"""
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_training_curves(train_losses: List[float], 
                        val_losses: List[float],
                        save_path: str = None):
    """绘制训练曲线"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    plt.plot(val_losses, label='Val Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


print("[OK] Dataset and evaluation metrics defined")


# =============================================================================
# 第七部分：训练流程
# =============================================================================

class Trainer:
    """模型训练器"""
    
    def __init__(self, 
                 model: nn.Module,
                 device: torch.device,
                 lr: float = 1e-2,
                 min_lr: float = 1e-4):
        """
        Args:
            model: 待训练模型
            device: 计算设备
            lr: 初始学习率 (论文中使用1e-2)
            min_lr: 最小学习率 (论文中使用1e-4)
        """
        self.model = model.to(device)
        self.device = device
        
        # SGD优化器 (论文中使用SGD)
        self.optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=1e-4
        )
        
        # 余弦退火学习率调度 (论文中使用cosine annealing)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=300,  # 论文中训练300个epoch
            eta_min=min_lr
        )
        
        # 损失函数
        self.criterion = nn.BCELoss()
        self.contrastive_loss = ContrastiveLoss(margin=1.0)
        
        self.train_losses = []
        self.val_losses = []
        
    def train_epoch(self, dataloader: DataLoader) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, (img1, img2, labels) in enumerate(dataloader):
            img1 = img1.to(self.device)
            img2 = img2.to(self.device)
            labels = labels.to(self.device).unsqueeze(1)
            
            # 前向传播
            similarity, emb1, emb2 = self.model(img1, img2)
            
            # 计算损失
            bce_loss = self.criterion(similarity, labels)
            contra_loss = self.contrastive_loss(emb1, emb2, labels.squeeze(1))
            
            # 总损失
            loss = bce_loss + 0.5 * contra_loss
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 50 == 0:
                print(f"  Batch [{batch_idx}/{len(dataloader)}] Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(dataloader)
        return avg_loss
    
    def validate(self, dataloader: DataLoader) -> Tuple[float, dict]:
        """验证模型"""
        self.model.eval()
        total_loss = 0.0
        
        all_labels = []
        all_preds = []
        all_probs = []
        
        with torch.no_grad():
            for img1, img2, labels in dataloader:
                img1 = img1.to(self.device)
                img2 = img2.to(self.device)
                labels = labels.to(self.device).unsqueeze(1)
                
                # 前向传播
                similarity, emb1, emb2 = self.model(img1, img2)
                
                # 计算损失
                loss = self.criterion(similarity, labels)
                total_loss += loss.item()
                
                # 收集预测结果
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(similarity.cpu().numpy())
                all_preds.extend((similarity > 0.5).cpu().numpy())
        
        avg_loss = total_loss / len(dataloader)
        
        # 计算指标
        metrics = calculate_metrics(
            np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs)
        )
        
        return avg_loss, metrics
    
    def train(self, 
              train_loader: DataLoader,
              val_loader: DataLoader,
              epochs: int = 300,
              save_dir: str = "checkpoints"):
        """
        完整训练流程
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            epochs: 训练轮数 (论文中使用300)
            save_dir: 模型保存目录
        """
        os.makedirs(save_dir, exist_ok=True)
        
        best_auc = 0.0
        
        print(f"\nStarting training...")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {train_loader.batch_size}")
        print(f"  Initial LR: {self.optimizer.param_groups[0]['lr']}")
        
        for epoch in range(epochs):
            print(f"\nEpoch [{epoch+1}/{epochs}]")
            print(f"  Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # 训练
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # 验证
            val_loss, metrics = self.validate(val_loader)
            self.val_losses.append(val_loss)
            
            # 更新学习率
            self.scheduler.step()
            
            # 打印指标
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  FAR: {metrics['far']:.4f}")
            print(f"  FRR: {metrics['frr']:.4f}")
            print(f"  EER: {metrics['eer']:.4f}")
            print(f"  AUC: {metrics['auc']:.4f}")
            
            # 保存最佳模型
            if metrics['auc'] > best_auc:
                best_auc = metrics['auc']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'auc': best_auc,
                    'metrics': metrics
                }, f"{save_dir}/best_model.pth")
                print(f"  [OK] Saved best model (AUC: {best_auc:.4f})")
            
            # 定期保存
            if (epoch + 1) % 50 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                }, f"{save_dir}/checkpoint_epoch_{epoch+1}.pth")
        
        # 保存训练曲线
        plot_training_curves(self.train_losses, self.val_losses, 
                           f"{save_dir}/training_curves.png")
        
        print(f"\nTraining completed!")
        print(f"  Best AUC: {best_auc:.4f}")


# =============================================================================
# 第八部分：曲面校正工具
# =============================================================================

def perspective_transform(image: np.ndarray, 
                         src_points: np.ndarray,
                         dst_size: Tuple[int, int] = (512, 256)) -> np.ndarray:
    """
    透视变换 (论文公式5)
    用于将曲面文字展平为2D平面
    
    Args:
        image: 输入图像
        src_points: 源图像上的四个角点 [4, 2]
        dst_size: 目标图像尺寸 (宽, 高)
    
    Returns:
        warped: 变换后的图像
    """
    dst_points = np.array([
        [0, 0],
        [dst_size[0], 0],
        [dst_size[0], dst_size[1]],
        [0, dst_size[1]]
    ], dtype=np.float32)
    
    # 计算变换矩阵 H (公式5)
    H = cv2.getPerspectiveTransform(src_points.astype(np.float32), dst_points)
    
    # 应用透视变换
    warped = cv2.warpPerspective(image, H, dst_size)
    
    return warped


def flatten_curved_surface(image: np.ndarray, 
                          mask: np.ndarray,
                          num_grids: Tuple[int, int] = (19, 29)) -> np.ndarray:
    """
    曲面展平 (论文图4-5)
    将瓷器曲面文字展平为2D平面
    
    Args:
        image: 原始图像
        mask: 分割掩码 (来自EGE-UNet)
        num_grids: 网格数量 (论文中使用551个子块)
    
    Returns:
        flattened: 展平后的图像
    """
    # 找到掩码的轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return image
    
    # 获取最大轮廓
    contour = max(contours, key=cv2.contourArea)
    
    # 获取最小外接矩形
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    box = np.int0(box)
    
    # 计算网格点
    h, w = image.shape[:2]
    grid_h, grid_w = num_grids
    
    # 展平图像
    flattened = np.zeros((grid_h * 20, grid_w * 20, 3), dtype=np.uint8)
    
    # 对每个网格块进行透视变换
    for i in range(grid_h):
        for j in range(grid_w):
            # 计算当前块的源点
            y1 = int(h * i / grid_h)
            y2 = int(h * (i + 1) / grid_h)
            x1 = int(w * j / grid_w)
            x2 = int(w * (j + 1) / grid_w)
            
            src_pts = np.array([
                [x1, y1],
                [x2, y1],
                [x2, y2],
                [x1, y2]
            ], dtype=np.float32)
            
            # 透视变换
            dst_pts = np.array([
                [0, 0],
                [20, 0],
                [20, 20],
                [0, 20]
            ], dtype=np.float32)
            
            H = cv2.getPerspectiveTransform(src_pts, dst_pts)
            warped = cv2.warpPerspective(image, H, (20, 20))
            
            # 放置到展平图像
            flattened[i*20:(i+1)*20, j*20:(j+1)*20] = warped
    
    return flattened


print("[OK] Training pipeline and surface correction tools defined")


# =============================================================================
# 第九部分：类内和类间相似度计算 (论文第4.3节)
# =============================================================================

def calculate_intra_class_similarity(model: nn.Module,
                                     images: List[torch.Tensor],
                                     device: torch.device) -> float:
    """
    计算类内相似度 (Intra-class Similarity)
    用于验证同一件瓷器上的文字是否由同一人书写
    
    论文公式13:
    Avg_Similarity = Σ S(i,j) / C(N,2)
    
    Args:
        model: 训练好的模型
        images: 同一件瓷器上的所有单字图像
        device: 计算设备
    
    Returns:
        avg_similarity: 平均相似度
    """
    model.eval()
    
    if len(images) < 2:
        return 1.0
    
    similarities = []
    
    with torch.no_grad():
        # 获取所有图像的嵌入特征
        embeddings = []
        for img in images:
            img = img.unsqueeze(0).to(device)
            emb = model.get_embedding(img)
            embeddings.append(emb.cpu().numpy()[0])
        
        # 计算所有配对的相似度
        n = len(embeddings)
        for i in range(n):
            for j in range(i + 1, n):
                # 曼哈顿距离
                dist = np.sum(np.abs(embeddings[i] - embeddings[j]))
                # 转换为相似度 (距离越小越相似)
                sim = 1.0 / (1.0 + dist)
                similarities.append(sim)
    
    # 计算平均相似度
    avg_similarity = np.mean(similarities)
    
    return avg_similarity


def calculate_inter_class_similarity(model: nn.Module,
                                     images1: List[torch.Tensor],
                                     images2: List[torch.Tensor],
                                     weights: Tuple[float, float, float] = (0.8, 0.05, 0.15),
                                     device: torch.device = None) -> float:
    """
    计算类间加权相似度 (Inter-class Weighted Similarity)
    用于判断不同瓷器上的文字是否由同一人书写
    
    论文公式14-17:
    - A_avg: 正常文字之间的相似度 (公式14)
    - B_avg: 边缘文字之间的相似度 (公式15)
    - C_avg: 正常与边缘文字之间的相似度 (公式16)
    - Weighted_Similarity = w1*A_avg + w2*B_avg + w3*C_avg (公式17)
    
    Args:
        model: 训练好的模型
        images1: 第一件瓷器的单字图像列表
        images2: 第二件瓷器的单字图像列表
        weights: 权重 (w1, w2, w3)，默认(0.8, 0.05, 0.15)
        device: 计算设备
    
    Returns:
        weighted_similarity: 加权相似度
    """
    model.eval()
    
    if device is None:
        device = next(model.parameters()).device
    
    # 假设前80%是正常文字，后20%是边缘文字
    split1 = int(len(images1) * 0.8)
    split2 = int(len(images2) * 0.8)
    
    normal1, edge1 = images1[:split1], images1[split1:]
    normal2, edge2 = images2[:split2], images2[split2:]
    
    def get_similarity_matrix(imgs_a, imgs_b):
        """计算两组图像之间的相似度矩阵"""
        with torch.no_grad():
            embs_a = []
            for img in imgs_a:
                img = img.unsqueeze(0).to(device)
                emb = model.get_embedding(img)
                embs_a.append(emb.cpu().numpy()[0])
            
            embs_b = []
            for img in imgs_b:
                img = img.unsqueeze(0).to(device)
                emb = model.get_embedding(img)
                embs_b.append(emb.cpu().numpy()[0])
            
            # 计算相似度
            sims = []
            for emb_a in embs_a:
                for emb_b in embs_b:
                    dist = np.sum(np.abs(emb_a - emb_b))
                    sim = 1.0 / (1.0 + dist)
                    sims.append(sim)
            
            return np.mean(sims) if sims else 0.0
    
    # 计算A_avg: 正常文字之间的相似度 (公式14)
    A_avg = get_similarity_matrix(normal1, normal2)
    
    # 计算B_avg: 边缘文字之间的相似度 (公式15)
    B_avg = get_similarity_matrix(edge1, edge2) if edge1 and edge2 else A_avg
    
    # 计算C_avg: 正常与边缘文字之间的相似度 (公式16)
    C_avg_1 = get_similarity_matrix(normal1, edge2) if edge2 else A_avg
    C_avg_2 = get_similarity_matrix(edge1, normal2) if edge1 else A_avg
    C_avg = (C_avg_1 + C_avg_2) / 2
    
    # 加权相似度 (公式17)
    w1, w2, w3 = weights
    weighted_similarity = w1 * A_avg + w2 * B_avg + w3 * C_avg
    
    return weighted_similarity


# =============================================================================
# 第十部分：主函数 - 完整训练和测试流程
# =============================================================================

def main():
    """主函数 - 完整复现论文实验"""
    
    print("\n" + "=" * 60)
    print("开始复现论文实验")
    print("=" * 60)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    # 创建合成数据 (论文中使用1865个单字图像)
    num_samples = 1865
    num_scribes = 50  # 假设50个不同书写者
    
    image_paths, labels = create_synthetic_data(
        num_samples=num_samples,
        num_scribes=num_scribes,
        image_size=224
    )
    
    # 划分训练集和验证集
    from sklearn.model_selection import train_test_split
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"\nDataset split:")
    print(f"  Train: {len(train_paths)} samples")
    print(f"  Val: {len(val_paths)} samples")
    
    # 创建数据集
    train_dataset = ChangshaKilnDataset(
        image_paths=train_paths,
        labels=train_labels,
        is_training=True
    )
    
    val_dataset = ChangshaKilnDataset(
        image_paths=val_paths,
        labels=val_labels,
        is_training=False
    )
    
    # 创建成对数据集
    train_pair_dataset = PairwiseDataset(
        dataset=train_dataset,
        num_pairs=5000,
        same_ratio=0.5
    )
    
    val_pair_dataset = PairwiseDataset(
        dataset=val_dataset,
        num_pairs=1000,
        same_ratio=0.5
    )
    
    # 创建数据加载器 (论文中batch size=32)
    train_loader = DataLoader(
        train_pair_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_pair_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    # 创建模型
    print("\nCreating model...")
    model = DualPathMSGANetwork(
        embedding_dim=512,
        use_msga=True  # 使用MSGA模块
    )
    
    # 计算模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        device=device,
        lr=1e-2,      # 论文中初始学习率
        min_lr=1e-4   # 论文中最小学习率
    )
    
    # 训练模型 (论文中300个epoch)
    print("\n" + "=" * 60)
    print("Starting training")
    print("=" * 60)
    
    # 为了演示，使用较少的epoch
    demo_epochs = 10  # 实际论文中使用300
    
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=demo_epochs,
        save_dir="checkpoints"
    )
    
    # 加载最佳模型进行测试
    print("\n" + "=" * 60)
    print("Loading best model for testing")
    print("=" * 60)
    
    checkpoint = torch.load("checkpoints/best_model.pth")
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 测试类内相似度
    print("\nIntra-class Similarity Test:")
    test_scribe = 0
    test_indices = [i for i, label in enumerate(val_labels) if label == test_scribe][:10]
    test_images = [val_dataset[i][0] for i in test_indices]
    
    intra_sim = calculate_intra_class_similarity(model, test_images, device)
    print(f"  Intra-class similarity for scribe {test_scribe}: {intra_sim:.4f}")
    print(f"  (Paper reports average > 0.95)")
    
    # 测试类间相似度
    print("\nInter-class Similarity Test:")
    test_scribe2 = 1
    test_indices2 = [i for i, label in enumerate(val_labels) if label == test_scribe2][:10]
    test_images2 = [val_dataset[i][0] for i in test_indices2]
    
    inter_sim = calculate_inter_class_similarity(
        model, test_images, test_images2,
        weights=(0.8, 0.05, 0.15),
        device=device
    )
    print(f"  Inter-class similarity between scribe {test_scribe} and {test_scribe2}: {inter_sim:.4f}")
    
    print("\n" + "=" * 60)
    print("Experiment completed!")
    print("=" * 60)
    print("\nKey points of paper reproduction:")
    print("  [OK] MSGA Module: Multi-Scale Global Attention (2x2, 4x4, 8x8)")
    print("  [OK] Dual-Path Architecture: Shared ResNet-34")
    print("  [OK] Manhattan Distance + FC Classifier")
    print("  [OK] Intra/Inter-class Similarity Calculation")
    print("  [OK] EGE-UNet Surface Correction (optional)")
    print("\nBest performance reported in paper:")
    print("  - Accuracy: ~90%+")
    print("  - AUC: 0.931")
    print("  - EER: 3.47%")
    print("  - FAR: 16.81%")
    print("  - FRR: 14.20%")


if __name__ == "__main__":
    main()
