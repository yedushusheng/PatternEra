# 可视化工具 - 热力图和特征可视化
# Visualization tools for Changsha Kiln Scribe Identification

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
from typing import List, Tuple
import os


def visualize_attention_heatmap(model: torch.nn.Module,
                                image: torch.Tensor,
                                save_path: str = None):
    """
    可视化MSGA模块的注意力热力图
    复现论文图13的效果
    
    Args:
        model: 训练好的DualPathMSGANetwork模型
        image: 输入图像 [1, C, H, W]
        save_path: 保存路径
    """
    model.eval()
    
    # 注册hook获取中间特征
    attention_maps = []
    
    def hook_fn(module, input, output):
        attention_maps.append(output.detach())
    
    # 在MSGA模块注册hook
    if hasattr(model, 'msga'):
        handle = model.msga.register_forward_hook(hook_fn)
    
    with torch.no_grad():
        _ = model.get_embedding(image)
    
    if hasattr(model, 'msga'):
        handle.remove()
    
    if len(attention_maps) == 0:
        print("未获取到注意力图")
        return
    
    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 原始图像
    img_display = image.squeeze().cpu().numpy()
    if len(img_display.shape) == 3:
        img_display = np.transpose(img_display, (1, 2, 0))
    axes[0].imshow(img_display, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # 注意力热力图
    attn = attention_maps[0].squeeze().cpu().numpy()
    if len(attn.shape) == 3:
        attn = np.mean(attn, axis=0)  # 平均所有通道
    
    # 上采样到原图尺寸
    attn_resized = cv2.resize(attn, (image.shape[-1], image.shape[-2]))
    
    axes[1].imshow(img_display, cmap='gray', alpha=0.6)
    im = axes[1].imshow(attn_resized, cmap='hot', alpha=0.5)
    axes[1].set_title('MSGA Attention Heatmap')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"热力图已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_multi_scale_features(model: torch.nn.Module,
                                   image: torch.Tensor,
                                   save_path: str = None):
    """
    可视化多尺度特征
    展示MSGA模块中不同尺度的特征响应
    """
    model.eval()
    
    # 获取中间层特征
    features = []
    
    def get_features(module, input, output):
        features.append(output.detach())
    
    # 注册hooks到不同层
    hooks = []
    if hasattr(model, 'backbone'):
        hooks.append(model.backbone.layer2.register_forward_hook(get_features))
        hooks.append(model.backbone.layer3.register_forward_hook(get_features))
        hooks.append(model.backbone.layer4.register_forward_hook(get_features))
    
    with torch.no_grad():
        _ = model.get_embedding(image)
    
    # 移除hooks
    for hook in hooks:
        hook.remove()
    
    if len(features) == 0:
        print("未获取到特征")
        return
    
    # 可视化
    fig, axes = plt.subplots(2, len(features), figsize=(15, 8))
    
    # 原始图像
    img_display = image.squeeze().cpu().numpy()
    if len(img_display.shape) == 3:
        img_display = np.transpose(img_display, (1, 2, 0))
    
    for i, feat in enumerate(features):
        # 特征图
        feat_map = feat.squeeze().cpu().numpy()
        if len(feat_map.shape) == 3:
            feat_map = np.mean(feat_map, axis=0)
        
        # 归一化
        feat_map = (feat_map - feat_map.min()) / (feat_map.max() - feat_map.min() + 1e-8)
        
        # 上采样
        feat_resized = cv2.resize(feat_map, (image.shape[-1], image.shape[-2]))
        
        # 显示
        axes[0, i].imshow(img_display, cmap='gray')
        axes[0, i].set_title(f'Layer {i+2} Input')
        axes[0, i].axis('off')
        
        axes[1, i].imshow(feat_resized, cmap='viridis')
        axes[1, i].set_title(f'Layer {i+2} Features')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"多尺度特征图已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_character_comparison(model: torch.nn.Module,
                                   image1: torch.Tensor,
                                   image2: torch.Tensor,
                                   similarity: float,
                                   save_path: str = None):
    """
    可视化字符对比结果
    展示两件瓷器文字的相似度比较
    
    Args:
        model: 训练好的模型
        image1, image2: 对比的两张图像
        similarity: 相似度分数
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 图像1
    img1 = image1.squeeze().cpu().numpy()
    if len(img1.shape) == 3:
        img1 = np.transpose(img1, (1, 2, 0))
    axes[0].imshow(img1, cmap='gray')
    axes[0].set_title('Character 1')
    axes[0].axis('off')
    
    # 图像2
    img2 = image2.squeeze().cpu().numpy()
    if len(img2.shape) == 3:
        img2 = np.transpose(img2, (1, 2, 0))
    axes[1].imshow(img2, cmap='gray')
    axes[1].set_title('Character 2')
    axes[1].axis('off')
    
    # 相似度指示
    color = 'green' if similarity > 0.5 else 'red'
    axes[2].text(0.5, 0.5, f'Similarity:\n{similarity:.4f}', 
                fontsize=30, ha='center', va='center',
                color=color, weight='bold')
    axes[2].set_xlim(0, 1)
    axes[2].set_ylim(0, 1)
    axes[2].axis('off')
    
    # 添加判断结果
    result = "Same Scribe" if similarity > 0.5 else "Different Scribes"
    axes[2].text(0.5, 0.2, result, fontsize=20, ha='center', va='center',
                color=color, style='italic')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"对比结果已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_similarity_distribution(similarities_same: List[float],
                                 similarities_diff: List[float],
                                 save_path: str = None):
    """
    绘制相似度分布图
    展示同一人和不同人书写的相似度分布差异
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 直方图
    axes[0].hist(similarities_same, bins=30, alpha=0.7, label='Same Scribe', color='green')
    axes[0].hist(similarities_diff, bins=30, alpha=0.7, label='Different Scribes', color='red')
    axes[0].set_xlabel('Similarity Score')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Similarity Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 箱线图
    data = [similarities_same, similarities_diff]
    labels = ['Same Scribe', 'Different Scribes']
    bp = axes[1].boxplot(data, labels=labels, patch_artist=True)
    bp['boxes'][0].set_facecolor('green')
    bp['boxes'][1].set_facecolor('red')
    axes[1].set_ylabel('Similarity Score')
    axes[1].set_title('Similarity Box Plot')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"相似度分布图已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_batch_predictions(model: torch.nn.Module,
                                dataloader: torch.utils.data.DataLoader,
                                device: torch.device,
                                num_samples: int = 8,
                                save_path: str = None):
    """
    可视化批量预测结果
    """
    model.eval()
    
    images1_list = []
    images2_list = []
    labels_list = []
    preds_list = []
    
    with torch.no_grad():
        for img1, img2, labels in dataloader:
            img1 = img1.to(device)
            img2 = img2.to(device)
            
            similarity, _, _ = model(img1, img2)
            
            images1_list.extend(img1.cpu())
            images2_list.extend(img2.cpu())
            labels_list.extend(labels.numpy())
            preds_list.extend(similarity.cpu().numpy())
            
            if len(images1_list) >= num_samples:
                break
    
    # 可视化
    n_rows = (num_samples + 3) // 4
    fig, axes = plt.subplots(n_rows, 4, figsize=(16, n_rows * 4))
    axes = axes.flatten() if n_rows > 1 else [axes] if num_samples == 1 else axes
    
    for i in range(min(num_samples, len(images1_list))):
        ax = axes[i]
        
        # 合并显示两张图像
        img1 = images1_list[i].squeeze().numpy()
        img2 = images2_list[i].squeeze().numpy()
        
        if len(img1.shape) == 3:
            img1 = np.transpose(img1, (1, 2, 0))
        if len(img2.shape) == 3:
            img2 = np.transpose(img2, (1, 2, 0))
        
        # 水平拼接
        combined = np.hstack([img1, img2])
        
        label = labels_list[i]
        pred = preds_list[i][0]
        correct = (pred > 0.5) == (label > 0.5)
        
        color = 'green' if correct else 'red'
        
        ax.imshow(combined, cmap='gray')
        ax.set_title(f'True: {"Same" if label > 0.5 else "Diff"} | '
                    f'Pred: {pred:.3f}', color=color)
        ax.axis('off')
    
    # 隐藏多余的子图
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"批量预测结果已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


# 使用示例
if __name__ == "__main__":
    print("可视化工具模块")
    print("导入此模块以使用以下功能:")
    print("  - visualize_attention_heatmap: 注意力热力图可视化")
    print("  - visualize_multi_scale_features: 多尺度特征可视化")
    print("  - visualize_character_comparison: 字符对比可视化")
    print("  - plot_similarity_distribution: 相似度分布图")
    print("  - visualize_batch_predictions: 批量预测可视化")
