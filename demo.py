# 演示脚本 - 快速体验MSGA模型
# Demo Script for Quick Testing

import torch
import numpy as np
import cv2
import os
from PIL import Image

from model import (
    DualPathMSGANetwork,
    MSGAModule,
    EGEUNet,
    create_synthetic_data,
    ChangshaKilnDataset,
    PairwiseDataset,
    Trainer,
    calculate_intra_class_similarity,
    calculate_inter_class_similarity
)
from visualization import (
    visualize_attention_heatmap,
    visualize_character_comparison
)


def demo_msga_module():
    """演示MSGA模块"""
    print("\n" + "=" * 60)
    print("演示1: MSGA模块 (多尺度全局注意力)")
    print("=" * 60)
    
    # 创建MSGA模块
    msga = MSGAModule(in_channels=512, scales=[2, 4, 8])
    
    # 创建测试输入
    batch_size = 2
    channels = 512
    height, width = 28, 28
    x = torch.randn(batch_size, channels, height, width)
    
    print(f"\n输入形状: {x.shape}")
    
    # 前向传播
    output = msga(x)
    
    print(f"输出形状: {output.shape}")
    print(f"参数量: {sum(p.numel() for p in msga.parameters()):,}")
    
    # 验证残差连接
    diff = torch.abs(output - x).mean().item()
    print(f"输入输出差异 (应>0): {diff:.6f}")
    
    print("\n✓ MSGA模块运行正常")


def demo_ege_unet():
    """演示EGE-UNet曲面校正网络"""
    print("\n" + "=" * 60)
    print("演示2: EGE-UNet曲面校正网络")
    print("=" * 60)
    
    # 创建EGE-UNet
    model = EGEUNet(in_channels=3, num_classes=1)
    
    # 创建测试输入
    x = torch.randn(1, 3, 256, 512)
    
    print(f"\n输入形状: {x.shape}")
    
    # 前向传播
    model.eval()
    with torch.no_grad():
        output = model(x)
    
    print(f"输出形状: {output.shape}")
    print(f"总参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\n✓ EGE-UNet运行正常")


def demo_dual_path_network():
    """演示双通道网络"""
    print("\n" + "=" * 60)
    print("演示3: 双通道MSGA网络")
    print("=" * 60)
    
    # 创建模型
    model = DualPathMSGANetwork(embedding_dim=512, use_msga=True)
    
    # 创建测试输入
    img1 = torch.randn(2, 1, 224, 224)
    img2 = torch.randn(2, 1, 224, 224)
    
    print(f"\n输入图像1形状: {img1.shape}")
    print(f"输入图像2形状: {img2.shape}")
    
    # 前向传播
    model.eval()
    with torch.no_grad():
        similarity, emb1, emb2 = model(img1, img2)
    
    print(f"\n相似度输出形状: {similarity.shape}")
    print(f"嵌入1形状: {emb1.shape}")
    print(f"嵌入2形状: {emb2.shape}")
    print(f"\n相似度值 (示例):")
    print(f"  样本1: {similarity[0,0].item():.4f}")
    print(f"  样本2: {similarity[1,0].item():.4f}")
    
    print(f"\n总参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\n✓ 双通道网络运行正常")


def demo_training():
    """演示训练流程"""
    print("\n" + "=" * 60)
    print("演示4: 训练流程 (简化版)")
    print("=" * 60)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    # 创建小规模合成数据
    print("\n创建合成数据...")
    num_samples = 200
    num_scribes = 10
    
    image_paths, labels = create_synthetic_data(
        num_samples=num_samples,
        num_scribes=num_scribes,
        image_size=224
    )
    
    # 划分数据集
    from sklearn.model_selection import train_test_split
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # 创建数据集
    train_dataset = ChangshaKilnDataset(train_paths, train_labels, is_training=True)
    val_dataset = ChangshaKilnDataset(val_paths, val_labels, is_training=False)
    
    # 创建成对数据集
    train_pair = PairwiseDataset(train_dataset, num_pairs=500, same_ratio=0.5)
    val_pair = PairwiseDataset(val_dataset, num_pairs=100, same_ratio=0.5)
    
    # 创建数据加载器
    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_pair, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_pair, batch_size=16, shuffle=False)
    
    print(f"训练样本对: {len(train_pair)}")
    print(f"验证样本对: {len(val_pair)}")
    
    # 创建模型
    model = DualPathMSGANetwork(embedding_dim=256, use_msga=True)
    
    # 创建训练器
    trainer = Trainer(model, device, lr=1e-2, min_lr=1e-4)
    
    # 训练几个epoch演示
    print("\n开始训练 (3个epoch演示)...")
    trainer.train(train_loader, val_loader, epochs=3, save_dir="demo_checkpoints")
    
    print("\n✓ 训练流程演示完成")


def demo_inference():
    """演示推理流程"""
    print("\n" + "=" * 60)
    print("演示5: 推理流程")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模型
    model = DualPathMSGANetwork(embedding_dim=512, use_msga=True)
    model = model.to(device)
    model.eval()
    
    # 创建测试图像 (模拟两个汉字)
    print("\n生成测试图像...")
    
    def create_test_char(seed):
        """创建测试字符图像"""
        np.random.seed(seed)
        img = np.zeros((224, 224), dtype=np.uint8)
        
        # 添加一些笔画
        for _ in range(5):
            x1, y1 = np.random.randint(20, 200), np.random.randint(20, 200)
            x2, y2 = np.random.randint(20, 200), np.random.randint(20, 200)
            cv2.line(img, (x1, y1), (x2, y2), 200, 3)
        
        # 添加噪声
        noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
        img = cv2.add(img, noise)
        
        return img
    
    # 创建同一人书写的两个字符 (相似)
    char1 = create_test_char(42)
    char2 = create_test_char(42)  # 相同seed，相似特征
    
    # 创建不同人书写的字符 (不同)
    char3 = create_test_char(99)
    
    # 预处理
    def preprocess(img):
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5  # 归一化
        return torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float()
    
    img1 = preprocess(char1).to(device)
    img2 = preprocess(char2).to(device)
    img3 = preprocess(char3).to(device)
    
    # 推理
    print("\n推理结果:")
    
    with torch.no_grad():
        # 同一人书写的相似度
        sim_same, _, _ = model(img1, img2)
        print(f"  同一人书写的相似度: {sim_same.item():.4f}")
        
        # 不同人书写的相似度
        sim_diff, _, _ = model(img1, img3)
        print(f"  不同人书写的相似度: {sim_diff.item():.4f}")
    
    # 判断结果
    threshold = 0.5
    print(f"\n判断结果 (阈值={threshold}):")
    print(f"  样本1 vs 样本2: {'同一人' if sim_same.item() > threshold else '不同人'}")
    print(f"  样本1 vs 样本3: {'同一人' if sim_diff.item() > threshold else '不同人'}")
    
    print("\n✓ 推理流程演示完成")


def demo_similarity_calculation():
    """演示相似度计算"""
    print("\n" + "=" * 60)
    print("演示6: 类内/类间相似度计算")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模型
    model = DualPathMSGANetwork(embedding_dim=256, use_msga=True)
    model = model.to(device)
    model.eval()
    
    # 创建测试数据
    print("\n创建测试数据...")
    
    def create_char_set(seed, num_chars=5):
        """创建一组字符"""
        chars = []
        for i in range(num_chars):
            np.random.seed(seed + i)
            img = np.zeros((224, 224), dtype=np.uint8)
            
            # 添加笔画
            for _ in range(np.random.randint(3, 7)):
                x1, y1 = np.random.randint(20, 200), np.random.randint(20, 200)
                x2, y2 = np.random.randint(20, 200), np.random.randint(20, 200)
                cv2.line(img, (x1, y1), (x2, y2), 200, 3)
            
            # 预处理
            img = img.astype(np.float32) / 255.0
            img = (img - 0.5) / 0.5
            tensor = torch.from_numpy(img).unsqueeze(0).float()
            chars.append(tensor)
        
        return chars
    
    # 创建两组字符 (模拟两件瓷器)
    chars_set1 = create_char_set(42, num_chars=10)  # 书写者A
    chars_set2 = create_char_set(42, num_chars=10)  # 书写者A (另一件)
    chars_set3 = create_char_set(99, num_chars=10)  # 书写者B
    
    # 计算类内相似度
    print("\n计算类内相似度...")
    intra_sim = calculate_intra_class_similarity(model, chars_set1, device)
    print(f"  书写者A的类内相似度: {intra_sim:.4f}")
    
    # 计算类间相似度
    print("\n计算类间相似度...")
    
    # 同一人不同瓷器
    inter_sim_same = calculate_inter_class_similarity(
        model, chars_set1, chars_set2, 
        weights=(0.8, 0.05, 0.15), device=device
    )
    print(f"  书写者A vs 书写者A (不同瓷器): {inter_sim_same:.4f}")
    
    # 不同人
    inter_sim_diff = calculate_inter_class_similarity(
        model, chars_set1, chars_set3,
        weights=(0.8, 0.05, 0.15), device=device
    )
    print(f"  书写者A vs 书写者B: {inter_sim_diff:.4f}")
    
    print("\n✓ 相似度计算演示完成")


def main():
    """运行所有演示"""
    print("\n" + "=" * 70)
    print("  唐代长沙窑诗文瓷器书写判别 - MSGA模型演示")
    print("=" * 70)
    
    # 运行各个演示
    demo_msga_module()
    demo_ege_unet()
    demo_dual_path_network()
    demo_inference()
    demo_similarity_calculation()
    
    # 训练演示 (可选，时间较长)
    # demo_training()
    
    print("\n" + "=" * 70)
    print("  所有演示完成!")
    print("=" * 70)
    print("\n提示:")
    print("  - 运行 'python model.py' 进行完整训练")
    print("  - 运行 'python evaluate.py' 进行模型评估")
    print("  - 查看 README.md 获取更多信息")


if __name__ == "__main__":
    main()
