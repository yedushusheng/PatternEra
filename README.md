# 唐代长沙窑诗文瓷器书写判别 - 项目说明
# Scribe Identification for Tang Dynasty Changsha Kiln Poetic Ceramics

## 项目概述

本项目完整复现了Nature期刊论文《Scribe identification for Tang Dynasty Changsha Kiln poetic ceramics via dual-path multi-scale global attention model》的实现。

论文链接: https://www.nature.com/articles/s40494-025-02152-5

## 核心创新点

### 1. MSGA模块 (Multi-Scale Global Attention)
- 基于Non-Local操作改进
- 三个并行尺度: 2×2, 4×4, 8×8
- 捕获多尺度全局依赖关系
- 增强复杂书法结构的感知能力

### 2. 双通道网络架构
- 共享权重的ResNet-34特征提取
- 曼哈顿距离计算相似度
- 全连接层 + Sigmoid分类

### 3. 曲面校正 (EGE-UNet)
- 轻量级分割网络
- 将瓷器曲面文字展平为2D平面
- 551个子块的透视变换

## 项目结构

```
changsha_kiln/
├── model.py                 # 核心模型实现
│   ├── MSGAModule          # 多尺度全局注意力模块
│   ├── EGEUNet             # 曲面校正分割网络
│   ├── DualPathMSGANetwork # 双通道书写判别网络
│   └── 训练流程和损失函数
│
├── visualization.py         # 可视化工具
│   ├── 注意力热力图可视化
│   ├── 多尺度特征可视化
│   └── 相似度分布图
│
├── surface_correction.py    # 曲面校正工具
│   ├── 文字区域检测
│   ├── 均匀网格生成
│   ├── 透视变换展平
│   └── 单字提取和预处理
│
├── evaluate.py             # 评估脚本
│   ├── 模型性能评估
│   ├── 类内/类间相似度测试
│   └── 可视化结果生成
│
├── demo.py                 # 演示脚本
├── requirements.txt        # 依赖包
└── README.md              # 项目说明
```

## 快速开始

### 1. 安装依赖

```bash
pip install torch torchvision numpy opencv-python matplotlib scikit-learn pillow
```

### 2. 运行完整训练

```bash
python model.py
```

### 3. 运行评估

```bash
python evaluate.py
```

## 核心算法详解

### MSGA模块 (公式6-12)

```
输入特征 F
    ↓
┌─────────────────────────────────────┐
│ θ分支: Conv_1x1(F) → F_θ           │
├─────────────────────────────────────┤
│ φ分支:                               │
│   Conv_2x2(F) → F_φ1               │
│   Conv_4x4(F) → F_φ2               │
│   Conv_8x8(F) → F_φ3               │
├─────────────────────────────────────┤
│ g分支:                               │
│   Conv_2x2(F) → F_g1               │
│   Conv_4x4(F) → F_g2               │
│   Conv_8x8(F) → F_g3               │
└─────────────────────────────────────┘
    ↓
注意力计算: F_i = Softmax(F_θ · F_φ_i)
    ↓
特征聚合: y_i = Σ_j f(F_θ · F_φ_i^j) F_g_i^j
    ↓
多尺度拼接: F_concat = Concat(y_1, y_2, y_3)
    ↓
维度恢复: F_result = Conv_ψ(F_concat)
    ↓
残差连接: F_enhanced = F + F_result
```

### 双通道网络架构

```
图像1 → [共享权重CNN] → 嵌入1 ─┐
                               ├→ 曼哈顿距离 → 分类器 → 相似度
图像2 → [共享权重CNN] → 嵌入2 ─┘
```

### 曲面校正流程

```
原始图像 → EGE-UNet分割 → 文字区域掩码
                              ↓
                    生成19×29均匀网格
                              ↓
                    551个子块透视变换
                              ↓
                    拼接为2D平面图像
```

## 论文报告的性能指标

| 指标 | 数值 |
|------|------|
| Accuracy | ~90%+ |
| AUC | 0.931 |
| EER | 3.47% |
| FAR | 16.81% |
| FRR | 14.20% |

## 数据集

论文使用:
- 135件唐代长沙窑瓷器
- 1865个单字图像
- 来源: 《长沙窑作品集》等考古出版物

## 训练配置

- 优化器: SGD
- 初始学习率: 1e-2
- 最小学习率: 1e-4
- 学习率调度: Cosine Annealing
- Batch Size: 32
- 训练轮数: 300

## 关键公式

### 公式1: 阶段损失
```
l_i = BCE(y, ŷ) + Dice(y, ŷ)
```

### 公式9: 注意力权重
```
F_i = Softmax(F_θ · F_φ_i)
```

### 公式10: 特征聚合
```
y_i = Σ_j f(F_θ · F_φ_i^j) F_g_i^j
```

### 公式13: 类内相似度
```
Avg_Similarity = Σ S(i,j) / C(N,2)
```

### 公式17: 类间加权相似度
```
Weighted_Similarity = w_1×A_avg + w_2×B_avg + w_3×C_avg
```

## 应用场景

1. **考古研究**: 判断同一件瓷器上的文字是否由同一人书写
2. **文物鉴定**: 判断不同瓷器上的文字是否由同一人书写
3. **工艺研究**: 分析唐代长沙窑的生产组织和分工模式

## 引用

```bibtex
@article{changsha2025scribe,
  title={Scribe identification for Tang Dynasty Changsha Kiln poetic ceramics via dual-path multi-scale global attention model},
  journal={Heritage Science},
  year={2025},
  publisher={Nature}
}
```

## 许可证

本项目仅供学术研究使用。
