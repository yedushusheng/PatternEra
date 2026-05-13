"""
MSGA核心算法演示 - 纯NumPy实现
演示多尺度全局注意力机制的核心计算流程
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def softmax(x, axis=-1):
    """Softmax函数"""
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def conv2d_simple(input_feat, kernel, stride=1):
    """简化的2D卷积实现"""
    batch, h, w, c = input_feat.shape
    kh, kw, _, out_c = kernel.shape
    
    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1
    
    output = np.zeros((batch, out_h, out_w, out_c))
    
    for b in range(batch):
        for i in range(out_h):
            for j in range(out_w):
                for oc in range(out_c):
                    i_start = i * stride
                    j_start = j * stride
                    patch = input_feat[b, i_start:i_start+kh, j_start:j_start+kw, :]
                    output[b, i, j, oc] = np.sum(patch * kernel[:, :, :, oc])
    
    return output


def msga_forward(input_feat, scales=[2, 4, 8]):
    """
    MSGA模块前向传播演示
    
    参数:
        input_feat: 输入特征 [B, H, W, C]
        scales: 多尺度列表
    
    返回:
        enhanced: 增强特征
    """
    batch, h, w, c = input_feat.shape
    
    print(f"MSGA输入: batch={batch}, H={h}, W={w}, C={c}")
    
    # 公式6: F_θ = Conv_θ(F)
    # 使用1x1卷积
    theta_kernel = np.random.randn(1, 1, c, c//2) * 0.01
    F_theta = conv2d_simple(input_feat, theta_kernel, stride=1)
    print(f"  F_theta (公式6): {F_theta.shape}")
    
    # 公式7,8: 多尺度卷积
    multi_scale_features = []
    
    for scale in scales:
        # φ分支 (公式7): F_φ_i = Conv_φ_i(F)
        phi_kernel = np.random.randn(scale, scale, c, c//2) * 0.01
        F_phi = conv2d_simple(input_feat, phi_kernel, stride=scale)
        
        # g分支 (公式8): F_g_i = Conv_g_i(F)
        g_kernel = np.random.randn(scale, scale, c, c//2) * 0.01
        F_g = conv2d_simple(input_feat, g_kernel, stride=scale)
        
        print(f"  Scale {scale}x{scale}: F_phi={F_phi.shape}, F_g={F_g.shape}")
        
        # 公式9: F_i = Softmax(F_θ · F_φ_i)
        # 重塑为矩阵乘法
        F_theta_flat = F_theta.reshape(batch, -1, c//2)
        F_phi_flat = F_phi.reshape(batch, -1, c//2)
        
        # 计算注意力
        attention = np.matmul(F_theta_flat, F_phi_flat.transpose(0, 2, 1))
        attention = softmax(attention, axis=-1)
        
        # 公式10: y_i = Σ_j f(F_θ · F_φ_i^j) F_g_i^j
        F_g_flat = F_g.reshape(batch, -1, c//2)
        y = np.matmul(attention, F_g_flat)
        y = y.reshape(batch, h, w, c//2)
        
        multi_scale_features.append(y)
    
    # 公式11: F_concat = Concat(y_1, y_2, y_3)
    F_concat = np.concatenate(multi_scale_features, axis=-1)
    print(f"  F_concat (公式11): {F_concat.shape}")
    
    # 公式12: F_enhanced = F + Conv_ψ(F_concat)
    # 简化的1x1卷积恢复维度
    psi_kernel = np.random.randn(1, 1, (c//2)*len(scales), c) * 0.01
    F_result = conv2d_simple(F_concat, psi_kernel, stride=1)
    
    # 残差连接
    F_enhanced = input_feat + F_result
    print(f"  F_enhanced (公式12): {F_enhanced.shape}")
    
    return F_enhanced


def visualize_msga_architecture():
    """可视化MSGA架构"""
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # 标题
    ax.text(5, 11.5, 'MSGA Module Architecture', 
           fontsize=16, ha='center', weight='bold')
    
    # 输入
    ax.add_patch(Rectangle((3.5, 10), 3, 0.6, facecolor='lightblue', edgecolor='black'))
    ax.text(5, 10.3, 'Input Feature F', ha='center', va='center', fontsize=10)
    
    # θ分支
    ax.add_patch(Rectangle((0.5, 8), 2, 0.6, facecolor='lightgreen', edgecolor='black'))
    ax.text(1.5, 8.3, 'Conv 1x1 (θ)', ha='center', va='center', fontsize=9)
    ax.text(1.5, 7.5, 'F_θ', ha='center', fontsize=8)
    
    # 多尺度分支
    scales = [2, 4, 8]
    colors = ['lightyellow', 'lightcoral', 'lightpink']
    x_positions = [3.5, 5.5, 7.5]
    
    for i, (scale, color, x) in enumerate(zip(scales, colors, x_positions)):
        # φ分支
        ax.add_patch(Rectangle((x, 8), 1.5, 0.6, facecolor=color, edgecolor='black'))
        ax.text(x+0.75, 8.3, f'Conv {scale}x{scale} (φ)', 
               ha='center', va='center', fontsize=8)
        ax.text(x+0.75, 7.5, f'F_φ{i+1}', ha='center', fontsize=8)
        
        # g分支
        ax.add_patch(Rectangle((x, 6), 1.5, 0.6, facecolor=color, edgecolor='black'))
        ax.text(x+0.75, 6.3, f'Conv {scale}x{scale} (g)', 
               ha='center', va='center', fontsize=8)
        ax.text(x+0.75, 5.5, f'F_g{i+1}', ha='center', fontsize=8)
        
        # 注意力计算
        ax.add_patch(Rectangle((x, 4), 1.5, 0.6, facecolor='wheat', edgecolor='black'))
        ax.text(x+0.75, 4.3, f'Attention', ha='center', va='center', fontsize=8)
        ax.text(x+0.75, 3.5, f'y_{i+1}', ha='center', fontsize=8)
    
    # 拼接
    ax.add_patch(Rectangle((3.5, 2), 3, 0.6, facecolor='plum', edgecolor='black'))
    ax.text(5, 2.3, 'Concat(y_1, y_2, y_3)', ha='center', va='center', fontsize=9)
    ax.text(5, 1.5, 'F_concat', ha='center', fontsize=8)
    
    # 输出
    ax.add_patch(Rectangle((3.5, 0.2), 3, 0.6, facecolor='lightblue', edgecolor='black'))
    ax.text(5, 0.5, 'F_enhanced = F + Conv(F_concat)', 
           ha='center', va='center', fontsize=9)
    
    # 箭头
    arrow_style = dict(arrowstyle='->', lw=1.5, color='black')
    
    # 从输入到各分支
    ax.annotate('', xy=(1.5, 8.6), xytext=(5, 10), arrowprops=arrow_style)
    for x in x_positions:
        ax.annotate('', xy=(x+0.75, 8.6), xytext=(5, 10), arrowprops=arrow_style)
    
    # 分支内部
    for x in x_positions:
        ax.annotate('', xy=(x+0.75, 6.6), xytext=(x+0.75, 8), arrowprops=arrow_style)
        ax.annotate('', xy=(x+0.75, 4.6), xytext=(x+0.75, 6), arrowprops=arrow_style)
        ax.annotate('', xy=(5, 2.6), xytext=(x+0.75, 4), arrowprops=arrow_style)
    
    # 从concat到输出
    ax.annotate('', xy=(5, 0.8), xytext=(5, 2), arrowprops=arrow_style)
    
    # 残差连接
    ax.annotate('', xy=(6.5, 0.5), xytext=(6.5, 10), 
               arrowprops=dict(arrowstyle='->', lw=1, color='red', linestyle='--'))
    ax.text(7, 5.5, 'Residual', fontsize=8, color='red')
    
    plt.tight_layout()
    plt.savefig('msga_architecture.png', dpi=150, bbox_inches='tight')
    print("\nMSGA架构图已保存: msga_architecture.png")
    plt.close()


def demo_similarity_calculation():
    """演示相似度计算"""
    print("\n" + "=" * 60)
    print("相似度计算演示")
    print("=" * 60)
    
    # 模拟特征嵌入
    np.random.seed(42)
    
    # 同一人书写的特征 (应该相似)
    emb_same_1 = np.random.randn(512) * 0.5 + 1.0
    emb_same_2 = np.random.randn(512) * 0.5 + 1.0
    
    # 不同人书写的特征 (应该不同)
    emb_diff = np.random.randn(512) * 0.5 - 1.0
    
    # 曼哈顿距离
    dist_same = np.sum(np.abs(emb_same_1 - emb_same_2))
    dist_diff = np.sum(np.abs(emb_same_1 - emb_diff))
    
    # 转换为相似度
    sim_same = 1.0 / (1.0 + dist_same)
    sim_diff = 1.0 / (1.0 + dist_diff)
    
    print(f"\n同一人书写的相似度: {sim_same:.4f}")
    print(f"不同人书写的相似度: {sim_diff:.4f}")
    print(f"\n判断阈值: 0.5")
    print(f"同一人? {'是' if sim_same > 0.5 else '否'}")
    print(f"不同人? {'是' if sim_diff < 0.5 else '否'}")


def demo_intra_class_similarity():
    """演示类内相似度计算 (公式13)"""
    print("\n" + "=" * 60)
    print("类内相似度计算演示 (公式13)")
    print("=" * 60)
    
    # 模拟同一件瓷器上的10个单字
    np.random.seed(42)
    num_chars = 10
    embeddings = [np.random.randn(512) * 0.3 + 1.0 for _ in range(num_chars)]
    
    # 计算所有配对的相似度
    similarities = []
    for i in range(num_chars):
        for j in range(i + 1, num_chars):
            dist = np.sum(np.abs(embeddings[i] - embeddings[j]))
            sim = 1.0 / (1.0 + dist)
            similarities.append(sim)
    
    # 公式13: Avg_Similarity = Σ S(i,j) / C(N,2)
    num_pairs = len(similarities)
    avg_similarity = np.mean(similarities)
    
    print(f"\n单字数量: {num_chars}")
    print(f"配对数量 C({num_chars},2): {num_pairs}")
    print(f"平均类内相似度: {avg_similarity:.4f}")
    print(f"\n论文报告: 类内相似度 > 0.95 表示同一人书写")
    print(f"本例结果: {'通过' if avg_similarity > 0.95 else '未通过'}")


def demo_inter_class_similarity():
    """演示类间相似度计算 (公式14-17)"""
    print("\n" + "=" * 60)
    print("类间加权相似度计算演示 (公式14-17)")
    print("=" * 60)
    
    np.random.seed(42)
    
    # 模拟两件瓷器的单字
    # 瓷器1: 8个正常文字 + 2个边缘文字
    normal1 = [np.random.randn(512) * 0.3 + 1.0 for _ in range(8)]
    edge1 = [np.random.randn(512) * 0.5 + 0.8 for _ in range(2)]
    
    # 瓷器2: 同一人书写
    normal2 = [np.random.randn(512) * 0.3 + 1.0 for _ in range(8)]
    edge2 = [np.random.randn(512) * 0.5 + 0.8 for _ in range(2)]
    
    # 计算A_avg: 正常文字之间的相似度 (公式14)
    sims_A = []
    for e1 in normal1:
        for e2 in normal2:
            dist = np.sum(np.abs(e1 - e2))
            sims_A.append(1.0 / (1.0 + dist))
    A_avg = np.mean(sims_A)
    
    # 计算B_avg: 边缘文字之间的相似度 (公式15)
    sims_B = []
    for e1 in edge1:
        for e2 in edge2:
            dist = np.sum(np.abs(e1 - e2))
            sims_B.append(1.0 / (1.0 + dist))
    B_avg = np.mean(sims_B)
    
    # 计算C_avg: 正常与边缘文字之间的相似度 (公式16)
    sims_C1 = []
    for e1 in normal1:
        for e2 in edge2:
            dist = np.sum(np.abs(e1 - e2))
            sims_C1.append(1.0 / (1.0 + dist))
    
    sims_C2 = []
    for e1 in edge1:
        for e2 in normal2:
            dist = np.sum(np.abs(e1 - e2))
            sims_C2.append(1.0 / (1.0 + dist))
    
    C_avg = (np.mean(sims_C1) + np.mean(sims_C2)) / 2
    
    # 公式17: Weighted_Similarity = w1*A_avg + w2*B_avg + w3*C_avg
    w1, w2, w3 = 0.8, 0.05, 0.15
    weighted_sim = w1 * A_avg + w2 * B_avg + w3 * C_avg
    
    print(f"\nA_avg (正常文字): {A_avg:.4f}")
    print(f"B_avg (边缘文字): {B_avg:.4f}")
    print(f"C_avg (混合): {C_avg:.4f}")
    print(f"\n权重: w1={w1}, w2={w2}, w3={w3}")
    print(f"加权相似度: {weighted_sim:.4f}")
    print(f"\n判断: {'同一人书写' if weighted_sim > 0.5 else '不同人书写'}")


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("  MSGA核心算法演示 - 纯NumPy实现")
    print("=" * 70)
    
    # 1. MSGA前向传播演示
    print("\n" + "=" * 60)
    print("1. MSGA模块前向传播演示")
    print("=" * 60)
    
    # 创建测试输入
    batch_size = 2
    height, width = 28, 28
    channels = 512
    
    input_feat = np.random.randn(batch_size, height, width, channels).astype(np.float32)
    
    # 运行MSGA
    output = msga_forward(input_feat, scales=[2, 4, 8])
    
    # 2. 可视化架构
    visualize_msga_architecture()
    
    # 3. 相似度计算演示
    demo_similarity_calculation()
    
    # 4. 类内相似度
    demo_intra_class_similarity()
    
    # 5. 类间相似度
    demo_inter_class_similarity()
    
    print("\n" + "=" * 70)
    print("  演示完成!")
    print("=" * 70)
    print("\n核心要点:")
    print("  1. MSGA通过3个尺度(2x2, 4x4, 8x8)捕获多尺度特征")
    print("  2. 使用Non-Local注意力机制建模全局依赖")
    print("  3. 残差连接保留原始特征信息")
    print("  4. 曼哈顿距离 + 全连接层计算相似度")
    print("  5. 类内/类间相似度用于书写者判别")


if __name__ == "__main__":
    main()
