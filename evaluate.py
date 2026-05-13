# 测试和评估脚本
# Testing and Evaluation Script for Changsha Kiln Scribe Identification

import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import os
import json

from model import (
    DualPathMSGANetwork, 
    calculate_metrics, 
    plot_roc_curve,
    calculate_intra_class_similarity,
    calculate_inter_class_similarity
)
from visualization import (
    visualize_attention_heatmap,
    visualize_character_comparison,
    plot_similarity_distribution,
    visualize_batch_predictions
)


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, model: DualPathMSGANetwork, device: torch.device):
        self.model = model.to(device)
        self.device = device
        self.model.eval()
    
    def evaluate(self, dataloader: DataLoader) -> dict:
        """
        全面评估模型性能
        
        Returns:
            metrics: 包含所有评估指标的字典
        """
        all_labels = []
        all_probs = []
        all_preds = []
        
        print("\n开始评估...")
        
        with torch.no_grad():
            for i, (img1, img2, labels) in enumerate(dataloader):
                img1 = img1.to(self.device)
                img2 = img2.to(self.device)
                labels = labels.to(self.device)
                
                # 前向传播
                similarity, _, _ = self.model(img1, img2)
                
                # 收集结果
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(similarity.squeeze().cpu().numpy())
                all_preds.extend((similarity.squeeze() > 0.5).cpu().numpy())
                
                if (i + 1) % 10 == 0:
                    print(f"  已处理 {i+1}/{len(dataloader)} 批次")
        
        # 转换为numpy数组
        y_true = np.array(all_labels)
        y_prob = np.array(all_probs)
        y_pred = np.array(all_preds)
        
        # 计算指标
        metrics = calculate_metrics(y_true, y_pred, y_prob)
        
        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # 分类报告
        report = classification_report(y_true, y_pred, 
                                     target_names=['Different', 'Same'],
                                     output_dict=True)
        metrics['classification_report'] = report
        
        return metrics
    
    def test_intra_class_similarity(self, 
                                   dataset,
                                   num_tests: int = 10) -> dict:
        """
        测试类内相似度
        
        Args:
            dataset: 数据集
            num_tests: 测试的书写者数量
        
        Returns:
            results: 类内相似度结果
        """
        print("\n测试类内相似度...")
        
        # 按书写者组织图像
        scribe_to_images = {}
        for i in range(len(dataset)):
            img, label = dataset[i]
            if label not in scribe_to_images:
                scribe_to_images[label] = []
            scribe_to_images[label].append(img)
        
        results = {}
        similarities = []
        
        for scribe_id in list(scribe_to_images.keys())[:num_tests]:
            images = scribe_to_images[scribe_id]
            
            if len(images) < 2:
                continue
            
            # 计算类内相似度
            sim = calculate_intra_class_similarity(
                self.model, images[:20], self.device  # 最多使用20张图像
            )
            
            results[f'scribe_{scribe_id}'] = {
                'num_images': len(images),
                'similarity': float(sim)
            }
            similarities.append(sim)
            
            print(f"  书写者 {scribe_id}: {sim:.4f} (使用 {len(images)} 张图像)")
        
        results['average'] = float(np.mean(similarities))
        results['std'] = float(np.std(similarities))
        
        print(f"\n类内相似度统计:")
        print(f"  平均值: {results['average']:.4f}")
        print(f"  标准差: {results['std']:.4f}")
        
        return results
    
    def test_inter_class_similarity(self,
                                   dataset,
                                   num_pairs: int = 50) -> dict:
        """
        测试类间相似度
        
        Args:
            dataset: 数据集
            num_pairs: 测试的瓷器对数量
        
        Returns:
            results: 类间相似度结果
        """
        print("\n测试类间相似度...")
        
        # 按书写者组织图像
        scribe_to_images = {}
        for i in range(len(dataset)):
            img, label = dataset[i]
            if label not in scribe_to_images:
                scribe_to_images[label] = []
            scribe_to_images[label].append(img)
        
        scribe_ids = list(scribe_to_images.keys())
        
        if len(scribe_ids) < 2:
            print("  书写者数量不足，无法测试类间相似度")
            return {}
        
        results = {}
        similarities = []
        
        for i in range(min(num_pairs, len(scribe_ids) * (len(scribe_ids) - 1) // 2)):
            # 随机选择两个不同的书写者
            scribe1, scribe2 = np.random.choice(scribe_ids, 2, replace=False)
            
            images1 = scribe_to_images[scribe1][:10]
            images2 = scribe_to_images[scribe2][:10]
            
            if len(images1) < 2 or len(images2) < 2:
                continue
            
            # 计算类间相似度
            sim = calculate_inter_class_similarity(
                self.model, images1, images2,
                weights=(0.8, 0.05, 0.15),
                device=self.device
            )
            
            pair_key = f'{scribe1}_vs_{scribe2}'
            results[pair_key] = {
                'scribe1': int(scribe1),
                'scribe2': int(scribe2),
                'similarity': float(sim)
            }
            similarities.append(sim)
            
            if (i + 1) % 10 == 0:
                print(f"  已测试 {i+1} 对")
        
        if len(similarities) > 0:
            results['average'] = float(np.mean(similarities))
            results['std'] = float(np.std(similarities))
            
            print(f"\n类间相似度统计:")
            print(f"  平均值: {results['average']:.4f}")
            print(f"  标准差: {results['std']:.4f}")
        
        return results
    
    def generate_visualizations(self,
                               dataloader: DataLoader,
                               output_dir: str = "visualizations"):
        """生成可视化结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n生成可视化结果...")
        
        # 1. 批量预测可视化
        visualize_batch_predictions(
            self.model, dataloader, self.device,
            num_samples=8,
            save_path=f"{output_dir}/batch_predictions.png"
        )
        
        # 2. 获取一些样本进行详细可视化
        sample_img1, sample_img2, sample_label = next(iter(dataloader))
        sample_img1 = sample_img1[:1].to(self.device)
        sample_img2 = sample_img2[:1].to(self.device)
        
        with torch.no_grad():
            similarity, _, _ = self.model(sample_img1, sample_img2)
        
        # 字符对比可视化
        visualize_character_comparison(
            self.model,
            sample_img1[0].cpu(),
            sample_img2[0].cpu(),
            similarity[0][0].item(),
            save_path=f"{output_dir}/character_comparison.png"
        )
        
        # 注意力热力图
        visualize_attention_heatmap(
            self.model,
            sample_img1,
            save_path=f"{output_dir}/attention_heatmap.png"
        )
        
        print(f"  可视化结果已保存到 {output_dir}/")
    
    def save_results(self, results: dict, output_path: str = "evaluation_results.json"):
        """保存评估结果"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n评估结果已保存: {output_path}")


def compare_models(models_info: list,
                  dataloader: DataLoader,
                  device: torch.device) -> dict:
    """
    比较不同模型的性能
    
    Args:
        models_info: 模型信息列表 [(name, model_path), ...]
        dataloader: 测试数据加载器
        device: 计算设备
    
    Returns:
        comparison: 模型比较结果
    """
    print("\n" + "=" * 60)
    print("模型性能比较")
    print("=" * 60)
    
    comparison = {}
    
    for name, model_path in models_info:
        print(f"\n评估模型: {name}")
        
        # 加载模型
        model = DualPathMSGANetwork(embedding_dim=512, use_msga=True)
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # 评估
        evaluator = ModelEvaluator(model, device)
        metrics = evaluator.evaluate(dataloader)
        
        comparison[name] = {
            'accuracy': metrics['accuracy'],
            'far': metrics['far'],
            'frr': metrics['frr'],
            'eer': metrics['eer'],
            'auc': metrics['auc']
        }
        
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  AUC: {metrics['auc']:.4f}")
        print(f"  EER: {metrics['eer']:.4f}")
    
    # 绘制比较图
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    models = list(comparison.keys())
    accuracies = [comparison[m]['accuracy'] for m in models]
    aucs = [comparison[m]['auc'] for m in models]
    eers = [comparison[m]['eer'] for m in models]
    
    # Accuracy
    axes[0].bar(models, accuracies)
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Model Accuracy Comparison')
    axes[0].set_ylim([0, 1])
    axes[0].grid(True, alpha=0.3)
    
    # AUC
    axes[1].bar(models, aucs)
    axes[1].set_ylabel('AUC')
    axes[1].set_title('Model AUC Comparison')
    axes[1].set_ylim([0, 1])
    axes[1].grid(True, alpha=0.3)
    
    # EER
    axes[2].bar(models, eers)
    axes[2].set_ylabel('EER')
    axes[2].set_title('Model EER Comparison')
    axes[2].set_ylim([0, 1])
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150, bbox_inches='tight')
    print("\n模型比较图已保存: model_comparison.png")
    
    return comparison


def run_full_evaluation(model_path: str,
                       test_dataloader: DataLoader,
                       test_dataset,
                       device: torch.device,
                       output_dir: str = "evaluation_results"):
    """
    运行完整评估流程
    
    Args:
        model_path: 模型检查点路径
        test_dataloader: 测试数据加载器
        test_dataset: 测试数据集
        device: 计算设备
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("开始完整评估")
    print("=" * 60)
    
    # 加载模型
    model = DualPathMSGANetwork(embedding_dim=512, use_msga=True)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"\n加载模型: {model_path}")
    print(f"  训练轮数: {checkpoint.get('epoch', 'N/A')}")
    print(f"  最佳AUC: {checkpoint.get('auc', 'N/A')}")
    
    # 创建评估器
    evaluator = ModelEvaluator(model, device)
    
    # 1. 基本评估
    print("\n" + "-" * 60)
    print("1. 基本性能评估")
    print("-" * 60)
    
    metrics = evaluator.evaluate(test_dataloader)
    
    print(f"\n评估结果:")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  FAR: {metrics['far']:.4f}")
    print(f"  FRR: {metrics['frr']:.4f}")
    print(f"  EER: {metrics['eer']:.4f}")
    print(f"  AUC: {metrics['auc']:.4f}")
    
    print(f"\n混淆矩阵:")
    cm = np.array(metrics['confusion_matrix'])
    print(f"  TN={cm[0,0]}, FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}, TP={cm[1,1]}")
    
    # 绘制ROC曲线
    plot_roc_curve(
        np.array(metrics['fpr']),
        np.array(metrics['tpr']),
        metrics['auc'],
        save_path=f"{output_dir}/roc_curve.png"
    )
    
    # 2. 类内相似度测试
    print("\n" + "-" * 60)
    print("2. 类内相似度测试")
    print("-" * 60)
    
    intra_results = evaluator.test_intra_class_similarity(test_dataset, num_tests=10)
    
    # 3. 类间相似度测试
    print("\n" + "-" * 60)
    print("3. 类间相似度测试")
    print("-" * 60)
    
    inter_results = evaluator.test_inter_class_similarity(test_dataset, num_pairs=30)
    
    # 4. 生成可视化
    print("\n" + "-" * 60)
    print("4. 生成可视化结果")
    print("-" * 60)
    
    evaluator.generate_visualizations(test_dataloader, 
                                     output_dir=f"{output_dir}/visualizations")
    
    # 5. 保存完整结果
    all_results = {
        'basic_metrics': {
            'accuracy': metrics['accuracy'],
            'far': metrics['far'],
            'frr': metrics['frr'],
            'eer': metrics['eer'],
            'auc': metrics['auc'],
            'confusion_matrix': metrics['confusion_matrix']
        },
        'intra_class_similarity': intra_results,
        'inter_class_similarity': inter_results
    }
    
    evaluator.save_results(all_results, f"{output_dir}/full_results.json")
    
    print("\n" + "=" * 60)
    print("评估完成!")
    print("=" * 60)
    print(f"结果保存目录: {output_dir}/")
    
    return all_results


if __name__ == "__main__":
    print("测试和评估脚本")
    print("\n使用示例:")
    print("  from evaluate import run_full_evaluation")
    print("  results = run_full_evaluation(")
    print("      model_path='checkpoints/best_model.pth',")
    print("      test_dataloader=test_loader,")
    print("      test_dataset=test_dataset,")
    print("      device=device")
    print("  )")
