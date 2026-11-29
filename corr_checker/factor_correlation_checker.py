#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
因子相关性检查器 (Factor Correlation Checker)
支持多种高效算法处理不同规模的因子相关性分析

作者: AI Assistant
创建日期: 2025-05-28
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
import warnings
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import time
import os
from dataclasses import dataclass
from abc import ABC, abstractmethod

# 可选依赖处理
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    
try:
    from annoy import AnnoyIndex
    ANNOY_AVAILABLE = True
except ImportError:
    ANNOY_AVAILABLE = False

try:
    from datasketch import MinHashLSH, MinHash
    LSH_AVAILABLE = True
except ImportError:
    LSH_AVAILABLE = False

warnings.filterwarnings('ignore')

@dataclass
class CorrelationResult:
    """相关性检查结果"""
    correlation_matrix: Optional[pd.DataFrame] = None
    high_corr_pairs: List[Tuple[str, str, float]] = None
    summary_stats: Dict = None
    method_used: str = ""
    computation_time: float = 0.0
    
class CorrelationMethod(ABC):
    """相关性计算方法的抽象基类"""
    
    @abstractmethod
    def compute_correlation(self, factors: pd.DataFrame, threshold: float = 0.8) -> CorrelationResult:
        """计算因子相关性"""
        pass

class DirectCorrelationMethod(CorrelationMethod):
    """直接计算相关性矩阵（适合小规模因子）"""
    
    def compute_correlation(self, factors: pd.DataFrame, threshold: float = 0.8) -> CorrelationResult:
        start_time = time.time()
        
        # 计算相关性矩阵
        corr_matrix = factors.corr()
        
        # 找出高相关性因子对
        high_corr_pairs = []
        n_factors = len(factors.columns)
        
        for i in range(n_factors):
            for j in range(i+1, n_factors):
                factor1 = factors.columns[i]
                factor2 = factors.columns[j]
                corr_value = abs(corr_matrix.iloc[i, j])
                
                if corr_value >= threshold:
                    high_corr_pairs.append((factor1, factor2, corr_value))
        
        # 排序
        high_corr_pairs.sort(key=lambda x: x[2], reverse=True)
        
        # 统计信息
        summary_stats = {
            "total_factors": n_factors,
            "total_pairs": n_factors * (n_factors - 1) // 2,
            "high_corr_pairs": len(high_corr_pairs),
            "max_correlation": corr_matrix.abs().values[np.triu_indices_from(corr_matrix.values, k=1)].max(),
            "mean_correlation": corr_matrix.abs().values[np.triu_indices_from(corr_matrix.values, k=1)].mean(),
        }
        
        computation_time = time.time() - start_time
        
        return CorrelationResult(
            correlation_matrix=corr_matrix,
            high_corr_pairs=high_corr_pairs,
            summary_stats=summary_stats,
            method_used="Direct Correlation",
            computation_time=computation_time
        )

class ChunkedCorrelationMethod(CorrelationMethod):
    """分块并行计算相关性（适合中等规模因子）"""
    
    def __init__(self, chunk_size: int = 50, n_workers: int = 4):
        self.chunk_size = chunk_size
        self.n_workers = n_workers
    
    def _compute_chunk_correlation(self, chunk_factors: pd.DataFrame, all_factors: pd.DataFrame, threshold: float) -> List[Tuple[str, str, float]]:
        """计算单个块的相关性"""
        high_corr_pairs = []
        
        for factor1 in chunk_factors.columns:
            for factor2 in all_factors.columns:
                if factor1 != factor2:
                    # 避免重复计算
                    if all_factors.columns.get_loc(factor1) >= all_factors.columns.get_loc(factor2):
                        continue
                        
                    corr_value = abs(chunk_factors[factor1].corr(all_factors[factor2]))
                    
                    if corr_value >= threshold:
                        high_corr_pairs.append((factor1, factor2, corr_value))
        
        return high_corr_pairs
    
    def compute_correlation(self, factors: pd.DataFrame, threshold: float = 0.8) -> CorrelationResult:
        start_time = time.time()
        
        n_factors = len(factors.columns)
        all_high_corr_pairs = []
        
        # 分块处理
        factor_chunks = [factors.iloc[:, i:i+self.chunk_size] 
                        for i in range(0, n_factors, self.chunk_size)]
        
        # 并行计算
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            futures = []
            for chunk in factor_chunks:
                future = executor.submit(self._compute_chunk_correlation, chunk, factors, threshold)
                futures.append(future)
            
            for future in futures:
                chunk_pairs = future.result()
                all_high_corr_pairs.extend(chunk_pairs)
        
        # 去重并排序
        unique_pairs = list(set(all_high_corr_pairs))
        unique_pairs.sort(key=lambda x: x[2], reverse=True)
        
        # 计算部分统计信息（不计算完整相关性矩阵以节省内存）
        summary_stats = {
            "total_factors": n_factors,
            "total_pairs": n_factors * (n_factors - 1) // 2,
            "high_corr_pairs": len(unique_pairs),
            "max_correlation": max([pair[2] for pair in unique_pairs]) if unique_pairs else 0,
        }
        
        computation_time = time.time() - start_time
        
        return CorrelationResult(
            correlation_matrix=None,  # 不返回完整矩阵以节省内存
            high_corr_pairs=unique_pairs,
            summary_stats=summary_stats,
            method_used=f"Chunked Correlation (chunk_size={self.chunk_size}, workers={self.n_workers})",
            computation_time=computation_time
        )

class AnnoyCorrelationMethod(CorrelationMethod):
    """使用Annoy进行近似相关性检查（适合大规模因子）"""
    
    def __init__(self, n_trees: int = 10, metric: str = 'angular'):
        self.n_trees = n_trees
        self.metric = metric
        
        if not ANNOY_AVAILABLE:
            raise ImportError("Annoy is not installed. Please install it with: pip install annoy")
    
    def compute_correlation(self, factors: pd.DataFrame, threshold: float = 0.8) -> CorrelationResult:
        start_time = time.time()
        
        # 标准化因子数据
        factors_norm = factors.div(factors.std(axis=0), axis=1).fillna(0)
        
        n_factors = len(factors.columns)
        factor_names = factors.columns.tolist()
        
        # 构建Annoy索引
        index = AnnoyIndex(len(factors), self.metric)
        
        for i, factor_name in enumerate(factor_names):
            factor_values = factors_norm[factor_name].values
            index.add_item(i, factor_values)
        
        index.build(self.n_trees)
        
        # 寻找相似因子
        high_corr_pairs = []
        similarity_threshold = 1 - threshold  # angular距离阈值
        
        for i, factor1 in enumerate(factor_names):
            # 获取最相似的因子
            similar_indices = index.get_nns_by_item(i, min(50, n_factors), include_distances=True)
            
            for j, distance in zip(similar_indices[0], similar_indices[1]):
                if i != j and i < j:  # 避免重复和自比较
                    similarity = 1 - distance  # 转换为相似度
                    
                    if similarity >= threshold:
                        factor2 = factor_names[j]
                        high_corr_pairs.append((factor1, factor2, similarity))
        
        # 排序
        high_corr_pairs.sort(key=lambda x: x[2], reverse=True)
        
        summary_stats = {
            "total_factors": n_factors,
            "high_corr_pairs": len(high_corr_pairs),
            "max_correlation": max([pair[2] for pair in high_corr_pairs]) if high_corr_pairs else 0,
            "method": "Annoy ANN"
        }
        
        computation_time = time.time() - start_time
        
        return CorrelationResult(
            correlation_matrix=None,
            high_corr_pairs=high_corr_pairs,
            summary_stats=summary_stats,
            method_used=f"Annoy ANN (trees={self.n_trees}, metric={self.metric})",
            computation_time=computation_time
        )

class FaissCorrelationMethod(CorrelationMethod):
    """使用Faiss进行高效相关性检查（适合大规模因子，支持GPU）"""
    
    def __init__(self, use_gpu: bool = False, nprobe: int = 32):
        self.use_gpu = use_gpu
        self.nprobe = nprobe
        
        if not FAISS_AVAILABLE:
            raise ImportError("Faiss is not installed. Please install it with: pip install faiss-cpu or faiss-gpu")
    
    def compute_correlation(self, factors: pd.DataFrame, threshold: float = 0.8) -> CorrelationResult:
        start_time = time.time()
        
        # 标准化因子数据
        factors_norm = factors.div(factors.std(axis=0), axis=1).fillna(0)
        
        n_factors = len(factors.columns)
        n_samples = len(factors)
        factor_names = factors.columns.tolist()
        
        # 准备数据矩阵（转置，因为faiss期望每行是一个向量）
        factor_matrix = factors_norm.T.values.astype(np.float32)
        
        # 创建Faiss索引
        index = faiss.IndexFlatIP(n_samples)  # 内积索引，用于余弦相似度
        
        if self.use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        
        # 添加数据到索引
        index.add(factor_matrix)
        
        # 搜索相似因子
        k = min(50, n_factors)  # 搜索最相似的k个因子
        similarities, indices = index.search(factor_matrix, k)
        
        high_corr_pairs = []
        
        for i, factor1 in enumerate(factor_names):
            for j in range(1, k):  # 跳过自己（索引0）
                if indices[i][j] != -1:  # 有效索引
                    factor2_idx = indices[i][j]
                    similarity = similarities[i][j]
                    
                    if i < factor2_idx and similarity >= threshold:  # 避免重复
                        factor2 = factor_names[factor2_idx]
                        high_corr_pairs.append((factor1, factor2, float(similarity)))
        
        # 排序
        high_corr_pairs.sort(key=lambda x: x[2], reverse=True)
        
        summary_stats = {
            "total_factors": n_factors,
            "high_corr_pairs": len(high_corr_pairs),
            "max_correlation": max([pair[2] for pair in high_corr_pairs]) if high_corr_pairs else 0,
            "use_gpu": self.use_gpu
        }
        
        computation_time = time.time() - start_time
        
        return CorrelationResult(
            correlation_matrix=None,
            high_corr_pairs=high_corr_pairs,
            summary_stats=summary_stats,
            method_used=f"Faiss {'GPU' if self.use_gpu else 'CPU'} (nprobe={self.nprobe})",
            computation_time=computation_time
        )

class FactorCorrelationChecker:
    """因子相关性检查器主类"""
    
    def __init__(self):
        self.methods = {
            'direct': DirectCorrelationMethod(),
            'chunked': ChunkedCorrelationMethod(),
        }
        
        # 添加可选方法
        if ANNOY_AVAILABLE:
            self.methods['annoy'] = AnnoyCorrelationMethod()
        
        if FAISS_AVAILABLE:
            self.methods['faiss'] = FaissCorrelationMethod()
            self.methods['faiss_gpu'] = FaissCorrelationMethod(use_gpu=True)
    
    def auto_select_method(self, n_factors: int) -> str:
        """根据因子数量自动选择最优方法"""
        if n_factors <= 100:
            return 'direct'
        elif n_factors <= 1000:
            return 'chunked'
        elif FAISS_AVAILABLE:
            return 'faiss'
        elif ANNOY_AVAILABLE:
            return 'annoy'
        else:
            return 'chunked'
    
    def check_correlation(self, 
                         factors: pd.DataFrame, 
                         threshold: float = 0.8,
                         method: str = 'auto') -> CorrelationResult:
        """
        检查因子相关性
        
        Args:
            factors: 因子数据DataFrame，行为时间，列为因子
            threshold: 相关性阈值
            method: 计算方法 ('auto', 'direct', 'chunked', 'annoy', 'faiss', 'faiss_gpu')
            
        Returns:
            CorrelationResult: 相关性检查结果
        """
        if method == 'auto':
            method = self.auto_select_method(len(factors.columns))
        
        if method not in self.methods:
            available_methods = list(self.methods.keys())
            raise ValueError(f"Method '{method}' not available. Available methods: {available_methods}")
        
        print(f"🔍 使用方法: {method}")
        print(f"📊 因子数量: {len(factors.columns)}")
        print(f"📈 数据长度: {len(factors)}")
        print(f"🎯 相关性阈值: {threshold}")
        
        return self.methods[method].compute_correlation(factors, threshold)
    
    def visualize_results(self, result: CorrelationResult, save_path: str = None):
        """可视化相关性检查结果"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 相关性矩阵热图（如果可用）
        if result.correlation_matrix is not None:
            sns.heatmap(result.correlation_matrix, 
                       annot=False, 
                       cmap='RdYlBu_r', 
                       center=0,
                       ax=axes[0, 0])
            axes[0, 0].set_title('因子相关性矩阵')
        else:
            axes[0, 0].text(0.5, 0.5, '相关性矩阵未计算\n(节省内存)', 
                           ha='center', va='center', transform=axes[0, 0].transAxes)
            axes[0, 0].set_title('相关性矩阵 (未计算)')
        
        # 2. 高相关性因子对分布
        if result.high_corr_pairs:
            correlations = [pair[2] for pair in result.high_corr_pairs]
            axes[0, 1].hist(correlations, bins=20, alpha=0.7, color='skyblue')
            axes[0, 1].set_title(f'高相关性分布 (阈值>{result.high_corr_pairs[0][2]:.2f})')
            axes[0, 1].set_xlabel('相关性系数')
            axes[0, 1].set_ylabel('频数')
        
        # 3. Top 10 高相关因子对
        if result.high_corr_pairs:
            top_pairs = result.high_corr_pairs[:10]
            labels = [f"{pair[0][:10]}...\nvs\n{pair[1][:10]}..." for pair in top_pairs]
            values = [pair[2] for pair in top_pairs]
            
            axes[1, 0].barh(range(len(labels)), values, color='lightcoral')
            axes[1, 0].set_yticks(range(len(labels)))
            axes[1, 0].set_yticklabels(labels, fontsize=8)
            axes[1, 0].set_title('Top 10 高相关因子对')
            axes[1, 0].set_xlabel('相关性系数')
        
        # 4. 统计信息
        stats_text = f"""
        方法: {result.method_used}
        计算时间: {result.computation_time:.2f}秒
        总因子数: {result.summary_stats.get('total_factors', 'N/A')}
        高相关对数: {result.summary_stats.get('high_corr_pairs', 'N/A')}
        最大相关性: {result.summary_stats.get('max_correlation', 'N/A'):.3f}
        平均相关性: {result.summary_stats.get('mean_correlation', 'N/A')}
        """
        
        axes[1, 1].text(0.1, 0.9, stats_text, transform=axes[1, 1].transAxes, 
                        fontsize=10, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        axes[1, 1].set_title('统计信息')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 可视化结果已保存到: {save_path}")
        
        plt.show()
    
    def generate_report(self, result: CorrelationResult, save_path: str = None) -> str:
        """生成详细的相关性检查报告"""
        report = f"""
# 因子相关性检查报告

## 🔍 检查概况
- **使用方法**: {result.method_used}
- **计算时间**: {result.computation_time:.2f} 秒
- **总因子数**: {result.summary_stats.get('total_factors', 'N/A')}
- **高相关对数**: {result.summary_stats.get('high_corr_pairs', 'N/A')}

## 📊 统计信息
- **最大相关性**: {result.summary_stats.get('max_correlation', 'N/A')}
- **平均相关性**: {result.summary_stats.get('mean_correlation', 'N/A')}

## 🎯 高相关因子对 (Top 20)
"""
        
        if result.high_corr_pairs:
            report += "\n| 因子1 | 因子2 | 相关性系数 |\n"
            report += "|-------|-------|------------|\n"
            
            for i, (factor1, factor2, corr) in enumerate(result.high_corr_pairs[:20]):
                report += f"| {factor1} | {factor2} | {corr:.4f} |\n"
        else:
            report += "\n无发现高相关因子对。\n"
        
        report += f"""

## 💡 建议
- 考虑移除相关性 > 0.9 的冗余因子
- 对于相关性 0.7-0.9 的因子，可以考虑主成分分析(PCA)降维
- 使用因子正交化技术减少多重共线性

---
*报告生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"📄 报告已保存到: {save_path}")
        
        return report


def demo_correlation_checker():
    """演示因子相关性检查器的使用"""
    print("🚀 因子相关性检查器演示")
    print("=" * 50)
    
    # 创建模拟因子数据
    np.random.seed(42)
    n_samples = 1000
    n_factors = 50
    
    # 生成一些相关的因子
    base_factors = np.random.randn(n_samples, 10)
    
    # 创建相关因子
    factors_data = []
    factor_names = []
    
    for i in range(n_factors):
        if i < 10:
            # 基础因子
            factor = base_factors[:, i]
            factor_names.append(f"base_factor_{i+1}")
        else:
            # 创建与某个基础因子相关的因子
            base_idx = np.random.randint(0, 10)
            noise_level = np.random.uniform(0.1, 0.5)
            factor = base_factors[:, base_idx] + np.random.randn(n_samples) * noise_level
            factor_names.append(f"derived_factor_{i+1}")
        
        factors_data.append(factor)
    
    # 创建DataFrame
    factors_df = pd.DataFrame(np.array(factors_data).T, columns=factor_names)
    
    print(f"📊 生成了 {len(factor_names)} 个因子，{n_samples} 个样本")
    
    # 初始化检查器
    checker = FactorCorrelationChecker()
    
    # 测试不同方法
    methods_to_test = ['direct']
    if ANNOY_AVAILABLE:
        methods_to_test.append('annoy')
    if FAISS_AVAILABLE:
        methods_to_test.append('faiss')
    
    for method in methods_to_test:
        print(f"\n🔍 测试方法: {method}")
        
        result = checker.check_correlation(factors_df, threshold=0.7, method=method)
        
        print(f"⏱️  计算时间: {result.computation_time:.2f} 秒")
        print(f"🎯 发现 {len(result.high_corr_pairs)} 个高相关因子对")
        
        if result.high_corr_pairs:
            print("Top 5 高相关对:")
            for i, (f1, f2, corr) in enumerate(result.high_corr_pairs[:5]):
                print(f"  {i+1}. {f1} vs {f2}: {corr:.4f}")
    
    # 可视化结果（使用最后一个结果）
    print(f"\n📊 生成可视化结果...")
    checker.visualize_results(result, save_path="factor_correlation_analysis.png")
    
    # 生成报告
    print(f"\n📄 生成详细报告...")
    report = checker.generate_report(result, save_path="factor_correlation_report.md")
    
    print("\n✅ 演示完成!")
    return checker, result


if __name__ == "__main__":
    demo_correlation_checker() 