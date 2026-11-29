#!/usr/bin/env python3
# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""
因子提取系统准确率评估器

用于评估01_document_factor_extraction.py系统的实际性能
包括因子识别准确率、分类准确率等指标的计算

作者: AI Assistant
时间: 2025-06-01
"""

import os
import json
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import difflib
import re
from collections import defaultdict

class FactorExtractionEvaluator:
    """因子提取系统准确率评估器"""
    
    def __init__(self, ground_truth_file: str = "test_data/ground_truth_factors.json"):
        """
        初始化评估器
        
        Args:
            ground_truth_file: 标准答案文件路径
        """
        self.ground_truth_file = ground_truth_file
        self.ground_truth_data = self._load_ground_truth()
        self.evaluation_results = {}
        
    def _load_ground_truth(self) -> Dict:
        """加载标准答案数据"""
        if os.path.exists(self.ground_truth_file):
            with open(self.ground_truth_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            print(f"⚠️ 标准答案文件不存在: {self.ground_truth_file}")
            return self._create_sample_ground_truth()
    
    def _create_sample_ground_truth(self) -> Dict:
        """创建示例标准答案数据"""
        sample_data = {
            "momentum_research.md": {
                "expected_factors": [
                    {
                        "name_cn": "动量因子",
                        "name_en": "momentum_factor", 
                        "category": "price_volume",
                        "expression": "(close - sma(close, 20)) / sma(close, 20)",
                        "description": "价格相对于移动平均线的偏离程度"
                    },
                    {
                        "name_cn": "反转因子",
                        "name_en": "reversal_factor",
                        "category": "price_volume", 
                        "expression": "-return_1d",
                        "description": "短期价格反转效应"
                    }
                ]
            },
            "microstructure_analysis.md": {
                "expected_factors": [
                    {
                        "name_cn": "买卖价差",
                        "name_en": "bid_ask_spread",
                        "category": "microstructure",
                        "expression": "(ask_price1 - bid_price1) / mid_price",
                        "description": "一档买卖价差相对于中间价的比例"
                    },
                    {
                        "name_cn": "订单失衡",
                        "name_en": "order_imbalance", 
                        "category": "microstructure",
                        "expression": "(bid_volume1 - ask_volume1) / (bid_volume1 + ask_volume1)",
                        "description": "买卖订单量的不平衡程度"
                    }
                ]
            },
            "volatility_study.md": {
                "expected_factors": [
                    {
                        "name_cn": "波动率因子",
                        "name_en": "volatility_factor",
                        "category": "time_series",
                        "expression": "std(returns, 20)",
                        "description": "20期滚动收益率标准差"
                    },
                    {
                        "name_cn": "自相关因子", 
                        "name_en": "autocorr_factor",
                        "category": "time_series",
                        "expression": "corr(returns[t], returns[t-1])",
                        "description": "收益率的一阶自相关系数"
                    }
                ]
            }
        }
        
        # 保存示例数据
        os.makedirs(os.path.dirname(self.ground_truth_file), exist_ok=True)
        with open(self.ground_truth_file, 'w', encoding='utf-8') as f:
            json.dump(sample_data, f, ensure_ascii=False, indent=2)
        
        print(f"✅ 已创建示例标准答案: {self.ground_truth_file}")
        return sample_data
    
    def calculate_string_similarity(self, str1: str, str2: str) -> float:
        """
        计算两个字符串的相似度
        
        Args:
            str1, str2: 待比较的字符串
            
        Returns:
            相似度 (0-1之间)
        """
        if not str1 or not str2:
            return 0.0
        
        # 标准化处理
        str1 = re.sub(r'[^\w]', '', str1.lower())
        str2 = re.sub(r'[^\w]', '', str2.lower())
        
        # 使用difflib计算相似度
        similarity = difflib.SequenceMatcher(None, str1, str2).ratio()
        return similarity
    
    def match_factors(self, extracted: List[Dict], expected: List[Dict], 
                     threshold: float = 0.7) -> Tuple[List[Tuple], List[Dict], List[Dict]]:
        """
        匹配提取的因子和期望的因子
        
        Args:
            extracted: 提取的因子列表
            expected: 期望的因子列表 
            threshold: 匹配阈值
            
        Returns:
            (匹配对列表, 未匹配的提取因子, 遗漏的期望因子)
        """
        matches = []
        unmatched_extracted = extracted.copy()
        missed_expected = expected.copy()
        
        for exp_factor in expected:
            best_match = None
            best_score = 0
            best_idx = -1
            
            for i, ext_factor in enumerate(unmatched_extracted):
                # 计算综合相似度
                name_sim = max(
                    self.calculate_string_similarity(exp_factor.get('name_cn', ''), ext_factor.get('name_cn', '')),
                    self.calculate_string_similarity(exp_factor.get('name_en', ''), ext_factor.get('name_en', ''))
                )
                
                expr_sim = self.calculate_string_similarity(
                    exp_factor.get('expression', ''), 
                    ext_factor.get('expression', '')
                )
                
                desc_sim = self.calculate_string_similarity(
                    exp_factor.get('description', ''),
                    ext_factor.get('description', '')
                )
                
                # 综合得分 (名称和表达式权重更高)
                total_score = 0.4 * name_sim + 0.4 * expr_sim + 0.2 * desc_sim
                
                if total_score > best_score and total_score >= threshold:
                    best_match = ext_factor
                    best_score = total_score
                    best_idx = i
            
            if best_match:
                matches.append((exp_factor, best_match, best_score))
                unmatched_extracted.pop(best_idx)
                missed_expected.remove(exp_factor)
        
        return matches, unmatched_extracted, missed_expected
    
    def calculate_identification_accuracy(self, extracted: List[Dict], 
                                        expected: List[Dict]) -> Dict[str, float]:
        """
        计算因子识别准确率
        
        Args:
            extracted: 提取的因子列表
            expected: 期望的因子列表
            
        Returns:
            包含各种准确率指标的字典
        """
        matches, unmatched, missed = self.match_factors(extracted, expected)
        
        # 基础指标
        n_expected = len(expected)
        n_extracted = len(extracted) 
        n_matched = len(matches)
        
        # 计算指标
        precision = n_matched / n_extracted if n_extracted > 0 else 0  # 准确率
        recall = n_matched / n_expected if n_expected > 0 else 0        # 召回率
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': precision,      # 提取的因子中正确的比例
            'recall': recall,           # 期望因子中被正确提取的比例  
            'f1_score': f1_score,       # F1分数
            'n_expected': n_expected,    # 期望因子数
            'n_extracted': n_extracted, # 提取因子数
            'n_matched': n_matched,     # 匹配因子数
            'matches': matches,         # 匹配详情
            'unmatched': unmatched,     # 未匹配的提取因子
            'missed': missed           # 遗漏的期望因子
        }
    
    def calculate_classification_accuracy(self, extracted: List[Dict], 
                                        expected: List[Dict]) -> Dict[str, float]:
        """
        计算分类准确率
        
        Args:
            extracted: 提取的因子列表 (已匹配)
            expected: 期望的因子列表
            
        Returns:
            分类准确率统计
        """
        matches, _, _ = self.match_factors(extracted, expected)
        
        if not matches:
            return {'overall_accuracy': 0.0, 'category_stats': {}}
        
        category_stats = defaultdict(lambda: {'correct': 0, 'total': 0})
        total_correct = 0
        
        for expected_factor, extracted_factor, similarity in matches:
            expected_cat = expected_factor.get('category', 'unknown')
            extracted_cat = extracted_factor.get('category', 'unknown')
            
            category_stats[expected_cat]['total'] += 1
            
            if expected_cat == extracted_cat:
                category_stats[expected_cat]['correct'] += 1
                total_correct += 1
        
        # 计算各分类的准确率
        for cat in category_stats:
            stats = category_stats[cat]
            stats['accuracy'] = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
        
        overall_accuracy = total_correct / len(matches) if matches else 0
        
        return {
            'overall_accuracy': overall_accuracy,
            'category_stats': dict(category_stats),
            'n_total_matches': len(matches),
            'n_correct_classifications': total_correct
        }
    
    def evaluate_document(self, document_name: str, extracted_factors: List[Dict]) -> Dict:
        """
        评估单个文档的提取结果
        
        Args:
            document_name: 文档名称
            extracted_factors: 提取的因子列表
            
        Returns:
            评估结果
        """
        if document_name not in self.ground_truth_data:
            print(f"⚠️ 文档 {document_name} 没有标准答案数据")
            return {}
        
        expected_factors = self.ground_truth_data[document_name]['expected_factors']
        
        # 计算识别准确率
        identification_results = self.calculate_identification_accuracy(extracted_factors, expected_factors)
        
        # 计算分类准确率
        classification_results = self.calculate_classification_accuracy(extracted_factors, expected_factors)
        
        # 综合结果
        results = {
            'document': document_name,
            'timestamp': datetime.now().isoformat(),
            'identification': identification_results,
            'classification': classification_results,
            'summary': {
                'precision': identification_results['precision'],
                'recall': identification_results['recall'],
                'f1_score': identification_results['f1_score'],
                'classification_accuracy': classification_results['overall_accuracy']
            }
        }
        
        return results
    
    def batch_evaluate(self, extraction_results: Dict[str, List[Dict]]) -> Dict:
        """
        批量评估多个文档的提取结果
        
        Args:
            extraction_results: {文档名: 提取因子列表} 的字典
            
        Returns:
            批量评估结果
        """
        all_results = []
        
        for doc_name, factors in extraction_results.items():
            doc_result = self.evaluate_document(doc_name, factors)
            if doc_result:
                all_results.append(doc_result)
        
        # 计算总体统计
        if all_results:
            total_stats = self._calculate_overall_stats(all_results)
        else:
            total_stats = {}
        
        return {
            'individual_results': all_results,
            'overall_stats': total_stats,
            'evaluation_time': datetime.now().isoformat(),
            'n_documents': len(all_results)
        }
    
    def _calculate_overall_stats(self, results: List[Dict]) -> Dict:
        """计算总体统计指标"""
        if not results:
            return {}
        
        # 收集所有指标
        precisions = [r['summary']['precision'] for r in results]
        recalls = [r['summary']['recall'] for r in results]
        f1_scores = [r['summary']['f1_score'] for r in results]
        class_accuracies = [r['summary']['classification_accuracy'] for r in results]
        
        # 收集分类统计
        category_stats = defaultdict(lambda: {'correct': 0, 'total': 0})
        
        for result in results:
            cat_stats = result['classification']['category_stats']
            for category, stats in cat_stats.items():
                category_stats[category]['correct'] += stats['correct']
                category_stats[category]['total'] += stats['total']
        
        # 计算各分类总体准确率
        for cat in category_stats:
            stats = category_stats[cat]
            stats['accuracy'] = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
        
        return {
            'avg_precision': np.mean(precisions),
            'avg_recall': np.mean(recalls), 
            'avg_f1_score': np.mean(f1_scores),
            'avg_classification_accuracy': np.mean(class_accuracies),
            'std_precision': np.std(precisions),
            'std_recall': np.std(recalls),
            'std_f1_score': np.std(f1_scores),
            'std_classification_accuracy': np.std(class_accuracies),
            'category_overall_stats': dict(category_stats)
        }
    
    def generate_evaluation_report(self, results: Dict, save_path: str = "evaluation_report.md") -> str:
        """
        生成评估报告
        
        Args:
            results: 评估结果
            save_path: 报告保存路径
            
        Returns:
            报告文件路径
        """
        overall_stats = results.get('overall_stats', {})
        individual_results = results.get('individual_results', [])
        
        report_content = f"""# 因子提取系统准确率评估报告

## 评估概览

- **评估时间**: {results.get('evaluation_time', 'Unknown')}
- **评估文档数**: {results.get('n_documents', 0)}
- **评估类型**: 因子识别 + 分类准确率

## 总体性能指标

### 识别准确率
- **平均精确率 (Precision)**: {overall_stats.get('avg_precision', 0):.2%} ± {overall_stats.get('std_precision', 0):.2%}
- **平均召回率 (Recall)**: {overall_stats.get('avg_recall', 0):.2%} ± {overall_stats.get('std_recall', 0):.2%}
- **平均F1分数**: {overall_stats.get('avg_f1_score', 0):.2%} ± {overall_stats.get('std_f1_score', 0):.2%}

### 分类准确率
- **平均分类准确率**: {overall_stats.get('avg_classification_accuracy', 0):.2%} ± {overall_stats.get('std_classification_accuracy', 0):.2%}

### 分类详细统计
"""
        
        # 添加分类统计
        category_stats = overall_stats.get('category_overall_stats', {})
        for category, stats in category_stats.items():
            report_content += f"""
#### {category.upper()}
- **正确分类**: {stats['correct']}/{stats['total']}
- **准确率**: {stats['accuracy']:.2%}
"""
        
        report_content += """
## 单文档详细结果

| 文档名称 | 精确率 | 召回率 | F1分数 | 分类准确率 |
|---------|-------|-------|--------|-----------|
"""
        
        # 添加各文档结果
        for result in individual_results:
            summary = result['summary']
            report_content += f"| {result['document']} | {summary['precision']:.2%} | {summary['recall']:.2%} | {summary['f1_score']:.2%} | {summary['classification_accuracy']:.2%} |\n"
        
        report_content += f"""

## 性能分析

### 主要发现
1. **识别能力**: 系统平均能够识别出 {overall_stats.get('avg_recall', 0):.1%} 的期望因子
2. **提取质量**: 提取的因子中有 {overall_stats.get('avg_precision', 0):.1%} 是正确的
3. **分类能力**: 对于成功识别的因子，有 {overall_stats.get('avg_classification_accuracy', 0):.1%} 被正确分类

### 改进建议
- 如果召回率低: 优化因子识别算法，提升覆盖率
- 如果精确率低: 加强质量过滤，减少误报
- 如果分类准确率低: 改进分类逻辑和关键词匹配

### 注意事项
- 本评估基于有限的测试数据集
- 实际性能可能因文档类型和质量而异
- 建议定期更新测试集并重新评估

---
*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        # 保存报告
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"📄 评估报告已生成: {save_path}")
        return save_path

def main():
    """演示评估器使用"""
    print("🔍 启动因子提取系统准确率评估")
    
    # 初始化评估器
    evaluator = FactorExtractionEvaluator()
    
    # 模拟提取结果 (实际使用时这些数据来自提取系统)
    mock_extraction_results = {
        "momentum_research.md": [
            {
                "name_cn": "动量因子",
                "name_en": "momentum_factor",
                "category": "price_volume", 
                "expression": "(close - sma(close, 20)) / sma(close, 20)",
                "description": "价格相对于移动平均线的偏离程度"
            },
            {
                "name_cn": "反转指标", 
                "name_en": "reversal_indicator",
                "category": "price_volume",
                "expression": "-return_1d",
                "description": "短期反转效应测量"
            }
        ],
        "microstructure_analysis.md": [
            {
                "name_cn": "价差因子",
                "name_en": "spread_factor", 
                "category": "microstructure",
                "expression": "(ask_price1 - bid_price1) / mid_price",
                "description": "买卖价差相对中间价"
            }
        ]
    }
    
    # 运行评估
    results = evaluator.batch_evaluate(mock_extraction_results)
    
    # 生成报告
    report_path = evaluator.generate_evaluation_report(results)
    
    # 输出简要结果
    overall = results['overall_stats']
    print(f"\n📊 评估完成!")
    print(f"平均精确率: {overall['avg_precision']:.2%}")
    print(f"平均召回率: {overall['avg_recall']:.2%}")  
    print(f"平均F1分数: {overall['avg_f1_score']:.2%}")
    print(f"分类准确率: {overall['avg_classification_accuracy']:.2%}")
    print(f"详细报告: {report_path}")

if __name__ == "__main__":
    main() 