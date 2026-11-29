#!/usr/bin/env python3
# free signals: https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""
因子选择建议脚本
基于相关性分析结果，提供具体的因子选择和组合建议

Author: AI Assistant
Date: 2025-01-03
"""

import pandas as pd
import numpy as np
import os

def analyze_correlation_results():
    """分析相关性结果并给出建议"""
    print("📊 因子选择建议分析")
    print("基于new_selected目录的因子相关性分析结果")
    print("=" * 60)
    
    # 读取相关性矩阵
    corr_file = 'factor_correlation_analysis_results/pearson_correlation_matrix.csv'
    if not os.path.exists(corr_file):
        print("❌ 请先运行factor_correlation_analysis.py生成相关性分析结果")
        return
    
    corr_matrix = pd.read_csv(corr_file, index_col=0)
    
    print(f"✅ 成功读取相关性矩阵: {corr_matrix.shape}")
    
    # 分析因子分类
    factors = list(corr_matrix.columns)
    factor_categories = {
        'microstructure': [],
        'time_series': [],
        'price_volume': []
    }
    
    for factor in factors:
        if factor.startswith('ms_'):
            factor_categories['microstructure'].append(factor)
        elif factor.startswith('ts_'):
            factor_categories['time_series'].append(factor)
        elif factor.startswith('pv_'):
            factor_categories['price_volume'].append(factor)
    
    print(f"\n📋 因子分类统计:")
    for category, factor_list in factor_categories.items():
        print(f"   {category}: {len(factor_list)} 个因子")
        for factor in factor_list:
            print(f"     - {factor}")
    
    # 分析高相关性问题
    print(f"\n🔍 高相关性因子分析:")
    
    # 找到高相关性因子对
    high_corr_threshold = 0.7
    high_corr_pairs = []
    
    for i in range(len(corr_matrix)):
        for j in range(i+1, len(corr_matrix)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) >= high_corr_threshold:
                high_corr_pairs.append({
                    'factor1': corr_matrix.index[i],
                    'factor2': corr_matrix.index[j],
                    'correlation': corr_val
                })
    
    if high_corr_pairs:
        print(f"   发现 {len(high_corr_pairs)} 对高相关性因子:")
        for pair in high_corr_pairs:
            print(f"     - {pair['factor1']} ↔ {pair['factor2']}: {pair['correlation']:.4f}")
            
            # 分析这两个因子的差异
            print(f"       建议: 保留其中一个，删除另一个以避免信息冗余")
    else:
        print(f"   ✅ 未发现高相关性因子对 (|相关性| >= {high_corr_threshold})")
    
    # 计算因子多样性得分
    print(f"\n📈 因子多样性分析:")
    
    # 计算每个因子与其他因子的平均相关性（绝对值）
    factor_diversity_scores = {}
    for factor in factors:
        other_factors = [f for f in factors if f != factor]
        avg_corr = np.abs(corr_matrix.loc[factor, other_factors]).mean()
        factor_diversity_scores[factor] = avg_corr
    
    # 按多样性排序（相关性越低，多样性越高）
    sorted_factors = sorted(factor_diversity_scores.items(), key=lambda x: x[1])
    
    print(f"   因子多样性排名 (平均绝对相关性，越低越好):")
    for i, (factor, score) in enumerate(sorted_factors, 1):
        print(f"   {i:2d}. {factor[:40]:<40}: {score:.4f}")
    
    # 生成组合建议
    print(f"\n🎯 因子组合建议:")
    
    # 建议1: 删除高相关性因子中的一个
    recommended_factors = factors.copy()
    
    if high_corr_pairs:
        print(f"\n   建议1: 解决高相关性问题")
        for pair in high_corr_pairs:
            factor1, factor2 = pair['factor1'], pair['factor2']
            
            # 比较两个因子的多样性得分，保留多样性更高的
            score1 = factor_diversity_scores[factor1]
            score2 = factor_diversity_scores[factor2]
            
            if score1 < score2:  # score1更低说明多样性更高
                to_remove = factor2
                to_keep = factor1
            else:
                to_remove = factor1
                to_keep = factor2
            
            if to_remove in recommended_factors:
                recommended_factors.remove(to_remove)
                print(f"     删除: {to_remove} (平均相关性: {factor_diversity_scores[to_remove]:.4f})")
                print(f"     保留: {to_keep} (平均相关性: {factor_diversity_scores[to_keep]:.4f})")
    
    # 建议2: 基于多样性的核心因子选择
    print(f"\n   建议2: 核心因子组合 (基于多样性)")
    
    # 选择每个类别中多样性最高的因子
    core_factors = []
    for category, factor_list in factor_categories.items():
        if factor_list:
            # 在该类别中选择多样性最高的因子
            category_scores = {f: factor_diversity_scores[f] for f in factor_list if f in recommended_factors}
            if category_scores:
                best_factor = min(category_scores.items(), key=lambda x: x[1])[0]
                core_factors.append(best_factor)
                print(f"     {category}: {best_factor} (相关性: {category_scores[best_factor]:.4f})")
    
    # 建议3: 平衡的因子组合
    print(f"\n   建议3: 平衡因子组合 (每类选择2个)")
    
    balanced_factors = []
    for category, factor_list in factor_categories.items():
        if factor_list:
            # 在该类别中选择多样性最高的2个因子
            category_scores = {f: factor_diversity_scores[f] for f in factor_list if f in recommended_factors}
            sorted_category = sorted(category_scores.items(), key=lambda x: x[1])[:2]  # 取前2个
            
            print(f"     {category}:")
            for factor, score in sorted_category:
                balanced_factors.append(factor)
                print(f"       - {factor} (相关性: {score:.4f})")
    
    # 保存建议到文件
    print(f"\n💾 保存因子选择建议...")
    
    output_dir = 'factor_correlation_analysis_results'
    recommendation_file = os.path.join(output_dir, 'factor_selection_recommendations.txt')
    
    with open(recommendation_file, 'w', encoding='utf-8') as f:
        f.write("因子选择建议报告\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("分析概要:\n")
        f.write(f"  总因子数: {len(factors)}\n")
        f.write(f"  高相关性因子对: {len(high_corr_pairs)}\n")
        f.write(f"  建议删除因子数: {len(factors) - len(recommended_factors)}\n\n")
        
        if high_corr_pairs:
            f.write("高相关性问题:\n")
            for pair in high_corr_pairs:
                f.write(f"  {pair['factor1']} ↔ {pair['factor2']}: {pair['correlation']:.4f}\n")
            f.write("\n")
        
        f.write("建议方案:\n\n")
        
        f.write("方案1: 删除高相关性因子后的完整组合\n")
        f.write(f"因子数量: {len(recommended_factors)}\n")
        for factor in recommended_factors:
            f.write(f"  - {factor}\n")
        f.write("\n")
        
        f.write("方案2: 核心因子组合 (每类1个)\n")
        f.write(f"因子数量: {len(core_factors)}\n")
        for factor in core_factors:
            f.write(f"  - {factor}\n")
        f.write("\n")
        
        f.write("方案3: 平衡因子组合 (每类2个)\n")
        f.write(f"因子数量: {len(balanced_factors)}\n")
        for factor in balanced_factors:
            f.write(f"  - {factor}\n")
        f.write("\n")
        
        f.write("多样性排名 (平均绝对相关性):\n")
        for i, (factor, score) in enumerate(sorted_factors, 1):
            f.write(f"  {i:2d}. {factor}: {score:.4f}\n")
    
    print(f"   ✅ 建议报告已保存: {recommendation_file}")
    
    # 输出最终建议
    print(f"\n📋 最终建议:")
    print(f"   🎯 推荐方案: 核心因子组合 ({len(core_factors)} 个因子)")
    print(f"   理由: 每个类别选择最具多样性的因子，避免信息冗余")
    print(f"   因子列表:")
    for factor in core_factors:
        print(f"     - {factor}")
    
    return {
        'recommended_factors': recommended_factors,
        'core_factors': core_factors,
        'balanced_factors': balanced_factors,
        'diversity_scores': factor_diversity_scores
    }

def main():
    """主函数"""
    results = analyze_correlation_results()
    
    if results:
        print(f"\n✅ 因子选择建议分析完成!")
        print(f"📁 详细建议请查看: factor_correlation_analysis_results/factor_selection_recommendations.txt")

if __name__ == "__main__":
    main() 