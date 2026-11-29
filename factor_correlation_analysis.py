#!/usr/bin/env python3
# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""
因子相关性分析脚本
对new_selected目录中的因子进行综合相关性分析

Author: AI Assistant
Date: 2025-01-03
"""

import pandas as pd
import numpy as np
import pickle
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_all_factors(factor_dir='new_selected'):
    """加载所有因子数据"""
    print("📊 加载因子数据...")
    
    factor_files = glob.glob(os.path.join(factor_dir, '*_preprocessed.pkl'))
    factor_data = {}
    factor_info = {}
    
    for file_path in factor_files:
        factor_name = os.path.basename(file_path).replace('_preprocessed.pkl', '')
        print(f"   加载: {factor_name}")
        
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            
            # 检查数据质量
            total_values = data.size
            nan_count = data.isna().sum().sum()
            nan_ratio = nan_count / total_values
            
            factor_info[factor_name] = {
                'shape': data.shape,
                'nan_ratio': nan_ratio,
                'time_range': f"{data.index.min()} - {data.index.max()}",
                'data_quality': 'good' if nan_ratio < 0.1 else 'poor'
            }
            
            if nan_ratio < 0.5:  # 只保留缺失率低于50%的因子
                factor_data[factor_name] = data
                print(f"     ✅ 数据形状: {data.shape}, NaN比例: {nan_ratio:.2%}")
            else:
                print(f"     ❌ 跳过 (NaN比例过高: {nan_ratio:.2%})")
                
        except Exception as e:
            print(f"     ❌ 加载失败: {e}")
    
    print(f"\n✅ 成功加载 {len(factor_data)} 个因子")
    return factor_data, factor_info

def align_factor_data(factor_data):
    """对齐所有因子的时间和股票"""
    print("\n🔄 对齐因子数据...")
    
    if not factor_data:
        return pd.DataFrame()
    
    # 找到公共时间索引
    common_index = None
    common_columns = None
    
    for name, data in factor_data.items():
        if common_index is None:
            common_index = data.index
            common_columns = data.columns
        else:
            common_index = common_index.intersection(data.index)
            common_columns = common_columns.intersection(data.columns)
    
    print(f"   公共时间点: {len(common_index)}")
    print(f"   公共股票数: {len(common_columns)}")
    
    # 对齐数据并合并
    aligned_data = {}
    for name, data in factor_data.items():
        aligned = data.loc[common_index, common_columns]
        # 展平为Series，时间-股票作为索引
        flattened = aligned.stack()
        flattened.name = name
        aligned_data[name] = flattened
    
    # 合并为DataFrame
    combined_df = pd.DataFrame(aligned_data)
    
    # 删除包含NaN的行
    original_rows = len(combined_df)
    combined_df = combined_df.dropna()
    cleaned_rows = len(combined_df)
    
    print(f"   原始数据点: {original_rows:,}")
    print(f"   清洗后数据点: {cleaned_rows:,}")
    print(f"   有效数据比例: {cleaned_rows/original_rows:.2%}")
    
    return combined_df

def calculate_correlations(data_df):
    """计算相关性矩阵"""
    print("\n📈 计算相关性矩阵...")
    
    # Pearson相关性
    pearson_corr = data_df.corr(method='pearson')
    
    # Spearman秩相关性
    spearman_corr = data_df.corr(method='spearman')
    
    # Kendall相关性
    kendall_corr = data_df.corr(method='kendall')
    
    print(f"   因子数量: {len(data_df.columns)}")
    print(f"   Pearson相关性范围: {pearson_corr.min().min():.3f} 到 {pearson_corr.max().max():.3f}")
    print(f"   Spearman相关性范围: {spearman_corr.min().min():.3f} 到 {spearman_corr.max().max():.3f}")
    
    return pearson_corr, spearman_corr, kendall_corr

def plot_correlation_heatmap(corr_matrix, title, output_path):
    """绘制相关性热力图"""
    plt.figure(figsize=(14, 12))
    
    # 创建mask来只显示下三角
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # 绘制热力图 - 使用更好看的配色
    sns.heatmap(corr_matrix, 
            mask=mask,
                annot=True, 
                fmt='.3f',
                cmap='RdYlBu_r',  # 经典的红-黄-蓝配色，适合相关性
            center=0,
            square=True,
                cbar_kws={'label': '相关系数'},
                annot_kws={'size': 8})
        
    plt.title(f'{title}\n因子相关性热力图', fontsize=16, pad=20, color='black')  # 黑色标题
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ 相关性热力图已保存: {output_path}")

def plot_correlation_distribution(corr_matrix, title, output_path):
    """绘制相关性分布直方图"""
    plt.figure(figsize=(10, 6))
    
    # 提取上三角相关系数（排除对角线）
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    correlations = upper_tri.stack().values
    
    # 绘制分布 - 使用现代感的配色
    plt.hist(correlations, bins=30, alpha=0.7, edgecolor='#2C3E50', color='#3498DB')  # 现代蓝色
    plt.axvline(correlations.mean(), color='#E74C3C', linestyle='--', linewidth=2,
                label=f'均值: {correlations.mean():.3f}')  # 红色
    plt.axvline(np.median(correlations), color='#F39C12', linestyle='--', linewidth=2,
                label=f'中位数: {np.median(correlations):.3f}')  # 橙色
    
    plt.xlabel('相关系数', color='black')
    plt.ylabel('频数', color='black')
    plt.title(f'{title} - 因子间相关性分布', color='black', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3, color='#BDC3C7')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ 相关性分布图已保存: {output_path}")

def hierarchical_clustering(corr_matrix, output_path):
    """层次聚类分析"""
    print("\n🌳 进行层次聚类分析...")
    
    # 将相关性转换为距离
    distance_matrix = 1 - np.abs(corr_matrix)
    
    # 进行层次聚类
    linkage_matrix = linkage(squareform(distance_matrix), method='ward')
    
    # 绘制树状图 - 使用现代感配色
    plt.figure(figsize=(12, 8))
    dendrogram(linkage_matrix, 
               labels=corr_matrix.columns,
               orientation='top',
               leaf_rotation=45,
               leaf_font_size=10,
               color_threshold=0.7,
               above_threshold_color='#34495E')  # 深灰蓝色
    
    plt.title('因子层次聚类树状图\n(基于相关性距离)', fontsize=14, pad=20, color='black')
    plt.ylabel('距离', color='black')
    plt.xlabel('因子', color='black')
    
    # 设置坐标轴颜色 - 使用更协调的颜色
    ax = plt.gca()
    ax.tick_params(colors='#2C3E50')
    ax.spines['bottom'].set_color('#34495E')
    ax.spines['top'].set_color('#34495E') 
    ax.spines['right'].set_color('#34495E')
    ax.spines['left'].set_color('#34495E')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ 聚类树状图已保存: {output_path}")
    
    return linkage_matrix

def identify_high_correlations(corr_matrix, threshold=0.7):
    """识别高相关性因子对"""
    print(f"\n🔍 识别高相关性因子对 (阈值: {threshold})...")
    
    # 找到高相关性的因子对
    high_corr_pairs = []
    
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) >= threshold:
                high_corr_pairs.append({
                    'factor1': corr_matrix.columns[i],
                    'factor2': corr_matrix.columns[j],
                    'correlation': corr_val,
                    'abs_correlation': abs(corr_val)
                })
    
    # 按绝对相关性排序
    high_corr_pairs.sort(key=lambda x: x['abs_correlation'], reverse=True)
    
    print(f"   发现 {len(high_corr_pairs)} 对高相关性因子")
    
    if high_corr_pairs:
        print(f"\n   Top 10 高相关性因子对:")
        for i, pair in enumerate(high_corr_pairs[:10], 1):
            print(f"   {i:2d}. {pair['factor1'][:30]:<30} - {pair['factor2'][:30]:<30}: {pair['correlation']:7.3f}")
    
    return high_corr_pairs

def generate_correlation_report(factor_data, factor_info, correlations, high_corr_pairs, output_dir):
    """生成相关性分析报告"""
    print(f"\n📝 生成相关性分析报告...")
    
    report_path = os.path.join(output_dir, 'correlation_analysis_report.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("因子相关性分析报告\n")
        f.write("=" * 50 + "\n\n")
        
        # 基本信息
        f.write("一、基本信息\n")
        f.write(f"分析时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"因子总数: {len(factor_data)}\n")
        f.write(f"数据来源: new_selected目录\n\n")
        
        # 因子列表
        f.write("二、因子列表\n")
        for i, (name, info) in enumerate(factor_info.items(), 1):
            if name in factor_data:
                f.write(f"{i:2d}. {name}\n")
                f.write(f"    数据形状: {info['shape']}\n")
                f.write(f"    缺失率: {info['nan_ratio']:.2%}\n")
                f.write(f"    数据质量: {info['data_quality']}\n\n")
        
        # 相关性统计
        pearson_corr, spearman_corr, kendall_corr = correlations
        f.write("三、相关性统计\n")
        
        for name, corr_matrix in [("Pearson", pearson_corr), ("Spearman", spearman_corr), ("Kendall", kendall_corr)]:
            upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            corr_values = upper_tri.stack().values
            
            f.write(f"\n{name} 相关性:\n")
            f.write(f"  均值: {corr_values.mean():.3f}\n")
            f.write(f"  中位数: {np.median(corr_values):.3f}\n")
            f.write(f"  标准差: {corr_values.std():.3f}\n")
            f.write(f"  最大值: {corr_values.max():.3f}\n")
            f.write(f"  最小值: {corr_values.min():.3f}\n")
        
        # 高相关性因子对
        f.write("\n四、高相关性因子对 (|相关性| >= 0.7)\n")
        if high_corr_pairs:
            for i, pair in enumerate(high_corr_pairs, 1):
                f.write(f"{i:2d}. {pair['factor1']} - {pair['factor2']}: {pair['correlation']:.3f}\n")
        else:
            f.write("未发现高相关性因子对\n")
        
        # 建议
        f.write("\n五、分析建议\n")
        if len(high_corr_pairs) > 5:
            f.write("1. 发现较多高相关性因子对，建议考虑因子降维或选择\n")
            f.write("2. 可以保留信息量最大的因子，删除冗余因子\n")
        else:
            f.write("1. 因子间相关性适中，多样性较好\n")
            f.write("2. 可以考虑直接用于多因子模型构建\n")
        
        f.write("3. 建议结合IC分析和因子收益进行最终选择\n")
    
    print(f"   ✅ 分析报告已保存: {report_path}")

def main():
    """主函数"""
    print("🎯 因子相关性分析系统")
    print("📂 分析new_selected目录中的因子")
    print("=" * 60)
    
    # 创建输出目录
    output_dir = 'factor_correlation_analysis_results'
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 加载因子数据
    factor_data, factor_info = load_all_factors('new_selected')
    
    if not factor_data:
        print("❌ 没有可用的因子数据!")
        return
    
    # 2. 对齐数据
    combined_df = align_factor_data(factor_data)
    
    if combined_df.empty:
        print("❌ 数据对齐失败!")
        return
        
    # 3. 计算相关性
    correlations = calculate_correlations(combined_df)
    pearson_corr, spearman_corr, kendall_corr = correlations
    
    # 4. 生成可视化
    print("\n🎨 生成可视化图表...")
    
    # Pearson相关性热力图
    plot_correlation_heatmap(
        pearson_corr, 
        "Pearson", 
        os.path.join(output_dir, 'pearson_correlation_heatmap.png')
    )
    
    # Spearman相关性热力图
    plot_correlation_heatmap(
        spearman_corr, 
        "Spearman", 
        os.path.join(output_dir, 'spearman_correlation_heatmap.png')
    )
    
    # 相关性分布图
    plot_correlation_distribution(
        pearson_corr, 
        "Pearson", 
        os.path.join(output_dir, 'pearson_correlation_distribution.png')
    )
    
    # 层次聚类
    hierarchical_clustering(
        pearson_corr, 
        os.path.join(output_dir, 'hierarchical_clustering.png')
    )
    
    # 5. 识别高相关性因子对
    high_corr_pairs = identify_high_correlations(pearson_corr, threshold=0.7)
    
    # 6. 保存结果
    print("\n💾 保存分析结果...")
    
    # 保存相关性矩阵
    pearson_corr.to_csv(os.path.join(output_dir, 'pearson_correlation_matrix.csv'))
    spearman_corr.to_csv(os.path.join(output_dir, 'spearman_correlation_matrix.csv'))
    kendall_corr.to_csv(os.path.join(output_dir, 'kendall_correlation_matrix.csv'))
    
    # 保存高相关性因子对
    if high_corr_pairs:
        high_corr_df = pd.DataFrame(high_corr_pairs)
        high_corr_df.to_csv(os.path.join(output_dir, 'high_correlation_pairs.csv'), index=False)
    
    # 生成报告
    generate_correlation_report(factor_data, factor_info, correlations, high_corr_pairs, output_dir)
    
    # 7. 汇总输出
    print(f"\n{'='*60}")
    print("📊 相关性分析完成!")
    print(f"   分析因子数: {len(factor_data)}")
    print(f"   有效数据点: {len(combined_df):,}")
    print(f"   高相关性因子对: {len(high_corr_pairs)}")
    print(f"   结果保存在: {output_dir}/")
    
    print(f"\n📋 主要输出文件:")
    print(f"   - pearson_correlation_heatmap.png: Pearson相关性热力图")
    print(f"   - spearman_correlation_heatmap.png: Spearman相关性热力图")
    print(f"   - hierarchical_clustering.png: 层次聚类树状图")
    print(f"   - correlation_analysis_report.txt: 详细分析报告")
    print(f"   - pearson_correlation_matrix.csv: Pearson相关性矩阵")
    
    if high_corr_pairs:
        print(f"\n⚠️ 注意: 发现 {len(high_corr_pairs)} 对高相关性因子，建议查看报告进行因子选择")
    else:
        print(f"\n✅ 因子间相关性适中，多样性良好")
    
    print(f"\n✅ 分析完成!")

if __name__ == "__main__":
    main() 