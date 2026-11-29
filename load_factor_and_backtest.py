#!/usr/bin/env python3
# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""
加载预处理因子文件并运行回测分析

使用方法:
python load_factor_and_backtest.py
"""

import os
import pandas as pd
import numpy as np
from single_factor_minute_backtest import SingleFactorMinuteBacktest

def load_factor_from_pkl(factor_path):
    """
    从pkl文件加载因子数据
    
    Parameters:
    -----------
    factor_path : str
        因子文件路径
        
    Returns:
    --------
    factor_data : pd.DataFrame
        因子数据，index为时间，columns为股票代码
    factor_name : str
        从文件名提取的因子名称
    """
    print(f"📂 加载因子文件: {factor_path}")
    
    # 检查文件是否存在
    if not os.path.exists(factor_path):
        raise FileNotFoundError(f"因子文件不存在: {factor_path}")
    
    # 加载数据
    try:
        factor_data = pd.read_pickle(factor_path)
        print(f"✅ 因子数据加载成功")
        print(f"   数据形状: {factor_data.shape}")
        print(f"   时间范围: {factor_data.index.min()} 到 {factor_data.index.max()}")
        print(f"   股票数量: {len(factor_data.columns)}")
        print(f"   数据类型: {type(factor_data)}")
        
        # 从文件名提取因子名称
        factor_name = os.path.basename(factor_path).replace('.pkl', '').replace('_preprocessed', '')
        print(f"   因子名称: {factor_name}")
        
        # 数据预览
        print(f"\n📊 数据预览:")
        print(factor_data.head())
        
        # 检查数据质量
        total_values = factor_data.size
        nan_values = factor_data.isna().sum().sum()
        inf_values = np.isinf(factor_data.select_dtypes(include=[np.number])).sum().sum()
        valid_ratio = (total_values - nan_values - inf_values) / total_values
        
        print(f"\n📈 数据质量:")
        print(f"   总数据点: {total_values:,}")
        print(f"   NaN值: {nan_values:,}")
        print(f"   Inf值: {inf_values:,}")
        print(f"   有效数据比例: {valid_ratio:.2%}")
        
        return factor_data, factor_name
        
    except Exception as e:
        print(f"❌ 加载因子文件失败: {e}")
        raise

def run_factor_backtest(factor_path, rebalance_freq='1H', output_dir=None):
    """
    加载因子并运行完整的回测分析
    
    Parameters:
    -----------
    factor_path : str
        因子文件路径
    rebalance_freq : str
        调仓频率 ('1T', '5T', '30T', '1H', '4H', '1D')
    output_dir : str, optional
        输出目录，如果不提供则自动生成
    """
    # 1. 加载因子数据
    factor_data, factor_name = load_factor_from_pkl(factor_path)
    
    # 2. 设置输出目录
    if output_dir is None:
        output_dir = f'factor_backtest_{factor_name}_{rebalance_freq}'
    
    # 3. 初始化回测分析器
    print(f"\n🚀 初始化回测分析器...")
    analyzer = SingleFactorMinuteBacktest(
        data_dir='data_202410',
        factor_name=factor_name,
        output_dir=output_dir,
        rebalance_freq=rebalance_freq
    )
    
    # 4. 运行回测分析
    print(f"\n📊 开始回测分析...")
    try:
        result = analyzer.run_analysis_with_custom_factor(factor_data, factor_name)
        
        if result:
            print(f"\n🎉 回测分析完成!")
            print(f"📁 结果保存在: {output_dir}")
            return result
        else:
            print(f"\n❌ 回测分析失败")
            return None
            
    except Exception as e:
        print(f"\n❌ 回测分析出错: {e}")
        raise

def main():
    """主函数"""
    print("🎯 预处理因子回测分析系统")
    print("=" * 80)
    
    # 因子文件路径
    factor_path = "/Users/miaojiani/Desktop/Factor_base/all_factors_preprocessed/01_literature/price_volume/pv_002_PRICE_ACCELERATION_FACTOR_preprocessed.pkl"
    
    # 运行回测
    result = run_factor_backtest(
        factor_path=factor_path,
        rebalance_freq='1H',  # 您可以根据IC decay结果调整这个频率
        output_dir='price_impact_factor_backtest'
    )
    
    if result:
        # 输出关键指标
        ic_metrics = result['ic_metrics']
        layer_metrics = result['layer_metrics']
        
        print(f"\n📈 关键指标总结:")
        print(f"   IC Mean: {ic_metrics['ic_mean']:.4f}")
        print(f"   IC Win Rate: {ic_metrics['ic_win_rate']:.2%}")
        print(f"   Long-Short Return: {layer_metrics['gross_ls_return']:.2%}")
        print(f"   Long-Short Sharpe: {layer_metrics['gross_ls_sharpe']:.2f}")
        print(f"   调仓次数: {layer_metrics['num_rebalances']}")

if __name__ == "__main__":
    main() 