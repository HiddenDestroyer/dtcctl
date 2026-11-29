#!/usr/bin/env python3
# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""
通用因子回测示例 - 展示如何使用 GenericFactorBacktest 类
演示直接输入因子值进行回测分析

Author: AI Assistant
Date: 2025-01-03
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from single_factor_minute_backtest import GenericFactorBacktest

def create_sample_factor_data():
    """创建示例因子数据用于演示"""
    print("🎯 创建示例因子数据...")
    
    # 创建时间序列 (模拟1天的分钟级数据)
    start_time = pd.Timestamp('2024-10-15 09:30:00')
    end_time = pd.Timestamp('2024-10-15 15:00:00')
    timestamps = pd.date_range(start=start_time, end=end_time, freq='1T')
    
    # 创建股票代码 (100只股票)
    stocks = [f'SH{600000+i:06d}' for i in range(100)]
    
    # 生成因子值数据
    np.random.seed(42)  # 保证结果可重现
    
    factor_values = []
    returns_values = []
    
    for i, timestamp in enumerate(timestamps):
        # 生成因子值 (正常分布，添加一些趋势)
        factor_row = np.random.normal(0, 1, len(stocks))
        # 添加一些股票特定的趋势
        stock_trends = np.sin(np.arange(len(stocks)) * 0.1) * 0.5
        factor_row += stock_trends
        
        # 生成收益率 (与因子值有一定相关性)
        correlation = 0.15  # 设定IC约为0.15
        returns_row = correlation * factor_row + np.random.normal(0, 0.02, len(stocks))
        
        factor_values.append(factor_row)
        returns_values.append(returns_row)
    
    # 创建DataFrame
    factor_data = pd.DataFrame(factor_values, index=timestamps, columns=stocks)
    returns_data = pd.DataFrame(returns_values, index=timestamps, columns=stocks)
    
    print(f"✅ 示例数据创建完成:")
    print(f"   时间范围: {factor_data.index.min()} 到 {factor_data.index.max()}")
    print(f"   股票数量: {len(stocks)}")
    print(f"   时间点数: {len(timestamps)}")
    print(f"   预期IC: ~{correlation:.2f}")
    
    return factor_data, returns_data

def create_realistic_factor_data():
    """创建更真实的多日因子数据"""
    print("🎯 创建多日真实因子数据...")
    
    # 创建3天的交易数据
    dates = [
        pd.Timestamp('2024-10-15'),
        pd.Timestamp('2024-10-16'),
        pd.Timestamp('2024-10-17')
    ]
    
    all_timestamps = []
    for date in dates:
        # 每天交易时间：9:30-11:30, 13:00-15:00
        morning = pd.date_range(
            start=date.replace(hour=9, minute=30),
            end=date.replace(hour=11, minute=30),
            freq='1T'
        )
        afternoon = pd.date_range(
            start=date.replace(hour=13, minute=0),
            end=date.replace(hour=15, minute=0),
            freq='1T'
        )
        all_timestamps.extend(morning)
        all_timestamps.extend(afternoon)
    
    # 股票池
    stocks = [f'SH{600000+i:06d}' for i in range(500)]
    
    # 生成因子和收益数据
    np.random.seed(123)
    
    factor_values = []
    returns_values = []
    
    for i, timestamp in enumerate(all_timestamps):
        # 更复杂的因子生成逻辑
        
        # 基础因子值
        base_factor = np.random.normal(0, 1, len(stocks))
        
        # 添加行业效应 (假设每50只股票为一个行业)
        industry_effects = np.repeat(np.random.normal(0, 0.5, len(stocks)//50 + 1), 50)[:len(stocks)]
        
        # 添加市值效应
        size_effect = np.random.normal(0, 0.3, len(stocks))
        
        # 添加时间趋势
        time_trend = 0.1 * np.sin(i * 0.01) * np.ones(len(stocks))
        
        # 组合因子
        factor_row = base_factor + industry_effects + size_effect + time_trend
        
        # 生成收益率 (与因子有相关性，但添加噪声)
        factor_ic = 0.12  # 目标IC
        noise_ratio = 0.85  # 噪声比例
        
        signal_returns = factor_ic * (factor_row - factor_row.mean()) / factor_row.std()
        noise_returns = noise_ratio * np.random.normal(0, 0.015, len(stocks))
        
        returns_row = signal_returns + noise_returns
        
        factor_values.append(factor_row)
        returns_values.append(returns_row)
    
    # 创建DataFrame
    factor_data = pd.DataFrame(factor_values, index=all_timestamps, columns=stocks)
    returns_data = pd.DataFrame(returns_values, index=all_timestamps, columns=stocks)
    
    print(f"✅ 多日数据创建完成:")
    print(f"   时间范围: {factor_data.index.min()} 到 {factor_data.index.max()}")
    print(f"   股票数量: {len(stocks)}")
    print(f"   时间点数: {len(all_timestamps)}")
    print(f"   预期IC: ~{factor_ic:.2f}")
    
    return factor_data, returns_data

def demo_basic_usage():
    """演示基本用法"""
    print("\n" + "="*80)
    print("📊 示例1: 基本用法 - 提供因子值和收益率")
    print("="*80)
    
    # 创建示例数据
    factor_data, returns_data = create_sample_factor_data()
    
    # 初始化回测系统
    backtest = GenericFactorBacktest(
        factor_name='示例因子',
        output_dir='generic_backtest_basic',
        rebalance_freq='30T'  # 30分钟调仓
    )
    
    # 运行回测
    results = backtest.run_backtest(
        factor_data=factor_data,
        returns_data=returns_data,
        show_charts=True
    )
    
    print(f"\n📊 回测结果概览:")
    print(f"   IC均值: {results['ic_metrics']['ic_mean']:.4f}")
    print(f"   多空年化收益: {results['layer_results']['performance_metrics']['ls_net_annual_return']:.2%}")
    print(f"   夏普比率: {results['layer_results']['performance_metrics']['ls_net_sharpe']:.2f}")

def demo_only_factor_data():
    """演示只提供因子数据，从数据目录计算收益率"""
    print("\n" + "="*80)
    print("📊 示例2: 只提供因子数据 - 从数据目录计算收益率")
    print("="*80)
    
    # 创建多日因子数据
    factor_data, _ = create_realistic_factor_data()
    
    # 初始化回测系统
    backtest = GenericFactorBacktest(
        factor_name='动量因子',
        output_dir='generic_backtest_momentum',
        rebalance_freq='1H'  # 1小时调仓
    )
    
    try:
        # 运行回测 (只提供因子数据，从真实数据目录计算收益率)
        results = backtest.run_backtest(
            factor_data=factor_data,
            data_dir='data_202410',  # 使用真实数据目录
            days_limit=3,
            show_charts=True
        )
        
        print(f"\n📊 动量因子回测结果:")
        print(f"   IC均值: {results['ic_metrics']['ic_mean']:.4f}")
        print(f"   ICIR: {results['ic_metrics']['icir']:.3f}")
        print(f"   多空净收益: {results['layer_results']['performance_metrics']['ls_net_annual_return']:.2%}")
        
    except Exception as e:
        print(f"⚠️ 数据目录不存在或无法访问: {e}")
        print("💡 请确保'data_202410'目录存在并包含市场数据")

def demo_advanced_factor():
    """演示高级因子: 反转因子"""
    print("\n" + "="*80)
    print("📊 示例3: 高级因子 - 反转因子 (负IC)")
    print("="*80)
    
    # 创建反转因子数据 (负相关)
    factor_data, _ = create_realistic_factor_data()
    
    # 创建反转收益率 (与因子负相关)
    np.random.seed(456)
    returns_values = []
    
    for i, (timestamp, factor_row) in enumerate(factor_data.iterrows()):
        # 负相关的收益率
        factor_ic = -0.08  # 负IC
        signal_returns = factor_ic * (factor_row - factor_row.mean()) / factor_row.std()
        noise_returns = 0.9 * np.random.normal(0, 0.012, len(factor_row))
        returns_row = signal_returns + noise_returns
        returns_values.append(returns_row)
    
    returns_data = pd.DataFrame(returns_values, index=factor_data.index, columns=factor_data.columns)
    
    # 初始化回测系统
    backtest = GenericFactorBacktest(
        factor_name='反转因子',
        output_dir='generic_backtest_reversal',
        rebalance_freq='2H'  # 2小时调仓
    )
    
    # 运行回测
    results = backtest.run_backtest(
        factor_data=factor_data,
        returns_data=returns_data,
        show_charts=True
    )
    
    print(f"\n📊 反转因子回测结果:")
    print(f"   IC均值: {results['ic_metrics']['ic_mean']:.4f} (负值表示反转效应)")
    print(f"   IC胜率: {results['ic_metrics']['ic_win_rate']:.2%}")
    print(f"   多空收益: {results['layer_results']['performance_metrics']['ls_net_annual_return']:.2%}")
    print(f"   最大回撤: {results['layer_results']['performance_metrics']['ls_net_max_drawdown']:.2%}")

def demo_comparison_study():
    """演示因子对比研究"""
    print("\n" + "="*80)
    print("📊 示例4: 因子对比研究 - 多个因子性能对比")
    print("="*80)
    
    # 创建基础数据
    factor_data, _ = create_realistic_factor_data()
    
    # 创建不同强度的因子
    factors_config = [
        {'name': '强因子', 'ic': 0.20, 'freq': '1H'},
        {'name': '中等因子', 'ic': 0.10, 'freq': '1H'},
        {'name': '弱因子', 'ic': 0.05, 'freq': '1H'},
    ]
    
    results_summary = []
    
    for config in factors_config:
        print(f"\n🔍 测试 {config['name']} (目标IC: {config['ic']:.2f})...")
        
        # 生成对应强度的收益率
        np.random.seed(789)
        returns_values = []
        
        for i, (timestamp, factor_row) in enumerate(factor_data.iterrows()):
            signal_returns = config['ic'] * (factor_row - factor_row.mean()) / factor_row.std()
            noise_returns = 0.8 * np.random.normal(0, 0.015, len(factor_row))
            returns_row = signal_returns + noise_returns
            returns_values.append(returns_row)
        
        returns_data = pd.DataFrame(returns_values, index=factor_data.index, columns=factor_data.columns)
        
        # 运行回测
        backtest = GenericFactorBacktest(
            factor_name=config['name'],
            output_dir=f'generic_backtest_{config["name"].lower()}',
            rebalance_freq=config['freq']
        )
        
        results = backtest.run_backtest(
            factor_data=factor_data,
            returns_data=returns_data,
            show_charts=False  # 对比研究时不显示图表
        )
        
        # 收集结果
        results_summary.append({
            'factor_name': config['name'],
            'target_ic': config['ic'],
            'actual_ic': results['ic_metrics']['ic_mean'],
            'icir': results['ic_metrics']['icir'],
            'ic_win_rate': results['ic_metrics']['ic_win_rate'],
            'annual_return': results['layer_results']['performance_metrics']['ls_net_annual_return'],
            'sharpe_ratio': results['layer_results']['performance_metrics']['ls_net_sharpe'],
            'max_drawdown': results['layer_results']['performance_metrics']['ls_net_max_drawdown'],
            'turnover': results['layer_results']['performance_metrics']['annual_turnover']
        })
    
    # 输出对比表格
    print("\n" + "="*120)
    print("📊 因子性能对比表")
    print("="*120)
    print(f"{'因子名称':<10} {'目标IC':<8} {'实际IC':<10} {'ICIR':<8} {'IC胜率':<10} {'年化收益':<12} {'夏普比':<8} {'最大回撤':<10} {'换手率':<10}")
    print("-"*120)
    
    for result in results_summary:
        print(f"{result['factor_name']:<10} "
              f"{result['target_ic']:<8.2f} "
              f"{result['actual_ic']:<10.4f} "
              f"{result['icir']:<8.3f} "
              f"{result['ic_win_rate']:<10.2%} "
              f"{result['annual_return']:<12.2%} "
              f"{result['sharpe_ratio']:<8.2f} "
              f"{result['max_drawdown']:<10.2%} "
              f"{result['turnover']:<10.1f}%")
    
    print("="*120)
    
    # 找出最佳因子
    best_factor = max(results_summary, key=lambda x: x['sharpe_ratio'])
    print(f"\n🏆 综合表现最佳因子: {best_factor['factor_name']}")
    print(f"   夏普比率: {best_factor['sharpe_ratio']:.2f}")
    print(f"   年化收益: {best_factor['annual_return']:.2%}")

if __name__ == "__main__":
    print("🎯 通用因子回测系统演示")
    print("📊 GenericFactorBacktest 类使用示例")
    print("🔧 可以直接输入预计算的因子值进行回测分析")
    print("="*80)
    
    try:
        # 示例1: 基本用法
        demo_basic_usage()
        
        # 示例2: 只提供因子数据
        demo_only_factor_data()
        
        # 示例3: 反转因子
        demo_advanced_factor()
        
        # 示例4: 因子对比研究
        demo_comparison_study()
        
        print("\n" + "="*80)
        print("✅ 所有演示完成!")
        print("💡 现在您可以使用 GenericFactorBacktest 类分析您自己的因子了")
        print("="*80)
        
    except Exception as e:
        print(f"❌ 演示过程中出错: {e}")
        import traceback
        traceback.print_exc() 