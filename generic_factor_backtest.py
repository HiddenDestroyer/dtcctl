#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用因子回测系统 - 直接接受因子值进行回测
Generic Factor Backtest System - Accepts pre-calculated factor values

特点:
- 不需要知道具体因子计算函数
- 直接接受因子值矩阵和收益率矩阵
- 支持多种调仓频率
- 包含完整的交易成本计算
- 生成专业的分析报告

使用方法:
1. 准备因子值矩阵 (DataFrame, index=时间, columns=股票)
2. 准备收益率矩阵 (DataFrame, index=时间, columns=股票)  
3. 调用run_backtest()进行回测

Author: AI Assistant
Date: 2025-01-03
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
from scipy import stats

warnings.filterwarnings('ignore')

# 设置专业绘图样式
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

class GenericFactorBacktest:
    """通用因子回测系统"""
    
    def __init__(self, factor_name='Custom_Factor', output_dir='backtest_results', 
                 rebalance_freq='1H', n_layers=10):
        """
        初始化回测系统
        
        Parameters:
        -----------
        factor_name : str
            因子名称
        output_dir : str
            结果输出目录
        rebalance_freq : str
            调仓频率 ('1T', '5T', '30T', '1H', '2H', '4H', '1D')
        n_layers : int
            分层数量
        """
        self.factor_name = factor_name
        self.output_dir = output_dir
        self.rebalance_freq = rebalance_freq
        self.n_layers = n_layers
        
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"🎯 通用因子回测系统")
        print(f"📊 因子名称: {factor_name}")
        print(f"🔄 调仓频率: {rebalance_freq}")
        print(f"📁 输出目录: {output_dir}")
        print(f"🔢 分层数量: {n_layers}")
        
        # 交易成本参数
        self.trading_costs = {
            'commission_rate': 0.0003,      # 佣金 0.03%
            'stamp_duty': 0.001,            # 印花税 0.1% (仅卖出)
            'transfer_fee': 0.00002,        # 过户费 0.002%
            'slippage_bps': 5,              # 滑点 5bp
        }
        
        # 颜色配置
        self.colors = {
            'primary': '#1f77b4', 'secondary': '#ff7f0e', 'success': '#2ca02c',
            'danger': '#d62728', 'warning': '#ff9800', 'info': '#17a2b8',
            'layers': ['#d62728', '#ff7f0e', '#ffbb78', '#2ca02c', '#98df8a', 
                      '#1f77b4', '#aec7e8', '#9467bd', '#c5b0d5', '#8c564b']
        }
    
    def run_backtest(self, factor_data, returns_data, show_charts=True):
        """
        运行完整的因子回测分析
        
        Parameters:
        -----------
        factor_data : pd.DataFrame
            因子值矩阵，index为时间戳，columns为股票代码
        returns_data : pd.DataFrame  
            收益率矩阵，index为时间戳，columns为股票代码
        show_charts : bool
            是否显示图表
            
        Returns:
        --------
        results : dict
            回测结果字典
        """
        print(f"\n🚀 开始 {self.factor_name} 因子回测分析...")
        print("=" * 80)
        
        # 1. 数据预处理和验证
        factor_data, returns_data = self._preprocess_data(factor_data, returns_data)
        
        # 2. IC分析
        ic_metrics = self._calculate_ic_metrics(factor_data, returns_data)
        
        # 3. 分层回测
        layer_results = self._run_layer_backtest(factor_data, returns_data)
        
        # 4. 综合结果
        results = {
            'factor_name': self.factor_name,
            'ic_metrics': ic_metrics,
            'layer_results': layer_results,
            'factor_data': factor_data,
            'returns_data': returns_data
        }
        
        # 5. 生成报告
        if show_charts:
            self._create_analysis_charts(results)
        
        self._print_summary(results)
        
        return results
    
    def _preprocess_data(self, factor_data, returns_data):
        """数据预处理"""
        print(f"📊 数据预处理...")
        
        # 对齐时间和股票
        factor_data, returns_data = factor_data.align(returns_data, axis=0, join='inner')
        common_stocks = factor_data.columns.intersection(returns_data.columns)
        factor_data = factor_data[common_stocks]
        returns_data = returns_data[common_stocks]
        
        # 移除无效数据
        factor_data = factor_data.replace([np.inf, -np.inf], np.nan)
        returns_data = returns_data.replace([np.inf, -np.inf], np.nan)
        
        print(f"   ✅ 数据对齐完成")
        print(f"   📅 时间范围: {factor_data.index.min()} 到 {factor_data.index.max()}")
        print(f"   🏢 股票数量: {len(common_stocks)}")
        print(f"   ⏰ 时间点数: {len(factor_data)}")
        
        return factor_data, returns_data
    
    def _calculate_ic_metrics(self, factor_data, returns_data):
        """计算IC指标"""
        print(f"📈 计算IC指标...")
        
        ic_series = []
        rank_ic_series = []
        
        for date in factor_data.index:
            factor_vals = factor_data.loc[date].dropna()
            return_vals = returns_data.loc[date].dropna()
            
            # 找到共同股票
            common_stocks = factor_vals.index.intersection(return_vals.index)
            if len(common_stocks) >= 10:
                f_vals = factor_vals[common_stocks]
                r_vals = return_vals[common_stocks]
                
                # 计算IC
                ic = f_vals.corr(r_vals)
                rank_ic = f_vals.corr(r_vals, method='spearman')
                
                if not np.isnan(ic):
                    ic_series.append(ic)
                    rank_ic_series.append(rank_ic)
        
        ic_series = pd.Series(ic_series)
        rank_ic_series = pd.Series(rank_ic_series)
        
        # IC统计指标
        ic_mean = ic_series.mean()
        ic_std = ic_series.std()
        icir = ic_mean / ic_std if ic_std > 0 else 0
        ic_win_rate = (ic_series > 0).mean()
        
        rank_ic_mean = rank_ic_series.mean()
        rank_ic_std = rank_ic_series.std()
        rank_icir = rank_ic_mean / rank_ic_std if rank_ic_std > 0 else 0
        
        # 显著性检验
        t_stat, p_value = stats.ttest_1samp(ic_series.dropna(), 0) if len(ic_series) > 1 else (0, 1)
        
        print(f"   ✅ IC计算完成")
        print(f"   📊 IC均值: {ic_mean:.4f}")
        print(f"   📊 ICIR: {icir:.3f}")
        print(f"   📊 IC胜率: {ic_win_rate:.2%}")
        
        return {
            'ic_series': ic_series,
            'rank_ic_series': rank_ic_series,
            'ic_mean': ic_mean,
            'ic_std': ic_std,
            'icir': icir,
            'ic_win_rate': ic_win_rate,
            'rank_ic_mean': rank_ic_mean,
            'rank_ic_std': rank_ic_std,
            'rank_icir': rank_icir,
            'ic_significance': p_value < 0.05,
            't_stat': t_stat,
            'p_value': p_value
        }
    
    def _run_layer_backtest(self, factor_data, returns_data):
        """运行分层回测"""
        print(f"🔄 运行分层回测 ({self.n_layers}层)...")
        
        # 确定调仓时点
        rebalance_times = factor_data.resample(self.rebalance_freq).last().dropna().index
        print(f"   📅 调仓次数: {len(rebalance_times)}")
        
        # 初始化结果
        layer_returns = {f'Layer{i+1}': [] for i in range(self.n_layers)}
        current_weights = {f'Layer{i+1}': 1.0/self.n_layers for i in range(self.n_layers)}
        
        rebalance_costs = []
        
        for i, date in enumerate(factor_data.index):
            factor_vals = factor_data.loc[date].dropna()
            return_vals = returns_data.loc[date].dropna()
            
            # 检查是否调仓日
            is_rebalance = date in rebalance_times or i == 0
            
            if is_rebalance and len(factor_vals) >= self.n_layers * 2:
                # 执行调仓
                common_stocks = factor_vals.index.intersection(return_vals.index)
                factor_ranks = factor_vals[common_stocks].rank(pct=True)
                
                # 计算新权重
                new_weights = {}
                for j in range(self.n_layers):
                    mask = (factor_ranks > j/self.n_layers) & (factor_ranks <= (j+1)/self.n_layers)
                    new_weights[f'Layer{j+1}'] = mask.sum() / len(common_stocks)
                
                # 计算换手率
                if i > 0:
                    turnover = sum(abs(new_weights[layer] - current_weights[layer]) for layer in new_weights) / 2
                    rebalance_costs.append((date, turnover))
                else:
                    rebalance_costs.append((date, 0.0))
                
                current_weights = new_weights.copy()
            
            # 计算分层收益
            if len(factor_vals) >= self.n_layers * 2:
                common_stocks = factor_vals.index.intersection(return_vals.index)
                if len(common_stocks) >= self.n_layers * 2:
                    factor_ranks = factor_vals[common_stocks].rank(pct=True)
                    
                    for j in range(self.n_layers):
                        mask = (factor_ranks > j/self.n_layers) & (factor_ranks <= (j+1)/self.n_layers)
                        layer_ret = return_vals[common_stocks][mask].mean() if mask.sum() > 0 else 0
                        layer_returns[f'Layer{j+1}'].append(layer_ret)
                else:
                    for j in range(self.n_layers):
                        layer_returns[f'Layer{j+1}'].append(0.0)
            else:
                for j in range(self.n_layers):
                    layer_returns[f'Layer{j+1}'].append(0.0)
        
        # 转换为DataFrame
        layer_df = pd.DataFrame(layer_returns, index=factor_data.index[:len(layer_returns['Layer1'])])
        
        # 计算交易成本
        total_turnover = sum([cost[1] for cost in rebalance_costs])
        freq_multiplier = self._get_freq_multiplier()
        annual_turnover = total_turnover * freq_multiplier / len(rebalance_times) if len(rebalance_times) > 0 else 0
        
        # 应用交易成本
        net_layer_returns = self._apply_trading_costs(layer_df, rebalance_costs)
        
        # 多空策略
        long_short_gross = layer_df[f'Layer{self.n_layers}'] - layer_df['Layer1']
        long_short_net = net_layer_returns[f'Layer{self.n_layers}'] - net_layer_returns['Layer1']
        
        # 累计收益
        cum_gross = (1 + layer_df).cumprod()
        cum_net = (1 + net_layer_returns).cumprod()
        cum_ls_gross = (1 + long_short_gross).cumprod()
        cum_ls_net = (1 + long_short_net).cumprod()
        
        # 计算性能指标
        performance_metrics = self._calculate_performance_metrics(
            layer_df, net_layer_returns, long_short_gross, long_short_net,
            cum_gross, cum_net, cum_ls_gross, cum_ls_net, annual_turnover
        )
        
        print(f"   ✅ 分层回测完成")
        print(f"   📈 多空毛收益: {performance_metrics['ls_gross_annual_return']:.2%}")
        print(f"   📈 多空净收益: {performance_metrics['ls_net_annual_return']:.2%}")
        print(f"   💰 成本影响: {performance_metrics['cost_impact']:.2%}")
        
        return {
            'layer_returns_gross': layer_df,
            'layer_returns_net': net_layer_returns,
            'cumulative_gross': cum_gross,
            'cumulative_net': cum_net,
            'long_short_gross': long_short_gross,
            'long_short_net': long_short_net,
            'cum_ls_gross': cum_ls_gross,
            'cum_ls_net': cum_ls_net,
            'performance_metrics': performance_metrics,
            'annual_turnover': annual_turnover,
            'num_rebalances': len([c for c in rebalance_costs if c[1] > 0])
        }
    
    def _apply_trading_costs(self, layer_returns, rebalance_costs):
        """应用交易成本"""
        net_returns = layer_returns.copy()
        
        for rebalance_date, turnover in rebalance_costs:
            if rebalance_date in net_returns.index and turnover > 0:
                # 计算交易成本
                cost = (
                    self.trading_costs['commission_rate'] +
                    self.trading_costs['stamp_duty'] / 2 +  # 仅卖出收取
                    self.trading_costs['transfer_fee'] +
                    self.trading_costs['slippage_bps'] / 10000 +
                    0.001 * np.sqrt(turnover)  # 市场冲击
                )
                
                # 在所有层应用成本
                net_returns.loc[rebalance_date] -= cost
        
        return net_returns
    
    def _get_freq_multiplier(self):
        """获取频率乘数"""
        freq_map = {
            '1T': 252 * 240, '5T': 252 * 48, '15T': 252 * 16, '30T': 252 * 8,
            '1H': 252 * 4, '2H': 252 * 2, '4H': 252, '1D': 252
        }
        return freq_map.get(self.rebalance_freq, 252 * 4)
    
    def _calculate_performance_metrics(self, gross_returns, net_returns, 
                                     ls_gross, ls_net, cum_gross, cum_net,
                                     cum_ls_gross, cum_ls_net, annual_turnover):
        """计算性能指标"""
        freq_multiplier = self._get_freq_multiplier()
        
        # 多空策略指标
        ls_gross_annual = ls_gross.mean() * freq_multiplier
        ls_net_annual = ls_net.mean() * freq_multiplier
        ls_gross_vol = ls_gross.std() * np.sqrt(freq_multiplier)
        ls_net_vol = ls_net.std() * np.sqrt(freq_multiplier)
        
        ls_gross_sharpe = ls_gross_annual / ls_gross_vol if ls_gross_vol > 0 else 0
        ls_net_sharpe = ls_net_annual / ls_net_vol if ls_net_vol > 0 else 0
        
        # 最大回撤
        ls_gross_dd = self._calculate_max_drawdown(cum_ls_gross)
        ls_net_dd = self._calculate_max_drawdown(cum_ls_net)
        
        return {
            'ls_gross_annual_return': ls_gross_annual,
            'ls_net_annual_return': ls_net_annual,
            'ls_gross_sharpe': ls_gross_sharpe,
            'ls_net_sharpe': ls_net_sharpe,
            'ls_gross_max_drawdown': ls_gross_dd,
            'ls_net_max_drawdown': ls_net_dd,
            'cost_impact': ls_gross_annual - ls_net_annual,
            'annual_turnover': annual_turnover
        }
    
    def _calculate_max_drawdown(self, cumulative_returns):
        """计算最大回撤"""
        if len(cumulative_returns) == 0:
            return 0
        peak = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - peak) / peak
        return drawdown.min()
    
    def _create_analysis_charts(self, results):
        """创建分析图表"""
        print(f"🎨 生成分析图表...")
        
        ic_metrics = results['ic_metrics']
        layer_results = results['layer_results']
        
        # 创建综合图表
        fig = plt.figure(figsize=(20, 12))
        fig.suptitle(f'{self.factor_name} 因子回测分析报告', fontsize=20, fontweight='bold')
        
        # 1. IC时间序列
        ax1 = plt.subplot(2, 4, 1)
        if len(ic_metrics['ic_series']) > 0:
            ax1.plot(ic_metrics['ic_series'], color=self.colors['primary'], linewidth=1.5)
            ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax1.axhline(y=ic_metrics['ic_mean'], color=self.colors['danger'], 
                       label=f'Mean: {ic_metrics["ic_mean"]:.4f}')
        ax1.set_title('IC时间序列', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. IC分布
        ax2 = plt.subplot(2, 4, 2)
        if len(ic_metrics['ic_series']) > 0:
            ax2.hist(ic_metrics['ic_series'], bins=30, color=self.colors['info'], alpha=0.7)
            ax2.axvline(x=ic_metrics['ic_mean'], color=self.colors['danger'], 
                       linewidth=2, label=f'Mean: {ic_metrics["ic_mean"]:.4f}')
        ax2.set_title('IC分布', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 分层累计收益
        ax3 = plt.subplot(2, 4, 3)
        cum_returns = layer_results['cumulative_net']
        for i, layer in enumerate(cum_returns.columns):
            color_idx = i % len(self.colors['layers'])
            ax3.plot(cum_returns[layer], color=self.colors['layers'][color_idx], 
                    linewidth=1.5, label=layer, alpha=0.8)
        ax3.set_title('分层累计收益', fontweight='bold')
        ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax3.grid(True, alpha=0.3)
        
        # 4. 多空策略
        ax4 = plt.subplot(2, 4, 4)
        ax4.plot(layer_results['cum_ls_gross'], color=self.colors['primary'], 
                linewidth=2, label='毛收益', alpha=0.8)
        ax4.plot(layer_results['cum_ls_net'], color=self.colors['danger'], 
                linewidth=2, label='净收益', alpha=0.8)
        ax4.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
        ax4.set_title('多空策略累计收益', fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. IC指标概览
        ax5 = plt.subplot(2, 4, 5)
        metrics = ['IC胜率', 'RankIC胜率', '显著性']
        values = [ic_metrics['ic_win_rate'], 
                 (ic_metrics['rank_ic_series'] > 0).mean() if len(ic_metrics['rank_ic_series']) > 0 else 0.5,
                 int(ic_metrics['ic_significance'])]
        colors = [self.colors['success'] if v > 0.5 else self.colors['warning'] for v in values]
        ax5.bar(metrics, values, color=colors, alpha=0.8)
        ax5.set_title('IC指标概览', fontweight='bold')
        ax5.set_ylim(0, 1.1)
        ax5.grid(True, alpha=0.3)
        
        # 6. 分层平均收益
        ax6 = plt.subplot(2, 4, 6)
        layer_means = layer_results['layer_returns_net'].mean()
        x = np.arange(len(layer_means))
        bars = ax6.bar(x, layer_means, color=self.colors['layers'][:len(layer_means)], alpha=0.8)
        ax6.set_title('分层平均收益', fontweight='bold')
        ax6.set_xlabel('分层')
        ax6.set_ylabel('平均收益')
        ax6.set_xticks(x)
        ax6.set_xticklabels([f'L{i+1}' for i in range(len(layer_means))], rotation=45)
        ax6.grid(True, alpha=0.3)
        
        # 7. 多空收益分布
        ax7 = plt.subplot(2, 4, 7)
        ls_returns = layer_results['long_short_net']
        if len(ls_returns) > 0:
            ax7.hist(ls_returns, bins=30, color=self.colors['warning'], alpha=0.7)
            ax7.axvline(x=ls_returns.mean(), color=self.colors['danger'], 
                       linewidth=2, label=f'Mean: {ls_returns.mean():.4f}')
        ax7.set_title('多空收益分布', fontweight='bold')
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        
        # 8. 性能总结
        ax8 = plt.subplot(2, 4, 8)
        ax8.axis('off')
        
        perf = layer_results['performance_metrics']
        summary_text = f"""性能总结:

多空策略:
• 毛收益率: {perf['ls_gross_annual_return']:.2%}
• 净收益率: {perf['ls_net_annual_return']:.2%}
• 成本影响: {perf['cost_impact']:.2%}
• 毛夏普: {perf['ls_gross_sharpe']:.2f}
• 净夏普: {perf['ls_net_sharpe']:.2f}
• 最大回撤: {perf['ls_net_max_drawdown']:.2%}

IC指标:
• IC均值: {ic_metrics['ic_mean']:.4f}
• ICIR: {ic_metrics['icir']:.3f}
• IC胜率: {ic_metrics['ic_win_rate']:.2%}

交易信息:
• 调仓频率: {self.rebalance_freq}
• 年化换手: {perf['annual_turnover']:.1f}%
• 调仓次数: {layer_results['num_rebalances']}"""
        
        ax8.text(0.05, 0.95, summary_text, transform=ax8.transAxes, fontsize=9,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray', alpha=0.5))
        
        plt.tight_layout()
        
        # 保存图表
        chart_path = os.path.join(self.output_dir, f'{self.factor_name}_analysis.png')
        plt.savefig(chart_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✅ 图表已保存: {chart_path}")
        
        plt.show()
        
        return chart_path
    
    def _print_summary(self, results):
        """打印结果摘要"""
        print("\n" + "=" * 80)
        print(f"📊 {self.factor_name} 因子回测分析完成!")
        print("=" * 80)
        
        ic_metrics = results['ic_metrics']
        layer_results = results['layer_results']
        perf = layer_results['performance_metrics']
        
        print(f"IC分析:")
        print(f"  📈 IC均值: {ic_metrics['ic_mean']:.4f}")
        print(f"  📈 ICIR: {ic_metrics['icir']:.3f}")
        print(f"  📈 IC胜率: {ic_metrics['ic_win_rate']:.2%}")
        print(f"  📈 显著性: {'显著' if ic_metrics['ic_significance'] else '不显著'}")
        
        print(f"\n多空策略:")
        print(f"  💰 毛收益率: {perf['ls_gross_annual_return']:.2%}")
        print(f"  💰 净收益率: {perf['ls_net_annual_return']:.2%}")
        print(f"  💰 成本影响: {perf['cost_impact']:.2%}")
        print(f"  📊 毛夏普比: {perf['ls_gross_sharpe']:.2f}")
        print(f"  📊 净夏普比: {perf['ls_net_sharpe']:.2f}")
        print(f"  📉 最大回撤: {perf['ls_net_max_drawdown']:.2%}")
        
        print(f"\n交易信息:")
        print(f"  🔄 调仓频率: {self.rebalance_freq}")
        print(f"  🔄 年化换手率: {perf['annual_turnover']:.1f}%")
        print(f"  🔄 调仓次数: {layer_results['num_rebalances']}")
        
        print("=" * 80)


def create_example_data():
    """创建示例数据用于测试"""
    print("🔧 创建示例数据...")
    
    # 创建时间索引 (10天的分钟数据)
    import pandas as pd
    from datetime import datetime, timedelta
    
    start_date = datetime(2024, 10, 1, 9, 30)  # 9:30 AM
    end_date = datetime(2024, 10, 10, 15, 0)   # 3:00 PM
    
    # 创建交易时间索引
    time_index = []
    current_date = start_date.date()
    
    while current_date <= end_date.date():
        # 每天9:30-15:00的分钟数据
        day_start = datetime.combine(current_date, datetime.min.time()) + timedelta(hours=9, minutes=30)
        day_end = datetime.combine(current_date, datetime.min.time()) + timedelta(hours=15)
        
        current_time = day_start
        while current_time <= day_end:
            time_index.append(current_time)
            current_time += timedelta(minutes=1)
        
        current_date += timedelta(days=1)
    
    # 创建股票代码
    stocks = [f'00000{i+1}.SZ' for i in range(50)]  # 50只股票
    
    # 创建因子数据 (趋势因子)
    np.random.seed(42)
    factor_data = pd.DataFrame(index=time_index, columns=stocks)
    
    for stock in stocks:
        # 生成带趋势的因子值
        base_factor = np.random.randn(len(time_index)) * 0.5
        trend = np.linspace(-0.2, 0.2, len(time_index))
        factor_data[stock] = base_factor + trend + np.random.randn(len(time_index)) * 0.1
    
    # 创建收益率数据 (与因子相关)
    returns_data = pd.DataFrame(index=time_index, columns=stocks)
    
    for i, stock in enumerate(stocks):
        # 基础收益率
        base_returns = np.random.randn(len(time_index)) * 0.002  # 0.2%波动率
        
        # 与因子的相关性 (不同股票有不同相关性)
        correlation = 0.1 + (i % 10) * 0.05  # 0.1到0.6的相关性
        factor_effect = factor_data[stock] * correlation * 0.001
        
        returns_data[stock] = base_returns + factor_effect
    
    # 添加一些缺失值模拟现实情况
    missing_mask = np.random.random(factor_data.shape) < 0.05  # 5%缺失率
    factor_data[missing_mask] = np.nan
    returns_data[missing_mask] = np.nan
    
    print(f"✅ 示例数据创建完成")
    print(f"   时间范围: {factor_data.index.min()} 到 {factor_data.index.max()}")
    print(f"   股票数量: {len(stocks)}")
    print(f"   数据点数: {len(time_index)}")
    
    return factor_data, returns_data


# 使用示例
if __name__ == "__main__":
    print("🎯 通用因子回测系统示例")
    print("=" * 50)
    
    # 1. 创建示例数据
    factor_data, returns_data = create_example_data()
    
    # 2. 初始化回测系统
    backtest = GenericFactorBacktest(
        factor_name='示例趋势因子',
        output_dir='example_backtest_results',
        rebalance_freq='1H',
        n_layers=5
    )
    
    # 3. 运行回测
    results = backtest.run_backtest(factor_data, returns_data)
    
    print("\n✅ 示例运行完成!")
    print("💡 使用说明:")
    print("   1. 准备因子值矩阵和收益率矩阵")
    print("   2. 创建 GenericFactorBacktest 对象")
    print("   3. 调用 run_backtest() 方法")
    print("   4. 查看生成的图表和性能指标") 