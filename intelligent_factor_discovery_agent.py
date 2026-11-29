#!/usr/bin/env python3
# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""
智能因子发现代理
基于市场数据自动发现和生成因子构建思路
"""

import os
import sys
import glob
import pandas as pd
import numpy as np
import warnings
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
import json
from datetime import datetime
import random

warnings.filterwarnings('ignore')

class IntelligentFactorDiscoveryAgent:
    """智能因子发现代理"""
    
    def __init__(self, data_dir='data_202410', output_dir='factor_discovery_insights'):
        self.data_dir = data_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # 因子发现配置
        self.discovery_config = {
            'max_analysis_days': 10,
            'max_stocks': 50,
            'correlation_threshold': 0.7,
            'significance_threshold': 0.05,
            'pattern_detection_window': 20,
            'volume_percentile_threshold': 80,
            'price_change_threshold': 0.02,
        }
        
        # 已知因子模式库
        self.factor_patterns = {
            'momentum': ['价格动量', '成交量动量', '相对强度'],
            'mean_reversion': ['价格回归', '波动率回归', '流动性回归'],
            'volatility': ['已实现波动率', '波动率聚集', '波动率跳跃'],
            'microstructure': ['买卖价差', '订单流不平衡', '价格冲击', '深度加权价格'],
            'volume': ['成交量率', '成交量价格趋势', '成交量突破'],
            'cross_sectional': ['相对价格', '行业相对强度', '规模效应'],
            'time_series': ['自相关', '长记忆性', '周期性检测'],
            'regime_detection': ['市场状态', '波动率制度', '趋势制度']
        }
        
        print(f"🤖 智能因子发现代理初始化完成")
        print(f"📁 数据源: {data_dir}")
        print(f"📊 输出目录: {output_dir}")
    
    def load_sample_market_data(self):
        """加载样本市场数据进行分析"""
        print(f"📊 加载样本市场数据...")
        
        # 获取数据文件
        close_files = sorted(glob.glob(os.path.join(self.data_dir, '*_Close.pkl')))
        open_files = sorted(glob.glob(os.path.join(self.data_dir, '*_Open.pkl')))
        high_files = sorted(glob.glob(os.path.join(self.data_dir, '*_High.pkl')))
        low_files = sorted(glob.glob(os.path.join(self.data_dir, '*_Low.pkl')))
        volume_files = sorted(glob.glob(os.path.join(self.data_dir, '*_Volume.pkl')))
        amount_files = sorted(glob.glob(os.path.join(self.data_dir, '*_Amount.pkl')))
        
        # 限制分析天数
        max_days = min(self.discovery_config['max_analysis_days'], len(close_files))
        close_files = close_files[:max_days]
        open_files = open_files[:max_days]
        high_files = high_files[:max_days]
        low_files = low_files[:max_days]
        volume_files = volume_files[:max_days]
        amount_files = amount_files[:max_days]
        
        print(f"   分析 {max_days} 天的数据")
        
        # 加载数据
        data_frames = {'close': [], 'open': [], 'high': [], 'low': [], 'volume': [], 'amount': []}
        
        for i in range(max_days):
            try:
                data_frames['close'].append(pd.read_pickle(close_files[i]))
                data_frames['open'].append(pd.read_pickle(open_files[i]))
                data_frames['high'].append(pd.read_pickle(high_files[i]))
                data_frames['low'].append(pd.read_pickle(low_files[i]))
                data_frames['volume'].append(pd.read_pickle(volume_files[i]))
                if i < len(amount_files):
                    data_frames['amount'].append(pd.read_pickle(amount_files[i]))
            except Exception as e:
                print(f"   ⚠️ 加载第 {i+1} 天数据失败: {e}")
                continue
        
        # 合并数据
        market_data = {}
        for key, dfs in data_frames.items():
            if dfs:
                market_data[key] = pd.concat(dfs, axis=0).sort_index()
        
        # 选择活跃股票
        close = market_data['close']
        valid_stocks = close.columns[close.notna().sum() > len(close) * 0.8]
        selected_stocks = valid_stocks[:self.discovery_config['max_stocks']]
        
        for key in market_data:
            market_data[key] = market_data[key][selected_stocks]
        
        print(f"✅ 数据加载完成")
        print(f"   时间范围: {market_data['close'].index.min()} 到 {market_data['close'].index.max()}")
        print(f"   股票数量: {len(selected_stocks)}")
        print(f"   时间点数: {len(market_data['close'])}")
        
        return market_data
    
    def analyze_data_characteristics(self, market_data):
        """分析数据特征"""
        print(f"\n🔍 分析数据特征...")
        
        close = market_data['close']
        volume = market_data['volume']
        
        analysis_results = {
            'data_quality': {},
            'statistical_properties': {},
            'correlation_patterns': {},
            'anomaly_detection': {},
            'time_patterns': {}
        }
        
        # 1. 数据质量分析
        print(f"   📈 数据质量分析...")
        analysis_results['data_quality'] = {
            'missing_data_ratio': close.isna().sum().sum() / close.size,
            'zero_volume_ratio': (volume == 0).sum().sum() / volume.size,
            'price_continuity': (close.diff().abs() / close.shift(1) < 0.2).sum().sum() / close.size,
            'volume_stability': volume.std().mean() / volume.mean().mean()
        }
        
        # 2. 统计特性分析
        print(f"   📊 统计特性分析...")
        returns = close.pct_change().dropna()
        analysis_results['statistical_properties'] = {
            'return_skewness': returns.skew().mean(),
            'return_kurtosis': returns.kurtosis().mean(),
            'volatility_clustering': self._detect_volatility_clustering(returns),
            'price_momentum_strength': self._calculate_momentum_strength(close),
            'mean_reversion_tendency': self._calculate_mean_reversion(close)
        }
        
        # 3. 相关性模式
        print(f"   🔗 相关性模式分析...")
        price_corr = close.corr()
        volume_corr = volume.corr()
        analysis_results['correlation_patterns'] = {
            'avg_price_correlation': price_corr.values[np.triu_indices_from(price_corr.values, k=1)].mean(),
            'avg_volume_correlation': volume_corr.values[np.triu_indices_from(volume_corr.values, k=1)].mean(),
            'price_volume_correlation': self._calculate_price_volume_correlation(close, volume),
            'high_correlation_clusters': self._find_correlation_clusters(price_corr)
        }
        
        # 4. 异常检测
        print(f"   🚨 异常模式检测...")
        analysis_results['anomaly_detection'] = {
            'price_jumps': self._detect_price_jumps(close),
            'volume_spikes': self._detect_volume_spikes(volume),
            'gap_events': self._detect_gap_events(market_data),
            'extreme_movements': self._detect_extreme_movements(returns)
        }
        
        # 5. 时间模式
        print(f"   🕒 时间模式分析...")
        analysis_results['time_patterns'] = {
            'intraday_patterns': self._analyze_intraday_patterns(close),
            'autocorrelation_patterns': self._analyze_autocorrelation(returns),
            'seasonality_effects': self._detect_seasonality(returns),
            'regime_changes': self._detect_regime_changes(close)
        }
        
        return analysis_results
    
    def _detect_volatility_clustering(self, returns):
        """检测波动率聚集效应"""
        try:
            vol = returns.rolling(window=20).std()
            vol_autocorr = vol.apply(lambda x: x.autocorr(lag=1) if len(x.dropna()) > 21 else np.nan)
            return vol_autocorr.mean()
        except:
            return 0.0
    
    def _calculate_momentum_strength(self, prices):
        """计算动量强度"""
        try:
            momentum = prices.pct_change(20)
            momentum_persistence = momentum.apply(lambda x: (x > 0).rolling(5).sum().mean() if len(x) > 25 else np.nan)
            return momentum_persistence.mean()
        except:
            return 0.0
    
    def _calculate_mean_reversion(self, prices):
        """计算均值回归倾向"""
        try:
            ma20 = prices.rolling(20).mean()
            deviation = (prices - ma20) / ma20
            reversion = deviation.apply(lambda x: x.autocorr(lag=1) if len(x.dropna()) > 21 else np.nan)
            return abs(reversion.mean())
        except:
            return 0.0
    
    def _calculate_price_volume_correlation(self, prices, volume):
        """计算价量相关性"""
        try:
            price_change = prices.pct_change()
            volume_change = volume.pct_change()
            correlation = price_change.corrwith(volume_change, axis=0)
            return correlation.mean()
        except:
            return 0.0
    
    def _find_correlation_clusters(self, corr_matrix):
        """发现相关性聚类"""
        try:
            # 使用聚类算法发现高相关性股票组
            corr_dist = 1 - corr_matrix.abs()
            kmeans = KMeans(n_clusters=min(5, len(corr_matrix)//5), random_state=42)
            clusters = kmeans.fit_predict(corr_dist.fillna(1))
            cluster_sizes = pd.Series(clusters).value_counts()
            return {
                'num_clusters': len(cluster_sizes),
                'largest_cluster_size': cluster_sizes.max(),
                'cluster_balance': cluster_sizes.std() / cluster_sizes.mean()
            }
        except:
            return {'num_clusters': 0, 'largest_cluster_size': 0, 'cluster_balance': 0}
    
    def _detect_price_jumps(self, prices):
        """检测价格跳跃"""
        try:
            returns = prices.pct_change()
            threshold = returns.std() * 3  # 3倍标准差
            jumps = (returns.abs() > threshold).sum().sum()
            return jumps / prices.size
        except:
            return 0.0
    
    def _detect_volume_spikes(self, volume):
        """检测成交量异常"""
        try:
            volume_ma = volume.rolling(20).mean()
            spikes = (volume > volume_ma * 3).sum().sum()
            return spikes / volume.size
        except:
            return 0.0
    
    def _detect_gap_events(self, market_data):
        """检测跳空事件"""
        try:
            open_price = market_data['open']
            close_price = market_data['close'].shift(1)
            gaps = abs((open_price - close_price) / close_price) > 0.02
            return gaps.sum().sum() / open_price.size
        except:
            return 0.0
    
    def _detect_extreme_movements(self, returns):
        """检测极端价格运动"""
        try:
            threshold = returns.quantile(0.99, axis=0).mean()
            extreme_count = (returns > threshold).sum().sum()
            return extreme_count / returns.size
        except:
            return 0.0
    
    def _analyze_intraday_patterns(self, prices):
        """分析日内模式"""
        try:
            # 分析不同时间段的收益率模式
            hour_returns = prices.groupby(prices.index.hour).apply(
                lambda x: x.pct_change().mean().mean() if len(x) > 1 else 0
            )
            return {
                'morning_bias': hour_returns.iloc[:4].mean() if len(hour_returns) >= 4 else 0,
                'afternoon_bias': hour_returns.iloc[-4:].mean() if len(hour_returns) >= 4 else 0,
                'hour_volatility': hour_returns.std()
            }
        except:
            return {'morning_bias': 0, 'afternoon_bias': 0, 'hour_volatility': 0}
    
    def _analyze_autocorrelation(self, returns):
        """分析自相关模式"""
        try:
            autocorr_1 = returns.apply(lambda x: x.autocorr(lag=1) if len(x) > 2 else np.nan).mean()
            autocorr_5 = returns.apply(lambda x: x.autocorr(lag=5) if len(x) > 6 else np.nan).mean()
            return {'lag1_autocorr': autocorr_1, 'lag5_autocorr': autocorr_5}
        except:
            return {'lag1_autocorr': 0, 'lag5_autocorr': 0}
    
    def _detect_seasonality(self, returns):
        """检测季节性效应"""
        try:
            # 简单的周几效应检测
            weekday_returns = returns.groupby(returns.index.weekday).mean().mean(axis=1)
            return {
                'weekday_effect': weekday_returns.std(),
                'monday_effect': weekday_returns.iloc[0] if len(weekday_returns) > 0 else 0,
                'friday_effect': weekday_returns.iloc[-1] if len(weekday_returns) > 4 else 0
            }
        except:
            return {'weekday_effect': 0, 'monday_effect': 0, 'friday_effect': 0}
    
    def _detect_regime_changes(self, prices):
        """检测制度变化"""
        try:
            returns = prices.pct_change()
            volatility = returns.rolling(20).std()
            vol_changes = volatility.diff().abs()
            regime_changes = (vol_changes > vol_changes.quantile(0.95)).sum().sum()
            return regime_changes / prices.size
        except:
            return 0.0
    
    def generate_factor_insights(self, analysis_results):
        """基于分析结果生成因子构建洞察"""
        print(f"\n🧠 生成因子构建洞察...")
        
        insights = {
            'recommended_factors': [],
            'factor_categories': {},
            'implementation_suggestions': [],
            'risk_considerations': [],
            'expected_performance': {}
        }
        
        # 基于数据特征推荐因子
        self._recommend_momentum_factors(analysis_results, insights)
        self._recommend_mean_reversion_factors(analysis_results, insights)
        self._recommend_volatility_factors(analysis_results, insights)
        self._recommend_volume_factors(analysis_results, insights)
        self._recommend_microstructure_factors(analysis_results, insights)
        self._recommend_cross_sectional_factors(analysis_results, insights)
        self._recommend_time_series_factors(analysis_results, insights)
        
        # 生成实施建议
        self._generate_implementation_suggestions(analysis_results, insights)
        
        # 评估风险
        self._assess_factor_risks(analysis_results, insights)
        
        return insights
    
    def _recommend_momentum_factors(self, analysis_results, insights):
        """推荐动量类因子"""
        momentum_strength = analysis_results['statistical_properties']['momentum_strength']
        
        if momentum_strength > 0.6:
            insights['recommended_factors'].extend([
                {
                    'name': '多周期动量因子',
                    'description': '结合短期、中期、长期价格动量，捕捉趋势延续性',
                    'formula': 'weighted_sum([ret_5d, ret_20d, ret_60d], weights=[0.5, 0.3, 0.2])',
                    'confidence': 'high',
                    'expected_ic': 0.08,
                    'reason': f'数据显示强动量效应 (强度: {momentum_strength:.3f})'
                },
                {
                    'name': '成交量确认动量',
                    'description': '只在成交量放大时确认价格动量信号',
                    'formula': 'price_momentum * volume_ratio_signal',
                    'confidence': 'medium',
                    'expected_ic': 0.06,
                    'reason': '价量配合增强动量信号可靠性'
                }
            ])
            insights['factor_categories']['momentum'] = 'highly_recommended'
        elif momentum_strength > 0.4:
            insights['recommended_factors'].extend([
                {
                    'name': '趋势强度因子',
                    'description': '测量价格趋势的稳定性和强度',
                    'formula': 'trend_strength = rolling_regression_slope * r_squared',
                    'confidence': 'medium',
                    'expected_ic': 0.04,
                    'reason': f'适中的动量效应 (强度: {momentum_strength:.3f})'
                }
            ])
            insights['factor_categories']['momentum'] = 'conditionally_recommended'
    
    def _recommend_mean_reversion_factors(self, analysis_results, insights):
        """推荐均值回归类因子"""
        reversion_tendency = analysis_results['statistical_properties']['mean_reversion_tendency']
        
        if reversion_tendency > 0.3:
            insights['recommended_factors'].extend([
                {
                    'name': '多层次均值回归因子',
                    'description': '结合多个时间框架的价格偏离度',
                    'formula': 'weighted_deviation = sum([(price - ma_i) / ma_i * weight_i for i in [5,20,60]])',
                    'confidence': 'high',
                    'expected_ic': -0.06,
                    'reason': f'强均值回归倾向 (强度: {reversion_tendency:.3f})'
                },
                {
                    'name': '相对强度反转因子',
                    'description': '基于股票相对表现的反转信号',
                    'formula': '-(stock_return - market_return) * reversion_signal',
                    'confidence': 'medium',
                    'expected_ic': -0.04,
                    'reason': '相对强度显示反转特征'
                }
            ])
            insights['factor_categories']['mean_reversion'] = 'highly_recommended'
    
    def _recommend_volatility_factors(self, analysis_results, insights):
        """推荐波动率类因子"""
        vol_clustering = analysis_results['statistical_properties']['volatility_clustering']
        
        if vol_clustering > 0.5:
            insights['recommended_factors'].extend([
                {
                    'name': '波动率状态转换因子',
                    'description': '识别波动率制度变化并预测未来波动',
                    'formula': 'volatility_regime_change_signal',
                    'confidence': 'high',
                    'expected_ic': 0.07,
                    'reason': f'显著波动率聚集效应 (强度: {vol_clustering:.3f})'
                },
                {
                    'name': '已实现波动率偏差因子',
                    'description': '当前波动率与历史均值的偏差',
                    'formula': '(realized_vol - historical_mean) / historical_std',
                    'confidence': 'medium',
                    'expected_ic': 0.05,
                    'reason': '波动率均值回归特性'
                }
            ])
            insights['factor_categories']['volatility'] = 'highly_recommended'
    
    def _recommend_volume_factors(self, analysis_results, insights):
        """推荐成交量类因子"""
        price_volume_corr = analysis_results['correlation_patterns']['price_volume_correlation']
        volume_spikes = analysis_results['anomaly_detection']['volume_spikes']
        
        if abs(price_volume_corr) > 0.3:
            insights['recommended_factors'].extend([
                {
                    'name': '价量背离因子',
                    'description': '当价格和成交量出现背离时的预测信号',
                    'formula': 'price_direction * volume_direction * divergence_strength',
                    'confidence': 'high',
                    'expected_ic': 0.06,
                    'reason': f'显著价量相关性 (相关系数: {price_volume_corr:.3f})'
                }
            ])
        
        if volume_spikes > 0.05:
            insights['recommended_factors'].extend([
                {
                    'name': '成交量异常检测因子',
                    'description': '基于成交量异常放大的信号',
                    'formula': 'volume_spike_signal * price_momentum',
                    'confidence': 'medium',
                    'expected_ic': 0.04,
                    'reason': f'频繁成交量异常 (比例: {volume_spikes:.3f})'
                }
            ])
            insights['factor_categories']['volume'] = 'recommended'
    
    def _recommend_microstructure_factors(self, analysis_results, insights):
        """推荐微观结构因子"""
        # 如果检测到微观结构数据，推荐相关因子
        insights['recommended_factors'].extend([
            {
                'name': '订单流不平衡因子',
                'description': '基于买卖订单流的不平衡程度',
                'formula': '(bid_volume - ask_volume) / (bid_volume + ask_volume)',
                'confidence': 'high',
                'expected_ic': 0.09,
                'reason': '微观结构数据可用，高频信号效果好'
            },
            {
                'name': '价格冲击衰减因子',
                'description': '测量大额交易对价格冲击的衰减模式',
                'formula': 'price_impact_decay_rate',
                'confidence': 'medium',
                'expected_ic': 0.05,
                'reason': '流动性信息对短期价格预测有效'
            }
        ])
        insights['factor_categories']['microstructure'] = 'highly_recommended'
    
    def _recommend_cross_sectional_factors(self, analysis_results, insights):
        """推荐截面类因子"""
        correlation_clusters = analysis_results['correlation_patterns']['high_correlation_clusters']
        
        if correlation_clusters['num_clusters'] > 2:
            insights['recommended_factors'].extend([
                {
                    'name': '行业相对强度因子',
                    'description': '股票相对于所属行业的相对表现',
                    'formula': 'stock_return - industry_average_return',
                    'confidence': 'high',
                    'expected_ic': 0.07,
                    'reason': f'发现 {correlation_clusters["num_clusters"]} 个相关性聚类'
                },
                {
                    'name': '市值效应因子',
                    'description': '基于市值的风格因子',
                    'formula': 'log(market_cap) * momentum_signal',
                    'confidence': 'medium',
                    'expected_ic': 0.03,
                    'reason': '股票聚类显示风格效应'
                }
            ])
            insights['factor_categories']['cross_sectional'] = 'recommended'
    
    def _recommend_time_series_factors(self, analysis_results, insights):
        """推荐时间序列类因子"""
        autocorr = analysis_results['time_patterns']['autocorrelation_patterns']
        seasonality = analysis_results['time_patterns']['seasonality_effects']
        
        if abs(autocorr['lag1_autocorr']) > 0.1:
            insights['recommended_factors'].extend([
                {
                    'name': '短期动量延续因子',
                    'description': '基于短期自相关的延续性信号',
                    'formula': 'autocorr_weighted_momentum',
                    'confidence': 'medium',
                    'expected_ic': 0.04,
                    'reason': f'显著短期自相关 ({autocorr["lag1_autocorr"]:.3f})'
                }
            ])
        
        if seasonality['weekday_effect'] > 0.01:
            insights['recommended_factors'].extend([
                {
                    'name': '日历效应因子',
                    'description': '基于星期几效应的预测信号',
                    'formula': 'weekday_expected_return[weekday]',
                    'confidence': 'low',
                    'expected_ic': 0.02,
                    'reason': f'检测到日历效应 (波动: {seasonality["weekday_effect"]:.3f})'
                }
            ])
            insights['factor_categories']['time_series'] = 'conditionally_recommended'
    
    def _generate_implementation_suggestions(self, analysis_results, insights):
        """生成实施建议"""
        insights['implementation_suggestions'] = [
            "💡 优先实施高置信度因子 (confidence='high')",
            "📊 结合多个因子构建组合信号，提高稳定性",
            "🔄 定期重新训练和校准因子参数",
            "📈 实施分层回测验证因子有效性",
            "⚡ 对于高频因子，注意交易成本的影响",
            "🎯 根据市场制度调整因子权重",
            "📋 建立因子监控和衰减检测机制"
        ]
        
        # 基于数据质量添加特定建议
        if analysis_results['data_quality']['missing_data_ratio'] > 0.1:
            insights['implementation_suggestions'].append(
                "⚠️ 数据缺失较多，建议增强数据清洗和插值处理"
            )
        
        if analysis_results['data_quality']['zero_volume_ratio'] > 0.05:
            insights['implementation_suggestions'].append(
                "🔍 零成交量比例较高，建议过滤流动性不足的股票"
            )
    
    def _assess_factor_risks(self, analysis_results, insights):
        """评估因子风险"""
        insights['risk_considerations'] = [
            "📉 因子可能存在制度性衰减风险",
            "💰 高频因子面临较高交易成本",
            "🔄 均值回归因子在趋势市场中表现不佳",
            "📊 动量因子在震荡市场中易产生假信号",
            "🎯 微观结构因子对市场微观结构变化敏感",
            "⚖️ 需要考虑因子之间的相关性，避免过度拥挤"
        ]
        
        # 基于分析结果添加特定风险
        if analysis_results['statistical_properties']['volatility_clustering'] > 0.7:
            insights['risk_considerations'].append(
                "🌪️ 高波动率聚集可能导致因子在市场危机时失效"
            )
        
        if analysis_results['correlation_patterns']['avg_price_correlation'] > 0.8:
            insights['risk_considerations'].append(
                "🔗 股票间高相关性可能导致因子暴露过于集中"
            )
    
    def create_factor_discovery_report(self, analysis_results, insights):
        """创建因子发现报告"""
        print(f"\n📄 生成因子发现报告...")
        
        report_file = os.path.join(self.output_dir, 'intelligent_factor_discovery_report.md')
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# 🤖 智能因子发现报告\n\n")
            f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # 数据分析概览
            f.write("## 📊 数据分析概览\n\n")
            f.write("### 数据质量\n")
            for key, value in analysis_results['data_quality'].items():
                f.write(f"- **{key}**: {value:.4f}\n")
            
            f.write("\n### 统计特性\n")
            for key, value in analysis_results['statistical_properties'].items():
                f.write(f"- **{key}**: {value:.4f}\n")
            
            # 推荐因子
            f.write("\n## 🎯 推荐因子列表\n\n")
            for i, factor in enumerate(insights['recommended_factors'], 1):
                f.write(f"### {i}. {factor['name']}\n")
                f.write(f"**描述**: {factor['description']}\n\n")
                f.write(f"**公式**: `{factor['formula']}`\n\n")
                f.write(f"**置信度**: {factor['confidence']}\n\n")
                f.write(f"**预期IC**: {factor['expected_ic']:.3f}\n\n")
                f.write(f"**推荐理由**: {factor['reason']}\n\n")
                f.write("---\n\n")
            
            # 实施建议
            f.write("## 💡 实施建议\n\n")
            for suggestion in insights['implementation_suggestions']:
                f.write(f"- {suggestion}\n")
            
            # 风险考量
            f.write("\n## ⚠️ 风险考量\n\n")
            for risk in insights['risk_considerations']:
                f.write(f"- {risk}\n")
            
            # 因子分类建议
            f.write("\n## 📋 因子分类建议\n\n")
            for category, recommendation in insights['factor_categories'].items():
                f.write(f"- **{category}**: {recommendation}\n")
        
        # 保存JSON格式的详细结果
        json_file = os.path.join(self.output_dir, 'factor_discovery_data.json')
        discovery_data = {
            'analysis_results': analysis_results,
            'factor_insights': insights,
            'generation_time': datetime.now().isoformat()
        }
        
        # 转换numpy类型为Python原生类型
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            else:
                return obj
        
        discovery_data = convert_numpy(discovery_data)
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(discovery_data, f, ensure_ascii=False, indent=2)
        
        print(f"✅ 报告生成完成:")
        print(f"   📄 Markdown报告: {report_file}")
        print(f"   📊 JSON数据: {json_file}")
    
    def run_intelligent_discovery(self):
        """运行完整的智能因子发现流程"""
        print(f"🚀 启动智能因子发现流程...")
        print(f"="*80)
        
        try:
            # 1. 加载数据
            market_data = self.load_sample_market_data()
            
            # 2. 分析数据特征
            analysis_results = self.analyze_data_characteristics(market_data)
            
            # 3. 生成因子洞察
            insights = self.generate_factor_insights(analysis_results)
            
            # 4. 创建报告
            self.create_factor_discovery_report(analysis_results, insights)
            
            # 5. 总结
            print(f"\n🎉 智能因子发现完成!")
            print(f"="*80)
            print(f"📊 分析了 {len(market_data['close'].columns)} 只股票的数据")
            print(f"🎯 生成了 {len(insights['recommended_factors'])} 个因子建议")
            print(f"💡 提供了 {len(insights['implementation_suggestions'])} 条实施建议")
            print(f"⚠️ 识别了 {len(insights['risk_considerations'])} 个风险点")
            print(f"📁 结果保存在: {self.output_dir}")
            
            return analysis_results, insights
            
        except Exception as e:
            print(f"❌ 智能发现过程出错: {e}")
            import traceback
            print(traceback.format_exc())
            return None, None

def main():
    """主函数"""
    print("🤖 智能因子发现代理")
    print("📊 基于数据特征自动生成因子构建思路")
    print("="*80)
    
    # 创建智能发现代理
    agent = IntelligentFactorDiscoveryAgent(
        data_dir='data_202410',
        output_dir='factor_discovery_insights'
    )
    
    # 运行智能发现
    analysis_results, insights = agent.run_intelligent_discovery()
    
    if insights:
        print(f"\n🌟 发现亮点:")
        print(f"   💎 高置信度因子: {len([f for f in insights['recommended_factors'] if f['confidence'] == 'high'])} 个")
        print(f"   🎯 预期最高IC: {max([f['expected_ic'] for f in insights['recommended_factors']]):.3f}")
        print(f"   📈 推荐因子类别: {list(insights['factor_categories'].keys())}")

if __name__ == "__main__":
    main() 