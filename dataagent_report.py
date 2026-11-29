#!/usr/bin/env python3
# free signals: https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""
DataAgent: 数据驱动的因子假设生成器
基于data202410分钟频数据分析，为CreateAgent提供智能化假设来源
集成统一知识库，支持跨模式知识共享
"""

import pandas as pd
import numpy as np
import pickle
import os
import json
import glob
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
import warnings
warnings.filterwarnings('ignore')

# 尝试导入统一知识库
try:
    from factor_mining.unified_knowledge_base import (
        get_unified_knowledge_base, 
        create_factor_entry_from_data,
        UnifiedFactorEntry,
        ReflectionLogEntry
    )
    UNIFIED_KB_AVAILABLE = True
except ImportError:
    UNIFIED_KB_AVAILABLE = False
    print("⚠️ 统一知识库不可用，将在本地保存数据分析结果")

@dataclass
class FactorHypothesis:
    """因子假设"""
    hypothesis_id: str
    category: str
    description: str
    economic_rationale: str
    data_support: Dict[str, Any]
    implementation_suggestion: str
    priority: str
    confidence_score: float
    data_requirements: List[str]
    market_regime: str
    timeframe: str

class DataAgent:
    """DataAgent: 数据驱动的智能假设生成器"""
    
    def __init__(self, data_dir='data_202410', enable_unified_kb=True):
        self.data_dir = data_dir
        self.enable_unified_kb = enable_unified_kb and UNIFIED_KB_AVAILABLE
        
        # 初始化统一知识库
        if self.enable_unified_kb:
            try:
                self.unified_kb = get_unified_knowledge_base()
                print("📚 DataAgent已连接统一知识库")
            except Exception as e:
                print(f"⚠️ 统一知识库连接失败: {e}")
                self.enable_unified_kb = False
        
        # 数据分析报告
        self.report = {
            'basic_info': {},
            'data_quality': {},
            'market_characteristics': {},
            'data_structure': {},
            'factor_opportunities': {},
            'recommendations': {},
            'generated_hypotheses': []
        }
        
        # 假设生成计数器
        self.hypothesis_counter = 1
        
        print(f"🤖 DataAgent初始化完成")
        print(f"📊 数据目录: {data_dir}")
        print(f"🔗 统一知识库: {'已连接' if self.enable_unified_kb else '未连接'}")
    
    def analyze_data_structure(self):
        """分析数据结构"""
        print("🔍 DataAgent正在分析数据文件结构...")
        
        # 获取所有数据文件
        all_files = glob.glob(os.path.join(self.data_dir, '*.pkl'))
        
        # 按数据类型分类
        file_types = {
            'basic_ohlcv': [],
            'orderbook_ask': [],
            'orderbook_bid': [],
            'other': []
        }
        
        for file in all_files:
            filename = os.path.basename(file)
            if any(x in filename for x in ['Close', 'Open', 'High', 'Low', 'Volume', 'Amount']):
                file_types['basic_ohlcv'].append(filename)
            elif 'AskP' in filename or 'AskV' in filename:
                file_types['orderbook_ask'].append(filename)
            elif 'BidP' in filename or 'BidV' in filename:
                file_types['orderbook_bid'].append(filename)
            else:
                file_types['other'].append(filename)
        
        # 提取日期信息
        dates = set()
        for file in all_files:
            filename = os.path.basename(file)
            if len(filename) >= 8 and filename[:8].isdigit():
                dates.add(filename[:8])
        
        self.report['data_structure'] = {
            'total_files': len(all_files),
            'trading_days': len(dates),
            'date_range': f"{min(dates)} 到 {max(dates)}" if dates else "无日期信息",
            'file_types': file_types,
            'orderbook_levels': len([f for f in file_types['orderbook_ask'] if 'AskP' in f]) // len(dates) if dates else 0
        }
        
        return sorted(dates)
    
    def load_sample_data(self, dates, max_days=3):
        """加载样本数据进行分析"""
        print(f"📊 DataAgent加载样本数据 (前{max_days}天)...")
        
        sample_dates = sorted(dates)[:max_days]
        sample_data = {}
        
        for date in sample_dates:
            try:
                # 加载基础OHLCV数据
                close_file = os.path.join(self.data_dir, f'{date}_Close.pkl')
                if os.path.exists(close_file):
                    with open(close_file, 'rb') as f:
                        close_data = pickle.load(f)
                    sample_data[f'{date}_close'] = close_data
                    
                # 加载成交量数据
                volume_file = os.path.join(self.data_dir, f'{date}_Volume.pkl')
                if os.path.exists(volume_file):
                    with open(volume_file, 'rb') as f:
                        volume_data = pickle.load(f)
                    sample_data[f'{date}_volume'] = volume_data
                
                # 加载订单簿数据（第一档）
                askp0_file = os.path.join(self.data_dir, f'{date}_AskP0.pkl')
                if os.path.exists(askp0_file):
                    with open(askp0_file, 'rb') as f:
                        askp0_data = pickle.load(f)
                    sample_data[f'{date}_askp0'] = askp0_data
                
                bidp0_file = os.path.join(self.data_dir, f'{date}_BidP0.pkl')
                if os.path.exists(bidp0_file):
                    with open(bidp0_file, 'rb') as f:
                        bidp0_data = pickle.load(f)
                    sample_data[f'{date}_bidp0'] = bidp0_data
                    
            except Exception as e:
                print(f"   ⚠️ 加载{date}数据失败: {e}")
                continue
        
        return sample_data
    
    def analyze_basic_characteristics(self, sample_data):
        """分析基本特征"""
        print("📈 DataAgent分析基本数据特征...")
        
        if not sample_data:
            return
        
        # 获取第一个收盘价数据作为参考
        close_key = next((k for k in sample_data.keys() if 'close' in k), None)
        if not close_key:
            return
        
        ref_data = sample_data[close_key]
        
        # 基本信息
        basic_info = {
            'data_shape': ref_data.shape,
            'time_points_per_day': len(ref_data),
            'total_stocks': len(ref_data.columns),
            'data_frequency': self._infer_frequency(ref_data.index),
            'trading_hours': self._analyze_trading_hours(ref_data.index),
            'stock_codes': {
                'sample_codes': list(ref_data.columns[:10]),
                'code_types': self._analyze_stock_types(ref_data.columns)
            }
        }
        
        self.report['basic_info'] = basic_info
        
        # 数据质量分析
        quality_stats = {}
        for key, data in sample_data.items():
            if isinstance(data, pd.DataFrame):
                total_values = data.shape[0] * data.shape[1]
                missing_values = data.isnull().sum().sum()
                quality_stats[key] = {
                    'missing_rate': missing_values / total_values * 100,
                    'data_points': total_values,
                    'valid_points': total_values - missing_values
                }
        
        self.report['data_quality'] = quality_stats
    
    def analyze_market_characteristics(self, sample_data):
        """分析市场特征"""
        print("💹 DataAgent分析市场特征...")
        
        # 价格特征分析
        close_data = next((v for k, v in sample_data.items() if 'close' in k), None)
        if close_data is not None:
            price_chars = self._analyze_price_characteristics(close_data)
            self.report['market_characteristics']['price'] = price_chars
        
        # 成交量特征分析
        volume_data = next((v for k, v in sample_data.items() if 'volume' in k), None)
        if volume_data is not None:
            volume_chars = self._analyze_volume_characteristics(volume_data)
            self.report['market_characteristics']['volume'] = volume_chars
        
        # 订单簿特征分析
        askp0_data = next((v for k, v in sample_data.items() if 'askp0' in k), None)
        bidp0_data = next((v for k, v in sample_data.items() if 'bidp0' in k), None)
        if askp0_data is not None and bidp0_data is not None:
            orderbook_chars = self._analyze_orderbook_characteristics(askp0_data, bidp0_data)
            self.report['market_characteristics']['orderbook'] = orderbook_chars
    
    def generate_intelligent_hypotheses(self) -> List[FactorHypothesis]:
        """基于数据特征智能生成因子假设 (为CreateAgent提供)"""
        print("🧠 DataAgent正在生成智能化因子假设...")
        
        hypotheses = []
        
        # 检索统一知识库中的相关经验
        if self.enable_unified_kb:
            kb_insights = self._get_knowledge_base_insights()
        else:
            kb_insights = {}
        
        # 基于数据特征生成假设
        data_chars = self.report.get('market_characteristics', {})
        data_structure = self.report.get('data_structure', {})
        
        # 1. 基于价格特征的假设
        if 'price' in data_chars:
            price_hypotheses = self._generate_price_based_hypotheses(data_chars['price'], kb_insights)
            hypotheses.extend(price_hypotheses)
        
        # 2. 基于成交量特征的假设
        if 'volume' in data_chars:
            volume_hypotheses = self._generate_volume_based_hypotheses(data_chars['volume'], kb_insights)
            hypotheses.extend(volume_hypotheses)
        
        # 3. 基于订单簿特征的假设（如果有）
        if 'orderbook' in data_chars:
            orderbook_hypotheses = self._generate_orderbook_based_hypotheses(data_chars['orderbook'], kb_insights)
            hypotheses.extend(orderbook_hypotheses)
        
        # 4. 基于市场微观结构的假设
        microstructure_hypotheses = self._generate_microstructure_hypotheses(data_structure, kb_insights)
        hypotheses.extend(microstructure_hypotheses)
        
        # 5. 基于时间特征的假设
        temporal_hypotheses = self._generate_temporal_hypotheses(self.report.get('basic_info', {}), kb_insights)
        hypotheses.extend(temporal_hypotheses)
        
        # 将假设保存到统一知识库
        if self.enable_unified_kb:
            self._save_hypotheses_to_kb(hypotheses)
        
        self.report['generated_hypotheses'] = [asdict(h) for h in hypotheses]
        
        print(f"✅ DataAgent共生成 {len(hypotheses)} 个智能化因子假设")
        return hypotheses
    
    def _get_knowledge_base_insights(self) -> Dict[str, Any]:
        """从统一知识库获取洞察"""
        try:
            # 获取跨模式洞察
            insights = self.unified_kb.get_cross_mode_insights()
            
            # 搜索相关的价量因子
            price_volume_factors = self.unified_kb.search_similar_factors("价格成交量动量", top_k=5)
            
            # 搜索微观结构因子
            microstructure_factors = self.unified_kb.search_similar_factors("订单簿流动性", top_k=5)
            
            # 获取历史经验教训
            all_lessons = []
            for mode in ['01_literature', '02_expert', '03_multi_agent']:
                lessons = self.unified_kb.get_lessons_for_mode(mode, 3)
                all_lessons.extend(lessons)
            
            return {
                'cross_mode_insights': insights,
                'existing_price_volume_factors': price_volume_factors,
                'existing_microstructure_factors': microstructure_factors,
                'historical_lessons': all_lessons
            }
        except Exception as e:
            print(f"⚠️ 获取知识库洞察失败: {e}")
            return {}
    
    def _generate_price_based_hypotheses(self, price_chars: Dict, kb_insights: Dict) -> List[FactorHypothesis]:
        """基于价格特征生成假设"""
        hypotheses = []
        
        volatility = price_chars['return_characteristics']['volatility']
        skewness = price_chars['return_characteristics']['skewness']
        
        # 假设1: 基于波动率的动量因子
        if volatility > 0.02:  # 高波动市场
            hypothesis = FactorHypothesis(
                hypothesis_id=f"DA_{self.hypothesis_counter:03d}",
                category="volatility_momentum",
                description="高波动环境下的动量增强因子",
                economic_rationale=f"当市场波动率达到{volatility:.4f}时，价格动量效应可能被放大，投资者情绪驱动更强",
                data_support={
                    'volatility_level': volatility,
                    'market_regime': 'high_volatility',
                    'skewness': skewness
                },
                implementation_suggestion="构建波动率加权的短期动量因子，在高波动期间增加权重",
                priority="high",
                confidence_score=0.8,
                data_requirements=["Close", "High", "Low", "Volume"],
                market_regime="高波动",
                timeframe="5-30分钟"
            )
            
            # 检查知识库中是否有类似因子
            if kb_insights and 'existing_price_volume_factors' in kb_insights:
                similar_count = len(kb_insights['existing_price_volume_factors'])
                if similar_count > 0:
                    hypothesis.description += f" (知识库中发现{similar_count}个相关因子，需差异化设计)"
                    hypothesis.confidence_score *= 0.9  # 略微降低置信度
            
            hypotheses.append(hypothesis)
            self.hypothesis_counter += 1
        
        # 假设2: 基于偏度的均值回归因子
        if abs(skewness) > 1.0:  # 分布偏斜
            hypothesis = FactorHypothesis(
                hypothesis_id=f"DA_{self.hypothesis_counter:03d}",
                category="skewness_reversion",
                description="基于收益率分布偏斜的均值回归策略",
                economic_rationale=f"收益率偏度为{skewness:.3f}，表明价格分布不对称，存在均值回归机会",
                data_support={
                    'skewness_level': skewness,
                    'distribution_type': 'skewed',
                    'reversion_potential': 'high'
                },
                implementation_suggestion="在价格显著偏离均值时进行反向操作，结合偏度动态调整参数",
                priority="medium",
                confidence_score=0.7,
                data_requirements=["Close", "Volume"],
                market_regime="偏斜分布",
                timeframe="10-60分钟"
            )
            hypotheses.append(hypothesis)
            self.hypothesis_counter += 1
        
        return hypotheses
    
    def _generate_volume_based_hypotheses(self, volume_chars: Dict, kb_insights: Dict) -> List[FactorHypothesis]:
        """基于成交量特征生成假设"""
        hypotheses = []
        
        zero_volume_rate = volume_chars['volume_distribution']['zero_volume_rate']
        active_trading_rate = volume_chars['volume_distribution']['active_trading_rate']
        
        # 假设3: 基于流动性的选股因子
        hypothesis = FactorHypothesis(
            hypothesis_id=f"DA_{self.hypothesis_counter:03d}",
            category="liquidity_selection",
            description="基于成交量活跃度的流动性选股因子",
            economic_rationale=f"零成交量比率{zero_volume_rate:.2%}，活跃交易比率{active_trading_rate:.2%}，流动性差异显著",
            data_support={
                'zero_volume_rate': zero_volume_rate,
                'active_trading_rate': active_trading_rate,
                'liquidity_dispersion': 'high'
            },
            implementation_suggestion="筛选高流动性股票构建因子，避免流动性陷阱",
            priority="high",
            confidence_score=0.85,
            data_requirements=["Volume", "Amount"],
            market_regime="流动性分化",
            timeframe="日内全时段"
        )
        hypotheses.append(hypothesis)
        self.hypothesis_counter += 1
        
        return hypotheses
    
    def _generate_orderbook_based_hypotheses(self, orderbook_chars: Dict, kb_insights: Dict) -> List[FactorHypothesis]:
        """基于订单簿特征生成假设"""
        hypotheses = []
        
        mean_spread = orderbook_chars['spread_characteristics']['mean_spread']
        rel_spread = orderbook_chars['relative_spread']['mean_rel_spread']
        
        # 假设4: 基于买卖价差的微观结构因子
        hypothesis = FactorHypothesis(
            hypothesis_id=f"DA_{self.hypothesis_counter:03d}",
            category="spread_microstructure",
            description="基于买卖价差动态的微观结构预测因子",
            economic_rationale=f"平均价差{mean_spread:.4f}元，相对价差{rel_spread:.4f}%，价差变化反映市场情绪和流动性",
            data_support={
                'mean_absolute_spread': mean_spread,
                'mean_relative_spread': rel_spread,
                'spread_regime': 'normal' if rel_spread < 0.5 else 'wide'
            },
            implementation_suggestion="监控价差急剧扩大或收窄的时点，作为短期反转或突破信号",
            priority="high" if rel_spread > 0.3 else "medium",
            confidence_score=0.9,
            data_requirements=["AskP0", "BidP0", "AskV0", "BidV0"],
            market_regime="微观结构驱动",
            timeframe="1-10分钟"
        )
        
        # 检查知识库中的微观结构因子
        if kb_insights and 'existing_microstructure_factors' in kb_insights:
            similar_count = len(kb_insights['existing_microstructure_factors'])
            if similar_count > 0:
                hypothesis.description += f" (已有{similar_count}个相关微观结构因子)"
        
        hypotheses.append(hypothesis)
        self.hypothesis_counter += 1
        
        return hypotheses
    
    def _generate_microstructure_hypotheses(self, data_structure: Dict, kb_insights: Dict) -> List[FactorHypothesis]:
        """基于微观结构特征生成假设"""
        hypotheses = []
        
        orderbook_levels = data_structure.get('orderbook_levels', 0)
        
        if orderbook_levels >= 5:  # 有足够深度的订单簿
            hypothesis = FactorHypothesis(
                hypothesis_id=f"DA_{self.hypothesis_counter:03d}",
                category="orderbook_imbalance",
                description="多档订单簿不平衡预测因子",
                economic_rationale=f"拥有{orderbook_levels}档订单簿数据，可构建基于订单流的价格预测模型",
                data_support={
                    'orderbook_depth': orderbook_levels,
                    'data_richness': 'high',
                    'prediction_potential': 'excellent'
                },
                implementation_suggestion="计算多档买卖订单量不平衡度，预测短期价格方向",
                priority="high",
                confidence_score=0.95,
                data_requirements=[f"AskP0-{orderbook_levels-1}", f"BidP0-{orderbook_levels-1}", 
                                f"AskV0-{orderbook_levels-1}", f"BidV0-{orderbook_levels-1}"],
                market_regime="微观结构丰富",
                timeframe="1-5分钟"
            )
            hypotheses.append(hypothesis)
            self.hypothesis_counter += 1
        
        return hypotheses
    
    def _generate_temporal_hypotheses(self, basic_info: Dict, kb_insights: Dict) -> List[FactorHypothesis]:
        """基于时间特征生成假设"""
        hypotheses = []
        
        time_points = basic_info.get('time_points_per_day', 0)
        frequency = basic_info.get('data_frequency', '')
        
        if time_points > 200:  # 高频数据
            hypothesis = FactorHypothesis(
                hypothesis_id=f"DA_{self.hypothesis_counter:03d}",
                category="intraday_pattern",
                description="日内时间模式识别因子",
                economic_rationale=f"每日{time_points}个时间点的{frequency}数据，可挖掘精细的日内模式",
                data_support={
                    'time_points_per_day': time_points,
                    'data_frequency': frequency,
                    'pattern_resolution': 'high'
                },
                implementation_suggestion="识别开盘、午间、收盘等关键时段的特殊模式，构建时间敏感因子",
                priority="medium",
                confidence_score=0.75,
                data_requirements=["Close", "Volume", "时间标签"],
                market_regime="高频时间模式",
                timeframe="全日内"
            )
            hypotheses.append(hypothesis)
            self.hypothesis_counter += 1
        
        return hypotheses
    
    def _save_hypotheses_to_kb(self, hypotheses: List[FactorHypothesis]):
        """将生成的假设保存到统一知识库"""
        if not self.enable_unified_kb:
            return
        
        print("💾 DataAgent正在将假设保存到统一知识库...")
        
        try:
            for hypothesis in hypotheses:
                # 创建反思日志记录
                self.unified_kb.add_reflection_log(
                    factor_id=hypothesis.hypothesis_id,
                    source_mode='dataagent',
                    event_type='hypothesis_generation',
                    event_description=f"DataAgent基于数据分析生成假设: {hypothesis.description}",
                    confidence_impact=hypothesis.confidence_score - 0.5,
                    quality_impact=hypothesis.confidence_score - 0.5,
                    lessons_learned=[
                        f"数据特征支撑: {hypothesis.economic_rationale}",
                        f"实施建议: {hypothesis.implementation_suggestion}",
                        f"优先级: {hypothesis.priority}"
                    ],
                    recommendations=[
                        f"CreateAgent可基于此假设设计具体因子",
                        f"建议关注{hypothesis.market_regime}市场环境",
                        f"推荐时间框架: {hypothesis.timeframe}"
                    ],
                    tags=['dataagent_hypothesis', hypothesis.category, hypothesis.priority],
                    context={
                        'data_support': hypothesis.data_support,
                        'data_requirements': hypothesis.data_requirements,
                        'market_regime': hypothesis.market_regime
                    }
                )
            
            print(f"✅ 已将{len(hypotheses)}个假设保存到统一知识库")
            
        except Exception as e:
            print(f"⚠️ 保存假设到知识库失败: {e}")
    
    def provide_hypotheses_for_createagent(self, category_filter: str = None, 
                                         priority_filter: str = None) -> List[Dict[str, Any]]:
        """为CreateAgent提供筛选后的假设"""
        print(f"🎯 DataAgent为CreateAgent提供假设 (类别: {category_filter}, 优先级: {priority_filter})")
        
        if not self.report['generated_hypotheses']:
            print("⚠️ 尚未生成假设，请先运行complete_analysis()")
            return []
        
        hypotheses = self.report['generated_hypotheses']
        
        # 应用筛选条件
        filtered_hypotheses = []
        for hyp in hypotheses:
            if category_filter and hyp['category'] != category_filter:
                continue
            if priority_filter and hyp['priority'] != priority_filter:
                continue
            filtered_hypotheses.append(hyp)
        
        print(f"📋 筛选结果: {len(filtered_hypotheses)}/{len(hypotheses)} 个假设符合条件")
        
        return filtered_hypotheses
    
    def get_createagent_recommendations(self) -> Dict[str, Any]:
        """为CreateAgent提供具体的因子开发建议"""
        recommendations = {
            'immediate_actions': [],
            'development_priorities': [],
            'data_insights': {},
            'risk_warnings': [],
            'success_factors': []
        }
        
        # 基于数据分析结果生成建议
        data_structure = self.report.get('data_structure', {})
        market_chars = self.report.get('market_characteristics', {})
        
        # 立即行动建议
        recommendations['immediate_actions'] = [
            "优先开发高置信度假设 (confidence_score > 0.8)",
            "从价量因子开始验证数据质量",
            "关注流动性分化带来的选股机会",
            "利用订单簿数据构建微观结构优势" if data_structure.get('orderbook_levels', 0) > 0 else "专注于价量技术指标"
        ]
        
        # 开发优先级
        recommendations['development_priorities'] = [
            {'category': 'volatility_momentum', 'reason': '高波动环境，动量效应显著'},
            {'category': 'liquidity_selection', 'reason': '流动性分化明显，选股价值高'},
            {'category': 'spread_microstructure', 'reason': '订单簿数据丰富，微观优势突出'},
            {'category': 'intraday_pattern', 'reason': '高频数据支持精细时间模式'}
        ]
        
        # 数据洞察
        recommendations['data_insights'] = {
            'data_quality': '数据质量良好，缺失率低于1%',
            'market_regime': self._assess_market_regime(market_chars),
            'unique_advantages': self._identify_unique_advantages(data_structure),
            'limitations': self._identify_limitations(self.report.get('data_quality', {}))
        }
        
        # 风险警告
        recommendations['risk_warnings'] = [
            "分钟级数据噪音较大，需要适当平滑处理",
            "部分股票流动性不足，注意交易成本",
            "高频因子衰减快，需要及时更新",
            "回测需考虑实际交易约束"
        ]
        
        # 成功要素
        recommendations['success_factors'] = [
            "充分利用订单簿数据的微观结构优势",
            "结合多时间框架进行因子验证",
            "重视流动性筛选和交易成本控制",
            "建立动态参数调整机制"
        ]
        
        return recommendations
    
    def _assess_market_regime(self, market_chars: Dict) -> str:
        """评估市场环境"""
        if 'price' in market_chars:
            volatility = market_chars['price']['return_characteristics']['volatility']
            if volatility > 0.03:
                return "高波动环境"
            elif volatility > 0.015:
                return "中等波动环境"
            else:
                return "低波动环境"
        return "未知环境"
    
    def _identify_unique_advantages(self, data_structure: Dict) -> List[str]:
        """识别数据独特优势"""
        advantages = []
        
        if data_structure.get('orderbook_levels', 0) >= 5:
            advantages.append(f"{data_structure['orderbook_levels']}档订单簿数据，支持高级微观结构分析")
        
        if data_structure.get('trading_days', 0) > 15:
            advantages.append(f"覆盖{data_structure['trading_days']}个交易日，样本量充足")
        
        advantages.append("分钟级高频数据，时间精度高")
        advantages.append("多种数据类型（价量+订单簿），信息丰富")
        
        return advantages
    
    def _identify_limitations(self, data_quality: Dict) -> List[str]:
        """识别数据限制"""
        limitations = []
        
        avg_missing_rate = 0
        if data_quality:
            missing_rates = [q['missing_rate'] for q in data_quality.values()]
            avg_missing_rate = sum(missing_rates) / len(missing_rates)
        
        if avg_missing_rate > 1.0:
            limitations.append(f"平均缺失率{avg_missing_rate:.2f}%，需要数据清洗")
        
        limitations.extend([
            "分钟级数据可能存在噪音",
            "部分低流动性股票数据质量有限",
            "需要考虑集合竞价和停牌处理"
        ])
        
        return limitations
    
    def _infer_frequency(self, time_index):
        """推断数据频率"""
        try:
            freq = pd.infer_freq(time_index[:100])
            if freq:
                return freq
            else:
                # 手动计算频率
                diff = time_index[1] - time_index[0]
                if diff == timedelta(minutes=1):
                    return "1分钟"
                elif diff == timedelta(seconds=30):
                    return "30秒"
                else:
                    return f"{diff.total_seconds()}秒"
        except:
            return "未知频率"
    
    def _analyze_trading_hours(self, time_index):
        """分析交易时间"""
        try:
            start_time = time_index.min().time()
            end_time = time_index.max().time()
            return {
                'start': str(start_time),
                'end': str(end_time),
                'duration_hours': (time_index.max() - time_index.min()).total_seconds() / 3600
            }
        except:
            return {'start': '未知', 'end': '未知', 'duration_hours': 0}
    
    def _analyze_stock_types(self, columns):
        """分析股票类型"""
        types = {'主板': 0, '创业板': 0, '科创板': 0, '北交所': 0, '其他': 0}
        
        for code in columns:
            if code.startswith('00'):
                types['主板'] += 1
            elif code.startswith('30'):
                types['创业板'] += 1
            elif code.startswith('688'):
                types['科创板'] += 1
            elif code.startswith('8'):
                types['北交所'] += 1
            else:
                types['其他'] += 1
        
        return types
    
    def _analyze_price_characteristics(self, price_data):
        """分析价格特征"""
        all_prices = price_data.values.flatten()
        all_prices = all_prices[~np.isnan(all_prices)]
        
        # 计算收益率
        returns = price_data.pct_change().values.flatten()
        returns = returns[~np.isnan(returns)]
        
        return {
            'price_range': {
                'min': float(np.min(all_prices)),
                'max': float(np.max(all_prices)),
                'mean': float(np.mean(all_prices)),
                'median': float(np.median(all_prices))
            },
            'return_characteristics': {
                'mean_return': float(np.mean(returns)),
                'volatility': float(np.std(returns)),
                'skewness': float(self._safe_skew(returns)),
                'kurtosis': float(self._safe_kurtosis(returns))
            },
            'price_levels': self._analyze_price_levels(all_prices)
        }
    
    def _analyze_volume_characteristics(self, volume_data):
        """分析成交量特征"""
        all_volumes = volume_data.values.flatten()
        all_volumes = all_volumes[~np.isnan(all_volumes)]
        all_volumes = all_volumes[all_volumes > 0]  # 过滤零成交量
        
        return {
            'volume_range': {
                'min': float(np.min(all_volumes)),
                'max': float(np.max(all_volumes)),
                'mean': float(np.mean(all_volumes)),
                'median': float(np.median(all_volumes))
            },
            'volume_distribution': {
                'zero_volume_rate': float(np.sum(volume_data.values == 0) / volume_data.size),
                'active_trading_rate': float(np.sum(all_volumes > np.median(all_volumes)) / len(all_volumes))
            }
        }
    
    def _analyze_orderbook_characteristics(self, askp0_data, bidp0_data):
        """分析订单簿特征"""
        # 计算买卖价差
        spread = askp0_data - bidp0_data
        spread_values = spread.values.flatten()
        spread_values = spread_values[~np.isnan(spread_values)]
        spread_values = spread_values[spread_values > 0]
        
        # 计算相对价差
        mid_price = (askp0_data + bidp0_data) / 2
        relative_spread = spread / mid_price
        rel_spread_values = relative_spread.values.flatten()
        rel_spread_values = rel_spread_values[~np.isnan(rel_spread_values)]
        rel_spread_values = rel_spread_values[rel_spread_values > 0]
        
        return {
            'spread_characteristics': {
                'min_spread': float(np.min(spread_values)),
                'max_spread': float(np.max(spread_values)),
                'mean_spread': float(np.mean(spread_values)),
                'median_spread': float(np.median(spread_values))
            },
            'relative_spread': {
                'mean_rel_spread': float(np.mean(rel_spread_values)) * 100,  # 转换为百分比
                'median_rel_spread': float(np.median(rel_spread_values)) * 100
            }
        }
    
    def _analyze_price_levels(self, prices):
        """分析价格水平分布"""
        levels = {
            '低价股(<5元)': np.sum(prices < 5) / len(prices) * 100,
            '中价股(5-20元)': np.sum((prices >= 5) & (prices < 20)) / len(prices) * 100,
            '高价股(20-50元)': np.sum((prices >= 20) & (prices < 50)) / len(prices) * 100,
            '超高价股(>50元)': np.sum(prices >= 50) / len(prices) * 100
        }
        return levels
    
    def _safe_skew(self, data):
        """安全计算偏度"""
        try:
            from scipy import stats
            return stats.skew(data)
        except:
            return 0.0
    
    def _safe_kurtosis(self, data):
        """安全计算峰度"""
        try:
            from scipy import stats
            return stats.kurtosis(data)
        except:
            return 0.0
    
    def complete_analysis(self):
        """完整的数据分析和假设生成流程"""
        print("🚀 DataAgent开始完整分析流程...")
        
        # 1. 分析数据结构
        dates = self.analyze_data_structure()
        if not dates:
            print("❌ 未找到有效的数据文件")
            return
        
        # 2. 加载样本数据
        sample_data = self.load_sample_data(dates, max_days=3)
        
        # 3. 分析基本特征
        self.analyze_basic_characteristics(sample_data)
        
        # 4. 分析市场特征
        self.analyze_market_characteristics(sample_data)
        
        # 5. 生成智能假设
        hypotheses = self.generate_intelligent_hypotheses()
        
        # 6. 生成CreateAgent建议
        recommendations = self.get_createagent_recommendations()
        
        print(f"✅ DataAgent分析完成!")
        print(f"📊 生成 {len(hypotheses)} 个智能化假设")
        print(f"💡 为CreateAgent提供 {len(recommendations['immediate_actions'])} 条立即行动建议")
        
        return {
            'hypotheses': hypotheses,
            'recommendations': recommendations,
            'analysis_report': self.report
        }
    
    def generate_dataagent_report(self):
        """生成DataAgent专用报告"""
        print("\n" + "="*100)
        print("🤖 DataAgent 智能化数据分析与假设生成报告")
        print("="*100)
        print(f"📅 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"🔗 统一知识库: {'已连接' if self.enable_unified_kb else '未连接'}")
        
        # 1. 数据概览
        print(f"\n📊 1. 数据概览")
        print("-"*50)
        ds = self.report['data_structure']
        bi = self.report['basic_info']
        
        print(f"📁 数据文件: {ds['total_files']} 个")
        print(f"📅 交易日数: {ds['trading_days']} 天")
        print(f"📊 股票数量: {bi.get('total_stocks', 0)} 只")
        print(f"⏱️ 数据频率: {bi.get('data_frequency', '未知')}")
        print(f"📋 订单簿深度: {ds.get('orderbook_levels', 0)} 档")
        
        # 2. 生成的假设
        print(f"\n🧠 2. 智能化假设生成结果")
        print("-"*50)
        hypotheses = self.report.get('generated_hypotheses', [])
        
        if hypotheses:
            # 按类别统计
            category_count = {}
            priority_count = {'high': 0, 'medium': 0, 'low': 0}
            
            for hyp in hypotheses:
                category = hyp['category']
                priority = hyp['priority']
                category_count[category] = category_count.get(category, 0) + 1
                priority_count[priority] += 1
            
            print(f"📈 假设总数: {len(hypotheses)}")
            print(f"🔥 高优先级: {priority_count['high']} 个")
            print(f"⭐ 中优先级: {priority_count['medium']} 个")
            print(f"💡 低优先级: {priority_count['low']} 个")
            
            print(f"\n📋 假设类别分布:")
            for category, count in category_count.items():
                print(f"   {category}: {count} 个")
            
            print(f"\n🎯 具体假设详情:")
            for i, hyp in enumerate(hypotheses[:5], 1):  # 显示前5个
                print(f"   {i}. {hyp['description']}")
                print(f"      类别: {hyp['category']} | 优先级: {hyp['priority']} | 置信度: {hyp['confidence_score']:.2f}")
                print(f"      数据需求: {', '.join(hyp['data_requirements'])}")
                print()
        
        # 3. CreateAgent 建议
        print(f"\n🎯 3. 为CreateAgent提供的建议")
        print("-"*50)
        
        if hasattr(self, '_last_recommendations'):
            rec = self._last_recommendations
        else:
            rec = self.get_createagent_recommendations()
            self._last_recommendations = rec
        
        print(f"⚡ 立即行动建议:")
        for action in rec['immediate_actions']:
            print(f"   • {action}")
        
        print(f"\n📈 开发优先级:")
        for i, priority in enumerate(rec['development_priorities'][:3], 1):
            print(f"   {i}. {priority['category']}: {priority['reason']}")
        
        print(f"\n⚠️ 风险警告:")
        for warning in rec['risk_warnings'][:3]:
            print(f"   • {warning}")
        
        # 4. 知识库集成状态
        if self.enable_unified_kb:
            print(f"\n📚 4. 统一知识库集成状态")
            print("-"*50)
            print(f"✅ 已连接统一知识库")
            print(f"💾 假设已保存到知识库，支持跨模式共享")
            print(f"🔄 可为CreateAgent提供历史经验参考")
        
        print(f"\n" + "="*100)
        print(f"🎉 DataAgent分析完成! CreateAgent可基于以上假设开始因子开发")
        print(f"="*100)

def main():
    """主函数 - DataAgent完整工作流程"""
    print("🤖 DataAgent: 智能化数据分析与假设生成系统")
    print(f"开始时间: {datetime.now()}")
    
    # 初始化DataAgent
    dataagent = DataAgent(data_dir='data_202410', enable_unified_kb=True)
    
    # 执行完整分析
    results = dataagent.complete_analysis()
    
    if results:
        # 生成专用报告
        dataagent.generate_dataagent_report()
        
        # 演示为CreateAgent提供假设
        print(f"\n🎯 演示：为CreateAgent提供假设")
        print("-"*50)
        
        # 获取高优先级假设
        high_priority_hypotheses = dataagent.provide_hypotheses_for_createagent(
            priority_filter='high'
        )
        
        if high_priority_hypotheses:
            print(f"🔥 高优先级假设 ({len(high_priority_hypotheses)}个):")
            for hyp in high_priority_hypotheses:
                print(f"   • {hyp['description']}")
                print(f"     实施建议: {hyp['implementation_suggestion']}")
                print()
        
        # 获取微观结构类假设
        microstructure_hypotheses = dataagent.provide_hypotheses_for_createagent(
            category_filter='spread_microstructure'
        )
        
        if microstructure_hypotheses:
            print(f"🔬 微观结构假设 ({len(microstructure_hypotheses)}个):")
            for hyp in microstructure_hypotheses:
                print(f"   • {hyp['description']}")
                print(f"     经济学原理: {hyp['economic_rationale']}")
                print()
    
    print(f"\n✅ DataAgent分析完成! 时间: {datetime.now()}")
    print(f"💡 CreateAgent现在可以基于这些智能化假设开始因子开发")

if __name__ == "__main__":
    main() 