#!/usr/bin/env python3
# free signals: https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""
因子相似度检索系统
基于TF-IDF向量化和余弦相似度的因子推荐系统
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import json
from datetime import datetime
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

class FactorDatabase:
    """因子数据库管理类"""
    
    def __init__(self):
        self.factors_db = []
        self.factor_index = {}
        self._initialize_sample_factors()
    
    def _initialize_sample_factors(self):
        """初始化示例因子数据库"""
        sample_factors = [
            {
                'factor_id': 'F001',
                'factor_name': 'RSV5动量因子',
                'category': '技术指标',
                'subcategory': '动量类',
                'description': '基于5日相对强弱值的动量因子，衡量价格在近期区间中的相对位置',
                'formula': '(收盘价 - 5日最低价) / (5日最高价 - 5日最低价)',
                'frequency': '分钟级',
                'data_requirement': '高开低收价格数据',
                'market_type': '股票',
                'performance_metrics': {'IC': 0.035, 'IR': 1.2, 'turnover': 0.45},
                'keywords': ['动量', '相对强弱', 'RSV', '短期趋势', '技术指标']
            },
            {
                'factor_id': 'F002',
                'factor_name': 'VWAP偏离度',
                'category': '价量因子',
                'subcategory': '价格偏离',
                'description': '当前价格相对于成交量加权平均价格的偏离程度，反映价格偏离均衡的状态',
                'formula': '(当前价格 - VWAP) / VWAP',
                'frequency': '分钟级',
                'data_requirement': '价格和成交量数据',
                'market_type': '股票',
                'performance_metrics': {'IC': 0.028, 'IR': 0.9, 'turnover': 0.3},
                'keywords': ['VWAP', '价格偏离', '成交量加权', '均值回归', '流动性']
            },
            {
                'factor_id': 'F003',
                'factor_name': '订单簿失衡因子',
                'category': '微观结构',
                'subcategory': '订单流',
                'description': '基于买卖盘订单量差异计算的失衡指标，反映市场买卖压力不平衡程度',
                'formula': '(买盘总量 - 卖盘总量) / (买盘总量 + 卖盘总量)',
                'frequency': '高频',
                'data_requirement': '多档订单簿数据',
                'market_type': '股票',
                'performance_metrics': {'IC': 0.042, 'IR': 1.5, 'turnover': 0.8},
                'keywords': ['订单簿', '失衡', '买卖压力', '微观结构', '高频交易']
            },
            {
                'factor_id': 'F004',
                'factor_name': '分钟波动率',
                'category': '风险因子',
                'subcategory': '波动率',
                'description': '基于分钟级收益率计算的短期波动率指标，用于衡量价格变动的剧烈程度',
                'formula': 'std(分钟收益率, window=20)',
                'frequency': '分钟级',
                'data_requirement': '收盘价数据',
                'market_type': '股票',
                'performance_metrics': {'IC': -0.025, 'IR': -0.8, 'turnover': 0.25},
                'keywords': ['波动率', '风险', '标准差', '价格变动', '风险管理']
            },
            {
                'factor_id': 'F005',
                'factor_name': 'RSI超买超卖',
                'category': '技术指标',
                'subcategory': '超买超卖',
                'description': '相对强弱指数，通过比较上涨和下跌幅度来判断股票的超买超卖状态',
                'formula': '100 - (100 / (1 + RS))，其中RS=平均上涨幅度/平均下跌幅度',
                'frequency': '分钟级',
                'data_requirement': '收盘价数据',
                'market_type': '股票',
                'performance_metrics': {'IC': 0.018, 'IR': 0.6, 'turnover': 0.4},
                'keywords': ['RSI', '超买', '超卖', '相对强弱', '技术分析']
            },
            {
                'factor_id': 'F006',
                'factor_name': '成交量突破因子',
                'category': '价量因子',
                'subcategory': '成交量异常',
                'description': '当前成交量相对于历史平均成交量的突破程度，识别异常交易活跃度',
                'formula': '当前成交量 / 历史20期平均成交量',
                'frequency': '分钟级',
                'data_requirement': '成交量数据',
                'market_type': '股票',
                'performance_metrics': {'IC': 0.032, 'IR': 1.0, 'turnover': 0.5},
                'keywords': ['成交量', '突破', '异常', '交易活跃度', '流动性冲击']
            },
            {
                'factor_id': 'F007',
                'factor_name': '价格动量',
                'category': '技术指标',
                'subcategory': '动量类',
                'description': '基于价格变化率的动量指标，捕捉价格趋势的强度和方向',
                'formula': '(当前价格 - N期前价格) / N期前价格',
                'frequency': '分钟级',
                'data_requirement': '收盘价数据',
                'market_type': '股票',
                'performance_metrics': {'IC': 0.029, 'IR': 1.1, 'turnover': 0.6},
                'keywords': ['动量', '价格变化', '趋势', '收益率', '动量效应']
            },
            {
                'factor_id': 'F008',
                'factor_name': '买卖价差因子',
                'category': '微观结构',
                'subcategory': '流动性',
                'description': '基于买一卖一价差的流动性指标，反映市场的流动性和交易成本',
                'formula': '(卖一价 - 买一价) / 中间价',
                'frequency': '高频',
                'data_requirement': '一档订单簿数据',
                'market_type': '股票',
                'performance_metrics': {'IC': -0.015, 'IR': -0.5, 'turnover': 0.2},
                'keywords': ['买卖价差', '流动性', '交易成本', '市场冲击', 'bid-ask spread']
            },
            {
                'factor_id': 'F009',
                'factor_name': '布林带位置',
                'category': '技术指标',
                'subcategory': '均值回归',
                'description': '价格在布林带中的相对位置，用于判断价格的超买超卖状态',
                'formula': '(当前价格 - 布林带下轨) / (布林带上轨 - 布林带下轨)',
                'frequency': '分钟级',
                'data_requirement': '收盘价数据',
                'market_type': '股票',
                'performance_metrics': {'IC': 0.022, 'IR': 0.7, 'turnover': 0.35},
                'keywords': ['布林带', '均值回归', '价格通道', '统计套利', '技术分析']
            },
            {
                'factor_id': 'F010',
                'factor_name': '自相关因子',
                'category': '时间序列',
                'subcategory': '序列相关',
                'description': '价格序列的自相关系数，反映价格变动的持续性或反转性',
                'formula': 'corr(return_t, return_t-k)',
                'frequency': '分钟级',
                'data_requirement': '收益率时间序列',
                'market_type': '股票',
                'performance_metrics': {'IC': 0.012, 'IR': 0.4, 'turnover': 0.3},
                'keywords': ['自相关', '序列相关', '持续性', '反转', '时间序列分析']
            }
        ]
        
        # 加载到数据库
        for factor in sample_factors:
            self.add_factor(factor)
    
    def add_factor(self, factor_info: Dict):
        """添加因子到数据库"""
        factor_id = factor_info['factor_id']
        self.factors_db.append(factor_info)
        self.factor_index[factor_id] = len(self.factors_db) - 1
    
    def get_factor(self, factor_id: str) -> Dict:
        """根据ID获取因子信息"""
        if factor_id in self.factor_index:
            index = self.factor_index[factor_id]
            return self.factors_db[index]
        return None
    
    def get_all_factors(self) -> List[Dict]:
        """获取所有因子"""
        return self.factors_db
    
    def search_by_category(self, category: str) -> List[Dict]:
        """按类别搜索因子"""
        return [f for f in self.factors_db if f['category'] == category]
    
    def save_to_file(self, filename: str):
        """保存数据库到文件"""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.factors_db, f, ensure_ascii=False, indent=2)
    
    def load_from_file(self, filename: str):
        """从文件加载数据库"""
        with open(filename, 'r', encoding='utf-8') as f:
            self.factors_db = json.load(f)
        
        # 重建索引
        self.factor_index = {}
        for i, factor in enumerate(self.factors_db):
            self.factor_index[factor['factor_id']] = i

class FactorVectorizer:
    """因子文本向量化类"""
    
    def __init__(self, max_features=1000, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words=None,  # 中文无内置停用词
            lowercase=False,  # 保持中文原样
            token_pattern=r'(?u)\b\w+\b'  # 支持中文分词
        )
        self.feature_matrix = None
        self.factor_texts = []
        self.factor_ids = []
    
    def _extract_text_features(self, factor_info: Dict) -> str:
        """从因子信息中提取文本特征"""
        text_parts = []
        
        # 基本信息
        text_parts.append(factor_info.get('factor_name', ''))
        text_parts.append(factor_info.get('category', ''))
        text_parts.append(factor_info.get('subcategory', ''))
        text_parts.append(factor_info.get('description', ''))
        text_parts.append(factor_info.get('frequency', ''))
        text_parts.append(factor_info.get('market_type', ''))
        
        # 关键词（重复添加增加权重）
        keywords = factor_info.get('keywords', [])
        for keyword in keywords:
            text_parts.extend([keyword] * 2)  # 关键词重复2次增加权重
        
        # 公式描述
        formula = factor_info.get('formula', '')
        if formula:
            text_parts.append(formula)
        
        return ' '.join(text_parts)
    
    def fit_transform(self, factors_db: List[Dict]):
        """训练向量化模型并转换"""
        self.factor_texts = []
        self.factor_ids = []
        
        for factor in factors_db:
            text = self._extract_text_features(factor)
            self.factor_texts.append(text)
            self.factor_ids.append(factor['factor_id'])
        
        # 训练TF-IDF模型
        self.feature_matrix = self.vectorizer.fit_transform(self.factor_texts)
        
        return self.feature_matrix
    
    def transform_query(self, query: str):
        """转换查询文本为向量"""
        if self.vectorizer is None:
            raise ValueError("需要先调用fit_transform训练模型")
        
        return self.vectorizer.transform([query])
    
    def get_feature_names(self):
        """获取特征名称"""
        return self.vectorizer.get_feature_names_out()

class FactorSimilarityCalculator:
    """因子相似度计算类"""
    
    def __init__(self, vectorizer: FactorVectorizer):
        self.vectorizer = vectorizer
        self.similarity_matrix = None
    
    def compute_similarity_matrix(self):
        """计算因子间的相似度矩阵"""
        if self.vectorizer.feature_matrix is None:
            raise ValueError("需要先进行向量化")
        
        self.similarity_matrix = cosine_similarity(self.vectorizer.feature_matrix)
        return self.similarity_matrix
    
    def find_similar_factors(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """根据查询找到最相似的因子"""
        # 转换查询为向量
        query_vector = self.vectorizer.transform_query(query)
        
        # 计算与所有因子的相似度
        similarities = cosine_similarity(query_vector, self.vectorizer.feature_matrix)[0]
        
        # 获取top k最相似的因子
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            factor_id = self.vectorizer.factor_ids[idx]
            similarity_score = similarities[idx]
            results.append((factor_id, similarity_score))
        
        return results
    
    def find_similar_to_factor(self, factor_id: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """找到与指定因子最相似的其他因子"""
        if self.similarity_matrix is None:
            self.compute_similarity_matrix()
        
        try:
            factor_idx = self.vectorizer.factor_ids.index(factor_id)
        except ValueError:
            raise ValueError(f"因子 {factor_id} 不存在")
        
        similarities = self.similarity_matrix[factor_idx]
        
        # 排除自己，获取top k
        top_indices = np.argsort(similarities)[::-1][1:top_k+1]  # [1:] 排除自己
        
        results = []
        for idx in top_indices:
            similar_factor_id = self.vectorizer.factor_ids[idx]
            similarity_score = similarities[idx]
            results.append((similar_factor_id, similarity_score))
        
        return results

class FactorRecommendationSystem:
    """因子推荐系统主类"""
    
    def __init__(self):
        self.database = FactorDatabase()
        self.vectorizer = FactorVectorizer()
        self.similarity_calculator = None
        self.is_trained = False
    
    def train(self):
        """训练推荐系统"""
        print("🔧 训练因子推荐系统...")
        
        # 获取所有因子
        all_factors = self.database.get_all_factors()
        print(f"📊 加载了 {len(all_factors)} 个因子")
        
        # 向量化
        self.vectorizer.fit_transform(all_factors)
        print("✅ 完成TF-IDF向量化")
        
        # 初始化相似度计算器
        self.similarity_calculator = FactorSimilarityCalculator(self.vectorizer)
        self.similarity_calculator.compute_similarity_matrix()
        print("✅ 完成相似度矩阵计算")
        
        self.is_trained = True
        print("🎉 训练完成!")
    
    def search_factors(self, query: str, top_k: int = 5) -> List[Dict]:
        """基于查询搜索相似因子"""
        if not self.is_trained:
            self.train()
        
        # 获取相似因子
        similar_factors = self.similarity_calculator.find_similar_factors(query, top_k)
        
        # 获取详细信息
        results = []
        for factor_id, similarity_score in similar_factors:
            factor_info = self.database.get_factor(factor_id)
            if factor_info:
                factor_info['similarity_score'] = similarity_score
                results.append(factor_info)
        
        return results
    
    def recommend_similar_factors(self, factor_id: str, top_k: int = 5) -> List[Dict]:
        """推荐与指定因子相似的其他因子"""
        if not self.is_trained:
            self.train()
        
        # 获取相似因子
        similar_factors = self.similarity_calculator.find_similar_to_factor(factor_id, top_k)
        
        # 获取详细信息
        results = []
        for similar_factor_id, similarity_score in similar_factors:
            factor_info = self.database.get_factor(similar_factor_id)
            if factor_info:
                factor_info['similarity_score'] = similarity_score
                results.append(factor_info)
        
        return results
    
    def print_search_results(self, results: List[Dict], query: str = ""):
        """打印搜索结果"""
        if query:
            print(f"\n🔍 查询: '{query}'")
        
        print(f"📋 找到 {len(results)} 个相关因子:")
        print("="*80)
        
        for i, factor in enumerate(results, 1):
            score = factor.get('similarity_score', 0)
            print(f"{i}. 【{factor['factor_id']}】{factor['factor_name']}")
            print(f"   📈 类别: {factor['category']} - {factor['subcategory']}")
            print(f"   📊 相似度: {score:.4f}")
            print(f"   💡 描述: {factor['description']}")
            print(f"   📝 公式: {factor['formula']}")
            print(f"   🏷️  关键词: {', '.join(factor['keywords'])}")
            if 'performance_metrics' in factor:
                metrics = factor['performance_metrics']
                print(f"   📈 性能: IC={metrics.get('IC', 'N/A')}, IR={metrics.get('IR', 'N/A')}")
            print("-"*60)
    
    def add_new_factor(self, factor_info: Dict):
        """添加新因子并重新训练"""
        self.database.add_factor(factor_info)
        print(f"✅ 添加新因子: {factor_info['factor_name']}")
        
        # 重新训练
        self.is_trained = False
        self.train()

def demo_factor_recommendation():
    """演示因子推荐系统"""
    print("🎯 因子相似度检索系统演示")
    print("="*80)
    
    # 初始化推荐系统
    recommender = FactorRecommendationSystem()
    
    # 训练系统
    recommender.train()
    
    print(f"\n📚 数据库包含因子:")
    all_factors = recommender.database.get_all_factors()
    for factor in all_factors:
        print(f"   {factor['factor_id']}: {factor['factor_name']}")
    
    # 测试查询搜索
    test_queries = [
        "动量因子",
        "成交量异常检测",
        "订单簿微观结构",
        "波动率风险管理",
        "超买超卖技术指标"
    ]
    
    for query in test_queries:
        print(f"\n" + "="*80)
        results = recommender.search_factors(query, top_k=3)
        recommender.print_search_results(results, query)
    
    # 测试相似因子推荐
    print(f"\n" + "="*80)
    print(f"🔗 基于因子F001(RSV5动量因子)的相似推荐:")
    similar_results = recommender.recommend_similar_factors('F001', top_k=3)
    recommender.print_search_results(similar_results)
    
    # 添加新因子测试
    print(f"\n" + "="*80)
    new_factor = {
        'factor_id': 'F011',
        'factor_name': 'MACD信号',
        'category': '技术指标',
        'subcategory': '趋势跟踪',
        'description': 'MACD指标的信号线交叉，用于识别趋势变化点',
        'formula': 'MACD = EMA12 - EMA26, Signal = EMA(MACD, 9)',
        'frequency': '分钟级',
        'data_requirement': '收盘价数据',
        'market_type': '股票',
        'performance_metrics': {'IC': 0.025, 'IR': 0.8, 'turnover': 0.4},
        'keywords': ['MACD', '信号线', '趋势', '技术分析', '移动平均']
    }
    
    recommender.add_new_factor(new_factor)
    
    # 测试新因子的相似推荐
    print(f"🆕 基于新添加因子F011的相似推荐:")
    new_similar = recommender.recommend_similar_factors('F011', top_k=3)
    recommender.print_search_results(new_similar)

if __name__ == "__main__":
    demo_factor_recommendation() 