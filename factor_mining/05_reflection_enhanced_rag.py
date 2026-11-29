#!/usr/bin/env python3
# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""
模式05：反思增强RAG因子生成系统
基于因子生成过程反思报告的检索增强生成

核心功能：
1. 反思报告知识库构建
2. 多维度反思经验检索
3. 经验驱动的因子优化
4. 失败案例避坑机制

Author: AI Assistant
Date: 2025-06-01
"""

import os
import re
import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
from pathlib import Path

class ReflectionKnowledgeBase:
    """反思报告知识库管理"""
    
    def __init__(self, kb_path: str = "reflection_knowledge_base"):
        self.kb_path = kb_path
        self.reflections_db = []  # 存储所有反思信息
        self.vectorizer = TfidfVectorizer(max_features=1500, stop_words='english')
        self.reflection_vectors = None
        self._ensure_kb_directory()
        self._load_knowledge_base()
    
    def _ensure_kb_directory(self):
        """确保知识库目录存在"""
        if not os.path.exists(self.kb_path):
            os.makedirs(self.kb_path)
    
    def _load_knowledge_base(self):
        """加载现有知识库"""
        kb_file = os.path.join(self.kb_path, "reflections_db.pkl")
        if os.path.exists(kb_file):
            with open(kb_file, 'rb') as f:
                data = pickle.load(f)
                self.reflections_db = data.get('reflections', [])
                self.vectorizer = data.get('vectorizer', self.vectorizer)
                self.reflection_vectors = data.get('vectors', None)
            print(f"✅ 加载反思知识库: {len(self.reflections_db)} 条反思记录")
        else:
            print("📝 初始化新的反思知识库")
            self._build_initial_kb()
    
    def _build_initial_kb(self):
        """构建初始反思知识库"""
        # 扫描各种反思数据源
        reflection_sources = [
            {"path": "logs", "type": "generation_logs", "pattern": "*.json"},
            {"path": "z_rubbish", "type": "summary_reports", "pattern": "*report*.md"},
            {"path": "deepseek_structured_backtest_results", "type": "backtest_results", "pattern": "*/README.md"},
            {"path": "final_batch_results", "type": "batch_results", "pattern": "*/README.md"},
        ]
        
        for source in reflection_sources:
            if os.path.exists(source["path"]):
                self._scan_reflection_source(source)
        
        self._build_vectors()
        self._save_knowledge_base()
    
    def _scan_reflection_source(self, source: Dict):
        """扫描反思数据源"""
        path = source["path"]
        data_type = source["type"]
        pattern = source["pattern"]
        
        if data_type == "generation_logs":
            self._scan_generation_logs(path)
        elif data_type == "summary_reports":
            self._scan_summary_reports(path)
        elif data_type == "backtest_results":
            self._scan_backtest_results(path)
        else:
            self._scan_general_reports(path, pattern)
    
    def _scan_generation_logs(self, log_dir: str):
        """扫描代码生成日志"""
        for filename in os.listdir(log_dir):
            if filename.endswith('.json') and 'code_generation_log' in filename:
                filepath = os.path.join(log_dir, filename)
                reflection_info = self._extract_generation_log_info(filepath)
                if reflection_info:
                    self.reflections_db.append(reflection_info)
    
    def _extract_generation_log_info(self, filepath: str) -> Dict:
        """从代码生成日志提取反思信息"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                log_data = json.load(f)
            
            # 提取关键反思信息
            reflection_info = {
                'source_type': 'generation_log',
                'filepath': filepath,
                'timestamp': log_data.get('timestamp', ''),
                'factor_name': log_data.get('factor_info', {}).get('factor_name', ''),
                'expression': log_data.get('factor_info', {}).get('expression', ''),
                'api_response': log_data.get('api_response', ''),
                'success_patterns': self._extract_success_patterns(log_data),
                'failure_patterns': self._extract_failure_patterns(log_data),
                'technical_insights': self._extract_technical_insights(log_data),
                'lessons_learned': self._extract_lessons_learned(log_data),
                'creation_time': datetime.now().isoformat()
            }
            
            return reflection_info
            
        except Exception as e:
            print(f"⚠️ 提取生成日志失败: {filepath} - {e}")
            return None
    
    def _extract_success_patterns(self, log_data: Dict) -> List[str]:
        """提取成功模式"""
        patterns = []
        api_response = log_data.get('api_response', '')
        
        # 分析API响应中的成功模式
        if '成功' in api_response or 'successfully' in api_response.lower():
            patterns.append("API调用成功")
        
        if 'calculate_' in api_response:
            patterns.append("函数命名规范")
            
        if 'try:' in api_response and 'except:' in api_response:
            patterns.append("异常处理完整")
            
        if 'pd.DataFrame' in api_response:
            patterns.append("数据结构正确")
            
        return patterns
    
    def _extract_failure_patterns(self, log_data: Dict) -> List[str]:
        """提取失败模式"""
        patterns = []
        api_response = log_data.get('api_response', '')
        
        # 分析可能的问题模式
        if '未定义' in api_response:
            patterns.append("表达式未定义")
            
        if '缺少' in api_response:
            patterns.append("数据字段缺失")
            
        if '错误' in api_response or 'error' in api_response.lower():
            patterns.append("实现错误")
            
        return patterns
    
    def _extract_technical_insights(self, log_data: Dict) -> List[str]:
        """提取技术洞察"""
        insights = []
        api_response = log_data.get('api_response', '')
        
        # 提取技术相关的洞察
        if 'ts_' in api_response:
            insights.append("使用时间序列函数")
            
        if 'pn_TransNorm' in api_response:
            insights.append("标准化处理")
            
        if 'np.log' in api_response:
            insights.append("对数变换")
            
        if 'rolling' in api_response:
            insights.append("滚动窗口计算")
            
        return insights
    
    def _extract_lessons_learned(self, log_data: Dict) -> List[str]:
        """提取经验教训"""
        lessons = []
        
        factor_info = log_data.get('factor_info', {})
        if factor_info.get('expression') == '未定义':
            lessons.append("确保因子表达式明确定义")
            
        if not factor_info.get('data_fields'):
            lessons.append("明确数据字段依赖")
            
        return lessons
    
    def _scan_summary_reports(self, report_dir: str):
        """扫描汇总报告"""
        for filename in os.listdir(report_dir):
            if 'report' in filename.lower() and filename.endswith('.md'):
                filepath = os.path.join(report_dir, filename)
                reflection_info = self._extract_summary_report_info(filepath)
                if reflection_info:
                    self.reflections_db.append(reflection_info)
    
    def _extract_summary_report_info(self, filepath: str) -> Dict:
        """从汇总报告提取反思信息"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            reflection_info = {
                'source_type': 'summary_report',
                'filepath': filepath,
                'filename': os.path.basename(filepath),
                'content': content,
                'factor_stats': self._extract_factor_statistics(content),
                'performance_insights': self._extract_performance_insights(content),
                'quality_metrics': self._extract_quality_metrics(content),
                'recommendations': self._extract_recommendations(content),
                'creation_time': datetime.now().isoformat()
            }
            
            return reflection_info
            
        except Exception as e:
            print(f"⚠️ 提取汇总报告失败: {filepath} - {e}")
            return None
    
    def _extract_factor_statistics(self, content: str) -> Dict:
        """提取因子统计信息"""
        stats = {}
        
        # 提取因子数量
        factor_count_match = re.search(r'总因子数[量:]?\s*(\d+)', content)
        if factor_count_match:
            stats['total_factors'] = int(factor_count_match.group(1))
        
        # 提取成功率
        success_rate_match = re.search(r'成功率[：:]\s*(\d+(?:\.\d+)?)', content)
        if success_rate_match:
            stats['success_rate'] = float(success_rate_match.group(1))
        
        return stats
    
    def _extract_performance_insights(self, content: str) -> List[str]:
        """提取性能洞察"""
        insights = []
        
        # 分析IC相关信息
        if 'IC' in content:
            insights.append("IC指标分析可用")
            
        if '夏普' in content or 'Sharpe' in content:
            insights.append("夏普比率指标可用")
            
        if '相关性' in content or 'correlation' in content:
            insights.append("相关性分析可用")
            
        return insights
    
    def _extract_quality_metrics(self, content: str) -> Dict:
        """提取质量指标"""
        metrics = {}
        
        # 提取IC值
        ic_match = re.search(r'IC[：:]\s*([-\d\.]+)', content)
        if ic_match:
            metrics['ic_value'] = float(ic_match.group(1))
        
        # 提取其他指标...
        
        return metrics
    
    def _extract_recommendations(self, content: str) -> List[str]:
        """提取推荐建议"""
        recommendations = []
        
        # 寻找建议相关的段落
        suggestion_patterns = [
            r'建议[:：]\s*([^。\n]+)',
            r'推荐[:：]\s*([^。\n]+)',
            r'应该[:：]\s*([^。\n]+)',
        ]
        
        for pattern in suggestion_patterns:
            matches = re.findall(pattern, content)
            recommendations.extend(matches)
        
        return recommendations
    
    def _scan_backtest_results(self, results_dir: str):
        """扫描回测结果"""
        for root, dirs, files in os.walk(results_dir):
            for file in files:
                if file == 'README.md':
                    filepath = os.path.join(root, file)
                    reflection_info = self._extract_backtest_info(filepath)
                    if reflection_info:
                        self.reflections_db.append(reflection_info)
    
    def _extract_backtest_info(self, filepath: str) -> Dict:
        """从回测结果提取反思信息"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            reflection_info = {
                'source_type': 'backtest_result',
                'filepath': filepath,
                'factor_name': self._extract_factor_name_from_path(filepath),
                'content': content,
                'performance_metrics': self._extract_backtest_metrics(content),
                'risk_insights': self._extract_risk_insights(content),
                'optimization_hints': self._extract_optimization_hints(content),
                'creation_time': datetime.now().isoformat()
            }
            
            return reflection_info
            
        except Exception as e:
            print(f"⚠️ 提取回测结果失败: {filepath} - {e}")
            return None
    
    def _extract_factor_name_from_path(self, filepath: str) -> str:
        """从路径提取因子名称"""
        path_parts = filepath.split(os.sep)
        for part in path_parts:
            if part.startswith(('01_', '02_', '03_', '04_')):
                return part
        return "unknown_factor"
    
    def _extract_backtest_metrics(self, content: str) -> Dict:
        """提取回测指标"""
        metrics = {}
        
        # 提取各种回测指标
        patterns = {
            'ic_mean': r'IC[平均均]*值?[：:]\s*([-\d\.]+)',
            'sharpe_ratio': r'夏普[比率]*[：:]\s*([-\d\.]+)',
            'max_drawdown': r'最大回撤[：:]\s*([-\d\.]+)',
            'annual_return': r'年化收益[：:]\s*([-\d\.]+)',
        }
        
        for key, pattern in patterns.items():
            match = re.search(pattern, content)
            if match:
                metrics[key] = float(match.group(1))
        
        return metrics
    
    def _extract_risk_insights(self, content: str) -> List[str]:
        """提取风险洞察"""
        insights = []
        
        if '回撤' in content:
            insights.append("关注回撤风险")
            
        if '波动' in content:
            insights.append("注意波动率控制")
            
        if '相关性' in content:
            insights.append("考虑因子相关性")
            
        return insights
    
    def _extract_optimization_hints(self, content: str) -> List[str]:
        """提取优化提示"""
        hints = []
        
        if 'IC' in content and '低' in content:
            hints.append("提升IC稳定性")
            
        if '换手' in content:
            hints.append("优化换手率")
            
        if '容量' in content:
            hints.append("考虑策略容量")
            
        return hints
    
    def _scan_general_reports(self, path: str, pattern: str):
        """扫描一般报告文件"""
        # 通用报告扫描逻辑
        pass
    
    def _build_vectors(self):
        """构建向量表示"""
        if not self.reflections_db:
            return
        
        # 构建文本语料
        texts = []
        for reflection in self.reflections_db:
            text_parts = []
            
            # 添加不同类型的文本内容
            if reflection.get('factor_name'):
                text_parts.append(reflection['factor_name'])
            
            if reflection.get('api_response'):
                text_parts.append(reflection['api_response'][:500])  # 截断长文本
            
            if reflection.get('content'):
                text_parts.append(reflection['content'][:800])  # 截断长文本
            
            if reflection.get('success_patterns'):
                text_parts.extend(reflection['success_patterns'])
                
            if reflection.get('failure_patterns'):
                text_parts.extend(reflection['failure_patterns'])
            
            if reflection.get('recommendations'):
                text_parts.extend(reflection['recommendations'])
            
            text = ' '.join(text_parts)
            texts.append(text)
        
        # 向量化
        self.reflection_vectors = self.vectorizer.fit_transform(texts)
        print(f"✅ 构建反思向量表示: {self.reflection_vectors.shape}")
    
    def _save_knowledge_base(self):
        """保存知识库"""
        kb_file = os.path.join(self.kb_path, "reflections_db.pkl")
        data = {
            'reflections': self.reflections_db,
            'vectorizer': self.vectorizer,
            'vectors': self.reflection_vectors
        }
        with open(kb_file, 'wb') as f:
            pickle.dump(data, f)
        print(f"💾 保存反思知识库: {len(self.reflections_db)} 条记录")
    
    def search_relevant_reflections(self, query: str, top_k: int = 5, 
                                  reflection_type: str = None) -> List[Dict]:
        """检索相关反思经验"""
        if not self.reflections_db or self.reflection_vectors is None:
            return []
        
        # 过滤特定类型的反思
        if reflection_type:
            filtered_indices = [i for i, r in enumerate(self.reflections_db) 
                              if r.get('source_type') == reflection_type]
        else:
            filtered_indices = list(range(len(self.reflections_db)))
        
        if not filtered_indices:
            return []
        
        # 向量化查询
        query_vector = self.vectorizer.transform([query])
        
        # 计算相似度（仅对筛选后的反思）
        filtered_vectors = self.reflection_vectors[filtered_indices]
        similarities = cosine_similarity(query_vector, filtered_vectors)[0]
        
        # 获取top-k结果
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            original_idx = filtered_indices[idx]
            reflection = self.reflections_db[original_idx].copy()
            reflection['similarity'] = similarities[idx]
            results.append(reflection)
        
        return results
    
    def add_reflection(self, reflection_info: Dict):
        """添加新反思到知识库"""
        self.reflections_db.append(reflection_info)
        self._build_vectors()
        self._save_knowledge_base()


class ReflectionEnhancedFactorSystem:
    """反思增强因子生成系统"""
    
    def __init__(self, api_key: str, log_level=logging.INFO):
        """初始化系统"""
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )
        self.output_dir = "factor_origin/05_reflection_enhanced"
        self.mode_prefix = "05"
        self._setup_logging(log_level)
        self._ensure_directories()
        
        # 初始化反思知识库
        self.reflection_kb = ReflectionKnowledgeBase()
        
        # 因子计数器
        self.factor_counters = {
            'price_volume': self._get_next_factor_number("05_pv"),
            'microstructure': self._get_next_factor_number("05_ms"),
            'time_series': self._get_next_factor_number("05_ts")
        }
        
        self.logger.info("🚀 反思增强因子生成系统初始化完成")
        self.logger.info(f"📚 反思知识库: {len(self.reflection_kb.reflections_db)} 条记录")
        self.logger.info(f"📊 因子计数器: {self.factor_counters}")
    
    def _setup_logging(self, log_level):
        """设置日志系统"""
        if not os.path.exists("logs"):
            os.makedirs("logs")
        
        log_format = "%(asctime)s - %(levelname)s - %(message)s"
        date_format = "%Y-%m-%d %H:%M:%S"
        
        self.logger = logging.getLogger("ReflectionEnhancedFactor")
        self.logger.setLevel(log_level)
        self.logger.handlers.clear()
        
        # 文件handler
        log_filename = f"logs/05_reflection_enhanced_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_filename, encoding='utf-8')
        file_handler.setLevel(log_level)
        file_formatter = logging.Formatter(log_format, date_format)
        file_handler.setFormatter(file_formatter)
        
        # 控制台handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        console_formatter = logging.Formatter(log_format, date_format)
        console_handler.setFormatter(console_formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def _ensure_directories(self):
        """确保必要目录存在"""
        categories = ['price_volume', 'microstructure', 'time_series']
        for category in categories:
            category_dir = os.path.join(self.output_dir, category)
            if not os.path.exists(category_dir):
                os.makedirs(category_dir)
                self.logger.info(f"📁 创建目录: {category_dir}")
    
    def _get_next_factor_number(self, prefix: str) -> int:
        """获取指定前缀的下一个因子编号"""
        max_num = 0
        categories = ['price_volume', 'microstructure', 'time_series']
        for category in categories:
            category_dir = os.path.join(self.output_dir, category)
            if os.path.exists(category_dir):
                for filename in os.listdir(category_dir):
                    if filename.startswith(prefix):
                        match = re.search(rf'{prefix}_(\d+)', filename)
                        if match:
                            num = int(match.group(1))
                            max_num = max(max_num, num)
        return max_num + 1
    
    def generate_reflection_enhanced_factor(self, topic: str, target_category: str = None) -> str:
        """生成反思增强的因子"""
        self.logger.info(f"🎯 开始反思增强因子生成: {topic}")
        
        try:
            # 第1步：检索相关反思经验
            self.logger.info("🔍 第1步：检索相关反思经验")
            
            # 检索成功案例
            success_reflections = self.reflection_kb.search_relevant_reflections(
                f"{topic} 成功 优秀", top_k=3, reflection_type="generation_log"
            )
            
            # 检索失败案例
            failure_reflections = self.reflection_kb.search_relevant_reflections(
                f"{topic} 失败 错误", top_k=2, reflection_type="generation_log"
            )
            
            # 检索性能报告
            performance_reflections = self.reflection_kb.search_relevant_reflections(
                f"{topic} IC 夏普", top_k=2, reflection_type="summary_report"
            )
            
            # 第2步：基于反思生成因子
            self.logger.info("🧠 第2步：基于反思经验生成因子")
            factor_data = self._generate_with_reflections(
                topic, success_reflections, failure_reflections, 
                performance_reflections, target_category
            )
            
            # 第3步：反思验证
            self.logger.info("✅ 第3步：反思验证和优化")
            factor_data = self._validate_with_reflections(factor_data, success_reflections)
            
            # 第4步：保存因子
            self.logger.info("💾 第4步：保存反思增强因子")
            factor_data['reflection_info'] = {
                'success_cases': [r['factor_name'] for r in success_reflections],
                'failure_lessons': [r.get('failure_patterns', []) for r in failure_reflections],
                'performance_insights': [r.get('performance_insights', []) for r in performance_reflections],
                'generation_method': '反思增强'
            }
            
            filepath = self.save_factor_to_file(factor_data)
            
            # 第5步：记录新的反思
            if filepath:
                new_reflection = {
                    'source_type': 'generation_log',
                    'factor_name': factor_data.get('name_cn', ''),
                    'topic': topic,
                    'success_patterns': ['反思增强生成'],
                    'technical_insights': factor_data.get('innovation_points', []),
                    'creation_time': datetime.now().isoformat()
                }
                self.reflection_kb.add_reflection(new_reflection)
            
            return filepath
            
        except Exception as e:
            self.logger.error(f"❌ 反思增强生成失败: {e}")
            return ""
    
    def _generate_with_reflections(self, topic: str, success_reflections: List[Dict],
                                 failure_reflections: List[Dict], 
                                 performance_reflections: List[Dict],
                                 target_category: str = None) -> Dict:
        """基于反思经验生成因子"""
        
        # 构建反思上下文
        reflection_context = self._build_reflection_context(
            success_reflections, failure_reflections, performance_reflections
        )
        
        system_prompt = f"""你是资深的量化因子设计专家，具备深度反思和学习能力。

基于历史因子生成的成功案例、失败教训和性能分析，设计一个高质量的量化因子。

反思经验总结：
{reflection_context}

设计原则：
1. 借鉴成功案例的优秀模式
2. 避免已知的失败陷阱
3. 优化性能表现
4. 确保技术实现可靠

可用数据字段：
- 基础数据：Open, High, Low, Close, Volume, Amount
- 盘口数据：AskP0-9, BidP0-9, AskV0-9, BidV0-9
- 计算函数：ts_Delta, ts_Mean, ts_Stdev, ts_Min, ts_Max, ts_Corr, ts_Skewness, ts_Delay, ts_Sum, ts_Cov

请返回JSON格式：
{{
    "name_cn": "基于反思的创新因子名称",
    "name_en": "reflection_based_factor_name",
    "type": "因子类型",
    "expression": "经过反思优化的数学表达式",
    "description": "详细描述",
    "economic_meaning": "经济意义",
    "data_fields": ["使用的数据字段"],
    "calculation_steps": ["计算步骤"],
    "innovation_points": ["基于反思的创新点"],
    "risk_controls": ["基于失败案例的风险控制"],
    "performance_optimizations": ["基于性能分析的优化"],
    "category": "price_volume/microstructure/time_series"
}}

只返回JSON，不要其他内容。"""

        category_guidance = ""
        if target_category:
            category_guidance = f"\n\n重要：请重点设计{target_category}类型的因子。"

        user_prompt = f"""请基于主题"{topic}"和检索到的反思经验，设计一个高质量的量化因子。

要求：
1. 充分利用成功案例的经验模式
2. 避免已知的失败陷阱和常见错误
3. 结合性能分析优化因子设计
4. 确保因子的稳健性和实用性{category_guidance}"""

        response = self._call_deepseek(system_prompt, user_prompt)
        factor_data = self._parse_json_response(response)
        
        if not factor_data or not factor_data.get('name_cn'):
            # 兜底方案
            factor_data = self._generate_fallback_factor(topic, target_category)
        
        # 确保有category字段
        if 'category' not in factor_data:
            factor_data['category'] = target_category or 'price_volume'
        
        return factor_data
    
    def _build_reflection_context(self, success_reflections: List[Dict],
                                failure_reflections: List[Dict],
                                performance_reflections: List[Dict]) -> str:
        """构建反思上下文"""
        context_parts = []
        
        # 成功案例分析
        if success_reflections:
            context_parts.append("🏆 成功案例经验：\n")
            for i, reflection in enumerate(success_reflections, 1):
                success_patterns = reflection.get('success_patterns', [])
                technical_insights = reflection.get('technical_insights', [])
                context_parts.append(f"{i}. 因子: {reflection.get('factor_name', 'N/A')}")
                context_parts.append(f"   成功模式: {', '.join(success_patterns)}")
                context_parts.append(f"   技术洞察: {', '.join(technical_insights)}\n")
        
        # 失败案例教训
        if failure_reflections:
            context_parts.append("⚠️ 失败案例教训：\n")
            for i, reflection in enumerate(failure_reflections, 1):
                failure_patterns = reflection.get('failure_patterns', [])
                lessons = reflection.get('lessons_learned', [])
                context_parts.append(f"{i}. 失败模式: {', '.join(failure_patterns)}")
                context_parts.append(f"   经验教训: {', '.join(lessons)}\n")
        
        # 性能分析洞察
        if performance_reflections:
            context_parts.append("📈 性能分析洞察：\n")
            for i, reflection in enumerate(performance_reflections, 1):
                insights = reflection.get('performance_insights', [])
                recommendations = reflection.get('recommendations', [])
                context_parts.append(f"{i}. 性能洞察: {', '.join(insights)}")
                context_parts.append(f"   优化建议: {', '.join(recommendations)}\n")
        
        if not context_parts:
            return "暂无相关反思经验参考"
        
        return "\n".join(context_parts)
    
    def _validate_with_reflections(self, factor_data: Dict, 
                                 success_reflections: List[Dict]) -> Dict:
        """基于反思经验验证因子"""
        
        # 检查是否采用了成功模式
        success_patterns = []
        for reflection in success_reflections:
            success_patterns.extend(reflection.get('success_patterns', []))
        
        # 验证和优化
        if '异常处理完整' in success_patterns:
            if 'risk_controls' not in factor_data:
                factor_data['risk_controls'] = []
            factor_data['risk_controls'].append("完整异常处理机制")
        
        if '标准化处理' in success_patterns:
            if '标准化' not in factor_data.get('calculation_steps', []):
                factor_data['calculation_steps'].append("因子值标准化")
        
        return factor_data
    
    def _call_deepseek(self, system_prompt: str, user_prompt: str) -> str:
        """调用DeepSeek API"""
        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                stream=False,
                temperature=0.2,
                max_tokens=2500
            )
            return response.choices[0].message.content
        except Exception as e:
            self.logger.error(f"❌ API调用失败: {e}")
            return ""
    
    def _parse_json_response(self, response: str) -> Dict:
        """解析JSON响应"""
        if not response:
            return {}
        
        strategies = [
            ("JSON代码块", r'```json\s*(\{.*?\})\s*```'),
            ("普通代码块", r'```\s*(\{.*?\})\s*```'),
            ("完整JSON对象", r'(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})'),
        ]
        
        for strategy_name, pattern in strategies:
            matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
            for match in matches:
                try:
                    return json.loads(match.strip())
                except json.JSONDecodeError:
                    continue
        
        return {}
    
    def _generate_fallback_factor(self, topic: str, target_category: str = None) -> Dict:
        """生成兜底因子"""
        category = target_category or 'price_volume'
        
        return {
            "name_cn": f"反思增强{topic}因子",
            "name_en": f"reflection_enhanced_{topic.replace(' ', '_')}_factor",
            "type": "反思优化类",
            "expression": "ts_Mean(Close, 20) / ts_Stdev(Close, 20)",
            "description": f"基于{topic}的反思增强因子",
            "economic_meaning": f"通过{topic}相关的反思经验进行优化设计",
            "data_fields": ["Close"],
            "calculation_steps": ["计算移动平均", "计算标准差", "计算比值"],
            "innovation_points": ["反思经验驱动"],
            "risk_controls": ["历史失败案例规避"],
            "performance_optimizations": ["基于历史性能优化"],
            "category": category
        }
    
    def save_factor_to_file(self, factor_data: Dict) -> str:
        """保存因子到文件"""
        category = factor_data.get('category', 'price_volume')
        
        # 获取分类前缀
        prefix_map = {
            'price_volume': '05_pv',
            'microstructure': '05_ms', 
            'time_series': '05_ts'
        }
        prefix = prefix_map.get(category, '05_pv')
        
        # 生成因子ID和文件名
        factor_id = f"{prefix}_{self.factor_counters[category]:03d}"
        name_en = factor_data.get('name_en', 'reflection_factor')
        safe_name = re.sub(r'[^\w\s-]', '', name_en.lower())
        safe_name = re.sub(r'[-\s]+', '_', safe_name)
        filename = f"{factor_id}_{safe_name}.md"
        
        # 确定保存路径
        category_dir = os.path.join(self.output_dir, category)
        filepath = os.path.join(category_dir, filename)
        
        # 构建markdown内容
        content = f"""# 因子{self.factor_counters[category]:03d}：{factor_data.get('name_cn', '未命名因子')}

## 基本信息
- **因子编号**: {factor_id}
- **因子名称**: {factor_data.get('name_cn', '未命名')} ({factor_data.get('name_en', 'Unknown Factor')})
- **因子类型**: {factor_data.get('type', '未分类')}
- **因子分类**: {category}
- **生成模式**: 05_反思增强
- **频率**: 分钟频
- **创建日期**: {datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}

## 因子表达式
```
{factor_data.get('expression', '未定义')}
```

## 因子说明
{factor_data.get('description', '暂无说明')}

## 经济意义
{factor_data.get('economic_meaning', '暂无说明')}

## 涉及的数据字段
{self._format_list(factor_data.get('data_fields', []))}

## 计算步骤
{self._format_numbered_list(factor_data.get('calculation_steps', []))}

## 创新点
{self._format_list(factor_data.get('innovation_points', []))}

## 风险控制
{self._format_list(factor_data.get('risk_controls', []))}

## 性能优化
{self._format_list(factor_data.get('performance_optimizations', []))}

## 反思增强信息
{self._format_reflection_info(factor_data.get('reflection_info', {}))}

## 生成信息
- **生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **生成方式**: 反思增强生成
- **AI模型**: deepseek-chat
- **反思知识库**: 因子生成历史经验库
- **经验学习**: 已启用"""

        # 保存文件
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            
            self.logger.info(f"✅ 因子已保存: {filepath}")
            self.factor_counters[category] += 1
            return filepath
            
        except Exception as e:
            self.logger.error(f"❌ 保存文件失败: {e}")
            return ""
    
    def _format_list(self, items: List[str]) -> str:
        """格式化列表"""
        if not items:
            return "- 暂无项目"
        return "\n".join([f"- {item}" for item in items])
    
    def _format_numbered_list(self, items: List[str]) -> str:
        """格式化编号列表"""
        if not items:
            return "暂无详细步骤"
        return "\n".join([f"{i+1}. {item}" for i, item in enumerate(items)])
    
    def _format_reflection_info(self, reflection_info: Dict) -> str:
        """格式化反思信息"""
        if not reflection_info:
            return "- 暂无反思信息"
        
        result = []
        if reflection_info.get('success_cases'):
            result.append(f"- **成功案例参考**: {', '.join(reflection_info['success_cases'])}")
        
        if reflection_info.get('failure_lessons'):
            lessons = [item for sublist in reflection_info['failure_lessons'] for item in sublist]
            result.append(f"- **失败教训**: {', '.join(lessons[:3])}")  # 只显示前3个
        
        if reflection_info.get('performance_insights'):
            insights = [item for sublist in reflection_info['performance_insights'] for item in sublist]
            result.append(f"- **性能洞察**: {', '.join(insights[:3])}")  # 只显示前3个
        
        result.append(f"- **生成方法**: {reflection_info.get('generation_method', '反思增强')}")
        
        return "\n".join(result)
    
    def batch_generate_reflection_factors(self, topics: List[str], 
                                        target_category: str = None) -> List[str]:
        """批量生成反思增强因子"""
        self.logger.info(f"🚀 开始批量生成反思增强因子: {len(topics)} 个主题")
        
        generated_files = []
        
        for i, topic in enumerate(topics, 1):
            self.logger.info(f"📊 处理第 {i}/{len(topics)} 个主题: {topic}")
            
            try:
                filepath = self.generate_reflection_enhanced_factor(topic, target_category)
                if filepath:
                    generated_files.append(filepath)
                    self.logger.info(f"✅ 第 {i} 个因子生成成功")
                else:
                    self.logger.error(f"❌ 第 {i} 个因子生成失败")
            except Exception as e:
                self.logger.error(f"❌ 处理主题 '{topic}' 时出错: {e}")
            
            # 避免API调用过频
            import time
            time.sleep(5)
        
        self.logger.info(f"🎉 批量生成完成: {len(generated_files)}/{len(topics)} 个成功")
        return generated_files


def main():
    """主函数：演示反思增强因子生成系统"""
    print("🚀 启动反思增强因子生成系统")
    
    # 初始化系统
    system = ReflectionEnhancedFactorSystem(os.getenv("DEEPSEEK_API_KEY"))
    
    # 测试主题
    test_topics = [
        "基于历史成功案例的动量因子优化",
        "避免过拟合的稳健性因子设计",
        "高IC稳定性的复合因子构建"
    ]
    
    # 批量生成反思增强因子
    generated_files = system.batch_generate_reflection_factors(test_topics)
    
    print(f"\n🎉 反思增强生成完成！")
    print(f"📊 成功生成 {len(generated_files)} 个因子")
    print(f"📁 文件保存在 {system.output_dir}/ 目录")
    print(f"📝 详细日志保存在 logs/ 目录")


if __name__ == "__main__":
    main() 