#!/usr/bin/env python3
# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""
模式04：RAG增强因子生成系统
集成检索增强生成(RAG)和因子生成反思模块

核心功能：
1. 因子知识库构建与检索
2. 历史因子经验学习
3. 因子生成反思与优化
4. 多轮迭代改进机制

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

class FactorKnowledgeBase:
    """因子知识库管理"""
    
    def __init__(self, kb_path: str = "factor_knowledge_base"):
        self.kb_path = kb_path
        self.factors_db = []  # 存储所有因子信息
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.factor_vectors = None
        self._ensure_kb_directory()
        self._load_knowledge_base()
    
    def _ensure_kb_directory(self):
        """确保知识库目录存在"""
        if not os.path.exists(self.kb_path):
            os.makedirs(self.kb_path)
    
    def _load_knowledge_base(self):
        """加载现有知识库"""
        kb_file = os.path.join(self.kb_path, "factors_db.pkl")
        if os.path.exists(kb_file):
            with open(kb_file, 'rb') as f:
                data = pickle.load(f)
                self.factors_db = data.get('factors', [])
                self.vectorizer = data.get('vectorizer', self.vectorizer)
                self.factor_vectors = data.get('vectors', None)
            print(f"✅ 加载知识库: {len(self.factors_db)} 个因子")
        else:
            print("📝 初始化新的因子知识库")
            self._build_initial_kb()
    
    def _build_initial_kb(self):
        """构建初始知识库"""
        # 扫描现有因子文件
        factor_dirs = [
            "factor_origin/01_literature",
            "factor_origin/02_expert", 
            "factor_origin/03_multi_agent"
        ]
        
        for base_dir in factor_dirs:
            if os.path.exists(base_dir):
                self._scan_factor_directory(base_dir)
        
        self._build_vectors()
        self._save_knowledge_base()
    
    def _scan_factor_directory(self, directory: str):
        """扫描因子目录"""
        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.endswith('.md'):
                    filepath = os.path.join(root, file)
                    factor_info = self._extract_factor_info(filepath)
                    if factor_info:
                        self.factors_db.append(factor_info)
    
    def _extract_factor_info(self, filepath: str) -> Dict:
        """从markdown文件提取因子信息"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 提取关键信息
            factor_info = {
                'filepath': filepath,
                'filename': os.path.basename(filepath),
                'content': content,
                'name': self._extract_field(content, '因子名称'),
                'expression': self._extract_field(content, '因子表达式|表达式'),
                'description': self._extract_field(content, '因子说明|描述'),
                'economic_meaning': self._extract_field(content, '经济意义|经济含义'),
                'category': self._infer_category(filepath),
                'creation_time': datetime.now().isoformat()
            }
            
            return factor_info
            
        except Exception as e:
            print(f"⚠️ 提取因子信息失败: {filepath} - {e}")
            return None
    
    def _extract_field(self, content: str, field_pattern: str) -> str:
        """从内容中提取特定字段"""
        pattern = rf'(?:{field_pattern})[：:]\s*(.+?)(?=\n\n|\n#|$)'
        match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return ""
    
    def _infer_category(self, filepath: str) -> str:
        """推断因子分类"""
        if 'price_volume' in filepath or 'pv' in filepath:
            return 'price_volume'
        elif 'microstructure' in filepath or 'ms' in filepath:
            return 'microstructure'
        elif 'time_series' in filepath or 'ts' in filepath:
            return 'time_series'
        return 'unknown'
    
    def _build_vectors(self):
        """构建向量表示"""
        if not self.factors_db:
            return
        
        # 构建文本语料
        texts = []
        for factor in self.factors_db:
            text = f"{factor['name']} {factor['description']} {factor['economic_meaning']}"
            texts.append(text)
        
        # 向量化
        self.factor_vectors = self.vectorizer.fit_transform(texts)
        print(f"✅ 构建向量表示: {self.factor_vectors.shape}")
    
    def _save_knowledge_base(self):
        """保存知识库"""
        kb_file = os.path.join(self.kb_path, "factors_db.pkl")
        data = {
            'factors': self.factors_db,
            'vectorizer': self.vectorizer,
            'vectors': self.factor_vectors
        }
        with open(kb_file, 'wb') as f:
            pickle.dump(data, f)
        print(f"💾 保存知识库: {len(self.factors_db)} 个因子")
    
    def search_similar_factors(self, query: str, top_k: int = 5) -> List[Dict]:
        """检索相似因子"""
        if not self.factors_db or self.factor_vectors is None:
            return []
        
        # 向量化查询
        query_vector = self.vectorizer.transform([query])
        
        # 计算相似度
        similarities = cosine_similarity(query_vector, self.factor_vectors)[0]
        
        # 获取top-k结果
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            factor = self.factors_db[idx].copy()
            factor['similarity'] = similarities[idx]
            results.append(factor)
        
        return results
    
    def add_factor(self, factor_info: Dict):
        """添加新因子到知识库"""
        self.factors_db.append(factor_info)
        self._build_vectors()
        self._save_knowledge_base()


class FactorReflectionModule:
    """因子生成反思模块"""
    
    def __init__(self, client: OpenAI, logger: logging.Logger):
        self.client = client
        self.logger = logger
        self.reflection_history = []
    
    def reflect_on_factor(self, factor_data: Dict, similar_factors: List[Dict]) -> Dict:
        """对生成的因子进行反思"""
        self.logger.info("🤔 开始因子反思分析")
        
        system_prompt = """你是资深的量化因子评估专家。请对生成的因子进行深度反思和评估。

评估维度：
1. 创新性：与现有因子的差异化程度
2. 可行性：技术实现的可操作性
3. 经济意义：金融逻辑的合理性
4. 预期效果：因子的潜在表现
5. 风险点：可能存在的问题

请返回JSON格式的反思结果：
{
    "innovation_score": "创新性评分(1-10)",
    "feasibility_score": "可行性评分(1-10)", 
    "economic_logic_score": "经济逻辑评分(1-10)",
    "overall_score": "综合评分(1-10)",
    "strengths": ["优势点1", "优势点2"],
    "weaknesses": ["不足点1", "不足点2"],
    "improvement_suggestions": ["改进建议1", "改进建议2"],
    "risk_warnings": ["风险提示1", "风险提示2"],
    "comparison_with_existing": "与现有因子的对比分析",
    "recommendation": "推荐意见(accept/modify/reject)"
}

只返回JSON，不要其他内容。"""

        # 构建相似因子信息
        similar_info = ""
        if similar_factors:
            similar_info = "\n相似的现有因子：\n"
            for i, factor in enumerate(similar_factors[:3], 1):
                similar_info += f"{i}. {factor['name']}: {factor['description'][:100]}...\n"
        
        user_prompt = f"""请评估以下新生成的因子：

因子名称：{factor_data.get('name_cn', '')}
因子表达式：{factor_data.get('expression', '')}
因子描述：{factor_data.get('description', '')}
经济意义：{factor_data.get('economic_meaning', '')}
{similar_info}

请进行全面的反思评估。"""

        response = self._call_deepseek(system_prompt, user_prompt)
        reflection = self._parse_json_response(response)
        
        if reflection:
            self.reflection_history.append({
                'factor_name': factor_data.get('name_cn', ''),
                'reflection': reflection,
                'timestamp': datetime.now().isoformat()
            })
            self.logger.info(f"✅ 反思完成，综合评分: {reflection.get('overall_score', 'N/A')}")
        
        return reflection
    
    def suggest_improvements(self, factor_data: Dict, reflection: Dict) -> Dict:
        """基于反思结果提出改进建议"""
        if reflection.get('recommendation') != 'modify':
            return factor_data
        
        self.logger.info("🔧 生成因子改进版本")
        
        system_prompt = """你是量化因子优化专家。基于反思评估结果，对因子进行优化改进。

优化原则：
1. 保持核心思想不变
2. 改进技术实现
3. 增强经济逻辑
4. 降低实现风险

请返回改进后的因子JSON：
{
    "name_cn": "改进后的中文名称",
    "name_en": "改进后的英文名称",
    "expression": "优化后的表达式",
    "description": "改进后的描述",
    "economic_meaning": "增强的经济意义",
    "improvement_notes": ["改进说明1", "改进说明2"],
    "optimization_rationale": "优化理由"
}

只返回JSON，不要其他内容。"""

        improvements = reflection.get('improvement_suggestions', [])
        weaknesses = reflection.get('weaknesses', [])
        
        user_prompt = f"""请优化以下因子：

原始因子：
- 名称：{factor_data.get('name_cn', '')}
- 表达式：{factor_data.get('expression', '')}
- 描述：{factor_data.get('description', '')}

反思评估：
- 综合评分：{reflection.get('overall_score', '')}
- 不足之处：{'; '.join(weaknesses)}
- 改进建议：{'; '.join(improvements)}

请生成优化版本。"""

        response = self._call_deepseek(system_prompt, user_prompt)
        improved_factor = self._parse_json_response(response)
        
        if improved_factor:
            # 合并原始信息
            for key in factor_data:
                if key not in improved_factor:
                    improved_factor[key] = factor_data[key]
            
            improved_factor['is_improved'] = True
            improved_factor['original_version'] = factor_data
            self.logger.info("✅ 因子优化完成")
        
        return improved_factor or factor_data
    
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
                max_tokens=2000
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


class RAGEnhancedFactorSystem:
    """RAG增强因子生成系统"""
    
    def __init__(self, api_key: str, log_level=logging.INFO):
        """初始化系统"""
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )
        self.output_dir = "factor_origin/04_rag_enhanced"
        self.mode_prefix = "04"
        self._setup_logging(log_level)
        self._ensure_directories()
        
        # 初始化核心模块
        self.knowledge_base = FactorKnowledgeBase()
        self.reflection_module = FactorReflectionModule(self.client, self.logger)
        
        # 因子计数器
        self.factor_counters = {
            'price_volume': self._get_next_factor_number("04_pv"),
            'microstructure': self._get_next_factor_number("04_ms"),
            'time_series': self._get_next_factor_number("04_ts")
        }
        
        self.logger.info("🚀 RAG增强因子生成系统初始化完成")
        self.logger.info(f"📚 知识库: {len(self.knowledge_base.factors_db)} 个因子")
        self.logger.info(f"📊 因子计数器: {self.factor_counters}")
    
    def _setup_logging(self, log_level):
        """设置日志系统"""
        if not os.path.exists("logs"):
            os.makedirs("logs")
        
        log_format = "%(asctime)s - %(levelname)s - %(message)s"
        date_format = "%Y-%m-%d %H:%M:%S"
        
        self.logger = logging.getLogger("RAGEnhancedFactor")
        self.logger.setLevel(log_level)
        self.logger.handlers.clear()
        
        # 文件handler
        log_filename = f"logs/04_rag_enhanced_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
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
    
    def generate_rag_enhanced_factor(self, topic: str, target_category: str = None) -> str:
        """生成RAG增强的因子"""
        self.logger.info(f"🎯 开始RAG增强因子生成: {topic}")
        
        try:
            # 第1步：知识检索
            self.logger.info("📚 第1步：检索相关因子知识")
            similar_factors = self.knowledge_base.search_similar_factors(topic, top_k=5)
            
            # 第2步：增强生成
            self.logger.info("🧠 第2步：基于检索结果生成因子")
            factor_data = self._generate_with_rag(topic, similar_factors, target_category)
            
            # 第3步：反思评估
            self.logger.info("🤔 第3步：因子反思评估")
            reflection = self.reflection_module.reflect_on_factor(factor_data, similar_factors)
            
            # 第4步：迭代改进
            if reflection.get('recommendation') == 'modify':
                self.logger.info("🔧 第4步：因子迭代改进")
                factor_data = self.reflection_module.suggest_improvements(factor_data, reflection)
            
            # 第5步：保存因子
            self.logger.info("💾 第5步：保存增强因子")
            factor_data['rag_info'] = {
                'similar_factors': [f['name'] for f in similar_factors],
                'reflection': reflection,
                'generation_method': 'RAG增强'
            }
            
            filepath = self.save_factor_to_file(factor_data)
            
            # 第6步：更新知识库
            if filepath:
                self.knowledge_base.add_factor({
                    'filepath': filepath,
                    'name': factor_data.get('name_cn', ''),
                    'description': factor_data.get('description', ''),
                    'economic_meaning': factor_data.get('economic_meaning', ''),
                    'category': factor_data.get('category', 'unknown'),
                    'creation_time': datetime.now().isoformat()
                })
            
            return filepath
            
        except Exception as e:
            self.logger.error(f"❌ RAG增强生成失败: {e}")
            return ""
    
    def _generate_with_rag(self, topic: str, similar_factors: List[Dict], target_category: str = None) -> Dict:
        """基于RAG生成因子"""
        
        # 构建检索上下文
        rag_context = self._build_rag_context(similar_factors)
        
        system_prompt = f"""你是顶级的量化因子设计专家，具备深度学习和创新能力。

基于检索到的相关因子知识，设计一个创新的量化因子。

检索上下文：
{rag_context}

设计原则：
1. 借鉴现有因子的优秀思路
2. 避免简单重复，追求创新
3. 确保经济逻辑合理
4. 技术实现可行

可用数据字段：
- 基础数据：Open, High, Low, Close, Volume, Amount
- 盘口数据：AskP0-9, BidP0-9, AskV0-9, BidV0-9
- 计算函数：ts_Delta, ts_Mean, ts_Stdev, ts_Min, ts_Max, ts_Corr, ts_Skewness, ts_Delay, ts_Sum, ts_Cov

请返回JSON格式：
{{
    "name_cn": "创新因子中文名称",
    "name_en": "innovative_factor_english_name",
    "type": "因子类型",
    "expression": "数学表达式",
    "description": "详细描述",
    "economic_meaning": "经济意义",
    "data_fields": ["使用的数据字段"],
    "calculation_steps": ["计算步骤"],
    "innovation_points": ["创新点"],
    "applications": ["应用场景"],
    "category": "price_volume/microstructure/time_series"
}}

只返回JSON，不要其他内容。"""

        category_guidance = ""
        if target_category:
            category_guidance = f"\n\n重要：请重点设计{target_category}类型的因子。"

        user_prompt = f"""请基于主题"{topic}"和检索到的相关因子知识，设计一个创新的量化因子。

要求：
1. 充分利用检索到的相关因子经验
2. 在现有基础上进行创新改进
3. 避免与现有因子过度相似
4. 确保因子的实用性和可解释性{category_guidance}"""

        response = self._call_deepseek(system_prompt, user_prompt)
        factor_data = self._parse_json_response(response)
        
        if not factor_data or not factor_data.get('name_cn'):
            # 兜底方案
            factor_data = self._generate_fallback_factor(topic, target_category)
        
        # 确保有category字段
        if 'category' not in factor_data:
            factor_data['category'] = target_category or 'price_volume'
        
        return factor_data
    
    def _build_rag_context(self, similar_factors: List[Dict]) -> str:
        """构建RAG检索上下文"""
        if not similar_factors:
            return "暂无相关因子参考"
        
        context = "相关因子知识：\n\n"
        for i, factor in enumerate(similar_factors, 1):
            context += f"{i}. 因子名称：{factor['name']}\n"
            context += f"   表达式：{factor['expression'][:100]}...\n"
            context += f"   描述：{factor['description'][:150]}...\n"
            context += f"   经济意义：{factor['economic_meaning'][:100]}...\n"
            context += f"   相似度：{factor['similarity']:.3f}\n\n"
        
        return context
    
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
                temperature=0.3,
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
            "name_cn": f"RAG增强{topic}因子",
            "name_en": f"rag_enhanced_{topic.replace(' ', '_')}_factor",
            "type": "综合类",
            "expression": "ts_Mean(Close, 20) / ts_Stdev(Close, 20)",
            "description": f"基于{topic}的RAG增强因子",
            "economic_meaning": f"通过{topic}相关的市场信息进行量化分析",
            "data_fields": ["Close"],
            "calculation_steps": ["计算移动平均", "计算标准差", "计算比值"],
            "innovation_points": ["RAG增强生成"],
            "applications": ["因子研究"],
            "category": category
        }
    
    def save_factor_to_file(self, factor_data: Dict) -> str:
        """保存因子到文件"""
        category = factor_data.get('category', 'price_volume')
        
        # 获取分类前缀
        prefix_map = {
            'price_volume': '04_pv',
            'microstructure': '04_ms', 
            'time_series': '04_ts'
        }
        prefix = prefix_map.get(category, '04_pv')
        
        # 生成因子ID和文件名
        factor_id = f"{prefix}_{self.factor_counters[category]:03d}"
        name_en = factor_data.get('name_en', 'rag_factor')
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
- **生成模式**: 04_RAG增强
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

## 应用场景
{self._format_list(factor_data.get('applications', []))}

## RAG增强信息
{self._format_rag_info(factor_data.get('rag_info', {}))}

## 生成信息
- **生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **生成方式**: RAG增强生成
- **AI模型**: deepseek-chat
- **知识库**: 因子历史经验库
- **反思模块**: 已启用"""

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
    
    def _format_rag_info(self, rag_info: Dict) -> str:
        """格式化RAG信息"""
        if not rag_info:
            return "- 暂无RAG信息"
        
        result = []
        if rag_info.get('similar_factors'):
            result.append(f"- **参考因子**: {', '.join(rag_info['similar_factors'])}")
        
        reflection = rag_info.get('reflection', {})
        if reflection:
            result.append(f"- **反思评分**: {reflection.get('overall_score', 'N/A')}")
            result.append(f"- **推荐意见**: {reflection.get('recommendation', 'N/A')}")
        
        result.append(f"- **生成方法**: {rag_info.get('generation_method', 'RAG增强')}")
        
        return "\n".join(result)
    
    def batch_generate_rag_factors(self, topics: List[str], target_category: str = None) -> List[str]:
        """批量生成RAG增强因子"""
        self.logger.info(f"🚀 开始批量生成RAG增强因子: {len(topics)} 个主题")
        
        generated_files = []
        
        for i, topic in enumerate(topics, 1):
            self.logger.info(f"📊 处理第 {i}/{len(topics)} 个主题: {topic}")
            
            try:
                filepath = self.generate_rag_enhanced_factor(topic, target_category)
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
    """主函数：演示RAG增强因子生成系统"""
    print("🚀 启动RAG增强因子生成系统")
    
    # 初始化系统
    system = RAGEnhancedFactorSystem(os.getenv("DEEPSEEK_API_KEY"))
    
    # 测试主题
    test_topics = [
        "基于机器学习的动态因子权重调整",
        "多资产相关性的时变特征捕捉",
        "高频数据中的异常交易行为识别"
    ]
    
    # 批量生成RAG增强因子
    generated_files = system.batch_generate_rag_factors(test_topics)
    
    print(f"\n🎉 RAG增强生成完成！")
    print(f"📊 成功生成 {len(generated_files)} 个因子")
    print(f"📁 文件保存在 {system.output_dir}/ 目录")
    print(f"📝 详细日志保存在 logs/ 目录")


if __name__ == "__main__":
    main() 