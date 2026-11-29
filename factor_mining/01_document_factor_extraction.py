#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模式01：智能文档因子提取系统 (Vector Search + 统一知识库增强)
基于ChromaDB向量数据库检索与统一知识库的智能因子提取系统
Author: System Enhanced
Date: 2024-12-22 (统一知识库版)
"""

import os
import re
import json
import logging
import sqlite3
import hashlib
import tempfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from openai import OpenAI

# ChromaDB 相关导入
try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    print("❌ ChromaDB 未安装，使用统一知识库作为后备")

# 导入统一知识库
from unified_knowledge_base import (
    get_unified_knowledge_base, 
    create_factor_entry_from_data,
    UnifiedFactorEntry,
    ReflectionLogEntry
)

@dataclass
class FactorCandidate:
    """因子候选"""
    concept: str
    description: str
    market_context: str
    data_feasibility: str
    confidence_score: float
    source_chunks: List[str]
    
@dataclass
class ExtractionResult:
    """提取结果"""
    total_candidates: int
    successful_extractions: int
    failed_extractions: int
    average_confidence: float
    processing_time: float

class EnhancedDocumentFactorExtractor:
    """增强版文档因子提取器 (ChromaDB + 统一知识库)"""
    
    def __init__(self, api_key: str, chroma_path: str = "./chroma_factor_db", log_level=logging.INFO):
        """初始化系统"""
        self.client = OpenAI(
            api_key=api_key, 
            base_url="https://api.deepseek.com"
        )
        self.chroma_path = chroma_path
        self.output_dir = "factor_origin/01_document_extraction"
        self.mode_prefix = "01"
        self._setup_logging(log_level)
        self._ensure_directories()
        
        # 初始化向量数据库
        self._setup_vector_database()
        
        # 初始化统一知识库
        self.unified_kb = get_unified_knowledge_base()
        
        # 获取下一个因子编号
        self.factor_counter = self._get_next_factor_number("01")
        
        kb_stats = self.unified_kb.get_statistics()
        self.logger.info("📚 智能文档因子提取系统初始化完成 (ChromaDB + 统一知识库)")
        self.logger.info(f"🔍 ChromaDB状态: {'已连接' if hasattr(self, 'collection') else '未连接'}")
        self.logger.info(f"📊 统一知识库统计: {kb_stats}")
        self.logger.info(f"📈 下一个因子编号: {self.mode_prefix}_factor_{self.factor_counter:03d}")
    
    def _setup_logging(self, log_level):
        """设置日志系统"""
        if not os.path.exists("logs"):
            os.makedirs("logs")
        
        log_format = "%(asctime)s - %(levelname)s - %(message)s"
        date_format = "%Y-%m-%d %H:%M:%S"
        
        self.logger = logging.getLogger("DocumentExtractor")
        self.logger.setLevel(log_level)
        self.logger.handlers.clear()
        
        # 文件处理器
        log_filename = f"logs/01_document_extraction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_filename, encoding='utf-8')
        file_handler.setLevel(log_level)
        file_formatter = logging.Formatter(log_format, date_format)
        file_handler.setFormatter(file_formatter)
        
        # 控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        console_formatter = logging.Formatter(log_format, date_format)
        console_handler.setFormatter(console_formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def _ensure_directories(self):
        """确保必要目录存在"""
        directories = [self.output_dir, "logs", self.chroma_path]
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory)
                self.logger.info(f"📁 创建目录: {directory}")
    
    def _setup_vector_database(self):
        """设置向量数据库"""
        if not CHROMADB_AVAILABLE:
            self.logger.warning("⚠️ ChromaDB不可用，将使用统一知识库的向量检索")
            return
        
        try:
            # 初始化ChromaDB客户端
            self.chroma_client = chromadb.PersistentClient(path=self.chroma_path)
            
            # 创建或获取因子集合
            try:
                self.collection = self.chroma_client.get_collection("factor_literature")
                self.logger.info(f"📖 连接到现有文献集合，文档数: {self.collection.count()}")
            except:
                self.collection = self.chroma_client.create_collection(
                    name="factor_literature",
                    metadata={"description": "Quantitative factor literature collection with unified KB enhancement"}
                )
                self.logger.info("📖 创建新的文献集合")
                
        except Exception as e:
            self.logger.error(f"❌ ChromaDB初始化失败: {e}")
            self.logger.info("🔄 将使用统一知识库作为向量检索后备")
    
    def _get_next_factor_number(self, mode_prefix: str) -> int:
        """获取指定模式的下一个因子编号"""
        if not os.path.exists(self.output_dir):
            return 1
        
        existing_files = [f for f in os.listdir(self.output_dir) 
                         if f.startswith(f"{mode_prefix}_factor_")]
        if not existing_files:
            return 1
        
        numbers = []
        for filename in existing_files:
            match = re.search(rf'{mode_prefix}_factor_(\d+)', filename)
            if match:
                numbers.append(int(match.group(1)))
        
        return max(numbers) + 1 if numbers else 1
    
    def add_literature_to_vector_db(self, literature_texts: List[str], metadata_list: List[Dict] = None) -> int:
        """添加文献到向量数据库 (ChromaDB + 统一知识库双重增强)"""
        if not hasattr(self, 'collection'):
            self.logger.warning("⚠️ ChromaDB集合不可用，仅使用统一知识库")
            return 0
        
        added_count = 0
        
        for i, text in enumerate(literature_texts):
            try:
                # 生成文档ID和向量嵌入
                doc_id = f"lit_{hashlib.md5(text.encode()).hexdigest()[:16]}"
                metadata = metadata_list[i] if metadata_list and i < len(metadata_list) else {}
                metadata['source_mode'] = '01_literature'
                metadata['added_time'] = datetime.now().isoformat()
                
                # 添加到ChromaDB
                self.collection.add(
                    documents=[text],
                    metadatas=[metadata],
                    ids=[doc_id]
                )
                
                # 同时记录到统一知识库反思日志
                self.unified_kb.add_reflection_log(
                    factor_id=doc_id,
                    source_mode='01_literature',
                    event_type='creation',
                    event_description=f"Literature document added to vector DB: {text[:100]}...",
                    confidence_impact=0.1,
                    quality_impact=0.1,
                    lessons_learned=[
                        "Vector database enables semantic search across literature",
                        "Literature context enhances factor discovery",
                        "Cross-mode knowledge sharing improves factor quality"
                    ],
                    recommendations=[
                        "Continue building comprehensive literature database",
                        "Regularly update with latest research",
                        "Cross-reference with other modes' factors"
                    ],
                    tags=['literature_addition', 'vector_db', 'knowledge_enhancement'],
                    context={'metadata': metadata, 'text_length': len(text)}
                )
                
                added_count += 1
                self.logger.info(f"📄 已添加文献文档: {doc_id}")
                
            except Exception as e:
                self.logger.error(f"❌ 添加文献失败: {e}")
        
        self.logger.info(f"📚 成功添加 {added_count}/{len(literature_texts)} 篇文献到向量数据库")
        return added_count
    
    def search_relevant_literature(self, query: str, n_results: int = 5) -> List[Dict]:
        """搜索相关文献 (ChromaDB + 统一知识库双重检索)"""
        results = []
        
        # 1. ChromaDB检索
        if hasattr(self, 'collection'):
            try:
                chroma_results = self.collection.query(
                    query_texts=[query],
                    n_results=n_results,
                    include=['documents', 'metadatas', 'distances']
                )
                
                if chroma_results['documents'][0]:
                    for i, (doc, metadata, distance) in enumerate(zip(
                        chroma_results['documents'][0],
                        chroma_results['metadatas'][0],
                        chroma_results['distances'][0]
                    )):
                        results.append({
                            'content': doc,
                            'metadata': metadata,
                            'similarity': 1 - distance,  # 转换为相似度
                            'source': 'chromadb',
                            'rank': i + 1
                        })
                        
                self.logger.info(f"🔍 ChromaDB检索到 {len(results)} 个相关文献")
                
            except Exception as e:
                self.logger.error(f"❌ ChromaDB检索失败: {e}")
        
        # 2. 统一知识库检索作为补充
        try:
            unified_results = self.unified_kb.search_similar_factors(query, top_k=n_results)
            
            # 筛选文献模式的结果
            literature_results = [
                result for result in unified_results 
                if result.get('metadata', {}).get('source_mode') == '01_literature'
            ]
            
            # 添加到结果中，避免重复
            existing_contents = {r['content'] for r in results}
            for result in literature_results:
                content = result.get('description', '') + ' ' + result.get('economic_meaning', '')
                if content.strip() and content not in existing_contents:
                    results.append({
                        'content': content,
                        'metadata': result.get('metadata', {}),
                        'similarity': result['similarity'],
                        'source': 'unified_kb',
                        'rank': len(results) + 1
                    })
            
            self.logger.info(f"🔍 统一知识库补充检索到 {len(literature_results)} 个文献模式结果")
            
        except Exception as e:
            self.logger.error(f"❌ 统一知识库检索失败: {e}")
        
        # 按相似度排序并限制结果数量
        results.sort(key=lambda x: x['similarity'], reverse=True)
        return results[:n_results]
    
    def extract_factors_from_literature_with_unified_kb(self, query: str, max_factors: int = 3) -> List[Dict]:
        """从文献中提取因子 (统一知识库增强版)"""
        self.logger.info(f"🎯 开始统一知识库增强的文献因子提取: {query}")
        
        # 搜索相关文献
        relevant_docs = self.search_relevant_literature(query, n_results=10)
        
        if not relevant_docs:
            self.logger.warning("⚠️ 未找到相关文献")
            return []
        
        # 获取跨模式上下文
        cross_mode_insights = self.unified_kb.get_cross_mode_insights()
        similar_factors = self.unified_kb.search_similar_factors(query, top_k=5)
        
        # 筛选非文献模式的相似因子以避免重复
        non_literature_factors = [
            f for f in similar_factors 
            if f.get('metadata', {}).get('source_mode') != '01_literature'
        ]
        
        system_prompt = f"""You are a senior quantitative researcher with unified knowledge base enhancement, extracting actionable quantitative factors from literature with cross-mode insights.

Unified knowledge base context:
- Total factors: {cross_mode_insights['total_factors']}
- Source distribution: {cross_mode_insights['source_mode_distribution']}
- Non-literature similar factors: {len(non_literature_factors)}
- Average confidence: {cross_mode_insights['average_confidence']:.3f}

Your task:
1. Extract specific, implementable quantitative factors from the literature content
2. Ensure factors are differentiated from existing cross-mode factors
3. Consider practical data availability and implementation feasibility
4. Leverage cross-mode insights for factor enhancement

For each factor extracted, return JSON format:
{{
    "name_cn": "Factor Chinese name",
    "name_en": "Factor_English_Name",
    "type": "Factor type (technical/fundamental/market_microstructure)",
    "expression": "Mathematical expression using available data fields",
    "description": "Detailed factor description",
    "data_fields": ["Required data fields"],
    "calculation_steps": ["Detailed calculation steps"],
    "economic_meaning": "Economic intuition and theoretical foundation",
    "literature_evidence": "Literature support and research evidence",
    "cross_mode_differentiation": "How this factor differs from similar cross-mode factors",
    "applications": ["Application scenarios"],
    "risk_considerations": ["Risk points and limitations"],
    "confidence_score": 0.8,
    "notes": ["Additional notes"]
}}

Available data fields: Open, High, Low, Close, Volume, Amount, AskP0-9, BidP0-9, AskV0-9, BidV0-9
Calculation functions: ts_Delta, ts_Mean, ts_Stdev, ts_Min, ts_Max, ts_Corr, ts_Skewness, ts_Delay, ts_Sum, ts_Cov

Return a JSON array of factors. Each factor should be implementable and differentiated."""

        # 构建包含文献内容和跨模式上下文的提示
        literature_content = self._build_literature_context(relevant_docs[:5])
        cross_mode_context = self._build_cross_mode_context(non_literature_factors)
        
        user_prompt = f"""Extract quantitative factors based on the following literature content and cross-mode insights:

Query focus: {query}

Literature content:
{literature_content}

Cross-mode knowledge base context:
{cross_mode_context}

Please extract up to {max_factors} specific, implementable quantitative factors that:
1. Are clearly supported by the literature
2. Can be implemented with available data fields
3. Are differentiated from existing cross-mode factors
4. Have clear economic intuition and practical application value"""

        response = self._call_deepseek_with_logging(system_prompt, user_prompt)
        
        if response:
            factors_data = self._parse_json_response(response, expect_list=True)
            if factors_data and isinstance(factors_data, list):
                # 添加额外信息
                for factor_data in factors_data:
                    factor_data['extraction_query'] = query
                    factor_data['source_literature'] = [doc['content'][:200] + "..." for doc in relevant_docs[:3]]
                    factor_data['cross_mode_context'] = cross_mode_context
                    factor_data['literature_retrieval_stats'] = {
                        'total_docs_found': len(relevant_docs),
                        'chromadb_results': len([d for d in relevant_docs if d['source'] == 'chromadb']),
                        'unified_kb_results': len([d for d in relevant_docs if d['source'] == 'unified_kb'])
                    }
                
                self.logger.info(f"✅ 成功提取 {len(factors_data)} 个文献因子")
                return factors_data
        
        # 回退方案
        self.logger.warning("⚠️ 使用回退因子提取方案")
        return self._generate_fallback_literature_factors(query, relevant_docs, cross_mode_insights)
    
    def _build_literature_context(self, docs: List[Dict]) -> str:
        """构建文献上下文"""
        context_parts = []
        for i, doc in enumerate(docs, 1):
            context_parts.append(f"Document {i} (similarity: {doc['similarity']:.3f}, source: {doc['source']}):")
            context_parts.append(f"Content: {doc['content'][:500]}...")
            context_parts.append("")
        
        return "\n".join(context_parts)
    
    def _build_cross_mode_context(self, similar_factors: List[Dict]) -> str:
        """构建跨模式上下文"""
        if not similar_factors:
            return "No similar cross-mode factors found"
        
        context_parts = ["Cross-mode similar factors to differentiate from:"]
        for factor in similar_factors[:3]:
            source_mode = factor.get('metadata', {}).get('source_mode', 'unknown')
            context_parts.append(f"- [{source_mode}] {factor['factor_id']} (similarity: {factor['similarity']:.3f})")
            context_parts.append(f"  Description: {factor.get('description', 'N/A')[:100]}...")
        
        return "\n".join(context_parts)
    
    def _generate_fallback_literature_factors(self, query: str, docs: List[Dict], insights: Dict) -> List[Dict]:
        """生成回退文献因子"""
        return [{
            "name_cn": "文献驱动因子 (统一知识库增强)",
            "name_en": "Literature_Driven_Unified_KB_Factor",
            "type": "Literature-based factor with cross-mode enhancement",
            "expression": "ts_Corr(Close, Volume, 20)",
            "description": f"Based on literature search for: {query}",
            "data_fields": ["Close", "Volume"],
            "calculation_steps": ["Calculate price and volume correlation", "Apply cross-mode validation"],
            "economic_meaning": f"Literature-supported factor from query: {query[:100]}",
            "literature_evidence": f"Extracted from {len(docs)} literature documents",
            "cross_mode_differentiation": f"Leverages {insights['total_factors']} cross-mode factors for differentiation",
            "applications": ["Literature-based strategy", "Cross-mode validation"],
            "risk_considerations": ["Requires literature validation", "Check cross-mode similarity"],
            "confidence_score": 0.6,
            "notes": ["Fallback generation", "Requires further validation"],
            "extraction_query": query,
            "source_literature": [doc['content'][:200] + "..." for doc in docs[:3]]
        }]
    
    def _call_deepseek_with_logging(self, system_prompt: str, user_prompt: str) -> str:
        """Call DeepSeek API and record detailed logs"""
        self.logger.info("🔄 Start calling DeepSeek API")
        
        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                stream=False,
                temperature=0.1,
                max_tokens=4000
            )
            
            content = response.choices[0].message.content
            
            self.logger.info("✅ DeepSeek API call successful")
            self.logger.info("="*80)
            self.logger.info("📥 DeepSeek complete response:")
            self.logger.info(content)
            self.logger.info("="*80)
            
            return content
            
        except Exception as e:
            self.logger.error(f"❌ API call failed: {e}")
            return ""
    
    def _parse_json_response(self, response: str, expect_list: bool = False):
        """Parse JSON response"""
        self.logger.info("🔄 Start parsing JSON response")
        
        if expect_list:
            try:
                # Extract JSON array
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                return json.loads(json_str)
            except json.JSONDecodeError as e:
                self.logger.error(f"❌ JSON parsing failed: {e}")
            else:
            try:
                # Extract single JSON object
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                    return json.loads(json_str)
            except json.JSONDecodeError as e:
                self.logger.error(f"❌ JSON parsing failed: {e}")
        
        return None
    
    def save_literature_factor_to_file(self, factor_data: Dict) -> str:
        """保存文献因子到文件 (统一知识库集成版)"""
        factor_id = f"{self.mode_prefix}_factor_{self.factor_counter:03d}"
        
        # 生成安全文件名
        name_en = factor_data.get('name_en', 'literature_factor')
        safe_name = re.sub(r'[^\w\s-]', '', name_en.lower())
        safe_name = re.sub(r'[-\s]+', '_', safe_name)
        filename = f"{factor_id}_{safe_name}.md"
        filepath = os.path.join(self.output_dir, filename)
        
        # 获取统一知识库统计
        kb_stats = self.unified_kb.get_statistics()
        
        # 获取因子相关信息
        extraction_query = factor_data.get('extraction_query', '')
        source_literature = factor_data.get('source_literature', [])
        cross_mode_context = factor_data.get('cross_mode_context', '')
        retrieval_stats = factor_data.get('literature_retrieval_stats', {})
        
        # 构建增强版Markdown内容
        content = f"""# Factor {self.factor_counter:03d}: {factor_data.get('name_cn', 'Unnamed Factor')} (Literature + 统一知识库版)

## Basic Information
- **Factor ID**: {factor_id}
- **Factor Name**: {factor_data.get('name_cn', 'Unnamed')} ({factor_data.get('name_en', 'Unknown Factor')})
- **Factor Type**: {factor_data.get('type', 'Unclassified')}
- **Generation Mode**: 01_Literature_Extraction_Unified_KB
- **Extraction Query**: {extraction_query}
- **Unified KB Version**: v{kb_stats['total_factors']}.{kb_stats['total_reflection_logs']}
- **Frequency**: Minute frequency
- **Creation Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Factor Expression
```
{factor_data.get('expression', 'Undefined')}
```

## Factor Description
{factor_data.get('description', 'No description available')}

## Involved Data Fields
{self._format_list(factor_data.get('data_fields', []), 'data fields')}

## Calculation Logic
{self._format_numbered_list(factor_data.get('calculation_steps', []))}

## Economic Meaning
{factor_data.get('economic_meaning', 'No description available')}

## Literature Evidence (ChromaDB + 统一知识库检索)
{factor_data.get('literature_evidence', 'No literature evidence available')}

## Literature Retrieval Statistics
{self._format_retrieval_stats(retrieval_stats)}

## Source Literature Excerpts
{self._format_source_literature(source_literature)}

## Cross-mode Knowledge Base Context
{cross_mode_context if cross_mode_context else 'No cross-mode context available'}

## Cross-mode Differentiation
{factor_data.get('cross_mode_differentiation', 'No differentiation analysis available')}

## Application Scenarios
{self._format_list(factor_data.get('applications', []), 'application scenarios')}

## Risk Considerations
{self._format_list(factor_data.get('risk_considerations', []), 'risk considerations')}

## Notes
{self._format_list(factor_data.get('notes', []), 'notes')}

## Unified Knowledge Base Integration
本因子生成过程中的统一知识库应用：
- ChromaDB文献向量检索与统一知识库语义搜索双重增强
- 自动检索跨模式相似因子进行差异化分析
- 应用专家、Agent模式的历史经验优化因子设计
- 避免与现有跨模式因子的重复和冲突
- 所有提取过程已记录到统一知识库供跨模式学习

## Generation Information
- **Generation Time**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Generation Method**: Literature Vector Search + 统一知识库增强
- **AI Model**: deepseek-chat
- **Vector Database**: ChromaDB + Unified KB Retrieval
- **Literature Search**: {retrieval_stats.get('total_docs_found', 0)} documents found
- **ChromaDB Results**: {retrieval_stats.get('chromadb_results', 0)}
- **Unified KB Results**: {retrieval_stats.get('unified_kb_results', 0)}
- **Confidence Score**: {factor_data.get('confidence_score', 'N/A')}
- **Cross-mode Enhancement**: Yes"""

        # 保存文件
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            
            # 将新因子添加到统一知识库
            factor_entry = create_factor_entry_from_data({
                'factor_id': factor_id,
                'name_cn': factor_data.get('name_cn', ''),
                'name_en': factor_data.get('name_en', ''),
                'expression': factor_data.get('expression', ''),
                'description': factor_data.get('description', ''),
                'economic_meaning': factor_data.get('economic_meaning', ''),
                'confidence_score': factor_data.get('confidence_score', 0.7),
                'quality_score': factor_data.get('confidence_score', 0.7),
                'source_context': {
                    'file_path': filepath,
                    'extraction_query': extraction_query,
                    'literature_evidence': factor_data.get('literature_evidence', ''),
                    'retrieval_stats': retrieval_stats
                }
            }, '01_literature', self._classify_factor_category(factor_data))
            
            success, warnings = self.unified_kb.add_factor(factor_entry)
            
            # 添加反思日志
            self.unified_kb.add_reflection_log(
                factor_id=factor_id,
                source_mode='01_literature',
                event_type='creation',
                event_description=f"Literature factor extracted and saved: {factor_data.get('name_cn', '')}",
                confidence_impact=factor_data.get('confidence_score', 0.7) - 0.5,
                quality_impact=factor_data.get('confidence_score', 0.7) - 0.5,
                lessons_learned=[
                    "Literature-based factors provide theoretical foundation",
                    "Vector search enables comprehensive literature coverage",
                    "Cross-mode integration prevents factor duplication",
                    "Unified knowledge base enhances factor quality"
                ],
                recommendations=[
                    "Continue expanding literature database",
                    "Cross-validate with other modes' factors",
                    "Monitor factor performance in live trading",
                    "Update literature knowledge regularly"
                ],
                tags=['literature_extraction', 'vector_search', 'cross_mode_integration'],
                context={
                    'extraction_query': extraction_query,
                    'retrieval_stats': retrieval_stats,
                    'cross_mode_context': cross_mode_context
                }
            )
            
            self.logger.info(f"✅ 文献因子已保存: {filepath}")
            self.logger.info(f"📚 已更新统一知识库，新增因子: {factor_id}")
            if warnings:
                self.logger.warning(f"⚠️ 相似性警告: {warnings}")
            
            self.factor_counter += 1
            return filepath
            
        except Exception as e:
            self.logger.error(f"❌ 文件保存失败: {e}")
            return ""
    
    def _classify_factor_category(self, factor_data: Dict) -> str:
        """自动分类因子类别"""
        factor_type = factor_data.get('type', '').lower()
        expression = factor_data.get('expression', '').lower()
        
        if 'volume' in expression or 'amount' in expression:
            return 'price_volume'
        elif 'ask' in expression or 'bid' in expression:
            return 'microstructure'
        elif 'ts_' in expression:
            return 'time_series'
        elif 'technical' in factor_type:
            return 'price_volume'
        elif 'microstructure' in factor_type:
            return 'microstructure'
        else:
            return 'price_volume'  # 默认分类
    
    def _format_retrieval_stats(self, stats: Dict) -> str:
        """格式化检索统计信息"""
        if not stats:
            return "No retrieval statistics available"
        
        lines = [
            f"- 总检索文档数: {stats.get('total_docs_found', 0)}",
            f"- ChromaDB检索结果: {stats.get('chromadb_results', 0)}",
            f"- 统一知识库检索结果: {stats.get('unified_kb_results', 0)}"
        ]
        return "\n".join(lines)
    
    def _format_source_literature(self, literature: List[str]) -> str:
        """格式化源文献摘录"""
        if not literature:
            return "No source literature available"
        
        lines = []
        for i, excerpt in enumerate(literature, 1):
            lines.append(f"**摘录 {i}:**")
            lines.append(excerpt)
            lines.append("")
        
        return "\n".join(lines)
    
    def batch_extract_factors_from_literature(self, queries: List[str], max_factors_per_query: int = 2) -> List[str]:
        """批量从文献中提取因子 (统一知识库增强版)"""
        self.logger.info(f"🚀 开始批量文献因子提取 (统一知识库增强)")
        self.logger.info(f"📝 查询列表: {len(queries)} 个查询，每个查询最多 {max_factors_per_query} 个因子")
        
        all_generated_files = []
        extraction_stats = {
            'total_queries': len(queries),
            'successful_queries': 0,
            'total_factors': 0,
            'failed_extractions': 0
        }
        
        for i, query in enumerate(queries, 1):
            self.logger.info(f"\n--- 查询 {i}/{len(queries)}: {query} ---")
            
            try:
                # 提取因子
                factors_data = self.extract_factors_from_literature_with_unified_kb(query, max_factors_per_query)
                
                if factors_data:
                    extraction_stats['successful_queries'] += 1
                    
                    # 保存每个因子
                    for factor_data in factors_data:
                        filepath = self.save_literature_factor_to_file(factor_data)
                        if filepath:
                            all_generated_files.append(filepath)
                            extraction_stats['total_factors'] += 1
                            self.logger.info(f"✅ 因子已生成: {os.path.basename(filepath)}")
                        else:
                            extraction_stats['failed_extractions'] += 1
                            self.logger.error(f"❌ 因子保存失败")
                else:
                    self.logger.warning(f"⚠️ 查询未产生因子: {query}")
                    extraction_stats['failed_extractions'] += 1
                    
            except Exception as e:
                self.logger.error(f"❌ 查询处理失败 [{query}]: {e}")
                extraction_stats['failed_extractions'] += 1
        
        # 输出统计信息
        self.logger.info(f"\n📊 批量提取完成统计:")
        self.logger.info(f"   成功查询: {extraction_stats['successful_queries']}/{extraction_stats['total_queries']}")
        self.logger.info(f"   生成因子: {extraction_stats['total_factors']}")
        self.logger.info(f"   失败次数: {extraction_stats['failed_extractions']}")
        
        return all_generated_files
    
    def _format_list(self, items: List[str], title: str) -> str:
        """格式化列表"""
        if not items:
            return f"No {title} specified"
        
        formatted_items = [f"- {item}" for item in items]
        return "\n".join(formatted_items)
    
    def _format_numbered_list(self, items: List[str]) -> str:
        """格式化编号列表"""
        if not items:
            return "No steps specified"
        
        formatted_items = [f"{i}. {item}" for i, item in enumerate(items, 1)]
        return "\n".join(formatted_items)

def main():
    """主函数：智能文档因子提取系统演示 (ChromaDB + 统一知识库)"""
    print("📚 启动智能文档因子提取系统 (ChromaDB + 统一知识库增强)")
    print("💡 系统特色：向量数据库检索 + 跨模式知识共享 + 智能因子提取")
    
    # 初始化系统
    system = EnhancedDocumentFactorExtractor(os.getenv("DEEPSEEK_API_KEY"))
    
    # 显示统一知识库统计
    kb_stats = system.unified_kb.get_statistics()
    print(f"\n📊 统一知识库当前状态:")
    print(f"   - 总因子数量: {kb_stats['total_factors']}")
    print(f"   - 反思日志: {kb_stats['total_reflection_logs']}")
    print(f"   - 来源模式分布: {kb_stats['source_mode_distribution']}")
    print(f"   - 分类分布: {kb_stats['category_distribution']}")
    print(f"   - 平均置信度: {kb_stats['average_confidence']:.3f}")
    print(f"   - 平均质量分数: {kb_stats['average_quality']:.3f}")
    
    # 显示ChromaDB状态
    chroma_status = "已连接" if hasattr(system, 'collection') else "未连接"
    chroma_count = system.collection.count() if hasattr(system, 'collection') else 0
    print(f"   - ChromaDB状态: {chroma_status}")
    print(f"   - 文献文档数量: {chroma_count}")
    
    # 选择运行模式
    print("\n请选择运行模式:")
    print("1. 文献向量数据库管理")
    print("2. 智能因子提取演示 (统一知识库增强)")
    print("3. 批量因子提取")
    print("4. 统一知识库管理和查询")
    print("5. 跨模式文献模式演示")
    
    mode = input("请输入选择 (1/2/3/4/5): ").strip()
    
    if mode == "1":
        # 文献向量数据库管理
        print(f"\n📖 文献向量数据库管理")
        
        print("请选择操作:")
        print("1. 添加示例文献")
        print("2. 搜索文献")
        print("3. 查看数据库状态")
        
        db_choice = input("请输入选择 (1-3): ").strip()
        
        if db_choice == "1":
            # 添加示例文献
            sample_literature = [
                "Momentum factors have been widely studied in quantitative finance. Price momentum can be calculated using moving averages or relative strength indicators. Volume confirmation is crucial for momentum factor reliability.",
                "Mean reversion strategies exploit the tendency of asset prices to return to their historical average. Statistical measures like Bollinger Bands and z-scores are commonly used to identify mean reversion opportunities.",
                "Market microstructure factors focus on bid-ask spreads, order book imbalances, and high-frequency trading patterns. These factors can provide insights into short-term price movements and liquidity conditions.",
                "Cross-sectional factors rank stocks relative to their peers. Examples include P/E ratios, earnings surprises, and analyst revisions. These factors are often used in long-short equity strategies."
            ]
            
            metadata_list = [
                {"title": "Momentum Factors in Quantitative Finance", "type": "technical"},
                {"title": "Mean Reversion Trading Strategies", "type": "statistical"},
                {"title": "Market Microstructure Analysis", "type": "microstructure"},
                {"title": "Cross-sectional Factor Models", "type": "fundamental"}
            ]
            
            added_count = system.add_literature_to_vector_db(sample_literature, metadata_list)
            print(f"✅ 成功添加 {added_count} 篇示例文献")
            
        elif db_choice == "2":
            # 搜索文献
            query = input("请输入搜索查询: ").strip()
            if query:
                results = system.search_relevant_literature(query, n_results=5)
                print(f"\n🔍 找到 {len(results)} 个相关文献:")
                for i, result in enumerate(results, 1):
                    print(f"   {i}. 相似度: {result['similarity']:.3f} (来源: {result['source']})")
                    print(f"      内容: {result['content'][:200]}...")
                    print()
                    
        elif db_choice == "3":
            # 查看数据库状态
            if hasattr(system, 'collection'):
                count = system.collection.count()
                print(f"📊 ChromaDB状态: {count} 个文档")
            else:
                print("❌ ChromaDB未连接")
    
    elif mode == "2":
        # 智能因子提取演示
        print(f"\n🎯 智能因子提取演示 (统一知识库增强)")
        
        # 预分析跨模式知识库
        cross_mode_insights = system.unified_kb.get_cross_mode_insights()
        print(f"📊 跨模式知识库分析:")
        print(f"   总因子数: {cross_mode_insights['total_factors']}")
        print(f"   来源分布: {cross_mode_insights['source_mode_distribution']}")
        
        # 获取提取查询
        print("\n🔍 请输入因子提取查询 (描述您想要的因子类型):")
        query = input("提取查询: ").strip()
        
        if not query:
            query = "动量因子与成交量确认策略"
            print(f"使用默认查询: {query}")
        
        print(f"\n💡 开始基于查询的因子提取: {query}")
        
        # 预检索相关知识
        similar_factors = system.unified_kb.search_similar_factors(query, top_k=3)
        print(f"🔍 统一知识库预检索到 {len(similar_factors)} 个跨模式相似因子")
        if similar_factors:
            for i, factor in enumerate(similar_factors, 1):
                source = factor.get('metadata', {}).get('source_mode', 'unknown')
                print(f"   {i}. [{source}] {factor['factor_id']} (相似度: {factor['similarity']:.3f})")
            
            # 提取因子
        factors_data = system.extract_factors_from_literature_with_unified_kb(query, max_factors=3)
        
        if factors_data:
            print(f"\n✅ 成功提取 {len(factors_data)} 个因子")
            generated_files = []
            
            for i, factor_data in enumerate(factors_data, 1):
                print(f"\n--- 因子 {i}: {factor_data.get('name_cn', 'Unnamed')} ---")
                print(f"表达式: {factor_data.get('expression', 'N/A')}")
                print(f"置信度: {factor_data.get('confidence_score', 'N/A')}")
                
                filepath = system.save_literature_factor_to_file(factor_data)
                if filepath:
                    generated_files.append(filepath)
                    print(f"✅ 已保存: {os.path.basename(filepath)}")
                else:
                    print(f"❌ 保存失败")
            
            print(f"\n🎉 因子提取完成！共生成 {len(generated_files)} 个文件")
            
            # 显示统一知识库更新情况
            new_kb_stats = system.unified_kb.get_statistics()
            print(f"📚 统一知识库已更新: +{new_kb_stats['total_factors'] - kb_stats['total_factors']} 因子, +{new_kb_stats['total_reflection_logs'] - kb_stats['total_reflection_logs']} 日志")
        else:
            print(f"❌ 因子提取失败")
    
    elif mode == "3":
        # 批量因子提取
        batch_queries = [
            "价格动量与成交量分析因子",
            "市场微观结构流动性因子",
            "波动率聚类效应因子",
            "跨期套利信号因子",
            "基于订单簿的价格预测因子"
        ]
        
        print(f"\n🚀 批量因子提取 (统一知识库增强)")
        print(f"📝 将处理 {len(batch_queries)} 个查询")
        
        generated_files = system.batch_extract_factors_from_literature(batch_queries, max_factors_per_query=2)
        
        print(f"\n🎉 批量提取完成！")
        print(f"📊 总共生成 {len(generated_files)} 个因子文件")
        
        # 显示统一知识库成长情况
        final_kb_stats = system.unified_kb.get_statistics()
        print(f"📚 统一知识库成长: {final_kb_stats['total_factors']} 因子 (+{final_kb_stats['total_factors'] - kb_stats['total_factors']})")
    
    elif mode == "4":
        # 统一知识库管理和查询
        print(f"\n📚 统一知识库管理和查询")
        
        while True:
            print(f"\n请选择操作:")
            print(f"1. 查看统一知识库统计")
            print(f"2. 跨模式相似因子搜索")
            print(f"3. 查询文献模式反思日志")
            print(f"4. 获取文献模式经验教训")
            print(f"5. 跨模式对比分析")
            print(f"6. 返回主菜单")
            
            kb_choice = input("请输入选择 (1-6): ").strip()
            
            if kb_choice == "1":
                # 统一知识库统计
                stats = system.unified_kb.get_statistics()
                print(f"\n📊 统一知识库详细统计:")
                print(f"   总因子数量: {stats['total_factors']}")
                print(f"   反思日志总数: {stats['total_reflection_logs']}")
                print(f"   来源模式分布: {stats['source_mode_distribution']}")
                print(f"   分类分布: {stats['category_distribution']}")
                print(f"   平均置信度: {stats['average_confidence']:.3f}")
                print(f"   平均质量分数: {stats['average_quality']:.3f}")
                print(f"   检索引擎状态: {stats['retrieval_engines']}")
                
            elif kb_choice == "2":
                # 跨模式相似因子搜索
                query = input("请输入搜索查询: ").strip()
                if query:
                    similar = system.unified_kb.search_similar_factors(query, top_k=5)
                    print(f"\n🔍 找到 {len(similar)} 个跨模式相似因子:")
                    for i, factor in enumerate(similar, 1):
                        source = factor.get('metadata', {}).get('source_mode', 'unknown')
                        print(f"   {i}. [{source}] ID: {factor['factor_id']}")
                        print(f"      相似度: {factor['similarity']:.3f}")
                        print(f"      检索方法: {factor['method']}")
                        print()
                        
            elif kb_choice == "3":
                # 查询文献模式反思日志
                logs = system.unified_kb.query_reflection_logs(source_mode='01_literature')
                print(f"\n📝 文献模式反思日志 ({len(logs)} 条):")
                for i, log in enumerate(logs[:5], 1):
                    print(f"   {i}. 因子: {log.factor_id}")
                    print(f"      事件: {log.event_type} - {log.event_description}")
                    print(f"      教训: {', '.join(log.lessons_learned[:2])}")
                    print(f"      时间: {log.timestamp}")
                    print()
                    
            elif kb_choice == "4":
                # 获取文献模式经验教训
                lessons = system.unified_kb.get_lessons_for_mode('01_literature', 10)
                print(f"\n🎓 文献模式经验教训 ({len(lessons)} 条):")
                for i, lesson in enumerate(lessons, 1):
                    print(f"   {i}. {lesson}")
                    
            elif kb_choice == "5":
                # 跨模式对比分析
                insights = system.unified_kb.get_cross_mode_insights()
                print(f"\n🔍 跨模式对比分析:")
                print(f"   总因子数: {insights['total_factors']}")
                print(f"   来源分布: {insights['source_mode_distribution']}")
                print(f"   分类分布: {insights['category_distribution']}")
                print(f"   平均置信度: {insights['average_confidence']:.3f}")
                print(f"   平均质量: {insights['average_quality']:.3f}")
                print(f"   反思活跃度: {insights['reflection_activity']}")
                
                if insights['similarity_patterns']:
                    print(f"\n⚠️ 高相似度因子对:")
                    for pattern in insights['similarity_patterns'][:3]:
                        print(f"   {pattern['factor1']} ↔ {pattern['factor2']} (相似度: {pattern['similarity']:.3f})")
                        
            elif kb_choice == "6":
                break
                
            else:
                print("❌ 无效选择")
    
    elif mode == "5":
        # 跨模式文献模式演示
        print(f"\n🌐 跨模式文献模式演示")
        
        demo_scenarios = [
            ("技术分析因子", "基于价格和成交量的技术指标优化"),
            ("市场情绪因子", "利用订单流和交易行为分析市场情绪"),
            ("套利机会因子", "识别跨市场、跨时间的套利机会"),
            ("风险管理因子", "动态风险评估和对冲策略因子")
        ]
        
        for i, (theme, query) in enumerate(demo_scenarios, 1):
            print(f"\n--- 场景 {i}: {theme} ---")
            print(f"查询: {query}")
            
            # 显示跨模式上下文
            similar_factors = system.unified_kb.search_similar_factors(query, top_k=3)
            lessons_01 = system.unified_kb.get_lessons_for_mode('01_literature', 2)
            lessons_02 = system.unified_kb.get_lessons_for_mode('02_expert', 2)
            lessons_03 = system.unified_kb.get_lessons_for_mode('03_multi_agent', 2)
            
            print(f"🔍 跨模式知识库检索:")
            print(f"   相似因子: {len(similar_factors)} 个")
            print(f"   文献模式教训: {len(lessons_01)} 条")
            print(f"   专家模式教训: {len(lessons_02)} 条")
            print(f"   Agent模式教训: {len(lessons_03)} 条")
            
            # 显示文献检索情况
            literature_results = system.search_relevant_literature(query, n_results=3)
            print(f"   文献检索结果: {len(literature_results)} 篇")
            
            if similar_factors:
                print(f"   最相似因子:")
                for j, factor in enumerate(similar_factors[:2], 1):
                    source = factor.get('metadata', {}).get('source_mode', 'unknown')
                    print(f"     {j}. [{source}] {factor['factor_id']} (相似度: {factor['similarity']:.3f})")
            
            user_choice = input(f"是否进行因子提取? (y/n): ").strip().lower()
            if user_choice == 'y':
                factors_data = system.extract_factors_from_literature_with_unified_kb(query, max_factors=1)
                if factors_data:
                    factor_data = factors_data[0]
                    filepath = system.save_literature_factor_to_file(factor_data)
                    if filepath:
                        print(f"✅ 因子已生成: {os.path.basename(filepath)}")
                    else:
                        print(f"❌ 因子保存失败")
                else:
                    print(f"❌ 因子提取失败")
            else:
                print(f"⏭️ 跳过")
    
    else:
        print("❌ 无效选择，退出程序")
        return
    
    print(f"\n📁 文件保存在 {system.output_dir}/ 目录")
    print(f"📝 详细日志保存在 logs/ 目录")
    print(f"💾 ChromaDB数据库保存在 {system.chroma_path}/ 目录")
    print(f"💾 统一知识库保存在 unified_factor_kb/ 目录")
    
    print(f"\n🎯 统一知识库增强特性说明:")
    print(f"- 📚 双重检索：ChromaDB向量检索 + 统一知识库语义搜索")
    print(f"- 🔍 跨模式差异化：自动检测相似因子，避免重复开发")
    print(f"- 💬 智能增强：基于专家、Agent模式历史经验优化因子设计")
    print(f"- ⚠️ 风险预警：自动识别跨模式潜在风险模式")
    print(f"- ✅ 经验复用：将所有模式的成功策略应用到文献因子")
    print(f"- 🎓 持续学习：统一反思日志系统记录每个提取过程")
    print(f"- 🌐 知识传承：确保文献模式与其他模式的知识共享")
    print(f"- 🚀 协作增强：文献因子在跨模式历史经验基础上得到优化")


if __name__ == "__main__":
    main() 