#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一因子知识库系统
整合文档提取、专家交互、多Agent协作的因子挖掘知识

核心功能：
1. 统一因子存储和检索
2. 跨模式知识共享
3. 反思日志系统
4. 语义相似性检索
5. 经验积累和学习

Author: AI Assistant
Date: 2025-05-29
"""

import os
import re
import json
import logging
import pickle
import hashlib
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict

# 尝试导入高级依赖
try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

@dataclass
class UnifiedFactorEntry:
    """统一因子条目"""
    factor_id: str
    name_cn: str
    name_en: str
    category: str  # price_volume, microstructure, time_series
    expression: str
    description: str
    economic_rationale: str
    source_mode: str  # '01_literature', '02_expert', '03_multi_agent'
    source_context: Dict  # 来源上下文信息
    performance_metrics: Dict
    confidence_score: float
    quality_score: float
    creation_time: str
    last_updated: str
    
    # 高级属性
    embedding_vector: Optional[np.ndarray] = None
    semantic_hash: str = ""
    reflection_logs: List[Dict] = None
    similarity_warnings: List[Dict] = None
    
    def __post_init__(self):
        if self.reflection_logs is None:
            self.reflection_logs = []
        if self.similarity_warnings is None:
            self.similarity_warnings = []
        if not self.semantic_hash:
            self.semantic_hash = self._calculate_semantic_hash()
    
    def _calculate_semantic_hash(self) -> str:
        """计算语义哈希"""
        content = f"{self.name_cn}{self.expression}{self.economic_rationale}"
        return hashlib.md5(content.encode('utf-8')).hexdigest()

@dataclass
class ReflectionLogEntry:
    """反思日志条目"""
    factor_id: str
    timestamp: str
    source_mode: str
    event_type: str  # 'creation', 'validation', 'optimization', 'failure', 'duplicate'
    event_description: str
    confidence_impact: float
    quality_impact: float
    lessons_learned: List[str]
    recommendations: List[str]
    tags: List[str]
    context: Dict

class UnifiedFactorKnowledgeBase:
    """统一因子知识库 - 支持所有挖掘模式"""
    
    def __init__(self, kb_path: str = "unified_factor_kb"):
        self.kb_path = kb_path
        self.factors: Dict[str, UnifiedFactorEntry] = {}
        self.reflection_logs: List[ReflectionLogEntry] = []
        
        # 多种检索引擎
        self.chroma_client = None
        self.chroma_collection = None
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.sentence_transformer = None
        
        self._ensure_kb_directory()
        self._initialize_retrieval_engines()
        self._load_knowledge_base()
        
        self.logger = self._setup_logger()
        self.logger.info(f"📚 统一知识库初始化完成: {len(self.factors)} 个因子")
    
    def _setup_logger(self) -> logging.Logger:
        """设置日志系统"""
        logger = logging.getLogger("UnifiedKB")
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    
    def _ensure_kb_directory(self):
        """确保知识库目录存在"""
        if not os.path.exists(self.kb_path):
            os.makedirs(self.kb_path)
    
    def _initialize_retrieval_engines(self):
        """初始化多种检索引擎"""
        # 1. ChromaDB (高精度语义检索)
        if CHROMADB_AVAILABLE:
            try:
                self.chroma_client = chromadb.PersistentClient(path=os.path.join(self.kb_path, "chroma"))
                self.chroma_collection = self.chroma_client.get_or_create_collection(
                    name="unified_factors",
                    metadata={"hnsw:space": "cosine"}
                )
                print("✅ ChromaDB 初始化成功")
            except Exception as e:
                print(f"⚠️ ChromaDB 初始化失败: {e}")
        
        # 2. SentenceTransformer (语义向量)
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                self.sentence_transformer = SentenceTransformer('all-MiniLM-L6-v2')
                print("✅ SentenceTransformer 初始化成功")
            except Exception as e:
                print(f"⚠️ SentenceTransformer 初始化失败: {e}")
        
        # 3. TF-IDF (轻量级检索)
        if SKLEARN_AVAILABLE:
            self.tfidf_vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
            print("✅ TF-IDF 初始化成功")
    
    def _load_knowledge_base(self):
        """加载现有知识库"""
        kb_file = os.path.join(self.kb_path, "unified_factors.pkl")
        if os.path.exists(kb_file):
            try:
                with open(kb_file, 'rb') as f:
                    data = pickle.load(f)
                    self.factors = data.get('factors', {})
                    self.reflection_logs = data.get('reflection_logs', [])
                print(f"✅ 加载统一知识库: {len(self.factors)} 个因子")
            except Exception as e:
                print(f"⚠️ 知识库加载失败: {e}")
                self._scan_existing_factors()
        else:
            print("📝 初始化新的统一知识库")
            self._scan_existing_factors()
        
        # 重建索引
        self._rebuild_indices()
    
    def _scan_existing_factors(self):
        """扫描现有因子文件"""
        factor_dirs = [
            "factor_origin/01_literature",
            "factor_origin/02_expert", 
            "factor_origin/03_multi_agent"
        ]
        
        scanned_count = 0
        for base_dir in factor_dirs:
            if os.path.exists(base_dir):
                scanned_count += self._scan_directory(base_dir)
        
        print(f"📁 扫描完成，导入了 {scanned_count} 个历史因子")
    
    def _scan_directory(self, directory: str) -> int:
        """扫描单个目录"""
        count = 0
        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.endswith('.md'):
                    filepath = os.path.join(root, file)
                    factor_entry = self._extract_factor_from_file(filepath)
                    if factor_entry:
                        self.factors[factor_entry.factor_id] = factor_entry
                        count += 1
        return count
    
    def _extract_factor_from_file(self, filepath: str) -> Optional[UnifiedFactorEntry]:
        """从markdown文件提取因子信息"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 提取基本信息
            factor_id = self._extract_field(content, r'因子编号.*?[：:]\s*(.+)')
            if not factor_id:
                factor_id = os.path.basename(filepath).replace('.md', '')
            
            # 推断来源模式
            source_mode = '01_literature'
            if '02_expert' in filepath or 'expert' in filepath:
                source_mode = '02_expert'
            elif '03_multi_agent' in filepath or 'agent' in filepath:
                source_mode = '03_multi_agent'
            
            # 推断分类
            category = 'price_volume'
            if 'microstructure' in filepath or 'ms' in filepath:
                category = 'microstructure'
            elif 'time_series' in filepath or 'ts' in filepath:
                category = 'time_series'
            
            entry = UnifiedFactorEntry(
                factor_id=factor_id,
                name_cn=self._extract_field(content, r'因子名称.*?[：:]\s*(.+?)(?:\s*\(|$)'),
                name_en=self._extract_field(content, r'因子名称.*?\(([^)]+)\)') or 
                       self._extract_field(content, r'Factor.*?[：:]\s*(.+)'),
                category=category,
                expression=self._extract_field(content, r'```(?:python)?\s*(.+?)\s*```'),
                description=self._extract_field(content, r'(?:因子描述|描述|Description)[：:]\s*(.+?)(?=\n\n|\n#|$)'),
                economic_rationale=self._extract_field(content, r'(?:经济意义|经济含义|Economic)[：:]\s*(.+?)(?=\n\n|\n#|$)'),
                source_mode=source_mode,
                source_context={'file_path': filepath},
                performance_metrics={},
                confidence_score=0.7,  # 默认值
                quality_score=0.7,     # 默认值
                creation_time=datetime.now().isoformat(),
                last_updated=datetime.now().isoformat()
            )
            
            return entry
            
        except Exception as e:
            print(f"⚠️ 提取因子信息失败: {filepath} - {e}")
            return None
    
    def _extract_field(self, content: str, pattern: str) -> str:
        """从内容中提取字段"""
        match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
        return match.group(1).strip() if match else ""
    
    def _rebuild_indices(self):
        """重建所有索引"""
        if not self.factors:
            return
        
        factor_texts = []
        factor_ids = []
        embeddings = []
        
        for factor_id, factor in self.factors.items():
            # 构建文本表示
            text = f"{factor.name_cn} {factor.name_en} {factor.expression} {factor.description} {factor.economic_rationale}"
            factor_texts.append(text)
            factor_ids.append(factor_id)
            
            # 计算语义向量
            if self.sentence_transformer:
                try:
                    embedding = self.sentence_transformer.encode(text)
                    embeddings.append(embedding)
                    factor.embedding_vector = embedding
                except:
                    pass
        
        # 重建TF-IDF索引
        if factor_texts and self.tfidf_vectorizer:
            try:
                self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(factor_texts)
                print(f"✅ TF-IDF索引重建完成: {self.tfidf_matrix.shape}")
            except Exception as e:
                print(f"⚠️ TF-IDF索引重建失败: {e}")
        
        # 重建ChromaDB索引
        if embeddings and self.chroma_collection:
            try:
                # 清空现有数据
                existing_ids = self.chroma_collection.get()['ids']
                if existing_ids:
                    self.chroma_collection.delete(ids=existing_ids)
                
                # 添加新数据
                self.chroma_collection.add(
                    documents=factor_texts,
                    embeddings=embeddings,
                    ids=factor_ids,
                    metadatas=[{'source_mode': factor.source_mode, 'category': factor.category} 
                              for factor in self.factors.values()]
                )
                print(f"✅ ChromaDB索引重建完成: {len(factor_ids)} 个因子")
            except Exception as e:
                print(f"⚠️ ChromaDB索引重建失败: {e}")
    
    def add_factor(self, factor_entry: UnifiedFactorEntry, skip_similarity_check: bool = False) -> Tuple[bool, List[str]]:
        """添加因子到统一知识库"""
        warnings = []
        
        # 1. 相似性检查
        if not skip_similarity_check:
            similar_factors = self.search_similar_factors(
                query_text=f"{factor_entry.name_cn} {factor_entry.expression}",
                top_k=3,
                threshold=0.8
            )
            
            if similar_factors:
                for similar in similar_factors:
                    warning = f"发现高相似度因子: {similar['factor_id']} (相似度: {similar['similarity']:.3f})"
                    warnings.append(warning)
                    factor_entry.similarity_warnings.append({
                        'similar_factor_id': similar['factor_id'],
                        'similarity': similar['similarity'],
                        'timestamp': datetime.now().isoformat()
                    })
        
        # 2. 添加到本地存储
        self.factors[factor_entry.factor_id] = factor_entry
        
        # 3. 添加到检索引擎
        self._add_to_retrieval_engines(factor_entry)
        
        # 4. 记录反思日志
        self.add_reflection_log(
            factor_id=factor_entry.factor_id,
            source_mode=factor_entry.source_mode,
            event_type='creation',
            event_description=f"因子创建: {factor_entry.name_cn}",
            confidence_impact=0.0,
            quality_impact=0.0,
            lessons_learned=[],
            recommendations=[],
            tags=['creation', factor_entry.source_mode],
            context={'warnings': warnings}
        )
        
        # 5. 保存知识库
        self._save_knowledge_base()
        
        self.logger.info(f"✅ 因子已添加到统一知识库: {factor_entry.factor_id}")
        
        return len(warnings) == 0, warnings
    
    def _add_to_retrieval_engines(self, factor_entry: UnifiedFactorEntry):
        """添加到各检索引擎"""
        text = f"{factor_entry.name_cn} {factor_entry.name_en} {factor_entry.expression} {factor_entry.description}"
        
        # 添加到ChromaDB
        if self.chroma_collection and self.sentence_transformer:
            try:
                embedding = self.sentence_transformer.encode(text)
                factor_entry.embedding_vector = embedding
                
                self.chroma_collection.add(
                    documents=[text],
                    embeddings=[embedding.tolist()],
                    ids=[factor_entry.factor_id],
                    metadatas=[{
                        'source_mode': factor_entry.source_mode,
                        'category': factor_entry.category,
                        'confidence': factor_entry.confidence_score
                    }]
                )
            except Exception as e:
                self.logger.warning(f"ChromaDB添加失败: {e}")
        
        # 重建TF-IDF（简单方案）
        if self.tfidf_vectorizer and len(self.factors) % 10 == 0:  # 每10个因子重建一次
            self._rebuild_tfidf_index()
    
    def _rebuild_tfidf_index(self):
        """重建TF-IDF索引"""
        if not self.factors:
            return
        
        factor_texts = []
        for factor in self.factors.values():
            text = f"{factor.name_cn} {factor.name_en} {factor.expression} {factor.description}"
            factor_texts.append(text)
        
        try:
            self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(factor_texts)
        except Exception as e:
            self.logger.warning(f"TF-IDF重建失败: {e}")
    
    def search_similar_factors(self, query_text: str, top_k: int = 5, threshold: float = 0.7, 
                             source_mode_filter: Optional[str] = None) -> List[Dict]:
        """统一相似性搜索"""
        results = []
        
        # 1. 优先使用ChromaDB
        if self.chroma_collection and self.sentence_transformer:
            try:
                query_embedding = self.sentence_transformer.encode(query_text)
                chroma_results = self.chroma_collection.query(
                    query_embeddings=[query_embedding.tolist()],
                    n_results=top_k,
                    where={"source_mode": source_mode_filter} if source_mode_filter else None
                )
                
                if chroma_results['distances'] and chroma_results['distances'][0]:
                    for i, distance in enumerate(chroma_results['distances'][0]):
                        similarity = 1 - distance
                        if similarity >= threshold:
                            results.append({
                                'factor_id': chroma_results['ids'][0][i],
                                'similarity': similarity,
                                'method': 'chroma',
                                'metadata': chroma_results['metadatas'][0][i]
                            })
                
            except Exception as e:
                self.logger.warning(f"ChromaDB搜索失败: {e}")
        
        # 2. 备用TF-IDF搜索
        if not results and self.tfidf_vectorizer and self.tfidf_matrix is not None:
            try:
                query_vector = self.tfidf_vectorizer.transform([query_text])
                similarities = cosine_similarity(query_vector, self.tfidf_matrix)[0]
                
                factor_ids = list(self.factors.keys())
                for i, similarity in enumerate(similarities):
                    if similarity >= threshold:
                        factor_id = factor_ids[i]
                        factor = self.factors[factor_id]
                        
                        if source_mode_filter and factor.source_mode != source_mode_filter:
                            continue
                        
                        results.append({
                            'factor_id': factor_id,
                            'similarity': similarity,
                            'method': 'tfidf',
                            'metadata': {'source_mode': factor.source_mode}
                        })
                
                # 排序并取top_k
                results.sort(key=lambda x: x['similarity'], reverse=True)
                results = results[:top_k]
                
            except Exception as e:
                self.logger.warning(f"TF-IDF搜索失败: {e}")
        
        return results
    
    def add_reflection_log(self, factor_id: str, source_mode: str, event_type: str, 
                          event_description: str, confidence_impact: float, quality_impact: float,
                          lessons_learned: List[str], recommendations: List[str], 
                          tags: List[str], context: Dict):
        """添加反思日志"""
        log_entry = ReflectionLogEntry(
            factor_id=factor_id,
            timestamp=datetime.now().isoformat(),
            source_mode=source_mode,
            event_type=event_type,
            event_description=event_description,
            confidence_impact=confidence_impact,
            quality_impact=quality_impact,
            lessons_learned=lessons_learned,
            recommendations=recommendations,
            tags=tags,
            context=context
        )
        
        self.reflection_logs.append(log_entry)
        
        # 更新因子的置信度和质量分数
        if factor_id in self.factors:
            factor = self.factors[factor_id]
            factor.confidence_score = max(0.0, min(1.0, factor.confidence_score + confidence_impact))
            factor.quality_score = max(0.0, min(1.0, factor.quality_score + quality_impact))
            factor.reflection_logs.append(asdict(log_entry))
            factor.last_updated = datetime.now().isoformat()
    
    def query_reflection_logs(self, factor_id: Optional[str] = None, source_mode: Optional[str] = None,
                            event_type: Optional[str] = None, tags: Optional[List[str]] = None) -> List[ReflectionLogEntry]:
        """查询反思日志"""
        results = []
        
        for log in self.reflection_logs:
            match = True
            
            if factor_id and log.factor_id != factor_id:
                match = False
            if source_mode and log.source_mode != source_mode:
                match = False
            if event_type and log.event_type != event_type:
                match = False
            if tags and not any(tag in log.tags for tag in tags):
                match = False
            
            if match:
                results.append(log)
        
        # 按时间倒序
        results.sort(key=lambda x: x.timestamp, reverse=True)
        return results
    
    def get_cross_mode_insights(self, category: Optional[str] = None) -> Dict:
        """获取跨模式洞察"""
        insights = {
            'total_factors': len(self.factors),
            'source_mode_distribution': {},
            'category_distribution': {},
            'average_confidence': 0.0,
            'average_quality': 0.0,
            'reflection_activity': len(self.reflection_logs),
            'similarity_patterns': []
        }
        
        # 统计分布
        confidence_scores = []
        quality_scores = []
        
        for factor in self.factors.values():
            if category and factor.category != category:
                continue
            
            # 来源模式分布
            insights['source_mode_distribution'][factor.source_mode] = \
                insights['source_mode_distribution'].get(factor.source_mode, 0) + 1
            
            # 分类分布
            insights['category_distribution'][factor.category] = \
                insights['category_distribution'].get(factor.category, 0) + 1
            
            confidence_scores.append(factor.confidence_score)
            quality_scores.append(factor.quality_score)
        
        # 计算平均值
        if confidence_scores:
            insights['average_confidence'] = np.mean(confidence_scores)
            insights['average_quality'] = np.mean(quality_scores)
        
        # 相似性模式分析
        high_similarity_pairs = []
        for factor in self.factors.values():
            for warning in factor.similarity_warnings:
                if warning['similarity'] > 0.9:
                    high_similarity_pairs.append({
                        'factor1': factor.factor_id,
                        'factor2': warning['similar_factor_id'],
                        'similarity': warning['similarity']
                    })
        
        insights['similarity_patterns'] = high_similarity_pairs[:10]  # 取前10个
        
        return insights
    
    def get_lessons_for_mode(self, source_mode: str, top_k: int = 10) -> List[str]:
        """获取特定模式的经验教训"""
        lessons = []
        
        mode_logs = self.query_reflection_logs(source_mode=source_mode)
        
        for log in mode_logs[:top_k]:
            lessons.extend(log.lessons_learned)
        
        # 去重并返回
        unique_lessons = list(set(lessons))
        return unique_lessons[:top_k]
    
    def _save_knowledge_base(self):
        """保存知识库"""
        kb_file = os.path.join(self.kb_path, "unified_factors.pkl")
        
        try:
            # 准备数据（移除numpy数组以支持pickle）
            factors_to_save = {}
            for factor_id, factor in self.factors.items():
                factor_copy = UnifiedFactorEntry(**asdict(factor))
                factor_copy.embedding_vector = None  # 不保存向量，重建时重新计算
                factors_to_save[factor_id] = factor_copy
            
            data = {
                'factors': factors_to_save,
                'reflection_logs': self.reflection_logs,
                'version': '1.0',
                'last_updated': datetime.now().isoformat()
            }
            
            with open(kb_file, 'wb') as f:
                pickle.dump(data, f)
            
        except Exception as e:
            self.logger.error(f"知识库保存失败: {e}")
    
    def get_statistics(self) -> Dict:
        """获取知识库统计信息"""
        source_mode_counts = {}
        category_counts = {}
        
        for factor in self.factors.values():
            source_mode_counts[factor.source_mode] = source_mode_counts.get(factor.source_mode, 0) + 1
            category_counts[factor.category] = category_counts.get(factor.category, 0) + 1
        
        return {
            'total_factors': len(self.factors),
            'total_reflection_logs': len(self.reflection_logs),
            'source_mode_distribution': source_mode_counts,
            'category_distribution': category_counts,
            'retrieval_engines': {
                'chromadb': CHROMADB_AVAILABLE and self.chroma_client is not None,
                'sentence_transformer': SENTENCE_TRANSFORMERS_AVAILABLE and self.sentence_transformer is not None,
                'tfidf': SKLEARN_AVAILABLE and self.tfidf_vectorizer is not None
            },
            'average_confidence': np.mean([f.confidence_score for f in self.factors.values()]) if self.factors else 0.0,
            'average_quality': np.mean([f.quality_score for f in self.factors.values()]) if self.factors else 0.0
        }

# 全局知识库实例
_global_kb = None

def get_unified_knowledge_base() -> UnifiedFactorKnowledgeBase:
    """获取全局统一知识库实例"""
    global _global_kb
    if _global_kb is None:
        _global_kb = UnifiedFactorKnowledgeBase()
    return _global_kb

def create_factor_entry_from_data(factor_data: Dict, source_mode: str, category: str = None) -> UnifiedFactorEntry:
    """从因子数据创建统一条目"""
    # 自动推断分类
    if not category:
        category = factor_data.get('category', 'price_volume')
    
    return UnifiedFactorEntry(
        factor_id=factor_data.get('factor_id', f"{source_mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
        name_cn=factor_data.get('name_cn', '未命名因子'),
        name_en=factor_data.get('name_en', 'Unnamed Factor'),
        category=category,
        expression=factor_data.get('expression', ''),
        description=factor_data.get('description', ''),
        economic_rationale=factor_data.get('economic_meaning', ''),
        source_mode=source_mode,
        source_context=factor_data.get('source_context', {}),
        performance_metrics=factor_data.get('performance_metrics', {}),
        confidence_score=factor_data.get('confidence_score', 0.7),
        quality_score=factor_data.get('quality_score', 0.7),
        creation_time=datetime.now().isoformat(),
        last_updated=datetime.now().isoformat()
    )


def main():
    """演示统一知识库功能"""
    print("🚀 统一因子知识库系统演示")
    print("=" * 60)
    
    # 初始化统一知识库
    kb = UnifiedFactorKnowledgeBase()
    
    # 显示统计信息
    stats = kb.get_statistics()
    print(f"\n📊 知识库统计:")
    print(f"   总因子数: {stats['total_factors']}")
    print(f"   反思日志: {stats['total_reflection_logs']}")
    print(f"   来源分布: {stats['source_mode_distribution']}")
    print(f"   分类分布: {stats['category_distribution']}")
    print(f"   检索引擎: {stats['retrieval_engines']}")
    
    # 跨模式洞察
    insights = kb.get_cross_mode_insights()
    print(f"\n🔍 跨模式洞察:")
    print(f"   平均置信度: {insights['average_confidence']:.3f}")
    print(f"   平均质量分数: {insights['average_quality']:.3f}")
    print(f"   高相似对数: {len(insights['similarity_patterns'])}")
    
    # 测试搜索功能
    test_queries = ["动量因子", "流动性", "波动率"]
    for query in test_queries:
        print(f"\n🔍 搜索测试: '{query}'")
        results = kb.search_similar_factors(query, top_k=3)
        for result in results:
            print(f"   {result['factor_id']} (相似度: {result['similarity']:.3f}, 方法: {result['method']})")
    
    print(f"\n🎉 统一知识库演示完成!")


if __name__ == "__main__":
    main() 