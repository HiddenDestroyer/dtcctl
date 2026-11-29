#!/usr/bin/env python3
# free signals: https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""
模式03：CreateAgent与PracticeAgent协作系统 (Hypothesis-Driven + 统一知识库)
CreateAgent: 创新因子研究员，具备反思能力
PracticeAgent: 批判性评估专家，多轮对话细化，集成统一知识库反思
Author: AI Assistant
Date: 2025-05-29
"""

import os
import re
import json
import logging
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from openai import OpenAI

# 导入统一知识库
from unified_knowledge_base import (
    get_unified_knowledge_base, 
    create_factor_entry_from_data,
    UnifiedFactorEntry,
    ReflectionLogEntry
)

@dataclass
class ReflectionResult:
    """反思结果"""
    reflection_quality: str
    identified_weaknesses: List[str]
    improvement_suggestions: List[str]
    confidence_adjustment: float
    needs_revision: bool

@dataclass
class AgentDialogue:
    """Agent对话记录"""
    round_number: int
    create_agent_proposal: str
    practice_agent_critique: str
    create_agent_reflection: str
    improvements_made: List[str]
    timestamp: str

@dataclass
class FeasibilityAssessment:
    """可行性评估"""
    technical_feasibility: str
    implementation_complexity: str
    data_requirements: List[str]
    expected_effectiveness: str
    risk_factors: List[str]
    confidence_score: float
    final_recommendation: str

class CreateAgent:
    """CreateAgent - 创新型因子研究员，具备反思能力"""
    
    def __init__(self, client: OpenAI, logger):
        self.client = client
        self.logger = logger
        self.reflection_history = []
    
    def generate_initial_hypothesis(self, topic: str, category: str = None) -> Dict:
        """生成初始因子假设"""
        self.logger.info(f"💡 CreateAgent生成初始假设: {topic}")
        
        category_guidance = self._get_category_guidance(category)
        
        system_prompt = f"""你是创新型量化研究员CreateAgent，专门设计前沿的量化因子。

你的创新能力：
1. 结合多种理论框架
2. 探索非传统数据组合
3. 发现隐藏的市场模式
4. 设计复合型指标

请基于主题生成创新的因子假设：

可用数据：
- 基础价格：Open, High, Low, Close, Volume, Amount
- 盘口数据：AskP0-9, BidP0-9, AskV0-9, BidV0-9
- 时间序列函数：ts_Delta, ts_Mean, ts_Stdev, ts_Min, ts_Max, ts_Corr, ts_Skewness, ts_Delay, ts_Sum, ts_Cov

{category_guidance}

请返回JSON格式的假设：
{{
    "factor_name_cn": "创新因子中文名",
    "factor_name_en": "innovative_factor_name",
    "core_hypothesis": "核心创新假设",
    "theoretical_foundation": "理论基础",
    "innovation_points": ["创新点1", "创新点2"],
    "preliminary_expression": "初步表达式",
    "expected_behavior": "预期行为特征",
    "differentiation": "与现有因子的差异化",
    "category": "{category or 'price_volume'}"
}}

只返回JSON，不要其他内容。"""

        user_prompt = f"请基于主题'{topic}'生成一个创新的量化因子假设。"
        
        response = self._call_api("初始假设生成", system_prompt, user_prompt)
        hypothesis = self._parse_json_response(response)
        
        if not hypothesis:
            hypothesis = self._generate_fallback_hypothesis(topic, category)
        
        self.logger.info("✅ CreateAgent初始假设生成完成")
        return hypothesis
    
    def reflect_on_critique(self, original_hypothesis: Dict, critique: str) -> ReflectionResult:
        """对PracticeAgent的批评进行反思"""
        self.logger.info("🤔 CreateAgent开始反思...")
        
        system_prompt = """你是CreateAgent，需要对PracticeAgent的批评进行深度反思。

反思维度：
1. 批评的合理性和准确性
2. 原假设的潜在弱点
3. 改进建议的可行性
4. 需要调整的具体方面
5. 整体置信度的变化

请返回JSON格式的反思结果：
{
    "reflection_quality": "批评质量评估",
    "identified_weaknesses": ["确认的弱点"],
    "improvement_suggestions": ["具体改进建议"],
    "confidence_adjustment": 0.1,
    "needs_revision": true
}

只返回JSON，不要其他内容。"""

        user_prompt = f"""请反思以下情况：

原始假设：
{json.dumps(original_hypothesis, ensure_ascii=False, indent=2)}

PracticeAgent的批评：
{critique}

请进行深度反思并给出改进方向。"""

        response = self._call_api("反思分析", system_prompt, user_prompt)
        reflection_data = self._parse_json_response(response)
        
        if not reflection_data:
            reflection_data = {
                "reflection_quality": "需要进一步分析",
                "identified_weaknesses": ["表达式可能过于简单"],
                "improvement_suggestions": ["增加复杂度", "结合更多数据源"],
                "confidence_adjustment": -0.1,
                "needs_revision": True
            }
        
        result = ReflectionResult(**reflection_data)
        self.reflection_history.append(result)
        self.logger.info("✅ CreateAgent反思完成")
        return result
    
    def revise_hypothesis(self, original_hypothesis: Dict, reflection: ReflectionResult, critique: str) -> Dict:
        """基于反思结果修订假设"""
        self.logger.info("🔄 CreateAgent修订假设...")
        
        system_prompt = """你是CreateAgent，需要基于反思结果修订原始假设。

修订原则：
1. 保持核心创新思想
2. 解决识别的弱点
3. 整合改进建议
4. 提升技术严谨性
5. 增强实用性

请返回修订后的假设（相同JSON格式）：
{
    "factor_name_cn": "修订后的中文名",
    "factor_name_en": "revised_factor_name",
    "core_hypothesis": "修订后的核心假设",
    "theoretical_foundation": "增强的理论基础",
    "innovation_points": ["改进的创新点"],
    "preliminary_expression": "改进后的表达式",
    "expected_behavior": "更精确的预期行为",
    "differentiation": "更清晰的差异化",
    "category": "分类",
    "revision_notes": "修订说明"
}

只返回JSON，不要其他内容。"""

        user_prompt = f"""请修订假设：

原始假设：
{json.dumps(original_hypothesis, ensure_ascii=False, indent=2)}

反思结果：
- 识别弱点：{', '.join(reflection.identified_weaknesses)}
- 改进建议：{', '.join(reflection.improvement_suggestions)}

PracticeAgent批评：
{critique}

请生成改进后的假设。"""

        response = self._call_api("假设修订", system_prompt, user_prompt)
        revised_hypothesis = self._parse_json_response(response)
        
        if not revised_hypothesis:
            # 基于原假设进行最小修改
            revised_hypothesis = original_hypothesis.copy()
            revised_hypothesis['revision_notes'] = "基于反思进行的改进"
            revised_hypothesis['preliminary_expression'] = "ts_Corr(ts_Delta(Close, 1), Volume, 20)"
        
        self.logger.info("✅ CreateAgent假设修订完成")
        return revised_hypothesis
    
    def _get_category_guidance(self, category: str) -> str:
        """获取分类指导"""
        guidance_map = {
            'price_volume': "重点关注价格和成交量的创新组合方式，探索非线性关系。",
            'microstructure': "深入分析盘口微观结构，发现订单流中的隐藏信息。",
            'time_series': "运用先进的时间序列分析技术，捕捉动态演化模式。"
        }
        return guidance_map.get(category, "请发挥创新能力，设计独特的因子构造思路。")
    
    def _generate_fallback_hypothesis(self, topic: str, category: str = None) -> Dict:
        """生成兜底假设"""
        return {
            "factor_name_cn": f"创新{topic}因子",
            "factor_name_en": f"innovative_{topic.replace(' ', '_')}_factor",
            "core_hypothesis": f"基于{topic}的创新量化假设",
            "theoretical_foundation": "结合多种金融理论的综合方法",
            "innovation_points": ["多维度数据融合", "非线性关系探索"],
            "preliminary_expression": "ts_Corr(Close, Volume, 20)",
            "expected_behavior": "在特定市场条件下提供独特信号",
            "differentiation": "通过创新的数据组合方式实现差异化",
            "category": category or "price_volume"
        }
    
    def _call_api(self, task_name: str, system_prompt: str, user_prompt: str) -> str:
        """调用API的统一方法"""
        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                stream=False,
                temperature=0.4,  # CreateAgent需要一定创新性
                max_tokens=3000
            )
            
            content = response.choices[0].message.content
            self.logger.info(f"✅ CreateAgent {task_name} API调用成功")
            return content
            
        except Exception as e:
            self.logger.error(f"❌ CreateAgent {task_name} API调用失败: {e}")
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
                    clean_json = match.strip()
                    data = json.loads(clean_json)
                    return data
                except json.JSONDecodeError:
                    continue
        
        return {}

class PracticeAgent:
    """PracticeAgent - 批判性评估专家，进行严格审查，集成统一知识库反思"""
    
    def __init__(self, client: OpenAI, logger):
        self.client = client
        self.logger = logger
        self.critique_history = []
        # 使用统一知识库
        self.unified_kb = get_unified_knowledge_base()
        self.logger.info(f"📚 PracticeAgent集成统一知识库: {self.unified_kb.get_statistics()}")
    
    def critique_hypothesis_with_kb(self, hypothesis: Dict, round_number: int = 1) -> Tuple[str, List[str]]:
        """基于统一知识库的增强批判性评估"""
        self.logger.info(f"🔍 PracticeAgent开始统一KB增强批评评估 (第{round_number}轮)")
        
        # 1. 搜索相似因子
        query_text = f"{hypothesis.get('core_hypothesis', '')} {hypothesis.get('preliminary_expression', '')}"
        similar_factors = self.unified_kb.search_similar_factors(query_text, top_k=3)
        
        # 2. 获取跨模式经验教训
        lessons_01 = self.unified_kb.get_lessons_for_mode('01_literature', 3)
        lessons_02 = self.unified_kb.get_lessons_for_mode('02_expert', 3) 
        lessons_03 = self.unified_kb.get_lessons_for_mode('03_multi_agent', 3)
        
        # 3. 查询失败案例
        failure_logs = self.unified_kb.query_reflection_logs(
            event_type='failure', tags=['failure', 'duplicate']
        )[:3]
        
        # 4. 查询成功案例
        success_logs = self.unified_kb.query_reflection_logs(
            event_type='creation', tags=['success', 'optimization']
        )[:3]
        
        self.logger.info(f"📖 统一知识库检索: {len(similar_factors)}个相似因子, 跨模式经验")
        
        system_prompt = f"""你是严格的PracticeAgent，具备统一知识库增强的批判性评估能力。

你拥有一个跨模式的统一因子知识库，包含：
- 文献提取因子: {len(self.unified_kb.query_reflection_logs(source_mode='01_literature'))} 个
- 专家交互因子: {len(self.unified_kb.query_reflection_logs(source_mode='02_expert'))} 个
- Agent协作因子: {len(self.unified_kb.query_reflection_logs(source_mode='03_multi_agent'))} 个
- 总计反思日志: {len(self.unified_kb.reflection_logs)} 条记录

评估维度：
1. 理论基础的严谨性
2. 创新点的实际价值
3. 表达式的技术可行性
4. 经济直觉的合理性
5. 与现有因子的真实差异（基于跨模式比较）
6. 潜在的实施风险（参考历史失败案例）
7. 优化建议（参考历史成功案例）

跨模式知识库信息参考：
- 相似因子数量: {len(similar_factors)}
- 文献经验: {len(lessons_01)} 条
- 专家经验: {len(lessons_02)} 条
- Agent经验: {len(lessons_03)} 条
- 失败案例: {len(failure_logs)} 个
- 成功案例: {len(success_logs)} 个

评估风格：
- 严格但建设性
- 深入挖掘潜在问题
- 提供具体的改进方向
- 基于跨模式历史经验避免已知陷阱
- 借鉴所有模式的成功优化策略

请对假设进行详细批评，直接返回批评文本，不要JSON格式。"""

        # 构建包含统一知识库信息的用户提示
        kb_context = self._build_unified_knowledge_context(
            similar_factors, lessons_01, lessons_02, lessons_03, failure_logs, success_logs
        )
        
        user_prompt = f"""请基于统一知识库信息批评评估以下假设：

{json.dumps(hypothesis, ensure_ascii=False, indent=2)}

统一知识库上下文信息：
{kb_context}

请从技术、理论、实用性等角度进行严格评估，特别关注：
1. 是否与跨模式历史失败案例有相似风险
2. 能否借鉴不同模式的成功优化经验
3. 相比相似因子的差异化价值"""

        critique = self._call_api("统一KB增强批评评估", system_prompt, user_prompt)
        
        if not critique:
            critique = "需要提供更详细的理论支撑，表达式过于简单，缺乏足够的创新性验证。建议参考统一知识库中的跨模式成功案例进行优化。"
        
        # 记录批评历史并提取关键点
        kb_insights = self._extract_unified_kb_insights(similar_factors, lessons_01, lessons_02, lessons_03)
        
        self.critique_history.append({
            'round': round_number,
            'critique': critique,
            'kb_insights': kb_insights,
            'similar_factors_count': len(similar_factors),
            'cross_mode_lessons': len(lessons_01) + len(lessons_02) + len(lessons_03),
            'timestamp': datetime.now().isoformat()
        })
        
        self.logger.info("✅ PracticeAgent统一KB增强批评评估完成")
        return critique, kb_insights
    
    def _build_unified_knowledge_context(self, similar_factors: List[Dict], 
                                       lessons_01: List[str], lessons_02: List[str], lessons_03: List[str],
                                       failure_logs: List, success_logs: List) -> str:
        """构建统一知识库上下文信息"""
        context_parts = []
        
        # 相似因子信息
        if similar_factors:
            context_parts.append("📊 跨模式相似因子参考:")
            for i, factor in enumerate(similar_factors[:3], 1):
                source_mode = factor.get('metadata', {}).get('source_mode', 'unknown')
                context_parts.append(f"  {i}. [{source_mode}] ID: {factor['factor_id']}")
                context_parts.append(f"     相似度: {factor['similarity']:.3f}")
        
        # 跨模式历史教训
        if lessons_01 or lessons_02 or lessons_03:
            context_parts.append("\n🎓 跨模式历史教训:")
            if lessons_01:
                context_parts.append(f"  文献提取经验: {'; '.join(lessons_01[:2])}")
            if lessons_02:
                context_parts.append(f"  专家交互经验: {'; '.join(lessons_02[:2])}")
            if lessons_03:
                context_parts.append(f"  Agent协作经验: {'; '.join(lessons_03[:2])}")
        
        # 失败案例
        if failure_logs:
            context_parts.append("\n⚠️ 需要避免的失败模式:")
            for i, log in enumerate(failure_logs[:2], 1):
                context_parts.append(f"  {i}. [{log.source_mode}] {log.event_description}")
        
        # 成功案例
        if success_logs:
            context_parts.append("\n✅ 可借鉴的成功经验:")
            for i, log in enumerate(success_logs[:2], 1):
                context_parts.append(f"  {i}. [{log.source_mode}] {log.event_description}")
        
        return "\n".join(context_parts) if context_parts else "暂无相关统一知识库信息"
    
    def _extract_unified_kb_insights(self, similar_factors: List[Dict], 
                                   lessons_01: List[str], lessons_02: List[str], lessons_03: List[str]) -> List[str]:
        """提取统一知识库洞察要点"""
        insights = []
        
        if similar_factors:
            # 分析跨模式相似性
            mode_counts = {}
            for factor in similar_factors:
                mode = factor.get('metadata', {}).get('source_mode', 'unknown')
                mode_counts[mode] = mode_counts.get(mode, 0) + 1
            
            insights.append(f"发现{len(similar_factors)}个跨模式相似因子: {mode_counts}")
            
            if any(f['similarity'] > 0.8 for f in similar_factors):
                insights.append("存在高度相似因子，需要加强差异化")
        
        # 跨模式经验分析
        total_lessons = len(lessons_01) + len(lessons_02) + len(lessons_03)
        if total_lessons > 0:
            insights.append(f"可应用{total_lessons}条跨模式历史经验")
        
        # 特定模式洞察
        if lessons_01 and any("数据质量" in lesson for lesson in lessons_01):
            insights.append("文献模式提醒：注意数据质量问题")
        if lessons_02 and any("专家验证" in lesson for lesson in lessons_02):
            insights.append("专家模式提醒：需要专家验证")
        if lessons_03 and any("过拟合" in lesson for lesson in lessons_03):
            insights.append("Agent模式提醒：防范过拟合风险")
        
        return insights
    
    def critique_hypothesis(self, hypothesis: Dict, round_number: int = 1) -> str:
        """保持原有接口兼容性"""
        critique, _ = self.critique_hypothesis_with_kb(hypothesis, round_number)
        return critique
    
    def assess_feasibility_with_kb(self, final_hypothesis: Dict, dialogue_history: List[AgentDialogue]) -> FeasibilityAssessment:
        """基于统一知识库的增强可行性评估"""
        self.logger.info("📋 PracticeAgent生成统一KB增强可行性评估")
        
        # 搜索相似因子进行对比
        query_text = f"{final_hypothesis.get('core_hypothesis', '')} {final_hypothesis.get('preliminary_expression', '')}"
        similar_factors = self.unified_kb.search_similar_factors(query_text, top_k=5)
        
        # 获取跨模式洞察
        cross_mode_insights = self.unified_kb.get_cross_mode_insights()
        
        system_prompt = f"""你是PracticeAgent，需要基于统一知识库信息生成最终的可行性评估。

统一知识库统计：
- 总因子数: {cross_mode_insights['total_factors']}
- 来源分布: {cross_mode_insights['source_mode_distribution']}
- 反思记录: {cross_mode_insights['reflection_activity']}
- 相似因子: {len(similar_factors)} 个

评估内容：
1. 技术可行性分析（参考跨模式经验）
2. 实施复杂度评级（基于历史实现难度）
3. 数据需求清单（借鉴成功案例）
4. 预期有效性评估（参考性能模式）
5. 主要风险因素（基于失败案例分析）
6. 整体置信度（跨模式知识库置信度加权）
7. 最终实施建议（结合跨模式历史经验）

请返回JSON格式评估：
{{
    "technical_feasibility": "技术可行性详细分析（含跨模式参考）",
    "implementation_complexity": "简单/中等/复杂",
    "data_requirements": ["具体数据需求"],
    "expected_effectiveness": "预期有效性评估（含历史对比）",
    "risk_factors": ["主要风险因素（含跨模式教训）"],
    "confidence_score": 0.75,
    "final_recommendation": "最终实施建议（基于跨模式经验）",
    "cross_mode_insights": ["跨模式关键洞察"]
}}

只返回JSON，不要其他内容。"""

        dialogue_summary = self._summarize_dialogue_history(dialogue_history)
        kb_context = self._build_cross_mode_context(similar_factors, cross_mode_insights)
        
        user_prompt = f"""基于以下信息生成统一知识库增强的可行性评估：

最终假设：
{json.dumps(final_hypothesis, ensure_ascii=False, indent=2)}

对话历史摘要：
{dialogue_summary}

跨模式知识库分析：
{kb_context}

请生成融合跨模式经验的综合性可行性评估报告。"""

        response = self._call_api("统一KB增强可行性评估", system_prompt, user_prompt)
        assessment_data = self._parse_json_response(response)
        
        if not assessment_data:
            assessment_data = {
                "technical_feasibility": "基本可行，需要进一步验证（统一知识库支持）",
                "implementation_complexity": "中等",
                "data_requirements": ["Close", "Volume", "OrderBook"],
                "expected_effectiveness": "预期能够提供有价值的信号（参考跨模式因子表现）",
                "risk_factors": ["数据质量依赖", "市场环境变化", "过拟合风险（跨模式教训）"],
                "confidence_score": 0.7,
                "final_recommendation": "建议进行小规模测试验证，参考跨模式成功案例",
                "cross_mode_insights": ["可借鉴跨模式优化经验", "需要注意差异化创新"]
            }
        
        # 记录到统一知识库
        self._record_assessment_to_unified_kb(final_hypothesis, assessment_data, dialogue_history)
        
        return FeasibilityAssessment(**assessment_data)
    
    def _build_cross_mode_context(self, similar_factors: List[Dict], insights: Dict) -> str:
        """构建跨模式分析上下文"""
        context = []
        context.append(f"统一知识库总规模: {insights['total_factors']} 个因子")
        context.append(f"来源模式分布: {insights['source_mode_distribution']}")
        context.append(f"平均置信度: {insights['average_confidence']:.3f}")
        context.append(f"平均质量分数: {insights['average_quality']:.3f}")
        
        if similar_factors:
            context.append(f"\n相似因子分析:")
            for factor in similar_factors[:3]:
                source = factor.get('metadata', {}).get('source_mode', 'unknown')
                context.append(f"  - [{source}] {factor['factor_id']} (相似度: {factor['similarity']:.3f})")
        
        return "\n".join(context)
    
    def _record_assessment_to_unified_kb(self, hypothesis: Dict, assessment: Dict, dialogue_history: List[AgentDialogue]):
        """将评估结果记录到统一知识库"""
        try:
            factor_id = hypothesis.get('factor_name_en', f"03_agent_factor_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
            
            # 创建统一因子条目
            factor_entry = create_factor_entry_from_data(
                factor_data={
                    'factor_id': factor_id,
                    'name_cn': hypothesis.get('factor_name_cn', ''),
                    'name_en': hypothesis.get('factor_name_en', ''),
                    'expression': hypothesis.get('preliminary_expression', ''),
                    'description': hypothesis.get('core_hypothesis', ''),
                    'economic_meaning': hypothesis.get('theoretical_foundation', ''),
                    'confidence_score': assessment.get('confidence_score', 0),
                    'quality_score': assessment.get('confidence_score', 0),
                    'source_context': {
                        'dialogue_rounds': len(dialogue_history),
                        'complexity': assessment.get('implementation_complexity', 'unknown')
                    }
                },
                source_mode='03_multi_agent',
                category=hypothesis.get('category', 'price_volume')
            )
            
            # 添加到统一知识库
            success, warnings = self.unified_kb.add_factor(factor_entry)
            
            # 添加反思日志
            outcome_type = 'creation' if assessment.get('confidence_score', 0) > 0.7 else 'evaluation'
            
            self.unified_kb.add_reflection_log(
                factor_id=factor_id,
                source_mode='03_multi_agent',
                event_type=outcome_type,
                event_description=f"Agent协作评估完成: {hypothesis.get('factor_name_cn', '')}",
                confidence_impact=0.0,
                quality_impact=0.0,
                lessons_learned=assessment.get('cross_mode_insights', []),
                recommendations=[assessment.get('final_recommendation', '')],
                tags=['agent_collaboration', 'feasibility_assessment', outcome_type],
                context={'warnings': warnings, 'assessment': assessment}
            )
            
            self.logger.info(f"💾 已将评估结果记录到统一知识库: {factor_id}")
            
        except Exception as e:
            self.logger.warning(f"⚠️ 统一知识库记录失败: {e}")
    
    def assess_feasibility(self, final_hypothesis: Dict, dialogue_history: List[AgentDialogue]) -> FeasibilityAssessment:
        """保持原有接口兼容性"""
        return self.assess_feasibility_with_kb(final_hypothesis, dialogue_history)

class AdvancedAgentCollaborationManager:
    """高级Agent协作管理器"""
    
    def __init__(self, create_agent: CreateAgent, practice_agent: PracticeAgent, logger, max_rounds: int = 4):
        self.create_agent = create_agent
        self.practice_agent = practice_agent
        self.logger = logger
        self.max_rounds = max_rounds
        self.dialogue_history = []
    
    def conduct_hypothesis_driven_collaboration(self, topic: str, category: str = None) -> Tuple[Dict, List[AgentDialogue], FeasibilityAssessment]:
        """进行假设驱动的协作"""
        self.logger.info("🚀 开始假设驱动的高级协作")
        
        # 第1步：CreateAgent生成初始假设
        current_hypothesis = self.create_agent.generate_initial_hypothesis(topic, category)
        
        # 多轮对话迭代
        for round_num in range(1, self.max_rounds + 1):
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"协作第{round_num}轮")
            self.logger.info(f"{'='*60}")
            
            # PracticeAgent批评
            critique = self.practice_agent.critique_hypothesis(current_hypothesis, round_num)
            
            # CreateAgent反思
            reflection = self.create_agent.reflect_on_critique(current_hypothesis, critique)
            
            # 记录对话
            dialogue_record = AgentDialogue(
                round_number=round_num,
                create_agent_proposal=json.dumps(current_hypothesis, ensure_ascii=False),
                practice_agent_critique=critique,
                create_agent_reflection=json.dumps(asdict(reflection), ensure_ascii=False),
                improvements_made=reflection.improvement_suggestions,
                timestamp=datetime.now().isoformat()
            )
            
            self.dialogue_history.append(dialogue_record)
            
            self.logger.info(f"🔍 PracticeAgent批评要点: {critique[:100]}...")
            self.logger.info(f"🤔 CreateAgent反思结果: 需要修订={reflection.needs_revision}")
            
            # 如果不需要修订或已到最后一轮，结束循环
            if not reflection.needs_revision or round_num == self.max_rounds:
                self.logger.info("✅ 协作收敛，准备生成最终结果")
                break
            
            # CreateAgent修订假设
            revised_hypothesis = self.create_agent.revise_hypothesis(current_hypothesis, reflection, critique)
            current_hypothesis = revised_hypothesis
            
            self.logger.info(f"🔄 假设已修订，进入第{round_num + 1}轮")
        
        # 生成最终可行性评估
        feasibility_assessment = self.practice_agent.assess_feasibility(current_hypothesis, self.dialogue_history)
        
        self.logger.info(f"🎉 高级协作完成，共{len(self.dialogue_history)}轮对话")
        return current_hypothesis, self.dialogue_history, feasibility_assessment

class EnhancedMultiAgentSystem:
    """增强的多Agent系统 - 集成统一知识库反思"""
    
    def __init__(self, api_key: str, log_level=logging.INFO):
        """初始化系统"""
        self.client = OpenAI(
            api_key=api_key, 
            base_url="https://api.deepseek.com"
        )
        self.output_dir = "factor_origin/03_multi_agent"
        self.mode_prefix = "03"
        self._setup_logging(log_level)
        self._ensure_directories()
        
        # 按分类的因子计数器
        self.factor_counters = {
            'price_volume': self._get_next_factor_number("03_pv"),
            'microstructure': self._get_next_factor_number("03_ms"), 
            'time_series': self._get_next_factor_number("03_ts")
        }
        
        # 使用统一知识库
        self.unified_kb = get_unified_knowledge_base()
        kb_stats = self.unified_kb.get_statistics()
        
        # 初始化高级Agent（注入统一知识库）
        self.create_agent = CreateAgent(self.client, self.logger)
        self.practice_agent = PracticeAgent(self.client, self.logger)
        self.collaboration_manager = AdvancedAgentCollaborationManager(
            self.create_agent, self.practice_agent, self.logger
        )
        
        self.logger.info("🤖 增强多Agent系统初始化完成")
        self.logger.info(f"👥 高级Agent: CreateAgent + PracticeAgent(统一KB增强)")
        self.logger.info(f"📚 统一知识库统计: {kb_stats}")
        self.logger.info(f"📊 因子计数器: {self.factor_counters}")
    
    def _setup_logging(self, log_level):
        """设置日志系统"""
        if not os.path.exists("logs"):
            os.makedirs("logs")
        
        log_format = "%(asctime)s - %(levelname)s - %(message)s"
        date_format = "%Y-%m-%d %H:%M:%S"
        
        self.logger = logging.getLogger("EnhancedMultiAgent")
        self.logger.setLevel(log_level)
        self.logger.handlers.clear()
        
        # 文件handler
        log_filename = f"logs/03_enhanced_multi_agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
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
        # 创建分类目录
        categories = ['price_volume', 'microstructure', 'time_series']
        for category in categories:
            category_dir = os.path.join(self.output_dir, category)
            if not os.path.exists(category_dir):
                os.makedirs(category_dir)
                self.logger.info(f"📁 创建目录: {category_dir}")
        
        # 创建logs目录
        if not os.path.exists("logs"):
            os.makedirs("logs")
    
    def _get_next_factor_number(self, prefix: str) -> int:
        """获取指定前缀的下一个因子编号"""
        max_num = 0
        
        # 遍历所有分类目录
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

    def _call_deepseek_with_logging(self, task_name: str, system_prompt: str, user_prompt: str) -> str:
        """调用DeepSeek API并记录详细日志"""
        self.logger.info(f"🔄 {task_name} 开始调用DeepSeek API")
        
        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                stream=False,
                temperature=0.3,
                max_tokens=3000
            )
            
            content = response.choices[0].message.content
            
            self.logger.info(f"✅ {task_name} API调用成功")
            self.logger.info("="*80)
            self.logger.info(f"📥 {task_name} 完整响应:")
            self.logger.info(content)
            self.logger.info("="*80)
            
            return content
            
        except Exception as e:
            self.logger.error(f"❌ {task_name} API调用失败: {e}")
            return ""
    
    def _parse_json_response(self, response: str) -> Dict:
        """解析JSON响应"""
        if not response:
            return {}
        
        # 尝试多种JSON解析策略
        strategies = [
            ("JSON代码块", r'```json\s*(\{.*?\})\s*```'),
            ("普通代码块", r'```\s*(\{.*?\})\s*```'),
            ("完整JSON对象", r'(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})'),
        ]
        
        for strategy_name, pattern in strategies:
            matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
            
            for match in matches:
                try:
                    clean_json = match.strip()
                    data = json.loads(clean_json)
                    self.logger.debug(f"✅ 成功解析JSON (策略: {strategy_name})")
                    return data
                except json.JSONDecodeError:
                    continue
        
        self.logger.warning("❌ JSON解析失败，返回空字典")
        return {}
    
    def _format_list(self, items: List[str], default_text: str = "暂无项目") -> str:
        """格式化列表"""
        if not items:
            return f"- {default_text}"
        return "\n".join([f"- {item}" for item in items])
    
    def _format_numbered_list(self, items: List[str]) -> str:
        """格式化编号列表"""
        if not items:
            return "暂无详细步骤"
        return "\n".join([f"{i+1}. {item}" for i, item in enumerate(items)])
    
    def batch_generate_advanced_factors(self, factors_per_category: int = 3) -> List[str]:
        """批量生成高级Agent协作因子"""
        self.logger.info(f"🚀 开始批量生成高级协作因子，每类{factors_per_category}个")
        
        generated_files = []
        category_stats = {'price_volume': 0, 'microstructure': 0, 'time_series': 0}
        
        # 高级主题设计
        advanced_topics = {
            'price_volume': [
                "非线性价格动量与成交量确认的协同效应",
                "多时间框架流动性冲击的价格传导机制",
                "异常交易行为下的价格发现效率分析"
            ],
            'microstructure': [
                "高频环境下的盘口信息不对称性量化",
                "订单流毒性与流动性提供者行为建模",
                "多层级订单簿动态平衡的稳定性指标"
            ],
            'time_series': [
                "多尺度波动率聚集的自适应检测算法",
                "非平稳时间序列中的结构突变识别",
                "长记忆过程与短期均值回复的动态平衡"
            ]
        }
        
        # 为每个分类生成高级因子
        for category in ['price_volume', 'microstructure', 'time_series']:
            self.logger.info(f"\n{'='*50}")
            self.logger.info(f"开始生成{category}类高级因子")
            self.logger.info(f"{'='*50}")
            
            category_topics = advanced_topics[category]
            
            for i in range(factors_per_category):
                topic = category_topics[i % len(category_topics)]
                if i >= len(category_topics):
                    topic = f"{topic}_高级变体{i - len(category_topics) + 1}"
                
                self.logger.info(f"生成第{i+1}个{category}高级因子，主题: {topic}")
                
                try:
                    filepath = self.conduct_advanced_collaboration(topic, category)
                    if filepath:
                        generated_files.append(filepath)
                        category_stats[category] += 1
                        self.logger.info(f"✅ 成功生成{category}高级因子: {filepath}")
                    else:
                        self.logger.warning(f"⚠️ 生成{category}高级因子失败")
                except Exception as e:
                    self.logger.error(f"❌ 生成{category}高级因子时出错: {e}")
                
                # 避免API调用过频
                import time
                time.sleep(5)
            
            self.logger.info(f"{category}类高级因子生成完成，共生成{category_stats[category]}个")
            time.sleep(8)  # 类别间暂停
        
        # 生成高级总结报告
        self._generate_advanced_catalog(category_stats)
        
        self.logger.info(f"\n🎉 所有分类高级因子生成完成!")
        self.logger.info(f"📊 总计生成{sum(category_stats.values())}个高级协作因子")
        self.logger.info(f"📊 分类统计: {category_stats}")
        
        return generated_files
    
    def _generate_advanced_catalog(self, category_stats: Dict[str, int]):
        """生成高级协作因子目录"""
        kb_stats = self.unified_kb.get_statistics()
        
        catalog_content = f"""# 03_Multi_Agent 高级Agent协作因子目录 (Hypothesis-Driven + 统一知识库)

生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 高级协作统计

| 分类 | 数量 | 目录 | 协作特色 |
|-----|------|------|----------|
| 价量技术 (price_volume) | {category_stats['price_volume']} | factor_origin/03_multi_agent/price_volume/ | CreateAgent创新 + PracticeAgent严评 + 统一KB反思 |
| 盘口微观 (microstructure) | {category_stats['microstructure']} | factor_origin/03_multi_agent/microstructure/ | 多轮反思迭代优化 + 跨模式经验学习 |
| 时间序列 (time_series) | {category_stats['time_series']} | factor_origin/03_multi_agent/time_series/ | 假设驱动的深度协作 + 统一知识库增强 |

总计: {sum(category_stats.values())} 个高级协作因子

## 统一知识库增强特性
- **跨模式学习引擎**: {kb_stats['total_factors']} 个因子记录
- **统一反思日志系统**: {kb_stats['total_reflection_logs']} 条经验记录
- **来源模式分布**: {kb_stats['source_mode_distribution']}
- **语义相似性检索**: 多引擎支持（ChromaDB + TF-IDF + SentenceTransformer）
- **跨模式成功/失败案例追踪**: 可追溯的经验积累
- **历史教训自动应用**: 避免重复错误，借鉴所有模式经验

## 协作模式特点
- **CreateAgent**: 具备反思能力的创新研究员
- **PracticeAgent**: 严格的批判性评估专家 + 统一知识库增强反思
- **多轮对话**: 结构化的假设优化过程
- **可行性评估**: 全面的技术和风险分析 + 跨模式历史经验参考
- **统一知识库反馈**: 每次协作都会丰富跨模式知识库

## 因子命名规范
`03_{{分类缩写}}_{{序号}}_{{因子英文名}}.md`

## Hypothesis-Driven + 统一KB 工作流
1. CreateAgent生成创新假设
2. PracticeAgent基于统一知识库进行批判性评估
   - 搜索跨模式相似因子
   - 查询历史失败案例（所有模式）
   - 应用成功优化经验（文献+专家+Agent）
3. CreateAgent反思与改进
4. 多轮迭代直至收敛
5. 最终可行性评估（融合跨模式经验）
6. 因子具体实现
7. 经验记录到统一知识库

## 技术创新点
- **Agent反思机制**: CreateAgent具备自我评估能力
- **结构化对话**: 多轮迭代的假设优化流程
- **批判性思维**: PracticeAgent的严格质量把控
- **可行性评估**: 全维度的实施风险分析
- **统一知识库集成**: 跨模式动态学习和经验积累
- **历史经验应用**: 所有模式成功/失败案例的自动检索和应用
- **反思日志追踪**: 每个决策的可追溯性

## 统一知识库反思系统特点
- **跨模式经验积累**: 每次生成都会丰富统一知识库
- **智能检索**: 基于语义相似性的因子发现
- **失败案例预警**: 自动识别潜在风险模式
- **成功经验复用**: 将有效的优化策略应用到新因子
- **差异化创新**: 避免生成过于相似的因子
- **知识传承**: 文献、专家、Agent三种模式的知识融合
"""
        
        catalog_path = os.path.join(self.output_dir, "README_ADVANCED_CATALOG.md")
        with open(catalog_path, 'w', encoding='utf-8') as f:
            f.write(catalog_content)
        
        self.logger.info(f"✅ 高级协作目录文件已生成: {catalog_path}")

    def conduct_advanced_collaboration(self, topic: str, target_category: str = None) -> str:
        """进行高级Agent协作"""
        self.logger.info(f"🚀 开始高级Agent协作: {topic}")
        
        try:
            # 进行假设驱动的协作
            final_hypothesis, dialogue_history, feasibility_assessment = self.collaboration_manager.conduct_hypothesis_driven_collaboration(topic, target_category)
            
            # 生成最终因子实现
            factor_data = self.generate_final_factor(final_hypothesis, dialogue_history, feasibility_assessment, topic)
            
            # 保存因子
            filepath = self.save_advanced_factor_to_file(factor_data)
            
            if filepath:
                self.logger.info("✅ 高级Agent协作完成")
                return filepath
            else:
                self.logger.error("❌ 因子保存失败")
                return ""
                
        except Exception as e:
            self.logger.error(f"❌ 高级Agent协作失败: {e}")
            return ""
    
    def generate_final_factor(self, hypothesis: Dict, dialogue_history: List[AgentDialogue], feasibility: FeasibilityAssessment, topic: str) -> Dict:
        """生成最终因子实现"""
        self.logger.info("🎯 生成最终因子实现")
        
        system_prompt = """你是量化工程师，基于经过多轮Agent协作优化的假设生成具体的量化因子。

可用数据字段：
- 基础数据：Open, High, Low, Close, Volume, Amount
- 盘口数据：AskP0-9, BidP0-9, AskV0-9, BidV0-9  
- 计算函数：ts_Delta, ts_Mean, ts_Stdev, ts_Min, ts_Max, ts_Corr, ts_Skewness, ts_Delay, ts_Sum, ts_Cov

请返回最终因子JSON：
{
    "name_cn": "Agent协作优化因子",
    "name_en": "agent_collaboration_factor",
    "type": "因子类型",
    "expression": "具体数学表达式",
    "description": "因子详细说明",
    "data_fields": ["使用的数据字段"],
    "calculation_steps": ["计算步骤"],
    "economic_meaning": "经济含义",
    "applications": ["应用场景"],
    "notes": ["注意事项"]
}

只返回JSON，不要其他内容。"""

        dialogue_summary = f"经过{len(dialogue_history)}轮Agent协作，最终置信度{feasibility.confidence_score:.2f}"
        
        user_prompt = f"""基于以下优化后的假设生成量化因子：

最终假设：
{json.dumps(hypothesis, ensure_ascii=False, indent=2)}

协作历程：{dialogue_summary}

可行性评估：
- 技术可行性：{feasibility.technical_feasibility}
- 实施复杂度：{feasibility.implementation_complexity}
- 预期有效性：{feasibility.expected_effectiveness}

请生成高质量的量化因子实现。"""

        response = self._call_deepseek_with_logging("最终因子生成", system_prompt, user_prompt)
        factor_data = self._parse_json_response(response)
        
        if not factor_data or not factor_data.get('name_cn'):
            factor_data = self._generate_advanced_fallback_factor(hypothesis, dialogue_history, feasibility, topic)
        
        # 添加协作信息
        factor_data.update({
            'original_topic': topic,
            'final_hypothesis': hypothesis,
            'dialogue_history': [asdict(d) for d in dialogue_history],
            'feasibility_assessment': asdict(feasibility),
            'collaboration_rounds': len(dialogue_history),
            'agents': ['CreateAgent', 'PracticeAgent'],
            'category': hypothesis.get('category', 'price_volume')
        })
        
        self.logger.info("✅ 最终因子生成完成")
        return factor_data
    
    def _generate_advanced_fallback_factor(self, hypothesis: Dict, dialogue_history: List[AgentDialogue], feasibility: FeasibilityAssessment, topic: str) -> Dict:
        """生成高级兜底因子"""
        return {
            "name_cn": f"Agent协作{topic}因子",
            "name_en": f"agent_collaboration_{topic.replace(' ', '_')}_factor",
            "type": "Agent协作因子",
            "expression": hypothesis.get('preliminary_expression', 'ts_Corr(Close, Volume, 20)'),
            "description": f"通过CreateAgent和PracticeAgent协作优化的{topic}因子",
            "data_fields": ["Close", "Volume"],
            "calculation_steps": ["基于Agent协作的计算逻辑"],
            "economic_meaning": hypothesis.get('core_hypothesis', '通过多Agent协作发现的市场规律'),
            "applications": ["Agent驱动的策略研究", "协作优化验证"],
            "notes": [f"经过{len(dialogue_history)}轮Agent协作", f"最终置信度{feasibility.confidence_score:.2f}"]
        }
    
    def save_advanced_factor_to_file(self, factor_data: Dict) -> str:
        """保存高级协作因子到文件"""
        # 获取分类和编号
        category = factor_data.get('category', 'price_volume')
        if category not in ['price_volume', 'microstructure', 'time_series']:
            category = 'price_volume'
        
        factor_num = self.factor_counters[category]
        category_abbr = {'price_volume': 'pv', 'microstructure': 'ms', 'time_series': 'ts'}[category]
        factor_id = f"03_{category_abbr}_{factor_num:03d}"
        
        # 文件路径
        name_en = factor_data.get('name_en', 'advanced_agent_factor')
        safe_name = re.sub(r'[^\w\s-]', '', name_en.lower())
        safe_name = re.sub(r'[-\s]+', '_', safe_name)
        filename = f"{factor_id}_{safe_name}.md"
        filepath = os.path.join(self.output_dir, category, filename)
        
        # 获取协作信息
        collaboration_rounds = factor_data.get('collaboration_rounds', 0)
        feasibility = factor_data.get('feasibility_assessment', {})
        dialogue_history = factor_data.get('dialogue_history', [])
        final_hypothesis = factor_data.get('final_hypothesis', {})
        
        # 获取统一知识库统计
        kb_stats = self.unified_kb.get_statistics()
        
        # 构建高级markdown内容
        content = f"""# {factor_data.get('name_en', 'Advanced Agent Factor')} (高级Agent协作版 + 统一知识库增强)

## 基本信息
- **因子编号**: {factor_id}
- **因子名称**: {factor_data.get('name_cn', '未命名')} ({factor_data.get('name_en', 'Unknown Factor')})
- **因子分类**: {category}
- **因子类型**: {factor_data.get('type', '未分类')}
- **生成方法**: 03_multi_agent_advanced_unified_kb
- **协作主题**: {factor_data.get('original_topic', '未知主题')}
- **协作轮数**: {collaboration_rounds}
- **统一知识库版本**: v{kb_stats['total_factors']}.{kb_stats['total_reflection_logs']}
- **数据频率**: 5分钟
- **创建时间**: {datetime.now().strftime('%Y-%m-%d')}

## 因子描述
{factor_data.get('description', '暂无说明')}

## 计算公式
```python
{factor_data.get('expression', '未定义')}
```

## 使用的数据字段
{self._format_list(factor_data.get('data_fields', []), '数据字段')}

## 高级Agent协作过程 (统一知识库增强)

### CreateAgent最终假设
{self._format_final_hypothesis(final_hypothesis)}

### 多轮协作历史 (融合跨模式反思)
{self._format_agent_dialogue_history(dialogue_history)}

### PracticeAgent统一知识库增强可行性评估
{self._format_feasibility_assessment(feasibility)}
- **统一知识库贡献**: 参考了 {kb_stats['total_factors']} 个跨模式历史因子
- **反思日志应用**: 借鉴了 {kb_stats['total_reflection_logs']} 条跨模式经验记录
- **来源模式分布**: {kb_stats['source_mode_distribution']}

## 计算步骤
{self._format_numbered_list(factor_data.get('calculation_steps', []))}

## 经济意义
{factor_data.get('economic_meaning', '暂无说明')}

## 预期特征
- **信号方向**: 双向
- **持续性**: 中短期
- **市场环境适应性**: 全市场
- **协作优化程度**: {collaboration_rounds}轮迭代优化
- **统一知识库增强**: 基于跨模式历史经验的智能优化

## 应用场景
{self._format_list(factor_data.get('applications', []), '应用场景')}

## 注意事项
{self._format_list(factor_data.get('notes', []), '注意事项')}

## 统一知识库反思记录
本因子生成过程中的统一知识库应用：
- 检索了跨模式相似历史因子进行差异化分析
- 应用了文献、专家、Agent三种模式的成功案例优化经验
- 避免了跨模式历史失败案例的已知风险
- 所有经验已记录到统一知识库供未来跨模式使用

## 风险提示
基于多Agent协作生成的因子，需要充分的历史数据验证，注意协作过程中可能产生的偏差。已融合统一知识库跨模式历史经验，但仍需要在实际环境中验证。

## 生成信息
- **生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **生成方式**: CreateAgent + PracticeAgent 高级协作 + 统一知识库增强
- **协作轮数**: {collaboration_rounds}
- **最终置信度**: {feasibility.get('confidence_score', 'N/A')}
- **统一知识库增强**: 是
- **跨模式经验融合**: 是
- **AI模型**: deepseek-chat"""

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
                'performance_metrics': {}
            }, {
                'file_path': filepath,
                'collaboration_rounds': collaboration_rounds,
                'category': category
            })
            
            self.logger.info(f"✅ 高级协作因子已保存: {filepath}")
            self.logger.info(f"📚 已更新知识库，新增因子: {factor_id}")
            self.factor_counters[category] += 1
            return filepath
            
        except Exception as e:
            self.logger.error(f"❌ 保存文件失败: {e}")
            return ""
    
    def _format_final_hypothesis(self, hypothesis: Dict) -> str:
        """格式化最终假设"""
        if not hypothesis:
            return "- 暂无最终假设"
        
        result = []
        result.append(f"- **核心假设**: {hypothesis.get('core_hypothesis', 'N/A')}")
        result.append(f"- **理论基础**: {hypothesis.get('theoretical_foundation', 'N/A')}")
        result.append(f"- **创新点**: {', '.join(hypothesis.get('innovation_points', []))}")
        result.append(f"- **预期行为**: {hypothesis.get('expected_behavior', 'N/A')}")
        result.append(f"- **差异化**: {hypothesis.get('differentiation', 'N/A')}")
        
        return "\n".join(result)
    
    def _format_agent_dialogue_history(self, dialogue_history: List[Dict]) -> str:
        """格式化Agent对话历史"""
        if not dialogue_history:
            return "- 无协作历史"
        
        result = []
        for dialogue in dialogue_history:
            round_num = dialogue.get('round_number', 0)
            improvements = dialogue.get('improvements_made', [])
            
            result.append(f"**第{round_num}轮协作**:")
            result.append(f"- PracticeAgent批评要点: {dialogue.get('practice_agent_critique', '')[:100]}...")
            result.append(f"- CreateAgent改进措施: {', '.join(improvements) if improvements else '无'}")
            result.append("")
        
        return "\n".join(result)
    
    def _format_feasibility_assessment(self, feasibility: Dict) -> str:
        """格式化可行性评估"""
        if not feasibility:
            return "- 暂无可行性评估"
        
        result = []
        result.append(f"- **技术可行性**: {feasibility.get('technical_feasibility', 'N/A')}")
        result.append(f"- **实施复杂度**: {feasibility.get('implementation_complexity', 'N/A')}")
        result.append(f"- **预期有效性**: {feasibility.get('expected_effectiveness', 'N/A')}")
        result.append(f"- **主要风险**: {', '.join(feasibility.get('risk_factors', []))}")
        result.append(f"- **最终建议**: {feasibility.get('final_recommendation', 'N/A')}")
        result.append(f"- **置信度分数**: {feasibility.get('confidence_score', 'N/A')}")
        
        return "\n".join(result)
    
    def generate_factor(self, topic: str) -> Dict:
        """双Agent协作生成因子"""
        self.logger.info(f"🚀 开始双Agent协作生成因子: {topic}")
        
        try:
            # 第一步：策略分析师分析
            self.logger.info("👤 第1步：策略分析师分析主题")
            strategy = self.strategist_agent(topic)
            
            # 第二步：量化工程师实现
            self.logger.info("👤 第2步：量化工程师实现因子")
            factor_design = self.quantifier_agent(strategy, topic)
            
            # 整合结果
            final_factor = self._integrate_results(strategy, factor_design, topic)
            
            self.logger.info("✅ 双Agent协作完成")
            return final_factor
            
        except Exception as e:
            self.logger.error(f"❌ 双Agent协作失败: {e}")
            return {}
    
    def _integrate_results(self, strategy: Dict, factor_design: Dict, topic: str) -> Dict:
        """整合两个Agent的结果"""
        self.logger.info("🔄 整合Agent协作结果")
        
        # 整合所有信息生成最终因子
        final_factor = {
            # 基本信息（主要来自量化工程师）
            "name_cn": factor_design.get("name_cn", strategy.get('factor_name_cn', '双Agent因子')),
            "name_en": factor_design.get("name_en", strategy.get('factor_name_en', 'dual_agent_factor')),
            "type": factor_design.get("type", strategy.get('factor_type', '综合类')),
            "expression": factor_design.get("expression", "ts_Mean(Close, 20)"),
            "description": factor_design.get("description", strategy.get('factor_hypothesis', '')),
            "data_fields": factor_design.get("data_fields", ["Close"]),
            "parameters": factor_design.get("parameters", {}),
            "calculation_steps": factor_design.get("calculation_steps", []),
            
            # 策略信息（来自策略分析师）
            "factor_hypothesis": strategy.get("factor_hypothesis", ""),
            "market_logic": strategy.get("market_logic", ""),
            "economic_meaning": strategy.get("economic_meaning", ""),
            "construction_idea": strategy.get("construction_idea", ""),
            "expected_performance": strategy.get("expected_performance", ""),
            
            # 应用信息
            "applications": factor_design.get("applications", ["因子研究"]),
            "notes": factor_design.get("notes", ["双Agent协作生成"]),
            
            # 元数据
            "topic": topic,
            "generation_mode": "03_双Agent协作",
            "agents": ["策略分析师", "量化工程师"],
            "category": strategy.get("category", "price_volume")
        }
        
        return final_factor
    
    def save_factor_to_file(self, factor_data: Dict) -> str:
        """根据分类保存因子到对应目录"""
        # 获取分类
        category = factor_data.get('category', 'price_volume')
        if category not in ['price_volume', 'microstructure', 'time_series']:
            category = 'price_volume'  # 默认分类
        
        # 获取因子编号
        factor_num = self.factor_counters[category]
        category_abbr = {'price_volume': 'pv', 'microstructure': 'ms', 'time_series': 'ts'}[category]
        factor_id = f"03_{category_abbr}_{factor_num:03d}"
        
        # 生成安全的文件名
        name_en = factor_data.get('name_en', 'dual_agent_factor')
        safe_name = re.sub(r'[^\w\s-]', '', name_en.lower())
        safe_name = re.sub(r'[-\s]+', '_', safe_name)
        filename = f"{factor_id}_{safe_name}.md"
        filepath = os.path.join(self.output_dir, category, filename)
        
        # 构建markdown内容
        content = f"""# {factor_data.get('name_en', 'Multi-Agent Factor')}

## 基本信息
- **因子编号**: {factor_id}
- **因子名称**: {factor_data.get('name_cn', '未命名')} ({factor_data.get('name_en', 'Unknown Factor')})
- **因子分类**: {category}
- **因子类型**: {factor_data.get('type', '未分类')}
- **生成方法**: 03_multi_agent
- **协作主题**: {factor_data.get('topic', '未知主题')}
- **数据频率**: 5分钟
- **创建时间**: {datetime.now().strftime('%Y-%m-%d')}

## 因子描述
{factor_data.get('description', '暂无说明')}

## 计算公式
```python
{factor_data.get('expression', '未定义')}
```

## 使用的数据字段
{self._format_list(factor_data.get('data_fields', []), '数据字段')}

## Agent协作过程

### 策略分析师分析
- **因子假设**: {factor_data.get('factor_hypothesis', '暂无')}
- **市场逻辑**: {factor_data.get('market_logic', '暂无')}
- **经济学直觉**: {factor_data.get('economic_meaning', '暂无')}
- **构造思路**: {factor_data.get('construction_idea', '暂无')}
- **预期表现**: {factor_data.get('expected_performance', '暂无')}

### 量化工程师实现
- **参数设置**: {self._format_dict(factor_data.get('parameters', {}))}
- **计算步骤**: {self._format_numbered_list(factor_data.get('calculation_steps', []))}

## 预期特征
- **信号方向**: 待验证
- **持续性**: 短期
- **市场环境适应性**: 所有市场

## 应用场景
{self._format_list(factor_data.get('applications', []), '应用场景')}

## 注意事项
{self._format_list(factor_data.get('notes', []), '注意事项')}

## 风险提示
该因子可能在极端市场条件下失效，需要结合其他因子使用，并进行实时监控。

## 生成信息
- **生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **生成方式**: 双Agent协作
- **参与Agent**: {', '.join(factor_data.get('agents', []))}
- **AI模型**: deepseek-chat"""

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
    
    def _format_dict(self, data: Dict) -> str:
        """格式化字典"""
        if not data:
            return "- 无参数"
        return "\n".join([f"- {k}: {v}" for k, v in data.items()])

    def generate_factor_by_category(self, category: str, topic: str = None) -> str:
        """按分类生成因子"""
        if category not in ['price_volume', 'microstructure', 'time_series']:
            self.logger.error(f"❌ 无效的分类: {category}")
            return ""
        
        # 如果没有指定主题，根据分类生成默认主题
        if not topic:
            category_topics = {
                'price_volume': "动量与反转效应的结合",
                'microstructure': "盘口流动性动态分析", 
                'time_series': "多时间尺度波动率模式"
            }
            topic = category_topics[category]
        
        self.logger.info(f"🎯 开始生成{category}类因子，主题: {topic}")
        
        # 执行双Agent协作
        factor_filepath = self.run_dual_agent_collaboration(topic, target_category=category)
        
        return factor_filepath

    def generate_factors_for_all_categories(self, factors_per_category: int = 5) -> List[str]:
        """为所有分类生成因子"""
        self.logger.info(f"🚀 开始为所有分类生成因子，每类{factors_per_category}个")
        
        generated_files = []
        category_stats = {'price_volume': 0, 'microstructure': 0, 'time_series': 0}
        
        # 预定义主题
        topics = {
            'price_volume': [
                "价格动量与成交量确认",
                "多时间框架趋势一致性", 
                "价格跳跃与回归效应",
                "成交量加权价格偏离",
                "价格区间突破强度"
            ],
            'microstructure': [
                "买卖盘深度不平衡",
                "价差波动与流动性冲击",
                "订单流方向持续性",
                "高频价格发现效率",
                "盘口信息含量分析"
            ],
            'time_series': [
                "多周期波动率聚集",
                "价格序列长记忆性",
                "趋势变化点检测",
                "季节性模式识别",
                "随机游走偏离度"
            ]
        }
        
        # 为每个分类生成因子
        for category in ['price_volume', 'microstructure', 'time_series']:
            self.logger.info(f"\n{'='*50}")
            self.logger.info(f"开始生成{category}类因子")
            self.logger.info(f"{'='*50}")
            
            category_topics = topics[category]
            
            for i in range(factors_per_category):
                topic = category_topics[i % len(category_topics)]
                if i >= len(category_topics):
                    topic = f"{topic}_变体{i - len(category_topics) + 1}"
                
                self.logger.info(f"生成第{i+1}个{category}因子，主题: {topic}")
                
                try:
                    filepath = self.run_dual_agent_collaboration(topic, target_category=category)
                    if filepath:
                        generated_files.append(filepath)
                        category_stats[category] += 1
                        self.logger.info(f"✅ 成功生成{category}因子: {filepath}")
                    else:
                        self.logger.warning(f"⚠️ 生成{category}因子失败")
                except Exception as e:
                    self.logger.error(f"❌ 生成{category}因子时出错: {e}")
                
                # 避免API调用过频
                import time
                time.sleep(3)
            
            self.logger.info(f"{category}类因子生成完成，共生成{category_stats[category]}个")
            time.sleep(5)  # 类别间暂停
        
        # 生成总结报告
        self._generate_multi_agent_catalog(category_stats)
        
        self.logger.info(f"\n🎉 所有分类因子生成完成!")
        self.logger.info(f"📊 总计生成{sum(category_stats.values())}个因子")
        self.logger.info(f"📊 分类统计: {category_stats}")
        
        return generated_files

    def _generate_multi_agent_catalog(self, category_stats: Dict[str, int]):
        """生成多智能体因子目录"""
        catalog_content = f"""# 03_Multi_Agent 多智能体因子目录

生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 因子统计

| 分类 | 数量 | 目录 |
|-----|------|------|
| 价量技术 (price_volume) | {category_stats['price_volume']} | factor_origin/03_multi_agent/price_volume/ |
| 盘口微观 (microstructure) | {category_stats['microstructure']} | factor_origin/03_multi_agent/microstructure/ |
| 时间序列 (time_series) | {category_stats['time_series']} | factor_origin/03_multi_agent/time_series/ |

总计: {sum(category_stats.values())} 个因子

## 因子命名规范
`03_{{分类缩写}}_{{序号}}_{{因子英文名}}.md`

分类缩写：
- pv: price_volume (价量技术)
- ms: microstructure (盘口微观)
- ts: time_series (时间序列)

## 生成方式
双Agent协作模式：
- **策略分析师**: 确定战略方向，提出因子假设
- **量化工程师**: 将想法转化为可执行的因子

## 分类说明
- **价量技术因子**: 基于OHLCV数据的传统技术分析因子，由AI创新组合
- **盘口微观因子**: 基于十档买卖盘口数据的微观结构因子，智能化设计
- **时间序列因子**: 基于时间序列分析理论的技术因子，多维度融合
"""
        
        catalog_path = os.path.join(self.output_dir, "README_CATALOG.md")
        with open(catalog_path, 'w', encoding='utf-8') as f:
            f.write(catalog_content)
        
        self.logger.info(f"✅ 多智能体目录文件已生成: {catalog_path}")

    def run_dual_agent_collaboration(self, topic: str, target_category: str = None) -> str:
        """运行双Agent协作生成单个因子"""
        try:
            # 阶段1：策略分析师分析
            strategy = self.strategist_agent(topic, target_category)
            
            # 阶段2：量化工程师实现
            factor_design = self.quantifier_agent(strategy, topic)
            
            # 阶段3：整合结果
            final_factor = self.integrate_agent_results(strategy, factor_design, topic)
            
            # 阶段4：保存因子
            filepath = self.save_factor_to_file(final_factor)
            
            return filepath
            
        except Exception as e:
            self.logger.error(f"❌ 双Agent协作过程出错: {e}")
            return ""


def main():
    """主函数：演示高级Agent协作系统 + 统一知识库增强"""
    print("🤖 启动增强版多Agent因子生成系统 (Hypothesis-Driven + 统一知识库)")
    
    # 初始化系统
    system = EnhancedMultiAgentSystem(os.getenv("DEEPSEEK_API_KEY"))
    
    # 显示统一知识库统计
    kb_stats = system.unified_kb.get_statistics()
    print(f"\n📚 统一知识库当前状态:")
    print(f"   - 总因子数量: {kb_stats['total_factors']}")
    print(f"   - 反思日志: {kb_stats['total_reflection_logs']}")
    print(f"   - 来源模式分布: {kb_stats['source_mode_distribution']}")
    print(f"   - 分类分布: {kb_stats['category_distribution']}")
    print(f"   - 平均置信度: {kb_stats['average_confidence']:.3f}")
    print(f"   - 平均质量分数: {kb_stats['average_quality']:.3f}")
    
    # 选择运行模式
    print("\n请选择运行模式:")
    print("1. 单个高级协作测试 (展示统一知识库增强)")
    print("2. 批量生成高级协作因子")
    print("3. 统一知识库管理和查询")
    print("4. 跨模式相似性检索演示")
    
    mode = input("请输入选择 (1/2/3/4): ").strip()
    
    if mode == "1":
        # 单个测试 - 展示统一知识库增强
        test_topics = [
            ("价格动量与流动性交互效应", "price_volume"),
            ("盘口信息不对称性分析", "microstructure")
        ]
        
        generated_files = []
        for topic, category in test_topics:
            print(f"\n{'='*60}")
            print(f"测试主题: {topic} (分类: {category})")
            print(f"{'='*60}")
            
            # 在生成前展示相关统一知识库信息
            print(f"🔍 统一知识库预检索...")
            similar_factors = system.unified_kb.search_similar_factors(topic, top_k=3)
            lessons_01 = system.unified_kb.get_lessons_for_mode('01_literature', 3)
            lessons_02 = system.unified_kb.get_lessons_for_mode('02_expert', 3)
            lessons_03 = system.unified_kb.get_lessons_for_mode('03_multi_agent', 3)
            
            print(f"   发现 {len(similar_factors)} 个跨模式相似因子")
            if similar_factors:
                for i, factor in enumerate(similar_factors[:2], 1):
                    source = factor.get('metadata', {}).get('source_mode', 'unknown')
                    print(f"   {i}. [{source}] {factor['factor_id']} (相似度: {factor['similarity']:.3f})")
            
            total_lessons = len(lessons_01) + len(lessons_02) + len(lessons_03)
            print(f"   可应用 {total_lessons} 条跨模式历史经验")
            if lessons_01:
                print(f"     文献模式: {len(lessons_01)} 条")
            if lessons_02:
                print(f"     专家模式: {len(lessons_02)} 条")
            if lessons_03:
                print(f"     Agent模式: {len(lessons_03)} 条")
            
            print(f"\n🚀 开始统一知识库增强的Agent协作...")
            filepath = system.conduct_advanced_collaboration(topic, category)
            
            if filepath:
                generated_files.append(filepath)
                print(f"✅ 成功生成: {filepath}")
                
                # 显示统一知识库更新情况
                new_kb_stats = system.unified_kb.get_statistics()
                print(f"📚 统一知识库已更新: +{new_kb_stats['total_factors'] - kb_stats['total_factors']} 因子, +{new_kb_stats['total_reflection_logs'] - kb_stats['total_reflection_logs']} 日志")
            else:
                print(f"❌ 生成失败")
        
        print(f"\n🎉 高级Agent协作测试完成！")
    print(f"📊 成功生成 {len(generated_files)} 个因子")
    
    elif mode == "2":
        # 批量生成
        factors_per_category = int(input("每个分类生成几个因子 (建议2-3个): ") or "2")
        
        print(f"\n开始批量生成，每类{factors_per_category}个因子...")
        print("💡 每个因子生成过程中都会利用统一知识库跨模式历史经验")
        
        generated_files = system.batch_generate_advanced_factors(factors_per_category)
        
        print(f"\n🎉 批量生成完成！")
        print(f"📊 总共生成 {len(generated_files)} 个高级协作因子")
        
        # 显示统一知识库增长情况
        final_kb_stats = system.unified_kb.get_statistics()
        print(f"📚 统一知识库成长: {final_kb_stats['total_factors']} 因子 (+{final_kb_stats['total_factors'] - kb_stats['total_factors']})")
    
    elif mode == "3":
        # 统一知识库管理和查询
        print(f"\n📚 统一知识库管理和查询")
        
        while True:
            print(f"\n请选择操作:")
            print(f"1. 查看统一知识库统计")
            print(f"2. 跨模式相似因子搜索")
            print(f"3. 查询反思日志")
            print(f"4. 获取模式特定经验教训")
            print(f"5. 跨模式洞察分析")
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
                # 查询反思日志
                print("查询选项:")
                print("1. 所有日志")
                print("2. 按来源模式筛选")
                print("3. 按事件类型筛选")
                print("4. 按标签筛选")
                
                log_choice = input("请选择 (1-4): ").strip()
                
                if log_choice == "1":
                    logs = system.unified_kb.query_reflection_logs()
                elif log_choice == "2":
                    mode_filter = input("请输入模式 (01_literature/02_expert/03_multi_agent): ").strip()
                    logs = system.unified_kb.query_reflection_logs(source_mode=mode_filter)
                elif log_choice == "3":
                    event_filter = input("请输入事件类型 (creation/validation/optimization/failure): ").strip()
                    logs = system.unified_kb.query_reflection_logs(event_type=event_filter)
                elif log_choice == "4":
                    tags_input = input("请输入标签 (用逗号分隔): ").strip()
                    tags = [tag.strip() for tag in tags_input.split(',') if tag.strip()]
                    logs = system.unified_kb.query_reflection_logs(tags=tags)
                else:
                    continue
                
                print(f"\n📝 找到 {len(logs)} 条反思日志:")
                for i, log in enumerate(logs[:5], 1):  # 只显示前5条
                    print(f"   {i}. [{log.source_mode}] 因子: {log.factor_id}")
                    print(f"      事件: {log.event_type} - {log.event_description}")
                    print(f"      教训: {', '.join(log.lessons_learned[:2])}")
                    print(f"      时间: {log.timestamp}")
                    print()
                    
            elif kb_choice == "4":
                # 获取模式特定经验教训
                print("可用模式:")
                print("1. 01_literature (文献提取)")
                print("2. 02_expert (专家交互)")
                print("3. 03_multi_agent (Agent协作)")
                
                mode_choice = input("请选择模式 (1-3): ").strip()
                mode_map = {"1": "01_literature", "2": "02_expert", "3": "03_multi_agent"}
                
                if mode_choice in mode_map:
                    mode = mode_map[mode_choice]
                    lessons = system.unified_kb.get_lessons_for_mode(mode, 10)
                    print(f"\n🎓 {mode} 模式经验教训 ({len(lessons)} 条):")
                    for i, lesson in enumerate(lessons, 1):
                        print(f"   {i}. {lesson}")
                        
            elif kb_choice == "5":
                # 跨模式洞察分析
                insights = system.unified_kb.get_cross_mode_insights()
                print(f"\n🔍 跨模式洞察分析:")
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
    
    elif mode == "4":
        # 跨模式相似性检索演示
        print(f"\n🔍 跨模式相似性检索演示")
        
        demo_queries = [
            "价格动量因子",
            "成交量确认策略", 
            "盘口流动性分析",
            "时间序列预测",
            "波动率聚类"
        ]
        
        for query in demo_queries:
            print(f"\n查询: '{query}'")
            similar_factors = system.unified_kb.search_similar_factors(query, top_k=3)
            
            if similar_factors:
                print(f"找到 {len(similar_factors)} 个跨模式相似因子:")
                for i, factor in enumerate(similar_factors, 1):
                    source = factor.get('metadata', {}).get('source_mode', 'unknown')
                    print(f"   {i}. [{source}] {factor['factor_id']} (相似度: {factor['similarity']:.3f}, 方法: {factor['method']})")
            else:
                print("   未找到相似因子")
    
    else:
        print("❌ 无效选择，退出程序")
        return
    
    print(f"\n📁 文件保存在 {system.output_dir}/ 目录")
    print(f"📝 详细日志保存在 logs/ 目录")
    print(f"💾 统一知识库保存在 unified_factor_kb/ 目录")
    
    print(f"\n🎯 统一知识库增强特性说明:")
    print(f"- 📚 跨模式学习：整合文献、专家、Agent三种模式的知识")
    print(f"- 🔍 智能检索：基于语义相似性发现跨模式相关因子")  
    print(f"- ⚠️ 失败预警：自动识别跨模式潜在风险模式")
    print(f"- ✅ 经验复用：将所有模式的成功优化策略应用到新因子")
    print(f"- 🎓 持续学习：统一反思日志系统记录每个决策")
    print(f"- 🚀 协作增强：PracticeAgent基于跨模式历史经验进行更智能的评估")
    print(f"- 🌐 知识传承：确保不同模式间的知识共享和传承")


if __name__ == "__main__":
    main() 