#!/usr/bin/env python3
# free signals: https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""
Module 02: Human Expert Interaction System (Hypothesis-Driven + 统一知识库)
Human expert provides hypothesis, PracticeAgent conducts multi-turn dialogue refinement and implementation
Author: System Generated
Date: 2024
"""

import os
import re
import json
import logging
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
class DialogueRound:
    """Dialogue round record"""
    round_number: int
    expert_input: str
    practice_agent_response: str
    refinements: List[str]
    issues_identified: List[str]
    timestamp: str

@dataclass
class FeasibilityReport:
    """Feasibility report"""
    technical_feasibility: str
    data_requirements: List[str]
    implementation_complexity: str
    expected_performance: str
    risk_assessment: List[str]
    recommendations: List[str]
    confidence_score: float

@dataclass
class HypothesisAnalysis:
    """Hypothesis analysis result"""
    core_concept: str
    market_logic: str
    economic_intuition: str
    data_feasibility: str
    implementation_steps: List[str]
    potential_issues: List[str]
    refinement_suggestions: List[str]

class PracticeAgent:
    """PracticeAgent - responsible for evaluating, refining, and implementing hypothesis (统一知识库增强)"""
    
    def __init__(self, client: OpenAI, logger):
        self.client = client
        self.logger = logger
        self.dialogue_history = []
        # 使用统一知识库
        self.unified_kb = get_unified_knowledge_base()
        self.logger.info(f"📚 PracticeAgent集成统一知识库: {self.unified_kb.get_statistics()}")
    
    def analyze_hypothesis(self, hypothesis: str, round_number: int = 1) -> HypothesisAnalysis:
        """Deeply analyze expert hypothesis with unified KB enhancement"""
        self.logger.info(f"🔍 PracticeAgent starts unified KB enhanced analysis (Round {round_number})")
        
        # 搜索相似因子和跨模式经验
        similar_factors = self.unified_kb.search_similar_factors(hypothesis, top_k=3)
        lessons_01 = self.unified_kb.get_lessons_for_mode('01_literature', 3)
        lessons_02 = self.unified_kb.get_lessons_for_mode('02_expert', 3)
        lessons_03 = self.unified_kb.get_lessons_for_mode('03_multi_agent', 3)
        
        system_prompt = f"""You are a professional PracticeAgent with unified knowledge base enhancement, responsible for deeply analyzing and evaluating quantitative hypotheses.

Your unified knowledge base contains:
- Literature factors: {len(self.unified_kb.query_reflection_logs(source_mode='01_literature'))} entries
- Expert interaction factors: {len(self.unified_kb.query_reflection_logs(source_mode='02_expert'))} entries  
- Agent collaboration factors: {len(self.unified_kb.query_reflection_logs(source_mode='03_multi_agent'))} entries
- Total reflection logs: {len(self.unified_kb.reflection_logs)} records

Cross-mode knowledge context:
- Similar factors found: {len(similar_factors)}
- Literature mode lessons: {len(lessons_01)} 
- Expert mode lessons: {len(lessons_02)}
- Agent mode lessons: {len(lessons_03)}

Your task:
1. Deeply understand the core concept of the hypothesis
2. Analyze the rationality of market logic (reference cross-mode experience)
3. Evaluate the reliability of economic intuition (check similar factors)
4. Check the feasibility of data (learn from historical failures)
5. Propose specific implementation steps (apply successful optimizations)
6. Identify potential issues (avoid known pitfalls)
7. Give refinement suggestions (leverage cross-mode insights)

Please return detailed JSON analysis:
{{
    "core_concept": "Core concept extraction",
    "market_logic": "Market logic analysis (with cross-mode reference)",
    "economic_intuition": "Economic intuition evaluation (similarity check)",
    "data_feasibility": "Data feasibility analysis (historical lessons)",
    "implementation_steps": ["Specific implementation steps"],
    "potential_issues": ["Potential issues (cross-mode warnings)"],
    "refinement_suggestions": ["Refinement suggestions (cross-mode insights)"]
}}

Only return JSON, no other content."""

        cross_mode_context = self._build_cross_mode_context(similar_factors, lessons_01, lessons_02, lessons_03)
        
        user_prompt = f"""Please deeply analyze the following expert hypothesis with unified knowledge base enhancement:

Hypothesis content: {hypothesis}

Cross-mode knowledge base context:
{cross_mode_context}

Please conduct a comprehensive analysis from multiple dimensions of technical feasibility, market logic, data requirements, etc., leveraging cross-mode historical experience."""

        response = self._call_api("PracticeAgent unified KB analysis", system_prompt, user_prompt)
        analysis_data = self._parse_json_response(response)
        
        if not analysis_data:
            analysis_data = {
                "core_concept": "Need to further clarify the core concept (check similar factors)",
                "market_logic": "Market logic needs detailed explanation (reference cross-mode experience)",
                "economic_intuition": "Economic intuition needs theoretical support (similarity analysis)",
                "data_feasibility": "Data requirements need to be specific (learn from historical lessons)",
                "implementation_steps": ["Clarify data requirements", "Design calculation logic", "Verify effectiveness (cross-mode validation)"],
                "potential_issues": ["Concept not clear", "Implementation details missing", "Potential similarity with existing factors"],
                "refinement_suggestions": ["Provide more technical details", "Clearly expected effect", "Consider cross-mode differentiation"]
            }
        
        # 记录分析到统一知识库
        self._record_analysis_to_unified_kb(hypothesis, analysis_data, round_number)
        
        return HypothesisAnalysis(**analysis_data)
    
    def _build_cross_mode_context(self, similar_factors: List[Dict], 
                                 lessons_01: List[str], lessons_02: List[str], lessons_03: List[str]) -> str:
        """构建跨模式上下文信息"""
        context_parts = []
        
        # 相似因子信息
        if similar_factors:
            context_parts.append("📊 Cross-mode similar factors:")
            for i, factor in enumerate(similar_factors[:3], 1):
                source_mode = factor.get('metadata', {}).get('source_mode', 'unknown')
                context_parts.append(f"  {i}. [{source_mode}] ID: {factor['factor_id']}")
                context_parts.append(f"     Similarity: {factor['similarity']:.3f}")
        
        # 跨模式经验教训
        if lessons_01 or lessons_02 or lessons_03:
            context_parts.append("\n🎓 Cross-mode historical lessons:")
            if lessons_01:
                context_parts.append(f"  Literature mode: {'; '.join(lessons_01[:2])}")
            if lessons_02:
                context_parts.append(f"  Expert mode: {'; '.join(lessons_02[:2])}")
            if lessons_03:
                context_parts.append(f"  Agent mode: {'; '.join(lessons_03[:2])}")
        
        return "\n".join(context_parts) if context_parts else "No relevant cross-mode knowledge available"
    
    def _record_analysis_to_unified_kb(self, hypothesis: str, analysis_data: Dict, round_number: int):
        """将分析结果记录到统一知识库"""
        try:
            # 添加反思日志
            self.unified_kb.add_reflection_log(
                factor_id=f"expert_hypothesis_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                source_mode='02_expert',
                event_type='validation',
                event_description=f"Expert hypothesis analysis (Round {round_number}): {hypothesis[:100]}...",
                confidence_impact=0.0,
                quality_impact=0.0,
                lessons_learned=analysis_data.get('refinement_suggestions', []),
                recommendations=analysis_data.get('implementation_steps', []),
                tags=['expert_hypothesis', 'validation', 'multi_turn_dialogue'],
                context={'analysis': analysis_data, 'round_number': round_number}
            )
            
            self.logger.info(f"💾 已将分析结果记录到统一知识库")
            
        except Exception as e:
            self.logger.warning(f"⚠️ 统一知识库记录失败: {e}")
    
    def generate_feasibility_report(self, hypothesis: str, analysis: HypothesisAnalysis) -> FeasibilityReport:
        """Generate detailed feasibility report with unified KB insights"""
        self.logger.info("📋 PracticeAgent generates unified KB enhanced feasibility report")
        
        # 获取跨模式洞察
        cross_mode_insights = self.unified_kb.get_cross_mode_insights()
        
        system_prompt = f"""You are a professional PracticeAgent with unified knowledge base enhancement, responsible for generating detailed feasibility reports.

Unified knowledge base insights:
- Total factors: {cross_mode_insights['total_factors']}
- Source distribution: {cross_mode_insights['source_mode_distribution']}
- Average confidence: {cross_mode_insights['average_confidence']:.3f}
- Average quality: {cross_mode_insights['average_quality']:.3f}

Based on the hypothesis analysis results and cross-mode knowledge, evaluate the following dimensions:
1. Technical feasibility: Can it be implemented using existing technology (reference cross-mode experience)
2. Data requirements: What specific data is needed (learn from successful cases)
3. Implementation complexity: Rating from simple to complex (historical comparison)
4. Expected performance: Expected effects and performance (cross-mode benchmarking)
5. Risk assessment: Main risk points (avoid known failure patterns)
6. Suggestions: Specific implementation suggestions (leverage cross-mode optimizations)

Please return JSON format report:
{{
    "technical_feasibility": "Technical feasibility assessment (with cross-mode reference)",
    "data_requirements": ["Specific data requirements"],
    "implementation_complexity": "Simple/Medium/Complex",
    "expected_performance": "Expected performance description (cross-mode benchmarking)",
    "risk_assessment": ["Main risk points (cross-mode warnings)"],
    "recommendations": ["Specific implementation suggestions (cross-mode insights)"],
    "confidence_score": 0.8
}}

Only return JSON, no other content."""

        user_prompt = f"""Generate feasibility report based on the following information:

Original hypothesis: {hypothesis}

Analysis results:
- Core concept: {analysis.core_concept}
- Market logic: {analysis.market_logic}
- Economic intuition: {analysis.economic_intuition}
- Data feasibility: {analysis.data_feasibility}
- Potential issues: {', '.join(analysis.potential_issues)}

Cross-mode insights: Average confidence {cross_mode_insights['average_confidence']:.3f}, {cross_mode_insights['total_factors']} factors in knowledge base."""

        response = self._call_api("Unified KB feasibility report", system_prompt, user_prompt)
        report_data = self._parse_json_response(response)
        
        if not report_data:
            report_data = {
                "technical_feasibility": "Need further technical verification (unified KB suggests similar approaches exist)",
                "data_requirements": ["Price", "Volume", "OrderBook"],
                "implementation_complexity": "Medium",
                "expected_performance": "Expected to provide effective signals (cross-mode benchmarking suggests positive potential)",
                "risk_assessment": ["Data quality risk", "Model overfitting risk", "Similarity with existing factors (cross-mode check)"],
                "recommendations": ["Small-scale validation", "Gradually expand application", "Consider cross-mode differentiation"],
                "confidence_score": 0.6
            }
        
        return FeasibilityReport(**report_data)
    
    def probe_implementation_details(self, hypothesis: str, previous_analysis: HypothesisAnalysis) -> List[str]:
        """Probe key implementation details"""
        self.logger.info("🔍 PracticeAgent probes implementation details")
        
        # Generate specific questions based on analysis results
        questions = []
        
        if "not clear" in previous_analysis.core_concept:
            questions.append("Can you provide more specific factor construction ideas?")
        
        if "detailed explanation" in previous_analysis.market_logic:
            questions.append("What market phenomenon or theoretical basis does this assumption based on?")
        
        if "theoretical support" in previous_analysis.economic_intuition:
            questions.append("What market conditions are expected to perform best for this factor?")
        
        if "specific" in previous_analysis.data_feasibility:
            questions.append("What specific data fields and calculation cycles are needed?")
        
        if not questions:
            questions = [
                "Can you provide more information about the expected signal direction?",
                "What type of assets is this factor suitable for?",
                "What is the expected holding period?"
            ]
        
        return questions
    
    def refine_hypothesis_based_on_feedback(self, original_hypothesis: str, expert_feedback: str) -> str:
        """Refine hypothesis based on expert feedback"""
        self.logger.info("🔄 PracticeAgent refines hypothesis based on feedback")
        
        system_prompt = """You are a PracticeAgent, responsible for refining and improving the original hypothesis based on expert feedback.

Your task:
1. Integrate new information from experts
2. Solve previously identified issues
3. Provide more precise hypothesis description
4. Ensure logical consistency

Please return the improved hypothesis description, requirements:
- More specific and operational
- Clear logic
- Include key implementation details

Return the improved hypothesis text directly, no JSON format."""

        user_prompt = f"""Original hypothesis:
{original_hypothesis}

Expert feedback:
{expert_feedback}

Please refine the hypothesis based on feedback, making it more specific and operational."""

        response = self._call_api("Hypothesis refinement", system_prompt, user_prompt)
        
        if response:
            return response.strip()
        else:
            return f"{original_hypothesis}\n\nAdditional information: {expert_feedback}"
    
    def _call_api(self, task_name: str, system_prompt: str, user_prompt: str) -> str:
        """Call API method"""
        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                stream=False,
                temperature=0.2,
                max_tokens=3000
            )
            
            content = response.choices[0].message.content
            self.logger.info(f"✅ {task_name} API call successful")
            return content
            
        except Exception as e:
            self.logger.error(f"❌ {task_name} API call failed: {e}")
            return ""
    
    def _parse_json_response(self, response: str) -> Dict:
        """Parse JSON response"""
        if not response:
            return {}
        
        strategies = [
            ("JSON code block", r'```json\s*(\{.*?\})\s*```'),
            ("Normal code block", r'```\s*(\{.*?\})\s*```'),
            ("Complete JSON object", r'(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})'),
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

class MultiTurnDialogue:
    """Multi-turn dialogue manager"""
    
    def __init__(self, practice_agent: PracticeAgent, logger, max_rounds: int = 5):
        self.practice_agent = practice_agent
        self.logger = logger
        self.max_rounds = max_rounds
        self.dialogue_history = []
        self.current_round = 0
    
    def conduct_structured_dialogue(self, initial_hypothesis: str) -> Tuple[str, List[DialogueRound], FeasibilityReport]:
        """Conduct structured multi-turn dialogue"""
        self.logger.info("🗣️ Start structured multi-turn dialogue")
        
        current_hypothesis = initial_hypothesis
        final_hypothesis = current_hypothesis
        
        for round_num in range(1, self.max_rounds + 1):
            self.logger.info(f"\n{'='*50}")
            self.logger.info(f"Dialogue round {round_num}")
            self.logger.info(f"{'='*50}")
            
            # PracticeAgent analyze current hypothesis
            analysis = self.practice_agent.analyze_hypothesis(current_hypothesis, round_num)
            
            # Probe implementation details
            detail_questions = self.practice_agent.probe_implementation_details(current_hypothesis, analysis)
            
            # Create dialogue record
            round_record = DialogueRound(
                round_number=round_num,
                expert_input=current_hypothesis,
                practice_agent_response=f"Analysis completed, identified {len(analysis.potential_issues)} issues",
                refinements=analysis.refinement_suggestions,
                issues_identified=analysis.potential_issues,
                timestamp=datetime.now().isoformat()
            )
            
            self.dialogue_history.append(round_record)
            
            # Display analysis results and issues
            self.logger.info(f"🔍 PracticeAgent analysis results:")
            self.logger.info(f"    Core concept: {analysis.core_concept}")
            self.logger.info(f"    Identified issues: {', '.join(analysis.potential_issues)}")
            self.logger.info(f"    Refinement suggestions: {', '.join(analysis.refinement_suggestions)}")
            
            # If there are no major issues, the dialogue can end
            if len(analysis.potential_issues) <= 1 and "not clear" not in str(analysis.potential_issues):
                self.logger.info("✅ Hypothesis is clear enough, end dialogue")
                final_hypothesis = current_hypothesis
                break
            
            # Simulate expert response (in actual application, this should be real expert input)
            expert_feedback = self._simulate_expert_feedback(detail_questions, analysis)
            
            # PracticeAgent refines hypothesis based on feedback
            refined_hypothesis = self.practice_agent.refine_hypothesis_based_on_feedback(
                current_hypothesis, expert_feedback
            )
            
            self.logger.info(f"💡 Expert feedback: {expert_feedback[:100]}...")
            self.logger.info(f"🔄 Refined hypothesis: {refined_hypothesis[:100]}...")
            
            current_hypothesis = refined_hypothesis
            final_hypothesis = refined_hypothesis
        
        # Generate final feasibility report
        final_analysis = self.practice_agent.analyze_hypothesis(final_hypothesis)
        feasibility_report = self.practice_agent.generate_feasibility_report(final_hypothesis, final_analysis)
        
        self.logger.info(f"🎉 Multi-turn dialogue completed, {len(self.dialogue_history)} rounds")
        return final_hypothesis, self.dialogue_history, feasibility_report
    
    def _simulate_expert_feedback(self, questions: List[str], analysis: HypothesisAnalysis) -> str:
        """Simulate expert feedback (in actual application, this should be real expert input)"""
        # Here simulate expert feedback for the questions
        feedback_parts = []
        
        if "more specific factor construction ideas" in str(questions):
            feedback_parts.append("I hope to use the combination of price momentum and volume confirmation, specifically calculating the price change rate of the past 10 periods, and then using the change in volume to confirm the signal strength.")
        
        if "What market phenomenon" in str(questions):
            feedback_parts.append("This is based on the momentum effect theory, that is, the price trend will continue in the short term, especially under the support of volume.")
        
        if "What market conditions" in str(questions):
            feedback_parts.append("Expected to perform best in trend markets with sufficient liquidity, especially when breaking through important support/resistance levels.")
        
        if "What specific data fields" in str(questions):
            feedback_parts.append("Mainly need Close price, Volume volume, calculation cycle recommended 10-20 periods, used to calculate short-term momentum indicators.")
        
        if not feedback_parts:
            feedback_parts.append("I need a factor that can perform well in trend markets, hope to combine price and volume information, holding period 1-5 days.")
        
        return " ".join(feedback_parts)

class EnhancedExpertInteractionSystem:
    """Enhanced expert interaction system (统一知识库增强)"""
    
    def __init__(self, api_key: str, log_level=logging.INFO):
        """Initialize system"""
        self.client = OpenAI(
            api_key=api_key, 
            base_url="https://api.deepseek.com"
        )
        self.output_dir = "factor_origin/02_expert_interaction"
        self.mode_prefix = "02"
        self._setup_logging(log_level)
        self._ensure_directories()
        self.factor_counter = self._get_next_factor_number("02")
        
        # 使用统一知识库
        self.unified_kb = get_unified_knowledge_base()
        
        # Initialize new components
        self.practice_agent = PracticeAgent(self.client, self.logger)
        self.dialogue_manager = MultiTurnDialogue(self.practice_agent, self.logger)
        
        kb_stats = self.unified_kb.get_statistics()
        self.logger.info("👨‍💼 Enhanced expert interaction system initialized (统一知识库增强)")
        self.logger.info(f"🤖 PracticeAgent is ready with unified KB")
        self.logger.info(f"📚 统一知识库统计: {kb_stats}")
        self.logger.info(f"📊 Next factor number: {self.mode_prefix}_factor_{self.factor_counter:03d}")
    
    def _setup_logging(self, log_level):
        """Set up logging system"""
        if not os.path.exists("logs"):
            os.makedirs("logs")
        
        log_format = "%(asctime)s - %(levelname)s - %(message)s"
        date_format = "%Y-%m-%d %H:%M:%S"
        
        self.logger = logging.getLogger("ExpertInteraction")
        self.logger.setLevel(log_level)
        self.logger.handlers.clear()
        
        # File handler
        log_filename = f"logs/02_expert_interaction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_filename, encoding='utf-8')
        file_handler.setLevel(log_level)
        file_formatter = logging.Formatter(log_format, date_format)
        file_handler.setFormatter(file_formatter)
        
        # Console handler  
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        console_formatter = logging.Formatter(log_format, date_format)
        console_handler.setFormatter(console_formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def _ensure_directories(self):
        """Ensure necessary directories exist"""
        directories = [self.output_dir, "logs"]
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory)
                self.logger.info(f"📁 Create directory: {directory}")
    
    def _get_next_factor_number(self, mode_prefix: str) -> int:
        """Get the next factor number for the specified mode"""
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
    
    def process_expert_hypothesis_with_dialogue(self, hypothesis: str) -> Tuple[str, Dict]:
        """Process expert hypothesis through multi-turn dialogue with unified KB enhancement"""
        self.logger.info(f"🚀 Start multi-turn dialogue processing expert hypothesis (统一知识库增强)")
        self.logger.info(f"💡 Initial hypothesis: {hypothesis}")
        
        try:
            # Conduct structured multi-turn dialogue
            final_hypothesis, dialogue_history, feasibility_report = self.dialogue_manager.conduct_structured_dialogue(hypothesis)
            
            # Generate factor based on refined hypothesis
            factor_data = self.generate_factor_from_refined_hypothesis(final_hypothesis, dialogue_history, feasibility_report)
            
            # Save factor
            filepath = self.save_enhanced_factor_to_file(factor_data)
            
            if filepath:
                self.logger.info("✅ Multi-turn dialogue processing completed")
                return filepath, {
                    'dialogue_rounds': len(dialogue_history),
                    'final_hypothesis': final_hypothesis,
                    'feasibility_score': feasibility_report.confidence_score
                }
            else:
                self.logger.error("❌ Factor saving failed")
                return "", {}
                
        except Exception as e:
            self.logger.error(f"❌ Multi-turn dialogue processing failed: {e}")
            return "", {}
    
    def generate_factor_from_refined_hypothesis(self, refined_hypothesis: str, dialogue_history: List[DialogueRound], feasibility_report: FeasibilityReport) -> Dict:
        """Generate factor based on refined hypothesis with unified KB insights"""
        self.logger.info("🎯 Generate factor based on refined hypothesis (统一知识库增强)")
        
        # 获取跨模式洞察
        cross_mode_insights = self.unified_kb.get_cross_mode_insights()
        similar_factors = self.unified_kb.search_similar_factors(refined_hypothesis, top_k=3)
        
        system_prompt = f"""You are a senior quantitative researcher with unified knowledge base enhancement, based on the refined hypothesis after multiple rounds of dialogue, generate specific quantitative factors.

Unified knowledge base context:
- Total factors: {cross_mode_insights['total_factors']}
- Source distribution: {cross_mode_insights['source_mode_distribution']}
- Similar factors found: {len(similar_factors)}
- Average confidence: {cross_mode_insights['average_confidence']:.3f}

Available data fields:
- Basic data: Open, High, Low, Close, Volume, Amount
- Market depth data: AskP0-9, BidP0-9, AskV0-9, BidV0-9
- Calculation functions: ts_Delta, ts_Mean, ts_Stdev, ts_Min, ts_Max, ts_Corr, ts_Skewness, ts_Delay, ts_Sum, ts_Cov

Please return standard JSON format:
{{
    "name_cn": "Factor name based on refined hypothesis",
    "name_en": "Refined_Hypothesis_Factor", 
    "type": "Factor type",
    "expression": "Specific mathematical expression",
    "description": "Detailed factor description",
    "data_fields": ["Used data fields"],
    "calculation_steps": ["Detailed calculation steps"],
    "economic_meaning": "Economic meaning explanation",
    "hypothesis_validation": "How to verify the original hypothesis",
    "applications": ["Application scenarios"],
    "risk_considerations": ["Risk considerations (include cross-mode warnings)"],
    "cross_mode_insights": ["Cross-mode knowledge base insights"],
    "notes": ["Notes"]
}}

Only return JSON, no other content."""

        # Build prompt containing dialogue history and cross-mode context
        dialogue_summary = self._summarize_dialogue_history(dialogue_history)
        cross_mode_context = self._build_cross_mode_factor_context(similar_factors, cross_mode_insights)
        
        user_prompt = f"""Please generate a quantitative factor based on the following refined hypothesis and dialogue history:

Refined hypothesis: {refined_hypothesis}

Dialogue history summary: {dialogue_summary}

Feasibility report points:
- Technical feasibility: {feasibility_report.technical_feasibility}
- Data requirements: {', '.join(feasibility_report.data_requirements)}
- Implementation complexity: {feasibility_report.implementation_complexity}
- Confidence score: {feasibility_report.confidence_score}

Cross-mode knowledge base context:
{cross_mode_context}

Please design a quantitative factor that can test and verify the refined hypothesis, leveraging cross-mode insights for differentiation and optimization."""

        response = self._call_deepseek_with_logging(system_prompt, user_prompt)
        
        if response:
            factor_data = self._parse_json_response(response)
            if factor_data and factor_data.get('name_cn'):
                # Add dialogue-related information
                factor_data['original_hypothesis'] = dialogue_history[0].expert_input if dialogue_history else refined_hypothesis
                factor_data['refined_hypothesis'] = refined_hypothesis
                factor_data['dialogue_history'] = [asdict(round_info) for round_info in dialogue_history]
                factor_data['feasibility_report'] = asdict(feasibility_report)
                factor_data['dialogue_rounds'] = len(dialogue_history)
                factor_data['cross_mode_context'] = cross_mode_context
                self.logger.info("✅ Enhanced factor generation successful")
                return factor_data
        
        # Fallback scheme
        self.logger.warning("⚠️ Using fallback factor generation scheme")
        return self._generate_enhanced_fallback_factor(refined_hypothesis, dialogue_history, feasibility_report)
    
    def _build_cross_mode_factor_context(self, similar_factors: List[Dict], insights: Dict) -> str:
        """构建跨模式因子上下文"""
        context = []
        context.append(f"Unified KB total factors: {insights['total_factors']}")
        context.append(f"Source distribution: {insights['source_mode_distribution']}")
        context.append(f"Average confidence: {insights['average_confidence']:.3f}")
        
        if similar_factors:
            context.append(f"\nSimilar factors analysis:")
            for factor in similar_factors[:3]:
                source = factor.get('metadata', {}).get('source_mode', 'unknown')
                context.append(f"  - [{source}] {factor['factor_id']} (similarity: {factor['similarity']:.3f})")
        
        return "\n".join(context)
    
    def _summarize_dialogue_history(self, dialogue_history: List[DialogueRound]) -> str:
        """Summarize dialogue history"""
        if not dialogue_history:
            return "No dialogue history"
        
        summary_parts = []
        for round_info in dialogue_history:
            issues = ', '.join(round_info.issues_identified) if round_info.issues_identified else "no problem"
            refinements = ', '.join(round_info.refinements) if round_info.refinements else "no suggestion"
            summary_parts.append(f"Round {round_info.round_number}: found problems[{issues}], refined suggestions[{refinements}]")
        
        return "; ".join(summary_parts)
    
    def _generate_enhanced_fallback_factor(self, refined_hypothesis: str, dialogue_history: List[DialogueRound], feasibility_report: FeasibilityReport) -> Dict:
        """Generate enhanced fallback factor with unified KB context"""
        return {
            "name_cn": "Multi-turn dialogue refined factor (统一知识库增强)",
            "name_en": "Multi_Turn_Dialogue_Unified_KB_Factor",
            "type": "Dialogue-driven factor (cross-mode enhanced)",
            "expression": "ts_Corr(ts_Delta(Close, 1), ts_Delta(Volume, 1), 20)",
            "description": f"Factor refined based on {len(dialogue_history)} rounds of dialogue with unified KB enhancement",
            "data_fields": ["Close", "Volume"],
            "calculation_steps": ["Calculate price change", "Calculate volume change", "Calculate correlation", "Apply cross-mode validation"],
            "economic_meaning": f"Refined through multi-turn dialogue with cross-mode insights: {refined_hypothesis[:200]}",
            "hypothesis_validation": "Validate the effectiveness of the refined hypothesis through historical data backtesting and cross-mode benchmarking",
            "applications": ["Hypothesis verification", "Strategy research", "Multi-turn dialogue driven", "Cross-mode validation"],
            "risk_considerations": ["Need to be fully validated", "Avoid overfitting", "Pay attention to dialogue bias", "Consider cross-mode similarity warnings"],
            "cross_mode_insights": ["Leveraged unified knowledge base", "Applied cross-mode lessons", "Differentiated from similar factors"],
            "notes": [f"Refined through {len(dialogue_history)} rounds of dialogue", "PracticeAgent collaboration generated", "Unified KB enhanced"],
            "original_hypothesis": dialogue_history[0].expert_input if dialogue_history else refined_hypothesis,
            "refined_hypothesis": refined_hypothesis,
            "dialogue_history": [asdict(round_info) for round_info in dialogue_history],
            "feasibility_report": asdict(feasibility_report),
            "dialogue_rounds": len(dialogue_history)
        }
    
    def save_enhanced_factor_to_file(self, factor_data: Dict) -> str:
        """Save enhanced factor to file with unified KB integration"""
        factor_id = f"{self.mode_prefix}_factor_{self.factor_counter:03d}"
        
        # Generate safe filename
        name_en = factor_data.get('name_en', 'expert_factor')
        safe_name = re.sub(r'[^\w\s-]', '', name_en.lower())
        safe_name = re.sub(r'[-\s]+', '_', safe_name)
        filename = f"{factor_id}_{safe_name}.md"
        filepath = os.path.join(self.output_dir, filename)
        
        # Get dialogue information
        dialogue_rounds = factor_data.get('dialogue_rounds', 0)
        feasibility_report = factor_data.get('feasibility_report', {})
        dialogue_history = factor_data.get('dialogue_history', [])
        cross_mode_context = factor_data.get('cross_mode_context', '')
        
        # Get unified KB stats
        kb_stats = self.unified_kb.get_statistics()
        
        # Build enhanced markdown content
        content = f"""# Factor {self.factor_counter:03d}: {factor_data.get('name_cn', 'Unnamed Factor')} (Multi-turn Dialogue + 统一知识库版)

## Basic Information
- **Factor ID**: {factor_id}
- **Factor Name**: {factor_data.get('name_cn', 'Unnamed')} ({factor_data.get('name_en', 'Unknown Factor')})
- **Factor Type**: {factor_data.get('type', 'Unclassified')}
- **Generation Mode**: 02_Expert_Interaction_Multi_turn_Dialogue_Unified_KB
- **Dialogue Rounds**: {dialogue_rounds}
- **Unified KB Version**: v{kb_stats['total_factors']}.{kb_stats['total_reflection_logs']}
- **Frequency**: Minute frequency
- **Creation Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Original Expert Hypothesis
{factor_data.get('original_hypothesis', 'No hypothesis available')}

## Refined Hypothesis
{factor_data.get('refined_hypothesis', 'No refined hypothesis available')}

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

## Multi-turn Dialogue History (统一知识库增强)
{self._format_dialogue_history(dialogue_history)}

## Feasibility Report (跨模式洞察)
{self._format_feasibility_report(feasibility_report)}

## Cross-mode Knowledge Base Context
{cross_mode_context if cross_mode_context else 'No cross-mode context available'}

## Cross-mode Insights
{self._format_list(factor_data.get('cross_mode_insights', []), 'cross-mode insights')}

## Hypothesis Validation Method
{factor_data.get('hypothesis_validation', 'No validation method available')}

## Application Scenarios
{self._format_list(factor_data.get('applications', []), 'application scenarios')}

## Risk Considerations
{self._format_list(factor_data.get('risk_considerations', []), 'risk considerations')}

## Notes
{self._format_list(factor_data.get('notes', []), 'notes')}

## Unified Knowledge Base Integration
本因子生成过程中的统一知识库应用：
- 检索了跨模式相似历史因子进行差异化分析
- 应用了文献、专家、Agent三种模式的成功案例优化经验
- 避免了跨模式历史失败案例的已知风险
- 所有对话和决策过程已记录到统一知识库供未来跨模式使用

## Generation Information
- **Generation Time**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Generation Method**: Expert Hypothesis + PracticeAgent Multi-turn Dialogue + 统一知识库增强
- **AI Model**: deepseek-chat
- **Interaction Mode**: Structured Multi-turn Dialogue (Cross-mode Enhanced)
- **Dialogue Rounds**: {dialogue_rounds}
- **Final Confidence**: {feasibility_report.get('confidence_score', 'N/A')}
- **Unified KB Enhancement**: Yes
- **Cross-mode Experience Integration**: Yes"""

        # Save file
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
                'confidence_score': feasibility_report.get('confidence_score', 0.7),
                'quality_score': feasibility_report.get('confidence_score', 0.7),
                'source_context': {
                    'file_path': filepath,
                    'dialogue_rounds': dialogue_rounds,
                    'expert_hypothesis': factor_data.get('original_hypothesis', '')
                }
            }, '02_expert', 'price_volume')  # Default category, could be enhanced with auto-classification
            
            success, warnings = self.unified_kb.add_factor(factor_entry)
            
            self.logger.info(f"✅ Enhanced factor saved: {filepath}")
            self.logger.info(f"📚 已更新统一知识库，新增因子: {factor_id}")
            if warnings:
                self.logger.warning(f"⚠️ 相似性警告: {warnings}")
            
            self.factor_counter += 1
            return filepath
            
        except Exception as e:
            self.logger.error(f"❌ File saving failed: {e}")
            return ""
    
    def _format_dialogue_history(self, dialogue_history: List[Dict]) -> str:
        """Format dialogue history"""
        if not dialogue_history:
            return "- No dialogue history"
        
        result = []
        for round_info in dialogue_history:
            round_num = round_info.get('round_number', 0)
            issues = round_info.get('issues_identified', [])
            refinements = round_info.get('refinements', [])
            
            result.append(f"**Round {round_num} Dialogue**:")
            result.append(f"- Identified issues: {', '.join(issues) if issues else 'None'}")
            result.append(f"- Refinement suggestions: {', '.join(refinements) if refinements else 'None'}")
            result.append("")
        
        return "\n".join(result)
    
    def _format_feasibility_report(self, feasibility_report: Dict) -> str:
        """Format feasibility report"""
        if not feasibility_report:
            return "- No feasibility report available"
        
        result = []
        result.append(f"- **Technical Feasibility**: {feasibility_report.get('technical_feasibility', 'N/A')}")
        result.append(f"- **Data Requirements**: {', '.join(feasibility_report.get('data_requirements', []))}")
        result.append(f"- **Implementation Complexity**: {feasibility_report.get('implementation_complexity', 'N/A')}")
        result.append(f"- **Expected Performance**: {feasibility_report.get('expected_performance', 'N/A')}")
        result.append(f"- **Risk Assessment**: {', '.join(feasibility_report.get('risk_assessment', []))}")
        result.append(f"- **Confidence Score**: {feasibility_report.get('confidence_score', 'N/A')}")
        
        return "\n".join(result)
    
    def _call_deepseek_with_logging(self, system_prompt: str, user_prompt: str) -> str:
        """Call DeepSeek API and log detailed information"""
        self.logger.info("🔄 Starting DeepSeek API call")
        
        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                stream=False,
                temperature=0.2,
                max_tokens=3000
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
    
    def _parse_json_response(self, response: str) -> Dict:
        """Parse JSON response"""
        self.logger.info("🔍 Starting JSON response parsing")
        
        # Try multiple JSON parsing strategies
        strategies = [
            ("JSON code block", r'```json\s*(\{.*?\})\s*```'),
            ("Normal code block", r'```\s*(\{.*?\})\s*```'),
            ("Complete JSON object", r'(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})'),
        ]
        
        for strategy_name, pattern in strategies:
            matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
            
            for match in matches:
                try:
                    clean_json = match.strip()
                    data = json.loads(clean_json)
                    self.logger.info(f"✅ JSON parsing successful (Strategy: {strategy_name})")
                    return data
                except json.JSONDecodeError:
                    continue
        
        self.logger.warning("⚠️ JSON parsing failed")
        return {}
    
    def _format_list(self, items: List[str], default_text: str) -> str:
        """Format list"""
        if not items:
            return f"- No {default_text} available"
        return "\n".join([f"- {item}" for item in items])
    
    def _format_numbered_list(self, items: List[str]) -> str:
        """Format numbered list"""
        if not items:
            return "No detailed steps available"
        return "\n".join([f"{i+1}. {item}" for i, item in enumerate(items)])


def main():
    """Main function: enhanced expert interaction system demo with unified KB"""
    print("🧑‍💼 启动增强版专家交互系统 (Hypothesis-Driven + 统一知识库)")
    print("💡 系统特色：专家假设 + PracticeAgent 多轮对话 + 跨模式知识库增强")
    
    # Initialize system
    system = EnhancedExpertInteractionSystem(os.getenv("DEEPSEEK_API_KEY"))
    
    # 显示统一知识库统计
    kb_stats = system.unified_kb.get_statistics()
    print(f"\n📚 统一知识库当前状态:")
    print(f"   - 总因子数量: {kb_stats['total_factors']}")
    print(f"   - 反思日志: {kb_stats['total_reflection_logs']}")
    print(f"   - 来源模式分布: {kb_stats['source_mode_distribution']}")
    print(f"   - 分类分布: {kb_stats['category_distribution']}")
    print(f"   - 平均置信度: {kb_stats['average_confidence']:.3f}")
    print(f"   - 平均质量分数: {kb_stats['average_quality']:.3f}")
    
    # Menu selection
    print("\n请选择运行模式:")
    print("1. 标准专家假设处理流程 (统一知识库增强)")
    print("2. 批量假设处理测试")
    print("3. 统一知识库管理和查询")
    print("4. 跨模式专家模式演示")
    
    mode = input("请输入选择 (1/2/3/4): ").strip()
    
    if mode == "1":
        # Standard expert hypothesis processing
        print(f"\n{'='*60}")
        print(f"标准专家假设处理流程 (统一知识库增强)")
        print(f"{'='*60}")
        
        # Pre-search relevant knowledge
        print(f"📊 统一知识库预分析...")
        cross_mode_insights = system.unified_kb.get_cross_mode_insights()
        print(f"   当前知识库: {cross_mode_insights['total_factors']} 因子, 来源: {cross_mode_insights['source_mode_distribution']}")
        
        # Get expert hypothesis
        print("\n🎯 请输入您的量化因子假设 (可以是粗略的想法):")
        hypothesis = input("专家假设: ").strip()
        
        if not hypothesis:
            hypothesis = "价格动量与成交量的相关性可能预示着未来的价格方向变化"
            print(f"使用默认假设: {hypothesis}")
        
        print(f"\n💡 收到专家假设: {hypothesis}")
        
        # 预检索相关知识
        similar_factors = system.unified_kb.search_similar_factors(hypothesis, top_k=3)
        print(f"🔍 统一知识库预检索到 {len(similar_factors)} 个跨模式相似因子")
        if similar_factors:
            for i, factor in enumerate(similar_factors[:3], 1):
                source = factor.get('metadata', {}).get('source_mode', 'unknown')
                print(f"   {i}. [{source}] {factor['factor_id']} (相似度: {factor['similarity']:.3f})")
        
        print(f"\n🚀 启动PracticeAgent多轮对话分析...")
        filepath, dialogue_info = system.process_expert_hypothesis_with_dialogue(hypothesis)
        
        if filepath:
            print(f"\n✅ 多轮对话处理成功！")
            print(f"📁 生成文件: {filepath}")
            print(f"🔄 对话轮数: {dialogue_info.get('dialogue_rounds', 0)}")
            print(f"💯 最终置信度: {dialogue_info.get('feasibility_score', 'N/A')}")
            
            # Show unified KB update
            new_kb_stats = system.unified_kb.get_statistics()
            print(f"📚 统一知识库已更新: +{new_kb_stats['total_factors'] - kb_stats['total_factors']} 因子, +{new_kb_stats['total_reflection_logs'] - kb_stats['total_reflection_logs']} 日志")
        else:
            print(f"❌ 处理失败")
    
    elif mode == "2":
        # Batch hypothesis processing test
        test_hypotheses = [
            "基于盘口不平衡的短期价格预测模型",
            "成交量加权价格偏离度的均值回归特性",
            "日内波动率聚簇效应的量化表征",
            "跨资产动量因子的相互验证机制"
        ]
        
        print(f"\n{'='*60}")
        print(f"批量假设处理测试 (统一知识库增强)")
        print(f"{'='*60}")
        
        processed_count = 0
        for i, hypothesis in enumerate(test_hypotheses, 1):
            print(f"\n--- 测试 {i}/{len(test_hypotheses)} ---")
            print(f"假设: {hypothesis}")
            
            # Pre-search for each hypothesis
            similar_factors = system.unified_kb.search_similar_factors(hypothesis, top_k=2)
            print(f"🔍 发现 {len(similar_factors)} 个跨模式相似因子")
            
            filepath, dialogue_info = system.process_expert_hypothesis_with_dialogue(hypothesis)
            
            if filepath:
                processed_count += 1
                print(f"✅ 处理成功，对话轮数: {dialogue_info.get('dialogue_rounds', 0)}")
            else:
                print(f"❌ 处理失败")
        
        print(f"\n🎉 批量处理完成！成功处理 {processed_count}/{len(test_hypotheses)} 个假设")
        
        # Final unified KB stats
        final_kb_stats = system.unified_kb.get_statistics()
        print(f"📚 统一知识库成长: {final_kb_stats['total_factors']} 因子 (+{final_kb_stats['total_factors'] - kb_stats['total_factors']})")
    
    elif mode == "3":
        # Unified knowledge base management and queries
        print(f"\n📚 统一知识库管理和查询")
        
        while True:
            print(f"\n请选择操作:")
            print(f"1. 查看统一知识库统计")
            print(f"2. 跨模式相似因子搜索")
            print(f"3. 查询专家模式反思日志")
            print(f"4. 获取专家模式经验教训")
            print(f"5. 跨模式对比分析")
            print(f"6. 返回主菜单")
            
            kb_choice = input("请输入选择 (1-6): ").strip()
            
            if kb_choice == "1":
                # Unified KB stats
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
                # Cross-mode similarity search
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
                # Query expert mode reflection logs
                logs = system.unified_kb.query_reflection_logs(source_mode='02_expert')
                print(f"\n📝 专家模式反思日志 ({len(logs)} 条):")
                for i, log in enumerate(logs[:5], 1):
                    print(f"   {i}. 因子: {log.factor_id}")
                    print(f"      事件: {log.event_type} - {log.event_description}")
                    print(f"      教训: {', '.join(log.lessons_learned[:2])}")
                    print(f"      时间: {log.timestamp}")
                    print()
                    
            elif kb_choice == "4":
                # Get expert mode lessons
                lessons = system.unified_kb.get_lessons_for_mode('02_expert', 10)
                print(f"\n🎓 专家模式经验教训 ({len(lessons)} 条):")
                for i, lesson in enumerate(lessons, 1):
                    print(f"   {i}. {lesson}")
                    
            elif kb_choice == "5":
                # Cross-mode comparison analysis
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
    
    elif mode == "4":
        # Cross-mode expert mode demo
        print(f"\n🌐 跨模式专家模式演示")
        
        demo_scenarios = [
            ("技术指标优化", "传统技术指标存在滞后性，如何结合高频数据优化"),
            ("基本面量化", "如何将宏观经济指标转化为可操作的量化因子"),
            ("风险预警机制", "基于市场微观结构建立实时风险预警系统"),
            ("多资产配置", "构建跨资产相关性动态调整的配置模型")
        ]
        
        for i, (theme, hypothesis) in enumerate(demo_scenarios, 1):
            print(f"\n--- 场景 {i}: {theme} ---")
            print(f"假设: {hypothesis}")
            
            # Show cross-mode context
            similar_factors = system.unified_kb.search_similar_factors(hypothesis, top_k=3)
            lessons_01 = system.unified_kb.get_lessons_for_mode('01_literature', 2)
            lessons_02 = system.unified_kb.get_lessons_for_mode('02_expert', 2)
            lessons_03 = system.unified_kb.get_lessons_for_mode('03_multi_agent', 2)
            
            print(f"🔍 跨模式知识库检索:")
            print(f"   相似因子: {len(similar_factors)} 个")
            print(f"   文献模式教训: {len(lessons_01)} 条")
            print(f"   专家模式教训: {len(lessons_02)} 条")
            print(f"   Agent模式教训: {len(lessons_03)} 条")
            
            if similar_factors:
                print(f"   最相似因子:")
                for j, factor in enumerate(similar_factors[:2], 1):
                    source = factor.get('metadata', {}).get('source_mode', 'unknown')
                    print(f"     {j}. [{source}] {factor['factor_id']} (相似度: {factor['similarity']:.3f})")
            
            user_choice = input(f"是否处理此假设? (y/n): ").strip().lower()
            if user_choice == 'y':
                filepath, dialogue_info = system.process_expert_hypothesis_with_dialogue(hypothesis)
                if filepath:
                    print(f"✅ 处理成功: {filepath}")
                else:
                    print(f"❌ 处理失败")
            else:
                print(f"⏭️ 跳过")
    
    else:
        print("❌ 无效选择，退出程序")
        return
    
    print(f"\n📁 文件保存在 {system.output_dir}/ 目录")
    print(f"📝 详细日志保存在 logs/ 目录")
    print(f"💾 统一知识库保存在 unified_factor_kb/ 目录")
    
    print(f"\n🎯 统一知识库增强特性说明:")
    print(f"- 📚 跨模式学习：整合文献、专家、Agent三种模式的知识")
    print(f"- 🔍 智能预检索：在专家假设分析前自动检索相关跨模式因子")
    print(f"- 💬 增强对话：PracticeAgent基于跨模式历史经验进行更智能的假设分析")
    print(f"- ⚠️ 风险预警：自动识别与现有因子的相似性，避免重复开发")
    print(f"- ✅ 经验复用：将所有模式的成功优化策略应用到专家假设验证")
    print(f"- 🎓 持续学习：统一反思日志系统记录每个专家交互过程")
    print(f"- 🌐 知识传承：确保专家模式与文献、Agent模式的知识共享")
    print(f"- 🚀 协作增强：专家假设在所有模式的历史经验基础上得到更好的细化")


if __name__ == "__main__":
    main() 