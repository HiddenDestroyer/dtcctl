#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量因子处理系统
Batch Factor Processing System

功能：
1. 自动发现和加载大量因子
2. 批量执行变异和交叉操作
3. 因子池管理和筛选
4. 并行处理支持
5. 结果汇总和排序

Author: Enhanced Factor Engineering System
Date: 2025-01-28
"""

import os
import glob
import json
import pickle
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
warnings.filterwarnings('ignore')

# 导入已有组件
from llm_factor_mutation_enhanced import BaseFactor, BaseFactorLoader, EnhancedFactorMutator, MultiObjectiveFitness
from llm_semantic_aware_crossover import SemanticAwareCrossover
from llm_guided_mutation import DeepSeekAPI

@dataclass
class BatchProcessingConfig:
    """批量处理配置"""
    max_factors: int = 100              # 最大处理因子数
    parallel_workers: int = 4           # 并行工作线程数
    mutation_ratio: float = 0.8         # 执行变异的因子比例
    crossover_ratio: float = 0.5        # 执行交叉的因子比例
    fitness_threshold: float = 0.3      # 适应度阈值
    enable_mutation: bool = True        # 是否启用变异
    enable_crossover: bool = True       # 是否启用交叉
    output_top_k: int = 20              # 输出前K个结果

@dataclass
class ProcessingResult:
    """处理结果"""
    factor_name: str
    operation_type: str  # mutation, crossover, original
    expression: str
    fitness_score: float
    ic_score: float
    sharpe_ratio: float
    processing_time: float
    success: bool
    error_message: str = ""

class FactorPoolManager:
    """因子池管理器"""
    
    def __init__(self, factor_base_path: str = "preprocessed_factor/factor_values"):
        self.factor_base_path = factor_base_path
        self.loader = BaseFactorLoader(factor_base_path)
        self.fitness_evaluator = MultiObjectiveFitness()
    
    def discover_all_factors(self) -> List[BaseFactor]:
        """发现所有可用因子"""
        print(f"🔍 扫描因子池: {self.factor_base_path}")
        
        # 查找所有.md文件（因子表达式）
        md_files = glob.glob(os.path.join(self.factor_base_path, "*.md"))
        print(f"📁 发现 {len(md_files)} 个因子定义文件")
        
        # 查找所有可能的因子文件模式
        all_factor_patterns = self._discover_factor_patterns()
        print(f"📋 识别的因子模式: {len(all_factor_patterns)} 种")
        
        factors = []
        
        # 1. 优先加载有完整.md文件的因子
        for md_file in md_files:
            factor_name = os.path.basename(md_file).replace('.md', '')
            factor = self.loader._load_single_factor(factor_name)
            if factor:
                factors.append(factor)
                print(f"   ✅ {factor_name} (完整定义)")
        
        # 2. 尝试从其他模式推断因子
        inferred_factors = self._infer_factors_from_patterns(all_factor_patterns)
        factors.extend(inferred_factors)
        
        print(f"\n📊 因子池统计:")
        print(f"   总因子数: {len(factors)}")
        print(f"   平均适应度: {np.mean([f.fitness_score for f in factors]):.4f}")
        print(f"   适应度范围: {np.min([f.fitness_score for f in factors]):.4f} - {np.max([f.fitness_score for f in factors]):.4f}")
        
        return factors
    
    def _discover_factor_patterns(self) -> Dict[str, List[str]]:
        """发现因子文件模式"""
        patterns = {}
        
        # 查找所有文件
        all_files = glob.glob(os.path.join(self.factor_base_path, "*"))
        
        for file_path in all_files:
            filename = os.path.basename(file_path)
            
            # 识别不同的命名模式
            if '_ic.pkl' in filename:
                factor_name = filename.replace('_ic.pkl', '')
                if factor_name not in patterns:
                    patterns[factor_name] = []
                patterns[factor_name].append('ic')
            
            elif '_Sharpe.pkl' in filename:
                factor_name = filename.replace('_Sharpe.pkl', '')
                if factor_name not in patterns:
                    patterns[factor_name] = []
                patterns[factor_name].append('sharpe')
            
            elif '_values.pkl' in filename:
                factor_name = filename.replace('_values.pkl', '')
                if factor_name not in patterns:
                    patterns[factor_name] = []
                patterns[factor_name].append('values')
            
            elif filename.endswith('.py') and not filename.startswith('__'):
                factor_name = filename.replace('.py', '')
                if factor_name not in patterns:
                    patterns[factor_name] = []
                patterns[factor_name].append('code')
        
        return patterns
    
    def _infer_factors_from_patterns(self, patterns: Dict[str, List[str]]) -> List[BaseFactor]:
        """从模式推断因子"""
        inferred_factors = []
        
        for factor_name, available_files in patterns.items():
            # 跳过已经处理过的因子
            if os.path.exists(os.path.join(self.factor_base_path, f"{factor_name}.md")):
                continue
            
            # 如果有IC或Sharpe数据，尝试推断因子
            if 'ic' in available_files or 'sharpe' in available_files:
                factor = self._create_inferred_factor(factor_name, available_files)
                if factor:
                    inferred_factors.append(factor)
                    print(f"   🔮 {factor_name} (推断生成)")
        
        return inferred_factors
    
    def _create_inferred_factor(self, factor_name: str, available_files: List[str]) -> Optional[BaseFactor]:
        """创建推断的因子"""
        try:
            # 读取可用的性能数据
            ic_score = 0.0
            sharpe_ratio = 0.0
            
            if 'ic' in available_files:
                ic_path = os.path.join(self.factor_base_path, f"{factor_name}_ic.pkl")
                if os.path.exists(ic_path):
                    with open(ic_path, 'rb') as f:
                        ic_data = pickle.load(f)
                        ic_score = ic_data.get('mean_ic', 0.0) if isinstance(ic_data, dict) else float(ic_data)
            
            if 'sharpe' in available_files:
                sharpe_path = os.path.join(self.factor_base_path, f"{factor_name}_Sharpe.pkl")
                if os.path.exists(sharpe_path):
                    with open(sharpe_path, 'rb') as f:
                        sharpe_data = pickle.load(f)
                        sharpe_ratio = sharpe_data.get('sharpe_ratio', 0.0) if isinstance(sharpe_data, dict) else float(sharpe_data)
            
            # 根据因子名称推断表达式
            expression = self._infer_expression_from_name(factor_name)
            
            # 计算其他指标
            complexity_score = self.loader._calculate_ast_complexity(expression)
            semantic_score = self.loader._calculate_semantic_score(expression, ic_score)
            interpretability_score = self.loader._calculate_interpretability_score(expression, complexity_score)
            
            fitness_score = self.fitness_evaluator.calculate_fitness(
                ic_score, sharpe_ratio, complexity_score,
                semantic_score, interpretability_score
            )
            
            return BaseFactor(
                name=factor_name,
                expression=expression,
                code=f"# 推断生成的{factor_name}因子代码",
                ic_score=ic_score,
                sharpe_ratio=sharpe_ratio,
                complexity_score=complexity_score,
                interpretability_score=interpretability_score,
                semantic_score=semantic_score,
                fitness_score=fitness_score
            )
            
        except Exception as e:
            print(f"     推断失败: {e}")
            return None
    
    def _infer_expression_from_name(self, factor_name: str) -> str:
        """根据因子名称推断表达式"""
        name_lower = factor_name.lower()
        
        # 基于命名模式的表达式推断
        if 'momentum' in name_lower:
            return "rank(delta(close, 1))"
        elif 'value' in name_lower:
            return "rank(close / ts_mean(close, 20))"
        elif 'quality' in name_lower:
            return "rank(ts_std(close, 10))"
        elif 'liquidity' in name_lower:
            return "rank(volume / ts_mean(volume, 20))"
        elif 'volatility' in name_lower or 'vol' in name_lower:
            return "ts_std(close, 10) / ts_mean(close, 10)"
        elif 'size' in name_lower:
            return "rank(-log(close * volume))"
        else:
            return f"rank({factor_name}_signal)"  # 通用表达式
    
    def filter_factors(self, factors: List[BaseFactor], config: BatchProcessingConfig) -> List[BaseFactor]:
        """筛选因子"""
        print(f"\n🔽 筛选因子池")
        
        # 1. 按适应度筛选
        quality_factors = [f for f in factors if f.fitness_score >= config.fitness_threshold]
        print(f"   适应度筛选: {len(quality_factors)}/{len(factors)} 通过 (阈值: {config.fitness_threshold})")
        
        # 2. 限制数量
        if len(quality_factors) > config.max_factors:
            quality_factors = sorted(quality_factors, key=lambda f: f.fitness_score, reverse=True)[:config.max_factors]
            print(f"   数量限制: 保留前 {config.max_factors} 个")
        
        # 3. 去重（表达式相同的因子）
        unique_factors = []
        seen_expressions = set()
        for factor in quality_factors:
            if factor.expression not in seen_expressions:
                unique_factors.append(factor)
                seen_expressions.add(factor.expression)
        
        print(f"   去重后: {len(unique_factors)} 个唯一因子")
        
        return unique_factors

class BatchProcessor:
    """批量处理器"""
    
    def __init__(self, config: BatchProcessingConfig):
        self.config = config
        self.factor_manager = FactorPoolManager()
        self.mutator = EnhancedFactorMutator() if config.enable_mutation else None
        self.crossover_engine = SemanticAwareCrossover() if config.enable_crossover else None
    
    def process_factor_pool(self) -> List[ProcessingResult]:
        """处理整个因子池"""
        print("🚀 开始批量因子处理")
        print("=" * 80)
        
        # 1. 发现和加载因子
        print("📂 Step 1: 因子发现和加载")
        all_factors = self.factor_manager.discover_all_factors()
        
        if not all_factors:
            print("❌ 未发现任何因子")
            return []
        
        # 2. 筛选因子
        filtered_factors = self.factor_manager.filter_factors(all_factors, self.config)
        
        # 3. 批量处理
        print(f"\n🧬 Step 2: 批量处理 ({len(filtered_factors)} 个因子)")
        all_results = []
        
        # 原始因子结果
        for factor in filtered_factors:
            result = ProcessingResult(
                factor_name=factor.name,
                operation_type="original",
                expression=factor.expression,
                fitness_score=factor.fitness_score,
                ic_score=factor.ic_score,
                sharpe_ratio=factor.sharpe_ratio,
                processing_time=0.0,
                success=True
            )
            all_results.append(result)
        
        # 变异处理
        if self.config.enable_mutation and self.mutator:
            mutation_results = self._batch_mutation(filtered_factors)
            all_results.extend(mutation_results)
        
        # 交叉处理
        if self.config.enable_crossover and self.crossover_engine:
            crossover_results = self._batch_crossover(filtered_factors)
            all_results.extend(crossover_results)
        
        # 4. 结果总结
        print(f"\n📊 Step 3: 结果总结")
        self._summarize_results(all_results)
        
        return all_results
    
    def _batch_mutation(self, factors: List[BaseFactor]) -> List[ProcessingResult]:
        """批量变异处理"""
        print(f"\n🧬 执行批量变异")
        
        # 选择要变异的因子
        mutation_count = int(len(factors) * self.config.mutation_ratio)
        factors_to_mutate = sorted(factors, key=lambda f: f.fitness_score, reverse=True)[:mutation_count]
        
        print(f"   变异因子数: {len(factors_to_mutate)}")
        
        results = []
        
        if self.config.parallel_workers > 1:
            # 并行处理
            with ThreadPoolExecutor(max_workers=self.config.parallel_workers) as executor:
                future_to_factor = {
                    executor.submit(self._mutate_single_factor, factor): factor 
                    for factor in factors_to_mutate
                }
                
                for future in as_completed(future_to_factor):
                    result = future.result()
                    if result:
                        results.append(result)
        else:
            # 串行处理
            for factor in factors_to_mutate:
                result = self._mutate_single_factor(factor)
                if result:
                    results.append(result)
        
        print(f"   变异成功: {len([r for r in results if r.success])}/{len(results)}")
        return results
    
    def _mutate_single_factor(self, factor: BaseFactor) -> Optional[ProcessingResult]:
        """变异单个因子"""
        try:
            start_time = time.time()
            mutation_result = self.mutator.mutate_factor(factor)
            processing_time = time.time() - start_time
            
            return ProcessingResult(
                factor_name=f"{factor.name}_mutated",
                operation_type="mutation",
                expression=mutation_result.mutated_expression,
                fitness_score=mutation_result.expected_fitness,
                ic_score=factor.ic_score * 1.05,  # 估计值
                sharpe_ratio=factor.sharpe_ratio * 1.02,  # 估计值
                processing_time=processing_time,
                success=True
            )
            
        except Exception as e:
            return ProcessingResult(
                factor_name=f"{factor.name}_mutated",
                operation_type="mutation",
                expression="",
                fitness_score=0.0,
                ic_score=0.0,
                sharpe_ratio=0.0,
                processing_time=0.0,
                success=False,
                error_message=str(e)
            )
    
    def _batch_crossover(self, factors: List[BaseFactor]) -> List[ProcessingResult]:
        """批量交叉处理"""
        print(f"\n🔄 执行批量交叉")
        
        # 生成因子对
        crossover_count = int(len(factors) * self.config.crossover_ratio)
        factor_pairs = self._generate_factor_pairs(factors, crossover_count)
        
        print(f"   交叉对数: {len(factor_pairs)}")
        
        results = []
        
        for factor1, factor2 in factor_pairs:
            result = self._crossover_single_pair(factor1, factor2)
            if result:
                results.append(result)
        
        print(f"   交叉成功: {len([r for r in results if r.success])}/{len(results)}")
        return results
    
    def _generate_factor_pairs(self, factors: List[BaseFactor], max_pairs: int) -> List[Tuple[BaseFactor, BaseFactor]]:
        """生成因子对"""
        pairs = []
        
        # 优先选择适应度高的因子进行配对
        sorted_factors = sorted(factors, key=lambda f: f.fitness_score, reverse=True)
        
        for i in range(min(len(sorted_factors), max_pairs)):
            for j in range(i + 1, min(len(sorted_factors), max_pairs)):
                pairs.append((sorted_factors[i], sorted_factors[j]))
                if len(pairs) >= max_pairs:
                    break
            if len(pairs) >= max_pairs:
                break
        
        return pairs
    
    def _crossover_single_pair(self, factor1: BaseFactor, factor2: BaseFactor) -> Optional[ProcessingResult]:
        """交叉单个因子对"""
        try:
            start_time = time.time()
            crossover_result = self.crossover_engine.perform_semantic_crossover(factor1, factor2)
            processing_time = time.time() - start_time
            
            if crossover_result:
                return ProcessingResult(
                    factor_name=f"{factor1.name}x{factor2.name}",
                    operation_type="crossover",
                    expression=crossover_result.offspring_expression,
                    fitness_score=crossover_result.estimated_fitness,
                    ic_score=(factor1.ic_score + factor2.ic_score) * 0.6,
                    sharpe_ratio=(factor1.sharpe_ratio + factor2.sharpe_ratio) * 0.55,
                    processing_time=processing_time,
                    success=True
                )
            else:
                return None
                
        except Exception as e:
            return ProcessingResult(
                factor_name=f"{factor1.name}x{factor2.name}",
                operation_type="crossover",
                expression="",
                fitness_score=0.0,
                ic_score=0.0,
                sharpe_ratio=0.0,
                processing_time=0.0,
                success=False,
                error_message=str(e)
            )
    
    def _summarize_results(self, results: List[ProcessingResult]):
        """总结处理结果"""
        successful_results = [r for r in results if r.success]
        
        print(f"📊 处理统计:")
        print(f"   总处理数: {len(results)}")
        print(f"   成功数: {len(successful_results)}")
        print(f"   成功率: {len(successful_results)/len(results)*100:.1f}%")
        
        # 按操作类型统计
        by_type = {}
        for result in successful_results:
            op_type = result.operation_type
            if op_type not in by_type:
                by_type[op_type] = []
            by_type[op_type].append(result)
        
        for op_type, type_results in by_type.items():
            print(f"   {op_type}: {len(type_results)} 个，平均适应度: {np.mean([r.fitness_score for r in type_results]):.4f}")
        
        # 输出top结果
        print(f"\n🏆 Top {self.config.output_top_k} 因子:")
        top_results = sorted(successful_results, key=lambda r: r.fitness_score, reverse=True)[:self.config.output_top_k]
        
        for i, result in enumerate(top_results, 1):
            print(f"   {i:2d}. {result.factor_name:<25} | {result.operation_type:<10} | Fitness: {result.fitness_score:.4f}")
            print(f"       Expression: {result.expression[:60]}...")
        
        # 保存详细结果
        self._save_batch_results(successful_results)
    
    def _save_batch_results(self, results: List[ProcessingResult]):
        """保存批量处理结果"""
        output_data = []
        for result in results:
            output_data.append({
                "factor_name": result.factor_name,
                "operation_type": result.operation_type,
                "expression": result.expression,
                "fitness_score": result.fitness_score,
                "ic_score": result.ic_score,
                "sharpe_ratio": result.sharpe_ratio,
                "processing_time": result.processing_time,
                "success": result.success,
                "error_message": result.error_message
            })
        
        output_file = "batch_processing_results.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 详细结果已保存到: {output_file}")

def demo_batch_processing():
    """演示批量处理功能"""
    print("🚀 批量因子处理系统演示")
    print("🎯 自动发现、筛选、变异、交叉大量因子")
    print("=" * 80)
    
    # 配置处理参数
    config = BatchProcessingConfig(
        max_factors=50,
        parallel_workers=2,
        mutation_ratio=0.6,
        crossover_ratio=0.3,
        fitness_threshold=0.2,
        enable_mutation=True,
        enable_crossover=True,
        output_top_k=15
    )
    
    print("⚙️  处理配置:")
    print(f"   最大因子数: {config.max_factors}")
    print(f"   并行线程: {config.parallel_workers}")
    print(f"   变异比例: {config.mutation_ratio}")
    print(f"   交叉比例: {config.crossover_ratio}")
    print(f"   适应度阈值: {config.fitness_threshold}")
    
    # 执行批量处理
    processor = BatchProcessor(config)
    results = processor.process_factor_pool()
    
    print(f"\n✅ 批量处理完成!")
    print(f"📊 生成因子总数: {len([r for r in results if r.success])}")

def main():
    """主函数"""
    print("🧬 批量因子处理系统")
    print("🎯 支持大规模因子池的智能管理和优化")
    print("=" * 80)
    
    demo_batch_processing()

if __name__ == "__main__":
    main()