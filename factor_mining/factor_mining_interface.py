#!/usr/bin/env python3
# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""
因子挖掘前端交互界面
基于Streamlit的Web界面，支持三种模式的因子生成
Author: System Generated
Date: 2024
"""

import streamlit as st
import os
import sys
import pandas as pd
from datetime import datetime
from typing import List, Dict
import logging

# 导入三种模式的系统
import importlib.util
import sys

# 动态导入模块（因为模块名以数字开头）
def import_module_from_file(file_path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, module_name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

# 导入三种模式的系统
try:
    # 优先尝试直接导入
    from multi_agent import SimplifiedMultiAgentSystem
    from expert_interaction import ExpertInteractionSystem  
    from document_factor_extraction import DocumentFactorExtractor
except ImportError:
    # 如果直接导入失败，尝试模块级导入
    try:
        import sys
        import os
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 确保当前目录在Python路径中
        if current_dir not in sys.path:
            sys.path.insert(0, current_dir)
        
        # 导入简化双Agent系统
        exec(open(os.path.join(current_dir, "03_multi_agent.py")).read())
        SimplifiedMultiAgentSystem = globals().get('SimplifiedMultiAgentSystem')
        
        # 导入其他模块
        exec(open(os.path.join(current_dir, "02_expert_interaction.py")).read())
        exec(open(os.path.join(current_dir, "01_document_factor_extraction.py")).read())
        
        ExpertInteractionSystem = globals().get('ExpertInteractionSystem')
        DocumentFactorExtractor = globals().get('DocumentFactorExtractor')
        
    except Exception as e:
        st.error(f"无法导入必要的模块: {e}")
        st.stop()

# 设置页面配置
st.set_page_config(
    page_title="因子挖掘系统",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 全局API密钥
API_KEY = os.getenv("DEEPSEEK_API_KEY")

def init_session_state():
    """初始化会话状态"""
    if 'generated_factors' not in st.session_state:
        st.session_state.generated_factors = []
    if 'current_mode' not in st.session_state:
        st.session_state.current_mode = None
    if 'processing' not in st.session_state:
        st.session_state.processing = False

def display_header():
    """显示页面头部"""
    st.title("🔍 智能因子挖掘系统")
    st.markdown("---")
    
    # 显示系统介绍
    with st.expander("📖 系统介绍", expanded=False):
        st.markdown("""
        ### 🎯 系统功能
        本系统提供三种不同的因子挖掘模式：
        
        **01 📚 文献提取模式**
        - 自动扫描test_documents目录中的研究文档
        - 使用AI技术提取文档中的量化因子
        - 适合从现有研究中发现新的因子思路
        
        **02 👨‍💼 专家交互模式**  
        - 专家只需提供研究假设(Hypothesis)
        - AI系统自动分析假设并生成完整因子
        - 适合将专家经验转化为量化因子
        
        **03 🤖 简化双Agent协作模式** ⭐ 新版本
        - 策略分析师 + 量化工程师双Agent协作
        - 策略分析师：分析主题，提出因子假设
        - 量化工程师：将想法转化为可执行因子
        - 适合快速高效的因子创新开发
        
        ### 📊 输出格式
        - 因子文件命名：{模式编号}_factor_{序号}.md
        - 包含完整的因子信息、计算逻辑、经济意义等
        - 自动保存到factor_description目录
        """)

def mode_01_interface():
    """模式01：文献提取界面"""
    st.header("📚 模式01：文献提取")
    
    # 显示当前文档状态
    documents_dir = "/Users/miaojiani/Desktop/Factor_base/test_documents"
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📁 文档状态")
        
        if os.path.exists(documents_dir):
            files = [f for f in os.listdir(documents_dir) if f.endswith(('.md', '.txt', '.pdf'))]
            if files:
                st.success(f"发现 {len(files)} 个文档")
                
                # 显示文档列表
                for i, file in enumerate(files, 1):
                    st.write(f"{i}. {file}")
            else:
                st.warning("未发现任何文档")
        else:
            st.error("文档目录不存在")
    
    with col2:
        st.subheader("⚙️ 执行设置")
        
        # 日志级别选择
        log_level = st.selectbox(
            "日志级别",
            ["INFO", "DEBUG", "WARNING"],
            index=0
        )
        
        # 执行按钮
        if st.button("🚀 开始文献提取", type="primary", key="doc_extract"):
            if not st.session_state.processing:
                st.session_state.processing = True
                execute_mode_01(log_level)
            else:
                st.warning("系统正在处理中，请稍候...")

def mode_02_interface():
    """模式02：专家交互界面"""
    st.header("👨‍💼 模式02：专家交互")
    
    # 假设输入界面
    st.subheader("💡 输入研究假设")
    
    # 提供示例假设
    example_hypotheses = [
        "我认为在市场开盘前30分钟，如果成交量异常放大且价格突破昨日收盘价，这种情况下的价格动量会在接下来的2小时内持续",
        "当买卖价差突然收窄，同时成交量增加时，通常意味着有大资金进入，这个时候股价会有向上的压力",
        "基于行为金融学理论，投资者在亏损时会表现出风险偏好，在盈利时会表现出风险厌恶，这种心理变化可以通过价格的非对称波动来捕捉"
    ]
    
    # 选择输入方式
    input_mode = st.radio(
        "输入方式",
        ["💬 单个假设", "📝 批量假设", "🎯 选择示例"],
        horizontal=True
    )
    
    hypotheses = []
    
    if input_mode == "💬 单个假设":
        hypothesis = st.text_area(
            "请输入您的研究假设：",
            height=120,
            placeholder="例如：我认为在高波动率期间，价格反转的概率会显著增加..."
        )
        if hypothesis.strip():
            hypotheses = [hypothesis.strip()]
    
    elif input_mode == "📝 批量假设":
        batch_hypotheses = st.text_area(
            "请输入多个假设（每行一个）：",
            height=200,
            placeholder="假设1：...\n假设2：...\n假设3：..."
        )
        if batch_hypotheses.strip():
            hypotheses = [h.strip() for h in batch_hypotheses.split('\n') if h.strip()]
    
    elif input_mode == "🎯 选择示例":
        selected_examples = st.multiselect(
            "选择示例假设：",
            example_hypotheses,
            default=example_hypotheses[:1]
        )
        hypotheses = selected_examples
    
    # 显示将要处理的假设
    if hypotheses:
        st.subheader(f"📋 待处理假设 ({len(hypotheses)}个)")
        for i, h in enumerate(hypotheses, 1):
            with st.expander(f"假设 {i}"):
                st.write(h)
    
    # 执行设置和按钮
    col1, col2 = st.columns([1, 1])
    
    with col1:
        log_level = st.selectbox(
            "日志级别",
            ["INFO", "DEBUG", "WARNING"],
            index=0,
            key="expert_log"
        )
    
    with col2:
        if st.button("🚀 开始处理假设", type="primary", key="expert_process", disabled=not hypotheses):
            if not st.session_state.processing:
                st.session_state.processing = True
                execute_mode_02(hypotheses, log_level)
            else:
                st.warning("系统正在处理中，请稍候...")

def mode_03_interface():
    """模式03：简化双Agent协作界面"""
    st.header("🤖 模式03：简化双Agent协作 ⭐")
    
    # Agent介绍
    st.subheader("👥 双Agent协作流程")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("""
        **🎯 Agent 1: 策略分析师**
        - 深入分析给定主题的市场逻辑
        - 提出具体的因子构造思路和假设
        - 说明因子的经济意义和预期效果
        - 给出数据使用建议和因子命名
        """)
    
    with col2:
        st.info("""
        **🔢 Agent 2: 量化工程师**
        - 基于策略分析师的想法设计具体表达式
        - 确定所需的数据字段和参数设置
        - 制定详细的计算步骤
        - 提供应用场景和注意事项
        """)
    
    # 主题输入界面
    st.subheader("📝 因子主题输入")
    
    # 提供示例主题
    example_topics = [
        "基于盘口失衡的高频交易因子",
        "结合成交量的价格动量增强因子",
        "多档深度的流动性预测因子",
        "基于价差变化的市场微观结构因子",
        "tick级数据的价格冲击因子",
        "基于订单流的短期趋势预测因子",
        "成交量分布异常的反转因子",
        "盘口深度不对称的方向性因子"
    ]
    
    # 选择输入方式
    input_mode = st.radio(
        "输入方式",
        ["💬 单个主题", "📝 批量主题", "🎯 选择示例"],
        horizontal=True,
        key="mode03_input"
    )
    
    topics = []
    
    if input_mode == "💬 单个主题":
        topic = st.text_area(
            "请输入因子主题：",
            height=100,
            placeholder="例如：基于盘口失衡的高频交易因子",
            key="single_topic"
        )
        if topic.strip():
            topics = [topic.strip()]
    
    elif input_mode == "📝 批量主题":
        batch_topics = st.text_area(
            "请输入多个主题（每行一个）：",
            height=150,
            placeholder="主题1：基于盘口失衡的高频交易因子\n主题2：结合成交量的价格动量因子\n主题3：...",
            key="batch_topics"
        )
        if batch_topics.strip():
            topics = [t.strip() for t in batch_topics.split('\n') if t.strip()]
    
    elif input_mode == "🎯 选择示例":
        selected_examples = st.multiselect(
            "选择示例主题：",
            example_topics,
            default=example_topics[:2],
            key="example_topics"
        )
        topics = selected_examples
    
    # 显示将要处理的主题
    if topics:
        st.subheader(f"📋 待处理主题 ({len(topics)}个)")
        for i, t in enumerate(topics, 1):
            with st.expander(f"主题 {i}"):
                st.write(t)
    
    # 高级设置
    with st.expander("⚙️ 高级设置", expanded=False):
        col1, col2 = st.columns(2)
    
    with col1:
        log_level = st.selectbox(
            "日志级别",
            ["INFO", "DEBUG", "WARNING"],
            index=0,
            key="agent_log"
        )
    
    with col2:
            temperature = st.slider(
                "创新度 (AI Temperature)",
                min_value=0.1,
                max_value=1.0,
                value=0.3,
                step=0.1,
                help="较低值更保守，较高值更创新"
            )
    
    # 执行按钮
    if st.button("🚀 开始双Agent协作", type="primary", key="agent_process", disabled=not topics):
        if not st.session_state.processing:
            st.session_state.processing = True
            execute_mode_03(topics, log_level, temperature)
        else:
            st.warning("系统正在处理中，请稍候...")

def execute_mode_01(log_level: str):
    """执行模式01：文献提取"""
    with st.spinner("🔄 正在执行文献提取..."):
        try:
            # 初始化系统
            log_mapping = {"INFO": logging.INFO, "DEBUG": logging.DEBUG, "WARNING": logging.WARNING}
            extractor = DocumentFactorExtractor(API_KEY, log_level=log_mapping[log_level])
            
            # 创建进度容器
            progress_container = st.container()
            
            with progress_container:
                st.info("📖 开始扫描和处理文档...")
                
                # 执行提取
                generated_files = extractor.process_all_documents()
                
                if generated_files:
                    st.success(f"✅ 文献提取完成！成功生成 {len(generated_files)} 个因子")
                    
                    # 显示生成的文件
                    st.subheader("📊 生成的因子文件")
                    for file in generated_files:
                        st.write(f"📄 {os.path.basename(file)}")
                    
                    # 更新会话状态
                    st.session_state.generated_factors.extend(generated_files)
                else:
                    st.error("❌ 未能生成任何因子，请检查文档内容和日志")
                    
        except Exception as e:
            st.error(f"❌ 执行失败: {str(e)}")
        
        finally:
            st.session_state.processing = False

def execute_mode_02(hypotheses: List[str], log_level: str):
    """执行模式02：专家交互"""
    with st.spinner("🔄 正在处理专家假设..."):
        try:
            # 初始化系统
            log_mapping = {"INFO": logging.INFO, "DEBUG": logging.DEBUG, "WARNING": logging.WARNING}
            system = ExpertInteractionSystem(API_KEY, log_level=log_mapping[log_level])
            
            # 创建进度条
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            generated_files = []
            
            for i, hypothesis in enumerate(hypotheses):
                # 更新进度
                progress = (i + 1) / len(hypotheses)
                progress_bar.progress(progress)
                status_text.text(f"正在处理假设 {i+1}/{len(hypotheses)}")
                
                # 处理假设
                filepath = system.process_expert_hypothesis(hypothesis)
                if filepath:
                    generated_files.append(filepath)
            
            # 完成处理
            progress_bar.progress(1.0)
            status_text.text("处理完成！")
            
            if generated_files:
                st.success(f"✅ 专家交互完成！成功生成 {len(generated_files)} 个因子")
                
                # 显示生成的文件
                st.subheader("📊 生成的因子文件")
                for file in generated_files:
                    st.write(f"📄 {os.path.basename(file)}")
                
                # 更新会话状态
                st.session_state.generated_factors.extend(generated_files)
            else:
                st.error("❌ 未能生成任何因子，请检查假设内容和日志")
                
        except Exception as e:
            st.error(f"❌ 执行失败: {str(e)}")
        
        finally:
            st.session_state.processing = False

def execute_mode_03(topics: List[str], log_level: str, temperature: float):
    """执行模式03：简化双Agent协作"""
    with st.spinner("🔄 正在执行双Agent协作..."):
        try:
            # 初始化系统
            log_mapping = {"INFO": logging.INFO, "DEBUG": logging.DEBUG, "WARNING": logging.WARNING}
            system = SimplifiedMultiAgentSystem(API_KEY, log_level=log_mapping[log_level])
            
            # 创建进度条和状态显示
            progress_bar = st.progress(0)
            status_text = st.empty()
            agent_status = st.empty()
            
            generated_files = []
            
            for i, topic in enumerate(topics):
                # 更新主进度
                main_progress = i / len(topics)
                progress_bar.progress(main_progress)
                status_text.text(f"正在处理主题 {i+1}/{len(topics)}: {topic}")
                
                # 显示Agent协作状态
                with agent_status.container():
                    st.info("🤖 Agent协作状态:")
                    agent_cols = st.columns(2)
                    
                    agent_names = ["策略分析师", "量化工程师"]
                    for j, name in enumerate(agent_names):
                        with agent_cols[j]:
                            st.write(f"👤 {name}")
                            if j < 1:  # 正在处理的Agent
                                st.success("🔄 处理中")
                            else:
                                st.info("⏳ 等待中")
                
                # 生成因子
                filepath = system.generate_factor_from_topic(topic)
                if filepath:
                    generated_files.append(filepath)
                
                # 更新进度
                completed_progress = (i + 1) / len(topics)
                progress_bar.progress(completed_progress)
            
            # 完成处理
            status_text.text("双Agent协作完成！")
            agent_status.empty()
            
            if generated_files:
                st.success(f"✅ 双Agent协作完成！成功生成 {len(generated_files)} 个因子")
                
                # 显示生成的文件
                st.subheader("📊 生成的因子文件")
                for file in generated_files:
                    st.write(f"📄 {os.path.basename(file)}")
                
                # 更新会话状态
                st.session_state.generated_factors.extend(generated_files)
            else:
                st.error("❌ 未能生成任何因子，请检查主题内容和日志")
                
        except Exception as e:
            st.error(f"❌ 执行失败: {str(e)}")
        
        finally:
            st.session_state.processing = False

def display_results():
    """显示结果面板"""
    st.sidebar.header("📊 生成结果")
    
    if st.session_state.generated_factors:
        st.sidebar.success(f"已生成 {len(st.session_state.generated_factors)} 个因子")
        
        # 显示最近生成的因子
        if st.sidebar.button("📄 查看最新因子"):
            latest_factor = st.session_state.generated_factors[-1]
            st.subheader("📄 最新生成的因子")
            
            if os.path.exists(latest_factor):
                with open(latest_factor, 'r', encoding='utf-8') as f:
                    content = f.read()
                st.markdown(content)
            else:
                st.error("文件不存在")
        
        # 清空结果
        if st.sidebar.button("🗑️ 清空结果"):
            st.session_state.generated_factors = []
            st.sidebar.success("结果已清空")
    else:
        st.sidebar.info("暂无生成结果")

def display_system_status():
    """显示系统状态"""
    st.sidebar.header("⚙️ 系统状态")
    
    # 显示目录状态
    factor_dir = "factor_description"
    if os.path.exists(factor_dir):
        factor_files = [f for f in os.listdir(factor_dir) if f.endswith('.md')]
        st.sidebar.info(f"📁 因子目录: {len(factor_files)} 个文件")
    else:
        st.sidebar.warning("📁 因子目录不存在")
    
    # 显示日志目录状态
    log_dir = "logs"
    if os.path.exists(log_dir):
        log_files = [f for f in os.listdir(log_dir) if f.endswith('.log')]
        st.sidebar.info(f"📝 日志目录: {len(log_files)} 个文件")
    else:
        st.sidebar.warning("📝 日志目录不存在")
    
    # 显示处理状态
    if st.session_state.processing:
        st.sidebar.warning("🔄 系统处理中...")
    else:
        st.sidebar.success("✅ 系统就绪")

def main():
    """主函数"""
    # 初始化会话状态
    init_session_state()
    
    # 显示头部
    display_header()
    
    # 侧边栏
    with st.sidebar:
        st.header("🎛️ 模式选择")
        
        mode = st.radio(
            "选择因子挖掘模式：",
            [
                "📚 01_文献提取",
                "👨‍💼 02_专家交互", 
                "🤖 03_简化双Agent协作"
            ],
            index=0
        )
        
        st.session_state.current_mode = mode
        
        st.markdown("---")
        
        # 显示结果和系统状态
        display_results()
        display_system_status()
    
    # 主界面内容
    if mode == "📚 01_文献提取":
        mode_01_interface()
    elif mode == "👨‍💼 02_专家交互":
        mode_02_interface()
    elif mode == "🤖 03_简化双Agent协作":
        mode_03_interface()
    
    # 页脚
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray;'>
        🔍 智能因子挖掘系统 | 支持文献提取、专家交互、简化双Agent协作三种模式
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main() 