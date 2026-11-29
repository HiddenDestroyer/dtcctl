# 🔍 多模式智能因子挖掘系统

## 📖 系统介绍

本系统是一个基于AI的智能因子挖掘平台，支持三种不同的因子生成模式，为量化研究提供全面的自动化解决方案。

### 🎯 核心特性

- **🚀 完全自动化**: 选择模式后无需人工干预
- **📊 标准化输出**: 统一的因子文件格式和命名规范
- **🔍 多模式支持**: 三种不同的因子生成方式
- **📝 详细日志**: 完整的执行日志和API调用记录
- **🌐 Web界面**: 基于Streamlit的友好交互界面

## 🎛️ 三种模式详解

### 📚 模式01：文献提取
**功能**: 从研究文档中自动提取量化因子
**文件命名**: `01_factor_001_[因子名].md`

### 👨‍💼 模式02：专家交互
**功能**: 基于专家假设生成完整因子
**文件命名**: `02_factor_001_[因子名].md`

### 🤖 模式03：多Agent协作
**功能**: 四个AI Agent协作生成创新因子
**文件命名**: `03_factor_001_[因子名].md`

## 🚀 快速开始

### 1. 环境准备
```bash
pip install -r requirements.txt
```

### 2. 启动Web界面
```bash
python run_interface.py
```

### 3. 使用系统
1. 在浏览器中打开 http://localhost:8501
2. 在侧边栏选择因子生成模式
3. 根据模式输入相应的内容
4. 点击生成按钮，系统将自动完成因子生成

## 📁 文件结构
```
Factor_base/
├── 01_document_factor_extraction.py    # 文献提取模式
├── 02_expert_interaction.py            # 专家交互模式  
├── 03_multi_agent_collaboration.py     # 多Agent协作模式
├── factor_mining_interface.py          # Web前端界面
├── run_interface.py                    # 启动脚本
├── requirements.txt                    # 依赖包
├── factor_origin/                     # 因子输出目录
├── test_documents/                    # 测试文档目录
└── logs/                             # 日志目录
```

## 🔧 配置说明

### 支持的数据字段
- **基础数据**: Open, High, Low, Close, Volume, Amount
- **盘口数据**: AskP0-9, BidP0-9, AskV0-9, BidV0-9

### 支持的计算函数
- ts_Delta, ts_Mean, ts_Stdev, ts_Min, ts_Max
- ts_Corr, ts_Skewness, ts_Delay, ts_Sum, ts_Cov

---
🔍 **智能因子挖掘系统** - 让AI为您的量化研究添翼！ 

---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
