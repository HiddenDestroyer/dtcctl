# 文档因子提取系统工作流程说明

## 系统概述

`01_document_factor_extraction.py` 是一个基于AI的智能因子挖掘系统，专门从研究文献和技术文档中自动提取量化因子，并进行智能分类和结构化存储。

## 核心功能

### 🎯 主要特点
- **智能提取**: 使用DeepSeek AI模型自动识别和提取文档中的量化因子
- **自动分类**: 将因子自动分类为价量技术、盘口微观、时间序列三大类
- **结构化存储**: 按照统一的markdown格式保存因子信息
- **批量处理**: 支持批量处理多个文档文件
- **详细日志**: 记录完整的提取过程和结果

### 📂 输出结构
```
factor_origin/01_literature/
├── price_volume/      # 价量技术因子
├── microstructure/    # 盘口微观因子  
├── time_series/       # 时间序列因子
└── README_CATALOG.md  # 因子目录索引
```

## 工作流程详解

### 1. 系统初始化阶段

#### 1.1 环境准备
```python
extractor = DocumentFactorExtractor(api_key="your_api_key")
```

**执行内容:**
- 配置DeepSeek API客户端
- 创建输出目录结构 (`factor_origin/01_literature/`)
- 设置日志系统 (`logs/` 目录)
- 初始化因子计数器 (获取各分类的下一个编号)

#### 1.2 目录结构检查
- 检查文档输入目录: `/Users/miaojiani/Desktop/Factor_base/test_documents`
- 创建分类输出目录: `price_volume`, `microstructure`, `time_series`
- 设置日志文件: `01_document_extraction_YYYYMMDD_HHMMSS.log`

### 2. 文档发现阶段

#### 2.1 文档扫描
```python
documents = extractor.scan_documents()
```

**执行逻辑:**
- 扫描 `test_documents` 目录
- 识别支持的文件格式: `.md`, `.txt`, `.pdf`
- 记录发现的文档数量和文件名
- 返回文档路径列表

**输出示例:**
```
🔍 扫描文档目录: /Users/miaojiani/Desktop/Factor_base/test_documents
📄 发现文档: research_paper_1.md
📄 发现文档: factor_analysis.txt
📚 共发现 2 个文档
```

### 3. 因子提取阶段

#### 3.1 单文档处理
```python
factors = extractor.extract_factors_from_document(document_path)
```

**处理步骤:**

1. **文档读取**
   - 使用UTF-8编码读取文档内容
   - 错误处理: 文件不存在、编码问题等

2. **AI提取请求**
   ```python
   system_prompt = """你是专业的量化研究分析师..."""
   user_prompt = f"""请从以下研究文档中提取所有量化因子..."""
   ```

3. **API调用**
   - 调用DeepSeek API进行因子提取
   - 使用结构化提示词确保输出格式
   - 错误重试机制

4. **响应解析**
   - 解析JSON格式的AI响应
   - 验证因子数据完整性
   - 容错处理: 解析失败时的备用方案

#### 3.2 因子分类逻辑

**自动分类规则:**
```python
def _auto_classify_factor(self, factor_data: Dict) -> str:
    # 分析因子名称、表达式、描述
    text = (name + expression + description).lower()
    
    # 关键词匹配
    if any(keyword in text for keyword in ['价差', '买卖', '盘口', 'spread', 'bid', 'ask']):
        return 'microstructure'
    elif any(keyword in text for keyword in ['自相关', '波动率', 'volatility', 'correlation']):
        return 'time_series'
    else:
        return 'price_volume'  # 默认分类
```

**三大分类标准:**
- **price_volume**: 基于OHLCV数据的价量技术因子
- **microstructure**: 基于盘口数据的微观结构因子
- **time_series**: 基于时间序列分析的技术因子

### 4. 因子存储阶段

#### 4.1 文件命名规范
```
格式: 01_{分类缩写}_{序号:03d}_{英文名称}.md

示例:
01_pv_001_momentum_factor.md      # 价量技术因子
01_ms_001_bid_ask_spread.md       # 微观结构因子  
01_ts_001_volatility_clustering.md # 时间序列因子
```

#### 4.2 Markdown模板结构
```markdown
# Factor Name

## 基本信息
- **因子编号**: 01_pv_001
- **因子名称**: 中文名 (English Name)
- **因子分类**: price_volume
- **因子类型**: 动量类
- **生成方法**: 01_literature
- **来源文档**: research_paper.md
- **数据频率**: 5分钟
- **创建时间**: 2025-06-01

## 因子描述
[详细描述]

## 计算公式
```python
factor = (close - sma(close, 20)) / sma(close, 20)
```

## 使用的数据字段
- Close价格
- Volume成交量

## 计算逻辑
1. 计算20日简单移动平均
2. 计算价格偏离度
3. 标准化处理

## 经济学直觉
[经济含义说明]

## 预期特征
- **信号方向**: 待验证
- **持续性**: 短期
- **市场环境适应性**: 所有市场

## 应用场景
- 股票选择
- 择时交易

## 注意事项
- 极端市场需谨慎
- 建议与其他因子组合使用

## 风险提示
该因子可能在极端市场条件下失效...

## 提取信息
- **提取时间**: 2025-06-01 14:30:00
- **提取方式**: 文献自动分析
- **AI模型**: deepseek-chat
- **原始文档**: research_paper.md
```

### 5. 批量处理阶段

#### 5.1 全文档处理
```python
generated_files = extractor.process_all_documents()
```

**执行流程:**
1. 遍历所有发现的文档
2. 对每个文档执行因子提取
3. 保存所有提取的因子
4. 统计各分类的因子数量
5. 生成目录索引文件

#### 5.2 统计信息收集
```python
category_stats = {
    'price_volume': 15,
    'microstructure': 8, 
    'time_series': 12
}
```

### 6. 目录生成阶段

#### 6.1 README_CATALOG.md生成
自动生成包含以下信息的目录文件:
- 因子统计表格
- 分类说明
- 命名规范
- 目录结构

**示例内容:**
```markdown
# 01_Literature 文献因子目录

生成时间: 2025-06-01 14:30:00

## 因子统计
| 分类 | 数量 | 目录 |
|-----|------|------|
| 价量技术 | 15 | factor_origin/01_literature/price_volume/ |
| 盘口微观 | 8 | factor_origin/01_literature/microstructure/ |
| 时间序列 | 12 | factor_origin/01_literature/time_series/ |

总计: 35 个因子
```

## 使用方式

### 基本使用
```python
# 1. 导入系统
from factor_mining.document_factor_extraction import DocumentFactorExtractor

# 2. 初始化 (需要DeepSeek API密钥)
extractor = DocumentFactorExtractor(api_key="your_api_key")

# 3. 批量处理所有文档
generated_files = extractor.process_all_documents()

# 4. 查看结果
print(f"成功提取 {len(generated_files)} 个因子")
```

### 命令行使用
```bash
cd /Users/miaojiani/Desktop/Factor_base
python factor_mining/01_document_factor_extraction.py
```

## 配置说明

### 关键路径配置
```python
# 文档输入目录
self.documents_dir = "/Users/miaojiani/Desktop/Factor_base/test_documents"

# 因子输出目录  
self.output_dir = "factor_origin/01_literature"

# 日志目录
logs/
```

### API配置
```python
# DeepSeek API配置
self.client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)
```

## 日志系统

### 日志级别
- **INFO**: 正常处理信息
- **ERROR**: 错误信息
- **WARNING**: 警告信息

### 日志内容
- 文档发现和读取
- API调用状态
- 因子提取结果
- 文件保存状态
- 分类统计信息

### 日志文件
```
logs/01_document_extraction_20250601_143000.log
```

## 错误处理

### 常见错误场景
1. **文档读取失败**: 编码问题、文件不存在
2. **API调用失败**: 网络问题、API密钥无效
3. **JSON解析失败**: AI响应格式错误
4. **文件保存失败**: 权限问题、磁盘空间不足

### 容错机制
- API调用重试
- JSON解析失败时的手动提取
- 文件操作异常处理
- 日志记录所有错误详情

## 扩展功能

### 支持的文档格式
- **Markdown** (`.md`): 最佳支持
- **文本文件** (`.txt`): 基础支持  
- **PDF文件** (`.pdf`): 有限支持

### 自定义分类
可以通过修改 `_auto_classify_factor` 方法来自定义因子分类逻辑:
```python
def _auto_classify_factor(self, factor_data: Dict) -> str:
    # 自定义分类逻辑
    pass
```

## 性能特点

### 处理速度
- 单文档处理: 1-2分钟 (取决于文档长度)
- API调用延迟: 2-5秒/次
- 批量处理: 线性时间复杂度

### 准确率说明
⚠️ **重要说明**: 以下准确率为**理论估计值**，当前系统尚未实现自动准确率计算功能。

- 因子识别准确率: 85-95% (估计值)
- 分类准确率: 80-90% (估计值)
- 结构化程度: 90%+ (估计值)

### 如何实际计算准确率

要获得真实的准确率数据，需要建立评估机制：

#### 1. 因子识别准确率计算
```python
def calculate_identification_accuracy(extracted_factors: List[Dict], 
                                    manual_labeled: List[Dict]) -> float:
    """
    计算因子识别准确率
    
    Args:
        extracted_factors: AI提取的因子列表
        manual_labeled: 人工标注的标准因子列表
    
    Returns:
        准确率 (0-1之间)
    """
    # 基于因子名称和公式的相似度匹配
    correct_identifications = 0
    
    for manual_factor in manual_labeled:
        # 检查是否被正确识别
        is_identified = any(
            similarity(manual_factor, extracted_factor) > 0.8 
            for extracted_factor in extracted_factors
        )
        if is_identified:
            correct_identifications += 1
    
    return correct_identifications / len(manual_labeled)
```

#### 2. 分类准确率计算
```python
def calculate_classification_accuracy(factors_with_ai_labels: List[Dict],
                                    factors_with_true_labels: List[Dict]) -> float:
    """
    计算分类准确率
    
    Returns:
        分类准确率 (0-1之间)
    """
    correct_classifications = 0
    
    for ai_factor, true_factor in zip(factors_with_ai_labels, factors_with_true_labels):
        if ai_factor['category'] == true_factor['category']:
            correct_classifications += 1
    
    return correct_classifications / len(factors_with_true_labels)
```

#### 3. 建立测试数据集
```python
# 创建标准测试集
test_documents = {
    'momentum_paper.md': {
        'expected_factors': [
            {'name': '动量因子', 'category': 'price_volume'},
            {'name': '反转因子', 'category': 'price_volume'}
        ]
    },
    'microstructure_paper.md': {
        'expected_factors': [
            {'name': '买卖价差', 'category': 'microstructure'},
            {'name': '订单失衡', 'category': 'microstructure'}
        ]
    }
}

# 运行评估
def run_accuracy_evaluation():
    total_precision = 0
    total_classification = 0
    
    for doc_path, expected in test_documents.items():
        # 提取因子
        extracted = extractor.extract_factors_from_document(doc_path)
        
        # 计算识别准确率
        precision = calculate_identification_accuracy(extracted, expected['expected_factors'])
        
        # 计算分类准确率  
        classification = calculate_classification_accuracy(extracted, expected['expected_factors'])
        
        total_precision += precision
        total_classification += classification
    
    avg_precision = total_precision / len(test_documents)
    avg_classification = total_classification / len(test_documents)
    
    print(f"平均识别准确率: {avg_precision:.2%}")
    print(f"平均分类准确率: {avg_classification:.2%}")
```

### 影响准确率的因素

#### 正面因素
- 文档结构化程度高
- 因子定义清晰明确
- 使用标准的数学表达式
- DeepSeek模型对金融术语理解较好

#### 负面因素
- 文档格式复杂或非结构化
- 因子定义模糊或不完整
- 使用非标准术语或符号
- 文档语言混合（中英文混杂）
- AI模型的固有限制

### 提升准确率的方法

1. **优化提示词模板**
   - 提供更多示例
   - 明确输出格式要求
   - 增加上下文信息

2. **改进预处理**
   - 文档格式标准化
   - 术语统一化
   - 噪声数据清理

3. **后处理验证**
   - 关键字验证
   - 格式合规检查
   - 逻辑一致性验证

4. **人工审核**
   - 抽样检查
   - 专家验证
   - 迭代改进

## 输出质量保证

### 数据验证
- JSON格式验证
- 必需字段检查
- 分类合法性验证

### 格式标准化
- 统一的markdown模板
- 规范的文件命名
- 一致的目录结构

## 维护说明

### 定期维护任务
1. 清理旧日志文件
2. 检查API密钥状态
3. 更新分类关键词
4. 优化提示词模板

### 系统监控
- 监控API调用成功率
- 检查因子质量
- 统计处理性能指标

---

*本文档描述了文档因子提取系统的完整工作流程，为系统的使用、维护和扩展提供参考。* 

---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
