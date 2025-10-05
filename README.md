# 🔬 Deep Research Agent

基于LangGraph构建的深度研究Agent，实现多步骤、迭代式的智能信息研究工作流。

## ✨ 核心特性

- 🧠 **智能研究规划**：自动分析问题并制定研究计划
- 🔄 **迭代式深度研究**：Think-Report-Action循环，逐步深入
- 🛠️ **多工具集成**：网络搜索、网页访问、学术检索
- 📊 **状态管理**：完整的研究过程追踪和状态维护
- 🎯 **目标导向**：基于研究目标的智能信息筛选
- 📝 **结构化输出**：清晰的研究报告和答案综合

## 🏗️ 架构设计

### 核心工作流

```
用户问题 → 研究规划 → Think阶段 → 工具执行 → Report阶段 → 答案综合
                ↑                                    ↓
                ←←←←←←← 迭代循环 ←←←←←←←←←←←←←←←←←←←←←
```

### 主要组件

- **ResearchState**：研究状态管理
- **DeepResearchAgent**：核心Agent类
- **工具系统**：SearchTool、VisitTool、ScholarTool
- **工作流节点**：规划、思考、执行、报告、综合

## 🏗️ 核心架构

### 设计思想
1. **IterResearch范式**：Think-Report-Action三段式结构
   - **Think**：深度思考和分析当前状态
   - **Report**：生成阶段性研究报告
   - **Action**：执行具体的信息收集行动

2. **迭代式研究**：避免上下文污染，持续状态压缩
   - 每轮研究都有明确的目标和输出
   - 通过报告生成实现信息压缩和整理
   - 防止长上下文导致的信息噪声

3. **工具生态系统**：多工具协作的信息收集
   - 网络搜索（Search）
   - 网页访问（Visit）
   - 学术检索（Scholar）
   - 内容分析和处理

### LangGraph实现

使用LangGraph的核心组件实现：

- **StateGraph**：管理整个研究流程的状态
- **Node**：实现各个功能节点（规划、思考、执行、报告等）
- **Edge**：定义节点间的流转逻辑
- **Conditional Edge**：实现动态路由和决策

## 📁 项目结构

```
langgraph-deepresearch/
├── langgraph_deep_research_agent.py  # 核心Agent实现
├── tools/                            # 工具包
│   ├── __init__.py                  # 工具包初始化
│   ├── search_tool.py               # 网络搜索工具
│   ├── visit_tool.py                # 网页访问工具
│   └── scholar_tool.py              # 学术搜索工具
├── demo.py                          # 演示示例
├── output/                          # 输出目录
│   └── electric_vehicle_research_report.md  # 研究报告示例
├── requirements.txt                 # 依赖包
├── .env.example                     # 环境变量示例
└── README.md                        # 项目文档
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆项目（如果从git获取）
git clone <repository-url>
cd langgraph-deepresearch

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env 文件，填入你的API密钥
```

需要配置的API密钥：

- **OpenAI API Key**：用于LLM调用
- **Serper API Key**：用于网络搜索（[获取地址](https://serper.dev/)）
- **Jina API Key**：用于网页内容提取（[获取地址](https://jina.ai/)）

### 3. 运行演示

```bash
# 运行交互式演示
python demo.py

# 或直接运行Agent测试
python langgraph_deep_research_agent.py
```

## 💡 使用示例

### 基础使用

```python
from langgraph_deep_research_agent import DeepResearchAgent

# 创建研究Agent
agent = DeepResearchAgent(
    model_name="gpt-4",
    max_rounds=5
)

# 执行研究
result = agent.research("什么是大语言模型的Agent能力？")

# 查看结果
print(f"研究成功: {result['success']}")
print(f"最终答案: {result['final_answer']}")
print(f"研究轮次: {result['total_rounds']}")
print(f"研究摘要: {result['research_summary']}")
```

### 高级配置

```python
# 自定义配置
agent = DeepResearchAgent(
    openai_api_key="your-api-key",
    openai_base_url="https://api.openai.com/v1",
    model_name="gpt-3.5-turbo",
    max_rounds=3
)

# 复杂研究问题
question = """
人工智能在医疗诊断中的应用现状如何？
有哪些技术挑战和伦理问题？
未来发展趋势是什么？
"""

result = agent.research(question)
```

## 🔧 核心组件

### 1. 研究状态管理

```python
class ResearchState(TypedDict):
    # 基础信息
    question: str                    # 研究问题
    current_round: int              # 当前轮次
    max_rounds: int                 # 最大轮次
    
    # 研究计划和任务
    research_plan: List[Dict]       # 研究计划
    current_task: Optional[Dict]    # 当前任务
    current_task_index: int         # 当前任务索引
    completed_tasks: List[int]      # 已完成任务ID列表
    
    # 研究结果
    search_results: List[Dict]      # 搜索结果
    visit_results: List[Dict]       # 访问结果
    scholar_results: List[Dict]     # 学术结果
    
    # 思考和报告
    round_thoughts: List[str]       # 思考记录
    round_reports: List[str]        # 报告记录
    
    # 最终输出
    final_answer: Optional[str]     # 最终答案
    research_summary: Optional[str] # 研究总结
    
    # 控制流程
    should_continue: bool           # 是否继续研究
    error_message: Optional[str]    # 错误信息
```

### 2. 工作流节点

- **plan_research**：研究规划节点，制定研究计划
- **think_and_analyze**：思考分析节点，实现Think阶段
- **execute_search**：搜索执行节点，进行网络搜索
- **execute_visit**：访问执行节点，访问和分析网页
- **execute_scholar**：学术搜索节点，检索学术文献
- **generate_report**：报告生成节点，实现Report阶段
- **synthesize_answer**：答案综合节点，生成最终答案

### 3. 工具系统

#### 搜索工具 (SearchTool)
- 基于Serper API的网络搜索
- 支持批量查询
- 自动语言检测和参数调整

#### 访问工具 (VisitTool)
- 基于Jina API的网页内容提取
- 智能内容摘要和分析
- 支持批量URL处理

#### 学术工具 (ScholarTool)
- 基于Serper API的Google Scholar学术搜索
- 论文信息提取和整理
- 引用数据分析
- 支持中英文学术查询

## 🎯 核心特性

### 1. IterResearch范式实现

```python
# Think阶段：深度思考分析
def _think_and_analyze_node(self, state):
    # 分析当前研究进展
    # 制定下一步行动计划
    # 识别信息缺口
    
# Report阶段：生成阶段报告
def _generate_report_node(self, state):
    # 整合当前轮次结果
    # 评估信息质量
    # 生成结构化报告
    
# Action阶段：执行具体行动
def _execute_*_node(self, state):
    # 执行搜索、访问、分析等行动
    # 收集和处理信息
```

### 2. 状态压缩和管理

- **轮次隔离**：每轮研究独立进行，避免上下文污染
- **信息压缩**：通过报告生成实现信息的结构化整理
- **状态传递**：关键信息在轮次间有效传递

### 3. 动态工作流控制

```python
# 条件路由：根据任务类型选择执行路径
def _decide_next_action(self, state):
    method = current_task.get("method")
    if method == "search":
        return "search"
    elif method == "visit":
        return "visit"
    elif method == "scholar":
        return "scholar"
    
# 继续判断：决定是否进行下一轮研究
def _decide_continue_research(self, state):
    if current_round >= max_rounds:
        return "end"
    return "continue"
```

## 📊 演示功能

运行 `python demo.py` 可以体验：

**电动汽车发展趋势研究演示**：
- 🚗 完整的深度研究流程展示
- 📋 研究主题：分析2025年全球电动汽车发展趋势，包括市场规模、技术突破、政策影响和未来预测
- 🔧 自动环境检查和API密钥验证
- 📊 格式化的研究结果展示
- 💾 自动生成并保存研究报告到 `output/` 目录

## 🔍 与通义DeepResearch的对比

| 特性 | 通义DeepResearch | 本项目实现 |
|------|------------------|------------|
| 核心框架 | 自研框架 | LangGraph |
| 设计思想 | IterResearch范式 | ✅ 借鉴实现 |
| 工具生态 | 内置工具集 | ✅ 自实现工具 |
| 状态管理 | 框架内置 | ✅ LangGraph状态 |
| 工作流控制 | 框架控制 | ✅ 节点和边控制 |
| 可扩展性 | 框架限制 | ✅ 高度可扩展 |

## 🛠️ 开发和扩展

### 添加新工具

```python
# 1. 在tools/目录下创建新工具
class NewTool(BaseTool):
    name = "new_tool"
    description = "新工具描述"
    
    def _run(self, **kwargs):
        # 工具实现逻辑
        return result

# 2. 在tools/__init__.py中注册
from .new_tool import NewTool

def create_all_tools():
    return {
        'search': create_search_tool(),
        'visit': create_visit_tool(),
        'scholar': create_scholar_tool(),
        'new_tool': NewTool()  # 添加新工具
    }
```

### 添加新节点

```python
# 1. 在DeepResearchAgent中添加节点方法
def _new_node(self, state: ResearchState) -> ResearchState:
    # 节点逻辑实现
    return state

# 2. 在_build_workflow中注册节点
workflow.add_node("new_node", self._new_node)

# 3. 添加边连接
workflow.add_edge("existing_node", "new_node")
```
