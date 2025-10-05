"""
基于LangGraph的Deep Research Agent实现
使用LangGraph构建原创性的多步骤深度研究工作流，实现DeepResearch范式
"""

import os
import json
import asyncio
from typing import Dict, List, Any, Optional, TypedDict, Annotated
from datetime import datetime

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

# 导入自定义工具
from tools import create_all_tools

# 加载环境变量
load_dotenv()


class ResearchState(TypedDict):
    """研究状态定义 - 管理整个研究流程的状态"""
    # 基础信息
    question: str  # 原始研究问题
    current_round: int  # 当前研究轮次
    max_rounds: int  # 最大研究轮次
    
    # 研究计划
    research_plan: List[Dict[str, Any]]  # 研究任务计划
    current_task: Optional[Dict[str, Any]]  # 当前执行任务
    current_task_index: int  # 当前任务索引
    completed_tasks: List[int]  # 已完成任务ID列表
    
    # 研究过程
    search_results: List[Dict[str, Any]]  # 搜索结果历史
    visit_results: List[Dict[str, Any]]  # 网页访问结果历史
    scholar_results: List[Dict[str, Any]]  # 学术搜索结果历史
    
    # 思考和报告
    round_thoughts: List[str]  # 每轮思考记录
    round_reports: List[str]  # 每轮报告记录
    
    # 最终输出
    final_answer: Optional[str]  # 最终答案
    research_summary: Optional[str]  # 研究总结
    
    # 控制流程
    should_continue: bool  # 是否继续研究
    error_message: Optional[str]  # 错误信息


class DeepResearchAgent:
    """深度研究Agent - 基于LangGraph实现"""
    
    def __init__(self, 
                 openai_api_key: str = None,
                 openai_base_url: str = None,
                 model_name: str = "Qwen/Qwen2.5-7B-Instruct",
                 max_rounds: int = 5):
        """
        初始化Deep Research Agent
        
        Args:
            openai_api_key: OpenAI API密钥
            openai_base_url: OpenAI API基础URL
            model_name: 使用的模型名称
            max_rounds: 最大研究轮次
        """
        self.max_rounds = max_rounds
        
        # 初始化LLM
        self.llm = ChatOpenAI(
            api_key=openai_api_key or os.getenv('OPENAI_API_KEY'),
            base_url=openai_base_url or os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1'),
            model=model_name,
            temperature=0.3
        )
        
        # 初始化工具
        self.tools = create_all_tools()
        # 不使用ToolExecutor，直接使用工具字典
        
        # 构建工作流图
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        """构建LangGraph工作流"""
        workflow = StateGraph(ResearchState)
        
        # 添加节点
        workflow.add_node("plan_research", self._plan_research_node)
        workflow.add_node("think_and_analyze", self._think_and_analyze_node)
        workflow.add_node("execute_search", self._execute_search_node)
        workflow.add_node("execute_visit", self._execute_visit_node)
        workflow.add_node("execute_scholar", self._execute_scholar_node)
        workflow.add_node("generate_report", self._generate_report_node)
        workflow.add_node("synthesize_answer", self._synthesize_answer_node)
        
        # 设置入口点
        workflow.set_entry_point("plan_research")
        
        # 添加边和条件路由
        workflow.add_edge("plan_research", "think_and_analyze")
        
        # 从思考分析节点的条件路由
        workflow.add_conditional_edges(
            "think_and_analyze",
            self._decide_next_action,
            {
                "search": "execute_search",
                "visit": "execute_visit", 
                "scholar": "execute_scholar",
                "report": "generate_report",
                "end": "synthesize_answer"
            }
        )
        
        # 执行节点回到报告生成
        workflow.add_edge("execute_search", "generate_report")
        workflow.add_edge("execute_visit", "generate_report")
        workflow.add_edge("execute_scholar", "generate_report")
        
        # 报告生成的条件路由
        workflow.add_conditional_edges(
            "generate_report",
            self._decide_continue_research,
            {
                "think_and_analyze": "think_and_analyze",
                "synthesize_answer": "synthesize_answer"
            }
        )
        
        # 结束节点
        workflow.add_edge("synthesize_answer", END)
        
        return workflow.compile()
    
    def _plan_research_node(self, state: ResearchState) -> ResearchState:
        """研究规划节点 - 制定研究计划"""
        question = state["question"]
        
        planning_prompt = f"""
作为一个深度研究专家，请为以下研究问题制定详细的研究计划：

研究问题: {question}

请制定一个包含3-5个研究任务的计划，每个任务应该包括：
1. 任务描述
2. 研究方法（search/visit/scholar）
3. 预期目标
4. 优先级（high/medium/low）

请以JSON格式输出研究计划，格式如下：
[
    {{
        "task_id": 1,
        "description": "任务描述",
        "method": "search",
        "goal": "预期目标",
        "priority": "high",
        "keywords": ["关键词1", "关键词2"]
    }}
]
"""
        
        try:
            response = self.llm.invoke([HumanMessage(content=planning_prompt)])
            plan_text = response.content
            
            # 尝试解析JSON
            try:
                # 清理响应文本，移除markdown代码块标记
                clean_text = plan_text.strip()
                if clean_text.startswith('```json'):
                    clean_text = clean_text[7:]  # 移除 ```json
                if clean_text.startswith('```'):
                    clean_text = clean_text[3:]   # 移除 ```
                if clean_text.endswith('```'):
                    clean_text = clean_text[:-3]  # 移除结尾的 ```
                clean_text = clean_text.strip()
                
                research_plan = json.loads(clean_text)
                print(f"✅ 成功解析研究计划，包含{len(research_plan)}个任务")
            except Exception as e:
                print(f"⚠️ JSON解析失败: {e}")
                print(f"原始响应: {plan_text[:200]}...")
                # 如果JSON解析失败，创建默认计划
                research_plan = [
                    {
                        "task_id": 1,
                        "description": f"搜索关于'{question}'的基础信息",
                        "method": "search",
                        "goal": "获取问题的基本背景和概述",
                        "priority": "high",
                        "keywords": [question]
                    }
                ]
            
            state["research_plan"] = research_plan
            state["current_round"] = 0  # 从0开始，在think节点中递增
            state["max_rounds"] = self.max_rounds
            state["should_continue"] = True
            state["current_task_index"] = 0  # 初始化任务索引
            state["completed_tasks"] = []  # 初始化已完成任务列表
            state["search_results"] = []
            state["visit_results"] = []
            state["scholar_results"] = []
            state["round_thoughts"] = []
            state["round_reports"] = []
            
            print(f"📋 研究计划制定完成，共{len(research_plan)}个任务")
            
        except Exception as e:
            state["error_message"] = f"研究规划失败: {str(e)}"
            state["should_continue"] = False
        
        return state
    
    def _think_and_analyze_node(self, state: ResearchState) -> ResearchState:
        """思考分析节点 - Think阶段"""
        current_round = state["current_round"]
        question = state["question"]
        research_plan = state["research_plan"]
        current_task_index = state.get("current_task_index", 0)
        completed_tasks = state.get("completed_tasks", [])
        
        # 递增轮次（在每次思考开始时）
        state["current_round"] = current_round + 1
        current_round = state["current_round"]
        
        # 构建思考上下文
        context = f"研究问题: {question}\n"
        context += f"当前轮次: {current_round}/{state['max_rounds']}\n"
        context += f"研究计划: {json.dumps(research_plan, ensure_ascii=False, indent=2)}\n"
        context += f"当前任务索引: {current_task_index}\n"
        context += f"已完成任务: {completed_tasks}\n"
        
        # 添加历史信息
        if state["round_thoughts"]:
            context += f"\n历史思考:\n" + "\n".join(state["round_thoughts"][-2:])
        
        if state["round_reports"]:
            context += f"\n历史报告:\n" + "\n".join(state["round_reports"][-2:])
        
        thinking_prompt = f"""
作为深度研究专家，请基于当前情况进行思考分析：

{context}

请进行以下思考：
1. 当前研究进展如何？
2. 下一步应该执行什么行动？
3. 需要搜索什么信息？
4. 是否需要访问特定网页？
5. 是否需要查找学术文献？

请提供你的思考过程和下一步行动建议。
"""
        
        try:
            response = self.llm.invoke([HumanMessage(content=thinking_prompt)])
            thought = response.content
            
            state["round_thoughts"].append(f"轮次{current_round}: {thought}")
            
            # 改进任务选择逻辑
            if research_plan and current_task_index < len(research_plan):
                state["current_task"] = research_plan[current_task_index]
                print(f"🤔 轮次{current_round}思考完成，选择任务{current_task_index + 1}: {research_plan[current_task_index]['description']}")
            else:
                state["current_task"] = None
                print(f"🤔 轮次{current_round}思考完成，所有任务已完成")
            
        except Exception as e:
            state["error_message"] = f"思考分析失败: {str(e)}"
            state["should_continue"] = False
        
        return state
    
    def _execute_search_node(self, state: ResearchState) -> ResearchState:
        """执行搜索节点"""
        current_task = state.get("current_task")
        if not current_task:
            return state
        
        keywords = current_task.get("keywords", [state["question"]])
        
        try:
            search_tool = self.tools["search"]
            result = search_tool._run(keywords)
            
            state["search_results"].append({
                "round": state["current_round"],
                "task": current_task,
                "result": result,
                "timestamp": datetime.now().isoformat()
            })
            
            print(f"🔍 搜索执行完成，查询: {keywords}")
            
        except Exception as e:
            state["error_message"] = f"搜索执行失败: {str(e)}"
        
        return state
    
    def _execute_visit_node(self, state: ResearchState) -> ResearchState:
        """执行网页访问节点"""
        current_task = state.get("current_task")
        if not current_task:
            return state
        
        # 从搜索结果中智能提取相关URL
        urls = []
        keywords = current_task.get("keywords", [])
        goal = current_task.get("goal", "")
        
        for search_result in state["search_results"][-2:]:  # 最近2次搜索结果
            result_text = search_result["result"]
            # 提取URL和相关信息
            import re
            
            # 查找包含链接和标题的模式
            link_patterns = [
                r'(\d+\.\s+.*?)\s+链接:\s+(https?://[^\s]+)',  # "1. 标题 链接: URL"
                r'标题:\s*(.*?)\s+链接:\s+(https?://[^\s]+)',   # "标题: xxx 链接: URL"
                r'(https?://[^\s]+)',  # 直接的URL
            ]
            
            found_links = []
            for pattern in link_patterns:
                matches = re.findall(pattern, result_text)
                for match in matches:
                    if isinstance(match, tuple) and len(match) == 2:
                        title, url = match
                        found_links.append((title.strip(), url.strip()))
                    elif isinstance(match, str) and match.startswith('http'):
                        found_links.append(("", match.strip()))
            
            # 根据关键词和目标筛选相关URL
            relevant_urls = []
            for title, url in found_links[:5]:  # 只检查前5个
                # 更精准的相关性检查
                is_relevant = False
                
                # 获取当前任务的核心关键词
                task_keywords = []
                if state["current_task"]:
                    task_desc = state["current_task"].get("description", "").lower()
                    # 提取任务中的核心概念
                    if "电动汽车" in task_desc or "electric vehicle" in task_desc:
                        task_keywords.extend(["电动汽车", "electric vehicle", "ev", "新能源汽车"])
                    if "政策" in task_desc or "policy" in task_desc:
                        task_keywords.extend(["政策", "policy", "regulation", "法规"])
                    if "技术" in task_desc or "technology" in task_desc:
                        task_keywords.extend(["技术", "technology", "tech", "创新"])
                    if "市场" in task_desc or "market" in task_desc:
                        task_keywords.extend(["市场", "market", "销售", "sales"])
                
                # 检查URL和标题是否包含任务相关的关键词组合
                text_to_check = (title + " " + url).lower()
                
                # 需要至少匹配一个核心概念关键词
                has_core_keyword = any(keyword in text_to_check for keyword in task_keywords)
                
                # 排除明显不相关的内容
                excluded_patterns = [
                    'wikipedia.org/zh-cn/2025', 'baidu.com/item/2025',
                    '节假日', 'holiday', '放假', '假期',
                    '联合国大会', 'un.org/zh/high-level-week',
                    '使馆', 'embassy', '领事馆', 'consulate'
                ]
                is_excluded = any(pattern in text_to_check for pattern in excluded_patterns)
                
                # 只有包含核心关键词且不被排除的URL才被认为相关
                if has_core_keyword and not is_excluded:
                    is_relevant = True
                
                if is_relevant:
                    relevant_urls.append(url)
                    print(f"   ✅ 选择相关URL: {title[:50]}... -> {url}")
                else:
                    reason = "缺少核心关键词" if not has_core_keyword else "内容不相关"
                    print(f"   ❌ 排除URL ({reason}): {title[:30]}... -> {url}")
            
            urls.extend(relevant_urls[:2])  # 每个搜索结果取前2个相关URL
        
        if not urls:
            # 如果没有找到相关URL，使用更具体的搜索策略
            print("   ⚠️ 未找到相关URL，使用默认策略")
            # 可以在这里添加更智能的URL生成逻辑
            urls = []
        
        try:
            visit_tool = self.tools["visit"]
            result = visit_tool._run(urls[:3], current_task.get("goal", "获取相关信息"))
            
            state["visit_results"].append({
                "round": state["current_round"],
                "task": current_task,
                "urls": urls[:3],
                "result": result,
                "timestamp": datetime.now().isoformat()
            })
            
            print(f"🌐 网页访问完成，访问了{len(urls[:3])}个URL")
            for i, url in enumerate(urls[:3], 1):
                print(f"   {i}. {url}")
            
        except Exception as e:
            state["error_message"] = f"网页访问失败: {str(e)}"
        
        return state
    
    def _execute_scholar_node(self, state: ResearchState) -> ResearchState:
        """执行学术搜索节点"""
        current_task = state.get("current_task")
        if not current_task:
            return state
        
        keywords = current_task.get("keywords", [state["question"]])
        
        try:
            scholar_tool = self.tools["google_scholar"]
            result = scholar_tool._run(keywords, max_results=5)
            
            state["scholar_results"].append({
                "round": state["current_round"],
                "task": current_task,
                "keywords": keywords,
                "result": result,
                "timestamp": datetime.now().isoformat()
            })
            
            print(f"📚 学术搜索完成，查询: {keywords}")
            
            # 提取并显示学术搜索结果的详细信息
            import re
            
            # 统计找到的学术文献数量
            paper_count = len(re.findall(r'标题:', result))
            print(f"   📖 找到 {paper_count} 篇相关学术文献")
            
            # 提取前3篇论文的标题和来源
            title_pattern = r'标题:\s*(.*?)(?=\n|作者:|来源:|$)'
            source_pattern = r'来源:\s*(.*?)(?=\n|引用:|年份:|$)'
            
            titles = re.findall(title_pattern, result)
            sources = re.findall(source_pattern, result)
            
            for i, (title, source) in enumerate(zip(titles[:3], sources[:3]), 1):
                print(f"   {i}. {title.strip()[:60]}{'...' if len(title.strip()) > 60 else ''}")
                if source.strip():
                    print(f"      来源: {source.strip()}")
            
            if paper_count > 3:
                print(f"   ... 还有 {paper_count - 3} 篇文献")
            
        except Exception as e:
            state["error_message"] = f"学术搜索失败: {str(e)}"
        
        return state
    
    def _generate_report_node(self, state: ResearchState) -> ResearchState:
        """生成报告节点"""
        current_round = state["current_round"]
        question = state["question"]
        current_task = state.get("current_task")
        current_task_index = state.get("current_task_index", 0)
        completed_tasks = state.get("completed_tasks", [])
        
        # 收集当前轮次的所有结果
        recent_search = state["search_results"][-1] if state["search_results"] else None
        recent_visit = state["visit_results"][-1] if state["visit_results"] else None
        recent_scholar = state["scholar_results"][-1] if state["scholar_results"] else None
        
        # 构建报告上下文
        context = f"研究问题: {question}\n"
        context += f"当前轮次: {current_round}\n"
        
        if current_task:
            context += f"当前任务: {current_task['description']}\n"
            context += f"任务目标: {current_task['goal']}\n"
        
        # 添加搜索结果
        if recent_search:
            context += f"\n最新搜索结果:\n{json.dumps(recent_search, ensure_ascii=False, indent=2)}\n"
        
        if recent_visit:
            context += f"\n最新访问结果:\n{json.dumps(recent_visit, ensure_ascii=False, indent=2)}\n"
        
        if recent_scholar:
            context += f"\n最新学术搜索结果:\n{json.dumps(recent_scholar, ensure_ascii=False, indent=2)}\n"
        
        report_prompt = f"""
基于以下信息生成本轮研究报告：

{context}

请生成一份简洁的研究报告，包括：
1. 本轮中发现
2. 关键信息总结
3. 对研究问题的新理解
4. 下一步研究建议

报告应该简洁明了，重点突出。
"""
        
        try:
            response = self.llm.invoke([HumanMessage(content=report_prompt)])
            report = response.content
            
            state["round_reports"].append(f"轮次{current_round}报告: {report}")
            
            # 标记当前任务为已完成
            if current_task and current_task.get("task_id") not in completed_tasks:
                completed_tasks.append(current_task["task_id"])
                state["completed_tasks"] = completed_tasks
                
                # 推进到下一个任务
                state["current_task_index"] = current_task_index + 1
                
                print(f"📄 轮次{current_round}报告生成完成，任务{current_task['task_id']}已完成")
            else:
                print(f"📄 轮次{current_round}报告生成完成")
            
        except Exception as e:
            state["error_message"] = f"报告生成失败: {str(e)}"
            state["should_continue"] = False
        
        return state
    
    def _synthesize_answer_node(self, state: ResearchState) -> ResearchState:
        """综合答案节点 - 最终答案生成"""
        question = state["question"]
        all_thoughts = "\n\n".join(state["round_thoughts"])
        all_reports = "\n\n".join(state["round_reports"])
        
        synthesis_prompt = f"""
作为深度研究专家，请基于完整的研究过程生成最终答案：

研究问题: {question}

完整思考过程:
{all_thoughts}

完整研究报告:
{all_reports}

请生成：
1. 对研究问题的完整、准确答案
2. 研究过程的总结
3. 信息来源的可靠性评估
4. 答案的局限性和不确定性

最终答案应该全面、客观、有据可依。
"""
        
        try:
            response = self.llm.invoke([HumanMessage(content=synthesis_prompt)])
            final_answer = response.content
            
            state["final_answer"] = final_answer
            state["research_summary"] = f"完成{state['current_round']}轮研究，生成最终答案"
            state["should_continue"] = False
            
            print(f"✅ 最终答案生成完成")
            
        except Exception as e:
            state["error_message"] = f"答案综合失败: {str(e)}"
            state["should_continue"] = False
        
        return state
    
    def _decide_next_action(self, state: ResearchState) -> str:
        """决定下一步行动"""
        current_task = state.get("current_task")
        
        if not current_task:
            return "end"
        
        method = current_task.get("method", "search")
        
        if method == "search":
            return "search"
        elif method == "visit":
            return "visit"
        elif method == "scholar":
            return "scholar"
        else:
            return "report"
    
    def _decide_continue_research(self, state: ResearchState) -> str:
        """决定是否继续研究"""
        current_round = state["current_round"]
        max_rounds = state["max_rounds"]
        current_task_index = state.get("current_task_index", 0)
        research_plan = state.get("research_plan", [])
        completed_tasks = state.get("completed_tasks", [])
        
        # 检查是否有错误
        if state.get("error_message"):
            print(f"❌ 发现错误，停止研究: {state['error_message']}")
            return "synthesize_answer"
        
        # 检查是否达到最大轮次
        if current_round >= max_rounds:
            print(f"⏰ 达到最大轮次 {max_rounds}，开始综合答案")
            return "synthesize_answer"
        
        # 检查是否所有任务都已完成
        if research_plan and current_task_index >= len(research_plan):
            print(f"✅ 所有 {len(research_plan)} 个任务已完成，开始综合答案")
            return "synthesize_answer"
        
        # 检查是否有足够的信息
        total_results = len(state["search_results"]) + len(state["visit_results"]) + len(state["scholar_results"])
        if total_results >= 10:  # 如果已经收集了足够多的信息
            print(f"📊 已收集足够信息 ({total_results} 条结果)，开始综合答案")
            return "synthesize_answer"
        
        # 继续研究
        print(f"🔄 继续研究 - 轮次 {current_round + 1}/{max_rounds}，任务进度 {current_task_index}/{len(research_plan)}")
        return "think_and_analyze"
    
    def research(self, question: str) -> Dict[str, Any]:
        """执行深度研究"""
        print(f"🚀 开始深度研究: {question}")
        
        # 初始化状态
        initial_state = ResearchState(
            question=question,
            current_round=0,
            max_rounds=self.max_rounds,
            research_plan=[],
            current_task=None,
            current_task_index=0,  # 添加缺失字段
            completed_tasks=[],    # 添加缺失字段
            search_results=[],
            visit_results=[],
            scholar_results=[],
            round_thoughts=[],
            round_reports=[],
            final_answer=None,
            research_summary=None,
            should_continue=True,
            error_message=None
        )
        
        try:
            # 执行工作流
            final_state = self.workflow.invoke(initial_state)
            
            return {
                "success": True,
                "question": question,
                "final_answer": final_state.get("final_answer"),
                "research_summary": final_state.get("research_summary"),
                "total_rounds": final_state.get("current_round", 0),
                "research_plan": final_state.get("research_plan", []),
                "round_thoughts": final_state.get("round_thoughts", []),
                "round_reports": final_state.get("round_reports", []),
                "error_message": final_state.get("error_message")
            }
            
        except Exception as e:
            return {
                "success": False,
                "question": question,
                "error_message": f"研究执行失败: {str(e)}",
                "final_answer": None
            }


# 工厂函数
def create_deep_research_agent(**kwargs) -> DeepResearchAgent:
    """创建Deep Research Agent实例"""
    return DeepResearchAgent(**kwargs)


# 测试代码
if __name__ == "__main__":
    # 创建研究Agent
    agent = create_deep_research_agent(max_rounds=3)
    
    # 执行研究
    result = agent.research("什么是大语言模型的Agent能力？")
    
    print("\n" + "="*50)
    print("研究结果:")
    print("="*50)
    print(f"成功: {result['success']}")
    if result['success']:
        print(f"问题: {result['question']}")
        print(f"总轮次: {result['total_rounds']}")
        print(f"\n最终答案:\n{result['final_answer']}")
    else:
        print(f"错误: {result['error_message']}")