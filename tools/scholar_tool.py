"""
学术搜索工具实现 - 基于通义DeepResearch的Scholar功能
集成Google Scholar API进行学术文献检索
"""

import os
import json
import requests
import time
from typing import List, Dict, Optional
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field


class ScholarInput(BaseModel):
    """学术搜索工具输入模型"""
    queries: List[str] = Field(description="学术搜索查询列表，支持批量搜索")
    max_results: int = Field(default=10, description="每个查询返回的最大结果数")


class ScholarTool(BaseTool):
    """学术搜索工具 - 基于Google Scholar"""
    
    name: str = "scholar"
    description: str = """
    学术搜索工具，检索学术论文和文献。
    输入：学术查询字符串列表
    输出：相关学术论文信息，包含标题、作者、引用数等
    """
    args_schema: type = ScholarInput
    
    def __init__(self):
        super().__init__()
        # 使用object.__setattr__来设置属性，避免Pydantic限制
        object.__setattr__(self, 'serper_api_key', os.getenv('SERPER_API_KEY'))
        
        if not getattr(self, 'serper_api_key'):
            raise ValueError("请设置SERPER_API_KEY环境变量用于学术搜索")
    
    def _search_scholar(self, query: str, max_results: int = 10) -> Dict:
        """执行单个学术搜索查询"""
        url = "https://google.serper.dev/scholar"
        
        payload = {
            "q": query,
            "num": min(max_results, 20),  # Serper API限制
            "hl": "zh-cn" if self._contains_chinese(query) else "en",
            "gl": "cn" if self._contains_chinese(query) else "us"
        }
        
        headers = {
            'X-API-KEY': getattr(self, 'serper_api_key'),
            'Content-Type': 'application/json'
        }
        
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                return {
                    "success": True,
                    "query": query,
                    "results": data.get("organic", []),
                    "total_results": len(data.get("organic", []))
                }
            else:
                return {
                    "success": False,
                    "query": query,
                    "error": f"API请求失败，状态码: {response.status_code}"
                }
                
        except requests.exceptions.Timeout:
            return {
                "success": False,
                "query": query,
                "error": "请求超时"
            }
        except requests.exceptions.ConnectionError:
            return {
                "success": False,
                "query": query,
                "error": "网络连接错误"
            }
        except Exception as e:
            return {
                "success": False,
                "query": query,
                "error": f"搜索失败: {str(e)}"
            }
    
    def _contains_chinese(self, text: str) -> bool:
        """检查文本是否包含中文字符"""
        return any('\u4e00' <= char <= '\u9fff' for char in text)
    
    def _format_scholar_result(self, result: Dict) -> str:
        """格式化单个学术搜索结果"""
        title = result.get("title", "无标题")
        authors = result.get("authors", "未知作者")
        publication = result.get("publication", "未知期刊")
        year = result.get("year", "未知年份")
        cited_by = result.get("citedBy", 0)
        link = result.get("link", "")
        snippet = result.get("snippet", "无摘要")
        
        formatted = f"标题: {title}\n"
        formatted += f"作者: {authors}\n"
        formatted += f"发表: {publication} ({year})\n"
        formatted += f"引用次数: {cited_by}\n"
        if link:
            formatted += f"链接: {link}\n"
        formatted += f"摘要: {snippet}\n"
        
        return formatted
    
    def _run(self, queries: List[str], max_results: int = 10) -> str:
        """执行学术搜索"""
        if not queries:
            return "错误：未提供搜索查询"
        
        all_results = []
        start_time = time.time()
        
        for query in queries:
            result = self._search_scholar(query, max_results)
            all_results.append(result)
            
            # 添加延迟避免API限制
            time.sleep(1)
        
        # 格式化输出
        output_lines = []
        output_lines.append(f"学术搜索完成，共处理 {len(queries)} 个查询")
        output_lines.append(f"总耗时: {time.time() - start_time:.2f}秒\n")
        
        total_papers = 0
        successful_queries = 0
        
        for i, result in enumerate(all_results, 1):
            output_lines.append(f"=== 查询 {i}: {result['query']} ===")
            
            if not result["success"]:
                output_lines.append(f"搜索失败: {result['error']}\n")
                continue
            
            successful_queries += 1
            papers = result["results"]
            total_papers += len(papers)
            
            output_lines.append(f"找到 {len(papers)} 篇相关论文:\n")
            
            for j, paper in enumerate(papers, 1):
                output_lines.append(f"--- 论文 {j} ---")
                output_lines.append(self._format_scholar_result(paper))
                output_lines.append("")
            
            output_lines.append("-" * 50 + "\n")
        
        output_lines.append(f"搜索统计:")
        output_lines.append(f"成功查询: {successful_queries}/{len(queries)}")
        output_lines.append(f"总论文数: {total_papers}")
        
        return "\n".join(output_lines)
    
    async def _arun(self, queries: List[str], max_results: int = 10) -> str:
        """异步执行学术搜索"""
        return self._run(queries, max_results)


# 工厂函数
def create_scholar_tool() -> ScholarTool:
    """创建学术搜索工具实例"""
    return ScholarTool()


# 测试代码
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    
    # 测试学术搜索工具
    scholar_tool = create_scholar_tool()
    
    # 测试学术搜索
    queries = [
        "machine learning deep research",
        "large language model agent"
    ]
    
    result = scholar_tool._run(queries, max_results=5)
    print("学术搜索结果:")
    print(result)