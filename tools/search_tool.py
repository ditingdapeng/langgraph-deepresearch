"""
搜索工具实现 - 基于通义DeepResearch的搜索功能
集成Serper API进行真实的网络搜索
"""

import json
import os
import http.client
from typing import List, Dict, Optional
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field


class SearchInput(BaseModel):
    """搜索工具输入模型"""
    queries: List[str] = Field(description="搜索查询列表，支持批量搜索")
    location: str = Field(default="China", description="搜索地理位置")
    language: str = Field(default="zh-cn", description="搜索语言")


class SearchTool(BaseTool):
    """网络搜索工具 - 基于Serper API"""
    
    name: str = "search"
    description: str = """执行网络搜索，获取相关信息。
    支持批量搜索查询，返回每个查询的前10个结果。
    自动检测中文查询并调整搜索参数。"""
    args_schema: type = SearchInput
    
    def __init__(self):
        super().__init__()
        # 使用object.__setattr__来设置属性，避免Pydantic限制
        object.__setattr__(self, 'serper_key', os.getenv('SERPER_API_KEY'))
        if not getattr(self, 'serper_key'):
            raise ValueError("请设置SERPER_API_KEY环境变量")
    
    def _contains_chinese(self, text: str) -> bool:
        """检测文本是否包含中文字符"""
        return any('\u4E00' <= char <= '\u9FFF' for char in text)
    
    def _search_single_query(self, query: str, location: str = "China", language: str = "zh-cn") -> Dict:
        """执行单个搜索查询"""
        conn = http.client.HTTPSConnection("google.serper.dev")
        
        # 根据查询语言调整参数
        if self._contains_chinese(query):
            payload = json.dumps({
                "q": query,
                "location": "China",
                "gl": "cn",
                "hl": "zh-cn",
                "num": 10
            })
        else:
            payload = json.dumps({
                "q": query,
                "location": "United States",
                "gl": "us", 
                "hl": "en",
                "num": 10
            })
        
        headers = {
            'X-API-KEY': getattr(self, 'serper_key'),
            'Content-Type': 'application/json'
        }
        
        # 重试机制
        for attempt in range(3):
            try:
                conn.request("POST", "/search", payload, headers)
                res = conn.getresponse()
                data = res.read()
                results = json.loads(data.decode("utf-8"))
                
                if "organic" not in results:
                    return {
                        "query": query,
                        "error": f"未找到相关结果: '{query}'"
                    }
                
                # 格式化搜索结果
                formatted_results = []
                for item in results.get("organic", [])[:10]:
                    formatted_results.append({
                        "title": item.get("title", ""),
                        "link": item.get("link", ""),
                        "snippet": item.get("snippet", ""),
                        "position": item.get("position", 0)
                    })
                
                return {
                    "query": query,
                    "results": formatted_results,
                    "total_results": len(formatted_results)
                }
                
            except Exception as e:
                if attempt == 2:  # 最后一次尝试
                    return {
                        "query": query,
                        "error": f"搜索失败: {str(e)}"
                    }
                continue
        
        conn.close()
    
    def _run(self, queries: List[str], location: str = "China", language: str = "zh-cn") -> str:
        """执行搜索工具"""
        if not queries:
            return "错误：未提供搜索查询"
        
        all_results = []
        
        for query in queries:
            result = self._search_single_query(query, location, language)
            all_results.append(result)
        
        # 格式化输出结果
        output_lines = []
        output_lines.append(f"搜索完成，共处理 {len(queries)} 个查询：\n")
        
        for i, result in enumerate(all_results, 1):
            query = result["query"]
            output_lines.append(f"=== 查询 {i}: {query} ===")
            
            if "error" in result:
                output_lines.append(f"错误: {result['error']}\n")
                continue
            
            results = result.get("results", [])
            output_lines.append(f"找到 {len(results)} 个结果：\n")
            
            for j, item in enumerate(results[:5], 1):  # 只显示前5个结果
                output_lines.append(f"{j}. {item['title']}")
                output_lines.append(f"   链接: {item['link']}")
                output_lines.append(f"   摘要: {item['snippet']}")
                output_lines.append("")
            
            if len(results) > 5:
                output_lines.append(f"... 还有 {len(results) - 5} 个结果\n")
        
        return "\n".join(output_lines)
    
    async def _arun(self, queries: List[str], location: str = "China", language: str = "zh-cn") -> str:
        """异步执行搜索"""
        return self._run(queries, location, language)


# 工厂函数
def create_search_tool() -> SearchTool:
    """创建搜索工具实例"""
    return SearchTool()


# 测试代码
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    
    # 测试搜索工具
    search_tool = create_search_tool()
    
    # 测试中文搜索
    result = search_tool._run(["人工智能最新发展", "机器学习应用"])
    print("中文搜索结果:")
    print(result)
    print("\n" + "="*50 + "\n")
    
    # 测试英文搜索
    result = search_tool._run(["artificial intelligence trends", "machine learning applications"])
    print("英文搜索结果:")
    print(result)