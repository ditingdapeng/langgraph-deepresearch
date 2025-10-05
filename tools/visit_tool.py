"""
网页访问工具实现 - 基于通义DeepResearch的Visit功能
集成Jina API进行网页内容提取和智能摘要
"""

import os
import json
import requests
import time
from typing import List, Union, Dict, Optional
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from urllib.parse import urlparse
import tiktoken


class VisitInput(BaseModel):
    """访问工具输入模型"""
    urls: Union[str, List[str]] = Field(description="要访问的URL，可以是单个URL或URL列表")
    goal: str = Field(description="访问网页的具体目标和信息需求")


class VisitTool(BaseTool):
    """网页访问工具 - 基于Jina API"""
    
    name: str = "visit"
    description: str = """网页访问工具，提取和分析网页内容。
    输入：URL列表和分析目标
    输出：每个网页的结构化分析结果
    """
    args_schema: type = VisitInput
    
    def __init__(self):
        super().__init__()
        # 使用object.__setattr__来设置属性，避免Pydantic限制
        object.__setattr__(self, 'jina_api_keys', os.getenv('JINA_API_KEY', '').split(','))
        object.__setattr__(self, 'openai_api_key', os.getenv('OPENAI_API_KEY'))
        object.__setattr__(self, 'openai_base_url', os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1'))
        
        if not getattr(self, 'jina_api_keys') or not getattr(self, 'jina_api_keys')[0]:
            raise ValueError("请设置JINA_API_KEY环境变量")
        
        # 初始化LLM用于内容提取
        if getattr(self, 'openai_api_key'):
            object.__setattr__(self, 'llm', ChatOpenAI(
                api_key=getattr(self, 'openai_api_key'),
                base_url=getattr(self, 'openai_base_url'),
                model="gpt-3.5-turbo",
                temperature=0.1
            ))
        else:
            object.__setattr__(self, 'llm', None)
    
    def _truncate_to_tokens(self, text: str, max_tokens: int = 95000) -> str:
        """截断文本到指定token数量"""
        try:
            encoding = tiktoken.get_encoding("cl100k_base")
            tokens = encoding.encode(text)
            
            if len(tokens) <= max_tokens:
                return text
            
            truncated_tokens = tokens[:max_tokens]
            return encoding.decode(truncated_tokens)
        except Exception:
            # 如果tiktoken失败，使用字符数估算
            estimated_chars = max_tokens * 3  # 粗略估算
            return text[:estimated_chars] if len(text) > estimated_chars else text
    
    def _extract_domain(self, url: str) -> str:
        """提取URL的域名"""
        try:
            return urlparse(url).netloc
        except:
            return "unknown"
    
    def _fetch_webpage_content(self, url: str) -> Dict:
        """使用Jina API获取网页内容"""
        jina_url = f"https://r.jina.ai/{url}"
        
        # 轮询使用不同的API key
        for api_key in getattr(self, 'jina_api_keys'):
            if not api_key.strip():
                continue
                
            headers = {
                'Authorization': f'Bearer {api_key.strip()}',
                'X-Return-Format': 'text'
            }
            
            try:
                response = requests.get(jina_url, headers=headers, timeout=30)
                
                if response.status_code == 200:
                    content = response.text
                    # 截断过长的内容
                    content = self._truncate_to_tokens(content, 150000)
                    
                    return {
                        "success": True,
                        "content": content,
                        "url": url,
                        "domain": self._extract_domain(url)
                    }
                else:
                    continue
                    
            except Exception as e:
                continue
        
        return {
            "success": False,
            "error": f"无法访问网页: {url}",
            "url": url,
            "domain": self._extract_domain(url)
        }
    
    def _extract_relevant_content(self, webpage_content: str, goal: str, url: str) -> Dict:
        """使用LLM提取相关内容"""
        if not getattr(self, 'llm'):
            # 如果没有LLM，返回截断的原始内容
            return {
                "rational": f"访问了网页 {url}",
                "evidence": webpage_content[:2000] + "..." if len(webpage_content) > 2000 else webpage_content,
                "summary": f"从 {url} 获取的内容摘要"
            }
        
        extraction_prompt = f"""
请处理以下网页内容并根据用户目标提取相关信息：

## 网页内容
{webpage_content}

## 用户目标
{goal}

## 任务要求
1. **理性分析 (rational)**: 定位网页中与用户目标直接相关的具体部分/数据
2. **证据提取 (evidence)**: 识别并提取最相关的信息，不要遗漏重要信息，输出完整的原始上下文，可以超过三段
3. **摘要总结 (summary)**: 组织成简洁的段落，逻辑清晰，判断信息对目标的贡献度

请以JSON格式输出，包含 "rational", "evidence", "summary" 三个字段。
"""
        
        try:
            response = getattr(self, 'llm').invoke([{"role": "user", "content": extraction_prompt}])
            content = response.content
            
            # 尝试解析JSON
            try:
                result = json.loads(content)
                if all(key in result for key in ["rational", "evidence", "summary"]):
                    return result
            except:
                pass
            
            # 如果JSON解析失败，手动提取
            return {
                "rational": f"分析了网页 {url} 的内容",
                "evidence": content[:1500] + "..." if len(content) > 1500 else content,
                "summary": f"基于目标 '{goal}' 从网页提取的相关信息"
            }
            
        except Exception as e:
            return {
                "rational": f"处理网页 {url} 时出现错误",
                "evidence": f"错误信息: {str(e)}",
                "summary": "内容提取失败"
            }
    
    def _visit_single_url(self, url: str, goal: str) -> Dict:
        """访问单个URL"""
        # 获取网页内容
        fetch_result = self._fetch_webpage_content(url)
        
        if not fetch_result["success"]:
            return {
                "url": url,
                "domain": fetch_result["domain"],
                "success": False,
                "error": fetch_result["error"]
            }
        
        # 提取相关内容
        extraction_result = self._extract_relevant_content(
            fetch_result["content"], 
            goal, 
            url
        )
        
        return {
            "url": url,
            "domain": fetch_result["domain"],
            "success": True,
            "rational": extraction_result["rational"],
            "evidence": extraction_result["evidence"],
            "summary": extraction_result["summary"]
        }
    
    def _run(self, urls: Union[str, List[str]], goal: str) -> str:
        """执行网页访问"""
        if isinstance(urls, str):
            urls = [urls]
        
        if not urls:
            return "错误：未提供URL"
        
        results = []
        start_time = time.time()
        
        for url in urls:
            result = self._visit_single_url(url, goal)
            results.append(result)
            
            # 添加延迟避免API限制
            time.sleep(0.5)
        
        # 格式化输出
        output_lines = []
        output_lines.append(f"网页访问完成，共处理 {len(urls)} 个URL")
        output_lines.append(f"访问目标: {goal}")
        output_lines.append(f"总耗时: {time.time() - start_time:.2f}秒\n")
        
        successful_visits = 0
        
        for i, result in enumerate(results, 1):
            output_lines.append(f"=== 网页 {i}: {result['domain']} ===")
            output_lines.append(f"URL: {result['url']}")
            
            if not result["success"]:
                output_lines.append(f"访问失败: {result['error']}\n")
                continue
            
            successful_visits += 1
            output_lines.append(f"访问成功")
            output_lines.append(f"\n理性分析: {result['rational']}")
            output_lines.append(f"\n关键证据:")
            output_lines.append(result['evidence'])
            output_lines.append(f"\n内容摘要:")
            output_lines.append(result['summary'])
            output_lines.append("\n" + "-" * 50 + "\n")
        
        output_lines.append(f"成功访问: {successful_visits}/{len(urls)} 个网页")
        
        return "\n".join(output_lines)
    
    async def _arun(self, urls: Union[str, List[str]], goal: str) -> str:
        """异步执行网页访问"""
        return self._run(urls, goal)


# 工厂函数
def create_visit_tool() -> VisitTool:
    """创建网页访问工具实例"""
    return VisitTool()


# 测试代码
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    
    # 测试网页访问工具
    visit_tool = create_visit_tool()
    
    # 测试单个URL访问
    result = visit_tool._run(
        "https://www.example.com",
        "获取网站的主要功能和特点"
    )
    print("单个URL访问结果:")
    print(result)
    print("\n" + "="*50 + "\n")
    
    # 测试批量URL访问
    urls = [
        "https://www.python.org",
        "https://www.github.com"
    ]
    result = visit_tool._run(urls, "了解这些网站的主要用途和特色")
    print("批量URL访问结果:")
    print(result)