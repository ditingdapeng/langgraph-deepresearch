"""
Deep Research Agent 工具包
基于通义DeepResearch设计思想，使用LangGraph实现的工具集合
"""

from .search_tool import SearchTool, create_search_tool
from .visit_tool import VisitTool, create_visit_tool
from .scholar_tool import ScholarTool, create_scholar_tool

__all__ = [
    'SearchTool',
    'VisitTool', 
    'ScholarTool',
    'create_search_tool',
    'create_visit_tool',
    'create_scholar_tool'
]


def create_all_tools():
    """创建所有工具实例"""
    return {
        'search': create_search_tool(),
        'visit': create_visit_tool(),
        'google_scholar': create_scholar_tool()
    }