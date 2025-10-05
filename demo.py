#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepResearch 电动汽车发展趋势研究演示

本演示展示如何使用 DeepResearch 框架进行深度研究，
以"分析2025年全球电动汽车发展趋势，包括市场规模、技术突破、政策影响和未来预测"为例。

"""

import os
import sys
from pathlib import Path
from typing import Dict, Any

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
from langgraph_deep_research_agent import DeepResearchAgent

def print_separator(title: str = "", char: str = "=", width: int = 80):
    """打印分隔线"""
    if title:
        title_line = f" {title} "
        padding = (width - len(title_line)) // 2
        line = char * padding + title_line + char * padding
        if len(line) < width:
            line += char
    else:
        line = char * width
    
    print(f"\n{line}\n")


def format_research_result(result: Dict[str, Any]) -> str:
    """格式化研究结果为可读的报告"""
    if not result:
        return "❌ 研究结果为空"
    
    # 提取关键信息
    question = result.get('question', '未知问题')
    final_answer = result.get('final_answer', '')
    research_summary = result.get('research_summary', '')
    
    # 构建格式化报告
    formatted_report = f"""
📊 研究问题
{question}

📈 研究报告
{final_answer}

📋 研究摘要
"""
    
    if research_summary:
        # 如果research_summary是字符串，直接添加
        if isinstance(research_summary, str):
            formatted_report += research_summary + "\n"
        # 如果是字典，按原来的方式处理
        elif isinstance(research_summary, dict):
            for key, value in research_summary.items():
                if isinstance(value, (list, dict)):
                    formatted_report += f"• {key}: {len(value) if isinstance(value, list) else '详见报告'}\n"
                else:
                    formatted_report += f"• {key}: {value}\n"
    
    return formatted_report


def demo_electric_vehicle_research():
    """演示电动汽车发展趋势研究"""
    
    print_separator("DeepResearch 电动汽车发展趋势研究演示", "=")
    
    print("🚗 本演示将展示如何使用 DeepResearch 框架进行电动汽车发展趋势的深度研究")
    print("📋 研究主题：分析2025年全球电动汽车发展趋势，包括市场规模、技术突破、政策影响和未来预测")
    
    # 初始化研究代理
    print("\n🔧 正在初始化 DeepResearch 代理...")
    try:
        agent = DeepResearchAgent()
        print("✅ DeepResearch 代理初始化成功")
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        return
    
    # 定义研究问题
    research_question = """
    分析2025年全球电动汽车发展趋势，包括市场规模、技术突破、政策影响和未来预测。
    
    请提供详实的数据支撑和权威来源引用。
    """
    
    print_separator("开始研究", "-")
    print(f"🔍 研究问题：{research_question.strip()}")
    
    # 执行研究
    print("\n🚀 开始执行深度研究...")
    print("📝 注意：这个过程可能需要几分钟时间，请耐心等待...")
    
    try:
        # 调用研究代理
        result = agent.research(research_question)
        
        print_separator("研究完成", "=")
        
        # 显示研究结果
        if result:
            print("✅ 研究成功完成！")
            formatted_result = format_research_result(result)
            print(formatted_result)
            
            # 保存研究报告
            output_file = project_root / "output" / "electric_vehicle_research_report.md"
            output_file.parent.mkdir(exist_ok=True)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"# 2025年全球电动汽车发展趋势研究报告\n\n")
                f.write(f"**研究问题：** {research_question.strip()}\n\n")
                f.write(f"**生成时间：** {result.get('timestamp', 'Unknown')}\n\n")
                f.write(f"## 研究报告\n\n{result.get('final_answer', '')}\n\n")
                
                if result.get('research_summary'):
                    f.write("## 研究摘要\n\n")
                    research_summary = result['research_summary']
                    if isinstance(research_summary, str):
                        f.write(research_summary + "\n")
                    elif isinstance(research_summary, dict):
                        for key, value in research_summary.items():
                            f.write(f"- **{key}**: {value}\n")
            
            print(f"\n💾 研究报告已保存至: {output_file}")
            
        else:
            print("❌ 研究未能产生有效结果")
            
    except Exception as e:
        print(f"❌ 研究过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


def check_environment():
    """检查运行环境"""
    print_separator("环境检查", "-")
    
    # 检查必要的环境变量
    required_env_vars = [
        "OPENAI_API_KEY",
        "SERPER_API_KEY", 
        "JINA_API_KEY"
    ]
    
    missing_vars = []
    for var in required_env_vars:
        if not os.getenv(var):
            missing_vars.append(var)
        else:
            print(f"✅ {var}: 已设置")
    
    if missing_vars:
        print(f"\n❌ 缺少以下环境变量: {', '.join(missing_vars)}")
        print("\n请在 .env 文件中设置这些变量，或者在运行前导出它们：")
        for var in missing_vars:
            print(f"export {var}=your_api_key_here")
        return False
    
    print("\n✅ 所有必要的环境变量都已设置")
    return True


def main():
    """主函数"""
    print_separator("DeepResearch 电动汽车发展趋势研究演示", "=")
    
    print("🔬 欢迎使用 DeepResearch 框架！")
    print("📚 本演示将展示如何进行电动汽车发展趋势的深度研究")
    
    # 检查环境
    if not check_environment():
        print("\n❌ 环境检查失败，请配置必要的API密钥后重试")
        return
    
    print("\n🎯 即将开始电动汽车发展趋势研究...")
    # input("按 Enter 键继续...")  # 注释掉交互式输入
    
    # 执行电动汽车研究演示
    demo_electric_vehicle_research()
    
    print_separator("演示结束", "=")
    print("🎉 感谢使用 DeepResearch 框架！")
    print("📖 更多信息请参考项目文档和源代码")


if __name__ == "__main__":
    main()