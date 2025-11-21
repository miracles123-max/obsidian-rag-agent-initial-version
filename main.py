"""Obsidian RAG Agent - CLI 入口"""

import os
import sys
import argparse
from pathlib import Path

from src.rag_bot import ObsidianRAGBot
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


def print_welcome():
    """打印欢迎信息"""
    print("=" * 60)
    print("  Obsidian RAG Agent - 基于 Obsidian 笔记的私有代理")
    print("=" * 60)
    print("\n提示:")
    print("  - 输入你的问题，按回车键获取回答")
    print("  - 输入 'exit' 或 'quit' 退出")
    print("  - 输入 'clear' 清空对话历史")
    print("  - 输入 'help' 查看帮助信息")
    print("-" * 60)
    print()


def print_help():
    """打印帮助信息"""
    print("\n可用命令:")
    print("  exit / quit  - 退出程序")
    print("  clear        - 清空对话历史")
    print("  help         - 显示此帮助信息")
    print()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="Obsidian RAG Agent - 基于 Obsidian 笔记的私有 RAG 代理"
    )
    parser.add_argument(
        "--vault-path",
        type=str,
        help="Obsidian Vault 路径（用于 ingest 模式）",
        default=None
    )
    parser.add_argument(
        "--chroma-db",
        type=str,
        help="ChromaDB 数据库路径",
        default="chroma_db"
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="运行 ingest 模式（构建知识库）"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="检索返回的文档数量（默认: 4）"
    )
    
    args = parser.parse_args()
    
    # 如果是 ingest 模式
    if args.ingest:
        if not args.vault_path:
            # 尝试从环境变量获取
            vault_path = os.getenv("OBSIDIAN_VAULT_PATH")
            if not vault_path:
                print("错误: 请通过 --vault-path 参数或 OBSIDIAN_VAULT_PATH 环境变量指定 Obsidian Vault 路径")
                sys.exit(1)
        else:
            vault_path = args.vault_path
        
        print(f"开始构建知识库，Vault 路径: {vault_path}")
        from src.ingest import process_documents
        process_documents(vault_path, args.chroma_db)
        print("\n知识库构建完成！现在可以运行 python main.py 启动对话模式。")
        return
    
    # 对话模式
    print_welcome()
    
    # 初始化 RAG Bot
    try:
        print("正在初始化 RAG Bot...")
        bot = ObsidianRAGBot(
            chroma_db_path=args.chroma_db,
            top_k=args.top_k
        )
        print("初始化完成！\n")
    except Exception as e:
        print(f"初始化失败: {e}")
        print("\n请确保:")
        print("1. 已设置 MOONSHOT_API_KEY 和 DASHSCOPE_API_KEY 环境变量")
        print("2. 已运行 'python main.py --ingest --vault-path <path>' 构建知识库")
        sys.exit(1)
    
    # 交互式对话循环
    while True:
        try:
            # 获取用户输入
            user_input = input("你: ").strip()
            
            if not user_input:
                continue
            
            # 处理特殊命令
            if user_input.lower() in ["exit", "quit"]:
                print("\n再见！")
                break
            
            if user_input.lower() == "clear":
                bot.reset_memory()
                continue
            
            if user_input.lower() == "help":
                print_help()
                continue
            
            # 查询 RAG 系统
            print("\n思考中...")
            answer, sources = bot.query(user_input)
            
            # 显示回答
            print(f"\n代理: {answer}")
            
            # 显示来源（可选）
            if sources:
                print(f"\n参考来源 ({len(sources)} 个文档):")
                for i, doc in enumerate(sources[:3], 1):  # 只显示前3个
                    source = doc.metadata.get("source", "未知")
                    file_name = doc.metadata.get("file_name", Path(source).name if source else "未知")
                    print(f"  {i}. {file_name}")
            
            print()  # 空行分隔
            
        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n发生错误: {e}\n")
            continue


if __name__ == "__main__":
    main()
