"""知识库构建模块 - 处理 Obsidian Vault 文件并构建向量数据库"""

import os
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Set
from datetime import datetime

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 元数据文件路径
METADATA_FILE = "processed_files.json"

# 需要排除的文件扩展名
EXCLUDED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".bmp",
    ".mp4", ".mp3", ".avi", ".mov", ".wav", ".pdf", ".zip",
    ".rar", ".7z", ".tar", ".gz"
}

# 需要排除的目录
EXCLUDED_DIRS = {".trash", ".git", ".obsidian", "node_modules", "__pycache__"}


def get_file_hash(file_path: str) -> str:
    """计算文件的 SHA256 哈希值"""
    sha256_hash = hashlib.sha256()
    try:
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
    except Exception as e:
        print(f"计算文件哈希失败 {file_path}: {e}")
        return ""


def load_processed_files() -> Dict[str, Dict]:
    """加载已处理文件的元数据"""
    if os.path.exists(METADATA_FILE):
        try:
            with open(METADATA_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"加载元数据文件失败: {e}")
            return {}
    return {}


def save_processed_files(metadata: Dict[str, Dict]):
    """保存已处理文件的元数据"""
    try:
        with open(METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存元数据文件失败: {e}")


def should_process_file(file_path: str, metadata: Dict[str, Dict]) -> bool:
    """判断文件是否需要处理（新增或修改）"""
    file_path_str = str(file_path)
    
    # 检查文件是否存在
    if not os.path.exists(file_path):
        return False
    
    # 获取文件修改时间
    mtime = os.path.getmtime(file_path)
    
    # 如果文件不在元数据中，需要处理
    if file_path_str not in metadata:
        return True
    
    # 如果文件修改时间更新，需要处理
    if metadata[file_path_str].get("mtime", 0) < mtime:
        return True
    
    # 计算当前文件哈希
    current_hash = get_file_hash(file_path)
    if not current_hash:
        return False
    
    # 如果哈希值不同，说明文件内容已修改
    if metadata[file_path_str].get("hash") != current_hash:
        return True
    
    return False


def collect_markdown_files(vault_path: str) -> List[Path]:
    """收集所有需要处理的 Markdown 文件"""
    vault = Path(vault_path)
    if not vault.exists():
        raise ValueError(f"Obsidian Vault 路径不存在: {vault_path}")
    
    markdown_files = []
    
    for root, dirs, files in os.walk(vault):
        # 排除不需要的目录
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]
        
        root_path = Path(root)
        
        for file in files:
            file_path = root_path / file
            
            # 跳过非 Markdown 文件
            if file_path.suffix.lower() not in {".md", ".markdown"}:
                continue
            
            # 跳过排除的扩展名
            if file_path.suffix.lower() in EXCLUDED_EXTENSIONS:
                continue
            
            markdown_files.append(file_path)
    
    return markdown_files


def process_documents(
    vault_path: str,
    chroma_db_path: str = "chroma_db",
    collection_name: str = "obsidian_docs"
):
    """处理 Obsidian Vault 中的文档并构建向量数据库"""
    
    print(f"开始处理 Obsidian Vault: {vault_path}")
    
    # 加载已处理文件的元数据
    metadata = load_processed_files()
    
    # 收集所有 Markdown 文件
    all_files = collect_markdown_files(vault_path)
    print(f"找到 {len(all_files)} 个 Markdown 文件")
    
    # 筛选需要处理的文件
    files_to_process = [
        f for f in all_files 
        if should_process_file(f, metadata)
    ]
    
    if not files_to_process:
        print("没有需要处理的文件，知识库已是最新状态")
        return
    
    print(f"需要处理 {len(files_to_process)} 个文件")
    
    # 初始化 Embedding 模型
    dashscope_api_key = os.getenv("DASHSCOPE_API_KEY")
    if not dashscope_api_key:
        raise ValueError("未设置 DASHSCOPE_API_KEY 环境变量")
    
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v4",
        dashscope_api_key=dashscope_api_key
    )
    
    # 初始化文本分割器（使用 LangChain 默认参数）
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    
    # 加载或创建 ChromaDB
    vectorstore = Chroma(
        persist_directory=chroma_db_path,
        embedding_function=embeddings,
        collection_name=collection_name
    )
    
    # 处理每个文件
    processed_count = 0
    total_chunks = 0
    
    for file_path in files_to_process:
        try:
            print(f"处理文件: {file_path}")
            
            # 加载文档
            loader = TextLoader(str(file_path), encoding="utf-8")
            documents = loader.load()
            
            # 添加文件路径作为元数据
            for doc in documents:
                doc.metadata["source"] = str(file_path)
                doc.metadata["file_name"] = file_path.name
            
            # 分割文档
            chunks = text_splitter.split_documents(documents)
            total_chunks += len(chunks)
            
            # 添加到向量数据库
            # 先删除该文件的旧数据（如果存在）
            file_path_str = str(file_path)
            try:
                # 获取所有文档并过滤
                all_docs = vectorstore.get()
                if all_docs and 'ids' in all_docs:
                    # 查找需要删除的文档 ID
                    ids_to_delete = []
                    if 'metadatas' in all_docs:
                        for i, meta in enumerate(all_docs['metadatas']):
                            if meta and meta.get('source') == file_path_str:
                                ids_to_delete.append(all_docs['ids'][i])
                    
                    if ids_to_delete:
                        vectorstore.delete(ids=ids_to_delete)
            except Exception as e:
                # 如果删除失败，继续添加（可能会产生重复，但不影响功能）
                print(f"  警告: 删除旧数据失败，将继续添加新数据: {e}")
            
            # 添加新数据
            vectorstore.add_documents(chunks)
            
            # 更新元数据
            file_hash = get_file_hash(str(file_path))
            mtime = os.path.getmtime(file_path)
            metadata[file_path_str] = {
                "hash": file_hash,
                "mtime": mtime,
                "processed_at": datetime.now().isoformat(),
                "chunks": len(chunks)
            }
            
            processed_count += 1
            
        except Exception as e:
            print(f"处理文件失败 {file_path}: {e}")
            continue
    
    # 保存元数据
    save_processed_files(metadata)
    
    # 持久化向量数据库
    vectorstore.persist()
    
    print(f"\n处理完成！")
    print(f"- 处理文件数: {processed_count}")
    print(f"- 生成文档块数: {total_chunks}")
    print(f"- 向量数据库路径: {chroma_db_path}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("用法: python -m src.ingest <obsidian_vault_path> [chroma_db_path]")
        sys.exit(1)
    
    vault_path = sys.argv[1]
    chroma_db_path = sys.argv[2] if len(sys.argv) > 2 else "chroma_db"
    
    process_documents(vault_path, chroma_db_path)

