# Obsidian RAG Agent
##只是最初始的版本，没有考虑到obsidian的link feature，会在后面增加，initial version

基于 Obsidian 笔记的检索增强生成（RAG）代理系统，使用 LangChain、ChromaDB 和 Moonshot AI 构建。

## 功能特性

- 📚 **自动索引**: 自动处理 Obsidian Vault 中的 Markdown 文件
- 🔍 **智能检索**: 基于向量相似度的文档检索
- 💬 **多轮对话**: 支持上下文感知的对话记忆
- ⚡ **增量更新**: 只处理新增或修改的文件，提高效率
- 🎯 **中文优化**: 针对中文内容优化的提示和检索策略

## 技术栈

- **LangChain**: 用于构建 RAG 应用
- **ChromaDB**: 向量数据库
- **DashScope**: 文本嵌入模型（text-embedding-v4）
- **Moonshot AI**: 大语言模型（moonshot-v1-8k）
- **Python 3.13+**: 运行环境

## 安装

### 1. 克隆仓库

```bash
git clone <your-repo-url>
cd obsedian_rag_agent
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

或使用 uv:

```bash
uv pip install -r requirements.txt
```

### 3. 配置环境变量

复制 `.env.example` 为 `.env` 并填入你的 API Key:

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入以下信息:

- `DASHSCOPE_API_KEY`: DashScope API Key（获取地址: https://dashscope.console.aliyun.com/）
- `MOONSHOT_API_KEY`: Moonshot AI API Key（获取地址: https://platform.moonshot.cn/）
- `OBSIDIAN_VAULT_PATH`: Obsidian Vault 路径（可选）

## 使用方法

### 1. 构建知识库

首先需要处理你的 Obsidian Vault 并构建向量数据库:

```bash
python main.py --ingest --vault-path /path/to/your/obsidian/vault
```

或者使用环境变量中配置的路径:

```bash
python main.py --ingest
```

### 2. 启动对话模式

构建完知识库后，启动对话模式:

```bash
python main.py
```

### 3. 交互命令

在对话模式下，可以使用以下命令:

- 直接输入问题: 获取基于知识库的回答
- `clear`: 清空对话历史
- `help`: 显示帮助信息
- `exit` 或 `quit`: 退出程序

## 命令行参数

```bash
python main.py [选项]

选项:
  --vault-path PATH    Obsidian Vault 路径（用于 ingest 模式）
  --chroma-db PATH     ChromaDB 数据库路径（默认: chroma_db）
  --ingest             运行 ingest 模式（构建知识库）
  --top-k N            检索返回的文档数量（默认: 4）
```

## 项目结构

```
obsedian_rag_agent/
├── main.py              # CLI 入口
├── src/
│   ├── ingest.py        # 知识库构建模块
│   └── rag_bot.py       # RAG 核心类
├── chroma_db/           # ChromaDB 数据库（自动生成）
├── processed_files.json # 已处理文件元数据（自动生成）
├── .env                 # 环境变量（不提交到 Git）
├── .env.example         # 环境变量模板
├── requirements.txt     # Python 依赖
└── README.md           # 项目文档
```



## 注意事项

- ⚠️ **不要将 `.env` 文件提交到 Git**，它包含敏感的 API Key
- 🔒 `.env` 文件已添加到 `.gitignore`，确保不会意外提交
- 📁 `chroma_db/` 目录包含向量数据库，建议添加到 `.gitignore`（已添加）
- 🔄 修改 Obsidian 笔记后，需要重新运行 `--ingest` 来更新知识库

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！

