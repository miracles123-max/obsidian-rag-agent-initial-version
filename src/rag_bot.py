"""RAG 核心类 - 实现检索增强生成和多轮对话"""

import os
from typing import List, Tuple

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


class ObsidianRAGBot:
    """基于 Obsidian 笔记的 RAG 代理"""
    
    def __init__(
        self,
        chroma_db_path: str = "chroma_db",
        collection_name: str = "obsidian_docs",
        top_k: int = 4
    ):
        """
        初始化 RAG Bot
        
        Args:
            chroma_db_path: ChromaDB 数据库路径
            collection_name: 集合名称
            top_k: 检索返回的文档数量
        """
        self.chroma_db_path = chroma_db_path
        self.collection_name = collection_name
        self.top_k = top_k
        
        # 初始化组件
        self._init_embeddings()
        self._init_vectorstore()
        self._init_llm()
        self._init_memory()
        self._init_chain()
    
    def _init_embeddings(self):
        """初始化 Embedding 模型"""
        dashscope_api_key = os.getenv("DASHSCOPE_API_KEY")
        if not dashscope_api_key:
            raise ValueError("未设置 DASHSCOPE_API_KEY 环境变量")
        
        self.embeddings = DashScopeEmbeddings(
            model="text-embedding-v3",
            dashscope_api_key=dashscope_api_key
        )
    
    def _init_vectorstore(self):
        """初始化向量数据库"""
        self.vectorstore = Chroma(
            persist_directory=self.chroma_db_path,
            embedding_function=self.embeddings,
            collection_name=self.collection_name
        )
        
        # 检查向量数据库是否为空
        try:
            count = self.vectorstore._collection.count()
            if count == 0:
                print("警告: 向量数据库为空，请先运行 ingest.py 构建知识库")
        except:
            print("警告: 无法访问向量数据库，请先运行 ingest.py 构建知识库")
    
    def _init_llm(self):
        """初始化 LLM (Moonshot AI)"""
        moonshot_api_key = os.getenv("MOONSHOT_API_KEY")
        if not moonshot_api_key:
            raise ValueError("未设置 MOONSHOT_API_KEY 环境变量")
        
        # Moonshot AI 使用 OpenAI 兼容的 API
        self.llm = ChatOpenAI(
            model="moonshot-v1-8k",
            api_key=moonshot_api_key,
            base_url="https://api.moonshot.cn/v1",
            temperature=0.7,
            max_tokens=2000
        )
    
    def _init_memory(self):
        """初始化对话记忆"""
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
    
    def _init_chain(self):
        """初始化 RAG 链"""
        # 构建中文优化的提示模板
        template = """基于以下上下文信息回答用户的问题。如果你不知道答案，就说不知道，不要编造答案。

上下文信息：
{context}

对话历史：
{chat_history}

用户问题：{question}

请用中文回答，回答要准确、简洁、有帮助："""
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "chat_history", "question"]
        )
        
        # 创建检索器
        retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": self.top_k}
        )
        
        # 创建对话检索链
        self.chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            memory=self.memory,
            combine_docs_chain_kwargs={"prompt": prompt},
            return_source_documents=True,
            verbose=False
        )
    
    def query(self, question: str) -> Tuple[str, List]:
        """
        查询 RAG 系统
        
        Args:
            question: 用户问题
        
        Returns:
            (答案, 源文档列表)
        """
        try:
            result = self.chain.invoke({"question": question})
            answer = result.get("answer", "抱歉，我无法回答这个问题。")
            source_documents = result.get("source_documents", [])
            
            return answer, source_documents
        except Exception as e:
            error_msg = f"查询过程中发生错误: {e}"
            print(error_msg)
            return error_msg, []
    
    def reset_memory(self):
        """重置对话记忆"""
        self.memory.clear()
        print("对话历史已清空")
    
    def get_chat_history(self) -> List[Tuple[str, str]]:
        """获取对话历史"""
        messages = self.memory.chat_memory.messages
        history = []
        
        for i in range(0, len(messages), 2):
            if i + 1 < len(messages):
                human_msg = messages[i].content if hasattr(messages[i], 'content') else str(messages[i])
                ai_msg = messages[i + 1].content if hasattr(messages[i + 1], 'content') else str(messages[i + 1])
                history.append((human_msg, ai_msg))
        
        return history

