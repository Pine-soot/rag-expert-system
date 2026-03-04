import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

class RAGAssistant:
    def __init__(self):
        # 0. 强校验环境变量
        api_key = os.getenv("ALIYUN_API_KEY")
        if not api_key:
            raise ValueError("未找到 ALIYUN_API_KEY，请检查 .env 文件。")

        # 1. 初始化 阿里百炼的大模型 (调用 OpenAI 兼容接口)
        self.llm = ChatOpenAI(
            model="qwen-plus",
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=0.2,
            streaming=True
        )

        # 2. 初始化 阿里百炼的通用文本向量模型 (使用原生 DashScope 接口，避免 OpenAI 兼容层的 BUG)
        self.embeddings = DashScopeEmbeddings(
            model="text-embedding-v3",
            dashscope_api_key=api_key,
        )

        self.persist_directory = "./chroma_db"
        self.vector_db = None

        # 尝试热启动加载已有本地库
        if os.path.exists(self.persist_directory):
            try:
                self.vector_db = Chroma(
                    persist_directory=self.persist_directory,
                    embedding_function=self.embeddings
                )
                print("成功加载本地向量库。")
            except Exception as e:
                print(f"本地向量库加载失败: {e}")

    def process_document(self, file_path: str):
        """阶段一：PDF 加载与清洗向量化（增量追加，不覆盖）"""
        loader = PyMuPDFLoader(file_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        split_docs = splitter.split_documents(docs)

        # ✅ 过滤空文本块（防止全图页导致 Chroma upsert 崩溃）
        split_docs = [doc for doc in split_docs if len(doc.page_content.strip()) > 10]

        if not split_docs:
            return "⚠️ 该文档未能提取到有效文本（可能是纯图片 PDF），请尝试其他文档。"

        # ✅ 增量追加：不再清空旧库，直接追加新文档
        if self.vector_db is None:
            # 首次建库
            self.vector_db = Chroma.from_documents(
                documents=split_docs,
                embedding=self.embeddings,
                persist_directory=self.persist_directory
            )
        else:
            # 追加新文档到现有库
            self.vector_db.add_documents(split_docs)

        return f"✅ 文档解析完成，共写入 {len(split_docs)} 个知识块！"

    def get_answer_chain(self):
        """阶段二：构建带记忆的问答链"""
        if not self.vector_db:
            return None

        retriever = self.vector_db.as_retriever(search_kwargs={"k": 5})

        # 1. 历史感知检索 Prompt：根据对话历史重写用户查询，以便能去向量库里精准搜到内容
        contextualize_q_system_prompt = (
            "给定聊天历史记录和最新的用户问题（该问题可能引用了历史记录中的上下文），"
            "请生成一个可以无需聊天历史记录即可独立理解的检索查询。"
            "只做重写，不要回答，如无需修改则原样返回。"
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        history_aware_retriever = create_history_aware_retriever(
            self.llm, retriever, contextualize_q_prompt
        )

        # 2. 问答 Prompt：要求大模型输出规范的 LaTeX 公式格式
        system_prompt = (
            "你是一个基于垂直领域文档的 AI 助手。"
            "请根据以下提供的【背景资料】直接回答用户问题。如果资料中无法找到答案，请如实说明。\n\n"
            "【格式要求】：\n"
            "- 如需输出数学公式或变量，行内公式请用 $...$，独立公式块请用 $$...$$。\n"
            "- 禁止使用 [ \\text{...} ] 或 \\[ ... \\] 等旧式格式。\n\n"
            "【背景资料】：\n"
            "{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])

        question_answer_chain = create_stuff_documents_chain(self.llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        return rag_chain