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
        api_key = os.getenv("ALIYUN_API_KEY")
        if not api_key:
            raise ValueError("未找到 ALIYUN_API_KEY，请检查 .env 文件。")

        # 走 OpenAI 兼容接口调用 qwen-plus，temperature 低一点减少废话
        self.llm = ChatOpenAI(
            model="qwen-plus",
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=0.2,
            streaming=True
        )

        # DashScope 原生接口做 embedding；用兼容层会有格式问题，踩过坑
        self.embeddings = DashScopeEmbeddings(
            model="text-embedding-v3",
            dashscope_api_key=api_key,
        )

        self.persist_directory = "./chroma_db"
        self.vector_db = None

        # 目录存在就直接加载，省去重新向量化的时间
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
        """PDF 解析 → 分块 → 写入向量库（追加模式，不覆盖现有内容）"""
        loader = PyMuPDFLoader(file_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        split_docs = splitter.split_documents(docs)

        # 纯图片 PDF 解析出来全是空串，过滤掉，否则 Chroma 写入会报错
        split_docs = [doc for doc in split_docs if len(doc.page_content.strip()) > 10]

        if not split_docs:
            return "⚠️ 该文档未能提取到有效文本（可能是纯图片 PDF），请尝试其他文档。"

        if self.vector_db is None:
            self.vector_db = Chroma.from_documents(
                documents=split_docs,
                embedding=self.embeddings,
                persist_directory=self.persist_directory
            )
        else:
            self.vector_db.add_documents(split_docs)

        return f"✅ 文档解析完成，共写入 {len(split_docs)} 个知识块！"

    def get_answer_chain(self):
        """构建带对话记忆的检索问答链"""
        if not self.vector_db:
            return None

        retriever = self.vector_db.as_retriever(search_kwargs={"k": 5})

        # 第一步：把带代词的追问改写成独立查询，再去向量库检索
        # 否则"它是什么意思"这类问题检索不到任何东西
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

        # 第二步：回答 prompt，强制 LaTeX 格式输出，避免公式渲染乱掉
        system_prompt = (
            "你是一个基于垂直领域文档的问答助手。"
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