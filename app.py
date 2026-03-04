import streamlit as st
import os
import tempfile
from core import RAGAssistant
from langchain_core.messages import HumanMessage, AIMessage

st.set_page_config(page_title="垂直领域 AI 助手", layout="wide")
st.title("🤖 垂直领域 RAG 实战助手")

# ─────────────────────────── 1. 初始化后端（只在首次启动时创建一次）───────────────────────────
if "rag" not in st.session_state:
    try:
        st.session_state.rag = RAGAssistant()
    except Exception as e:
        st.error(f"⚠️ 初始化失败: {e}\n\n请检查 ALIYUN_API_KEY 是否已配置在 .env 文件。")
        st.stop()

# ─────────────────────────── 2. 初始化会话状态 ───────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# ─────────────────────────── 3. 侧边栏：上传文件 ───────────────────────────
with st.sidebar:
    st.header("📂 文档管理")
    st.info("💡 支持上传多份文档，知识库会自动累积，不会互相覆盖。")

    uploaded_file = st.file_uploader(
        "上传 PDF 文件（增量追加到知识库）",
        type="pdf",
        # 用文件名作为 key：当上传"不同文件"时才触发重载，相同文件名不重复处理
        key="pdf_uploader"
    )

    # ✅ 用 session_state 记录已处理过的文件（dict），防止 Streamlit 重绘时反复触发上传逻辑
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = {}

    if uploaded_file is not None:
        file_id = f"{uploaded_file.name}_{uploaded_file.size}"
        if file_id not in st.session_state.processed_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getbuffer())
                temp_path = tmp.name

            with st.spinner(f"正在解析《{uploaded_file.name}》并追加至知识库..."):
                try:
                    msg = st.session_state.rag.process_document(temp_path)
                    st.success(msg)
                    st.session_state.processed_files[file_id] = {"name": uploaded_file.name}
                except Exception as e:
                    st.error(f"处理文档出错: {e}")
                finally:
                    try:
                        os.remove(temp_path)
                    except Exception:
                        pass

    # 已上传文件列表 + 逐个删除
    if st.session_state.processed_files:
        st.markdown("---")
        st.markdown("**已载入文档：**")
        to_delete = None
        for file_id, info in list(st.session_state.processed_files.items()):
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"📄 {info['name']}")
            if col2.button("🗑", key=f"del_{file_id}", help=f"删除《{info['name']}》"):
                to_delete = file_id

        if to_delete is not None:
            info = st.session_state.processed_files[to_delete]
            try:
                # 按文件标识检索并删除该文档的所有 chunks
                db = st.session_state.rag.vector_db
                if db:
                    results = db.get(where={"source_file": to_delete})
                    ids_to_remove = results["ids"]
                    if ids_to_remove:
                        db.delete(ids=ids_to_remove)
                del st.session_state.processed_files[to_delete]
                st.success(f"已删除《{info['name']}》的知识块。")
                st.rerun()
            except Exception as e:
                st.error(f"删除失败: {e}")

    # 清空知识库的按钮
    st.markdown("---")
    if st.button("🗑️ 清空全部知识库", use_container_width=True):
        import shutil
        persist_dir = "./chroma_db"
        if os.path.exists(persist_dir):
            shutil.rmtree(persist_dir)
        st.session_state.rag.vector_db = None
        st.session_state.processed_files = {}
        st.session_state.messages = []
        st.success("知识库与对话已全部清空！")
        st.rerun()


# ─────────────────────────── 4. 聊天界面 ───────────────────────────
# 展示历史消息
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 构建发送给 LangChain 的历史对象
chat_history_for_chain = []
for msg in st.session_state.messages:
    if msg["role"] == "user":
        chat_history_for_chain.append(HumanMessage(content=msg["content"]))
    else:
        chat_history_for_chain.append(AIMessage(content=msg["content"]))

# 用户输入
if prompt := st.chat_input("请输入问题..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        chain = st.session_state.rag.get_answer_chain()
        if chain is None:
            st.warning("⚠️ 请先在左侧上传 PDF 文档作为知识库，然后再提问。")
        else:
            placeholder = st.empty()
            full_response = ""
            try:
                for chunk in chain.stream({"input": prompt, "chat_history": chat_history_for_chain}):
                    if "answer" in chunk:
                        full_response += chunk["answer"]
                        placeholder.markdown(full_response + "▌")
                placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            except Exception as e:
                placeholder.error(f"😿 生成回答时出现异常: {e}")