# RAG Expert System

[English](./README_EN.md)

> 基于 LangChain + 阿里百炼 Qwen 系列模型构建的私有文档多轮问答系统。支持多份 PDF 增量入库、带上下文记忆的多轮对话。

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-green.svg)](https://python.langchain.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 功能

- **多文档增量知识库** — 上传多份 PDF，内容累积写入，支持逐条删除
- **多轮对话** — 用代词追问不丢上下文，依赖 `create_history_aware_retriever` 实现查询改写
- **LaTeX 公式渲染** — Prompt 约束模型统一输出 `$...$` / `$$...$$` 格式
- **高精度 PDF 解析** — 使用 `PyMuPDF`，对中文、复杂排版、学术论文兼容性好
- **原生 DashScope Embedding** — 绕开 OpenAI 兼容层的格式 bug，直接调 `text-embedding-v3`

---

## 技术栈

| 层级 | 技术 |
|---|---|
| 前端 | `Streamlit` |
| RAG 框架 | `LangChain` + `langchain-classic` |
| LLM | 阿里百炼 `qwen-plus`（OpenAI 兼容接口） |
| Embedding | 阿里百炼 `text-embedding-v3`（DashScope 原生接口） |
| 向量库 | `ChromaDB`（本地持久化） |
| PDF 解析 | `PyMuPDF` |

---

## 快速启动

### 1. 克隆项目

```bash
git clone <your-repo-url>
cd rag-expert-system
```

### 2. 创建虚拟环境

```bash
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置 API Key

在项目根目录新建 `.env` 文件（已被 `.gitignore` 排除）：

```env
ALIYUN_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
```

前往 [阿里百炼控制台](https://bailian.console.aliyun.com/) 获取 API Key。

### 5. 启动

```bash
streamlit run app.py
```

浏览器访问 `http://localhost:8501`。

---

## 项目结构

```
rag-expert-system/
├── app.py              # Streamlit 前端
├── core.py             # RAG 核心：模型初始化、向量库、问答链
├── requirements.txt
├── .env                # API Key（本地，不提交）
├── .gitignore
└── README.md
```

---

## License

MIT
