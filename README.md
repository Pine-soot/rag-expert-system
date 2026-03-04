# RAG Expert System

> 基于 LangChain + 阿里百炼 Qwen 系列大模型构建的**私有文档多轮问答助手**。支持多份 PDF 知识库增量载入、带上下文记忆的多轮对话，具备完善的异常处理机制。

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-green.svg)](https://python.langchain.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## ✨ 功能特性

- **多文档增量知识库** — 上传多份 PDF，知识库自动累积，支持逐个删除
- **多轮上下文对话** — 基于 `create_history_aware_retriever` 实现"追问"记忆，用代词提问不丢失语境
- **数学公式正确渲染** — 系统 Prompt 约束大模型统一输出 `$...$` / `$$...$$` LaTeX 格式
- **高精度 PDF 解析** — 使用 `PyMuPDF` C++ 内核，对复杂排版、中文、学术论文抗乱码能力强
- **原生百炼 Embedding** — 使用 `text-embedding-v3` 原生接口，规避 OpenAI 兼容层的格式 BUG
- **容错设计** — API 失败、空文档、纯图片 PDF 均有友好提示，不崩溃

---

## 🏗️ 技术栈

| 层级 | 技术 |
|---|---|
| 前端 UI | `Streamlit` |
| RAG 框架 | `LangChain` + `langchain-classic` |
| 大模型 (LLM) | 阿里百炼 `qwen-plus`（OpenAI 兼容接口） |
| 向量模型 | 阿里百炼 `text-embedding-v3`（原生 DashScope 接口） |
| 向量数据库 | `ChromaDB`（本地持久化） |
| PDF 解析 | `PyMuPDF` |

---

## 🚀 快速启动

### 1. 克隆项目

```bash
git clone <your-repo-url>
cd rag-expert-system
```

### 2. 创建并激活虚拟环境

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

### 4. 配置 API 密钥

在项目根目录创建 `.env` 文件（**此文件已被 `.gitignore` 排除，请勿手动提交**）：

```env
ALIYUN_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
```

前往 [阿里百炼控制台](https://bailian.console.aliyun.com/) 创建 API Key。

### 5. 启动应用

```bash
streamlit run app.py
```

浏览器访问 `http://localhost:8501` 即可使用。

---

## 📁 项目结构

```
rag-expert-system/
├── app.py              # Streamlit 前端主程序
├── core.py             # RAG 核心引擎（模型、向量库、问答链）
├── requirements.txt    # Python 依赖清单
├── .env                # API 密钥（本地，不提交）
├── .gitignore
└── README.md
```

---

## 🙈 .gitignore 建议

```gitignore
# 环境变量（含密钥，绝对不提交）
.env

# 虚拟环境
venv/
.venv/

# 向量数据库（本地生成，无需提交）
chroma_db/

# Python 缓存
__pycache__/
*.py[cod]

# 临时文件
*.pdf
```

---

## 📜 License

MIT
