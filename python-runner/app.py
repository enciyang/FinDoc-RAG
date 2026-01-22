import streamlit as st
from typing import List
import rag_langchain  # 导入你的逻辑文件
from langchain_core.documents import Document

st.set_page_config(page_title="RAG Group Project", page_icon="🤖", layout="wide")

@st.cache_resource(show_spinner=True)
def get_db():
    docs = rag_langchain.load_documents()
    splitter = rag_langchain.RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    db = rag_langchain.build_or_load_vectorstore(chunks)
    return db

# 初始化数据库
if "db" not in st.session_state:
    with st.spinner("Loading documents (TXT, PDF, Image)..."):
        st.session_state.db = get_db()
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("🤖 RAG System Demo (Group Project)")
st.caption("Supports: .txt, .pdf, and images (OCR).")

with st.sidebar:
    st.header("Control Panel")
    # === 关键修改：添加 RAG 开关 ===
    use_rag = st.toggle("Enable RAG (Retrieval)", value=True, help="Switch off to test raw LLM knowledge.")
    
    k = st.slider("Documents to retrieve", 1, 10, 4)
    st.divider()
    st.write(f"Docs path: `{rag_langchain.DOCS_DIR}`")

# 聊天输入
user_q = st.chat_input("Ask a question regarding N26...")

if user_q:
    st.session_state.messages.append({"role": "user", "content": user_q})
    with st.chat_message("user"):
        st.markdown(user_q)

    with st.chat_message("assistant"):
        # === 逻辑分支：根据开关决定是否使用 RAG ===
        if use_rag:
            # 模式 A: 使用 RAG (检索 + 生成)
            with st.spinner("Retrieving & Thinking..."):
                answer, source_docs = rag_langchain.rag_answer(st.session_state.db, user_q, k=k)
            
            st.markdown(answer)
            
            # 显示引用来源 (Citation Requirement)
            if source_docs:
                with st.expander("📚 Retrieved Sources (Citations)"):
                    for i, doc in enumerate(source_docs):
                        src = doc.metadata.get("source", "unknown")
                        page = doc.metadata.get("page", "-")
                        type_ = doc.metadata.get("type", "text")
                        st.markdown(f"**{i+1}. {src}** (Type: {type_}, Page: {page})")
                        st.caption(doc.page_content[:200] + "...")
                        
            # 保存记录
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": source_docs})
            
        else:
            # 模式 B: 纯 LLM (为了演示失败案例)
            with st.spinner("Thinking (No Context)..."):
                # 直接调用 rag_langchain 里的生成器，不给 Context
                gen = rag_langchain.get_local_generator()
                prompt = f"Question: {user_q}\nAnswer:" # 简单的 Zero-shot prompt
                out = gen(prompt, max_new_tokens=200)
                raw_answer = out[0].get("generated_text")
            
            st.markdown(f"**[RAG OFF] Raw LLM Answer:**\n\n{raw_answer}")
            st.warning("⚠️ This answer was generated without external knowledge.")
            st.session_state.messages.append({"role": "assistant", "content": raw_answer})