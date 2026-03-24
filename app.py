import streamlit as st
import tempfile
import os
from rag_pipeline import load_and_split_pdf, create_vector_store, ask_question

st.set_page_config(page_title="DocBot", page_icon="🤖")
st.title("🤖 DocBot — Ask Your PDF Anything")
st.markdown("Upload a PDF and ask questions using **LangChain + FAISS RAG**.")
st.divider()

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

uploaded_file = st.file_uploader("📄 Upload a PDF file", type=["pdf"])

if uploaded_file and st.session_state.vector_store is None:
    with st.spinner("⏳ Processing PDF..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        chunks = load_and_split_pdf(tmp_path)
        st.session_state.vector_store = create_vector_store(chunks)
        os.unlink(tmp_path)
    st.success("✅ PDF processed! Ask your questions below.")

if st.session_state.vector_store:
    question = st.text_input("💬 Ask a question:", placeholder="e.g. What is this document about?")

    if st.button("Ask", use_container_width=True) and question.strip():
        with st.spinner("🔍 Searching..."):
            answer, sources = ask_question(st.session_state.vector_store, question)
        st.session_state.chat_history.append({
            "question": question,
            "answer": answer,
            "sources": sources
        })

    for chat in reversed(st.session_state.chat_history):
        st.markdown(f"**🙋 You:** {chat['question']}")
        st.markdown(f"**🤖 DocBot:** {chat['answer']}")
        with st.expander("📄 Source Chunks"):
            for i, doc in enumerate(chat["sources"]):
                st.caption(f"Chunk {i+1}: {doc.page_content[:300]}...")
        st.divider()

    if st.button("🔄 Upload new PDF"):
        st.session_state.vector_store = None
        st.session_state.chat_history = []
        st.rerun()
else:
    st.info("👆 Please upload a PDF to get started.")