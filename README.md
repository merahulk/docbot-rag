# 🤖 DocBot — RAG-based PDF Q&A Chatbot

A beginner-friendly RAG (Retrieval-Augmented Generation) project built with LangChain and HuggingFace. Upload any PDF and ask questions about it in natural language.

## 🏗️ Architecture

```
PDF File
   ↓
PyPDFLoader         ← Loads the PDF pages
   ↓
RecursiveCharacterTextSplitter  ← Splits into small chunks
   ↓
HuggingFace Embeddings          ← Converts chunks to vectors
(all-MiniLM-L6-v2)
   ↓
FAISS Vector Store              ← Stores & retrieves relevant chunks
   ↓
RetrievalQA Chain (LangChain)   ← Finds top-3 relevant chunks
   ↓
Flan-T5 LLM (HuggingFace)      ← Generates the final answer
   ↓
Streamlit UI                    ← Displays answer to user
```

## 🚀 How to Run

### 1. Clone / download this project

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

### 4. Open in browser
Go to `http://localhost:8501`

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| LangChain | RAG pipeline orchestration |
| HuggingFace Transformers | Free LLM (flan-t5-base) |
| Sentence Transformers | PDF chunk embeddings |
| FAISS | Vector similarity search |
| Streamlit | Web UI |
| PyPDF | PDF loading |

## 💡 What is RAG?
RAG (Retrieval-Augmented Generation) means instead of asking an LLM to answer from memory, we:
1. **Retrieve** relevant pieces from our document
2. **Give** those pieces to the LLM as context
3. **Generate** an answer based only on that context

This makes answers accurate and grounded in your actual document.

## 🔮 Future Improvements
- Support multiple PDFs at once
- Add chat memory (multi-turn conversation)
- Use a more powerful LLM (GPT-4, Mistral)
- Deploy on Hugging Face Spaces
