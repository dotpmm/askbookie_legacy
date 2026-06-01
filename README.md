# AskBookie(legacy)

> AskBookie(legacy) is a lightweight retrieval-augmented generation tool for answering questions based on pre-vectorized PESU slides. It uses ModernBERT embeddings with ChromaDB for retrieval and Gemini/Gemma LLMs to produce concise, argumentative answers, with source refrences!!

## Setup
```bash
uv sync
echo "GEMINI_API_KEY=your_key" > .env
# create a folder names `data` and load ur pdf's
uv run python -m rag.populate_database
uv run python main.py
```

Then visit http://localhost:5000/

## Architecture

- **Chunking Stratergy**: N-1(50%), N , N+1(50%)
- **Embeddings Model**: `Alibaba-NLP/gte-modernbert-base` 
- **Retrieval**: ChromaDB vector store with semantic search
- **LLM**: Gemini 2.5 Flash or Gemma3 (ollama)
- **Interface**: Flask + HTML5/JS with MathJax support
- **Framework Used**: LangChain, Flask
