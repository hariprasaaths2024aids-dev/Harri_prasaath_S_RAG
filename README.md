# Local TXT RAG with Ollama and FAISS

This project is adapted from [v0idgy/Ollama_mini_app](https://github.com/v0idgy/Ollama_mini_app).
It provides a local web interface for asking questions about a plain-text file.
Ollama creates embeddings, FAISS retrieves relevant text chunks, and a local
Llama 3.2 model answers from those excerpts.

## Requirements

- Python 3.10+
- Ollama for Windows
- `llama3.2:3b` and `nomic-embed-text` pulled in Ollama

Install the Python dependencies and models:

```powershell
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Run the local web app:

```powershell
python -m streamlit run main.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).
Keep the Ollama app running while using this site. If it was stopped, start
Ollama and click **Retry indexing** in the app.
The app indexes the bundled `hari-profile.txt` file. To use another corpus, replace
that file with your UTF-8 text and start a new Streamlit session. The FAISS
index is held in memory for the current Streamlit session. The app makes no
cloud API calls; Ollama requests go to the configured host, which defaults to
your local machine.

Set `OLLAMA_MODEL`, `OLLAMA_EMBEDDING_MODEL`, or `OLLAMA_HOST` to select
different local Ollama models or a different Ollama host. Defaults are
`llama3.2:3b`, `nomic-embed-text`, and `http://localhost:11434`.
