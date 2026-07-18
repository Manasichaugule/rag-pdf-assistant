# 📄 RAG PDF Assistant

A Retrieval-Augmented Generation (RAG) chatbot that lets you upload any PDF and ask questions about it in plain English. Answers are generated strictly from the document's content — not from the model's general knowledge — so responses stay grounded and accurate.

## Features

- Upload any PDF and ask natural-language questions about it
- Answers are grounded in the document (RAG pipeline), reducing hallucination
- Fast responses powered by Groq's LLM inference
- Semantic search via FAISS + HuggingFace sentence embeddings
- Simple, clean Streamlit interface

## Tech Stack

| Component | Tool |
|---|---|
| UI | Streamlit |
| PDF parsing | pdfplumber |
| Orchestration | LangChain |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Vector store | FAISS |
| LLM | Groq (`openai/gpt-oss-20b`) |

## How It Works

1. **Upload** — User uploads a PDF (up to 25 MB)
2. **Extract** — Text is pulled from every page using pdfplumber
3. **Chunk** — Text is split into overlapping ~1500-character chunks for effective retrieval
4. **Embed** — Each chunk is converted into a vector using a HuggingFace embedding model
5. **Store** — Vectors are indexed in FAISS for fast similarity search
6. **Ask** — On a question, the top 6 most relevant chunks are retrieved and passed to the LLM
7. **Answer** — The LLM generates a response using only the retrieved context

## Setup

1. Clone this repository
   ```bash
   git clone https://github.com/YOUR_USERNAME/ai-pdf-assistant.git
   cd ai-pdf-assistant
   ```

2. Create and activate a virtual environment
   ```bash
   python -m venv .venv
   .venv\Scripts\activate      # Windows
   source .venv/bin/activate   # Mac/Linux
   ```

3. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root with your Groq API key
   ```
   GROQ_API_KEY=your_key_here
   ```
   Get a free key at [console.groq.com](https://console.groq.com)

5. Run the app
   ```bash
   streamlit run app.py
   ```

## Project Structure

```
ai-pdf-assistant/
├── app.py              # Main application
├── requirements.txt    # Python dependencies
├── .env                # API key (not committed)
├── .gitignore
└── README.md
```
## Testing

The core components were individually tested before integration:

- `test_embedding.py` — verifies the HuggingFace embedding model loads correctly and generates vectors
- `test_faiss.py` — verifies FAISS vector store creation and similarity search return relevant results
- `test_groq.py` — verifies the Groq API connection and LLM response generation

Run any test file directly:
```bash
python test_embedding.py
```

End-to-end testing was also done manually by uploading PDFs (financial reports, research papers) and verifying accurate retrieval and answer generation across narrow factual questions and full-document summaries.
## Limitations

- Runs on Groq's free tier, which has rate limits — not intended for high-traffic production use without upgrading
- Scanned/image-only PDFs without extractable text are not supported
- Single PDF per session