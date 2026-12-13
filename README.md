# RAG over YouTube Transcripts (LangChain)

A clean, VS Code / GitHub ready version of a Retrieval-Augmented Generation (RAG) pipeline built with **LangChain**, **OpenAI**, and **FAISS**.

It fetches the transcript of a YouTube video, splits it into chunks, creates embeddings, stores them in a FAISS vector store, and allows you to ask questions about the video content.

---

## 📁 Project Structure

```
rag-youtube-langchain/
├── main.py              # Main application
├── requirements.txt     # Dependencies
├── .env.example         # Example environment file
├── .gitignore
└── README.md
```

---

## 🚀 Setup Instructions

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd rag-youtube-langchain
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your OpenAI API Key

Copy the example environment file and add your key:

```bash
cp .env.example .env
```

Then open `.env` and replace the placeholder:

```
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
```

> ⚠️ Never commit your `.env` file to GitHub.

### 5. Run the application

```bash
python main.py
```

---

## ⚙️ Configuration

You can change these values at the top of `main.py`:

| Variable          | Default                  | Description                          |
|-------------------|--------------------------|--------------------------------------|
| `VIDEO_ID`        | `Gfr50f6ZBvo`            | YouTube video ID                     |
| `CHUNK_SIZE`      | `1000`                   | Size of each text chunk              |
| `CHUNK_OVERLAP`   | `200`                    | Overlap between chunks               |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model               |
| `LLM_MODEL`       | `gpt-4o-mini`            | OpenAI chat model                    |
| `TOP_K`           | `4`                      | Number of documents to retrieve      |

---

## 🧠 How it works

1. **Document Ingestion** → Fetches English transcript from YouTube
2. **Text Splitting** → Splits transcript into overlapping chunks
3. **Embedding + Storage** → Creates embeddings and stores them in FAISS
4. **Retrieval** → Finds the most relevant chunks for a question
5. **Augmentation + Generation** → Sends context + question to the LLM

---

## 💡 Example Questions

- Can you summarize the video?
- Who is Demis?
- What is DeepMind?
- Is nuclear fusion discussed in this video?

---

## 📝 Notes

- Requires a valid OpenAI API key with access to embeddings and chat models.
- The video must have English captions available.
- FAISS is used as an in-memory vector store (suitable for small/medium transcripts).

---

## License

This project is for educational purposes.
