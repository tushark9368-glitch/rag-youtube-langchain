"""
RAG (Retrieval-Augmented Generation) over YouTube Transcripts
using LangChain + OpenAI + FAISS

This is a clean, VS Code / GitHub ready version of the original Colab notebook.
"""

import os
from dotenv import load_dotenv

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser


# ------------------------------------------------------------
# 1. Load environment variables
# ------------------------------------------------------------
load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError(
        "OPENAI_API_KEY not found. "
        "Create a .env file and add: OPENAI_API_KEY=your_key_here"
    )


# ------------------------------------------------------------
# 2. Configuration
# ------------------------------------------------------------
VIDEO_ID = "Gfr50f6ZBvo"          # YouTube video ID (not full URL)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"
TOP_K = 4


# ------------------------------------------------------------
# 3. Document Ingestion - Fetch YouTube Transcript
# ------------------------------------------------------------
def get_transcript(video_id: str) -> str:
    """Fetch and flatten the English transcript of a YouTube video."""
    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(
            video_id, languages=["en"]
        )
        transcript = " ".join(chunk["text"] for chunk in transcript_list)
        print(f"✅ Transcript fetched successfully ({len(transcript)} characters)")
        return transcript
    except TranscriptsDisabled:
        raise RuntimeError("No captions available for this video.")
    except Exception as e:
        raise RuntimeError(f"Failed to fetch transcript: {e}")


# ------------------------------------------------------------
# 4. Text Splitting
# ------------------------------------------------------------
def create_chunks(transcript: str):
    """Split the transcript into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.create_documents([transcript])
    print(f"✅ Created {len(chunks)} chunks")
    return chunks


# ------------------------------------------------------------
# 5. Embedding + Vector Store
# ------------------------------------------------------------
def build_vector_store(chunks):
    """Create embeddings and store them in a FAISS vector store."""
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = FAISS.from_documents(chunks, embeddings)
    print("✅ Vector store created")
    return vector_store


# ------------------------------------------------------------
# 6. Build the RAG Chain
# ------------------------------------------------------------
def build_rag_chain(vector_store):
    """Build the complete Retrieval → Augmentation → Generation chain."""

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K}
    )

    llm = ChatOpenAI(model=LLM_MODEL, temperature=0.2)

    prompt = PromptTemplate(
        template="""
You are a helpful assistant.
Answer ONLY from the provided transcript context.
If the context is insufficient, just say you don't know.

{context}
Question: {question}
""",
        input_variables=["context", "question"]
    )

    def format_docs(retrieved_docs):
        return "\n\n".join(doc.page_content for doc in retrieved_docs)

    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough()
    })

    main_chain = parallel_chain | prompt | llm | StrOutputParser()
    return main_chain


# ------------------------------------------------------------
# 7. Main execution
# ------------------------------------------------------------
def main():
    print("🚀 Building RAG pipeline over YouTube transcript...\n")

    # Step 1: Ingest
    transcript = get_transcript(VIDEO_ID)

    # Step 2: Split
    chunks = create_chunks(transcript)

    # Step 3: Embed + Store
    vector_store = build_vector_store(chunks)

    # Step 4: Build chain
    rag_chain = build_rag_chain(vector_store)

    print("\n✅ RAG chain is ready!\n")
    print("-" * 60)

    # Example questions (you can change these or make it interactive)
    questions = [
        "Can you summarize the video?",
        "Who is Demis?",
        "Is the topic of nuclear fusion discussed in this video? If yes, what was discussed?",
        "What is DeepMind?",
    ]

    for question in questions:
        print(f"\n❓ Question: {question}")
        print("-" * 40)
        answer = rag_chain.invoke(question)
        print(f"💬 Answer: {answer}")
        print()


if __name__ == "__main__":
    main()
