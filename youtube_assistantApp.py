import os
import re
from dotenv import load_dotenv
import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.faiss import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import RetrievalQA

# ─── 1. Load configuration ─────────────────────────────────────────────────────
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("🔑 Please set GROQ_API_KEY in your .env")
    st.stop()

# ─── 2. Initialize LLM & Embeddings ────────────────────────────────────────────
llm = ChatGroq(
    model="llama3-8b-8192",
    api_key=GROQ_API_KEY,
    temperature=0.0,
)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# ─── 3. Streamlit UI ───────────────────────────────────────────────────────────
st.set_page_config(page_title="Youtube Assistant", layout="wide")
st.title("📺 YouTube Assistant (Groq-powered)")


# Extracting video_id so that entire URL is not passed to fetch
def extract_video_id(url):
    # Handles full and short YouTube URLs
    patterns = [
        r"v=([^&]+)",  # standard youtube.com/watch?v=ID
        r"youtu\.be/([^?&]+)",  # short youtu.be/ID
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None  # If no match is found


with st.sidebar:
    youtube_url = st.text_input(
        "Youtube URL", placeholder="https://www.youtube.com/watch?v=..."
    )
    if youtube_url:
        try:
            video_id = extract_video_id(youtube_url)
            if not video_id:
                st.error("❌ Invalid YouTube URL: Could not extract video ID.")
                st.stop()
            yt_api = YouTubeTranscriptApi()
            transcript = yt_api.fetch(video_id)
        except Exception as e:
            st.error(f"Transcript error: {e}")
            st.stop()

        # extract test so that it works if returned asa list of dicts and/or if returned as list of objects
        def extract_text(t):
            return t["text"] if isinstance(t, dict) else t.text

        # Combine transcript text
        full_text = " ".join([extract_text(t) for t in transcript])

        # Chunking
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_text(full_text)

        # Build or reuse FAISS index
        if "faiss_index" not in st.session_state:
            st.session_state.faiss_index = FAISS.from_texts(chunks, embeddings)
        question = st.text_input("Ask a question about the video: ")
        if question:
            # Build RetrievalQA chain
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are a helpful assistant that answers questions about a Youtube video transcript",
                    ),
                    ("user", "{question}\n\nTranscript:\n{context}"),
                ]
            )
            qa = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=st.session_state.faiss_index.as_retriever(),
                return_source_documents=False,
                chain_type_kwargs={"prompt": prompt},
            )
            with st.spinner("Thinking..."):
                answer = qa.invoke({"query": question})
            st.markdown("**Answer:**")
            st.write(answer)
