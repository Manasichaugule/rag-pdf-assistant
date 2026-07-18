import os
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
import pdfplumber
import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

st.set_page_config(
    page_title="RAG PDF Assistant",
    page_icon="📄",
    layout="wide"
)

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MAX_FILE_SIZE = 25 * 1024 * 1024

if not GROQ_API_KEY:
    st.error("GROQ API Key not found. Please check your .env file.")
    st.stop()

st.title("AI PDF Assistant")
st.caption("Upload a PDF and Ask questions about your PDF")

@st.cache_resource
def create_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.from_texts(chunks, embeddings)

# --- Sidebar: PDF upload ---
with st.sidebar:
    st.title("Documents")
    st.info("Upload a PDF and ask questions.")
    file = st.file_uploader("Choose a PDF",type=["pdf"],help = "Maximum file size: 25 MB")
    if file is not None:
        if file.size > MAX_FILE_SIZE:
            st.error("File size exceeds 25 MB limit. Please upload a smaller PDF.")
            st.stop()

    st.markdown("---")
    st.success("Supports Single PDF")

# --- Main area: PDF processing and Q&A ---
# Extract pdf content and break down into chunks
if file is not None:
    try:
        with pdfplumber.open(file) as pdf:
            text = ""
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        st.stop()

    if not text.strip():
        st.warning("No readable text found in the uploaded PDF.")
        st.stop()

# Split text into overlapping chunks for retrieval
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ",""],
        chunk_size = 1500,
        chunk_overlap = 300
    )

    chunks = text_splitter.split_text(text)

# Generate embeddings and build the vector store (cached per unique chunk set)
    with st.spinner("Processing PDF... Please wait..."): vector_store = create_vector_store(chunks)
    st.toast("PDF processed successfully!", icon="✅")
    st.caption(f"{len(chunks)} chunks indexed")
    user_question = st.text_input("Ask a question about your PDF")

# user to ask query->using model ->generate embeddings->similarity search with vector store DB->based on ranked results->pass it to LLM(OpenAI) ->generate final results
# ->embeddings->similarity search->results to LLM->response(CHAIN)

    def format_doc(docs):
        return "\n\n".join([doc.page_content for doc in docs])

# Retriever: pulls the top-k most relevant chunks for a given question
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k":6}
    )
# LLM used to generate the final answer
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.3,
        max_tokens=1000,
        groq_api_key= GROQ_API_KEY
    )

# Prompt template: instructs the LLM to answer only from the retrieved context
    prompt = ChatPromptTemplate.from_messages([
           ("system",
            "You are a helpful assistant answering questions about a PDF document.\n\n"
            "Guidelines:\n"
            "1. Provide complete, well-explained answers using the context below.\n"
            "2. Include relevant details, numbers, and explanations to give a thorough response.\n"
            "3. If the context mentions related information, include it to give fuller picture.\n"
            "4. Only use information from the provided context do not use outside knowledge.\n"
            "5. Summarize long information, ideally in bullets where needed\n"
            "6. If the information is not in the context, say so politely.\n\n"
            "Context:\n{context}"),
           ("human", "{question}")
        ])

# RAG chain: retrieve context -> format prompt -> call LLM -> parse output
    chain = (
        {"context": retriever | format_doc, "question": RunnablePassthrough()}
           | prompt
           | llm
           |StrOutputParser()
       )

# invoke the chain
    if user_question:
        try:
            with st.spinner("Generating response..."):
                response = chain.invoke(user_question)
            st.toast("Answer generated successfully!")
            st.markdown(response)

        except Exception as e:
            st.error(f"Error generating response: {e}")

    st.markdown("---")
    st.caption("Built with Streamlit • LangChain • FAISS • HuggingFace • Groq")