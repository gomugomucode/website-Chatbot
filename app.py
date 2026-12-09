import os
import re
import sys
from pathlib import Path

import streamlit as st
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import (
    HuggingFaceEmbeddings,
    HuggingFaceEndpoint,
    ChatHuggingFace,
)
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# ======================
# 0. Config helpers
# ======================
MODEL_ID = "Qwen/Qwen3-14B"  # alternative: "openai/gpt-oss-20b"


def get_hf_token():
    """Load the HF token without printing or logging it."""
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if token:
        return token.strip()
    try:
        token = st.secrets.get("HF_TOKEN")  # .streamlit/secrets.toml
        if token:
            return token.strip()
    except Exception:
        pass
    token_file = Path(__file__).parent / "hftoken"  # local, git-ignored
    if token_file.exists():
        return token_file.read_text(encoding="utf-8").strip()
    return None


@st.cache_resource
def build_llm():
    token = get_hf_token()
    if not token:
        st.error("No Hugging Face token found. Set HF_TOKEN or add an `hftoken` file.")
        st.stop()
    endpoint = HuggingFaceEndpoint(
        repo_id=MODEL_ID,
        task="text-generation",   # ChatHuggingFace uses chat_completion under the hood
        provider="auto",          # let HF pick an available inference provider
        huggingfacehub_api_token=token,
        max_new_tokens=512,
        temperature=0.3,
    )
    return ChatHuggingFace(llm=endpoint)


def strip_think(text: str) -> str:
    # Qwen3 may emit <think>...</think>; hide it from the displayed answer
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# ======================
# 1. Page Settings
# ======================
st.set_page_config(page_title="Website Chatbot", page_icon="🌐")
st.title("🌐 Website Chatbot (Beginner Version)")
st.write("Paste any website URL and ask questions about it.")
st.caption(f"Python in use: {sys.executable}")

# ======================
# 2. Sidebar - URL Input
# ======================
with st.sidebar:
    st.header("Website Settings")
    url = st.text_input("Enter Website URL", placeholder="https://example.com")
    process_button = st.button("Process Website")

# ======================
# 3. Process the Website
# ======================
if process_button and url:
    with st.spinner("Reading the website... Please wait"):
        try:
            loader = WebBaseLoader(url)
            documents = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
            )
            chunks = text_splitter.split_documents(documents)

            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

            vectorstore = InMemoryVectorStore.from_documents(chunks, embeddings)

            st.session_state.vectorstore = vectorstore
            st.session_state.processed = True
            st.session_state.messages = []  # reset chat for the new site
            st.success(f"Website processed successfully! ({len(chunks)} chunks created)")

        except Exception as e:
            st.error(f"Error while processing website: {e}")

# ======================
# 4. Chat Interface
# ======================
if st.session_state.get("processed"):

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if question := st.chat_input("Ask a question about the website..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    retriever = st.session_state.vectorstore.as_retriever(
                        search_kwargs={"k": 4}
                    )

                    prompt = ChatPromptTemplate.from_messages([
                        (
                            "system",
                            "You are a helpful assistant. Answer the question only "
                            "using the following context from the website. If the "
                            "answer is not in the context, say \"I don't know based "
                            "on the website content.\"\n\nContext:\n{context}",
                        ),
                        ("human", "{question}"),
                    ])

                    rag_chain = (
                        {
                            "context": retriever | format_docs,
                            "question": RunnablePassthrough(),
                        }
                        | prompt
                        | build_llm()
                        | StrOutputParser()
                        | RunnableLambda(strip_think)
                    )

                    answer = rag_chain.invoke(question)
                except Exception as e:
                    answer = f"Error while generating the answer: {e}"
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})

else:
    st.info("← Please enter a website URL in the sidebar and click **Process Website**")