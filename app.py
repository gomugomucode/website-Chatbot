
import sys
import streamlit as st
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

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
            # --- Step A: Load the webpage ---
            loader = WebBaseLoader(url)
            documents = loader.load()

            # --- Step B: Split into small chunks ---
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,      # each chunk ~1000 characters
                chunk_overlap=200     # overlap so meaning is not lost
            )
            chunks = text_splitter.split_documents(documents)

            # --- Step C: Create Embeddings ---
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

            # --- Step D: Store in vector database ---
            vectorstore = InMemoryVectorStore.from_documents(chunks, embeddings)

            # Save in session so we can use later
            st.session_state.vectorstore = vectorstore
            st.session_state.processed = True
            st.success(f"Website processed successfully! ({len(chunks)} chunks created)")

        except Exception as e:
            st.error(f"Error while processing website: {e}")

# ======================
# 4. Chat Interface
# ======================
if "processed" in st.session_state and st.session_state.processed:

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Show previous messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User question
    if question := st.chat_input("Ask a question about the website..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # --- Generate Answer ---
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):

                # Retrieve relevant chunks
                retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4})

                # Create the LLM (Hugging Face)
                llm = HuggingFaceEndpoint(
                    repo_id="HuggingFaceH4/zephyr-7b-beta",   # good free model
                    temperature=0.3,
                    max_new_tokens=512
                )

                # Prompt template (very important)
                template = """You are a helpful assistant. 
Answer the question only using the following context from the website.
If the answer is not in the context, say "I don't know based on the website content."

Context:
{context}

Question: {question}

Answer:"""

                prompt = PromptTemplate.from_template(template)

                # Create the chain
                def format_docs(docs):
                    return "\n\n".join(doc.page_content for doc in docs)

                rag_chain = (
                    {"context": retriever | format_docs, "question": RunnablePassthrough()}
                    | prompt
                    | llm
                    | StrOutputParser()
                )

                # Get the answer
                answer = rag_chain.invoke(question)
                st.markdown(answer)

        # Save assistant reply
        st.session_state.messages.append({"role": "assistant", "content": answer})

else:
    st.info("← Please enter a website URL in the sidebar and click **Process Website**")