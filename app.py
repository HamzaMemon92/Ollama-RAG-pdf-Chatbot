import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

st.set_page_config(page_title="RAG App with Local Gemma", layout="centered")
st.title("📄 Chat with Your PDF (Offline with Gemma)")

uploaded_file = st.file_uploader("📤 Upload your PDF file", type="pdf")
query = st.text_input("💬 Ask a question about the PDF")

if uploaded_file and query:
    with st.spinner("Processing your file..."):
        # Load PDF
        loader = PyPDFLoader(uploaded_file.name)
        pages = loader.load()

        # Split PDF into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        docs = splitter.split_documents(pages)

        # Create vector DB
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = Chroma.from_documents(docs, embedding=embeddings)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

        # Load Ollama model
        llm = Ollama(model="gemma:2b")

        # RAG Prompt
        system_prompt = (
            "You are a helpful assistant. Use the context to answer the user's question. "
            "If you don’t know the answer, say you don’t know. Keep answers short.\n\nContext:\n{context}"
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}")
        ])

        chain = create_retrieval_chain(
            retriever=retriever,
            combine_docs_chain=create_stuff_documents_chain(llm, prompt)
        )

        response = chain.invoke({"input": query})
        st.success("✅ Answer:")
        st.write(response["answer"])
