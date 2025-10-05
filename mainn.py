# Import necessary libraries
import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate

# --- Helper Functions ---

# Cache the embedding model for efficiency across sessions
@st.cache_resource
def get_embeddings():
    """Initializes and returns the sentence-transformer embedding model."""
    st.info("Initializing embedding model... This may take a moment.")
    model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    model_kwargs = {'device': 'cpu'}
    encode_kwargs = {'normalize_embeddings': False}
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    st.success("Embedding model initialized.")
    return embeddings

# Cache the vector store creation based on the uploaded file's content
@st.cache_resource
def create_vector_store(uploaded_file):
    """Creates and returns a Chroma vector store from an uploaded PDF file."""
    if uploaded_file is not None:
        # Streamlit's file uploader gives a file-like object.
        # We need to save it to a temporary file to be read by PyPDFLoader.
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmpfile:
            tmpfile.write(uploaded_file.getvalue())
            tmp_path = tmpfile.name

        try:
            # 1. Load the PDF
            loader = PyPDFLoader(tmp_path)
            documents = loader.load()

            # 2. Split the document into chunks
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
            docs = text_splitter.split_documents(documents)

            # 3. Get the embedding model
            embeddings = get_embeddings()

            # 4. Create the vector store in memory
            vectorstore = Chroma.from_documents(
                documents=docs,
                embedding=embeddings
            )
            return vectorstore
        finally:
            # 5. Clean up the temporary file
            os.remove(tmp_path)
    return None

# --- Streamlit UI ---

st.set_page_config(page_title="RAG PDF Assistant", layout="wide")
st.title("📄 RAG-based PDF Q&A Assistant")

# --- Sidebar for API Key and File Upload ---
with st.sidebar:
    st.header("Configuration")
    
    # Get Groq API Key from user
    groq_api_key = st.text_input("Enter your Groq API Key:", type="password", placeholder="gsk_...")
    
    st.markdown("---")
    
    # PDF File Uploader
    uploaded_file = st.file_uploader("Upload your PDF document", type=['pdf'])
    
    st.info("Your documents are processed in memory and are not stored after you close the session.")


# --- Main Application Logic ---

if not groq_api_key:
    st.warning("Please enter your Groq API Key in the sidebar to proceed.")
elif not uploaded_file:
    st.info("Please upload a PDF document to start asking questions.")
else:
    try:
        # Create the vector store (will be cached)
        vector_store = create_vector_store(uploaded_file)
        
        st.success(f"✅ PDF '{uploaded_file.name}' is ready. You can now ask questions.")
        st.markdown("---")

        # Set up the LLM and RAG chain
        model_id = "meta-llama/llama-4-maverick-17b-128e-instruct"
        llm = ChatGroq(
            api_key=groq_api_key,
            model_name=model_id,
            temperature=0.7,
            max_tokens=2048
        )
        
        # A more detailed prompt template to improve answer quality
        prompt_template = """
        You are an intelligent assistant. Use the following pieces of context to answer the user's question in a clear, detailed, and comprehensive manner.
        Synthesize the information from the context and do not simply copy-paste.
        If you don't know the answer based on the provided context, just say that the information is not available in the document. Do not make up an answer.
        
        Context:
        {context}
        
        Question: {question}
        
        Helpful Answer:
        """
        PROMPT = PromptTemplate(
            template=prompt_template, input_variables=["context", "question"]
        )

        # Configure the retriever for better performance
        # Using MMR for diverse results and retrieving more documents (k=6)
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={'k': 6, 'fetch_k': 20}
        )

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
        
        # --- Q&A Interface ---
        
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []
            
        # Display chat messages from history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # React to user input
        if query := st.chat_input("Ask a question about your document..."):
            # Add user message to chat history and display it
            st.session_state.messages.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)
                
            # Generate and display assistant response
            with st.chat_message("assistant"):
                with st.spinner("Searching for the answer..."):
                    try:
                        result = qa_chain.invoke({"query": query})
                        response = result['result'].strip()
                        st.markdown(response)
                        
                        # Display sources in an expander
                        with st.expander("View Sources"):
                            for i, source in enumerate(result['source_documents']):
                                st.write(f"**Source {i+1} (Page {source.metadata.get('page', 'N/A')}):**")
                                st.info(f"\"{source.page_content[:300]}...\"")
                        
                        st.session_state.messages.append({"role": "assistant", "content": f"{response}\n\n*Sources provided in the expander.*"})

                    except Exception as e:
                        error_message = f"An error occurred: {e}"
                        st.error(error_message)
                        st.session_state.messages.append({"role": "assistant", "content": error_message})

    except Exception as e:
        st.error(f"An error occurred during PDF processing: {e}")
