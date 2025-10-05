# Import necessary libraries
import os
import traceback
# Safe code

from dotenv import load_dotenv

load_dotenv()
api_token = os.getenv("GROQ_API_KEY")
# --- NEW: Suppresses the tokenizer parallelism warning ---
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate

def main():
    """
    Main function to run the RAG application.
    Now uses the stable and fast Groq API for the language model.
    """
    print("Welcome to the RAG-based PDF Q&A Application!")
    print("="*50)

    # 1. Set up Groq API Key
    # --- IMPORTANT: Get your free API key from https://console.groq.com/keys ---
    
    os.environ["GROQ_API_KEY"] = api_token

    if not api_token or api_token == "YOUR_GROQ_API_KEY_HERE":
        print("\nERROR: Please replace 'YOUR_GROQ_API_KEY_HERE' with your actual Groq API key in the script.")
        return
    else:
        print("\nGroq API Key has been set from the script.")


    # 2. Get PDF file path from user
    pdf_path = input("\nPlease enter the full path to your PDF file: ").strip()

    if not os.path.exists(pdf_path) or not pdf_path.lower().endswith('.pdf'):
        print("Error: The file path is invalid or it's not a PDF. Please restart the application.")
        return

    # Create a directory name for the persistent vector store
    pdf_filename = os.path.basename(pdf_path)
    db_directory = os.path.splitext(pdf_filename)[0] + "_db"
    
    try:
        # Initialize the embedding model
        print("\n[INFO] Initializing embedding model...")
        model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        model_kwargs = {'device': 'cpu'}
        encode_kwargs = {'normalize_embeddings': False}
        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs
        )

        if os.path.exists(db_directory):
            # Load the existing vector store
            print(f"\n[INFO] Loading existing vector store from '{db_directory}'...")
            vectorstore = Chroma(persist_directory=db_directory, embedding_function=embeddings)
            print("Vector store loaded successfully.")
        else:
            # Process the PDF and create a new vector store
            print(f"\n[INFO] No existing vector store found. Processing PDF to create a new one...")
            
            print("\n[1/4] Loading your PDF document...")
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            print(f"Successfully loaded {len(documents)} page(s) from the PDF.")

            print("\n[2/4] Splitting the document into smaller chunks...")
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
            docs = text_splitter.split_documents(documents)
            print(f"Document split into {len(docs)} chunks.")

            print("\n[3/4] Generating embeddings and creating vector store...")
            vectorstore = Chroma.from_documents(
                docs, 
                embeddings, 
                persist_directory=db_directory
            )
            print(f"Vector store created and saved to '{db_directory}'.")

        # Set up the Language Model (LLM) for question answering using Groq
        print("\n[4/4] Setting up the Question Answering model via Groq...")
        # --- FINAL UPDATE: Switched to a model from the latest documentation ---
        model_id = "meta-llama/llama-4-maverick-17b-128e-instruct"
        llm = ChatGroq(
            model_name=model_id,
            temperature=0.7,
            max_tokens=1024
        )
        print(f"Using LLM: {model_id}")
        
        # Define a prompt template for the chat model
        prompt_template = """
        Use the following pieces of context to answer the user's question.
        If you don't know the answer, just say that you don't know.
        
        Context:
        {context}
        
        Question: {question}
        """
        PROMPT = PromptTemplate(
            template=prompt_template, input_variables=["context", "question"]
        )

        # Create the RetrievalQA chain
        print("\n[INFO] Creating the retrieval chain...")
        retriever = vectorstore.as_retriever()
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
        print("\nReady to answer your questions!")
        print("="*50)

        # Start the Q&A loop
        while True:
            query = input("\nEnter your question (or type 'exit' to quit): ")
            if query.lower() == 'exit':
                break
            
            print("\nSearching for the answer...")
            try:
                result = qa_chain.invoke({"query": query})
                
                print("\n--- Answer ---")
                print(result['result'].strip())
                print("\n--- Sources ---")
                for source in result['source_documents']:
                    print(f"- Page {source.metadata.get('page', 'N/A')}: \"{source.page_content[:150]}...\"")
                print("\n" + "="*50)

            except Exception as e:
                print(f"\nAn error occurred while processing your question. See details below:")
                traceback.print_exc()

    except Exception as e:
        print(f"\nAn unexpected error occurred. See details below:")
        traceback.print_exc()
        print("Please check your PDF file and API token and try again.")

if __name__ == "__main__":
    main()

