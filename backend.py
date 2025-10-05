# Import necessary libraries
import os
import shutil
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import tempfile
import firebase_admin
from firebase_admin import credentials, auth
from pymongo import MongoClient

# LangChain and Vector Store components
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate

# --- CONFIGURATION ---

# IMPORTANT: Firebase Setup
# 1. Go to your Firebase project settings -> Service accounts.
# 2. Click "Generate new private key" and download the JSON file.
# 3. Paste the contents of that JSON file here.
FIREBASE_ADMIN_SDK_CONFIG = {
  "type": "service_account",
  "project_id": "YOUR_PROJECT_ID",
  "private_key_id": "YOUR_PRIVATE_KEY_ID",
  "private_key": "YOUR_PRIVATE_KEY",
  "client_email": "YOUR_CLIENT_EMAIL",
  "client_id": "YOUR_CLIENT_ID",
  "auth_uri": "https://accounts.google.com/o/oauth2/auth",
  "token_uri": "https://oauth2.googleapis.com/token",
  "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
  "client_x509_cert_url": "YOUR_CLIENT_X509_CERT_URL"
}

# IMPORTANT: MongoDB Setup
# Get your connection string from MongoDB Atlas
MONGO_CONNECTION_STRING = "YOUR_MONGODB_CONNECTION_STRING"

# IMPORTANT: Groq API Key (Your permanent key)
GROQ_API_KEY = "gsk_..." # Replace with your actual key

# Directory paths for persistent storage
UPLOADS_DIR = "user_uploads"
VECTOR_STORES_DIR = "user_vector_stores"
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(VECTOR_STORES_DIR, exist_ok=True)


# --- INITIALIZATION ---

# Initialize FastAPI app
app = FastAPI()

# Allow Cross-Origin Resource Sharing (CORS) for the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to your frontend's URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Firebase Admin SDK
cred = credentials.Certificate(FIREBASE_ADMIN_SDK_CONFIG)
firebase_admin.initialize_app(cred)

# Initialize MongoDB Client
mongo_client = MongoClient(MONGO_CONNECTION_STRING)
db = mongo_client["rag_app_db"]
pdf_collection = db["pdfs"]

# Initialize Embedding Model (Singleton)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': False}
)

# Initialize LLM (Singleton)
llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name="meta-llama/llama-4-maverick-17b-128e-instruct",
    temperature=0.7,
    max_tokens=2048
)

# --- AUTHENTICATION DEPENDENCY ---

async def get_current_user(id_token: str):
    """Dependency to verify Firebase ID token and get user data."""
    if not id_token:
        raise HTTPException(status_code=401, detail="Authentication token is missing")
    try:
        decoded_token = auth.verify_id_token(id_token)
        return decoded_token
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Invalid authentication token: {e}")

# --- API MODELS ---

class QuestionRequest(BaseModel):
    id_token: str
    pdf_id: str
    question: str

class PDFListResponse(BaseModel):
    id: str
    filename: str

# --- API ENDPOINTS ---

@app.post("/upload_pdf/")
async def upload_pdf(file: UploadFile = File(...), id_token: str = File(...), user: dict = Depends(get_current_user)):
    """Handles PDF upload, processing, and embedding storage."""
    user_id = user["uid"]
    
    # Save the uploaded file permanently
    file_path = os.path.join(UPLOADS_DIR, f"{user_id}_{file.filename}")
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # Process the PDF and create vector store
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
        docs = text_splitter.split_documents(documents)
        
        vector_store = FAISS.from_documents(docs, embeddings)
        
        # Save vector store to disk
        vector_store_path = os.path.join(VECTOR_STORES_DIR, f"{user_id}_{os.path.splitext(file.filename)[0]}")
        vector_store.save_local(vector_store_path)
        
        # Save metadata to MongoDB
        pdf_record = {
            "user_id": user_id,
            "filename": file.filename,
            "original_path": file_path,
            "vector_store_path": vector_store_path,
        }
        inserted = pdf_collection.insert_one(pdf_record)
        
        return {"message": "PDF processed and embeddings stored successfully.", "pdf_id": str(inserted.inserted_id)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {e}")

@app.post("/ask_question/")
async def ask_question(request: QuestionRequest, user: dict = Depends(get_current_user)):
    """Handles a user's question about a specific PDF."""
    from bson.objectid import ObjectId

    try:
        pdf_record = pdf_collection.find_one({"_id": ObjectId(request.pdf_id), "user_id": user["uid"]})
        if not pdf_record:
            raise HTTPException(status_code=404, detail="PDF not found for this user.")

        # Load the persistent vector store from disk
        vector_store = FAISS.load_local(pdf_record["vector_store_path"], embeddings, allow_dangerous_deserialization=True)
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={'k': 6, 'fetch_k': 20}
        )

        # Define the prompt template
        prompt_template = """
        Use the following pieces of context to answer the user's question.
        If you don't know the answer, just say that the information is not available in the document.
        
        Context: {context}
        Question: {question}
        """
        PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

        # Create and run the RAG chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
        
        result = qa_chain.invoke({"query": request.question})

        sources = [
            {"page": doc.metadata.get("page", "N/A"), "content": doc.page_content[:300] + "..."}
            for doc in result['source_documents']
        ]
        
        return {"answer": result['result'].strip(), "sources": sources}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {e}")


@app.post("/get_user_pdfs/", response_model=list[PDFListResponse])
async def get_user_pdfs(id_token: str, user: dict = Depends(get_current_user)):
    """Retrieves a list of all PDFs uploaded by the current user."""
    user_id = user["uid"]
    user_pdfs = pdf_collection.find({"user_id": user_id})
    
    return [{"id": str(pdf["_id"]), "filename": pdf["filename"]} for pdf in user_pdfs]

# To run this backend: uvicorn backend:app --reload
