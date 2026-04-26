import os
import time
import pickle
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

# Configuration
PDF_PATH = os.path.join("..", "Medical_book (1).pdf")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
PROGRESS_FILE = "indexing_progress.pkl"

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "rb") as f:
            return pickle.load(f)
    return 0

def save_progress(index):
    with open(PROGRESS_FILE, "wb") as f:
        pickle.dump(index, f)

def process_data():
    # 1. Load PDF
    print(f"Loading {PDF_PATH}...")
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    
    # 2. Split text
    print("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(documents)
    
    # 3. Initialize embeddings
    print("Initializing Google Gemini Embeddings...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2-preview")
    
    # 4. Initialize Pinecone
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    
    # Check if index exists and handle dimension mismatch
    existing_indexes = pc.list_indexes().names()
    if INDEX_NAME in existing_indexes:
        index_description = pc.describe_index(INDEX_NAME)
        if index_description.dimension != 3072:
            print(f"Index {INDEX_NAME} exists but has dimension {index_description.dimension}. Gemini 2 requires 3072.")
            print(f"Deleting index {INDEX_NAME}...")
            pc.delete_index(INDEX_NAME)
            existing_indexes = pc.list_indexes().names()

    # Create index if it doesn't exist
    if INDEX_NAME not in existing_indexes:
        print(f"Creating index {INDEX_NAME} with 3072 dimensions...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=3072, # Gemini 2 embeddings dimension
            metric='cosine',
            spec=ServerlessSpec(
                cloud='aws',
                region='us-east-1'
            )
        )
    
    # 5. Upsert to Pinecone in batches with delay and progress tracking
    start_index = load_progress()
    print(f"Resuming indexing from index {start_index}...")
    
    print(f"Upserting remaining {len(chunks) - start_index} chunks to Pinecone in batches...")
    batch_size = 50 # RPM limit safe batch
    for i in range(start_index, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        print(f"Processing batch {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1} (Total chunks: {len(chunks)})...")
        
        success = False
        retries = 0
        while not success and retries < 3:
            try:
                PineconeVectorStore.from_documents(
                    batch,
                    embeddings,
                    index_name=INDEX_NAME
                )
                success = True
                save_progress(i + batch_size)
            except Exception as e:
                print(f"Error: {e}")
                if "429" in str(e):
                    if "limit: 1000" in str(e):
                        print("DAILY QUOTA EXCEEDED. Progress saved. Please run this script tomorrow.")
                        return
                    print("Rate limit hit. Waiting 60 seconds...")
                    time.sleep(60)
                else:
                    print("Unexpected error. Retrying in 5 seconds...")
                    time.sleep(5)
                retries += 1
        
        if not success:
            print(f"Failed to process batch starting at index {i} after retries. Progress saved.")
            return

        # Regular delay between batches
        time.sleep(5) 
        
    print("Data processing complete! All chunks indexed.")
    if os.path.exists(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)

if __name__ == "__main__":
    process_data()
