import os
from dotenv import load_dotenv
import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA

# Load environment variables
load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

SUBSET_DIR = "dataset_subset"
CHROMA_DB_DIR = "chroma_db"

# Custom Mock Embeddings class matching the NodeRAG implementation
class MockEmbeddings(Embeddings):
    def __init__(self, dim=1536):
        self.dim = dim
        
    def _get_embedding(self, text: str) -> list:
        state_rng = np.random.RandomState(abs(hash(text)) % (2**32))
        return state_rng.randn(self.dim).tolist()
        
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._get_embedding(t) for t in texts]
        
    def embed_query(self, text: str) -> list[float]:
        return self._get_embedding(text)

def get_embedding_model():
    if OPENAI_API_KEY:
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=OPENAI_API_KEY,
            openai_api_base=os.getenv("OPENAI_API_BASE"),
            max_retries=15,
            chunk_size=100
        )
    else:
        return MockEmbeddings()

def get_llm():
    DEEPSEEK_MODEL_NAME = os.getenv("DEEPSEEK_MODEL_NAME", "deepseek-chat")
    DEEPSEEK_API_BASE = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1")
    return ChatOpenAI(
        model=DEEPSEEK_MODEL_NAME,
        openai_api_key=DEEPSEEK_API_KEY,
        openai_api_base=DEEPSEEK_API_BASE,
        temperature=0.0
    )

def build_flat_rag_index():
    print(f"Building Flat RAG index in '{CHROMA_DB_DIR}'...")
    
    # 1. Load documents from subset
    if not os.path.exists(SUBSET_DIR):
        print(f"[ERROR] Subset directory '{SUBSET_DIR}' not found. Run extract_triples.py first.")
        return
        
    documents = []
    file_names = sorted(os.listdir(SUBSET_DIR))
    for file_name in file_names:
        file_path = os.path.join(SUBSET_DIR, file_name)
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        if "Full Content:" in content:
            text = content.split("Full Content:")[1].strip()
        else:
            text = content.strip()
            
        documents.append({"text": text, "source": file_name})
        
    # 2. Chunk documents (similar to NodeRAG's 500-character chunking)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = []
    metadatas = []
    
    for doc in documents:
        split_texts = text_splitter.split_text(doc["text"])
        for chunk in split_texts:
            chunks.append(chunk)
            metadatas.append({"source": doc["source"]})
            
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    
    # 3. Create Chroma database
    embeddings = get_embedding_model()
    
    # Clean up existing DB folder
    if os.path.exists(CHROMA_DB_DIR):
        shutil = __import__("shutil")
        shutil.rmtree(CHROMA_DB_DIR)
        
    from tqdm import tqdm
    batch_size = 500
    vectorstore = None
    
    print("Embedding chunks and building Chroma index...")
    for i in tqdm(range(0, len(chunks), batch_size), desc="Building Chroma Index"):
        batch_chunks = chunks[i:i+batch_size]
        batch_metadatas = metadatas[i:i+batch_size]
        
        if vectorstore is None:
            vectorstore = Chroma.from_texts(
                texts=batch_chunks,
                embedding=embeddings,
                metadatas=batch_metadatas,
                persist_directory=CHROMA_DB_DIR
            )
        else:
            vectorstore.add_texts(
                texts=batch_chunks,
                metadatas=batch_metadatas
            )
    print("Flat RAG index built successfully.\n")
    return vectorstore

class FlatRAGQueryEngine:
    def __init__(self):
        embeddings = get_embedding_model()
        self.vectorstore = Chroma(
            persist_directory=CHROMA_DB_DIR,
            embedding_function=embeddings
        )
        self.llm = get_llm()
        
    def query(self, question: str) -> str:
        # Retrieve top 5 relevant documents
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 5})
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever
        )
        response = qa_chain.invoke({"query": question})
        return response["result"]

if __name__ == "__main__":
    if not DEEPSEEK_API_KEY:
        print("[ERROR] DEEPSEEK_API_KEY must be configured in .env before running this script.")
    else:
        build_flat_rag_index()
        # Test query
        engine = FlatRAGQueryEngine()
        test_question = "What happened to Tesla sales in Q1 2024?"
        print(f"Test Question: {test_question}")
        print("Response:")
        print(engine.query(test_question))
