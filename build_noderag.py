import os
import shutil
import yaml
import json
import numpy as np
import asyncio
from dotenv import load_dotenv
import NodeRAG.LLM.LLM_state as state
from NodeRAG import NodeConfig, NodeRag

# Load environment variables
load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

PROJECT_DIR = "noderag_project"
INPUT_DIR = os.path.join(PROJECT_DIR, "input")
DATASET_DIR = "dataset"
NUM_FILES = 70

# 1. Prepare directories and copy all 70 files
def prepare_files():
    print(f"Preparing NodeRAG files in '{INPUT_DIR}'...")
    if not os.path.exists(PROJECT_DIR):
        os.makedirs(PROJECT_DIR)
    if os.path.exists(INPUT_DIR):
        shutil.rmtree(INPUT_DIR)
    os.makedirs(INPUT_DIR)

    all_files = sorted(
        [f for f in os.listdir(DATASET_DIR) if f.startswith("doc_") and f.endswith(".txt")],
        key=lambda x: int(x.split("_")[1].split(".")[0])
    )
    
    subset_files = all_files[:NUM_FILES]
    for file_name in subset_files:
        shutil.copy(os.path.join(DATASET_DIR, file_name), os.path.join(INPUT_DIR, file_name))
        print(f"Copied {file_name} -> {INPUT_DIR}")
    print(f"Successfully prepared {len(subset_files)} documents.\n")

# 2. Write custom Node_config.yaml
def write_config():
    config_path = os.path.join(PROJECT_DIR, "Node_config.yaml")
    
    # Use standard OpenAI GPT-4o-mini and text-embedding-3-small
    config_data = {
        "config": {
            "main_folder": PROJECT_DIR,
            "language": "English",
            "chunk_size": 500,
            "embedding_batch_size": 50,
            "dim": 1536,
            "docu_type": "mixed"
        },
        "model_config": {
            "service_provider": "openai",
            "model_name": "gpt-4o-mini",
            "api_keys": OPENAI_API_KEY,
            "rate_limit": 50
        },
        "embedding_config": {
            "service_provider": "openai_embedding",
            "embedding_model_name": "text-embedding-3-small",
            "api_keys": OPENAI_API_KEY
        }
    }
    
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config_data, f)
    print(f"Created config file at '{config_path}'")

# 3. Custom Mock Embedding Client class for fallback
class MockEmbeddingClient:
    def __init__(self, dim=1536):
        self.dim = dim

    def generate_vector(self, text: str) -> list:
        # Generate deterministic vector based on text hash
        state_rng = np.random.RandomState(abs(hash(text)) % (2**32))
        return state_rng.randn(self.dim).tolist()

    async def __call__(self, texts, *args, **kwargs):
        # Async call, returns a list of embeddings
        # If texts is a single string, wrap it in a list
        if isinstance(texts, str):
            texts = [texts]
        return [self.generate_vector(t) for t in texts]

    def request(self, query, *args, **kwargs):
        # Sync call used during search (e.g. search.py line 84)
        if isinstance(query, str):
            return [self.generate_vector(query)]
        return [self.generate_vector(q) for q in query]

def main():
    if not OPENAI_API_KEY:
        print("[ERROR] OPENAI_API_KEY must be configured in .env to run build_noderag.py.")
        return

    # Ensure standard OpenAI base URL is used (clearing any redirect from other steps)
    os.environ.pop("OPENAI_BASE_URL", None)
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

    prepare_files()
    write_config()

    # Load configuration
    config = NodeConfig.from_main_folder(PROJECT_DIR)
    print("[INFO] Using standard OpenAI API for LLM and embeddings.")

    # Run NodeRAG Build Pipeline in batch mode (web_ui=True bypasses the prompt)
    print("Initializing NodeRAG Build Pipeline...")
    nr = NodeRag(config, web_ui=True)
    nr.run()
    print("NodeRAG Build Pipeline complete!")

if __name__ == "__main__":
    main()
