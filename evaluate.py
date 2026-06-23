import os
import time
import json
import csv
from dotenv import load_dotenv
import numpy as np

# Load environment variables
load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

PROJECT_DIR = "noderag_project"
EVAL_RESULTS_MD = "evaluation_results.md"
EVAL_RESULTS_CSV = "evaluation_results.csv"

# Custom Mock Embeddings class matching the NodeRAG/FlatRAG implementation
class MockEmbeddingClient:
    def __init__(self, dim=1536):
        self.dim = dim

    def generate_vector(self, text: str) -> list:
        state_rng = np.random.RandomState(abs(hash(text)) % (2**32))
        return state_rng.randn(self.dim).tolist()

    async def __call__(self, texts, *args, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        return [self.generate_vector(t) for t in texts]

    def request(self, query, *args, **kwargs):
        if isinstance(query, str):
            return [self.generate_vector(query)]
        return [self.generate_vector(q) for q in query]

# The 20 benchmark questions
QUESTIONS = [
    "What happened to Tesla sales in Q1 2024?",
    "Which manufacturers saw significant EV sales increases in Q1 2024 according to Stephanie Valdez Streaty?",
    "How did the growth rate of EV sales in the U.S. in Q1 2024 compare to the growth rates in Q1 2023 and Q1 2022?",
    "What states have zero-emission vehicle (ZEV) regulations and what was their combined new electric vehicle share in 2020?",
    "How does zero-emission vehicle (ZEV) regulations affect model availability in the United States?",
    "According to Peter Slowik and his co-authors, who wrote the ICCT study on U.S. cities electric vehicle market growth, and what are the main findings?",
    "In the ICCT study, what is the link between electric vehicle growth and public or workplace charging?",
    "What is the average transaction price for a new EV in Q1 2024, and how did it change year-over-year?",
    "Why did Cadillac achieve a 499.2% year-over-year increase in EV sales?",
    "Which brand had the second-highest EV sales volume behind Tesla in Q1 2024?",
    "What is the relation between zero-emission vehicle regulations and electric vehicle market success in metropolitan areas?",
    "Who is Stephanie Valdez Streaty and what did she say about the EV market in 2024?",
    "How did the stopping of production of the Chevy Bolt affect its Q1 sales volume?",
    "What share of electric vehicle sales in 2020 were states with ZEV regulations responsible for?",
    "What form of consumer incentives are offered to promote EV market success according to the ICCT study?",
    "How does leasing help EV buyers qualify for incentives?",
    "What are the top metropolitan areas with the highest electric uptake in 2020 doing right?",
    "What is the expected EV sales market share forecast by Cox Automotive for the end of 2024?",
    "What was the average transaction price of Tesla models in Q1 2024, and was there a corresponding increase in volume?",
    "Summarize the major trends of the US EV market in Q1 2024."
]

def main():
    if not DEEPSEEK_API_KEY or not OPENAI_API_KEY:
        print("[ERROR] Both DEEPSEEK_API_KEY and OPENAI_API_KEY must be configured in .env before running this script.")
        return

    DEEPSEEK_MODEL_NAME = os.getenv("DEEPSEEK_MODEL_NAME", "deepseek-chat")
    DEEPSEEK_API_BASE = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1")

    # Set OpenAI compatible env variables for NodeRAG to use standard OpenAI
    os.environ.pop("OPENAI_BASE_URL", None)
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

    # 1. Initialize Flat RAG
    print("Initializing Flat RAG query engine...")
    from flat_rag import FlatRAGQueryEngine
    flat_rag_engine = FlatRAGQueryEngine()

    # 2. Initialize GraphRAG (NodeRAG)
    print("Initializing GraphRAG (NodeRAG) search engine...")
    from NodeRAG import NodeConfig, NodeSearch
    import NodeRAG.LLM.LLM_state as state
    
    config = NodeConfig.from_main_folder(PROJECT_DIR)
    if not OPENAI_API_KEY:
        mock_embedding = MockEmbeddingClient()
        state.set_embedding_client(mock_embedding)
        config.embedding_client = mock_embedding
        
    node_search = NodeSearch(config)

    # 3. Run Benchmark
    results = []
    print(f"\nStarting benchmark of {len(QUESTIONS)} questions...")

    for i, q in enumerate(QUESTIONS, 1):
        print(f"\n[{i}/{len(QUESTIONS)}] Question: {q}")
        
        # Run Flat RAG
        t0 = time.time()
        try:
            flat_ans = flat_rag_engine.query(q).strip()
            flat_time = time.time() - t0
            print(f"  Flat RAG completed in {flat_time:.2f}s")
        except Exception as e:
            flat_ans = f"Error: {e}"
            flat_time = time.time() - t0
            print(f"  [ERROR] Flat RAG: {e}")

        # Run GraphRAG
        t0 = time.time()
        try:
            # node_search.answer returns an Answer object
            graph_ans_obj = node_search.answer(q)
            graph_ans = graph_ans_obj.response.strip()
            graph_time = time.time() - t0
            print(f"  GraphRAG completed in {graph_time:.2f}s")
        except Exception as e:
            graph_ans = f"Error: {e}"
            graph_time = time.time() - t0
            print(f"  [ERROR] GraphRAG: {e}")

        results.append({
            "id": i,
            "question": q,
            "flat_response": flat_ans,
            "flat_time": flat_time,
            "graph_response": graph_ans,
            "graph_time": graph_time
        })

    # 4. Save to CSV
    with open(EVAL_RESULTS_CSV, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=["id", "question", "flat_response", "flat_time", "graph_response", "graph_time"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved CSV results to '{EVAL_RESULTS_CSV}'")

    # 5. Save to Markdown Report
    avg_flat_time = sum(r["flat_time"] for r in results) / len(results)
    avg_graph_time = sum(r["graph_time"] for r in results) / len(results)

    md_content = f"""# GraphRAG vs Flat RAG Evaluation Results

Báo cáo so sánh chi tiết hiệu năng giữa **Flat RAG** (LangChain + ChromaDB) và **GraphRAG** (NodeRAG) dựa trên 20 câu hỏi thử nghiệm từ bộ dữ liệu U.S. Electric Vehicle (20 tài liệu đầu tiên).

## Tóm tắt hiệu năng (Performance Summary)

| Chỉ số | Flat RAG | GraphRAG (NodeRAG) |
|---|---|---|
| Số lượng câu hỏi | {len(QUESTIONS)} | {len(QUESTIONS)} |
| Thời gian phản hồi trung bình | {avg_flat_time:.2f} giây | {avg_graph_time:.2f} giây |
| Embedding Model | {"text-embedding-3-small" if OPENAI_API_KEY else "Mock (Local Hashing)"} | {"text-embedding-3-small" if OPENAI_API_KEY else "Mock (Local Hashing)"} |
| LLM Model | `{DEEPSEEK_MODEL_NAME}` (DeepSeek) | `{DEEPSEEK_MODEL_NAME}` (DeepSeek) |

## Bảng so sánh kết quả chi tiết

| ID | Câu hỏi | Câu trả lời Flat RAG | Thời gian (Flat) | Câu trả lời GraphRAG | Thời gian (Graph) |
|---|---|---|---|---|---|
"""
    for r in results:
        # Escape markdown table characters
        q_esc = r["question"].replace("|", "\\|")
        flat_esc = r["flat_response"].replace("\n", " ").replace("|", "\\|")[:250] + "..." if len(r["flat_response"]) > 250 else r["flat_response"].replace("\n", " ").replace("|", "\\|")
        graph_esc = r["graph_response"].replace("\n", " ").replace("|", "\\|")[:250] + "..." if len(r["graph_response"]) > 250 else r["graph_response"].replace("\n", " ").replace("|", "\\|")
        
        md_content += f"| {r['id']} | {q_esc} | {flat_esc} | {r['flat_time']:.2f}s | {graph_esc} | {r['graph_time']:.2f}s |\n"

    with open(EVAL_RESULTS_MD, "w", encoding="utf-8") as f_md:
        f_md.write(md_content)
    print(f"Saved Markdown report to '{EVAL_RESULTS_MD}'")
    print("\nBenchmark successfully finished!")

if __name__ == "__main__":
    main()
