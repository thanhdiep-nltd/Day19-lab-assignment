import os
import shutil
import json
from dotenv import load_dotenv
import langextract as lx
from langextract.factory import ModelConfig

# Load environment variables
load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    print("[WARNING] DEEPSEEK_API_KEY not found in .env. Example extraction might fail.")

# Constants
DATASET_DIR = "dataset"
SUBSET_DIR = "dataset_subset"
TRIPLES_OUTPUT_FILE = "extracted_triples.json"
NUM_FILES = 70

def prepare_dataset_subset():
    """Copy all 70 files from dataset/ to dataset_subset/"""
    print(f"Preparing dataset subset in '{SUBSET_DIR}'...")
    if os.path.exists(SUBSET_DIR):
        shutil.rmtree(SUBSET_DIR)
    os.makedirs(SUBSET_DIR)

    # Get sorted list of files in dataset directory
    all_files = sorted(
        [f for f in os.listdir(DATASET_DIR) if f.startswith("doc_") and f.endswith(".txt")],
        key=lambda x: int(x.split("_")[1].split(".")[0])
    )

    subset_files = all_files[:NUM_FILES]
    for file_name in subset_files:
        src = os.path.join(DATASET_DIR, file_name)
        dst = os.path.join(SUBSET_DIR, file_name)
        shutil.copy(src, dst)
        print(f"Copied {file_name} -> {SUBSET_DIR}")
    
    print(f"Successfully copied {len(subset_files)} files to '{SUBSET_DIR}'.\n")
    return subset_files

def extract_triples_from_text(text, doc_name):
    """Use LangExtract with DeepSeek API to extract triples from a text chunk"""
    prompt = (
        "Extract entities and their relationships from the text. "
        "Format each relationship as a triple: (Entity1, RELATION_TYPE, Entity2). "
        "Use UPPERCASE for RELATION_TYPE (e.g., FOUNDED_BY, PARTNERED_WITH, INVESTED_IN, LOCATED_IN, DEVELOPED). "
        "Keep the entities and relations short and precise. Do not extract duplicate triples."
    )

    examples = [
        lx.data.ExampleData(
            text="OpenAI was founded by Sam Altman and Elon Musk in 2015. Microsoft invested $10 billion in it.",
            extractions=[
                lx.data.Extraction(extraction_class="triple", extraction_text="(OpenAI, FOUNDED_BY, Sam Altman)"),
                lx.data.Extraction(extraction_class="triple", extraction_text="(OpenAI, FOUNDED_BY, Elon Musk)"),
                lx.data.Extraction(extraction_class="triple", extraction_text="(OpenAI, FOUNDED_IN, 2015)"),
                lx.data.Extraction(extraction_class="triple", extraction_text="(Microsoft, INVESTED_IN, OpenAI)"),
            ]
        ),
        lx.data.ExampleData(
            text="Tesla produces electric vehicles. Its CEO Elon Musk announced a new Gigafactory in Texas.",
            extractions=[
                lx.data.Extraction(extraction_class="triple", extraction_text="(Tesla, PRODUCES, Electric Vehicles)"),
                lx.data.Extraction(extraction_class="triple", extraction_text="(Elon Musk, IS_CEO_OF, Tesla)"),
                lx.data.Extraction(extraction_class="triple", extraction_text="(Tesla, LOCATED_IN, Texas)"),
                lx.data.Extraction(extraction_class="triple", extraction_text="(Elon Musk, ANNOUNCED, Gigafactory)"),
            ]
        )
    ]

    try:
        DEEPSEEK_MODEL_NAME = os.getenv("DEEPSEEK_MODEL_NAME", "deepseek-chat")
        DEEPSEEK_API_BASE = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1")
        
        # Configuration for DeepSeek API via OpenAI-compatibility layer
        config = ModelConfig(
            model_id=DEEPSEEK_MODEL_NAME,
            provider="openai",
            provider_kwargs={
                "api_key": DEEPSEEK_API_KEY,
                "base_url": DEEPSEEK_API_BASE
            }
        )

        result = lx.extract(
            text_or_documents=text,
            prompt_description=prompt,
            examples=examples,
            config=config,
            use_schema_constraints=False
        )

        # Filter and parse extractions
        triples = []
        print(f"  [DEBUG] Raw extractions count: {len(result.extractions)}")
        for e in result.extractions:
            text_val = e.extraction_text.strip()
            print(f"  [DEBUG] Extracted: {text_val} (Grounded: {e.char_interval is not None})")
            # Expecting format (Subject, Relation, Object)
            if text_val.startswith("(") and text_val.endswith(")"):
                parts = [p.strip() for p in text_val[1:-1].split(",")]
                if len(parts) == 3:
                    triples.append({
                        "subject": parts[0],
                        "relation": parts[1],
                        "object": parts[2],
                        "source_doc": doc_name
                    })
        return triples
    except Exception as err:
        print(f"Error extracting from {doc_name}: {err}")
        return []

def main():
    # 1. Prepare subset
    subset_files = prepare_dataset_subset()

    if not DEEPSEEK_API_KEY:
        print("[ERROR] Cannot run extraction without DEEPSEEK_API_KEY. Please configure the .env file first.")
        return

    # 2. Extract triples for each file
    all_extracted_triples = []
    
    for file_name in subset_files:
        file_path = os.path.join(SUBSET_DIR, file_name)
        print(f"Processing {file_name}...")
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        # Take the "Full Content:" part if it exists, otherwise use all content
        if "Full Content:" in content:
            text_to_process = content.split("Full Content:")[1].strip()
        else:
            text_to_process = content.strip()
        
        # Chunk text if too large (DeepSeek handles large contexts well, but chunking is safer)
        # We will process the first 3000 characters as a representative sample to avoid token exhaustion
        sample_text = text_to_process[:3000]
        
        triples = extract_triples_from_text(sample_text, file_name)
        print(f"Extracted {len(triples)} triples from {file_name}.")
        for t in triples:
            print(f"  -> {t['subject']} --[{t['relation']}]--> {t['object']}")
        
        all_extracted_triples.extend(triples)
        print("-" * 50)

    # 3. Save to output JSON
    with open(TRIPLES_OUTPUT_FILE, "w", encoding="utf-8") as out_f:
        json.dump(all_extracted_triples, out_f, indent=4, ensure_ascii=False)
    
    print(f"\nSuccessfully saved {len(all_extracted_triples)} triples to '{TRIPLES_OUTPUT_FILE}'.")

if __name__ == "__main__":
    main()
