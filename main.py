from injection import Ingestion
from indexing import HybridIndexer
from retriever import HybridRetriever
from reranker import DocumentReranker
from generator import Generator

ingestion=Ingestion()
indexer=HybridIndexer()
reranker=DocumentReranker()
generator=Generator()






def main():
    # --- PHASE 1: LOAD ONCE ---
    folder_path = "law books/" # Your PDF folder
    print("[1/3] Parsing PDFs and building metadata chunks...")
    documents = ingestion.load_and_parse_folder(folder_path)
    
    print("[2/3] Building FAISS and BM25 indices...")
    indexer.build_indexes(documents)
    
    retriever = HybridRetriever(indexer)
    print("[3/3] System ready for queries.")
    print("---------------------------------")
    
    # --- PHASE 2: INTERACTIVE CHAT LOOP ---
    while True:
        # 1. Get the typed input
        active_query = input("\nAsk a legal question (type 'exit' to quit): ").strip()
        
        # 2. Check for exit command
        if active_query.lower() in ['exit', 'q', 'quit']:
            break
        if not active_query:
            continue
            
        try:
            # 3. Pass active_query to ALL components
            print(f"\nSearching for: '{active_query}'...")
            raw_docs = retriever.retrieve(active_query, top_k=10)
            best_docs = reranker.rerank(active_query, raw_docs, top_k=3)
            
            context_string = generator.format_context(best_docs)
            messages = generator.build_prompt(context_string, active_query)
            
            answer = generator.generate_answer(messages, model_name="llama3")
            
            print("\n=== RESPONSE ===")
            print(answer)
            
        except Exception as e:
            print(f"Error processing query: {e}")

if __name__ == "__main__":
    main()