"""
Interactive CLI Runner for the Upgraded Indian Legal RAG Pipeline.
Uses SQLite + Qdrant + BM25 + GuardedHyDE + Groq->Ollama Fallback.
"""

from generator import Generator
from guarded_hyde import GuardedHyDERetriever
from indexing import HybridIndexer
from llm_client import LLMRouter
from reranker import DocumentReranker
from retriever import HybridRetriever


def main():
    indexer = HybridIndexer()
    if not indexer.load_indexes():
        print("No local index found. Run `python build_unified_index.py` first.")
        return

    retriever = HybridRetriever(indexer)
    reranker = DocumentReranker()
    llm_router = LLMRouter()
    generator = Generator(llm_router=llm_router)
    pipeline = GuardedHyDERetriever(
        retriever=retriever,
        reranker=reranker,
        concept_generator=llm_router.as_concept_generator(),
        min_relevance_threshold=0.0,
    )

    print("Legal RAG CLI Ready (Groq primary -> Ollama fallback). Type 'exit' to quit.")
    while True:
        query = input("\nAsk a legal question or enter a doc/header (e.g. Mh-02 online src): ").strip()
        if query.lower() in {"exit", "q", "quit"}:
            break
        if not query:
            continue

        result = pipeline.search_and_verify(query, top_k=10, top_n=3)
        if result["matched_docs"]:
            print("\nMatched PDFs:")
            for m in result["matched_docs"]:
                print(f"  - {m['display_name']} ({m['file_name']}) -> {m['pdf_url']}")

        if result["denied"]:
            print(f"\n[DENIED - {result['reason']}]: {result['answer']}")
            continue

        docs = result["documents"]
        if not docs:
            continue

        ctx = generator.format_context(docs)
        messages = generator.build_prompt(ctx, query, matched_docs=result["matched_docs"])
        res = generator.generate_answer(messages)
        print(f"\n=== RESPONSE [{res.provider}:{res.model}] ===")
        print(res.content)


if __name__ == "__main__":
    main()
