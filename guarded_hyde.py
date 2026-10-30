import re
from typing import List, Dict, Tuple
import ollama

class GuardedHyDERetriever:                                              
    """                                                                  
    Production-grade Guarded HyDE and Confidence Threshold Gate.         
    1. Bypasses HyDE on exact citations to prevent drift.                
    2. Uses concept-only HyDE generation for layperson queries.          
    3. Fuses HyDE search with original query search (Dual-Path RRF).     
    4. Evaluates Cross-Encoder confidence: strictly DENIES queries       
       when no relevant legal statutes exist in the database.            
    """                                                                  
                                                                         
    def __init__(                                                        
        self,                                                            
        retriever,                                                       
        reranker,                                                        
        ollama_model: str = "llama3.1",                                  
        min_relevance_threshold: float = 0.5                             
    ):                                                                   
        self.retriever = retriever                                       
        self.reranker = reranker                                         
        self.indexer = retriever.indexer                                 
        self.ollama_model = ollama_model                                 
        self.min_relevance_threshold = min_relevance_threshold           
                                                                         
        # Regex to detect if query already has exact statutory citations 
        self.citation_pattern = re.compile(                              
            r"(?:sections?|secs?\.?|u/s|articles?|arts?\.?|order\s+\w+\s+rule)\s*\d+[A-Z]?",                                                        
            re.IGNORECASE                                                
        )                                                                
        self.act_pattern = re.compile(                                   
            r"\b(?:it act|ipc|bns|crpc|bnss|cpc|constitution|arbitration|marriage)\b",                                                              
            re.IGNORECASE                                                
        )                                                                
                                                                         
    # -----------------------------------------------------------------  
    # STEP 1: CITATION GATEKEEPER                                        
    # -----------------------------------------------------------------  
    def has_exact_citation(self, query: str) -> bool:                    
        """Checks if the query already pinpoints an exact legal section or act."""                                                                 
        return bool(self.citation_pattern.search(query) or self.act_pattern.search(query))                                                 
                                                                         
    # -----------------------------------------------------------------  
    # STEP 2: CONCEPT-ONLY HyDE GENERATOR (No Fake Sections!)            
    # -----------------------------------------------------------------  
    def generate_hypothetical_legal_concepts(self, layperson_query: str) -> str:                                                                    
        """                                                              
        Generates statutory legal terminology and doctrines for a layperson story.                                                           
        Strictly instructed NOT to invent fake section numbers or penalties.                                                                 
        """                                                              
        system_instruction = (                                           
            "You are an Indian Legal Conceptual Expert. "                
            "Given a citizen's factual dispute or query, list the formal Indian legal concepts, "                                                   
            "doctrines, rights, and statutory terminology that govern this subject matter.\n"                                                    
            "CRITICAL RULES:\n"                                          
            "1. DO NOT invent or mention specific section numbers or penalty durations.\n"                                                      
            "2. Only provide the legal keywords, definitions, and statutory subject matter in 2-3 sentences."                                
        )                                                                
                                                                         
        user_prompt = f"Factual Query: {layperson_query}\nApplicable Legal Concepts & Terminology:"                                             
                                                                         
        try:                                                             
            response = ollama.chat(                                      
                model=self.ollama_model,                                 
                messages=[                                               
                    {"role": "system", "content": system_instruction},   
                    {"role": "user", "content": user_prompt}             
                ],                                                       
                options={"temperature": 0.1, "num_predict": 120}         
            )                                                            
            hyde_text = response["message"]["content"].strip()           
            print(f" -> Guarded HyDE generated concepts: {hyde_text[:120]}...")                                                     
            return hyde_text                                             
        except Exception as e:                                           
            print(f" -> Ollama HyDE generation skipped ({e}). Falling back to original query.")                                                  
            return layperson_query                                       
                                                                         
    # -----------------------------------------------------------------  
    # STEP 3: DUAL-PATH RETRIEVAL (Original Query + HyDE Fusion)         
    # -----------------------------------------------------------------  
    def retrieve_with_guarded_hyde(self, query: str, top_k: int = 10) -> Tuple[List[Dict], bool]:                                                   
        """                                                              
        Retrieves parent statutory sections using Guarded HyDE.          
        Returns: (candidate_documents, was_hyde_used)                    
        """                                                              
        # Rule 1: If exact citation exists, BYPASS HyDE completely!      
        if self.has_exact_citation(query):                               
            print(" -> Exact citation detected: Bypassing HyDE to guarantee zero drift.")                                                    
            docs = self.retriever.retrieve(query, top_k=top_k)           
            return docs, False                                           
                                                                         
        # Rule 2: For layperson queries, generate concept-only text      
        hyde_concept_text = self.generate_hypothetical_legal_concepts(query)                                
                                                                         
        # Dual Search:                                                   
        # Path A: Original query search (BM25 + FAISS) - acts as our anchor                                                                     
        docs_original = self.retriever.retrieve(query, top_k=top_k)      
                                                                         
        # Path B: HyDE concept search in dense FAISS                     
        # We encode the HyDE concept text and search child vectors       
        query_vector = self.indexer.dense_encoder.encode([hyde_concept_text], convert_to_numpy=True)                         
        
        import faiss                                                     
        faiss.normalize_L2(query_vector)                                 
        distances, dense_top_2d = self.indexer.faiss_index.search(query_vector, min(top_k * 3, 30))                                   
                                                                         
        # Resolve HyDE child hits back to parents                        
        child_docs = getattr(self.indexer, "child_documents", []) or self.indexer.documents                                                     
        parent_map = getattr(self.indexer, "parent_documents", {})       
                                                                         
        hyde_parents = {}                                                
        for rank, child_idx in enumerate(dense_top_2d[0]):               
            if child_idx < 0 or child_idx >= len(child_docs):            
                continue                                                 
            pid = child_docs[child_idx].get("parent_id")                 
            if pid and pid in parent_map and pid not in hyde_parents:    
                hyde_parents[pid] = dict(parent_map[pid])                
                                                                         
        # Fuse Path A (Original) and Path B (HyDE) without duplicates    
        combined_pool = {}                                               
        # Original query hits get priority                               
        for doc in docs_original:                                        
            pid = doc.get("id") or str(doc)                              
            combined_pool[pid] = doc                                     
                                                                         
        # Add HyDE hits                                                  
        for pid, doc in hyde_parents.items():                            
            if pid not in combined_pool:                                 
                combined_pool[pid] = doc                                 
                                                                         
        fused_candidates = list(combined_pool.values())[:top_k]          
        return fused_candidates, True                                    
                                                                         
    # -----------------------------------------------------------------  
    # STEP 4: THE CONFIDENCE DENIAL GATE (Zero Hallucination)            
    # -----------------------------------------------------------------  
    def search_and_verify(self, query: str, top_n: int = 3) -> Dict:     
        """                                                              
        Executes Guarded HyDE retrieval and verifies Cross-Encoder confidence.                                                                
        If no relevant acts exist, DENIES the query immediately without calling the LLM.                                                           
        """                                                              
        # 1. Retrieve candidates via Guarded HyDE                        
        candidate_docs, used_hyde = self.retrieve_with_guarded_hyde(query, top_k=10)                                                                  
                                                                         
        if not candidate_docs:                                           
            return {                                                     
                "denied": True,                                          
                "reason": "EMPTY_RETRIEVAL",                             
                "answer": "I could not find any statutory provisions in the indexed legal database matching your query.",                          
                "documents": []                                          
            }                                                            
                                                                         
        # 2. Re-rank using Cross-Encoder to evaluate true semantic relevance                                                                  
        scored_pairs = [[query, doc.get("text", "")] for doc in candidate_docs]                                                            
        raw_scores = self.reranker.reranker.predict(scored_pairs)        
                                                                         
        scored_docs = list(zip(raw_scores, candidate_docs))              
        scored_docs.sort(key=lambda x: x[0], reverse=True)               
                                                                         
        top_score = scored_docs[0][0]                                    
        print(f" -> Top Cross-Encoder Relevance Score: {top_score:.4f} (Threshold: {self.min_relevance_threshold})")                              
                                                                         
        # 3. CONFIDENCE DENIAL CHECK                                     
        if top_score < self.min_relevance_threshold:                     
            print(" -> Score is BELOW confidence threshold. Refusing to hallucinate. DENYING query.")                                              
            return {                                                     
                "denied": True,                                          
                "reason": "LOW_CONFIDENCE_THRESHOLD",                    
                "top_score": float(top_score),                           
                "answer": (                                              
                    "I could not find relevant statutory provisions or legal sections in the database "                                           
                    "matching your description. Please provide more specific factual details, or mention "                                     
                    "the specific Bare Act or Section name."             
                ),                                                       
                "documents": []                                          
            }                                                            
                                                                         
        # 4. If approved, return verified top-N chunks                   
        verified_docs = [doc for score, doc in scored_docs[:top_n]]      
        return {                                                         
            "denied": False,                                             
            "used_hyde": used_hyde,                                      
            "top_score": float(top_score),                               
            "documents": verified_docs                                   
        }                                                                
                                                                         
                                                                         
# =====================================================================  
# VERIFICATION RUNNER                                                    
# =====================================================================  
if __name__ == "__main__":                                               
    from indexing import HybridIndexer                                   
    from retriever import HybridRetriever                                
    from reranker import DocumentReranker                                
                                                                         
    print("=== Loading Database and Models ===")                         
    indexer = HybridIndexer()                                            
    indexer.load_indexes("db/")                                          
                                                                         
    retriever = HybridRetriever(indexer)                                 
    reranker = DocumentReranker()                                        
                                                                         
    pipeline = GuardedHyDERetriever(                                     
        retriever=retriever,                                             
        reranker=reranker,                                               
        ollama_model="llama3.1",                                         
        min_relevance_threshold=0.5                                      
    )                                                                    
                                                                         
    print("\n" + "="*60)                                                 
    print("TEST 1: Exact Citation (HyDE must be BYPASSED)")              
    res1 = pipeline.search_and_verify("What is the punishment under Section 66A of IT Act?")                                                   
    print(f"Denied: {res1['denied']}, Used HyDE: {res1.get('used_hyde')}, Docs: {len(res1['documents'])}")                                           
                                                                         
    print("\n" + "="*60)                                                 
    print("TEST 2: Layperson Story (HyDE must run concept expansion)")   
    res2 = pipeline.search_and_verify("Someone sent malicious software and destroyed my business files on computer")                              
    print(f"Denied: {res2['denied']}, Used HyDE: {res2.get('used_hyde')}, Docs: {len(res2['documents'])}")                                           
                                                                         
    print("\n" + "="*60)                                                 
    print("TEST 3: Vague / Non-Legal Query (Must be DENIED immediately)")
    res3 = pipeline.search_and_verify("My friend was very annoying today and did not share food")
    print(f"Denied: {res3['denied']}, Reason: {res3.get('reason')}")     
    print(f"Response: {res3['answer']}")