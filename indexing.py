import os
import pickle
import numpy as np
from rank_bm25 import BM25Okapi
import faiss
from sentence_transformers import SentenceTransformer

class HybridIndexer:
    def __init__(self, dense_model_name: str = "BAAI/bge-small-en-v1.5"):
        self.dense_encoder = SentenceTransformer(dense_model_name)
        self.faiss_index = None
        self.bm25_index = None
        self.documents = [] 
        self.parent_documents = {}
        self.child_documents = []

    def build_indexes(self, data):
        """
        Builds BM25 and FAISS indexes over fine-grained Child Chunks,
        while maintaining the Parent Documents map for grounded context reconstruction.
        Accepts either a dict {'parents': ..., 'children': ...} or a legacy list of docs.
        """
        if isinstance(data, dict) and "parents" in data and "children" in data:
            self.parent_documents = data["parents"]
            self.child_documents = data["children"]
            self.documents = list(data["parents"].values())
            index_targets = self.child_documents
        else:
            self.documents = data
            self.child_documents = data
            self.parent_documents = {doc.get("id", str(i)): doc for i, doc in enumerate(data)}
            index_targets = data
        
        texts = [doc["text"] for doc in index_targets]
        
        # 1. Sparse BM25 Index over child texts
        tokenized_texts = [text.lower().split() for text in texts]
        self.bm25_index = BM25Okapi(tokenized_texts)

        # 2. Dense Vector Index over child texts
        dense_embedding = self.dense_encoder.encode(texts, convert_to_numpy=True)
        dimension = dense_embedding.shape[1]
        
        self.faiss_index = faiss.IndexFlatIP(dimension)
        faiss.normalize_L2(dense_embedding)
        
        self.faiss_index.add(dense_embedding) 
        print(f"-> Indexed {len(index_targets)} Child Chunks in BM25 & FAISS (backed by {len(self.parent_documents)} Parent Sections).")

    def save_indexes(self, save_dir: str = "db/"):
        os.makedirs(save_dir, exist_ok=True)
        
        faiss.write_index(self.faiss_index, os.path.join(save_dir, "dense.faiss"))
        
        with open(os.path.join(save_dir, "sparse_and_docs.pkl"), "wb") as f:
            pickle.dump({
                "bm25": self.bm25_index,
                "docs": self.documents,
                "parent_docs": self.parent_documents,
                "child_docs": self.child_documents
            }, f)

    def load_indexes(self, save_dir: str = "db/"):
        self.faiss_index = faiss.read_index(os.path.join(save_dir, "dense.faiss"))
        
        with open(os.path.join(save_dir, "sparse_and_docs.pkl"), "rb") as f: 
            data = pickle.load(f)
            self.bm25_index = data["bm25"]
            self.documents = data.get("docs", [])
            self.parent_documents = data.get("parent_docs", {})
            self.child_documents = data.get("child_docs", [])
            
            # Backwards compatibility
            if not self.parent_documents and self.documents:
                self.parent_documents = {doc.get("id", str(i)): doc for i, doc in enumerate(self.documents)}
            if not self.child_documents and self.documents:
                self.child_documents = self.documents
            
        print(f"Indexes loaded successfully: {len(self.parent_documents)} parent sections, {len(self.child_documents)} child chunks.")






        