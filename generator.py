import ollama # The official Python client for local LLMs

class Generator:

    def format_context(self,retrieved_chunks):
        """
        Takes the top chunks returned from FAISS/BM25 and formats them 
        into a structured string block, injecting our hard-earned metadata.
        """
        context_text = ""
        for idx, chunk in enumerate(retrieved_chunks):
            meta = chunk.get("metadata", {})
            file_name=meta.get("File_Name","Unknown File")
            chapter = meta.get("Chapter", "Unknown Chapter")
            topic = meta.get("Topic", "Unknown Topic")
            section = meta.get("Section", "Unknown Section")
            page_number=meta.get("page_number","Unknown Page")
            text = chunk.get("text", "")
            
            # We explicitly label the citations so the LLM can reference them
            context_text += f"--- Document {idx + 1} ---\n"
            context_text += f"[Citation: File Name: {file_name}, Page: {page_number} | Chapter: {chapter}, Topic: {topic}, Section: {section}]\n"
            context_text += f"{text}\n\n"
            
        return context_text

    def build_prompt(self,context, user_query):
        """
        Constructs the strict Prompt template to prevent legal hallucinations.
        Modern LLMs use a "Messages" array (System + User).
        """
        system_prompt = (
            "You are an expert Indian Legal Assistant. Answer the user's question "
            "using ONLY the provided legal context below. "
            "If the answer is not contained in the context, say 'I cannot answer this "
            "based on the provided legal text.' Do not use outside knowledge. "
            "Always cite the Chapter and Section numbers in your response based on the citations provided."
            "CRITICAL CITATION RULE:"
            "At the end of your answer or relevant sentences, cite the source using the exact format:[Citation: <file_name>, Page <page_number>, Section <section>]"
        )
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {user_query}"}
        ]
        return messages

    def generate_answer(self,messages, model_name="llama3"):
        """
        Sends the prompt to a local LLM running via Ollama.
        """
        print(f"Generating answer using {model_name}...")
        
        # The .chat() method handles the multi-turn conversational format
        response = ollama.chat(
            model=model_name,
            messages=messages
        )
        
        return response['message']['content']