from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
import subprocess
import json
import os
import argparse
from openai import OpenAI as OpenAIClient
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).parent.parent / '.env'
load_dotenv(dotenv_path=env_path)

class BybitRAGSystem:
    def __init__(self, model_provider="ollama", openai_model="gpt-4.5-turbo"):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vector_store = Chroma(
            persist_directory="data/bybit_vector_db",
            embedding_function=self.embeddings
        )

        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": 3}
        )

        self.prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""
            You are a helpful assistant for Bybit API documentation.
            Use the following context to answer the question. If you don't know the answer, say you don't know.

            Context: {context}

            Question: {question}

            Answer: """
        )

        self.model_provider = model_provider.lower()
        self.openai_model = openai_model
        if self.model_provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY not found in environment for model_provider='openai'")
            self.openai_client = OpenAIClient(api_key=api_key)

    def query_ollama(self, prompt):
        """Query Ollama locally running Phi-2 model"""
        try:
            result = subprocess.run(
                ['ollama', 'run', 'phi', prompt],
                capture_output=True,
                text=True,
                timeout=30
            )
            return result.stdout.strip()
        except Exception as e:
            return f"Error querying model: {e}"

    def query_openai(self, prompt):
        """Query OpenAI Chat Completions (supports new openai>=1.0.0 and legacy)"""
        try:
            resp = self.openai_client.chat.completions.create(
                model=self.openai_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1024,
                temperature=0.0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return f"Error querying OpenAI: {e}"

    def ask_question(self, question):
        relevant_docs = self.vector_store.similarity_search(question, k=3)
        context = "\n\n".join([doc.page_content for doc in relevant_docs])

        prompt = self.prompt_template.format(
            context=context,
            question=question
        )

        if self.model_provider == "openai":
            answer = self.query_openai(prompt)
        else:
            answer = self.query_ollama(prompt)

        return {
            "question": question,
            "answer": answer,
            "sources": [doc.metadata for doc in relevant_docs]
        }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bybit RAG query runner")
    parser.add_argument(
        "--model",
        choices=["ollama", "openai"],
        default="ollama",
        help="Which model backend to use: local ollama or openai (requires OPENAI_API_KEY)"
    )
    parser.add_argument(
        "--openai-model",
        default="gpt-3.5-turbo",
        help="OpenAI model name to use when --model openai (default: gpt-3.5-turbo)"
    )
    args = parser.parse_args()

    rag_system = BybitRAGSystem(model_provider=args.model, openai_model=args.openai_model)

    question = "How do I process snapshot and delta messages when trading spread via websocket?"
    result = rag_system.ask_question(question)
    
    print("Question:", result["question"])
    print("Answer:", result["answer"])
    print("\nSources:")
    for source in result["sources"]:
        title = source.get("title") if isinstance(source, dict) else None
        url = source.get("url") if isinstance(source, dict) else None
        if title and url:
            print(f"- {title} ({url})")
        else:
            print(f"- {source}")