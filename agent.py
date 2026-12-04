"""Minimal local agent loop: retrieve with RAG, optionally call tools, then generate a grounded answer.

Uses a small open model via transformers for generation when available.
Falls back to a simple template if the model cannot be loaded.
Includes cleaner answer extraction and provenance logging.
"""

from .rag import LocalRAG
from .tools import compute_flux_stats, check_energy_balance
from transformers import pipeline

class EOAgent:
    def __init__(self):
        self.rag = LocalRAG()
        try:
            self.generator = pipeline(
                "text-generation",
                model="Qwen/Qwen2.5-1.5B-Instruct",
                max_new_tokens=200,
                do_sample=False,
            )
            self.has_llm = True
        except Exception as e:
            print(f"Could not load local LLM ({e}). Falling back to template answers.")
            self.has_llm = False

    def answer(self, query: str) -> str:
        # 1. Retrieve relevant docs
        context_docs = self.rag.retrieve(query)
        context = "\n\n".join(context_docs)

        # Provenance: show what was retrieved
        print("=== Provenance ===")
        print(f"Query: {query}")
        print(f"Retrieved {len(context_docs)} document(s):")
        for i, doc in enumerate(context_docs, 1):
            preview = doc[:200].replace("\n", " ") + ("..." if len(doc) > 200 else "")
            print(f"  [{i}] {preview}")

        # 2. Simple tool decision
        tool_result = ""
        tool_used = None
        if any(w in query.lower() for w in ["stats", "statistics", "mean", "average", "summary"]):
            tool_result = compute_flux_stats()
            tool_used = "compute_flux_stats"
        elif "energy balance" in query.lower() or "residual" in query.lower():
            tool_result = check_energy_balance()
            tool_used = "check_energy_balance"
        elif "diurnal" in query.lower() or "hourly" in query.lower():
            from .tools import get_diurnal_summary
            tool_result = get_diurnal_summary()
            tool_used = "get_diurnal_summary"

        if tool_used:
            print(f"Tool used: {tool_used}")
        else:
            print("Tool used: None")
        print("==================\n")

        # 3. Generate answer
        if self.has_llm:
            prompt = f"""You are a careful scientific assistant for Earth observation questions.
Answer only from the provided context and tool results. If the information is not present, say so.
Do not invent details.

Context:
{context}

Tool results:
{tool_result}

Question: {query}

Answer:"""
            full_output = self.generator(prompt)[0]["generated_text"]
            # Cleaner extraction: take only the text after the last "Answer:"
            if "Answer:" in full_output:
                answer = full_output.split("Answer:")[-1].strip()
            else:
                answer = full_output[len(prompt):].strip()
            return answer
        else:
            return (
                f"Retrieved context:\n{context}\n\n"
                f"Tool results:\n{tool_result or 'None'}\n\n"
                f"(Local LLM not loaded.)"
            )

if __name__ == "__main__":
    agent = EOAgent()
    print(agent.answer("What quality flags should I use for AmeriFlux heat flux data?"))
    print("\n" + "="*60 + "\n")
    print(agent.answer("Give me sample flux statistics and check energy balance."))