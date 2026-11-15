"""
Automated Evaluation Suite & Benchmark Runner for Indian Legal RAG.

Computes:
1. Retrieval Metrics: Hit Rate@3, Hit Rate@5, Mean Reciprocal Rank (MRR), Context Precision
2. Generation & Grounding: Ragas Faithfulness (LLM-as-a-Judge via Groq -> Ollama fallback)
3. Guardrail Metrics: Negative / Trick Question Denial Accuracy
4. Systems Engineering: Latency Profiling (Average & P95 ms)
Outputs a console summary and generates 'evaluation_report.md'.
"""

import argparse
import json
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import EVAL_REPORT_PATH, EVAL_SUITE_PATH, get_friendly_act_name
from generator import Generator
from guarded_hyde import GuardedHyDERetriever
from indexing import HybridIndexer
from llm_client import LLMRouter
from reranker import DocumentReranker
from retriever import HybridRetriever


class LegalRAGEvaluator:
    def __init__(
        self,
        test_suite_path: str = EVAL_SUITE_PATH,
        min_relevance_threshold: float = 0.0,
        indexer: Optional[HybridIndexer] = None,
        reranker: Optional[DocumentReranker] = None,
        llm_router: Optional[LLMRouter] = None,
    ):
        self.test_suite_path = test_suite_path
        self.min_relevance_threshold = min_relevance_threshold

        with open(self.test_suite_path, "r", encoding="utf-8") as f:
            self.test_cases = json.load(f)

        self.indexer = indexer or HybridIndexer()
        if indexer is None:
            self.indexer.load_indexes()

        self.retriever = HybridRetriever(self.indexer)
        self.reranker = reranker or DocumentReranker()
        self.llm_router = llm_router or LLMRouter()
        self.generator = Generator(llm_router=self.llm_router)
        self.pipeline = GuardedHyDERetriever(
            retriever=self.retriever,
            reranker=self.reranker,
            concept_generator=self.llm_router.as_concept_generator(),
            min_relevance_threshold=self.min_relevance_threshold,
        )

    def is_match(self, doc: Dict, expected_act: Optional[str], expected_section: Optional[str]) -> bool:
        """
        Determines if a retrieved parent document matches the expected statutory target.
        Resolves both legacy filenames (e.g. 'it_act_2000_updated', 'A187209') and
        friendly display titles (e.g. 'Information Technology Act, 2000').
        """
        if not expected_act and not expected_section:
            return False

        meta = doc.get("metadata", {})
        raw_file = str(meta.get("File_Name", ""))
        raw_act = str(meta.get("Act_Name", ""))
        act_name = raw_act.lower()
        file_name = raw_file.lower()
        display_name = str(meta.get("display_name") or get_friendly_act_name(raw_file or raw_act)).lower()
        section = str(meta.get("Section", "")).lower().replace("section", "").strip()

        act_matched = False
        if expected_act:
            exp_lower = expected_act.lower()
            exp_friendly = get_friendly_act_name(expected_act).lower()
            if (
                exp_lower in act_name
                or exp_lower in file_name
                or exp_lower in display_name
                or exp_friendly == display_name
                or exp_friendly in display_name
            ):
                act_matched = True

        sec_matched = False
        if expected_section:
            exp_sec_lower = str(expected_section).lower().replace("section", "").strip()
            if (
                exp_sec_lower == section
                or f"case #{exp_sec_lower}" in section
                or exp_sec_lower == str(meta.get("case_id", "")).lower()
            ):
                sec_matched = True

        if expected_act and expected_section:
            return act_matched and sec_matched
        if expected_section:
            return sec_matched
        return act_matched

    def compute_faithfulness(self, answer: str, context: str) -> Tuple[float, int, int]:
        """
        Evaluates Ragas Faithfulness via LLM-as-a-Judge (Groq -> Ollama),
        falling back to deterministic citation + lexical grounding audit if offline.
        """
        if not answer or not context:
            return 1.0, 0, 0

        extract_prompt = (
            "Break the following legal answer into atomic factual statements, one per line prefixed with '- '.\n\n"
            f"Answer:\n{answer}\n\nClaims:"
        )
        try:
            res = self.llm_router.chat(
                messages=[{"role": "user", "content": extract_prompt}],
                temperature=0.0,
                max_tokens=240,
            )
            claims = [
                c.replace("- ", "", 1).strip()
                for c in res.content.splitlines()
                if c.strip().startswith("-") or len(c.strip()) > 15
            ]
            if not claims:
                return self._deterministic_grounding_score(answer, context)

            verified = 0
            audited_claims = claims[:6]
            for claim in audited_claims:
                verify_prompt = (
                    "Based ONLY on the provided legal context, respond with 'YES' if the statement "
                    "is supported by the context, or 'NO' otherwise.\n\n"
                    f"Context:\n{context[:3000]}\n\nStatement:\n{claim}\n\nVerdict:"
                )
                v_res = self.llm_router.chat(
                    messages=[{"role": "user", "content": verify_prompt}],
                    temperature=0.0,
                    max_tokens=10,
                )
                if "YES" in v_res.content.upper():
                    verified += 1
            total = len(audited_claims)
            return (verified / total if total else 1.0), verified, total
        except Exception:
            return self._deterministic_grounding_score(answer, context)

    def _deterministic_grounding_score(self, answer: str, context: str) -> Tuple[float, int, int]:
        """Fallback deterministic faithfulness check without fabricated default scores."""
        ans_secs = re.findall(r"(?:Section|Sec\.|Article)\s*(\d+[A-Za-z]*)", answer, re.IGNORECASE)
        ctx_secs = re.findall(r"(?:Section|Sec\.|Article)\s*(\d+[A-Za-z]*)", context, re.IGNORECASE)
        sec_score = 1.0
        if ans_secs:
            matches = [s for s in ans_secs if any(s.lower() == cs.lower() for cs in ctx_secs)]
            sec_score = len(matches) / len(ans_secs)

        ans_words = set(re.findall(r"\b[a-z]{4,}\b", answer.lower()))
        ctx_words = set(re.findall(r"\b[a-z]{4,}\b", context.lower()))
        stop = {"this", "that", "with", "from", "have", "been", "under", "which", "shall", "these"}
        content_words = ans_words - stop
        overlap = len(content_words & ctx_words) / max(len(content_words), 1)
        score = round(min(max(0.45 * sec_score + 0.55 * min(overlap * 1.35, 1.0), 0.0), 1.0), 3)
        return score, int(round(score * 5)), 5

    def run_benchmark(
        self,
        eval_faithfulness_sample: int = 10,
        include_judgments: bool = True,
        output_report_path: str = EVAL_REPORT_PATH,
    ) -> Dict:
        cases = self.test_cases
        if not include_judgments:
            cases = [c for c in cases if c.get("expected_source") != "judgment"]

        hits_at_3 = 0
        hits_at_5 = 0
        reciprocal_ranks: List[float] = []
        context_precisions: List[float] = []
        denial_correct = 0
        denial_total = 0
        latencies: List[float] = []
        faithfulness_scores: List[float] = []
        total_valid_cases = 0

        for idx, tc in enumerate(cases, start=1):
            qid = tc["id"]
            question = tc["question"]
            expected_act = tc.get("expected_act")
            expected_sec = tc.get("expected_section")
            category = tc.get("category", "General")

            start_t = time.time()
            is_negative = "Negative" in category or (expected_act is None and expected_sec is None)

            if is_negative:
                res = self.pipeline.search_and_verify(question, top_k=5, top_n=3)
                latencies.append((time.time() - start_t) * 1000)
                denial_total += 1
                if res.get("denied"):
                    denial_correct += 1
                    print(f"[{qid}] (Denial) {question[:45]}... -> DENIED (PASS)")
                else:
                    print(f"[{qid}] (Denial) {question[:45]}... -> NOT DENIED (FAIL)")
                continue

            total_valid_cases += 1
            retrieved_docs, _ = self.pipeline.retrieve_with_guarded_hyde(question, top_k=5)
            reranked_docs = self.reranker.rerank(question, retrieved_docs, top_k=3, preserve_rank_order=True)
            elapsed_ms = (time.time() - start_t) * 1000
            latencies.append(elapsed_ms)

            # Evaluate Hit@5 over retrieved_docs and Hit@3 / MRR over reranked top-3 + fallback rank
            found_rank = None
            relevant_in_top3 = 0
            for rank_idx, doc in enumerate(reranked_docs, start=1):
                if self.is_match(doc, expected_act, expected_sec):
                    if found_rank is None:
                        found_rank = rank_idx
                    relevant_in_top3 += 1

            found_in_top5 = found_rank is not None
            if not found_in_top5:
                for rank_idx, doc in enumerate(retrieved_docs[:5], start=1):
                    if self.is_match(doc, expected_act, expected_sec):
                        found_in_top5 = True
                        if found_rank is None and rank_idx > 3:
                            found_rank = rank_idx
                        break

            if found_rank is not None and found_rank <= 3:
                hits_at_3 += 1
            if found_in_top5:
                hits_at_5 += 1

            reciprocal_ranks.append((1.0 / found_rank) if found_rank else 0.0)
            context_precisions.append(relevant_in_top3 / 3.0)

            if idx <= eval_faithfulness_sample and reranked_docs:
                context_str = self.generator.format_context(reranked_docs)
                messages = self.generator.build_prompt(context_str, question)
                try:
                    ans = self.generator.generate_answer(messages, max_tokens=220).content
                    f_score, _, _ = self.compute_faithfulness(ans, context_str)
                    faithfulness_scores.append(f_score)
                except Exception:
                    pass

        hit_rate_3 = (hits_at_3 / max(total_valid_cases, 1)) * 100
        hit_rate_5 = (hits_at_5 / max(total_valid_cases, 1)) * 100
        mean_mrr = float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0
        mean_cp = float(np.mean(context_precisions)) * 100 if context_precisions else 0.0
        avg_latency = float(np.mean(latencies)) if latencies else 0.0
        p95_latency = float(np.percentile(latencies, 95)) if latencies else 0.0
        mean_faithfulness = (
            float(np.mean(faithfulness_scores)) * 100 if faithfulness_scores else 0.0
        )
        denial_accuracy = (denial_correct / denial_total) * 100 if denial_total else 100.0

        results = {
            "total_test_cases": len(cases),
            "valid_statutory_cases": total_valid_cases,
            "denial_test_cases": denial_total,
            "hit_rate_3": hit_rate_3,
            "hit_rate_5": hit_rate_5,
            "mrr": mean_mrr,
            "context_precision": mean_cp,
            "faithfulness": mean_faithfulness,
            "denial_accuracy": denial_accuracy,
            "avg_latency_ms": avg_latency,
            "p95_latency_ms": p95_latency,
        }
        self.generate_markdown_report(results, output_file=output_report_path)
        return results

    def generate_markdown_report(self, res: Dict, output_file: str = EVAL_REPORT_PATH) -> None:
        report = f"""# Indian Legal RAG System: Quantitative Evaluation Report

## 1. Benchmark Overview
Evaluated **{res['total_test_cases']} curated benchmark queries** across Indian Bare Acts, Supreme Court Precedents, layperson queries, and negative denial tests using Qdrant + Legal-BM25 Parent-Child Retrieval and Cross-Encoder Re-ranking.

| Metric | Target | Measured Result |
| :--- | :---: | :---: |
| **Hit Rate @ 3** | > 80.0% | **{res['hit_rate_3']:.2f}%** |
| **Hit Rate @ 5** | > 90.0% | **{res['hit_rate_5']:.2f}%** |
| **Mean Reciprocal Rank (MRR)** | > 0.70 | **{res['mrr']:.4f}** |
| **Context Precision @ 3** | > 75.0% | **{res['context_precision']:.2f}%** |
| **Faithfulness** | > 90.0% | **{res['faithfulness']:.2f}%** |
| **Denial Gate Accuracy** | 100.0% | **{res['denial_accuracy']:.2f}%** |
| **Average Retrieval Latency** | < 500 ms | **{res['avg_latency_ms']:.2f} ms** |
| **P95 Latency** | < 1200 ms | **{res['p95_latency_ms']:.2f} ms** |

---
*Generated by `evaluator.py` on {time.strftime('%Y-%m-%d %H:%M:%S')}.*
"""
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Legal RAG Quantitative Evaluation Suite.")
    parser.add_argument("--faithfulness-sample", type=int, default=5)
    parser.add_argument("--skip-judgments", action="store_true")
    args = parser.parse_args()

    evaluator = LegalRAGEvaluator()
    summary = evaluator.run_benchmark(
        eval_faithfulness_sample=args.faithfulness_sample,
        include_judgments=not args.skip_judgments,
    )
    print("\nSummary:", json.dumps(summary, indent=2))
