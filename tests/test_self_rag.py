"""
Unit Tests for Self-RAG Reflection Engine ([Retrieve], [ISREL], [ISSUP], [ISUSE]),
Corrective Query Rewriting, Post-Generation Self-Correction, and Legal Memo Export.
"""

import unittest

from self_rag import SelfRAGEngine, generate_legal_memo_markdown


class TestSelfRAGEngine(unittest.TestCase):
    def setUp(self):
        self.engine = SelfRAGEngine()
        self.sample_chunks = [
            {
                "id": "parent_sec43",
                "score": 0.88,
                "text": (
                    "Section 43. Penalty and compensation for damage to computer, computer system, etc. "
                    "If any person without permission of the owner accesses or damages a computer resource, "
                    "he shall be liable to pay damages by way of compensation to the person so affected."
                ),
                "metadata": {
                    "Act_Name": "Information Technology Act, 2000",
                    "Section": "43",
                    "File_Name": "Information_technology_act.pdf",
                    "page_number": 21,
                },
            }
        ]

    def test_retrieve_and_isrel_high_relevance(self):
        token = self.engine.evaluate_retrieve_token("What is the penalty under Section 43 of the IT Act?")
        self.assertEqual(token, "[Retrieve: Yes]")

        critique = self.engine.critique_relevance(
            "What is the compensation for computer damage under Section 43?",
            self.sample_chunks,
        )
        self.assertEqual(critique["token"], "[ISREL: Relevant]")
        self.assertFalse(critique["needs_rewrite"])

    def test_corrective_query_rewrite_loop_improves_retrieval(self):
        weak_initial = [
            {
                "id": "weak_doc",
                "score": 0.05,
                "text": "Preliminary short title and commencement.",
                "metadata": {"Act_Name": "IT Act", "Section": "1"},
            }
        ]

        def mock_second_pass(rewritten_q: str):
            self.assertIn("Section 43", rewritten_q)
            return self.sample_chunks

        fused_docs, meta = self.engine.retrieve_with_self_reflection(
            query="Someone did a cyber hack on my computer system",
            initial_docs=weak_initial,
            retrieve_and_rerank_fn=mock_second_pass,
            top_n=2,
        )
        self.assertTrue(meta["rewrite_triggered"])
        self.assertEqual(fused_docs[0]["id"], "parent_sec43")
        self.assertGreater(meta["final_top_score"], meta["initial_top_score"])

    def test_issup_fully_supported_vs_unverified_self_correction(self):
        grounded_answer = (
            "Under Section 43 of the Information Technology Act, 2000, any person who without permission "
            "damages a computer resource is liable to pay damages by way of compensation to the affected person."
        )
        audit_ok = self.engine.evaluate_support_and_utility(grounded_answer, self.sample_chunks)
        self.assertEqual(audit_ok["issup_token"], "[ISSUP: Fully Supported]")
        self.assertTrue(audit_ok["grounded"])
        self.assertFalse(audit_ok["needs_correction"])

        hallucinated_answer = (
            "Under Section 43 of the Information Technology Act, 2000, a person who damages a computer resource "
            "must pay compensation to the affected owner. Additionally, under Section 999Z, the offender faces "
            "twenty years imprisonment."
        )
        audit_bad = self.engine.evaluate_support_and_utility(hallucinated_answer, self.sample_chunks)
        self.assertIn("999Z", audit_bad["unverified_sections"])
        self.assertTrue(audit_bad["needs_correction"])

        corrected, post_audit = self.engine.self_correct_answer(
            user_query="What is the compensation under Section 43?",
            draft_answer=hallucinated_answer,
            retrieved_chunks=self.sample_chunks,
            support_audit=audit_bad,
            formatted_context=self.sample_chunks[0]["text"],
        )
        self.assertTrue(post_audit["self_corrected"])
        self.assertNotIn("999Z", corrected)
        self.assertEqual(post_audit["unverified_sections"], [])

    def test_legal_memo_markdown_export(self):
        session = {
            "session_id": "sess_demo123",
            "title": "Cyber Damages Consultation",
            "created_at": "2026-11-24 22:00",
            "messages": [
                {"role": "user", "content": "What is the compensation under Section 43 of the IT Act?"},
                {
                    "role": "assistant",
                    "content": "Under Section 43 of the IT Act, 2000, unauthorized computer damage requires paying compensation.",
                    "citations": [
                        {
                            "act": "Information Technology Act, 2000",
                            "section": "43",
                            "page": 21,
                            "file_name": "Information_technology_act.pdf",
                            "court": "Parliament",
                            "year": "2000",
                            "score": 0.912,
                        }
                    ],
                    "self_rag": {
                        "isrel_token": "[ISREL: Relevant]",
                        "issup_token": "[ISSUP: Fully Supported]",
                        "isuse_token": "[ISUSE: 5/5]",
                        "support_score": 0.96,
                        "rewrite_triggered": False,
                        "self_corrected": False,
                    },
                },
            ],
        }
        memo = generate_legal_memo_markdown(session)
        self.assertIn("INDIAN LEGAL RESEARCH MEMORANDUM", memo)
        self.assertIn("Information Technology Act, 2000", memo)
        self.assertIn("[ISSUP: Fully Supported]", memo)
        self.assertIn("Section 43", memo)


if __name__ == "__main__":
    unittest.main()
