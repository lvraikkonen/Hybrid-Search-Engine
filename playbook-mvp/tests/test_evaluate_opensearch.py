"""Offline unit tests for `tools/evaluate_opensearch.py` metrics, ablation helpers, and report rendering."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from playbook_search.config import Settings
from tools.evaluate_opensearch import (
    GOLDEN_PATH,
    _inject_no_synonym_analyzer,
    compute_hit_at_k,
    compute_judged_recall_at_k,
    compute_mrr_at_k,
    compute_ndcg_at_k,
    evaluate_profile_question_set,
    percentile_nearest_rank,
    render_markdown_report,
    verify_golden_integrity,
)


class StubEvalOpenSearchClient:
    """In-memory OpenSearch stub that returns deterministic ranked hits per keyword."""

    def __init__(self, doc_map: dict[str, list[int]]) -> None:
        self._doc_map = doc_map

    def _build_hits(self, body: dict[str, Any]) -> dict[str, Any]:
        filters = body.get("query", {}).get("bool", {}).get("filter", [])
        allowed: set[int] | None = None
        for f in filters:
            if "terms" in f and "document_id" in f["terms"]:
                allowed = set(int(x) for x in f["terms"]["document_id"])

        must = body.get("query", {}).get("bool", {}).get("must", [])
        kw = ""
        if must:
            c = must[0]
            if "multi_match" in c:
                kw = c["multi_match"]["query"]
            elif "dis_max" in c:
                kw = c["dis_max"]["queries"][0]["multi_match"]["query"]

        candidates = self._doc_map.get(kw, [])
        if allowed is not None:
            candidates = [d for d in candidates if d in allowed]
        size = int(body.get("size", 5))
        hits = [
            {
                "_id": str(doc_id),
                "_score": float(10 - i),
                "_source": {
                    "document_id": doc_id,
                    "status": 1,
                    "business_category": 0,
                    "text_format_type": 1,
                    "slug": f"doc-{doc_id}",
                    "title": f"Doc {doc_id}",
                    "title_en": f"Doc {doc_id}",
                    "teaser_zh": f"Teaser {doc_id}",
                    "teaser_en": f"Teaser {doc_id}",
                },
            }
            for i, doc_id in enumerate(candidates[:size])
        ]
        return {
            "took": 4,
            "timed_out": False,
            "_shards": {"total": 1, "successful": 1, "failed": 0},
            "hits": {"total": {"value": len(candidates), "relation": "eq"}, "hits": hits},
        }

    def request(self, method: str, path: str, body: Any = None, **kwargs: Any) -> dict[str, Any]:
        if "_search" in path:
            return self._build_hits(body or {})
        return {}

    def search(self, target: str, body: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        return self._build_hits(body)


class EvaluateOpenSearchTests(unittest.TestCase):
    def test_ranking_metrics_and_percentiles(self) -> None:
        rel = {47: 2, 42: 1}
        self.assertEqual(compute_hit_at_k([47, 10, 20], rel, 1), 1)
        self.assertEqual(compute_hit_at_k([10, 47, 20], rel, 1), 0)
        self.assertEqual(compute_hit_at_k([10, 47, 20], rel, 5), 1)
        self.assertAlmostEqual(compute_mrr_at_k([10, 47, 20], rel, 5), 0.5)
        self.assertAlmostEqual(compute_judged_recall_at_k([10, 47, 20], rel, 5), 0.5)
        self.assertAlmostEqual(compute_judged_recall_at_k([42, 47, 20], rel, 5), 1.0)
        # Ideal order [47 (grade 2), 42 (grade 1)] -> NDCG = 1.0; swapped order < 1.0
        self.assertAlmostEqual(compute_ndcg_at_k([47, 42, 99], rel, 5), 1.0)
        self.assertLess(compute_ndcg_at_k([42, 47, 99], rel, 5), 1.0)
        self.assertEqual(compute_ndcg_at_k([99, 100], rel, 5), 0.0)

        self.assertEqual(percentile_nearest_rank([10, 20, 30, 40, 50], 50), 30.0)
        self.assertEqual(percentile_nearest_rank([10, 20, 30, 40, 50], 95), 50.0)
        self.assertEqual(percentile_nearest_rank([], 95), 0.0)

    def test_verify_golden_integrity_loads_approved_frozen_file(self) -> None:
        golden, file_sha = verify_golden_integrity(GOLDEN_PATH)
        self.assertEqual(golden["review_status"], "approved")
        self.assertEqual(len(golden["questions"]), 32)
        self.assertEqual(len(golden["no_answer_questions"]), 3)
        self.assertEqual(len(file_sha), 64)

    def test_inject_no_synonym_analyzer_rewrites_dis_max_and_multi_match(self) -> None:
        dsl = {
            "query": {
                "bool": {
                    "must": [
                        {
                            "dis_max": {
                                "queries": [
                                    {"multi_match": {"query": "RI", "fields": ["title^3"]}},
                                    {"multi_match": {"query": "RI", "fields": ["title_en^3"]}},
                                ]
                            }
                        }
                    ]
                }
            }
        }
        ablated = _inject_no_synonym_analyzer(dsl)
        self.assertNotIn("analyzer", dsl["query"]["bool"]["must"][0]["dis_max"]["queries"][0]["multi_match"])
        for sub in ablated["query"]["bool"]["must"][0]["dis_max"]["queries"]:
            self.assertEqual(sub["multi_match"]["analyzer"], "playbook_index_analyzer")

    def test_evaluate_profile_set_and_markdown_report_render(self) -> None:
        mini_golden = {
            "version": "test-v1",
            "profiles": ["pb_msft_01", "pb_partner_nce_01"],
            "hit_at_5_target_per_profile": 0.9,
            "questions": [
                {
                    "id": "Q01",
                    "query": "NCE 续订",
                    "language": "zh",
                    "scenario": "NCE 续订",
                    "business_scope": 0,
                    "relevance": {"47": 2},
                    "by_profile": {"pb_msft_01": {"47": 2}, "pb_partner_nce_01": {"47": 2}},
                },
                {
                    "id": "Q02",
                    "query": "OSPA 合同",
                    "language": "zh",
                    "scenario": "OSPA 合同",
                    "business_scope": 1,
                    "relevance": {"99": 2},
                    "by_profile": {"pb_msft_01": {"99": 2}, "pb_partner_nce_01": {}},
                },
            ],
            "no_answer_questions": [
                {"id": "NA01", "query": "明天天气", "language": "zh"},
            ],
        }
        profile_access = {
            "pb_msft_01": [25, 47, 99],
            "pb_partner_nce_01": [25, 47],
        }
        stub = StubEvalOpenSearchClient({"NCE 续订": [25, 47], "OSPA 合同": [99], "明天天气": []})
        settings = Settings.from_env({"APP_ENV": "test", "SEARCH_API_KEY": "eval-key"})

        primary = evaluate_profile_question_set(
            golden=mini_golden,
            profile_access=profile_access,
            settings=settings,
            os_client=stub,  # type: ignore[arg-type]
            minimum_should_match="2<50%",
            top_k=5,
            rounds=1,
            warmup_per_profile=0,
            measure_via_api=True,
        )
        self.assertTrue(primary["all_profiles_target_met"])
        self.assertEqual(primary["security"]["permission_violations"], 0)
        self.assertEqual(primary["security"]["empty_profile_violations"], 0)
        self.assertEqual(primary["profiles"]["pb_msft_01"]["hit_at_5"], 1.0)
        self.assertEqual(primary["profiles"]["pb_msft_01"]["hit_at_1"], 0.5)
        self.assertEqual(primary["profiles"]["pb_partner_nce_01"]["excluded"], 1)
        self.assertEqual(primary["no_answer"]["return_rate"], 0.0)

        fake_report = {
            "evaluated_at": "2026-12-19T00:00:00+00:00",
            "environment": {
                "git_commit": "abc1234",
                "opensearch_version": "3.10.1",
                "lucene_version": "10.3.2",
                "backing_index": "playbook-docs-v1",
                "indexed_doc_count": 130,
            },
            "golden_set": {"declared_frozen_sha256": "81005463989a950e1bb689bcea4daf0d"},
            "primary_evaluation": primary,
            "msm_sweep": [
                {
                    "minimum_should_match": "2<50%",
                    "msft_hit_at_1": 0.5,
                    "msft_hit_at_5": 1.0,
                    "min_profile_hit_at_5": 1.0,
                    "msft_mrr_at_5": 0.75,
                    "msft_ndcg_at_5": 0.815,
                    "no_answer_return_rate": 0.0,
                    "all_profiles_target_met": True,
                }
            ],
            "synonym_ablation": {
                "approved_rules": ["ri, 预留实例"],
                "cross_term_probes": [
                    {
                        "id": "SYN01",
                        "rule": "RI, 预留实例",
                        "query": "预留实例",
                        "expected_doc_ids": [47],
                        "with_synonyms": {"total": 2, "top_5": [47], "expected_hits_in_top_5": 1},
                        "without_synonyms": {"total": 0, "top_5": [], "expected_hits_in_top_5": 0},
                    }
                ],
                "golden_set_ablation_msft": {
                    "question_count": 2,
                    "with_synonyms": {"hit_at_1": 0.5, "hit_at_5": 1.0, "mrr_at_5": 0.75, "ndcg_at_5": 0.815},
                    "without_synonyms": {"hit_at_1": 0.5, "hit_at_5": 1.0, "mrr_at_5": 0.75, "ndcg_at_5": 0.815},
                    "rank_changes": [],
                },
            },
            "s6_baseline": None,
        }
        md = render_markdown_report(fake_report)
        self.assertIn("Executive Scorecard", md)
        self.assertIn("minimum_should_match", md)
        self.assertIn("同义词效果专项核验", md)
        self.assertIn("Q01", md)
        # Ensure JSON-serializable report structure
        json.dumps(primary, ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
