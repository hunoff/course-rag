"""评测指标计算的单元测试。

为什么评测脚本也要测?
指标算错了不会报错,只会让简历上的数字变成假的。这是这个项目里
最不能出错、又最容易被忽略的一段代码 —— 它没有类型错误、没有异常,
只有"分母取错"或"分组漏一条"这种静默偏差。

覆盖:拒答 precision / recall / 误拒率三个易混口径,以及分类汇总。
"""
from __future__ import annotations

import pytest

from app.schemas import EvalResult
from eval.run_eval import summarize


def make_result(
    *,
    category: str = "single_hop",
    should_refuse: bool = False,
    refused: bool = False,
    keyword_hit: bool = True,
    citations: int = 1,
) -> EvalResult:
    return EvalResult(
        question="q",
        answer="a",
        expected_keywords=[],
        keyword_hit=keyword_hit,
        should_refuse=should_refuse,
        correctly_refused=refused == should_refuse,
        refused=refused,
        confidence=0.9,
        citations_count=citations,
        category=category,
    )


class TestRefusalMetrics:
    def test_perfect_refusal(self):
        """库内全答、库外全拒:precision 和 recall 都是 1,误拒率 0。"""
        rows = [
            make_result(),
            make_result(),
            make_result(should_refuse=True, refused=True),
        ]
        s = summarize(rows)["overall"]
        assert s["refusal_precision"] == 1.0
        assert s["refusal_recall"] == 1.0
        assert s["false_refusal_rate"] == 0.0
        assert s["hallucination_rate"] == 0.0

    def test_false_refusal_lowers_precision_not_recall(self):
        """误拒(库内题被拒)会拉低 precision,但不影响 recall。

        这两个口径最容易混:误拒是"拒错了",属于 precision 的损失;
        recall 关心的是"该拒的有没有拒掉"。
        """
        rows = [
            make_result(),                                  # 正常答题
            make_result(refused=True),                      # 误拒 ✗
            make_result(should_refuse=True, refused=True),  # 正确拒答
        ]
        s = summarize(rows)["overall"]
        assert s["refusal_precision"] == pytest.approx(1 / 2)  # 拒了 2 次,只对了 1 次
        assert s["refusal_recall"] == 1.0                     # 该拒的都拒了
        assert s["false_refusal_rate"] == pytest.approx(1 / 2)  # 2 条库内题里误拒 1 条

    def test_hallucination_lowers_recall_not_precision(self):
        """该拒却答了(幻觉)拉低 recall,不直接影响 precision。"""
        rows = [
            make_result(),
            make_result(should_refuse=True, refused=True),
            make_result(should_refuse=True, refused=False),  # 幻觉 ✗
        ]
        s = summarize(rows)["overall"]
        assert s["refusal_precision"] == 1.0            # 拒的那次是对的
        assert s["refusal_recall"] == pytest.approx(1 / 2)
        assert s["hallucination_rate"] == pytest.approx(1 / 2)

    def test_no_refuse_cases_gives_none_not_zero(self):
        """没有库外题时,拒答指标应该是 None 而不是 0%。

        显示成 0% 会让表格看起来像"拒答全崩了",实际是分母为 0。
        """
        s = summarize([make_result(), make_result()])["overall"]
        assert s["refusal_precision"] is None
        assert s["refusal_recall"] is None
        assert s["hallucination_rate"] is None


class TestCategoryBreakdown:
    def test_groups_are_summed_separately(self):
        rows = [
            make_result(category="single_hop"),
            make_result(category="multi_hop", keyword_hit=False),
            make_result(category="out_of_scope", should_refuse=True, refused=True),
        ]
        by_cat = summarize(rows)["by_category"]
        assert by_cat["single_hop"]["keyword_accuracy"] == 1.0
        assert by_cat["multi_hop"]["keyword_accuracy"] == 0.0
        assert by_cat["out_of_scope"]["refusal_recall"] == 1.0

    def test_overall_counts_cover_every_row(self):
        rows = [make_result(), make_result(category="multi_hop"), make_result(category="adversarial")]
        s = summarize(rows)["overall"]
        assert s["n"] == 3
        assert sum(c["n"] for c in summarize(rows)["by_category"].values()) == 3
