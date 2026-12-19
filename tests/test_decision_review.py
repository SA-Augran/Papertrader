"""Decision reviews compare alternatives without creating trades or rewards."""
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from papertrader import decision_review as DR, market
from papertrader.service import AccountService, ServiceError, TZ


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.quotes = {
            "600519": {"name": "贵州茅台", "price": 105, "ma5": 104, "ma20": 100},
            "601318": {"name": "中国平安", "price": 54, "ma5": 55, "ma20": 56},
            "000001": {"name": "平安银行", "price": 12, "ma5": 12, "ma20": 11},
        }
        self.positions = [{"code": "601318", "cost": 55, "shares": 200}]

    def context(self, previous=None, date="2026-01-05"):
        return DR.build_context(date, self.quotes, self.positions, 89000, 100000,
                                ["600519", "000001"], previous)

    def test_portfolio_and_unheld_opportunities_are_separate_and_bounded(self):
        context = self.context()
        self.assertEqual([p["code"] for p in context["portfolio"]], ["601318"])
        self.assertTrue(context["portfolio"][0]["below_ma20"])
        self.assertEqual({p["code"] for p in context["opportunities"]}, {"600519", "000001"})
        self.assertEqual(context["cash_ratio"], .89)
        self.assertLessEqual(len(context["opportunities"]), 3)

    def test_conditions_recompute_and_do_not_force_a_trade_or_mutate_input(self):
        previous = {"date": "2026-01-02", "hold_streak": 4,
                    "plan": {"code": "600519", "signal": "above_ma5", "note": "复查MA5"}}
        context = self.context(previous)
        self.assertTrue(context["previous_check"]["condition_met"])
        self.assertTrue(context["previous_check"]["due"])
        proposal = {"action": "hold", "code": "", "weight": 0, "reason": "仍需观察"}
        before = deepcopy(proposal)
        result = DR.finish_review(proposal, context)
        self.assertEqual(proposal, before)
        self.assertEqual(result["action"], "hold")
        self.assertEqual(result["_decision_review"]["hold_streak"], 5)
        self.assertEqual(result["_decision_review"]["plan"]["signal"], "next_session")
        self.assertIsNone(self.context(previous, date="2026-01-02")["previous_check"])
        missing = self.context({**previous, "plan": {"code": "999999", "signal": "above_ma5"}})
        self.assertIsNone(missing["previous_check"]["condition_met"])

    def test_all_supported_price_conditions(self):
        for signal, expected in (("above_ma5", True), ("above_ma20", True),
                                 ("below_ma20", False), ("pullback_ma5", True),
                                 ("next_session", True)):
            with self.subTest(signal=signal):
                previous = {"date": "2026-01-02", "plan": {"code": "600519", "signal": signal}}
                self.assertEqual(self.context(previous)["previous_check"]["condition_met"], expected)

    def test_identity_mismatch_never_changes_target_into_another_stock(self):
        proposal = {"action": "buy", "code": "601318", "name": "平安银行",
                    "weight": .05, "reason": "平安银行站稳MA5"}
        result = DR.finish_review(proposal, self.context())
        self.assertEqual(result["action"], "hold")
        self.assertEqual(result["code"], "")
        self.assertEqual(result["weight"], 0)
        self.assertTrue(result["_decision_review"]["identity_mismatch"])
        self.assertEqual(proposal["code"], "601318")
        correct = DR.finish_review(
            {**proposal, "name": "中国平安", "reason": "中国平安站稳MA5"}, self.context())
        self.assertEqual(correct["code"], "601318")
        self.assertEqual(correct["action"], "buy")

    def test_nested_plan_parser_and_invalid_plan_fallback(self):
        text = '建议 ' + json.dumps({
            "action": "hold", "code": "600519", "reason": "观察",
            "review_plan": {"code": "600519", "signal": "above_ma20", "note": "站上再复查"}
        }, ensure_ascii=False) + ' 完毕'
        parsed = DR.decode_object(text)
        self.assertEqual(parsed["review_plan"]["signal"], "above_ma20")
        result = DR.finish_review(parsed, self.context())
        self.assertEqual(result["_decision_review"]["plan_source"], "agent")
        for bad in (None, [], {"signal": "invented"}, {"code": "999999", "signal": "above_ma5"}):
            with self.subTest(plan=bad):
                result = DR.finish_review({**parsed, "review_plan": bad}, self.context())
                self.assertEqual(result["_decision_review"]["plan_source"], "next_session_default")

    def test_review_ranking_is_a_subset_of_strategy_authorization(self):
        context = DR.build_context("2026-01-05", self.quotes, [], 100000, 100000, ["000001"])
        self.assertEqual([p["code"] for p in context["opportunities"]], ["000001"])
        empty = DR.build_context("2026-01-05", self.quotes, [], 100000, 100000, [])
        self.assertEqual(empty["opportunities"], [])


class ReviewServiceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.service = AccountService(self.folder.name, sandbox=True,
                                      now=lambda: datetime(2025, 12, 31, 20, tzinfo=TZ))
        self.addCleanup(self.service.close)
        self.service.refresh()

    def test_saved_plan_is_rechecked_on_next_task_and_retries_are_stable(self):
        task = self.service.context()
        review = task["observation"]["decision_review"]
        code = next(iter(task["observation"]["quotes"]))
        proposal = {"action": "hold", "code": code, "weight": 0, "reason": "等下次复查",
                    "review_plan": {"code": code, "signal": "above_ma5", "note": "复查短均线"}}
        first = self.service.submit(task["task_id"], proposal)
        self.assertEqual(self.service.submit(task["task_id"], proposal), first)
        self.assertEqual(first["proposal"]["_decision_review"]["context"], review)
        with self.assertRaises(ServiceError):
            self.service.submit(task["task_id"], {**proposal, "review_plan": {
                "code": code, "signal": "above_ma20"}})
        self.assertEqual(self.service.state()["positions"], [])
        self.assertEqual(self.service.state()["cash"], 100000)
        self.assertTrue(all(row["action"] == "hold" for row in self.service.state()["fills"]))
        self.assertEqual(sum(s["alpha"] + s["beta"] for s in self.service.state()["strategy"].values()), 0)
        self.service.sim.market = market.synthetic(n=120, end="2026-01-02")
        next_task = self.service.context()
        check = next_task["observation"]["decision_review"]["previous_check"]
        self.assertEqual(check["from_date"], task["date"])
        self.assertEqual(check["plan"]["signal"], "above_ma5")
        self.assertIsInstance(check["condition_met"], bool)

    def test_nested_model_output_is_preserved_without_extra_model_call(self):
        brain = self.service.sim.brain
        brain.offline = False
        date = self.service.sim.dates()[-1]
        snapshot = brain.decision_snapshot(self.service.sim.market, date)
        policy = brain.strategy_policy(self.service.sim.market, date)
        snapshot["decision_review"] = brain.review_context(self.service.sim.market, date, snapshot, policy)
        text = json.dumps({"action": "hold", "code": "", "weight": 0, "reason": "再观察一天",
                           "review_plan": {"code": "", "signal": "next_session", "note": "比较新机会"}})
        with patch.object(brain, "_llm", return_value=(text, "primary")) as call:
            proposal = brain.decide(self.service.sim.market, date, snapshot=snapshot, policy=policy)
        self.assertEqual(call.call_count, 1)
        self.assertIn("先分别复核现有持仓和新机会", call.call_args.args[0][1]["content"])
        self.assertEqual(proposal["_decision_review"]["plan_source"], "agent")
        self.assertEqual(proposal["action"], "hold")

    def test_builtin_tick_preserves_plan_and_repeated_tick_reuses_record(self):
        with tempfile.TemporaryDirectory() as folder:
            service = AccountService(folder, mode="local", sandbox=True)
            try:
                service.refresh()
                task = service.context()
                context = task["observation"]["decision_review"]
                code = next(iter(task["observation"]["quotes"]))
                proposal = DR.finish_review({
                    "action": "hold", "code": code, "weight": 0, "reason": "复查均线",
                    "brain": "local(hold)", "review_plan": {
                        "code": code, "signal": "above_ma20", "note": "站稳后重估"}}, context)
                with patch.object(service.sim.brain, "decide", return_value=proposal) as decide:
                    first = service.tick()
                    self.assertEqual(service.tick(), first)
                self.assertEqual(decide.call_count, 1)
                self.assertEqual(first["proposal"]["_decision_review"], proposal["_decision_review"])
            finally:
                service.close()


if __name__ == "__main__":
    unittest.main()
