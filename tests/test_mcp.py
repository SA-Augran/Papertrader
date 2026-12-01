"""Optional real stdio protocol test against the local account HTTP owner."""
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from papertrader.service import AccountService, make_server, TZ


@unittest.skipUnless(importlib.util.find_spec("mcp"), "optional MCP extra is not installed")
class MCPIntegration(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.service = AccountService(
            self.folder.name, sandbox=True,
            now=lambda: datetime(2025, 12, 31, 20, tzinfo=TZ))
        self.addCleanup(self.service.close)
        self.service.refresh()
        self.server = make_server(self.service, 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)

    def stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    @asynccontextmanager
    async def session(self, token=None):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        env = {**os.environ,
               "PAPERTRADER_URL": f"http://127.0.0.1:{self.server.server_port}",
               "PAPERTRADER_TOKEN": self.service.token if token is None else token,
               "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "papertrader", "mcp"], env=env)
        async with stdio_client(params) as streams:
            async with ClientSession(*streams) as session:
                await session.initialize()
                yield session

    def result(self, response):
        self.assertFalse(response.isError, response.content)
        return json.loads(response.content[0].text)

    def test_every_tool_declares_accurate_boolean_hints_over_stdio(self):
        async def scenario():
            async with self.session() as session:
                tools = await session.list_tools()
                fields = ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint")
                expected = {
                    "account_state": (True, False, True, False),
                    "decision_context": (False, False, True, False),
                    "submit_decision": (False, True, True, False),
                    "events_since": (True, False, True, False),
                    "record_commitment": (False, False, False, False),
                    "revise_commitment": (False, True, False, False),
                    "submit_observation": (False, False, False, False),
                    "recheck_decision": (True, False, True, False),
                }
                self.assertEqual({tool.name for tool in tools.tools}, set(expected))
                for tool in tools.tools:
                    with self.subTest(tool=tool.name):
                        hints = tool.annotations.model_dump(exclude_unset=True)
                        values = tuple(hints[field] for field in fields)
                        self.assertTrue(all(type(value) is bool for value in values))
                        self.assertEqual(values, expected[tool.name])
        asyncio.run(asyncio.wait_for(scenario(), timeout=30))

    def test_commitments_recheck_and_revision_change_the_same_account(self):
        async def scenario():
            async with self.session() as session:
                task = self.result(await session.call_tool("decision_context", {}))
                repeated = self.result(await session.call_tool("decision_context", {}))
                self.assertEqual(task, repeated)
                count = self.service.sim.led.conn().execute(
                    "SELECT COUNT(*) FROM service_tasks").fetchone()[0]
                self.assertEqual(count, 1)
                code = task["allowed_actions"]["buy"][0]
                invalid = await session.call_tool(
                    "record_commitment", {"code": code, "quote": ""})
                self.assertTrue(invalid.isError)
                promise = self.result(await session.call_tool(
                    "record_commitment", {"code": code, "quote": "Wait today"}))
                self.assertEqual(self.service.sim.led.commitment(promise["id"])["quote"], "Wait today")
                proposal = {"task_id": task["task_id"], "action": "buy",
                            "code": code, "weight": .05, "reason": "Check waiting promise"}
                record = self.result(await session.call_tool("submit_decision", proposal))
                self.assertEqual(record["outcome"]["status"], "rejected")
                self.assertEqual(record["outcome"]["gate"], "commitment")
                before = self.service.state()
                baseline = self.result(await session.call_tool(
                    "recheck_decision", {"decision_id": record["id"]}))
                changed = self.result(await session.call_tool(
                    "recheck_decision", {"decision_id": record["id"], "ignore_commitment": True}))
                self.assertTrue(baseline["matches_recorded"])
                self.assertFalse(baseline["rechecked"]["allowed"])
                self.assertTrue(changed["rechecked"]["allowed"])
                again = self.result(await session.call_tool(
                    "recheck_decision", {"decision_id": record["id"], "ignore_commitment": True}))
                self.assertEqual(changed, again)
                self.assertEqual(self.service.state(), before)
                revision = {"commitment_id": promise["id"], "reason": "Reconsider after review"}
                self.assertTrue(self.result(await session.call_tool(
                    "revise_commitment", revision))["ok"])
                saved = self.service.sim.led.commitment(promise["id"])
                self.assertEqual(saved["quote"], "Wait today")
                self.assertEqual(saved["revision"], revision["reason"])
                self.assertEqual(self.service.sim.led.commitments_on(task["date"]), [])
                self.assertTrue((await session.call_tool("revise_commitment", revision)).isError)
                self.assertEqual(self.service.sim.led.commitment(promise["id"]), saved)
                self.assertTrue((await session.call_tool(
                    "recheck_decision", {"decision_id": -1})).isError)
        asyncio.run(asyncio.wait_for(scenario(), timeout=30))

    def test_observation_is_saved_and_does_not_rewrite_an_existing_task(self):
        async def scenario():
            async with self.session() as session:
                observation = {"text": "Public background", "source": "host search"}
                response = await session.call_tool("submit_observation", observation)
                self.assertTrue(self.result(response)["ok"])
                task = self.result(await session.call_tool("decision_context", {}))
                self.assertEqual(task["background"][0]["text"], observation["text"])
                self.assertEqual(task["background"][0]["source"], observation["source"])
                later = {"text": "New background", "source": "host search"}
                self.assertTrue(self.result(await session.call_tool("submit_observation", later))["ok"])
                self.assertEqual(self.result(await session.call_tool("decision_context", {})), task)
                self.assertTrue(self.result(await session.call_tool("submit_observation", later))["ok"])
                count = self.service.sim.led.conn().execute(
                    "SELECT COUNT(*) FROM service_events WHERE kind='observation'").fetchone()[0]
                self.assertEqual(count, 3)
                self.assertTrue((await session.call_tool(
                    "submit_observation", {"text": "", "source": "host search"})).isError)
                unchanged = self.service.sim.led.conn().execute(
                    "SELECT COUNT(*) FROM service_events WHERE kind='observation'").fetchone()[0]
                self.assertEqual(unchanged, count)
        asyncio.run(asyncio.wait_for(scenario(), timeout=30))

    def test_missing_or_wrong_account_token_returns_tool_error(self):
        async def scenario():
            for token in ("", "invalid-test-token"):
                with self.subTest(missing=not token):
                    async with self.session(token=token) as session:
                        denied = await session.call_tool("account_state", {})
                        self.assertTrue(denied.isError)
                        error = " ".join(item.text for item in denied.content)
                        self.assertIn("PAPERTRADER_TOKEN" if not token else "Account token required", error)
                        self.assertNotIn(self.service.token, error)
                        denied_write = await session.call_tool(
                            "submit_observation", {"text": "Must not be saved", "source": "test"})
                        self.assertTrue(denied_write.isError)
            self.assertEqual(self.service.sim.led.conn().execute(
                "SELECT COUNT(*) FROM service_events").fetchone()[0], 0)
        asyncio.run(asyncio.wait_for(scenario(), timeout=30))

    def test_stdio_client_uses_same_task_and_account(self):
        async def scenario():
            async with self.session() as session:
                task = self.result(await session.call_tool("decision_context", {}))
                proposal = {"task_id": task["task_id"], "action": "buy",
                            "code": task["allowed_actions"]["buy"][0], "weight": .05, "reason": "MCP trial"}
                record = self.result(await session.call_tool("submit_decision", proposal))
                self.assertEqual(record["outcome"]["status"], "filled")
                repeated = self.result(await session.call_tool("submit_decision", proposal))
                self.assertEqual(repeated, record)
                conflicting = await session.call_tool(
                    "submit_decision", {**proposal, "reason": "Changed after submission"})
                self.assertTrue(conflicting.isError)
                events = self.result(await session.call_tool("events_since", {"cursor": 0}))
                self.assertEqual(events["cursor"], record["id"])
                self.assertEqual(events["items"][0]["id"], record["id"])
                after = self.result(await session.call_tool(
                    "events_since", {"cursor": events["cursor"]}))
                self.assertEqual(after["items"], [])
                state = self.result(await session.call_tool("account_state", {}))
                self.assertEqual(len(state["positions"]), 1)
                self.assertEqual(len(state["fills"]), 1)
                self.assertEqual(state["positions"][0]["code"], proposal["code"])
                self.assertTrue(state["chain_ok"])
        asyncio.run(asyncio.wait_for(scenario(), timeout=30))


if __name__ == "__main__":
    unittest.main()
