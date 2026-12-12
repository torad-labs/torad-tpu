"""Replay-input preparer contracts: real prefixes only, no padding/reuse, honest gaps (stdlib only, no network)."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from tools import prepare_claude_code_replay_inputs as prep
from benchmarks.claude_code_workload import load_pair


def tc(i, name="Bash", args=None):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args or {"command": f"ls {i}"})}}


def open_swe_row(steps=6, parallel=False):
    msgs = [{"role": "system", "content": "sys", "reasoning_content": None, "tool_calls": None},
            {"role": "user", "content": "fix the bug", "reasoning_content": None, "tool_calls": None}]
    n = 0
    for s in range(steps):
        calls = [tc(n), tc(n + 1, "Read", {"file_path": "a.py"})] if parallel and s == 1 else [tc(n)]
        msgs.append({"role": "assistant", "content": f"step {s}", "reasoning_content": "PRIVATE THOUGHT", "tool_calls": calls})
        for c in calls:
            msgs.append({"role": "tool", "content": f"result {c['id']} " + "x" * 50, "reasoning_content": None, "tool_calls": None})
        n += len(calls)
    msgs.append({"role": "assistant", "content": "done", "reasoning_content": None, "tool_calls": None})
    return {"messages": msgs, "tools": [json.dumps({"name": "Bash", "description": "d", "input_schema": {"type": "object"}})]}


def count(body):  # deterministic stand-in for the production renderer + tokenizer
    return len(json.dumps(body, ensure_ascii=False))


class ConversionTests(unittest.TestCase):
    def test_open_swe_drops_reasoning_merges_parallel_results_and_maps_ids_by_position(self):
        system, tools, messages, _ = prep.convert_open_swe(open_swe_row(parallel=True))
        self.assertEqual(system, "sys")
        self.assertNotIn("PRIVATE THOUGHT", json.dumps(messages))
        self.assertEqual([m["role"] for m in messages[:5]], ["user", "assistant", "user", "assistant", "user"])
        parallel_results = messages[4]["content"]
        self.assertEqual([b["tool_use_id"] for b in parallel_results], ["call_1", "call_2"])
        self.assertTrue(all(b["type"] == "tool_result" for b in parallel_results))
        self.assertEqual(messages[-1]["content"][0]["text"], "done")

    def test_incomplete_tail_is_cut_not_completed(self):
        row = open_swe_row(steps=3)
        row["messages"] = row["messages"][:-2]  # last assistant call has no result any more
        _, _, messages, _ = prep.convert_open_swe(row)
        self.assertEqual(messages[-1]["role"], "user")
        self.assertFalse(any(b.get("id") == "call_2" for m in messages if isinstance(m["content"], list) for b in m["content"]))

    def test_out_of_order_and_unmatched_turns_are_rejected_not_repaired(self):
        row = open_swe_row()
        row["messages"].insert(3, {"role": "user", "content": "interject", "reasoning_content": None, "tool_calls": None})
        with self.assertRaises(prep.Reject):
            prep.convert_open_swe(row)
        row = open_swe_row()
        row["messages"][2]["tool_calls"][0]["function"]["arguments"] = "{not json"
        with self.assertRaises(prep.Reject):
            prep.convert_open_swe(row)

    def test_nebius_events_become_messages_without_reasoning_or_invented_tools(self):
        traj = {"prompts": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "task"}], "events": [
            {"type": "prompt"}, {"type": "assistant_analysis", "content": "SECRET THOUGHT"},
            {"type": "assistant_message", "content": "looking"},
            {"type": "tool_call", "tool_call_id": "a", "tool": "Bash", "input": {"command": "ls"}},
            {"type": "tool_call", "tool_call_id": "b", "tool": "Read", "input": {"file_path": "x"}},
            {"type": "tool_result", "tool_call_id": "b", "content": "B", "status": "success"},
            {"type": "tool_result", "tool_call_id": "a", "error": "boom", "status": "error", "truncated": True},
            {"type": "tool_call", "tool_call_id": "c", "tool": "Bash", "input": {"command": "pwd"}},
            {"type": "tool_result", "tool_call_id": "c", "content": "/x", "status": "success"},
            {"type": "final_message", "content": "bye"}]}
        system, tools, messages, extra = prep.convert_nebius({"trajectory": json.dumps(traj)})
        self.assertEqual((system, tools), ("SYS", None))
        self.assertNotIn("SECRET THOUGHT", json.dumps(messages))
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user", "assistant", "user"])
        self.assertEqual([b["type"] for b in messages[1]["content"]], ["text", "tool_use", "tool_use"])
        self.assertTrue(messages[2]["content"][1]["is_error"])
        self.assertEqual(extra["truncated_ids"], {"a"})
        self.assertEqual(extra["tool_names"], ["Bash", "Read"])

    def test_empty_success_is_empty_but_unrecorded_failure_is_refused(self):
        def run(result):
            traj = {"prompts": [{"role": "user", "content": "task"}], "events": [
                {"type": "tool_call", "tool_call_id": "a", "tool": "Bash", "input": {"command": "true"}}, result]}
            return prep.convert_nebius({"trajectory": json.dumps(traj)})[2]
        self.assertEqual(run({"type": "tool_result", "tool_call_id": "a", "status": "success"})[2]["content"][0]["content"], "")
        for bad in ({"type": "tool_result", "tool_call_id": "a", "status": "error"},
                    {"type": "tool_result", "tool_call_id": "zzz", "content": "x"}):
            with self.assertRaises(prep.Reject):
                run(bad)

    def test_cut_points_need_a_complete_real_next_turn(self):
        _, _, messages, _ = prep.convert_open_swe(open_swe_row(steps=4))
        cuts = prep.cut_points(messages)
        # the last tool-result turn (index 8) is followed by a final answer, not a request: not a cut
        self.assertEqual(cuts, [0, 2, 4, 6])
        for j in cuts:
            self.assertEqual(messages[j]["role"], "user")
            self.assertEqual(messages[j + 2]["role"], "user")


class CutAndSelectTests(unittest.TestCase):
    def setUp(self):
        self.system, self.tools, self.messages, _ = prep.convert_open_swe(open_swe_row(steps=40))
        self.cuts = prep.cut_points(self.messages)

    def test_first_true_matches_brute_force(self):
        rng = random.Random(7)
        for _ in range(300):
            n = rng.randint(1, 60)
            k = rng.randint(0, n - 1)
            calls = []
            def pred(i):
                calls.append(i)
                return i >= k
            self.assertEqual(prep.first_true(pred, n, rng.randint(-3, n + 3)), k)
            self.assertLess(len(calls), 2 * n.bit_length() + 6)

    def test_cut_is_a_real_prefix_with_the_real_next_turn_and_loads_as_a_pair(self):
        full = count(prep.body_for(self.system, self.tools, self.messages))
        floor = full // 2
        hit = prep.find_cut(self.system, self.tools, self.messages, self.cuts, floor, count, window=0.2)
        self.assertGreaterEqual(hit["cold_tokens"], floor)
        self.assertLess(hit["cold_tokens"], floor * 1.2)
        j = hit["cut"]
        self.assertEqual(hit["cold"]["messages"], self.messages[:j + 1])
        self.assertEqual(hit["followup"]["messages"], self.messages[:j + 3])
        earlier = [c for c in self.cuts if c < j]
        if earlier:
            self.assertLess(count(prep.body_for(self.system, self.tools, self.messages[:earlier[-1] + 1])), floor)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "pair.json"
            path.write_text(json.dumps({"cold": hit["cold"], "followup": hit["followup"]}))
            cold, follow = load_pair(path)
        self.assertEqual(follow["messages"][:len(cold["messages"])], cold["messages"])

    def test_unreachable_floor_is_a_gap_and_overshoot_is_refused_rather_than_trimmed(self):
        self.assertIsNone(prep.find_cut(self.system, self.tools, self.messages, self.cuts, 10 ** 9, count, 0.05))
        msgs = [dict(m) for m in self.messages]
        msgs[2] = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_0", "content": "y" * 5000}]}
        cuts = prep.cut_points(msgs)
        floor = count(prep.body_for(self.system, self.tools, msgs[:cuts[0] + 1])) + 100
        self.assertIn("overshoot", prep.find_cut(self.system, self.tools, msgs, cuts, floor, count, window=0.01))

    def test_selection_uses_each_task_once_prefers_new_repos_and_never_fills_gaps(self):
        def cand(n, repo, tiers):
            return {"trajectory_id": f"t{n}", "instance_id": f"i{n}", "repo": repo, "cuts": {t: {} for t in tiers}}
        pool = [cand(1, "r1", (380, 280, 200)), cand(2, "r2", (280, 200)), cand(3, "r2", (280, 200)),
                cand(4, "r3", (200,)), cand(5, "r4", (200,))]
        chosen = prep.select(pool, (200, 280, 380), per_tier=3)
        ids = [c["instance_id"] for t in chosen for c in chosen[t]]
        self.assertEqual(len(ids), len(set(ids)))  # one pair per task across all tiers
        self.assertEqual([c["instance_id"] for c in chosen[380]], ["i1"])
        self.assertLessEqual(len(chosen[280]), 2)
        self.assertEqual(len(chosen[200]) + len(chosen[280]) + len(chosen[380]), 5)
        self.assertEqual(prep.select([], (200,), 3), {200: []})

    def test_screens_flag_security_tasks_and_credential_shapes_only(self):
        self.assertTrue(prep.screen_task("Fix XSS in the template renderer", "acme/web"))
        self.assertTrue(prep.screen_task("bug", "acme/pentest-tools"))
        self.assertFalse(prep.screen_task("Fix off-by-one in pagination", "acme/widgets"))
        self.assertTrue(prep.screen_secrets({"m": "key=AKIAABCDEFGHIJKLMNOP"}))
        for key_type in ("RSA PRIVATE KEY", "EC PRIVATE KEY", "PRIVATE KEY"):
            with self.subTest(key_type=key_type):
                header = f"-----BEGIN {key_type}-----"
                self.assertTrue(prep.screen_secrets({"m": header}))
        self.assertTrue(prep.screen_secrets({"m": 'password = "hunter2hunter2"'}))
        self.assertFalse(prep.screen_secrets({"m": "def check_password(user): return hash(user)"}))


class FetchTests(unittest.TestCase):
    def test_only_pinned_public_shards_are_fetchable(self):
        _, url, name = prep.source_url("nvidia:qwen38_flash_next/swe-rebench-v2/train-00005-of-00008.parquet")
        self.assertIn(prep.CORPORA["nvidia"]["revision"], url)
        self.assertEqual(name, "nvidia__qwen38_flash_next__swe-rebench-v2__train-00005-of-00008.parquet")
        for bad in ("nebius:../x.parquet", "other:a.parquet", "nvidia:a/b.json", "nebius:"):
            with self.assertRaises(SystemExit):
                prep.source_url(bad)

    def test_nebius_all_expands_to_every_pinned_shard(self):
        self.assertEqual(len(prep.NEBIUS_ALL), 46)
        names = {prep.source_url(spec)[2] for spec in prep.NEBIUS_ALL}
        self.assertEqual(len(names), 46)

    def test_raw_dir_must_be_new_or_empty(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "old.bin").write_bytes(b"x")
            with self.assertRaises(SystemExit):
                prep.main(["fetch", "--raw-dir", d])


if __name__ == "__main__":
    unittest.main()
