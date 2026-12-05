"""Supplement contracts: bounded Range reads, shard ranking, staged selection without reuse (stdlib only)."""
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from scripts import prepare_claude_code_replay_supplement as supp

DATA = bytes(range(256)) * 2048  # 512 KiB, every offset distinguishable


def serve(honor_range):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            rng = self.headers.get("Range")
            if rng and honor_range:
                a, b = rng.split("=")[1].split("-")
                a, b = int(a), min(int(b), len(DATA) - 1)
                body = DATA[a:b + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(DATA)}")
            else:
                body = DATA
                self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/f"


class RangeFileTests(unittest.TestCase):
    def test_reads_exact_bytes_and_counts_only_what_it_fetched(self):
        server, url = serve(True)
        self.addCleanup(server.shutdown)
        f = supp.RangeFile(url, max_bytes=10 ** 7)
        self.assertEqual(f.size, len(DATA))
        f.seek(-100, 2)
        self.assertEqual(f.read(100), DATA[-100:])
        f.seek(1000)
        self.assertEqual(f.read(10), DATA[1000:1010])
        before = f.transferred
        self.assertEqual(f.read(10), DATA[1010:1020])  # served from the block already held
        self.assertEqual(f.transferred, before)
        f.seek(5)
        self.assertEqual(f.read(300_000), DATA[5:300_005])  # large reads fetch exactly what was asked
        self.assertLess(f.transferred, len(DATA) * 2)

    def test_budget_is_a_hard_stop_and_a_server_ignoring_range_is_refused(self):
        server, url = serve(True)
        self.addCleanup(server.shutdown)
        f = supp.RangeFile(url, max_bytes=300_000)
        with self.assertRaises(SystemExit):
            f.seek(0)
            f.read(400_000)
        server2, url2 = serve(False)
        self.addCleanup(server2.shutdown)
        with self.assertRaises(SystemExit):
            supp.RangeFile(url2, max_bytes=10 ** 7)


class SelectionTests(unittest.TestCase):
    def test_ranking_prefers_long_rows_per_byte_and_skips_scanned_shards(self):
        def shard(path, r400, r500, size):
            return {"path": path, "content_compressed": size,
                    "rows_with_messages_at_least": {"400": r400, "500": r500}}
        survey = {"shards": [shard("a", 10, 0, 100), shard("b", 10, 5, 100), shard("c", 30, 0, 1000),
                             shard("scanned", 99, 99, 1)]}
        self.assertEqual(supp.rank_shards(survey, {"scanned"}, 2), ["b", "a"])

    def test_staged_fill_never_reuses_a_task_and_spreads_repos_before_repeating(self):
        def cand(n, repo, tiers):
            return {"trajectory_id": f"t{n}", "instance_id": f"i{n}", "repo": repo, "cuts": {t: {} for t in tiers}}
        pool = [cand(1, "r1", (380, 280)), cand(2, "r1", (380, 280)), cand(3, "r1", (380, 280)),
                cand(4, "r2", (280,)), cand(5, "r3", (280,)), cand(6, "r4", (280,))]
        picks = supp.select_staged(pool, [(380, 2), (280, 3), (380, 5)], reserved_repos=["r9"])
        ids = [c["instance_id"] for _, c in picks]
        self.assertEqual(len(ids), len(set(ids)))
        by_tier = {t: [c["instance_id"] for tt, c in picks if tt == t] for t in (380, 280)}
        self.assertEqual(len(by_tier[380]), 3)  # the last stage may repeat a repo once nothing fresher is left
        self.assertEqual(len(by_tier[280]), 3)
        # r1 supplies at most the two it was needed for at 380; the 280 stage takes fresh repos first
        self.assertEqual({c["repo"] for t, c in picks if t == 280} & {"r2", "r3", "r4"}, {"r2", "r3", "r4"})

    def test_history_digest_ignores_key_order_but_not_content(self):
        a = {"system": "s", "messages": [{"role": "user", "content": "x"}]}
        b = {"messages": [{"role": "user", "content": "x"}], "system": "s"}
        c = {"system": "s", "messages": [{"role": "user", "content": "y"}]}
        self.assertEqual(supp.history_digest(a), supp.history_digest(b))
        self.assertNotEqual(supp.history_digest(a), supp.history_digest(c))

    def test_raw_names_are_flat_and_tied_to_the_pinned_corpus_path(self):
        self.assertEqual(supp.raw_name("data/claudecode/qwen38_27b/scale-swe/train-00001-of-00007.parquet"),
                         "nvidia__qwen38_27b__scale-swe__train-00001-of-00007.parquet")
        self.assertIn(supp.CORPUS["revision"], supp.shard_url("data/claudecode/x.parquet"))


if __name__ == "__main__":
    unittest.main()
