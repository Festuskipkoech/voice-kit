"""Tests for scripts/check_models.py. They never touch the network."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import check_models as cm

LIMIT = 1024


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


BIG = b"big model bytes"
SMALL = b'{"tokenizer": true}'


def registry(**overrides):
    entry = {
        "repo": "me/models",
        "path": "moonshine/tiny",
        "files": ["onnx/model.onnx", "tokenizer.json"],
        "sha256": {
            "onnx/model.onnx": sha(BIG),
            "tokenizer.json": sha(SMALL),
        },
    }
    entry.update(overrides)
    return {"tiny": entry}


def listing(**overrides):
    base = {
        "moonshine/tiny/onnx/model.onnx": {"size": len(BIG), "sha256": sha(BIG)},
        "moonshine/tiny/tokenizer.json": {"size": len(SMALL), "sha256": None},
    }
    base.update(overrides)
    return {"me/models": base}


def fetcher(payload):
    def download(repo, path):
        return payload[(repo, path)]

    return download


SMALL_FILES = {("me/models", "moonshine/tiny/tokenizer.json"): SMALL}


class CheckRegistry(unittest.TestCase):
    def run_check(self, reg, lst, payload=None, limit=LIMIT):
        return cm.check_registry(reg, lst, fetcher(payload or SMALL_FILES), limit)

    def test_everything_present_and_matching(self):
        ok, problems, _ = self.run_check(registry(), listing())
        self.assertEqual(problems, [])
        self.assertEqual(len(ok), 2)

    def test_the_path_is_the_registry_path_plus_the_file(self):
        lst = listing()
        del lst["me/models"]["moonshine/tiny/onnx/model.onnx"]
        lst["me/models"]["onnx/model.onnx"] = {"size": 1, "sha256": sha(BIG)}
        _, problems, _ = self.run_check(registry(), lst)
        self.assertEqual(len(problems), 1)
        self.assertIn("moonshine/tiny/onnx/model.onnx", problems[0])
        self.assertIn("not found", problems[0])

    def test_a_missing_file_is_a_problem(self):
        lst = listing()
        del lst["me/models"]["moonshine/tiny/tokenizer.json"]
        _, problems, _ = self.run_check(registry(), lst)
        self.assertEqual(len(problems), 1)
        self.assertIn("tokenizer.json", problems[0])

    def test_a_wrong_checksum_on_a_large_file_is_a_problem(self):
        lst = listing()
        lst["me/models"]["moonshine/tiny/onnx/model.onnx"]["sha256"] = sha(b"other")
        _, problems, _ = self.run_check(registry(), lst)
        self.assertEqual(len(problems), 1)
        self.assertIn("checksum mismatch", problems[0])
        self.assertIn(sha(BIG), problems[0])
        self.assertIn(sha(b"other"), problems[0])

    def test_a_small_file_is_downloaded_and_hashed(self):
        ok, problems, _ = self.run_check(registry(), listing())
        self.assertEqual(problems, [])
        self.assertTrue(any("tokenizer.json" in line for line in ok))

    def test_a_small_file_with_the_wrong_content_is_a_problem(self):
        payload = {("me/models", "moonshine/tiny/tokenizer.json"): b"changed"}
        _, problems, _ = self.run_check(registry(), listing(), payload)
        self.assertEqual(len(problems), 1)
        self.assertIn("checksum mismatch", problems[0])

    def test_a_small_file_over_the_limit_is_not_downloaded(self):
        lst = listing()
        lst["me/models"]["moonshine/tiny/tokenizer.json"]["size"] = LIMIT + 1

        def never(repo, path):
            raise AssertionError("must not download")

        _, problems, _ = cm.check_registry(registry(), lst, never, LIMIT)
        self.assertEqual(len(problems), 1)
        self.assertIn("too large", problems[0])

    def test_a_file_without_a_registry_checksum_is_a_problem(self):
        reg = registry(sha256={"onnx/model.onnx": sha(BIG)})
        _, problems, _ = self.run_check(reg, listing())
        self.assertEqual(len(problems), 1)
        self.assertIn("no checksum", problems[0])

    def test_unused_files_are_notes_not_problems(self):
        lst = listing(**{"moonshine/tiny/old.onnx": {"size": 5, "sha256": sha(b"x")}})
        lst["me/models"][".gitattributes"] = {"size": 1, "sha256": None}
        _, problems, notes = self.run_check(registry(), lst)
        self.assertEqual(problems, [])
        self.assertEqual(len(notes), 1)
        self.assertIn("moonshine/tiny/old.onnx", notes[0])

    def test_an_entry_with_no_files_is_a_note(self):
        reg = registry(files=[], sha256={})
        _, problems, notes = self.run_check(reg, listing())
        self.assertEqual(problems, [])
        self.assertTrue(any("no files listed" in n for n in notes))


class ListRepo(unittest.TestCase):
    def test_follows_the_next_link_and_reads_lfs_hashes(self):
        pages = {
            "http://hub/api/models/me/models/tree/main?recursive=true": (
                json.dumps(
                    [
                        {"type": "directory", "path": "moonshine"},
                        {
                            "type": "file",
                            "path": "a.onnx",
                            "size": 10,
                            "lfs": {"oid": "aa"},
                        },
                    ]
                ).encode(),
                {"Link": '<http://hub/page2>; rel="next"'},
            ),
            "http://hub/page2": (
                json.dumps([{"type": "file", "path": "b.json", "size": 2}]).encode(),
                {},
            ),
        }
        files = cm.list_repo("me/models", lambda url: pages[url], "http://hub")
        self.assertEqual(sorted(files), ["a.onnx", "b.json"])
        self.assertEqual(files["a.onnx"], {"size": 10, "sha256": "aa"})
        self.assertEqual(files["b.json"], {"size": 2, "sha256": None})


class Main(unittest.TestCase):
    def write_registry(self, directory):
        path = Path(directory) / "models.toml"
        path.write_text(
            "[models.tiny]\n"
            'repo = "me/models"\n'
            'path = "moonshine/tiny"\n'
            'files = ["tokenizer.json"]\n'
            "[models.tiny.sha256]\n"
            f'"tokenizer.json" = "{sha(SMALL)}"\n'
        )
        return str(path)

    def fake_fetch(self, small=SMALL):
        tree = json.dumps(
            [
                {
                    "type": "file",
                    "path": "moonshine/tiny/tokenizer.json",
                    "size": len(small),
                }
            ]
        ).encode()

        def fetch(url):
            if "/api/models/" in url:
                return tree, {}
            return small, {}

        return fetch

    def test_exit_code_0_when_everything_matches(self):
        with tempfile.TemporaryDirectory() as d:
            code = cm.main(["--registry", self.write_registry(d)], self.fake_fetch())
        self.assertEqual(code, 0)

    def test_exit_code_1_on_a_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            code = cm.main(
                ["--registry", self.write_registry(d)], self.fake_fetch(b"changed")
            )
        self.assertEqual(code, 1)

    def test_exit_code_2_when_the_hub_cannot_be_read(self):
        def broken(url):
            raise cm.HubError("offline")

        with tempfile.TemporaryDirectory() as d:
            code = cm.main(["--registry", self.write_registry(d)], broken)
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()