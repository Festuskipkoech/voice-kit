"""Tests for scripts/init_config.sh. The server binary is replaced by a stub."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "init_config.sh"

TEMPLATE = "# template\n[server]\nport = 8080\n"
OLD_CONFIG = "# an operator's older config\n[server]\nport = 9000\n"


class InitConfig(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.config = self.dir / "data" / "config.toml"
        self.template = self.dir / "template.toml"
        self.registry = self.dir / "models.toml"
        self.server = self.dir / "fake-server"
        self.calls = self.dir / "calls.txt"
        self.template.write_text(TEMPLATE)
        self.registry.write_text("# registry\n")
        self.fake_server(exit_code=0, text="config ok")

    def tearDown(self):
        self._tmp.cleanup()

    def fake_server(self, exit_code, text):
        """A stand-in for voicekit-server that records how it was called."""
        self.server.write_text(
            f'#!/bin/sh\necho "$@" > "{self.calls}"\necho "{text}"\nexit {exit_code}\n'
        )
        self.server.chmod(0o755)

    def run_script(self):
        env = dict(os.environ)
        env.update(
            VOICEKIT_CONFIG_PATH=str(self.config),
            VOICEKIT_TEMPLATE_PATH=str(self.template),
            VOICEKIT_REGISTRY_PATH=str(self.registry),
            VOICEKIT_SERVER_BIN=str(self.server),
        )
        return subprocess.run(
            ["sh", str(SCRIPT)], check=False, env=env, capture_output=True, text=True
        )

    def existing_config(self, text=OLD_CONFIG):
        self.config.parent.mkdir(parents=True, exist_ok=True)
        self.config.write_text(text)

    def test_first_run_writes_the_template(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.config.read_text(), TEMPLATE)
        self.assertIn("first run", result.stdout)

    def test_first_run_leaves_the_config_editable_by_the_operator(self):
        self.run_script()
        mode = self.config.stat().st_mode & 0o777
        self.assertEqual(mode, 0o666)

    def test_first_run_does_not_call_the_server(self):
        self.run_script()
        self.assertFalse(self.calls.exists())

    def test_first_run_without_a_template_is_an_error(self):
        self.template.unlink()
        result = self.run_script()
        self.assertEqual(result.returncode, 1)
        self.assertIn("template not found", result.stderr)
        self.assertFalse(self.config.exists())

    def test_a_valid_config_passes_and_is_left_alone(self):
        self.existing_config()
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("config.toml is valid", result.stdout)
        self.assertEqual(self.config.read_text(), OLD_CONFIG)

    def test_the_server_is_asked_to_check_this_config_and_registry(self):
        self.existing_config()
        self.run_script()
        args = self.calls.read_text().split()
        self.assertIn("--check-config", args)
        self.assertEqual(args[args.index("--config") + 1], str(self.config))
        self.assertEqual(args[args.index("--registry") + 1], str(self.registry))

    def test_an_invalid_config_fails_with_the_servers_message(self):
        self.existing_config()
        self.fake_server(exit_code=1, text="missing field first_chunk_min_chars")
        result = self.run_script()
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing field first_chunk_min_chars", result.stderr)
        self.assertNotIn("is valid", result.stdout)

    def test_an_invalid_config_is_never_overwritten(self):
        self.existing_config()
        self.fake_server(exit_code=1, text="broken")
        self.run_script()
        self.assertEqual(self.config.read_text(), OLD_CONFIG)

    def test_an_invalid_config_says_how_to_see_the_current_template(self):
        self.existing_config()
        self.fake_server(exit_code=1, text="broken")
        result = self.run_script()
        self.assertIn(
            "docker compose run --rm --entrypoint cat config-init", result.stderr
        )
        self.assertIn("/etc/voicekit/config.template.toml", result.stderr)

    def test_a_missing_server_binary_warns_and_does_not_block(self):
        self.existing_config()
        self.server.unlink()
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("WARNING", result.stderr)
        self.assertEqual(self.config.read_text(), OLD_CONFIG)


if __name__ == "__main__":
    unittest.main()
