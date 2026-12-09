"""Exercise the image selector against real push ranges without publishing images."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SELECTOR = Path(__file__).with_name("docker-images.sh").resolve()


class DockerImagesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        # Do not inherit a caller's index, worktree, signing, or hooks.
        self.env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        self.env.update(GIT_CONFIG_SYSTEM=os.devnull, GIT_CONFIG_GLOBAL=os.devnull)
        self.git("init", "--quiet")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.test")
        self.base = self.commit("README.md")

    def git(self, *args):
        return subprocess.check_output(
            ["git", *args], cwd=self.repo, env=self.env, text=True,
        ).strip()

    def commit(self, path):
        file = self.repo / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("fixture\n")
        self.git("add", "--", path)
        self.git("commit", "--quiet", "-m", path)
        return self.git("rev-parse", "HEAD")

    def select(self, event="push", ref="refs/heads/main", **options):
        return subprocess.run(
            ["bash", str(SELECTOR)], cwd=self.repo, text=True, capture_output=True,
            env={
                **self.env,
                "GITHUB_EVENT_NAME": event,
                "GITHUB_REF": ref,
                "GITHUB_SHA": self.git("rev-parse", "HEAD"),
                "BEFORE": self.base,
                "DISPATCH_IMAGE": "",
                **options,
            },
        )

    def assert_images(self, runtime, dev, **options):
        outcome = self.select(**options)
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        self.assertEqual(dict(line.split("=", 1) for line in outcome.stdout.splitlines()),
                         {"build_runtime": str(runtime).lower(), "build_dev": str(dev).lower()})

    def test_main_push_routes_only_to_affected_images(self):
        for path, runtime, dev in [
            ("docs/STATE.md", False, False),
            ("crates/warp34-host/src/server.rs", True, False),
            ("dashboard/src/App.tsx", True, False),
            ("LICENSE", True, False),
            ("Dockerfile", True, False),
            ("Dockerfile.dev", False, True),
            (".mise.toml", False, True),
            (".dockerignore", True, True),
            ("Cargo.lock", True, True),
            ("crates/warp34-host/Cargo.toml", True, True),
            ("crates/warp34-kernels/csrc/op_lora.cu", True, True),
            (".github/workflows/docker.yml", True, True),
        ]:
            with self.subTest(path=path):
                self.git("reset", "--hard", self.base)
                self.commit(path)
                self.assert_images(runtime, dev)

    def test_push_uses_the_full_range_and_detects_removed_build_inputs(self):
        before = self.commit("crates/warp34-kernels/csrc/removed.cu")
        self.git("mv", "crates/warp34-kernels/csrc/removed.cu", "archived.cu")
        self.git("commit", "--quiet", "-m", "move kernel out of build context")
        self.commit("docs/STATE.md")
        self.assert_images(True, True, BEFORE=before)

    def test_missing_push_base_rebuilds_both_rolling_tags(self):
        self.commit("docs/STATE.md")
        for before in ["", "0" * 40, "1" * 40]:
            with self.subTest(before=before):
                self.assert_images(True, True, BEFORE=before)

    def test_pull_requests_check_only_and_release_tags_publish_runtime_only(self):
        self.commit("crates/warp34-kernels/build.rs")
        self.assert_images(False, False, event="pull_request", ref="refs/pull/1/merge")
        self.assert_images(True, False, ref="refs/tags/v1.0.0")

    def test_manual_dispatch_defaults_to_runtime_and_can_select_dev_or_both(self):
        self.assert_images(True, False, event="workflow_dispatch")
        self.assert_images(False, True, event="workflow_dispatch", DISPATCH_IMAGE="dev")
        self.assert_images(True, True, event="workflow_dispatch", DISPATCH_IMAGE="both")
        self.assert_images(True, False, event="workflow_dispatch", ref="refs/heads/test")

    def test_manual_dispatch_cannot_update_dev_tag_from_another_ref(self):
        outcome = self.select(event="workflow_dispatch", ref="refs/heads/test", DISPATCH_IMAGE="dev")
        self.assertNotEqual(outcome.returncode, 0)
        self.assertIn("from main", outcome.stderr)
        self.assertEqual(outcome.stdout, "")


if __name__ == "__main__":
    unittest.main()
