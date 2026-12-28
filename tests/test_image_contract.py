"""Static contract of the runtime image. Needs no Docker, network, database or credentials."""
import ast
import asyncio
import hashlib
import json
import os
import posixpath
import re
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Also runs as a single file without the repository's pytest settings.

from engines.food import catalog  # Standard library only. Tests that need more import it themselves.
from engines.supplement import kb_documents


def _pattern_regex(pattern):
    parts = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]"}
    return "".join(parts.get(token) or re.escape(token)
                   for token in re.findall(r"\*\*/|\*\*|\*|\?|[^*?]+", pattern))


def ships(path):
    """Docker's rules: patterns start at the context root, a matching parent directory excludes
    its contents, and the last matching line wins."""
    names = path.split("/")
    candidates = ["/".join(names[:end]) for end in range(1, len(names) + 1)]
    keep = True
    for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        exception = line.startswith("!")
        regex = _pattern_regex(posixpath.normpath(line.lstrip("!")).lstrip("/"))
        if any(re.fullmatch(regex, candidate) for candidate in candidates):
            keep = exception
    return keep


def dockerfile_steps():
    lines = (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
    source = "\n".join(line for line in lines if line.strip() and not line.lstrip().startswith("#"))
    steps = re.sub(r"\\[ \t]*\n", " ", source).splitlines()
    return [(op.upper(), args.strip()) for op, args in (step.split(None, 1) for step in steps)]


def image_env():
    env = {}
    for op, args in dockerfile_steps():
        if op == "ENV":
            env.update(pair.split("=", 1) for pair in shlex.split(args))
    return env


def slim_packages():
    lines = (ROOT / "requirements-slim.txt").read_text(encoding="utf-8").splitlines()
    return {re.split(r"[\[<>=!~; ]", line.strip(), maxsplit=1)[0].lower()
            for line in lines if line.strip() and not line.startswith("#")}


class BuildContextTests(unittest.TestCase):
    def test_secrets_caches_and_logs_are_excluded_at_any_depth(self):
        for path in (
            ".env", "prod.env", ".env.local",
            "engines/.env", "engines/.env.local", "config/nested/prod.env",
            "engines/food/__pycache__/catalog.cpython-311.pyc", "logs/server.err.log",
        ):
            with self.subTest(path):
                self.assertFalse(ships(path))

    def test_raw_and_evaluation_data_are_excluded(self):
        for path in ("data/food_db/food_db_clean.csv", "data/food_chroma_db/index", "data/eval/cases.json"):
            with self.subTest(path):
                self.assertFalse(ships(path))

    def test_runtime_files_ship(self):
        for path in (
            catalog.CATALOG.relative_to(ROOT).as_posix(), "data/supplement_kb/sample.json",
            "data/documents/sample.json",
            "main.py", "requirements-slim.txt", "engines/food/catalog.py", "engines/environment.py",
        ):
            with self.subTest(path):
                self.assertTrue(ships(path))


class ImageDefaultsTests(unittest.TestCase):
    def test_food_table_is_checked_as_the_runtime_user_after_the_copy(self):
        steps = dockerfile_steps()
        copied = steps.index(("COPY", "--chown=appuser:appgroup . ."))
        user = steps.index(("USER", "appuser"))
        checked = steps.index(("RUN", "python -m engines.food.catalog"))
        self.assertTrue(copied < user < checked)
        self.assertEqual([args for op, args in steps if op == "USER"], ["appuser"])

    def test_food_table_check_rejects_missing_truncated_or_newline_converted_files(self):
        table = b"food_id,name\n1,synthetic\n2,sample\n"
        digest = hashlib.sha256(table).hexdigest()
        with tempfile.TemporaryDirectory() as folder, patch.object(catalog, "CATALOG_SHA256", digest):
            path = Path(folder) / "food_standard.csv"
            with self.assertRaises(FileNotFoundError):
                catalog.verify_catalog(path)
            path.write_bytes(table)
            self.assertEqual(catalog.verify_catalog(path), 2)
            for damaged in (b"", table[:-9], table.replace(b"\n", b"\r\n")):
                path.write_bytes(damaged)
                with self.subTest(damaged), self.assertRaises(ValueError):
                    catalog.verify_catalog(path)

    def test_supplement_documents_are_checked_as_the_runtime_user_after_the_copy(self):
        """Without them the server can still start and report ai=up, so the build has to stop the release."""
        steps = dockerfile_steps()
        # The whole step has to match: "|| true" or ";true" would hide its exit status.
        check = ("RUN", "python -m engines.supplement.kb_documents")
        self.assertIn(check, steps)
        copied = steps.index(("COPY", "--chown=appuser:appgroup . ."))
        user = steps.index(("USER", "appuser"))
        self.assertTrue(copied < user < steps.index(check))
        self.assertEqual(kb_documents.DOCUMENTS_DIR, ROOT / "data" / "documents")
        # The whole block has to match too: without it, or with a try around the call, bad files still exit 0.
        module = ast.parse(Path(kb_documents.__file__).read_text(encoding="utf-8"))
        entry = [text for text in map(ast.unparse, module.body) if text.startswith("if __name__ == '__main__':")]
        self.assertEqual(entry, [
            "if __name__ == '__main__':\n"
            "    print(f'Verified curated supplement records: {verify_curated_kb()}')"])

    def test_supplement_check_needs_every_required_document_to_load_completely(self):
        required = {
            "ingredient_profile": "supplement_ingredient_profiles.json",
            "interaction_rule": "supplement_interaction_rules.json",
            "safety_rule": "supplement_safety_rules.json",
        }
        with tempfile.TemporaryDirectory() as folder:
            documents = Path(folder)
            for number in range(3):
                (documents / f"{number}.json").write_text('[{"id": "UNRELATED"}]', encoding="utf-8")
            with self.subTest("three unrelated files"), self.assertRaises(FileNotFoundError):
                kb_documents.verify_curated_kb(documents)

            for source, name in required.items():
                records = [{"type": source, "id": "A"}, {"type": source, "id": "B"}]
                (documents / name).write_text(json.dumps(records), encoding="utf-8")
            with self.subTest("all valid"):
                self.assertEqual(kb_documents.verify_curated_kb(documents), dict.fromkeys(required, 2))

            for source, name in required.items():
                path = documents / name
                valid = path.read_bytes()
                without_id = json.dumps([{"type": source, "id": "A"}, {"type": source}]).encode()
                other_source = json.dumps([{"type": "other", "id": "A"}]).encode()
                for damaged in (b"", valid[:-1], b"\xff", b"[]", b"{}", b"null", without_id, other_source):
                    path.write_bytes(damaged)
                    with self.subTest(name, damaged=damaged), self.assertRaisesRegex(ValueError, re.escape(name)):
                        kb_documents.verify_curated_kb(documents)
                path.unlink()
                with self.subTest(name, damaged="missing"), self.assertRaisesRegex(FileNotFoundError, re.escape(name)):
                    kb_documents.verify_curated_kb(documents)
                path.write_bytes(valid)

    def test_build_never_sets_credentials_or_the_paid_flag(self):
        settings = [args for op, args in dockerfile_steps() if op in {"ENV", "ARG"}]
        for name in ("OPENAI_API_KEY", "DATABASE_URL", "FITCORE_AI_INTERNAL_TOKEN", "FITCORE_AI_PAID_ENABLED"):
            with self.subTest(name):
                self.assertFalse([args for args in settings if name in args])

    def test_legacy_providers_are_not_selected(self):
        from engines.llm_router import resolve_llm_provider

        for override in ({}, {"LLM_PROVIDER": "local"}, {"LLM_PROVIDER": "gemini"}):
            with self.subTest(override), patch.dict(os.environ, {**image_env(), **override}, clear=True):
                config = resolve_llm_provider()
                self.assertTrue(config.is_production)
                self.assertEqual(config.effective_provider, "openai")

    def test_legacy_provider_packages_are_not_installed(self):
        self.assertFalse(slim_packages() & {
            "ollama", "langchain-ollama", "google-genai", "google-generativeai", "langchain-google-genai"})

    def test_whisper_preload_is_off_while_its_package_is_absent(self):
        self.assertTrue("faster-whisper" in slim_packages() or image_env()["WHISPER_PRELOAD"] == "false")

    def test_authenticated_paid_request_is_refused_until_the_flag_is_set(self):
        for flag, opens in ((None, False), ("false", False), ("true", True)):
            with self.subTest(flag):
                reached, sent = self._post_diet(flag)
                self.assertEqual(reached, ["/api/ai/parse-diet"] if opens else [])
                self.assertEqual([m["status"] for m in sent if m["type"] == "http.response.start"],
                                 [] if opens else [403])

    def _post_diet(self, flag):
        from engines.ai_budget import InternalAiAccess
        from engines.openai_runtime import settings_for

        token = "synthetic-token-" * 2
        env = {**image_env(), "FITCORE_AI_INTERNAL_TOKEN": token}
        if flag is not None:
            env["FITCORE_AI_PAID_ENABLED"] = flag
        reached, sent = [], []

        async def endpoint(scope, receive, send):
            reached.append(scope["path"])  # No response, so the closing ledger lookup never runs.

        async def send(message):
            sent.append(message)

        with patch.dict(os.environ, env):
            for name in list(os.environ):
                if name.startswith(("OPENAI_", "FITCORE_")) and name not in env:
                    del os.environ[name]
            headers = {
                "internal-token": token,
                "reservation-id": "00000000-0000-4000-8000-000000000001",
                "model": settings_for("diet").model,
                "max-input": "49152",
                "max-output": "8192",
            }
            scope = {
                "type": "http", "method": "POST", "path": "/api/ai/parse-diet",
                "headers": [(f"x-fitcore-{name}".encode(), value.encode()) for name, value in headers.items()],
            }
            asyncio.run(InternalAiAccess(endpoint)(scope, None, send))
        return reached, sent


if __name__ == "__main__":
    unittest.main()
