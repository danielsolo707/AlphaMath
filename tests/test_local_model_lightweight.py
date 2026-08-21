from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import local_model


class TemplateTokenizer:
    chat_template = "test-template"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[list[dict[str, str]], bool, bool]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str:
        self.calls.append((messages, tokenize, add_generation_prompt))
        if self.fail:
            raise RuntimeError("template unavailable")
        return "templated prompt"


class PlainTokenizer:
    chat_template = None


class LocalModelLightweightTests(unittest.TestCase):
    def _prompt_llm(self, tokenizer: object) -> local_model.TransformersMathLLM:
        llm = object.__new__(local_model.TransformersMathLLM)
        llm.tokenizer = tokenizer
        return llm

    def test_resolve_model_path_prefers_existing_local_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(
                local_model.resolve_model_path("hub/model", directory),
                str(Path(directory)),
            )
        self.assertEqual(local_model.resolve_model_path("hub/model"), "hub/model")

    def test_resolve_model_path_rejects_missing_directory(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "llm.model_path does not exist"):
            local_model.resolve_model_path("hub/model", "/definitely/missing/alphamath-model")

    def test_pick_dtype_handles_cpu_aliases_and_unknown_values(self) -> None:
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
        )
        with patch.dict(sys.modules, {"torch": fake_torch}):
            self.assertEqual(local_model._pick_dtype(None), "fp32")
            self.assertEqual(local_model._pick_dtype("fp16"), "fp16")
            self.assertEqual(local_model._pick_dtype("bfloat16"), "bf16")
            with self.assertRaisesRegex(ValueError, "Unknown torch_dtype"):
                local_model._pick_dtype("float128")

    def test_format_prompt_uses_chat_template_when_available(self) -> None:
        tokenizer = TemplateTokenizer()
        messages = [{"role": "user", "content": "Solve 1+1."}]

        result = self._prompt_llm(tokenizer)._format_prompt(messages)

        self.assertEqual(result, "templated prompt")
        self.assertEqual(tokenizer.calls, [(messages, False, True)])

    def test_format_prompt_falls_back_when_template_fails(self) -> None:
        tokenizer = TemplateTokenizer(fail=True)
        messages = [
            {"role": "system", "content": "Be precise."},
            {"role": "user", "content": "Find x."},
        ]

        result = self._prompt_llm(tokenizer)._format_prompt(messages)

        self.assertEqual(result, "User: Be precise.\n\nFind x.\n\nAssistant:")

    def test_format_prompt_preserves_assistant_history_in_fallback(self) -> None:
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Second question"},
        ]

        result = self._prompt_llm(PlainTokenizer())._format_prompt(messages)

        self.assertEqual(
            result,
            "System: Be concise.\n\nUser: First question\n\n"
            "Assistant: First answer\n\nUser: Second question\n\nAssistant:",
        )

    def test_build_transformers_llm_forwards_configuration(self) -> None:
        config = {
            "model": "Qwen/test",
            "model_path": "/models/test",
            "local_files_only": True,
            "load_in_4bit": True,
            "load_in_8bit": True,
            "torch_dtype": "bf16",
            "device_map": "cpu",
            "max_new_tokens": 321,
            "trust_remote_code": True,
            "revision": "v1",
        }
        sentinel = object()
        with patch("src.local_model.TransformersMathLLM", return_value=sentinel) as constructor:
            result = local_model.build_transformers_llm(config)

        self.assertIs(result, sentinel)
        constructor.assert_called_once_with(
            model="Qwen/test",
            model_path="/models/test",
            local_files_only=True,
            load_in_4bit=True,
            load_in_8bit=True,
            torch_dtype="bf16",
            device_map="cpu",
            max_new_tokens=321,
            trust_remote_code=True,
            revision="v1",
        )


if __name__ == "__main__":
    unittest.main()
