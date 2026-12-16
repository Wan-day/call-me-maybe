"""Tests for the model interface, the Qwen adapter and the fake model."""

import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from src.errors import CallMeMaybeError, ModelLoadError
from src.qwen import EOS_TOKEN, QwenAdapter
from tests.fakes import FakeModel, make_vocab

SIZE = 12


class StubSdk:
    """Stands in for Small_LLM_Model: same public methods, no torch.

    Attributes:
        tmp_path: Directory holding the tiny vocab files.
        fail: Name of the method that raises, or None.
    """

    def __init__(self, tmp_path: Path, fail: str | None = None) -> None:
        """Write the tiny vocab files.

        Args:
            tmp_path: Temporary directory provided by pytest.
            fail: Name of the method that should raise, or None.
        """
        self.tmp_path = tmp_path
        self.fail = fail
        (tmp_path / "vocab.json").write_text(
            json.dumps({"Ġ": 0, '"': 1, "7": 2}), encoding="utf-8"
        )
        (tmp_path / "tokenizer.json").write_text(
            json.dumps({"added_tokens": [{"id": 3, "content": EOS_TOKEN}]}),
            encoding="utf-8",
        )

    def check(self, name: str) -> None:
        """Raise if ``name`` is the method that should fail.

        Args:
            name: Name of the method being called.

        Raises:
            RuntimeError: If ``name`` equals ``fail``.
        """
        if self.fail == name:
            raise RuntimeError(f"{name} broke")

    def encode(self, text: str) -> np.ndarray:
        """Return a 2-D array like the SDK's tensor, one id per char.

        Args:
            text: Any text.

        Returns:
            An array of shape (1, len(text)).
        """
        self.check("encode")
        return np.array([[5 + i for i in range(len(text))]])

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Return SIZE floats.

        Args:
            input_ids: Ignored.

        Returns:
            SIZE logits.
        """
        self.check("get_logits_from_input_ids")
        return [float(i) for i in range(SIZE)]

    def get_path_to_vocab_file(self) -> str:
        """Return the path of the tiny vocab.json."""
        self.check("get_path_to_vocab_file")
        return str(self.tmp_path / "vocab.json")

    def get_path_to_tokenizer_file(self) -> str:
        """Return the path of the tiny tokenizer.json."""
        return str(self.tmp_path / "tokenizer.json")


# --- QwenAdapter --------------------------------------------------------


def test_encode_returns_a_list(tmp_path: Path) -> None:
    """The SDK's 2-D tensor (1, n) becomes a plain list of ints."""
    adapter = QwenAdapter.from_sdk(StubSdk(tmp_path))
    ids = adapter.encode("abc")
    assert ids == [5, 6, 7]
    assert all(type(i) is int for i in ids)


def test_logits_returns_numpy(tmp_path: Path) -> None:
    """logits gives a float numpy array of vocab size."""
    adapter = QwenAdapter.from_sdk(StubSdk(tmp_path))
    logits = adapter.logits([0, 1])
    assert isinstance(logits, np.ndarray)
    assert logits.dtype == np.float64
    assert logits.shape == (SIZE,)


def test_from_sdk_builds_the_vocab(tmp_path: Path) -> None:
    """The vocab size is the logits length; EOS is <|im_end|>."""
    adapter = QwenAdapter.from_sdk(StubSdk(tmp_path))
    assert adapter.vocab.size == SIZE
    assert adapter.vocab.eos_id == 3
    assert adapter.vocab.token_bytes(0) == b" "


def test_load_failure_names_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An SDK that cannot load raises ModelLoadError with the name."""

    def broken(model_name: str) -> None:
        raise OSError("no network")

    fake_sdk = types.ModuleType("llm_sdk")
    setattr(fake_sdk, "Small_LLM_Model", broken)
    monkeypatch.setitem(sys.modules, "llm_sdk", fake_sdk)
    with pytest.raises(ModelLoadError, match="'some/model'.*no network"):
        QwenAdapter.load("some/model")


@pytest.mark.parametrize(
    "fail", ["get_logits_from_input_ids", "get_path_to_vocab_file"]
)
def test_from_sdk_failure(tmp_path: Path, fail: str) -> None:
    """An SDK call failing while building the adapter is a load error."""
    with pytest.raises(ModelLoadError, match="cannot load model"):
        QwenAdapter.from_sdk(StubSdk(tmp_path, fail=fail))


def test_logits_failure_while_running(tmp_path: Path) -> None:
    """A logits call failing after loading is also a ModelLoadError."""
    sdk = StubSdk(tmp_path)
    adapter = QwenAdapter.from_sdk(sdk)
    sdk.fail = "get_logits_from_input_ids"
    with pytest.raises(ModelLoadError, match="failed: .*broke"):
        adapter.logits([0])


def test_encode_failure_while_running(tmp_path: Path) -> None:
    """An encode call failing after loading is also a ModelLoadError."""
    sdk = StubSdk(tmp_path)
    adapter = QwenAdapter.from_sdk(sdk)
    sdk.fail = "encode"
    with pytest.raises(ModelLoadError, match="failed: .*broke"):
        adapter.encode("a")


# --- FakeModel ----------------------------------------------------------


def make_fake(script: list[list[float]]) -> FakeModel:
    """Build a FakeModel over a 6-id vocab.

    Args:
        script: The logits to return, one list per call.

    Returns:
        The fake model.
    """
    vocab = make_vocab(
        [b'"', b"name", b'"name', b": ", b" ", None],
        {"<|im_end|>": 5},
        "<|im_end|>",
    )
    return FakeModel(vocab=vocab, script=script)


def test_fake_logits_follow_the_script() -> None:
    """logits returns the scripted arrays in order and records the ids."""
    fake = make_fake([[0.0] * 6, [1.0] * 6])
    assert list(fake.logits([1])) == [0.0] * 6
    assert list(fake.logits([1, 2])) == [1.0] * 6
    assert fake.calls == [[1], [1, 2]]


def test_fake_logits_script_used_up() -> None:
    """Calling logits more often than scripted fails the test."""
    fake = make_fake([[0.0] * 6])
    fake.logits([])
    with pytest.raises(AssertionError, match="script used up"):
        fake.logits([])


def test_fake_encode_takes_longest_token() -> None:
    """'"name": "' splits into '"name', '"', ': ', '"'."""
    assert make_fake([]).encode('"name": "') == [2, 0, 3, 0]


def test_fake_encode_unknown_text() -> None:
    """Text that matches no token raises ValueError."""
    with pytest.raises(ValueError):
        make_fake([]).encode("x")


# --- independence from the SDK -------------------------------------------


def test_model_does_not_import_the_sdk() -> None:
    """Importing src.model pulls in neither llm_sdk nor torch.

    Checked in a new Python process, because pytest may already have
    imported them.
    """
    code = (
        "import sys, src.model; "
        "assert 'llm_sdk' not in sys.modules; "
        "assert 'torch' not in sys.modules"
    )
    root = Path(__file__).resolve().parent.parent
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)


def test_model_load_error_is_a_call_me_maybe_error() -> None:
    """ModelLoadError shares the program's base error class."""
    assert issubclass(ModelLoadError, CallMeMaybeError)


# --- chat format --------------------------------------------------------


def test_qwen_wrap_prompt(tmp_path: Path) -> None:
    """The texts go into Qwen3's chat format, ending after <think>."""
    adapter = QwenAdapter.from_sdk(StubSdk(tmp_path))
    assert adapter.wrap_prompt("S", "U") == (
        "<|im_start|>system\nS<|im_end|>\n"
        "<|im_start|>user\nU<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_qwen_wrap_prompt_keeps_text_unchanged(tmp_path: Path) -> None:
    """Quotes, newlines, non-ASCII and braces are inserted as they are."""
    adapter = QwenAdapter.from_sdk(StubSdk(tmp_path))
    system = 'Say "hi"\nthen {user}'
    user = "Grüß {system} dich"
    wrapped = adapter.wrap_prompt(system, user)
    assert f"system\n{system}<|im_end|>" in wrapped
    assert f"user\n{user}<|im_end|>" in wrapped


def test_fake_wrap_prompt() -> None:
    """The fake model joins the texts with newlines."""
    assert make_fake([]).wrap_prompt("S", "U") == "S\nU\n"
