"""The real model: Qwen through the provided ``llm_sdk``."""

from pathlib import Path
from typing import Any

import numpy as np

from src.errors import ModelLoadError
from src.model import Logits, Model
from src.vocab import Vocab

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
EOS_TOKEN = "<|im_end|>"

# Qwen3's chat template (tokenizer_config.json) for one system and one
# user message, with thinking turned off: the empty <think> block makes
# the model answer directly. The public SDK cannot read the template, so
# it is written out here.
CHAT_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{user}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


class QwenAdapter(Model):
    """Wraps ``llm_sdk.Small_LLM_Model`` behind the ``Model`` interface.

    Only public SDK methods are used. Every SDK failure becomes a
    ModelLoadError that names the model.

    Attributes:
        sdk: The ``Small_LLM_Model`` instance. Typed ``Any`` because the
            SDK has no type hints and tests pass a small stand-in object.
        model_name: Hugging Face name of the model, for error messages.
    """

    sdk: Any
    model_name: str

    @classmethod
    def load(cls, model_name: str = DEFAULT_MODEL) -> "QwenAdapter":
        """Load the model through the SDK and build the adapter.

        ``llm_sdk`` is imported here, not at the top of the module,
        because importing it loads torch, which takes several seconds.

        Args:
            model_name: Hugging Face name of the model.

        Returns:
            The ready adapter.

        Raises:
            ModelLoadError: If the SDK or the model cannot be loaded.
            VocabError: If the model's vocabulary files are malformed.
        """
        try:
            from llm_sdk import Small_LLM_Model

            sdk = Small_LLM_Model(model_name=model_name)
        except Exception as error:
            raise ModelLoadError(
                f"cannot load model '{model_name}': {error}"
            ) from None
        return cls.from_sdk(sdk, model_name)

    @classmethod
    def from_sdk(
        cls, sdk: Any, model_name: str = DEFAULT_MODEL
    ) -> "QwenAdapter":
        """Build the adapter around an SDK object that is already loaded.

        Makes one logits call to learn the vocab size, because the logits
        array is longer than the vocab files and the public SDK has no
        other way to tell its length.

        Args:
            sdk: A ``Small_LLM_Model``, or a stand-in with the same
                public methods.
            model_name: Hugging Face name of the model, for messages.

        Returns:
            The ready adapter.

        Raises:
            ModelLoadError: If a call to the SDK fails.
            VocabError: If the model's vocabulary files are malformed.
        """
        try:
            size = len(sdk.get_logits_from_input_ids([0]))
            vocab_path = Path(sdk.get_path_to_vocab_file())
            tokenizer_path = Path(sdk.get_path_to_tokenizer_file())
        except Exception as error:
            raise ModelLoadError(
                f"cannot load model '{model_name}': {error}"
            ) from None
        vocab = Vocab.load(vocab_path, tokenizer_path, size, EOS_TOKEN)
        return cls(vocab=vocab, sdk=sdk, model_name=model_name)

    def logits(self, ids: list[int]) -> Logits:
        """Score every possible next token with the SDK.

        Args:
            ids: The token ids so far.

        Returns:
            The raw scores as a float64 numpy array of ``vocab.size``.

        Raises:
            ModelLoadError: If the SDK call fails.
        """
        try:
            raw = self.sdk.get_logits_from_input_ids(ids)
        except Exception as error:
            raise ModelLoadError(
                f"model '{self.model_name}' failed: {error}"
            ) from None
        return np.asarray(raw, dtype=np.float64)

    def encode(self, text: str) -> list[int]:
        """Turn text into token ids with the SDK's tokenizer.

        The SDK returns a 2-D tensor of shape (1, n); its only row is
        converted to a plain list right away.

        Args:
            text: Any text.

        Returns:
            The token ids, in order.

        Raises:
            ModelLoadError: If the SDK call fails.
        """
        try:
            ids: list[int] = self.sdk.encode(text)[0].tolist()
        except Exception as error:
            raise ModelLoadError(
                f"model '{self.model_name}' failed: {error}"
            ) from None
        return ids

    def wrap_prompt(self, system: str, user: str) -> str:
        """Put the texts into Qwen3's chat format, thinking turned off.

        The texts are inserted unchanged. A text that itself contains
        ``<|im_end|>`` would be encoded as the real special token; this
        is accepted as too unlikely to handle.

        Args:
            system: Instructions and the function list.
            user: The user's request.

        Returns:
            The full prompt, ending right after the empty think block.
        """
        return CHAT_TEMPLATE.format(system=system, user=user)
