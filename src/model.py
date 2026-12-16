"""The interface between the decoder and a language model."""

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from src.vocab import Vocab

Logits = npt.NDArray[np.float64]


class Model(BaseModel):
    """What the decoder needs from a language model.

    The decoder only talks to this class, never to ``llm_sdk``. The real
    model (``QwenAdapter`` in ``src/qwen.py``) and the test model
    (``FakeModel`` in ``tests/fakes.py``) are subclasses that fill in
    ``logits`` and ``encode``. This module must not import ``llm_sdk``,
    so that the decoder and its tests run without torch.

    Attributes:
        vocab: The model's tokens: bytes per id, special tokens, EOS id.
            ``vocab.size`` is the length of every logits array.
    """

    model_config = ConfigDict(frozen=True)

    vocab: Vocab

    def logits(self, ids: list[int]) -> Logits:
        """Score every possible next token.

        Args:
            ids: The token ids so far (prompt and generated tokens).

        Returns:
            One raw score (no softmax) per token id, ``vocab.size``
            values. A higher score means a more likely next token.

        Raises:
            ModelLoadError: If the model fails.
        """
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        """Turn text into token ids.

        Args:
            text: Any text, e.g. the prompt or a forced JSON fragment.

        Returns:
            The token ids, in order.

        Raises:
            ModelLoadError: If the model fails.
        """
        raise NotImplementedError

    def wrap_prompt(self, system: str, user: str) -> str:
        """Put the texts into this model's chat format.

        The result ends exactly where the model's answer starts, so the
        decoder can begin generating the JSON call right after it.

        Args:
            system: Instructions and the function list.
            user: The user's request.

        Returns:
            The full prompt text, ready for ``encode``.
        """
        raise NotImplementedError
