"""A fake language model for tests: tiny vocab, scripted logits."""

import numpy as np
from pydantic import PrivateAttr

from src.model import Logits, Model
from src.vocab import Vocab


def make_vocab(
    tokens: list[bytes | None], special: dict[str, int], eos: str
) -> Vocab:
    """Build a Vocab directly, without files.

    Args:
        tokens: Bytes of each id, indexed by id. None for special tokens
            and ids without a token.
        special: Special token content -> id.
        eos: Content of the EOS token; must be a key of ``special``.

    Returns:
        The vocabulary.
    """
    return Vocab(tokens=tuple(tokens), special=special, eos_id=special[eos])


class FakeModel(Model):
    """A model whose logits are chosen by the test.

    Each call to ``logits`` returns the next array of ``script``, so a
    test can make any token look most likely, including invalid ones.

    Attributes:
        script: The logits to return, one list per call, in order. Each
            list has ``vocab.size`` values.
    """

    script: list[list[float]]
    _calls: list[list[int]] = PrivateAttr(default_factory=list)

    @property
    def calls(self) -> list[list[int]]:
        """The ids passed to each ``logits`` call so far, in order."""
        return self._calls

    def logits(self, ids: list[int]) -> Logits:
        """Return the next scripted logits.

        Args:
            ids: The token ids so far; recorded in ``calls``.

        Returns:
            The next array of the script.

        Raises:
            AssertionError: If the script is used up, which means the
                code under test called the model more often than the
                test expected.
        """
        assert len(self._calls) < len(self.script), "script used up"
        self._calls.append(list(ids))
        return np.asarray(self.script[len(self._calls) - 1], dtype=float)

    def encode(self, text: str) -> list[int]:
        """Split text into ids by taking the longest matching token.

        Args:
            text: Text made only of the vocab's tokens.

        Returns:
            The token ids, in order.

        Raises:
            ValueError: If part of the text matches no token.
        """
        data = text.encode("utf-8")
        ids: list[int] = []
        while data:
            matches = [
                (len(token), token_id)
                for token_id, token in enumerate(self.vocab.tokens)
                if token and data.startswith(token)
            ]
            if not matches:
                raise ValueError(f"no token matches the start of {data!r}")
            length, token_id = max(matches)
            ids.append(token_id)
            data = data[length:]
        return ids

    def wrap_prompt(self, system: str, user: str) -> str:
        """Join the texts with newlines; tests do not need a real format.

        Args:
            system: Instructions and the function list.
            user: The user's request.

        Returns:
            ``system + "\\n" + user + "\\n"``.
        """
        return system + "\n" + user + "\n"
