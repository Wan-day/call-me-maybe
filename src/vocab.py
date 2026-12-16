"""Load the model vocabulary and turn every token into its raw bytes."""

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from src.errors import VocabError


def byte_decoder() -> dict[str, int]:
    """Build the GPT-2 byte-level map from vocab character to byte value.

    Byte-level BPE vocabularies write every byte as one printable
    character. Bytes that are already printable (``!`` to ``~``, ``¡`` to
    ``¬``, ``®`` to ``ÿ``) stand for themselves. The other 68 bytes (space,
    newline, control bytes, ...) are shifted to ``chr(256 + n)`` in byte
    order, which is why a space is written ``Ġ`` and a newline ``Ċ``.

    Returns:
        A dict with 256 entries, one per byte value 0..255.
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    mapping: dict[str, int] = {chr(b): b for b in printable}
    shift = 0
    for b in range(256):
        if b not in printable:
            mapping[chr(256 + shift)] = b
            shift += 1
    return mapping


_BYTE_DECODER: dict[str, int] = byte_decoder()


def token_to_bytes(token: str) -> bytes:
    """Convert one vocab token string into the raw bytes it stands for.

    Each character is looked up in the byte-level map. The result can be
    part of a multi-byte UTF-8 character: ``"Ã"`` gives ``b"\\xc3"``.

    Args:
        token: A token string as written in ``vocab.json``, e.g. ``"Ġ\\""``.

    Returns:
        The token's bytes, e.g. ``b' "'``.

    Raises:
        VocabError: If a character is not in the byte-level map.
    """
    try:
        return bytes(_BYTE_DECODER[char] for char in token)
    except KeyError as error:
        raise VocabError(
            f"token {token!r}: character {error.args[0]!r} is not in the "
            "byte-level map"
        ) from None


class Vocab(BaseModel):
    """Every token id of the model, with the raw bytes it produces.

    The decoder uses it to know what text each token would add, so it can
    mask the tokens that break the JSON grammar.

    Facts from the real Qwen3-0.6B files (checked 2026-11-20):
    - vocab.json maps token string -> id, 151,643 entries, ids 0..151,642.
    - Special tokens (<|im_end|> = 151,645 is EOS, <think>, ...) are only
      in tokenizer.json under "added_tokens", ids 151,643..151,668.
    - The logits list has 151,936 entries: ids 151,669..151,935 have no
      token at all.

    Attributes:
        tokens: The bytes of each id, indexed by id. Its length is the
            vocab size (the logits length). ``None`` for special tokens
            and for ids without a token.
        special: Every added token from tokenizer.json, content -> id.
            All of them count as special, even those marked
            ``"special": false`` (such as ``<think>``).
        eos_id: Id of the end-of-sequence token.
    """

    model_config = ConfigDict(frozen=True)

    tokens: tuple[bytes | None, ...]
    special: dict[str, int]
    eos_id: int

    @property
    def size(self) -> int:
        """Number of token ids, equal to the logits length."""
        return len(self.tokens)

    @classmethod
    def load(
        cls, vocab_path: Path, tokenizer_path: Path, size: int,
        eos_token: str,
    ) -> "Vocab":
        """Build a Vocab from the model's files.

        Args:
            vocab_path: ``vocab.json``, from ``get_path_to_vocab_file()``.
                A JSON object mapping token string to id.
            tokenizer_path: ``tokenizer.json``, from
                ``get_path_to_tokenizer_file()``. Only its
                ``added_tokens`` list is read.
            size: Number of token ids, i.e. the logits length. May be
                larger than the number of tokens in the files.
            eos_token: Content of the end-of-sequence token, e.g.
                ``"<|im_end|>"``. Must be one of the added tokens.

        Returns:
            The loaded vocabulary.

        Raises:
            VocabError: If a file is missing, unreadable, or not valid
                JSON; if the structure is wrong; if an id is not an
                integer, is outside 0..size-1, or is used twice; if a
                token has a character outside the byte-level map; or if
                ``eos_token`` is not an added token.
        """
        vocab = _read_json(vocab_path)
        if not isinstance(vocab, dict):
            raise VocabError(f"{vocab_path}: expected a JSON object")
        tokenizer = _read_json(tokenizer_path)
        if not isinstance(tokenizer, dict):
            raise VocabError(f"{tokenizer_path}: expected a JSON object")
        added = tokenizer.get("added_tokens")
        if not isinstance(added, list):
            raise VocabError(
                f"{tokenizer_path}: 'added_tokens' must be a list"
            )

        tokens: list[bytes | None] = [None] * size
        used: set[int] = set()
        for text, token_id in vocab.items():
            checked = _check_id(vocab_path, token_id, size, used)
            tokens[checked] = token_to_bytes(text)

        special: dict[str, int] = {}
        for entry in added:
            if not isinstance(entry, dict) or not isinstance(
                entry.get("content"), str
            ):
                raise VocabError(
                    f"{tokenizer_path}: each added token needs a string "
                    "'content' and an integer 'id'"
                )
            checked = _check_id(tokenizer_path, entry.get("id"), size, used)
            special[entry["content"]] = checked

        if eos_token not in special:
            raise VocabError(
                f"{tokenizer_path}: EOS token {eos_token!r} not found in "
                "'added_tokens'"
            )
        return cls(
            tokens=tuple(tokens), special=special,
            eos_id=special[eos_token],
        )

    def token_bytes(self, token_id: int) -> bytes | None:
        """Return the raw bytes of one token.

        Args:
            token_id: A token id in 0..size-1.

        Returns:
            The token's bytes, or None for a special token or an id with
            no token.

        Raises:
            IndexError: If the id is outside 0..size-1.
        """
        if not 0 <= token_id < self.size:
            raise IndexError(f"token id {token_id} out of range")
        return self.tokens[token_id]

    def is_special(self, token_id: int) -> bool:
        """Tell whether an id is one of the added tokens of tokenizer.json.

        Args:
            token_id: Any integer.

        Returns:
            True if the id belongs to an added token.
        """
        return token_id in self.special.values()


def _read_json(path: Path) -> Any:
    """Read and parse a JSON file.

    Args:
        path: File to read, decoded as UTF-8.

    Returns:
        The parsed JSON value.

    Raises:
        VocabError: If the file cannot be read or is not valid JSON.
    """
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        raise VocabError(f"{path}: file not found") from None
    except IsADirectoryError:
        raise VocabError(f"{path}: is a directory") from None
    except PermissionError:
        raise VocabError(f"{path}: permission denied") from None
    except UnicodeDecodeError:
        raise VocabError(f"{path}: not a UTF-8 text file") from None
    except json.JSONDecodeError as error:
        raise VocabError(f"{path}: invalid JSON ({error.msg})") from None
    except RecursionError:
        raise VocabError(f"{path}: JSON nested too deeply") from None
    except OSError as error:
        raise VocabError(f"{path}: {error.strerror}") from None


def _check_id(path: Path, token_id: Any, size: int, used: set[int]) -> int:
    """Check that a token id is a new integer in 0..size-1, and record it.

    Args:
        path: File the id comes from, for the error message.
        token_id: The value read from the file.
        size: Number of token ids.
        used: Ids seen so far. The id is added to it.

    Returns:
        The id, now known to be an int.

    Raises:
        VocabError: If the id is not an integer, is out of range, or was
            already used.
    """
    # bool is a subclass of int, but true/false are not ids.
    if isinstance(token_id, bool) or not isinstance(token_id, int):
        raise VocabError(f"{path}: token id {token_id!r} is not an integer")
    if not 0 <= token_id < size:
        raise VocabError(
            f"{path}: token id {token_id} is outside 0..{size - 1}"
        )
    if token_id in used:
        raise VocabError(f"{path}: token id {token_id} is used twice")
    used.add(token_id)
    return token_id
