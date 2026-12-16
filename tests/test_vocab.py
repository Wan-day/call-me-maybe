"""Tests for loading the model vocabulary."""

import json
from pathlib import Path

import pytest

from src.errors import CallMeMaybeError, VocabError
from src.vocab import Vocab, byte_decoder, token_to_bytes

# A tiny vocab in the real format (token string -> id). "Ã" and "¼" are
# the two bytes of "ü" in UTF-8.
SMALL_VOCAB: dict[str, int] = {
    "Ġ": 0,
    "Ċ": 1,
    '"': 2,
    'Ġ"': 3,
    "7": 4,
    "Ã": 5,
    "¼": 6,
    "{": 7,
}
SMALL_TOKENIZER: dict[str, object] = {
    "added_tokens": [
        {"id": 8, "content": "<|im_end|>", "special": True},
        {"id": 9, "content": "<think>", "special": False},
    ]
}
SIZE = 12
EOS = "<|im_end|>"


def write_json(tmp_path: Path, name: str, data: object) -> Path:
    """Write data as JSON to a file in a temporary directory.

    Args:
        tmp_path: Temporary directory provided by pytest.
        name: File name inside the directory.
        data: Value to serialize.

    Returns:
        Path of the written file.
    """
    path = tmp_path / name
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def load(
    tmp_path: Path,
    vocab: object = SMALL_VOCAB,
    tokenizer: object = SMALL_TOKENIZER,
    size: int = SIZE,
) -> Vocab:
    """Write the two files and load them.

    Args:
        tmp_path: Temporary directory provided by pytest.
        vocab: Content of vocab.json.
        tokenizer: Content of tokenizer.json.
        size: Number of token ids.

    Returns:
        The loaded vocabulary.
    """
    return Vocab.load(
        write_json(tmp_path, "vocab.json", vocab),
        write_json(tmp_path, "tokenizer.json", tokenizer),
        size,
        EOS,
    )


# --- errors -------------------------------------------------------------


def test_vocab_error_is_a_call_me_maybe_error() -> None:
    """VocabError shares the program's base error class."""
    assert issubclass(VocabError, CallMeMaybeError)


# --- byte map -----------------------------------------------------------


def test_byte_decoder_covers_all_bytes() -> None:
    """The map has 256 entries, and the values are exactly 0..255."""
    mapping = byte_decoder()
    assert len(mapping) == 256
    assert sorted(mapping.values()) == list(range(256))


def test_space_and_newline() -> None:
    """"Ġ" decodes to a space and "Ċ" to a newline."""
    assert token_to_bytes("Ġ") == b" "
    assert token_to_bytes("Ċ") == b"\n"


@pytest.mark.parametrize("char", ['"', "{", "a", "7", "\\"])
def test_printable_ascii_maps_to_itself(char: str) -> None:
    """Printable ASCII characters decode to the same byte."""
    assert token_to_bytes(char) == char.encode("ascii")


def test_split_utf8_character() -> None:
    """"Ã" and "¼" each give one byte; together they are "ü" in UTF-8."""
    first = token_to_bytes("Ã")
    second = token_to_bytes("¼")
    assert len(first) == len(second) == 1
    assert (first + second).decode("utf-8") == "ü"


def test_unknown_character_raises() -> None:
    """A character outside the byte map raises VocabError."""
    with pytest.raises(VocabError, match="byte-level map"):
        token_to_bytes("a€")


# --- Vocab.load ---------------------------------------------------------


def test_load_inverts_the_vocab(tmp_path: Path) -> None:
    """Each id gives back the bytes of its token."""
    vocab = load(tmp_path)
    for text, token_id in SMALL_VOCAB.items():
        assert vocab.token_bytes(token_id) == token_to_bytes(text)
    assert vocab.token_bytes(3) == b' "'


def test_ids_without_token(tmp_path: Path) -> None:
    """With size larger than the vocab, the extra ids have no bytes."""
    vocab = load(tmp_path)
    assert vocab.size == SIZE
    for token_id in (10, 11):
        assert vocab.token_bytes(token_id) is None
        assert not vocab.is_special(token_id)


def test_token_bytes_out_of_range(tmp_path: Path) -> None:
    """An id outside 0..size-1 raises IndexError."""
    vocab = load(tmp_path)
    for token_id in (-1, SIZE):
        with pytest.raises(IndexError):
            vocab.token_bytes(token_id)


def test_special_tokens_and_eos(tmp_path: Path) -> None:
    """Added tokens are special, have no bytes, and EOS is <|im_end|>."""
    vocab = load(tmp_path)
    assert vocab.special == {"<|im_end|>": 8, "<think>": 9}
    assert vocab.eos_id == 8
    for token_id in (8, 9):
        assert vocab.is_special(token_id)
        assert vocab.token_bytes(token_id) is None
    assert not vocab.is_special(0)


@pytest.mark.parametrize("missing", ["vocab.json", "tokenizer.json"])
def test_missing_file_raises(tmp_path: Path, missing: str) -> None:
    """A vocab or tokenizer path that does not exist raises VocabError."""
    paths = {
        "vocab.json": write_json(tmp_path, "vocab.json", SMALL_VOCAB),
        "tokenizer.json": write_json(
            tmp_path, "tokenizer.json", SMALL_TOKENIZER
        ),
    }
    paths[missing].unlink()
    with pytest.raises(VocabError, match="file not found"):
        Vocab.load(paths["vocab.json"], paths["tokenizer.json"], SIZE, EOS)


def test_invalid_json_raises(tmp_path: Path) -> None:
    """A file that is not JSON raises VocabError."""
    bad = tmp_path / "vocab.json"
    bad.write_text("{not json", encoding="utf-8")
    tokenizer = write_json(tmp_path, "tokenizer.json", SMALL_TOKENIZER)
    with pytest.raises(VocabError, match="invalid JSON"):
        Vocab.load(bad, tokenizer, SIZE, EOS)


@pytest.mark.parametrize("data", [["Ġ", 0], 42])
def test_vocab_not_an_object_raises(tmp_path: Path, data: object) -> None:
    """A JSON array or number instead of an object raises VocabError."""
    with pytest.raises(VocabError, match="expected a JSON object"):
        load(tmp_path, vocab=data)


def test_duplicate_id_raises(tmp_path: Path) -> None:
    """Two tokens with the same id raise VocabError."""
    with pytest.raises(VocabError, match="used twice"):
        load(tmp_path, vocab={"a": 0, "b": 0})


def test_special_id_clashing_with_vocab_raises(tmp_path: Path) -> None:
    """An added token with an id already in vocab.json raises VocabError."""
    tokenizer = {"added_tokens": [{"id": 0, "content": EOS}]}
    with pytest.raises(VocabError, match="used twice"):
        load(tmp_path, tokenizer=tokenizer)


@pytest.mark.parametrize("bad_id", [-1, SIZE, "3", 1.5, True])
def test_bad_id_raises(tmp_path: Path, bad_id: object) -> None:
    """A negative id, one >= size, or a non-integer raises VocabError."""
    with pytest.raises(VocabError, match="token id"):
        load(tmp_path, vocab={"a": bad_id})


@pytest.mark.parametrize(
    "tokenizer",
    [
        {},
        {"added_tokens": {"id": 8}},
        {"added_tokens": [{"id": 8}]},
        {"added_tokens": ["<|im_end|>"]},
        {"added_tokens": [{"id": "8", "content": EOS}]},
    ],
)
def test_bad_added_tokens_raise(tmp_path: Path, tokenizer: object) -> None:
    """Missing or malformed "added_tokens" raises VocabError."""
    with pytest.raises(VocabError):
        load(tmp_path, tokenizer=tokenizer)


def test_missing_eos_raises(tmp_path: Path) -> None:
    """A tokenizer.json without the EOS token raises VocabError."""
    tokenizer = {"added_tokens": [{"id": 9, "content": "<think>"}]}
    with pytest.raises(VocabError, match="EOS"):
        load(tmp_path, tokenizer=tokenizer)


def test_unknown_character_in_file_raises(tmp_path: Path) -> None:
    """A vocab.json token outside the byte map raises VocabError."""
    with pytest.raises(VocabError, match="byte-level map"):
        load(tmp_path, vocab={"€": 0})
