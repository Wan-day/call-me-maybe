"""Exceptions raised by the program's modules."""


class CallMeMaybeError(Exception):
    """Base class for every error the program reports to the user.

    The message is meant to be shown to the user as is.
    """


class InputFileError(CallMeMaybeError):
    """An input file is missing, unreadable, or does not match its schema.

    The message is meant to be shown to the user as is.
    """


class VocabError(CallMeMaybeError):
    """A model vocabulary file is missing, unreadable, or malformed.

    Raised while loading ``vocab.json`` or ``tokenizer.json``: missing or
    unreadable file, invalid JSON, wrong structure, an id that is not an
    integer, out of range or used twice, a token character outside the
    byte-level map, or a missing EOS token. The message is meant to be
    shown to the user as is.
    """


class ModelLoadError(CallMeMaybeError):
    """The language model failed to load or failed while running.

    Covers both cases: creating the model (no network, unknown model
    name, not enough memory, ...) and a later call to it (encoding text
    or computing logits). The message names the model and the cause and
    is meant to be shown to the user as is.
    """
