"""Exceptions of the AI package (stdlib only, so the CLI can import them without loading torch)."""


class ModelLoadError(Exception):
    """A model file is known to be unusable (old format version or incompatible encoding/architecture).

    Deliberately not a ValueError, so that genuine bugs while loading are never mistaken for it.
    """
