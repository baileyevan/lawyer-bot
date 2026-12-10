"""Ingestion errors. Every message is one line that is safe to print."""


class IngestError(Exception):
    """A runtime problem (network, file, data). The CLI exits with code 1."""

    exit_code = 1


class InputError(IngestError):
    """Bad input from the user or a refused run. The CLI exits with code 2."""

    exit_code = 2
