from __future__ import annotations

import io

from lisai.infra.cli.prompts import prompt_yes_no


class InteractiveInput(io.StringIO):
    def isatty(self) -> bool:
        return True


class NonInteractiveInput(io.StringIO):
    def isatty(self) -> bool:
        return False


def test_prompt_yes_no_reads_explicit_streams():
    stdout = io.StringIO()

    result = prompt_yes_no(
        "Proceed? [y/N] ",
        stdin=InteractiveInput("yes\n"),
        stdout=stdout,
    )

    assert result is True
    assert stdout.getvalue() == "Proceed? [y/N] "


def test_prompt_yes_no_can_require_interactive_input():
    stdout = io.StringIO()

    result = prompt_yes_no(
        "Proceed? [y/N] ",
        stdin=NonInteractiveInput("yes\n"),
        stdout=stdout,
        require_interactive=True,
    )

    assert result is None
    assert stdout.getvalue() == ""
