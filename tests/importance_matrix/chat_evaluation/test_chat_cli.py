# Check how the chat CLI passes arguments to the selected command.
# Run with python -m pytest tests/importance_matrix/chat_evaluation/test_chat_cli.py.
from unittest.mock import Mock

import importlib

from src.importance_matrix.chat_evaluation import __main__ as cli


def test_analyze_dispatches_to_research_with_the_subcommand(monkeypatch):
    main = Mock()
    module = Mock(main=main)
    load = Mock(return_value=module)
    monkeypatch.setattr(cli.sys, "argv", ["chat_evaluation", "analyze", "--help"])
    monkeypatch.setattr(importlib, "import_module", load)

    cli.main()

    load.assert_called_once_with(".research", cli.__package__)
    main.assert_called_once_with()
    assert cli.sys.argv == ["chat_evaluation", "analyze", "--help"]
