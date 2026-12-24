"""Checks on the repository itself: notebook, language rule, example environment file."""

import ast
import re
from dataclasses import replace
from pathlib import Path

import nbformat

from rafiqi.config import PLACEHOLDER_API_KEY, Settings

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "dfuc_efficientnet.ipynb"
ARABIC = re.compile(r"[\u0600-\u06FF]")


def test_notebook_is_valid_and_clean():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert code_cells
    for cell in notebook.cells:
        assert not ARABIC.search(cell.source)
        assert "/kaggle/" not in cell.source
    for cell in code_cells:
        ast.parse(cell.source)
        assert cell.outputs == [] and cell.execution_count is None


def test_notebook_imports_exist_in_the_package():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    imported = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        for node in ast.walk(ast.parse(cell.source)):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("rafiqi"):
                module = __import__(node.module, fromlist=["_"])
                for alias in node.names:
                    assert hasattr(module, alias.name), f"{node.module}.{alias.name}"
                    imported += 1
    assert imported > 10


def test_arabic_text_is_confined_to_the_messages_module():
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "src").rglob("*.py")
        if path.name != "messages_ar.py" and ARABIC.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
    for name in ("README.md", "configs/default.yaml", ".env.example", "gunicorn.conf.py"):
        assert not ARABIC.search((ROOT / name).read_text(encoding="utf-8")), name


def test_env_example_holds_placeholders_that_load():
    values = {}
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            name, _, value = line.partition("=")
            values[name] = value
    assert values["OPENROUTER_API_KEY"] == PLACEHOLDER_API_KEY
    settings = Settings.from_env(values)
    assert settings.api_key_configured is False
    # Every other value in the example file is the app's default.
    assert replace(settings, openrouter_api_key=None) == Settings.from_env({})


def test_page_template_is_packaged():
    template = ROOT / "src" / "rafiqi" / "templates" / "index.html"
    assert template.is_file()
    assert "fetch('/predict'" in template.read_text(encoding="utf-8")
