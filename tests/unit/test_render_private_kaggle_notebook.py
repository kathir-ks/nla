"""Tests for rendering an ignored private Kaggle notebook with local credentials."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT_PATH = Path(__file__).parents[2] / "scripts" / "render_private_kaggle_notebook.py"
SPEC = importlib.util.spec_from_file_location("render_private_kaggle_notebook", SCRIPT_PATH)
assert SPEC and SPEC.loader
renderer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(renderer)


def test_render_injects_credentials_as_first_cell(tmp_path: Path):
    source = tmp_path / "source.ipynb"
    source.write_text(json.dumps({"nbformat": 4, "nbformat_minor": 5, "cells": []}))
    output = tmp_path / "rendered.ipynb"

    renderer.render_notebook(
        source, output, {"HF_TOKEN": "hf_test_token", "HF_REPO_ID": "user/repo"}
    )

    rendered = json.loads(output.read_text())
    source_text = "".join(rendered["cells"][0]["source"])
    assert rendered["cells"][0]["id"] == "local-credential-injection"
    assert "hf_test_token" in source_text
    assert "user/repo" in source_text


def test_renderer_rejects_public_kernel_metadata(tmp_path: Path):
    metadata = tmp_path / "kernel-metadata.json"
    metadata.write_text(json.dumps({"is_private": False}))

    with pytest.raises(ValueError, match="is_private"):
        renderer.assert_private_kernel(metadata)


def test_load_dotenv_supports_comments_quotes_and_export(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nexport HF_TOKEN='hf_test'\nHF_REPO_ID=user/repo\n")

    assert renderer.load_dotenv(env_file) == {"HF_TOKEN": "hf_test", "HF_REPO_ID": "user/repo"}
