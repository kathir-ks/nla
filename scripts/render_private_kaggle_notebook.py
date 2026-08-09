#!/usr/bin/env python3
"""Render an ignored private Kaggle notebook with credentials from a local .env.

Preferred approach: add HF_TOKEN and HF_REPO_ID as Kaggle Secrets.  The project
already reads them through ``UserSecretsClient`` and no token is embedded in a
notebook.  This renderer exists only for private-kernel testing where Secrets
are unavailable.  The generated notebook contains the token and must never be
committed, shared, or uploaded to a public kernel.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


REQUIRED_KEYS = ("HF_TOKEN", "HF_REPO_ID")


def load_dotenv(path: Path) -> dict[str, str]:
    """Read the small KEY=VALUE subset needed for local credential injection."""
    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(path.read_text().splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"{path}:{line_number}: expected KEY=VALUE")
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ValueError(f"{path}:{line_number}: empty key")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


def assert_private_kernel(metadata_path: Path) -> None:
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("is_private") is not True:
        raise ValueError(
            "Refusing to embed credentials: kernel metadata must set is_private to true."
        )


def render_notebook(source_path: Path, output_path: Path, credentials: dict[str, str]) -> None:
    notebook = json.loads(source_path.read_text())
    missing = [key for key in REQUIRED_KEYS if not credentials.get(key)]
    if missing:
        raise ValueError(f"Missing required values in .env: {', '.join(missing)}")

    setup_source = [
        "# GENERATED FILE: credentials were injected from a local .env.\n",
        "# Do not commit, share, or publish this notebook. Prefer Kaggle Secrets.\n",
        "import os\n",
        f"os.environ['HF_TOKEN'] = {credentials['HF_TOKEN']!r}\n",
        f"os.environ['HF_REPO_ID'] = {credentials['HF_REPO_ID']!r}\n",
    ]
    credential_cell = {
        "cell_type": "code",
        "execution_count": None,
        "id": "local-credential-injection",
        "metadata": {"tags": ["generated", "sensitive"]},
        "outputs": [],
        "source": setup_source,
    }
    notebook["cells"] = [credential_cell, *notebook.get("cells", [])]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(notebook, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--input", type=Path, default=Path("notebooks/kaggle_nla.ipynb"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--kernel-metadata",
        type=Path,
        required=True,
        help="kernel-metadata.json for the target kernel; it must be private.",
    )
    args = parser.parse_args()

    assert_private_kernel(args.kernel_metadata)
    render_notebook(args.input, args.output, load_dotenv(args.env_file))
    print(f"Rendered sensitive private notebook: {args.output}")


if __name__ == "__main__":
    main()
