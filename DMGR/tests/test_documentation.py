from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_cbis_docs_use_reproducible_install_commands() -> None:
    docs = (ROOT / "README.md").read_text()

    assert "--no-deps" not in docs
    for command in (
        "python -m pip install -r requirements-torch-cu128.txt",
        "python -m pip install -r requirements-medical.txt",
        "python -m pip install --editable .",
    ):
        assert command in docs
