import sys

import pytest

from IMDLBenCo.cli import main
from IMDLBenCo.cli_funcs.cli_init import _copy_model_docs
from IMDLBenCo.utils.paths import BencoPath


def test_model_zoo_init_copies_and_indexes_all_guides(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["benco", "init", "model_zoo"])
    (tmp_path / "README.md").write_text("Project notes", encoding="utf-8")
    main()

    docs = tmp_path / "model_zoo"
    index = (docs / "README.md").read_text(encoding="utf-8")
    source = BencoPath.get_model_zoo_dir()
    guides = sorted(source.glob("*/README.md"))
    assert guides
    for guide in guides:
        relative = guide.relative_to(source)
        assert (docs / relative).read_bytes() == guide.read_bytes()
        assert f"](./{relative.as_posix()})" in index

    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "Project notes"
    assert (tmp_path / "runs/demo_train_cat_net.sh").is_file()
    assert (tmp_path / "configs/CAT_full.yaml").is_file()
    assert (tmp_path / "train.py").is_file()
    assert (tmp_path / "test_datasets.json").is_file()


@pytest.mark.parametrize("choice", ["all", "none"])
def test_model_docs_discovery_and_overwrite(tmp_path, monkeypatch, choice):
    source = tmp_path / "package" / "model_zoo"
    model = source / "new_model"
    model.mkdir(parents=True)
    (model / "README.md").write_text("[License](./LICENSE)", encoding="utf-8")
    (model / "LICENSE").write_text("License", encoding="utf-8")
    (model / "UPSTREAM_NOTICE.md").write_text("Notice", encoding="utf-8")
    (model / "weights.pth").touch()
    (model / "model.py").touch()
    (source / "no_guide").mkdir()
    monkeypatch.setattr(BencoPath, "get_model_zoo_dir", lambda: source)
    monkeypatch.chdir(tmp_path)
    _copy_model_docs()
    _copy_model_docs()  # Identical files need no confirmation.

    docs = tmp_path / "model_zoo"
    assert "](./new_model/README.md)" in (docs / "README.md").read_text(encoding="utf-8")
    assert not (docs / "no_guide").exists()
    assert {p.name for p in (docs / "new_model").iterdir()} == {"README.md", "LICENSE", "UPSTREAM_NOTICE.md"}
    for name in ("README.md", "UPSTREAM_NOTICE.md"):
        (docs / "new_model" / name).write_text("Local notes", encoding="utf-8")
    (docs / "new_model" / "LICENSE").unlink()

    answers = iter([choice])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    _copy_model_docs()
    for name in ("README.md", "UPSTREAM_NOTICE.md"):
        expected = (model / name).read_bytes() if choice == "all" else b"Local notes"
        assert (docs / "new_model" / name).read_bytes() == expected
    assert (docs / "new_model" / "LICENSE").read_bytes() == b"License"


def test_backbone_init_does_not_copy_model_docs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["benco", "init", "backbone"])
    main()
    assert (tmp_path / "runs").is_dir()
    assert not (tmp_path / "model_zoo").exists()
