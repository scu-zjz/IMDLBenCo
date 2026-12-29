import json
import shlex
import sys
from pathlib import Path, PureWindowsPath

import pytest
import torch
import yaml

from IMDLBenCo.cli import main
from IMDLBenCo.registry import MODELS
from IMDLBenCo.training_scripts.test_save_images import _load_checkpoint
from IMDLBenCo.utils.paths import BencoPath


PLACEHOLDER = "<your own path>"


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["benco", "init", "model_zoo"])
    main()
    return tmp_path


def test_demo_paths_and_model_names(project):
    # Inspect the generated commands without executing any training code.
    runs = BencoPath.get_model_zoo_runs_dir()
    scripts = sorted(runs.rglob("*.sh"))
    assert scripts
    for source in scripts:
        script = project / "runs" / source.relative_to(runs)
        command = script.read_text(encoding="utf-8").replace("\\\n", " ")
        args = shlex.split(command, comments=True)
        entries = [arg for arg in args if arg.endswith(".py")]
        assert entries, script
        for index, arg in enumerate(args):
            if arg == "--model":
                assert args[index + 1] in MODELS, script
            value = arg.split("=", 1)[-1]
            # Also catch Windows drives and rooted paths when CI runs on Linux.
            assert not PureWindowsPath(value).anchor, (script, arg)
            if value.endswith((".py", ".json", ".yml", ".yaml")):
                assert ".." not in Path(value).parts and (project / value).is_file(), (script, arg)
            if "<your" in value:  # An unquoted placeholder splits into multiple arguments.
                assert value.startswith(PLACEHOLDER), (script, arg)
            if value.endswith((".pth", ".pth.tar", ".pt")):
                assert value.startswith(PLACEHOLDER + "/"), (script, arg)
            if arg in ("--data_path", "--test_data_path"):
                path = args[index + 1]
                if arg == "--data_path" and path == "./balanced_dataset.json":
                    continue
                assert path.startswith(PLACEHOLDER + "/"), (script, path)
            if arg == "--test_data_json":
                assert args[index + 1] == "./test_datasets.json", script

        if "--checkpoint_path" in args:
            checkpoint = args[args.index("--checkpoint_path") + 1]
            if "test.py" in {Path(entry).name for entry in entries}:
                assert checkpoint == PLACEHOLDER, script
            else:
                assert checkpoint.endswith(".pth"), script


def test_dataset_and_weight_templates(project):
    balanced = json.loads((project / "balanced_dataset.json").read_text(encoding="utf-8"))
    datasets = json.loads((project / "test_datasets.json").read_text(encoding="utf-8"))
    paths = [path for _, path in balanced] + list(datasets.values())
    configs = project / "configs"
    cat = yaml.safe_load((configs / "CAT_full.yaml").read_text(encoding="utf-8"))
    trufor = yaml.safe_load((configs / "trufor.yaml").read_text(encoding="utf-8"))
    paths.extend([cat["MODEL"]["PRETRAINED_RGB"], cat["MODEL"]["PRETRAINED_DCT"], trufor["TEST"]["MODEL_FILE"]])
    for path in paths:
        assert path.startswith(PLACEHOLDER + "/"), path


@pytest.mark.parametrize("absolute", [False, True])
def test_save_images_checkpoint_path(tmp_path, monkeypatch, absolute):
    monkeypatch.chdir(tmp_path)
    path = Path("my weights") / "checkpoint-0.pth"
    path.parent.mkdir()
    model = torch.nn.Linear(1, 1, bias=False)
    weight = torch.ones_like(model.weight)
    torch.save({"model": {"weight": weight}}, path)

    _load_checkpoint(model, str(path.resolve() if absolute else path), "cpu")
    assert torch.equal(model.weight, weight)
