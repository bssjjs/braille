import pytest
import yaml

from braille.cli import main
from braille.common.config import load_config_file
from braille.common.errors import ConfigError
from braille.common.yaml_io import dump_yaml
from braille.data.config import load_dataset_config
from braille.models.config import get_model_entry, load_models_config


def test_strict_yaml_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "dup.yaml"
    path.write_text("a: 1\na: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError) as excinfo:
        load_config_file(path, tmp_path)
    message = str(excinfo.value)
    assert "dup.yaml" in message
    assert "重复键" in message
    assert "line 2" in message


def test_validation_error_names_file_and_field(workspace):
    path = workspace.root / "configs" / "datasets" / "tiny.yaml"
    text = path.read_text(encoding="utf-8").replace("channels: 3", "channels: 7")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError) as excinfo:
        load_dataset_config("tiny", workspace.root)
    message = str(excinfo.value)
    assert "configs/datasets/tiny.yaml" in message
    assert "channels" in message
    assert "可选值" in message


def test_disabled_model_and_unknown_model(workspace):
    path = workspace.root / "configs" / "models.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["models"]["small_cnn"]["enabled"] = False
    dump_yaml(path, data)
    cfg = load_models_config(root=workspace.root)
    with pytest.raises(ConfigError) as excinfo:
        get_model_entry(cfg, "small_cnn")
    assert "models.small_cnn.enabled" in str(excinfo.value)
    assert "停用" in str(excinfo.value)
    with pytest.raises(ConfigError) as excinfo:
        get_model_entry(cfg, "bogus")
    assert "models.bogus" in str(excinfo.value)
    assert "不在清单" in str(excinfo.value)


def test_cli_error_prints_actionable_message(workspace, monkeypatch, capsys):
    monkeypatch.setenv("BRAILLE_ROOT", str(workspace.root))
    code = main(["prepare", "missing"])
    captured = capsys.readouterr()
    assert code == 2
    assert "错误:" in captured.err
    assert "configs/datasets/missing.yaml" in captured.err
    assert "数据集配置不存在" in captured.err
