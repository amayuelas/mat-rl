import json
import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "serve_matrl_model.py"
_SPEC = importlib.util.spec_from_file_location("serve_matrl_model", _SCRIPT)
assert _SPEC and _SPEC.loader
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
XML_RESPONSE_SCHEMA = _MODULE.XML_RESPONSE_SCHEMA
configure_xml_tool_schema = _MODULE.configure_xml_tool_schema


def _model_dir(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Qwen2Tokenizer"}) + "\n"
    )
    return model


def test_xml_tool_schema_is_enabled_and_backed_up(tmp_path):
    model = _model_dir(tmp_path)

    assert configure_xml_tool_schema(model, enabled=True) is True
    config = json.loads((model / "tokenizer_config.json").read_text())
    backup = json.loads(
        (model / "tokenizer_config.json.before-matrl-xml").read_text()
    )

    assert config["stc_token"] == "<tool_call>"
    assert config["etc_token"] == "</tool_call>"
    assert config["response_schema"] == XML_RESPONSE_SCHEMA
    assert backup == {"tokenizer_class": "Qwen2Tokenizer"}
    assert configure_xml_tool_schema(model, enabled=True) is False


def test_xml_tool_schema_can_be_disabled(tmp_path):
    model = _model_dir(tmp_path)
    configure_xml_tool_schema(model, enabled=True)

    assert configure_xml_tool_schema(model, enabled=False) is True
    config = json.loads((model / "tokenizer_config.json").read_text())

    assert "stc_token" not in config
    assert "etc_token" not in config
    assert "response_schema" not in config
    assert configure_xml_tool_schema(model, enabled=False) is False


def test_disable_restores_preexisting_schema(tmp_path):
    model = _model_dir(tmp_path)
    config_path = model / "tokenizer_config.json"
    custom = {"type": "string"}
    config_path.write_text(json.dumps({"response_schema": custom}) + "\n")

    configure_xml_tool_schema(model, enabled=True)
    assert configure_xml_tool_schema(model, enabled=False) is True
    assert json.loads(config_path.read_text())["response_schema"] == custom
