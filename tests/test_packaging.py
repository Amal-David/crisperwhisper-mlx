from __future__ import annotations

import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]


def _project() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]


def _dependency_names(requirements: list[str]) -> set[str]:
    return {
        re.split(r"[\[<>=!~;\s]", requirement.strip(), maxsplit=1)[0].lower()
        for requirement in requirements
    }


def _normalized(text: str) -> str:
    return " ".join(text.lower().split())


def test_release_version_and_runtime_baseline_are_consistent() -> None:
    project = _project()
    dependencies = set(project["dependencies"])

    assert project["version"] == "0.2.0"
    assert (
        '__version__ = "0.2.0"'
        in (ROOT / "src/crisperwhisper_mlx/__init__.py").read_text()
    )
    assert "mlx>=0.32,<0.33" in dependencies
    assert "mlx-audio==0.4.6" in dependencies
    assert "soxr>=0.5" in dependencies


def test_oracle_dependencies_are_eval_only() -> None:
    project = _project()
    runtime_names = _dependency_names(project["dependencies"])
    eval_names = _dependency_names(project["optional-dependencies"]["eval"])

    assert "transformers" not in runtime_names
    assert {"crisperwhisper", "jiwer", "pytest", "torch", "transformers"} <= eval_names


def test_dependency_names_handle_spacing_extras_and_all_version_operators() -> None:
    assert _dependency_names(
        ["Transformers >=4.40", "torch~=2.2", "package[extra]!=1; python_version>'3'"]
    ) == {"transformers", "torch", "package"}


def test_converter_and_docs_use_the_mlx_audio_output_filename() -> None:
    converter = (ROOT / "src/crisperwhisper_mlx/convert.py").read_text()
    readme = (ROOT / "README.md").read_text()

    assert 'converted_path = output / "model.safetensors"' in converter
    assert "`model.safetensors`" in readme
    assert "weights.safetensors" not in readme


def test_license_boundary_and_distribution_requirements_are_explicit() -> None:
    project = _project()
    readme = (ROOT / "README.md").read_text()
    notice = (ROOT / "NOTICE").read_text()
    packaged_notice = (ROOT / "src/crisperwhisper_mlx/NOTICE").read_text()

    assert project["license"] == "MIT"
    assert set(project["license-files"]) == {"LICENSE", "NOTICE"}
    assert (ROOT / "LICENSE").read_text().startswith("MIT License")
    assert packaged_notice == notice
    assert "Modification notice" in notice
    for text in (readme, notice):
        assert "Non-Commercial Research License" in text
        assert "Outputs" in text
        assert "LICENSE.md" in text
        assert "NOTICE" in text
        assert "gated" in text


def test_docs_state_feature_limits_without_unverified_claims() -> None:
    readme = (ROOT / "README.md").read_text()
    port_plan = (ROOT / "docs/PORT_PLAN.md").read_text()

    for phrase in (
        "was not trained for hotword boosting",
        "Same-model drafting proves exactness, not speed",
        "No faster draft has been validated",
        "Temperature-coverage fallback remains unsupported",
        "correctness-first",
        "early-EOT recovery",
    ):
        assert _normalized(phrase) in _normalized(readme)
    assert "- [ ] Compare encoder hidden states and decoder logits" in port_plan
    assert "not a claim that parity" in port_plan


def test_generated_outputs_and_evidence_are_ignored() -> None:
    ignored = set((ROOT / ".gitignore").read_text().splitlines())

    assert {
        "*.safetensors",
        "Outputs/",
        "outputs/",
        "reports/",
        "eval-results/",
    } <= ignored
