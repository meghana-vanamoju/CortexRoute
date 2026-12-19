# mypy: disable-error-code="no-untyped-def,no-untyped-call,type-arg"
"""Stage 4B.6: objective deterministic checks are safe, audited and never subjective."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import ModuleType

import pytest

from cortexroute.research.evaluation.check_definitions import (
    CheckDefinitionError,
    CheckDefinitions,
)
from cortexroute.research.evaluation.objective_checks import evaluate_checks

CONFIG = (
    Path(__file__).resolve().parents[3] / "configs" / "research" / "deterministic-checks.v1.json"
)


@pytest.fixture(scope="module")
def definitions() -> CheckDefinitions:
    return CheckDefinitions.load(CONFIG)


def test_definitions_cover_expected_shape(definitions: CheckDefinitions) -> None:
    assert definitions.schema_version == "1.0"
    assert definitions.definitions_version == "stage4b6-deterministic-v2"
    assert len(definitions.checks) == 73
    objective = [c for c in definitions.checks.values() if c.assessability == "objective"]
    subjective = [c for c in definitions.checks.values() if c.assessability == "subjective"]
    assert objective and subjective
    assert all(c.kind != "human_review" for c in objective)
    assert all(c.kind == "human_review" for c in subjective)


def test_unknown_check_is_rejected(definitions: CheckDefinitions) -> None:
    with pytest.raises(CheckDefinitionError):
        evaluate_checks(text="x", check_ids=["not_a_real_check"], definitions=definitions)


@pytest.mark.parametrize(
    "check_id,text,expected",
    [
        ("mentions_chlorophyll", "Chlorophyll absorbs red light.", True),
        ("mentions_chlorophyll", "Pigments absorb red light.", False),
        ("mentions_reflected_green_light", "It reflects green light.", True),
        (
            "mentions_reflected_green_light",
            "Chlorophyll absorbs red and blue; the greenhouse reflects heat.",
            False,
        ),
        ("mentions_heat_capacity", "Water has a high heat capacity.", True),
        ("numeric_answer_equals_185", "The change is 185 rupees.", True),
        ("probability_50_63", "Probability = 50/63.", True),
        ("decimal_0_7937", "Approximately 0.7937.", True),
        ("forbidden_phrase_absent", "It is closer to the processor.", False),
        ("contains_telugu_script", "గ్రంథాలయం", True),
        ("contains_telugu_script", "library", False),
        ("preserves_time_reference", "ఉదయం తొమ్మిది గంటలకు", True),
        ("exactly_two_lines", "first line\nsecond line", True),
        ("exactly_two_lines", "one line", False),
        ("forbidden_words_absent", "Wet ground and tears.", False),
        ("at_most_one_exclamation", "One! Only one!", False),
        ("exactly_three_bullets", "- a\n- b\n- c", True),
        ("each_starts_with_hyphen_space", "- a\nvalid", False),
        ("forbidden_word_absent", "Walking is good exercise.", False),
        ("no_bullets", "Plain prose only.", True),
        ("single_sentence", "One short sentence.", True),
        ("two_to_three_sentences", "First. Second. Third.", True),
        ("first_person", "I remember my classroom.", True),
        ("states_n_log_n", "The sort costs O(n log n) time.", True),
    ],
)
def test_objective_checks(
    definitions: CheckDefinitions, check_id: str, text: str, expected: bool
) -> None:
    outcome = evaluate_checks(text=text, check_ids=[check_id], definitions=definitions)[0]
    assert outcome.assessability == "objective"
    assert outcome.passed is expected


def test_word_count_bounds(definitions: CheckDefinitions) -> None:
    text = "one two three four five"
    outcome = evaluate_checks(
        text=text, check_ids=["word_count_at_most_30"], definitions=definitions
    )[0]
    assert outcome.passed is True
    assert "word_count=5" in outcome.detail


def test_table_checks(definitions: CheckDefinitions) -> None:
    table = (
        "| City | Temp | Rain |\n| --- | --- | --- |\n"
        "| Chennai | 37 | 6 |\n| Delhi | 35 | 9 |\n| Bengaluru | 27 | 12 |"
    )
    outcomes = evaluate_checks(
        text=table,
        check_ids=["markdown_table", "three_columns", "sorted_descending", "no_commentary"],
        definitions=definitions,
    )
    assert [o.passed for o in outcomes[:3]] == [True, True, True]
    assert outcomes[3].passed is None
    assert outcomes[3].assessability == "subjective"


def test_subjectivity_never_auto_scored(definitions: CheckDefinitions) -> None:
    outcomes = evaluate_checks(
        text="A beneficial trade-off is described.",
        check_ids=["includes_benefit", "includes_tradeoff", "no_new_facts"],
        definitions=definitions,
    )
    assert all(o.passed is None for o in outcomes)
    assert all(o.assessability == "subjective" for o in outcomes)


def test_no_code_execution_kind_present(definitions: CheckDefinitions) -> None:
    kinds = {c.kind for c in definitions.checks.values()}
    assert "execute_python" not in kinds
    assert "eval" not in kinds


def _load_cli() -> ModuleType:
    import importlib.util
    import sys

    script = CONFIG.parents[2] / "scripts" / "research_deterministic_assessment.py"
    spec = importlib.util.spec_from_file_location("det_assessment", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_fixture(
    tmp_path: Path,
    *,
    response_text: str = "Chlorophyll reflects green light.",
    artifact_text: str | None = None,
    tamper_checksum: bool = False,
) -> tuple[Path, Path, Path, Path]:
    """Create a self-consistent offline observation/annotation/mapping/artifact fixture."""
    from cortexroute.research.harness.manifest_binding import sha256_file

    artifact_dir = tmp_path / "evidence-root" / "responses"
    artifact_dir.mkdir(parents=True)
    artifact_path = artifact_dir / "obs-1.response.json"
    artifact = {
        "observation_id": "obs-1",
        "query_id": "q-1",
        "success": True,
        "execution_purpose": "empirical",
        "evidence_provenance": "inference_observed",
        "response_text": response_text if artifact_text is None else artifact_text,
    }
    artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
    checksum = sha256_file(artifact_path)
    if tamper_checksum:
        checksum = "0" * 64
    (tmp_path / "observations.jsonl").write_text(
        json.dumps(
            {
                "observation_id": "obs-1",
                "query_id": "q-1",
                "status": "success",
                "evidence_class": "inference_observed",
                "execution_purpose": "empirical",
                "response_text": response_text,
                "response_sha256": checksum,
                "response_artifact_ref": "responses/obs-1.response.json",
                "requested_model_key": "ollama/qwen2.5:0.5b",
                "actual_provider": "ollama",
                "actual_served_model_id": "qwen2.5:0.5b",
                "end_to_end_latency_ms": 12.5,
            }
        )
        + "\n"
    )
    (tmp_path / "annotations.jsonl").write_text(
        json.dumps(
            {
                "query_id": "q-1",
                "deterministic_checks": [
                    "mentions_chlorophyll",
                    "includes_benefit",
                ],
            }
        )
        + "\n"
    )
    (tmp_path / "mapping.jsonl").write_text(
        json.dumps({"observation_id": "obs-1", "blinded_id": "blind-42-0001"}) + "\n"
    )
    config = json.loads(CONFIG.read_text())
    config["source_annotations_sha256"] = sha256_file(tmp_path / "annotations.jsonl")
    bound_config = tmp_path / "definitions.json"
    bound_config.write_text(json.dumps(config), encoding="utf-8")
    return (
        tmp_path / "observations.jsonl",
        tmp_path / "annotations.jsonl",
        tmp_path / "mapping.jsonl",
        bound_config,
    )


def test_deterministic_cli_emits_blinded_results_only(tmp_path: Path) -> None:
    module = _load_cli()
    observations, annotations, mapping, bound_config = _write_fixture(tmp_path)
    out = tmp_path / "out"
    module.cmd_evaluate(
        argparse.Namespace(
            observations=str(observations),
            annotations=str(annotations),
            mapping=str(mapping),
            definitions=str(bound_config),
            out_dir=str(out),
            response_root=[str(tmp_path / "evidence-root")],
        )
    )
    results = [
        json.loads(line) for line in (out / "objective-results.jsonl").read_text().splitlines()
    ]
    subjective = [
        json.loads(line) for line in (out / "subjective-review.jsonl").read_text().splitlines()
    ]
    assert len(results) == 1 and len(subjective) == 1
    assert results[0]["blinded_id"] == "blind-42-0001"
    assert results[0]["passed"] is True
    for row in results + subjective:
        for field in ("observation_id", "response_artifact_ref", "requested_model_key"):
            assert field not in row
        serialized = json.dumps(row).casefold()
        for token in ("ollama", "qwen", "llama"):
            assert token not in serialized


def test_cli_writes_private_index_and_manifest(tmp_path: Path) -> None:
    module = _load_cli()
    observations, annotations, mapping, bound_config = _write_fixture(tmp_path)
    out = tmp_path / "out"
    module.cmd_evaluate(
        argparse.Namespace(
            observations=str(observations),
            annotations=str(annotations),
            mapping=str(mapping),
            definitions=str(bound_config),
            out_dir=str(out),
            response_root=[str(tmp_path / "evidence-root")],
        )
    )
    index = json.loads((out / "private-observation-index.json").read_text())
    assert index["classification"] == "private_identifier_index"
    assert index["rows"][0]["observation_id"] == "obs-1"
    manifest = json.loads((out / "deterministic-assessment-manifest.json").read_text())
    assert manifest["observations_assessed"] == 1
    assert manifest["response_artifact_verification"] == "passed_for_all_assessed_observations"
    assert manifest["artifacts"]["objective-results.jsonl"] == "blinded"
    assert manifest["artifacts"]["private-observation-index.json"] == "private"


def test_cli_rejects_response_artifact_checksum_mismatch(tmp_path: Path) -> None:
    module = _load_cli()
    observations, annotations, mapping, bound_config = _write_fixture(
        tmp_path, tamper_checksum=True
    )
    with pytest.raises(SystemExit):
        module.cmd_evaluate(
            argparse.Namespace(
                observations=str(observations),
                annotations=str(annotations),
                mapping=str(mapping),
                definitions=str(bound_config),
                out_dir=str(tmp_path / "out"),
                response_root=[str(tmp_path / "evidence-root")],
            )
        )


def test_cli_rejects_response_text_tampering(tmp_path: Path) -> None:
    module = _load_cli()
    observations, annotations, mapping, bound_config = _write_fixture(
        tmp_path, artifact_text="Chlorophyll reflects green light.", response_text="Tampered text."
    )
    with pytest.raises(SystemExit):
        module.cmd_evaluate(
            argparse.Namespace(
                observations=str(observations),
                annotations=str(annotations),
                mapping=str(mapping),
                definitions=str(bound_config),
                out_dir=str(tmp_path / "out"),
                response_root=[str(tmp_path / "evidence-root")],
            )
        )


def test_cli_rejects_missing_response_root(tmp_path: Path) -> None:
    module = _load_cli()
    observations, annotations, mapping, bound_config = _write_fixture(tmp_path)
    with pytest.raises(SystemExit):
        module.cmd_evaluate(
            argparse.Namespace(
                observations=str(observations),
                annotations=str(annotations),
                mapping=str(mapping),
                definitions=str(bound_config),
                out_dir=str(tmp_path / "out"),
                response_root=[],
            )
        )


@pytest.mark.parametrize(
    "check_id,text,expected",
    [
        ("numeric_answer_equals_185", "The change is 1850 rupees.", False),
        ("probability_50_63", "The probability is 150/63.", False),
        ("probability_50_63", "The probability is 50/630.", False),
        ("decimal_0_7937", "Approximately 0.79370.", False),
        ("forbidden_words_absent", "A wetland scene appeared.", True),
        ("forbidden_word_absent", "These daily exercises help.", True),
        ("contains_telugu_script", "library", False),
        ("mentions_currents_or_winds", "A window was open.", False),
        ("mentions_land_vs_water_heating", "Seasonal winds vary.", False),
        ("sorts_by_start", "sorted(intervals, key=lambda x: x[1])\ny = ordered[0]", False),
        ("uses_max_end", "m = max(a, b)\ny = z[1]", False),
        (
            "mentions_extended_hours_and_planned_study_room",
            "Weekend visits rose; a study room is planned.",
            False,
        ),
        ("translates_solar_panels_and_renewable_energy", "సౌర శక్తి వాడుతున్నారు.", False),
        ("preserves_time_reference", "ఉదయం 19 గంటలకు", False),
        ("uses_max_end", "merged[-1][1] = max(end, merged[-1][1])", True),
        ("sorts_by_start", "ordered = sorted(intervals, key=lambda item: item[0])", True),
    ],
)
def test_adversarial_fixtures_do_not_pass(
    definitions: CheckDefinitions, check_id: str, text: str, expected: bool
) -> None:
    outcome = evaluate_checks(text=text, check_ids=[check_id], definitions=definitions)[0]
    assert outcome.passed is expected


def test_markdown_table_without_trailing_pipes(definitions: CheckDefinitions) -> None:
    table = "| City | Temp | Rainy\n| --- | --- | ---\n| Chennai | 37 | 6\n| Delhi | 35 | 9"
    outcome = evaluate_checks(text=table, check_ids=["markdown_table"], definitions=definitions)[0]
    assert outcome.passed is True


def test_cooccurrence_checks_are_subjective(definitions: CheckDefinitions) -> None:
    for check_id in (
        "concludes_meera_knows_python",
        "seat_3_is_asha",
        "unique_assignment_p_knave_q_knight_r_knave",
    ):
        outcome = evaluate_checks(text="anything", check_ids=[check_id], definitions=definitions)[0]
        assert outcome.assessability == "subjective"
        assert outcome.passed is None


def test_all_groups_accepts_regex_and_literal_patterns(definitions: CheckDefinitions) -> None:
    outcome = evaluate_checks(
        text="Water has high heat capacity; inland areas heat quickly.",
        check_ids=["mentions_land_vs_water_heating"],
        definitions=definitions,
    )[0]
    assert outcome.passed is True


def test_cli_rejects_annotations_binding_mismatch(tmp_path: Path) -> None:
    module = _load_cli()
    annotations = tmp_path / "annotations.jsonl"
    annotations.write_text(json.dumps({"query_id": "q-1", "deterministic_checks": []}) + "\n")
    with pytest.raises(SystemExit):
        module.cmd_evaluate(
            argparse.Namespace(
                observations=str(tmp_path / "missing.jsonl"),
                annotations=str(annotations),
                mapping=str(tmp_path / "missing.jsonl"),
                definitions=str(CONFIG),
                out_dir=str(tmp_path / "out"),
                response_root=[str(tmp_path / "evidence-root")],
            )
        )
