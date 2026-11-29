"""The authoring profile stays data: bounded conditions, no markup, real references."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from nw_capabilities.contracts import (
    FORBIDDEN_PAYLOAD_KEYS,
    MAX_CONDITION_DEPTH,
    MAX_CONDITION_TERMS,
    ActionRef,
    AppManifest,
    AuthoringBlock,
    AuthoringField,
    AuthoringPage,
    AuthoringProfile,
    AuthoringView,
    Comparison,
    ConditionGroup,
    ConditionNot,
    ConditionOp,
    ErrorCode,
    ExposureLevel,
    FallbackPolicy,
    SchemaRef,
    SemanticVersion,
    WidgetRef,
    check_authoring_references,
    check_profile_matches_manifest,
    check_widget_support,
    condition_depth,
    condition_pointers,
    evaluate_condition,
    fails_before_document_mutation,
    find_executable_payloads,
)

V1 = SemanticVersion(major=1, minor=0, patch=0)
V2 = SemanticVersion(major=2, minor=0, patch=0)
SCHEMA = SchemaRef(schema_id="urn:mock:case", version=V1)


def _profile(
    *, field: AuthoringField | None = None, actions: tuple[ActionRef, ...] = ()
) -> AuthoringProfile:
    return AuthoringProfile(
        app_id="mockapp",
        profile_version=V2,
        widget_vocabulary_version=V1,
        document_schema=SCHEMA,
        views=(
            AuthoringView(
                id="setup",
                title="Setup",
                pages=(
                    AuthoringPage(
                        id="page",
                        title="Page",
                        actions=actions,
                        blocks=(
                            AuthoringBlock(
                                id="block",
                                title="Block",
                                fields=(field or AuthoringField(pointer="/a", label="A"),),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


# --- conditions ------------------------------------------------------------ #


def test_the_condition_vocabulary_is_closed() -> None:
    assert {member.value for member in ConditionOp} == {
        "equals",
        "not_equals",
        "in",
        "not_in",
        "exists",
        "not_exists",
        "all_of",
        "any_of",
        "not",
    }
    with pytest.raises(ValidationError):
        Comparison.model_validate({"op": "matches_regex", "pointer": "/a", "value": ".*"})


def test_comparisons_take_data_never_expressions() -> None:
    Comparison(op="equals", pointer="/mode", value="implicit")
    Comparison(op="equals", pointer="/mode", value=None)
    Comparison(op="in", pointer="/kind", value=["cg", "gmres"])
    with pytest.raises(ValidationError, match="JSON scalar"):
        Comparison(op="equals", pointer="/solver", value={"kind": "cg"})
    with pytest.raises(ValidationError, match="list of JSON scalars"):
        Comparison(op="in", pointer="/kind", value="cg")
    with pytest.raises(ValidationError, match="list of JSON scalars"):
        Comparison(op="in", pointer="/kind", value=[{"kind": "cg"}])
    with pytest.raises(ValidationError, match="takes no value"):
        Comparison(op="exists", pointer="/kind", value="cg")


def test_conditions_are_depth_limited() -> None:
    leaf = Comparison(op="exists", pointer="/a")
    assert condition_depth(leaf) == 1
    nested: object = leaf
    for _ in range(MAX_CONDITION_DEPTH - 1):
        nested = ConditionNot(op="not", condition=nested)
    assert condition_depth(nested) == MAX_CONDITION_DEPTH
    with pytest.raises(ValidationError, match=f"the limit is {MAX_CONDITION_DEPTH}"):
        ConditionNot(op="not", condition=nested)


def test_condition_groups_are_width_limited() -> None:
    terms = tuple(
        Comparison(op="exists", pointer=f"/f{index}") for index in range(MAX_CONDITION_TERMS)
    )
    ConditionGroup(op="all_of", conditions=terms)
    with pytest.raises(ValidationError, match=f"the limit is {MAX_CONDITION_TERMS}"):
        ConditionGroup(op="all_of", conditions=(*terms, Comparison(op="exists", pointer="/extra")))
    with pytest.raises(ValidationError, match="at least one condition"):
        ConditionGroup(op="any_of", conditions=())


def test_condition_evaluation_is_total() -> None:
    document = {"mode": "implicit", "solver": {"kind": "cg", "max_iterations": 100}}
    assert evaluate_condition(Comparison(op="equals", pointer="/mode", value="implicit"), document)
    assert not evaluate_condition(
        Comparison(op="equals", pointer="/mode", value="explicit"), document
    )
    # A missing pointer is false, not an exception.
    assert not evaluate_condition(Comparison(op="equals", pointer="/nope", value=1), document)
    assert evaluate_condition(Comparison(op="not_equals", pointer="/nope", value=1), document)
    assert evaluate_condition(Comparison(op="not_exists", pointer="/damage"), document)
    assert evaluate_condition(
        Comparison(op="in", pointer="/solver/kind", value=["cg", "gmres"]), document
    )
    assert evaluate_condition(
        Comparison(op="not_in", pointer="/solver/kind", value=["pardiso"]), document
    )


def test_condition_evaluation_uses_json_equality() -> None:
    assert not evaluate_condition(Comparison(op="equals", pointer="/flag", value=1), {"flag": True})
    assert evaluate_condition(Comparison(op="equals", pointer="/count", value=1.0), {"count": 1})


def test_group_and_negation_evaluation() -> None:
    condition = ConditionGroup(
        op="all_of",
        conditions=(
            Comparison(op="equals", pointer="/mode", value="implicit"),
            ConditionNot(op="not", condition=Comparison(op="exists", pointer="/damage")),
        ),
    )
    assert evaluate_condition(condition, {"mode": "implicit"})
    assert not evaluate_condition(condition, {"mode": "implicit", "damage": {}})
    assert not evaluate_condition(condition, {"mode": "explicit"})
    assert condition_pointers(condition) == ("/mode", "/damage")

    either = ConditionGroup(
        op="any_of",
        conditions=(
            Comparison(op="equals", pointer="/mode", value="implicit"),
            Comparison(op="exists", pointer="/damage"),
        ),
    )
    assert evaluate_condition(either, {"damage": {}})


# --- widgets --------------------------------------------------------------- #


def test_widget_refs_are_versioned_ids() -> None:
    ref = WidgetRef.parse("mesh-picker@2")
    assert (ref.name, ref.major, str(ref)) == ("mesh-picker", 2, "mesh-picker@2")
    for bad in ("MeshPicker@1", "mesh picker@1", "mesh-picker", "mesh-picker@x", "@1"):
        with pytest.raises(ValueError, match="mesh-picker@1"):
            WidgetRef.parse(bad)


def test_an_unknown_optional_widget_falls_back_and_an_unknown_mandatory_one_fails() -> None:
    known = {"file-picker@1"}
    optional = WidgetRef.parse("mesh-picker@1")
    assert check_widget_support(optional, known, producer_version=V1) is None
    assert (
        check_widget_support(WidgetRef.parse("file-picker@1"), known, producer_version=V1) is None
    )

    mandatory = WidgetRef.parse("mesh-picker@1", fallback=FallbackPolicy.MANDATORY)
    error = check_widget_support(mandatory, known, producer_version=V1)
    assert error is not None
    assert error.code == ErrorCode.INCOMPATIBLE_WIDGET_MAJOR
    assert "mesh-picker@1" in error.message


# --- payload rules --------------------------------------------------------- #


def test_executable_payloads_are_found_by_key_and_by_value() -> None:
    assert find_executable_payloads({"label": "Mesh"}) == ()
    assert find_executable_payloads({"help": {"html": "<b>x</b>"}}) == ("/help/html",)
    assert find_executable_payloads({"note": "<script>x</script>"}) == ("/note",)
    assert find_executable_payloads({"link": "javascript:alert(1)"}) == ("/link",)
    assert find_executable_payloads([{"style": ".a{}"}]) == ("/0/style",)
    assert find_executable_payloads({"a": {"b": {"shell": "rm -rf /"}}}) == ("/a/b/shell",)


def test_ordinary_scientific_prose_is_not_mistaken_for_markup() -> None:
    prose = {
        "description": "Use when rtol < 1e-8 and the residual > 0 (see Belytschko et al.)",
        "label": "a<b test",
        "note": "set --flag=on before running",
    }
    assert find_executable_payloads(prose) == ()


def test_a_profile_with_markup_is_refused_even_through_an_extra_field() -> None:
    profile = _profile()
    payload = profile.model_dump(mode="json")
    payload["views"][0]["pages"][0]["css"] = ".block { color: red }"
    with pytest.raises(ValidationError, match="executable or presentational payload"):
        AuthoringProfile.model_validate(payload)


def test_the_forbidden_key_list_covers_the_obvious_carriers() -> None:
    for key in ("html", "javascript", "css", "script", "shell", "command", "webview"):
        assert key in FORBIDDEN_PAYLOAD_KEYS


# --- structure and references ---------------------------------------------- #


def test_a_profile_needs_views_pages_blocks_and_fields() -> None:
    with pytest.raises(ValidationError, match="at least one view"):
        AuthoringProfile(
            app_id="mockapp",
            profile_version=V2,
            widget_vocabulary_version=V1,
            document_schema=SCHEMA,
            views=(),
        )
    with pytest.raises(ValidationError, match="no fields"):
        AuthoringBlock(id="b", title="B", fields=())
    with pytest.raises(ValidationError, match="no blocks"):
        AuthoringPage(id="p", title="P", blocks=())
    with pytest.raises(ValidationError, match="no pages"):
        AuthoringView(id="v", title="V", pages=())


def test_field_pointers_are_json_pointers() -> None:
    with pytest.raises(ValidationError):
        AuthoringField(pointer="solver.kind", label="Solver")
    with pytest.raises(ValidationError, match="label"):
        AuthoringField(pointer="/solver/kind", label="  ")


def test_ids_are_unique_across_a_profile() -> None:
    view = AuthoringView(
        id="collision",
        title="V",
        pages=(
            AuthoringPage(
                id="collision",
                title="P",
                blocks=(
                    AuthoringBlock(
                        id="b", title="B", fields=(AuthoringField(pointer="/a", label="A"),)
                    ),
                ),
            ),
        ),
    )
    with pytest.raises(ValidationError, match="unique"):
        AuthoringProfile(
            app_id="mockapp",
            profile_version=V2,
            widget_vocabulary_version=V1,
            document_schema=SCHEMA,
            views=(view,),
        )


def test_authoring_references_must_resolve() -> None:
    profile = _profile(
        field=AuthoringField(
            pointer="/solver/kind",
            label="Solver",
            catalog_id="solver-kinds",
            exposure=ExposureLevel.COMMON,
            widget=WidgetRef.parse("solver-picker@1", fallback=FallbackPolicy.MANDATORY),
        ),
        actions=(
            ActionRef(
                action_id="inspect",
                title="Inspect",
                operation_id="mesh.inspect",
                requires_capability="operation.invoke",
            ),
        ),
    )
    assert (
        check_authoring_references(
            profile,
            schema_ids={SCHEMA.schema_id},
            catalog_ids={"solver-kinds"},
            operation_ids={"mesh.inspect"},
            widget_ids={"solver-picker@1"},
            capability_ids={"operation.invoke"},
        )
        == ()
    )

    violations = check_authoring_references(profile, schema_ids=set())
    kinds = {violation.kind for violation in violations}
    assert kinds == {"schema", "catalog", "operation", "widget", "capability"}
    widget_violation = next(v for v in violations if v.kind == "widget")
    assert widget_violation.fatal
    assert widget_violation.pointer.endswith("/widget")
    assert widget_violation.missing_id == "solver-picker@1"


def test_an_unknown_optional_widget_is_reported_but_not_fatal() -> None:
    profile = _profile(
        field=AuthoringField(pointer="/a", label="A", widget=WidgetRef.parse("fancy@3"))
    )
    violations = check_authoring_references(profile, schema_ids={SCHEMA.schema_id})
    assert [v.fatal for v in violations] == [False]


def test_profile_widget_vocabulary_must_match_the_manifest_major(
    load_fixture: Callable[[str], Any],
) -> None:
    """``widget_vocabulary_version`` is not an orphan: it is checked like profile_version."""
    manifest = AppManifest.model_validate(load_fixture("contracts/mock_app/manifest.json"))
    profile = AuthoringProfile.model_validate(
        load_fixture("contracts/mock_app/authoring_profile.json")
    )
    assert check_profile_matches_manifest(profile, manifest) == ()

    mismatched = profile.model_copy(
        update={"widget_vocabulary_version": SemanticVersion(major=2, minor=0, patch=0)}
    )
    errors = check_profile_matches_manifest(mismatched, manifest)
    assert [error.code for error in errors] == [ErrorCode.INCOMPATIBLE_WIDGET_MAJOR]
    assert errors[0].pointer == "/widget_vocabulary_version"
    assert fails_before_document_mutation(errors[0].code)

    newer_minor = profile.model_copy(
        update={"widget_vocabulary_version": SemanticVersion(major=1, minor=4, patch=0)}
    )
    assert check_profile_matches_manifest(newer_minor, manifest) == ()
