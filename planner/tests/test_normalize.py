"""Normalisation tests: only the allow-listed transformations happen."""

from __future__ import annotations

import pytest

from mc_planner.normalize import (
    normalize_block,
    normalize_int_string,
    normalize_params,
    normalize_step,
)


def test_block_namespace_is_stripped():
    assert normalize_block("minecraft:oak_log") == "oak_log"
    assert normalize_block("oak_log") == "oak_log"
    assert normalize_block("mod:custom_block") == "mod:custom_block"
    assert normalize_block(123) == 123


@pytest.mark.parametrize(
    "key,value,expected",
    [
        ("count", "12", 12),
        ("radius", "4", 4),
        ("distance", "6", 6),
        ("durationMs", "5000", 5000),
        ("seconds", "20", 20),
        ("range", "2", 2),
        ("count", "+3", 3),
        ("count", "-1", -1),
    ],
)
def test_integer_strings_become_ints(key, value, expected):
    assert normalize_int_string(value) == expected
    assert normalize_params({key: value})[key] == expected


@pytest.mark.parametrize("value", ["many", "3.5", "1e3", "", " 4", "4 "])
def test_non_integer_strings_are_left_alone(value):
    assert normalize_int_string(value) == value


def test_items_tools_and_weapons_are_never_coerced():
    params = {
        "item": "123",
        "tool": "456",
        "weapon": "789",
        "count": "2",
        "block": "minecraft:stone",
    }
    normalised = normalize_params(params)
    assert normalised["item"] == "123"
    assert normalised["tool"] == "456"
    assert normalised["weapon"] == "789"
    assert normalised["count"] == 2
    assert normalised["block"] == "stone"


def test_unknown_fields_are_preserved_for_the_schema_to_reject():
    normalised = normalize_params({"block": "minecraft:dirt", "bogus": "1"})
    assert normalised == {"block": "dirt", "bogus": "1"}


def test_non_mapping_params_pass_through_untouched():
    assert normalize_params([]) == []
    assert normalize_params("x") == "x"
    assert normalize_step(["not-a-step"]) == ["not-a-step"]


def test_normalisation_returns_a_copy():
    original = {"block": "minecraft:oak_log", "nested": {"a": 1}, "list": [1, 2]}
    normalised = normalize_params(original)
    normalised["nested"]["a"] = 2
    normalised["list"].append(3)
    assert original["nested"]["a"] == 1
    assert original["list"] == [1, 2]


def test_normalize_step_keeps_camel_case_skill():
    step = {"skillId": "mine_blocks", "params": {"block": "minecraft:stone", "count": "3"}}
    normalised = normalize_step(step)
    assert normalised["skillId"] == "mine_blocks"
    assert normalised["params"] == {"block": "stone", "count": 3}
    assert "skill_id" not in normalised
