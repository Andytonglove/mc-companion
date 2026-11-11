import numpy as np

from mc_rl.entity_archetypes import (
    CLASS_INDEX,
    CLASS_SIZE,
    CLASSES,
    MODIFIER_SIZE,
    TRAIT_SIZE,
    VECTOR_SIZE,
    archetype_vector,
)
from mc_rl.entity_types import TYPES


def test_archetype_vector_contract():
    assert CLASS_SIZE == 32
    assert MODIFIER_SIZE == 12
    assert VECTOR_SIZE == CLASS_SIZE + TRAIT_SIZE + MODIFIER_SIZE == 58
    assert len(CLASSES) == CLASS_SIZE


def test_every_known_type_is_in_range():
    for name in TYPES:
        vec = archetype_vector(name)
        assert vec.shape == (VECTOR_SIZE,)
        assert np.isfinite(vec).all()
        assert int(vec[:CLASS_SIZE].argmax()) < CLASS_SIZE
        assert vec[:CLASS_SIZE].sum() == 1.0


def test_livestock_shares_class_but_keeps_traits():
    cow = archetype_vector("cow")
    chicken = archetype_vector("chicken")
    assert CLASSES[int(cow[:CLASS_SIZE].argmax())] == "passive_animal"
    assert CLASSES[int(chicken[:CLASS_SIZE].argmax())] == "passive_animal"
    assert not np.array_equal(cow[CLASS_SIZE:CLASS_SIZE + TRAIT_SIZE], chicken[CLASS_SIZE:CLASS_SIZE + TRAIT_SIZE])


def test_zombie_family_same_class_different_modifiers():
    zombie = archetype_vector("zombie")
    husk = archetype_vector("husk")
    drowned = archetype_vector("drowned")
    assert CLASSES[int(zombie[:CLASS_SIZE].argmax())] == "melee_slow"
    assert CLASSES[int(husk[:CLASS_SIZE].argmax())] == "melee_slow"
    assert CLASSES[int(drowned[:CLASS_SIZE].argmax())] == "melee_slow"
    mod = slice(CLASS_SIZE + TRAIT_SIZE, VECTOR_SIZE)
    assert not np.array_equal(zombie[mod], husk[mod])
    assert not np.array_equal(zombie[mod], drowned[mod])
    assert CLASSES[int(archetype_vector("zombified_piglin")[:CLASS_SIZE].argmax())] == "neutral_melee"


def test_bosses_are_distinct_classes():
    names = ["wither", "ender_dragon", "warden"]
    classes = {CLASSES[int(archetype_vector(n)[:CLASS_SIZE].argmax())] for n in names}
    assert classes == {"boss_wither", "boss_dragon", "boss_warden"}
