from dataclasses import dataclass

import pytest

from agent_system.environments.env_package.alfworld.progress import (
    AlfworldProgressPotential,
    AlfworldTaskSpec,
)


@dataclass(frozen=True)
class Argument:
    name: str


@dataclass(frozen=True)
class Fact:
    name: str
    arguments: tuple[Argument, ...]


def fact(name, *arguments):
    return Fact(name, tuple(Argument(argument) for argument in arguments))


def potential(task_type, facts, object_type="appletype", receptacle_type="tabletype", toggle_type="desklamptype"):
    extractor = AlfworldProgressPotential()
    extractor.spec = AlfworldTaskSpec(task_type, object_type, receptacle_type, toggle_type)
    return extractor.compute(facts)


def typed_world(extra_facts=()):
    return [
        fact("objecttype", "apple 1", "appletype"),
        fact("objecttype", "apple 2", "appletype"),
        fact("receptacletype", "table 1", "tabletype"),
        *extra_facts,
    ]


def test_pick_and_place_progress():
    assert potential("pick_and_place_simple", typed_world()) == 0.0
    facts = typed_world([fact("inreceptacle", "apple 1", "table 1")])
    assert potential("pick_and_place_simple", facts) == 1.0


def test_pick_two_progress_counts_objects_in_same_receptacle():
    one = typed_world([fact("inreceptacle", "apple 1", "table 1")])
    two = typed_world([
        fact("inreceptacle", "apple 1", "table 1"),
        fact("inreceptacle", "apple 2", "table 1"),
    ])
    assert potential("pick_two_obj_and_place", one) == 0.5
    assert potential("pick_two_obj_and_place", two) == 1.0


@pytest.mark.parametrize(
    ("task_type", "process_relation"),
    [
        ("pick_clean_then_place_in_recep", "isclean"),
        ("pick_heat_then_place_in_recep", "ishot"),
        ("pick_cool_then_place_in_recep", "iscool"),
    ],
)
def test_process_tasks_match_three_goal_conditions(task_type, process_relation):
    processed = typed_world([fact(process_relation, "apple 1")])
    complete = typed_world([
        fact(process_relation, "apple 1"),
        fact("inreceptacle", "apple 1", "table 1"),
    ])
    assert potential(task_type, processed) == pytest.approx(1 / 3)
    assert potential(task_type, complete) == 1.0


def test_look_task_requires_held_object_and_visible_toggled_lamp():
    facts = typed_world([
        fact("objecttype", "desklamp 1", "desklamptype"),
        fact("receptacletype", "desk 1", "desktype"),
        fact("inreceptacle", "desklamp 1", "desk 1"),
        fact("receptacleatlocation", "desk 1", "loc 1"),
        fact("atlocation", "agent", "loc 1"),
        fact("istoggled", "desklamp 1"),
        fact("holds", "agent", "apple 1"),
    ])
    assert potential("look_at_obj_in_light", facts) == 1.0


def test_success_always_has_unit_potential():
    extractor = AlfworldProgressPotential()
    extractor.spec = AlfworldTaskSpec("pick_and_place_simple", "appletype", "tabletype", "")
    assert extractor.compute([], won=True) == 1.0

