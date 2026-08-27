"""Ground-truth task progress for ALFWorld TextWorld environments.

The TextWorld backend does not expose ``goal_condition_success_rate``.  This
module reconstructs the same task-level conditions from TextWorld facts and
the task metadata stored next to each ``game.tw-pddl`` file.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Iterable


SUPPORTED_TASKS = {
    "pick_and_place_simple",
    "look_at_obj_in_light",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_two_obj_and_place",
}


def _normalize(value: object) -> str:
    return "".join(str(value).lower().split())


def _type_name(value: str) -> str:
    return f"{_normalize(value)}type"


@dataclass(frozen=True)
class AlfworldTaskSpec:
    task_type: str
    object_type: str
    receptacle_type: str
    toggle_type: str
    object_sliced: bool = False

    @classmethod
    def from_gamefile(cls, gamefile: str) -> "AlfworldTaskSpec":
        traj_path = os.path.join(os.path.dirname(gamefile), "traj_data.json")
        with open(traj_path, encoding="utf-8") as reader:
            traj = json.load(reader)

        task_type = traj["task_type"]
        if task_type not in SUPPORTED_TASKS:
            raise ValueError(f"Unsupported ALFWorld task type: {task_type}")

        params = traj["pddl_params"]
        object_target = params.get("object_target", "")
        object_sliced = bool(params.get("object_sliced", False))
        if object_sliced:
            object_target += "Sliced"

        return cls(
            task_type=task_type,
            object_type=_type_name(object_target),
            receptacle_type=_type_name(params.get("parent_target", "")),
            toggle_type=_type_name(params.get("toggle_target", "")),
            object_sliced=object_sliced,
        )


def facts_to_relations(facts: Iterable[object]) -> dict[str, set[tuple[str, ...]]]:
    """Convert TextWorld Proposition objects into lightweight relations."""
    relations: dict[str, set[tuple[str, ...]]] = {}
    for fact in facts:
        name = _normalize(getattr(fact, "name"))
        arguments = tuple(_normalize(arg.name) for arg in getattr(fact, "arguments"))
        relations.setdefault(name, set()).add(arguments)
    return relations


def _entities_of_type(relations: dict[str, set[tuple[str, ...]]], relation: str, target_type: str) -> set[str]:
    return {entity for entity, entity_type in relations.get(relation, set()) if entity_type == target_type}


class AlfworldProgressPotential:
    """Compute a normalized potential in ``[0, 1]`` for one game at a time."""

    def __init__(self) -> None:
        self.gamefile: str | None = None
        self.spec: AlfworldTaskSpec | None = None

    @property
    def task_type(self) -> str:
        return self.spec.task_type if self.spec is not None else "unknown"

    def reset(self, gamefile: str, facts: Iterable[object], won: bool = False) -> float:
        if gamefile != self.gamefile:
            self.spec = AlfworldTaskSpec.from_gamefile(gamefile)
            self.gamefile = gamefile
        return self.compute(facts, won=won)

    def compute(self, facts: Iterable[object], won: bool = False) -> float:
        if won:
            return 1.0
        if self.spec is None:
            raise RuntimeError("AlfworldProgressPotential.reset must be called before compute")

        relations = facts_to_relations(facts)
        objects = _entities_of_type(relations, "objecttype", self.spec.object_type)
        receptacles = _entities_of_type(relations, "receptacletype", self.spec.receptacle_type)
        in_receptacle = relations.get("inreceptacle", set())

        objects_in_place = {
            obj for obj, receptacle in in_receptacle if obj in objects and receptacle in receptacles
        }

        if self.spec.task_type == "pick_and_place_simple":
            return float(bool(objects_in_place))

        if self.spec.task_type == "pick_two_obj_and_place":
            max_placed_together = max(
                (
                    len({obj for obj, rec in in_receptacle if obj in objects and rec == receptacle})
                    for receptacle in receptacles
                ),
                default=0,
            )
            return min(max_placed_together, 2) / 2.0

        if self.spec.task_type == "look_at_obj_in_light":
            held_objects = {obj for _, obj in relations.get("holds", set()) if obj in objects}
            toggle_objects = _entities_of_type(relations, "objecttype", self.spec.toggle_type)
            toggled = {args[0] for args in relations.get("istoggled", set())}
            agent_locations = {location for _, location in relations.get("atlocation", set())}
            receptacle_locations = {
                receptacle: location for receptacle, location in relations.get("receptacleatlocation", set())
            }
            visible_toggled = any(
                lamp in toggled
                and receptacle_locations.get(receptacle) in agent_locations
                for lamp, receptacle in in_receptacle
                if lamp in toggle_objects
            )
            return (float(bool(held_objects)) + float(visible_toggled)) / 2.0

        process_relation = {
            "pick_clean_then_place_in_recep": "isclean",
            "pick_heat_then_place_in_recep": "ishot",
            "pick_cool_then_place_in_recep": "iscool",
        }[self.spec.task_type]
        processed_objects = {
            args[0] for args in relations.get(process_relation, set()) if args and args[0] in objects
        }
        conditions_met = (
            int(bool(objects_in_place))
            + int(bool(processed_objects))
            + int(bool(objects_in_place & processed_objects))
        )
        return conditions_met / 3.0

