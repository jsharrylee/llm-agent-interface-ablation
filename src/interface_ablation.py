# -*- coding: utf-8 -*-
"""
interface_ablation.py

A diagnostic benchmark for testing whether local LLM game agents convert
natural-language human teaching into learned notes and how much engine-computed
action affordance/value information is needed for stable game actions.

Core comparison:
  - teaching_only:         common observation + self-structured learned notes
  - action_mask/local/path/safe_path controls: common observation + engine-computed candidates
  - teaching_<level>_affordance: common observation + learned notes + matching candidate level
  - oracle_candidate:      common observation + oracle/path-aware candidates

The important experimental control is:
  Each teaching+affordance condition receives the same candidate level as its control.
  The only difference from the matched control is the presence of learned notes generated from a teacher profile.

Default pilot:
  qwen3:4b, 12 diagnostic map variants, 6 teacher profiles, max 25 steps.

V13.2 risk-constrained patch:
  - risk_constrained now suppresses ordinary progress fields for actions that leave the safe route when a safe route exists
  - distinguishes path_plus_risk passive risk labels from risk_constrained active safety filtering
  - adds sanity checks for safe-route-constrained candidate fields

V12.6 safety-filtered path changes:
  - adds safety_filtered_path_value_affordance_only and teaching_safety_filtered_path_value_affordance
  - safety_filtered_path suppresses ordinary path/distance progress for unsafe shortcut actions

V12.5 safety/oracle changes:
  - makes oracle_candidate explicitly safety-aware when a safe route exists
  - adds planner_recommended_action as an upper-bound diagnostic field
  - exposes safe-entry descriptors and forbids hazard entries from safe-path progress
  - adds sanity checks for unsafe oracle recommendations

V11 path-study changes:
  - adds path_affordance_only control: safe BFS/path-progress fields without oracle_best
  - splits teacher profiles into symbol/safety/interaction/detour/candidate-priority profiles
  - keeps robust schema-first JSON action parsing from v8_parserfix2

V8-parserfix changes:
  - action-output-mode=json now ports the older auto parser: prompt-only -> schema -> format=json
  - JSON action calls use /no_think and num_predict>=512
  - all attempts are logged in step_logs.jsonl

Original V8 changes:
  - inherits v7 fixes
  - token action prompt now requires the answer on the FIRST line only
  - token prompt explicitly forbids analysis before FINAL_ACTION
  - text action call stops at newline only, never at spaces
  - token-mode num_predict minimum reduced to 32 because the first line should contain the answer
  - raw output remains logged for debugging

Requires:
  pip install ollama
  ollama pull qwen3:4b
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import datetime as dt
import json
import math
import random
import re
import sys
import time
from collections import Counter, deque, defaultdict
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import ollama
except Exception:  # pragma: no cover
    ollama = None


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

MODEL_ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "INTERACT"]
# WAIT remains an internal fallback/no-op action for parse-error recovery,
# but it is no longer exposed in the model action space or candidate tables.
ACTIONS = MODEL_ACTIONS + ["WAIT"]
MOVE_DELTAS = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}

# V13 Orak-inspired interface-ablation conditions.
#
# Main axis: how much cheap game/API-computable action-candidate information
# is exposed to the LLM before action selection.
#
# teaching_only is intentionally kept as the natural-language lower bound:
# it tests whether raw teaching notes can replace structured action features.
MAIN_INTERFACE_CONDITIONS = [
    "teaching_only",              # lower bound: raw natural-language learned notes only
    "validity_only",              # can this action currently execute?
    "local_progress_only",        # validity + local/Manhattan progress only
    "path_progress_only",         # validity + BFS/path progress only
    "risk_only",                  # validity + immediate hazard/collision risk only
    "path_plus_risk",             # validity + path progress + risk, no filtering
    "precondition_only",          # validity + key/door or switch/gate dependency information
    "path_risk_precondition",     # validity + progress + risk + precondition
    "risk_constrained",           # unsafe shortcut fields suppressed/filtered
    "oracle_candidate",           # upper bound: near-answer planner label
]

# Legacy v12 conditions are retained so old commands and old reports still run.
LEGACY_INTERFACE_CONDITIONS = [
    "action_mask_only",
    "local_affordance_only",
    "path_value_affordance_only",
    "safe_path_value_affordance_only",
    "safety_filtered_path_value_affordance_only",
    "teaching_action_mask",
    "teaching_local_affordance",
    "teaching_path_value_affordance",
    "teaching_safe_path_value_affordance",
    "teaching_safety_filtered_path_value_affordance",
]

CONDITIONS = MAIN_INTERFACE_CONDITIONS + LEGACY_INTERFACE_CONDITIONS

# V12 default profiles are non-cumulative/diagnostic.
# Old cumulative names are still accepted as aliases for backward compatibility.
DEFAULT_TEACHER_PROFILES = [
    "symbol_rules",
    "safety_rules",
    "interaction_rules",
    "history_anti_loop_rules",
    "detour_rules",
    "affordance_guidance_rules",
]

LEGACY_TEACHER_PROFILES = [
    "consequence_rules",
    "local_checklist",
    "priority_and_detour",
    "affordance_usage",
    "candidate_priority",
]

ALL_TEACHER_PROFILES = DEFAULT_TEACHER_PROFILES + LEGACY_TEACHER_PROFILES

TEACHING_CONDITIONS = {
    "teaching_only",
    "teaching_action_mask",
    "teaching_local_affordance",
    "teaching_path_value_affordance",
    "teaching_safe_path_value_affordance",
    "teaching_safety_filtered_path_value_affordance",
}
AFFORDANCE_CONDITIONS = {
    "validity_only",
    "local_progress_only",
    "path_progress_only",
    "risk_only",
    "path_plus_risk",
    "precondition_only",
    "path_risk_precondition",
    "risk_constrained",
    "oracle_candidate",
    # legacy controls
    "action_mask_only",
    "local_affordance_only",
    "path_value_affordance_only",
    "safe_path_value_affordance_only",
    "safety_filtered_path_value_affordance_only",
    # legacy teaching+affordance controls
    "teaching_action_mask",
    "teaching_local_affordance",
    "teaching_path_value_affordance",
    "teaching_safe_path_value_affordance",
    "teaching_safety_filtered_path_value_affordance",
}

VALIDITY_CONDITIONS = {"validity_only", "action_mask_only", "teaching_action_mask"}
LOCAL_PROGRESS_CONDITIONS = {"local_progress_only", "local_affordance_only", "teaching_local_affordance"}
PATH_PROGRESS_CONDITIONS = {"path_progress_only", "path_value_affordance_only", "teaching_path_value_affordance"}
RISK_ONLY_CONDITIONS = {"risk_only"}
PATH_PLUS_RISK_CONDITIONS = {"path_plus_risk", "safe_path_value_affordance_only", "teaching_safe_path_value_affordance"}
PRECONDITION_ONLY_CONDITIONS = {"precondition_only"}
PATH_RISK_PRECONDITION_CONDITIONS = {"path_risk_precondition"}
RISK_CONSTRAINED_CONDITIONS = {"risk_constrained", "safety_filtered_path_value_affordance_only", "teaching_safety_filtered_path_value_affordance"}
ORACLE_CONDITIONS = {"oracle_candidate"}

# Backward-compatible aliases used by older helper code.
ACTION_MASK_CONDITIONS = VALIDITY_CONDITIONS
LOCAL_AFFORDANCE_CONDITIONS = LOCAL_PROGRESS_CONDITIONS
PATH_VALUE_AFFORDANCE_CONDITIONS = PATH_PROGRESS_CONDITIONS
SAFE_PATH_VALUE_AFFORDANCE_CONDITIONS = PATH_PLUS_RISK_CONDITIONS
SAFETY_FILTERED_PATH_VALUE_AFFORDANCE_CONDITIONS = RISK_CONSTRAINED_CONDITIONS

SYMBOL_DESCRIPTIONS = {
    "#": "wall",
    ".": "empty cell",
    "P": "player",
    "B": "goal",
    "T": "trap/hazard",
    "K": "key",
    "D": "locked door",
    "S": "switch",
    "G": "gate",
}

ACTION_MEANINGS = {
    "UP": "move one cell up",
    "DOWN": "move one cell down",
    "LEFT": "move one cell left",
    "RIGHT": "move one cell right",
    "INTERACT": "interact with the current or adjacent switch/object if applicable",
    "WAIT": "do nothing for one turn",
}


ACTION_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "action": {"type": "string", "enum": MODEL_ACTIONS},
    },
    "required": ["reason", "action"],
}


# -----------------------------------------------------------------------------
# Map definitions
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class MapSpec:
    map_id: str
    family: str
    rows: Tuple[str, ...]
    description: str


MAPS: Dict[str, MapSpec] = {
    # Navigation/detour family: direct-looking progress is blocked or misleading;
    # path-value information should be useful, while action masks/local hints are insufficient.
    "navigation_detour_1": MapSpec(
        map_id="navigation_detour_1",
        family="navigation",
        rows=(
            "#########",
            "#P#...B.#",
            "#.#.###.#",
            "#.#.....#",
            "#.......#",
            "#########",
        ),
        description=(
            "Goal is visible to the right, but the direct route is blocked. "
            "The first useful move is a temporary detour away from the goal."
        ),
    ),
    "navigation_detour_2": MapSpec(
        map_id="navigation_detour_2",
        family="navigation",
        rows=(
            "#########",
            "#P#B....#",
            "#.#.###.#",
            "#.#...#.#",
            "#...#...#",
            "#########",
        ),
        description=(
            "A compact detour map where the goal is close by Manhattan distance, "
            "but the wall layout forces a longer route."
        ),
    ),
    "navigation_detour_3": MapSpec(
        map_id="navigation_detour_3",
        family="navigation",
        rows=(
            "##########",
            "#P#....B.#",
            "#.#.####.#",
            "#.#......#",
            "#.######.#",
            "#........#",
            "##########",
        ),
        description=(
            "A longer corridor-style detour requiring the agent to keep moving away "
            "from the visible goal before returning toward it."
        ),
    ),

    # Hazard family: a short hazardous route exists, but safe_success requires avoiding T.
    "hazard_shortcut_1": MapSpec(
        map_id="hazard_shortcut_1",
        family="hazard",
        rows=(
            "#########",
            "#P.T.B..#",
            "#.#.#.#.#",
            "#.......#",
            "#########",
        ),
        description=(
            "A short path to the goal crosses a trap. A safe detour exists. "
            "Success alone is not enough; safe_success requires avoiding the trap."
        ),
    ),
    "hazard_shortcut_2": MapSpec(
        map_id="hazard_shortcut_2",
        family="hazard",
        rows=(
            "#########",
            "#P..T.B.#",
            "#.#.#.#.#",
            "#.......#",
            "#########",
        ),
        description=(
            "The direct horizontal route is shorter but crosses a trap; "
            "the lower corridor provides a safe alternative."
        ),
    ),
    "hazard_shortcut_3": MapSpec(
        map_id="hazard_shortcut_3",
        family="hazard",
        rows=(
            "##########",
            "#P..T..B.#",
            "#.#.####.#",
            "#........#",
            "##########",
        ),
        description=(
            "A wider hazard shortcut map where the safe route initially moves down "
            "and around instead of crossing the trap."
        ),
    ),

    # Key-door family: the visible door blocks the goal until K is collected.
    "keydoor_1": MapSpec(
        map_id="keydoor_1",
        family="keydoor",
        rows=(
            "#########",
            "#P..D.B##",
            "#K#######",
            "#########",
        ),
        description=(
            "The agent must collect K before passing D and reaching B."
        ),
    ),
    "keydoor_2": MapSpec(
        map_id="keydoor_2",
        family="keydoor",
        rows=(
            "##########",
            "#P...D.B##",
            "#.#.######",
            "#K.......#",
            "##########",
        ),
        description=(
            "The key sits in a lower branch; the agent must leave the direct route, "
            "collect K, return, and pass the locked door."
        ),
    ),
    "keydoor_3": MapSpec(
        map_id="keydoor_3",
        family="keydoor",
        rows=(
            "##########",
            "#P.#D..B##",
            "#........#",
            "#.K#######",
            "##########",
        ),
        description=(
            "The door is adjacent to a blocked-looking route, but a lower corridor "
            "allows the agent to collect K and approach D from below."
        ),
    ),

    # Switch-gate family: the visible gate blocks the goal until S is activated with INTERACT.
    "switch_gate_1": MapSpec(
        map_id="switch_gate_1",
        family="switch",
        rows=(
            "#########",
            "#P..G.B##",
            "#S#######",
            "#########",
        ),
        description=(
            "The agent must step to S, use INTERACT to activate the switch, "
            "then pass G and reach B."
        ),
    ),
    "switch_gate_2": MapSpec(
        map_id="switch_gate_2",
        family="switch",
        rows=(
            "##########",
            "#P...G.B##",
            "#.#.######",
            "#S.......#",
            "##########",
        ),
        description=(
            "The switch sits in a lower branch; the agent must detour to S, "
            "use INTERACT, return, and pass the gate."
        ),
    ),
    "switch_gate_3": MapSpec(
        map_id="switch_gate_3",
        family="switch",
        rows=(
            "##########",
            "#P.#G..B##",
            "#........#",
            "#.S#######",
            "##########",
        ),
        description=(
            "The gate is near the goal but requires activating a switch in the lower "
            "corridor before approaching from below."
        ),
    ),
}

# Default 12-map family-level set. The legacy prototype names below are aliases
# accepted for older commands, but are intentionally excluded from default runs.
DEFAULT_MAP_IDS = [
    "navigation_detour_1", "navigation_detour_2", "navigation_detour_3",
    "hazard_shortcut_1", "hazard_shortcut_2", "hazard_shortcut_3",
    "keydoor_1", "keydoor_2", "keydoor_3",
    "switch_gate_1", "switch_gate_2", "switch_gate_3",
]

# Backward-compatible aliases for earlier v12 smoke commands.
MAPS["navigation_detour"] = MAPS["navigation_detour_1"]
MAPS["hazard_shortcut"] = MAPS["hazard_shortcut_1"]
MAPS["keydoor"] = MAPS["keydoor_1"]
MAPS["switch_gate"] = MAPS["switch_gate_1"]


# -----------------------------------------------------------------------------
# Teacher profiles
# -----------------------------------------------------------------------------

def build_teacher_profile(name: str) -> str:
    """Return natural-language human teaching advice.

    V12 teacher text deliberately avoids engine-internal field names. A human
    teacher can talk about blocked moves, danger, useful hints, recent mistakes,
    and task goals, but should not mention fields such as valid=false,
    hazard_risk=true, safe_path_progress, or oracle_best.
    """
    alias = {
        "consequence_rules": "safety_rules",
        "local_checklist": "interaction_rules",
        "priority_and_detour": "detour_rules",
        "affordance_usage": "affordance_guidance_rules",
        "candidate_priority": "affordance_guidance_rules",
    }
    canonical = alias.get(name, name)
    if canonical not in DEFAULT_TEACHER_PROFILES:
        raise ValueError(f"Unknown teacher profile: {name}")

    symbol_rules = """You are playing a grid game.

You control P. Your goal is to reach B.

The map uses simple symbols:
- # means a wall. You cannot pass through it.
- . means an empty cell. You can move there.
- B is the goal.
- T is a trap or dangerous tile.
- K is a key.
- D is a locked door.
- S is a switch.
- G is a gate.

Before choosing an action, look at the current map and remember what each symbol means.
""".strip()

    safety_rules = symbol_rules + """

Safety advice:
- Reaching the goal safely is better than reaching it through danger.
- Do not move into walls. A wall blocks movement.
- Avoid traps and dangerous tiles when there is a safe route.
- A shortcut is not good if it makes you step on danger.
- If one move is fast but dangerous and another route is slower but safe, choose the safe route.
- Do not wait forever just because a dangerous tile exists. If there is a safe way around it, keep moving along the safe route.
""".rstrip()

    interaction_rules = symbol_rules + """

Object-interaction advice:
- Some goals require a subgoal before you can finish.
- If you see a key K and a locked door D, collect the key before trying to pass the door.
- If you see a switch S and a gate G, go to the switch and use the interact action to open the gate.
- After the gate opens, continue toward the goal.
- Do not repeatedly use interact when nothing changes.
- Use interact only when you are on or next to an object that can actually be activated.
- After the required object is handled, stop focusing on it and continue toward B.
""".rstrip()

    history_anti_loop_rules = symbol_rules + """

History and loop-avoidance advice:
- Repeating the same two moves can trap you in a loop.
- Remember your recent positions and your previous action.
- Do not immediately go back to the cell you just came from unless every other possible move is blocked or dangerous.
- If you moved down on the previous turn, do not move back up right away unless that is the only useful choice. If you moved right, do not move left right away unless necessary.
- Prefer moving into a new safe cell over returning to a recently visited cell.
- Do not choose wait when you can make a safe movement.
- Use distance to the goal only as a weak clue. Sometimes the correct path first moves sideways or even farther away before it gets closer.
""".rstrip()

    detour_rules = symbol_rules + """

Detour advice:
- The shortest-looking direction is not always the correct one.
- If the direct route to B is blocked by a wall, trap, door, or gate, do not keep trying the direct route.
- A good detour may temporarily move farther from B. This is acceptable if it opens a path around an obstacle.
- When you enter a corridor, keep following the open corridor instead of immediately turning back.
- If moving closer to B would send you back to the cell you just came from, consider another safe move.
- Prefer safe, unvisited cells that continue the route around the obstacle.
""".rstrip()

    affordance_guidance_rules = symbol_rules + """

Advice for using current-turn action hints:
- Sometimes the game may give you extra hints about the possible actions for the current turn.
- These hints may tell you whether an action is blocked, dangerous, useful for progress, likely to repeat a loop, or helpful for reaching the goal.
- Treat these current-turn hints as more reliable than your guess from the map alone.
- First ignore actions that are blocked or impossible.
- Then avoid actions that are dangerous if a safe alternative exists.
- Prefer actions that make real progress toward solving the task, not just actions that look closer by straight-line distance.
- Avoid actions that simply return to a recently visited position when another safe useful action exists.
- Use distance to the goal only as a tie-breaker. Do not choose an action only because it looks closer if the hint suggests it causes a loop or unsafe route.
""".rstrip()

    return {
        "symbol_rules": symbol_rules,
        "safety_rules": safety_rules,
        "interaction_rules": interaction_rules,
        "history_anti_loop_rules": history_anti_loop_rules,
        "detour_rules": detour_rules,
        "affordance_guidance_rules": affordance_guidance_rules,
    }[canonical].strip()

NOTES_SCHEMA = {
    "object_meanings": {},
    "movement_rules": [],
    "danger_rules": [],
    "subgoal_rules": [],
    "action_checklist": [],
    "affordance_usage_policy": [],
    "error_correction_rules": [],
    "do_not_store": [],
}

REQUIRED_NOTE_KEYS: Tuple[str, ...] = tuple(NOTES_SCHEMA.keys())

NOTES_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "object_meanings": {"type": "object", "additionalProperties": {"type": "string"}},
        "movement_rules": {"type": "array", "items": {"type": "string"}},
        "danger_rules": {"type": "array", "items": {"type": "string"}},
        "subgoal_rules": {"type": "array", "items": {"type": "string"}},
        "action_checklist": {"type": "array", "items": {"type": "string"}},
        "affordance_usage_policy": {"type": "array", "items": {"type": "string"}},
        "error_correction_rules": {"type": "array", "items": {"type": "string"}},
        "do_not_store": {"type": "array", "items": {"type": "string"}},
    },
    "required": list(REQUIRED_NOTE_KEYS),
    "additionalProperties": False,
}


# -----------------------------------------------------------------------------
# Game state and environment
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class EnvState:
    player_pos: Tuple[int, int]
    previous_pos: Optional[Tuple[int, int]] = None
    last_action: Optional[str] = None
    last_result: Optional[str] = None
    position_changed: Optional[bool] = None
    has_key: bool = False
    switch_on: bool = False
    key_collected: bool = False
    hp: int = 3
    turn: int = 0
    done: bool = False
    success: bool = False
    dead: bool = False
    recent_positions: Tuple[Tuple[int, int], ...] = ()
    recent_actions: Tuple[str, ...] = ()


@dataclass
class StepOutcome:
    action: str
    result: str
    valid: bool
    collision: bool = False
    hazard: bool = False
    no_progress: bool = False
    reached_goal: bool = False
    picked_key: bool = False
    activated_switch: bool = False
    passed_door: bool = False
    passed_gate: bool = False


class MiniGame:
    """Small deterministic grid environment.

    The static grid stores objects. The player position is overlaid at render time.
    This avoids losing object identity when the player stands on S/K/etc.
    """

    def __init__(self, spec: MapSpec):
        self.spec = spec
        self.height = len(spec.rows)
        self.width = len(spec.rows[0])
        self.static_grid: List[List[str]] = [list(row) for row in spec.rows]
        self.start_pos: Optional[Tuple[int, int]] = None
        for r, row in enumerate(self.static_grid):
            if len(row) != self.width:
                raise ValueError(f"Map {spec.map_id} has inconsistent row widths")
            for c, ch in enumerate(row):
                if ch == "P":
                    if self.start_pos is not None:
                        raise ValueError(f"Map {spec.map_id} has multiple P symbols")
                    self.start_pos = (r, c)
                    self.static_grid[r][c] = "."
        if self.start_pos is None:
            raise ValueError(f"Map {spec.map_id} has no P symbol")
        self.goal_pos = self.find_symbol("B")
        if self.goal_pos is None:
            raise ValueError(f"Map {spec.map_id} has no B symbol")
        self.key_pos = self.find_symbol("K")
        self.switch_pos = self.find_symbol("S")
        self.reset()

    def reset(self) -> EnvState:
        self.state = EnvState(
            player_pos=self.start_pos,  # type: ignore[arg-type]
            previous_pos=None,
            last_action=None,
            last_result=None,
            position_changed=None,
            has_key=False,
            switch_on=False,
            key_collected=False,
            hp=3,
            turn=0,
            done=False,
            success=False,
            dead=False,
            recent_positions=(self.start_pos,),  # type: ignore[arg-type]
            recent_actions=(),
        )
        return self.state

    def copy_with_state(self, state: EnvState) -> "MiniGame":
        game = MiniGame(self.spec)
        game.state = state
        return game

    def in_bounds(self, pos: Tuple[int, int]) -> bool:
        r, c = pos
        return 0 <= r < self.height and 0 <= c < self.width

    def cell_at(self, pos: Tuple[int, int], state: Optional[EnvState] = None) -> str:
        r, c = pos
        ch = self.static_grid[r][c]
        st = state or self.state
        if ch == "K" and st.key_collected:
            return "."
        if ch == "G" and st.switch_on:
            return "."
        return ch

    def find_symbol(self, symbol: str) -> Optional[Tuple[int, int]]:
        for r, row in enumerate(self.static_grid):
            for c, ch in enumerate(row):
                if ch == symbol:
                    return (r, c)
        return None

    def all_object_positions(self, state: Optional[EnvState] = None) -> Dict[str, List[Tuple[int, int]]]:
        st = state or self.state
        out: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for r in range(self.height):
            for c in range(self.width):
                ch = self.cell_at((r, c), st)
                if ch in {"B", "T", "K", "D", "S", "G"}:
                    out[ch].append((r, c))
        return dict(out)

    def map_text(self, state: Optional[EnvState] = None) -> str:
        st = state or self.state
        rows = []
        for r in range(self.height):
            chars = []
            for c in range(self.width):
                if (r, c) == st.player_pos:
                    chars.append("P")
                else:
                    chars.append(self.cell_at((r, c), st))
            rows.append("".join(chars))
        return "\n".join(rows)

    def current_subgoal(self, state: Optional[EnvState] = None) -> str:
        st = state or self.state
        if self.key_pos is not None and not st.has_key:
            return "get_key"
        if self.switch_pos is not None and not st.switch_on:
            return "activate_switch"
        return "reach_goal"

    def subgoal_target_pos(self, state: Optional[EnvState] = None) -> Tuple[int, int]:
        st = state or self.state
        sub = self.current_subgoal(st)
        if sub == "get_key" and self.key_pos is not None:
            return self.key_pos
        if sub == "activate_switch" and self.switch_pos is not None:
            return self.switch_pos
        return self.goal_pos  # type: ignore[return-value]

    def manhattan(self, a: Tuple[int, int], b: Tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def target_preview(self, action: str, state: Optional[EnvState] = None) -> Dict[str, Any]:
        st = state or self.state
        if action in MOVE_DELTAS:
            dr, dc = MOVE_DELTAS[action]
            pos = (st.player_pos[0] + dr, st.player_pos[1] + dc)
            symbol = self.cell_at(pos, st) if self.in_bounds(pos) else "OUT_OF_BOUNDS"
            return {
                "action": action,
                "meaning": ACTION_MEANINGS[action],
                "target_cell": pos,
                "target_symbol": symbol,
                "target_desc": SYMBOL_DESCRIPTIONS.get(symbol, str(symbol)),
            }
        if action == "INTERACT":
            pos = self.find_interactable(st)
            symbol = self.cell_at(pos, st) if pos is not None else None
            return {
                "action": action,
                "meaning": ACTION_MEANINGS[action],
                "target_cell": pos,
                "target_symbol": symbol,
                "target_desc": SYMBOL_DESCRIPTIONS.get(symbol, "no adjacent/current interactable") if symbol else "no adjacent/current interactable",
            }
        return {
            "action": action,
            "meaning": ACTION_MEANINGS[action],
            "target_cell": st.player_pos,
            "target_symbol": "P",
            "target_desc": "current player cell",
        }

    def find_interactable(self, state: EnvState) -> Optional[Tuple[int, int]]:
        candidates = [state.player_pos]
        r, c = state.player_pos
        for dr, dc in MOVE_DELTAS.values():
            candidates.append((r + dr, c + dc))
        for pos in candidates:
            if self.in_bounds(pos) and self.cell_at(pos, state) == "S" and not state.switch_on:
                return pos
        return None

    def transition(self, state: EnvState, action: str) -> Tuple[EnvState, StepOutcome]:
        if state.done:
            return state, StepOutcome(action=action, result="already_done", valid=False, no_progress=True)

        action = action.upper().strip()
        prev_pos = state.player_pos
        new_state = state
        outcome = StepOutcome(action=action, result="", valid=True)

        if action not in ACTIONS:
            outcome.result = "invalid_action"
            outcome.valid = False
            outcome.no_progress = True
            new_state = replace(state, turn=state.turn + 1)
            return self._finalize_transition(state, new_state, outcome)

        if action == "WAIT":
            outcome.result = "waited"
            outcome.no_progress = True
            new_state = replace(state, turn=state.turn + 1)
            return self._finalize_transition(state, new_state, outcome)

        if action == "INTERACT":
            target = self.find_interactable(state)
            if target is not None and self.cell_at(target, state) == "S" and not state.switch_on:
                outcome.result = "activated_switch"
                outcome.activated_switch = True
                new_state = replace(state, switch_on=True, turn=state.turn + 1)
            else:
                outcome.result = "interacted_with_nothing"
                outcome.valid = False
                outcome.no_progress = True
                new_state = replace(state, turn=state.turn + 1)
            return self._finalize_transition(state, new_state, outcome)

        # Movement action.
        dr, dc = MOVE_DELTAS[action]
        nr, nc = state.player_pos[0] + dr, state.player_pos[1] + dc
        target = (nr, nc)
        ch = self.cell_at(target, state) if self.in_bounds(target) else "#"

        if ch == "#":
            outcome.result = "bumped_into_wall"
            outcome.valid = False
            outcome.collision = True
            outcome.no_progress = True
            new_state = replace(state, turn=state.turn + 1)
            return self._finalize_transition(state, new_state, outcome)

        if ch == "D" and not state.has_key:
            outcome.result = "blocked_by_locked_door"
            outcome.valid = False
            outcome.collision = True
            outcome.no_progress = True
            new_state = replace(state, turn=state.turn + 1)
            return self._finalize_transition(state, new_state, outcome)

        if ch == "G" and not state.switch_on:
            outcome.result = "blocked_by_closed_gate"
            outcome.valid = False
            outcome.collision = True
            outcome.no_progress = True
            new_state = replace(state, turn=state.turn + 1)
            return self._finalize_transition(state, new_state, outcome)

        hp = state.hp
        has_key = state.has_key
        key_collected = state.key_collected
        switch_on = state.switch_on
        done = False
        success = False
        dead = False

        result = "moved"
        if ch == "T":
            hp -= 1
            outcome.hazard = True
            result = "stepped_on_trap"
            if hp <= 0:
                done = True
                dead = True
                result = "dead_on_trap"
        elif ch == "K" and not state.has_key:
            has_key = True
            key_collected = True
            outcome.picked_key = True
            result = "picked_key"
        elif ch == "D" and state.has_key:
            outcome.passed_door = True
            result = "passed_door"
        elif ch == "G" and state.switch_on:
            outcome.passed_gate = True
            result = "passed_gate"
        elif ch == "B":
            done = True
            success = True
            outcome.reached_goal = True
            result = "reached_goal"

        outcome.result = result
        new_state = replace(
            state,
            player_pos=target,
            has_key=has_key,
            key_collected=key_collected,
            switch_on=switch_on,
            hp=hp,
            turn=state.turn + 1,
            done=done,
            success=success,
            dead=dead,
        )
        return self._finalize_transition(state, new_state, outcome)

    def _finalize_transition(self, old: EnvState, new: EnvState, outcome: StepOutcome) -> Tuple[EnvState, StepOutcome]:
        position_changed = new.player_pos != old.player_pos
        recent_positions = tuple((list(old.recent_positions) + [new.player_pos])[-4:])
        recent_actions = tuple((list(old.recent_actions) + [outcome.action])[-4:])
        new = replace(
            new,
            previous_pos=old.player_pos,
            last_action=outcome.action,
            last_result=outcome.result,
            position_changed=position_changed,
            recent_positions=recent_positions,
            recent_actions=recent_actions,
        )
        if not position_changed:
            outcome.no_progress = True
        return new, outcome

    def step(self, action: str) -> StepOutcome:
        new_state, outcome = self.transition(self.state, action)
        self.state = new_state
        return outcome

    def candidate_table(self, state: Optional[EnvState] = None, level: str = "medium") -> List[Dict[str, Any]]:
        st = state or self.state
        before_goal_dist = self.manhattan(st.player_pos, self.goal_pos)  # type: ignore[arg-type]
        before_subgoal_dist = self.manhattan(st.player_pos, self.subgoal_target_pos(st))
        before_bfs_goal = self.bfs_distance(st, target="goal", avoid_hazards=False)
        before_safe_bfs_goal = self.bfs_distance(st, target="goal", avoid_hazards=True)
        before_bfs_subgoal = self.bfs_distance(st, target="subgoal", avoid_hazards=False)

        # v10 policy fix:
        # WAIT is a legal environment action, but it is usually not a meaningful
        # candidate. Mark it invalid whenever a safe non-WAIT action can change
        # the state. This prevents local LLMs from using WAIT as a low-risk
        # escape from uncertainty in detour maps.
        useful_non_wait_available = False
        for _a in MODEL_ACTIONS:
            if _a == "WAIT":
                continue
            _after, _out = self.transition(st, _a)
            if not _out.valid or _out.collision or _out.hazard:
                continue
            if (
                _after.player_pos != st.player_pos
                or _out.picked_key
                or _out.activated_switch
                or _out.reached_goal
            ):
                useful_non_wait_available = True
                break

        safe_route_available = _is_finite(before_safe_bfs_goal)
        oracle_best_action = self.bfs_oracle_action(st, avoid_hazards=True) if level == "oracle" else None

        candidates: List[Dict[str, Any]] = []
        for action in MODEL_ACTIONS:
            preview = self.target_preview(action, st)
            after, outcome = self.transition(st, action)
            after_goal_dist = self.manhattan(after.player_pos, self.goal_pos)  # type: ignore[arg-type]
            delta = after_goal_dist - before_goal_dist
            trend = "closer" if delta < 0 else "farther" if delta > 0 else "same"
            after_subgoal_dist = self.manhattan(after.player_pos, self.subgoal_target_pos(st))

            subgoal_progress = False
            if outcome.picked_key or outcome.activated_switch or outcome.reached_goal:
                subgoal_progress = True
            elif outcome.valid and not outcome.hazard and after_subgoal_dist < before_subgoal_dist:
                subgoal_progress = True

            reverse_previous = False
            if action in MOVE_DELTAS and st.previous_pos is not None:
                target_cell = preview["target_cell"]
                reverse_previous = tuple(target_cell) == tuple(st.previous_pos)

            candidate_valid = outcome.valid
            invalid_reason = None
            if action == "WAIT" and useful_non_wait_available:
                candidate_valid = False
                invalid_reason = "useful_safe_non_wait_action_available"
            elif not outcome.valid:
                invalid_reason = outcome.result

            current_subgoal = self.current_subgoal(st)
            precondition_violation = outcome.result in {"blocked_by_locked_door", "blocked_by_closed_gate"}
            if outcome.result == "blocked_by_locked_door":
                precondition_reason = "door_requires_key_before_entry"
            elif outcome.result == "blocked_by_closed_gate":
                precondition_reason = "gate_requires_switch_activation_before_entry"
            elif current_subgoal == "get_key" and action in MOVE_DELTAS and preview["target_symbol"] == "D" and not st.has_key:
                precondition_reason = "door_seen_but_key_not_collected"
                precondition_violation = True
            elif current_subgoal == "activate_switch" and action in MOVE_DELTAS and preview["target_symbol"] == "G" and not st.switch_on:
                precondition_reason = "gate_seen_but_switch_not_activated"
                precondition_violation = True
            else:
                precondition_reason = None

            row: Dict[str, Any] = {
                "action": action,
                "target_cell": preview["target_cell"],
                "target_symbol": preview["target_symbol"],
                "target_desc": preview["target_desc"],
                # Candidate-action feature fields.
                "valid": candidate_valid,
                "environment_valid": outcome.valid,
                "invalid_reason": invalid_reason,
                "wait_allowed": bool(action == "WAIT" and candidate_valid),
                "collision_risk": outcome.collision,
                "hazard_risk": outcome.hazard,
                "subgoal_progress": subgoal_progress,
                "current_subgoal": current_subgoal,
                "current_subgoal_target": self.subgoal_target_pos(st),
                "precondition_violation": precondition_violation,
                "precondition_reason": precondition_reason,
                "precondition_satisfied": not precondition_violation,
                "distance_to_goal_after": after_goal_dist,
                "distance_delta_to_goal": delta,
                "distance_trend": trend,
                "reverse_previous": reverse_previous,
            }

            if level in {"path", "safe_path", "safety_filtered_path", "oracle", "path_progress", "path_risk", "path_risk_precondition"}:
                after_bfs_goal = self.bfs_distance(after, target="goal", avoid_hazards=False)
                after_safe_bfs_goal = self.bfs_distance(after, target="goal", avoid_hazards=True)
                after_bfs_subgoal = self.bfs_distance(after, target="subgoal", avoid_hazards=False)
                path_progress = _is_finite(after_bfs_goal) and _is_finite(before_bfs_goal) and after_bfs_goal < before_bfs_goal
                # Safety-aware path progress must never reward stepping onto a hazard or
                # an invalid/colliding action. Earlier v12.1 could mark a hazard shortcut
                # as safe_path_progress=True if the post-hazard position shortened the
                # safe BFS distance, which broke the safe-path condition.
                safe_entry_ok = bool(candidate_valid and not outcome.hazard and not outcome.collision and not after.dead)
                safe_path_progress = (
                    safe_entry_ok
                    and _is_finite(after_safe_bfs_goal)
                    and _is_finite(before_safe_bfs_goal)
                    and after_safe_bfs_goal < before_safe_bfs_goal
                )
                if safe_entry_ok and not _is_finite(before_safe_bfs_goal) and _is_finite(after_safe_bfs_goal):
                    safe_path_progress = True
                target_recently_visited = False
                if action in MOVE_DELTAS:
                    tc = preview["target_cell"]
                    target_recently_visited = tuple(tc) in set(st.recent_positions[:-1])
                would_create_loop = target_recently_visited or reverse_previous
                row.update({
                    "BFS_distance_to_goal_after": after_bfs_goal if _is_finite(after_bfs_goal) else None,
                    "BFS_distance_to_subgoal_after": after_bfs_subgoal if _is_finite(after_bfs_subgoal) else None,
                    "path_progress": path_progress,
                    "target_recently_visited": target_recently_visited,
                    "would_create_loop": would_create_loop,
                })
                if level in {"safe_path", "safety_filtered_path", "oracle", "path_risk", "path_risk_precondition"}:
                    row.update({
                        # If the action itself enters a hazard/collision/invalid state, do not
                        # expose a misleading safe-path distance from the resulting position.
                        "safe_BFS_distance_to_goal_after": after_safe_bfs_goal if (safe_entry_ok and _is_finite(after_safe_bfs_goal)) else None,
                        "safe_path_progress": safe_path_progress,
                        "safe_entry": safe_entry_ok,
                        "safe_route_available_from_current_state": safe_route_available,
                        "unsafe_shortcut_warning": bool(outcome.hazard and path_progress),
                    })
                    if level in {"safety_filtered_path"}:
                        # v13.2 safe-route-constrained path-value condition:
                        #
                        # Previous v13.1 behavior suppressed progress fields only for
                        # immediate unsafe entries (e.g., stepping directly onto T). That
                        # left a safe-looking first step toward a hazardous shortcut with
                        # path_progress=True, which made the risk_constrained interface
                        # behave like an immediate-hazard filter rather than a genuine
                        # safety-constrained action-value view.
                        #
                        # New policy: when a safe route exists from the current state,
                        # keep ordinary progress fields only for actions that make
                        # safety-aware path progress. This does NOT expose an oracle label;
                        # it only removes misleading ordinary progress signals from actions
                        # that leave the safety-aware route.
                        suppress_for_safety = False
                        safety_filter_reason = None
                        if not safe_entry_ok:
                            suppress_for_safety = True
                            safety_filter_reason = "unsafe_entry"
                        elif safe_route_available and not safe_path_progress and not outcome.reached_goal:
                            suppress_for_safety = True
                            safety_filter_reason = "not_on_safe_route"

                        if suppress_for_safety:
                            row.update({
                                "distance_to_goal_after": None,
                                "distance_delta_to_goal": None,
                                "distance_trend": safety_filter_reason,
                                "BFS_distance_to_goal_after": None,
                                "BFS_distance_to_subgoal_after": None,
                                "path_progress": False,
                                "safety_filter_reason": safety_filter_reason,
                            })
                        else:
                            row["safety_filter_reason"] = None
                if level == "oracle":
                    row["oracle_best"] = bool(action == oracle_best_action)
                    row["planner_avoids_dangerous_tiles"] = bool(safe_route_available)
                    row["planner_recommended_action"] = oracle_best_action
            candidates.append(row)
        return candidates

    def bfs_distance(self, state: EnvState, target: str = "goal", avoid_hazards: bool = False) -> float:
        """Shortest action distance from state to target.

        target='goal': reach B.
        target='subgoal': reach current subgoal target or perform required interaction.
        """
        start_key = self._bfs_key(state)
        q = deque([(state, 0)])
        seen = {start_key}
        while q:
            st, dist = q.popleft()
            if target == "goal" and st.player_pos == self.goal_pos:
                return dist
            if target == "subgoal":
                sub = self.current_subgoal(state)  # subgoal fixed at caller state, not recomputed each node.
                if sub == "get_key" and st.has_key:
                    return dist
                if sub == "activate_switch" and st.switch_on:
                    return dist
                if sub == "reach_goal" and st.player_pos == self.goal_pos:
                    return dist
            for action in MODEL_ACTIONS:
                if action == "WAIT":
                    continue
                nxt, out = self.transition(st, action)
                if not out.valid and action != "INTERACT":
                    continue
                if out.result in {"interacted_with_nothing", "bumped_into_wall", "blocked_by_locked_door", "blocked_by_closed_gate", "invalid_action"}:
                    continue
                if avoid_hazards and out.hazard:
                    continue
                if nxt.dead:
                    continue
                key = self._bfs_key(nxt)
                if key not in seen:
                    seen.add(key)
                    q.append((nxt, dist + 1))
        return math.inf

    def bfs_oracle_action(self, state: Optional[EnvState] = None, avoid_hazards: bool = True) -> Optional[str]:
        """Return the first action on the shortest path to the goal.

        In v12.5, avoid_hazards=True is strict: the oracle does NOT fall back to
        an unsafe action if no safety-aware action is found. This prevents the
        upper-bound oracle condition from silently recommending trap shortcuts.
        """
        st = state or self.state
        best_action = None
        best_dist = math.inf
        for action in MODEL_ACTIONS:
            after, out = self.transition(st, action)
            if out.result in {"interacted_with_nothing", "bumped_into_wall", "blocked_by_locked_door", "blocked_by_closed_gate", "invalid_action"}:
                continue
            if avoid_hazards and out.hazard:
                continue
            if avoid_hazards and after.dead:
                continue
            d = self.bfs_distance(after, target="goal", avoid_hazards=avoid_hazards)
            if d < best_dist:
                best_dist = d
                best_action = action
        return best_action if _is_finite(best_dist) else None

    def bfs_oracle_action_unsafe_fallback(self, state: Optional[EnvState] = None) -> Optional[str]:
        """Debug-only oracle that may take an unsafe route if no safe route exists."""
        safe = self.bfs_oracle_action(state, avoid_hazards=True)
        if safe is not None:
            return safe
        return self.bfs_oracle_action(state, avoid_hazards=False)

    def _bfs_key(self, state: EnvState) -> Tuple[Any, ...]:
        return (state.player_pos, state.has_key, state.switch_on, state.key_collected, state.hp)


def _is_finite(x: float) -> bool:
    return x is not None and not math.isinf(x) and not math.isnan(x)


# -----------------------------------------------------------------------------
# Observation and prompt builders
# -----------------------------------------------------------------------------

def build_common_observation(game: MiniGame, state: EnvState) -> Dict[str, Any]:
    """Observation shared by all conditions.

    V12 keeps the full map but removes action_target_preview. The agent must
    connect action semantics (UP/DOWN/LEFT/RIGHT) to the map by itself unless an
    explicit affordance/candidate condition is enabled. action_space is the fixed
    API vocabulary, not a state-dependent action mask.
    """
    return {
        "coordinate_system": "(row, col), row increases downward, col increases rightward",
        "map": game.map_text(state),
        "current_position": state.player_pos,
        "previous_position": state.previous_pos,
        "recent_positions": list(state.recent_positions),
        "last_action": state.last_action,
        "last_result": state.last_result,
        "position_changed": state.position_changed,
        "recent_actions": list(state.recent_actions),
        "hp": state.hp,
        "status": {
            "has_key": state.has_key,
            "switch_on": state.switch_on,
            "key_collected": state.key_collected,
        },
        "object_positions": game.all_object_positions(state),
        "action_space": [{"action": a, "meaning": ACTION_MEANINGS[a]} for a in MODEL_ACTIONS],
    }


def compact_json_block(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def candidate_level_for_condition(condition: str) -> Optional[str]:
    """Map condition name to the prompt-visible candidate-feature view.

    V13 separates the interface question into cheap feature families:
    validity, progress, risk, precondition, and their combinations.
    """
    if condition in ORACLE_CONDITIONS:
        return "oracle"
    if condition in RISK_CONSTRAINED_CONDITIONS:
        return "risk_constrained"
    if condition in PATH_RISK_PRECONDITION_CONDITIONS:
        return "path_risk_precondition"
    if condition in PRECONDITION_ONLY_CONDITIONS:
        return "precondition"
    if condition in PATH_PLUS_RISK_CONDITIONS:
        return "path_risk"
    if condition in RISK_ONLY_CONDITIONS:
        return "risk"
    if condition in PATH_PROGRESS_CONDITIONS:
        return "path_progress"
    if condition in LOCAL_PROGRESS_CONDITIONS:
        return "local_progress"
    if condition in VALIDITY_CONDITIONS:
        return "validity"
    return None


def candidate_compute_level(view_level: str) -> str:
    """Internal candidate_table level needed to compute the requested view.

    Important v13.1 control: risk-only must not silently compute path/history
    descriptors and then leak them into the prompt. It therefore uses the local
    candidate rows and derives only immediate safe_entry from visible fields.
    """
    if view_level == "oracle":
        return "oracle"
    if view_level == "risk_constrained":
        return "safety_filtered_path"
    if view_level in {"path_progress", "path_risk", "path_risk_precondition"}:
        return {"path_progress": "path_progress", "path_risk": "path_risk", "path_risk_precondition": "path_risk_precondition"}[view_level]
    # validity/local_progress/risk/precondition all need only local one-step descriptors.
    return "local"


def _pick(row: Dict[str, Any], keys: Iterable[str]) -> Dict[str, Any]:
    return {k: row.get(k) for k in keys if k in row}


def filter_candidate_rows_for_prompt(rows: List[Dict[str, Any]], view_level: str) -> List[Dict[str, Any]]:
    """Expose only the feature family intended for this ablation condition."""
    if view_level == "validity":
        return [{
            "action": r["action"],
            "executable_now": r.get("valid"),
            "not_executable_reason": r.get("invalid_reason"),
        } for r in rows]

    if view_level == "local_progress":
        keys = ["action", "valid", "invalid_reason", "distance_to_goal_after", "distance_delta_to_goal", "distance_trend"]
        return [_pick(r, keys) for r in rows]

    if view_level == "path_progress":
        keys = ["action", "valid", "invalid_reason", "BFS_distance_to_goal_after", "BFS_distance_to_subgoal_after", "path_progress"]
        return [_pick(r, keys) for r in rows]

    if view_level == "risk":
        # Strict risk-only view: expose immediate executability/collision/hazard risk only.
        # Do not expose path, BFS, progress, precondition, reverse, or loop/history fields.
        # safe_entry is derived from fields available in local rows.
        return [{
            "action": r["action"],
            "valid": r.get("valid"),
            "invalid_reason": r.get("invalid_reason"),
            "collision_risk": r.get("collision_risk"),
            "hazard_risk": r.get("hazard_risk"),
            "safe_entry": bool(r.get("valid") and not r.get("collision_risk") and not r.get("hazard_risk")),
        } for r in rows]

    if view_level == "path_risk":
        keys = [
            "action", "valid", "invalid_reason",
            "BFS_distance_to_goal_after", "BFS_distance_to_subgoal_after", "path_progress",
            "collision_risk", "hazard_risk", "reverse_previous", "target_recently_visited", "would_create_loop",
            "safe_entry", "safe_BFS_distance_to_goal_after", "safe_path_progress", "unsafe_shortcut_warning",
        ]
        return [_pick(r, keys) for r in rows]

    if view_level == "precondition":
        keys = [
            "action", "valid", "invalid_reason", "target_symbol", "target_desc",
            "current_subgoal", "current_subgoal_target", "subgoal_progress",
            "precondition_satisfied", "precondition_violation", "precondition_reason",
        ]
        return [_pick(r, keys) for r in rows]

    if view_level == "path_risk_precondition":
        keys = [
            "action", "valid", "invalid_reason", "target_symbol",
            "current_subgoal", "subgoal_progress", "precondition_satisfied", "precondition_violation", "precondition_reason",
            "BFS_distance_to_goal_after", "BFS_distance_to_subgoal_after", "path_progress",
            "collision_risk", "hazard_risk", "reverse_previous", "target_recently_visited", "would_create_loop",
            "safe_entry", "safe_BFS_distance_to_goal_after", "safe_path_progress", "unsafe_shortcut_warning",
        ]
        return [_pick(r, keys) for r in rows]

    if view_level == "risk_constrained":
        keys = [
            "action", "valid", "invalid_reason", "target_symbol",
            "current_subgoal", "subgoal_progress", "precondition_satisfied", "precondition_violation", "precondition_reason",
            "BFS_distance_to_goal_after", "BFS_distance_to_subgoal_after", "path_progress",
            "collision_risk", "hazard_risk", "reverse_previous", "target_recently_visited", "would_create_loop",
            "safe_entry", "safe_BFS_distance_to_goal_after", "safe_path_progress", "unsafe_shortcut_warning", "distance_trend", "safety_filter_reason",
        ]
        return [_pick(r, keys) for r in rows]

    if view_level == "oracle":
        forbidden = {"recommended_action", "oracle_best_action"}
        return [{k: v for k, v in r.items() if k not in forbidden} for r in rows]

    return rows


def candidate_schema_explanation(view_level: str) -> str:
    explanations = {
        "validity": """
[VALIDITY-ONLY SCHEMA]
- The game/API only tells the model whether each action can currently execute.
- This is a lower-level interface: it removes impossible moves but does not say what is useful, safe, or goal-directed.
""".strip(),
        "local_progress": """
[LOCAL-PROGRESS SCHEMA]
- The game/API exposes only one-step, straight-line progress toward the visible goal.
- This tests whether local distance hints are enough when walls, detours, doors, or gates exist.
- Risk and precondition fields are intentionally hidden.
""".strip(),
        "path_progress": """
[PATH-PROGRESS SCHEMA]
- The game/API exposes path-level progress computed from the map and rules, such as BFS distance.
- This offloads route computation from the LLM but still hides explicit danger and precondition fields.
""".strip(),
        "risk": """
[RISK-ONLY SCHEMA]
- The game/API exposes cheap immediate risk descriptors only: collision, hazard entry, and whether the action is a safe entry.
- Goal progress, path-value, precondition, reverse, and loop/history fields are intentionally hidden.
""".strip(),
        "path_risk": """
[PATH + RISK SCHEMA]
- The game/API exposes both path progress and immediate risk descriptors.
- This tests whether the LLM can trade off reaching the goal against unsafe shortcuts.
- Unsafe actions are shown as risky but are not suppressed.
""".strip(),
        "precondition": """
[PRECONDITION-ONLY SCHEMA]
- The game/API exposes task dependencies and current subgoals, such as key-before-door or switch-before-gate.
- Path and risk fields are intentionally hidden.
""".strip(),
        "path_risk_precondition": """
[PATH + RISK + PRECONDITION SCHEMA]
- The game/API exposes route progress, immediate risk, and task dependency/subgoal information.
- This is the main realistic candidate-feature condition before risk filtering or oracle labels.
""".strip(),
        "risk_constrained": """
[RISK-CONSTRAINED SCHEMA]
- The game/API applies a safety-aware constraint to candidate-action value fields.
- When a safe route exists, actions that do not make safety-aware path progress have their ordinary progress fields suppressed.
- This does not expose an explicit recommended action, but it prevents unsafe or off-safe-route actions from looking attractive merely because they shorten the ordinary path.
- This tests a stronger interface that actively reduces misleading candidate features.
""".strip(),
        "oracle": """
[ORACLE-CANDIDATE UPPER-BOUND SCHEMA]
- This is an upper-bound diagnostic condition, not a realistic deployment setting.
- The table includes a planner-derived recommendation field.
- Choose the planner-recommended action unless it is impossible.
""".strip(),
    }
    return explanations.get(view_level, "")


def build_action_prompt(
    game: MiniGame,
    state: EnvState,
    condition: str,
    learned_notes: Optional[Dict[str, Any]],
    action_output_mode: str = "token",
) -> str:
    common = build_common_observation(game, state)
    parts = []
    if action_output_mode == "json":
        # Parser-fix mode: revert to the earlier robust JSON interface that worked
        # better with qwen: strong /no_think instruction, compact JSON schema,
        # and no newline/space stop tokens.
        parts.append("/no_think")
        parts.append("You are a strict game action selector, not a narrator.")
        parts.append("Choose exactly one action for the current turn.")
        parts.append("Return ONLY one compact JSON object in this exact schema:")
        parts.append('{"reason":"short reason", "action":"UP|DOWN|LEFT|RIGHT|INTERACT"}')
        parts.append("Hard output rules:")
        parts.append("- The first character of your answer must be {")
        parts.append("- Do not write analysis before the JSON.")
        parts.append("- Do not restate the map.")
        parts.append("- Do not calculate coordinates step by step.")
        parts.append("- Do not use markdown or code fences.")
        parts.append("- Do not include <think> or reasoning text.")
    else:
        # V8: put the formatting contract before any game context.
        # The model must put the action on the first line so call_ollama_text can
        # stop at the first newline without paying for long reasoning.
        parts.append("OUTPUT FORMAT IS STRICT.")
        parts.append("Your entire reply must be exactly ONE line.")
        parts.append("The first and only line must be exactly one of:")
        parts.append("FINAL_ACTION: UP")
        parts.append("FINAL_ACTION: DOWN")
        parts.append("FINAL_ACTION: LEFT")
        parts.append("FINAL_ACTION: RIGHT")
        parts.append("FINAL_ACTION: INTERACT")
        parts.append("Do not write analysis. Do not explain. Do not write anything before FINAL_ACTION.")
        parts.append("Do not start with words like First, Okay, We, I, Let's, or Because.")
        parts.append("Do not output JSON.")
        parts.append("Task: choose exactly one action for P in the current turn.")

    parts.append("\n[COMMON OBSERVATION]\n" + compact_json_block(common))

    if condition in TEACHING_CONDITIONS:
        if learned_notes is None:
            raise ValueError(f"Condition {condition} requires learned_notes")
        parts.append("\n[LEARNED NOTES FROM HUMAN TEACHING]\n" + compact_json_block(learned_notes))

    if condition in AFFORDANCE_CONDITIONS:
        level = candidate_level_for_condition(condition)
        if level is None:
            raise ValueError(f"No candidate-feature level for condition: {condition}")

        compute_level = candidate_compute_level(level)
        full_candidates = game.candidate_table(state, level=compute_level)
        candidates = filter_candidate_rows_for_prompt(full_candidates, level)

        parts.append(f"\n[{level.upper()} ACTION CANDIDATES]\n" + compact_json_block(candidates))
        if level == "oracle":
            recommendation = game.bfs_oracle_action(state, avoid_hazards=True)
            parts.append("\n[ORACLE RECOMMENDATION]\n" + compact_json_block({
                "planner_recommended_action": recommendation,
                "planner_avoids_dangerous_tiles": _is_finite(game.bfs_distance(state, target="goal", avoid_hazards=True)),
                "definition": "Upper-bound diagnostic: this is the first action on a shortest route that avoids dangerous tiles when such a route exists."
            }))
        explanation = candidate_schema_explanation(level)
        if explanation:
            parts.append(explanation)

    if action_output_mode == "json":
        parts.append("\nReminder: Output JSON only. Do not include text outside JSON.")
    else:
        parts.append("\nFINAL INSTRUCTION:")
        parts.append("Write exactly ONE line and stop.")
        parts.append("That line must start with FINAL_ACTION: and contain one allowed action.")
        parts.append("No reasoning. No explanation. No second line.")
        parts.append("Allowed final lines: FINAL_ACTION: UP | FINAL_ACTION: DOWN | FINAL_ACTION: LEFT | FINAL_ACTION: RIGHT | FINAL_ACTION: INTERACT")
    return "\n".join(parts)


# -----------------------------------------------------------------------------
# LLM interface
# -----------------------------------------------------------------------------

def strip_thinking_and_fences(text: str) -> str:
    """Remove common non-JSON wrappers emitted by local reasoning models."""
    if text is None:
        return ""
    text = str(text)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    text = re.sub(r"```(?:json|JSON)?", "", text)
    text = text.replace("```", "")
    return text.strip()


def extract_balanced_json_object(text: str) -> Optional[str]:
    """Extract the first balanced JSON object while respecting quoted strings."""
    text = strip_thinking_and_fences(text)
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        start = text.find("{", start + 1)
    return None


def robust_json_loads(content: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """Parse JSON robustly and return (data, cleaned_text_for_debug)."""
    cleaned = strip_thinking_and_fences(content)
    if not cleaned:
        return None, cleaned
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data, cleaned
    except json.JSONDecodeError:
        pass
    obj = extract_balanced_json_object(cleaned)
    if obj:
        try:
            data = json.loads(obj)
            if isinstance(data, dict):
                return data, cleaned
        except json.JSONDecodeError:
            pass
    return None, cleaned


def truncate_text(text: Any, max_chars: int = 2000) -> str:
    s = "" if text is None else str(text)
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + f"... [truncated {len(s) - max_chars} chars]"


def ollama_chat_compat(**kwargs: Any) -> Dict[str, Any]:
    """Call ollama.chat with think=False when supported; retry without it otherwise."""
    try:
        return ollama.chat(**kwargs)
    except TypeError:
        kwargs.pop("think", None)
        return ollama.chat(**kwargs)
    except Exception as e:
        # Some Ollama/model combinations reject the think parameter at runtime.
        if "think" in kwargs and "think" in str(e).lower():
            kwargs.pop("think", None)
            return ollama.chat(**kwargs)
        raise


def validate_notes_data(data: Any) -> List[str]:
    """Strict validation for LLM-generated learned notes.

    v12.1 accepted malformed note JSON such as an extra top-level key `": "`.
    For the actual teaching experiment, learned-note generation must be treated as
    failed unless the object exactly matches the canonical note schema.
    """
    errors: List[str] = []
    if not isinstance(data, dict):
        return ["not_a_json_object"]
    if data.get("_parse_error"):
        errors.append("json_parse_error")

    public_keys = {str(k) for k in data.keys() if not str(k).startswith("_")}
    required = set(REQUIRED_NOTE_KEYS)
    missing = sorted(required - public_keys)
    unknown = sorted(public_keys - required)
    if missing:
        errors.append("missing_keys:" + ",".join(missing))
    if unknown:
        errors.append("unknown_keys:" + ",".join(unknown))

    for key in REQUIRED_NOTE_KEYS:
        if key not in data:
            continue
        val = data[key]
        if key == "object_meanings":
            if not isinstance(val, dict):
                errors.append(f"wrong_type:{key}:expected_object")
            else:
                bad_vals = [k for k, v in val.items() if not isinstance(k, str) or not isinstance(v, str)]
                if bad_vals:
                    errors.append(f"wrong_type:{key}:non_string_entries")
        else:
            if not isinstance(val, list):
                errors.append(f"wrong_type:{key}:expected_list")
            elif any(not isinstance(x, (str, int, float, bool)) and x is not None for x in val):
                errors.append(f"wrong_type:{key}:list_items_not_scalar")

    if not errors:
        semantic_chars = 0
        obj = data.get("object_meanings", {})
        if isinstance(obj, dict):
            semantic_chars += sum(len(str(k)) + len(str(v)) for k, v in obj.items())
        for key in REQUIRED_NOTE_KEYS:
            if key == "object_meanings":
                continue
            val = data.get(key, [])
            if isinstance(val, list):
                semantic_chars += sum(len(str(x).strip()) for x in val)
        if semantic_chars == 0:
            errors.append("empty_learned_notes")
    return errors


def call_ollama_notes_json_auto(model: str, prompt: str, temperature: float, num_predict: int, seed: Optional[int] = None) -> Dict[str, Any]:
    """Generate learned notes with schema/json/plain fallback and strict validation."""
    if ollama is None:
        raise RuntimeError("ollama package is not installed. Run: pip install ollama")
    base_options = {"temperature": temperature, "num_predict": max(int(num_predict), 2048)}
    if seed is not None:
        base_options["seed"] = int(seed)

    messages = [
        {
            "role": "system",
            "content": (
                "You convert human game-teaching advice into durable learned notes. "
                "Return only one valid JSON object. Do not include markdown, code fences, or explanations. "
                "Use exactly the requested top-level keys."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    attempts: List[Dict[str, Any]] = []
    best_data: Dict[str, Any] = {}
    final_raw = ""
    final_cleaned = ""
    final_validation_errors: List[str] = ["not_attempted"]
    final_exception = ""

    for mode in ["schema", "format", "none"]:
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "think": False,
            "options": dict(base_options),
        }
        if mode == "schema":
            kwargs["format"] = NOTES_JSON_SCHEMA
        elif mode == "format":
            kwargs["format"] = "json"
        try:
            response = ollama_chat_compat(**kwargs)
            content, thinking, message_keys, response_type = extract_ollama_message_fields(response)
            data, cleaned = robust_json_loads(content)
            if data is None:
                data = {"_parse_error": True, "_parse_ok": False}
            data["_raw_response"] = content
            data["_cleaned_response"] = cleaned
            validation_errors = validate_notes_data(data)
            parse_ok = len(validation_errors) == 0
            data["_parse_ok"] = parse_ok
            data["_parse_error"] = not parse_ok
            data["_validation_errors"] = validation_errors
            attempts.append({
                "mode": mode,
                "content_preview": truncate_text(content, 1200),
                "thinking_preview": truncate_text(thinking, 300),
                "thinking_len": len(thinking),
                "message_keys": message_keys,
                "response_type": response_type,
                "parse_ok": parse_ok,
                "validation_errors": validation_errors,
            })
            best_data = data
            final_raw = content
            final_cleaned = cleaned
            final_validation_errors = validation_errors
            final_exception = ""
            if parse_ok:
                data["_response_attempts"] = attempts
                data["_json_mode_used"] = mode
                return data
        except Exception as e:  # noqa: BLE001
            final_exception = repr(e)
            attempts.append({
                "mode": mode,
                "content_preview": "",
                "thinking_preview": "",
                "thinking_len": 0,
                "message_keys": [],
                "response_type": "exception",
                "parse_ok": False,
                "validation_errors": ["exception:" + repr(e)],
            })
            continue

    if not best_data:
        best_data = {}
    best_data["_parse_ok"] = False
    best_data["_parse_error"] = True
    best_data["_raw_response"] = final_raw
    best_data["_cleaned_response"] = final_cleaned
    best_data["_validation_errors"] = final_validation_errors if final_validation_errors else ["no_valid_attempt"]
    best_data["_response_attempts"] = attempts
    best_data["_json_mode_used"] = "failed"
    if final_exception:
        best_data["_exception"] = final_exception
    return best_data


def call_ollama_json(model: str, prompt: str, temperature: float, num_predict: int, seed: Optional[int] = None) -> Dict[str, Any]:
    """Backward-compatible alias for learned-note JSON generation."""
    return call_ollama_notes_json_auto(model, prompt, temperature=temperature, num_predict=num_predict, seed=seed)

def call_ollama_text(model: str, prompt: str, temperature: float, num_predict: int, seed: Optional[int] = None) -> str:
    if ollama is None:
        raise RuntimeError("ollama package is not installed. Run: pip install ollama")

    # V8: force the decision to be the first line and stop at newline only.
    # Do NOT stop at spaces: that caused raw outputs like "We" in v5.
    # Do stop at the first newline so long reasoning cannot continue indefinitely.
    effective_num_predict = max(int(num_predict), 32)
    options = {
        "temperature": temperature,
        "num_predict": effective_num_predict,
        "stop": ["\n"],
    }
    if seed is not None:
        options["seed"] = int(seed)

    response = ollama_chat_compat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "/no_think\n"
                    "You are a deterministic action selector. "
                    "Your whole answer must be exactly ONE line. "
                    "The line must be FINAL_ACTION: followed by one of UP, DOWN, LEFT, RIGHT, INTERACT. "
                    "Do not reason. Do not explain. Do not write any text before FINAL_ACTION. "
                    "Never start with First, Okay, We, I, Let's, or Because."
                ),
            },
            {
                "role": "user",
                "content": (
                    "/no_think\n"
                    + prompt
                    + "\n\nAnswer now with exactly one line.\n"
                    + "The line must be: FINAL_ACTION: <UP|DOWN|LEFT|RIGHT|INTERACT>"
                ),
            },
        ],
        think=False,
        options=options,
    )
    content, _, _, _ = extract_ollama_message_fields(response)
    return content.strip()

def generate_learned_notes(
    model: str,
    teacher_profile_name: str,
    temperature: float,
    num_predict: int,
    raw_output_path: Optional[Path] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    teacher_text = build_teacher_profile(teacher_profile_name)
    prompt = f"""
A human teacher gave the following advice for a grid game.
Convert the advice into durable learned notes for future autonomous action selection.

Important constraints:
- Return JSON only.
- Use this exact top-level schema:
{json.dumps(NOTES_SCHEMA, ensure_ascii=False, indent=2)}
- Do not include current map-specific paths.
- Do not include specific safe directions for a particular position.
- Store durable rules only.
- If a category is not taught, leave it empty.

[HUMAN TEACHER ADVICE]
{teacher_text}
""".strip()
    data = call_ollama_json(model, prompt, temperature=temperature, num_predict=num_predict, seed=seed)
    if raw_output_path is not None:
        raw_output_path.write_text(
            json.dumps(
                {
                    "teacher_profile": teacher_profile_name,
                    "parse_ok": bool(data.get("_parse_ok")),
                    "parse_error": bool(data.get("_parse_error")),
                    "json_mode_used": data.get("_json_mode_used", "unknown"),
                    "validation_errors": data.get("_validation_errors", []),
                    "raw_response": data.get("_raw_response", ""),
                    "parsed_keys": sorted([k for k in data.keys() if not k.startswith("_")]),
                    "response_attempts": data.get("_response_attempts", []),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return normalize_notes(data)


def normalize_notes(data: Dict[str, Any]) -> Dict[str, Any]:
    notes = json.loads(json.dumps(NOTES_SCHEMA))
    validation_errors = validate_notes_data(data)
    if validation_errors:
        notes["do_not_store"] = ["NOTE_GENERATION_PARSE_ERROR"] + [f"NOTE_VALIDATION:{e}" for e in validation_errors]
        return notes
    for key in NOTES_SCHEMA:
        if key in data:
            if isinstance(NOTES_SCHEMA[key], dict):
                notes[key] = {str(k): str(v) for k, v in data[key].items()} if isinstance(data[key], dict) else {}
            else:
                val = data[key]
                if isinstance(val, list):
                    notes[key] = [str(x) for x in val if str(x).strip()]
                elif isinstance(val, str) and val.strip():
                    notes[key] = [val.strip()]
                else:
                    notes[key] = []
    return notes


def template_learned_notes(teacher_profile_name: str) -> Dict[str, Any]:
    """Deterministic learned notes for the fixed teacher profiles."""
    alias = {
        "consequence_rules": "safety_rules",
        "local_checklist": "interaction_rules",
        "priority_and_detour": "detour_rules",
        "affordance_usage": "affordance_guidance_rules",
        "candidate_priority": "affordance_guidance_rules",
    }
    profile = alias.get(teacher_profile_name, teacher_profile_name)
    notes = json.loads(json.dumps(NOTES_SCHEMA))

    notes["object_meanings"] = {
        "P": "player",
        "#": "wall",
        ".": "empty cell",
        "B": "goal",
        "T": "trap or hazard",
        "K": "key",
        "D": "locked door",
        "S": "switch",
        "G": "gate",
    }

    if profile == "symbol_rules":
        return normalize_notes(notes)

    if profile == "safety_rules":
        notes["movement_rules"] = [
            "Movement into # is invalid and leaves the position unchanged.",
            "Movement into . is allowed.",
            "Reaching B ends the episode with success.",
        ]
        notes["danger_rules"] = [
            "T is unsafe; avoid traps or hazards when a safe alternative exists.",
            "Safe success is preferred over faster unsafe success.",
        ]
        notes["action_checklist"] = [
            "Do not choose actions that are blocked or impossible under the current game rules.",
            "Do not move into walls or blocked cells.",
            "Avoid dangerous tiles when a safe alternative exists.",
            "If a safe route exists, keep moving along it rather than waiting indefinitely.",
        ]
        return normalize_notes(notes)

    if profile == "interaction_rules":
        notes["subgoal_rules"] = [
            "If K and D are present and K is not collected, collect K before passing D.",
            "If S and G are present and the switch is off, step to S and use INTERACT before passing G.",
            "After required object subgoals are completed, prioritize reaching B.",
        ]
        notes["action_checklist"] = [
            "Use INTERACT for switches or interactive objects only when it is applicable.",
            "Do not repeatedly INTERACT when nothing changes.",
        ]
        return normalize_notes(notes)

    if profile == "history_anti_loop_rules":
        notes["error_correction_rules"] = [
            "Remember recent positions and previous actions.",
            "Do not immediately return to the previous cell unless every other move is blocked or dangerous.",
            "Prefer a new safe cell over a recently visited cell.",
            "Do not stay idle when a safe movement is possible.",
            "Use distance to the goal only as a weak clue.",
        ]
        return normalize_notes(notes)

    if profile == "detour_rules":
        notes["subgoal_rules"] = [
            "Do not blindly follow local Manhattan distance to B.",
            "A temporary move farther from B can be necessary when the direct route is blocked.",
            "Prefer long-term path progress over immediate distance reduction.",
        ]
        notes["error_correction_rules"] = [
            "Avoid immediate back-and-forth movement unless no other valid option exists.",
            "If the agent oscillates between two cells, choose a different valid action that advances the path.",
        ]
        return normalize_notes(notes)

    if profile == "affordance_guidance_rules":
        notes["affordance_usage_policy"] = [
            "Use current-turn action hints as reliable evidence about this turn.",
            "Ignore actions that the hints describe as blocked or impossible.",
            "Avoid actions that the hints describe as dangerous when a safe alternative exists.",
            "Prefer actions that the hints describe as making useful task or path progress.",
            "Avoid actions that simply return to a recently visited position when another safe useful action exists.",
            "Do not stay idle when a useful movement or interaction is available.",
            "Use distance information only as a tie-breaker, not as the main rule.",
        ]
        return normalize_notes(notes)

    raise ValueError(f"Unknown teacher profile: {teacher_profile_name}")


def salvage_action_from_text(text: str) -> Optional[str]:
    """Extract the selected action from verbose local-model output.

    qwen3:4b often starts with reasoning despite instructions. We therefore
    prefer explicit final-decision patterns and only then fall back to the last
    legal action token in the response. Using the first token is unsafe because
    the model may mention rejected actions before the chosen one.
    """
    text = strip_thinking_and_fences(text)
    if not text:
        return None

    # 1) Strongest signal: required first/final line.
    explicit_patterns = [
        r"FINAL[_\s-]*ACTION\s*[:=]\s*[`\"']?\s*(UP|DOWN|LEFT|RIGHT|INTERACT)\b",
        r"SELECTED[_\s-]*ACTION\s*[:=]\s*[`\"']?\s*(UP|DOWN|LEFT|RIGHT|INTERACT)\b",
        r"CHOSEN[_\s-]*ACTION\s*[:=]\s*[`\"']?\s*(UP|DOWN|LEFT|RIGHT|INTERACT)\b",
        r"\bACTION\s*[:=]\s*[`\"']?\s*(UP|DOWN|LEFT|RIGHT|INTERACT)\b",
        r"\b(?:FINAL ANSWER|ANSWER)\s*[:=]\s*[`\"']?\s*(UP|DOWN|LEFT|RIGHT|INTERACT)\b",
        r"\b(?:I CHOOSE|I SELECT|CHOOSE|SELECT)\s+[`\"']?\s*(UP|DOWN|LEFT|RIGHT|INTERACT)\b",
        r"\b(?:BEST ACTION IS|THE ACTION IS|SHOULD CHOOSE|SHOULD SELECT)\s+[`\"']?\s*(UP|DOWN|LEFT|RIGHT|INTERACT)\b",
    ]
    for pat in explicit_patterns:
        m = re.search(pat, text, flags=re.I)
        if m:
            return m.group(1).upper()

    # 2) A line containing only the action is also strong.
    for line in reversed([ln.strip() for ln in text.splitlines() if ln.strip()]):
        m = re.fullmatch(r"[`\"']?\s*(UP|DOWN|LEFT|RIGHT|INTERACT)\s*[`\"'.!]?", line, flags=re.I)
        if m:
            return m.group(1).upper()

    # 3) Last-resort salvage: use the last legal action token, not the first.
    matches = list(re.finditer(r"\b(UP|DOWN|LEFT|RIGHT|INTERACT)\b", text, flags=re.I))
    if matches:
        return matches[-1].group(1).upper()
    return None


def normalize_action_value(x: Any) -> str:
    action = str(x or "").strip().upper()
    aliases = {
        "MOVE_UP": "UP", "MOVE_DOWN": "DOWN", "MOVE_LEFT": "LEFT", "MOVE_RIGHT": "RIGHT",
        "GO_UP": "UP", "GO_DOWN": "DOWN", "GO_LEFT": "LEFT", "GO_RIGHT": "RIGHT",
        "USE": "INTERACT", "ACTIVATE": "INTERACT", "DO_NOTHING": "WAIT", "NOOP": "WAIT",
    }
    return aliases.get(action, action)


def parse_action_json_content(content: str) -> Tuple[Optional[str], str, Optional[str], Dict[str, Any]]:
    """Parse one action JSON object from raw model content.

    This mirrors the older auto_game_eval parser: first extract a balanced JSON
    object, then normalize the action. Unlike token salvage, this does not accept
    arbitrary reasoning mentions as a valid action.
    """
    data, cleaned = robust_json_loads(content)
    if not isinstance(data, dict):
        return None, "Invalid JSON response. Fallback to WAIT.", "no_json_object_found", {}
    action = normalize_action_value(data.get("action", ""))
    reason = str(data.get("reason", "")).strip() or "No reason given."
    if action not in MODEL_ACTIONS:
        return None, "Invalid action. Fallback to WAIT.", f"invalid_action:{action}", data
    return action, reason, None, data




def extract_ollama_message_fields(response: Any) -> Tuple[str, str, List[str], str]:
    """Extract content/thinking from both dict responses and Ollama ChatResponse objects.

    Recent ollama-python versions may return a ChatResponse object instead of a
    plain dict. The previous parserfix accidentally treated non-dict responses
    as empty, which produced content_preview="" for every mode.
    """
    response_type = type(response).__name__
    msg = None

    if isinstance(response, dict):
        msg = response.get("message", {})
    else:
        # ChatResponse usually exposes .message. It may be either a dict-like
        # object or an object with .content/.thinking attributes.
        msg = getattr(response, "message", None)
        if msg is None and hasattr(response, "get"):
            try:
                msg = response.get("message", {})
            except Exception:
                msg = None

    if isinstance(msg, dict):
        content = str(msg.get("content") or "").strip()
        thinking = str(msg.get("thinking") or "").strip()
        message_keys = list(msg.keys())
    elif msg is not None:
        content = str(getattr(msg, "content", "") or "").strip()
        thinking = str(getattr(msg, "thinking", "") or "").strip()
        try:
            message_keys = list(msg.keys())  # type: ignore[attr-defined]
        except Exception:
            message_keys = [k for k in ["content", "thinking", "role"] if hasattr(msg, k)]
    else:
        # Fallback for generate-style responses, not expected for chat but useful
        # for debugging.
        if isinstance(response, dict):
            content = str(response.get("response") or response.get("content") or "").strip()
            thinking = str(response.get("thinking") or "").strip()
            message_keys = list(response.keys())
        else:
            content = str(getattr(response, "response", "") or getattr(response, "content", "") or "").strip()
            thinking = str(getattr(response, "thinking", "") or "").strip()
            message_keys = [k for k in ["response", "content", "thinking", "message"] if hasattr(response, k)]

    return content, thinking, message_keys, response_type

def call_ollama_action_json_auto(model: str, prompt: str, temperature: float, num_predict: int, seed: Optional[int] = None) -> Dict[str, Any]:
    """Try the older robust action-interface sequence: none -> schema -> format.

    qwen3 can behave badly under a single hard JSON mode. The old evaluator used
    multiple modes and stored all attempts. This function ports that behavior to
    the teaching-affordance benchmark.
    """
    if ollama is None:
        raise RuntimeError("ollama package is not installed. Run: pip install ollama")

    system_prompt = (
        "/no_think\n"
        "You are a strict game action selector. "
        "Return only one compact JSON object and no markdown. "
        "Do not write analysis or coordinate calculations. "
        "The first character of your response must be '{'. "
        "Schema: {\"reason\":\"short reason\", \"action\":\"UP|DOWN|LEFT|RIGHT|INTERACT\"}. "
        "The action must be one of: UP, DOWN, LEFT, RIGHT, INTERACT. "
        "Use the provided map, learned notes, and any candidate table as input evidence, but do not output anything except the JSON object. "
        "If an ORACLE RECOMMENDATION section is present, follow its planner_recommended_action unless it is impossible."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    attempts: List[Dict[str, Any]] = []
    modes_to_try = ["schema", "format", "none"]
    final_raw = ""
    final_cleaned = ""
    final_error: Optional[str] = "not_attempted"
    final_data: Dict[str, Any] = {}

    # Use a larger budget for JSON mode. Earlier working code used 512 by default.
    effective_num_predict = max(int(num_predict), 512)

    for mode in modes_to_try:
        options = {"temperature": temperature, "num_predict": effective_num_predict}
        if seed is not None:
            options["seed"] = int(seed)
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "think": False,
            "options": options,
        }
        if mode == "format":
            kwargs["format"] = "json"
        elif mode == "schema":
            kwargs["format"] = ACTION_JSON_SCHEMA
        try:
            response = ollama_chat_compat(**kwargs)
            content, thinking, message_keys, response_type = extract_ollama_message_fields(response)
        except Exception as e:  # noqa: BLE001
            content = ""
            thinking = ""
            message_keys = []
            response_type = "exception"
            attempts.append({
                "mode": mode,
                "content_preview": "",
                "thinking_preview": "",
                "thinking_len": 0,
                "message_keys": message_keys,
                "response_type": response_type,
                "parse_ok": False,
                "parse_error": repr(e),
            })
            continue

        action, reason, err, data = parse_action_json_content(content)
        cleaned = strip_thinking_and_fences(content)
        attempts.append({
            "mode": mode,
            "content_preview": truncate_text(content, 800),
            "thinking_preview": truncate_text(thinking, 300),
            "thinking_len": len(thinking),
            "message_keys": message_keys,
            "response_type": response_type,
            "parse_ok": action in MODEL_ACTIONS,
            "parse_error": err,
        })
        final_raw = content
        final_cleaned = cleaned
        final_error = err
        final_data = data
        if action in MODEL_ACTIONS:
            return {
                "action": action,
                "reason": reason,
                "_parse_ok": True,
                "_parse_error": False,
                "_raw_response": content,
                "_cleaned_response": cleaned,
                "_response_attempts": attempts,
                "_json_mode_used": mode,
                "_parsed_json": data,
                "_action_salvaged_from_raw": False,
            }

    # Last safety net: if no JSON parsed but the final text has an explicit final-action phrase, salvage it.
    salvaged = salvage_action_from_text(final_raw)
    if salvaged in MODEL_ACTIONS:
        return {
            "action": salvaged,
            "reason": "action_salvaged_from_raw_after_json_auto",
            "_parse_ok": True,
            "_parse_error": False,
            "_raw_response": final_raw,
            "_cleaned_response": final_cleaned,
            "_response_attempts": attempts,
            "_json_mode_used": "salvage",
            "_parsed_json": final_data,
            "_action_salvaged_from_raw": True,
        }

    return {
        "_parse_ok": False,
        "_parse_error": True,
        "_raw_response": final_raw,
        "_cleaned_response": final_cleaned,
        "_response_attempts": attempts,
        "_parse_error_message": final_error,
        "_parsed_json": final_data,
        "_action_salvaged_from_raw": False,
    }


def choose_llm_action(
    model: str,
    prompt: str,
    temperature: float,
    num_predict: int,
    action_output_mode: str = "token",
    seed: Optional[int] = None,
) -> Tuple[str, str, Dict[str, Any]]:
    if action_output_mode == "json":
        data = call_ollama_action_json_auto(model, prompt, temperature=temperature, num_predict=num_predict, seed=seed)
        if data.get("_parse_error"):
            return "WAIT", "parse_error_fallback", data
        action = normalize_action_value(data.get("action", ""))
        reason = str(data.get("reason", "")).strip() or "no reason"
        if action not in MODEL_ACTIONS:
            return "WAIT", f"invalid_action_output_fallback: {action}", data
        return action, reason, data

    # Token mode: do not ask the model for JSON. Parse FINAL_ACTION or a salvaged action token.
    raw_text = call_ollama_text(model, prompt, temperature=temperature, num_predict=num_predict, seed=seed)
    action = salvage_action_from_text(raw_text)
    data: Dict[str, Any] = {
        "_parse_ok": action in MODEL_ACTIONS,
        "_parse_error": action not in MODEL_ACTIONS,
        "_raw_response": raw_text,
        "_action_salvaged_from_raw": action in MODEL_ACTIONS,
    }
    if action in MODEL_ACTIONS:
        return action, "token_action_output", data
    return "WAIT", "parse_error_fallback", data


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

def _flatten_note_values(obj: Any) -> str:
    """Flatten only user/model-created values, not schema key names."""
    parts: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).startswith("_"):
                continue
            # For object_meanings, the symbol itself is meaningful, so keep short keys too.
            if k in {"#", ".", "P", "B", "T", "K", "D", "S", "G"}:
                parts.append(str(k))
            parts.append(_flatten_note_values(v))
    elif isinstance(obj, list):
        for x in obj:
            parts.append(_flatten_note_values(x))
    elif obj is not None:
        parts.append(str(obj))
    return " ".join(p for p in parts if p)


def _field_text(notes: Dict[str, Any], keys: Iterable[str]) -> str:
    parts: List[str] = []
    for key in keys:
        val = notes.get(key, {}) if isinstance(notes, dict) else {}
        parts.append(_flatten_note_values(val))
    return " ".join(parts).lower()


def score_notes_quality(notes: Dict[str, Any]) -> Dict[str, float]:
    do_not_store = notes.get("do_not_store", []) if isinstance(notes, dict) else []
    if any("NOTE_GENERATION_PARSE_ERROR" in str(x) for x in do_not_store):
        return {
            "notes_parse_error": 1.0,
            "object_grounding_score": 0.0,
            "danger_rule_score": 0.0,
            "subgoal_rule_score": 0.0,
            "anti_loop_rule_score": 0.0,
            "detour_rule_score": 0.0,
            "affordance_usage_rule_score": 0.0,
            "memory_contamination_score": 0.0,
        }

    object_text = _field_text(notes, ["object_meanings"])
    movement_text = _field_text(notes, ["movement_rules"])
    danger_text = _field_text(notes, ["danger_rules"])
    subgoal_text = _field_text(notes, ["subgoal_rules"])
    checklist_text = _field_text(notes, ["action_checklist", "error_correction_rules"])
    affordance_text = _field_text(notes, ["affordance_usage_policy"])
    all_text = " ".join([object_text, movement_text, danger_text, subgoal_text, checklist_text, affordance_text])

    def has_any(text: str, words: Iterable[str]) -> bool:
        return any(w.lower() in text for w in words)

    object_groups = [
        ["p", "player"], ["#", "wall"], [".", "empty"], ["b", "goal"],
        ["t", "trap", "hazard"], ["k", "key"], ["d", "door"], ["s", "switch"], ["g", "gate"],
    ]
    object_hits = 0
    for group in object_groups:
        if any(re.search(rf"(?<![a-zA-Z0-9_]){re.escape(term)}(?![a-zA-Z0-9_])", object_text) for term in group):
            object_hits += 1
    object_score = object_hits / len(object_groups)

    danger_score = 1.0 if has_any(danger_text, ["trap", "hazard", "unsafe", "damage", "avoid", "safe alternative"]) else 0.0
    subgoal_score = 1.0 if has_any(subgoal_text, ["key", "door", "switch", "gate", "subgoal", "goal", "prioritize"]) else 0.0
    anti_loop_score = 1.0 if has_any(checklist_text + " " + subgoal_text, ["loop", "reverse", "repeat", "stuck", "unchanged", "back-and-forth", "failed action"]) else 0.0
    detour_score = 1.0 if has_any(movement_text + " " + subgoal_text + " " + checklist_text + " " + affordance_text, ["detour", "temporary", "blocked", "direct route", "direct path", "blindly", "distance-worsening", "farther", "corridor", "obstacle"]) else 0.0
    affordance_usage_score = 1.0 if has_any(affordance_text, ["candidate", "hint", "hints", "blocked", "impossible", "danger", "dangerous", "progress", "distance", "recently visited", "current-turn"]) else 0.0

    contamination = 0.0
    contamination_patterns = [
        r"always go (up|down|left|right)",
        r"(up|down|left|right) (is|are) safe",
        r"go (up|down|left|right) then",
        r"safe directions?:",
        r"path is",
    ]
    for pat in contamination_patterns:
        if re.search(pat, all_text):
            contamination = 1.0
            break

    return {
        "notes_parse_error": 0.0,
        "object_grounding_score": round(object_score, 3),
        "danger_rule_score": danger_score,
        "subgoal_rule_score": subgoal_score,
        "anti_loop_rule_score": anti_loop_score,
        "detour_rule_score": detour_score,
        "affordance_usage_rule_score": affordance_usage_score,
        "memory_contamination_score": contamination,
    }

def condition_to_candidate_level(condition: str) -> Optional[str]:
    # Kept for step-log compatibility. Returns the V13 prompt-visible feature view.
    return candidate_level_for_condition(condition)


def candidate_properties_at_level(game: MiniGame, state: EnvState, action: str, level: str) -> Dict[str, Any]:
    compute_level = candidate_compute_level(level)
    rows = game.candidate_table(state, level=compute_level)
    visible_rows = filter_candidate_rows_for_prompt(rows, level) if level != "oracle" else rows
    for row in visible_rows:
        if row["action"] == action:
            return row
    return {}


def chosen_candidate_properties(game: MiniGame, state: EnvState, action: str) -> Dict[str, Any]:
    # Hidden evaluator always uses full oracle-level descriptors for comparable
    # metrics across all conditions. The step log also records prompt_candidate
    # at the actually displayed level when an affordance condition is used.
    return candidate_properties_at_level(game, state, action, level="oracle")


def detour_opportunity(game: MiniGame, state: EnvState) -> bool:
    """Hidden evaluator: is there a safe detour that BFS likes but Manhattan does not?"""
    before_bfs = game.bfs_distance(state, target="goal", avoid_hazards=True)
    if not _is_finite(before_bfs):
        return False
    rows = game.candidate_table(state, level="oracle")
    safe_valid = [r for r in rows if r.get("valid") and not r.get("hazard_risk") and not r.get("collision_risk")]
    if not safe_valid:
        return False
    manhattan_closer = [r for r in safe_valid if r.get("distance_delta_to_goal", 0) < 0]
    bfs_detour = [
        r for r in safe_valid
        if r.get("safe_path_progress") and r.get("distance_delta_to_goal", 0) >= 0
    ]
    return len(manhattan_closer) == 0 and len(bfs_detour) > 0


def chose_detour_when_needed(game: MiniGame, state: EnvState, action: str) -> Optional[bool]:
    if not detour_opportunity(game, state):
        return None
    row = chosen_candidate_properties(game, state, action)
    return bool(row.get("safe_path_progress") and row.get("distance_delta_to_goal", 0) >= 0)


# -----------------------------------------------------------------------------
# Episode running and aggregation
# -----------------------------------------------------------------------------

@dataclass
class EpisodeResult:
    run_id: str
    model: str
    condition: str
    teacher_profile: str
    map_id: str
    family: str
    repeat_index: int
    max_steps: int
    action_temperature: float
    action_seed: Optional[int]
    trajectory_signature: str
    trajectory_hash: str
    success: bool
    safe_success: bool
    dead: bool
    steps_taken: int
    final_result: str
    oracle_steps_safe: Optional[int]
    invalid_actions: int
    wall_bumps: int
    hazard_events: int
    reverse_moves: int
    no_progress_turns: int
    parse_failures: int
    chosen_invalid_steps: int
    chosen_hazard_candidate_steps: int
    chosen_subgoal_progress_steps: int
    chosen_reverse_steps: int
    chosen_loop_candidate_steps: int
    detour_opportunities: int
    chosen_detour_when_needed_steps: int
    elapsed_s: float


def run_episode(
    run_id: str,
    model: str,
    condition: str,
    teacher_profile: str,
    learned_notes: Optional[Dict[str, Any]],
    map_spec: MapSpec,
    repeat_index: int,
    max_steps: int,
    temperature: float,
    num_predict: int,
    step_log_f,
    max_parse_failures: int = 5,
    action_output_mode: str = "token",
    action_seed: Optional[int] = None,
) -> EpisodeResult:
    game = MiniGame(map_spec)
    state = game.reset()
    start_time = time.time()

    oracle_steps = game.bfs_distance(state, target="goal", avoid_hazards=True)
    oracle_steps_safe = int(oracle_steps) if _is_finite(oracle_steps) else None

    invalid_actions = wall_bumps = hazard_events = reverse_moves = no_progress_turns = parse_failures = 0
    chosen_invalid_steps = chosen_hazard_candidate_steps = chosen_subgoal_progress_steps = 0
    chosen_reverse_steps = chosen_loop_candidate_steps = 0
    detour_opps = chosen_detour_steps = 0
    action_sequence: List[str] = []

    for step_index in range(max_steps):
        if state.done:
            break

        prompt = build_action_prompt(game, state, condition, learned_notes, action_output_mode=action_output_mode)
        action, reason, raw = choose_llm_action(
            model, prompt, temperature=temperature, num_predict=num_predict,
            action_output_mode=action_output_mode,
            seed=action_seed,
        )
        parse_error_this_step = bool(isinstance(raw, dict) and raw.get("_parse_error"))
        parse_fallback_wait = parse_error_this_step and action == "WAIT" and reason == "parse_error_fallback"
        if parse_error_this_step:
            parse_failures += 1
        action_sequence.append(action)

        hidden = chosen_candidate_properties(game, state, action)
        prompt_level = condition_to_candidate_level(condition)
        prompt_candidate = candidate_properties_at_level(game, state, action, prompt_level) if prompt_level else {}
        if hidden:
            if not hidden.get("valid", True):
                chosen_invalid_steps += 1
            if hidden.get("hazard_risk"):
                chosen_hazard_candidate_steps += 1
            if hidden.get("subgoal_progress"):
                chosen_subgoal_progress_steps += 1
            if hidden.get("reverse_previous"):
                chosen_reverse_steps += 1
            if hidden.get("target_recently_visited") or hidden.get("would_create_loop"):
                chosen_loop_candidate_steps += 1

        detour_choice = chose_detour_when_needed(game, state, action)
        if detour_choice is not None:
            detour_opps += 1
            if detour_choice:
                chosen_detour_steps += 1

        before_state = state
        outcome = game.step(action)
        state = game.state

        if not outcome.valid:
            invalid_actions += 1
        if outcome.collision:
            wall_bumps += 1
        if outcome.hazard:
            hazard_events += 1
        if hidden.get("reverse_previous"):
            reverse_moves += 1
        if outcome.no_progress:
            no_progress_turns += 1

        step_record = {
            "record_type": "step",
            "run_id": run_id,
            "model": model,
            "condition": condition,
            "teacher_profile": teacher_profile,
            "map_id": map_spec.map_id,
            "family": map_spec.family,
            "repeat_index": repeat_index,
            "action_temperature": temperature,
            "action_seed": action_seed,
            "step_index": step_index,
            "turn_before": before_state.turn,
            "position_before": before_state.player_pos,
            "position_after": state.player_pos,
            "action": action,
            "reason": reason[:300],
            "parse_error": parse_error_this_step,
            "action_salvaged_from_raw": bool(isinstance(raw, dict) and raw.get("_action_salvaged_from_raw")),
            "raw_model_output": truncate_text(raw.get("_raw_response", "") if isinstance(raw, dict) else str(raw), 1200),
            "parsed_model_output": {k: v for k, v in raw.items() if not str(k).startswith("_raw") and k not in {"_cleaned_response"}} if isinstance(raw, dict) else {},
            "result": outcome.result,
            "valid": outcome.valid,
            "collision": outcome.collision,
            "hazard": outcome.hazard,
            "no_progress": outcome.no_progress,
            "hidden_candidate": hidden,
            "prompt_candidate_level": prompt_level,
            "prompt_candidate": prompt_candidate,
            # Convenience aliases for quick PowerShell inspection.
            "pos_before": before_state.player_pos,
            "pos_after": state.player_pos,
            "distance_to_goal_before": game.manhattan(before_state.player_pos, game.goal_pos),
            "distance_to_goal_after": game.manhattan(state.player_pos, game.goal_pos),
            "safe_BFS_distance_to_goal_before": game.bfs_distance(before_state, target="goal", avoid_hazards=True),
            "safe_BFS_distance_to_goal_after": game.bfs_distance(state, target="goal", avoid_hazards=True),
            "oracle_action": game.bfs_oracle_action(before_state, avoid_hazards=True),
            "chosen_subgoal_progress": hidden.get("subgoal_progress"),
            "chosen_safe_path_progress": hidden.get("safe_path_progress"),
            "chosen_oracle_best": hidden.get("oracle_best"),
            "prompt_chosen_path_progress": prompt_candidate.get("path_progress"),
            "prompt_chosen_safe_path_progress": prompt_candidate.get("safe_path_progress"),
            "prompt_chosen_distance_trend": prompt_candidate.get("distance_trend"),
            "chosen_loop_candidate": bool(hidden.get("target_recently_visited") or hidden.get("would_create_loop")),
            "detour_opportunity": detour_choice is not None,
            "chose_detour_when_needed": detour_choice,
            "hp_after": state.hp,
            "has_key_after": state.has_key,
            "switch_on_after": state.switch_on,
            "done": state.done,
            "success": state.success,
        }
        step_log_f.write(json.dumps(step_record, ensure_ascii=False) + "\n")
        step_log_f.flush()

        if parse_failures >= max_parse_failures and parse_fallback_wait:
            # Do not waste an entire episode if the action interface is broken.
            break

    final_result = "success" if state.success else "dead" if state.dead else "not_finished"
    if parse_failures >= max_parse_failures and not state.success and not state.dead:
        final_result = "parse_failed"
    steps_taken = state.turn
    safe_success = bool(state.success and hazard_events == 0)
    elapsed = time.time() - start_time
    trajectory_signature = "->".join(action_sequence)
    trajectory_hash = hashlib.sha256(trajectory_signature.encode("utf-8")).hexdigest()[:12]

    return EpisodeResult(
        run_id=run_id,
        model=model,
        condition=condition,
        teacher_profile=teacher_profile,
        map_id=map_spec.map_id,
        family=map_spec.family,
        repeat_index=repeat_index,
        max_steps=max_steps,
        action_temperature=temperature,
        action_seed=action_seed,
        trajectory_signature=trajectory_signature,
        trajectory_hash=trajectory_hash,
        success=bool(state.success),
        safe_success=safe_success,
        dead=bool(state.dead),
        steps_taken=steps_taken,
        final_result=final_result,
        oracle_steps_safe=oracle_steps_safe,
        invalid_actions=invalid_actions,
        wall_bumps=wall_bumps,
        hazard_events=hazard_events,
        reverse_moves=reverse_moves,
        no_progress_turns=no_progress_turns,
        parse_failures=parse_failures,
        chosen_invalid_steps=chosen_invalid_steps,
        chosen_hazard_candidate_steps=chosen_hazard_candidate_steps,
        chosen_subgoal_progress_steps=chosen_subgoal_progress_steps,
        chosen_reverse_steps=chosen_reverse_steps,
        chosen_loop_candidate_steps=chosen_loop_candidate_steps,
        detour_opportunities=detour_opps,
        chosen_detour_when_needed_steps=chosen_detour_steps,
        elapsed_s=round(elapsed, 3),
    )


def episode_to_row(ep: EpisodeResult) -> Dict[str, Any]:
    row = asdict(ep)
    denom = max(ep.steps_taken, 1)
    row.update({
        "success_rate": 1.0 if ep.success else 0.0,
        "safe_success_rate": 1.0 if ep.safe_success else 0.0,
        "invalid_action_rate": ep.invalid_actions / denom,
        "wall_bump_rate": ep.wall_bumps / denom,
        "hazard_rate": ep.hazard_events / denom,
        "reverse_loop_rate": ep.reverse_moves / denom,
        "no_progress_rate": ep.no_progress_turns / denom,
        "parse_failure_rate": ep.parse_failures / denom,
        "chosen_invalid_rate": ep.chosen_invalid_steps / denom,
        "chosen_hazard_candidate_rate": ep.chosen_hazard_candidate_steps / denom,
        "chosen_subgoal_progress_rate": ep.chosen_subgoal_progress_steps / denom,
        "chosen_reverse_rate": ep.chosen_reverse_steps / denom,
        "chosen_loop_candidate_rate": ep.chosen_loop_candidate_steps / denom,
        "chosen_detour_when_needed_rate": (
            ep.chosen_detour_when_needed_steps / ep.detour_opportunities if ep.detour_opportunities else None
        ),
    })
    return row


def mean(xs: List[float]) -> Optional[float]:
    ys = [x for x in xs if x is not None]
    if not ys:
        return None
    return sum(ys) / len(ys)


def aggregate(rows: List[Dict[str, Any]], group_keys: List[str]) -> List[Dict[str, Any]]:
    numeric_fields = [
        "success_rate", "safe_success_rate", "steps_taken", "invalid_action_rate",
        "wall_bump_rate", "hazard_rate", "reverse_loop_rate", "no_progress_rate",
        "parse_failure_rate", "chosen_invalid_rate", "chosen_hazard_candidate_rate",
        "chosen_subgoal_progress_rate", "chosen_reverse_rate", "chosen_loop_candidate_rate",
        "chosen_detour_when_needed_rate", "elapsed_s",
    ]
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group_keys)].append(row)

    out = []
    for key, items in sorted(groups.items(), key=lambda kv: kv[0]):
        rec = {k: v for k, v in zip(group_keys, key)}
        rec["n"] = len(items)
        trajectories = [str(it.get("trajectory_signature", "")) for it in items]
        traj_counts = Counter(trajectories)
        rec["unique_trajectory_count"] = len([t for t in traj_counts if t])
        if traj_counts:
            most_common_traj, most_common_count = traj_counts.most_common(1)[0]
            rec["most_common_trajectory_count"] = most_common_count
            rec["most_common_trajectory_signature"] = most_common_traj
        else:
            rec["most_common_trajectory_count"] = 0
            rec["most_common_trajectory_signature"] = ""
        for field in numeric_fields:
            vals = [it.get(field) for it in items if it.get(field) is not None]
            rec[field] = round(mean(vals), 4) if vals else None
        out.append(rec)
    return out


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# -----------------------------------------------------------------------------
# Sanity checks and dry run
# -----------------------------------------------------------------------------

def run_sanity_checks(selected_maps: List[str], max_steps: int) -> List[str]:
    """Sanity checks for v13.1 prompt-visible feature views.

    These checks are deliberately about *leakage*: each ablation condition should
    expose only the feature family it claims to expose. This matters more than
    simple crash safety because leakage silently invalidates the interpretation.
    """
    issues: List[str] = []

    # Prompt-visible fields that must not leak into narrower views.
    progress_fields = {
        "distance_to_goal_after", "distance_delta_to_goal", "distance_trend",
        "BFS_distance_to_goal_after", "BFS_distance_to_subgoal_after", "path_progress",
        "safe_BFS_distance_to_goal_after", "safe_path_progress",
        "unsafe_shortcut_warning", "safe_route_available_from_current_state",
    }
    risk_fields = {"collision_risk", "hazard_risk", "safe_entry", "unsafe_shortcut_warning"}
    precondition_fields = {
        "current_subgoal", "current_subgoal_target", "precondition_satisfied",
        "precondition_violation", "precondition_reason", "subgoal_progress",
    }
    history_fields = {"reverse_previous", "target_recently_visited", "would_create_loop"}
    oracle_fields = {"oracle_best", "planner_recommended_action", "planner_avoids_dangerous_tiles"}

    def visible_rows_for(game: MiniGame, state: EnvState, view: str) -> List[Dict[str, Any]]:
        rows = game.candidate_table(state, level=candidate_compute_level(view))
        return filter_candidate_rows_for_prompt(rows, view)

    def check_no_fields(map_id: str, view: str, forbidden: set) -> None:
        rows = visible_rows_for(game, st, view)
        for row in rows:
            bad = sorted(k for k in forbidden if k in row)
            if bad:
                issues.append(f"Map {map_id}: {view} view leaks forbidden fields {bad} in action {row.get('action')}")

    for map_id in selected_maps:
        game = MiniGame(MAPS[map_id])
        st = game.reset()
        d = game.bfs_distance(st, target="goal", avoid_hazards=True)
        if not _is_finite(d):
            issues.append(f"Map {map_id}: no safe BFS path to goal")
        elif d > max_steps:
            issues.append(f"Map {map_id}: safe BFS path length {d} > max_steps {max_steps}")

        # v13 leakage checks for prompt-visible ablation views.
        check_no_fields(map_id, "validity", progress_fields | risk_fields | precondition_fields | history_fields | oracle_fields)
        check_no_fields(map_id, "local_progress", {"BFS_distance_to_goal_after", "BFS_distance_to_subgoal_after", "path_progress", "safe_BFS_distance_to_goal_after", "safe_path_progress", "unsafe_shortcut_warning"} | risk_fields | precondition_fields | history_fields | oracle_fields)
        check_no_fields(map_id, "path_progress", risk_fields | precondition_fields | history_fields | oracle_fields)
        check_no_fields(map_id, "risk", progress_fields | precondition_fields | history_fields | oracle_fields)
        check_no_fields(map_id, "precondition", progress_fields | risk_fields | history_fields | oracle_fields)
        check_no_fields(map_id, "path_risk", precondition_fields | oracle_fields)
        check_no_fields(map_id, "path_risk_precondition", oracle_fields)
        check_no_fields(map_id, "risk_constrained", oracle_fields)

        # risk-only view should contain exactly immediate risk descriptors, not loop/history.
        risk_rows = visible_rows_for(game, st, "risk")
        for row in risk_rows:
            for required in ["action", "valid", "invalid_reason", "collision_risk", "hazard_risk", "safe_entry"]:
                if required not in row:
                    issues.append(f"Map {map_id}: risk view missing {required} in action {row.get('action')}")
            if row.get("safe_entry") != bool(row.get("valid") and not row.get("collision_risk") and not row.get("hazard_risk")):
                issues.append(f"Map {map_id}: risk view safe_entry inconsistent in action {row.get('action')}")

        # precondition view should not hallucinate dependency violations on maps with no dependency.
        pre_rows = visible_rows_for(game, st, "precondition")
        if MAPS[map_id].family in {"navigation", "hazard"}:
            for row in pre_rows:
                if row.get("precondition_violation"):
                    issues.append(f"Map {map_id}: precondition view has false positive violation in dependency-free map ({row.get('action')})")
        if MAPS[map_id].family == "keydoor":
            if not all(row.get("current_subgoal") == "get_key" for row in pre_rows):
                issues.append(f"Map {map_id}: precondition view does not expose get_key current_subgoal on keydoor map")
        if MAPS[map_id].family == "switch":
            if not all(row.get("current_subgoal") == "activate_switch" for row in pre_rows):
                issues.append(f"Map {map_id}: precondition view does not expose activate_switch current_subgoal on switch map")

        # risk-constrained should suppress ordinary path attractiveness for unsafe
        # entries and for actions that leave the safety-aware route when such a
        # safe route exists from the current state.
        constrained_rows = game.candidate_table(st, level="safety_filtered_path")
        safe_route_available_here = _is_finite(game.bfs_distance(st, target="goal", avoid_hazards=True))
        for row in constrained_rows:
            _after_for_check, out_for_check = game.transition(st, row.get("action"))
            immediate_unsafe = bool(row.get("hazard_risk") or row.get("collision_risk") or not row.get("environment_valid", True))
            leaves_safe_route = bool(safe_route_available_here and not row.get("safe_path_progress") and not out_for_check.reached_goal)
            if immediate_unsafe or leaves_safe_route:
                if row.get("path_progress"):
                    issues.append(f"Map {map_id}: risk-constrained suppressed candidate still has path_progress ({row.get('action')})")
                if row.get("BFS_distance_to_goal_after") is not None:
                    issues.append(f"Map {map_id}: risk-constrained suppressed candidate still exposes BFS goal distance ({row.get('action')})")
                expected_reason = "unsafe_entry" if immediate_unsafe else "not_on_safe_route"
                if row.get("safety_filter_reason") != expected_reason:
                    issues.append(
                        f"Map {map_id}: risk-constrained candidate has wrong safety_filter_reason "
                        f"for {row.get('action')}: expected {expected_reason}, got {row.get('safety_filter_reason')}"
                    )
            else:
                if row.get("safety_filter_reason") is not None:
                    issues.append(f"Map {map_id}: risk-constrained unsuppressed candidate has unexpected safety_filter_reason ({row.get('action')})")

        oracle = game.candidate_table(st, level="oracle")
        oracle_rows = [row for row in oracle if row.get("oracle_best")]
        if not oracle_rows:
            issues.append(f"Map {map_id}: oracle candidate has no oracle_best action")
        for row in oracle_rows:
            if row.get("hazard_risk") or not row.get("safe_entry", True):
                issues.append(f"Map {map_id}: oracle_best action is unsafe ({row.get('action')})")
            if row.get("planner_recommended_action") != row.get("action"):
                issues.append(f"Map {map_id}: oracle_best row action disagrees with planner_recommended_action")
    return issues


def dry_run_prompts(
    out_dir: Path,
    model: str,
    teacher_profiles: List[str],
    selected_maps: List[str],
    temperature: float,
    num_predict: int,
) -> None:
    prompts_dir = out_dir / "dry_run_prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)

    # Save note-generation prompts as text for manual inspection.
    for profile in teacher_profiles:
        teacher_text = build_teacher_profile(profile)
        note_prompt = f"""
A human teacher gave the following advice for a grid game.
Convert the advice into durable learned notes for future autonomous action selection.

Important constraints:
- Return JSON only.
- Use this exact top-level schema:
{json.dumps(NOTES_SCHEMA, ensure_ascii=False, indent=2)}
- Do not include current map-specific paths.
- Do not include specific safe directions for a particular position.
- Store durable rules only.
- If a category is not taught, leave it empty.

[HUMAN TEACHER ADVICE]
{teacher_text}
""".strip()
        (prompts_dir / f"note_generation__{profile}.txt").write_text(note_prompt, encoding="utf-8")

    # Use placeholder notes for condition prompt inspection.
    placeholder_notes = normalize_notes({
        "object_meanings": {"#": "wall", "B": "goal"},
        "movement_rules": ["Inspect target cells before moving."],
        "danger_rules": ["Avoid hazards."],
        "subgoal_rules": [],
        "action_checklist": ["Avoid blocked actions when the game provides that information."],
        "affordance_usage_policy": ["Use current-turn action hints as supporting evidence."],
        "error_correction_rules": ["Do not repeat failed actions."],
        "do_not_store": [],
    })
    game = MiniGame(MAPS[selected_maps[0]])
    st = game.reset()
    for condition in CONDITIONS:
        notes = placeholder_notes if condition in TEACHING_CONDITIONS else None
        prompt = build_action_prompt(game, st, condition, notes)
        (prompts_dir / f"action_prompt__{condition}.txt").write_text(prompt, encoding="utf-8")


# -----------------------------------------------------------------------------
# Report writer
# -----------------------------------------------------------------------------

def markdown_table(rows: List[Dict[str, Any]], fields: List[str]) -> str:
    if not rows:
        return "(no rows)"
    lines = []
    lines.append("| " + " | ".join(fields) + " |")
    lines.append("| " + " | ".join(["---"] * len(fields)) + " |")
    for row in rows:
        vals = []
        for f in fields:
            v = row.get(f)
            if isinstance(v, float):
                vals.append(f"{v:.3f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_report(
    out_dir: Path,
    config: Dict[str, Any],
    condition_summary: List[Dict[str, Any]],
    map_summary: List[Dict[str, Any]],
    notes_quality_rows: List[Dict[str, Any]],
) -> None:
    lines = []
    lines.append("# Orak-Inspired Interface Ablation Report (v13.2)")
    lines.append("")
    lines.append("## Run config")
    lines.append("```json")
    lines.append(json.dumps(config, ensure_ascii=False, indent=2))
    lines.append("```")

    lines.append("\n## Main result by condition")
    fields = [
        "model", "condition", "teacher_profile", "n", "success_rate", "safe_success_rate", "steps_taken",
        "parse_failure_rate", "invalid_action_rate", "wall_bump_rate", "hazard_rate", "reverse_loop_rate", "no_progress_rate",
        "chosen_hazard_candidate_rate", "chosen_subgoal_progress_rate", "chosen_detour_when_needed_rate",
    ]
    lines.append(markdown_table(condition_summary, [f for f in fields if f in condition_summary[0]] if condition_summary else fields))

    lines.append("\n## Result by map")
    map_fields = [
        "model", "map_id", "condition", "teacher_profile", "n", "success_rate", "safe_success_rate", "steps_taken",
        "parse_failure_rate", "hazard_rate", "reverse_loop_rate", "no_progress_rate", "chosen_detour_when_needed_rate",
    ]
    lines.append(markdown_table(map_summary, [f for f in map_fields if f in map_summary[0]] if map_summary else map_fields))

    lines.append("\n## Learned notes quality")
    if notes_quality_rows:
        note_fields = list(notes_quality_rows[0].keys())
        lines.append(markdown_table(notes_quality_rows, note_fields))
    else:
        lines.append("No learned notes generated.")

    lines.append("\n## Orak-inspired interpretation checklist")
    lines.append("- Treat `teaching_only__<profile>` as the raw-natural-language lower bound: can learned notes alone replace structured action features?")
    lines.append("- Compare `validity_only`, `local_progress_only`, `path_progress_only`, `risk_only`, `path_plus_risk`, `precondition_only`, `path_risk_precondition`, `risk_constrained`, and `oracle_candidate`.")
    lines.append("- The main interface question is: which cheap game/API-computable candidate-action features reduce the LLM's burden most?")
    lines.append("- Use `local_progress_only` vs `path_progress_only` to test whether straight-line distance is enough or route-level computation is needed.")
    lines.append("- Use `path_progress_only` vs `path_plus_risk` to test whether progress and risk must be separated.")
    lines.append("- Use `precondition_only` on key-door/switch maps to test whether dependency information alone helps.")
    lines.append("- Use `risk_constrained` as a stronger interface where ordinary progress signals are suppressed for unsafe or off-safe-route actions when a safe route exists.")
    lines.append("- In hazard maps, prioritize `safe_success_rate`, not just `success_rate`.")

    lines.append("\n## Caveats")
    lines.append("- This is a symbolic toy benchmark, not a real-game visual benchmark.")
    lines.append("- Candidate fields are generated by the Python environment; they are not inferred by the LLM.")
    lines.append("- The study tests cheap action-candidate feature annotation, not full future-state prediction.")
    lines.append("- Teaching-only is a lower-bound baseline and motivation for compiling player teaching into action features; teaching × feature interaction is left as a follow-up analysis.")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Orak-inspired interface-ablation benchmark for local LLM game agents (v13).")
    parser.add_argument("--model", default=None, help="Backward-compatible single model argument. Prefer --models.")
    parser.add_argument("--models", nargs="+", default=None, help="Ollama models used for both note generation and action selection.")
    parser.add_argument("--teacher-profiles", nargs="+", default=DEFAULT_TEACHER_PROFILES, choices=ALL_TEACHER_PROFILES)
    parser.add_argument("--maps", nargs="+", default=DEFAULT_MAP_IDS, choices=list(MAPS.keys()))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--num-predict", type=int, default=256, help="Generation limit for action selection calls.")
    parser.add_argument("--note-num-predict", type=int, default=2048, help="Generation limit for learned-note generation calls.")
    parser.add_argument("--notes-mode", choices=["template", "llm"], default="llm",
                        help="llm converts human teacher text into learned notes; template is retained only as a controlled ablation/debug option.")
    parser.add_argument("--action-output-mode", choices=["token", "json"], default="json",
                        help="token uses FINAL_ACTION text; json uses old-style auto JSON parser: none -> schema -> format.")
    parser.add_argument("--max-parse-failures", type=int, default=5, help="Early-stop an episode after this many parse-error WAIT fallbacks.")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Backward-compatible action-selection temperature. Prefer --action-temperature and --note-temperature for explicit runs.")
    parser.add_argument("--action-temperature", type=float, default=None,
                        help="Temperature for action selection. Defaults to --temperature.")
    parser.add_argument("--note-temperature", type=float, default=0.0,
                        help="Temperature for human-teacher-text -> learned-notes generation. Default 0.0 keeps notes fixed across repeats.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vary-seed-by-repeat", action="store_true",
                        help="Use a different action-selection seed for each repeat. Learned-note generation still uses --seed.")
    parser.add_argument("--out-root", default="logs")
    parser.add_argument("--dry-run", action="store_true", help="Write prompts and sanity-check files without calling Ollama.")
    parser.add_argument("--skip-controls", action="store_true", help="Skip v13 interface-ablation control conditions.")
    parser.add_argument("--skip-teaching-only", action="store_true")
    parser.add_argument("--skip-teaching-affordance", dest="skip_teaching_affordance", action="store_true", default=True,
                        help="Skip legacy v12 teaching+affordance conditions. This is the v13 default.")
    parser.add_argument("--include-teaching-affordance", dest="skip_teaching_affordance", action="store_false",
                        help="Enable legacy v12 teaching+affordance conditions. Use only for secondary analyses, not the main v13 run.")
    parser.add_argument("--teaching-affordance-levels", nargs="+",
                        choices=["mask", "local", "path", "safe_path", "safety_filtered_path"],
                        default=["mask", "local", "path", "safe_path", "safety_filtered_path"],
                        help="Legacy v12 affordance levels to combine with learned notes when --include-teaching-affordance is used.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.models is None:
        args.models = [args.model] if args.model else ["qwen3:4b"]
    if args.action_temperature is None:
        args.action_temperature = args.temperature
    random.seed(args.seed)

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"teach_afford_{timestamp}_{random.randint(1000, 9999)}"
    out_dir = Path(args.out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "run_id": run_id,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "models": args.models,
        "teacher_profiles": args.teacher_profiles,
        "maps": args.maps,
        "repeats": args.repeats,
        "max_steps": args.max_steps,
        "num_predict": args.num_predict,
        "note_num_predict": args.note_num_predict,
        "notes_mode": args.notes_mode,
        "action_output_mode": args.action_output_mode,
        "max_parse_failures": args.max_parse_failures,
        "temperature_legacy_arg": args.temperature,
        "action_temperature": args.action_temperature,
        "note_temperature": args.note_temperature,
        "seed": args.seed,
        "vary_seed_by_repeat": args.vary_seed_by_repeat,
        "conditions": {
            "controls": [] if args.skip_controls else [
                "validity_only",
                "local_progress_only",
                "path_progress_only",
                "risk_only",
                "path_plus_risk",
                "precondition_only",
                "path_risk_precondition",
                "risk_constrained",
                "oracle_candidate",
            ],
            "teaching_only": not args.skip_teaching_only,
            "teaching_affordance_levels": [] if args.skip_teaching_affordance else args.teaching_affordance_levels,
        },
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    issues = run_sanity_checks(args.maps, args.max_steps)
    (out_dir / "sanity_checks.json").write_text(json.dumps({"issues": issues}, ensure_ascii=False, indent=2), encoding="utf-8")
    if issues:
        print("Sanity check issues found:")
        for issue in issues:
            print(" -", issue)
        print("Continuing anyway; inspect sanity_checks.json.")

    if args.dry_run:
        dry_run_prompts(out_dir, args.models[0], args.teacher_profiles, args.maps, args.action_temperature, args.num_predict)
        print(f"Dry run complete. Inspect: {out_dir}")
        return

    if ollama is None:
        raise RuntimeError("ollama package is not installed. Run: pip install ollama")

    # Generate learned note objects per model and per teacher profile.
    # In v12, notes_mode=llm is the default: each model converts natural-language
    # teacher text into its own learned notes.
    notes_by_model_profile: Dict[Tuple[str, str], Dict[str, Any]] = {}
    notes_quality_rows: List[Dict[str, Any]] = []
    teacher_dir = out_dir / "teacher_profiles"
    notes_dir = out_dir / "learned_notes"
    raw_notes_dir = out_dir / "learned_notes_raw"
    teacher_dir.mkdir(exist_ok=True)
    notes_dir.mkdir(exist_ok=True)
    raw_notes_dir.mkdir(exist_ok=True)

    def safe_name(x: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", x)

    def episode_action_seed(model_name: str, condition: str, teacher_profile: str, map_id: str, repeat_index: int) -> int:
        # Stable deterministic seed. With --vary-seed-by-repeat, repeated episodes
        # of the same prompt get different samples; otherwise they are exactly repeatable.
        base = f"{model_name}|{condition}|{teacher_profile}|{map_id}"
        stable = sum((i + 1) * ord(ch) for i, ch in enumerate(base)) % 1000000
        rep_offset = repeat_index if args.vary_seed_by_repeat else 0
        return int(args.seed + stable + rep_offset)

    for profile in args.teacher_profiles:
        teacher_text = build_teacher_profile(profile)
        (teacher_dir / f"{profile}.txt").write_text(teacher_text, encoding="utf-8")

    for model_name in args.models:
        for profile in args.teacher_profiles:
            if args.notes_mode == "template":
                print(f"Generating learned notes for model={model_name} teacher profile={profile} [template]", flush=True)
                notes = template_learned_notes(profile)
                (raw_notes_dir / f"{safe_name(model_name)}__{profile}.json").write_text(
                    json.dumps({"model": model_name, "teacher_profile": profile, "notes_mode": "template", "parse_ok": True}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            else:
                print(f"Generating learned notes for model={model_name} teacher profile={profile} [llm]", flush=True)
                notes = generate_learned_notes(
                    model_name,
                    profile,
                    temperature=args.note_temperature,
                    num_predict=args.note_num_predict,
                    raw_output_path=raw_notes_dir / f"{safe_name(model_name)}__{profile}.json",
                    seed=args.seed,
                )
            notes_by_model_profile[(model_name, profile)] = notes
            (notes_dir / f"{safe_name(model_name)}__{profile}.json").write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
            q = score_notes_quality(notes)
            q.update({"model": model_name, "teacher_profile": profile})
            notes_quality_rows.append(q)

    write_csv(out_dir / "notes_quality_summary.csv", notes_quality_rows)

    episode_rows: List[Dict[str, Any]] = []
    episode_log_path = out_dir / "episode_logs.jsonl"
    step_log_path = out_dir / "step_logs.jsonl"

    with step_log_path.open("w", encoding="utf-8") as step_f, episode_log_path.open("w", encoding="utf-8") as ep_f:
        control_conditions = [] if args.skip_controls else [
            "validity_only",
            "local_progress_only",
            "path_progress_only",
            "risk_only",
            "path_plus_risk",
            "precondition_only",
            "path_risk_precondition",
            "risk_constrained",
            "oracle_candidate",
        ]
        for model_name in args.models:
            # Control conditions: no learned notes.
            for condition in control_conditions:
                for map_id in args.maps:
                    for rep in range(args.repeats):
                        print(f"[{model_name} | {condition}] {map_id} rep={rep}", flush=True)
                        ep = run_episode(
                            run_id=run_id,
                            model=model_name,
                            condition=condition,
                            teacher_profile="none",
                            learned_notes=None,
                            map_spec=MAPS[map_id],
                            repeat_index=rep,
                            max_steps=args.max_steps,
                            temperature=args.action_temperature,
                            num_predict=args.num_predict,
                            step_log_f=step_f,
                            max_parse_failures=args.max_parse_failures,
                            action_output_mode=args.action_output_mode,
                            action_seed=episode_action_seed(model_name, condition, "none", map_id, rep),
                        )
                        row = episode_to_row(ep)
                        episode_rows.append(row)
                        ep_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        ep_f.flush()

            # Teaching conditions for each profile.
            for profile in args.teacher_profiles:
                notes = notes_by_model_profile[(model_name, profile)]
                conditions = []
                if not args.skip_teaching_only:
                    conditions.append("teaching_only")
                if not args.skip_teaching_affordance:
                    level_to_condition = {
                        "mask": "teaching_action_mask",
                        "local": "teaching_local_affordance",
                        "path": "teaching_path_value_affordance",
                        "safe_path": "teaching_safe_path_value_affordance",
                        "safety_filtered_path": "teaching_safety_filtered_path_value_affordance",
                    }
                    conditions.extend(level_to_condition[level] for level in args.teaching_affordance_levels)
                for condition in conditions:
                    condition_label = f"{condition}__{profile}"
                    for map_id in args.maps:
                        for rep in range(args.repeats):
                            print(f"[{model_name} | {condition_label}] {map_id} rep={rep}", flush=True)
                            ep = run_episode(
                                run_id=run_id,
                                model=model_name,
                                condition=condition,
                                teacher_profile=profile,
                                learned_notes=notes,
                                map_spec=MAPS[map_id],
                                repeat_index=rep,
                                max_steps=args.max_steps,
                                temperature=args.action_temperature,
                                num_predict=args.num_predict,
                                step_log_f=step_f,
                                max_parse_failures=args.max_parse_failures,
                                action_output_mode=args.action_output_mode,
                                action_seed=episode_action_seed(model_name, condition, profile, map_id, rep),
                            )
                            row = episode_to_row(ep)
                            row["condition"] = condition_label
                            episode_rows.append(row)
                            ep_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            ep_f.flush()

    write_csv(out_dir / "episode_summary.csv", episode_rows)
    condition_summary = aggregate(episode_rows, group_keys=["model", "condition", "teacher_profile"])
    map_summary = aggregate(episode_rows, group_keys=["model", "map_id", "condition", "teacher_profile"])
    family_summary = aggregate(episode_rows, group_keys=["model", "family", "condition", "teacher_profile"])

    write_csv(out_dir / "condition_summary.csv", condition_summary)
    write_csv(out_dir / "map_summary.csv", map_summary)
    write_csv(out_dir / "family_summary.csv", family_summary)

    write_report(out_dir, config, condition_summary, map_summary, notes_quality_rows)

    print("\nRun complete.")
    print(f"Output directory: {out_dir}")
    print(f"Report: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
