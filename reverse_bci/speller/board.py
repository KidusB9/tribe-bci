"""The phrase board.

A board is a tree. Every screen offers up to three choices, on the up, down
and right directions; left is always "back" (or, on the first screen, "undo
the last phrase"). A leaf is a phrase that the speller says out loud. Keeping
left as the one way back means a person never has to learn a different
gesture to fix a mistake.

A caregiver can write their own board as JSON::

    {"Yes": null, "No": null,
     "More": {"I need": {"Water": null, "Bathroom": null, "Help": null}}}

``null`` marks a phrase; an object is a sub-menu. Keys are taken in order
for up, down and right.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# Label order of Nieto et al. (2022): arriba, abajo, derecha, izquierda.
DIRECTIONS = ("up", "down", "right", "left")
BACK = 3  # left

DEFAULT_BOARD = {
    "Yes": None,
    "No": None,
    "More": {
        "I need": {"Water": None, "The bathroom": None, "Help, please call the nurse": None},
        "I feel": {"I am in pain": None, "I am tired": None, "I am fine": None},
        "Other": {"Please call my family": None, "Thank you": None,
                     "Please change my position": None},
    },
}


@dataclass
class Node:
    label: str
    children: list["Node"] = field(default_factory=list)
    parent: Optional["Node"] = None

    @property
    def is_phrase(self) -> bool:
        return not self.children


class Board:
    def __init__(self, tree: dict, title: str = "Start"):
        self.root = self._build(title, tree, None)

    @classmethod
    def from_json(cls, path) -> "Board":
        return cls(json.loads(Path(path).read_text()))

    def _build(self, label, tree, parent) -> Node:
        node = Node(label, parent=parent)
        if tree is None:
            return node
        if not isinstance(tree, dict) or not 1 <= len(tree) <= 3:
            raise ValueError(f"'{label}' must have between 1 and 3 choices")
        node.children = [self._build(k, v, node) for k, v in tree.items()]
        return node

    def phrases(self) -> list[Node]:
        out, stack = [], [self.root]
        while stack:
            n = stack.pop()
            if n.is_phrase and n is not self.root:
                out.append(n)
            stack.extend(reversed(n.children))
        return out

    def find(self, label: str) -> Node:
        for p in self.phrases():
            if p.label == label:
                return p
        raise KeyError(label)


def default_board() -> Board:
    return Board(DEFAULT_BOARD)
