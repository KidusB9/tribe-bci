"""The speller's state machine, separate from any decoder or screen.

:class:`SpellerSession` takes one decoded direction at a time and returns
what happened. It also keeps track of which choices the person kept, so the
decoder can learn from them: a choice counts as *confirmed* once the person
makes another choice that does not reverse it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .board import BACK, DIRECTIONS, Board, Node


@dataclass
class Selection:
    direction: int
    trials: list = field(default_factory=list)   # whatever ids the caller passed
    undoes: Optional["Selection"] = None          # the selection this one reverses
    node_before: Optional[Node] = None


@dataclass
class Event:
    kind: str                     # "moved", "spoke", "back", "undid", "nothing"
    phrase: Optional[str] = None
    confirmed: list = field(default_factory=list)   # (trials, direction) now confirmed


class SpellerSession:
    def __init__(self, board: Board):
        self.board = board
        self.node = board.root
        self.spoken: list[str] = []
        self._history: list[Selection] = []       # selections not yet confirmed or reversed
        self._spoken_by: list[Selection] = []      # selection that produced each spoken phrase

    # ------------------------------------------------------------ screen
    def options(self) -> dict[str, str]:
        """Label shown for each direction on the current screen."""
        out = {}
        for i, child in enumerate(self.node.children):
            out[DIRECTIONS[i]] = child.label + ("" if child.is_phrase else " >")
        out[DIRECTIONS[BACK]] = "Back" if self.node is not self.board.root else "Undo last phrase"
        return out

    # ------------------------------------------------------------ input
    def select(self, direction: int, trials=()) -> Event:
        sel = Selection(direction, list(trials), node_before=self.node)
        # The previous choice counts as kept unless this one reverses it:
        # "back" right after entering a menu or speaking a phrase, or going
        # straight back into the menu that "back" just left.
        reverses = None
        if self._history:
            prev = self._history[-1]
            if direction == BACK and prev.direction != BACK:
                reverses = prev
            elif (prev.direction == BACK and direction < len(self.node.children)
                  and self.node.children[direction] is prev.node_before):
                reverses = prev
        confirmed = [(s.trials, s.direction) for s in self._history if s is not reverses]
        self._history = []
        sel.undoes = reverses

        if direction == BACK:
            if self.node is self.board.root:
                if self.spoken:
                    phrase = self.spoken.pop()
                    self._spoken_by.pop()
                    return self._done(Event("undid", phrase, confirmed), sel, keep=False)
                return self._done(Event("nothing", None, confirmed), sel, keep=False)
            self.node = self.node.parent
            return self._done(Event("back", None, confirmed), sel, keep=True)
        if direction >= len(self.node.children):
            return self._done(Event("nothing", None, confirmed), sel, keep=False)
        child = self.node.children[direction]
        if child.is_phrase:
            self.spoken.append(child.label)
            self._spoken_by.append(sel)
            self.node = self.board.root
            return self._done(Event("spoke", child.label, confirmed), sel, keep=True)
        self.node = child
        return self._done(Event("moved", None, confirmed), sel, keep=True)

    def _done(self, ev: Event, sel: Selection, keep: bool) -> Event:
        if keep:
            self._history.append(sel)
        return ev

    # ------------------------------------------------------------ for simulation
    def next_direction_toward(self, target: Node, undo_first: bool = False) -> int:
        """The direction a person who wants ``target`` said would attempt next.

        ``undo_first``: a wrong phrase was just spoken, so they undo it first.
        """
        if undo_first and self.node is self.board.root and self.spoken:
            return BACK
        path = []
        n = target
        while n is not None:
            path.append(n)
            n = n.parent
        if self.node not in path:
            return BACK
        child = path[path.index(self.node) - 1]
        return self.node.children.index(child)
