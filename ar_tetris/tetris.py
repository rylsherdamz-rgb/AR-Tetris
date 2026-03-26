from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np


BOARD_W = 10
BOARD_H = 20


TETROMINOES: dict[str, list[np.ndarray]] = {
    "I": [
        np.array([[1, 1, 1, 1]], dtype=np.uint8),
        np.array([[1], [1], [1], [1]], dtype=np.uint8),
    ],
    "O": [
        np.array([[1, 1], [1, 1]], dtype=np.uint8),
    ],
    "T": [
        np.array([[0, 1, 0], [1, 1, 1]], dtype=np.uint8),
        np.array([[1, 0], [1, 1], [1, 0]], dtype=np.uint8),
        np.array([[1, 1, 1], [0, 1, 0]], dtype=np.uint8),
        np.array([[0, 1], [1, 1], [0, 1]], dtype=np.uint8),
    ],
    "S": [
        np.array([[0, 1, 1], [1, 1, 0]], dtype=np.uint8),
        np.array([[1, 0], [1, 1], [0, 1]], dtype=np.uint8),
    ],
    "Z": [
        np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8),
        np.array([[0, 1], [1, 1], [1, 0]], dtype=np.uint8),
    ],
    "J": [
        np.array([[1, 0, 0], [1, 1, 1]], dtype=np.uint8),
        np.array([[1, 1], [1, 0], [1, 0]], dtype=np.uint8),
        np.array([[1, 1, 1], [0, 0, 1]], dtype=np.uint8),
        np.array([[0, 1], [0, 1], [1, 1]], dtype=np.uint8),
    ],
    "L": [
        np.array([[0, 0, 1], [1, 1, 1]], dtype=np.uint8),
        np.array([[1, 0], [1, 0], [1, 1]], dtype=np.uint8),
        np.array([[1, 1, 1], [1, 0, 0]], dtype=np.uint8),
        np.array([[1, 1], [0, 1], [0, 1]], dtype=np.uint8),
    ],
}


COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "I": (255, 255, 0),
    "O": (0, 255, 255),
    "T": (255, 0, 255),
    "S": (0, 255, 0),
    "Z": (0, 0, 255),
    "J": (255, 128, 0),
    "L": (0, 128, 255),
}


@dataclass(frozen=True)
class GameConfig:
    gravity_cells_per_sec: float = 1.0
    soft_drop_multiplier: float = 12.0
    lock_delay_sec: float = 0.35


@dataclass
class ActivePiece:
    kind: str
    rot: int
    x: int
    y: int

    @property
    def shape(self) -> np.ndarray:
        rots = TETROMINOES[self.kind]
        return rots[self.rot % len(rots)]


@dataclass
class GameState:
    board: np.ndarray  # uint8 kind index (0 empty, 1..7 piece)
    score: int
    lines: int
    level: int
    paused: bool
    game_over: bool
    next_kind: str
    active: ActivePiece


KIND_ORDER = ["I", "O", "T", "S", "Z", "J", "L"]
KIND_TO_ID = {k: i + 1 for i, k in enumerate(KIND_ORDER)}
ID_TO_KIND = {i + 1: k for i, k in enumerate(KIND_ORDER)}


def _new_bag(rng: random.Random) -> list[str]:
    bag = KIND_ORDER[:]
    rng.shuffle(bag)
    return bag


class TetrisGame:
    def __init__(self, config: GameConfig, *, seed: int | None = None) -> None:
        self.config = config
        self._rng = random.Random(seed)
        self._bag: list[str] = _new_bag(self._rng)
        self._bag_i = 0
        self._fall_accum = 0.0
        self._lock_accum = 0.0
        self._soft_drop = False
        self.state = self._initial_state()

    def _initial_state(self) -> GameState:
        board = np.zeros((BOARD_H, BOARD_W), dtype=np.uint8)
        active_kind = self._next_kind()
        next_kind = self._next_kind()
        active, over = self._spawn_on(board, active_kind)
        return GameState(
            board=board,
            score=0,
            lines=0,
            level=1,
            paused=False,
            game_over=over,
            next_kind=next_kind,
            active=active,
        )

    def reset(self) -> None:
        self._bag = _new_bag(self._rng)
        self._bag_i = 0
        self._fall_accum = 0.0
        self._lock_accum = 0.0
        self._soft_drop = False
        self.state = self._initial_state()

    def toggle_pause(self) -> None:
        if self.state.game_over:
            return
        self.state.paused = not self.state.paused

    def set_soft_drop(self, enabled: bool) -> None:
        self._soft_drop = enabled

    def _next_kind(self) -> str:
        if self._bag_i >= len(self._bag):
            self._bag = _new_bag(self._rng)
            self._bag_i = 0
        kind = self._bag[self._bag_i]
        self._bag_i += 1
        return kind

    def _spawn_on(self, board: np.ndarray, kind: str) -> tuple[ActivePiece, bool]:
        shape = TETROMINOES[kind][0]
        x = (BOARD_W - shape.shape[1]) // 2
        y = 0
        piece = ActivePiece(kind=kind, rot=0, x=x, y=y)
        return piece, (not self._fits_on(board, piece))

    def _fits_on(self, board: np.ndarray, piece: ActivePiece) -> bool:
        shape = piece.shape
        for r in range(shape.shape[0]):
            for c in range(shape.shape[1]):
                if shape[r, c] == 0:
                    continue
                x = piece.x + c
                y = piece.y + r
                if x < 0 or x >= BOARD_W or y < 0 or y >= BOARD_H:
                    return False
                if board[y, x] != 0:
                    return False
        return True

    def try_move(self, *, dx: int) -> bool:
        if self.state.game_over:
            return False
        moved = ActivePiece(
            kind=self.state.active.kind,
            rot=self.state.active.rot,
            x=self.state.active.x + dx,
            y=self.state.active.y,
        )
        if self._fits_on(self.state.board, moved):
            self.state.active = moved
            self._lock_accum = 0.0
            return True
        return False

    def try_rotate(self) -> bool:
        if self.state.game_over:
            return False
        candidate = ActivePiece(
            kind=self.state.active.kind,
            rot=self.state.active.rot + 1,
            x=self.state.active.x,
            y=self.state.active.y,
        )
        kicks = [0, -1, 1, -2, 2]
        for k in kicks:
            kicked = ActivePiece(
                kind=candidate.kind,
                rot=candidate.rot,
                x=candidate.x + k,
                y=candidate.y,
            )
            if self._fits_on(self.state.board, kicked):
                self.state.active = kicked
                self._lock_accum = 0.0
                return True
        return False

    def ghost_piece(self) -> ActivePiece:
        """Projected landing position for the active piece (no side effects)."""
        ghost = self.state.active
        while True:
            candidate = ActivePiece(
                kind=ghost.kind,
                rot=ghost.rot,
                x=ghost.x,
                y=ghost.y + 1,
            )
            if not self._fits_on(self.state.board, candidate):
                return ghost
            ghost = candidate

    def _place_active(self) -> None:
        piece = self.state.active
        shape = piece.shape
        pid = KIND_TO_ID[piece.kind]
        for r in range(shape.shape[0]):
            for c in range(shape.shape[1]):
                if shape[r, c] == 0:
                    continue
                self.state.board[piece.y + r, piece.x + c] = pid

    def _clear_lines(self) -> int:
        full = np.all(self.state.board != 0, axis=1)
        cleared = int(np.sum(full))
        if cleared == 0:
            return 0
        remaining = self.state.board[~full]
        new_rows = np.zeros((cleared, BOARD_W), dtype=np.uint8)
        self.state.board = np.vstack([new_rows, remaining])
        return cleared

    def _score_lines(self, cleared: int) -> None:
        if cleared <= 0:
            return
        base = {1: 100, 2: 300, 3: 500, 4: 800}[cleared]
        self.state.score += base * self.state.level
        self.state.lines += cleared
        self.state.level = 1 + self.state.lines // 10

    def _step_down(self) -> bool:
        candidate = ActivePiece(
            kind=self.state.active.kind,
            rot=self.state.active.rot,
            x=self.state.active.x,
            y=self.state.active.y + 1,
        )
        if self._fits_on(self.state.board, candidate):
            self.state.active = candidate
            return True
        return False

    def hard_drop(self) -> None:
        if self.state.game_over:
            return
        dropped = 0
        while self._step_down():
            dropped += 1
        self.state.score += 2 * dropped
        self._lock_accum = self.config.lock_delay_sec
        self._lock_if_needed()

    def _lock_if_needed(self) -> None:
        if self._lock_accum < self.config.lock_delay_sec:
            return
        self._place_active()
        cleared = self._clear_lines()
        self._score_lines(cleared)

        kind = self.state.next_kind
        self.state.next_kind = self._next_kind()
        piece, over = self._spawn_on(self.state.board, kind)
        self.state.active = piece
        if over:
            self.state.game_over = True

        self._fall_accum = 0.0
        self._lock_accum = 0.0

    def update(self, dt: float) -> None:
        if self.state.game_over:
            return
        gravity = self.config.gravity_cells_per_sec * (1.0 + 0.08 * (self.state.level - 1))
        if self._soft_drop:
            gravity *= self.config.soft_drop_multiplier

        self._fall_accum += dt * gravity
        while self._fall_accum >= 1.0:
            self._fall_accum -= 1.0
            if self._step_down():
                self._lock_accum = 0.0
            else:
                break

        # Lock delay bookkeeping when resting on a surface.
        resting_candidate = ActivePiece(
            kind=self.state.active.kind,
            rot=self.state.active.rot,
            x=self.state.active.x,
            y=self.state.active.y + 1,
        )
        if self._fits_on(self.state.board, resting_candidate):
            self._lock_accum = 0.0
            return

        self._lock_accum += dt
        self._lock_if_needed()
