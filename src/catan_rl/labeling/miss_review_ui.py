"""Pygame viewer for Part A of ``miss-review-and-clarity-ceiling``.

Deliberately thin, and deliberately NOT a labeling UI. It draws + dispatches
events; every fact it shows comes from
:mod:`catan_rl.setup_phase.miss_review`, and every verdict it takes goes into
that module's pure :class:`~catan_rl.setup_phase.miss_review.ReviewState`. The
split mirrors ``labeling/ui.py``'s ``LabelingUIState`` / ``LabelingUI`` and
exists for the same reason: the state machine has to be testable headless.

**It never constructs a LabelingSession.** That is the structural guarantee
behind D1 and D7 — the class that appends to ``scenarios.jsonl`` is not
imported here, so there is no write path to the label store for a reviewer to
reach by accident. The board is rebuilt from the row through
``setup_phase.fit.replay_scenario``, which only reads.
"""

from __future__ import annotations

from typing import Any

from catan_rl.labeling.ui import draw_board_backdrop, draw_robber
from catan_rl.setup_phase.fit import replay_scenario
from catan_rl.setup_phase.miss_review import (
    KEY_HINDSIGHT_CONCESSION,
    KEY_SCORER_MISS,
    KEY_UNSURE,
    ReviewBoard,
    ReviewState,
)

_TEXT_COLOR = (235, 235, 235)
_OWNER_COLOR = (60, 200, 255)
_FORMULA_COLOR = (250, 190, 60)
_PANEL_COLOR = (18, 18, 24)
_TAGGED_COLOR = (120, 220, 140)

KEY_BINDINGS: dict[str, str] = {
    "m": KEY_SCORER_MISS,
    "h": KEY_HINDSIGHT_CONCESSION,
    "u": KEY_UNSURE,
}
"""Keyboard → :data:`REVIEW_KEYSTROKES`.

Three keys and no submit: there is nothing to submit, because the sitting
writes no label row. ``u`` is "unsure", NOT the labeling tool's "undo" — this
viewer has no pick to undo, and re-tagging is simply navigating back."""


class MissReviewUI:
    """Pygame renderer + event loop over the derived miss set."""

    def __init__(
        self,
        state: ReviewState,
        screen_size: tuple[int, int] = (1100, 900),
    ) -> None:
        import pygame  # Local import: pygame is an optional dependency.

        pygame.init()
        pygame.display.set_caption("Catan Setup — Clear-Miss Review (READ ONLY)")
        self._pygame = pygame
        self.screen = pygame.display.set_mode(screen_size)
        self.screen_size = screen_size
        self.state = state
        self.font = pygame.font.SysFont(None, 24)
        self.font_small = pygame.font.SysFont(None, 18)
        self.font_large = pygame.font.SysFont(None, 32)
        self._scenario_cache: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Event loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        """Main loop. Returns when the owner quits (``Q`` or the window)."""
        clock = self._pygame.time.Clock()
        running = True
        while running:
            for event in self._pygame.event.get():
                if event.type == self._pygame.QUIT:
                    running = False
                elif event.type == self._pygame.KEYDOWN:
                    running = self.handle_keydown(event)
            self._render()
            self._pygame.display.flip()
            clock.tick(30)
        self._pygame.quit()

    def handle_keydown(self, event: Any) -> bool:
        """Return False to stop the loop. Public so it is testable headless."""
        unicode = getattr(event, "unicode", "").lower()
        if unicode == "q":
            return False
        if event.key == self._pygame.K_RIGHT or unicode == " ":
            self.state.advance(1)
        elif event.key == self._pygame.K_LEFT:
            self.state.advance(-1)
        elif unicode in KEY_BINDINGS:
            self.state.tag(KEY_BINDINGS[unicode])
        return True

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _scenario_for(self, board: ReviewBoard) -> Any:
        cached = self._scenario_cache.get(board.scenario_id)
        if cached is None:
            _gen, cached = replay_scenario(dict(board.row))
            self._scenario_cache[board.scenario_id] = cached
        return cached

    def _render(self) -> None:
        board = self.state.current
        if board is None:
            self.screen.fill(_PANEL_COLOR)
            self._blit(self.font_large, "No boards to review. Q to close.", (40, 40))
            return
        scenario = self._scenario_for(board)
        draw_board_backdrop(self.screen, self.screen_size, scenario, self._pygame)
        self._render_picks(scenario, board)
        draw_robber(self.screen, scenario.game.board)
        self._render_top_bar(board)
        self._render_panel(board)

    def _render_picks(self, scenario: Any, board: ReviewBoard) -> None:
        """The owner's settlement and the formula's top-1, side by side.

        Two markers, two colours, no third thing. The owner already knows which
        vertex he took; what he has never been shown is which one the frozen
        primary wanted instead, and that is the whole content of this sitting.
        """
        pixels = scenario._idx_to_vertex_pixel
        owner = pixels[board.owner_settlement_vertex]
        self._pygame.draw.circle(self.screen, _OWNER_COLOR, (int(owner.x), int(owner.y)), 15, 4)
        formula = pixels[board.formula_top1_vertex]
        self._pygame.draw.circle(
            self.screen, _FORMULA_COLOR, (int(formula.x), int(formula.y)), 21, 4
        )
        (rv1, rv2) = scenario._idx_to_edge_pixel_pair[board.owner_road_edge]
        self._pygame.draw.line(
            self.screen,
            _OWNER_COLOR,
            (int(rv1.x), int(rv1.y)),
            (int(rv2.x), int(rv2.y)),
            5,
        )

    def _render_top_bar(self, board: ReviewBoard) -> None:
        tagged = self.state.keystrokes.get(board.scenario_id)
        text = (
            f"Miss {self.state.index + 1}/{len(self.state.boards)}    "
            f"seed {board.game_seed}  pick {board.draft_position}/4    "
            f"reviewed {self.state.n_reviewed}/{len(self.state.boards)}"
        )
        self._blit(self.font, text, (16, 10))
        if tagged is not None:
            self._blit(self.font, f"tagged: {tagged}", (16, 34), color=_TAGGED_COLOR)

    def _render_panel(self, board: ReviewBoard) -> None:
        lines = [
            (f"YOUR pick: vertex {board.owner_settlement_vertex}", _OWNER_COLOR),
            (
                f"FORMULA top-1: vertex {board.formula_top1_vertex}",
                _FORMULA_COLOR,
            ),
            (
                f"your pick ranked #{board.rank_of_pick}  p={board.owner_pick_probability:.3f}",
                _TEXT_COLOR,
            ),
            ("formula's preferred vertices:", _TEXT_COLOR),
        ]
        lines += [
            (f"   {vertex:>3}   p={prob:.3f}", _FORMULA_COLOR) for vertex, prob in board.top_k
        ]
        lines += [
            ("", _TEXT_COLOR),
            (
                "[M] formula is wrong, I stand by my pick   "
                "[H] I concede on reflection   [U] unsure",
                _TEXT_COLOR,
            ),
            ("[<- ->] navigate    [Q] quit and write the artifact", _TEXT_COLOR),
            (
                "READ ONLY — no label row is written. Prose goes in annotations.jsonl by hand.",
                _TEXT_COLOR,
            ),
        ]
        y = self.screen_size[1] - 22 * len(lines) - 16
        for text, color in lines:
            self._blit(self.font_small, text, (16, y), color=color)
            y += 22

    def _blit(
        self,
        font: Any,
        text: str,
        pos: tuple[int, int],
        *,
        color: tuple[int, int, int] = _TEXT_COLOR,
    ) -> None:
        self.screen.blit(font.render(text, True, color), pos)
