import unittest

import numpy as np

from ar_tetris.tetris import BOARD_H, BOARD_W, GameConfig, TetrisGame


class TestTetrisEngine(unittest.TestCase):
    def test_board_shape(self) -> None:
        game = TetrisGame(GameConfig(), seed=123)
        self.assertEqual(game.state.board.shape, (BOARD_H, BOARD_W))

    def test_spawn_not_game_over_on_empty_board(self) -> None:
        game = TetrisGame(GameConfig(), seed=1)
        self.assertFalse(game.state.game_over)
        self.assertIsNotNone(game.state.active)

    def test_move_left_right_bounds(self) -> None:
        game = TetrisGame(GameConfig(), seed=2)
        for _ in range(40):
            game.try_move(dx=-1)
        x_left = game.state.active.x
        for _ in range(80):
            game.try_move(dx=1)
        x_right = game.state.active.x
        self.assertLessEqual(x_left, x_right)

    def test_clear_line_scoring_increases_score(self) -> None:
        game = TetrisGame(GameConfig(), seed=3)
        score_before = game.state.score
        game._score_lines(2)
        self.assertEqual(game.state.score, score_before + 300)

    def test_lines_cleared_removes_full_rows(self) -> None:
        game = TetrisGame(GameConfig(), seed=4)
        game.state.board[-1, :] = 1
        game.state.board[-2, :] = 1
        cleared = game._clear_lines()
        self.assertEqual(cleared, 2)
        self.assertTrue(np.all(game.state.board[0, :] == 0))

    def test_level_increases_every_10_lines(self) -> None:
        game = TetrisGame(GameConfig(), seed=5)
        game.state.lines = 9
        game._score_lines(1)
        self.assertEqual(game.state.level, 2)


if __name__ == "__main__":
    unittest.main()
