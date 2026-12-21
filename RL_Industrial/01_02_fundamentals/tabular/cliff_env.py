"""小型悬崖网格世界（Cliff Walking），用于对比 on-policy 与 off-policy 表格算法。"""
from __future__ import annotations

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTION_NAMES = ("↑", "→", "↓", "←")


class CliffWalkingEnv:
    """4 行 12 列网格。

    - 左下角为起点，右下角为终点
    - 最下面一行、除起终点外的格子是悬崖：踩进去扣 100 分并回到起点
    - 其它每一步扣 1 分；到达终点回合结束，状态用 0 .. rows*cols-1 的整数表示
    """

    def __init__(self, rows: int = 4, cols: int = 12,
                 step_cost: float = -1.0, cliff_penalty: float = -100.0):
        self.rows, self.cols = rows, cols
        self.n_states = rows * cols
        self.n_actions = 4
        self.step_cost = step_cost
        self.cliff_penalty = cliff_penalty
        self.start_state = self._to_state(rows - 1, 0)
        self.goal_state = self._to_state(rows - 1, cols - 1)
        self.cliff_states = frozenset(
            self._to_state(rows - 1, col) for col in range(1, cols - 1)
        )
        self.state = self.start_state

    def _to_state(self, row: int, col: int) -> int:
        return row * self.cols + col

    def _to_coords(self, state: int) -> tuple[int, int]:
        return divmod(state, self.cols)

    def reset(self) -> int:
        self.state = self.start_state
        return self.state

    def step(self, action: int) -> tuple[int, float, bool]:
        if action not in (UP, RIGHT, DOWN, LEFT):
            raise ValueError(f"非法动作: {action}")
        row, col = self._to_coords(self.state)
        if action == UP:
            row -= 1
        elif action == RIGHT:
            col += 1
        elif action == DOWN:
            row += 1
        else:
            col -= 1
        row = min(max(row, 0), self.rows - 1)
        col = min(max(col, 0), self.cols - 1)

        next_state = self._to_state(row, col)
        if next_state in self.cliff_states:
            self.state = self.start_state
            return self.state, self.cliff_penalty, False
        self.state = next_state
        return next_state, self.step_cost, next_state == self.goal_state
