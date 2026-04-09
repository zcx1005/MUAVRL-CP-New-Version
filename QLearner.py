import numpy as np
from env_multi_uav import ACTIONS, HEADINGS_DEG


class QLearner:
    def __init__(self,
                 n_actions,
                 alpha=1.0,
                 gamma=0.9,
                 epsilon=0.2,
                 use_heading=True): # 🆕🆕🆕🆕
        """
        用 3x3 patch + (可选) heading 作为状态：
        - 每个格子 S ∈ {-1,0,1} 映射到 {0,1,2}，一共 3^9 种 patch 模式
        - 如果 use_heading=True，再乘以 8 个航向
        """
        self.patch_states = 3 ** 9          # 3x3 patch 的所有组合数
        self.use_heading = use_heading

        if use_heading:
            self.n_states = self.patch_states * len(HEADINGS_DEG)
        else:
            self.n_states = self.patch_states

        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

        # Q 表：所有 UAV 共用一张
        self.Q = np.zeros((self.n_states, n_actions), dtype=np.float32)

    # ---------- 状态编码部分 ----------

    def encode_patch(self, i, j, S: np.ndarray) -> int:
        """
        把以 (i,j) 为中心的 3x3 S patch 编码成一个整数 [0, 3^9-1]
        顺序：按 (di,dj) = (-1,-1) -> ... -> (1,1) 行优先
        出界当成 S=-1 处理
        """
        n_rows, n_cols = S.shape
        codes = []  # 每个格子映射到 {0,1,2}

        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                ni, nj = i + di, j + dj
                if 0 <= ni < n_rows and 0 <= nj < n_cols:
                    v = S[ni, nj]
                else:
                    v = -1  # 出界也视为 ROI 外

                # S: -1,0,1 -> code: 0,1,2
                if v == -1:
                    code = 0
                elif v == 0:
                    code = 1
                else:  # v == 1
                    code = 2
                codes.append(code)

        # 三进制编码： code0 + code1*3 + code2*3^2 + ...
        idx = 0
        factor = 1
        for c in codes:
            idx += c * factor
            factor *= 3
        return idx

    def encode_state(self, i, j, heading_idx, S: np.ndarray) -> int:
        """
        综合 3x3 patch + heading 得到最终的离散 state id
        """
        patch_id = self.encode_patch(i, j, S)
        if not self.use_heading:
            return patch_id
        return heading_idx * self.patch_states + patch_id

    # ---------- 动作选择 & Q 更新 ----------

    def select_action(self, s: int, i: int, j: int,
                      allowed_actions, S: np.ndarray) -> int:
        """
        ε-greedy 选动作，并优先往 S==0(未覆盖) 的格子走
        这里额外带上 i,j ，用于看周围格子。
        """
        # --- 探索 ---
        if np.random.rand() < self.epsilon:
            best_uncovered = []
            for a in allowed_actions:
                dr, dc = ACTIONS[a]
                ni, nj = i + dr, j + dc
                if 0 <= ni < S.shape[0] and 0 <= nj < S.shape[1]:
                    if S[ni, nj] == 0:  # Mn 未搜索
                        best_uncovered.append(a)
            if best_uncovered:
                return np.random.choice(best_uncovered)
            return np.random.choice(allowed_actions)

        # --- 利用：在允许动作中选 Q 最大的 ---
        q_vals = self.Q[s, allowed_actions]
        return allowed_actions[np.argmax(q_vals)]

    def update(self, s, a, r, s_next, done):
        """ 按式(21) 更新 Q 表 """
        q_old = self.Q[s, a]
        if done:
            target = r
        else:
            target = r + self.gamma * np.max(self.Q[s_next])
        self.Q[s, a] = (1 - self.alpha) * q_old + self.alpha * target