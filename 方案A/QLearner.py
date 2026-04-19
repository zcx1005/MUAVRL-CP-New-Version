# 方案A: 独立Q表 + 全局覆盖率编码
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env_multi_uav import ACTIONS, HEADINGS_DEG


class IndependentQLearner:
    """
    方案A：每架UAV维护独立的Q表，状态编码加入全局覆盖率分桶
    
    状态空间 = patch_states × headings × coverage_buckets
    - patch_states: 3^9 = 19683 (3×3局部patch)
    - headings: 8 (航向)
    - coverage_buckets: 5 (覆盖率分桶: 0-20%, 20-40%, 40-60%, 60-80%, 80-100%)
    
    每架UAV独立学习，不共享Q表，避免相互干扰
    """
    
    def __init__(self,
                 n_uav: int,
                 n_actions: int = 8,
                 alpha: float = 0.1,
                 gamma: float = 0.95,
                 epsilon: float = 0.2,
                 n_coverage_buckets: int = 5,
                 use_heading: bool = True):
        
        self.n_uav = n_uav
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.use_heading = use_heading
        self.n_coverage_buckets = n_coverage_buckets
        
        # 状态空间计算
        self.patch_states = 3 ** 9  # 3×3 patch
        self.n_headings = len(HEADINGS_DEG) if use_heading else 1
        
        # 总状态数 = patch × heading × coverage_bucket
        self.n_states = self.patch_states * self.n_headings * self.n_coverage_buckets
        
        # 每架UAV独立的Q表
        self.Q = [np.zeros((self.n_states, n_actions), dtype=np.float32) 
                  for _ in range(n_uav)]
        
        print(f"[方案A] 独立Q表初始化完成:")
        print(f"  - UAV数量: {n_uav}")
        print(f"  - 状态空间: {self.n_states} (patch={self.patch_states}, heading={self.n_headings}, coverage_buckets={n_coverage_buckets})")
        print(f"  - 每个Q表大小: {self.n_states * n_actions * 4 / 1024 / 1024:.2f} MB")
    
    def encode_patch(self, i: int, j: int, S: np.ndarray) -> int:
        """
        把以 (i,j) 为中心的 3×3 patch 编码成整数 [0, 3^9-1]
        """
        n_rows, n_cols = S.shape
        codes = []
        
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                ni, nj = i + di, j + dj
                if 0 <= ni < n_rows and 0 <= nj < n_cols:
                    v = S[ni, nj]
                else:
                    v = -1  # 出界视为ROI外
                
                # S: -1,0,1 -> code: 0,1,2
                if v == -1:
                    code = 0
                elif v == 0:
                    code = 1
                else:
                    code = 2
                codes.append(code)
        
        # 三进制编码
        idx = 0
        factor = 1
        for c in codes:
            idx += c * factor
            factor *= 3
        return idx
    
    def get_coverage_bucket(self, S: np.ndarray) -> int:
        """
        计算全局覆盖率并分桶
        返回 0~(n_coverage_buckets-1)
        """
        total_mission = np.sum(S != -1)  # ROI内格子总数
        covered = np.sum(S == 1)         # 已覆盖格子数
        
        if total_mission == 0:
            ratio = 1.0
        else:
            ratio = covered / total_mission
        
        # 分桶: [0, 0.2) -> 0, [0.2, 0.4) -> 1, ...
        bucket = int(ratio * self.n_coverage_buckets)
        return min(bucket, self.n_coverage_buckets - 1)
    
    def encode_state(self, i: int, j: int, heading_idx: int, S: np.ndarray) -> int:
        """
        综合编码: patch + heading + coverage_bucket
        
        state = coverage_bucket * (patch_states * n_headings) 
              + heading_idx * patch_states 
              + patch_id
        """
        patch_id = self.encode_patch(i, j, S)
        coverage_bucket = self.get_coverage_bucket(S)
        
        if not self.use_heading:
            heading_idx = 0
        
        state = (coverage_bucket * self.n_headings + heading_idx) * self.patch_states + patch_id
        return state
    
    def select_action(self, uav_id: int, state: int, i: int, j: int,
                      allowed_actions: list, S: np.ndarray) -> int:
        """
        ε-greedy 动作选择，使用该UAV自己的Q表
        探索时优先选择未覆盖格子
        """
        # 探索
        if np.random.rand() < self.epsilon:
            # 优先选择能到达未覆盖格子的动作
            best_uncovered = []
            for a in allowed_actions:
                dr, dc = ACTIONS[a]
                ni, nj = i + dr, j + dc
                if 0 <= ni < S.shape[0] and 0 <= nj < S.shape[1]:
                    if S[ni, nj] == 0:  # 未覆盖
                        best_uncovered.append(a)
            
            if best_uncovered:
                return np.random.choice(best_uncovered)
            return np.random.choice(allowed_actions)
        
        # 利用：从该UAV的Q表中选择最优动作
        q_vals = self.Q[uav_id][state, allowed_actions]
        return allowed_actions[np.argmax(q_vals)]
    
    def update(self, uav_id: int, s: int, a: int, r: float, s_next: int, done: bool):
        """
        Q-learning 更新，只更新该UAV自己的Q表
        """
        q_old = self.Q[uav_id][s, a]
        
        if done:
            target = r
        else:
            target = r + self.gamma * np.max(self.Q[uav_id][s_next])
        
        self.Q[uav_id][s, a] = (1 - self.alpha) * q_old + self.alpha * target
    
    def set_epsilon(self, epsilon: float):
        """设置探索率"""
        self.epsilon = epsilon
