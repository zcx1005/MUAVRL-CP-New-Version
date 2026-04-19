# Grid-based方案: 全局导引表 + 独立局部Q表
# 层级强化学习：上层全局导航 + 下层局部执行
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env_multi_uav import ACTIONS, HEADINGS_DEG


class GridGuidedQLearner:
    """
    Grid-based 层级Q学习器
    
    两层决策结构：
    
    1. 全局导引表 Q_global[i, j, a] (所有UAV共享):
       - 基于地图坐标 (i,j)
       - 记录"从(i,j)出发往方向a走，预期能遇到多少未覆盖区域"
       - 本质：学习地图的拓扑导引
       - 协同：UAV-0发现的路径信息直接帮助UAV-1决策
    
    2. 局部执行表 Q_local[uav_id][patch_state, a] (每架UAV独立):
       - 基于3×3局部patch + heading
       - 处理碰撞避免、边界约束等局部细节
       - 独立更新，不受其他UAV干扰
    
    动作选择：两层加权融合
       combined = alpha_g * Q_global[i,j,a] + alpha_l * Q_local[uav][s,a]
    """
    
    def __init__(self,
                 n_uav: int,
                 n_rows: int,
                 n_cols: int,
                 n_actions: int = 8,
                 alpha_global: float = 0.15,
                 alpha_local: float = 0.1,
                 gamma: float = 0.95,
                 epsilon: float = 0.2,
                 use_heading: bool = True,
                 blend_global: float = 0.4,
                 blend_local: float = 0.6):
        
        self.n_uav = n_uav
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.n_actions = n_actions
        self.alpha_global = alpha_global
        self.alpha_local = alpha_local
        self.gamma = gamma
        self.epsilon = epsilon
        self.use_heading = use_heading
        
        # 融合权重
        self.blend_global = blend_global
        self.blend_local = blend_local
        
        # ===== 全局导引表 (所有UAV共享) =====
        # Q_global[i, j, a]: 从坐标(i,j)往方向a走的长期导引价值
        self.Q_global = np.zeros((n_rows, n_cols, n_actions), dtype=np.float32)
        
        # ===== 局部执行表 (每架UAV独立) =====
        self.patch_states = 3 ** 9
        self.n_headings = len(HEADINGS_DEG) if use_heading else 1
        self.local_n_states = self.patch_states * self.n_headings
        
        self.Q_local = [np.zeros((self.local_n_states, n_actions), dtype=np.float32)
                        for _ in range(n_uav)]
        
        # 全局导引表的访问计数（用于学习率衰减）
        self.global_visit_count = np.zeros((n_rows, n_cols, n_actions), dtype=np.int32)
        
        print(f"[Grid-based] 层级Q学习器初始化完成:")
        print(f"  - 全局导引表: {n_rows}×{n_cols}×{n_actions} = {n_rows * n_cols * n_actions} 个值")
        print(f"  - 局部执行表: {n_uav} × {self.local_n_states}×{n_actions}")
        print(f"  - 融合权重: global={blend_global}, local={blend_local}")
    
    # ==================== 状态编码 ====================
    
    def encode_patch(self, i: int, j: int, S: np.ndarray) -> int:
        """3×3 patch 编码"""
        n_rows, n_cols = S.shape
        codes = []
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                ni, nj = i + di, j + dj
                if 0 <= ni < n_rows and 0 <= nj < n_cols:
                    v = S[ni, nj]
                else:
                    v = -1
                if v == -1:
                    code = 0
                elif v == 0:
                    code = 1
                else:
                    code = 2
                codes.append(code)
        idx = 0
        factor = 1
        for c in codes:
            idx += c * factor
            factor *= 3
        return idx
    
    def encode_local_state(self, i: int, j: int, heading_idx: int, S: np.ndarray) -> int:
        """局部执行表的状态编码: patch + heading"""
        patch_id = self.encode_patch(i, j, S)
        if not self.use_heading:
            return patch_id
        return heading_idx * self.patch_states + patch_id
    
    # ==================== 动作选择 ====================
    
    def select_action(self, uav_id: int, i: int, j: int, heading_idx: int,
                      local_state: int, allowed_actions: list, S: np.ndarray) -> int:
        """
        两层融合的动作选择：
        1. 全局导引分数: Q_global[i, j, a]
        2. 局部执行分数: Q_local[uav_id][local_state, a]
        3. 加权融合后选择最优
        """
        # 探索
        if np.random.rand() < self.epsilon:
            # 优先选择能到达未覆盖格子的动作
            best_uncovered = []
            for a in allowed_actions:
                dr, dc = ACTIONS[a]
                ni, nj = i + dr, j + dc
                if 0 <= ni < S.shape[0] and 0 <= nj < S.shape[1]:
                    if S[ni, nj] == 0:
                        best_uncovered.append(a)
            
            if best_uncovered:
                # 在未覆盖动作中，用全局导引表做概率采样（而非纯随机）
                global_scores = self.Q_global[i, j, best_uncovered]
                # softmax 概率
                scores_shifted = global_scores - global_scores.max()
                exp_scores = np.exp(scores_shifted)
                probs = exp_scores / (exp_scores.sum() + 1e-9)
                # 如果全局表还没学到东西，就均匀随机
                if np.allclose(probs, probs[0]):
                    return np.random.choice(best_uncovered)
                return best_uncovered[np.random.choice(len(best_uncovered), p=probs)]
            
            return np.random.choice(allowed_actions)
        
        # 利用：两层融合
        allowed = np.array(allowed_actions)
        
        global_scores = self.Q_global[i, j, allowed]
        local_scores = self.Q_local[uav_id][local_state, allowed]
        
        # 归一化到相同尺度（防止一方数值过大压制另一方）
        g_range = global_scores.max() - global_scores.min()
        l_range = local_scores.max() - local_scores.min()
        
        if g_range > 1e-6:
            global_norm = (global_scores - global_scores.min()) / g_range
        else:
            global_norm = np.zeros_like(global_scores)
        
        if l_range > 1e-6:
            local_norm = (local_scores - local_scores.min()) / l_range
        else:
            local_norm = np.zeros_like(local_scores)
        
        combined = self.blend_global * global_norm + self.blend_local * local_norm
        
        return allowed[np.argmax(combined)]
    
    # ==================== 学习更新 ====================
    
    def update_global(self, i: int, j: int, action: int, reward: float,
                      ni: int, nj: int, done: bool):
        """
        更新全局导引表
        所有UAV的覆盖经验都会更新这张表
        
        关键：全局表的reward主要来自"是否覆盖了新格子"
        """
        self.global_visit_count[i, j, action] += 1
        
        # 自适应学习率：访问越多，学习率越低（稳定收敛）
        count = self.global_visit_count[i, j, action]
        adaptive_alpha = self.alpha_global / (1 + 0.01 * count)
        
        q_old = self.Q_global[i, j, action]
        
        if done:
            target = reward
        else:
            # 下一个位置的最大全局价值
            target = reward + self.gamma * np.max(self.Q_global[ni, nj])
        
        self.Q_global[i, j, action] = (1 - adaptive_alpha) * q_old + adaptive_alpha * target
    
    def update_local(self, uav_id: int, local_state: int, action: int,
                     reward: float, local_state_next: int, done: bool):
        """
        更新局部执行表（只更新该UAV自己的表）
        """
        q_old = self.Q_local[uav_id][local_state, action]
        
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.Q_local[uav_id][local_state_next])
        
        self.Q_local[uav_id][local_state, action] = (1 - self.alpha_local) * q_old + self.alpha_local * target
    
    def update(self, uav_id: int,
               i: int, j: int, action: int,
               local_state: int, local_state_next: int,
               reward_global: float, reward_local: float,
               ni: int, nj: int, done: bool):
        """
        完整的层级更新：
        1. 全局导引表：用覆盖相关的奖励更新（所有UAV共享知识）
        2. 局部执行表：用完整的局部奖励更新（各自独立）
        """
        # 更新全局导引表（共享地图知识）
        self.update_global(i, j, action, reward_global, ni, nj, done)
        
        # 更新局部执行表（独立经验）
        self.update_local(uav_id, local_state, action, reward_local, local_state_next, done)
    
    def set_epsilon(self, epsilon: float):
        self.epsilon = epsilon
    
    def get_global_table_stats(self):
        """返回全局导引表的统计信息"""
        nonzero = np.count_nonzero(self.Q_global)
        total = self.Q_global.size
        return {
            "nonzero_entries": nonzero,
            "total_entries": total,
            "fill_ratio": nonzero / total if total > 0 else 0,
            "mean_value": float(self.Q_global[self.Q_global != 0].mean()) if nonzero > 0 else 0,
            "max_value": float(self.Q_global.max()),
            "min_value": float(self.Q_global[self.Q_global != 0].min()) if nonzero > 0 else 0,
        }
