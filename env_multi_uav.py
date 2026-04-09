import numpy as np

# 8 个动作：在 S 矩阵上的 (dr, dc)
ACTIONS = [
    (0, 1),    # 0: East
    (-1, 1),   # 1: SE
    (-1, 0),   # 2: South
    (-1, -1),  # 3: SW
    (0, -1),   # 4: West
    (1, -1),   # 5: NW
    (1, 0),    # 6: North
    (1, 1),    # 7: NE
]

HEADINGS_DEG = [0, 45, 90, 135, 180, -135, -90, -45]

class MultiUAVCoverageEnv:
    """
    多 UAV 覆盖环境：
    - S: 覆盖状态矩阵
        -1: ROI 外（非任务区，可以飞，不计覆盖）
         0: ROI 内、未覆盖 (Mn)
         1: ROI 内、已覆盖 (Ms)
    - uav_cells: 每架 UAV 当前所在格子 (row, col)
    - uav_heading: 航向索引 0..7
    """
    def __init__(self, S0: np.ndarray, n_uav: int, inside_cells, rng=None):
        self.S0 = S0                      # 初始地图 (Mu=-1, Mn=0)
        self.n_rows, self.n_cols = S0.shape
        self.n_uav = n_uav
        self.inside_cells = inside_cells  # 任务区格子列表（现在起点不用它了）
        self.rng = np.random.RandomState(0) if rng is None else rng
        self.owner = None  # 记录每个格子是被哪架UAV占用的，-1表示没人
        self.in_roi = None
        self.uav_cells = None
        self.uav_heading = None
        self.r_straight_bonus = 0.1  # 沿同方向且覆盖未访问格的累计奖励
        self.straight_streak = np.zeros(self.n_uav, dtype=int) # 🆕🆕🆕🆕🆕

    # ----------🆕新增：转弯惩罚---------------------------------------------
    def _ang_diff_deg(self, a_deg, b_deg):
        """无符号最小角度差 ∈ [0, 180]"""
        d = abs(a_deg - b_deg) % 360
        return d if d <= 180 else 360 - d

    def _move_to_heading_idx(self, di, dj):
        """把移动向量映射回动作/朝向索引；没动返回 None"""
        if di == 0 and dj == 0:
            return None
        for idx, (dr, dc) in enumerate(ACTIONS):
            if dr == di and dc == dj:
                return idx
        return None

        # --------- 一轮 episode 的初始化（t=0）---------
    def reset(self):
        # 复制一份覆盖状态；每个 episode 都从 Mn=0 / Mu=-1 开始
        self.S = self.S0.copy()

        # 2) owner 初始化：所有格子都“无人拥有”
        #    只在 ROI 内（S != -1）的格子才会真正被使用
        self.owner = -np.ones_like(self.S, dtype=int)

        # 每架UAV自己的访问记录：True 表示该UAV已经走过这个格子（只对ROI内有意义）
        self.visited = np.zeros((self.n_uav, self.n_rows, self.n_cols), dtype=bool)

        # 每架UAV是否已经进入过 ROI
        self.in_roi = np.zeros(self.n_uav, dtype=bool)

        # ====== 关键：所有 UAV 从 ROI 外起飞 ======
        # 这里用左下角格子 (0,0) 作为起点（对应左下角格子的中心点）
        start_i, start_j = 0, 0

        self.uav_cells = [(start_i, start_j) for _ in range(self.n_uav)]
        self.uav_heading = [0 for _ in range(self.n_uav)]  # 初始航向先设为 0 (East)

        self.straight_streak = np.zeros(self.n_uav, dtype=int) # 🆕🆕🆕🆕🆕

        # 只有在 ROI 内（S==0）才把起点记为已覆盖
        # 如果 (0,0) 在 ROI 外（S==-1），这一步不会触发
        if self.S[start_i, start_j] == 0:
            self.S[start_i, start_j] = 1

        # 返回观测
        return self._get_obs()

    # ---------------合法位置检查-------------------------------------------------
    def get_legal_actions_local(self, uav_id):
        """
        返回在当前状态下，这个 UAV 能选的“本地合法动作”列表：
        - 不出地图
        - 若已进入 ROI，则不再飞到 ROI 外
        - ROI 内不踏入别人拥有的格子
        - ROI 内不重复走自己访问过的格子
        （注意：这里不处理多UAV之间的 node / path 碰撞，那仍然在 step_joint 里处理）
        """
        i, j = self.uav_cells[uav_id]
        legal = []
        CARDINAL = {0, 2, 4, 6}
        # 1) 最严格的约束：不出界、不出 ROI、不踩别人、不踩自己
        for a, (dr, dc) in enumerate(ACTIONS):
            ni, nj = i + dr, j + dc
            if not (0 <= ni < self.n_rows and 0 <= nj < self.n_cols):
                continue

            # ROI 外
            if self.in_roi[uav_id] and self.S[ni, nj] == -1:
                continue

            # ROI 内：别人占有的格子
            if self.S[ni, nj] != -1:
                owner = self.owner[ni, nj]
                if owner != -1 and owner != uav_id:
                    continue
                # 自己已经访问过的格子（严格不重复）
                if self.visited[uav_id, ni, nj]:
                    continue

            legal.append(a)

        if legal:
            return legal

        # 2) 兜底第一层：允许走到“自己访问过”的格子，但仍然不出界、不踩别人
        for a, (dr, dc) in enumerate(ACTIONS):
            ni, nj = i + dr, j + dc
            if not (0 <= ni < self.n_rows and 0 <= nj < self.n_cols):
                continue
            if self.in_roi[uav_id] and self.S[ni, nj] == -1:
                continue
            if self.S[ni, nj] != -1:
                owner = self.owner[ni, nj]
                if owner != -1 and owner != uav_id:
                    continue
            legal.append(a)

        if legal:
            return legal

        # 3) 再兜底：至少保证不出地图
        for a, (dr, dc) in enumerate(ACTIONS):
            ni, nj = i + dr, j + dc
            if 0 <= ni < self.n_rows and 0 <= nj < self.n_cols:
                legal.append(a)

        if not legal:
            # 理论上不会发生，实在不行就随便给个动作
            legal = [0]

        return legal



    # --------- 单架 UAV 执行一步动作（UAV motion model + 覆盖更新）---------
    def step_one(self, uav_id: int, action_id: int):
        dr, dc = ACTIONS[action_id]
        i, j = self.uav_cells[uav_id]
        ni, nj = i + dr, j + dc

        reward = 0.0

        # 1) 边界检查：不允许走出 S 矩阵（地图外）
        if not (0 <= ni < self.n_rows and 0 <= nj < self.n_cols):
            # 越界：原地不动，给一点惩罚
            ni, nj = i, j
            reward -= 0.1
        # 不再对 S[ni,nj] == -1 做“不能进”的限制

        # 2) 多 UAV 协同约束：不允许走到“已经被其它 UAV 占有”的 ROI 格子
        #    这里只对 ROI 内格子（S != -1）进行 owner 检查
        if self.S[ni, nj] != -1:
            cell_owner = self.owner[ni, nj]
            if cell_owner != -1 and cell_owner != uav_id:
                # 这个格子已经被其他 UAV 覆盖（属于别人的 path）
                # 不允许踏入，原地 + 惩罚
                ni, nj = i, j
                reward -= 0.2

        # 3) 更新位置和航向（这里就是 UAV motion model）
        self.uav_cells[uav_id] = (ni, nj)
        self.uav_heading[uav_id] = action_id

        # 4) 覆盖逻辑：
        #   - ROI 内未覆盖格子：Mn(0) -> Ms(1)，赋 owner，给奖励
        #   - ROI 内已覆盖格子：S==1，如果是自己覆盖过的，可以允许重走/小惩罚（防止绕圈）
        #   - ROI 外格子：S==-1，可以飞，但不计覆盖，可给小负奖励
        if self.S[ni, nj] == 0:
            # 第一次进入任务格子 → 变成已覆盖 + 归属当前 UAV
            self.S[ni, nj] = 1
            self.owner[ni, nj] = uav_id
            reward += 1.0

        elif self.S[ni, nj] == 1:
            # 已覆盖格子：
            #   - 如果是自己曾经覆盖的，就属于“重复走自己的路”，轻微惩罚防止绕圈
            #   - 不会出现走到别人覆盖的格子，因为上面的 owner 检查已经拦截
            if self.owner[ni, nj] == uav_id:
                reward -= 0.05  # 惩罚可以根据需要调
            else:
                # 理论上不会触发：别人的格子在上面已经被拦住了
                reward -= 0.2

        elif self.S[ni, nj] == -1:
            # ROI 外飞行：不计覆盖，可以给很小的惩罚让它尽快进 ROI
            reward -= 0.01

        # 5) 判断任务是否完成：ROI 内已经没有 Mn=0 就是全覆盖
        done = not np.any(self.S == 0)

        return self._get_obs(), reward, done, {}

    # --------- 多 UAV 一起走一步 ---------
    def step_joint(self, actions):
        """
        actions: list[int]，长度 = n_uav，每架 UAV 的动作（同时决策）
        返回:
            obs: 观测
            rewards: list[float]，每架 UAV 的即时奖励
            done: 是否覆盖完成
            info: 预留
        """
        assert len(actions) == self.n_uav

        old_cells = list(self.uav_cells)  # 本步开始时的位置
        prev_headings = list(self.uav_heading)  # 🆕记录每个 UAV 上一步的朝向索引

        cand_cells = []  # 候选下一位置
        rewards = [0.0 for _ in range(self.n_uav)]

        # ---------- 1) 边界检查，得候到选位置 ----------
        for uav_id, act in enumerate(actions):
            dr, dc = ACTIONS[act]
            i, j = old_cells[uav_id]
            ni, nj = i + dr, j + dc

            # 边界：出界则原地不动 + 惩罚
            if not (0 <= ni < self.n_rows and 0 <= nj < self.n_cols):
                ni, nj = i, j
                rewards[uav_id] -= 0.1

            cand_cells.append((ni, nj))

        # =========================================================
        # 只在“与 ROI 有关”的 UAV 之间做碰撞检测
        # 条件：该 UAV 已经进过 ROI（self.in_roi[uav_id] == True）
        #   或者 本步的候选位置在 ROI 内 (S != -1)
        # 这样一开始所有 UAV 都在 ROI 外时，是完全不做碰撞检测的 🆕
        # =========================================================

        # ---------- 2) node collision: 候选位置相同 ----------
        from collections import defaultdict
        pos2ids = defaultdict(list)
        for uav_id, (ni, nj) in enumerate(cand_cells):
            # 🆕 只把“与 ROI 有关”的 UAV 加入碰撞检测
            if self.in_roi[uav_id] or self.S[ni, nj] != -1:
                pos2ids[(ni, nj)].append(uav_id)

        collided_ids = set()
        for pos, ids in pos2ids.items():
            if len(ids) > 1:
                # 多个UAV想去同一格 -> 节点碰撞
                for uav_id in ids:
                    # 还原为原地
                    cand_cells[uav_id] = old_cells[uav_id]
                    rewards[uav_id] -= 0.5  # 碰撞惩罚
                    collided_ids.add(uav_id)



        # ---------- 2) node collision: 候选位置相同 ----------
        from collections import defaultdict
        pos2ids = defaultdict(list)
        for uav_id, (ni, nj) in enumerate(cand_cells):
            pos2ids[(ni, nj)].append(uav_id)

        collided_ids = set()
        for pos, ids in pos2ids.items():
            if len(ids) > 1:
                # 多个UAV想去同一格 -> 节点碰撞
                for uav_id in ids:
                    # 还原为原地
                    cand_cells[uav_id] = old_cells[uav_id]
                    rewards[uav_id] -= 0.5  # 碰撞惩罚
                    collided_ids.add(uav_id)

        # ---------- 3) path intersection: 线段相交 ----------
        def segments_intersect_strict(p1, p2, p3, p4):
            """
            检测两条线段 p1-p2 与 p3-p4 是否“严格相交”，
            不把仅仅端点重合算进去。
            """
            p1 = np.array(p1, dtype=float)
            p2 = np.array(p2, dtype=float)
            p3 = np.array(p3, dtype=float)
            p4 = np.array(p4, dtype=float)

            def orient(a, b, c):
                return np.cross(b - a, c - a)

            o1 = orient(p1, p2, p3)
            o2 = orient(p1, p2, p4)
            o3 = orient(p3, p4, p1)
            o4 = orient(p3, p4, p2)

            # 严格相交：跨立 + 不共享端点
            if o1 * o2 < 0 and o3 * o4 < 0:
                return True
            return False

        # ### 小优化：如果四个点大部分在 ROI 外，就没必要做精细相交检测
        def mostly_outside(p_list, S):
            cnt_out = 0
            for (i, j) in p_list:
                if S[i, j] == -1:
                    cnt_out += 1
            return cnt_out >= 3  # 4 个点里有 3 个以上在 ROI 外

        # 遍历 UAV 对，检查 path intersection
        for u1 in range(self.n_uav):
            for u2 in range(u1 + 1, self.n_uav):
                if u1 in collided_ids or u2 in collided_ids:
                    continue  # 已经在 node collision 里处理过

                A = old_cells[u1]
                B = cand_cells[u1]
                C = old_cells[u2]
                D = cand_cells[u2]

                # 如果两边都原地，没必要检查
                if A == B and C == D:
                    continue

                # ------------------------------------------------------------------
                # 🆕 如果这两个 UAV 都还在 ROI 外，并且下一步也还是在 ROI 外，
                #    就完全跳过 path intersection 检测
                both_outside_now = (
                        (not self.in_roi[u1]) and (self.S[B[0], B[1]] == -1) and
                        (not self.in_roi[u2]) and (self.S[D[0], D[1]] == -1)
                )
                if both_outside_now:
                    continue
                # ------------------------------------------------------------------

                # 大部分点在ROI外，跳过详细检测（加速）
                if mostly_outside([A, B, C, D], self.S):
                    continue

                # node already handled；这里只考虑“线段中间相交”
                if segments_intersect_strict(A, B, C, D):
                    # path intersection 碰撞：两架都原地 + 惩罚
                    cand_cells[u1] = A
                    cand_cells[u2] = C
                    rewards[u1] -= 0.5
                    rewards[u2] -= 0.5
                    collided_ids.add(u1)
                    collided_ids.add(u2)

        # ---------- 4) 根据最终位置，更新 S / owner / visited / 奖励 ----------
        self.uav_cells = list(cand_cells)

        for uav_id, (ni, nj) in enumerate(self.uav_cells):
            i_old, j_old = old_cells[uav_id]

            # ROI 外：S==-1
            if self.S[ni, nj] == -1:
                if self.in_roi[uav_id]:
                    # 🆕 已经进过 ROI 的，不允许再飞出去：回到原位置 + 大惩罚
                    self.uav_cells[uav_id] = (i_old, j_old)
                    rewards[uav_id] -= 0.3
                else:
                    # 还没进 ROI 前，在外面乱飞：给一点小惩罚但允许
                    rewards[uav_id] -= 0.01
                continue  # 不更新 owner / visited

            # ROI 内：
            if not self.in_roi[uav_id]:
                # 第一次进入 ROI，给一个小奖励
                rewards[uav_id] += 10
            self.in_roi[uav_id] = True  # 🆕 记录已经进入过 ROI
            cell_owner = self.owner[ni, nj]

            # 4.1 不允许走到其他UAV已经拥有的格子（路径不交叉）
            if cell_owner != -1 and cell_owner != uav_id:
                self.uav_cells[uav_id] = (i_old, j_old)
                rewards[uav_id] -= 0.5
                continue

            new_cover = False

            # ---- 自己的格子：允许重复走，但惩罚 ----
            if self.visited[uav_id, ni, nj]:
                rewards[uav_id] -= 0.2  # 建议别上来就 -0.5，先温和点
            else:
                self.visited[uav_id, ni, nj] = True
                self.owner[ni, nj] = uav_id
                if self.S[ni, nj] == 0:
                    self.S[ni, nj] = 1
                    rewards[uav_id] += 1.0
                    new_cover = True

            prev_h = prev_headings[uav_id]

            # 以“最终位置”重算位移
            fi, fj = self.uav_cells[uav_id]
            di, dj = fi - i_old, fj - j_old

            moved = (di != 0 or dj != 0)
            new_h = self._move_to_heading_idx(di, dj)  # moved=False -> None

            # -------- 直走累计奖励：只有“直走 + 新覆盖”才累加 --------
            if moved and new_h is not None and new_cover and (new_h == prev_h):
                self.straight_streak[uav_id] += 1
                cap = 4
                streak = min(self.straight_streak[uav_id], cap)
                rewards[uav_id] += self.r_straight_bonus * streak
            else:
                self.straight_streak[uav_id] = 0

            # -------- 步长代价（对角更长）--------
            if moved:
                is_diag = (abs(di) == 1 and abs(dj) == 1)
                rewards[uav_id] -= 0.02 * (np.sqrt(2) if is_diag else 1.0)
            else:
                # 原地（被回退/碰撞/越界导致不动）→ 轻微惩罚即可
                rewards[uav_id] -= 0.1
                self.uav_heading[uav_id] = prev_h
                # 原地就别算转弯了
                continue

            # -------- 转弯惩罚：无意义转弯扣分；但“转弯带来新覆盖”给微小补偿 --------
            ddeg = self._ang_diff_deg(HEADINGS_DEG[prev_h], HEADINGS_DEG[new_h])
            turn_penalty_per90 = 0.10
            rewards[uav_id] -= turn_penalty_per90 * (ddeg / 90.0)

            if new_cover and ddeg > 0:
                rewards[uav_id] += 0.03  # 很小的补偿，避免“为了覆盖的转弯”太亏

            self.uav_heading[uav_id] = new_h

        # ---------- 5) 判断全覆盖 ----------
        done = not np.any(self.S == 0)

        # 任务在本步完成：给每个 UAV 一个终止奖励
        if done:
            for uav_id in range(self.n_uav):
                rewards[uav_id] += 50

        return self._get_obs(), rewards, done, {}

    # --------- 定义观测（state）长什么样（Q-learning 用的 s）---------
    def _get_obs(self):
        """
        这里暂时只返回：
        - 所有 UAV 的离散位置
        - 航向
        - 当前 ROI 覆盖比例

        真实训练时，你会基于这些信息（或者从 S 中抽一个局部 patch）
        去构造 Q-learning 的状态 s。
        """
        covered = np.sum(self.S == 1)
        total_mission = np.sum(self.S != -1)  # 只统计 ROI 内（0/1）的格子
        cov_ratio = covered / total_mission if total_mission > 0 else 1.0

        return {
            "uav_cells": list(self.uav_cells),
            "uav_heading": list(self.uav_heading),
            "coverage_ratio": cov_ratio,
            # 后面你可以在这里加上 'S' 的局部窗口、剩余覆盖率等信息
        }


