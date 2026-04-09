import numpy as np
import matplotlib.pyplot as plt

class MultiUAVEnv:
    def __init__(self, grid_file="park_grid.npz",
                 num_agents=3,
                 base_positions=None,
                 max_steps=1000):
        data = np.load(grid_file)
        self.roi_type = data["roi_type"]        # 0=outside,1=partial,2=inside
        self.cell_size = float(data["cell_size"])
        self.minx = float(data["minx"])
        self.miny = float(data["miny"])
        self.maxx = float(data["maxx"])
        self.maxy = float(data["maxy"])

        self.nx, self.ny = self.roi_type.shape
        self.max_steps = max_steps

        self.num_agents = num_agents

        # 动态状态
        self.covered = None
        self.step_count = 0

        # 位置数组 (每个 UAV 一个格子索引)
        self.ix = np.zeros(self.num_agents, dtype=int)
        self.iy = np.zeros(self.num_agents, dtype=int)

        # 上一步方向 (dx, dy)
        self.last_dir = np.zeros((self.num_agents, 2), dtype=int)

        # 基站
        if base_positions is not None:
            # base_positions: list of (ix, iy)
            assert len(base_positions) == num_agents
            self.base_ix = np.array([p[0] for p in base_positions], dtype=int)
            self.base_iy = np.array([p[1] for p in base_positions], dtype=int)
        else:
            # 简单策略：所有 UAV 都在同一个 inside=2 的格子起飞
            inside_indices = np.argwhere(self.roi_type == 2)
            if len(inside_indices) == 0:
                raise ValueError("ROI 内没有可行格子，检查 roi_type")
            bx, by = inside_indices[0]
            self.base_ix = np.full(self.num_agents, bx, dtype=int)
            self.base_iy = np.full(self.num_agents, by, dtype=int)

    # ------- 坐标转换工具 -------
    def grid_to_world(self, ix, iy):
        x = self.minx + ix * self.cell_size + self.cell_size / 2
        y = self.miny + iy * self.cell_size + self.cell_size / 2
        return x, y

    # ------- 观测 -------
    def _get_obs(self):
        """
        返回 list[obs_i]，每个 obs_i 先简单用:
        [ix_i, iy_i, covered_ratio]
        之后你可以改成局部小地图等更复杂形式。
        """
        covered_roi = np.logical_and(self.roi_type > 0, self.covered).sum()
        total_roi = (self.roi_type > 0).sum()
        covered_ratio = covered_roi / (total_roi + 1e-6)

        obs_list = []
        for i in range(self.num_agents):
            obs = np.array([self.ix[i], self.iy[i], covered_ratio],
                           dtype=np.float32)
            obs_list.append(obs)
        return obs_list

    # ------- 环境交互接口 -------
    def reset(self):
        self.covered = np.zeros_like(self.roi_type, dtype=bool)
        self.step_count = 0

        # 所有 UAV 回到各自基站
        self.ix[:] = self.base_ix
        self.iy[:] = self.base_iy

        # 上一步方向清空
        self.last_dir[:, :] = 0

        return self._get_obs()

    def step(self, actions):
        """
        actions: list / array，长度 = num_agents
          0 = 原地
          1 = 上 (iy+1)
          2 = 下 (iy-1)
          3 = 左 (ix-1)
          4 = 右 (ix+1)

        返回:
          obs_list: list of obs_i
          rewards:  np.array shape (num_agents,)
          done: bool
          info: dict
        """
        assert len(actions) == self.num_agents
        self.step_count += 1

        rewards = np.zeros(self.num_agents, dtype=float)

        turn_penalty = 0.05
        outside_penalty = 0.3
        repeat_penalty = 0.2
        step_penalty = 0.01
        collision_penalty = 0.3

        # ---- 1. 根据动作计算每个 UAV 的方向／新位置，先不更新 covered ----
        new_ix = np.copy(self.ix)
        new_iy = np.copy(self.iy)

        for i in range(self.num_agents):
            a = actions[i]
            dx, dy = 0, 0
            if a == 1:
                dy = 1
            elif a == 2:
                dy = -1
            elif a == 3:
                dx = -1
            elif a == 4:
                dx = 1

            # 拐弯惩罚
            if (dx != 0 or dy != 0):
                last_dx, last_dy = self.last_dir[i]
                if not (last_dx == 0 and last_dy == 0):
                    if (dx, dy) != (last_dx, last_dy):
                        rewards[i] -= turn_penalty

            # 计算新位置
            ix = self.ix[i] + dx
            iy = self.iy[i] + dy
            ix = int(np.clip(ix, 0, self.nx - 1))
            iy = int(np.clip(iy, 0, self.ny - 1))
            new_ix[i] = ix
            new_iy[i] = iy

        # ---- 2. 碰撞检测（多个 UAV 在同一格子） ----
        # 先更新位置
        self.ix[:] = new_ix
        self.iy[:] = new_iy

        positions = list(zip(self.ix.tolist(), self.iy.tolist()))
        # 找出重复位置
        pos_counts = {}
        for idx, pos in enumerate(positions):
            pos_counts.setdefault(pos, []).append(idx)

        for pos, idx_list in pos_counts.items():
            if len(idx_list) >= 2:
                # 一个格子里有多个 UAV，每个罚一点
                for i in idx_list:
                    rewards[i] -= collision_penalty

        # ---- 3. 覆盖奖励 / 惩罚 ----
        for i in range(self.num_agents):
            ix, iy = self.ix[i], self.iy[i]
            cell_type = self.roi_type[ix, iy]

            if cell_type == 0:
                rewards[i] -= outside_penalty
            else:
                if not self.covered[ix, iy]:
                    rewards[i] += 1.0
                    self.covered[ix, iy] = True
                else:
                    rewards[i] -= repeat_penalty

            # 步长惩罚
            rewards[i] -= step_penalty

        # ---- 4. 更新 last_dir ----
        for i in range(self.num_agents):
            a = actions[i]
            dx, dy = 0, 0
            if a == 1:
                dy = 1
            elif a == 2:
                dy = -1
            elif a == 3:
                dx = -1
            elif a == 4:
                dx = 1

            if dx != 0 or dy != 0:
                self.last_dir[i, 0] = dx
                self.last_dir[i, 1] = dy
            # action=0 保持原方向不变

        # ---- 5. 终止条件 ----
        done = False
        total_roi = (self.roi_type > 0).sum()
        covered_roi = np.logical_and(self.roi_type > 0, self.covered).sum()
        if covered_roi == total_roi:
            done = True
        if self.step_count >= self.max_steps:
            done = True

        obs_list = self._get_obs()
        info = {"covered_ratio": covered_roi / (total_roi + 1e-6)}

        return obs_list, rewards, done, info

    # ------- 渲染 -------
    def render(self):
        plt.figure(figsize=(6, 6))
        img = np.zeros((self.nx, self.ny, 3), dtype=float)
        img[self.roi_type == 1] = [1.0, 1.0, 0.0]
        img[self.roi_type == 2] = [0.0, 1.0, 0.0]

        covered_idx = np.where(self.covered)
        img[covered_idx] *= 0.5

        plt.imshow(
            np.transpose(img, (1, 0, 2)),
            origin="lower",
            extent=[self.minx, self.maxx, self.miny, self.maxy]
        )

        # 画多架 UAV
        colors = plt.cm.tab10(np.linspace(0, 1, self.num_agents))
        for i in range(self.num_agents):
            x, y = self.grid_to_world(self.ix[i], self.iy[i])
            plt.scatter([x], [y], c=[colors[i]], s=30, label=f"UAV {i}")

        # 画基站位置
        for i in range(self.num_agents):
            bx, by = self.grid_to_world(self.base_ix[i], self.base_iy[i])
            plt.scatter([bx], [by], c=[colors[i]], s=50, marker="^")

        plt.title(f"Step {self.step_count}")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.axis("equal")
        plt.legend()
        plt.show()


if __name__ == "__main__":
    env = MultiUAVEnv("park_grid.npz", num_agents=3, max_steps=200)
    obs_list = env.reset()
    print("初始观测个数:", len(obs_list))
    print("UAV0 obs:", obs_list[0])

    for t in range(10):
        # 每个 UAV 随机选动作
        actions = np.random.randint(0, 5, size=env.num_agents)
        obs_list, rewards, done, info = env.step(actions)
        print(f"step {t}, actions {actions}, rewards {rewards}, info {info}")
        env.render()
        if done:
            print("Episode finished")
            break
