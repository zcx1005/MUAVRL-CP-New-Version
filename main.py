# main.py
import json
import os
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

from map_builder import build_map_from_poly
from env_multi_uav import MultiUAVCoverageEnv, ACTIONS
from QLearner import QLearner
from eval import evaluate_episode

# ===== 基本参数 =====
POLY_FILE = "park.poly"
CELL_SIZE = 50.0
N_UAV = 3

# 物理参数（先给一组可用的，后面你可以按论文改）
M_MASS = 1.5        # kg, UAV 质量
K_ROTOR = 0.02       # rotor characteristic coefficient
I_INERTIA = 0.02    # kg·m^2，转动惯量
OMEGA = 1.0         # rad/s，转弯角速度

NUM_EPISODES = 2000      # 训练轮数
MAX_STEPS_PER_EP = 1500 # 每个 episode 的最大步数，防止死循环


def plot_best_paths(polygon_rot, rows_list, cols_list, best_paths, cell_size, save_path=None, show=True):
    fig, ax = plt.subplots(figsize=(8, 6))

    # 1) 背景网格（按 cell_size 划）
    minx = cols_list[0]
    maxx = cols_list[-1] + cell_size
    miny = rows_list[0]
    maxy = rows_list[-1] + cell_size

    # 竖线
    for x in cols_list:
        ax.axvline(x, linestyle="--", linewidth=0.3, color="gray")
    ax.axvline(maxx, linestyle="--", linewidth=0.3, color="gray")

    # 横线
    for y in rows_list:
        ax.axhline(y, linestyle="--", linewidth=0.3, color="gray")
    ax.axhline(maxy, linestyle="--", linewidth=0.3, color="gray")

    # 2) 画 ROI 边界
    x_poly, y_poly = polygon_rot.exterior.xy
    ax.plot(x_poly, y_poly, "k-", linewidth=1.5, label="ROI")

    # 3) 每条 path
    colors = ["r", "g", "b", "m", "c", "y"]
    for uav_id, path in enumerate(best_paths):
        if not path:
            continue

        xs, ys = [], []
        for (i, j) in path:
            x = cols_list[j] + cell_size / 2.0
            y = rows_list[i] + cell_size / 2.0
            xs.append(x)
            ys.append(y)

        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=1.0,
            markersize=3,
            color=colors[uav_id % len(colors)],
            label=f"UAV {uav_id}",
        )

        # 2) 终点（最后位置）
        end_i, end_j = path[-1]
        end_x = cols_list[end_j] + cell_size / 2.0
        end_y = rows_list[end_i] + cell_size / 2.0

        ax.scatter(
            end_x, end_y,
            s=120,
            marker="X",
            color=colors[uav_id % len(colors)],
            zorder=5
        )
        ax.text(
            end_x + cell_size * 0.1,
            end_y + cell_size * 0.1,
            f"End{uav_id}",
            color=colors[uav_id % len(colors)],
            fontsize=10,
            weight="bold"
        )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Best multi-UAV coverage paths with grid")
    ax.legend()
    ax.grid(False)  # 关掉 matplotlib 自己的格子，只保留我们画的

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


def compute_uav_stats(best_paths, S0, cell_size):
    """
    计算：
    - roi_total_cells
    - 每个 UAV：覆盖ROI格子数、覆盖占比(占ROI总格子)
    - 每个 UAV：总路径长度、冗余长度、冗余占比(冗余/总长)

    说明：
    - 覆盖格子只统计 S0==0 的 ROI 内格子
    - “冗余路径长度”定义：走到“已访问过的 ROI 格子”这一段的长度（段长=cell_size）
      （如果你想把走到 ROI 外也算冗余，我也给你扩展方式，见文末）
    """
    n_uav = len(best_paths)
    roi_total_cells = int((S0 == 0).sum())

    # 覆盖统计
    cover_cells_each = [0] * n_uav
    cover_ratio_each = [0.0] * n_uav

    # 路径长度/冗余长度
    path_len_each = [0.0] * n_uav
    redundant_len_each = [0.0] * n_uav
    redundant_pct_each = [0.0] * n_uav

    for u in range(n_uav):
        path = best_paths[u]
        if path is None or len(path) < 2:
            continue

        visited_roi = set()  # 该 UAV 已覆盖过的 ROI 格子

        # 起点如果在 ROI 内，也算覆盖一次
        i0, j0 = path[0]
        if 0 <= i0 < S0.shape[0] and 0 <= j0 < S0.shape[1] and S0[i0, j0] == 0:
            visited_roi.add((i0, j0))

        # 逐段累加长度（你的路径是格子序列，每步移动相邻格，段长=cell_size）
        for t in range(1, len(path)):
            i, j = path[t]

            # 总路径长度（每步一步，按 cell_size 计）
            path_len_each[u] += cell_size

            # 只对 ROI 内格子做“覆盖&冗余”统计
            if 0 <= i < S0.shape[0] and 0 <= j < S0.shape[1] and S0[i, j] == 0:
                if (i, j) in visited_roi:
                    redundant_len_each[u] += cell_size
                else:
                    visited_roi.add((i, j))

        cover_cells_each[u] = len(visited_roi)
        cover_ratio_each[u] = (cover_cells_each[u] / roi_total_cells) if roi_total_cells > 0 else 0.0
        redundant_pct_each[u] = (redundant_len_each[u] / path_len_each[u] * 100.0) if path_len_each[u] > 1e-12 else 0.0

    stats = {
        "roi_total_cells": roi_total_cells,
        "cover_cells_each": cover_cells_each,
        "cover_ratio_each": cover_ratio_each,
        "path_len_each": path_len_each,
        "redundant_len_each": redundant_len_each,
        "redundant_pct_each": redundant_pct_each,
    }
    return stats

def save_best_result(out_dir, best_score, best_info, best_paths, best_steps,
                     rows_list, cols_list, cell_size, S0,
                     polygon_rot=None, save_plot_func=None):
    os.makedirs(out_dir, exist_ok=True)

    # ✅ 统计你要的 per-UAV 指标
    stats = compute_uav_stats(best_paths, S0, cell_size)

    payload = {
        "best_score": list(best_score) if isinstance(best_score, tuple) else best_score,
        "best_steps": int(best_steps),
        "dist_total": float(best_info.get("dist_total", 0.0)),
        "turn_total": float(best_info.get("turn_total", 0.0)),
        "E_total": float(best_info.get("E_total", 0.0)),
        "imbalance": float(best_info.get("imbalance", 0.0)),
        "dist_each": [float(x) for x in best_info.get("dist_each", [])],
        "turn_each": [float(x) for x in best_info.get("turn_each", [])],
        "T_each": [float(x) for x in best_info.get("T_each", [])],
        "E_each": [float(x) for x in best_info.get("E_each", [])],
        "n_uav": int(len(best_paths)),

        # ✅ 新增：workload相关指标
        "roi_total_cells": stats["roi_total_cells"],
        "cover_cells_each": stats["cover_cells_each"],
        "cover_ratio_each": stats["cover_ratio_each"],
        "path_len_each": stats["path_len_each"],
        "redundant_len_each": stats["redundant_len_each"],
        "redundant_pct_each": stats["redundant_pct_each"],
    }

    with open(os.path.join(out_dir, "best_result.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # --- CSV：轨迹 ---
    csv_path = os.path.join(out_dir, "best_paths.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("uav_id,step,i,j,x,y\n")
        for uav_id, path in enumerate(best_paths):
            for step, (i, j) in enumerate(path):
                x = cols_list[j] + cell_size / 2.0
                y = rows_list[i] + cell_size / 2.0
                f.write(f"{uav_id},{step},{i},{j},{x:.6f},{y:.6f}\n")

    # --- PNG ---
    if save_plot_func is not None and polygon_rot is not None:
        fig_path = os.path.join(out_dir, "best_paths.png")
        save_plot_func(polygon_rot, rows_list, cols_list, best_paths, cell_size,
                       save_path=fig_path, show=False)

    return stats  # ✅ 让 main() 能拿到 stats 打印


def main():
    # 1) 通过 map_builder 从 .poly 生成 S0 地图等信息
    S0, rows_list, cols_list, inside_cells, out_pos, polygon_rot = \
        build_map_from_poly(POLY_FILE, CELL_SIZE)

    print("S0 形状:", S0.shape)
    print("任务格子数量 (S0 == 0):", (S0 == 0).sum())
    print("任务区外格子数量 (S0 == -1):", (S0 == -1).sum())

    # 2) 初始化环境
    env = MultiUAVCoverageEnv(S0=S0, n_uav=N_UAV, inside_cells=inside_cells)

    # 简单检查一下起点 (0,0) 是否在 ROI 外
    if S0[0, 0] != -1:
        print("⚠ 警告：S0[0,0] 不是 ROI 外(-1)，起点可能不在场外，你可以检查 S0 或改 env.reset 里的起点。")

    # 3) 初始化 QLearner（单层 Q-learning，共享 Q 表）
    n_actions = len(ACTIONS)
    q_learner = QLearner(
        n_actions=n_actions,
        alpha=0.1,
        gamma=0.95,
        epsilon=0.2,
        use_heading=True,  # 🆕🆕🆕🆕🆕
    )

    # 🆕🆕🆕🆕🆕===== 在训练循环外先定义衰减参数 =====
    eps_start = 0.30  # 初始探索率
    eps_end = 0.02  # 最小探索率
    eps_decay = 0.995  # 每个 episode 乘一次（越接近1衰减越慢）

    best_Ftc = None
    best_score = None
    best_paths = None
    best_info = None
    best_steps = None

    episode_rewards = []
    episode_Ftc = []

    #  🆕🆕🆕🆕🆕
    episode_valid = []
    episode_total_energy = []  # 新评估里的总能耗
    episode_imbalance = []  # 新评估里的均衡度（越小越好）

    # ===== 训练循环 =====
    for ep in range(NUM_EPISODES):
        # 🆕🆕🆕🆕🆕 epsilon 衰减：放这里（每个 episode 开始）
        q_learner.epsilon = max(eps_end, eps_start * (eps_decay ** ep))

        obs = env.reset()
        done = False

        # 每架 UAV 的路径：List[List[(i,j)]]
        paths = [[] for _ in range(N_UAV)]

        # 把起点也记上
        for uav_id, (i0, j0) in enumerate(env.uav_cells):
            paths[uav_id].append((i0, j0))

        step_count = 0
        total_reward_ep = 0.0

        while (not done) and (step_count < MAX_STEPS_PER_EP):
            # 1) 为每架UAV根据共享Q表选动作
            actions = []
            states = []
            for uav_id in range(N_UAV):
                i, j = env.uav_cells[uav_id]
                heading_idx = env.uav_heading[uav_id]  # use_heading=False 时这个值在编码里会被忽略
                s = q_learner.encode_state(i, j, heading_idx, env.S)
                states.append(s)

                allowed_actions = env.get_legal_actions_local(uav_id)
                a = q_learner.select_action(s, i, j, allowed_actions, env.S)
                actions.append(a)

            # 2) 同时执行这些动作（一步 joint）
            obs, rewards, done, info = env.step_joint(actions)

            # 3) Q 更新：每个UAV各用自己的 reward 和 next_state 更新
            for uav_id in range(N_UAV):
                s = states[uav_id]
                a = actions[uav_id]
                r = rewards[uav_id]
                i2, j2 = env.uav_cells[uav_id]
                heading_idx2 = env.uav_heading[uav_id]
                s_next = q_learner.encode_state(i2, j2, heading_idx2, env.S)

                q_learner.update(s, a, r, s_next, done)

                # --------------不保留回退和原地不动的轨迹----------------------------
                pos = (i2, j2)
                if paths[uav_id][-1] != pos:
                    paths[uav_id].append(pos)

                # paths[uav_id].append((i2, j2))
                total_reward_ep += r

            step_count += 1


        score, info = evaluate_episode(
            paths,
            S0=S0,
            cell_size=CELL_SIZE, omega=OMEGA,
            v=5.0,  # 巡航速度
            P_straight=120.0,  # 真实直飞功率(W)
            P_turn=160.0,  # 真实转弯功率(W)
            imb_mode="cv",
        )
        episode_valid.append(1 if info["valid"] else 0)

        if info["valid"]:
            episode_total_energy.append(info["E_total"])
            episode_imbalance.append(info["imbalance"])
        else:
            episode_total_energy.append(np.nan)
            episode_imbalance.append(np.nan)

        # 记录训练过程
        episode_rewards.append(total_reward_ep)

        if info["valid"]:
            if (best_steps is None) or (step_count < best_steps) or \
                    (step_count == best_steps and score < best_score):
                best_steps = step_count
                best_score = score
                best_paths = paths
                best_info = info

            print(f"[EP {ep:03d}] valid | score={score} | steps={step_count:4d} | imb={info['imbalance']:.4f} | E_total={info['E_total']:.2f}J")
            for u in range(N_UAV):
                print(f"  UAV{u}: dist={info['dist_each'][u]:.2f}m, turn={info['turn_each'][u]:.2f}rad, "
                      f"time={info['T_each'][u]:.2f}s, E={info['E_each'][u]:.2f}J")
        else:
            print(f"[EP {ep:03d}] INVALID ({info['reason']}) | steps={step_count:4d} reward={total_reward_ep:7.2f}")


    print("\n====== 训练结束 ======")
    if best_score is not None:
        print(
            f"最优 score = {best_score} | steps={best_steps} "
            f"(dist_total={best_info['dist_total']:.2f}m, turn_total={best_info['turn_total']:.2f}rad)"
        )
        for u in range(N_UAV):
            print(f"  UAV{u}: dist={best_info['dist_each'][u]:.2f}m, turn={best_info['turn_each'][u]:.2f}rad, "
                  f"time={best_info['T_each'][u]:.2f}s, E={best_info['E_each'][u]:.2f}J")
        plot_best_paths(polygon_rot, rows_list, cols_list, best_paths, CELL_SIZE)

        # 2) 保存到文件夹
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join("runs", f"run_{run_id}")
        stats = save_best_result(
            out_dir=out_dir,
            best_score=best_score,
            best_info=best_info,
            best_paths=best_paths,
            best_steps=best_steps,
            rows_list=rows_list,
            cols_list=cols_list,
            cell_size=CELL_SIZE,
            S0=S0,
            polygon_rot=polygon_rot,
            save_plot_func=plot_best_paths
        )
        print(f"✅ 已保存最优结果到：{out_dir}")

        print("\n====== Best UAV stats ======")
        print(f"ROI total cells = {stats['roi_total_cells']}")
        for u in range(N_UAV):
            print(
                f"UAV{u}: "
                f"path_len={stats['path_len_each'][u]:.2f} m, "
                f"redundant_len={stats['redundant_len_each'][u]:.2f} m "
                f"({stats['redundant_pct_each'][u]:.2f}%), "
                f"cover_cells={stats['cover_cells_each'][u]} "
                f"({stats['cover_ratio_each'][u] * 100:.2f}%)"
            )
    else:
        print("没有得到任何满足约束的轨迹（可能约束太严格或训练轮数太少）")

    # ===== 训练过程曲线 =====
    episodes = np.arange(len(episode_rewards))


    # 结果图
    def moving_avg(x, win=50):
        x = np.asarray(x, dtype=float)
        # 忽略 NaN 的滑动平均
        y = np.full_like(x, np.nan, dtype=float)
        for t in range(len(x)):
            l = max(0, t - win + 1)
            seg = x[l:t + 1]
            seg = seg[~np.isnan(seg)]
            if len(seg) > 0:
                y[t] = seg.mean()
        return y

    win = 50

    # 1) reward（滑动平均更好看）
    plt.figure()
    plt.plot(episodes, episode_rewards, alpha=0.25, label="Reward")
    plt.plot(episodes, moving_avg(episode_rewards, win), label=f"Reward MA({win})")
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.title("Training reward")
    plt.grid(True)
    plt.legend()

    # 2) valid 成功率（滑动平均=近 win 个episode 的成功率）
    plt.figure()
    valid_ma = moving_avg(episode_valid, win)
    plt.plot(episodes, valid_ma, label=f"Valid rate MA({win})")
    plt.ylim(-0.05, 1.05)
    plt.xlabel("Episode")
    plt.ylabel("Valid rate")
    plt.title("Validity / success rate")
    plt.grid(True)
    plt.legend()

    # 3) 你的“总能耗”收敛图：只画 valid 的点，并画 best-so-far
    plt.figure()
    E = np.asarray(episode_total_energy, dtype=float)
    mask = ~np.isnan(E)
    plt.plot(episodes[mask], E[mask], ".", alpha=0.35, label="E_total (valid)")

    E_ma = moving_avg(E, win)
    plt.plot(episodes, E_ma, label=f"E_total MA({win})")

    # best-so-far（只在 valid 上更新）
    best = np.full_like(E, np.nan)
    cur = np.inf
    for t in range(len(E)):
        if not np.isnan(E[t]):
            cur = min(cur, E[t])
        best[t] = cur if cur < np.inf else np.nan
    plt.plot(episodes, best, label="E_total best-so-far")

    plt.xlabel("Episode")
    plt.ylabel("Total energy")
    plt.title("Energy convergence (valid episodes)")
    plt.grid(True)
    plt.legend()

    # 4) 均衡度收敛图（越小越好）
    plt.figure()
    imb = np.asarray(episode_imbalance, dtype=float)
    mask2 = ~np.isnan(imb)
    plt.plot(episodes[mask2], imb[mask2], ".", alpha=0.35, label="Imbalance (valid)")

    imb_ma = moving_avg(imb, win)
    plt.plot(episodes, imb_ma, label=f"Imbalance MA({win})")

    best_imb = np.full_like(imb, np.nan)
    cur = np.inf
    for t in range(len(imb)):
        if not np.isnan(imb[t]):
            cur = min(cur, imb[t])
        best_imb[t] = cur if cur < np.inf else np.nan
    plt.plot(episodes, best_imb, label="Imbalance best-so-far")

    plt.xlabel("Episode")
    plt.ylabel("Imbalance")
    plt.title("Load-balance convergence (valid episodes)")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()
