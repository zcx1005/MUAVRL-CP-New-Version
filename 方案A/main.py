# 方案A: 独立Q表 + 全局覆盖率编码 - 训练主入口
import json
import os
import sys
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

# 添加父目录到路径，复用原有的 env / eval / map_builder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from map_builder import build_map_from_poly
from env_multi_uav import MultiUAVCoverageEnv, ACTIONS
from eval import evaluate_episode

# 方案A 自己的 QLearner
from QLearner import IndependentQLearner

# ===== 基本参数 =====
POLY_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "park.poly")
CELL_SIZE = 50.0
N_UAV = 3

OMEGA = 1.0          # rad/s

NUM_EPISODES = 2000
MAX_STEPS_PER_EP = 1500


def plot_best_paths(polygon_rot, rows_list, cols_list, best_paths, cell_size, save_path=None, show=True):
    fig, ax = plt.subplots(figsize=(8, 6))
    minx = cols_list[0]
    maxx = cols_list[-1] + cell_size
    miny = rows_list[0]
    maxy = rows_list[-1] + cell_size

    for x in cols_list:
        ax.axvline(x, linestyle="--", linewidth=0.3, color="gray")
    ax.axvline(maxx, linestyle="--", linewidth=0.3, color="gray")
    for y in rows_list:
        ax.axhline(y, linestyle="--", linewidth=0.3, color="gray")
    ax.axhline(maxy, linestyle="--", linewidth=0.3, color="gray")

    x_poly, y_poly = polygon_rot.exterior.xy
    ax.plot(x_poly, y_poly, "k-", linewidth=1.5, label="ROI")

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
        ax.plot(xs, ys, marker="o", linewidth=1.0, markersize=3,
                color=colors[uav_id % len(colors)], label=f"UAV {uav_id}")
        end_i, end_j = path[-1]
        end_x = cols_list[end_j] + cell_size / 2.0
        end_y = rows_list[end_i] + cell_size / 2.0
        ax.scatter(end_x, end_y, s=120, marker="X",
                   color=colors[uav_id % len(colors)], zorder=5)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("[Plan A] Independent Q-tables + Coverage Bucket")
    ax.legend()
    ax.grid(False)

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def compute_uav_stats(best_paths, S0, cell_size):
    n_uav = len(best_paths)
    roi_total_cells = int((S0 == 0).sum())
    cover_cells_each = [0] * n_uav
    cover_ratio_each = [0.0] * n_uav
    path_len_each = [0.0] * n_uav
    redundant_len_each = [0.0] * n_uav
    redundant_pct_each = [0.0] * n_uav

    for u in range(n_uav):
        path = best_paths[u]
        if path is None or len(path) < 2:
            continue
        visited_roi = set()
        i0, j0 = path[0]
        if 0 <= i0 < S0.shape[0] and 0 <= j0 < S0.shape[1] and S0[i0, j0] == 0:
            visited_roi.add((i0, j0))
        for t in range(1, len(path)):
            i, j = path[t]
            path_len_each[u] += cell_size
            if 0 <= i < S0.shape[0] and 0 <= j < S0.shape[1] and S0[i, j] == 0:
                if (i, j) in visited_roi:
                    redundant_len_each[u] += cell_size
                else:
                    visited_roi.add((i, j))
        cover_cells_each[u] = len(visited_roi)
        cover_ratio_each[u] = (cover_cells_each[u] / roi_total_cells) if roi_total_cells > 0 else 0.0
        redundant_pct_each[u] = (redundant_len_each[u] / path_len_each[u] * 100.0) if path_len_each[u] > 1e-12 else 0.0

    return {
        "roi_total_cells": roi_total_cells,
        "cover_cells_each": cover_cells_each,
        "cover_ratio_each": cover_ratio_each,
        "path_len_each": path_len_each,
        "redundant_len_each": redundant_len_each,
        "redundant_pct_each": redundant_pct_each,
    }


def save_best_result(out_dir, best_score, best_info, best_paths, best_steps,
                     rows_list, cols_list, cell_size, S0,
                     polygon_rot=None, save_plot_func=None):
    os.makedirs(out_dir, exist_ok=True)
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
        "roi_total_cells": stats["roi_total_cells"],
        "cover_cells_each": stats["cover_cells_each"],
        "cover_ratio_each": stats["cover_ratio_each"],
        "path_len_each": stats["path_len_each"],
        "redundant_len_each": stats["redundant_len_each"],
        "redundant_pct_each": stats["redundant_pct_each"],
    }

    with open(os.path.join(out_dir, "best_result.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    csv_path = os.path.join(out_dir, "best_paths.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("uav_id,step,i,j,x,y\n")
        for uav_id, path in enumerate(best_paths):
            for step, (i, j) in enumerate(path):
                x = cols_list[j] + cell_size / 2.0
                y = rows_list[i] + cell_size / 2.0
                f.write(f"{uav_id},{step},{i},{j},{x:.6f},{y:.6f}\n")

    if save_plot_func is not None and polygon_rot is not None:
        fig_path = os.path.join(out_dir, "best_paths.png")
        save_plot_func(polygon_rot, rows_list, cols_list, best_paths, cell_size,
                       save_path=fig_path, show=False)

    return stats


def main():
    # 1) 构建地图
    S0, rows_list, cols_list, inside_cells, out_pos, polygon_rot = \
        build_map_from_poly(POLY_FILE, CELL_SIZE)

    print("S0 形状:", S0.shape)
    print("任务格子数量 (S0 == 0):", (S0 == 0).sum())
    print("任务区外格子数量 (S0 == -1):", (S0 == -1).sum())

    # 2) 初始化环境
    env = MultiUAVCoverageEnv(S0=S0, n_uav=N_UAV, inside_cells=inside_cells)

    # 3) 初始化方案A的独立Q学习器
    n_actions = len(ACTIONS)
    q_learner = IndependentQLearner(
        n_uav=N_UAV,
        n_actions=n_actions,
        alpha=0.1,
        gamma=0.95,
        epsilon=0.2,
        n_coverage_buckets=5,
        use_heading=True,
    )

    # epsilon 衰减参数
    eps_start = 0.30
    eps_end = 0.02
    eps_decay = 0.995

    best_score = None
    best_paths = None
    best_info = None
    best_steps = None

    episode_rewards = []
    episode_valid = []
    episode_total_energy = []
    episode_imbalance = []

    # ===== 训练循环 =====
    for ep in range(NUM_EPISODES):
        # epsilon 衰减
        q_learner.set_epsilon(max(eps_end, eps_start * (eps_decay ** ep)))

        obs = env.reset()
        done = False

        paths = [[] for _ in range(N_UAV)]
        for uav_id, (i0, j0) in enumerate(env.uav_cells):
            paths[uav_id].append((i0, j0))

        step_count = 0
        total_reward_ep = 0.0

        while (not done) and (step_count < MAX_STEPS_PER_EP):
            # 1) 每架UAV用自己的Q表选动作
            actions = []
            states = []
            for uav_id in range(N_UAV):
                i, j = env.uav_cells[uav_id]
                heading_idx = env.uav_heading[uav_id]
                s = q_learner.encode_state(i, j, heading_idx, env.S)
                states.append(s)

                allowed_actions = env.get_legal_actions_local(uav_id)
                a = q_learner.select_action(uav_id, s, i, j, allowed_actions, env.S)
                actions.append(a)

            # 2) 联合执行
            obs, rewards, done, info = env.step_joint(actions)

            # 3) 每架UAV用自己的Q表更新
            for uav_id in range(N_UAV):
                s = states[uav_id]
                a = actions[uav_id]
                r = rewards[uav_id]
                i2, j2 = env.uav_cells[uav_id]
                heading_idx2 = env.uav_heading[uav_id]
                s_next = q_learner.encode_state(i2, j2, heading_idx2, env.S)

                q_learner.update(uav_id, s, a, r, s_next, done)

                pos = (i2, j2)
                if paths[uav_id][-1] != pos:
                    paths[uav_id].append(pos)

                total_reward_ep += r

            step_count += 1

        # 评估
        score, info = evaluate_episode(
            paths, S0=S0, cell_size=CELL_SIZE, omega=OMEGA,
            v=5.0, P_straight=120.0, P_turn=160.0, imb_mode="cv",
        )
        episode_valid.append(1 if info["valid"] else 0)

        if info["valid"]:
            episode_total_energy.append(info["E_total"])
            episode_imbalance.append(info["imbalance"])
        else:
            episode_total_energy.append(np.nan)
            episode_imbalance.append(np.nan)

        episode_rewards.append(total_reward_ep)

        if info["valid"]:
            if (best_steps is None) or (step_count < best_steps) or \
                    (step_count == best_steps and score < best_score):
                best_steps = step_count
                best_score = score
                best_paths = paths
                best_info = info

            print(f"[EP {ep:03d}] valid | score={score} | steps={step_count:4d} | "
                  f"imb={info['imbalance']:.4f} | E_total={info['E_total']:.2f}J")
        else:
            print(f"[EP {ep:03d}] INVALID ({info['reason']}) | steps={step_count:4d} "
                  f"reward={total_reward_ep:7.2f}")

    # ===== 训练结束 =====
    print("\n====== [方案A] 训练结束 ======")
    if best_score is not None:
        print(f"最优 score = {best_score} | steps={best_steps}")
        for u in range(N_UAV):
            print(f"  UAV{u}: dist={best_info['dist_each'][u]:.2f}m, "
                  f"turn={best_info['turn_each'][u]:.2f}rad, "
                  f"E={best_info['E_each'][u]:.2f}J")
        plot_best_paths(polygon_rot, rows_list, cols_list, best_paths, CELL_SIZE)

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        out_dir = os.path.join(script_dir, "runs", f"planA_{run_id}")
        stats = save_best_result(
            out_dir=out_dir, best_score=best_score, best_info=best_info,
            best_paths=best_paths, best_steps=best_steps,
            rows_list=rows_list, cols_list=cols_list, cell_size=CELL_SIZE, S0=S0,
            polygon_rot=polygon_rot, save_plot_func=plot_best_paths
        )
        print(f"已保存最优结果到：{out_dir}")
    else:
        print("没有得到任何满足约束的轨迹")


if __name__ == "__main__":
    main()
