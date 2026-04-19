# Grid-based方案: 全局导引表 + 独立局部Q表 - 训练主入口
import json
import os
import sys
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from map_builder import build_map_from_poly
from env_multi_uav import MultiUAVCoverageEnv, ACTIONS
from eval import evaluate_episode

from QLearner import GridGuidedQLearner

# ===== 基本参数 =====
POLY_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "park.poly")
CELL_SIZE = 50.0
N_UAV = 3
OMEGA = 1.0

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
    ax.set_title("[Grid-based] Global Navigation + Local Execution")
    ax.legend()
    ax.grid(False)

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_global_heatmap(q_learner, S0, rows_list, cols_list, cell_size,
                        save_path=None, show=True):
    """可视化全局导引表：每个格子的最优方向和价值"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    n_rows, n_cols = S0.shape

    # 1) 最大Q值热力图
    max_q = np.max(q_learner.Q_global, axis=2)
    # 把ROI外的设为NaN
    mask = S0 == -1
    max_q_masked = np.where(mask, np.nan, max_q)

    im = axes[0].imshow(max_q_masked, origin='lower', cmap='YlOrRd', aspect='equal')
    axes[0].set_title("Global Q-table: max Q value per cell")
    plt.colorbar(im, ax=axes[0])

    # 2) 最优方向箭头图
    best_action = np.argmax(q_learner.Q_global, axis=2)
    # 方向向量
    dx_map = np.zeros((n_rows, n_cols))
    dy_map = np.zeros((n_rows, n_cols))
    for i in range(n_rows):
        for j in range(n_cols):
            if S0[i, j] == -1:
                continue
            a = best_action[i, j]
            dr, dc = ACTIONS[a]
            dy_map[i, j] = dr  # row方向
            dx_map[i, j] = dc  # col方向

    Y, X = np.mgrid[0:n_rows, 0:n_cols]
    # 只画ROI内的箭头
    roi_mask = S0 != -1
    axes[1].quiver(X[roi_mask], Y[roi_mask],
                   dx_map[roi_mask], dy_map[roi_mask],
                   max_q[roi_mask], cmap='coolwarm',
                   scale=30, width=0.005)
    axes[1].set_xlim(-0.5, n_cols - 0.5)
    axes[1].set_ylim(-0.5, n_rows - 0.5)
    axes[1].set_aspect('equal')
    axes[1].set_title("Global Q-table: best direction per cell")

    plt.tight_layout()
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

    # 2) 初始化环境
    env = MultiUAVCoverageEnv(S0=S0, n_uav=N_UAV, inside_cells=inside_cells)

    # 3) 初始化Grid-based层级Q学习器
    n_actions = len(ACTIONS)
    q_learner = GridGuidedQLearner(
        n_uav=N_UAV,
        n_rows=S0.shape[0],
        n_cols=S0.shape[1],
        n_actions=n_actions,
        alpha_global=0.15,    # 全局导引表学习率
        alpha_local=0.1,      # 局部执行表学习率
        gamma=0.95,
        epsilon=0.2,
        use_heading=True,
        blend_global=0.4,     # 全局导引权重
        blend_local=0.6,      # 局部执行权重
    )

    # epsilon 衰减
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
        q_learner.set_epsilon(max(eps_end, eps_start * (eps_decay ** ep)))

        obs = env.reset()
        done = False

        paths = [[] for _ in range(N_UAV)]
        for uav_id, (i0, j0) in enumerate(env.uav_cells):
            paths[uav_id].append((i0, j0))

        step_count = 0
        total_reward_ep = 0.0

        while (not done) and (step_count < MAX_STEPS_PER_EP):
            # 1) 每架UAV选动作（两层融合）
            actions = []
            old_positions = []
            local_states = []

            for uav_id in range(N_UAV):
                i, j = env.uav_cells[uav_id]
                heading_idx = env.uav_heading[uav_id]
                local_s = q_learner.encode_local_state(i, j, heading_idx, env.S)
                local_states.append(local_s)
                old_positions.append((i, j))

                allowed_actions = env.get_legal_actions_local(uav_id)
                a = q_learner.select_action(
                    uav_id, i, j, heading_idx, local_s, allowed_actions, env.S
                )
                actions.append(a)

            # 2) 联合执行
            obs, rewards, done, info = env.step_joint(actions)

            # 3) 层级更新
            for uav_id in range(N_UAV):
                i_old, j_old = old_positions[uav_id]
                i_new, j_new = env.uav_cells[uav_id]
                heading_idx_new = env.uav_heading[uav_id]
                local_s_next = q_learner.encode_local_state(
                    i_new, j_new, heading_idx_new, env.S
                )

                # 分离奖励信号：
                # - 全局导引表：只关心覆盖相关的奖励（正向覆盖奖励）
                # - 局部执行表：使用完整的局部奖励（包含碰撞、转弯等）
                r_full = rewards[uav_id]

                # 全局奖励：覆盖新格子=+1.0，其他=0（只学习"哪里有未覆盖区域"）
                r_global = 0.0
                if env.S[i_new, j_new] == 1 and S0[i_new, j_new] == 0:
                    # 这个格子是ROI内的，且现在已覆盖
                    # 判断是否是本步刚覆盖的（通过检查owner）
                    if hasattr(env, 'owner') and env.owner[i_new, j_new] == uav_id:
                        if not env.visited[uav_id, i_new, j_new] or r_full > 0.5:
                            r_global = 1.0

                # 简化：如果总奖励包含覆盖奖励（>0.5），就认为是新覆盖
                if r_full >= 0.8:
                    r_global = 1.0

                q_learner.update(
                    uav_id=uav_id,
                    i=i_old, j=j_old,
                    action=actions[uav_id],
                    local_state=local_states[uav_id],
                    local_state_next=local_s_next,
                    reward_global=r_global,
                    reward_local=r_full,
                    ni=i_new, nj=j_new,
                    done=done
                )

                pos = (i_new, j_new)
                if paths[uav_id][-1] != pos:
                    paths[uav_id].append(pos)
                total_reward_ep += r_full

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

            global_stats = q_learner.get_global_table_stats()
            print(f"[EP {ep:03d}] valid | score={score} | steps={step_count:4d} | "
                  f"imb={info['imbalance']:.4f} | E_total={info['E_total']:.2f}J | "
                  f"global_fill={global_stats['fill_ratio']:.2%}")
        else:
            print(f"[EP {ep:03d}] INVALID ({info['reason']}) | steps={step_count:4d} "
                  f"reward={total_reward_ep:7.2f}")

    # ===== 训练结束 =====
    print("\n====== [Grid-based] 层级Q学习 训练结束 ======")
    global_stats = q_learner.get_global_table_stats()
    print(f"全局导引表: {global_stats['nonzero_entries']}/{global_stats['total_entries']} "
          f"({global_stats['fill_ratio']:.2%} filled)")

    if best_score is not None:
        print(f"最优 score = {best_score} | steps={best_steps}")
        for u in range(N_UAV):
            print(f"  UAV{u}: dist={best_info['dist_each'][u]:.2f}m, "
                  f"turn={best_info['turn_each'][u]:.2f}rad, "
                  f"E={best_info['E_each'][u]:.2f}J")
        plot_best_paths(polygon_rot, rows_list, cols_list, best_paths, CELL_SIZE)

        # 可视化全局导引表
        plot_global_heatmap(q_learner, S0, rows_list, cols_list, CELL_SIZE)

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        out_dir = os.path.join(script_dir, "runs", f"grid_{run_id}")
        stats = save_best_result(
            out_dir=out_dir, best_score=best_score, best_info=best_info,
            best_paths=best_paths, best_steps=best_steps,
            rows_list=rows_list, cols_list=cols_list, cell_size=CELL_SIZE, S0=S0,
            polygon_rot=polygon_rot, save_plot_func=plot_best_paths
        )
        # 保存全局导引表热力图
        heatmap_path = os.path.join(out_dir, "global_heatmap.png")
        plot_global_heatmap(q_learner, S0, rows_list, cols_list, CELL_SIZE,
                            save_path=heatmap_path, show=False)

        print(f"已保存最优结果到：{out_dir}")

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
        print("没有得到任何满足约束的轨迹")


if __name__ == "__main__":
    main()
