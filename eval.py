import numpy as np


# ------------------软约束版本-----------------------------
def check_paths_constraints(paths, S0):
    """
    仅检查：不同 UAV 在 ROI 内是否互相重叠；并构建每个 UAV 的首次访问集合。
    不再判定“同一 UAV 自重叠”为非法（你训练是软约束，评估想放宽自重叠）。
    返回:
        ok: bool
        reason: str
        visited_sets: List[set]  # 每个 UAV 在 ROI 内首次访问的格子集合
    """
    roi_cells = set(zip(*np.where(S0 != -1)))

    visited_sets = []
    # 记录“哪个格子最先被哪架 UAV 覆盖”，用于跨UAV冲突检测
    first_owner = {}

    for uav_id, path in enumerate(paths):
        vset = set()
        for (i, j) in path:
            if S0[i, j] == -1:
                continue  # ROI 外不计
            # 自重叠：不判非法，只忽略后续重复（保持集合是“首次访问集”）
            if (i, j) not in vset:
                vset.add((i, j))
                # 跨UAV重叠：若别的UAV已先到过这个格子，则非法
                if (i, j) in first_owner and first_owner[(i, j)] != uav_id:
                    return False, "overlap_between_uavs", visited_sets
                first_owner[(i, j)] = uav_id
        visited_sets.append(vset)

    # 覆盖率检查
    union_roi = set().union(*visited_sets) if visited_sets else set()
    if union_roi != roi_cells:
        return False, "not_full_coverage", visited_sets

    return True, "ok", visited_sets



"""计算cost of path"""
def compute_Fpc_for_one_path(path, cell_size):
    """
    path: List[(i,j)]，该 UAV 的栅格轨迹
    Fpc = ∑ ||p_{k+1} - p_k||_2 * cell_size
    """
    if len(path) < 2:
        return 0.0

    total_dist = 0.0
    for (i1, j1), (i2, j2) in zip(path[:-1], path[1:]):
        di = i2 - i1
        dj = j2 - j1
        # 栅格间隔是 1，但实际物理距离要乘 cell_size
        step_dist = np.sqrt(di*di + dj*dj) * cell_size
        total_dist += step_dist
    return total_dist

def compute_Fpc_all(paths, cell_size):
    return sum(compute_Fpc_for_one_path(p, cell_size) for p in paths)

"""计算cost of path turn"""
def compute_Fsc_for_one_path(path, cell_size=1.0):
    """
    path: List[(i,j)]
    用三点计算转角，累加得到 Fsc。
    这里我们不乘 cell_size，直接用角度（rad）作为转弯代价。
    """
    if len(path) < 3:
        return 0.0

    total_turn = 0.0
    # 用实际物理坐标的话，可以 * cell_size，但会抵消，角度只和方向有关
    for (i0, j0), (i1, j1), (i2, j2) in zip(path[:-2], path[1:-1], path[2:]):
        v1 = np.array([i1 - i0, j1 - j0], dtype=float)
        v2 = np.array([i2 - i1, j2 - j1], dtype=float)

        # 避免停在原地或零向量
        if np.allclose(v1, 0) or np.allclose(v2, 0):
            continue

        # 夹角
        cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        theta = np.arccos(cos_theta)  # [0, pi]

        total_turn += theta  # 直接累加角度（rad）
    return total_turn

def compute_Fsc_all(paths):
    return sum(compute_Fsc_for_one_path(p) for p in paths)

"""计算功率"""
def compute_powers(m, k, I, omega, g=9.81):
    """
    Ps = ((m*g)^(3/2)) / sqrt(4k)
    Pt = Ps + I * omega^2
    """
    Ps = (m * g) ** 1.5 / np.sqrt(4.0 * k)
    Pt = Ps + I * (omega ** 2)
    return Ps, Pt

"""计算功率权重比"""
def compute_weights_from_powers(Ps, Pt):
    """
    w1 + w2 = 1, w1/w2 = Ps/Pt
    => w1 = Ps/(Ps+Pt), w2 = Pt/(Ps+Pt)
    """
    denom = Ps + Pt
    w1 = Ps / denom
    w2 = Pt / denom
    return w1, w2

"""检查全局路径是否出现交叉"""
def segments_intersect_strict(p1, p2, p3, p4):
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

    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    return False


def check_global_path_intersections(paths, S0):
    """
    检查所有 UAV 之间是否存在线段级别的交叉
    这里是否只看 ROI 内，你可以按需要选择：
      - 如果只在 ROI 内严格不交叉，可以加 S0 判断；
      - 如果连 ROI 外也不想交叉，就不管 S0。
    """
    num_uav = len(paths)
    for u1 in range(num_uav):
        for u2 in range(u1 + 1, num_uav):
            path1 = paths[u1]
            path2 = paths[u2]
            for (a1, a2) in zip(path1[:-1], path1[1:]):
                for (b1, b2) in zip(path2[:-1], path2[1:]):
                    # 如果只关心 ROI 内交叉，可以加判断：
                    if S0[a1] == -1 and S0[a2] == -1 and S0[b1] == -1 and S0[b2] == -1:
                        continue
                    if segments_intersect_strict(a1, a2, b1, b2):
                        return False
    return True

#-------------------------新增负载均衡评估---------------------------------------------------
def compute_metrics_each(paths, cell_size):
    """每架 UAV：距离(m)、转角(rad)"""
    dist_each = [compute_Fpc_for_one_path(p, cell_size) for p in paths]  # meters
    turn_each = [compute_Fsc_for_one_path(p) for p in paths]             # rad
    return dist_each, turn_each

def compute_energy_each(paths, cell_size, v, omega, P_straight, P_turn):
    """
    能耗模型：
      T_straight = distance / v
      T_turn     = turn_angle / omega
      E_i = P_straight * T_straight + P_turn * T_turn
    返回每架：E_i, T_i, dist_i, turn_i
    """
    dist_each, turn_each = compute_metrics_each(paths, cell_size)

    E_each, T_each = [], []
    for dist_m, turn_rad in zip(dist_each, turn_each):
        T_straight = dist_m / max(v, 1e-9)
        T_turn = turn_rad / max(omega, 1e-9)
        E = P_straight * T_straight + P_turn * T_turn
        E_each.append(E)
        T_each.append(T_straight + T_turn)

    return E_each, T_each, dist_each, turn_each

def energy_imbalance(E_each, mode="cv"):
    """能耗不均衡度：cv=std/mean；也可用 std 或 maxmin"""
    E = np.array(E_each, dtype=float)
    if mode == "std":
        return float(E.std())
    if mode == "maxmin":
        return float(E.max() - E.min())
    # cv
    mu = float(E.mean())
    return float(E.std() / (mu + 1e-9))




"""评估每个episode"""

def evaluate_episode(paths, S0, cell_size, omega,
                     v=5.0, P_straight=110.0, P_turn=135.0,
                     imb_mode="cv"):
    roi_cells = set(zip(*np.where(S0 != -1)))
    ok, reason, visited_sets = check_paths_constraints(paths, S0)

    union_roi = set().union(*visited_sets) if visited_sets else set()
    coverage_ratio = len(union_roi) / len(roi_cells) if roi_cells else 0.0
    if not ok:
        return None, {"valid": False, "reason": reason, "coverage_ratio": coverage_ratio}
    if union_roi != roi_cells:
        return None, {"valid": False, "reason": "not_full_coverage", "coverage_ratio": coverage_ratio}

    # ===== 你的新目标：按 UAV 能耗 + 均衡 =====
    E_each, T_each, dist_each, turn_each = compute_energy_each(
        paths, cell_size, v=v, omega=omega,
        P_straight=P_straight, P_turn=P_turn
    )

    dist_total = float(np.sum(dist_each))
    turn_total = float(np.sum(turn_each))
    imb = energy_imbalance(E_each, mode=imb_mode)
    E_total = float(np.sum(E_each))

    # score：
    # score = (imb, E_total)
    score = (dist_total, turn_total)  # 先比总距离，再比总转弯
    info = {
        "valid": True,
        "coverage_ratio": coverage_ratio,
        "score": score,

        "E_each": E_each,          # J (W*s)
        "E_total": E_total,

        "T_each": T_each,          # s
        "dist_each": dist_each,    # m
        "turn_each": turn_each,    # rad

        "imbalance": imb,
        "imb_mode": imb_mode,

        "dist_total": dist_total,
        "turn_total": turn_total,

        # 你原来的统计也可以继续留着
        "cover_counts": [len(vs) for vs in visited_sets],
    }
    return score, info
