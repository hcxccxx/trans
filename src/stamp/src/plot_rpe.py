import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d


def load_tum(filename):
    """读取TUM格式文件"""
    data = np.loadtxt(filename)
    return data[:, 0], data[:, 1:4]


def associate_and_interpolate(t_gt, p_gt, t_est):
    """将GT插值到估计值的时间戳上"""
    f = interp1d(t_gt, p_gt, axis=0, fill_value="extrapolate")
    return f(t_est)


def align_trajectories(p_est, p_gt):
    """
    使用完整的 Umeyama 算法将估计轨迹对齐到真值轨迹（带尺度缩放 s）
    找到 s, R, t 使得 || p_gt - (s * R * p_est + t) ||^2 最小
    """
    # 1. 计算均值
    mu_est = np.mean(p_est, axis=0)
    mu_gt = np.mean(p_gt, axis=0)

    # 2. 去中心化
    p_est_centered = p_est - mu_est
    p_gt_centered = p_gt - mu_gt

    n = p_est.shape[0]

    # 3. 计算估计轨迹的方差 (用于计算尺度 s)
    # sigma^2 = (1/n) * sum(||p_est - mu_est||^2)
    var_est = np.sum(np.square(p_est_centered)) / n

    # 4. 计算协方差矩阵 H
    H = p_est_centered.T @ p_gt_centered / n

    # 5. SVD 分解
    U, S, Vt = np.linalg.svd(H)

    # 6. 确定旋转矩阵 R
    # 构造 Umeyama 算法中的中间矩阵 D，处理可能的反射情况
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1

    R = Vt.T @ D @ U.T

    # 7. 计算尺度缩放因子 s
    # s = trace(D * S) / var_est
    # S 是 H 的奇异值
    s = np.trace(np.diag(S) @ D) / var_est

    # 8. 计算平移向量 t
    t = mu_gt - s * (R @ mu_est)

    # 返回变换后的估计轨迹
    return s * (p_est @ R.T) + t



def calculate_relative_errors(p_gt, p_est, distances):
    """计算特定行驶距离下的相对位移误差"""
    diffs = np.diff(p_gt, axis=0)
    step_dists = np.linalg.norm(diffs, axis=1)
    cum_dist = np.concatenate(([0], np.cumsum(step_dists)))

    all_errors = {}
    for d in distances:
        errors = []
        for i in range(len(cum_dist)):
            target_cum_d = cum_dist[i] + d
            if target_cum_d > cum_dist[-1]:
                break
            j = np.searchsorted(cum_dist, target_cum_d)
            if j < len(p_gt):
                # 这里计算的是：在行驶了 d 米后，估计的位移矢量与真值位移矢量的差异
                vec_est = p_est[j] - p_est[i]
                vec_gt = p_gt[j] - p_gt[i]
                err = np.linalg.norm(vec_est - vec_gt)
                errors.append(err)
        all_errors[d] = errors
    return all_errors


# --- 1. 加载数据 ---
t_gt_raw, p_gt_raw = load_tum("D:/jieya/result/result/eee03_truth.txt")
t_lio, p_lio_raw = load_tum("D:/jieya/result/result/eee03_fastlio2.txt")
t_vins, p_vins_raw = load_tum("D:/jieya/result/result/eee03_vins.txt")
t_fused, p_fused_raw = load_tum("D:/jieya/result/result/eee03_fused.txt")

# --- 2. 对齐时间戳并进行空间对齐 (关键修正) ---
# 插值
p_gt_for_lio = associate_and_interpolate(t_gt_raw, p_gt_raw, t_lio)
p_gt_for_vins = associate_and_interpolate(t_gt_raw, p_gt_raw, t_vins)
p_gt_for_fused = associate_and_interpolate(t_gt_raw, p_gt_raw, t_fused)

# 空间对齐：将算法坐标系转换到真值坐标系
p_lio = align_trajectories(p_lio_raw, p_gt_for_lio)
p_vins = align_trajectories(p_vins_raw, p_gt_for_vins)
p_fused = align_trajectories(p_fused_raw, p_gt_for_fused)

# --- 3. 计算误差 ---
dist_bins = [25, 50, 75, 100, 125]  # 去掉了不稳定的120m
lio_errors = calculate_relative_errors(p_gt_for_lio, p_lio, dist_bins)
vins_errors = calculate_relative_errors(p_gt_for_vins, p_vins, dist_bins)
fused_errors = calculate_relative_errors(p_gt_for_fused, p_fused, dist_bins)

# --- 4. 绘图 ---
plt.figure(figsize=(14, 7))
ax = plt.subplot(111)

lio_plot_data = [lio_errors[d] for d in dist_bins]
vins_plot_data = [vins_errors[d] for d in dist_bins]
fused_plot_data = [fused_errors[d] for d in dist_bins]

pos = np.array(range(len(dist_bins))) * 3.0
width = 0.6

# 绘制并列箱线图
bp1 = ax.boxplot(lio_plot_data, positions=pos - width, widths=width,
                 patch_artist=True, boxprops=dict(facecolor="#E6F3FF", color="blue"),
                 medianprops=dict(color="blue"), showfliers=False)

bp2 = ax.boxplot(vins_plot_data, positions=pos, widths=width,
                 patch_artist=True, boxprops=dict(facecolor="#F0F0F0", color="black"),
                 medianprops=dict(color="black"), showfliers=False)

bp3 = ax.boxplot(fused_plot_data, positions=pos + width, widths=width,
                 patch_artist=True, boxprops=dict(facecolor="#FFE6E6", color="red"),
                 medianprops=dict(color="red"), showfliers=False)

# 装饰
ax.set_xticks(pos)
ax.set_xticklabels([f"{d}m" for d in dist_bins])
ax.set_xlabel('Travelled Distance [m]', fontsize=12)
ax.set_ylabel('Relative Translation Error [m]', fontsize=12)
ax.set_title('RPE Boxplot Analysis - nya01 Sequence', fontsize=14, fontweight='bold')
ax.grid(True, axis='y', linestyle='--', alpha=0.5)

ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0]],
          ['Fast-LIO2', 'VINS-Mono', 'Proposed Fused'], loc='upper right')

plt.tight_layout()
plt.show()