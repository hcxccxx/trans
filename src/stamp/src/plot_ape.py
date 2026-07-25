import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

# =============================================================================
# 1. 轨迹对齐与计算函数
# =============================================================================

def read_tum_trajectory(filename):
    """读取TUM格式轨迹: timestamp x y z qx qy qz qw"""
    try:
        data = np.loadtxt(filename)
        return data
    except Exception as e:
        print(f"读取文件 {filename} 出错: {e}")
        return None

def associate_trajectories(gt_data, est_data, max_diff=0.02):
    """根据时间戳关联两个轨迹"""
    gt_timestamps = gt_data[:, 0]
    est_timestamps = est_data[:, 0]
    
    associations = []
    for i, t_est in enumerate(est_timestamps):
        diff = np.abs(gt_timestamps - t_est)
        index = np.argmin(diff)
        if diff[index] < max_diff:
            associations.append((index, i))
            
    gt_matched = gt_data[[idx for idx, _ in associations], 1:4]
    est_matched = est_data[[idx for _, idx in associations], 1:4]
    
    return gt_matched.T, est_matched.T, associations

def umeyama_alignment(model, target, with_scale=True):
    """Umeyama算法计算最小二乘对齐变换"""
    n = model.shape[1]
    mu_m = model.mean(axis=1).reshape(3, 1)
    mu_t = target.mean(axis=1).reshape(3, 1)
    
    model_zerocentered = model - mu_m
    target_zerocentered = target - mu_t
    
    W = (1.0 / n) * (target_zerocentered @ model_zerocentered.T)
    U, D, Vh = np.linalg.svd(W)
    V = Vh.T
    
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(V) < 0:
        S[2, 2] = -1
        
    R = U @ S @ V.T
    
    if with_scale:
        var_model = np.var(model, axis=1).sum()
        s = 1.0 / var_model * np.trace(np.diag(D) @ S)
    else:
        s = 1.0
        
    t = mu_t - s * (R @ mu_m)
    return s, R, t

# =============================================================================
# 2. 绘图美化工具函数
# =============================================================================

def set_axes_equal(ax):
    """确保3D轴比例等间距"""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    middle = lambda lim: np.mean(lim)
    radius = 0.5 * max([abs(l[1] - l[0]) for l in [x_limits, y_limits, z_limits]])
    ax.set_xlim3d([middle(x_limits) - radius, middle(x_limits) + radius])
    ax.set_ylim3d([middle(y_limits) - radius, middle(y_limits) + radius])
    ax.set_zlim3d([middle(z_limits) - radius, middle(z_limits) + radius])

def plot_trajectory_comparison_split(gt_traj, est_aligned_full, est_matched_aligned, errors):
    """
    分窗口显示绘图结果
    """
    rmse = np.sqrt(np.mean(errors**2))
    mean_err = np.mean(errors)
    max_err = np.max(errors)

    # 设置全局字体和负号显示
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False

    # ----------------窗口 1: 3D轨迹对比图----------------
    fig1 = plt.figure("Trajectory 3D View", figsize=(9, 8))
    ax1 = fig1.add_subplot(111, projection='3d')
    
    # 绘制真值轨迹
    ax1.plot(gt_traj[:, 1], gt_traj[:, 2], gt_traj[:, 3], 
             color='#7f8c8d', linestyle='--', linewidth=1.2, label='Ground Truth', alpha=0.7)
    
    # 绘制对齐后的全量轨迹线
    ax1.plot(est_aligned_full[0, :], est_aligned_full[1, :], est_aligned_full[2, :], 
             color='red', linewidth=0.5, alpha=0.3)
    
    # 绘制匹配点的APE热力散点
    norm = Normalize(vmin=0, vmax=max_err)
    cmap = plt.get_cmap('jet')
    sc = ax1.scatter(est_matched_aligned[0, :], est_matched_aligned[1, :], est_matched_aligned[2, :], 
                     c=errors, cmap=cmap, norm=norm, s=5, label='Aligned Estimate (APE color)', edgecolors='none')
    
    # 起终点标记
    # ax1.scatter(est_aligned_full[0, 0], est_aligned_full[1, 0], est_aligned_full[2, 0], 
    #             color='#27ae60', s=100, marker='o', edgecolors='k', label='Start', zorder=10)
    # ax1.scatter(est_aligned_full[0, -1], est_aligned_full[1, -1], est_aligned_full[2, -1], 
    #             color='#c0392b', s=100, marker='x', label='End', zorder=10)

    ax1.set_title('3D Trajectory Comparison', fontsize=12, fontweight='bold')
    ax1.set_xlabel('X [m]')
    ax1.set_ylabel('Y [m]')
    ax1.set_zlabel('Z [m]')
    set_axes_equal(ax1)
    
    cbar = plt.colorbar(sc, ax=ax1, shrink=0.6, pad=0.1)
    cbar.set_label('APE [m]')
    ax1.legend(loc='upper left')
    ax1.view_init(elev=20, azim=-45)

    # ----------------窗口 2: APE误差曲线图----------------
    fig2 = plt.figure("Absolute Trajectory Error", figsize=(8, 5))
    ax2 = fig2.add_subplot(111)
    
    ax2.plot(errors, color='#2980b9', linewidth=1.2, alpha=0.9, label='APE')
    ax2.fill_between(range(len(errors)), errors, 0, color='#3498db', alpha=0.2)
    ax2.axhline(y=mean_err, color='#e67e22', linestyle='-.', label=f'Mean: {mean_err:.4f}m')
    
    # 统计信息框
    stats_box = (f'APE Statistics (m):\n'
                 f'RMSE:   {rmse:.6f}\n'
                 f'Mean:   {mean_err:.6f}\n'
                 f'Max:    {max_err:.6f}\n'
                 f'Std:    {np.std(errors):.6f}')
    
    props = dict(boxstyle='round', facecolor='#f9f9f9', alpha=0.9, edgecolor='#bdc3c7')
    ax2.text(0.05, 0.95, stats_box, transform=ax2.transAxes, fontsize=10,
             verticalalignment='top', bbox=props, fontfamily='monospace')

    ax2.set_title('Absolute Trajectory Error over Time', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Index')
    ax2.set_ylabel('Error [m]')
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(loc='upper right')

    # 同时显示所有窗口
    plt.show()

# =============================================================================
# 3. 主程序
# =============================================================================

def main():
    # 请根据实际路径修改文件名
    file_truth = "/home/hcx/result/eee03_truth.txt"
    file_vins = "/home/hcx/result/eee03_vins_camera_degeneration.txt"
    
    gt_data = read_tum_trajectory(file_truth)
    est_data = read_tum_trajectory(file_vins)
    
    if gt_data is None or est_data is None:
        return

    # 1. 时间戳关联
    gt_matched, est_matched, assoc = associate_trajectories(gt_data, est_data, max_diff=0.05)
    
    if len(assoc) < 10:
        print("错误: 匹配点太少！")
        return

    # 2. Umeyama 空间对齐 (含尺度)
    s, R, t = umeyama_alignment(est_matched, gt_matched, with_scale=True)
    
    # 3. 对齐全量轨迹（用于背景线条）
    est_full_pos = est_data[:, 1:4].T
    est_aligned_full = s * (R @ est_full_pos) + t
    
    # 4. 对齐关联点（用于误差着色）
    est_matched_aligned = s * (R @ est_matched) + t
    
    # 5. 计算误差
    errors = np.linalg.norm(gt_matched - est_matched_aligned, axis=0)
    rmse = np.sqrt(np.mean(errors**2))

    print(f"关联点对数量: {len(assoc)}")
    print(f"尺度缩放因子: {s:.4f}")
    print(f"RMSE (ATE): {rmse:.6f} m")

    # 6. 调用分窗口绘图函数
    plot_trajectory_comparison_split(gt_data, est_aligned_full, est_matched_aligned, errors)

if __name__ == "__main__":
    main()