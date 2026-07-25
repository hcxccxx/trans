import json
import numpy as np
import matplotlib.pyplot as plt

# ---------------------- 步骤 1：解析 JSON 提取 APE 原始误差 ----------------------
json_file_path = "/home/hcx/trans/src/stamp/src/ape_results.json"
with open(json_file_path, "r", encoding="utf-8") as f:
    ape_eval_results = json.load(f)
ape_raw_errors = np.array(ape_eval_results["error"])  # 转为 numpy 数组，方便数值计算

# ---------------------- 步骤 2：配置绘图参数（优化图表美观度） ----------------------
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 解决中文显示问题（Windows）
plt.rcParams["axes.unicode_minus"] = False    # 解决负号显示问题
plt.figure(figsize=(8, 5))  # 设置图表大小（宽，高）

# ---------------------- 步骤 3：绘制箱线图 ----------------------
# patch_artist=True：允许设置箱体颜色
# showmeans=True：显示均值点（红色圆点标记，方便对比中位数与均值）
# labels：设置箱线图标签（对应横轴）
box_plot = plt.boxplot(
    ape_raw_errors,
    patch_artist=True,
    showmeans=True,
    labels=["APE 绝对位姿误差分布"],
    meanprops={"marker": "o", "markerfacecolor": "red", "markersize": 6}
)

# ---------------------- 步骤 4：优化箱线图样式 ----------------------
# 设置箱体颜色
box_plot["boxes"][0].set_facecolor("lightblue")
# 设置须线、中位数线、最大值/最小值线颜色
for line in box_plot["whiskers"] + box_plot["medians"] + box_plot["caps"]:
    line.set_color("darkblue")
    line.set_linewidth(1.5)

# ---------------------- 步骤 5：添加图表标签和网格 ----------------------
plt.ylabel("误差值（单位：m）", fontsize=12)
plt.title("SLAM 轨迹 APE 误差箱线图", fontsize=14, pad=20)
plt.grid(axis="y", linestyle="--", alpha=0.7, color="gray")  # 仅添加纵轴网格，提升可读性

# ---------------------- 步骤 6：显示并保存图表 ----------------------
plt.tight_layout()  # 自动调整布局，避免标签重叠
plt.savefig("ape_boxplot.png", dpi=300, bbox_inches="tight")  # 保存高清图片（300分辨率）
plt.show()