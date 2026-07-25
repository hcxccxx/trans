import pandas as pd
import numpy as np

# 读取CSV文件
df = pd.read_csv('/home/hcx/result/vins_result_loop.csv', header=None)

# 提取需要的列
# 时间戳(纳秒) -> 秒
timestamps = df.iloc[:, 0] 

# 位置坐标
x = df.iloc[:, 1]
y = df.iloc[:, 2]
z = df.iloc[:, 3]

# 四元数
qx = df.iloc[:, 4]
qy = df.iloc[:, 5]
qz = df.iloc[:, 6]
qw = df.iloc[:, 7]

# 创建TUM格式的DataFrame
tum_df = pd.DataFrame({
    'timestamp': timestamps,
    'x': x,
    'y': y,
    'z': z,
    'qx': qx,
    'qy': qy,
    'qz': qz,
    'qw': qw
})

# 保存为TUM格式的文本文件
tum_filename = 'vins_result_loop_tum1.txt'
tum_df.to_csv(tum_filename, sep=' ', index=False, header=False)

