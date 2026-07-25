# convert_to_tum_format.py
import pandas as pd
import numpy as np

# 读取CSV文件
df = pd.read_csv('/home/hcx/result/eee03_camera_fused.csv')

# 创建TUM格式的输出文件
tum_data = []

for index, row in df.iterrows():
    # 时间戳转换为秒（纳秒转秒）
    timestamp = row['%time'] / 1e9
    
    # 位置
    x = row['field.pose.pose.position.x']
    y = row['field.pose.pose.position.y']
    z = row['field.pose.pose.position.z']
    
    # 四元数
    qx = row['field.pose.pose.orientation.x']
    qy = row['field.pose.pose.orientation.y']
    qz = row['field.pose.pose.orientation.z']
    qw = row['field.pose.pose.orientation.w']
    
    # TUM格式：timestamp x y z qx qy qz qw
    tum_data.append(f"{timestamp:.9f} {x} {y} {z} {qx} {qy} {qz} {qw}")

# 保存为TUM格式文件
with open('/home/hcx/result/eee03_camera_fused.txt', 'w') as f:
    f.write('\n'.join(tum_data))

