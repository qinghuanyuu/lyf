from scipy.io import loadmat
import os

# PolitiFact的UserFeature.mat路径
mat_file = "../data/FakeNewsNet-master/FakeNewsNet-master/Data/PolitiFact/UserFeature.mat"

# 加载mat文件并打印所有键名
mat_data = loadmat(mat_file)
print("UserFeature.mat中的所有键名：")
for key in mat_data.keys():
    print(f"- {key}")

# 打印每个键对应的数据形状（方便后续选择活跃度列）
for key in mat_data.keys():
    if not key.startswith("__"):  # 跳过系统自带的键（如__version__）
        print(f"\n键 {key} 的数据形状：{mat_data[key].shape}")