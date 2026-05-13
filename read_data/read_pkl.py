import pickle
import numpy as np

# 替换成你实际的 pkl 文件路径
pkl_path = "../outputs/real_test/fast_top_grasps.pkl"

with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

print(f"✅ 物体名称: {data['object_name']}")
print(f"✅ 使用的缩放: {data['mesh_scale']}")
print(f"✅ 物理偏移补偿: {data['center_offset']}")

grasps = data['successful_grasps']
print(f"\n🎉 恭喜！一共获得了 {grasps.shape[0]} 个完美的可用抓取姿态！")
print(f"👉 姿态张量的数据形状: {grasps.shape} (成功的个数 x 姿态维度)")

# 打印第一个成功的抓取数据看看
if grasps.shape[0] > 0:
    print("\n第一个成功抓取的具体数值 (前3维通常是手掌的X,Y,Z平移位置):")
    # 注意：这里的 X, Y, Z 已经是补偿过 center_offset 的绝对真实世界坐标了！可以直接用！
    print(grasps[0])