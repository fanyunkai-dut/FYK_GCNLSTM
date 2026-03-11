import pandas as pd
import numpy as np
import math

# -------------------- 读取数据 --------------------
df = pd.read_csv('/home/fanyunkai/FYK_GCNLSTM/xiangjiang/GEO/xiangjiang_7sits.csv')
lons = df['lon'].values
lats = df['lat'].values
n = len(df)

# -------------------- 计算距离矩阵（haversine公式，返回千米） --------------------
def haversine(lon1, lat1, lon2, lat2):
    """
    计算两点间的大圆距离（单位：千米）
    """
    R = 6371.0  # 地球半径
    dlon = math.radians(lon2 - lon1)
    dlat = math.radians(lat2 - lat1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

dist_matrix = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        if i != j:
            dist_matrix[i, j] = haversine(lons[i], lats[i], lons[j], lats[j])
# 注：对角线距离为0，后续会单独添加自环，所以此处可以保留0

# -------------------- 高斯核权重 --------------------
# 选择带宽sigma，这里取所有非零距离的中位数，也可用均值或自定义
non_zero_dists = dist_matrix[dist_matrix > 0]
sigma = np.median(non_zero_dists)  # 或 np.mean(non_zero_dists)

A = np.exp(- (dist_matrix ** 2) / (2 * sigma ** 2))
# 此时对角线元素为exp(0)=1，已自带自环？但后续我们还要显式添加自环（确保值明确为1）
# 实际上高斯核计算后对角线=1，已经包含自环，但为了统一处理，我们可以重新设置对角线为1（确保无误）
np.fill_diagonal(A, 1)

# -------------------- 对称归一化 --------------------
# 计算度矩阵的逆平方根
D = np.diag(np.sum(A, axis=1))
D_inv_sqrt = np.linalg.inv(np.sqrt(D))
A_norm = D_inv_sqrt @ A @ D_inv_sqrt

# -------------------- 查看结果 --------------------
print("归一化后的邻接矩阵（前7行）：")
print(A_norm[:7, :7])

# 可选：保存到文件
np.save('/home/fanyunkai/FYK_GCNLSTM/xiangjiang/GEO/adjacency_matrix.npy', A_norm)