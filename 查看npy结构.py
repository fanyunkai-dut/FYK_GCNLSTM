import numpy as np

# 加载 .npy 文件
data = np.load('/home/fanyunkai/FYK_GCNLSTM/xiangjiang/xiangjiang_processed_temperature_data.npy', allow_pickle=True)

# 打印数据的形状，查看它的维度
print("数据的形状：")
print(data.shape)

# 如果是二维数据，打印前10行和前5列
if data.ndim == 2:
    print("前10行数据：")
    print(data[:100, :])
    print("前5列数据：")
    print(data[:, :50])
else:
    print("加载的数据不是二维数组，请检查文件内容。")