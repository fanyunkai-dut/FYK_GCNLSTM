import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import os
import random
import yaml

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用的设备: {device}")

# ==================== 从 configs.yaml 读取配置 ====================
CONFIG_PATH = "configs.yaml"

with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
    config_all = yaml.safe_load(f)

cfg = config_all.get('GATLSTM_training', {})

SEQ_LEN = cfg.get('SEQ_LEN', 18)
BATCH_SIZE = cfg.get('BATCH_SIZE', 32)
GAT_HIDDEN = cfg.get('GCN_HIDDEN', 16)          # 保持键名不变，方便兼容
LSTM_HIDDEN = cfg.get('LSTM_HIDDEN', 64)
OUTPUT_DIM = cfg.get('OUTPUT_DIM', 1)
LEARNING_RATE = cfg.get('LEARNING_RATE', 0.0001)
PATIENCE = cfg.get('PATIENCE', 5)
MAX_EPOCHS = cfg.get('MAX_EPOCHS', 300)
TRAIN_RATIO = cfg.get('TRAIN_RATIO', 0.7)
VAL_RATIO = cfg.get('VAL_RATIO', 0.15)
TEST_RATIO = cfg.get('TEST_RATIO', 0.15)
SEED = cfg.get('SEED', 42)
NUM_HEADS = cfg.get('NUM_HEADS', 8)

DATA_PATH = cfg.get('DATA_PATH', '/home/fanyunkai/FYK_GCNLSTM/hanjiang/preprocessed_data.npy')
ADJ_PATH = cfg.get('ADJ_PATH', '/home/fanyunkai/FYK_GCNLSTM/hanjiang/Subwatershed/adjacency_matrix.npy')
OUTPUT_DIR = cfg.get('OUTPUT_DIR', '/home/fanyunkai/FYK_GCNLSTM/hanjiang/results')

os.makedirs(OUTPUT_DIR, exist_ok=True)

feature_names = cfg.get('feature_names')
TARGET_NAMES = cfg.get('target_names')

TARGET_IDXS = [feature_names.index(name) for name in TARGET_NAMES]
MASK_IDXS = []
for name in TARGET_NAMES:
    mask_name = name + '_mask'
    if mask_name not in feature_names:
        raise ValueError(f"找不到目标 '{name}' 对应的掩码列 '{mask_name}'")
    MASK_IDXS.append(feature_names.index(mask_name))

INPUT_DIM = len(feature_names)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)

# ==================== 数据加载 ====================
print("加载数据...")
data = np.load(DATA_PATH)
T, N, F = data.shape
print(f"数据形状: {data.shape}, 站点数: {N}, 特征数: {F}")

# ----- 根据文件后缀加载邻接矩阵 -----
file_ext = os.path.splitext(ADJ_PATH)[1].lower()
if file_ext == '.npy':
    adj = np.load(ADJ_PATH)
elif file_ext == '.csv':
    adj = np.loadtxt(ADJ_PATH, delimiter=',')
    if adj.shape[0] == N and adj.shape[1] == N + 1:
        adj = adj[:, 1:]
        print("检测到邻接矩阵包含行号列，已自动去除第一列。")
    elif adj.shape[0] == N + 1 and adj.shape[1] == N + 1:
        adj = adj[1:, 1:]
        print("检测到邻接矩阵包含行号和列名，已自动去除第一行和第一列。")
    elif adj.shape != (N, N):
        raise ValueError(f"邻接矩阵形状应为 ({N},{N})，但加载后为 {adj.shape}")
else:
    raise ValueError(f"不支持的文件格式: {file_ext}，请使用 .npy 或 .csv")

print(f"邻接矩阵形状: {adj.shape}, 数据类型: {adj.dtype}")

# 转换为二值矩阵（0/1）
adj_binary = (adj != 0).astype(np.float32)

# 可选：给自己加自环，避免某些节点全是 -inf
np.fill_diagonal(adj_binary, 1.0)

print(f"邻接矩阵已转换为二值矩阵，非零边数: {np.sum(adj_binary)}")

# ==================== 构建滑动窗口样本 ====================
print("构建滑动窗口样本...")
samples_X = []
samples_y = []
samples_mask = []

for t in range(SEQ_LEN, T):
    X_window = data[t-SEQ_LEN:t]
    samples_X.append(X_window)

    y_t = data[t][:, TARGET_IDXS]
    samples_y.append(y_t)

    mask_t = data[t][:, MASK_IDXS]
    samples_mask.append(mask_t)

X = np.stack(samples_X, axis=0)
y = np.stack(samples_y, axis=0)
mask = np.stack(samples_mask, axis=0)

print(f"样本总数: {X.shape[0]}")
print(f"X shape: {X.shape}, y shape: {y.shape}, mask shape: {mask.shape}")

# ==================== 数据划分 ====================
num_samples = X.shape[0]
train_end = int(num_samples * TRAIN_RATIO)
val_end = int(num_samples * (TRAIN_RATIO + VAL_RATIO))

train_X, train_y, train_mask = X[:train_end], y[:train_end], mask[:train_end]
val_X, val_y, val_mask = X[train_end:val_end], y[train_end:val_end], mask[train_end:val_end]
test_X, test_y, test_mask = X[val_end:], y[val_end:], mask[val_end:]

print(f"训练集样本数: {train_X.shape[0]}, 验证集: {val_X.shape[0]}, 测试集: {test_X.shape[0]}")

# ==================== 创建DataLoader ====================
train_dataset = TensorDataset(
    torch.tensor(train_X, dtype=torch.float32),
    torch.tensor(train_y, dtype=torch.float32),
    torch.tensor(train_mask, dtype=torch.float32)
)
val_dataset = TensorDataset(
    torch.tensor(val_X, dtype=torch.float32),
    torch.tensor(val_y, dtype=torch.float32),
    torch.tensor(val_mask, dtype=torch.float32)
)
test_dataset = TensorDataset(
    torch.tensor(test_X, dtype=torch.float32),
    torch.tensor(test_y, dtype=torch.float32),
    torch.tensor(test_mask, dtype=torch.float32)
)

pin_memory = torch.cuda.is_available()

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=pin_memory)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=pin_memory)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=pin_memory)

# ==================== 邻接矩阵转张量 ====================
adj_tensor = torch.tensor(adj_binary, dtype=torch.float32)

# ==================== 定义GAT-LSTM模型 ====================
class GraphAttentionLayer(nn.Module):
    def __init__(self, in_features, out_features, adj, num_heads=1, concat=True, dropout=0.2, alpha=0.2):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat = concat

        # 关键修复：注册为 buffer，model.to(device) 时自动迁移
        self.register_buffer("adj", adj)

        self.W = nn.ModuleList([
            nn.Linear(in_features, out_features, bias=False) for _ in range(num_heads)
        ])
        self.a = nn.ParameterList([
            nn.Parameter(torch.empty(2 * out_features, 1)) for _ in range(num_heads)
        ])
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)

        for w in self.W:
            nn.init.xavier_uniform_(w.weight)
        for a in self.a:
            nn.init.xavier_uniform_(a)

    def forward(self, x):
        batch, N, _ = x.size()

        # self.adj 会自动和模型在同一设备
        adj_mask = self.adj.unsqueeze(0).expand(batch, -1, -1)

        head_outputs = []
        for h in range(self.num_heads):
            Wh = self.W[h](x)  # (batch, N, out_features)
            a = self.a[h]

            Wh_i = Wh.unsqueeze(2).expand(-1, -1, N, -1)
            Wh_j = Wh.unsqueeze(1).expand(-1, N, -1, -1)
            a_input = torch.cat([Wh_i, Wh_j], dim=-1)  # (batch, N, N, 2*out_features)

            e = self.leakyrelu(torch.matmul(a_input, a).squeeze(-1))  # (batch, N, N)

            # 邻接矩阵 mask
            e = e.masked_fill(adj_mask == 0, float('-inf'))

            attention = torch.softmax(e, dim=-1)
            attention = self.dropout(attention)

            h_prime = torch.matmul(attention, Wh)  # (batch, N, out_features)
            head_outputs.append(h_prime)

        if self.concat:
            output = torch.cat(head_outputs, dim=-1)
        else:
            output = torch.mean(torch.stack(head_outputs, dim=0), dim=0)

        return output


class GAT_LSTM(nn.Module):
    def __init__(self, node_num, input_dim, gat_dim, lstm_hidden, output_dim, adj, num_heads=1):
        super().__init__()
        self.gat = GraphAttentionLayer(
            input_dim, gat_dim, adj, num_heads=num_heads, concat=True
        )
        lstm_input_dim = gat_dim * num_heads
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=lstm_hidden,
            batch_first=True
        )
        self.fc = nn.Linear(lstm_hidden, output_dim)

    def forward(self, x):
        batch, seq_len, node_num, _ = x.shape

        x_gat = []
        for t in range(seq_len):
            xt = x[:, t, :, :]          # (batch, node_num, input_dim)
            ht = self.gat(xt)           # (batch, node_num, gat_dim*num_heads)
            x_gat.append(ht)

        x_gat = torch.stack(x_gat, dim=1)         # (batch, seq_len, node_num, feat)
        x_gat = x_gat.permute(0, 2, 1, 3).contiguous()
        x_gat = x_gat.view(batch * node_num, seq_len, -1)

        lstm_out, _ = self.lstm(x_gat)
        last_out = lstm_out[:, -1, :]
        pred = self.fc(last_out)
        pred = pred.view(batch, node_num, -1)

        return pred


# 初始化模型
model = GAT_LSTM(
    node_num=N,
    input_dim=INPUT_DIM,
    gat_dim=GAT_HIDDEN,
    lstm_hidden=LSTM_HIDDEN,
    output_dim=OUTPUT_DIM,
    adj=adj_tensor,
    num_heads=NUM_HEADS
).to(device)

# ==================== 定义损失函数和优化器 ====================
def masked_mse_loss(pred, target, mask):
    loss = (pred - target) ** 2
    loss = loss * mask
    return loss.sum() / (mask.sum() + 1e-8)

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=5, factor=0.5
)

# ==================== 训练准备 ====================
best_val_loss = float('inf')
counter = 0

# ==================== 训练循环 ====================
print("开始训练...")
for epoch in range(MAX_EPOCHS):
    model.train()
    train_loss = 0.0

    for batch_X, batch_y, batch_mask in train_loader:
        batch_X = batch_X.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)
        batch_mask = batch_mask.to(device, non_blocking=True)

        optimizer.zero_grad()
        pred = model(batch_X)
        loss = masked_mse_loss(pred, batch_y, batch_mask)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for batch_X, batch_y, batch_mask in val_loader:
            batch_X = batch_X.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            batch_mask = batch_mask.to(device, non_blocking=True)

            pred = model(batch_X)
            loss = masked_mse_loss(pred, batch_y, batch_mask)
            val_loss += loss.item()

    train_loss /= len(train_loader)
    val_loss /= len(val_loader)
    scheduler.step(val_loss)

    print(f"Epoch {epoch + 1}/{MAX_EPOCHS} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'best_model.pth'))
        counter = 0
    else:
        counter += 1
        if counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch + 1}")
            break

# ==================== 测试评估 ====================
print("加载最佳模型进行测试...")
model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, 'best_model.pth'), map_location=device))
model.eval()

test_loss = 0.0
all_preds = []
all_targets = []
all_masks = []

with torch.no_grad():
    for batch_X, batch_y, batch_mask in test_loader:
        batch_X = batch_X.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)
        batch_mask = batch_mask.to(device, non_blocking=True)

        pred = model(batch_X)
        loss = masked_mse_loss(pred, batch_y, batch_mask)
        test_loss += loss.item()

        all_preds.append(pred.cpu().numpy())
        all_targets.append(batch_y.cpu().numpy())
        all_masks.append(batch_mask.cpu().numpy())

test_loss /= len(test_loader)
print(f"测试集损失: {test_loss:.6f}")

pred_concat = np.concatenate(all_preds, axis=0)
target_concat = np.concatenate(all_targets, axis=0)
mask_concat = np.concatenate(all_masks, axis=0)

np.save(os.path.join(OUTPUT_DIR, 'test_pred.npy'), pred_concat)
np.save(os.path.join(OUTPUT_DIR, 'test_target.npy'), target_concat)
np.save(os.path.join(OUTPUT_DIR, 'test_mask.npy'), mask_concat)
print(f"测试结果已保存到 {OUTPUT_DIR}")

valid_idx = mask_concat > 0.5
pred_valid = pred_concat[valid_idx]
target_valid = target_concat[valid_idx]

r2 = r2_score(target_valid, pred_valid)
rmse = np.sqrt(mean_squared_error(target_valid, pred_valid))
mae = mean_absolute_error(target_valid, pred_valid)

print("====== 测试集性能（GAT-LSTM）======")
print(f"R2: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")

with open(os.path.join(OUTPUT_DIR, 'Configs and results.txt'), 'w', encoding='utf-8') as f:
    f.write("========== Configuration ==========\n")
    f.write(f"SEQ_LEN: {SEQ_LEN}\n")
    f.write(f"BATCH_SIZE: {BATCH_SIZE}\n")
    f.write(f"GAT_HIDDEN: {GAT_HIDDEN}\n")
    f.write(f"LSTM_HIDDEN: {LSTM_HIDDEN}\n")
    f.write(f"OUTPUT_DIM: {OUTPUT_DIM}\n")
    f.write(f"LEARNING_RATE: {LEARNING_RATE}\n")
    f.write(f"PATIENCE: {PATIENCE}\n")
    f.write(f"MAX_EPOCHS: {MAX_EPOCHS}\n")
    f.write(f"TRAIN_RATIO: {TRAIN_RATIO}\n")
    f.write(f"VAL_RATIO: {VAL_RATIO}\n")
    f.write(f"TEST_RATIO: {TEST_RATIO}\n")
    f.write(f"SEED: {SEED}\n")
    f.write(f"NUM_HEADS: {NUM_HEADS}\n")
    f.write(f"DATA_PATH: {DATA_PATH}\n")
    f.write(f"ADJ_PATH: {ADJ_PATH}\n")
    f.write(f"OUTPUT_DIR: {OUTPUT_DIR}\n")
    f.write("===================================\n\n")
    f.write("========== Overall Metrics ==========\n")
    f.write(f"R2: {r2:.4f}\n")
    f.write(f"RMSE: {rmse:.4f}\n")
    f.write(f"MAE: {mae:.4f}\n")
    f.write("=====================================\n")

plt.figure(figsize=(6, 6))
plt.scatter(target_valid, pred_valid, alpha=0.3, s=1)
plt.plot(
    [target_valid.min(), target_valid.max()],
    [target_valid.min(), target_valid.max()],
    'r--', lw=2
)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title(f'Overall (R2={r2:.3f}, RMSE={rmse:.3f}, MAE={mae:.3f})')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'scatter_overall.png'), dpi=150)
plt.close()

print(f"散点图已保存到 {OUTPUT_DIR}")