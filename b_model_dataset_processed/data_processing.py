"""
GCN-LSTM 数据预处理流水线
输入：
    - 气象数据：多个 .npy 文件，每个形状 (T, S) 且列顺序与 site_names_ordered 一致
    - 水质数据：每个站点一个 CSV，需存在于 WATER_QUALITY_DIR，文件名格式为 站点名.csv
输出：
    - preprocessed_data.npy : 形状 (T, S, F) 的归一化后数组
    - feature_names.pkl     : 特征名称列表（包括掩码）
    - scalers.pkl           : 每个数值特征的 StandardScaler 对象（用于反归一化）
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle
import yaml

# ==================== 从 configs.yaml 读取配置 ====================
CONFIG_PATH = "/home/fanyunkai/FYK_GCNLSTM/configs.yaml"  # 可根据需要改为绝对路径

with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
    config_all = yaml.safe_load(f)

# 假设配置存放在 'GCNLSTM_preprocessing' 键下（可根据实际修改）
cfg = config_all.get('data_preprocessing', {})

# 路径设置
METEOROLOGY_DIR = cfg.get('input_qx_path', '/home/fanyunkai/FYK_GCNLSTM/xiangjiang/QX')
WATER_QUALITY_DIR = cfg.get('input_wq_path', '/home/fanyunkai/FYK_GCNLSTM/a_original_dataset_processed/WQ_processed_dataset/')
OUTPUT_DIR = cfg.get('output_path', '/home/fanyunkai/FYK_GCNLSTM/xiangjiang')

# 站点顺序
site_names_ordered = cfg.get('sites_names', ['归阳镇', '城北水厂', '熬洲', '霞湾', '昭山', '桔子洲', '樟树港'])

# 气象特征配置
meteo_config = cfg.get('qx_names', {
    'precip': 'xiangjiang_processed_precipitation_data.npy',
    'temp': 'xiangjiang_processed_temp_data.npy',
    'wind': 'xiangjiang_processed_wind_data.npy',
    'pres': 'xiangjiang_processed_pres_data.npy',
    'rh': 'xiangjiang_processed_rh_data.npy',  
    'lwd': 'xiangjiang_processed_lwd_data.npy',
    'swd': 'xiangjiang_processed_swd_data.npy',
})

# 水质字段
wq_fields = cfg.get('wq_names', ['总氮', '总磷'])

# 填充策略
fill_strategies = cfg.get('completion method', {
    '总氮': 'forward',
    '总磷': 'forward',
})

# 对数变换特征
log_features = cfg.get('wq_log', ['precip'])

# 对数偏移量
LOG_OFFSET = cfg.get('LOG_OFFSET', 0.01)

# 是否生成掩码
include_mask = cfg.get('include_mask', True)

# 掩码后缀
MASK_SUFFIX = cfg.get('MASK_SUFFIX', '_mask')

# 时间特征配置
START_DATE = cfg.get('start_time', '2020-11-09 00:00:00')
FREQ = cfg.get('time_frequency', '4H')

# ==================================================

def generate_time_features(start_date, periods, freq='4H'):
    """
    生成时间特征（小时、月、年），不包括周和周末
    返回:
        time_features: (periods, F_time) 数组
        time_feature_names: 特征名称列表
    """
    dates = pd.date_range(start=start_date, periods=periods, freq=freq)
    
    hour = dates.hour
    month = dates.month
    year = dates.year - dates.year[0]  # 相对年份，从0开始
    
    # 周期性编码：小时和月用 sin/cos
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)
    
    # 年份作为线性特征（保留，不编码成周期）
    year_offset = year.astype(np.float32)
    
    time_features = np.column_stack([
        hour_sin, hour_cos,
        month_sin, month_cos,
        year_offset
    ]).astype(np.float32)
    
    time_feature_names = [
        'hour_sin', 'hour_cos',
        'month_sin', 'month_cos',
        'year_offset'
    ]
    
    return time_features, time_feature_names

def load_meteorology(meteo_config, base_dir, expected_sites):
    """
    加载所有气象特征，返回 (T, S, F_met) 数组和特征名称列表
    要求气象数据的列顺序与 expected_sites 一致
    """
    meteo_arrays = []
    meteo_names = []
    T, S = None, None
    for name, filename in meteo_config.items():
        path = os.path.join(base_dir, filename)
        arr = np.load(path).astype(np.float32)
        if T is None:
            T, S = arr.shape
        else:
            assert arr.shape == (T, S), f"{name} 形状不一致"
        meteo_arrays.append(arr)
        meteo_names.append(name)
    # 检查站点数是否与 expected_sites 一致
    if S != len(expected_sites):
        raise ValueError(f"气象数据站点数 {S} 与配置的站点数 {len(expected_sites)} 不一致")
    meteo_data = np.stack(meteo_arrays, axis=-1)  # (T, S, F_met)
    return meteo_data, meteo_names

def load_water_quality(data_dir, site_names, wq_fields, T):
    """
    按指定站点顺序读取每个站点的CSV，提取指定水质字段，生成数据数组和掩码数组
    返回：
        wq_array : (T, S, F_wq) 可能含 NaN
        mask_array : (T, S, F_wq) 0/1，1表示原始非缺失
    """
    S = len(site_names)
    F_wq = len(wq_fields)
    wq_array = np.full((T, S, F_wq), np.nan, dtype=np.float32)
    mask_array = np.zeros((T, S, F_wq), dtype=np.float32)
    
    for i, site in enumerate(site_names):
        csv_path = os.path.join(data_dir, f"{site}.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"站点文件缺失：{csv_path}")
        df = pd.read_csv(csv_path, parse_dates=['监测时间'])
        # 假设时间列名为 '监测时间'，且已按升序排列
        for j, field in enumerate(wq_fields):
            values = df[field].values.astype(np.float32)
            if len(values) != T:
                print(f"警告: {site} 的 {field} 长度 {len(values)} 不等于 T={T}，将截断/补NaN")
                if len(values) > T:
                    values = values[:T]
                else:
                    values = np.concatenate([values, [np.nan]*(T-len(values))])
            wq_array[:, i, j] = values
            mask_array[:, i, j] = (~np.isnan(values)).astype(np.float32)
    return wq_array, mask_array

def fill_missing(data, feature_names, fill_strategies):
    """
    对数值特征（不包括掩码）进行缺失值填充。
    data: (T, S, F) 数组
    feature_names: 特征名称列表
    fill_strategies: dict, 特征名 -> 填充策略
    返回填充后的数组（掩码列不变）
    """
    filled = data.copy()
    for i, name in enumerate(feature_names):
        if name.endswith(MASK_SUFFIX):
            continue   # 掩码列不填充
        strategy = fill_strategies.get(name, 'mean')
        col = filled[..., i]
        if strategy == 'zero':
            col = np.nan_to_num(col, nan=0.0)
        elif strategy == 'mean':
            mean_val = np.nanmean(col)
            col = np.where(np.isnan(col), mean_val, col)
        elif strategy == 'forward':
            for s in range(col.shape[1]):
                series = col[:, s]
                mask_nan = np.isnan(series)
                if mask_nan.any():
                    # 仅前向填充，避免使用未来信息
                    series = pd.Series(series).fillna(method='ffill').values
                    # 对开头仍缺失的用全局均值填充（这里使用该站点的均值，也可用0）
                    if np.isnan(series).any():
                        # 从原始列计算非NaN均值
                        orig_vals = col[:, s]
                        mean_val = np.nanmean(orig_vals)
                        series = np.where(np.isnan(series), mean_val, series)
                col[:, s] = series
        else:
            raise ValueError(f"未知填充策略: {strategy}")
        filled[..., i] = col
    return filled

def log_transform(data, feature_names, log_features, offset=0.01):
    """对指定特征进行 log10(x+offset) 变换（原地修改）"""
    for name in log_features:
        if name not in feature_names:
            print(f"警告：特征 {name} 不存在，跳过对数变换")
            continue
        idx = feature_names.index(name)
        data[..., idx] = np.log10(data[..., idx] + offset)
    return data

def normalize_numeric(data, feature_names, exclude_suffix='_mask', exclude_names=None):
    """
    归一化数值特征（排除以 exclude_suffix 结尾的特征，以及名称在 exclude_names 中的特征）
    返回归一化后的完整数组、更新后的特征名称列表、scalers字典
    """
    if exclude_names is None:
        exclude_names = []
    numeric_indices = []
    mask_indices = []
    for i, name in enumerate(feature_names):
        if name.endswith(exclude_suffix):
            mask_indices.append(i)
        elif name in exclude_names:
            # 这些特征也不参与归一化，但不会放在 mask_indices 中，而是被排除在数值特征外，但仍保留在最终数据中
            # 我们将它们视为“其他特征”，在后面拼接时与掩码一起处理
            pass
        else:
            numeric_indices.append(i)
    
    # 收集所有不参与归一化的特征索引（包括掩码和 exclude_names 中的特征）
    non_numeric_indices = [i for i, name in enumerate(feature_names) 
                           if name.endswith(exclude_suffix) or name in exclude_names]
    
    numeric_data = data[..., numeric_indices]  # (T, S, F_num)
    T, S, F_num = numeric_data.shape
    numeric_flat = numeric_data.reshape(-1, F_num)
    
    scalers = {}
    normalized_flat = np.zeros_like(numeric_flat)
    for j in range(F_num):
        scaler = StandardScaler()
        col = numeric_flat[:, j:j+1]
        normalized_flat[:, j:j+1] = scaler.fit_transform(col)
        scalers[feature_names[numeric_indices[j]]] = scaler
    
    normalized_numeric = normalized_flat.reshape(T, S, F_num)
    
    if non_numeric_indices:
        non_numeric_data = data[..., non_numeric_indices]
        normalized_data = np.concatenate([normalized_numeric, non_numeric_data], axis=-1)
        new_feature_names = [feature_names[i] for i in numeric_indices] + [feature_names[i] for i in non_numeric_indices]
    else:
        normalized_data = normalized_numeric
        new_feature_names = [feature_names[i] for i in numeric_indices]
    
    return normalized_data, new_feature_names, scalers

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 使用配置的站点顺序
    site_names = site_names_ordered
    S = len(site_names)
    print(f"将处理 {S} 个站点，顺序为: {site_names}")
    
    # 2. 加载气象数据（要求列顺序与 site_names 一致）
    print("加载气象数据...")
    meteo_data, meteo_names = load_meteorology(meteo_config, METEOROLOGY_DIR, site_names)
    T, S_met, F_met = meteo_data.shape
    assert S_met == S, f"气象数据站点数 {S_met} 与配置 {S} 不一致"
    print(f"气象数据形状: {meteo_data.shape}, 特征: {meteo_names}")
    
    # 3. 生成时间特征（小时、月、年）
    print("生成时间特征...")
    time_features, time_feature_names = generate_time_features(START_DATE, T, freq=FREQ)
    F_time = time_features.shape[1]
    # 扩展到站点维度 (T, S, F_time)
    time_features_expanded = np.repeat(time_features[:, np.newaxis, :], S, axis=1)
    print(f"时间特征形状: {time_features_expanded.shape}, 特征: {time_feature_names}")
    
    # 4. 加载水质数据及掩码（按 site_names 顺序）
    print("加载水质数据并生成掩码...")
    wq_array, mask_array = load_water_quality(WATER_QUALITY_DIR, site_names, wq_fields, T)
    F_wq = len(wq_fields)
    
    # 5. 构建完整特征数组（时间特征 + 气象 + 水质 + 掩码）
    if include_mask:
        all_features = [time_features_expanded, meteo_data, wq_array, mask_array]
        feature_names = time_feature_names + meteo_names + wq_fields + [f"{f}{MASK_SUFFIX}" for f in wq_fields]
    else:
        all_features = [time_features_expanded, meteo_data, wq_array]
        feature_names = time_feature_names + meteo_names + wq_fields
    
    all_data = np.concatenate(all_features, axis=-1)
    print(f"拼接后数据形状: {all_data.shape}")
    print(f"特征列表: {feature_names}")
    
    # 6. 缺失值填充（仅对数值特征，时间特征无缺失，但填充函数会跳过掩码和 sin/cos 吗？）
    #    注意：fill_missing 目前通过 name.endswith(MASK_SUFFIX) 跳过掩码，但 sin/cos 没有后缀，会被填充。
    #    时间特征没有缺失，所以填充不影响，但为了安全，我们可以在填充前将时间特征也视为不需填充？实际上填充函数会按特征名查找填充策略，若没有指定，默认用 'mean'，会计算均值并填充（虽然无缺失，但不会改变）。没问题。
    print("进行缺失值填充...")
    all_data_filled = fill_missing(all_data, feature_names, fill_strategies)
    
    # 7. 对数变换（只作用于指定的特征，如 precip，时间特征不变）
    print("进行对数变换...")
    all_data_transformed = log_transform(all_data_filled, feature_names, log_features, LOG_OFFSET)
    
    # 8. 归一化（排除掩码和 sin/cos 特征）
    #    指定 exclude_names 为所有 sin/cos 特征名称（即 time_feature_names 中除去 year_offset 的部分）
    sin_cos_names = [name for name in time_feature_names if 'sin' in name or 'cos' in name]
    print("进行归一化...")
    all_data_norm, norm_feature_names, scalers = normalize_numeric(
        all_data_transformed, feature_names, 
        exclude_suffix=MASK_SUFFIX, 
        exclude_names=sin_cos_names
    )
    
    print(f"归一化后数据形状: {all_data_norm.shape}")
    print(f"最终特征列表: {norm_feature_names}")
    
    # 9. 保存结果
    np.save(os.path.join(OUTPUT_DIR, 'preprocessed_data.npy'), all_data_norm)
    with open(os.path.join(OUTPUT_DIR, 'feature_names.pkl'), 'wb') as f:
        pickle.dump(norm_feature_names, f)
    with open(os.path.join(OUTPUT_DIR, 'scalers.pkl'), 'wb') as f:
        pickle.dump(scalers, f)
    
    print(f"预处理完成，结果保存在 {OUTPUT_DIR}")

if __name__ == "__main__":
    main()