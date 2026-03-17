import numpy as np
import torch
from collections import defaultdict


# ==========================================
# 1. 基础转换工具：确保所有输入都是 Numpy 数组
# ==========================================
def ensure_numpy(data):
    if torch.is_tensor(data):
        return data.detach().cpu().numpy()
    return np.array(data)


# ==========================================
# 2. 核心指标计算函数 (统一带 Mask 处理)
# ==========================================
def masked_mae_np(preds, labels, null_val=0.0):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mae = np.abs(preds - labels).astype('float32')
        mae = np.nan_to_num(mae * mask)
        return np.mean(mae)


def masked_rmse_np(preds, labels, null_val=0.0):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mse = np.square(preds - labels).astype('float32')
        mse = np.nan_to_num(mse * mask)
        return np.sqrt(np.mean(mse))


def masked_mape_np(preds, labels, null_val=0.0):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            # 对于 MAPE，严格过滤掉小于等于 0 的标签，防止除以 0
            mask = labels > 1e-4
        preds = preds[mask]
        labels = labels[mask]
        if len(labels) == 0:
            return 0.0
        # 限制异常偏离值对 MAPE 的影响
        mape = np.abs((preds - labels) / labels)
        return np.mean(mape) * 100.0  # 直接返回百分比


def masked_wape_np(preds, labels, null_val=0.0):
    """
    计算加权绝对百分比误差 (WAPE)
    更能反映高流量节点（枢纽）的预测准确率
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = labels > 1e-4
        preds = preds[mask]
        labels = labels[mask]
        if len(labels) == 0:
            return 0.0
        # WAPE 公式: sum(|Y - Y_hat|) / sum(Y)
        return (np.sum(np.abs(preds - labels)) / np.sum(labels)) * 100.0


def masked_pcc_np(preds, labels, null_val=0.0):
    """
    计算皮尔逊相关系数 (PCC)
    反映预测波形与真实波形的趋势吻合度，越接近 1 越好
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = labels > 1e-4
        preds = preds[mask]
        labels = labels[mask]
        if len(labels) == 0:
            return 0.0

        # np.corrcoef 需要输入一维数组
        preds_flat = preds.flatten()
        labels_flat = labels.flatten()

        # 防止方差为0导致的除零警告
        if np.std(preds_flat) == 0 or np.std(labels_flat) == 0:
            return 0.0

        return np.corrcoef(preds_flat, labels_flat)[0, 1]


# ==========================================
# 3. 评估器主体类
# ==========================================
class Evaluator(object):
    def __init__(self, config):
        self.config = config
        # PEMS 等交通数据集通常把 0 视为无意义或需要 mask 的默认值
        self.null_val = 0.0

    def evaluate(self, output, ground_truth):
        """
        主评估入口
        :param output: 预测值，形状通常为 [Batch, Steps, Nodes, Features] 或 [Batch, Steps, Nodes]
        :param ground_truth: 真实值，形状同上
        :return: 包含各个时间步及总体评估指标的字典
        """
        # 第一步：强制转换为纯 Numpy 格式，彻底消灭 Cuda Tensor 报错
        preds = ensure_numpy(output)
        labels = ensure_numpy(ground_truth)

        # 统一维度对齐：如果真实值多一个特征维度，且只预测第一个特征
        if preds.shape != labels.shape:
            if len(labels.shape) == 4 and labels.shape[-1] != 1:
                labels = labels[..., 0:1]  # 只取第一个特征（通常是流量）

            # 如果一个是 (B, T, N, 1)，另一个是 (B, T, N)
            if len(preds.shape) != len(labels.shape):
                preds = np.squeeze(preds)
                labels = np.squeeze(labels)

        # 校验维度对齐结果
        assert preds.shape == labels.shape, f'维度不对齐: preds {preds.shape}, labels {labels.shape}'

        scores = defaultdict(dict)
        steps = preds.shape[1]  # 获取预测的步长 (horizon)

        # 第二步：按时间步 (horizon) 分别计算误差
        for step in range(steps):
            y_pred = preds[:, step]
            y_true = labels[:, step]

            step_name = f'horizon-{step}'
            scores['MAE'][step_name] = masked_mae_np(y_pred, y_true, self.null_val)
            scores['RMSE'][step_name] = masked_rmse_np(y_pred, y_true, self.null_val)
            scores['MAPE'][step_name] = masked_mape_np(y_pred, y_true, self.null_val)
            scores['WAPE'][step_name] = masked_wape_np(y_pred, y_true, self.null_val)
            scores['PCC'][step_name] = masked_pcc_np(y_pred, y_true, self.null_val)

        # 第三步：计算所有时间步的全局误差 (All)
        scores['MAE']['all'] = masked_mae_np(preds, labels, self.null_val)
        scores['RMSE']['all'] = masked_rmse_np(preds, labels, self.null_val)
        scores['MAPE']['all'] = masked_mape_np(preds, labels, self.null_val)
        scores['WAPE']['all'] = masked_wape_np(preds, labels, self.null_val)
        scores['PCC']['all'] = masked_pcc_np(preds, labels, self.null_val)

        # 第四步：控制台清晰打印
        self._print_scores(scores, steps)


        return scores

    def _print_scores(self, scores, steps):
        # 优化了表格排版以容纳 5 个指标
        print("\n" + "=" * 80)
        print(f"{'Horizon':^10} | {'MAE':^10} | {'RMSE':^10} | {'MAPE(%)':^10} | {'WAPE(%)':^10} | {'PCC':^10}")
        print("-" * 80)

        for step in range(steps):
            h = f'horizon-{step}'
            print(f"Step {step + 1:<5} | "
                  f"{scores['MAE'][h]:10.4f} | "
                  f"{scores['RMSE'][h]:10.4f} | "
                  f"{scores['MAPE'][h]:10.4f} | "
                  f"{scores['WAPE'][h]:10.4f} | "
                  f"{scores['PCC'][h]:10.4f}")

        print("-" * 80)
        print(f"{'Overall':^10} | "
              f"{scores['MAE']['all']:10.4f} | "
              f"{scores['RMSE']['all']:10.4f} | "
              f"{scores['MAPE']['all']:10.4f} | "
              f"{scores['WAPE']['all']:10.4f} | "
              f"{scores['PCC']['all']:10.4f}")
        print("=" * 80 + "\n")