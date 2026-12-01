"""从已生成的滑动窗口 NPZ 重建原始对齐序列 raw.npy。

用途：现有数据（train/val/test.npz）是在安装 akshare 之前生成的，缺少
prepare_stock_data.py 新保存的 raw.npy。本脚本利用"步长=1 的连续滑窗"
性质还原近似原始序列，供长程 DTW/相关性掩码使用，无需重新联网拉数据。

若已能联网，优先重新运行 prepare_stock_data.py 生成真实 raw.npy。
"""
import os
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stock_data")


def rebuild_from_windows(x: np.ndarray) -> np.ndarray:
    """x: (S, W, N, F) 连续滑窗 → (S + W - 1, N, F) 原始序列。"""
    s, w, n, f = x.shape
    out = np.empty((s + w - 1, n, f), dtype=x.dtype)
    out[:w] = x[0]                    # 第一个窗口覆盖前 w 个时间点
    for i in range(1, s):
        out[w - 1 + i] = x[i, -1]      # 之后每个窗口只新增最后 1 个时间点
    return out


def main():
    parts = []
    for split in ("train", "val", "test"):
        path = os.path.join(DATA_DIR, f"{split}.npz")
        x = np.load(path)["x"]
        parts.append(rebuild_from_windows(x))
        print(f"{split}: windows={x.shape[0]} -> raw={parts[-1].shape}")

    # 三个分片在时间上连续，直接拼接（相邻处有 1 天重叠，去重）
    raw = parts[0]
    for p in parts[1:]:
        # 若首尾重叠则去掉重复的首行
        if np.allclose(raw[-1], p[0]):
            raw = np.concatenate([raw, p[1:]], axis=0)
        else:
            raw = np.concatenate([raw, p], axis=0)

    out_path = os.path.join(DATA_DIR, "raw.npy")
    np.save(out_path, raw.astype(np.float32))
    print(f"Saved {out_path}: shape={raw.shape}")


if __name__ == "__main__":
    main()
