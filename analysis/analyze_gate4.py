import csv, math
from pathlib import Path

ROOT = Path(r"D:\keyanshixvn\stock_prediction\results")
CSV = ROOT / "compare_ms_gate4.csv"
OUT = ROOT / "compare_ms_gate4_analysis.txt"
GROUPS = ["single", "ms_sum", "ms_gate", "ms_cat"]


def read_rows():
    with open(CSV, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def t_tail_p(t, df):
    """双尾 t 分布 p 值，不完全 beta 函数（纯 Python）。"""
    t = abs(t)
    if df <= 0:
        return float("nan")
    x = df / (df + t * t)
    a, b = df / 2.0, 0.5
    def betacf(a, b, x):
        MAXIT, EPS, FPMIN = 200, 3e-14, 1e-300
        qab, qap, qam = a + b, a + 1.0, a - 1.0
        c, d = 1.0, 1.0 - qab * x / qap
        if abs(d) < FPMIN: d = FPMIN
        d = 1.0 / d
        h = d
        for m in range(1, MAXIT + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN: d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN: c = FPMIN
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN: d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN: c = FPMIN
            d = 1.0 / d
            de = d * c
            h *= de
            if abs(de - 1.0) < EPS:
                break
        return h
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if x < (a + 1.0) / (a + b + 2.0):
        ib = math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta) * betacf(a, b, x) / a
    else:
        ib = 1.0 - math.exp(b * math.log(1 - x) + a * math.log(x) - lbeta) * betacf(b, a, 1 - x) / b
    return min(1.0, max(0.0, ib))


def paired(a_rows, b_rows, metric):
    """配对 diff = a - b。"""
    by = {int(r["seed"]): float(r[metric]) for r in b_rows}
    diffs = [(int(r["seed"]), float(r[metric]) - by[int(r["seed"])])
             for r in a_rows if int(r["seed"]) in by]
    n = len(diffs)
    if n < 2:
        return None
    dv = [d for _, d in diffs]
    mean = sum(dv) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in dv) / (n - 1))
    se = std / math.sqrt(n)
    t = mean / se if se > 0 else 0.0
    return dict(n=n, mean=mean, std=std, t=t, p=t_tail_p(t, n - 1),
                win_a=sum(d > 0 for d in dv), diffs=diffs)


def group_stats(rows, g, metric):
    v = [float(r[metric]) for r in rows if r["group"] == g]
    if not v:
        return None
    n = len(v)
    mean = sum(v) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1)) if n > 1 else 0.0
    return dict(n=n, mean=mean, std=std)


def group_block(out, rows, title):
    out.append(title)
    out.append("-" * 74)
    out.append(f"{'组':<10s}{'n':>3s}{'MAE(mean±std)':>18s}{'MAPE%(mean±std)':>19s}{'Dir%(mean±std)':>18s}{'params':>8s}")
    for g in GROUPS:
        rs = [r for r in rows if r["group"] == g]
        if not rs:
            continue
        mae, mape, dr = (group_stats(rows, g, k) for k in ("MAE", "MAPE", "Direction_Accuracy"))
        out.append(f"{g:<10s}{mae['n']:>3d}{mae['mean']:>9.3f}±{mae['std']:>6.3f}"
                   f"{mape['mean']:>10.2f}±{mape['std']:>6.2f}"
                   f"{dr['mean']:>9.2f}±{dr['std']:>6.2f}"
                   f"{int(rs[0]['n_params']):>8d}")
    out.append("")


def main():
    rows = read_rows()
    by = {g: [r for r in rows if r["group"] == g] for g in GROUPS}
    out = []
    out.append("阶段四 · 门控机制解谜：四种聚合方式对比（80 epoch，全监督，24只）")
    out.append("=" * 74)
    out.append("ms_sum=固定均匀权重[1/3,1/3,1/3]（无门控参数）；ms_gate=可学习门控；ms_cat=拼接降维")
    out.append("")

    group_block(out, rows, "一、各组总体表现（全 5 seed）")

    out.append("二、核心配对：ms_gate − ms_sum（负=门控更好；不显著则门控无价值）")
    out.append("-" * 74)
    ps = paired(by["ms_gate"], by["ms_sum"], "MAE")
    out.append("  逐 seed diff(gate−sum): " + ", ".join(f"s{s}={d:+.3f}" for s, d in ps["diffs"]))
    out.append(f"  均值 diff={ps['mean']:+.4f} 元, std={ps['std']:.4f}, "
               f"门控胜 {ps['n']-ps['win_a']}/{ps['n']}, t={ps['t']:.3f}(df={ps['n']-1}), p={ps['p']:.4f}")
    out.append("  注: s42 的 −1.007 是离群(gate收敛到ep80、sum卡在ep56未充分收敛)；")
    ps2 = paired([r for r in by["ms_gate"] if int(r["seed"]) != 42],
                 [r for r in by["ms_sum"] if int(r["seed"]) != 42], "MAE")
    out.append(f"  剔除 s42 后: diff={ps2['mean']:+.4f} 元, 门控胜 {ps2['n']-ps2['win_a']}/{ps2['n']}, p={ps2['p']:.4f}")
    out.append("")

    out.append("三、各多尺度组 vs single（MAE，负=多尺度更好）")
    out.append("-" * 74)
    for g in ["ms_sum", "ms_gate", "ms_cat"]:
        ps = paired(by[g], by["single"], "MAE")
        wins_ms = ps["n"] - ps["win_a"]  # diff<0 = 多尺度更好
        out.append(f"  {g}−single: diff={ps['mean']:+.4f} 元, {wins_ms}/{ps['n']} seed 多尺度优, "
                   f"p={ps['p']:.4f} ({'显著' if ps['p']<0.05 else '不显著'})")
    out.append("")

    out.append("四、MAPE / 方向 的 ms_gate−ms_sum 配对")
    out.append("-" * 74)
    for metric in ["MAPE", "Direction_Accuracy"]:
        ps = paired(by["ms_gate"], by["ms_sum"], metric)
        out.append(f"  {metric}: diff={ps['mean']:+.4f}, {ps['n']-ps['win_a']}/{ps['n']} gate优, p={ps['p']:.4f}")
    out.append("")

    out.append("五、敏感性分析：剔除 s44(single 损失平台卡住, MAE=8.35, best_ep=30)")
    out.append("-" * 74)
    clean = [r for r in rows if int(r["seed"]) != 44]
    group_block(out, clean, "  剔除 s44 后各组:")
    for g in ["ms_sum", "ms_gate", "ms_cat"]:
        bc = [r for r in by[g] if int(r["seed"]) != 44]
        sc = [r for r in by["single"] if int(r["seed"]) != 44]
        ps = paired(bc, sc, "MAE")
        out.append(f"  {g}−single: diff={ps['mean']:+.4f} 元, {ps['n']-ps['win_a']}/{ps['n']} 多尺度优, p={ps['p']:.4f}")
    out.append("  → 若剔除后多尺度优势大幅缩水，说明原始'多尺度优于单尺度'主要由 s44 单点贡献，不可靠。")
    out.append("")

    out.append("六、结论与贡献点定位建议")
    out.append("-" * 74)
    gate_sig = ps["p"] < 0.05 and ps["mean"] < 0
    out.append("1. 门控机制: ms_gate 未显著优于 ms_sum(全样本 p=0.2554, 剔除s42离群后更接近0) →")
    out.append("   可学习门控与固定均匀权重等价，与逐epoch诊断(gate权重全程≈1/3)一致。")
    out.append("   贡献点应从'自适应门控'改为'多尺度时间编码的有效性实证分析'。")
    out.append("2. 多尺度 vs 单尺度: 全样本 diff≈−0.6~−0.9 但不显著；且严重依赖 s44 单点。")
    out.append("   即便剔除异常后，多尺度增益也很小 → 不宜宣称多尺度显著优于单尺度。")
    out.append("3. 三种聚合(gate/sum/cat)效果相当，cat 参数多 3 倍却无收益 → 支持'等权集成'而非'精细选择'。")
    out.append("4. 论文诚实表述: '多尺度集成带来小幅平均改善但不显著；门控权重近似均匀，")
    out.append("   自适应门控未体现优势'——这是经得起质询的中性/负面发现，比夸大贡献更可信。")
    out.append("")
    out.append("注: 本文件由 analyze_gate4.py 自动生成；数据源 compare_ms_gate4.csv。")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    print("\nwritten:", OUT)


if __name__ == "__main__":
    main()
