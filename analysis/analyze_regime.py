import csv, math
from pathlib import Path

ROOT = Path(r"D:\keyanshixvn\stock_prediction\results")
CSV = ROOT / "market_regime.csv"
OUT = ROOT / "market_regime_analysis.txt"


def t_tail_p(t, df):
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
            if abs(de - 1.0) < EPS: break
        return h
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if x < (a + 1.0) / (a + b + 2.0):
        ib = math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta) * betacf(a, b, x) / a
    else:
        ib = 1.0 - math.exp(b * math.log(1 - x) + a * math.log(x) - lbeta) * betacf(b, a, 1 - x) / b
    return min(1.0, max(0.0, ib))


def stat(vals):
    n = len(vals)
    mean = sum(vals) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in vals) / (n - 1)) if n > 1 else 0.0
    t = mean / (std / math.sqrt(n)) if std > 1e-12 else 0.0
    return mean, std, t, t_tail_p(t, n - 1)


def main():
    with open(CSV, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    # 索引: (seed, group, regime) -> row
    idx = {(int(r["seed"]), r["group"], r["regime"]): r for r in rows}
    seeds = sorted(set(k[0] for k in idx))
    out = []
    out.append("阶段四 · 市场状态分层 补充分析（敏感性 + 条件有效性严格判据）")
    out.append("=" * 74)

    def diff_series(metric, regime, seed_subset):
        return [float(idx[(s, "ms_gate", regime)][metric]) - float(idx[(s, "single", regime)][metric])
                for s in seed_subset]

    out.append("")
    out.append("一、MAE 配对 diff（ms−single，负=多尺度优）全样本 vs 剔除 s44 异常点")
    out.append("-" * 74)
    s_all = seeds
    s_clean = [s for s in seeds if s != 44]
    for regime in ("high", "low"):
        for label, ss in (("全5seed", s_all), ("剔s44(4seed)", s_clean)):
            v = diff_series("MAE", regime, ss)
            m, sd, t, p = stat(v)
            wins = sum(1 for x in v if x < 0)
            out.append(f"  {regime:<4s} {label:<14s} mean={m:+.4f} std={sd:.4f} t={t:+.3f} "
                       f"p={p:.5f} 多尺度胜{wins}/{len(v)}")
    out.append("  注: s44 single best_ep=30 卡损失平台(MAE 8.80/7.88)，是已知异常点。")

    out.append("")
    out.append("二、真正的'条件有效性'判据：Δ条件 = diff_high − diff_low（负=高波动下增益更大）")
    out.append("-" * 74)
    for label, ss in (("全5seed", s_all), ("剔s44(4seed)", s_clean)):
        cond = [diff_series("MAE", "high", [s])[0] - diff_series("MAE", "low", [s])[0] for s in ss]
        m, sd, t, p = stat(cond)
        sign = "高波动增益更大" if m < 0 else "低波动增益更大/无差异"
        out.append(f"  {label:<14s} Δ条件={m:+.4f} std={sd:.4f} t={t:+.3f} p={p:.5f} "
                   f"({sum(1 for x in cond if x<0)}/{len(cond)} seed高波动更优) → {sign}")
    out.append("  判据: 只有 Δ条件<0 且 p<0.05，才能说'多尺度在高波动下特别有效'。")
    out.append("  若 Δ条件≈0：多尺度在两种行情下改善幅度相同，不存在行情条件性。")

    out.append("")
    out.append("三、MAPE / 方向准确率 配对（ms−single，负=多尺度优；方向正值=多尺度优）")
    out.append("-" * 74)
    for regime in ("high", "low"):
        for metric, better_sign in (("MAPE", -1), ("Direction_Accuracy", +1)):
            v = diff_series(metric, regime, s_all)
            m, sd, t, p = stat(v)
            wins = sum(1 for x in v if x * better_sign > 0)
            out.append(f"  {regime:<4s} {metric:<19s} mean={m:+.4f} p={p:.5f} 多尺度胜{wins}/5")

    out.append("")
    out.append("四、最终判生死结论")
    out.append("-" * 74)
    mh_all = stat(diff_series("MAE", "high", s_all))
    ml_all = stat(diff_series("MAE", "low", s_all))
    mh_cln = stat(diff_series("MAE", "high", s_clean))
    cond_all = stat([diff_series("MAE", "high", [s])[0] - diff_series("MAE", "low", [s])[0] for s in s_all])
    cond_cln = stat([diff_series("MAE", "high", [s])[0] - diff_series("MAE", "low", [s])[0] for s in s_clean])
    out.append(f"1. 两档单看均未达显著(全5seed high p={mh_all[3]:.3f} / low p={ml_all[3]:.3f})；")
    out.append(f"   剔除 s44 后增益大幅缩水(high {mh_all[0]:+.3f}→{mh_cln[0]:+.3f})，与门控实验同样的单点依赖模式。")
    out.append(f"2. 条件有效性判据 Δ条件: 全样本 {cond_all[0]:+.4f}(p={cond_all[3]:.3f})、"
               f"剔s44 {cond_cln[0]:+.4f}(p={cond_cln[3]:.3f}) —— 高波动下并无更大增益。")
    out.append("3. MAPE 与方向准确率同样无稳健的行情条件差异。")
    out.append("")
    out.append("   → 判定：未找到'多尺度在高波动行情下特别有效'的证据。真正的改善来源与门控实验一致")
    out.append("     （s44 单尺度卡平台虚增 + 5/5 一致的弱趋势），而非行情条件性。")
    out.append("   → 建议：阶段四整体停止投入，降级为探索性分析/附录；论文重心回到阶段三 SSL 主线。")
    out.append("   → 若坚持保留多尺度：如实写'在高/低波动下均有小幅但不显著的 MAE 改善，")
    out.append("     无证据表明其在特定行情下更有效'，并报告 s44 敏感性。")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\n[done] {OUT}")


if __name__ == "__main__":
    main()
