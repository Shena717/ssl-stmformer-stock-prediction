import csv, math
from pathlib import Path

ROOT = Path(r"D:\keyanshixvn\stock_prediction\results")
CSV = ROOT / "ablate_long.csv"
OUT = ROOT / "ablate_long_analysis.txt"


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
        if abs(d) < FPMIN:
            d = FPMIN
        d = 1.0 / d
        h = d
        for m in range(1, MAXIT + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN:
                d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN:
                c = FPMIN
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN:
                d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN:
                c = FPMIN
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


def binom_two_sided(k, n):
    """符号检验：k 个同号 / n 个中，双侧 p。"""
    if n == 0:
        return 1.0
    c = lambda a, b: math.comb(a, b)
    prob = sum(c(n, i) for i in range(k, n + 1)) / (2 ** n)
    return min(1.0, 2 * prob)


def paired_test(diffs):
    """输入 Δ 列表，返回均值/标准差/t/p/同号计数。"""
    n = len(diffs)
    if n < 2:
        return {"n": n, "mean": sum(diffs) / n if n else 0.0, "std": 0.0,
                "t": 0.0, "p": 1.0, "pos": sum(d > 0 for d in diffs), "neg": sum(d < 0 for d in diffs)}
    mean = sum(diffs) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in diffs) / (n - 1))
    t = mean / (std / math.sqrt(n)) if std > 1e-12 else (float("inf") if mean != 0 else 0.0)
    p = t_tail_p(t, n - 1)
    return {"n": n, "mean": mean, "std": std, "t": t, "p": p,
            "pos": sum(d > 0 for d in diffs), "neg": sum(d < 0 for d in diffs)}


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
    full = {int(r["seed"]): r for r in rows if r["group"] == "full"}
    nolong = {int(r["seed"]): r for r in rows if r["group"] == "no_long"}
    seeds = sorted(set(full) & set(nolong))
    out = []
    out.append("=" * 64)
    out.append("long 长程纠缠掩码（跨板块联动）因果消融 · 严谨配对统计")
    out.append("=" * 64)
    out.append("Δ = no_long − full；正值 = 去掉 long 后更差 = long 有正贡献")
    out.append(f"seed: {seeds}  (n={len(seeds)})")
    out.append("")

    # 逐 seed 明细
    out.append("─" * 64)
    out.append("一、逐 seed 明细")
    out.append("─" * 64)
    out.append(f"{'seed':>5s} {'full_MAE':>9s} {'noLong_MAE':>10s} {'ΔMAE':>8s} "
               f"{'full_MAPE':>9s} {'ΔMAPE':>8s} {'fullEp':>7s} {'noLongEp':>8s}")
    epistalls = []
    for s in seeds:
        f, nl = full[s], nolong[s]
        dmae = float(nl["MAE"]) - float(f["MAE"])
        dmape = float(nl["MAPE"]) - float(f["MAPE"])
        bep_f, bep_nl = int(f["best_epoch"]), int(nl["best_epoch"])
        # 平台卡点：best_epoch 明显偏小(<=35) 且该组 MAE 明显偏高(>8)
        flag = ""
        if (bep_f <= 35 and float(f["MAE"]) > 8) or (bep_nl <= 35 and float(nl["MAE"]) > 8):
            flag = " <PLATEAU>"
            epistalls.append(s)
        out.append(f"{s:>5d} {float(f['MAE']):>9.3f} {float(nl['MAE']):>10.3f} {dmae:>+8.3f} "
                   f"{float(f['MAPE']):>9.2f} {dmape:>+8.2f} {bep_f:>7d} {bep_nl:>8d}{flag}")
    out.append("")

    # 三个指标全样本配对
    out.append("─" * 64)
    out.append("二、全样本配对检验")
    out.append("─" * 64)
    for key, unit in [("MAE", "元"), ("MAPE", "pp"), ("Direction_Accuracy", "pp")]:
        diffs = [float(nolong[s][key]) - float(full[s][key]) for s in seeds]
        st = paired_test(diffs)
        pstr = f"{st['p']:.5f}" if st['p'] == st['p'] else "nan"
        sig = "达" if st["p"] < 0.05 else "未达"
        out.append(f"  Δ{key}: mean={st['mean']:+.4f}{unit} std={st['std']:.4f} "
                   f"t={st['t']:.3f} df={st['n']-1} p={pstr}({sig}0.05) "
                   f"{st['pos']}正/{st['neg']}负 符号p={binom_two_sided(max(st['pos'],st['neg']),st['n']):.5f}")
    out.append("")

    # 剔平台卡点敏感性
    out.append("─" * 64)
    out.append("三、剔除损失平台卡点的稳健配对")
    out.append("─" * 64)
    if epistalls:
        out.append(f"  识别到平台卡点 seed: {epistalls}")
    clean = [s for s in seeds if s not in epistalls]
    out.append(f"  清洗后 seed: {clean} (n={len(clean)})")
    for key, unit in [("MAE", "元"), ("MAPE", "pp")]:
        diffs = [float(nolong[s][key]) - float(full[s][key]) for s in clean]
        if not diffs:
            continue
        st = paired_test(diffs)
        pstr = f"{st['p']:.5f}" if st['p'] == st['p'] else "nan"
        out.append(f"  Δ{key}: mean={st['mean']:+.4f}{unit} std={st['std']:.4f} "
                   f"t={st['t']:.3f} p={pstr} {st['pos']}正/{st['neg']}负")
    out.append("")

    # 结论
    out.append("─" * 64)
    out.append("四、联动因果贡献判定与论文表述")
    out.append("─" * 64)
    dmae = paired_test([float(nolong[s]["MAE"]) - float(full[s]["MAE"]) for s in seeds])
    dmape = paired_test([float(nolong[s]["MAPE"]) - float(full[s]["MAPE"]) for s in clean] if clean else [0])
    if dmae["mean"] > 0 and dmae["pos"] > dmae["neg"]:
        out.append("  [方向] 去掉 long 后 MAE 平均上升、多数 seed 变差 ⇒ long 长程纠缠")
        out.append("         对预测有正向贡献，可作为'跨板块联动有效'的因果证据。")
    else:
        out.append("  [方向] 去掉 long 后 MAE 未系统性变差 ⇒ 尚无证据支持 long 的")
        out.append("         独立因果贡献，需如实报告为'联动机制未体现稳健增益'。")
    out.append(f"  [强度] MAE Δ={dmae['mean']:+.3f}元 p={dmae['p']:.4f}；"
               f"清洗后 MAPE Δ={dmape['mean']:+.2f}pp p={dmape['p']:.4f}。")
    out.append("  [建议] 若 p<0.05 写'移除长程纠缠掩码显著恶化预测，证明跨板块联动有效'；")
    out.append("         否则写'长程掩码移除后指标变化不显著'并报告敏感性，保持诚实。")
    out.append("  [提醒] 板块留一验证(sector_cv)是'联动存在性'的独立证据，可与本消融互补：")
    out.append("         留一证明'板块间确实有可迁移信息'，本消融证明'long 机制是否承载了它'。")
    out.append("")
    out.append("注: 本文件由 analyze_ablate_long.py 生成；统计函数与历史实验同款且已用已知值校验。")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\n[done] {OUT}")


if __name__ == "__main__":
    main()
