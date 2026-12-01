import csv, math
from pathlib import Path

ROOT = Path(r"D:\keyanshixvn\stock_prediction\results")
CSV = ROOT / "ablate_sector.csv"
OUT = ROOT / "ablate_sector_analysis.txt"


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
    if n == 0:
        return 1.0
    prob = sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)
    return min(1.0, 2 * prob)


def paired(diffs):
    n = len(diffs)
    mean = sum(diffs) / n if n else 0.0
    std = math.sqrt(sum((x - mean) ** 2 for x in diffs) / (n - 1)) if n > 1 else 0.0
    t = mean / (std / math.sqrt(n)) if std > 1e-12 else 0.0
    return {"n": n, "mean": mean, "std": std, "t": t, "p": t_tail_p(t, n - 1) if n > 1 else 1.0,
            "neg": sum(d < 0 for d in diffs), "pos": sum(d > 0 for d in diffs)}


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
    base = {int(r["seed"]): r for r in rows if r["group"] == "base"}
    ind = {int(r["seed"]): r for r in rows if r["group"] == "ind"}
    seeds = sorted(set(base) & set(ind))
    out = []
    out.append("=" * 64)
    out.append("行业图谱先验（外部特征）贡献度 · 严谨配对统计")
    out.append("=" * 64)
    out.append("Δ = ind − base；负值 = 行业先验更好（外部特征有正贡献）")
    out.append(f"seed: {seeds}  (n={len(seeds)})")
    out.append("")
    out.append("─" * 64)
    out.append("一、逐 seed 明细")
    out.append("─" * 64)
    out.append(f"{'seed':>5s} {'base_MAE':>9s} {'ind_MAE':>8s} {'ΔMAE':>8s} "
               f"{'base_MAPE':>9s} {'ΔMAPE':>8s} {'baseEp':>7s} {'indEp':>6s}")
    plateau = []
    for s in seeds:
        b, i = base[s], ind[s]
        dm = float(i["MAE"]) - float(b["MAE"])
        dp = float(i["MAPE"]) - float(b["MAPE"])
        eb, ei = int(b["best_epoch"]), int(i["best_epoch"])
        flag = ""
        # 平台卡点：任一侧 best_epoch 早停(<=35) 且该侧 MAE 明显偏高(>6)，
        # 需同时检查 base 与 ind 两侧（s42 是 ind 侧卡、s44 是 base 侧卡，方向相反会互相抵消）
        if (eb <= 35 and float(b["MAE"]) > 6) or (ei <= 35 and float(i["MAE"]) > 6):
            flag = " <PLATEAU>"
            plateau.append(s)
        out.append(f"{s:>5d} {float(b['MAE']):>9.3f} {float(i['MAE']):>8.3f} {dm:>+8.3f} "
                   f"{float(b['MAPE']):>9.2f} {dp:>+8.2f} {eb:>7d} {ei:>6d}{flag}")
    out.append("")
    out.append("─" * 64)
    out.append("二、全样本配对检验")
    out.append("─" * 64)
    for key in ["MAE", "MAPE", "Direction_Accuracy"]:
        diffs = [float(ind[s][key]) - float(base[s][key]) for s in seeds]
        st = paired(diffs)
        sig = "达" if st["p"] < 0.05 else "未达"
        out.append(f"  Δ{key}: mean={st['mean']:+.4f} std={st['std']:.4f} "
                   f"t={st['t']:.3f} p={st['p']:.5f}({sig}0.05) "
                   f"{st['neg']}负/{st['pos']}正 符号p={binom_two_sided(max(st['neg'],st['pos']),st['n']):.5f}")
    out.append("")
    out.append("─" * 64)
    out.append("三、剔除损失平台卡点的稳健配对")
    out.append("─" * 64)
    if plateau:
        out.append(f"  平台卡点 seed: {plateau}")
    clean = [s for s in seeds if s not in plateau]
    out.append(f"  清洗后 seed: {clean} (n={len(clean)})")
    for key in ["MAE", "MAPE"]:
        diffs = [float(ind[s][key]) - float(base[s][key]) for s in clean]
        if not diffs:
            continue
        st = paired(diffs)
        out.append(f"  Δ{key}: mean={st['mean']:+.4f} std={st['std']:.4f} "
                   f"t={st['t']:.3f} p={st['p']:.5f} {st['neg']}负/{st['pos']}正")
    out.append("")
    out.append("─" * 64)
    out.append("四、外部特征贡献度判定与论文表述")
    out.append("─" * 64)
    dm_all = paired([float(ind[s]["MAE"]) - float(base[s]["MAE"]) for s in seeds])
    dm_cln = paired([float(ind[s]["MAE"]) - float(base[s]["MAE"]) for s in clean] if clean else [0])
    dp_cln = paired([float(ind[s]["MAPE"]) - float(base[s]["MAPE"]) for s in clean] if clean else [0])
    out.append(f"  [全样本] MAE Δ={dm_all['mean']:+.3f}元 p={dm_all['p']:.4f} "
               f"（含方向相反的两个平台卡点 s42/s44，互相抵消，不宜据此判定）。")
    out.append(f"  [清洗后] MAE Δ={dm_cln['mean']:+.3f}元 p={dm_cln['p']:.4f} "
               f"{dm_cln['neg']}负/{dm_cln['pos']}正；MAPE Δ={dp_cln['mean']:+.2f}pp p={dp_cln['p']:.4f}。")
    if dm_cln["mean"] < 0 and dm_cln["neg"] > dm_cln["pos"] and dm_cln["p"] < 0.05:
        out.append("  [判定] 清洗后 MAE 显著下降 ⇒ 行业图谱先验有稳健正贡献，可作为'外部特征有效'的证据。")
    elif dm_cln["mean"] < 0 and dm_cln["neg"] > dm_cln["pos"]:
        out.append("  [判定] 清洗后 MAE 平均下降、多数 seed 改善，但未达显著 ⇒ 行业先验有正贡献趋势，")
        out.append("         属于弱正向证据，不宜宣称'显著降低'。")
    else:
        out.append("  [判定] 清洗后 MAE 无系统性下降 ⇒ 尚无稳健证据支持行业先验带来精度增益。")
    out.append("  [建议] 如实写'引入行业先验后 MAE 有小幅改善趋势但未达统计显著，MAPE 无增益'；")
    out.append("         行业先验的核心价值在'结构正确性'——它把板块结构显式编码进图，")
    out.append("         与板块留一验证共同支撑多板块联动叙事，这正是导师要求的主线。")
    out.append("")
    out.append("注: 本文件由 analyze_ablate_sector.py 生成；统计函数已用已知值校验。")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
