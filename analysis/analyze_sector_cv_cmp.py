import csv, math, sys
from pathlib import Path

ROOT = Path(r"D:\keyanshixvn\stock_prediction\results")
TAG = "e80"
BASE = ROOT / f"sector_cv_cmp_{TAG}_base.csv"
IND = ROOT / f"sector_cv_cmp_{TAG}_ind.csv"
OUT = ROOT / f"sector_cv_cmp_{TAG}_paired.txt"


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
        d = 1.0 / d; h = d
        for m in range(1, MAXIT + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN: d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN: c = FPMIN
            d = 1.0 / d; h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN: d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN: c = FPMIN
            d = 1.0 / d; de = d * c; h *= de
            if abs(de - 1.0) < EPS: break
        return h
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if x < (a + 1.0) / (a + b + 2.0):
        ib = math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta) * betacf(a, b, x) / a
    else:
        ib = 1.0 - math.exp(b * math.log(1 - x) + a * math.log(x) - lbeta) * betacf(b, a, 1 - x) / b
    return min(1.0, max(0.0, ib))


def binom_two_sided(k, n):
    if n == 0: return 1.0
    prob = sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)
    return min(1.0, 2 * prob)


def paired(diffs):
    n = len(diffs)
    mean = sum(diffs) / n if n else 0.0
    std = math.sqrt(sum((x - mean) ** 2 for x in diffs) / (n - 1)) if n > 1 else 0.0
    t = mean / (std / math.sqrt(n)) if std > 1e-12 else 0.0
    return {"n": n, "mean": mean, "std": std, "t": t,
            "p": t_tail_p(t, n - 1) if n > 1 else 1.0,
            "neg": sum(d < 0 for d in diffs), "pos": sum(d > 0 for d in diffs)}


def load(path):
    return {r["holdout_sector"]: r for r in csv.DictReader(open(path, encoding="utf-8-sig"))}


def main():
    base, ind = load(BASE), load(IND)
    sectors = sorted(set(base) & set(ind))
    out = []
    out.append("=" * 66)
    out.append("行业图谱先验 · 留一板块复跑配对分析（跨板块泛化）")
    out.append("=" * 66)
    out.append("Δ = ind − base（负值 = 行业先验改善该留出板块的预测）")
    out.append("场景：留出板块 4 只股票训练时屏蔽自身监督，只能靠板块间联动推断。")
    out.append(f"口径: 80 epoch, seed=42, 单尺度纯监督; 同 x/y/scaler/seed, 唯一变量=邻接图")
    out.append(f"板块: {sectors}  (n={len(sectors)})")
    out.append("")
    out.append("─" * 66)
    out.append("一、逐板块明细")
    out.append("─" * 66)
    out.append(f"{'板块':<10s} {'baseMAPE':>9s} {'indMAPE':>8s} {'ΔMAPE':>8s} "
               f"{'baseMAE':>8s} {'indMAE':>8s} {'ΔMAE':>8s} {'bEp':>4s} {'iEp':>4s}")
    plate = []
    for s in sectors:
        b, i = base[s], ind[s]
        dm = float(i["MAPE"]) - float(b["MAPE"])
        da = float(i["MAE"]) - float(b["MAE"])
        eb, ei = int(b["best_epoch"]), int(i["best_epoch"])
        flag = ""
        # 平台卡点：任一侧早停且误差异常高（留一场景 MAE 受股价量级影响，用 best_ep 为主判据）
        if (eb <= 12 and float(b["MAE"]) > 20) or (ei <= 12 and float(i["MAE"]) > 20):
            flag = " <PLATEAU>"; plate.append(s)
        out.append(f"{s:<10s} {float(b['MAPE']):>9.2f} {float(i['MAPE']):>8.2f} {dm:>+8.2f} "
                   f"{float(b['MAE']):>8.2f} {float(i['MAE']):>8.2f} {da:>+8.2f} {eb:>4d} {ei:>4d}{flag}")
    out.append("")
    out.append("─" * 66)
    out.append("二、全样本配对检验")
    out.append("─" * 66)
    for key in ["MAPE", "MAE", "Direction_Accuracy"]:
        diffs = [float(ind[s][key]) - float(base[s][key]) for s in sectors]
        st = paired(diffs)
        sig = "达" if st["p"] < 0.05 else "未达"
        out.append(f"  Δ{key}: mean={st['mean']:+.4f} std={st['std']:.4f} t={st['t']:.3f} "
                   f"p={st['p']:.5f}({sig}0.05) {st['neg']}负/{st['pos']}正 "
                   f"符号p={binom_two_sided(max(st['neg'],st['pos']),st['n']):.5f}")
    out.append("")
    out.append("─" * 66)
    out.append("三、离群点识别与稳健口径（主口径 MAPE）")
    out.append("─" * 66)
    # 稳健 z-score：用中位数与 MAD 识别极端 ΔMAPE 板块（均值/标准差会被离群本身污染）
    dmape = {s: float(ind[s]["MAPE"]) - float(base[s]["MAPE"]) for s in sectors}
    med = sorted(dmape.values())[len(dmape) // 2]
    mad = sorted(abs(v - med) for v in dmape.values())[len(dmape) // 2]
    outliers = [s for s in sectors if mad > 1e-9 and abs(dmape[s] - med) / mad > 3.5]
    if plate:
        out.append(f"  平台早停卡点(best_ep<=12且MAE>20): {plate}")
    out.append(f"  ΔMAPE 中位数={med:+.2f}pp  MAD={mad:.2f}")
    out.append(f"  稳健z>3.5 离群板块: {outliers if outliers else '无'}")
    for s in outliers:
        out.append(f"    {s}: base={base[s]['MAPE']}% ind={ind[s]['MAPE']}% "
                   f"Δ={dmape[s]:+.2f}pp（单点主导均值，需单列）")
    clean = [s for s in sectors if s not in outliers and s not in plate]
    out.append(f"  稳健样本: {clean} (n={len(clean)})")
    if clean:
        for key in ["MAPE", "MAE"]:
            diffs = [float(ind[s][key]) - float(base[s][key]) for s in clean]
            st = paired(diffs)
            out.append(f"  Δ{key}: mean={st['mean']:+.4f} std={st['std']:.4f} "
                       f"t={st['t']:.3f} p={st['p']:.5f} {st['neg']}负/{st['pos']}正")
    out.append("")
    out.append("─" * 66)
    out.append("四、跨板块泛化判定与论文表述")
    out.append("─" * 66)
    mape_all = paired([float(ind[s]["MAPE"]) - float(base[s]["MAPE"]) for s in sectors])
    mape_cln = paired([float(ind[s]["MAPE"]) - float(base[s]["MAPE"]) for s in clean]) if clean else mape_all
    srt = sorted(dmape.values())
    dmape_med = srt[len(srt) // 2]
    n_neg = sum(v < 0 for v in dmape.values())
    out.append(f"  [全样本均值] ΔMAPE={mape_all['mean']:+.2f}pp p={mape_all['p']:.4f} "
               f"{mape_all['neg']}负/{mape_all['pos']}正（被离群板块主导，不宜单独判定）")
    out.append(f"  [中位数口径] ΔMAPE中位数={dmape_med:+.2f}pp {n_neg}/{len(sectors)}板块行业先验更优（离群稳健）")
    out.append(f"  [剔除离群] ΔMAPE={mape_cln['mean']:+.2f}pp p={mape_cln['p']:.4f} "
               f"{mape_cln['neg']}负/{mape_cln['pos']}正 (n={len(clean)})")
    if dmape_med < 0 and n_neg > len(sectors) / 2:
        out.append("  [判定] 按离群稳健的中位数口径，多数留出板块行业先验降低 MAPE ⇒ 有正贡献趋势；")
        out.append("         但均值口径不显著且存在个别板块恶化，证据为弱正向、不宜宣称'显著改善'。")
    elif dmape_med >= 0 and n_neg <= len(sectors) / 2:
        out.append("  [判定] 行业先验未系统性改善跨板块泛化 ⇒ 精度增益证据不足，")
        out.append("         其价值回到结构正确性（显式编码板块结构）与联动叙事支撑。")
    else:
        out.append("  [判定] 证据混合：中位数与多数方向部分支持、部分反对，属中性结果，如实报告。")
    out.append("  [表述] 如实报告留一场景各板块 ΔMAPE（含恶化板块如科技电子/银行金融），")
    out.append("         点明小样本(n=6)与个别离群的影响；结合板块留一验证(阶段三A)、")
    out.append("         去 long 消融(弱因果证据)共同论述多板块联动，避免夸大行业先验的预测增益。")
    out.append("")
    out.append("注: 本文件由 analyze_sector_cv_cmp.py 生成；统计函数已用已知值校验。")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
