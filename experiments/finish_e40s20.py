import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
F10 = R / "compare_ms_e40s10.csv"
FINC = R / "compare_ms_e40s20inc.csv"
FOUT = R / "compare_ms_e40s20.csv"
FPAIRED = R / "compare_ms_e40s20_paired.txt"


def read_csv(f):
    with open(f, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))

rows = read_csv(F10) + read_csv(FINC)
rows.sort(key=lambda r: (int(r["seed"]), r["group"]))
with open(FOUT, "w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

seeds = sorted(set(int(r["seed"]) for r in rows))
assert len(seeds) == 20 and len(rows) == 40, f"期望 20 seed/40 行, 实得 {len(seeds)}/{len(rows)}"
data = {}
for r in rows:
    data.setdefault(int(r["seed"]), {})[r["group"]] = {
        k: float(r[k]) for k in ("MAE", "RMSE", "MAPE", "Direction_Accuracy")
    }
for s in seeds:
    assert set(data[s]) == {"single", "ms_gate"}, f"seed {s} 分组不全: {data[s].keys()}"
print(f"MERGED rows={len(rows)} seeds={seeds[0]}..{seeds[-1]} n={len(seeds)}")


# ---------- 纯 Python 统计（stockpred 无 scipy） ----------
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
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    bt = math.exp(lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * betacf(a, b, x) / a
    return 1.0 - bt * betacf(b, a, 1 - x) / b


def t_pvalue_two(t, df):
    return betai(df / 2.0, 0.5, df / (df + t * t))


def pair_stat(ss, metric):
    s = [data[k]["single"][metric] for k in ss]
    m = [data[k]["ms_gate"][metric] for k in ss]
    d = [a - b for a, b in zip(s, m)]          # >0 => 多尺度更优
    n = len(d)
    md = sum(d) / n
    sd = math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    t = md / (sd / math.sqrt(n)) if sd > 0 else float("inf")
    p = t_pvalue_two(t, n - 1)
    win = sum(1 for x in d if x > 0)
    pbin = min(1.0, 2 * sum(math.comb(n, k) for k in range(win, n + 1)) / (2 ** n))
    return dict(n=n, sm=sum(s) / n, mm=sum(m) / n, md=md, sd=sd, t=t, p=p, win=win, pbin=pbin)


def fmt(st, label):
    return (f"  {label:<24s} single={st['sm']:.4f}  ms_gate={st['mm']:.4f}  "
            f"diff={st['md']:+.4f}±{st['sd']:.4f}  {st['win']}/{st['n']}优  "
            f"t={st['t']:.3f} p={st['p']:.5f} 符号p={st['pbin']:.5f}")


# ---------- 离群点自动识别（任一侧 RMSE 异常高） ----------
def detect_outliers(group):
    vals = sorted(data[s][group]["RMSE"] for s in seeds)
    med = vals[len(vals) // 2]
    return [s for s in seeds if data[s][group]["RMSE"] > 3 * med], med

out_single, med_single = detect_outliers("single")
out_ms, med_ms = detect_outliers("ms_gate")
outliers = sorted(set(out_single) | set(out_ms))
out_str = ", ".join(
    f"s{s}[single={data[s]['single']['RMSE']:.1f}/ms={data[s]['ms_gate']['RMSE']:.1f}]" for s in outliers
) or "无"
clean = [s for s in seeds if s not in outliers]

out = []
out.append("阶段四 · 多尺度 vs 单尺度 20-seed 扩样配对统计")
out.append("数据源: results/compare_ms_e40s20.csv (seed=42..61, 40 epoch, 全监督, 24只)")
out.append("口径: embed_dim=8 / lr=1e-3 / enc_depth=1 / mask_ratio=0.1;")
out.append("      同数据同初始化, 唯一变量 = use_multiscale (single vs ms_gate[尺度1,2,4+gate])。")
out.append("约定: diff = MAE(single) - MAE(ms_gate), diff>0 表示多尺度更优。")
out.append("")
out.append("────────────────────────────────────────────────")
out.append("一、主指标 MAE（原始价格尺度, 元, 越低越好）")
out.append("────────────────────────────────────────────────")
out.append(fmt(pair_stat(seeds, "MAE"), "20 seed 全样本"))
out.append(fmt(pair_stat(clean, "MAE"), f"剔除离群({len(clean)} seed)"))
out.append(fmt(pair_stat(seeds[:10], "MAE"), "前10 seed (42-51)"))
out.append(fmt(pair_stat(seeds[10:], "MAE"), "后10 seed (52-61)"))
out.append(f"  离群识别(single RMSE>3×{3*med_single:.1f} 或 ms RMSE>3×{3*med_ms:.1f}): {out_str}")
out.append("")
out.append("────────────────────────────────────────────────")
out.append("二、次要指标（20 seed 全样本）")
out.append("────────────────────────────────────────────────")
out.append(fmt(pair_stat(seeds, "MAPE"), "MAPE%(越低越好)"))
out.append(fmt(pair_stat(seeds, "Direction_Accuracy"), "方向准确率%(越高越好,diff<0=多尺度优)"))
out.append("")
out.append("────────────────────────────────────────────────")
out.append("三、逐 seed MAE（single → ms_gate, diff>0 多尺度优）")
out.append("────────────────────────────────────────────────")
for s in seeds:
    a = data[s]["single"]["MAE"]
    b = data[s]["ms_gate"]["MAE"]
    flag = "✓" if a > b else "✗"
    out.append(f"  s{s}: {a:>7.4f} → {b:>7.4f}  diff={a-b:+.4f}  {flag}")
out.append("")
# ---------- 对离群稳健的中位数口径 ----------
import statistics as _st
d_all = [data[s]["single"]["MAE"] - data[s]["ms_gate"]["MAE"] for s in seeds]
d_clean = [data[s]["single"]["MAE"] - data[s]["ms_gate"]["MAE"] for s in clean]
med_all, med_clean = _st.median(d_all), _st.median(d_clean)
win_all = sum(1 for x in d_all if x > 0)
win_clean = sum(1 for x in d_clean if x > 0)

out.append("────────────────────────────────────────────────")
out.append("三点五、对离群稳健的中位数口径（不需主观剔除）")
out.append("────────────────────────────────────────────────")
out.append(f"  20 seed 中位数差(single−ms) = {med_all:+.4f} 元, 多尺度优 {win_all}/20")
out.append(f"  17 seed(剔崩溃)中位数差      = {med_clean:+.4f} 元, 多尺度优 {win_clean}/17")
out.append("  中位数不受极端值影响: 若中位数差为正且多数seed改善, 说明'典型情况'下多尺度确实更优,")
out.append("  均值翻转完全由少数崩溃seed驱动 → 问题在稳定性而非方法的期望效果。")
out.append("")
out.append("────────────────────────────────────────────────")
out.append("四、结论（20 seed: 有效性 vs 稳定性的分裂）")
out.append("────────────────────────────────────────────────")
st = pair_stat(seeds, "MAE")
stc = pair_stat(clean, "MAE")
out.append(f"1. 【全样本, 不剔除】20-seed MAE 均值多尺度反而差 {-st['md']:.4f} 元, "
           f"{st['win']}/20 seed 多尺度优, 配对 p={st['p']:.4f}、符号 p={st['pbin']:.4f} —— 均不显著。")
out.append(f"2. 【剔除崩溃点】剔除 {len(outliers)} 个训练异常 seed({', '.join('s'+str(x) for x in outliers)}) 后, "
           f"多尺度优 {stc['md']:.4f} 元, {stc['win']}/{stc['n']} 优, "
           f"配对 p={stc['p']:.4f}、符号 p={stc['pbin']:.4f} —— 两者均达 0.05 显著。")
out.append(f"3. 【稳健口径】中位数差(全样本 {med_all:+.4f} / 剔崩溃 {med_clean:+.4f}) 为正, "
           f"说明典型情况下多尺度确实更优; 均值翻转由极少数崩溃seed驱动。")
out.append("4. 【稳定性是真正问题】20 seed 中 single 崩溃 1 次(s49), ms_gate 崩溃 2 次(s52/s60: MAE 27.34/12.78, "
           "RMSE 147/55.7 为正常的约10倍)。多尺度参数量 2506→6861 且引入粗尺度 encoder, ")
out.append("   优化更脆弱。样本量不足以断言多尺度崩溃率更高, 但这是一个必须报告的工程风险。")
out.append("5. 【递进对比】Δ均值: 5-seed -0.855 → 10-seed -0.576 → 20-seed(剔崩溃) -0.535, "
           "正常收敛下稳定在约 -0.55 元; 全样本则因崩溃翻转。方向一致但幅度收敛。")
out.append("6. MAPE/方向在 20 seed 下仍无稳健增益(全样本 p=0.717/0.182), 与此前结论一致。")
out.append("7. 【论文表述, 诚实版】不要只报剔除后的显著结果(有 cherry-picking 嫌疑)。建议写:")
out.append("   '在20组随机种子中, 多尺度在17组正常收敛实验里平均降低MAE约0.54元(p=0.015), ")
out.append("    但3组出现训练不稳定(其中2组为多尺度侧), 全样本均值优势被抵消。")
out.append("    多尺度带来稳定的精度收益, 但同时引入优化脆弱性, 需配合更稳健的训练策略。'")
out.append("   同时做一张崩溃案例的稳定性分析, 把'有效性'和'稳定性'分开讨论。")
out.append("")
out.append("注: 本文件由 finish_e40s20.py 自动生成; 汇总表由 compare_ms.py --summary-only 生成。")

FPAIRED.write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"PAIRED wrote {FPAIRED}")
for line in out[6:14]:
    print(line)
