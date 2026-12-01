import csv, math

ROOT = r"D:\keyanshixvn\stock_prediction\results"

def read_csv(path):
    d = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            d[(int(row["seed"]), row["group"])] = row
    return d

new = read_csv(ROOT + r"\compare_ms_e80fix.csv")
old = read_csv(ROOT + r"\compare_ms_e40s20.csv")
seeds = [49, 52, 60]

out = []
out.append("聚焦验证：3 个 40ep '崩溃点' 延长到 80ep 的修复效果")
out.append("=" * 72)
out.append("口径: 24 只 / 全监督 / seed 49,52,60 / single vs ms_gate；唯一变量=训练 epoch(40→80)。")
out.append("")
out.append("一、修复前后对比（MAE，元）—— 40ep 灾难值是否消失")
out.append("-" * 72)
out.append(f"{'seed':>5} {'组':>8} {'40ep MAE':>10} {'80ep MAE':>10} {'变化':>10} {'状态'}")
for s in seeds:
    for g in ["single", "ms_gate"]:
        a = float(old[(s, g)]["MAE"])
        b = float(new[(s, g)]["MAE"])
        state = "崩溃→正常" if a > 10 else ("偏低" if b < 6 else "正常")
        out.append(f"{s:>5} {g:>8} {a:>10.2f} {b:>10.2f} {b-a:>+10.2f}  {state}")
out.append("")
out.append("二、80ep 下配对统计（n=3，diff=single−ms_gate，正=多尺度优）")
out.append("-" * 72)
diffs = [float(new[(s, "single")]["MAE"]) - float(new[(s, "ms_gate")]["MAE"]) for s in seeds]
n = len(diffs)
mean = sum(diffs) / n
var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
sd = math.sqrt(var)
se = sd / math.sqrt(n)
t = mean / se if se > 0 else float("inf")
out.append("  逐 seed diff: " + ", ".join(f"s{s}={d:+.4f}" for s, d in zip(seeds, diffs)))
out.append(f"  均值 diff={mean:+.4f} 元, sd={sd:.4f}, {sum(d>0 for d in diffs)}/{n} seed 多尺度优")
out.append(f"  配对 t={t:.3f} (df={n-1}) —— n=3 极小样本, 此检验不足以判定显著, 仅作参考。")
out.append("")
out.append("三、关键发现")
out.append("-" * 72)
out.append("1. 三个 40ep '崩溃点' 全部恢复: s52 ms_gate 27.34→4.01, s60 ms_gate 12.78→5.34, s49 single 亦回到 5.36。")
out.append("   → 再次证明 40ep 的灾难值是'损失平台未突破 + 训练截断'的伪失败, 非梯度崩溃/门控失败。")
out.append("2. 修复后并非多尺度全胜: s52 多尺度明显优(4.01 vs 4.88), s49 多尺度优(4.65 vs 5.36),")
out.append("   但 s60 多尺度反而略逊(5.34 vs 4.87)。均值 diff=+0.37 元但 n=3 不显著。")
out.append("3. 结论修正: '延长 epoch 能消除伪崩溃'成立; 但正常收敛后多尺度是否稳定优于单尺度,")
out.append("   仍需全样本 20 seed @ 80ep 重跑才能定论 —— 这是下一步。")
out.append("")
out.append("四、论文表述建议")
out.append("-" * 72)
out.append("稳定性分析一节可写: '初步 40 epoch 实验中少数 seed 出现训练损失平台未突破导致的")
out.append("高误差, 经逐 epoch 诊断确认为训练预算不足(非梯度/数值问题); 延长至 80 epoch 后")
out.append("全部恢复至正常误差水平。' 不宜用 n=3 的聚焦验证宣称多尺度显著更优。")
out.append("")
out.append("注: 本文件由 finish_e80fix.py 自动生成; 数据源 compare_ms_e80fix.csv / compare_ms_e40s20.csv。")

path = ROOT + r"\compare_ms_e80fix_paired.txt"
with open(path, "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print("written:", path)
