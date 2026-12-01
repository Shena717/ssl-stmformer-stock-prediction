"""阶段三股票池定义：24 只 A 股行业龙头，按 6 大板块分组。

选股原则：
- 全部 2020-01-01 前上市，避免对齐取交集时砍掉其他股票的历史数据；
- 流动性好、行业代表性强的龙头，使相关性邻接矩阵与 DTW 长程掩码更有意义；
- 每个板块 4 只，便于阶段三做「板块内 vs 板块间」联动建模的分组验证。

顺序即数据张量中节点的顺序（第 i 列对应 SYMBOLS[i]），务必保持稳定。
"""
from __future__ import annotations

SECTORS = {
    "银行金融": ["000001", "600036", "601318", "600030"],  # 平安银行/招商银行/中国平安/中信证券
    "白酒消费": ["600519", "000858", "000568", "600809"],  # 贵州茅台/五粮液/泸州老窖/山西汾酒
    "医药医疗": ["600276", "300760", "000538", "603259"],  # 恒瑞医药/迈瑞医疗/云南白药/药明康德
    "新能源": ["300750", "002594", "601012", "300274"],    # 宁德时代/比亚迪/隆基绿能/阳光电源
    "科技电子": ["002415", "000725", "002230", "002049"],  # 海康威视/京东方A/科大讯飞/紫光国微
    "地产周期": ["000002", "600028", "601899", "600900"],  # 万科A/中国石化/紫金矿业/长江电力
}

# 节点顺序：按板块分组顺序展开
SYMBOLS = [sym for syms in SECTORS.values() for sym in syms]

# 每只股票所属板块（与 SYMBOLS 顺序一致）
SECTORS_OF = [sector for sector, syms in SECTORS.items() for _ in syms]

# 反查表
SECTOR_OF = {sym: sector for sector, syms in SECTORS.items() for sym in syms}

SECTOR_IDS = {sector: i for i, sector in enumerate(SECTORS)}
SECTOR_LABELS = [SECTOR_IDS[s] for s in SECTORS_OF]

if __name__ == "__main__":
    print(f"股票池 {len(SYMBOLS)} 只，{len(SECTORS)} 个板块：")
    for sector, syms in SECTORS.items():
        print(f"  {sector}: {', '.join(syms)}")
