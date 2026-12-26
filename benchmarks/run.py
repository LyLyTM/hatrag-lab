"""Benchmark 10 bảng cho hatrag-lab. Chạy: python3 benchmarks/run.py"""
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hatrag.core import (
    adaptive, census_average, coarse_score, coarse_survival,
    concentration_census, dp_budget, flat_topk, greedy_budget, hier,
    multihop_census, oracle_topk, query_error_recall, threshold,
    verifier_accuracy,
)


def fmt(x):
    return f"{float(x):.4f}"


def row(name, m):
    print(f"  {name:<28} recall={fmt(m['recall'])} "
          f"precision={fmt(m['precision'])} cost={fmt(m['cost'])}")


print("== 1. Phản ví dụ pha loãng: tầng mịn hoàn hảo vẫn thua flat ==")
# Doc A: 1 gold fine=10 + 3 filler 0 (mean 2.5). Doc B: 4 distractor fine=3
# (mean 3). Doc C,D: filler. Fine ranking alone puts gold first.
docs = (
    ((1, 10), (0, 0), (0, 0), (0, 0)),
    ((0, 3), (0, 3), (0, 3), (0, 3)),
    ((0, 1), (0, 1), (0, 1), (0, 1)),
    ((0, 0), (0, 0), (0, 0), (0, 0)),
)
for d, doc in enumerate(docs):
    print(f"  doc{d} coarse mean={fmt(coarse_score(doc,'mean'))} "
          f"max={fmt(coarse_score(doc,'max'))} sum={fmt(coarse_score(doc,'sum'))}")
row("flat top1", flat_topk(docs, 1))
row("hier mean g=1 k=1", hier(docs, 1, 1, "mean"))
row("hier max  g=1 k=1", hier(docs, 1, 1, "max"))
row("hier mean g=2 k=1", hier(docs, 2, 1, "mean"))
row("oracle top1", oracle_topk(docs, 1))

print("== 2. Census 3^9 loại chunk (gold fine2 / distractor fine3 / filler 0),"
      " 3 doc x 3 chunk, k=3 ==")
policies = {
    "flat": lambda d: flat_topk(d, 3),
    "hier mean g=1": lambda d: hier(d, 1, 3, "mean"),
    "hier mean g=2": lambda d: hier(d, 2, 3, "mean"),
    "hier max  g=1": lambda d: hier(d, 1, 3, "max"),
    "oracle": lambda d: oracle_topk(d, 3),
}
for name, pol in policies.items():
    r = census_average(pol)
    print(f"  {name:<16} recall={fmt(r['recall'])} precision={fmt(r['precision'])}"
          f" cost={fmt(r['cost'])} P(gold bị cắt thô)={fmt(r['cut'])}"
          f"  (n={r['count']})")

print("== 3. Cách gộp điểm thô (census, g=1, k=3) ==")
for agg in ("mean", "max", "sum", "top2mean"):
    r = census_average(lambda d, a=agg: hier(d, 1, 3, a))
    print(f"  {agg:<10} recall={fmt(r['recall'])} precision={fmt(r['precision'])}"
          f" cost={fmt(r['cost'])} P(cắt gold)={fmt(r['cut'])}")

print("== 4. Ngưỡng thô tau (census, k=3) + dịch thang điểm truy vấn ==")
for tau in (F(0), F(1, 2), F(1), F(3, 2), F(2), F(5, 2), F(3)):
    r = census_average(lambda d, t=tau: threshold(d, t, 3))
    print(f"  tau={float(tau):.2f} recall={fmt(r['recall'])} "
          f"precision={fmt(r['precision'])} cost={fmt(r['cost'])} "
          f"P(cắt gold)={fmt(r['cut'])}")
# scale invariance: multiply every fine score by 2
scaled = tuple(tuple((v, 2 * s) for v, s in doc) for doc in docs)
print(f"  thang x2: hier g=1 recall {fmt(hier(docs,1,1)['recall'])} -> "
      f"{fmt(hier(scaled,1,1)['recall'])} (bất biến); "
      f"threshold tau=11/4 recall {fmt(threshold(docs,F(11,4),1)['recall'])} -> "
      f"{fmt(threshold(scaled,F(11,4),1)['recall'])}")

print("== 5. Ngân sách đọc + chi phí mở tài liệu: DP oracle vs greedy ==")
# 4 docs, values concentrated vs scattered; fine = value here (fine perfect)
conc = (((3, 3), (3, 3), (0, 0), (0, 0)),
        ((2, 2), (0, 0), (0, 0), (0, 0)),
        ((2, 2), (0, 0), (0, 0), (0, 0)),
        ((2, 2), (0, 0), (0, 0), (0, 0)))
for open_cost in (0, 1, 2, 4):
    for budget in (4, 6, 8):
        print(f"  open={open_cost} budget={budget} "
              f"DP={fmt(dp_budget(conc, budget, open_cost))} "
              f"greedy_fine={fmt(greedy_budget(conc, budget, open_cost))}")
# trap: one loud worthless chunk in its own document; greedy pays the
# opening cost for it, DP skips the document entirely
trap = (((0, 9), (0, 0), (0, 0), (0, 0)),
        ((5, 5), (5, 5), (0, 0), (0, 0)),
        ((5, 5), (5, 5), (0, 0), (0, 0)))
for open_cost in (0, 1, 2, 3):
    for budget in (4, 6, 8, 10):
        print(f"  trap open={open_cost} budget={budget} "
              f"DP={fmt(dp_budget(trap, budget, open_cost))} "
              f"greedy_fine={fmt(greedy_budget(trap, budget, open_cost))}")

print("== 6. Bằng chứng hai mảnh (multi-hop), census 2^14 distractor fine {0,6},"
      " k=4 ==")
for same in (True, False):
    res = multihop_census(same)
    print(f"  {'cùng doc' if same else 'khác doc'} (n={res['count']}):")
    for name in ("flat", "hier_g1", "hier_g2"):
        p_complete, e_pieces, e_cost = res[name]
        print(f"    {name:<10} P(đủ 2 mảnh)={fmt(p_complete)} "
              f"E[mảnh]={fmt(e_pieces)} E[cost]={fmt(e_cost)}")

print("== 7. Agent kiểm chứng không cứu được gold đã bị cắt thô ==")
for d in (1, 2, 3, 4):
    acc = [verifier_accuracy(d, q) for q in (F(0), F(1, 2), F(3, 4), F(1))]
    print(f"  {d} distractor: accuracy theo q=0,1/2,3/4,1: "
          + " ".join(fmt(a) for a in acc)
          + f" | gold vắng mặt: {fmt(verifier_accuracy(d, F(1), gold_present=False))}")
print(f"  q=1 nhưng false_reject=1/4, d=2: "
      f"{fmt(verifier_accuracy(2, F(1), false_reject=F(1,4)))}")

print("== 8. Mở rộng thích ứng: dừng khi 'trông đã đủ' vs dừng đúng ==")
for stop in ("looks", "true", "never"):
    r = census_average(lambda d, s=stop: adaptive(d, 3, s))
    print(f"  stop={stop:<6} recall={fmt(r['recall'])} "
          f"precision={fmt(r['precision'])} cost={fmt(r['cost'])} "
          f"P(cắt gold)={fmt(r['cut'])}")

print("== 9. Tổ chức tài liệu: census đặt 4 gold vào 4 doc x 4 chunk,"
      " hier g=2 k=4 ==")
cc = concentration_census()
print(f"  n={cc['count']} E[recall]={fmt(cc['expected'])} "
      f"P(recall=1)={fmt(cc['p_full'])}")
print("  phân phối recall: " + ", ".join(
    f"{fmt(r)}:{fmt(p)}" for r, p in cc["dist"].items()))
for partition, r in cc["by_partition"].items():
    print(f"  phân hoạch gold {partition}: recall={fmt(r)}")

print("== 10. Quy mô + lỗi hiểu truy vấn ==")
for n_docs in (4, 16, 64, 256):
    for p in (F(1, 4), F(1, 2)):
        surv = [coarse_survival(n_docs, g, p) for g in (1, 2, 4)]
        print(f"  G={n_docs:<4} p={float(p):.2f} P(gold doc qua cắt thô) "
              f"g=1,2,4: " + " ".join(fmt(s) for s in surv))
for n_docs, p, gs in ((64, F(1, 4), (8, 12, 16, 20, 24)),
                      (256, F(1, 4), (48, 64, 80)),
                      (64, F(1, 10), (2, 4, 6, 8, 10))):
    print(f"  G={n_docs} p={float(p):.2f} g tỉ lệ quy mô: " + " ".join(
        f"g={g}:{fmt(coarse_survival(n_docs, g, p))}" for g in gs))
r_good, r_wrong = F(9, 10), F(1, 10)
for eps in (F(0), F(1, 10), F(1, 4), F(1, 2)):
    print(f"  eps={float(eps):.2f} recall hier={fmt(query_error_recall(eps, r_good, r_wrong))}"
          f" (flat giữ {fmt(r_good)} theo giả định fine không đổi)")
