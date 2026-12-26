# hatrag-lab

Mô hình exact (phân số `Fraction`, không Monte Carlo, thư viện chuẩn
thuần) về câu hỏi: **truy xuất phân cấp thô–mịn (coarse-to-fine) trong
RAG agent thắng truy xuất phẳng ở đâu, và từng cơ chế — lọc thô, gộp
điểm, ngưỡng, kiểm chứng, tích lũy bằng chứng đa tài liệu — gãy ở
đâu?**

Lấy cảm hứng từ abstract của *HAT-RAG: A Hierarchical Agentic
Retrieval-Augmented Generation Framework for Reliable Industrial
Knowledge Question Answering* (Hanqi Su, Chenrui Fan, Jay Lee,
arXiv:2612.37492, nộp 22/12/2026). Lab này chỉ đọc abstract, **không
tái lập** thí nghiệm của tác giả (khẳng định của tác giả: bốn agent
chuyên biệt tổ chức tài liệu / hiểu truy vấn / truy xuất thô–mịn /
tổng hợp có kiểm chứng tích lũy bằng chứng đa tài liệu, không train
thêm; accuracy 96,00% trên IndustrialQA và 87,65% trên BioPrintQA,
precision 97,06% và 92,25%). Mọi số dưới đây là của mô hình tự hình
thức hoá trong repo này.

## Mô hình

- Corpus = các tài liệu, mỗi tài liệu gồm các chunk `(value, fine)`:
  `value > 0` là bằng chứng thật (gold), `fine` là điểm retriever
  tầng mịn nhìn thấy. Điểm thô của tài liệu gộp điểm mịn của nó
  (`mean` / `max` / `sum` / `top2mean`).
- Chính sách: **flat** top-k theo `fine` trên toàn corpus; **hier**
  giữ top-g tài liệu theo điểm thô rồi top-k mịn bên trong;
  **threshold** giữ tài liệu có điểm thô ≥ τ; **oracle** top-k theo
  `value` thật. Chi phí đọc: flat quét mịn mọi chunk; hier quét thô
  mỗi tài liệu 1 + quét mịn chunk trong tài liệu được giữ.
- Census exact: mọi gán loại chunk gold `(1,2)` / distractor `(0,3)`
  / filler `(0,0)` cho 3 tài liệu × 3 chunk (3^9 − 2^9 = 19.171 gán
  có gold); census multi-hop 2^14; census đặt 4 gold vào 4×4 chunk
  (1.820 cách); DP ngân sách trên cây tài liệu có chi phí mở tài
  liệu; mô hình verifier, mở rộng thích ứng, luật quy mô nhị thức.

## Phát hiện chính (benchmark 10 bảng, ~14 giây)

- **Pha loãng giết gold cô độc dù tầng mịn hoàn hảo**: tài liệu chứa
  gold `fine=10` + 3 filler có điểm thô mean 2,5, thua tài liệu 4
  distractor `fine=3` (mean 3,0) — hier mean g=1 recall **0** trong
  khi flat top-1 recall 1 và hier `max` recall 1, cùng chi phí đọc 8
  so 16. Lọc thô là quyết định không thể đảo ngược: tầng mịn tốt đến
  đâu cũng không thấy chunk đã bị cắt.
- **Nhưng trong census, phân cấp thắng phẳng vì distractor rải khắp
  nơi**: recall hier mean g=1 **0,3568** so flat **0,1673** (oracle
  0,8829), precision 0,3676 so 0,1838, chi phí 6 so 9 — giữ một tài
  liệu giới hạn hồ distractor toàn cục mà flat top-k bốc phải. Cái
  giá: **92,61%** số gán có ít nhất một gold bị cắt ở tầng thô, nên
  trần recall của mọi tầng sau bị khóa cứng từ bước lọc đầu tiên.
  Mở g=2 recall tụt còn 0,2258 (chi phí bằng flat): mở rộng hồ ứng
  viên đưa distractor trở lại nhanh hơn đưa gold.
- **Cách gộp điểm thô là đánh đổi hai phía, không có lựa chọn thắng
  mọi nơi**: `mean` = `sum` exact khi tài liệu bằng cỡ; `max` cứu
  gold cô độc ở phản ví dụ trên nhưng trong census recall chỉ 0,2744
  so mean 0,3568 và cắt gold 95,32% — `max` cũng cứu distractor cô
  độc. `top2mean` nằm giữa (0,2758).
- **Ngưỡng τ tuyệt đối mong manh và không đơn điệu**: recall theo τ =
  0 / 0,5 / 1 / 1,5 / 2 / 2,5 / 3 là 0,1673 / 0,1673 / 0,1402 /
  **0,1601** / 0,1583 / 0,0988 / **0** (mean = 3 nghĩa là toàn
  distractor, không thể có gold) trong khi chi phí giảm đều 12 →
  3,31. Nhân mọi điểm mịn với 2 (dịch thang theo truy vấn) không đổi
  top-g nhưng lật ngưỡng τ=11/4 từ recall 0 thành 1: ngưỡng tuyệt đối
  cần hiệu chuẩn lại mỗi khi thang điểm trôi, top-g thì bất biến.
- **Chi phí mở tài liệu biến truy xuất thành bài toán knapsack trên
  cây**: một chunk "ồn" vô giá trị (`fine=9`, value 0) ở tài liệu
  riêng khiến greedy theo điểm mịn trả chi phí mở cho nó — open=2,
  budget=4: greedy lấy **0**, DP oracle lấy **10**; open=2 budget=8:
  greedy 10 so DP 20. Khi điểm mịn = giá trị thật greedy khớp DP mọi
  ngân sách: khoảng cách chỉ mở khi điểm mịn lừa và chi phí mở lớn.
- **Bằng chứng đa tài liệu là điểm gãy cấu trúc của g nhỏ**: đáp án
  cần hai mảnh bằng chứng, census 2^14 distractor: hai mảnh cùng tài
  liệu thì hier g=1 đủ cả hai với xác suất **0,3761** (flat 0,0065,
  chi phí 8 so 16); hai mảnh khác tài liệu thì hier g=1 đủ cả hai với
  xác suất **đúng 0** — không tầng kiểm chứng/tổng hợp nào sửa được
  một mảnh chưa từng được mở. g=2 khôi phục 0,0145 nhưng phá lợi thế
  cùng-tài-liệu (0,3761 → 0,0504).
- **Verifier không cứu được gold đã bị cắt, và tự nó là lũy thừa**:
  accuracy = q^d với d distractor và độ nhạy lọc q (d=4, q=3/4 còn
  0,3164); gold vắng mặt thì accuracy **0 với mọi q** kể cả verifier
  hoàn hảo; false-reject 1/4 nhân thẳng vào accuracy. Độ tin cậy của
  pipeline bị chặn trên bởi recall tầng thô, không phải chất lượng
  kiểm chứng.
- **Dừng mở rộng khi "trông đã đủ" là bẫy tự tin giả**: mở tài liệu
  theo thứ tự thô, dừng khi thấy chunk `fine ≥ 3` cho recall 0,3501 /
  chi phí 6,37; dừng đúng khi thấy gold thật cho 0,3825 / 7,36; mở
  hết thì recall bằng flat exact (0,1673) nhưng chi phí 12 > 9 của
  flat — quét thô trở thành chi phí thuần nếu không bao giờ cắt.
- **Chất lượng tổ chức tài liệu quyết định trần của phân cấp**:
  census đặt 4 gold vào 4 tài liệu × 4 chunk, hier g=2 k=4: gold tập
  trung (4,0,0,0)/(3,1,0,0)/(2,2,0,0) recall **1**; (2,1,1,0) recall
  0,75; rải đều (1,1,1,1) recall **0,5**. Trên mọi cách đặt ngẫu
  nhiên E[recall] = 0,7714 và chỉ 22,64% đạt recall 1 — agent tổ
  chức tài liệu không phải trang trí, nó là điều kiện để lọc thô
  không tự cắt bằng chứng.
- **g cố định không scale**: mỗi tài liệu lạ thắng điểm thô của tài
  liệu chứa gold độc lập với xác suất p thì P(gold qua cắt thô) là
  đuôi nhị thức: G=16, p=1/4, g=2 chỉ còn 0,0802; G=64 gần như 0.
  Muốn giữ ~98,5% ở G=64, p=1/4 cần g=24 — g phải tỉ lệ với p·G,
  tức tỉ lệ cắt cố định chứ không phải số tài liệu cố định. Lỗi hiểu
  truy vấn định tuyến sai cụm với xác suất ε kéo recall tuyến tính
  (0,9 → 0,7 tại ε=1/4 trong mô hình) trong khi flat không đổi theo
  giả định điểm mịn từng chunk giữ nguyên.

## Chạy

```bash
python3 benchmarks/run.py          # 10 bảng, ~14 giây
python3 -m unittest discover -s tests   # 21 test, ~10 giây
```

## English summary

Exact rational-arithmetic lab on hierarchical coarse-to-fine RAG
retrieval, inspired by the abstract of HAT-RAG (arXiv:2612.37492);
the authors' experiments are not reproduced. Findings: mean-coarse
filtering can delete a lone gold chunk even with a perfect fine stage
(dilution counterexample, recall 0 vs flat 1), yet across a full
3^9 census hierarchy beats flat retrieval (recall 0.3568 vs 0.1673)
because it restricts the global distractor pool — while cutting some
gold in 92.61% of assignments, capping every later stage. Max
aggregation rescues lone gold but also lone distractors (census
recall 0.2744). Absolute coarse thresholds are non-monotone in recall
and break under score rescaling, unlike top-g. Document-opening costs
turn retrieval into tree knapsack where fine-score greedy can take 0
vs DP-optimal 10. Two-piece cross-document evidence has probability
exactly 0 under g=1. Verifier accuracy is q^d and exactly 0 when gold
was coarse-cut. Stopping expansion when results "look sufficient"
loses recall to oracle stopping. Document organization quality sets
the hierarchy ceiling (concentrated gold recall 1, evenly scattered
0.5). Fixed g does not scale: survival is a binomial tail, so g must
grow proportionally to p·G.
