# MvDEC: trạng thái reproduce và việc tiếp theo (2026-12-07)

Đọc file này trước khi làm tiếp việc reproduce MvDEC 2025 (Table 2, REUTERS-10K).
Nó tóm tắt: paper sai/mâu thuẫn ở đâu, cái gì đã thử, cái gì chưa, và hai run đang chờ chạy.

Paper: `docs/2025_Multi-view Deep Embedded Clustering- Exploring a new dimension of air pollution.pdf`.
Đích Table 2 (REUTERS, ACC / NMI): View1 0.7642 / 0.5999, View2 0.6501 / 0.5129, fused 0.7813 / 0.6141.

## 1. Kết luận hiện tại

Fused row nhiều khả năng là **một lần chạy tốt của một mô hình gần như bằng DEKM**, không phải
"View1 cộng lợi ích fusion". Vì vậy tiêu chí thành công nên là: số của paper **nằm trong phân phối
theo seed** của mô hình dựng lại, không phải khớp một con số.

Đây là suy luận từ bằng chứng ở mục 2. Run 10 seed (mục 5) ủng hộ một phần: ACC nằm trong dải, NMI chưa tới.

## 2. Bằng chứng (đã kiểm tra ngày 2026-12-07)

| # | Sự thật | Nguồn |
|---|---|---|
| 1 | Hàng View1 của Table 2 trùng từng chữ số với hàng DEKM_F trong Table III của paper DEKM 2021, ở cả 3 dataset. Tác giả không tự đo View1. | Hai PDF trong `docs/`; MvDEC Sec. 4.1 nói baseline lấy từ paper gốc |
| 2 | So "fused 61.41 > View1 59.99" là so một lần chạy tốt nhất với trung bình 3 lần của nhóm khác. Chênh +1.7 ACC / +1.4 NMI nằm trong dao động seed của DEKM_F (std khoảng 3.5 / 1.4 điểm). | `DEKM_CANONICAL_BASELINE.md` |
| 3 | Trong mọi thí nghiệm, fused gần bằng View1, vì latent View2 nhỏ hơn View1 khoảng 12 lần. | `MVDEC_HYPOTHESIS_TESTS_2026-10-24.md`, `MVDEC_DEKM_CROSS_PAPER_ANALYSIS_2026-10-16.md` |
| 4 | Fig. 2 là ảnh Keras `plot_model`, tức sơ đồ code thật. View1 giống hệt `model_conv` của DEKM release (output `Concatenate([h(10), y(d)])`). View2 là U-Net dense 64-128-256-512-1024, 4 skip, kết thúc bằng **một** `Dense(10 + d, linear)`. Hai output nối thành 2(10 + d). | PDF trang 6; khớp `model_view2` với `VIEW2_DIRECT_JOINT_HEAD_ARCHITECTURE_ID`, b = 64 |
| 5 | Eq. 5-11 là văn mô tả, không phải code. L3 = Tr(VᵀS_wV) = Tr(S_w) = L2 khi V trực giao. Chạy Eq. 11 đúng nghĩa đen thì sụp (NMI ≤ 0.014). | `research_notes/2026-12-05-mvdec-sec5-data-crosscheck.md` (protocol sweep) |
| 6 | "Single view" là mô hình chạy riêng: Table 5 có cột DEKM và cột "Proposed single-view method" tách nhau. | PDF trang 14 |
| 7 | Dữ liệu không phải vấn đề: file REUTERS tác giả gửi trùng byte với DEKM release. File lưu ở chuẩn (1/d)‖x‖² = 1; code DEKM chia tiếp về norm 1. | `research_notes/2026-12-05-mvdec-author-data-received.md` |
| 8 | Lỗi khác trong paper: Table 1 ghi REUTERS-10K có 210 mẫu; text trỏ "Eq. (6)" cho phép trung bình (đúng là Eq. 4); "smallest eigenvalue" mâu thuẫn với "last dimension". | PDF trang 6, 8 |

Số theo seed trên embedding đã lưu (`output/dekm_f_bundles`, `output/dekm_bundles`; KMeans n_init=20,
random_state=0, nên lệch nhẹ so với số trong manifest gốc):

| REUTERS | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| DEKM_F | 0.738 / 0.559 | 0.760 / 0.582 | 0.746 / 0.577 |
| DEKM | 0.759 / 0.592 | 0.810 / 0.600 | 0.746 / 0.581 |

## 3. Đã làm (đừng làm lại)

Chi tiết từng thí nghiệm nằm ở `MVDEC_HYPOTHESIS_TESTS_2026-10-24.md` và
`research_notes/2026-12-05-mvdec-sec5-data-crosscheck.md`.

- DEKM / DEKM_F baseline: đã reproduce, đóng băng.
- 50 seed của mô hình joint từ đầu (S2): fused NMI cao nhất 0.5765.
- Chọn checkpoint tốt nhất bằng nhãn, chọn seed tốt nhất, đổi cách tính NMI, purity: không đạt.
- Fusion: Eq. 4 average, concat, L2-concat, RMS-average, trọng số chọn bằng nhãn: trần NMI 0.594.
- View1 đóng băng (DEKM_F seed 42) + View2 nhiều biến thể: fused ≈ View1 (0.7557 / 0.5932).
- View2 độc lập với bottleneck 10D sau skip, 20 seed: View2 tốt nhất 0.5697 / 0.4537.
- View2 stem rộng 256: View2 0.7251 / 0.5341 (seed 42), fused vẫn 0.591.
- Eq. 11 nghĩa đen, mini-batch, đổi eigen direction, bỏ / giảm L1, chuẩn hoá input theo text,
  số mẫu theo Table 1, resample REUTERS: không đạt.
- Kiến trúc Fig. 2 nghĩa đen + vòng lặp DEKM release (`mvdec_2025_view2_direct_23_split_v1`),
  **chỉ seed 42**: View1 0.7592 / 0.6001, View2 0.3777 / 0.0976, fused 0.7592 / 0.6001.
  Đây là fused NMI cao nhất từng có.
- Xin code tác giả: bị từ chối (proprietary), chỉ nhận được data. Câu hỏi "View1 frozen hay joint"
  đã soạn ngày 2026-12-05 (`research_notes/2026-12-05-mvdec-method-question-email.md`); repo chưa ghi
  nhận thư trả lời nào.

## 4. Chưa làm

| Việc | Ghi chú |
|---|---|
| Run B: U-Net Fig. 2 head chạy độc lập, seed 42-51 | Đang xếp hàng trên Kaggle (mục 5) |
| Biến thể Run A bỏ L1 trong refinement | Chưa có protocol. DEKM bỏ decoder khi refine nên đáng thử nếu Run A thiếu |
| Biến thể Run A full-batch (kiểu DEKM_F) | Chưa có protocol |
| Nhiều seed cho DEKM_F đứng riêng (hơn 3 seed) | Cần để biết đuôi phân phối có chạm 0.78 / 0.61 không |
| 20NEWS, RCV1 theo hướng mới | Chỉ làm sau khi REUTERS rõ |
| Air-pollution (Sec. 5, Table 4-5) | CSV tác giả gửi đúng schema 3765 × 13 nhưng không ra được số của paper; cần dựng lại pipeline địa lý |

## 5. Hai run trên Kaggle (2026-12-07): A đã xong, B đang xếp hàng

- Run A: kernel `vandatzz/mvdec-figure2-head-fused` (version 1, T4), commit `848c12d`. **Xong.**
- Run B: kernel `vandatzz/mvdec-figure2-head-view2` (version 1, T4), commit `3341661`. Chưa có kết quả.
- Xem trạng thái: `kaggle kernels status <kernel>`; tải kết quả: `kaggle kernels output <kernel> -p <thư mục>`.

### Kết quả Run A (REUTERS, seed 42-51, ACC / NMI)

| | mean | std | min | max | paper |
|---|---|---|---|---|---|
| fused ACC | 0.7583 | 0.0228 | 0.7117 | 0.8037 | 0.7813 |
| fused NMI | 0.5569 | 0.0483 | 0.4685 | 0.6053 | 0.6141 |
| View2 ACC (trong mô hình fused) | 0.4270 | 0.0576 | 0.3299 | 0.5129 | 0.6501 |
| View2 NMI (trong mô hình fused) | 0.1438 | 0.0480 | 0.0799 | 0.2222 | 0.5129 |

- Fused bằng View1 ở cả 10 seed (lệch tối đa 0.0004): View2 không đóng góp.
- Không seed nào đạt cả ACC lẫn NMI của paper (0/10).
- ACC của paper nằm trong khoảng min-max; NMI của paper cao hơn max 0.0088. Tiêu chí ở mục 1 vì vậy
  **mới đạt một nửa**: gần nhưng chưa reproduce được hàng fused.
- Output tải về: `artifacts/kaggle_out/fused/` (git-ignored).

Cả hai chạy trên Kaggle GPU, REUTERS, seed 42-51, mỗi notebook in bảng theo seed, mean / std / min / max
và số seed đạt cả ACC lẫn NMI của paper.

**Run A — hàng fused.**
`notebooks/mvdec_2025_figure2_head_fused_reuters_seeds42_51_kaggle.ipynb`
- Protocol có sẵn `mvdec_2025_view2_direct_23_split_v1`, commit `848c12d` (đã push). Không cần sửa code.
- Kaggle: GPU, internet, không cần dataset. Khoảng 6 phút mỗi seed.
- Cách đọc: nếu 0.7813 / 0.6141 nằm trong khoảng min-max của fused thì giả thuyết ở mục 1 đứng vững.
  Nếu max NMI vẫn dưới khoảng 0.60 thì giả thuyết yếu đi, thử hai biến thể ở mục 4.

**Run B — hàng View2.**
`notebooks/mvdec_2025_figure2_head_single_view2_reuters_seeds42_51_kaggle.ipynb`
- Protocol mới `mvdec_2025_frozen_dekm_f_s42_view1_independent_dekm_figure2_head_view2_seed_sweep_release_l2_v1`:
  giống `INDEPENDENT_DEKM_VIEW2_SEED_SWEEP_PROTOCOL`, chỉ đổi View2 sang head của Fig. 2.
- Code đã commit + push (`3341661`), notebook đã ghim commit này.
- Kaggle: GPU, internet, dataset `vandatzz/dekmf-s42-checkpoint`.
- Cách đọc: chỉ nhìn cột `view2_*`. View1 luôn là checkpoint seed 42 nên cột fused không phải mục tiêu.
- Lưu ý: với head này, latent View2 không nhận gradient trong pretraining (nó là phép chiếu tuyến tính
  ngẫu nhiên của lớp ẩn cuối). Kết quả chưa đoán được.

Code đã sửa cho Run B (commit `3341661`):
- `src/pipeline/mvdec_contract.py`: ID mới, thêm vào `INDEPENDENT_DEKM_VIEW2_PROTOCOL_IDS` và
  `SEED42_CHECKPOINT_SEED_SWEEP_PROTOCOL_IDS`.
- `src/representation_learning/MVDEC_dense.py`: định nghĩa protocol, đăng ký, tên method;
  `view2_representation_trainable_variables` nay chấp nhận model không có lớp `view2_reconstruction`.
- `src/pipeline/data.py`: kiến trúc và method cho loader.
- `tests/test_mvdec_contract.py`, `tests/test_mvdec_independent_view2.py`: test mới.

Đã kiểm: 199 test pass (`test_mvdec_independent_view2`, `test_mvdec_contract`, `test_mvdec_architecture`,
`test_data`, `test_mvdec_preprocessing`); cú pháp hai notebook; regex đọc kết quả khớp log thật của seed 42.
**Chưa kiểm:** chưa chạy thử protocol mới từ đầu đến cuối (cần checkpoint View1 và GPU).

## 6. Quy ước cần biết

- Chủ repo yêu cầu: không chạy run / job, không sửa code khi chưa được cho phép. Hỏi trước.
- Quy tắc chung của repo là "paper nói sao nghe vậy". Hai run trên đi theo **Fig. 2 và code DEKM** thay
  vì Eq. 11, vì text và hình mâu thuẫn và Eq. 11 nghĩa đen bị sụp. Chủ repo đã đồng ý ngày 2026-12-07.
- Mọi kết quả ở đây là `controlled_diagnostic_not_exact_paper_truth`. Không gọi là "exact reproduction".
- Không chọn seed, checkpoint hay tham số bằng nhãn rồi đưa vào protocol. Số "best" chỉ để định vị số
  của paper trong phân phối.
