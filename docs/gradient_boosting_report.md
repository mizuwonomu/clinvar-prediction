# Báo cáo mô hình Gradient Boosting (LightGBM) - ClinVar Conflicting

## 1. Giới thiệu bài toán và thiết lập thực nghiệm

### Bài toán và tập dữ liệu

- **Mục tiêu:** Phân loại nhị phân nhãn `CLASS` trên bộ dữ liệu *ClinVar Conflicting* (`65,188` dòng × `46` cột gốc).
  - `CLASS = 1`: các phòng thí nghiệm đưa ra **phân loại mâu thuẫn (conflicting)** cho biến thể.
  - `CLASS = 0`: các phòng thí nghiệm đưa ra **phân loại nhất quán**.
  - Lưu ý: `CLASS` **không** mang nghĩa "gây bệnh" (*pathogenic*).
- **Phân chia dữ liệu:** `52,150` dòng huấn luyện (tỉ lệ dương `π = 0.2521`, gồm `39,003` mẫu `CLASS = 0` và `13,147` mẫu `CLASS = 1`, tỉ lệ mất cân bằng xấp xỉ `1 : 2.97`) và `13,038` dòng kiểm tra (`test`, tỉ lệ dương `0.2521`, gồm `3,287` mẫu dương và `9,751` mẫu âm). Mọi tệp dữ liệu được ghép chuẩn theo khóa `source_row`.
- **Tập đặc trưng đầu vào:** Sử dụng bộ đầu vào Random Forest đã khóa từ nghiên cứu đặc trưng của Dương (`consequence_rare`, gồm **24 cột**), đọc thô từ `clinvar/feature_retained/clean_train.csv` qua hàm `read_model_inputs`. Không áp dụng biến đổi bổ sung như `log_AF_*`, cờ `zero_AF_*` hay chuẩn hóa thang đo vì cây quyết định chỉ dựa trên thứ tự giá trị. Khi tiền xử lý fit trên toàn bộ `52,150` dòng train, ma trận sau mã hóa có `53` cột; khi fit bên trong từng fold, số cột có thể là `52` (như tại fold 4 của `variant_fold`) do từ vựng one-hot và rare-Consequence phụ thuộc vào các dòng trong phần train của fold đó.

### Thư viện và tham số cố định

- **Thư viện:** LightGBM (`LGBMClassifier`, `lightgbm==4.7.0`, nhãn log `LightGBM`).
  - **Không dùng CatBoost:** Lợi thế chính của CatBoost là mã hóa có thứ tự cho các cột phân loại rất nhiều mức, trong khi bộ 24 đầu vào không chứa các cột nhiều mức như `SYMBOL` (`2,242` gene) hay `CHROM` (`24` nhiễm sắc thể); các cột phân loại có mặt đều ít mức (`CLNVC`: 7, `IMPACT`: 4, `BIOTYPE`: 2 + thiếu, `transcript_region`: 4, `Consequence`: 14 mức multi-hot + `rare_or_unseen` + `missing`).
  - **Chọn LightGBM thay cho `HistGradientBoostingClassifier`:** Cả hai thuộc cùng họ histogram-based boosting, nhưng LightGBM là thư viện chuẩn tham chiếu giàu nút tinh chỉnh hơn và phù hợp với phần cơ sở lý thuyết của báo cáo.
- **Tham số cố định (`configs/gradient_boosting.yaml`):**
  - `objective = binary`, `learning_rate = 0.05`, `max_depth = -1` (tăng trưởng theo lá, kiểm soát độ phức tạp bằng `num_leaves`), `subsample_freq = 1` (bắt buộc để LightGBM kích hoạt `subsample`), `random_state = 42`, `deterministic = true`, `force_row_wise = true`, `n_jobs = 6`, `verbose = -1`.
  - **Lý do cố định `learning_rate = 0.05`:** Tốc độ học và số cây thay thế trực tiếp cho nhau. Trên chạy thử proxy với `HistGradientBoostingClassifier` (5 fold), giảm tốc độ học từ `0.1` xuống `0.05` và `0.02` chỉ tăng đỉnh AP thêm `0.0013` mỗi bậc (đều dưới mức nhiễu `0.002`), trong khi `0.02` cần lưới tới `2,500` cây. Mức `0.05` cân bằng giữa độ ổn định và chi phí tính toán; các mức `0.1` và `0.02` vẫn được chạy đối chiếu ở phần *report-only*.
- **Cấu hình mốc (baseline):** Tiền xử lý **A**, `n_estimators = 200`, `num_leaves = 31`, `min_child_samples = 20`, `subsample = 1.0`, `colsample_bytree = 1.0`, `reg_lambda = 0.0`, `is_unbalance = false` (với `learning_rate = 0.05`).

### Hợp đồng chọn mô hình (`docs/specs/model_selection_contract.md`)

- **Phân chia CV:** Toàn bộ quá trình chọn siêu tham số dùng duy nhất 5 fold `variant_fold` trong `clinvar/feature_retained/fold_assignments.csv` (`10,430` dòng/fold). Cách chia `gene_fold` chỉ dùng cho bước chẩn đoán độ bền, tuyệt đối không dùng để chọn mô hình.
- **Chống rò rỉ dữ liệu:** Mọi bước tiền xử lý (điền thiếu, mã hóa) đều được fit lại từ đầu trên phần train của từng fold; fold validation chỉ dùng để chấm điểm, không dùng cho early stopping.
- **Chỉ số chọn chính:** Average Precision (**AP**) cho `CLASS = 1` trên fold validation.
- **Quy tắc dung sai (§8):** Với mỗi vòng tìm kiếm, tính `tol = max(SE của cấu hình tốt nhất, 0.002)` (mức `0.002` là sàn nhiễu dùng thống nhất với nghiên cứu đặc trưng). Chọn cấu hình **đơn giản nhất** có AP trung bình ≥ `AP tốt nhất − tol` theo thứ tự đơn giản đã khai báo, trong đó cấu hình được coi là đơn giản hơn khi có ít cây hơn, ít lá hơn, `min_child_samples` lớn hơn, `subsample` và `colsample_bytree` nhỏ hơn, `reg_lambda` lớn hơn, và không gán trọng số lớp (`is_unbalance = false` đơn giản hơn `true`).
- **Quy tắc thay thế baseline (§8.5):** Cấu hình cuối của quá trình tune chỉ thay thế baseline nếu tăng AP trung bình ít nhất `+0.002` **và** thắng baseline trên ít nhất `4/5` fold.
- **Vì sao không lấy thẳng cấu hình có AP trung bình cao nhất:** chênh lệch AP giữa các cấu hình (vài phần nghìn) nhỏ hơn mức dao động giữa các fold (SE khoảng `0.003–0.004`). Cấu hình đứng đầu vì thế có thể chỉ thắng nhờ nhiễu của 5 fold, và khi thử nhiều cấu hình trên cùng 5 fold, điểm cao nhất thường cao hơn thực tế. Quy tắc coi các cấu hình trong vùng dung sai là ngang nhau rồi chọn cấu hình đơn giản nhất, vì cấu hình đơn giản ít có khả năng khớp theo nhiễu hơn; bước so với baseline chặn thêm một lớp. Ví dụ cụ thể ở mục 4 (cấu hình `0.5112`).
- **Phân định khi nhiều cấu hình cùng nằm trong vùng dung sai (tie-breaker):**
  - Chỉ áp dụng **trong một vòng** và chỉ xét các tham số vòng đó đang đổi. Các cấu hình được xếp theo thứ tự từ điển: so tham số đứng trước trước, bằng nhau mới so tham số sau. Ví dụ ở vòng `complexity`, ít lá hơn thắng trước; cùng số lá thì `min_child_samples` lớn hơn thắng.
  - Không có trọng số quy đổi giữa các tham số (ví dụ một bậc lá đổi bao nhiêu bậc `reg_lambda`). Đây là xấp xỉ được chấp nhận vì `num_leaves` là tham số kiểm soát độ phức tạp chính.
  - Hai cấu hình khác nhau ở nhiều nhóm tham số (ví dụ ít lá nhưng nhiều cây với nhiều lá nhưng `reg_lambda` cao) không bao giờ được so bằng thứ tự đơn giản, vì mỗi vòng giữ cố định lựa chọn của các vòng trước. Chỗ duy nhất chúng gặp nhau là bước so cấu hình cuối chuỗi tune với baseline (§8.5), và ở đó nếu ứng viên không đạt cả hai điều kiện thì giữ nguyên cấu hình đang có.
  - Hệ quả: tune lần lượt từng nhóm có thể bỏ qua một cấu hình tốt mà đường tune không đi qua; hai vòng kiểm tra lại số lá và số cây ở cuối bù một phần cho điều này.
- **Ngưỡng phân lớp và tập test (§9–§10):** Ngưỡng phân lớp được chọn để tối đa hóa F1 trên dự đoán ngoài fold (out-of-fold, OOF) của `52,150` dòng train, sau đó đóng băng cấu hình cùng ngưỡng trước khi chấm tập test (`13,038` dòng) **đúng một lần**.
- **Ghi chú về ngân sách cấu hình:** Giới hạn cứng 60 cấu hình (§4.3) đã được gỡ ngày 2026-12-05 (`selection.budget: null`, commit `e2fde85`) để các bước mở rộng quy tắc mép đã khai báo trước không bị cắt ngang. Tổng cộng đã đánh giá **55 cấu hình** trên `variant_fold` (`165` lượt fit thực tế, do các mốc số cây trên cùng một đường cong được đọc từ một lần fit đến `1,000` cây/fold). Như §4.3 lưu ý, thử nhiều cấu hình trên cùng 5 fold có thể làm điểm CV cao nhất hơi lạc quan, nên quy tắc đối chiếu baseline và đánh giá tập test là bước kiểm chứng bắt buộc.

---

## 2. Quy trình chọn siêu tham số qua từng vòng

Toàn bộ quá trình tìm kiếm được thực hiện tuần tự theo từng nhóm tham số, giữ cố định lựa chọn của các vòng trước. Hình tổng hợp dưới đây trình bày toàn bộ đường cong thẩm định qua 8 vòng cùng biểu đồ đối chiếu tốc độ học (*report-only*).

![Tổng hợp đường cong thẩm định qua các vòng tune](assets/gradient_boosting/validation_curves_all.png)

### Tóm tắt quyết định qua 8 vòng

| Thứ tự | Vòng tìm kiếm                                               | Tham số biến thiên                                                              | Cấu hình tốt nhất trong vòng (AP ± SE) | Dung sai / Ngưỡng cắt                            | Lựa chọn của vòng (AP ± SE)                                                  |
| -------- | -------------------------------------------------------------- | ---------------------------------------------------------------------------------- | -------------------------------------------- | --------------------------------------------------- | --------------------------------------------------------------------------------- |
| 1        | `n_estimators`                                               | Số cây: `50`–`1,000` (bước `50`)                                        | `500` cây (`0.5104 ± 0.0035`)          | `0.0035` / `0.5070`                             | **`200` cây** (`0.5082 ± 0.0034`)                                     |
| 2        | `preprocessing`                                              | `A` (điền trung vị) vs `B` (để nguyên `NaN` cho LightBGM tự xử lý)                           | `A` (`0.5082 ± 0.0034`)                 | Quy tắc phải thắng (`+0.002`, `≥ 4/5` fold) | **Giữ `A`** (`0.5082 ± 0.0034`; `B` đạt `0.5035`, `1/5` fold) |
| 3        | `complexity` (+ mở rộng mép `127`)                      | `num_leaves ∈ {15, 31, 63, 127}` × `min_child_samples ∈ {20, 50, 100, 200}` | `(63, 20)` (`0.5112 ± 0.0043`)          | `0.0043` / `0.5069`                             | **`(31, 100)`** (`0.5073 ± 0.0030`)                                    |
| 4        | `sampling`                                                   | `subsample ∈ {1.0, 0.8, 0.6}` × `colsample_bytree ∈ {1.0, 0.8, 0.5}`        | `(0.8, 0.8)` (`0.5096 ± 0.0026`)        | `0.0026` / `0.5070`                             | **`(0.6, 0.8)`** (`0.5079 ± 0.0039`)                                   |
| 5        | `reg_lambda`                                                 | `{0.0, 1.0, 10.0}`                                                               | `0.0` (`0.5079 ± 0.0039`)               | `0.0039` / `0.5040`                             | **`10.0`** (`0.5063 ± 0.0039`)                                         |
| 6        | `class_weight`                                               | `is_unbalance ∈ {false, true}`                                                  | `false` (`0.5063 ± 0.0039`)             | `0.0039` / `0.5024`                             | **`false`** (`0.5063 ± 0.0039`)                                        |
| 7        | `num_leaves_recheck` (+ 2 bước mở rộng `127`, `255`) | `num_leaves ∈ {15, 31, 63, 127, 255}`                                           | `255` (`0.5097 ± 0.0033`)               | `0.0033` / `0.5064`                             | **`63`** (`0.5088 ± 0.0035`)                                           |
| 8        | `n_estimators_recheck`                                       | `{100, 150, 200, 250, 300}`                                                      | `200` cây (`0.5088 ± 0.0035`)          | `0.0035` / `0.5053`                             | **`150` cây** (`0.5076 ± 0.0032`)                                     |

---

### Chi tiết từng vòng

#### Vòng 1 — Đường cong số cây (`n_estimators`)

- **Lưới:** `50, 100, 150, ..., 1,000` cây (`20` cấu hình, đọc từ cùng một lần fit đến `1,000` cây/fold ở tham số mặc định và tiền xử lý A).
- **Kết quả & lựa chọn:** AP validation tăng nhanh từ `50` cây (`0.4925 ± 0.0043`) lên `200` cây (`0.5082 ± 0.0034`), đạt đỉnh ở `500` cây (`0.5104 ± 0.0035`, `train AP = 0.7291`), rồi giảm nhẹ dần về `0.5063 ± 0.0038` tại `1,000` cây (trong khi `train AP` tăng lên `0.8315`). Với dung sai `tol = max(0.0035, 0.002) = 0.0035`, vùng chấp nhận `AP ≥ 0.5070` phủ rộng từ `200` đến `900` cây. Theo quy tắc chọn số cây ít nhất trong vùng dung sai, vòng chọn **`n_estimators = 200`** (`AP = 0.5082 ± 0.0034`, `gap = 0.1094`). Vì đỉnh nằm bên trong lưới (`500 < 1,000`), không cần mở rộng lưới.

![Đường cong số cây của baseline và vùng dung sai](assets/gradient_boosting/tree_curves_baseline_selected.png)

#### Vòng 2 — So sánh tiền xử lý (`preprocessing`: A vs B)

- **Lưới:** `{A, B}` tại `n_estimators = 200`. Biến thể **A** là bản sao chưa fit của preprocessor RF của Dương (điền trung vị cho cột số, one-hot và rare-Consequence multi-hot). Biến thể **B** giữ nguyên mã hóa biến phân loại nhưng đặt bước điền thiếu cột số thành `passthrough` để LightGBM tự học nhánh rẽ cho `NaN`.
- **Kết quả & lựa chọn:** Biến thể A đạt `0.5082 ± 0.0034` (`ROC-AUC = 0.7786`, `log loss = 0.4674`), còn B đạt `0.5035 ± 0.0024` (`ROC-AUC = 0.7779`, `log loss = 0.4679`), kém A `-0.0047` và chỉ thắng `1/5` fold. Theo quy tắc `must_beat_current` (chỉ đổi sang B nếu tăng `≥ 0.002` AP và thắng `≥ 4/5` fold), vòng **giữ `preprocessing = A`**.

![So sánh tiền xử lý A và B theo từng fold trong CV](assets/gradient_boosting/preprocessing_pair_cv.png)

#### Vòng 3 — Độ phức tạp cây (`num_leaves` × `min_child_samples`, kèm mở rộng quy tắc mép)

- **Lưới:** Ban đầu `num_leaves ∈ {15, 31, 63}` × `min_child_samples ∈ {20, 50, 100, 200}` (`11` cấu hình mới ngoài baseline).
- **Mở rộng quy tắc mép:** Trên lưới ban đầu, AP chỉ thay đổi rõ theo `num_leaves` (từ `0.4981–0.4983` ở `15` lá lên `0.5091–0.5112` ở `63` lá), trong khi `min_child_samples` thay đổi AP tối đa `0.002` ở mọi mức lá. Do đỉnh nằm ở mép trên `num_leaves = 63, min_child_samples = 20` (`AP = 0.5112 ± 0.0043`), quy tắc mép mở rộng thêm `num_leaves = 127` (`4` cấu hình mới; bỏ mở rộng `min_child_samples`). Tại `127` lá, AP cao nhất là `0.5103 ± 0.0040` (`min_child_samples = 50`, `gap = 0.2878`), thấp hơn đỉnh ở `63` lá nên dừng mở rộng.
- **Kết quả & lựa chọn:** Đỉnh toàn vòng vẫn là `(63, 20)` với `AP = 0.5112 ± 0.0043`, dung sai `0.0043`, ngưỡng cắt `0.5069`. Theo thứ tự đơn giản (`num_leaves` nhỏ hơn trước, sau đó `min_child_samples` lớn hơn), cấu hình đơn giản nhất trong vùng dung sai là **`num_leaves = 31, min_child_samples = 100`** (`AP = 0.5073 ± 0.0030`, `ROC-AUC = 0.7790`, `log loss = 0.4668`).

![Đường cong số cây của các cấu hình trong vòng complexity](assets/gradient_boosting/tree_curves_complexity.png)

![Đường cong thẩm định của num_leaves trong vòng complexity](assets/gradient_boosting/validation_curve_complexity_num_leaves.png)

![Đường cong thẩm định của min_child_samples trong vòng complexity](assets/gradient_boosting/validation_curve_complexity_min_child_samples.png)

#### Vòng 4 — Lấy mẫu hàng và cột (`subsample` × `colsample_bytree`)

- **Lưới:** `subsample ∈ {1.0, 0.8, 0.6}` × `colsample_bytree ∈ {1.0, 0.8, 0.5}` (`8` cấu hình mới, giữ `num_leaves = 31, min_child_samples = 100`).
- **Kết quả & lựa chọn:** Đỉnh nằm bên trong lưới tại `subsample = 0.8, colsample_bytree = 0.8` (`AP = 0.5096 ± 0.0026`, `ROC-AUC = 0.7800`, `log loss = 0.4660`), không kích hoạt mở rộng mép. Dung sai `0.0026`, ngưỡng cắt `0.5070`. Có `7` cấu hình nằm trong dung sai; cấu hình đơn giản nhất (tỉ lệ lấy mẫu nhỏ hơn) là **`subsample = 0.6, colsample_bytree = 0.8`** (`AP = 0.5079 ± 0.0039`; cặp `(0.6, 0.5)` chỉ đạt `0.5065`, nằm dưới ngưỡng cắt).

![Đường cong thẩm định của subsample trong vòng sampling](assets/gradient_boosting/validation_curve_sampling_subsample.png)

![Đường cong thẩm định của colsample_bytree trong vòng sampling](assets/gradient_boosting/validation_curve_sampling_colsample_bytree.png)

#### Vòng 5 — Điều chuẩn L2 (`reg_lambda`)

- **Lưới:** `reg_lambda ∈ {0.0, 1.0, 10.0}` (`2` cấu hình mới).
- **Kết quả & lựa chọn:** Đỉnh là `reg_lambda = 0.0` (`AP = 0.5079 ± 0.0039`), dung sai `0.0039`, ngưỡng cắt `0.5040`. Cả `1.0` (`0.5069 ± 0.0030`) và `10.0` (`0.5063 ± 0.0039`) đều nằm trong vùng dung sai. Vì thứ tự đơn giản ưu tiên điều chuẩn mạnh hơn (`reg_lambda` lớn hơn) và `0.0` là biên dưới không thể mở rộng thêm về phía thấp, vòng chọn **`reg_lambda = 10.0`** (`AP = 0.5063 ± 0.0039`, `gap = 0.0835`).

![Đường cong thẩm định của reg_lambda](assets/gradient_boosting/validation_curve_reg_lambda_reg_lambda.png)

#### Vòng 6 — Trọng số lớp (`class_weight` / `is_unbalance`)

- **Lưới:** `is_unbalance ∈ {false, true}` (`1` cấu hình mới).
- **Kết quả & lựa chọn:** `is_unbalance = false` đạt `AP = 0.5063 ± 0.0039`, `log loss = 0.4672`; khi bật `is_unbalance = true`, AP giảm nhẹ xuống `0.5043 ± 0.0032` trong khi `log loss` tăng mạnh lên `0.5584` (do nhân gradient/hessian lớp dương xấp xỉ `2.97` lần làm lệch hiệu chuẩn xác suất). Không dùng trọng số lớp vừa đạt AP cao hơn vừa là lựa chọn đơn giản hơn → giữ **`is_unbalance = false`**.

![Đường cong thẩm định của is_unbalance](assets/gradient_boosting/validation_curve_class_weight_is_unbalance.png)

#### Vòng 7 — Kiểm tra lại `num_leaves` (`num_leaves_recheck`, kèm 2 bước mở rộng mép)

- **Lưới:** Thử ±1 bậc quanh `31` trên bậc thang `[4, 7, 15, 31, 63, 127, 255]`, ban đầu gồm `{15, 63}` (`2` cấu hình mới) sau khi đã thêm lấy mẫu và `reg_lambda = 10.0`.
- **Mở rộng quy tắc mép:** `num_leaves = 63` đạt `0.5088 ± 0.0035` (mép trên) → mở rộng bước 1 sang `127` (`0.5088 ± 0.0036`, vẫn ở mép) → mở rộng bước 2 (tối đa 2 lần theo §4.4) sang `255` (`0.5097 ± 0.0033`, `gap = 0.2273`).
- **Kết quả & lựa chọn:** Đỉnh toàn vòng ở `255` lá (`AP = 0.5097 ± 0.0033`), dung sai `0.0033`, ngưỡng cắt `0.5064`. Các mức trong dung sai gồm `{63, 127, 255}` (mức `31` đạt `0.5063`, thấp hơn ngưỡng cắt đúng `0.0001`). Chọn cấu hình ít lá nhất trong dung sai: **`num_leaves = 63`** (`AP = 0.5088 ± 0.0035`, `ROC-AUC = 0.7810`, `log loss = 0.4654`).

![Đường cong thẩm định của num_leaves ở vòng kiểm tra lại](assets/gradient_boosting/validation_curve_num_leaves_recheck_num_leaves.png)

#### Vòng 8 — Kiểm tra lại số cây (`n_estimators_recheck`)

- **Lưới:** Các độ lệch `{−100, −50, +50, +100}` quanh `200` cây, tức `{100, 150, 200, 250, 300}` (`4` cấu hình mới, giữ `num_leaves = 63` và các tham số từ vòng trước).
- **Kết quả & lựa chọn:** Đỉnh nằm bên trong lưới tại `200` cây (`AP = 0.5088 ± 0.0035`), dung sai `0.0035`, ngưỡng cắt `0.5053`. Các mức `{150, 200, 250, 300}` đều nằm trong dung sai (`100` cây đạt `0.5045`). Chọn ít cây nhất trong vùng dung sai: **`n_estimators = 150`** (`AP = 0.5076 ± 0.0032`, `ROC-AUC = 0.7804`, `log loss = 0.4660`).

![Đường cong thẩm định của số cây ở vòng kiểm tra lại](assets/gradient_boosting/validation_curve_n_estimators_recheck_n_estimators.png)

---

## 3. Bảng tổng hợp kết quả đánh giá (cấu hình đóng băng)

Cấu hình đóng băng cuối cùng (commit `61fb75e`) là **baseline** (`preprocessing = A`, `n_estimators = 200`, `num_leaves = 31`, `min_child_samples = 20`, `subsample = 1.0`, `colsample_bytree = 1.0`, `reg_lambda = 0.0`, `is_unbalance = false`, `learning_rate = 0.05`), với ngưỡng tối đa hóa F1 trên dự đoán OOF là **`0.2835`** (`0.2835334570237061`). Tập test được chấm với cấu hình và ngưỡng đã đóng băng. Lần chấm đầu (mã nguồn `69d6a9b`, kết quả commit `f22ae4f`) chỉ lưu các chỉ số tổng hợp, nên không vẽ được đường PR/ROC trên test. Theo §10.4, bước test được sửa để lưu thêm xác suất từng dòng (`test_predictions.csv`) và chạy lại một lần ở mã nguồn `0efc949` (kết quả commit `19f7b4a`). Hai lần chạy cho cùng kết quả ở mọi chỉ số (chỉ khác `git_commit`); không có lựa chọn nào thay đổi sau khi xem tập test.

**Ngưỡng phân lớp lấy từ đâu:** ngưỡng `0.2835` được chốt ở bước `freeze`, trước khi dùng tập test. Với cấu hình đã chọn, mỗi dòng trong `52,150` dòng train được dự đoán xác suất `P(CLASS = 1)` bởi mô hình fit trên 4 fold còn lại (dự đoán out-of-fold, lưu trong `oof_predictions.csv`). Trên các xác suất này, ngưỡng được quét dọc đường Precision–Recall và chọn ngưỡng cho F1 của lớp `CLASS = 1` cao nhất (§9). Ngưỡng được ghi vào mục `final.threshold` của `configs/gradient_boosting.yaml` (commit `61fb75e`) rồi áp nguyên cho tập test: biến thể có xác suất `≥ 0.2835` được dự đoán là **conflicting** (`CLASS = 1`), còn lại là nhất quán (`CLASS = 0`).

Ngưỡng thấp hơn `0.5` vì lớp `CLASS = 1` chỉ chiếm khoảng 25% tập train. Trên cùng các dự đoán out-of-fold:

| Ngưỡng | Số dòng dự đoán conflicting | F1 | Precision | Recall | Accuracy |
|---|---:|---:|---:|---:|---:|
| `0.2835` (đã chốt) | 20,419 | 0.551 | 0.453 | 0.704 | 0.711 |
| `0.5` | 6,021 | 0.361 | 0.574 | 0.263 | 0.765 |

Ở `0.5`, mô hình bỏ sót gần 3/4 số biến thể conflicting (recall `0.263`); accuracy cao hơn chỉ vì lớp nhất quán chiếm đa số. Ngưỡng `0.2835` đổi một phần precision lấy recall, cho F1 của lớp conflicting cao nhất. Bảng này chỉ để giải thích, không dùng để chọn lại ngưỡng.

| Tập / Cách đánh giá                       |        Số dòng |         Ngưỡng |               AP |          ROC-AUC |         Log loss |               F1 |        Precision |           Recall |         Accuracy |  Train AP / Gap |
| ---------------------------------------------- | ---------------: | ---------------: | ---------------: | ---------------: | ---------------: | ---------------: | ---------------: | ---------------: | ---------------: | --------------: |
| CV `variant_fold` (trung bình ± SE)        |  52,150 (5 fold) |               — | 0.5082 ± 0.0034 | 0.7786 ± 0.0019 | 0.4674 ± 0.0021 |               — |               — |               — |               — | 0.6176 / 0.1094 |
| Out-of-fold (OOF) tại ngưỡng đóng băng   |           52,150 |           0.2835 |           0.5076 |           0.7785 |           0.4674 |           0.5512 |           0.4530 |           0.7036 |           0.7111 |              — |
| Chẩn đoán `gene_fold` (trung bình ± SE) |  52,150 (5 fold) |               — | 0.4628 ± 0.0046 | 0.7469 ± 0.0056 | 0.4888 ± 0.0084 |               — |               — |               — |               — | 0.6227 / 0.1599 |
| **Test (chấm đúng một lần)**        | **13,038** | **0.2835** | **0.5176** | **0.7815** | **0.4655** | **0.5485** | **0.4546** | **0.6912** | **0.7131** |              — |

- **Ma trận nhầm lẫn trên OOF (`52,150` dòng):** `TN = 27,834`, `FP = 11,169`, `FN = 3,897`, `TP = 9,250`.
- **Ma trận nhầm lẫn trên Test (`13,038` dòng):** `TN = 7,025`, `FP = 2,726`, `FN = 1,015`, `TP = 2,272`.
- **Ghi chú:** Các chỉ số phụ thuộc ngưỡng (`F1`, `Precision`, `Recall`, `Accuracy`) không tính riêng theo từng fold CV mà được đánh giá trên tập dự đoán OOF gộp và tập test tại ngưỡng đóng băng (§9).

### Nhận xét chính

- **Khái quát hóa tốt sang tập test:** Các chỉ số trên tập test rất sát với OOF (`F1`: `0.5485` vs `0.5512`, `Precision`: `0.4546` vs `0.4530`, `Recall`: `0.6912` vs `0.7036`, `Accuracy`: `0.7131` vs `0.7111`, `Log loss`: `0.4655` vs `0.4674`), thậm chí `AP` (`0.5176` vs `0.5076`) và `ROC-AUC` (`0.7815` vs `0.7785`) nhỉnh hơn nhẹ. Điều này xác nhận quy trình CV không đánh giá quá lạc quan năng lực mô hình.
- **Độ bền theo gene (`gene_fold`):** AP giảm từ `0.5082 ± 0.0034` trên `variant_fold` xuống `0.4628 ± 0.0046` trên `gene_fold` (`ROC-AUC` giảm từ `0.7786` xuống `0.7469`, `gap` tăng từ `0.1094` lên `0.1599`), thấp hơn ở **cả 5/5 fold** (`0.4512–0.4753`) dù tỉ lệ lớp dương của các `gene_fold` vẫn giữ ổn định trong khoảng `0.2422–0.2742`. Điều này cho thấy một phần năng lực phân loại của mô hình bắt nguồn từ các mẫu đặc thù của từng gene đã thấy trong tập huấn luyện và không chuyển hoàn toàn sang các gene hoàn toàn mới.

![So sánh AP giữa variant_fold và gene_fold](assets/gradient_boosting/variant_vs_gene.png)

![Đường cong PR, ROC và ma trận nhầm lẫn trên dự đoán OOF](assets/gradient_boosting/oof_pr_roc_confusion.png)

![Đường cong PR, ROC và ma trận nhầm lẫn trên tập test](assets/gradient_boosting/test_pr_roc_confusion.png)

![Đối chiếu các chỉ số tại ngưỡng đóng băng giữa OOF và Test](assets/gradient_boosting/threshold_metrics_oof_vs_test.png)

---

## 4. So sánh baseline với các cấu hình ứng viên và các lượt chạy `report-only`

### Vì sao giữ nguyên baseline (§8.5)

| Cấu hình                                                   | Tham số chính khác baseline                     | AP trên `variant_fold` (trung bình ± SE) | ΔAP so với baseline | Số fold thắng baseline |  Train AP / Gap | ROC-AUC | Log loss |
| ------------------------------------------------------------ | -------------------------------------------------- | --------------------------------------------: | --------------------: | -----------------------: | --------------: | ------: | -------: |
| **Baseline (được chọn & đóng băng)**            | `t=200, L=31, m=20, sub=1.0, col=1.0, lam=0.0`   |                    **0.5082 ± 0.0034** |                    — |                       — | 0.6176 / 0.1094 |  0.7786 |   0.4674 |
| Cuối chuỗi tune (`n_estimators_recheck`)                 | `t=150, L=63, m=100, sub=0.6, col=0.8, lam=10.0` |                              0.5076 ± 0.0032 |              −0.0005 |                      3/5 | 0.6267 / 0.1191 |  0.7804 |   0.4660 |
| Cao điểm CV nhất toàn bộ 55 cấu hình (`complexity`) | `t=200, L=63, m=20`                              |                              0.5112 ± 0.0043 |               +0.0030 |                      4/5 | 0.7109 / 0.1997 |  0.7809 |   0.4652 |
| Đỉnh đường cong số cây (`n_estimators`)             | `t=500, L=31, m=20`                              |                              0.5104 ± 0.0035 |               +0.0023 |                      4/5 | 0.7291 / 0.2187 |  0.7806 |   0.4656 |

- **Quyết định theo §8.5:** Cấu hình cuối chuỗi tune (`t=150, L=63, m=100, sub=0.6, col=0.8, lam=10.0`) đạt AP trung bình `0.5076 ± 0.0032`, **thấp hơn baseline `-0.0005`** và chỉ thắng **`3/5` fold** (fold 1, 3, 5). Vì không thỏa cả hai điều kiện bắt buộc (`ΔAP ≥ +0.002` và thắng `≥ 4/5` fold), hợp đồng giữ **baseline** làm cấu hình đóng băng.
- **Lý do không chọn cấu hình đỉnh `0.5112`:** Cấu hình `(t=200, L=63, m=20)` tuy có AP trung bình cao nhất trong `55` cấu hình nhưng tại vòng `complexity`, `num_leaves = 31` đã nằm trong vùng dung sai `0.0043` nên quy tắc dung sai ưu tiên cấu hình đơn giản hơn; đồng thời điểm cực đại trên 55 ước lượng nhiễu mang thiên lệch lạc quan và có khoảng cách train–validation lớn (`gap = 0.1997` so với `0.1094` của baseline).

### Các lượt chạy chỉ phục vụ báo cáo (`report-only` — KHÔNG dùng để chọn mô hình)

Các thí nghiệm dưới đây được thực hiện sau khi đóng băng cấu hình để kiểm chứng hai giả định thiết kế (tiền xử lý B và tốc độ học cố định `0.05`), **không** tham gia vào bất kỳ bước chọn siêu tham số nào.

#### 1. Tiền xử lý A vs B tại cấu hình đóng băng

Vì cấu hình đóng băng trùng với baseline (`200` cây, `31` lá), so sánh A vs B tại cấu hình cuối lặp lại đúng chênh lệch ở vòng `preprocessing`:

- **A (điền trung vị):** AP `0.5082 ± 0.0034`, ROC-AUC `0.7786 ± 0.0019`, Log loss `0.4674 ± 0.0021`; đỉnh trên đường cong `1,000` cây là `0.5104 ± 0.0035` tại `500` cây.
- **B (để LightGBM tự xử lý `NaN`):** AP `0.5035 ± 0.0024`, ROC-AUC `0.7779 ± 0.0018`, Log loss `0.4679 ± 0.0021`; đỉnh trên đường cong `1,000` cây là `0.5085 ± 0.0025` tại `550` cây.
- A cao hơn B trên `4/5` fold tại `200` cây, xác nhận việc giữ nguyên preprocessor RF của Dương không làm mất thông tin có ích từ giá trị thiếu.

![So sánh tiền xử lý A và B tại cấu hình đóng băng (report-only)](assets/gradient_boosting/preprocessing_pair_report_only.png)

#### 2. Đối chiếu tốc độ học (`learning_rate` `0.1` và `0.02` so với `0.05`)

|          `learning_rate` | AP tại `200` cây (trung bình ± SE) | Đỉnh AP trên đường cong (số cây) | Train AP tại đỉnh | Vùng trong dung sai trên đường cong                          |
| -------------------------: | ---------------------------------------: | ---------------------------------------: | -------------------: | ----------------------------------------------------------------- |
|  `0.1` (*report-only*) |                         0.5076 ± 0.0035 |          0.5076 ± 0.0035 (`200` cây) |               0.6952 | `100`–`450` cây (đầu tiên: `100` cây → `0.5061`)   |
|    `0.05` (đóng băng) |               **0.5082 ± 0.0034** |          0.5104 ± 0.0035 (`500` cây) |               0.7291 | `200`–`900` cây (đầu tiên: `200` cây → `0.5082`)   |
| `0.02` (*report-only*) |                         0.4972 ± 0.0034 |        0.5116 ± 0.0032 (`1,150` cây) |               0.7196 | `500`–`2,400` cây (đầu tiên: `500` cây → `0.5086`) |

- Ở `learning_rate = 0.02`, mô hình chưa học đủ tại `200` cây (`AP = 0.4972`) và cần tới `1,150` cây mới đạt đỉnh `0.5116 ± 0.0032` — chỉ chênh khoảng một sai số chuẩn so với cấu hình đóng băng (`0.5082 ± 0.0034` tại `200` cây) trong khi tốn gần **6 lần** số cây. Kết quả xác nhận việc cố định `learning_rate = 0.05` là hợp lý.

![So sánh đường cong AP theo tốc độ học (report-only)](assets/gradient_boosting/learning_rate_comparison.png)

---

## 5. Bài học rút ra và hạn chế

- **Bề mặt siêu tham số là một cao nguyên phẳng:** Loại trừ các mức số cây underfit, toàn bộ `55` cấu hình chỉ trải từ `0.498` đến `0.511` AP với khoảng tứ phân vị `IQR = 0.0027`, nhỏ hơn nhiều so với biến động tự nhiên giữa 5 fold của riêng baseline (`0.501–0.519`, `SD = 0.0076`). Giới hạn hiệu năng hiện tại nằm ở lượng thông tin của 24 đặc trưng đầu vào và độ nhiễu vốn có của nhãn `CLASS`, không nằm ở bản thân thuật toán.
- **Số lá và số cây thay thế trực tiếp cho nhau:** Các tổ hợp `15` lá × `1,000` cây, `31` lá × `500` cây và `63` lá × `200` cây đều chạm vùng `0.508–0.511` AP; cây nhiều lá đạt đỉnh sớm hơn nhưng suy giảm nhanh hơn. Trong khi đó, `min_child_samples` gần như không làm thay đổi AP (`≤ 0.002`).
- **Khoảng cách train–validation lớn không đồng nghĩa AP validation tệ đi:** Từ `200` đến `1,000` cây, AP trên tập train tăng từ `0.62` lên `0.83` nhưng AP validation vẫn quanh `0.506–0.510`. Cây tăng thêm chủ yếu ghi nhớ nhiễu và ít làm xáo trộn thứ hạng dự đoán mà AP đo lường; do đó luôn cần chọn theo AP validation thay vì chỉ dựa vào `gap`.
- **Trượt điểm tích lũy ở các vòng dung sai tuần tự:** Mỗi vòng đều ưu tiên cấu hình đơn giản nhất trong vùng dung sai `max(SE, 0.002)` so với đỉnh của riêng vòng đó, nên các khoản giảm nhỏ trong ngưỡng nhiễu có thể cộng dồn qua nhiều vòng (từ đỉnh `0.5112` ở `complexity` tụt xuống `0.5063` sau `reg_lambda`). Bước đối chiếu cuối cùng với baseline (§8.5) đã ngăn hiện tượng trượt này ảnh hưởng đến mô hình đóng băng.
- **Thiên lệch lạc quan của cấu hình cao điểm nhất:** Điểm CV lớn nhất (`0.5112`) là cực đại trên 55 ước lượng có nhiễu và nhiều khả năng co lại trên dữ liệu mới; quy tắc `+0.002` và thắng `≥ 4/5` fold đóng vai trò bảo vệ chống chọn nhầm.
- **Điều chuẩn thêm không mang lại lợi ích ròng và hạn chế trên gene mới:** Tốc độ học `0.05` cùng số cây cố định `200` đã tự điều chuẩn boosting khá đủ; thêm lấy mẫu hàng/cột và `reg_lambda` chỉ đánh đổi bias lấy variance mà không tăng AP. Để nâng AP rõ rệt hơn (và thu hẹp độ sụt trên `gene_fold`), cần bổ sung nguồn thông tin mới ở tầng đặc trưng.

---

## 6. Hướng dẫn tái lập

### Cấu trúc mã nguồn

- `configs/gradient_boosting.yaml`: tệp cấu hình duy nhất định nghĩa tham số cố định, baseline, các vòng tune, thứ tự đơn giản, lượt chạy `report_only` và khối `final` đã đóng băng.
- `src/paths.py`: quản lý đường dẫn tương đối tới `clinvar/`, `configs/`, `results/`, `checkpoints/`, `figures/` dùng chung cho cả nhóm.
- `src/gradient_boosting/`:
  - `model.py`: đọc cấu hình YAML, nạp bộ dữ liệu qua `read_model_inputs`, dựng pipeline tiền xử lý A/B và `LGBMClassifier`.
  - `metrics.py`: tính AP, ROC-AUC, log loss, F1/Precision/Recall/Accuracy, tổng hợp theo fold, quy tắc dung sai và tìm ngưỡng F1-max.
  - `evaluate.py`: bộ chạy CV theo từng vòng, kiểm tra quy tắc mép, thực thi các giai đoạn `freeze`, `report_only` và đánh giá tập test.
  - `visualization.py`: xây dựng bảng dữ liệu chung và vẽ toàn bộ biểu đồ lưu vào `figures/gradient_boosting/`.
- `results/gradient_boosting/`: lưu các bảng kết quả CSV (`cv_folds.csv`, `cv_summary.csv`, `tree_curves.csv`, `oof_predictions.csv`, `report_only.csv`, `report_only_curves.csv`, `test_metrics.csv`, `test_predictions.csv`).

### Chạy kiểm thử tự động

Từ thư mục gốc của repo, chạy bộ kiểm thử (`unittest`, bao phủ unit test, kiểm tra chống rò rỉ dữ liệu, smoke test và tính tái lập; không đọc nhãn `y_test.csv` và không ghi vào `results/`):

`uv run python -m unittest discover -s tests`

### Notebook thực thi và chẩn đoán

- **Chạy các giai đoạn huấn luyện & đánh giá:** `notebooks/gradient_boosting_run.ipynb` (gồm các giai đoạn `cv`, `freeze`, `report`, `test`).
  > **Cảnh báo:** Giai đoạn `test` chỉ được phép chạy **đúng một lần** theo hợp đồng §10 và **đã hoàn tất** (ghi nhận tại `results/gradient_boosting/test_metrics.csv` và `test_predictions.csv`; lần chạy lại duy nhất để lưu xác suất từng dòng ở commit `19f7b4a`, cho kết quả trùng lần đầu). Hàm `test` từ chối chạy khi một trong hai tệp này đã tồn tại. Không chạy lại giai đoạn `test`.
  >
- **Chẩn đoán và tái tạo biểu đồ:** `notebooks/gradient_boosting.ipynb` — chỉ đọc lại `configs/gradient_boosting.yaml` và các tệp CSV trong `results/gradient_boosting/` để tái tạo bảng tổng hợp và biểu đồ trong `figures/gradient_boosting/` mà không fit lại mô hình.
