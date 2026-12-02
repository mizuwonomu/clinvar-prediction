# Dữ liệu và tiền xử lý ClinVar

Bộ dữ liệu dùng để dự đoán **mâu thuẫn trong đánh giá biến thể**. Nhãn `CLASS = 1` cho biết bộ dữ liệu ghi nhận mâu thuẫn qua trường `CLNSIGCONF`. Mỗi hàng có mã `source_row` để đối chiếu dữ liệu, nhãn và khóa biến thể với [CSV nguồn](source/clinvar_conflicting.csv).

## Chọn dữ liệu cho mô hình

| Mô hình | Bộ dữ liệu | Cách dùng |
|---|---|---|
| Logistic Regression | [LogisticRegression](feature_retained/LogisticRegression/) | 56 đặc trưng sau biến đổi, chuẩn hóa các cột số. Dùng 52.150 dòng train và 13.038 dòng test. |
| Random Forest | [RandomForest](feature_retained/RandomForest/) | 53 đặc trưng sau biến đổi, giữ thang đo của các cột số. Dùng cùng hàng và nhãn với Logistic Regression. |
| K-means | [clinvar_kmeans.zip](clinvar_kmeans.zip) | Giải nén để lấy ba ma trận thưa 42 cột. Tập train có 41.720 dòng, dev có 10.430 dòng và test có 13.038 dòng. Bộ tiền xử lý được fit trên train. |

Với hai mô hình phân loại, [feature_retained](feature_retained/) chứa bảng sạch `clean_{train,test}.csv`, nhãn `y_{train,test}.csv` và khóa biến thể `ids_{train,test}.csv`. Xem [cấu hình đã chọn](feature_retained/selected.json), [từ điển cột](feature_retained/column_dictionary.csv) và [quyết định cho 46 trường gốc](feature_retained/QUYET_DINH_46_COT.md).

Trong mỗi thư mục mô hình phân loại, `input_columns.json` lưu thứ tự cột đầu vào. `preprocessor.joblib` chứa bộ biến đổi đã fit trên train và `feature_names.json` lưu tên các cột sau biến đổi. Ví dụ sau nạp bảng đầu vào cùng nhãn theo mã dòng. Chạy từ thư mục `clinvar`.

```python
from pathlib import Path

import joblib
import pandas as pd
from study_retained import read_model_inputs

root = Path("feature_retained")
model = "LogisticRegression"  # Hoặc "RandomForest"
X = read_model_inputs(root, model, "train")
y = pd.read_csv(root / "y_train.csv", index_col="source_row")["CLASS"]
pd.testing.assert_index_equal(X.index, y.index)
matrix = joblib.load(root / model / "preprocessor.joblib").transform(X)
```

Khi chọn siêu tham số, dùng [các fold đã chia trên train](feature_retained/fold_assignments.csv) và fit lại bộ tiền xử lý trên phần huấn luyện của từng fold. Với K-means, đọc `X_train.npz`, `X_dev.npz`, `X_test.npz` bằng `scipy.sparse.load_npz`. Tập dev là fold biến thể số 1 của tập train phân loại. Các tệp `source_rows_*.npy` trong gói giữ đúng thứ tự hàng để truy vết cụm sau khi huấn luyện.

## Tái tạo và kiểm tra

Dùng Python 3.13.3. Từ thư mục `clinvar`, chạy các lệnh sau để cài môi trường, kiểm tra pipeline và tái tạo hai bộ dữ liệu mốc vào thư mục mới.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m unittest discover -q
.\.venv\Scripts\python.exe preprocess.py --input source/clinvar_conflicting.csv --output data_rerun
.\.venv\Scripts\python.exe preprocess.py --input source/clinvar_conflicting.csv --output data_multihot_rerun --consequence-encoding multihot
```

[study_retained.py](study_retained.py) dùng các bộ mốc trong `data/`, `data_multihot/`, `feature_study/pipeline/`, [cấu hình mốc](feature_study/locked.json) và các bảng kết quả theo fold để tái tạo bảng sạch và bộ đầu vào cho hai mô hình phân loại. Chạy `.\.venv\Scripts\python.exe study_retained.py --out feature_retained_rerun` để xuất sang thư mục riêng. Hai bảng [holdout_metrics.csv](feature_study/holdout_metrics.csv) và [holdout_threshold_metrics.csv](feature_study/holdout_threshold_metrics.csv) ghi nhận lần đánh giá trước trên test.

Chạy `.\.venv\Scripts\python.exe prepare_kmeans.py` để tạo lại `clinvar_kmeans.zip` từ `data_multihot/` và `feature_retained/fold_assignments.csv`. Lệnh thay thế tệp ZIP hiện có.
