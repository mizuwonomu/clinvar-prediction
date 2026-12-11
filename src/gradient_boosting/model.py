"""LightGBM model family: config, model definition and data loading.

The config grammar (including the rounds and their candidates) is interpreted here. Scoring and
selection live in `src.gradient_boosting.metrics` and `src.gradient_boosting.evaluate`.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.paths import CONFIGS, FEATURE_RETAINED
from study_retained import read_model_inputs  # also provides RareConsequence for unpickling

MODEL_LABEL = "LightGBM"
TUNED_KEYS = ("preprocessing", "n_estimators", "num_leaves", "min_child_samples",
              "subsample", "colsample_bytree", "reg_lambda", "is_unbalance")

PARAM_TYPES = {"preprocessing": str, "n_estimators": int, "num_leaves": int,
               "min_child_samples": int, "subsample": float, "colsample_bytree": float,
               "reg_lambda": float, "is_unbalance": bool}
TOP_LEVEL_KEYS = {"model", "input_set", "data", "preprocessing", "fixed", "baseline", "rounds",
                  "simplicity_order", "selection", "report_only", "final"}
DATA_KEYS = {"n_train", "n_test", "n_folds", "fold_size"}
FINAL_KEYS = ("config_id", "params", "threshold", "cv_ap", "cv_ap_se")


def load_config(path: Path | None = None) -> dict:
    """Đọc config YAML (mặc định `configs/gradient_boosting.yaml`) và kiểm tra bằng `validate_config`."""
    path = Path(path) if path else CONFIGS / "gradient_boosting.yaml"
    with path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    validate_config(cfg)
    return cfg


def save_config(cfg: dict, path: Path) -> None:
    """Ghi config ra YAML, giữ thứ tự khóa, ký tự tiếng Việt và không ngắt dòng.

    Nhờ vậy đọc rồi ghi lại không làm đổi file (xem `test_config_file_is_save_config_fixed_point`),
    nên diff của các round do quy tắc mép thêm vào chỉ gồm phần mới."""
    with Path(path).open("w", encoding="utf-8") as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False, allow_unicode=True,
                       default_flow_style=None, width=1000)


def config_id(params: dict) -> str:
    """Mã định danh ổn định của một cấu hình: `khóa=giá_trị` cho mọi khóa trong `TUNED_KEYS`.

    Thứ tự khóa cố định, bool viết `true`/`false`, float viết bằng `repr` (vd `1.0`), nên cùng
    một cấu hình luôn cho cùng một mã. Mã này là khóa nối giữa config, các file log và hình."""
    def render(value):
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, float):
            return repr(value)
        return str(value)

    return ",".join(f"{key}={render(params[key])}" for key in TUNED_KEYS)


def validate_params(fixed: dict, params: dict) -> None:
    """Chặn các tổ hợp mà LightGBM sẽ lặng lẽ bỏ qua hoặc không cho phép.

    `subsample < 1` không có tác dụng khi `subsample_freq == 0`; `is_unbalance` và
    `scale_pos_weight` chỉ được đặt một trong hai."""
    if params.get("subsample", 1.0) < 1 and fixed.get("subsample_freq", 0) == 0:
        raise ValueError("subsample < 1 has no effect while subsample_freq == 0")
    if params.get("is_unbalance") is True and "scale_pos_weight" in fixed:
        raise ValueError("is_unbalance=true cannot be combined with scale_pos_weight")


def _check_type(key: str, value, where: str) -> None:
    """Báo lỗi nếu `value` không đúng kiểu ghi trong `PARAM_TYPES`.

    So kiểu chính xác (`type(...) is`), nên `1` không được dùng thay `1.0` và `True` không được
    dùng thay `1`: hai cách viết đó sẽ cho `config_id` khác nhau."""
    expected = PARAM_TYPES[key]
    if type(value) is not expected:
        raise ValueError(f"{where}: {key}={value!r} must be {expected.__name__}")


def validate_config(cfg: dict) -> None:
    """Kiểm tra toàn bộ config khi đọc, để lỗi trong YAML lộ ra ngay chứ không phải giữa lượt CV.

    Báo `ValueError` ở luật đầu tiên bị vi phạm. Các nhóm luật: khóa cấp trên cùng, model, bộ
    input và cỡ dữ liệu theo data contract; `random_state` = 42; baseline đủ khóa và đúng kiểu;
    mỗi round có luật chọn hợp lệ, tham số (kể cả giá trị mở rộng) đúng kiểu và mọi ứng viên qua
    `validate_params`; baseline là một ứng viên của round đầu; khối `final` (nếu đã freeze) đủ khóa."""
    # Khóa cấp trên cùng, model, bộ input và cỡ dữ liệu theo data contract
    keys = set(cfg)
    if keys != TOP_LEVEL_KEYS:
        raise ValueError(f"config keys mismatch: missing {sorted(TOP_LEVEL_KEYS - keys)}, "
                         f"unexpected {sorted(keys - TOP_LEVEL_KEYS)}")
    if cfg["model"] != "LGBMClassifier":
        raise ValueError(f"model must be LGBMClassifier, got {cfg['model']!r}")
    if cfg["input_set"] != "RandomForest":
        raise ValueError(f"input_set must be RandomForest, got {cfg['input_set']!r}")
    data = cfg["data"]
    if not isinstance(data, dict) or set(data) != DATA_KEYS:
        raise ValueError(f"data must define exactly {sorted(DATA_KEYS)}")
    for key, value in data.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"data.{key}={value!r} must be a positive int")
    if data["n_train"] != data["n_folds"] * data["fold_size"]:
        raise ValueError("data.n_train must equal data.n_folds * data.fold_size")
    if cfg["fixed"].get("random_state") != 42:
        raise ValueError("fixed.random_state must be 42")

    # Baseline: đủ các khóa được tune, đúng kiểu, tổ hợp hợp lệ
    baseline = cfg["baseline"]
    if set(baseline) != set(TUNED_KEYS):
        raise ValueError(f"baseline must define exactly {list(TUNED_KEYS)}")
    for key, value in baseline.items():
        _check_type(key, value, "baseline")
    validate_params(cfg["fixed"], baseline)

    # Từng round: luật chọn, kiểu của tham số và giá trị mở rộng, tính hợp lệ của mọi ứng viên
    for rnd in cfg["rounds"]:
        where = f"round {rnd['name']}"
        if rnd.get("rule") not in ("tolerance", "must_beat_current"):
            raise ValueError(f"{where}: rule {rnd.get('rule')!r} must be tolerance or must_beat_current")
        for key, values in rnd.get("params", {}).items():
            if key not in PARAM_TYPES:
                raise ValueError(f"{where}: unknown param {key}")
            for value in values:
                _check_type(key, value, where)
        if "params" in rnd:
            for key, by_side in rnd.get("expand", {}).items():
                for batches in by_side.values():
                    for value in itertools.chain.from_iterable(batches):
                        _check_type(key, value, f"{where} expand")
            for candidate in round_candidates(rnd, baseline):
                validate_params(cfg["fixed"], candidate)

    # Baseline phải được chấm ngay ở round đầu để làm mốc so sánh cho `summarize` và `beats`
    first_ids = {config_id(c) for c in round_candidates(cfg["rounds"][0], baseline)}
    if config_id(baseline) not in first_ids:
        raise ValueError("baseline config_id is not among the first round's candidates")

    # Khối final chỉ có sau bước freeze
    final = cfg["final"]
    if final is not None:
        missing = [key for key in FINAL_KEYS if key not in final]
        if missing:
            raise ValueError(f"final is missing keys {missing}")


def load_train(cfg: dict, feature_dir: Path = FEATURE_RETAINED) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Train inputs, labels and fold ids, all indexed by source_row and verified to align."""
    feature_dir, data = Path(feature_dir), cfg["data"]
    X = read_model_inputs(feature_dir, cfg["input_set"], "train")
    y = pd.read_csv(feature_dir / "y_train.csv", index_col="source_row")["CLASS"].astype(int)
    folds = pd.read_csv(feature_dir / "fold_assignments.csv", index_col="source_row",
                        usecols=["source_row", "variant_fold", "gene_fold"])
    try:
        pd.testing.assert_index_equal(X.index, y.index)
        pd.testing.assert_index_equal(X.index, folds.index)
    except AssertionError as error:
        raise ValueError(f"train files do not align on source_row: {error}") from error
    if len(X) != data["n_train"]:
        raise ValueError(f"expected {data['n_train']} train rows, got {len(X)}")
    if set(folds.variant_fold) != set(range(1, data["n_folds"] + 1)):
        raise ValueError(f"variant_fold must take values 1..{data['n_folds']}")
    if not (folds.variant_fold.value_counts() == data["fold_size"]).all():
        raise ValueError(f"each variant_fold must have {data['fold_size']} rows")
    return X, y, folds


def load_test(cfg: dict, feature_dir: Path = FEATURE_RETAINED) -> tuple[pd.DataFrame, pd.Series]:
    """Test inputs and labels indexed by source_row. Only the final stage may call this."""
    feature_dir = Path(feature_dir)
    X = read_model_inputs(feature_dir, cfg["input_set"], "test")
    y = pd.read_csv(feature_dir / "y_test.csv", index_col="source_row")["CLASS"].astype(int)
    try:
        pd.testing.assert_index_equal(X.index, y.index)
    except AssertionError as error:
        raise ValueError(f"test files do not align on source_row: {error}") from error
    n_test = cfg["data"]["n_test"]
    if len(X) != n_test:
        raise ValueError(f"expected {n_test} test rows, got {len(X)}")
    return X, y


def to_dense(X) -> np.ndarray:
    """Densify a (possibly sparse) matrix as float64, keeping NaN."""
    if sparse.issparse(X):
        X = X.toarray()
    return np.asarray(X, dtype=np.float64)


def build_preprocessor(kind: str, input_set: str) -> Pipeline:
    """Unfitted clone of the RF preprocessor; B skips numeric median imputation."""
    if kind not in ("A", "B"):
        raise ValueError(f"preprocessing must be 'A' or 'B', got {kind!r}")
    pre = clone(joblib.load(FEATURE_RETAINED / input_set / "preprocessor.joblib"))
    if kind == "B":
        pre.set_params(columns__numeric__impute="passthrough")
    return Pipeline([*pre.steps, ("dense", FunctionTransformer(to_dense))])


def build_pipeline(cfg: dict, params: dict, n_trees: int) -> Pipeline:
    """Pipeline chưa fit: preprocessor A hoặc B theo `params`, rồi `LGBMClassifier` với `n_trees` cây.

    `n_trees` truyền riêng thay vì lấy `params["n_estimators"]` vì khi chấm đường cong số cây,
    `fit_fold` fit một lần với số cây lớn nhất. Tham số cố định lấy từ `cfg["fixed"]`."""
    validate_params(cfg["fixed"], params)
    tuned = {k: params[k] for k in TUNED_KEYS if k not in ("preprocessing", "n_estimators")}
    model = LGBMClassifier(**cfg["fixed"], **tuned, n_estimators=n_trees)
    return Pipeline([("preprocess", build_preprocessor(params["preprocessing"], cfg["input_set"])), ("model", model)])


def relative_values(spec: dict, center: int, steps: list) -> list[int]:
    """Convert declared steps (ladder indices or tree offsets) into absolute values near `center`."""
    if "ladder" in spec:
        ladder = spec["ladder"]
        if center not in ladder:
            raise ValueError(f"{center} is not on the ladder {ladder}")
        at = ladder.index(center)
        return [ladder[at + s] for s in steps if 0 <= at + s < len(ladder)]
    return [center + o for o in steps if center + o >= spec["minimum"]]


def round_candidates(rnd: dict, current: dict) -> list[dict]:
    """Candidates of a round merged onto the current choice, in declared order.

    `params` rounds: Cartesian product. `relative` rounds: values around current[param]."""
    if "params" in rnd:
        keys = list(rnd["params"])
        return [{**current, **dict(zip(keys, values))}
                for values in itertools.product(*(rnd["params"][key] for key in keys))]
    out = []
    for key, spec in rnd["relative"].items():
        steps = spec["steps"] if "ladder" in spec else spec["offsets"]
        out += [{**current, key: value} for value in relative_values(spec, current[key], steps)]
    return out
