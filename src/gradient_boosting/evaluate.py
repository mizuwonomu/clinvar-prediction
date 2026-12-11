"""Tree-count scoring, resumable CV runner, the edge rule for new rounds and the final stages.

Dependency direction: gradient_boosting (config, model, data) <- metrics <- evaluate. The CV logs
(cv_folds, tree_curves, cv_summary, report_only*) are written here; src.gradient_boosting.visualization reads them.
"""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.gradient_boosting import model as gb
from src.gradient_boosting import metrics
from src.paths import FEATURE_RETAINED, ROOT

# Log formats
FOLD_COLUMNS = ["model", "config_id", "params", "round", "scheme", "fold", "n_train", "n_valid",
                "positive_valid", "train_ap", "valid_ap", "gap", "valid_logloss", "valid_roc_auc",
                "n_iter", "converged", "max_abs_coef", "oob_ap", "fit_seconds", "git_commit", "seed"]
CURVE_COLUMNS = ["config_id", "scheme", "fold", "n_trees", "train_ap", "valid_ap"]
SKIPPED_COLUMNS = ["round", "param", "side", "new_configs", "projected_total"]
GENE_ROUND = "gene_diagnostic"
TEXT_COLUMNS = ("config_id", "params", "round", "scheme", "git_commit")
TEST_METRIC_COLUMNS = ["model", "config_id", "params", "threshold", "n_test", "accuracy", "precision",
                       "recall", "f1", "ap", "roc_auc", "log_loss", "tn", "fp", "fn", "tp",
                       "git_commit", "seed"]


def curve_max_for(cfg: dict, candidates: list[dict]) -> int:
    """Largest tree count any listed round or candidate needs; report_only is excluded."""
    counts = [c["n_estimators"] for c in candidates]
    for rnd in cfg["rounds"]:
        if rnd["name"] == "n_estimators" or rnd.get("extends") == "n_estimators":
            counts += rnd["params"]["n_estimators"]
    return max(counts)


def curve_points(curve_max: int, step: int) -> list[int]:
    """step, 2*step, ... up to curve_max, always ending at curve_max."""
    points = list(range(step, curve_max + 1, step))
    if not points or points[-1] != curve_max:
        points.append(curve_max)
    return points


def fit_fold(cfg: dict, params: dict, X_tr, y_tr, X_va, y_va,
             curve_max: int, step: int, score_at: list[int]) -> dict:
    """Fit once with curve_max trees, then score every curve point and every score_at count."""
    too_big = [k for k in score_at if k > curve_max]
    if too_big:
        raise ValueError(f"score_at {too_big} exceeds curve_max={curve_max}")
    # Fit một lần với số cây lớn nhất; số cây nhỏ hơn đọc lại bằng num_iteration, không fit lại
    pipe = gb.build_pipeline(cfg, params, curve_max)
    start = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    fit_seconds = time.perf_counter() - start
    # Biến đổi sẵn một lần để mỗi lần predict_proba không phải chạy lại preprocessor
    Xt_tr = pipe["preprocess"].transform(X_tr)
    Xt_va = pipe["preprocess"].transform(X_va)
    model = pipe["model"]
    y_tr, y_va = np.asarray(y_tr), np.asarray(y_va)

    points = curve_points(curve_max, step)
    # Điểm trên đường cong chỉ cần AP; số cây có trong score_at thì tính đủ metric và giữ xác suất valid
    curve_by_k, scores = {}, {}
    for k in sorted(set(points) | set(score_at)):
        p_tr = model.predict_proba(Xt_tr, num_iteration=k)[:, 1]
        p_va = model.predict_proba(Xt_va, num_iteration=k)[:, 1]
        if k in score_at:
            scores[k] = {**metrics.fold_scores(y_tr, p_tr, y_va, p_va), "valid_proba": p_va}
            train_ap, valid_ap = scores[k]["train_ap"], scores[k]["valid_ap"]
        else:
            train_ap, valid_ap = metrics.average_precision(y_tr, p_tr), metrics.average_precision(y_va, p_va)
        if k in points:
            curve_by_k[k] = {"n_trees": k, "train_ap": train_ap, "valid_ap": valid_ap}
    curve = [curve_by_k[k] for k in points]
    return {"fit_seconds": fit_seconds, "curve": curve, "scores": scores}


def group_rounds(cfg: dict, name: str) -> list[dict]:
    """Root round `name` and every round extending it, in file order."""
    return [r for r in cfg["rounds"] if r["name"] == name or r.get("extends") == name]


def projected_total(cfg: dict, used_ids: set[str], from_index: int, current: dict) -> int:
    """Upper bound on configs used once every root round from `from_index` on has run.

    Later rounds run around the config chosen at the end of the current group, which can differ
    from `current`, so their candidates are counted in full: a `params` round contributes its grid
    size (minus one when `current` lies in the grid), a `relative` round every declared step or
    offset (out-of-range values included). `used_ids` is not subtracted from future rounds."""
    total = len(used_ids)
    for rnd in cfg["rounds"][from_index:]:
        if "extends" in rnd:
            continue
        if "params" in rnd:
            size = int(np.prod([len(values) for values in rnd["params"].values()]))
            inside = all(current[key] in values for key, values in rnd["params"].items())
            total += size - int(inside)
        else:
            total += sum(len(spec["steps"] if "ladder" in spec else spec["offsets"])
                         for spec in rnd["relative"].values())
    return total


def _new_config_ids(rnd: dict, current: dict, used_ids: set[str]) -> set[str]:
    """Mã các ứng viên thật sự mới của `rnd`: bỏ mã đã dùng và mã của cấu hình đang giữ."""
    return {gb.config_id(c) for c in gb.round_candidates(rnd, current)} - set(used_ids) - {gb.config_id(current)}


def propose_expansions(cfg: dict, group: str, pool: pd.DataFrame, current: dict,
                       used_ids: set[str], next_index: int) -> tuple[list[dict], list[dict]]:
    """Edge rule: new rounds when the best config of the group sits at the edge of a tried range.

    `current` is the choice entering the group; `selection.budget: null` means no cap.
    Returns (new rounds, skipped-for-budget notes)."""
    root = next(r for r in cfg["rounds"] if r["name"] == group)
    members = group_rounds(cfg, group)
    params = [json.loads(p) for p in pool["params"]]
    # Cấu hình có AP trung bình cao nhất trong nhóm quyết định có mở rộng hay không
    best = params[int(np.argmax(pool["valid_ap_mean"].to_numpy()))]
    budget = cfg["selection"]["budget"]
    base_total = projected_total(cfg, used_ids, next_index, current)
    accepted: set[str] = set()
    new_rounds, skipped = [], []

    for p, sides in root.get("expand", {}).items():
        # Chỉ mở rộng khi p đã thử ít nhất 2 giá trị và cấu hình tốt nhất nằm ở mép đó
        tried = {row[p] for row in params}
        if len(tried) < 2:
            continue
        for side, edge in (("low", min(tried)), ("high", max(tried))):
            if best[p] != edge or side not in sides:
                continue
            # k = số lần đã mở rộng phía này; hết bước khai báo trong `expand` thì dừng
            k = sum(1 for r in members
                    if r.get("expansion", {}).get("param") == p and r["expansion"]["side"] == side)
            if k >= len(sides[side]):
                continue
            # Round tương đối: bước mới tính quanh giá trị hiện tại.
            # Round lưới: thay lưới của p, giữ nguyên lưới của các tham số khác.
            if "relative" in root:
                spec = root["relative"][p]
                values = gb.relative_values(spec, current[p], sides[side][k])
                if not values:
                    continue
                new_params = {p: values}
            else:
                new_params = {key: (list(sides[side][k]) if key == p else list(vals))
                              for key, vals in root["params"].items()}
            rnd = {"name": f"{group}_expand_{p}_{side}_{k + 1}", "extends": group,
                   "reason": f"Quy tắc mép: tốt nhất ở mép {side} của {p} ({best[p]})",
                   "rule": root["rule"],
                   "expansion": {"param": p, "side": side, "step": k + 1},
                   "params": new_params}
            # Cộng dồn ứng viên đã nhận để nhiều hướng mở rộng cùng lúc không vượt budget
            fresh = _new_config_ids(rnd, current, used_ids) - accepted
            total = base_total + len(accepted) + len(fresh)
            if budget is not None and total > budget:
                skipped.append({"round": group, "param": p, "side": side,
                                "new_configs": len(fresh), "projected_total": total})
            else:
                accepted |= fresh
                new_rounds.append(rnd)
    return new_rounds, skipped


@dataclass
class CvOutcome:
    """Kết quả của `run_cv`.

    `status` là `"done"` khi mọi round đã chạy xong (có `selected_id`, `selected_params`), hoặc
    `"needs_commit"` khi quy tắc mép vừa thêm round vào config: phải commit config rồi chạy lại.
    `new_rounds` là tên các round vừa thêm; `skipped` là các hướng mở rộng bị bỏ vì vượt budget."""
    status: str  # "done" | "needs_commit"
    selected_id: str | None
    selected_params: dict | None
    baseline_id: str
    new_rounds: list[str] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)


def git_commit() -> str:
    """Mã commit ngắn của HEAD để ghi vào log; trả `"unknown"` nếu không gọi được git."""
    try:
        done = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True)
        return done.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def evaluate(cfg: dict, candidates: list[tuple[str, dict, str]], X, y, fold_col: pd.Series,
             scheme: str, commit: str, curve_max: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score (config_id, params, round) candidates; one fit per (group without n_estimators) x fold."""
    root = next(r for r in cfg["rounds"] if r["name"] == "n_estimators")
    step = root["curve_step"]
    if curve_max is None:
        curve_max = curve_max_for(cfg, [params for _, params, _ in candidates])
    groups: dict[str, list[tuple[str, dict, str]]] = {}
    for item in candidates:
        key = json.dumps({k: v for k, v in item[1].items() if k != "n_estimators"}, sort_keys=True)
        groups.setdefault(key, []).append(item)

    fold_rows, curve_rows = [], []
    fold_values = fold_col.to_numpy()
    for members in groups.values():
        counts = [params["n_estimators"] for _, params, _ in members]
        for fold in sorted(np.unique(fold_values)):
            valid = fold_values == fold
            out = fit_fold(cfg, members[0][1], X[~valid], y[~valid], X[valid], y[valid],
                           curve_max, step, counts)
            y_valid = np.asarray(y[valid])
            for cid, params, rnd in members:
                k = params["n_estimators"]
                score = out["scores"][k]
                logged = {**cfg["fixed"], **{key: params[key] for key in gb.TUNED_KEYS}}
                fold_rows.append({
                    "model": gb.MODEL_LABEL, "config_id": cid, "params": json.dumps(logged, sort_keys=True),
                    "round": rnd, "scheme": scheme, "fold": int(fold), "n_train": int((~valid).sum()),
                    "n_valid": int(valid.sum()), "positive_valid": int(y_valid.sum()),
                    "train_ap": score["train_ap"], "valid_ap": score["valid_ap"],
                    "gap": score["train_ap"] - score["valid_ap"],
                    "valid_logloss": score["valid_logloss"], "valid_roc_auc": score["valid_roc_auc"],
                    "n_iter": k, "converged": np.nan, "max_abs_coef": np.nan, "oob_ap": np.nan,
                    "fit_seconds": out["fit_seconds"], "git_commit": commit,
                    "seed": cfg["fixed"]["random_state"]})
                curve_rows += [{"config_id": cid, "scheme": scheme, "fold": int(fold), **point}
                               for point in out["curve"]]
    return (pd.DataFrame(fold_rows, columns=FOLD_COLUMNS), pd.DataFrame(curve_rows, columns=CURVE_COLUMNS))


def _read_log(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read a log with identifier columns kept as text ('1234e56' must not become a float)."""
    if not path.exists():
        return pd.DataFrame(columns=columns)
    return pd.read_csv(path, dtype={c: str for c in TEXT_COLUMNS if c in columns})


def _append(frame: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Nối dòng mới vào log; tránh `pd.concat` với frame rỗng (pandas cảnh báo và có thể đổi dtype)."""
    if new.empty:
        return frame
    return new.reset_index(drop=True) if frame.empty else pd.concat([frame, new], ignore_index=True)


def _write_skipped(path: Path, notes: list[dict]) -> None:
    """Ghi các hướng mở rộng bị bỏ vì budget vào `skipped_expansions.csv`.

    Mỗi (round, param, side) chỉ một dòng; khi chạy lại, ghi chú đã có được giữ nguyên."""
    if not notes:
        return
    new = pd.DataFrame(notes, columns=SKIPPED_COLUMNS)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=SKIPPED_COLUMNS)
    key = ["round", "param", "side"]
    seen = {tuple(row) for row in old[key].itertuples(index=False, name=None)}
    fresh = new[[tuple(row) not in seen for row in new[key].itertuples(index=False, name=None)]]
    fresh = fresh.drop_duplicates(key, keep="first")
    if not fresh.empty or not path.exists():
        _append(old, fresh).to_csv(path, index=False)


def _next_root_index(cfg: dict, group: str) -> int:
    """Vị trí round gốc kế tiếp sau nhóm `group` (round gốc và các round mở rộng của nó).

    Trả `len(cfg["rounds"])` nếu đây là nhóm cuối. Là điểm bắt đầu đếm của `projected_total`."""
    last = max(i for i, r in enumerate(cfg["rounds"]) if r["name"] == group or r.get("extends") == group)
    for i in range(last + 1, len(cfg["rounds"])):
        if "extends" not in cfg["rounds"][i]:
            return i
    return len(cfg["rounds"])


def run_cv(cfg: dict, config_path: Path, X, y, folds: pd.DataFrame, output_dir: Path) -> CvOutcome:
    """Run the rounds in order, skipping config_ids already logged; stop after writing expansions."""
    require_config_committed(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    folds_path, curves_path = output_dir / "cv_folds.csv", output_dir / "tree_curves.csv"
    # Log có sẵn: các config_id đã ghi sẽ không chạy lại (resume)
    log = _read_log(folds_path, FOLD_COLUMNS)
    curves = _read_log(curves_path, CURVE_COLUMNS)
    commit = git_commit()
    n_folds = folds["variant_fold"].nunique()
    baseline_id = gb.config_id(cfg["baseline"])

    def flush():
        """Ghi log ra đĩa sau mỗi round, để dừng giữa chừng vẫn resume được."""
        log[FOLD_COLUMNS].to_csv(folds_path, index=False)
        curves[CURVE_COLUMNS].to_csv(curves_path, index=False)

    def logged_ids(scheme: str) -> set[str]:
        """Các config_id đã có trong log theo scheme (`variant` hoặc `gene`)."""
        return set(log.loc[log["scheme"] == scheme, "config_id"])

    # Chạy từng nhóm round theo thứ tự trong config; mỗi nhóm xuất phát từ cấu hình chọn ở nhóm trước
    current = cfg["baseline"]
    for root in [r for r in cfg["rounds"] if "extends" not in r]:
        entering = current
        entering_id = gb.config_id(entering)
        known = {entering_id: entering}
        group_ids: list[str] = []
        for rnd in group_rounds(cfg, root["name"]):
            candidates = gb.round_candidates(rnd, entering)
            for params in candidates:
                known[gb.config_id(params)] = params
                group_ids.append(gb.config_id(params))
            # Bỏ ứng viên đã có trong log hoặc trùng nhau trong cùng round
            done = logged_ids("variant")
            todo, queued = [], set()
            for params in candidates:
                cid = gb.config_id(params)
                if cid not in done and cid not in queued:
                    queued.add(cid)
                    todo.append((cid, params, rnd["name"]))
            # Chặn trước khi fit nếu round này làm tổng số cấu hình vượt budget
            if todo:
                n_after = len(logged_ids("variant") | {cid for cid, _, _ in todo})
                budget = cfg["selection"]["budget"]
                if budget is not None and n_after > budget:
                    raise RuntimeError(f"round {rnd['name']}: {n_after} variant configurations would "
                                       f"exceed the budget of {budget}")
                new_folds, new_curves = evaluate(cfg, todo, X, y, folds["variant_fold"], "variant", commit)
                log, curves = _append(log, new_folds), _append(curves, new_curves)
            flush()

        # Chọn trong nhóm: chỉ xét cấu hình đủ số fold, gồm cả cấu hình đang giữ khi vào nhóm.
        # tolerance: cấu hình đơn giản nhất trong khoảng dung sai của cấu hình tốt nhất;
        # must_beat_current: đối thủ duy nhất phải thắng cấu hình đang giữ theo `metrics.beats`.
        summary = metrics.summarize(log, baseline_id)
        wanted = set(group_ids) | {entering_id}
        pool = summary[(summary["scheme"] == "variant") & summary["config_id"].isin(wanted)
                       & (summary["folds"] == n_folds)]
        if root["rule"] == "tolerance":
            varied = list(root.get("params") or root["relative"])
            chosen_id = metrics.select_tolerance(pool, varied, cfg, n_folds)
        else:
            others = sorted(set(group_ids) - {entering_id})
            if len(others) != 1:
                raise ValueError(f"round {root['name']}: must_beat_current needs exactly one challenger")
            chosen_id = others[0] if metrics.beats(log, others[0], entering_id, cfg) else entering_id

        # Quy tắc mép: có round mới thì chèn ngay sau nhóm, lưu config và dừng để commit
        new_rounds, skipped = propose_expansions(cfg, root["name"], pool, entering, logged_ids("variant"),
                                                 _next_root_index(cfg, root["name"]))
        _write_skipped(output_dir / "skipped_expansions.csv", skipped)
        if new_rounds:
            last = max(i for i, r in enumerate(cfg["rounds"])
                       if r["name"] == root["name"] or r.get("extends") == root["name"])
            cfg["rounds"][last + 1:last + 1] = new_rounds
            gb.save_config(cfg, config_path)
            flush()
            return CvOutcome("needs_commit", None, None, baseline_id,
                             [r["name"] for r in new_rounds], skipped)
        current = known[chosen_id]

    # Cấu hình cuối chỉ thay baseline khi thắng baseline theo `metrics.beats`
    current_id = gb.config_id(current)
    selected = baseline_id if current_id == baseline_id else (
        current_id if metrics.beats(log, current_id, baseline_id, cfg) else baseline_id)
    selected_params = current if selected == current_id else cfg["baseline"]
    # Chấm baseline và cấu hình được chọn trên gene_fold để chẩn đoán, không dùng để chọn
    done = logged_ids("gene")
    scored = {baseline_id: cfg["baseline"], selected: selected_params}
    gene = [(cid, params, GENE_ROUND) for cid, params in scored.items() if cid not in done]
    if gene:
        new_folds, new_curves = evaluate(cfg, gene, X, y, folds["gene_fold"], "gene", commit)
        log, curves = _append(log, new_folds), _append(curves, new_curves)
    flush()
    metrics.summarize(log, baseline_id).to_csv(output_dir / "cv_summary.csv", index=False)
    return CvOutcome("done", selected, selected_params, baseline_id, [], [])


def config_is_uncommitted(path: Path) -> bool:
    """True nếu `git status` báo file có thay đổi chưa commit."""
    done = subprocess.run(["git", "status", "--porcelain", "--", str(path)], cwd=ROOT,
                          capture_output=True, text=True)
    return bool(done.stdout.strip())


def require_config_committed(config_path: Path) -> None:
    """A config that lives in the repository must be committed before it drives a run."""
    path = Path(config_path).resolve()
    if path.is_relative_to(ROOT.resolve()) and config_is_uncommitted(path):
        raise RuntimeError(f"{path} has uncommitted changes: commit the config before running cv")


def out_of_fold_proba(cfg: dict, params: dict, X, y, fold_col: pd.Series) -> np.ndarray:
    """Predicted P(CLASS=1) for every row from a model fitted on the other folds."""
    fold_values = np.asarray(fold_col)
    oof = np.full(len(X), np.nan)
    for fold in sorted(np.unique(fold_values)):
        valid = fold_values == fold
        pipe = gb.build_pipeline(cfg, params, params["n_estimators"]).fit(X[~valid], y[~valid])
        oof[valid] = pipe.predict_proba(X[valid])[:, 1]
    if np.isnan(oof).any():
        raise ValueError("out-of-fold predictions contain NaN")
    return oof


def freeze(cfg: dict, config_path: Path, selected_id: str, params: dict, cv_ap: float,
           cv_ap_se: float, threshold: float) -> None:
    """Write the chosen configuration and threshold into the config's `final` block, once."""
    if cfg["final"] is not None:
        raise ValueError("final is already frozen")
    cfg["final"] = {"config_id": selected_id,
                    "params": {key: params[key] for key in gb.TUNED_KEYS},
                    "threshold": float(threshold), "cv_ap": float(cv_ap), "cv_ap_se": float(cv_ap_se)}
    gb.save_config(cfg, config_path)


def require_final_committed(cfg: dict, config_path: Path) -> None:
    """Chỉ cho chạy bước sau freeze khi đã có `final` và config đã commit.

    Nhờ vậy kết quả report và test luôn truy được về đúng một cấu hình đã commit."""
    if cfg["final"] is None:
        raise ValueError("final is not frozen yet: run freeze first")
    path = Path(config_path).resolve()
    if path.is_relative_to(ROOT.resolve()) and config_is_uncommitted(path):
        raise RuntimeError(f"{path} has uncommitted changes: commit the frozen final before this stage")


def freeze_selected(cfg: dict, config_path: Path, X, y, folds: pd.DataFrame, output_dir: Path) -> dict:
    """Finish the CV, pick the F1 threshold on out-of-fold predictions and write `final`."""
    outcome = run_cv(cfg, config_path, X, y, folds, output_dir)
    if outcome.status != "done":
        raise RuntimeError(f"cv is not finished (status {outcome.status}): commit the new rounds "
                           "and rerun cv first")
    oof = out_of_fold_proba(cfg, outcome.selected_params, X, y, folds["variant_fold"])
    threshold = metrics.f1_max_threshold(np.asarray(y), oof)
    # kept for the PR-curve and confusion-matrix figures, so they never refit the model
    pd.DataFrame({"source_row": np.asarray(X.index), "variant_fold": np.asarray(folds["variant_fold"]),
                  "y": np.asarray(y), "proba": oof}).to_csv(Path(output_dir) / "oof_predictions.csv",
                                                             index=False)
    summary = pd.read_csv(Path(output_dir) / "cv_summary.csv")
    row = summary[(summary["config_id"] == outcome.selected_id)
                  & (summary["scheme"] == "variant")].iloc[0]
    freeze(cfg, config_path, outcome.selected_id, outcome.selected_params,
           row["valid_ap_mean"], row["valid_ap_se"], threshold)
    return {"config_id": outcome.selected_id, "threshold": threshold,
            "cv_ap": row["valid_ap_mean"], "cv_ap_se": row["valid_ap_se"]}


def run_report_only(cfg: dict, config_path: Path, X, y, folds: pd.DataFrame, output_dir: Path) -> None:
    """Report-only variants at the frozen params; never touches the selection logs."""
    require_final_committed(cfg, config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    params, commit = cfg["final"]["params"], git_commit()
    variants = [(f"preprocessing={kind}", cfg, {**params, "preprocessing": kind}, None)
                for kind in cfg["report_only"]["preprocessing"]]
    for spec in cfg["report_only"]["learning_rates"]:
        shifted = {**cfg, "fixed": {**cfg["fixed"], "learning_rate": spec["learning_rate"]}}
        variants.append((f"learning_rate={spec['learning_rate']}", shifted, params,
                         max(spec["curve_max"], params["n_estimators"])))

    fold_frames, curve_frames = [], []
    for label, variant_cfg, variant_params, curve_max in variants:
        candidate = [(gb.config_id(variant_params), variant_params, "report_only")]
        new_folds, new_curves = evaluate(variant_cfg, candidate, X, y, folds["variant_fold"],
                                         "variant", commit, curve_max=curve_max)
        fold_frames.append(new_folds.assign(variant_label=label))
        curve_frames.append(new_curves.assign(variant_label=label))
    pd.concat(fold_frames, ignore_index=True)[[*FOLD_COLUMNS, "variant_label"]].to_csv(
        output_dir / "report_only.csv", index=False)
    pd.concat(curve_frames, ignore_index=True)[[*CURVE_COLUMNS, "variant_label"]].to_csv(
        output_dir / "report_only_curves.csv", index=False)


def final_fit_and_test(cfg: dict, config_path: Path, output_dir: Path, checkpoint_dir: Path,
                       feature_dir: Path = FEATURE_RETAINED) -> dict:
    """Refit on all train rows with the frozen params and score the test set exactly once."""
    require_final_committed(cfg, config_path)
    output_dir, checkpoint_dir = Path(output_dir), Path(checkpoint_dir)
    metrics_path = output_dir / "test_metrics.csv"
    predictions_path = output_dir / "test_predictions.csv"
    for path in (metrics_path, predictions_path):
        if path.exists():
            raise FileExistsError(f"{path} exists: the test set is used only once")

    final = cfg["final"]
    X, y, _ = gb.load_train(cfg, feature_dir)
    model = gb.build_pipeline(cfg, final["params"], final["params"]["n_estimators"]).fit(X, y)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, checkpoint_dir / "lightgbm_model.joblib", compress=3)

    # First and only read of the test inputs and labels: threshold and model are already frozen.
    X_test, y_test = gb.load_test(cfg, feature_dir)

    proba = model.predict_proba(X_test)[:, 1]
    scored = {"model": gb.MODEL_LABEL, "config_id": final["config_id"],
              "params": json.dumps({**cfg["fixed"], **final["params"]}, sort_keys=True),
              "threshold": final["threshold"], "n_test": len(y_test),
              **metrics.classification_metrics(y_test, proba, final["threshold"]),
              "git_commit": git_commit(), "seed": cfg["fixed"]["random_state"]}
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([scored], columns=TEST_METRIC_COLUMNS).to_csv(metrics_path, index=False)
    # kept for the test PR/ROC figure, so it never reloads the model or rereads the test inputs
    pd.DataFrame({"source_row": np.asarray(X_test.index), "y": np.asarray(y_test),
                  "proba": proba}).to_csv(predictions_path, index=False)
    return scored
