"""`csi-bench report`: refresh the run index and print the comparison table (AD-13)."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from csi_bench.adapters.splitters.time_block import TimeBlock
from csi_bench.config.experiment import compute_run_id
from csi_bench.config.sweep import expand_sweep
from csi_bench.core import results_schema as rs
from csi_bench.core.errors import ConfigError, DataError
from csi_bench.core.splitplan import ROOM_HOLDOUT, find_split, read_plan_params
from csi_bench.results_api import load_metrics
from csi_bench.runner.discover import discover
from csi_bench.runner.migrate import find_legacy_dirs

DEFAULT_REFERENCE = "experiments/published_reference.yaml"
_SCORES = ("macro_f1", "accuracy")
_TIME_BLOCK = "time_block"
# The section that gets the CSI-Bench paper's Table 13 block, and its key in the reference file
_CROSS_ENV_SECTION = ("csi_bench_hp", ROOM_HOLDOUT)
_CROSS_ENV_KEY = "csi_bench_hp_cross_env"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _method(config: dict) -> str:
    """`<extractors> | <selector> | <head>`; a trainer run is `lwm_ft[last_2] | none | mlp`."""
    return " | ".join(rs.method_parts(config))


def _variant(config: dict) -> str:
    trainer = config.get("trainer")
    if trainer:
        parts = {
            "window_len": config["window_len"],
            "stride": config["stride"],
            "preprocessing": [s["name"] for s in config.get("preprocessing", [])],
            "trainer": trainer.get("params") or None,
        }
        return json.dumps(
            {k: v for k, v in parts.items() if v not in (None, {}, [])}, sort_keys=True
        )
    parts = {
        "window_len": config["window_len"],
        "stride": config["stride"],
        "preprocessing": [s["name"] for s in config.get("preprocessing", [])],
        "extractors": {e["name"]: e["params"] for e in config["extractors"] if e["params"]},
        "pooler": (config.get("pooler") or {}).get("name"),
        "feature_selection": (config.get("feature_selection") or {}).get("params") or None,
        "head": config["head"]["params"] or None,
    }
    return json.dumps({k: v for k, v in parts.items() if v not in (None, {}, [])}, sort_keys=True)


def _room_column(config: dict, dataset: str, splitter: str, split_root: str | Path) -> str:
    """The report column: the room setting, or the direction (`r1→r2`) of a `room_holdout` plan."""
    if splitter == ROOM_HOLDOUT:
        try:
            params = read_plan_params(find_split(dataset, config.get("split"), split_root))
            return rs.room_direction(
                params["train_rooms"], params["test_rooms"], params.get("exclude")
            )
        except (DataError, KeyError, TypeError):
            pass
    return rs.room_setting(config["selection"]["rooms"])


def _config_row(path: Path, root: Path, split_root: str | Path = "splits") -> dict[str, Any] | None:
    """An index row with what the run's config and status say, and no scores yet."""
    try:
        dataset, splitter, run_id = rs.parse_run_dir(path, root)
        config = yaml.safe_load(rs.config_path(run_id, root).read_text(encoding="utf-8"))
        status = _read_json(rs.status_path(run_id, root))["status"]
        row: dict[str, Any] = dict.fromkeys(f.name for f in rs.INDEX_TABLE_SCHEMA)
        row.update(
            run_id=run_id,
            status=status,
            role=config["role"],
            dataset=dataset,
            splitter=splitter,
            dirty=False,
            method=_method(config),
            room_setting=_room_column(config, dataset, splitter, split_root),
            window_len=config["window_len"],
            stride=config["stride"],
            variant=_variant(config),
            n_seeds=len(config["seeds"]),
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError, DataError):
        return None
    return row


def _read_scores(row: dict[str, Any], metrics_file: Path, provenance_file: Path) -> None:
    """Fill `row`'s score columns; each group apart, so old or partial files still index."""
    try:
        metrics = _read_json(metrics_file)
    except (OSError, ValueError):
        return
    try:
        provenance = _read_json(provenance_file)
        mean_std = metrics["mean_std"]
        scores = {}
        for split in rs.SPLIT_NAMES:
            for score in _SCORES:
                mean, std = mean_std[split][score]
                scores[f"{split}_{score}_mean"] = mean
                scores[f"{split}_{score}_std"] = std
        row["split_hash"] = provenance["split_hash"]
        row["dirty"] = bool(provenance["git"]["dirty"])
        row.update(scores)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    for split in rs.SPLIT_NAMES:  # absent before weighted F1 existed: NaN
        try:
            mean, std = metrics["mean_std"][split]["weighted_f1"]
            row[f"{split}_weighted_f1_mean"] = _float_or_nan(mean)
            row[f"{split}_weighted_f1_std"] = _float_or_nan(std)
        except (ValueError, KeyError, TypeError):
            row[f"{split}_weighted_f1_mean"] = row[f"{split}_weighted_f1_std"] = float("nan")
    try:
        lo, hi = metrics["intervals"]["test"]["weighted_f1"]
        row["test_weighted_f1_lo"], row["test_weighted_f1_hi"] = float(lo), float(hi)
    except (ValueError, KeyError, TypeError):
        row["test_weighted_f1_lo"] = row["test_weighted_f1_hi"] = float("nan")
    try:
        mean, std = metrics["mean_std"][rs.TUNING_VAL]["macro_f1"]
        row[f"{rs.TUNING_SCORE}_mean"] = float(mean)
        row[f"{rs.TUNING_SCORE}_std"] = float(std)
    except (ValueError, KeyError, TypeError):
        pass
    try:
        test = metrics["intervals"]["test"]
        bounds = {
            f"test_{score}_{side}": float(test[score][i])
            for score in _SCORES
            for i, side in enumerate(("lo", "hi"))
        }
        single = ",".join(str(c) for c in test["single_recording_classes"])
        row.update(bounds, single_recording_classes=single)
    except (ValueError, KeyError, TypeError, IndexError):
        pass


def _float_or_nan(value: Any) -> float:
    return float("nan") if value is None else float(value)


def _index_row(path: Path, root: Path, split_root: str | Path = "splits") -> dict[str, Any] | None:
    row = _config_row(path, root, split_root)
    if row is not None:
        _read_scores(row, path / rs.METRICS_FILE, path / rs.PROVENANCE_FILE)
    return row


def refresh_index(
    root: str | Path = "runs", split_root: str | Path = "splits"
) -> list[dict[str, Any]]:
    """Rebuild `runs/index.parquet` from the run directories and return its rows."""
    root = Path(root)
    rows: list[dict[str, Any]] = []
    for path in rs.iter_run_dirs(root):
        row = _index_row(path, root, split_root)
        if row is not None:
            rows.append(row)
    root.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=rs.INDEX_TABLE_SCHEMA), rs.index_path(root))
    return rows


def _pm(row: dict, split: str, score: str) -> str:
    return f"{100 * row[f'{split}_{score}_mean']:.2f}±{100 * row[f'{split}_{score}_std']:.2f}"


def _interval(row: dict, score: str) -> str:
    lo, hi = row.get(f"test_{score}_lo"), row.get(f"test_{score}_hi")
    if lo is None or hi is None or math.isnan(lo) or math.isnan(hi):
        return "[-]"
    return f"[{100 * lo:.2f}, {100 * hi:.2f}]"


def _single(row: dict) -> list[str]:
    return [c for c in (row.get("single_recording_classes") or "").split(",") if c]


def _is_number(value: Any) -> bool:
    return value is not None and not math.isnan(value)


def _cell(row: dict) -> str:
    """`F1 <mean> [lo, hi] acc <mean> [lo, hi]`, then `wF1 <mean> [lo, hi]` when the run has
    weighted F1 (runs scored before it existed have NaN and keep the old cell), with `*` if a
    class has one test recording.
    """
    labels = [("F1", "macro_f1"), ("acc", "accuracy")]
    if _is_number(row.get("test_weighted_f1_mean")):
        labels.append(("wF1", "weighted_f1"))
    scores = " ".join(
        f"{label} {100 * row[f'test_{score}_mean']:.2f} {_interval(row, score)}"
        for label, score in labels
    )
    return f"{scores} *" if _single(row) else scores


def _grid(header: list[str], body: list[list[str]]) -> list[str]:
    widths = [max(len(r[i]) for r in [header, *body]) for i in range(len(header))]
    return [
        "  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip()
        for r in [header, *body]
    ]


def _command(row: dict, root: Path) -> str:
    return f"csi-bench run {rs.config_path(row['run_id'], root)}"


def _best(rows: list[dict]) -> dict[tuple[str, str], dict]:
    """The row with the best tuning-stage val macro-F1 per (method, room setting)."""
    score = f"{rs.TUNING_SCORE}_mean"
    best: dict[tuple[str, str], dict] = {}
    for r in rows:
        key = (r["method"], r["room_setting"])
        if key not in best or r[score] > best[key][score]:
            best[key] = r
    return best


def _leakage(random_side: list[dict], block_side: list[dict], published: dict | None) -> list[str]:
    """Test accuracy of the same method and room under the random split and the time-block split.

    The random side is the reference runs of the dataset's `random_window` section, the
    time-block side the comparison runs of its `time_block` section.
    """
    random_rows = _best(random_side)
    block_rows = _best(block_side)
    order = {s: i for i, s in enumerate(rs.ROOM_SETTINGS)}
    keys = sorted(
        set(random_rows) | set(block_rows), key=lambda k: (k[0], order.get(k[1], len(order)))
    )

    def acc(row: dict | None) -> float | None:
        return None if row is None else 100 * row["test_accuracy_mean"]

    body = []
    for method, room in keys:
        random_acc = acc(random_rows.get((method, room)))
        block_acc = acc(block_rows.get((method, room)))
        diff = None if random_acc is None or block_acc is None else random_acc - block_acc
        pub = None if published is None or random_acc is None else published.get(room)
        body.append(
            [
                method,
                room,
                "-" if random_acc is None else f"{random_acc:.2f}",
                "-" if block_acc is None else f"{block_acc:.2f}",
                "-" if diff is None else f"{diff:+.2f}",
                "-" if pub is None else f"{pub:.2f}",
            ]
        )
    return _grid(
        ["method", "room", "random split", "time-block split", "difference", "published"], body
    )


def _comparison(
    rows: list[dict],
    root: Path,
    published: dict | None,
    columns: tuple[str, ...] | list[str] = rs.ROOM_SETTINGS,
) -> list[str]:
    best = _best(rows)
    methods = sorted({m for m, _ in best})
    body = [[m, *(_cell(best[m, s]) if (m, s) in best else "-" for s in columns)] for m in methods]
    if published is not None:
        body.append(["published (accuracy)", *(f"{published[s]:.2f}" for s in columns)])
    lines = _grid(["method", *columns], body)
    lines += [
        f"* {s} / {m}: single test recording for {', '.join(_single(best[m, s]))}"
        for m in methods
        for s in columns
        if (m, s) in best and _single(best[m, s])
    ]
    lines.append("")
    lines += [
        f"{m} / {s}: {_command(best[m, s], root)}"
        for m in methods
        for s in sorted({s for _, s in best})
        if (m, s) in best
    ]
    return lines


def _variants(rows: list[dict]) -> list[str]:
    body = [
        [
            r["method"],
            r["room_setting"],
            r["variant"],
            _pm(r, rs.TUNING_VAL, "macro_f1"),
            _pm(r, "val", "macro_f1"),
            _pm(r, "test", "macro_f1"),
            _interval(r, "macro_f1"),
            _pm(r, "test", "accuracy"),
            r["run_id"],
        ]
        for r in sorted(rows, key=lambda r: (r["method"], r["room_setting"], r["variant"]))
    ]
    header = [
        "method",
        "room",
        "variant",
        "tuning val F1",
        "val F1 (in-sample)",
        "test F1",
        "test F1 95%",
        "test acc",
    ]
    return _grid([*header, "run_id"], body)


def _stability(rows: list[dict], root: Path) -> list[str]:
    counts: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    totals: dict[tuple[str, str], int] = defaultdict(int)
    for r in rows:
        if " | none | " in r["method"]:
            continue
        try:
            seeds = load_metrics(r["run_id"], root)["seeds"]
        except (OSError, ValueError):
            continue
        for record in seeds.values():
            names = record.get("feature_names")
            if names is None:
                continue
            key = (r["method"], r["room_setting"])
            totals[key] += 1
            for name in names:
                counts[key][name] += 1
    lines: list[str] = []
    for key in sorted(counts):
        lines.append(f"{key[0]} / {key[1]} ({totals[key]} selections)")
        ranked = sorted(counts[key].items(), key=lambda kv: (-kv[1], kv[0]))
        lines += [f"  {name}  {n / totals[key]:.2f}" for name, n in ranked]
    return lines


def _load_reference(path: str | Path) -> dict:
    try:
        published = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["published"]
        return {s: float(published[s]) for s in rs.ROOM_SETTINGS}
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as e:
        raise ConfigError(f"cannot read published reference {path}: {e}") from e


def _load_cross_env(path: str | Path) -> dict | None:
    """The `csi_bench_hp_cross_env` block of the reference file; None if file or key is absent."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except OSError:
        return None
    except yaml.YAMLError as e:
        raise ConfigError(f"cannot read published reference {path}: {e}") from e
    block = raw.get(_CROSS_ENV_KEY) if isinstance(raw, dict) else None
    if block is None:
        return None
    try:
        models = {
            str(name): {k: float(v[k]) for k in ("acc", "acc_std", "f1", "f1_std")}
            for name, v in block["models"].items()
        }
        return {"source": str(block["source"]), "notes": str(block["notes"]), "models": models}
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise ConfigError(f"{path}: malformed {_CROSS_ENV_KEY}: {e}") from e


def _cross_env_table(reference: dict) -> list[str]:
    """The paper's cross-environment rows: accuracy and weighted F1, mean ± std %."""
    body = [
        [name, f"{v['acc']:.2f}±{v['acc_std']:.2f}", f"{v['f1']:.2f}±{v['f1_std']:.2f}"]
        for name, v in reference["models"].items()
    ]
    return [
        f"Published: {reference['source']} ({reference['notes']})",
        "Not like for like: the paper pools all 10 devices; ours are HP only, without user U02,",
        "one seed with 95% bootstrap CIs, variant chosen on val macro F1 (paper: 3 runs).",
        "The paper's F1 is weighted: compare it with our wF1 in the -user_U02 column.",
        "",
        *_grid(["model", "accuracy", "weighted F1"], body),
    ]


def sweep_run_ids(path: str | Path, split_root: str | Path = "splits") -> set[str]:
    """The run ids of a sweep file's expansion, loaded as `csi-bench sweep` loads it."""
    try:
        discover()
    except ImportError as e:
        raise ConfigError(f"adapter discovery failed: {e}") from e
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"{path}: {e}") from e
    return {compute_run_id(config, split_root) for _, config in expand_sweep(raw, str(path))}


def report(
    root: str | Path = "runs",
    all_variants: bool = False,
    include_dirty: bool = False,
    reference_path: str | Path = DEFAULT_REFERENCE,
    split_root: str | Path = "splits",
    sweep_path: str | Path | None = None,
) -> int:
    """Print the comparison table; with `sweep_path`, only runs in that sweep's expansion."""
    root = Path(root)
    keep: set[str] | None = None
    if sweep_path is not None:
        try:
            keep = sweep_run_ids(sweep_path, split_root)
        except (ConfigError, DataError) as e:
            sys.stderr.write(f"error: {e}\n")
            return 2
    try:
        rows = refresh_index(root, split_root)
    except OSError as e:
        sys.stderr.write(f"error: cannot write index: {e}\n")
        return 2
    shown = [
        r
        for r in rows
        if (keep is None or r["run_id"] in keep)
        and r["status"] == "done"
        and r["split_hash"]
        and r["val_macro_f1_mean"] is not None
        and (include_dirty or not r["dirty"])
    ]
    if keep is not None:
        absent = len(keep - {r["run_id"] for r in shown})
        if absent:
            sys.stderr.write(
                f"note: {absent} of {len(keep)} sweep runs are not reported "
                "(not in the store, not done, or dirty)\n"
            )
    usable = [r for r in shown if r[f"{rs.TUNING_SCORE}_mean"] is not None]
    if len(shown) > len(usable):
        sys.stderr.write(
            f"note: {len(shown) - len(usable)} done runs have no tuning-stage val score and are "
            f"not reported; run `csi-bench rescore-runs --runs {root}`\n"
        )
    legacy = find_legacy_dirs(root)
    if legacy:
        sys.stderr.write(
            f"note: {len(legacy)} run directories are in the old layout and not reported; "
            f"run `csi-bench migrate-runs --runs {root}`\n"
        )
    missing = sum(1 for r in usable if r["test_macro_f1_lo"] is None)
    if missing:
        sys.stderr.write(
            f"note: {missing} runs have no confidence intervals; "
            f"run `csi-bench migrate-runs --runs {root}` to fill them from saved predictions "
            "(runs whose predictions are missing stay without)\n"
        )
    sections: dict[tuple[str, str], list[dict]] = defaultdict(list)
    gaps: dict[tuple[str, str], int | None] = {}
    for r in usable:
        sections[_section_key(r, split_root, gaps)].append(r)
    try:
        for (dataset, splitter), rows_in in sections.items():
            for role in ("comparison", "reference"):
                by_column: dict[str, set[str]] = defaultdict(set)
                for r in rows_in:
                    if r["role"] == role:
                        by_column[r["room_setting"]].add(r["split_hash"])
                for column, hashes in sorted(by_column.items()):
                    if len(hashes) > 1:
                        raise ConfigError(
                            f"{dataset} / {splitter}: {role} runs in column {column} use "
                            f"different split hashes ({', '.join(sorted(hashes))}); "
                            "report them separately by moving the others out of the store"
                        )
        has_reference = any(r["role"] == "reference" for r in usable)
        published = _load_reference(reference_path) if has_reference else None
        cross_env = _load_cross_env(reference_path) if _CROSS_ENV_SECTION in sections else None
    except ConfigError as e:
        sys.stderr.write(f"error: {e}\n")
        return 2
    if not usable:
        sys.stdout.write("no finished runs to report\n")
        return 0
    out: list[str] = []
    for dataset, splitter in sorted(sections):
        heading = f"{dataset} / {splitter}"
        out += ["", heading, "=" * len(heading), ""]
        extra = cross_env if (dataset, splitter) == _CROSS_ENV_SECTION else None
        out += _section(sections[dataset, splitter], root, all_variants, published, splitter, extra)
    for dataset in sorted({d for d, _ in sections}):
        random_side = [
            r for r in sections.get((dataset, "random_window"), []) if r["role"] == "reference"
        ]
        block_side = [
            r for r in sections.get((dataset, "time_block"), []) if r["role"] == "comparison"
        ]
        if not random_side or not block_side:
            continue
        heading = f"Leakage, {dataset} (test accuracy %, random minus time-block)"
        out += ["", heading, ""]
        out += _leakage(random_side, block_side, published)
    sys.stdout.write("\n".join(out).strip("\n") + "\n")
    return 0


def _plan_gap(dataset: str, split_hash: str, split_root: str | Path) -> int | None:
    """The `gap_packets` of a committed plan, or None if the plan is missing or unreadable."""
    try:
        gap = read_plan_params(find_split(dataset, split_hash, split_root))["gap_packets"]
    except (DataError, KeyError):
        return None
    return gap if isinstance(gap, int) and not isinstance(gap, bool) else None


def _section_key(
    row: dict, split_root: str | Path, gaps: dict[tuple[str, str], int | None]
) -> tuple[str, str]:
    """`(dataset, splitter)`, or `(dataset, "time_block, gap_packets <n>")` for a `time_block`
    row whose plan's gap differs from `TimeBlock`'s default, so those runs get their own section.
    """
    dataset, splitter = row["dataset"], row["splitter"]
    if splitter != _TIME_BLOCK:
        return dataset, splitter
    key = (dataset, row["split_hash"])
    if key not in gaps:
        gaps[key] = _plan_gap(dataset, row["split_hash"], split_root)
    gap = gaps[key]
    if gap is None or gap == TimeBlock.Params().gap_packets:
        return dataset, splitter
    return dataset, f"{splitter}, gap_packets {gap}"


def _section(
    rows: list[dict],
    root: Path,
    all_variants: bool,
    published: dict | None,
    splitter: str | None = None,
    cross_env: dict | None = None,
) -> list[str]:
    """The comparison and reference tables of one `(dataset, splitter)` section.

    `cross_env` (the CSI-Bench paper's Table 13 rows) is printed right after the comparison.

    A `room_holdout` section has one column per direction present (`r1→r2`, `r2→r1`) and no
    published row; the others have the room columns `r1`, `r2`, `mixed`, unless a row's room
    setting is outside them (another dataset's rooms, e.g. `bedroom`): then one column per
    setting present and no published row.
    """
    holdout = splitter == ROOM_HOLDOUT
    if holdout:
        published = None

    def columns(table: list[dict]) -> tuple[str, ...] | list[str]:
        settings = {r["room_setting"] for r in table}
        if holdout or not settings <= set(rs.ROOM_SETTINGS):
            return sorted(settings)
        return rs.ROOM_SETTINGS

    comparison = [r for r in rows if r["role"] == "comparison"]
    reference = [r for r in rows if r["role"] == "reference"]
    out: list[str] = []
    if comparison:
        out += ["Comparison (test score of the variant with the best tuning-stage val F1)", ""]
        out += _comparison(comparison, root, None, columns(comparison))
        if cross_env is not None:
            out += ["", *_cross_env_table(cross_env)]
        if all_variants:
            out += ["", "All variants", ""] + _variants(comparison)
        stability = _stability(comparison, root)
        if stability:
            out += ["", "Feature-selection stability (fraction of selections)", ""] + stability
    if reference:
        out += ["", "Reference runs (not comparable to the table above)", ""]
        ref_columns = columns(reference)
        ref_published = published if ref_columns == rs.ROOM_SETTINGS else None
        out += _comparison(reference, root, ref_published, ref_columns)
        if all_variants:
            out += [""] + _variants(reference)
    return out[1:] if out[:1] == [""] else out
