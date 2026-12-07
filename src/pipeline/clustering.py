"""K-Prototypes clustering and mixed-type validation metrics."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import gower
import numpy as np
import pandas as pd
from kmodes.kmodes import KModes
from kmodes.kprototypes import KPrototypes
from kmodes.util import encode_features
from joblib import Parallel, delayed
from loguru import logger
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.metrics import silhouette_samples, silhouette_score

from config import KPROTOTYPES_N_INIT, KPROTOTYPES_N_JOBS, RANDOM_STATE
from intuitive_kprototypes import IntuitiveKPrototypes, NonMembershipStrategy

DEFAULT_INIT_METHODS = ("huang", "cao")
DATA_ROW_INIT = "data_rows"
MIXED_DISTANCE_CONTRACT = "gower_numeric_asymmetric_binary_v1"
SYMMETRIC_DISTANCE_CONTRACT = "gower_numeric_symmetric_binary_v1"
INTUITIVE_SELECTION_METRIC = f"silhouette_{MIXED_DISTANCE_CONTRACT}"
ClusteringBackend = Literal["kprototypes", "intuitive"]


@dataclass(frozen=True)
class KPrototypesResult:
    """Best K-Prototypes result for one feature set."""

    matrix: np.ndarray
    binary_feature_names: list[str]
    labels: np.ndarray
    score: float
    init: str
    fit_time_seconds: float
    cluster_sizes: list[int]
    labels_hash: str
    silhouette_sample_std: float
    silhouette_negative_fraction: float
    cost: float = float("nan")
    backend: str = "kprototypes"


@dataclass(frozen=True)
class IntuitiveClusteringResult:
    """Intuitive-K-prototypes result for one feature set."""

    matrix: np.ndarray
    binary_feature_names: list[str]
    labels: np.ndarray
    score: float
    init: str | None
    fit_time_seconds: float
    cluster_sizes: list[int]
    labels_hash: str
    converged: bool
    n_iter: int
    init_strategy: str
    lambda_init: float | None
    mu_param: float
    gamma: float
    beta: float
    empty_cluster_policy: str
    min_cluster_size: int
    initial_prototype_indices: list[int]
    final_cost: float
    final_numeric_phi: dict[str, float]
    final_categorical_phi: dict[str, float]
    final_numeric_weights: dict[str, float]
    final_categorical_weights: dict[str, float]
    final_numeric_weights_scaled: dict[str, float]
    final_categorical_weights_scaled: dict[str, float]
    silhouette_sample_std: float
    silhouette_negative_fraction: float
    view_weight_alpha: float | None = None
    view_weighted_score: float | None = None
    mu_convention: str = "eq26"


MixedClusteringResult = KPrototypesResult | IntuitiveClusteringResult
DEFAULT_INTUITIVE_INIT_STRATEGY = "farthest_first"
DEFAULT_INTUITIVE_STRICT_INIT = False
DEFAULT_INTUITIVE_MAX_ITER = 100
DEFAULT_INTUITIVE_EMPTY_CLUSTER_POLICY = "raise"
DEFAULT_INTUITIVE_MIN_CLUSTER_SIZE = 1
INTUITIVE_NUMERIC_INPUT = "h_fused"
INTUITIVE_NUMERIC_PREPROCESSING = "none"
INTUITIVE_CATEGORICAL_INPUT = "fpmax_binary_features"
INTUITIVE_NON_MEMBERSHIP = "paper"
INTUITIVE_ZERO_PHI_POLICY = "paper_literal_zero_weight"
INTUITIVE_DISTANCE_MODE = "paper_scaled_attribute_weights"
INTUITIVE_VIEW_WEIGHTED_DISTANCE_MODE = "view_weighted_attribute_weights_v1"
INTUITIVE_STOPPING_MODE = "exact_assignment"


def is_valid_partition(
    labels: np.ndarray,
    n_clusters: int,
    min_size: int = 2,
) -> bool:
    """Return whether labels use exactly ``n_clusters`` clusters of ``min_size``+."""

    _, counts = np.unique(np.asarray(labels), return_counts=True)
    return len(counts) == n_clusters and bool((counts >= min_size).all())


def labels_hash(labels: np.ndarray) -> str:
    """Return a stable short hash for a label assignment."""

    labels_arr = np.asarray(labels, dtype=np.int64)
    digest = hashlib.sha256(labels_arr.tobytes()).hexdigest()
    return digest[:16]


def cluster_sizes(labels: np.ndarray, n_clusters: int) -> list[int]:
    """Return cluster sizes with empty clusters represented as zeros."""

    return np.bincount(np.asarray(labels, dtype=int), minlength=n_clusters).tolist()


def _feature_value_map(
    columns: pd.Index,
    values: np.ndarray,
    value_name: str,
) -> dict[str, float]:
    """Map a model vector to its dataframe feature names in column order."""

    feature_names = [str(column) for column in columns]
    if len(set(feature_names)) != len(feature_names):
        msg = f"Feature names must be unique when recording {value_name}."
        raise ValueError(msg)
    values_array = np.asarray(values, dtype=float)
    if values_array.shape != (len(feature_names),):
        msg = (
            f"{value_name} must contain one value per feature: "
            f"expected {len(feature_names)}, got {values_array.shape}."
        )
        raise ValueError(msg)
    return dict(zip(feature_names, values_array.astype(float).tolist(), strict=True))


def compute_gower_distance(df: pd.DataFrame) -> np.ndarray:
    """Compute range-normalized Gower distance for numeric features."""

    if df.shape[1] == 0:
        msg = "At least one feature is required to compute Gower distance."
        raise ValueError(msg)
    if len(df.select_dtypes(include=[np.number]).columns) != df.shape[1]:
        msg = "Numeric Gower distance requires numeric feature columns."
        raise ValueError(msg)
    return np.asarray(gower.gower_matrix(df.reset_index(drop=True)), dtype=float)


def compute_mixed_gower_distance(
    continuous_df: pd.DataFrame,
    binary_df: pd.DataFrame,
) -> np.ndarray:
    """Combine numeric Gower and asymmetric binary contributions by feature."""

    if len(continuous_df) != len(binary_df):
        msg = "Continuous and binary views must contain the same rows."
        raise ValueError(msg)

    numeric_count = continuous_df.shape[1]
    binary_count = binary_df.shape[1]
    if numeric_count == 0 and binary_count == 0:
        msg = "At least one view is required to compute mixed Gower distance."
        raise ValueError(msg)

    numeric_distance = (
        compute_gower_distance(continuous_df)
        if numeric_count
        else np.zeros((len(binary_df), len(binary_df)), dtype=float)
    )
    if binary_count == 0:
        return numeric_distance

    binary_distance, binary_union_count = _asymmetric_binary_distance(binary_df)
    numerator = numeric_distance * numeric_count + binary_distance * binary_union_count
    denominator = numeric_count + binary_union_count
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0,
    )


def compute_symmetric_mixed_gower_distance(
    continuous_df: pd.DataFrame,
    binary_df: pd.DataFrame,
) -> np.ndarray:
    """Compute the symmetric-Gower ablation for one mixed feature set."""

    combined_df, _, _ = make_mixed_features(continuous_df, binary_df)
    return np.asarray(gower.gower_matrix(combined_df), dtype=float)


def _asymmetric_binary_distance(
    binary_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Jaccard distance and pairwise nonzero-union feature counts."""

    binary = binary_df.to_numpy(dtype=float)
    if not np.isfinite(binary).all() or not np.isin(binary, (0.0, 1.0)).all():
        msg = "Asymmetric binary features must contain only finite 0/1 values."
        raise ValueError(msg)

    binary = binary.astype(np.int64, copy=False)
    row_sums = binary.sum(axis=1, dtype=np.int64)
    intersection = binary @ binary.T
    union_count = row_sums[:, None] + row_sums[None, :] - intersection
    mismatch_count = row_sums[:, None] + row_sums[None, :] - 2 * intersection
    distance = np.divide(
        mismatch_count,
        union_count,
        out=np.zeros_like(union_count, dtype=float),
        where=union_count > 0,
    )
    return distance, union_count


def compute_view_weighted_gower_distance(
    continuous_df: pd.DataFrame,
    binary_df: pd.DataFrame,
    view_weight_alpha: float,
) -> np.ndarray:
    """Compute a pairwise distance that balances latent and pattern views."""

    if not 0 <= view_weight_alpha <= 1:
        msg = "view_weight_alpha must satisfy 0 <= view_weight_alpha <= 1."
        raise ValueError(msg)

    has_numeric = continuous_df.shape[1] > 0
    has_binary = binary_df.shape[1] > 0
    if has_numeric and has_binary:
        numeric_distance = compute_gower_distance(continuous_df.reset_index(drop=True))
        binary_distance, binary_union_count = _asymmetric_binary_distance(
            binary_df.reset_index(drop=True),
        )
        binary_available = binary_union_count > 0
        numerator = view_weight_alpha * numeric_distance + (
            (1.0 - view_weight_alpha) * binary_distance * binary_available
        )
        denominator = view_weight_alpha + ((1.0 - view_weight_alpha) * binary_available)
        return np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 0,
        )
    if has_numeric:
        return compute_gower_distance(continuous_df.reset_index(drop=True))
    if has_binary:
        binary_distance, _ = _asymmetric_binary_distance(
            binary_df.reset_index(drop=True),
        )
        return binary_distance

    msg = "At least one view is required to compute a distance matrix."
    raise ValueError(msg)


def compute_silhouette(distance_matrix: np.ndarray, labels: np.ndarray) -> float:
    """Compute silhouette score from a precomputed distance matrix."""

    return float(silhouette_score(distance_matrix, labels, metric="precomputed"))


def compute_silhouette_diagnostics(
    distance_matrix: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float, float]:
    """Return mean, sample dispersion, and negative-sample share for Silhouette."""

    samples = silhouette_samples(distance_matrix, labels, metric="precomputed")
    return (
        float(np.mean(samples)),
        float(np.std(samples)),
        float(np.mean(samples < 0.0)),
    )


def minmax_scale_block(df: pd.DataFrame) -> pd.DataFrame:
    """Map each column to [0, 1]; constant columns become 0.0."""

    values = df.to_numpy(dtype=float)
    low = values.min(axis=0)
    span = values.max(axis=0) - low
    scaled = np.divide(
        values - low,
        span,
        out=np.zeros_like(values),
        where=span > 0,
    )
    return pd.DataFrame(scaled, columns=df.columns, index=df.index)


def make_mixed_features(
    continuous_df: pd.DataFrame,
    binary_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[int], list[str]]:
    """Combine continuous and binary data for K-Prototypes."""

    n_numeric = continuous_df.shape[1]
    binary_feature_names = binary_df.columns.tolist()
    combined_df = pd.concat(
        [
            continuous_df.reset_index(drop=True),
            binary_df.astype(object).reset_index(drop=True),
        ],
        axis=1,
    )
    categorical_idx = list(range(n_numeric, n_numeric + len(binary_feature_names)))

    return combined_df, categorical_idx, binary_feature_names


@dataclass(frozen=True)
class KPrototypesFit:
    """Best valid restart of a K-Prototypes-family fit."""

    labels: np.ndarray
    init: str
    cost: float
    fit_seconds: float
    backend: str


def _restart_seed(random_state: int, restart: int) -> int:
    """Seed of one restart; report seeds never share a restart."""

    return random_state * KPROTOTYPES_N_INIT + restart


def _data_row_starts(
    matrix: np.ndarray,
    categorical_idx: list[int],
    n_clusters: int,
    random_state: int,
) -> Callable[[int], dict[str, object]]:
    """Per-restart start centres taken from real rows of ``matrix``.

    kmodes draws the numeric start centres from a Gaussian around the mean. With many
    clusters some of them land away from the data and stay empty, so no start works.
    Rows picked k-means++ style, as K-Means does, are always on the data.
    """

    numeric_idx = [i for i in range(matrix.shape[1]) if i not in categorical_idx]
    numeric = matrix[:, numeric_idx].astype(float)
    codes, _ = encode_features(matrix[:, categorical_idx])

    def start(restart: int) -> dict[str, object]:
        _, rows = kmeans_plusplus(
            numeric, n_clusters, random_state=_restart_seed(random_state, restart)
        )
        return {"init": [numeric[rows], codes[rows]]}

    return start


def _best_valid_restart(
    build_model: Callable[..., KModes | KPrototypes],
    matrix: np.ndarray,
    fit_kwargs: dict[str, object],
    n_clusters: int,
    random_state: int,
    start_overrides: Callable[[int], dict[str, object]] | None = None,
    n_jobs: int = 1,
) -> tuple[np.ndarray, float] | None:
    """Cheapest valid single restart, skipping restarts that cannot initialize.

    One failed initialization makes kmodes abandon every restart of a fit. Running
    the restarts one at a time, each with its own seed, keeps the ones that work.
    ``start_overrides`` maps a restart number to extra model settings, such as the
    start centres; the restarts run on ``n_jobs`` processes.
    """

    def run(restart: int) -> tuple[np.ndarray, float] | None:
        single = build_model(
            n_init=1,
            random_state=_restart_seed(random_state, restart),
            n_jobs=1,
            **(start_overrides(restart) if start_overrides else {}),
        )
        try:
            labels = single.fit_predict(matrix, **fit_kwargs)
        except ValueError as error:
            if "could not initialize" not in str(error):
                raise
            return None
        return labels, float(single.cost_)

    outcomes = Parallel(n_jobs=n_jobs)(
        delayed(run)(restart) for restart in range(KPROTOTYPES_N_INIT)
    )
    best: tuple[np.ndarray, float] | None = None
    for outcome in outcomes:
        if outcome is None:
            continue
        labels, cost = outcome
        if is_valid_partition(labels, n_clusters) and (
            best is None or cost < best[1]
        ):
            best = (labels, cost)
    return best


def _fit_from_data_rows(
    combined_df: pd.DataFrame,
    categorical_idx: list[int],
    n_clusters: int,
    random_state: int,
    n_jobs: int = 1,
) -> KPrototypesFit | None:
    """Fit K-Prototypes with the start centres taken from real data rows."""

    fit_start = perf_counter()
    matrix = combined_df.to_numpy()

    def build_model(**settings) -> KPrototypes:
        return KPrototypes(n_clusters=n_clusters, verbose=0, **settings)

    found = _best_valid_restart(
        build_model,
        matrix,
        {"categorical": categorical_idx},
        n_clusters,
        random_state,
        _data_row_starts(matrix, categorical_idx, n_clusters, random_state),
        n_jobs,
    )
    if found is None:
        return None
    labels, cost = found
    return KPrototypesFit(
        labels=labels,
        init=DATA_ROW_INIT,
        cost=cost,
        fit_seconds=perf_counter() - fit_start,
        backend="kprototypes",
    )


def fit_kprototypes_by_cost(
    combined_df: pd.DataFrame,
    categorical_idx: list[int],
    numeric_cols: list[str],
    n_clusters: int,
    init_methods: tuple[str, ...],
    random_state: int,
    verbose: bool = False,
    row_starts: bool = False,
) -> KPrototypesFit:
    """Fit K-Prototypes, K-Modes or K-Means and keep the cheapest valid restart.

    With ``row_starts`` a K-Prototypes fit skips kmodes' own inits and starts every
    restart from real data rows (k-means++ picks), as K-Means does. kmodes draws
    numeric start centres from a Gaussian, which is a worse start than K-Means gets
    and fails outright with many clusters, so a comparison with K-Means needs this.

    Restarts are compared by the algorithm's own cost, never by silhouette, so a
    reported silhouette is not the quantity that was optimised. Partitions with an
    empty or singleton cluster are discarded. kmodes' ``KPrototypes`` needs both
    kinds of columns, so categorical-only data uses ``KModes`` and numeric-only data
    uses ``KMeans``.
    """

    if not categorical_idx:
        backend = "kmeans_equivalent"
    elif not numeric_cols:
        backend = "kmodes"
    else:
        backend = "kprototypes"

    if row_starts and backend == "kprototypes":
        rows_fit = _fit_from_data_rows(
            combined_df, categorical_idx, n_clusters, random_state, KPROTOTYPES_N_JOBS
        )
        if rows_fit is None:
            msg = "No valid clustering result was produced."
            raise RuntimeError(msg)
        return rows_fit

    best: KPrototypesFit | None = None
    init_failed = False
    for init in init_methods if backend != "kmeans_equivalent" else ("k-means++",):
        fit_start = perf_counter()
        if backend == "kmeans_equivalent":
            model = KMeans(
                n_clusters=n_clusters,
                n_init=KPROTOTYPES_N_INIT,
                random_state=random_state,
            )
            labels = model.fit_predict(combined_df[numeric_cols].to_numpy(dtype=float))
            cost = float(model.inertia_)
        else:
            if backend == "kmodes":
                model_class = KModes
                # KModes special-cases the capitalised spelling of the init.
                model_init = init.capitalize()
                fit_kwargs: dict[str, object] = {}
            else:
                model_class = KPrototypes
                model_init = init
                fit_kwargs = {"categorical": categorical_idx}
            settings = {
                "n_clusters": n_clusters,
                "init": model_init,
                "n_init": KPROTOTYPES_N_INIT,
                "random_state": random_state,
                "verbose": 0,
                "n_jobs": KPROTOTYPES_N_JOBS,
            }

            def build_model(
                model_class=model_class, settings=settings, **overrides
            ) -> KModes | KPrototypes:
                return model_class(**{**settings, **overrides})

            model = build_model()
            try:
                labels = model.fit_predict(combined_df.to_numpy(), **fit_kwargs)
                cost = float(model.cost_)
            except ValueError as error:
                if "could not initialize" not in str(error):
                    raise
                logger.warning(
                    "{} init={} could not initialize; retrying its restarts "
                    "one by one.",
                    backend,
                    init,
                )
                init_failed = True
                fallback = _best_valid_restart(
                    build_model,
                    combined_df.to_numpy(),
                    fit_kwargs,
                    n_clusters,
                    random_state,
                )
                if fallback is None:
                    logger.warning(
                        "{} init={} has no valid restart; trying the next.",
                        backend,
                        init,
                    )
                    continue
                labels, cost = fallback
        fit_seconds = perf_counter() - fit_start

        valid = is_valid_partition(labels, n_clusters)
        if verbose:
            logger.info(
                "backend={} init={:<5} cost={:.4f} valid={} time={:.3f}s sizes={}",
                backend,
                init,
                cost,
                valid,
                fit_seconds,
                cluster_sizes(labels, n_clusters),
            )
        if valid and (best is None or cost < best.cost):
            best = KPrototypesFit(
                labels=labels,
                init=init,
                cost=cost,
                fit_seconds=fit_seconds,
                backend=backend,
            )

    if best is None and init_failed and backend == "kprototypes":
        logger.warning("No kprototypes init could start; starting from data rows.")
        best = _fit_from_data_rows(
            combined_df, categorical_idx, n_clusters, random_state
        )
    if best is None:
        msg = "No valid clustering result was produced."
        raise RuntimeError(msg)
    return best


def run_kprototypes(
    continuous_df: pd.DataFrame,
    binary_df: pd.DataFrame,
    n_clusters: int,
    init_methods: tuple[str, ...] = DEFAULT_INIT_METHODS,
    random_state: int = RANDOM_STATE,
    verbose: bool = True,
) -> KPrototypesResult:
    """Cluster continuous data with the provided binary features.

    Restart choice and fallbacks are described in ``fit_kprototypes_by_cost``.
    """

    combined_df, categorical_idx, binary_feature_names = make_mixed_features(
        continuous_df=continuous_df,
        binary_df=binary_df,
    )
    distance_matrix = compute_mixed_gower_distance(continuous_df, binary_df)
    fit = fit_kprototypes_by_cost(
        combined_df,
        categorical_idx,
        list(continuous_df.columns),
        n_clusters,
        init_methods,
        random_state,
        verbose=verbose,
    )
    score, sample_std, negative_fraction = compute_silhouette_diagnostics(
        distance_matrix,
        fit.labels,
    )
    return KPrototypesResult(
        matrix=combined_df.to_numpy(),
        binary_feature_names=binary_feature_names,
        labels=fit.labels,
        score=score,
        init=fit.init,
        fit_time_seconds=fit.fit_seconds,
        cluster_sizes=cluster_sizes(fit.labels, n_clusters),
        labels_hash=labels_hash(fit.labels),
        silhouette_sample_std=sample_std,
        silhouette_negative_fraction=negative_fraction,
        cost=fit.cost,
        backend=fit.backend,
    )


def run_intuitive_kprototypes(
    continuous_df: pd.DataFrame,
    binary_df: pd.DataFrame,
    n_clusters: int,
    random_state: int = RANDOM_STATE,
    lambda_init: float | None = None,
    mu_param: float = 0.5,
    mu_convention: str = "eq26",
    gamma: float = 0.5,
    beta: float = 2.0,
    max_iter: int = DEFAULT_INTUITIVE_MAX_ITER,
    init_strategy: str = DEFAULT_INTUITIVE_INIT_STRATEGY,
    strict_init: bool = DEFAULT_INTUITIVE_STRICT_INIT,
    non_membership: NonMembershipStrategy = INTUITIVE_NON_MEMBERSHIP,
    empty_cluster_policy: str = DEFAULT_INTUITIVE_EMPTY_CLUSTER_POLICY,
    min_cluster_size: int = DEFAULT_INTUITIVE_MIN_CLUSTER_SIZE,
    distance_matrix: np.ndarray | None = None,
    view_weight_alpha: float | None = None,
    view_weighted_distance_matrix: np.ndarray | None = None,
    verbose: bool = True,
) -> IntuitiveClusteringResult:
    """Cluster continuous and binary features with Intuitive-K-prototypes."""

    combined_df, _, binary_feature_names = make_mixed_features(
        continuous_df=continuous_df,
        binary_df=binary_df,
    )
    if distance_matrix is None:
        distance_matrix = compute_mixed_gower_distance(continuous_df, binary_df)

    X_num = continuous_df.to_numpy(dtype=float)
    X_cat = binary_df.astype(str).to_numpy(dtype=object)
    model_lambda_init = 0.8 if lambda_init is None else lambda_init
    model = IntuitiveKPrototypes(
        n_clusters=n_clusters,
        lambda_init=model_lambda_init,
        mu_param=mu_param,
        mu_convention=mu_convention,
        gamma=gamma,
        beta=beta,
        max_iter=max_iter,
        random_state=random_state,
        init_strategy=init_strategy,
        strict_init=strict_init,
        non_membership=non_membership,
        empty_cluster_policy=empty_cluster_policy,
        min_cluster_size=min_cluster_size,
        view_weight_alpha=view_weight_alpha,
    )
    result = model.fit(X_num=X_num, X_cat=X_cat).result_
    labels = result.labels
    score, sample_std, negative_fraction = compute_silhouette_diagnostics(
        distance_matrix,
        labels,
    )
    view_weighted_score = None
    if view_weight_alpha is not None:
        if view_weighted_distance_matrix is None:
            view_weighted_distance_matrix = compute_view_weighted_gower_distance(
                continuous_df,
                binary_df,
                view_weight_alpha,
            )
        view_weighted_score = compute_silhouette(
            view_weighted_distance_matrix,
            labels,
        )
    sizes = cluster_sizes(labels, n_clusters)
    final_cost = float(result.distances[np.arange(len(labels)), labels].sum())
    weights = result.weights

    if verbose:
        logger.info(
            "backend=intuitive silhouette={:.4f} time={:.3f}s "
            "converged={} iter={} sizes={}",
            score,
            result.fit_time_seconds,
            result.converged,
            result.n_iter,
            sizes,
        )

    return IntuitiveClusteringResult(
        matrix=combined_df.to_numpy(),
        binary_feature_names=binary_feature_names,
        labels=labels,
        score=score,
        init=None,
        fit_time_seconds=float(result.fit_time_seconds),
        cluster_sizes=sizes,
        labels_hash=labels_hash(labels),
        converged=bool(result.converged),
        n_iter=int(result.n_iter),
        init_strategy=init_strategy,
        lambda_init=lambda_init if init_strategy == "first" else None,
        mu_param=mu_param,
        gamma=gamma,
        beta=beta,
        empty_cluster_policy=empty_cluster_policy,
        min_cluster_size=min_cluster_size,
        initial_prototype_indices=result.initial_prototype_indices.astype(int).tolist(),
        final_cost=final_cost,
        final_numeric_phi=_feature_value_map(
            continuous_df.columns,
            weights.numeric_phi,
            "final_numeric_phi",
        ),
        final_categorical_phi=_feature_value_map(
            binary_df.columns,
            weights.categorical_phi,
            "final_categorical_phi",
        ),
        final_numeric_weights=_feature_value_map(
            continuous_df.columns,
            weights.numeric,
            "final_numeric_weights",
        ),
        final_categorical_weights=_feature_value_map(
            binary_df.columns,
            weights.categorical,
            "final_categorical_weights",
        ),
        final_numeric_weights_scaled=_feature_value_map(
            continuous_df.columns,
            weights.numeric_scaled,
            "final_numeric_weights_scaled",
        ),
        final_categorical_weights_scaled=_feature_value_map(
            binary_df.columns,
            weights.categorical_scaled,
            "final_categorical_weights_scaled",
        ),
        silhouette_sample_std=sample_std,
        silhouette_negative_fraction=negative_fraction,
        view_weight_alpha=view_weight_alpha,
        view_weighted_score=view_weighted_score,
        mu_convention=mu_convention,
    )
