import hashlib
import importlib.util
import json
import logging
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.fft import next_fast_len
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm


def acf_fft_batch(x: np.ndarray) -> np.ndarray:
    """Compute unbiased, variance-normalized autocorrelation curves.

    :param x: Signals with shape (segments, channels, samples).
    :returns: Autocorrelation curves with the same shape as ``x``.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    centered = x - x.mean(axis=-1, keepdims=True)
    fft_size = next_fast_len(2 * n - 1)
    spectrum = np.fft.rfft(centered, n=fft_size, axis=-1)
    autocovariance = np.fft.irfft(spectrum * spectrum.conj(), n=fft_size, axis=-1)[..., :n]
    autocovariance /= np.arange(n, 0, -1)
    variance = autocovariance[..., :1]
    return np.divide(
        autocovariance,
        variance,
        out=np.zeros_like(autocovariance),
        where=variance > 0,
    )


class SmartExperimentSplitter:
    """Create balanced, experiment-aware train, validation and test splits.

    The class performs segmentation, segment-level feature extraction,
    embedding, block clustering, block assignment, validation and reporting.
    Returned dataframes contain only grouping columns, raw feature columns,
    the target and explicitly requested information columns.

    :param dataframe: Input observations in acquisition order.
    :param group_cols: Columns identifying independent experiments or runs.
    :param feature_cols: Numeric signal channels used for split design.
    :param target_col: Classification or regression-stratum label column.
    :param seg_sz: Number of observations in each complete segment.
    :param segments_per_block: Callable mapping full segment count to target
        segments per block.
    :param data_rate: Sampling rate in Hz.
    :param info_cols: Additional columns retained in final split dataframes.
    :param min_split_segments: Experiments below this segment count are forced
        entirely into train.
    :param psd_bins: Number of Welch spectral power bands.
    :param lowpass_hz: Optional upper frequency limit imposed by acquisition
        filtering or anti-aliasing.
    :param use_pca: Whether to reduce standardized segment features with PCA.
    :param pca_variance: Cumulative explained-variance target for PCA.
    :param pca_max: Maximum number of retained PCA components.
    :param cluster_max: Maximum number of clusters per class.
    :param cluster_include_std: Include block embedding standard deviation in
        the clustering vector.
    :param cluster_include_acf: Include flattened mean block ACF in the
        clustering vector.
    :param split_ratios: Mapping from split names to desired proportions.
    :param init: Initial assignment method, ``'greedy'`` or ``'sgkf'``.
    :param method: Optimizer, ``'anneal'`` or ``'cpsat'``.
    :param weights: Objective weights for class, cluster, MMD, moment, dynamics,
        size and experiment-coverage terms.
    :param rff_dim: Number of random Fourier features for approximate RBF MMD.
    :param rff_sample_size: Number of segments used to estimate RBF bandwidth.
    :param rff_bandwidth: Optional fixed RBF kernel bandwidth.
    :param random_state: Random seed for clustering, initialization and search.
    :param n_restarts: Simulated annealing restarts.
    :param n_iter: Annealing iterations per restart.
    :param T0: Initial simulated annealing temperature.
    :param cooling: Multiplicative temperature cooling factor.
    :param candidate_pool: Number of closest-size blocks evaluated for guided
        deficit moves.
    :param tol_class: Maximum class-share deviation allowed during repair.
    :param tol_cluster: Maximum class-cluster-share deviation allowed during
        repair. Defaults to ``tol_class``.
    :param tol_size: Maximum absolute split-size deviation.
    :param tol_swap: Relative size mismatch allowed in one-for-two swaps.
    :param cov_min_segments: Experiment size at which coverage constraints
        become active.
    :param repair_candidates: Maximum number of smallest blocks examined per
        repair source and destination.
    :param max_repair_steps: Maximum repair iterations. Defaults to twice the
        number of blocks.
    :param cpsat_time_limit: CP-SAT time limit in seconds.
    :param cpsat_workers: CP-SAT search workers.
    :param n_baseline: Number of unoptimized greedy baseline assignments.
    :param report_dir: Directory for CSV reports and diagnostic plots.
    :param class_share_threshold: Acceptance threshold for class-share error.
    :param mean_ks_threshold: Acceptance threshold for mean KS statistic.
    :param baseline_mmd_percentile: Required baseline percentile for MMD².
    :param plot_lib: Report backend, ``'plotly'``, ``'matplotlib'`` or automatic.
    :param cache_dir: Directory containing the reusable block assignment.
    :param split_map: Optional existing block-assignment dataframe or CSV path.
    :param ignore_cache: Ignore and clean the managed cache before recomputing.
    :param proxy_floor_c: Minimum number of proxy segments per class.
    :param proxy_cap_exp: Maximum experiment contribution as a share of class budget.
    :param proxy_candidate_sample: Maximum candidate units evaluated per herding step.
    :param proxy_dyn_weight: Weight of ACF and PSD differences in proxy herding.
    :param proxy_curve_points: Number of curve points retained for proxy herding.
    :param proxy_rff_dim: RFF dimension for proxy selection; defaults to ``rff_dim``.
    :param proxy_mmd_multiplier: Allowed MMD² multiplier relative to the 30% proxy.
    :param proxy_plateau_tolerance: Relative MMD² improvement below which
        the curve is considered flat.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        group_cols: list[str],
        feature_cols: list[str],
        target_col: str,
        seg_sz: int,
        segments_per_block: Callable[[int], int],
        data_rate: float,
        info_cols: list[str] | None = None,
        min_split_segments: int = 3,
        psd_bins: int = 6,
        lowpass_hz: float | None = None,
        use_pca: bool = True,
        pca_variance: float = 0.95,
        pca_max: int = 10,
        cluster_max: int = 20,
        cluster_include_std: bool = True,
        cluster_include_acf: bool = False,
        split_ratios: dict[str, float] | None = None,
        init: str = 'greedy',
        method: str = 'anneal',
        weights: dict[str, float] | None = None,
        rff_dim: int = 1024,
        rff_sample_size: int = 2000,
        rff_bandwidth: float | None = None,
        random_state: int = 42,
        n_restarts: int = 20,
        n_iter: int = 200_000,
        T0: float = 1.0,
        cooling: float = 0.99995,
        candidate_pool: int = 10,
        tol_class: float = 0.01,
        tol_cluster: float | None = None,
        tol_size: float = 0.01,
        tol_swap: float = 0.10,
        cov_min_segments: int = 30,
        repair_candidates: int = 30,
        max_repair_steps: int | None = None,
        cpsat_time_limit: float = 120.0,
        cpsat_workers: int = 8,
        n_baseline: int = 200,
        report_dir: str | Path = 'split_report',
        class_share_threshold: float = 0.01,
        mean_ks_threshold: float = 0.08,
        baseline_mmd_percentile: float = 5.0,
        plot_lib: str | None = None,
        cache_dir: str | Path | None = None,
        split_map: pd.DataFrame | str | Path | None = None,
        ignore_cache: bool = False,
        proxy_floor_c: int = 30,
        proxy_cap_exp: float = 0.15,
        proxy_candidate_sample: int = 2000,
        proxy_dyn_weight: float = 3.0,
        proxy_curve_points: int = 128,
        proxy_rff_dim: int | None = None,
        proxy_mmd_multiplier: float = 1.5,
        proxy_plateau_tolerance: float = 0.02,
    ) -> None:
        if dataframe.empty:
            raise ValueError('dataframe must not be empty')
        if not group_cols or not feature_cols:
            raise ValueError('group_cols and feature_cols must not be empty')
        if seg_sz < 4:
            raise ValueError('seg_sz must be at least 4')
        if data_rate <= 0 or min_split_segments < 1:
            raise ValueError('data_rate and min_split_segments must be positive')
        if psd_bins < 1 or pca_max < 1 or cluster_max < 2:
            raise ValueError('Invalid PSD, PCA or clustering configuration')
        if not 0 < pca_variance < 1:
            raise ValueError('pca_variance must be between 0 and 1')
        if lowpass_hz is not None and not data_rate / seg_sz < lowpass_hz <= data_rate / 2:
            raise ValueError('lowpass_hz must be above 1 / segment duration and at or below Nyquist')
        if init not in {'greedy', 'sgkf'} or method not in {'anneal', 'cpsat'}:
            raise ValueError('Invalid initialization or optimization method')
        if n_restarts < 1 or n_iter < 1 or n_baseline < 0:
            raise ValueError('Invalid restart, iteration or baseline count')
        if rff_dim < 1 or rff_sample_size < 2:
            raise ValueError('Invalid RFF configuration')
        if T0 <= 0 or not 0 < cooling < 1 or candidate_pool < 1:
            raise ValueError('Invalid annealing configuration')
        if min(tol_class, tol_size, tol_swap) < 0:
            raise ValueError('Tolerances must be non-negative')
        if tol_cluster is not None and tol_cluster < 0:
            raise ValueError('tol_cluster must be non-negative')
        if not 0 < baseline_mmd_percentile < 100:
            raise ValueError('baseline_mmd_percentile must be between 0 and 100')

        self.dataframe = dataframe
        self.group_cols = list(group_cols)
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        self.seg_sz = int(seg_sz)
        self.segments_per_block_fn = segments_per_block
        self.data_rate = float(data_rate)
        self.info_cols = list(info_cols or [])
        self.min_split_segments = int(min_split_segments)
        self.psd_bins = int(psd_bins)
        self.lowpass_hz = lowpass_hz
        self.use_pca = use_pca
        self.pca_variance = pca_variance
        self.pca_max = pca_max
        self.cluster_max = cluster_max
        self.cluster_include_std = cluster_include_std
        self.cluster_include_acf = cluster_include_acf
        self.random_state = random_state

        required = set(self.group_cols + self.feature_cols + [self.target_col] + self.info_cols)
        missing = required - set(dataframe.columns)
        if missing:
            raise KeyError(f'Missing input columns: {missing}')
        if len(set(self.group_cols)) != len(self.group_cols):
            raise ValueError('group_cols contains duplicates')
        if len(set(self.feature_cols)) != len(self.feature_cols):
            raise ValueError('feature_cols contains duplicates')
        if set(self.feature_cols) & set(self.group_cols + [self.target_col]):
            raise ValueError('Feature columns must be separate from grouping and target columns')
        if set(self.info_cols) & set(self.group_cols + self.feature_cols + [self.target_col]):
            raise ValueError('info_cols must be separate from grouping, feature and target columns')

        output_internal = {
            'segment_id',
            'block_id',
            'block_uid',
            'segments_in_block',
            'forced_train',
            'cluster_id',
            'segment_uid',
            '__source_position__',
        }
        conflicts = output_internal.intersection(dataframe.columns)
        if conflicts:
            raise ValueError(f'Input contains reserved internal columns: {conflicts}')

        self.split_ratios = split_ratios or {'train': 0.70, 'test': 0.20, 'val': 0.10}
        self.split_names = list(self.split_ratios)
        self.ratios = np.asarray(list(self.split_ratios.values()), dtype=np.float64)
        if len(self.split_names) < 2 or np.any(self.ratios <= 0) or not np.isclose(self.ratios.sum(), 1.0):
            raise ValueError('split_ratios must contain at least two positive ratios summing to one')
        if 'train' not in self.split_names:
            raise ValueError('split_ratios must contain a train split')
        self.n_splits = len(self.split_names)
        self.train_idx = self.split_names.index('train')
        self.val_test_idx = [i for i, name in enumerate(self.split_names) if name in {'val', 'test'}]
        if not self.val_test_idx:
            self.val_test_idx = [i for i in range(self.n_splits) if i != self.train_idx]

        self.init = init
        self.method = method
        self.weights = {
            'class': 10.0,
            'cluster': 3.0,
            'mmd': 5.0,
            'moment': 2.0,
            'dyn': 3.0,
            'size': 100.0,
            'coverage': 1.0,
        }
        if weights is not None:
            aliases = {
                'a': 'class',
                'b': 'cluster',
                'g': 'mmd',
                'm': 'moment',
                'd': 'dyn',
                'l': 'size',
                'e': 'coverage',
            }
            normalized_weights = {aliases.get(key, key): value for key, value in weights.items()}
            unknown = set(normalized_weights) - set(self.weights)
            if unknown:
                raise KeyError(f'Unknown objective weights: {unknown}')
            self.weights.update(normalized_weights)

        self.rff_dim = rff_dim
        self.rff_sample_size = rff_sample_size
        self.rff_bandwidth = rff_bandwidth
        self.n_restarts = n_restarts
        self.n_iter = n_iter
        self.T0 = T0
        self.cooling = cooling
        self.candidate_pool = candidate_pool
        self.tol_class = tol_class
        self.tol_cluster = tol_class if tol_cluster is None else tol_cluster
        self.tol_size = tol_size
        self.tol_swap = tol_swap
        self.cov_min_segments = cov_min_segments
        self.repair_candidates = repair_candidates
        self.max_repair_steps = max_repair_steps
        self.cpsat_time_limit = cpsat_time_limit
        self.cpsat_workers = cpsat_workers
        self.n_baseline = n_baseline
        self.report_dir = Path(report_dir)
        self.class_share_threshold = class_share_threshold
        self.mean_ks_threshold = mean_ks_threshold
        self.baseline_mmd_percentile = baseline_mmd_percentile
        self.plot_lib = plot_lib
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.report_dir
        self.split_map = split_map
        self.ignore_cache = ignore_cache
        self.proxy_floor_c = proxy_floor_c
        self.proxy_cap_exp = proxy_cap_exp
        self.proxy_candidate_sample = proxy_candidate_sample
        self.proxy_dyn_weight = proxy_dyn_weight
        self.proxy_curve_points = proxy_curve_points
        self.proxy_rff_dim = rff_dim if proxy_rff_dim is None else proxy_rff_dim
        self.proxy_mmd_multiplier = proxy_mmd_multiplier
        self.proxy_plateau_tolerance = proxy_plateau_tolerance

        if proxy_floor_c < 0 or not 0 < proxy_cap_exp <= 1:
            raise ValueError('Invalid proxy class floor or experiment cap')
        if proxy_candidate_sample < 1 or proxy_curve_points < 2 or self.proxy_rff_dim < 1:
            raise ValueError('Invalid proxy sampling configuration')
        if proxy_dyn_weight < 0 or proxy_mmd_multiplier <= 0:
            raise ValueError('Proxy weights and MMD multiplier must be positive')
        if not 0 <= proxy_plateau_tolerance < 1:
            raise ValueError('proxy_plateau_tolerance must be in [0, 1)')
        if plot_lib not in {None, 'plotly', 'matplotlib'}:
            raise ValueError('plot_lib must be None, plotly or matplotlib')

        self.logger = logging.getLogger(f'{self.__class__.__module__}.{self.__class__.__name__}')
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setLevel(logging.INFO)
            handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
            self.logger.addHandler(handler)
        self._plot_backend: str | None = None
        self._select_plot_backend()

        self._segmented: pd.DataFrame | None = None
        self.segment_table: pd.DataFrame | None = None
        self.block_table: pd.DataFrame | None = None
        self.assignment: pd.DataFrame | None = None
        self.segment_split: pd.DataFrame | None = None
        self.reports_: dict[str, pd.DataFrame] | None = None
        self.split_dataframes_: dict[str, pd.DataFrame] | None = None
        self.cache_hit_: bool = False
        self.dataset_fingerprint_: str | None = None
        self.proxy_segment_ids: np.ndarray | None = None
        self.proxy_metadata_: pd.DataFrame | None = None
        self.proxy_scaler_: StandardScaler | None = None
        self.proxy_pca_: PCA | None = None
        self.pca: PCA | None = None
        self.proxy_quality_report_: pd.DataFrame | None = None
        self.proxy_class_share_report_: pd.DataFrame | None = None
        self.proxy_budget_report_: pd.DataFrame | None = None
        self.default_proxy_fraction_: float | None = None
        self.proxy_plateau_fraction_: float | None = None
        self._features_ready: bool = False
        self._segment_row_positions: np.ndarray | None = None
        self._segment_source_positions: np.ndarray | None = None

    def _select_plot_backend(self) -> None:
        """Select Plotly or Matplotlib for report generation."""
        available = {name: importlib.util.find_spec(name) is not None for name in ('plotly', 'matplotlib')}
        requested = self.plot_lib
        if requested is not None and available[requested]:
            self._plot_backend = requested
            return
        if requested is not None:
            self.logger.warning('%s is unavailable; trying the other plotting library', requested)

        if available['plotly']:
            self._plot_backend = 'plotly'
        elif available['matplotlib']:
            self._plot_backend = 'matplotlib'
        else:
            self._plot_backend = None
            self.logger.warning('No graph library is installed; CSV reports will be written without plots')

    def _clear_output_dirs(self) -> None:
        """Clean managed output directories before an explicit recomputation."""
        paths = {self.report_dir.resolve(), self.cache_dir.resolve()}
        protected = {Path.cwd().resolve(), Path.home().resolve(), Path('/').resolve()}
        if paths & protected:
            unsafe = next(iter(paths & protected))
            raise ValueError(f'Refusing to clean unsafe output directory: {unsafe}')
        for path in sorted(paths, key=lambda item: len(item.parts), reverse=True):
            if path.exists():
                self.logger.info('Cleaning previous split artifacts in %s', path)
                shutil.rmtree(path)
        for path in sorted(paths, key=lambda item: len(item.parts)):
            path.mkdir(parents=True, exist_ok=True)

    def _dataset_fingerprint(self) -> str:
        """Hash split-relevant data and the realized segmentation layout."""
        self.logger.info('Checking dataset fingerprint for split-map compatibility')
        digest = hashlib.blake2b(digest_size=20)
        columns = list(dict.fromkeys(self.group_cols + self.feature_cols + [self.target_col]))
        data_hash = pd.util.hash_pandas_object(self.dataframe[columns], index=False, categorize=True).to_numpy(
            dtype=np.uint64
        )
        segmentation_hash = pd.util.hash_pandas_object(
            self._segmented[self.group_cols + ['block_id', 'segment_id', 'block_uid']],
            index=False,
            categorize=True,
        ).to_numpy(dtype=np.uint64)
        digest.update(data_hash.tobytes())
        digest.update(segmentation_hash.tobytes())
        signature = {
            'group_cols': self.group_cols,
            'feature_cols': self.feature_cols,
            'target_col': self.target_col,
            'seg_sz': self.seg_sz,
            'data_rate': self.data_rate,
            'psd_bins': self.psd_bins,
            'lowpass_hz': self.lowpass_hz,
            'use_pca': self.use_pca,
            'pca_variance': self.pca_variance,
            'pca_max': self.pca_max,
            'cluster_max': self.cluster_max,
            'cluster_include_std': self.cluster_include_std,
            'cluster_include_acf': self.cluster_include_acf,
        }
        digest.update(json.dumps(signature, sort_keys=True, default=str).encode())
        self.dataset_fingerprint_ = digest.hexdigest()
        return self.dataset_fingerprint_

    def _build_segment_metadata(self) -> pd.DataFrame:
        """Build segment identifiers and provenance without signal features."""
        if self._segmented is None:
            self._segment()
        segment_keys = self.group_cols + ['block_uid', 'block_id', 'segment_id']
        groups = self._segmented.groupby(segment_keys, sort=False, dropna=False, observed=True).indices
        keys = list(groups)
        positions = list(groups.values())
        lengths = np.fromiter((len(pos) for pos in positions), dtype=np.int64)
        if np.any(lengths != self.seg_sz):
            raise ValueError('Every retained segment must contain exactly seg_sz rows')

        row_positions = np.stack(positions)
        source = self._segmented['__source_position__'].to_numpy(dtype=np.int64)
        source_matrix = source[row_positions]
        if np.any(np.diff(source_matrix, axis=1) <= 0):
            raise ValueError('Original row order is not preserved inside a segment')
        self._segment_source_positions = source_matrix.copy()
        self._segment_row_positions = row_positions.copy()

        table = pd.DataFrame(keys, columns=segment_keys)
        table['segment_uid'] = np.arange(len(table), dtype=np.int64)
        table['label'] = self._segmented[self.target_col].to_numpy()[row_positions[:, 0]]
        table['source_start'] = source_matrix[:, 0]
        table['source_end'] = source_matrix[:, -1]
        table['forced_train'] = (
            table.groupby(self.group_cols, sort=False, dropna=False, observed=True)['segment_id'].transform('nunique')
            < self.min_split_segments
        )

        block_label_counts = self._segmented.groupby('block_uid', sort=False, dropna=False, observed=True)[
            self.target_col
        ].nunique(dropna=False)
        if (block_label_counts != 1).any():
            raise ValueError('Target label must be constant within every block')

        self.segment_table = table
        return table

    def _save_split_map(self) -> Path:
        """Persist the block assignment with split-ratio and dataset metadata."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        assignment = self.assignment.copy()
        assignment['split_ratio'] = assignment['split'].map(self.split_ratios)
        assignment['dataset_fingerprint'] = self.dataset_fingerprint_
        path = self.cache_dir / 'block_assignment.csv'
        assignment.to_csv(path, index=False)
        self.logger.info('Saved reusable block assignment to %s', path)
        return path

    def _read_split_map(self) -> pd.DataFrame | None:
        """Load an explicit split map or the managed block-assignment cache."""
        source = self.split_map
        if source is None:
            path = self.cache_dir / 'block_assignment.csv'
            if not path.exists():
                return None
            source = path
        if isinstance(source, pd.DataFrame):
            return source.copy()
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f'Split map does not exist: {path}')
        return pd.read_csv(path)

    def _apply_cached_split_map(self, split_map: pd.DataFrame) -> None:
        """Validate and apply a cached block assignment without optimization."""
        self.logger.info('Validating cached block assignment')
        required = set(self.group_cols + ['block_id', 'split'])
        missing = required - set(split_map.columns)
        if missing:
            raise KeyError(f'Split map is missing columns: {missing}')

        fingerprint = self._dataset_fingerprint()
        if 'dataset_fingerprint' in split_map:
            fingerprints = split_map['dataset_fingerprint'].dropna().unique()
            if len(fingerprints) != 1 or fingerprints[0] != fingerprint:
                raise ValueError('Cached split map belongs to a different dataset or segmentation')
        else:
            self.logger.warning('Split map has no dataset fingerprint; validating its block layout instead')

        if 'split_ratio' in split_map:
            stored_ratios = split_map[['split', 'split_ratio']].drop_duplicates()
            expected = pd.DataFrame(
                {
                    'split': self.split_names,
                    'expected_ratio': self.ratios,
                }
            )
            checked = expected.merge(
                stored_ratios,
                on='split',
                how='left',
                validate='one_to_one',
            )
            if checked['split_ratio'].isna().any() or not np.allclose(
                checked['split_ratio'].to_numpy(dtype=np.float64),
                checked['expected_ratio'].to_numpy(dtype=np.float64),
                rtol=0,
                atol=1e-12,
            ):
                raise ValueError('Cached split ratios do not match split_ratios')
        else:
            self.logger.warning('Split map has no split_ratio metadata; checking observed segment shares')

        block_keys = self.group_cols + ['block_id']
        current = (
            self.segment_table.groupby(block_keys, sort=False, dropna=False, observed=True)
            .agg(
                block_uid=('block_uid', 'first'),
                label=('label', 'first'),
                n_segments=('segment_id', 'nunique'),
                forced_train=('forced_train', 'first'),
            )
            .reset_index()
        )
        map_columns = block_keys + ['split']
        if 'n_segments' in split_map:
            map_columns.append('n_segments')
        if 'label' in split_map:
            map_columns.append('label')
        if 'forced_train' in split_map:
            map_columns.append('forced_train')
        if 'block_uid' in split_map:
            map_columns.append('block_uid')

        cached = split_map[map_columns].copy()
        if cached.duplicated(block_keys).any():
            raise ValueError('Split map contains duplicate experiment/block keys')
        merged = current.merge(
            cached,
            on=block_keys,
            how='left',
            validate='one_to_one',
            suffixes=('', '_cached'),
            indicator=True,
        )
        if not (merged['_merge'] == 'both').all() or len(merged) != len(current):
            raise ValueError('Split map does not contain exactly the current set of blocks')
        merged = merged.drop(columns='_merge')

        for col in ('n_segments', 'label', 'forced_train', 'block_uid'):
            cached_col = f'{col}_cached'
            if cached_col in merged:
                left = merged[col]
                right = merged[cached_col]
                if col == 'label':
                    matches = left.astype(str).to_numpy() == right.astype(str).to_numpy()
                else:
                    matches = left.to_numpy() == right.to_numpy()
                if not np.all(matches):
                    raise ValueError(f'Split map does not match current block metadata: {col}')
                merged = merged.drop(columns=cached_col)

        if not merged['split'].isin(self.split_names).all():
            unknown = set(merged['split']) - set(self.split_names)
            raise ValueError(f'Split map contains unknown split names: {unknown}')
        if merged['split'].isna().any():
            raise ValueError('Split map has unassigned blocks')

        self.block_table = merged[
            self.group_cols + ['block_uid', 'block_id', 'label', 'forced_train', 'n_segments']
        ].copy()
        self.block_table['cluster_id'] = 0
        self.final_assignment_ = pd.Categorical(
            merged['split'], categories=self.split_names, ordered=True
        ).codes.astype(np.int64)
        forced = self.block_table['forced_train'].to_numpy()
        if (self.final_assignment_[forced] != self.train_idx).any():
            raise ValueError('Cached split map assigns a forced-train block outside train')

        if 'split_ratio' not in split_map:
            actual = np.bincount(
                self.final_assignment_,
                weights=self.block_table['n_segments'].to_numpy(dtype=np.float64),
                minlength=self.n_splits,
            ) / max(1, int(self.block_table['n_segments'].sum()))
            max_block_share = float(self.block_table['n_segments'].max() / self.block_table['n_segments'].sum())
            allowed = max(self.tol_size, max_block_share) + 1e-12
            if np.any(np.abs(actual - self.ratios) > allowed):
                raise ValueError('Cached split map does not match requested split ratios')

        self.assignment = self.block_table.copy()
        self.assignment['split'] = merged['split'].to_numpy()
        self.assignment['split_ratio'] = self.assignment['split'].map(self.split_ratios)
        self.segment_split = self.segment_table[
            self.group_cols + ['segment_uid', 'block_uid', 'block_id', 'segment_id']
        ].copy()
        self.segment_split['split'] = [
            self.split_names[s]
            for s in self.final_assignment_[self.segment_split['block_uid'].to_numpy(dtype=np.int64)]
        ]
        self._cache_split_index = self.final_assignment_.copy()
        self.cache_hit_ = True
        self.final_status_ = {'loaded_from_cache': True}
        self.logger.info('Loaded cached block assignment for %d blocks', len(self.block_table))

    # ------------------------------------------------------------------
    # Segmentation
    # ------------------------------------------------------------------

    def _segment(self) -> pd.DataFrame:
        """Split experiments into complete segments and fixed-size blocks.

        Tail rows are distributed between blocks as gaps and excluded. Local
        segment and block IDs reset per experiment; block UIDs are global.

        :returns: Internal segmented dataframe with source row positions.
        """
        self.logger.info('Segmenting experiments into complete segments and blocks')
        grouped = self.dataframe.groupby(
            self.group_cols,
            sort=False,
            dropna=False,
            observed=True,
        ).indices

        kept_positions = []
        segment_ids = []
        block_ids = []

        for group_key, group_positions in tqdm(grouped.items(), total=len(grouped), desc='Segmenting experiments'):
            group_positions = np.asarray(group_positions, dtype=np.int64)
            full_segments, tail_rows = divmod(len(group_positions), self.seg_sz)
            if full_segments < 1:
                raise ValueError(f'Experiment {group_key!r} has no complete segment')

            segments_per_block = int(self.segments_per_block_fn(full_segments))
            if not 1 <= segments_per_block <= full_segments:
                raise ValueError(
                    f'segments_per_block returned {segments_per_block} for '
                    f'{full_segments} full segments in experiment {group_key!r}'
                )

            n_blocks = (full_segments + segments_per_block - 1) // segments_per_block
            local_positions = np.arange(full_segments * self.seg_sz, dtype=np.int64)
            borders = [i * segments_per_block * self.seg_sz for i in range(1, n_blocks)]

            if borders:
                gap_width, gap_remainder = divmod(tail_rows, len(borders))
                for border_idx, border in enumerate(borders):
                    local_positions[border:] += gap_width + (gap_remainder if border_idx == len(borders) - 1 else 0)

            selected_positions = group_positions[local_positions]
            local_segment_ids = np.repeat(np.arange(full_segments), self.seg_sz)
            local_block_ids = np.repeat(np.arange(n_blocks), segments_per_block)[:full_segments]
            row_block_ids = np.repeat(local_block_ids, self.seg_sz)

            kept_positions.extend(selected_positions.tolist())
            segment_ids.extend(local_segment_ids.tolist())
            block_ids.extend(row_block_ids.tolist())

        order = np.argsort(np.asarray(kept_positions), kind='stable')
        source_positions = np.asarray(kept_positions, dtype=np.int64)[order]
        result = self.dataframe.iloc[source_positions].copy()
        result['segment_id'] = np.asarray(segment_ids, dtype=np.int64)[order]
        result['block_id'] = np.asarray(block_ids, dtype=np.int64)[order]

        block_keys = self.group_cols + ['block_id']
        result['block_uid'] = (
            result.groupby(block_keys, sort=False, dropna=False, observed=True).ngroup().astype(np.int64)
        )
        result['segments_in_block'] = (
            result.groupby(block_keys, sort=False, dropna=False, observed=True)['segment_id']
            .transform('nunique')
            .astype(np.int64)
        )
        result['__source_position__'] = source_positions
        self._segmented = result
        self.logger.info(
            'Segmentation complete: %d rows retained, %d segments, %d blocks',
            len(result),
            result['segment_id'].nunique() if not result.empty else 0,
            result['block_uid'].nunique() if not result.empty else 0,
        )
        return result

    # ------------------------------------------------------------------
    # Segment features and embedding
    # ------------------------------------------------------------------

    def _extract_segment_features(
        self,
        x: np.ndarray,
    ) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
        """Extract distribution, dynamics and cross-channel features.

        :param x: Raw segment tensor (segments, channels, samples).
        :returns: Feature matrix, feature names, ACF curves and log-PSD curves.
        """
        n_segments, n_channels, n_samples = x.shape
        eps = np.finfo(np.float64).tiny

        mean = x.mean(axis=-1)
        std = x.std(axis=-1)
        quantiles = np.quantile(x, [0.05, 0.25, 0.50, 0.75, 0.95], axis=-1)
        centered = x - mean[..., None]
        variance = np.mean(centered**2, axis=-1)
        standardized = np.divide(
            centered,
            np.sqrt(variance)[..., None],
            out=np.zeros_like(centered),
            where=variance[..., None] > 0,
        )
        skewness = np.mean(standardized**3, axis=-1)
        kurtosis = np.mean(standardized**4, axis=-1) - 3.0
        kurtosis[variance == 0] = 0.0

        acf = acf_fft_batch(x)
        lag_fractions = np.asarray([0.05, 0.10, 0.25, 0.50, 0.75])
        lags = np.clip(np.rint(lag_fractions * n_samples).astype(int), 1, n_samples - 1)
        acf_features = acf[..., lags]

        frequencies, psd = signal.welch(
            x,
            fs=self.data_rate,
            window='hann',
            nperseg=n_samples,
            noverlap=0,
            detrend='linear',
            scaling='density',
            axis=-1,
        )
        f_min = self.data_rate / n_samples
        f_max = min(
            self.lowpass_hz if self.lowpass_hz is not None else self.data_rate / 2,
            self.data_rate / 2,
        )
        frequency_mask = (frequencies >= f_min - 1e-12) & (frequencies <= f_max + 1e-12)
        frequencies = frequencies[frequency_mask]
        psd = psd[..., frequency_mask]
        self.psd_frequencies = frequencies.copy()
        if frequencies.size == 0:
            raise ValueError('No Welch PSD bins remain between the segment limit and upper frequency limit')
        log_psd = np.log10(np.maximum(psd, eps))

        if f_max > f_min:
            band_edges = np.geomspace(f_min, f_max, self.psd_bins + 1)
        else:
            band_edges = np.linspace(f_min, f_max, self.psd_bins + 1)
        band_indices = np.searchsorted(band_edges[1:-1], frequencies, side='right')
        band_indices = np.clip(band_indices, 0, self.psd_bins - 1)
        band_power = np.zeros((n_segments, n_channels, self.psd_bins), dtype=np.float64)
        frequency_resolution = self.data_rate / n_samples
        for band in range(self.psd_bins):
            mask = band_indices == band
            if np.any(mask):
                band_power[..., band] = psd[..., mask].sum(axis=-1) * frequency_resolution
        log_band_power = np.log10(np.maximum(band_power, eps))

        total_power = psd.sum(axis=-1, keepdims=True)
        probabilities = np.divide(
            psd,
            total_power,
            out=np.zeros_like(psd),
            where=total_power > 0,
        )
        entropy = -np.sum(probabilities * np.log(np.maximum(probabilities, eps)), axis=-1)
        if frequencies.size > 1:
            entropy /= np.log(frequencies.size)
        else:
            entropy[...] = 0.0

        mean_abs_diff = np.abs(np.diff(x, axis=-1)).mean(axis=-1)
        per_channel = np.concatenate(
            [
                mean[..., None],
                std[..., None],
                np.moveaxis(quantiles, 0, -1),
                (quantiles[3] - quantiles[1])[..., None],
                skewness[..., None],
                kurtosis[..., None],
                acf_features,
                log_band_power,
                entropy[..., None],
                mean_abs_diff[..., None],
            ],
            axis=-1,
        )
        features = per_channel.reshape(n_segments, -1)
        names = [
            'mean',
            'std',
            'q05',
            'q25',
            'q50',
            'q75',
            'q95',
            'iqr',
            'skew',
            'kurtosis',
            'acf05',
            'acf10',
            'acf25',
            'acf50',
            'acf75',
            *[f'log_power_{i}' for i in range(self.psd_bins)],
            'spectral_entropy',
            'mean_abs_diff',
        ]
        feature_names = [f'{channel}__{name}' for channel in self.feature_cols for name in names]

        if n_channels > 1:
            norms = np.sqrt(np.sum(centered**2, axis=-1, keepdims=True))
            normalized = np.divide(
                centered,
                norms,
                out=np.zeros_like(centered),
                where=norms > 0,
            )
            correlations = normalized @ normalized.swapaxes(-1, -2)
            channel_i, channel_j = np.triu_indices(n_channels, k=1)
            features = np.concatenate(
                [features, correlations[:, channel_i, channel_j]],
                axis=1,
            )
            feature_names.extend(
                f'corr__{self.feature_cols[i]}__{self.feature_cols[j]}' for i, j in zip(channel_i, channel_j)
            )

        if not np.isfinite(features).all() or not np.isfinite(acf).all() or not np.isfinite(log_psd).all():
            raise ValueError('Feature extraction produced non-finite values')
        return features, feature_names, acf, log_psd

    def _extract_features(self) -> pd.DataFrame:
        """Create numerical features and dynamics curves per complete segment.

        :returns: Segment metadata table; arrays are stored contiguously.
        """
        self.logger.info('Extracting distribution, dynamics and cross-channel features')
        if self.segment_table is None:
            self._build_segment_metadata()

        raw = self._segmented[self.feature_cols].to_numpy(dtype=np.float64)
        if not np.isfinite(raw).all():
            raise ValueError('Feature channels contain non-finite values')
        x = raw[self._segment_row_positions].transpose(0, 2, 1)
        features, names, acf, log_psd = self._extract_segment_features(x)
        self.segment_features = features
        self.segment_feature_names = names
        self.segment_acf = acf
        self.segment_log_psd = log_psd
        self._features_ready = True
        self.logger.info(
            'Feature extraction complete: %d segments, %d features, ACF %s, PSD %s',
            len(features),
            features.shape[1],
            acf.shape,
            log_psd.shape,
        )
        return self.segment_table

    def _fit_embedding(self) -> np.ndarray:
        """Standardize segment features and optionally apply PCA.

        :returns: Segment embedding used for clustering and split design.
        """
        if self.segment_table is None:
            self._build_segment_metadata()
        if not getattr(self, '_features_ready', False):
            self._extract_features()
        self.logger.info('Fitting StandardScaler and optional PCA embedding')
        variance = self.segment_features.var(axis=0)
        self.feature_mask = variance >= 1e-8
        if not self.feature_mask.any():
            raise ValueError('All segment features have variance below 1e-8')

        self.scaler = StandardScaler()
        self.scaled_features = self.scaler.fit_transform(self.segment_features[:, self.feature_mask])
        self.pca = None
        if self.use_pca and min(self.scaled_features.shape) >= 2:
            max_components = min(self.pca_max, self.scaled_features.shape[0], self.scaled_features.shape[1])
            self.pca = PCA(n_components=max_components, svd_solver='full')
            transformed = self.pca.fit_transform(self.scaled_features)
            cumulative = np.cumsum(self.pca.explained_variance_ratio_)
            n_components = min(
                int(np.searchsorted(cumulative, self.pca_variance) + 1),
                max_components,
            )
            self.Z = transformed[:, :n_components]
            self.pca_n_components_ = n_components
        else:
            self.Z = self.scaled_features.copy()
            self.pca_n_components_ = self.Z.shape[1]

        self._full_feature_sorted = np.sort(self.scaled_features, axis=0)
        self.logger.info('Embedding ready: %d dimensions', self.Z.shape[1])
        return self.Z

    # ------------------------------------------------------------------
    # Block aggregation and clustering
    # ------------------------------------------------------------------

    def _build_blocks(self) -> pd.DataFrame:
        """Aggregate segment embeddings and curves into block statistics.

        :returns: One row per block with globally unique block identifiers.
        """
        if not hasattr(self, 'Z'):
            self._fit_embedding()
        self.logger.info('Aggregating segment embeddings and dynamics into blocks')

        table = self.segment_table
        n_blocks = int(table['block_uid'].max()) + 1
        block_uid = table['block_uid'].to_numpy(dtype=np.int64)
        counts = np.bincount(block_uid, minlength=n_blocks).astype(np.int64)

        self.Sz = np.zeros((n_blocks, self.Z.shape[1]), dtype=np.float64)
        self.Sz2 = np.zeros_like(self.Sz)
        self.ACFsum = np.zeros(
            (n_blocks, self.segment_acf.shape[1], self.segment_acf.shape[2]),
            dtype=np.float64,
        )
        self.PSDsum = np.zeros(
            (n_blocks, self.segment_log_psd.shape[1], self.segment_log_psd.shape[2]),
            dtype=np.float64,
        )
        np.add.at(self.Sz, block_uid, self.Z)
        np.add.at(self.Sz2, block_uid, self.Z**2)
        np.add.at(self.ACFsum, block_uid, self.segment_acf)
        np.add.at(self.PSDsum, block_uid, self.segment_log_psd)

        mean_z = self.Sz / counts[:, None]
        variance_z = np.maximum(self.Sz2 / counts[:, None] - mean_z**2, 0.0)
        vectors = [mean_z]
        if self.cluster_include_std:
            vectors.append(np.sqrt(variance_z))
        if self.cluster_include_acf:
            vectors.append((self.ACFsum / counts[:, None, None]).reshape(n_blocks, -1))
        self.block_vectors = np.concatenate(vectors, axis=1)

        first = table.drop_duplicates('block_uid', keep='first').sort_values('block_uid')
        self.block_table = first[self.group_cols + ['block_uid', 'block_id', 'label', 'forced_train']].reset_index(
            drop=True
        )
        self.block_table['n_segments'] = counts
        if not np.array_equal(self.block_table['block_uid'].to_numpy(), np.arange(n_blocks)):
            raise RuntimeError('Internal block UID ordering is inconsistent')
        self._block_counts = counts
        self.logger.info('Built %d blocks', n_blocks)
        return self.block_table

    def _cluster_blocks(self) -> pd.DataFrame:
        """Cluster block vectors independently within each target class.

        :returns: Block table with class-local ``cluster_id`` values.
        """
        if self.block_table is None:
            self._build_blocks()
        self.logger.info('Clustering blocks within target classes')

        labels, class_values = pd.factorize(self.block_table['label'], sort=False)
        if np.any(labels < 0):
            raise ValueError('Target labels must not be missing')
        self.class_labels = class_values
        self.block_class = labels.astype(np.int64)
        self.n_classes = len(class_values)

        cluster_ids = np.zeros(len(self.block_table), dtype=np.int64)
        rng_state = self.random_state
        for class_id in tqdm(range(self.n_classes), desc='Clustering classes'):
            positions = np.flatnonzero(self.block_class == class_id)
            n_class_blocks = len(positions)
            if n_class_blocks < 4:
                continue
            k = int(np.clip(n_class_blocks // 8, 2, self.cluster_max))
            k = min(k, len(np.unique(self.block_vectors[positions], axis=0)))
            if k < 2:
                continue
            model = KMeans(n_clusters=k, n_init=10, random_state=rng_state)
            model.fit(
                self.block_vectors[positions],
                sample_weight=self._block_counts[positions],
            )
            cluster_ids[positions] = model.labels_
            rng_state += 1

        self.block_table['cluster_id'] = cluster_ids
        self.segment_table['cluster_id'] = cluster_ids[self.segment_table['block_uid'].to_numpy(dtype=np.int64)]
        cluster_index = pd.MultiIndex.from_arrays([self.block_class, cluster_ids])
        self.block_cluster, self.cluster_labels = cluster_index.factorize(sort=False)
        self.n_clusters = len(self.cluster_labels)
        self.logger.info('Block clustering complete: %d class-cluster strata', self.n_clusters)
        return self.block_table

    # ------------------------------------------------------------------
    # Additive block statistics and RFF MMD
    # ------------------------------------------------------------------

    def _estimate_rff_bandwidth(self, rng: np.random.Generator) -> float:
        """Estimate RBF bandwidth from median subsampled pairwise distance.

        :param rng: Random generator.
        :returns: Positive RBF bandwidth.
        """
        n = len(self.Z)
        sample_size = min(self.rff_sample_size, n)
        if sample_size < 2:
            return 1.0
        sample = self.Z[rng.choice(n, size=sample_size, replace=False)]
        n_pairs = min(20_000, max(2_000, sample_size * 4))
        left = rng.integers(0, sample_size, size=n_pairs)
        right = rng.integers(0, sample_size, size=n_pairs)
        distances = np.linalg.norm(sample[left] - sample[right], axis=1)
        distances = distances[distances > 0]
        return float(np.median(distances)) if distances.size else 1.0

    def _build_additive_statistics(self) -> None:
        """Build per-block RFF, moment and dynamics sums."""
        self.logger.info('Precomputing additive block statistics and RFF features')
        rng = np.random.default_rng(self.random_state)
        if self.rff_bandwidth is None:
            self.rff_bandwidth_ = self._estimate_rff_bandwidth(rng)
        else:
            if self.rff_bandwidth <= 0:
                raise ValueError('rff_bandwidth must be positive')
            self.rff_bandwidth_ = float(self.rff_bandwidth)

        omega = rng.normal(
            0.0,
            1.0 / self.rff_bandwidth_,
            size=(self.Z.shape[1], self.rff_dim),
        )
        phase = rng.uniform(0.0, 2 * np.pi, size=self.rff_dim)
        normalization = np.sqrt(2.0 / self.rff_dim)
        self.Phi = np.zeros((len(self.block_table), self.rff_dim), dtype=np.float64)
        uid = self.segment_table['block_uid'].to_numpy(dtype=np.int64)
        batch_size = 4096
        self.logger.info('Building random Fourier feature sums')
        for start in tqdm(range(0, len(self.Z), batch_size), desc='RFF batches'):
            stop = min(start + batch_size, len(self.Z))
            phi = np.cos(self.Z[start:stop] @ omega + phase) * normalization
            np.add.at(self.Phi, uid[start:stop], phi)

        n = len(self.Z)
        self.full_Z_mean = self.Z.mean(axis=0)
        self.full_Z_std = self.Z.std(axis=0)
        self.full_acf = self.segment_acf.mean(axis=0)
        self.full_psd = self.segment_log_psd.mean(axis=0)
        self.full_acf_var = max(float(np.var(self.full_acf)), 1e-8)
        self.full_psd_var = max(float(np.var(self.full_psd)), 1e-8)
        self.full_phi_mean = self.Phi.sum(axis=0) / n
        self._full_n_segments = n
        self.logger.info('Additive statistics ready: %d RFF dimensions', self.rff_dim)

    # ------------------------------------------------------------------
    # Split target preparation and initialization
    # ------------------------------------------------------------------

    def _prepare_targets(self) -> None:
        """Prepare class, cluster and experiment segment totals."""
        self.logger.info('Preparing class, cluster and experiment targets')
        self.n_blocks = len(self.block_table)
        self.n_segments = self.block_table['n_segments'].to_numpy(dtype=np.float64)
        self.forced = self.block_table['forced_train'].to_numpy(dtype=bool)
        self.block_class = self.block_class.astype(np.int64)
        self.N = int(self.n_segments.sum())

        self.W_class = np.bincount(self.block_class, weights=self.n_segments, minlength=self.n_classes)
        self.W_cluster = np.bincount(self.block_cluster, weights=self.n_segments, minlength=self.n_clusters)
        self.T_class = self.ratios[:, None] * self.W_class[None, :]
        self.T_cluster = self.ratios[:, None] * self.W_cluster[None, :]
        self.T_size = self.ratios * self.N

        experiment_index = pd.MultiIndex.from_frame(self.block_table[self.group_cols])
        self.block_experiment, self.experiment_labels = experiment_index.factorize(sort=False)
        self.block_experiment = self.block_experiment.astype(np.int64)
        self.n_experiments = len(self.experiment_labels)
        self.exp_totals = np.bincount(
            self.block_experiment,
            weights=self.n_segments,
            minlength=self.n_experiments,
        )
        self.segment_block_uid = self.segment_table['block_uid'].to_numpy(dtype=np.int64)
        self.segment_uid = self.segment_table['segment_uid'].to_numpy(dtype=np.int64)

    def _prepare(self) -> pd.DataFrame:
        """Run feature preparation, clustering and additive-statistic setup."""
        if self._segmented is None:
            self._segment()
        self._extract_features()
        self._fit_embedding()
        self._build_blocks()
        self._cluster_blocks()
        self._build_additive_statistics()
        self._prepare_targets()
        self.logger.info('Split-design preparation complete')
        return self.block_table

    def _greedy_init(self, rng: np.random.Generator) -> np.ndarray:
        """Create class-stratified largest-relative-deficit assignment.

        :param rng: Random generator for tie-breaking.
        :returns: Split index for every block.
        """
        assignment = np.full(self.n_blocks, -1, dtype=np.int64)
        assignment[self.forced] = self.train_idx
        counts = np.zeros((self.n_splits, self.n_classes), dtype=np.float64)
        forced_positions = np.flatnonzero(self.forced)
        np.add.at(
            counts,
            (np.full(len(forced_positions), self.train_idx), self.block_class[forced_positions]),
            self.n_segments[forced_positions],
        )

        for class_id in range(self.n_classes):
            candidates = np.flatnonzero((self.block_class == class_id) & ~self.forced)
            tie_break = rng.random(len(candidates))
            order = np.lexsort((tie_break, -self.n_segments[candidates], self.block_cluster[candidates]))
            for block in candidates[order]:
                target = self.T_class[:, class_id]
                deficit = (target - counts[:, class_id]) / target
                best = np.flatnonzero(np.isclose(deficit, deficit.max(), rtol=0, atol=1e-12))
                split = int(rng.choice(best))
                assignment[block] = split
                counts[split, class_id] += self.n_segments[block]
        return assignment

    def _sgkf_init(self, rng: np.random.Generator) -> np.ndarray:
        """Create a grouped stratified initialization for arbitrary split ratios.

        The number of folds is selected from the smallest requested split ratio.
        Whole folds are then assigned greedily to the split with the largest
        remaining class and size deficit. This keeps groups intact without
        hard-coding split names or a particular ratio.

        :param rng: Random generator.
        :returns: Split index for every block.
        """
        assignment = np.full(self.n_blocks, -1, dtype=np.int64)
        assignment[self.forced] = self.train_idx
        mobile_segment_mask = ~self.forced[self.segment_block_uid]
        mobile_uids = self.segment_block_uid[mobile_segment_mask]
        mobile_labels = self.block_class[mobile_uids]
        unique_mobile_uids = np.unique(mobile_uids)
        if not len(unique_mobile_uids):
            return assignment
        if len(unique_mobile_uids) < 2:
            self.logger.warning('SGKF needs at least two movable blocks; using greedy initialization')
            return self._greedy_init(rng)

        class_group_counts = np.bincount(self.block_class[unique_mobile_uids], minlength=self.n_classes)
        represented_classes = class_group_counts[class_group_counts > 0]
        desired_n_folds = max(10, int(np.ceil(10.0 / self.ratios.min())))
        n_folds = min(
            len(unique_mobile_uids),
            max(2, int(represented_classes.min())),
            desired_n_folds,
        )
        self.logger.info(
            'Creating SGKF initialization with %d folds for split ratios %s',
            n_folds,
            self.split_ratios,
        )
        cv = StratifiedGroupKFold(
            n_splits=n_folds,
            shuffle=True,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        fold_for_block = np.full(self.n_blocks, -1, dtype=np.int64)
        fold_class_counts = np.zeros((n_folds, self.n_classes), dtype=np.float64)
        fold_sizes = np.zeros(n_folds, dtype=np.float64)
        try:
            for fold, (_, test_idx) in enumerate(
                cv.split(np.zeros(len(mobile_uids)), mobile_labels, groups=mobile_uids)
            ):
                fold_blocks = np.unique(mobile_uids[test_idx])
                fold_for_block[fold_blocks] = fold
                fold_class_counts[fold] = np.bincount(mobile_labels[test_idx], minlength=self.n_classes)
                fold_sizes[fold] = len(test_idx)
        except ValueError as exc:
            raise ValueError(
                'SGKF could not create grouped stratified folds; check the number of independent blocks in each class'
            ) from exc

        if np.any(fold_for_block[unique_mobile_uids] < 0):
            raise RuntimeError('SGKF did not assign every movable block')

        class_counts = np.zeros((self.n_splits, self.n_classes), dtype=np.float64)
        forced_positions = np.flatnonzero(self.forced)
        np.add.at(
            class_counts,
            (np.full(len(forced_positions), self.train_idx), self.block_class[forced_positions]),
            self.n_segments[forced_positions],
        )
        split_sizes = class_counts.sum(axis=1)
        fold_order = np.lexsort((rng.random(n_folds), -fold_sizes))

        for fold in fold_order:
            fold_counts = fold_class_counts[fold]
            fold_size = fold_sizes[fold]
            class_before = (class_counts - self.T_class) / self.W_class[None, :]
            class_after = (class_counts + fold_counts[None, :] - self.T_class) / self.W_class[None, :]
            size_before = (split_sizes - self.T_size) / self.N
            size_after = (split_sizes + fold_size - self.T_size) / self.N
            scores = np.sum(class_after**2 - class_before**2, axis=1) + size_after**2 - size_before**2
            best_splits = np.flatnonzero(np.isclose(scores, scores.min(), rtol=0, atol=1e-12))
            split = int(rng.choice(best_splits))
            assignment[fold_for_block == fold] = split
            class_counts[split] += fold_counts
            split_sizes[split] += fold_size

        return assignment

    def _initial_assignment(self, seed: int) -> np.ndarray:
        """Build one randomized initial assignment.

        :param seed: Initialization seed.
        :returns: Split index for every block.
        """
        rng = np.random.default_rng(seed)
        return self._sgkf_init(rng) if self.init == 'sgkf' else self._greedy_init(rng)

    # ------------------------------------------------------------------
    # Incremental split aggregates and objective
    # ------------------------------------------------------------------

    def _empty_delta(self) -> dict:
        """Create an empty additive change for one split."""
        return {
            'n': 0.0,
            'class': np.zeros(self.n_classes),
            'cluster': np.zeros(self.n_clusters),
            'phi': np.zeros(self.rff_dim),
            'sz': np.zeros(self.Z.shape[1]),
            'sz2': np.zeros(self.Z.shape[1]),
            'acf': np.zeros_like(self.ACFsum[0]),
            'psd': np.zeros_like(self.PSDsum[0]),
            'exp': np.zeros(self.n_experiments),
        }

    def _set_state(self, assignment: np.ndarray) -> None:
        """Rebuild split aggregates for a complete assignment.

        :param assignment: Split index for each block.
        """
        self.assignment_state = assignment.copy()
        self.agg = {
            'n': np.zeros(self.n_splits),
            'class': np.zeros((self.n_splits, self.n_classes)),
            'cluster': np.zeros((self.n_splits, self.n_clusters)),
            'phi': np.zeros((self.n_splits, self.rff_dim)),
            'sz': np.zeros((self.n_splits, self.Z.shape[1])),
            'sz2': np.zeros((self.n_splits, self.Z.shape[1])),
            'acf': np.zeros((self.n_splits,) + self.ACFsum.shape[1:]),
            'psd': np.zeros((self.n_splits,) + self.PSDsum.shape[1:]),
            'exp': np.zeros((self.n_splits, self.n_experiments)),
        }
        np.add.at(self.agg['n'], assignment, self.n_segments)
        np.add.at(self.agg['class'], (assignment, self.block_class), self.n_segments)
        np.add.at(self.agg['cluster'], (assignment, self.block_cluster), self.n_segments)
        np.add.at(self.agg['phi'], assignment, self.Phi)
        np.add.at(self.agg['sz'], assignment, self.Sz)
        np.add.at(self.agg['sz2'], assignment, self.Sz2)
        np.add.at(self.agg['acf'], assignment, self.ACFsum)
        np.add.at(self.agg['psd'], assignment, self.PSDsum)
        np.add.at(self.agg['exp'], (assignment, self.block_experiment), self.n_segments)
        self._members = [[set() for _ in range(self.n_classes)] for _ in range(self.n_splits)]
        for block, split in enumerate(assignment):
            if not self.forced[block]:
                self._members[split][self.block_class[block]].add(block)

    def _make_delta(self, changes: list[tuple[int, int]]) -> dict | None:
        """Aggregate a proposed set of block moves.

        :param changes: ``(block_uid, destination_split)`` pairs.
        :returns: Per-split additive deltas or ``None`` for invalid moves.
        """
        block_ids = [block for block, _ in changes]
        if len(set(block_ids)) != len(block_ids):
            return None
        delta = {}
        for block, destination in changes:
            if self.forced[block] or not 0 <= destination < self.n_splits:
                return None
            source = int(self.assignment_state[block])
            if source == destination:
                return None
            for split, sign in ((source, -1.0), (destination, 1.0)):
                if split not in delta:
                    delta[split] = self._empty_delta()
                d = delta[split]
                size = self.n_segments[block]
                d['n'] += sign * size
                d['class'][self.block_class[block]] += sign * size
                d['cluster'][self.block_cluster[block]] += sign * size
                d['phi'] += sign * self.Phi[block]
                d['sz'] += sign * self.Sz[block]
                d['sz2'] += sign * self.Sz2[block]
                d['acf'] += sign * self.ACFsum[block]
                d['psd'] += sign * self.PSDsum[block]
                d['exp'][self.block_experiment[block]] += sign * size
        return delta or None

    def _local_terms(self, split: int, delta: dict | None = None) -> dict[str, float]:
        """Calculate objective terms for one split.

        :param split: Split index.
        :param delta: Optional proposed aggregate change.
        :returns: Unnormalized local objective terms.
        """

        def get(key: str):
            value = self.agg[key][split]
            return value if delta is None else value + delta[key]

        n = float(get('n'))
        class_counts = get('class')
        cluster_counts = get('cluster')
        class_term = np.sum(np.abs(class_counts - self.T_class[split]) / self.W_class)
        cluster_term = np.sum(np.abs(cluster_counts - self.T_cluster[split]) / self.W_cluster)
        size_term = max(0.0, abs(n - self.T_size[split]) / self.N - self.tol_size) ** 2
        if n <= 0:
            return {
                'class': float(class_term),
                'cluster': float(cluster_term),
                'mmd': 1.0,
                'moment': 1.0,
                'dyn': 1.0,
                'size': float(size_term),
            }

        phi_difference = get('phi') / n - self.full_phi_mean
        mmd = float(phi_difference @ phi_difference)
        z_mean = get('sz') / n
        z_std = np.sqrt(np.maximum(get('sz2') / n - z_mean**2, 0.0))
        moment = float(np.mean((z_mean - self.full_Z_mean) ** 2) + np.mean((z_std - self.full_Z_std) ** 2))
        acf_mean = get('acf') / n
        psd_mean = get('psd') / n
        dyn = float(
            np.mean((acf_mean - self.full_acf) ** 2) / self.full_acf_var
            + np.mean((psd_mean - self.full_psd) ** 2) / self.full_psd_var
        )
        return {
            'class': float(class_term),
            'cluster': float(cluster_term),
            'mmd': mmd,
            'moment': moment,
            'dyn': dyn,
            'size': float(size_term),
        }

    def _coverage_one(self, counts: np.ndarray, experiment_id: int) -> float:
        """Calculate coverage penalty for one experiment."""
        total = self.exp_totals[experiment_id]
        if total < self.cov_min_segments:
            return 0.0
        train_share = counts[self.train_idx] / total
        train_penalty = max(0.0, 0.5 - train_share) ** 2
        missing_val_test = float(counts[self.val_test_idx].sum() == 0)
        return train_penalty + missing_val_test

    def _raw_terms(self) -> dict[str, float]:
        """Calculate the complete unnormalized objective."""
        terms = {key: 0.0 for key in self.weights}
        for split in range(self.n_splits):
            local = self._local_terms(split)
            for key, value in local.items():
                terms[key] += value
        for experiment_id in range(self.n_experiments):
            terms['coverage'] += self._coverage_one(self.agg['exp'][:, experiment_id], experiment_id)
        return terms

    def _energy(self, terms: dict[str, float]) -> float:
        """Compute normalized weighted objective."""
        return float(sum(self.weights[key] * terms[key] / self.scales[key] for key in self.weights))

    def _hard_valid(self, delta: dict) -> bool:
        """Check class and class-cluster hard constraints in CP-SAT mode."""
        classes = self.agg['class'].copy()
        clusters = self.agg['cluster'].copy()
        for split, d in delta.items():
            classes[split] += d['class']
            clusters[split] += d['cluster']
        class_error = np.abs(classes - self.T_class) / self.W_class[None, :]
        cluster_error = np.abs(clusters - self.T_cluster) / self.W_cluster[None, :]
        return bool(np.all(class_error <= self.tol_class + 1e-12) and np.all(cluster_error <= self.tol_cluster + 1e-12))

    def _delta_score(self, changes: list[tuple[int, int]], delta: dict) -> float:
        """Evaluate objective change using only touched splits and experiments."""
        for split, d in delta.items():
            if self.agg['n'][split] + d['n'] <= 0:
                return np.inf
        if self.hard_constraints and not self._hard_valid(delta):
            return np.inf

        old = {key: 0.0 for key in self.weights}
        new = {key: 0.0 for key in self.weights}
        for split, d in delta.items():
            old_local = self._local_terms(split)
            new_local = self._local_terms(split, d)
            for key in old_local:
                old[key] += old_local[key]
                new[key] += new_local[key]

        touched = {self.block_experiment[block] for block, _ in changes}
        for experiment_id in touched:
            old_counts = self.agg['exp'][:, experiment_id]
            new_counts = old_counts.copy()
            for split, d in delta.items():
                new_counts[split] += d['exp'][experiment_id]
            old['coverage'] += self._coverage_one(old_counts, experiment_id)
            new['coverage'] += self._coverage_one(new_counts, experiment_id)

        return float(sum(self.weights[key] * (new[key] - old[key]) / self.scales[key] for key in self.weights))

    def _apply_changes(self, changes: list[tuple[int, int]], delta: dict | None = None) -> None:
        """Apply accepted block changes to assignments and additive aggregates."""
        if delta is None:
            delta = self._make_delta(changes)
        for split, d in delta.items():
            for key in self.agg:
                self.agg[key][split] += d[key]
        for block, destination in changes:
            source = int(self.assignment_state[block])
            class_id = self.block_class[block]
            self._members[source][class_id].remove(block)
            self._members[destination][class_id].add(block)
            self.assignment_state[block] = destination

    # ------------------------------------------------------------------
    # Move proposals and simulated annealing
    # ------------------------------------------------------------------

    def _pick_pair(self, rng: np.random.Generator) -> tuple[int, int, int | None]:
        """Choose a surplus source and deficit destination, prioritizing class."""
        error = np.abs(self.agg['class'] - self.T_class) / self.W_class[None, :]
        if error.max() > self.tol_class:
            _, class_id = np.unravel_index(np.argmax(error), error.shape)
            residual = self.agg['class'][:, class_id] - self.T_class[:, class_id]
            for source in np.argsort(-residual):
                if residual[source] <= 0 or not self._members[source][class_id]:
                    continue
                for destination in np.argsort(residual):
                    if destination != source and residual[destination] < 0:
                        return int(source), int(destination), int(class_id)
        pair = rng.choice(self.n_splits, size=2, replace=False)
        return int(pair[0]), int(pair[1]), None

    def _guided_proposal(
        self,
        source: int,
        destination: int,
        class_id: int,
        rng: np.random.Generator,
    ) -> tuple[list[tuple[int, int]] | None, dict | None]:
        """Evaluate closest-sized source blocks for a class deficit move."""
        candidates = np.fromiter(self._members[source][class_id], dtype=np.int64)
        if not candidates.size:
            return None, None
        surplus = max(0.0, self.agg['class'][source, class_id] - self.T_class[source, class_id])
        deficit = max(0.0, self.T_class[destination, class_id] - self.agg['class'][destination, class_id])
        desired = min(surplus, deficit)
        order = np.lexsort((rng.random(len(candidates)), np.abs(self.n_segments[candidates] - desired)))
        candidates = candidates[order[: self.candidate_pool]]
        best_changes: list[tuple[int, int]] | None = None
        best_delta: dict | None = None
        best_score = np.inf
        for block in candidates:
            changes = [(int(block), destination)]
            delta = self._make_delta(changes)
            if delta is None:
                continue
            score = self._delta_score(changes, delta)
            if score < best_score:
                best_changes, best_delta, best_score = changes, delta, score
        return best_changes, best_delta

    def _cycle_proposal(self, rng: np.random.Generator) -> list[tuple[int, int]] | None:
        """Propose a same-class three-split cycle."""
        if self.n_splits < 3:
            return None
        splits = rng.choice(self.n_splits, size=3, replace=False)
        common = [c for c in range(self.n_classes) if all(self._members[s][c] for s in splits)]
        if not common:
            return None
        class_id = int(rng.choice(common))
        blocks = [int(rng.choice(tuple(self._members[s][class_id]))) for s in splits]
        return [
            (blocks[0], int(splits[1])),
            (blocks[1], int(splits[2])),
            (blocks[2], int(splits[0])),
        ]

    def _random_proposal(
        self,
        source: int,
        destination: int,
        rng: np.random.Generator,
    ) -> list[tuple[int, int]] | None:
        """Propose a single move, same-class swap or one-for-two swap."""
        source_classes = [c for c in range(self.n_classes) if self._members[source][c]]
        if not source_classes:
            return None
        move_type = rng.random()
        class_id = int(rng.choice(source_classes))
        source_block = int(rng.choice(tuple(self._members[source][class_id])))
        if move_type < 0.55:
            return [(source_block, destination)]

        destination_blocks = np.fromiter(self._members[destination][class_id], dtype=np.int64)
        if not destination_blocks.size:
            return None
        if move_type < 0.85:
            same_cluster = destination_blocks[
                self.block_cluster[destination_blocks] == self.block_cluster[source_block]
            ]
            candidates = same_cluster if same_cluster.size else destination_blocks
            nearest = candidates[
                np.argsort(np.abs(self.n_segments[candidates] - self.n_segments[source_block]))[
                    : min(10, len(candidates))
                ]
            ]
            other = int(rng.choice(nearest))
            return [(source_block, destination), (other, source)]

        if len(destination_blocks) < 2:
            return None
        best_pair: np.ndarray | None = None
        best_difference = np.inf
        source_size = self.n_segments[source_block]
        attempts = min(128, max(32, 2 * len(destination_blocks)))
        for _ in range(attempts):
            pair = rng.choice(destination_blocks, size=2, replace=False)
            difference = abs(source_size - self.n_segments[pair].sum())
            if difference < best_difference:
                best_pair, best_difference = pair, difference
        if best_pair is None or best_difference / max(source_size, 1) > self.tol_swap:
            return None
        return [
            (source_block, destination),
            (int(best_pair[0]), source),
            (int(best_pair[1]), source),
        ]

    def _run_annealing(self, initial_assignment: np.ndarray) -> tuple[np.ndarray, float]:
        """Run multi-restart simulated annealing with incremental scoring."""
        self.logger.info(
            'Starting simulated annealing: %d restarts × %d iterations',
            self.n_restarts,
            self.n_iter,
        )
        self._set_state(initial_assignment)
        best_assignment = initial_assignment.copy()
        best_score = self._energy(self._raw_terms())

        for restart in tqdm(range(self.n_restarts), desc='Annealing restarts'):
            seed = self.random_state + restart
            start_assignment = (
                initial_assignment if restart == 0 or self.hard_constraints else self._initial_assignment(seed)
            )
            self._set_state(start_assignment)
            rng = np.random.default_rng(seed + 10_000)
            current_score = self._energy(self._raw_terms())
            temperature = self.T0

            for _ in tqdm(
                range(self.n_iter),
                desc=f'Annealing {restart + 1}/{self.n_restarts}',
                leave=False,
                mininterval=1.0,
            ):
                changes: list[tuple[int, int]] | None = (
                    self._cycle_proposal(rng) if self.n_splits >= 3 and rng.random() < 0.05 else None
                )
                if changes is None:
                    source, destination, class_id = self._pick_pair(rng)
                    if class_id is not None:
                        changes, _ = self._guided_proposal(source, destination, class_id, rng)
                    if changes is None:
                        changes = self._random_proposal(source, destination, rng)

                if changes:
                    delta = self._make_delta(changes)
                    if delta is not None:
                        delta_energy = self._delta_score(changes, delta)
                        accept = delta_energy < 0 or rng.random() < np.exp(-delta_energy / max(temperature, 1e-12))
                        if accept:
                            self._apply_changes(changes, delta)
                            current_score += delta_energy
                            if current_score < best_score:
                                best_score = current_score
                                best_assignment = self.assignment_state.copy()
                temperature *= self.cooling

            self.logger.info(
                'Annealing restart %d/%d complete; best normalized score %.6f',
                restart + 1,
                self.n_restarts,
                best_score,
            )

        return best_assignment, best_score

    # ------------------------------------------------------------------
    # Constraint repair and CP-SAT
    # ------------------------------------------------------------------

    def _constraint_measure(self, delta: dict | None = None) -> float:
        """Measure class, cluster and split-size violations."""
        classes = self.agg['class'].copy()
        clusters = self.agg['cluster'].copy()
        sizes = self.agg['n'].copy()
        if delta is not None:
            for split, d in delta.items():
                classes[split] += d['class']
                clusters[split] += d['cluster']
                sizes[split] += d['n']
        class_error = np.abs(classes - self.T_class) / self.W_class[None, :]
        cluster_error = np.abs(clusters - self.T_cluster) / self.W_cluster[None, :]
        size_error = np.abs(sizes - self.T_size) / self.N
        return float(
            np.sum(np.maximum(class_error - self.tol_class, 0.0) ** 2)
            + np.sum(np.maximum(cluster_error - self.tol_cluster, 0.0) ** 2)
            + np.sum(np.maximum(size_error - self.tol_size, 0.0) ** 2)
        )

    def _repair(self) -> None:
        """Repair remaining class, class-cluster and size deviations."""
        self.logger.info('Repairing class, cluster and split-size constraints')
        for _ in tqdm(range(self.max_repair_steps or 2 * self.n_blocks), desc='Constraint repair'):
            current = self._constraint_measure()
            if current <= 1e-14:
                break
            proposals = []

            class_residual = self.agg['class'] - self.T_class
            for class_id in range(self.n_classes):
                for source in np.argsort(-class_residual[:, class_id]):
                    if class_residual[source, class_id] <= 0:
                        continue
                    candidates = sorted(
                        self._members[source][class_id],
                        key=lambda b: self.n_segments[b],
                    )[: self.repair_candidates]
                    if not candidates:
                        continue
                    for destination in np.argsort(class_residual[:, class_id]):
                        if destination == source or class_residual[destination, class_id] >= 0:
                            continue
                        proposals.extend([[(int(block), int(destination))] for block in candidates])
                        break
                    if candidates:
                        break

            cluster_residual = self.agg['cluster'] - self.T_cluster
            for cluster_id in range(self.n_clusters):
                for source in np.argsort(-cluster_residual[:, cluster_id]):
                    if cluster_residual[source, cluster_id] <= 0:
                        continue
                    cluster_blocks = [
                        block
                        for class_id in range(self.n_classes)
                        for block in self._members[source][class_id]
                        if self.block_cluster[block] == cluster_id
                    ]
                    cluster_blocks.sort(key=lambda block: self.n_segments[block])
                    cluster_blocks = cluster_blocks[: self.repair_candidates]
                    if not cluster_blocks:
                        continue
                    for destination in np.argsort(cluster_residual[:, cluster_id]):
                        if destination == source or cluster_residual[destination, cluster_id] >= 0:
                            continue
                        proposals.extend([[(int(block), int(destination))] for block in cluster_blocks])
                        break
                    if cluster_blocks:
                        break

            size_residual = self.agg['n'] - self.T_size
            source = int(np.argmax(size_residual))
            if size_residual[source] > 0:
                destination = int(np.argmin(size_residual))
                if source != destination:
                    candidates = [b for c in range(self.n_classes) for b in self._members[source][c]]
                    candidates.sort(key=lambda b: self.n_segments[b])
                    proposals.extend([[(int(b), destination)] for b in candidates[: self.repair_candidates]])

            best_changes: list[tuple[int, int]] | None = None
            best_delta: dict | None = None
            best_measure = current
            seen = set()
            for changes in proposals:
                key = tuple(changes)
                if key in seen:
                    continue
                seen.add(key)
                delta = self._make_delta(changes)
                if delta is None or any(self.agg['n'][split] + d['n'] <= 0 for split, d in delta.items()):
                    continue
                if self.hard_constraints and not self._hard_valid(delta):
                    continue
                measure = self._constraint_measure(delta)
                if measure < best_measure - 1e-14:
                    best_changes, best_delta, best_measure = changes, delta, measure
            if best_changes is None:
                break
            self._apply_changes(best_changes, best_delta)

        self.repair_status_ = self._constraint_summary()
        self.logger.info('Constraint repair complete: %s', self.repair_status_)

    def _constraint_summary(self) -> dict[str, float | bool]:
        """Return final maximum balancing deviations and tolerance flags."""
        class_error = np.abs(self.agg['class'] - self.T_class) / self.W_class[None, :]
        cluster_error = np.abs(self.agg['cluster'] - self.T_cluster) / self.W_cluster[None, :]
        size_error = np.abs(self.agg['n'] - self.T_size) / self.N
        return {
            'class_max_error': float(class_error.max()),
            'cluster_max_error': float(cluster_error.max()),
            'size_max_error': float(size_error.max()),
            'class_within_tolerance': bool(np.all(class_error <= self.tol_class + 1e-12)),
            'cluster_within_tolerance': bool(np.all(cluster_error <= self.tol_cluster + 1e-12)),
            'size_within_tolerance': bool(np.all(size_error <= self.tol_size + 1e-12)),
        }

    def _solve_cpsat(self) -> np.ndarray:
        """Find a feasible block assignment with OR-Tools CP-SAT.

        :returns: Split index for every block.
        :raises ImportError: If OR-Tools is unavailable.
        :raises RuntimeError: If no feasible assignment is found in the time limit.
        """
        try:
            from ortools.sat.python import cp_model
        except ImportError as exc:
            raise ImportError("Install the optional CP-SAT dependency with 'pip install ortools'") from exc

        self.logger.info('Solving block assignment with CP-SAT')
        model = cp_model.CpModel()
        x = [[model.NewBoolVar(f'x_{b}_{s}') for s in range(self.n_splits)] for b in range(self.n_blocks)]
        for block in range(self.n_blocks):
            model.Add(sum(x[block]) == 1)
            if self.forced[block]:
                model.Add(x[block][self.train_idx] == 1)

        scale = 100_000
        deviations = []

        def add_strata(codes: np.ndarray, n_strata: int, tolerance: float, prefix: str) -> None:
            for stratum in range(n_strata):
                positions = np.flatnonzero(codes == stratum)
                total = int(round(self.n_segments[positions].sum()))
                for split in range(self.n_splits):
                    target = self.ratios[split] * total
                    lower = int(np.ceil(target - tolerance * total - 1e-9))
                    upper = int(np.floor(target + tolerance * total + 1e-9))
                    expression = sum(int(self.n_segments[b]) * x[b][split] for b in positions)
                    model.Add(expression >= lower)
                    model.Add(expression <= upper)
                    target_scaled = int(round(target * scale))
                    abs_dev = model.NewIntVar(0, max(1, total * scale), f'abs_{prefix}_{stratum}_{split}')
                    model.AddAbsEquality(abs_dev, expression * scale - target_scaled)
                    normalized = model.NewIntVar(0, scale + 1, f'norm_{prefix}_{stratum}_{split}')
                    model.Add(normalized * max(total, 1) >= abs_dev)
                    deviations.append(normalized)

        add_strata(self.block_class, self.n_classes, self.tol_class, 'class')
        add_strata(self.block_cluster, self.n_clusters, self.tol_cluster, 'cluster')
        add_strata(np.zeros(self.n_blocks, dtype=np.int64), 1, self.tol_size, 'size')
        maximum = model.NewIntVar(0, scale + 1, 'maximum_deviation')
        model.AddMaxEquality(maximum, deviations)
        model.Minimize(maximum)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.cpsat_time_limit
        solver.parameters.num_search_workers = self.cpsat_workers
        solver.parameters.random_seed = self.random_state
        status = solver.Solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError(
                'CP-SAT did not find a feasible assignment. Class, cluster and '
                'size tolerances may be incompatible with indivisible blocks.'
            )
        self.cpsat_status_ = solver.StatusName(status)
        self.cpsat_objective_ = solver.ObjectiveValue()
        self.logger.info('CP-SAT finished with %s', self.cpsat_status_)
        return np.asarray(
            [next(s for s in range(self.n_splits) if solver.Value(x[b][s])) for b in range(self.n_blocks)],
            dtype=np.int64,
        )

    # ------------------------------------------------------------------
    # Assignment export and integrity validation
    # ------------------------------------------------------------------

    def _optimize(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Initialize, optimize, repair and export block and segment assignments.

        :returns: Block assignment and segment assignment dataframes.
        """
        self.logger.info('Searching for a balanced block assignment')
        if self.block_table is None:
            self._prepare()
        if self.method == 'cpsat':
            initial = self._solve_cpsat()
            self.hard_constraints = True
        else:
            initial = self._initial_assignment(self.random_state)
            self.hard_constraints = False

        self._set_state(initial)
        self.initial_terms_ = self._raw_terms()
        self.scales = {key: value if value > 1e-12 else 1.0 for key, value in self.initial_terms_.items()}
        self.initial_score_ = self._energy(self.initial_terms_)
        self.logger.info('Initial assignment score: %.6f', self.initial_score_)
        self.initial_assignment_ = initial.copy()
        best_assignment, best_score = self._run_annealing(initial)
        self.best_score_before_repair_ = best_score
        self._set_state(best_assignment)
        self._repair()
        self.final_assignment_ = self.assignment_state.copy()
        self.final_terms_ = self._raw_terms()
        self.final_score_ = self._energy(self.final_terms_)
        self.final_status_ = self._constraint_summary()
        self.logger.info(
            'Optimization complete: score %.6f; constraints %s',
            self.final_score_,
            self.final_status_,
        )

        assignment = self.block_table.copy()
        assignment['split'] = [self.split_names[s] for s in self.final_assignment_]
        segment_split = self.segment_table[
            self.group_cols + ['segment_uid', 'block_uid', 'block_id', 'segment_id']
        ].copy()
        segment_split['split'] = [
            self.split_names[s] for s in self.final_assignment_[segment_split['block_uid'].to_numpy(dtype=np.int64)]
        ]
        self.assignment = assignment
        self.segment_split = segment_split
        self.logger.info('Block assignment optimization complete: %.6f', self.final_score_)
        return assignment, segment_split

    def _validate_integrity(self) -> dict[str, bool]:
        """Run hard assignment and row-order integrity checks.

        :returns: Named integrity checks; raises ``AssertionError`` on failure.
        """
        if self.assignment is None or self.segment_split is None:
            raise RuntimeError('Run split optimization or load a split map before integrity validation')
        self.logger.info('Checking segment, block and source-row integrity')

        checks = {}
        expected_uids = np.arange(len(self.segment_table), dtype=np.int64)
        actual_uids = self.segment_split['segment_uid'].to_numpy(dtype=np.int64)
        checks['every_segment_once'] = (
            len(actual_uids) == len(expected_uids)
            and len(np.unique(actual_uids)) == len(expected_uids)
            and np.array_equal(np.sort(actual_uids), expected_uids)
        )
        if not checks['every_segment_once']:
            raise AssertionError('Every segment must appear exactly once in segment_split')

        block_split_counts = self.segment_split.groupby('block_uid')['split'].nunique()
        checks['one_split_per_block'] = bool((block_split_counts == 1).all())
        if not checks['one_split_per_block']:
            raise AssertionError('A block is assigned to more than one split')

        forced_uids = self.block_table.loc[self.block_table['forced_train'], 'block_uid'].to_numpy()
        forced_rows = self.assignment[self.assignment['block_uid'].isin(forced_uids)]
        checks['forced_train'] = bool((forced_rows['split'] == 'train').all())
        if not checks['forced_train']:
            raise AssertionError('A forced-train block is not assigned to train')

        ordered = self.segment_table.sort_values(['block_uid', 'segment_id', 'source_start'], kind='stable')
        block_order_ok = True
        for _, group in ordered.groupby('block_uid', sort=False):
            ids = group['segment_id'].to_numpy(dtype=np.int64)
            starts = group['source_start'].to_numpy(dtype=np.int64)
            ends = group['source_end'].to_numpy(dtype=np.int64)
            if len(ids) > 1 and (not np.all(np.diff(ids) == 1) or not np.all(np.diff(starts) > 0)):
                block_order_ok = False
                break
            if np.any(starts > ends):
                block_order_ok = False
                break
        source_positions = self._segment_source_positions
        checks['source_rows_unique'] = bool(
            source_positions is not None and len(np.unique(source_positions)) == source_positions.size
        )
        if not checks['source_rows_unique']:
            raise AssertionError('A source row is assigned to more than one retained segment')
        checks['segment_order_preserved'] = block_order_ok
        if not block_order_ok:
            raise AssertionError('Segment order inside one or more blocks is not preserved')

        block_ranges = (
            self.segment_table.groupby('block_uid', sort=False)
            .agg(row_start=('source_start', 'min'), row_end=('source_end', 'max'))
            .sort_values('row_start')
        )
        starts = block_ranges['row_start'].to_numpy(dtype=np.int64)
        ends = block_ranges['row_end'].to_numpy(dtype=np.int64)
        checks['block_row_ranges_do_not_overlap'] = bool(len(starts) < 2 or np.all(starts[1:] > ends[:-1]))
        if not checks['block_row_ranges_do_not_overlap']:
            raise AssertionError(
                'Original row ranges of different blocks overlap; experiment rows '
                'must occupy non-interleaving ranges in the input dataframe'
            )
        return checks

    # ------------------------------------------------------------------
    # Validation metrics and reports
    # ------------------------------------------------------------------

    def _feature_distances(self, segment_positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact empirical KS and 1-D Wasserstein distances per feature.

        The split is a subset of the full data, so the full sorted support also
        contains every split support point. This permits evaluating both
        empirical CDF distances using only the full sorted support.

        :param segment_positions: Segment row positions in the feature matrix.
        :returns: KS statistics and Wasserstein distances per standardized feature.
        """
        ks = np.zeros(self.scaled_features.shape[1], dtype=np.float64)
        wasserstein = np.zeros_like(ks)
        n_full = len(self._full_feature_sorted)
        split_sorted = np.sort(self.scaled_features[segment_positions], axis=0)
        n_split = len(split_sorted)
        for feature in range(self.scaled_features.shape[1]):
            full = self._full_feature_sorted[:, feature]
            split = split_sorted[:, feature]
            full_left = np.searchsorted(full, full, side='left') / n_full
            full_right = np.searchsorted(full, full, side='right') / n_full
            split_left = np.searchsorted(split, full, side='left') / n_split
            split_right = np.searchsorted(split, full, side='right') / n_split
            left_difference = np.abs(full_left - split_left)
            right_difference = np.abs(full_right - split_right)
            ks[feature] = max(
                left_difference.max(initial=0.0),
                right_difference.max(initial=0.0),
            )
            if n_full > 1:
                wasserstein[feature] = np.sum(right_difference[:-1] * np.diff(full))
        return ks, wasserstein

    def _assignment_metrics(
        self,
        assignment: np.ndarray,
        calculate_features: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, float]]:
        """Calculate per-split and aggregate distribution metrics.

        :param assignment: Split index per block.
        :param calculate_features: Whether to calculate KS and Wasserstein.
        :returns: Per-split metrics and aggregate lower-is-better metrics.
        """
        segment_split = assignment[self.segment_block_uid]
        full_phi_mean = self.Phi.sum(axis=0) / self.N
        full_mean = self.Z.mean(axis=0)
        full_std = self.Z.std(axis=0)
        full_acf = self.segment_acf.mean(axis=0)
        full_psd = self.segment_log_psd.mean(axis=0)
        rows = []
        all_ks = []
        all_wasserstein = []
        mmd_values = []
        moment_values = []
        acf_values = []
        psd_values = []

        for split in range(self.n_splits):
            segment_positions = np.flatnonzero(segment_split == split)
            n = len(segment_positions)
            block_positions = np.flatnonzero(assignment == split)
            split_size = int(self.n_segments[block_positions].sum())
            if n:
                phi_sum = self.Phi[block_positions].sum(axis=0)
                phi_difference = phi_sum / n - full_phi_mean
                mmd = float(phi_difference @ phi_difference)
                z = self.Z[segment_positions]
                mean_error = float(np.mean((z.mean(axis=0) - full_mean) ** 2))
                std_error = float(np.mean((z.std(axis=0) - full_std) ** 2))
                acf_distance = float(
                    np.mean((self.segment_acf[segment_positions].mean(axis=0) - full_acf) ** 2)
                    / max(float(np.var(full_acf)), 1e-8)
                )
                psd_distance = float(
                    np.mean((self.segment_log_psd[segment_positions].mean(axis=0) - full_psd) ** 2)
                    / max(float(np.var(full_psd)), 1e-8)
                )
                if calculate_features:
                    ks, wasserstein = self._feature_distances(segment_positions)
                    all_ks.extend(ks.tolist())
                    all_wasserstein.extend(wasserstein.tolist())
                    mean_ks = float(ks.mean())
                    max_ks = float(ks.max())
                    mean_wasserstein = float(wasserstein.mean())
                    max_wasserstein = float(wasserstein.max())
                else:
                    mean_ks = max_ks = mean_wasserstein = max_wasserstein = np.nan
            else:
                mmd = mean_error = std_error = acf_distance = psd_distance = np.inf
                mean_ks = max_ks = mean_wasserstein = max_wasserstein = np.inf
            size_share = split_size / self.N
            target_share = self.ratios[split]
            class_counts = np.bincount(
                self.block_class[block_positions],
                weights=self.n_segments[block_positions],
                minlength=self.n_classes,
            )
            class_deviation = np.abs(class_counts / self.W_class - target_share)
            rows.append(
                {
                    'split': self.split_names[split],
                    'segments': split_size,
                    'share': size_share,
                    'target_share': target_share,
                    'size_deviation': size_share - target_share,
                    'mmd2': mmd,
                    'mean_ks': mean_ks,
                    'max_ks': max_ks,
                    'mean_wasserstein': mean_wasserstein,
                    'max_wasserstein': max_wasserstein,
                    'mean_error': mean_error,
                    'std_error': std_error,
                    'moment_error': mean_error + std_error,
                    'acf_distance': acf_distance,
                    'psd_distance': psd_distance,
                    'class_max_deviation': float(class_deviation.max()),
                }
            )
            mmd_values.append(mmd)
            moment_values.append(mean_error + std_error)
            acf_values.append(acf_distance)
            psd_values.append(psd_distance)

        per_split = pd.DataFrame(rows)
        coverage_violations = self._coverage_violations(assignment)
        size_deviation = np.abs(per_split['size_deviation'].to_numpy(dtype=np.float64))
        class_counts = self._class_counts_for_assignment(assignment)
        class_errors = np.abs(class_counts / self.W_class[None, :] - self.ratios[:, None])
        aggregate = {
            'mmd2': float(np.mean(mmd_values)),
            'mean_ks': float(np.mean(all_ks)) if all_ks else np.inf,
            'max_ks': float(np.max(all_ks)) if all_ks else np.inf,
            'mean_wasserstein': float(np.mean(all_wasserstein)) if all_wasserstein else np.inf,
            'max_wasserstein': float(np.max(all_wasserstein)) if all_wasserstein else np.inf,
            'moment_error': float(np.mean(moment_values)),
            'acf_distance': float(np.mean(acf_values)),
            'psd_distance': float(np.mean(psd_values)),
            'class_max_deviation': float(class_errors.max()),
            'size_max_deviation': float(size_deviation.max()),
            'coverage_violations': float(coverage_violations),
        }
        return per_split, aggregate

    def _class_counts_for_assignment(self, assignment: np.ndarray) -> np.ndarray:
        """Return segment counts indexed by split and class."""
        counts = np.zeros((self.n_splits, self.n_classes), dtype=np.float64)
        np.add.at(
            counts,
            (assignment, self.block_class),
            self.n_segments,
        )
        return counts

    def _coverage_violations(self, assignment: np.ndarray) -> int:
        """Count long experiments missing train or all validation/test data."""
        counts = np.zeros((self.n_splits, self.n_experiments), dtype=np.float64)
        np.add.at(counts, (assignment, self.block_experiment), self.n_segments)
        violations = 0
        for experiment_id, total in enumerate(self.exp_totals):
            if total >= self.cov_min_segments:
                if counts[self.train_idx, experiment_id] <= 0:
                    violations += 1
                if counts[self.val_test_idx, experiment_id].sum() <= 0:
                    violations += 1
        return violations

    def _class_split_report(self) -> pd.DataFrame:
        """Build class-by-split segment counts, shares and target deviations."""
        counts = self._class_counts_for_assignment(self.final_assignment_)
        rows = []
        for class_id, label in enumerate(self.class_labels):
            for split, split_name in enumerate(self.split_names):
                share = counts[split, class_id] / self.W_class[class_id]
                rows.append(
                    {
                        'class': label,
                        'split': split_name,
                        'segments': int(counts[split, class_id]),
                        'share': share,
                        'target_share': self.ratios[split],
                        'deviation': share - self.ratios[split],
                        'absolute_deviation': abs(share - self.ratios[split]),
                    }
                )
        return pd.DataFrame(rows)

    def _split_size_report(self) -> pd.DataFrame:
        """Build actual versus requested split-size report."""
        counts = np.bincount(self.final_assignment_, weights=self.n_segments, minlength=self.n_splits)
        return pd.DataFrame(
            {
                'split': self.split_names,
                'segments': counts.astype(np.int64),
                'share': counts / self.N,
                'target_share': self.ratios,
                'deviation': counts / self.N - self.ratios,
                'within_tolerance': np.abs(counts / self.N - self.ratios) <= self.tol_size + 1e-12,
            }
        )

    def _experiment_coverage_report(self) -> pd.DataFrame:
        """Build per-experiment segment counts and shares by split."""
        segment_split = self.final_assignment_[self.segment_block_uid]
        frame = self.segment_table[self.group_cols].copy()
        frame['split'] = [self.split_names[s] for s in segment_split]
        counts = (
            frame.groupby(self.group_cols + ['split'], sort=False, dropna=False, observed=True)
            .size()
            .unstack('split', fill_value=0)
        )
        for split in self.split_names:
            if split not in counts:
                counts[split] = 0
        counts = counts[self.split_names]
        counts.columns = [f'{name}_segments' for name in counts.columns]
        counts['total_segments'] = counts.sum(axis=1)
        for split in self.split_names:
            counts[f'{split}_share'] = counts[f'{split}_segments'] / counts['total_segments']
        return counts.reset_index()

    def _largest_block_report(self) -> pd.DataFrame:
        """Report each class's largest block as a share of class segments."""
        largest = self.block_table.groupby('label', sort=False, dropna=False)['n_segments'].max()
        rows = []
        for class_id, label in enumerate(self.class_labels):
            largest_size = int(largest.loc[label])
            rows.append(
                {
                    'class': label,
                    'largest_block_segments': largest_size,
                    'class_segments': int(self.W_class[class_id]),
                    'largest_block_class_share': largest_size / self.W_class[class_id],
                }
            )
        return pd.DataFrame(rows)

    def _baseline_comparison(self, optimized: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Generate greedy baselines and compare optimized metrics by percentile.

        :param optimized: Aggregate metrics for the optimized assignment.
        :returns: Baseline metric samples and metric percentile comparison.
        """
        self.logger.info('Generating %d greedy baseline assignments', self.n_baseline)
        metric_rows = []
        rng = np.random.default_rng(self.random_state + 91_337)
        for baseline_id in tqdm(range(self.n_baseline), desc='Baseline splits'):
            assignment = self._greedy_init(rng)
            _, metrics = self._assignment_metrics(assignment)
            metric_rows.append({'baseline_id': baseline_id, **metrics})
        baseline = pd.DataFrame(metric_rows)
        comparisons = []
        if self.n_baseline:
            for metric, value in optimized.items():
                values = baseline[metric].to_numpy(dtype=np.float64)
                values = values[np.isfinite(values)]
                if not len(values):
                    median = p05 = p95 = percentile = np.nan
                else:
                    median = float(np.median(values))
                    p05, p95 = np.percentile(values, [5, 95])
                    percentile = float(100.0 * np.mean(values <= value))
                comparisons.append(
                    {
                        'metric': metric,
                        'optimized': value,
                        'baseline_median': median,
                        'baseline_p05': p05,
                        'baseline_p95': p95,
                        'baseline_target_percentile': (
                            float(np.percentile(values, self.baseline_mmd_percentile)) if len(values) else np.nan
                        ),
                        'optimized_percentile': percentile,
                        'below_baseline_median': (bool(value < median) if np.isfinite(median) else False),
                    }
                )
        return baseline, pd.DataFrame(comparisons)

    def _acceptance_report(
        self,
        class_report: pd.DataFrame,
        split_report: pd.DataFrame,
        optimized_metrics: dict[str, float],
        baseline_comparison: pd.DataFrame,
    ) -> pd.DataFrame:
        """Evaluate requested baseline and absolute acceptance criteria."""
        class_error = float(class_report['absolute_deviation'].max())
        size_error = float(split_report['deviation'].abs().max())
        mean_ks = float(optimized_metrics['mean_ks'])
        class_ok = class_error <= self.class_share_threshold + 1e-12
        size_ok = size_error <= self.tol_size + 1e-12
        ks_ok = mean_ks <= self.mean_ks_threshold

        if self.n_baseline and not baseline_comparison.empty:
            mmd_row = baseline_comparison.loc[baseline_comparison['metric'] == 'mmd2']
            mmd_limit = float(mmd_row['baseline_target_percentile'].iloc[0])
            mmd_ok = optimized_metrics['mmd2'] < mmd_limit
            baseline_median_ok = bool(baseline_comparison['below_baseline_median'].all())
        else:
            mmd_limit = np.nan
            mmd_ok = False
            baseline_median_ok = False

        exp_counts = np.zeros((self.n_splits, self.n_experiments), dtype=np.float64)
        np.add.at(exp_counts, (self.final_assignment_, self.block_experiment), self.n_segments)
        long_ids = np.flatnonzero(self.exp_totals >= self.cov_min_segments)
        long_coverage_ok = bool(
            all(
                exp_counts[self.train_idx, experiment_id] > 0 and exp_counts[self.val_test_idx, experiment_id].sum() > 0
                for experiment_id in long_ids
            )
        )

        checks = [
            (
                'baseline_all_metrics_below_median',
                baseline_median_ok,
                np.nan,
                'all optimized metrics below baseline median',
            ),
            ('class_share_deviation_within_threshold', class_ok, class_error, self.class_share_threshold),
            ('split_size_within_tolerance', size_ok, size_error, self.tol_size),
            ('mean_ks_within_threshold', bool(ks_ok), mean_ks, self.mean_ks_threshold),
            ('mmd_below_baseline_percentile', bool(mmd_ok), optimized_metrics['mmd2'], mmd_limit),
            ('long_experiment_coverage', long_coverage_ok, float(self._coverage_violations(self.final_assignment_)), 0),
        ]
        overall = all(item[1] for item in checks)
        checks.append(('overall_pass', overall, np.nan, 'all criteria'))
        return pd.DataFrame(
            [
                {'criterion': name, 'passed': passed, 'value': value, 'threshold': threshold}
                for name, passed, value, threshold in checks
            ]
        )

    def _plot_reports(
        self,
        split_report: pd.DataFrame,
        baseline: pd.DataFrame,
        baseline_comparison: pd.DataFrame,
    ) -> None:
        """Write diagnostic plots using Plotly or Matplotlib fallback."""
        if self._plot_backend is None:
            self.logger.warning('Skipping diagnostic plots because no graph library is available')
            return
        self.report_dir.mkdir(parents=True, exist_ok=True)
        segment_split = self.final_assignment_[self.segment_block_uid]
        full_acf = self.segment_acf.mean(axis=0)
        full_psd = self.segment_log_psd.mean(axis=0)
        metric_names = [
            name
            for name in (
                'mmd2',
                'mean_ks',
                'mean_wasserstein',
                'moment_error',
                'acf_distance',
                'psd_distance',
            )
            if name in baseline
        ]

        if self._plot_backend == 'plotly':
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots

            self.logger.info('Writing Plotly diagnostic reports')
            fig = go.Figure(
                layout=dict(
                    template='plotly_white',
                ),
            )
            fig.add_bar(name='Actual', x=split_report['split'], y=split_report['share'])
            fig.add_bar(name='Target', x=split_report['split'], y=split_report['target_share'])
            fig.update_layout(
                title='Split sizes',
                barmode='group',
                yaxis_title='Segment share',
            )
            fig.write_html(self.report_dir / 'split_sizes.html', include_plotlyjs='cdn')

            fig = go.Figure()
            for split, name in enumerate(self.split_names):
                positions = np.flatnonzero(segment_split == split)
                if positions.size:
                    curve = self.segment_acf[positions].mean(axis=0).mean(axis=0)
                    fig.add_scatter(y=curve, mode='lines', name=name)
            fig.add_scatter(
                y=full_acf.mean(axis=0),
                mode='lines',
                name='full',
                line={'dash': 'dash', 'width': 3},
            )
            fig.update_layout(
                title='Mean autocorrelation by split',
                xaxis_title='Lag (samples)',
                yaxis_title='Mean normalized ACF',
            )
            fig.write_html(self.report_dir / 'mean_acf.html', include_plotlyjs='cdn')

            fig = go.Figure()
            for split, name in enumerate(self.split_names):
                positions = np.flatnonzero(segment_split == split)
                if positions.size:
                    curve = self.segment_log_psd[positions].mean(axis=0).mean(axis=0)
                    fig.add_scatter(
                        x=self.psd_frequencies,
                        y=curve,
                        mode='lines',
                        name=name,
                    )
            fig.add_scatter(
                x=self.psd_frequencies,
                y=full_psd.mean(axis=0),
                mode='lines',
                name='full',
                line={'dash': 'dash', 'width': 3},
            )
            fig.update_layout(
                title='Mean log-PSD by split',
                xaxis_title='Frequency (Hz)',
                yaxis_title='Mean log10 PSD',
            )
            fig.write_html(self.report_dir / 'mean_log_psd.html', include_plotlyjs='cdn')

            if metric_names and not baseline.empty:
                rows = len(metric_names)
                fig = make_subplots(rows=rows, cols=1, subplot_titles=metric_names)
                for row, metric in enumerate(metric_names, start=1):
                    fig.add_histogram(
                        x=baseline[metric].dropna(),
                        name='Greedy baseline',
                        showlegend=row == 1,
                        row=row,
                        col=1,
                    )
                    fig.add_vline(
                        x=self.final_metrics_[metric],
                        line_dash='dash',
                        annotation_text='Optimized',
                        row=row,
                        col=1,
                    )
                fig.update_layout(
                    title='Optimized split versus greedy baselines',
                    height=max(500, 260 * rows),
                )
                fig.write_html(
                    self.report_dir / 'baseline_distributions.html',
                    include_plotlyjs='cdn',
                )
            return

        import matplotlib.pyplot as plt

        self.logger.info('Writing Matplotlib diagnostic reports')
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(self.n_splits)
        width = 0.38
        ax.bar(x - width / 2, split_report['share'], width, label='Actual')
        ax.bar(x + width / 2, split_report['target_share'], width, label='Target')
        ax.set_xticks(x, self.split_names)
        ax.set_ylabel('Segment share')
        ax.set_title('Split sizes')
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.report_dir / 'split_sizes.png', dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 5))
        for split, name in enumerate(self.split_names):
            positions = np.flatnonzero(segment_split == split)
            if positions.size:
                ax.plot(self.segment_acf[positions].mean(axis=0).mean(axis=0), label=name)
        ax.plot(full_acf.mean(axis=0), label='full', linewidth=2, linestyle='--')
        ax.set_xlabel('Lag (samples)')
        ax.set_ylabel('Mean normalized ACF')
        ax.set_title('Mean autocorrelation by split')
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.report_dir / 'mean_acf.png', dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 5))
        for split, name in enumerate(self.split_names):
            positions = np.flatnonzero(segment_split == split)
            if positions.size:
                ax.plot(
                    self.psd_frequencies,
                    self.segment_log_psd[positions].mean(axis=0).mean(axis=0),
                    label=name,
                )
        ax.plot(
            self.psd_frequencies,
            full_psd.mean(axis=0),
            label='full',
            linewidth=2,
            linestyle='--',
        )
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Mean log10 PSD')
        ax.set_title('Mean log-PSD by split')
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.report_dir / 'mean_log_psd.png', dpi=160)
        plt.close(fig)

        if metric_names and not baseline.empty:
            fig, axes = plt.subplots(
                len(metric_names),
                1,
                figsize=(8, max(3, 2.2 * len(metric_names))),
                squeeze=False,
            )
            for ax, metric in zip(axes[:, 0], metric_names):
                ax.hist(baseline[metric].dropna(), bins=25)
                ax.axvline(self.final_metrics_[metric], linestyle='--', label='optimized')
                ax.set_title(metric)
                ax.legend()
            fig.tight_layout()
            fig.savefig(self.report_dir / 'baseline_distributions.png', dpi=160)
            plt.close(fig)

    def _build_report(self) -> dict[str, pd.DataFrame]:
        """Generate validation tables, baseline comparison and plots.

        :returns: Dictionary of report dataframes.
        """
        self.logger.info('Building validation reports')
        self.logger.info('Running integrity and distribution report generation')
        integrity = self._validate_integrity()
        integrity_report = pd.DataFrame([{'check': name, 'passed': passed} for name, passed in integrity.items()])
        balance_report = pd.DataFrame(
            [{'constraint': name, 'value': value} for name, value in self.final_status_.items()]
        )
        class_report = self._class_split_report()
        split_report = self._split_size_report()
        per_split, optimized_metrics = self._assignment_metrics(self.final_assignment_)
        coverage_report = self._experiment_coverage_report()
        largest_block_report = self._largest_block_report()
        baseline, baseline_comparison = self._baseline_comparison(optimized_metrics)
        acceptance = self._acceptance_report(class_report, split_report, optimized_metrics, baseline_comparison)

        self.final_metrics_ = optimized_metrics
        reports = {
            'integrity_checks': integrity_report,
            'balance_constraints': balance_report,
            'block_assignment': self.assignment,
            'segment_assignment': self.segment_split,
            'class_split': class_report,
            'split_sizes': split_report,
            'split_metrics': per_split,
            'experiment_coverage': coverage_report,
            'largest_block_share': largest_block_report,
            'baseline_metrics': baseline,
            'baseline_comparison': baseline_comparison,
            'acceptance': acceptance,
        }
        self.report_dir.mkdir(parents=True, exist_ok=True)
        for name, frame in reports.items():
            frame.to_csv(self.report_dir / f'{name}.csv', index=False)
        self._plot_reports(split_report, baseline, baseline_comparison)
        self.reports_ = reports
        self.logger.info('Reports written to %s', self.report_dir)
        return reports

    # ------------------------------------------------------------------
    # Clean model datasets and user-facing orchestration
    # ------------------------------------------------------------------

    def _reset_run_state(self) -> None:
        """Reset derived state before segmenting the input again."""
        self._segmented = None
        self.segment_table = None
        self.block_table = None
        self.assignment = None
        self.segment_split = None
        self.reports_ = None
        self.split_dataframes_ = None
        self._features_ready = False
        self._segment_row_positions = None
        self._segment_source_positions = None
        self.cache_hit_ = False
        self.proxy_segment_ids = None
        self.proxy_metadata_ = None
        self.proxy_quality_report_ = None
        self.proxy_class_share_report_ = None
        self.proxy_budget_report_ = None
        self.default_proxy_fraction_ = None
        self.proxy_plateau_fraction_ = None
        for name in (
            '_proxy_space_ready',
            'proxy_train_positions_',
            'proxy_train_segment_ids_',
            'proxy_scaler_',
            'proxy_pca_',
            'proxy_feature_mask_',
            'proxy_rff_bandwidth_',
            'proxy_scaled_train_',
            'proxy_full_acf_var_',
            'proxy_full_psd_var_',
            'proxy_train_uid_to_pos_',
            'proxy_train_labels_',
            'proxy_class_labels_',
            'proxy_train_experiments_',
            'proxy_experiment_labels_',
            'proxy_train_block_uids_',
            'proxy_Z_train_',
            'proxy_omega_',
            'proxy_phase_',
            'proxy_acf_indices_',
            'proxy_psd_indices_',
            'proxy_acf_dyn_scale_',
            'proxy_psd_dyn_scale_',
            'proxy_phi_normalization_',
            'proxy_class_phi_means_',
            'proxy_class_dyn_means_',
            'proxy_full_phi_mean_',
            'proxy_full_dyn_mean_',
            'proxy_full_acf_mean_',
            'proxy_full_psd_mean_',
            'proxy_train_uid_to_pos_',
            'proxy_fraction_',
            'proxy_method_',
            'proxy_unit_',
            'proxy_selected_positions_',
            'proxy_reference_fraction_',
            'proxy_reference_mmd2_',
        ):
            if hasattr(self, name):
                delattr(self, name)
        for name in (
            'segment_features',
            'segment_feature_names',
            'segment_acf',
            'segment_log_psd',
            'scaled_features',
            'Z',
            'Phi',
            'Sz',
            'Sz2',
            'ACFsum',
            'PSDsum',
            'block_vectors',
            'block_class',
            'block_cluster',
            'block_experiment',
            'final_assignment_',
            'final_terms_',
        ):
            if hasattr(self, name):
                delattr(self, name)

    def _annotate_assignment_cache_fields(self) -> None:
        """Add enough metadata to validate and reuse the block map."""
        fingerprint = self._dataset_fingerprint()
        self.assignment['split_ratio'] = self.assignment['split'].map(self.split_ratios)
        self.assignment['dataset_fingerprint'] = fingerprint

    def _build_clean_splits(self) -> dict[str, pd.DataFrame]:
        """Create model-ready split dataframes without internal columns."""
        output_cols = list(dict.fromkeys(self.group_cols + self.feature_cols + [self.target_col] + self.info_cols))
        row_split = self.final_assignment_[self._segmented['block_uid'].to_numpy(dtype=np.int64)]
        result = {}
        for split, name in enumerate(self.split_names):
            mask = row_split == split
            result[name] = self._segmented.loc[mask, output_cols].copy()
        self.logger.info(
            'Built clean split dataframes: %s',
            ', '.join(f'{name}={len(frame)} rows' for name, frame in result.items()),
        )
        return result

    def find_split(self, force: bool = False) -> pd.DataFrame:
        """Run the expensive split search and persist its reusable block map.

        :param force: Clean managed output directories before recomputing.
        :returns: Optimized block assignment dataframe.
        """
        self.logger.info('Starting a fresh split search')
        self._reset_run_state()
        if force:
            self._clear_output_dirs()
        self._segment()
        self._prepare()
        self._optimize()
        self._validate_integrity()
        self._annotate_assignment_cache_fields()
        self._build_report()
        self._save_split_map()
        self.split_dataframes_ = self._build_clean_splits()
        return self.assignment.copy()

    def split(self, ignore_cache: bool | None = None) -> dict[str, pd.DataFrame]:
        """Load a compatible block map or find one, then build clean splits.

        Expensive feature extraction and optimization are skipped when a valid
        split map is available. Set ``ignore_cache=True`` to clean managed
        output directories and recompute the assignment from scratch.

        :param ignore_cache: Override the constructor's cache setting.
        :returns: Mapping of split names to clean raw-observation dataframes.
        """
        bypass_cache = self.ignore_cache if ignore_cache is None else ignore_cache
        self.logger.info('Starting dataset split; cache bypass=%s', bypass_cache)
        self._reset_run_state()
        if bypass_cache:
            self._clear_output_dirs()
        self._segment()
        self._build_segment_metadata()

        cached: pd.DataFrame | None = None if bypass_cache else self._read_split_map()
        if cached is not None:
            try:
                self._apply_cached_split_map(cached)
            except ValueError as exc:
                if self.split_map is not None:
                    raise
                self.logger.warning('Cached block assignment is incompatible: %s', exc)
                self.logger.info('Ignoring stale cache and recomputing the split')
                cached = None
            if cached is not None:
                self._validate_integrity()
                self.split_dataframes_ = self._build_clean_splits()
                self.logger.info('Split construction completed from cached block assignment')
                return self.split_dataframes_

        self.logger.info('No compatible split map found; running split search')
        self._prepare()
        self._optimize()
        self._validate_integrity()
        self._annotate_assignment_cache_fields()
        self._build_report()
        self._save_split_map()
        self.split_dataframes_ = self._build_clean_splits()
        self.logger.info('Full split workflow completed')
        return self.split_dataframes_

    def fit_transform(self) -> dict[str, pd.DataFrame]:
        """Alias for :meth:`split`."""
        return self.split()

    # ------------------------------------------------------------------
    # Training-only proxy construction and quality assessment
    # ------------------------------------------------------------------

    def _prepare_proxy_space(self) -> None:
        """Refit the design scaler and optional PCA using train segments only."""
        if self.final_assignment_ is None or self.segment_table is None:
            raise RuntimeError('Run split before constructing a training proxy')
        if not getattr(self, '_features_ready', False):
            self.logger.info('Preparing segment features for train-only proxy assessment')
            self._extract_features()

        segment_blocks = self.segment_table['block_uid'].to_numpy(dtype=np.int64)
        train_positions = np.flatnonzero(self.final_assignment_[segment_blocks] == self.train_idx)
        if not len(train_positions):
            raise ValueError('The train split contains no complete segments')

        raw_train = self.segment_features[train_positions]
        mask = raw_train.var(axis=0) >= 1e-8
        if not mask.any():
            raise ValueError('All train-only proxy features have near-zero variance')

        scaler = StandardScaler()
        scaled = scaler.fit_transform(raw_train[:, mask])
        pca: PCA | None = None
        if self.use_pca and min(scaled.shape) >= 2:
            n_components = min(self.pca_max, scaled.shape[0], scaled.shape[1])
            pca = PCA(
                n_components=n_components,
                svd_solver='full',
                random_state=self.random_state,
            )
            transformed = pca.fit_transform(scaled)
            n_keep = min(
                int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), self.pca_variance) + 1),
                n_components,
            )
            proxy_z = transformed[:, :n_keep]
        else:
            proxy_z = scaled

        rng = np.random.default_rng(self.random_state + 31_415)
        if self.rff_bandwidth is None:
            sample = proxy_z[rng.choice(len(proxy_z), size=min(self.rff_sample_size, len(proxy_z)), replace=False)]
            if len(sample) > 1:
                n_pairs = min(20_000, max(2_000, len(sample) * 4))
                left = rng.integers(0, len(sample), size=n_pairs)
                right = rng.integers(0, len(sample), size=n_pairs)
                distances = np.linalg.norm(sample[left] - sample[right], axis=1)
                distances = distances[distances > 0]
                bandwidth = float(np.median(distances)) if distances.size else 1.0
            else:
                bandwidth = 1.0
        else:
            bandwidth = float(self.rff_bandwidth)

        self.proxy_omega_ = rng.normal(0.0, 1.0 / bandwidth, size=(proxy_z.shape[1], self.proxy_rff_dim))
        self.proxy_phase_ = rng.uniform(0.0, 2 * np.pi, size=self.proxy_rff_dim)
        self.proxy_phi_normalization_ = np.sqrt(2.0 / self.proxy_rff_dim)

        table = self.segment_table.iloc[train_positions]
        class_ids, class_labels = pd.factorize(table['label'], sort=False)
        experiment_index = pd.MultiIndex.from_frame(table[self.group_cols])
        experiment_ids, experiment_labels = experiment_index.factorize(sort=False)

        self.proxy_train_positions_ = train_positions
        self.proxy_train_segment_ids_ = table['segment_uid'].to_numpy(dtype=np.int64)
        self.proxy_train_uid_to_pos_ = {int(uid): pos for pos, uid in enumerate(self.proxy_train_segment_ids_)}
        self.proxy_train_labels_ = class_ids.astype(np.int64)
        self.proxy_class_labels_ = class_labels
        self.proxy_train_experiments_ = experiment_ids.astype(np.int64)
        self.proxy_experiment_labels_ = experiment_labels
        self.proxy_train_block_uids_ = table['block_uid'].to_numpy(dtype=np.int64)
        self.proxy_Z_train_ = proxy_z
        self.proxy_scaled_train_ = scaled
        self.proxy_scaler_ = scaler
        self.proxy_pca_ = pca
        self.proxy_feature_mask_ = mask
        self.proxy_rff_bandwidth_ = bandwidth

        self.proxy_acf_indices_ = np.linspace(
            0,
            self.segment_acf.shape[-1] - 1,
            min(self.proxy_curve_points, self.segment_acf.shape[-1]),
            dtype=np.int64,
        )
        self.proxy_psd_indices_ = np.linspace(
            0,
            self.segment_log_psd.shape[-1] - 1,
            min(self.proxy_curve_points, self.segment_log_psd.shape[-1]),
            dtype=np.int64,
        )
        acf_sum = np.zeros(self.segment_acf.shape[1:], dtype=np.float64)
        psd_sum = np.zeros(self.segment_log_psd.shape[1:], dtype=np.float64)
        acf_curve_sum = np.zeros(self.segment_acf.shape[1] * len(self.proxy_acf_indices_))
        psd_curve_sum = np.zeros(self.segment_log_psd.shape[1] * len(self.proxy_psd_indices_))
        acf_curve_sq_sum = 0.0
        psd_curve_sq_sum = 0.0
        acf_curve_count = 0
        psd_curve_count = 0

        for start in tqdm(range(0, len(train_positions), 2048), desc='Proxy dynamics reference'):
            absolute = train_positions[start : start + 2048]
            acf_batch = self.segment_acf[absolute]
            psd_batch = self.segment_log_psd[absolute]
            acf_sum += acf_batch.sum(axis=0)
            psd_sum += psd_batch.sum(axis=0)
            acf_curve = acf_batch[..., self.proxy_acf_indices_].reshape(len(absolute), -1)
            psd_curve = psd_batch[..., self.proxy_psd_indices_].reshape(len(absolute), -1)
            acf_curve_sum += acf_curve.sum(axis=0)
            psd_curve_sum += psd_curve.sum(axis=0)
            acf_curve_sq_sum += float(np.square(acf_curve).sum())
            psd_curve_sq_sum += float(np.square(psd_curve).sum())
            acf_curve_count += acf_curve.size
            psd_curve_count += psd_curve.size

        self.proxy_full_acf_mean_ = acf_sum / len(train_positions)
        self.proxy_full_psd_mean_ = psd_sum / len(train_positions)
        acf_curve_mean = acf_curve_sum / len(train_positions)
        psd_curve_mean = psd_curve_sum / len(train_positions)
        acf_global_var = max(
            acf_curve_sq_sum / acf_curve_count - float(np.mean(acf_curve_mean**2)),
            1e-8,
        )
        psd_global_var = max(
            psd_curve_sq_sum / psd_curve_count - float(np.mean(psd_curve_mean**2)),
            1e-8,
        )
        self.proxy_acf_dyn_scale_ = np.sqrt(acf_global_var)
        self.proxy_psd_dyn_scale_ = np.sqrt(psd_global_var)
        self.proxy_full_dyn_mean_ = np.concatenate(
            [
                acf_curve_mean / self.proxy_acf_dyn_scale_,
                psd_curve_mean / self.proxy_psd_dyn_scale_,
            ]
        )
        self.proxy_full_acf_var_ = max(float(np.var(self.proxy_full_acf_mean_)), 1e-8)
        self.proxy_full_psd_var_ = max(float(np.var(self.proxy_full_psd_mean_)), 1e-8)

        self.proxy_class_phi_means_ = {}
        self.proxy_class_dyn_means_ = {}
        self.logger.info('Computing class reference means for proxy herding')
        for class_id in tqdm(range(len(class_labels)), desc='Proxy class references'):
            positions = np.flatnonzero(self.proxy_train_labels_ == class_id)
            phi_mean, dyn_mean = self._proxy_feature_means(positions)
            self.proxy_class_phi_means_[class_id] = phi_mean
            self.proxy_class_dyn_means_[class_id] = dyn_mean

        self.proxy_full_phi_mean_ = np.average(
            np.asarray(list(self.proxy_class_phi_means_.values())),
            axis=0,
            weights=np.asarray([np.sum(self.proxy_train_labels_ == class_id) for class_id in range(len(class_labels))]),
        )
        self._proxy_space_ready = True
        self.logger.info(
            'Train-only proxy space ready: %d segments, %d classes, %d embedding dimensions',
            len(train_positions),
            len(class_labels),
            proxy_z.shape[1],
        )

    def _proxy_phi_for_positions(self, positions: np.ndarray) -> np.ndarray:
        """Generate RFF values for train-local segment positions."""
        return (
            np.cos(self.proxy_Z_train_[positions] @ self.proxy_omega_ + self.proxy_phase_)
            * self.proxy_phi_normalization_
        )

    def _proxy_dynamics_for_positions(self, positions: np.ndarray) -> np.ndarray:
        """Return downsampled, variance-scaled ACF and PSD curves."""
        absolute = self.proxy_train_positions_[positions]
        acf = self.segment_acf[absolute][..., self.proxy_acf_indices_].reshape(len(positions), -1)
        psd = self.segment_log_psd[absolute][..., self.proxy_psd_indices_].reshape(len(positions), -1)
        return np.concatenate(
            [
                acf / self.proxy_acf_dyn_scale_,
                psd / self.proxy_psd_dyn_scale_,
            ],
            axis=1,
        )

    def _proxy_feature_means(
        self,
        positions: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute weighted RFF and dynamics means in bounded-memory batches."""
        total_weight = 0.0
        phi_sum = np.zeros(self.proxy_rff_dim, dtype=np.float64)
        dyn_sum: np.ndarray | None = None
        batch_size = 2048
        for start in range(0, len(positions), batch_size):
            batch_positions = positions[start : start + batch_size]
            batch_weights = (
                np.ones(len(batch_positions), dtype=np.float64)
                if weights is None
                else weights[start : start + batch_size]
            )
            phi = self._proxy_phi_for_positions(batch_positions)
            dynamics = self._proxy_dynamics_for_positions(batch_positions)
            phi_sum += np.sum(phi * batch_weights[:, None], axis=0)
            batch_dyn_sum = np.sum(dynamics * batch_weights[:, None], axis=0)
            if dyn_sum is None:
                dyn_sum = np.zeros_like(batch_dyn_sum)
            dyn_sum += batch_dyn_sum
            total_weight += float(batch_weights.sum())
        if total_weight <= 0 or dyn_sum is None:
            raise ValueError('Cannot calculate proxy means for an empty selection')
        return phi_sum / total_weight, dyn_sum / total_weight

    def _proxy_curve_means(
        self,
        positions: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute weighted full-resolution ACF and PSD means in batches."""
        acf_sum = np.zeros(self.segment_acf.shape[1:], dtype=np.float64)
        psd_sum = np.zeros(self.segment_log_psd.shape[1:], dtype=np.float64)
        total_weight = 0.0
        for start in range(0, len(positions), 2048):
            batch = positions[start : start + 2048]
            absolute = self.proxy_train_positions_[batch]
            batch_weights = np.ones(len(batch), dtype=np.float64) if weights is None else weights[start : start + 2048]
            acf_sum += np.tensordot(batch_weights, self.segment_acf[absolute], axes=(0, 0))
            psd_sum += np.tensordot(batch_weights, self.segment_log_psd[absolute], axes=(0, 0))
            total_weight += float(batch_weights.sum())
        return acf_sum / total_weight, psd_sum / total_weight

    def _proxy_budget(self, class_size: int, fraction: float, floor_c: int) -> int:
        """Calculate the requested per-class proxy segment budget."""
        return min(class_size, max(1, floor_c, int(round(fraction * class_size))))

    def _proxy_experiment_cap(
        self,
        train_positions: np.ndarray,
        budget: int,
        cap_exp: float,
    ) -> int:
        """Return the smallest integer experiment cap that can satisfy a class budget.

        :param train_positions: Training-segment positions belonging to one class.
        :param budget: Requested number of proxy segments for the class.
        :param cap_exp: User-configured maximum experiment share of the class budget.
        :returns: Maximum number of segments allowed from one experiment.
        """
        _, experiment_sizes = np.unique(
            self.proxy_train_experiments_[train_positions],
            return_counts=True,
        )

        requested_cap = max(1, int(np.floor(cap_exp * budget)))
        capacity = int(np.minimum(experiment_sizes, requested_cap).sum())

        if capacity >= budget:
            return requested_cap

        low = requested_cap + 1
        high = min(budget, int(experiment_sizes.max()))

        while low < high:
            middle = (low + high) // 2
            middle_capacity = int(np.minimum(experiment_sizes, middle).sum())

            if middle_capacity >= budget:
                high = middle
            else:
                low = middle + 1

        chosen_cap = low
        class_id = int(self.proxy_train_labels_[train_positions[0]])
        class_label = self.proxy_class_labels_[class_id]

        self.logger.info(
            'Automatically increased proxy experiment cap for class %r: '
            'cap_exp %.4f -> %.4f (%d -> %d segments per experiment)',
            class_label,
            cap_exp,
            chosen_cap / budget,
            requested_cap,
            chosen_cap,
        )

        return chosen_cap

    def _proxy_herding_class(
        self,
        train_positions: np.ndarray,
        budget: int,
        cap_exp: float,
        unit: str,
        dyn_weight: float,
        candidate_sample: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Select one class proxy with greedy RFF-MMD and dynamics herding."""
        local_exp = self.proxy_train_experiments_[train_positions]
        exp_values = np.unique(local_exp)
        exp_cap = self._proxy_experiment_cap(train_positions, budget, cap_exp)

        if unit == 'segment':
            members = [np.asarray([position], dtype=np.int64) for position in train_positions]
        else:
            local_blocks = self.proxy_train_block_uids_[train_positions]
            members = [np.flatnonzero(local_blocks == block) for block in pd.unique(local_blocks)]
            members = [train_positions[member] for member in members]

        unit_sizes = np.asarray([len(member) for member in members], dtype=np.int64)
        unit_experiments = np.asarray([self.proxy_train_experiments_[member[0]] for member in members], dtype=np.int64)

        class_id = int(self.proxy_train_labels_[train_positions[0]])
        target_phi = self.proxy_class_phi_means_[class_id]
        target_dyn = self.proxy_class_dyn_means_[class_id]

        unit_phi: np.ndarray | None = None
        unit_dyn: np.ndarray | None = None

        if unit == 'block':
            unit_phi = np.asarray([self._proxy_phi_for_positions(member).sum(axis=0) for member in members])
            unit_dyn = np.asarray([self._proxy_dynamics_for_positions(member).sum(axis=0) for member in members])

        selected_phi = np.zeros_like(target_phi)
        selected_dyn = np.zeros_like(target_dyn)
        selected_size = 0
        selected_by_exp = {int(exp): 0 for exp in exp_values}
        available = np.ones(len(members), dtype=bool)
        selected_positions = []

        for _ in tqdm(range(budget), desc='Proxy herding', leave=False, mininterval=1.0):
            eligible = np.flatnonzero(available)

            if not len(eligible):
                break

            exp_ok = np.asarray(
                [selected_by_exp[int(unit_experiments[index])] + unit_sizes[index] <= exp_cap for index in eligible]
            )

            size_ok = selected_size + unit_sizes[eligible] <= budget
            candidates = eligible[exp_ok & size_ok]

            if not len(candidates):
                break

            if len(candidates) > candidate_sample:
                candidates = rng.choice(candidates, size=candidate_sample, replace=False)

            candidate_counts = selected_size + unit_sizes[candidates]
            candidate_positions = np.asarray([members[index][0] for index in candidates])

            candidate_phi = (
                unit_phi[candidates] if unit_phi is not None else self._proxy_phi_for_positions(candidate_positions)
            )
            candidate_dyn = (
                unit_dyn[candidates]
                if unit_dyn is not None
                else self._proxy_dynamics_for_positions(candidate_positions)
            )

            phi_means = (selected_phi[None, :] + candidate_phi) / candidate_counts[:, None]
            dyn_means = (selected_dyn[None, :] + candidate_dyn) / candidate_counts[:, None]

            phi_error = np.sum((phi_means - target_phi) ** 2, axis=1)
            dyn_error = np.mean((dyn_means - target_dyn) ** 2, axis=1)

            best = int(candidates[np.argmin(phi_error + dyn_weight * dyn_error)])

            available[best] = False

            if unit_phi is not None:
                selected_phi += unit_phi[best]
                selected_dyn += unit_dyn[best]
            else:
                best_position = np.flatnonzero(candidates == best)[0]
                selected_phi += candidate_phi[best_position]
                selected_dyn += candidate_dyn[best_position]

            selected_size += int(unit_sizes[best])
            selected_by_exp[int(unit_experiments[best])] += int(unit_sizes[best])
            selected_positions.extend(members[best].tolist())

        if not selected_positions:
            raise ValueError('Proxy herding could not select any complete training units')

        if selected_size < budget:
            self.logger.warning(
                'Block proxy selected %d of %d requested class segments because units are indivisible',
                selected_size,
                budget,
            )

        selected_positions = np.asarray(selected_positions, dtype=np.int64)
        return selected_positions, np.ones(len(selected_positions), dtype=np.float64)

    def _proxy_kmeans_class(
        self,
        train_positions: np.ndarray,
        budget: int,
        cap_exp: float,
        unit: str,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Select real segment or block representatives nearest K-means centers."""
        if unit == 'segment':
            unit_members = [np.asarray([position], dtype=np.int64) for position in train_positions]
            unit_vectors = self.proxy_Z_train_[train_positions]
        else:
            local_blocks = self.proxy_train_block_uids_[train_positions]
            block_values = pd.unique(local_blocks)
            unit_members = [train_positions[np.flatnonzero(local_blocks == block)] for block in block_values]
            unit_vectors = np.asarray([self.proxy_Z_train_[member].mean(axis=0) for member in unit_members])

        unit_sizes = np.asarray([len(member) for member in unit_members], dtype=np.int64)
        unit_exp = np.asarray([self.proxy_train_experiments_[member[0]] for member in unit_members], dtype=np.int64)

        exp_values = np.unique(unit_exp)
        exp_cap = self._proxy_experiment_cap(train_positions, budget, cap_exp)

        n_clusters = min(budget, len(unit_members))
        model = KMeans(
            n_clusters=n_clusters,
            n_init=5,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )

        cluster_ids = model.fit_predict(unit_vectors, sample_weight=unit_sizes)

        distances = np.sum(
            (unit_vectors - model.cluster_centers_[cluster_ids]) ** 2,
            axis=1,
        )

        cluster_sizes = np.bincount(cluster_ids, weights=unit_sizes, minlength=n_clusters)

        order = np.argsort(distances, kind='stable')
        selected_units = []
        selected_by_exp = {int(exp): 0 for exp in exp_values}
        selected_size = 0
        available = np.ones(len(unit_members), dtype=bool)

        # Select the nearest real member of each cluster, respecting experiment caps.
        for cluster in range(n_clusters):
            candidates = order[(cluster_ids[order] == cluster) & available[order]]

            for candidate in candidates:
                exp = int(unit_exp[candidate])
                size = int(unit_sizes[candidate])

                if selected_by_exp[exp] + size > exp_cap or selected_size + size > budget:
                    continue

                selected_units.append(int(candidate))
                available[candidate] = False
                selected_by_exp[exp] += size
                selected_size += size
                break

        # Redistribute any unfilled budget across remaining eligible units.
        if selected_size < budget:
            for candidate in order:
                if selected_size >= budget:
                    break

                if not available[candidate]:
                    continue

                exp = int(unit_exp[candidate])
                size = int(unit_sizes[candidate])

                if selected_by_exp[exp] + size > exp_cap or selected_size + size > budget:
                    continue

                selected_units.append(int(candidate))
                available[candidate] = False
                selected_by_exp[exp] += size
                selected_size += size

        if not selected_units:
            label = self.proxy_class_labels_[self.proxy_train_labels_[train_positions[0]]]
            raise ValueError(
                f'No whole {unit} units fit the proxy budget for class {label!r}. '
                'Increase the proxy fraction or use unit="segment".'
            )

        selected_units = np.asarray(selected_units, dtype=np.int64)
        selected_cluster_ids = cluster_ids[selected_units]

        selected_positions = np.concatenate([unit_members[index] for index in selected_units])

        selected_cluster_mass = np.bincount(
            selected_cluster_ids,
            weights=unit_sizes[selected_units],
            minlength=n_clusters,
        )

        selected_segment_cluster_ids = np.concatenate(
            [np.full(len(unit_members[index]), cluster_ids[index], dtype=np.int64) for index in selected_units]
        )

        weights = np.asarray(
            [cluster_sizes[cluster] / selected_cluster_mass[cluster] for cluster in selected_segment_cluster_ids],
            dtype=np.float64,
        )

        represented_mass = float(cluster_sizes[np.unique(selected_cluster_ids)].sum())
        weights *= float(len(train_positions)) / represented_mass

        if selected_size < budget:
            self.logger.warning(
                'Block K-means proxy selected %d of %d requested class segments because units are indivisible',
                selected_size,
                budget,
            )

        return selected_positions, weights

    def build_proxy(
        self,
        proxy_fraction: float | None = None,
        proxy_size: int | None = None,
        floor_c: int | None = None,
        cap_exp: float | None = None,
        unit: str = 'segment',
        method: str = 'herding',
        d: float | None = None,
        candidate_sample: int | None = None,
        random_state: int | None = None,
    ) -> pd.DataFrame:
        """Construct a train-only proxy using greedy MMD herding or K-means.

        ``proxy_size`` is specified in raw rows and is converted to a segment
        fraction. A block proxy always retains every segment in selected blocks.

        :param proxy_fraction: Fraction of train segments to retain.
        :param proxy_size: Approximate number of raw training rows to retain.
        :param floor_c: Minimum per-class proxy budget in segments.
        :param cap_exp: Maximum share of a class budget from one experiment.
        :param unit: Selection unit, ``'segment'`` or ``'block'``.
        :param method: Selection method, ``'herding'`` or ``'kmeans'``.
        :param d: Weight of the dynamics distance in herding.
        :param candidate_sample: Maximum candidates evaluated per herding step.
        :param random_state: Optional proxy selection seed.
        :returns: Proxy metadata indexed by segment UID.
        """
        if proxy_fraction is not None and proxy_size is not None:
            raise ValueError('Specify proxy_fraction or proxy_size, not both')
        if unit not in {'segment', 'block'} or method not in {'herding', 'kmeans'}:
            raise ValueError("unit must be 'segment' or 'block'; method must be 'herding' or 'kmeans'")
        self._prepare_proxy_space() if not getattr(self, '_proxy_space_ready', False) else None

        n_train = len(self.proxy_train_segment_ids_)
        if proxy_size is not None:
            if proxy_size < 1:
                raise ValueError('proxy_size must be positive')
            fraction = proxy_size / (n_train * self.seg_sz)
        elif proxy_fraction is not None:
            fraction = float(proxy_fraction)
        else:
            default_fraction = self.default_proxy_fraction_
            fraction = float(default_fraction if default_fraction is not None else 0.30)
        if not 0 < fraction <= 1:
            raise ValueError('proxy_fraction must be in (0, 1]')

        floor_c = self.proxy_floor_c if floor_c is None else floor_c
        cap_exp = self.proxy_cap_exp if cap_exp is None else cap_exp
        d = self.proxy_dyn_weight if d is None else d
        candidate_sample = self.proxy_candidate_sample if candidate_sample is None else candidate_sample
        if floor_c < 0 or not 0 < cap_exp <= 1 or d < 0 or candidate_sample < 1:
            raise ValueError('Invalid proxy budget or selection configuration')

        self.logger.info(
            'Constructing train proxy: fraction=%.3f, unit=%s, method=%s',
            fraction,
            unit,
            method,
        )
        rng = np.random.default_rng(self.random_state + 17_171 if random_state is None else random_state)
        selected_positions = []
        selected_weights = []
        budget_rows = []

        for class_id, label in enumerate(tqdm(self.proxy_class_labels_, desc='Proxy classes')):
            class_positions = np.flatnonzero(self.proxy_train_labels_ == class_id)
            class_size = len(class_positions)
            budget = self._proxy_budget(class_size, fraction, floor_c)
            if method == 'herding':
                chosen, weights = self._proxy_herding_class(
                    class_positions, budget, cap_exp, unit, d, candidate_sample, rng
                )
            else:
                chosen, weights = self._proxy_kmeans_class(class_positions, budget, cap_exp, unit, rng)
            selected_positions.extend(chosen.tolist())
            selected_weights.extend(weights.tolist())
            budget_rows.append(
                {
                    'class': label,
                    'train_segments': class_size,
                    'target_budget': budget,
                    'selected_segments': len(chosen),
                }
            )

        selected_positions = np.asarray(selected_positions, dtype=np.int64)
        selected_uids = self.proxy_train_segment_ids_[selected_positions]
        selected_weights = np.asarray(selected_weights, dtype=np.float64)
        order = np.argsort(selected_uids)
        selected_positions = selected_positions[order]
        selected_uids = selected_uids[order]
        selected_weights = selected_weights[order]

        metadata = self.segment_table.iloc[self.proxy_train_positions_[selected_positions]][
            self.group_cols + ['segment_uid', 'label', 'block_uid', 'block_id', 'segment_id']
        ].copy()
        metadata['proxy_weight'] = selected_weights
        metadata['proxy_fraction'] = fraction
        metadata['selection_unit'] = unit
        metadata['selection_method'] = method
        self.proxy_segment_ids = selected_uids.astype(np.int64)
        self.proxy_metadata_ = metadata.reset_index(drop=True)
        self.proxy_budget_report_ = pd.DataFrame(budget_rows)
        self.proxy_fraction_ = fraction
        self.proxy_method_ = method
        self.proxy_unit_ = unit
        self.proxy_selected_positions_ = selected_positions
        self.logger.info(
            'Proxy ready: %d segments (%d rows), actual fraction %.3f',
            len(selected_uids),
            len(selected_uids) * self.seg_sz,
            len(selected_uids) / n_train,
        )
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.proxy_metadata_.to_csv(self.report_dir / 'proxy_segments.csv', index=False)
        self.proxy_budget_report_.to_csv(self.report_dir / 'proxy_class_budgets.csv', index=False)
        return self.proxy_metadata_.copy()

    def proxy_dataframe(self) -> pd.DataFrame:
        """Return raw rows belonging to the currently selected proxy segments."""
        if self.proxy_segment_ids is None or self._segment_row_positions is None:
            raise RuntimeError('Call build_proxy before requesting proxy_dataframe')
        lookup = self.proxy_train_uid_to_pos_
        local_positions = np.asarray([lookup[int(uid)] for uid in self.proxy_segment_ids])
        segment_positions = self.proxy_train_positions_[local_positions]
        row_positions = self._segment_row_positions[segment_positions].reshape(-1)
        row_order = np.argsort(
            self._segmented['__source_position__'].to_numpy(dtype=np.int64)[row_positions],
            kind='stable',
        )
        output_cols = list(dict.fromkeys(self.group_cols + self.feature_cols + [self.target_col] + self.info_cols))
        return self._segmented.iloc[row_positions[row_order]][output_cols].copy()

    def _proxy_quality_metrics(self, metadata: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
        """Measure one proxy against the complete training distribution."""
        uids = metadata['segment_uid'].to_numpy(dtype=np.int64)
        positions = np.asarray([self.proxy_train_uid_to_pos_[int(uid)] for uid in uids])
        weights = metadata['proxy_weight'].to_numpy(dtype=np.float64)
        total_weight = weights.sum()
        phi_mean, dynamics_mean = self._proxy_feature_means(positions, weights)
        mmd_difference = phi_mean - self.proxy_full_phi_mean_
        mmd2 = float(mmd_difference @ mmd_difference)

        z_proxy = self.proxy_scaled_train_[positions]
        z_full = self.proxy_scaled_train_
        ks_values = []
        for feature in range(z_full.shape[1]):
            full = np.sort(z_full[:, feature])
            sample_order = np.argsort(z_proxy[:, feature])
            sample = z_proxy[sample_order, feature]
            sample_weights = weights[sample_order]
            cumulative = np.concatenate([[0.0], np.cumsum(sample_weights)])
            sample_left = cumulative[np.searchsorted(sample, full, side='left')] / total_weight
            sample_right = cumulative[np.searchsorted(sample, full, side='right')] / total_weight
            full_left = np.searchsorted(full, full, side='left') / len(full)
            full_right = np.searchsorted(full, full, side='right') / len(full)
            ks_values.append(
                float(
                    max(
                        np.max(np.abs(sample_left - full_left)),
                        np.max(np.abs(sample_right - full_right)),
                    )
                )
            )

        dynamics_distance = float(np.mean((dynamics_mean - self.proxy_full_dyn_mean_) ** 2))
        acf_mean, psd_mean = self._proxy_curve_means(positions, weights)
        acf_distance = float(np.mean((acf_mean - self.proxy_full_acf_mean_) ** 2) / self.proxy_full_acf_var_)
        psd_distance = float(np.mean((psd_mean - self.proxy_full_psd_mean_) ** 2) / self.proxy_full_psd_var_)

        class_counts = np.bincount(
            self.proxy_train_labels_[positions],
            weights=weights,
            minlength=len(self.proxy_class_labels_),
        )
        full_class_counts = np.bincount(self.proxy_train_labels_, minlength=len(self.proxy_class_labels_))
        proxy_shares = class_counts / total_weight
        full_shares = full_class_counts / len(self.proxy_train_labels_)
        class_rows = pd.DataFrame(
            {
                'class': self.proxy_class_labels_,
                'proxy_segments_weighted': class_counts,
                'proxy_share': proxy_shares,
                'train_segments': full_class_counts,
                'train_share': full_shares,
                'share_deviation': proxy_shares - full_shares,
            }
        )
        metrics = {
            'proxy_segments': len(positions),
            'proxy_weighted_segments': float(total_weight),
            'proxy_rows': int(len(positions) * self.seg_sz),
            'actual_fraction': float(len(positions) / len(self.proxy_train_segment_ids_)),
            'mmd2': mmd2,
            'mean_ks': float(np.mean(ks_values)),
            'max_ks': float(np.max(ks_values)),
            'acf_distance': acf_distance,
            'psd_distance': psd_distance,
            'dynamics_distance': dynamics_distance,
            'class_share_max_deviation': float(np.max(np.abs(proxy_shares - full_shares))),
        }
        return metrics, class_rows

    def _plot_proxy_quality(self, report: pd.DataFrame, mmd_limit: float) -> None:
        """Plot proxy quality metrics against the requested fraction."""
        if self._plot_backend is None:
            self.logger.warning('Skipping proxy plots because no graph library is available')
            return
        self.report_dir.mkdir(parents=True, exist_ok=True)
        metric_names = ['mmd2', 'mean_ks', 'acf_distance', 'psd_distance']
        if self._plot_backend == 'plotly':
            from plotly.subplots import make_subplots

            fig = make_subplots(rows=4, cols=1, shared_xaxes=True, subplot_titles=metric_names)
            for row, metric in enumerate(metric_names, start=1):
                subset = report.loc[report['feasible']]
                fig.add_scatter(
                    x=subset['fraction'] * 100,
                    y=subset[metric],
                    mode='lines+markers',
                    name=metric,
                    showlegend=False,
                    row=row,
                    col=1,
                )
                if metric == 'mmd2':
                    fig.add_hline(y=mmd_limit, line_dash='dash', row=row, col=1)
            fig.update_xaxes(title_text='Requested proxy fraction (%)', row=4, col=1)
            fig.update_layout(
                title='Proxy quality versus proxy size',
                height=900,
                template='plotly_white',
            )
            fig.write_html(self.report_dir / 'proxy_quality.html', include_plotlyjs='cdn')
            return

        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(4, 1, figsize=(8, 12), sharex=True)
        subset = report.loc[report['feasible']]
        for ax, metric in zip(axes, metric_names):
            ax.plot(subset['fraction'] * 100, subset[metric], marker='o')
            if metric == 'mmd2':
                ax.axhline(mmd_limit, linestyle='--')
            ax.set_ylabel(metric)
        axes[-1].set_xlabel('Requested proxy fraction (%)')
        fig.suptitle('Proxy quality versus proxy size')
        fig.tight_layout()
        fig.savefig(self.report_dir / 'proxy_quality.png', dpi=160)
        plt.close(fig)

    def evaluate_proxy_sizes(
        self,
        fractions: tuple[float, ...] | list[float] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70),
        floor_c: int | None = None,
        cap_exp: float | None = None,
        unit: str = 'segment',
        method: str = 'herding',
        d: float | None = None,
        candidate_sample: int | None = None,
    ) -> pd.DataFrame:
        """Evaluate proxy sizes and identify the smallest MMD-tolerable fraction.

        The default is the smallest feasible fraction whose MMD² is no more
        than ``proxy_mmd_multiplier`` times the value measured at 30%.

        :param fractions: Proxy fractions evaluated against the full train split.
        :param floor_c: Per-class minimum number of proxy segments.
        :param cap_exp: Maximum share of class budget from one experiment.
        :param unit: Selection unit, ``'segment'`` or ``'block'``.
        :param method: Proxy selection method, ``'herding'`` or ``'kmeans'``.
        :param d: Dynamics weight for herding.
        :param candidate_sample: Maximum candidate count per herding step.
        :returns: Proxy-quality metrics for each requested fraction.
        """
        self._prepare_proxy_space() if not getattr(self, '_proxy_space_ready', False) else None
        fractions = tuple(float(value) for value in fractions)
        if not fractions or any(not 0 < value <= 1 for value in fractions):
            raise ValueError('fractions must contain values in (0, 1]')
        self.logger.info('Evaluating %d proxy fractions against the train split', len(fractions))
        rows = []
        class_reports = []
        for index, fraction in enumerate(tqdm(fractions, desc='Proxy size study')):
            try:
                metadata = self.build_proxy(
                    proxy_fraction=fraction,
                    floor_c=floor_c,
                    cap_exp=cap_exp,
                    unit=unit,
                    method=method,
                    d=d,
                    candidate_sample=candidate_sample,
                    random_state=self.random_state + 17_171,
                )
                metrics, class_report = self._proxy_quality_metrics(metadata)
                rows.append({'fraction': fraction, 'feasible': True, **metrics})
                class_report.insert(0, 'fraction', fraction)
                class_reports.append(class_report)
            except ValueError as exc:
                self.logger.warning('Proxy fraction %.3f is infeasible: %s', fraction, exc)
                rows.append(
                    {
                        'fraction': fraction,
                        'feasible': False,
                        'error': str(exc),
                        'mmd2': np.nan,
                        'mean_ks': np.nan,
                        'acf_distance': np.nan,
                        'psd_distance': np.nan,
                    }
                )

        report = pd.DataFrame(rows).sort_values('fraction').reset_index(drop=True)
        feasible = report.loc[report['feasible']]
        if feasible.empty:
            raise ValueError('None of the requested proxy fractions satisfies the experiment cap')

        reference = feasible.iloc[np.argmin(np.abs(feasible['fraction'].to_numpy() - 0.30))]
        self.proxy_reference_fraction_ = float(reference['fraction'])
        self.proxy_reference_mmd2_ = float(reference['mmd2'])
        mmd_limit = self.proxy_mmd_multiplier * self.proxy_reference_mmd2_
        within = feasible.loc[feasible['mmd2'] <= mmd_limit + 1e-15]
        default_fraction = float(within['fraction'].min()) if not within.empty else float(feasible['fraction'].max())
        report['mmd_limit'] = mmd_limit
        report['within_mmd_tolerance'] = report['feasible'] & (report['mmd2'] <= mmd_limit + 1e-15)
        report['mmd_improvement'] = report['mmd2'] - report['mmd2'].shift(-1)
        report['mmd_relative_improvement'] = report['mmd_improvement'] / report['mmd2'].replace(0, np.nan)
        report['mmd_plateau'] = (
            report['feasible']
            & report['mmd_relative_improvement'].notna()
            & (report['mmd_relative_improvement'] <= self.proxy_plateau_tolerance)
        )
        plateau = report.loc[report['mmd_plateau'], 'fraction']
        self.proxy_plateau_fraction_ = float(plateau.min()) if not plateau.empty else None
        self.default_proxy_fraction_ = default_fraction
        self.proxy_quality_report_ = report
        self.proxy_class_share_report_ = (
            pd.concat(class_reports, ignore_index=True) if class_reports else pd.DataFrame()
        )
        report.to_csv(self.report_dir / 'proxy_quality.csv', index=False)
        self.proxy_class_share_report_.to_csv(self.report_dir / 'proxy_class_shares.csv', index=False)
        self._plot_proxy_quality(report, mmd_limit)
        self.logger.info(
            'Recommended proxy fraction %.1f%% (MMD² threshold %.6g relative to %.1f%%)',
            default_fraction * 100,
            mmd_limit,
            self.proxy_reference_fraction_ * 100,
        )
        self.build_proxy(
            proxy_fraction=default_fraction,
            floor_c=floor_c,
            cap_exp=cap_exp,
            unit=unit,
            method=method,
            d=d,
            candidate_sample=candidate_sample,
            random_state=self.random_state + 17_171,
        )
        return report

    # ------------------------------------------------------------------
    # Post-fit leakage diagnostic
    # ------------------------------------------------------------------

    def leakage_diagnostic(
        self,
        predict: Callable[[np.ndarray], np.ndarray],
        metric_name: str = 'metric',
        output_dir: str | Path | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Bin validation/test segment metrics by nearest cross-split run distance.

        The callback receives stable integer ``segment_uid`` values for
        validation and test segments and must return one numeric metric per ID.

        :param predict: Callback mapping segment UIDs to per-segment metric values.
        :param metric_name: Name used in diagnostic tables and plots.
        :param output_dir: Optional output directory; defaults to ``report_dir``.
        :returns: Per-segment diagnostic table and summary table.
        """
        if self.segment_split is None:
            raise RuntimeError('Run split before leakage diagnostics')
        output_path = Path(output_dir) if output_dir is not None else self.report_dir
        split_by_uid = np.empty(len(self.segment_table), dtype=object)
        split_by_uid[self.segment_split['segment_uid'].to_numpy(dtype=np.int64)] = self.segment_split[
            'split'
        ].to_numpy()
        query_mask = np.isin(split_by_uid, ['val', 'test'])
        query_uids = np.flatnonzero(query_mask)
        if not len(query_uids):
            raise ValueError('No validation or test segments are available')

        values = np.asarray(predict(query_uids), dtype=np.float64).reshape(-1)
        if len(values) != len(query_uids):
            raise ValueError('predict must return exactly one value per supplied segment_uid')
        if not np.isfinite(values).all():
            raise ValueError('predict returned non-finite metric values')

        metadata = self.segment_table.set_index('segment_uid', drop=False)
        distances = np.full(len(query_uids), np.inf, dtype=np.float64)
        query_meta = metadata.loc[query_uids]
        run_groups = query_meta.groupby(self.group_cols, sort=False, dropna=False, observed=True).indices

        for _, local_positions in run_groups.items():
            local_uids = query_uids[np.asarray(local_positions, dtype=np.int64)]
            first = metadata.loc[local_uids[0]]
            run_mask = np.ones(len(metadata), dtype=bool)
            for col in self.group_cols:
                value = first[col]
                if pd.isna(value):
                    run_mask &= metadata[col].isna().to_numpy()
                else:
                    run_mask &= metadata[col].to_numpy() == value
            run_meta = metadata.iloc[np.flatnonzero(run_mask)]
            run_segment_ids = run_meta['segment_id'].to_numpy(dtype=np.int64)
            run_splits = split_by_uid[run_meta['segment_uid'].to_numpy(dtype=np.int64)]
            for uid in local_uids:
                segment_id = int(metadata.loc[uid, 'segment_id'])
                own_split = split_by_uid[uid]
                other_ids = run_segment_ids[run_splits != own_split]
                if len(other_ids):
                    distances[np.flatnonzero(query_uids == uid)[0]] = np.min(np.abs(other_ids - segment_id))

        distance_bins = pd.cut(
            distances,
            bins=[-np.inf, 1, 3, 7, np.inf],
            labels=['0-1', '2-3', '4-7', '8+'],
            right=True,
        )
        detail = self.segment_table.loc[
            self.segment_table['segment_uid'].isin(query_uids),
            self.group_cols + ['segment_uid', 'block_uid', 'block_id', 'segment_id'],
        ].copy()
        detail = detail.set_index('segment_uid').loc[query_uids].reset_index()
        detail['split'] = split_by_uid[query_uids]
        detail['distance_segments'] = distances
        detail['distance_bin'] = distance_bins.astype(str)
        detail[metric_name] = values
        summary = (
            detail.groupby(['split', 'distance_bin'], sort=False, observed=True)[metric_name]
            .agg(['count', 'mean', 'median', 'std'])
            .reset_index()
        )

        output_path.mkdir(parents=True, exist_ok=True)
        detail.to_csv(output_path / 'leakage_diagnostic.csv', index=False)
        summary.to_csv(output_path / 'leakage_summary.csv', index=False)
        if self._plot_backend == 'plotly':
            import plotly.graph_objects as go

            bins = ['0-1', '2-3', '4-7', '8+']
            fig = go.Figure(
                layout=dict(
                    template='plotly_white',
                ),
            )
            for split in ('val', 'test'):
                subset = summary.loc[summary['split'] == split].set_index('distance_bin')
                means = subset['mean'].reindex(bins)
                counts = subset['count'].reindex(bins).fillna(0)
                errors = subset['std'].reindex(bins).fillna(0) / np.sqrt(counts.replace(0, np.nan))
                fig.add_trace(
                    go.Scatter(
                        x=bins,
                        y=means,
                        mode='lines+markers',
                        name=split,
                        error_y={
                            'type': 'data',
                            'array': errors.fillna(0).to_numpy(),
                            'visible': True,
                        },
                    )
                )
            fig.update_layout(
                title='Leakage diagnostic by run-boundary distance',
                xaxis_title='Distance to nearest block in another split (segments)',
                yaxis_title=metric_name,
                template='plotly_white',
            )
            fig.write_html(output_path / 'leakage_diagnostic.html', include_plotlyjs='cdn')
        elif self._plot_backend == 'matplotlib':
            import matplotlib.pyplot as plt

            bins = ['0-1', '2-3', '4-7', '8+']
            positions = np.arange(len(bins))
            fig, ax = plt.subplots(figsize=(8, 5))
            for split in ('val', 'test'):
                subset = summary.loc[summary['split'] == split].set_index('distance_bin')
                means = subset['mean'].reindex(bins)
                ax.plot(positions, means, marker='o', label=split)
            ax.set_xticks(positions, bins)
            ax.set_xlabel('Distance to nearest block in another split (segments)')
            ax.set_ylabel(metric_name)
            ax.set_title('Leakage diagnostic by run-boundary distance')
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_path / 'leakage_diagnostic.png', dpi=160)
            plt.close(fig)
        else:
            self.logger.warning('Skipping leakage diagnostic plot because no graph library is available')
        return detail, summary

