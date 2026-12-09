"""Data preprocessing and feature engineering for Hidden Naive Bayes.

Academic Project: Crop and Fertilizer Recommendation Using Hidden Naive Bayes
Author / Role: Senior ML Engineer & Academic Mentor

This module provides:
1. Equal-frequency (quantile) discretization for continuous features.
2. Unseen-safe categorical encoding for nominal attributes.
3. Strict fit-on-train pipelines preventing data leakage.
4. Coordinated preprocessing for both Crop and Fertilizer recommendation datasets.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


class EqualFrequencyDiscretizer:
    """Discretizes continuous numerical features into equal-frequency (quantile) bins.
    
    Academic Rationale:
    Hidden Naive Bayes (Jiang et al., 2009) operates on discrete categorical attributes
    to construct empirical conditional frequency tables and conditional mutual
    information matrices. Quantile binning ensures balanced sample distribution
    across bins and resists skewness compared to equal-width binning.
    
    Bin edges are calculated STRICTLY on training data and stored. Out-of-bounds
    test inputs are clamped into the lowest or highest bin.
    """

    def __init__(self, n_bins: int = 5):
        """Args:
            n_bins: Target number of quantile bins per feature.
        """
        if n_bins < 2:
            raise ValueError("n_bins must be at least 2.")
        self.n_bins = n_bins
        self.bin_edges_: Dict[str, np.ndarray] = {}
        self.actual_bins_: Dict[str, int] = {}

    def fit(self, X: pd.DataFrame, numeric_cols: List[str]) -> "EqualFrequencyDiscretizer":
        """Computes quantile cutoffs strictly on training data."""
        self.bin_edges_ = {}
        self.actual_bins_ = {}

        for col in numeric_cols:
            vals = X[col].dropna().values
            # Quantiles from 0 to 1
            quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
            edges = np.quantile(vals, quantiles)
            # Remove duplicate edges if data has repeated values
            unique_edges = np.unique(edges)
            if len(unique_edges) < 2:
                # Fallback if entire column is constant
                min_v = vals.min()
                unique_edges = np.array([min_v - 1e-5, min_v + 1e-5])

            self.bin_edges_[col] = unique_edges
            # Actual number of intervals = len(unique_edges) - 1
            self.actual_bins_[col] = len(unique_edges) - 1

        return self

    def transform(self, X: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
        """Transforms continuous features into integer bin indices [0, K-1]."""
        X_out = X.copy()
        for col in numeric_cols:
            edges = self.bin_edges_[col]
            inner_edges = edges[1:-1]
            # np.digitize: x < inner_edges[0] -> 0; inner_edges[i-1] <= x < inner_edges[i] -> i
            binned = np.digitize(X[col].values, inner_edges, right=False)
            # Clamp in range [0, actual_bins - 1] to guard against numerical edge cases
            max_bin = self.actual_bins_[col] - 1
            binned = np.clip(binned, 0, max_bin)
            X_out[col] = binned.astype(int)
        return X_out


class CategoricalEncoder:
    """Encodes nominal categorical features into integer indices with an explicit unseen-category code."""

    def __init__(self):
        self.category_maps_: Dict[str, Dict[str, int]] = {}
        self.unseen_codes_: Dict[str, int] = {}
        self.num_categories_: Dict[str, int] = {}

    def fit(self, X: pd.DataFrame, cat_cols: List[str]) -> "CategoricalEncoder":
        self.category_maps_ = {}
        self.unseen_codes_ = {}
        self.num_categories_ = {}

        for col in cat_cols:
            unique_vals = sorted(X[col].dropna().astype(str).str.strip().unique().tolist())
            mapping = {val: idx for idx, val in enumerate(unique_vals)}
            unseen_idx = len(unique_vals)  # Dedicated index for unseen novel categories
            self.category_maps_[col] = mapping
            self.unseen_codes_[col] = unseen_idx
            # Total unique states = known categories + 1 unseen code
            self.num_categories_[col] = len(unique_vals) + 1

        return self

    def transform(self, X: pd.DataFrame, cat_cols: List[str]) -> pd.DataFrame:
        X_out = X.copy()
        for col in cat_cols:
            mapping = self.category_maps_[col]
            unseen = self.unseen_codes_[col]
            clean_series = X[col].astype(str).str.strip()
            encoded = clean_series.map(lambda v: mapping.get(v, unseen))
            X_out[col] = encoded.astype(int)
        return X_out


class TabularPreprocessor:
    """Unified preprocessor pipeline managing continuous discretization, categorical encoding,
    feature ordering, and label encoding.
    """

    def __init__(
        self,
        numeric_features: List[str],
        categorical_features: Optional[List[str]] = None,
        target_col: Optional[str] = None,
        n_bins: int = 5
    ):
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features) if categorical_features else []
        self.target_col = target_col
        self.n_bins = n_bins

        self.feature_names = self.numeric_features + self.categorical_features
        self.discretizer = EqualFrequencyDiscretizer(n_bins=n_bins)
        self.cat_encoder = CategoricalEncoder()

        # Cardinalities of each feature (ordered as in self.feature_names)
        self.cardinalities_: List[int] = []
        # Target classes
        self.classes_: List[str] = []
        self.class_to_idx_: Dict[str, int] = {}
        self.is_fitted = False

    def fit(self, df: pd.DataFrame, y: Optional[pd.Series] = None) -> "TabularPreprocessor":
        """Fits discretization bin edges and categorical maps strictly on training data."""
        X = df[self.feature_names].copy()

        # 1. Fit discretizer on continuous numeric features
        if self.numeric_features:
            self.discretizer.fit(X, self.numeric_features)

        # 2. Fit categorical encoder on nominal features
        if self.categorical_features:
            self.cat_encoder.fit(X, self.categorical_features)

        # 3. Determine cardinalities for HNB
        self.cardinalities_ = []
        for col in self.numeric_features:
            self.cardinalities_.append(self.discretizer.actual_bins_[col])
        for col in self.categorical_features:
            self.cardinalities_.append(self.cat_encoder.num_categories_[col])

        # 4. Fit target labels if provided
        if y is not None:
            self.classes_ = sorted(y.astype(str).str.strip().unique().tolist())
            self.class_to_idx_ = {cls_name: i for i, cls_name in enumerate(self.classes_)}

        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transforms input DataFrame into integer matrix (N, D) ready for HNB."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transforming.")

        X = df[self.feature_names].copy()

        if self.numeric_features:
            X = self.discretizer.transform(X, self.numeric_features)

        if self.categorical_features:
            X = self.cat_encoder.transform(X, self.categorical_features)

        # Ensure correct column ordering and integer type
        return X[self.feature_names].to_numpy(dtype=np.int64)

    def transform_target(self, y: pd.Series) -> np.ndarray:
        """Encodes target series into 1D integer array."""
        clean_y = y.astype(str).str.strip()
        return clean_y.map(self.class_to_idx_).to_numpy(dtype=np.int64)

    def transform_single(self, input_dict: Dict[str, Union[int, float, str]]) -> np.ndarray:
        """Transforms a single user-input dictionary (from web form/API) into shape (1, D)."""
        df_single = pd.DataFrame([input_dict])
        return self.transform(df_single)

    def inverse_transform_target(self, class_indices: Union[List[int], np.ndarray]) -> List[str]:
        """Maps predicted class integer indices back to string class names."""
        return [self.classes_[idx] for idx in class_indices]

    def get_feature_cardinalities(self) -> List[int]:
        """Returns the cardinality (number of discrete states) for each feature."""
        return self.cardinalities_
