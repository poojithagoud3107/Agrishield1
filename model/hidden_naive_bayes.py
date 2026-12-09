"""Hidden Naive Bayes (HNB) Classifier implementation from scratch.

Reference:
Jiang, L., Zhang, H., Cai, Z., & Su, J. (2009).
"A Novel Bayes Model: Hidden Naive Bayes".
IEEE Transactions on Knowledge and Data Engineering (TKDE), 21(10), 1361-1371.

Academic Project: Crop and Fertilizer Recommendation Using Hidden Naive Bayes
Role: Senior ML Engineer & Academic Mentor

NON-NEGOTIABLE ACADEMIC INTEGRITY NOTICE:
This is an authentic, exact mathematical implementation of Hidden Naive Bayes.
It does NOT substitute Random Forest, Decision Tree, SVM, or scikit-learn GaussianNB.
It is a closed-form counting-based model. It does NOT use Expectation-Maximization (EM)
or gradient descent, so there is no iterative convergence criterion.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np


class HiddenNaiveBayes:
    """Hidden Naive Bayes (HNB) classifier for discrete tabular data.
    
    In traditional Naive Bayes, all attributes A_1...A_n are assumed conditionally
    independent given class C:
        P(A_1, ..., A_n | C) = \\prod_{i=1}^n P(A_i | C)
    
    HNB relaxes this independence assumption by creating a synthetic "hidden parent"
    A_{hpi} for each attribute A_i that aggregates the conditional influence of all
    other attributes A_j (j != i) weighted by their Conditional Mutual Information (CMI):
        P(A_i | A_{hpi}, C) = \\sum_{j \\neq i} W_{ij} * P(A_i | A_j, C)
    
    Where:
        W_{ij} = I(A_i; A_j | C) / \\sum_{k \\neq i} I(A_i; A_k | C)
        I(A_i; A_j | C) = \\sum_{a_i, a_j, c} P(a_i, a_j, c) * log[ P(a_i, a_j | c) / (P(a_i | c) * P(a_j | c)) ]
    
    Classification rule (in log space):
        c* = argmax_c [ log P(c) + \\sum_{i=1}^n log P(a_i | a_{hpi}, c) ]
    """

    def __init__(self, random_state: Optional[int] = 42):
        """Initializes the Hidden Naive Bayes model.
        
        Args:
            random_state: Fixed random seed for reproducibility.
        """
        self.random_state = random_state
        self.is_fitted = False

        # Metadata
        self.n_features_: int = 0
        self.n_classes_: int = 0
        self.classes_: np.ndarray = np.array([])
        self.cardinalities_: List[int] = []

        # Model Parameters (fitted counts and distributions)
        self.class_priors_: np.ndarray = np.array([])  # P(C=c), shape (C,)
        self.log_class_priors_: np.ndarray = np.array([])  # log P(C=c), shape (C,)
        self.cmi_matrix_: np.ndarray = np.array([])  # I(A_i; A_j | C), shape (D, D)
        self.weights_: np.ndarray = np.array([])  # W_ij, shape (D, D)

        # Conditional probability tables:
        # P(A_i | A_j, C): dict indexed by (i, j, c) -> 2D matrix of shape (V_i, V_j)
        self.cond_probs_: Dict[Tuple[int, int, int], np.ndarray] = {}
        # Univariate P(A_i | C): dict indexed by (i, c) -> 1D array of shape (V_i,)
        self.univariate_probs_: Dict[Tuple[int, int], np.ndarray] = {}

    def fit(self, X: np.ndarray, y: np.ndarray, cardinalities: Optional[List[int]] = None) -> "HiddenNaiveBayes":
        """Fits the Hidden Naive Bayes model on discrete integer training data.
        
        Args:
            X: 2D integer array of shape (N, D), where each column feature takes values 0..V_i-1.
            y: 1D integer array of shape (N,) containing class indices 0..C-1.
            cardinalities: Optional list of integer sizes for each attribute domain.
                           If None, inferred as max(X[:, i]) + 1.
        
        Returns:
            self
        """
        X = np.asarray(X, dtype=np.int64)
        y = np.asarray(y, dtype=np.int64)

        if X.ndim != 2:
            raise ValueError(f"X must be a 2D array, got ndim={X.ndim}")
        if y.ndim != 1:
            raise ValueError(f"y must be a 1D array, got ndim={y.ndim}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X and y must have same number of rows: {X.shape[0]} vs {y.shape[0]}")

        N, D = X.shape
        self.n_features_ = D
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)

        # Determine feature cardinalities
        if cardinalities is not None:
            if len(cardinalities) != D:
                raise ValueError(f"Length of cardinalities ({len(cardinalities)}) must match D ({D})")
            self.cardinalities_ = list(cardinalities)
        else:
            self.cardinalities_ = [int(np.max(X[:, i])) + 1 for i in range(D)]

        # 1. Class Priors with Laplace Smoothing
        # P(C=c) = (N_c + 1) / (N + |C|)
        class_counts = np.bincount(y, minlength=self.n_classes_)
        self.class_priors_ = (class_counts + 1.0) / (N + self.n_classes_)
        self.log_class_priors_ = np.log(self.class_priors_)

        # 2. Compute Univariate Counts and Conditional Probabilities P(A_i | C)
        # N(a_i, c)
        self.univariate_probs_ = {}
        univariate_counts: Dict[Tuple[int, int], np.ndarray] = {}

        for i in range(D):
            v_i = self.cardinalities_[i]
            for c in range(self.n_classes_):
                mask_c = (y == c)
                n_c = int(np.sum(mask_c))
                counts_i = np.bincount(X[mask_c, i], minlength=v_i)
                # Laplace smoothing: (N(a_i, c) + 1) / (N_c + V_i)
                prob_i = (counts_i + 1.0) / (n_c + v_i)
                univariate_counts[(i, c)] = counts_i
                self.univariate_probs_[(i, c)] = prob_i

        # 3. Compute Bivariate Counts N(a_i, a_j, c) and Conditional Tables P(A_i | A_j, C)
        self.cond_probs_ = {}
        bivariate_counts: Dict[Tuple[int, int, int], np.ndarray] = {}

        for i in range(D):
            v_i = self.cardinalities_[i]
            for j in range(D):
                if i == j:
                    continue
                v_j = self.cardinalities_[j]
                for c in range(self.n_classes_):
                    mask_c = (y == c)
                    xi_c = X[mask_c, i]
                    xj_c = X[mask_c, j]

                    # 2D joint frequency matrix (V_i, V_j)
                    table = np.zeros((v_i, v_j), dtype=np.float64)
                    for val_i, val_j in zip(xi_c, xj_c):
                        if 0 <= val_i < v_i and 0 <= val_j < v_j:
                            table[val_i, val_j] += 1.0

                    bivariate_counts[(i, j, c)] = table

                    # Conditional probability P(a_i | a_j, c):
                    # For a given state a_j, column sum in counts is N(a_j, c) = univariate_counts[(j, c)][a_j]
                    # Smoothed: (N(a_i, a_j, c) + 1) / (N(a_j, c) + V_i)
                    n_j_c = univariate_counts[(j, c)]  # shape (V_j,)
                    denom = n_j_c + v_i  # shape (V_j,)
                    # Broadcast: table + 1 has shape (V_i, V_j), denom has shape (V_j,)
                    p_i_given_j_c = (table + 1.0) / denom[np.newaxis, :]
                    self.cond_probs_[(i, j, c)] = p_i_given_j_c

        # 4. Compute Conditional Mutual Information (CMI) Matrix
        # I(A_i; A_j | C) = sum_c P(c) * sum_{a_i, a_j} P(a_i, a_j | c) * log[ P(a_i, a_j | c) / (P(a_i | c) * P(a_j | c)) ]
        self.cmi_matrix_ = np.zeros((D, D), dtype=np.float64)

        for i in range(D):
            v_i = self.cardinalities_[i]
            for j in range(i + 1, D):
                v_j = self.cardinalities_[j]
                cmi_val = 0.0

                for c in range(self.n_classes_):
                    p_c = self.class_priors_[c]
                    mask_c = (y == c)
                    n_c = int(np.sum(mask_c))

                    # Smoothed joint distribution P(a_i, a_j | c)
                    table = bivariate_counts[(i, j, c)]
                    p_joint = (table + 1.0) / (n_c + (v_i * v_j))

                    # Smoothed marginals P(a_i | c) and P(a_j | c)
                    p_i = self.univariate_probs_[(i, c)]  # (V_i,)
                    p_j = self.univariate_probs_[(j, c)]  # (V_j,)

                    # Outer product for independent baseline P(a_i | c) * P(a_j | c)
                    p_indep = np.outer(p_i, p_j)  # (V_i, V_j)

                    # Information ratio
                    ratio = p_joint / p_indep
                    log_ratio = np.log(np.maximum(ratio, 1e-12))
                    kl_div = np.sum(p_joint * log_ratio)
                    cmi_val += p_c * kl_div

                # Mutual information is strictly non-negative
                cmi_val = max(0.0, float(cmi_val))
                self.cmi_matrix_[i, j] = cmi_val
                self.cmi_matrix_[j, i] = cmi_val

        # 5. Compute Hidden Parent Weights W_ij
        # W_{ij} = I(A_i; A_j | C) / sum_{k != i} I(A_i; A_k | C)
        # Handle edge case: if sum == 0, fall back to uniform weights 1 / (D - 1)
        self.weights_ = np.zeros((D, D), dtype=np.float64)
        if D > 1:
            for i in range(D):
                cmi_row = self.cmi_matrix_[i, :].copy()
                cmi_row[i] = 0.0  # Attribute cannot be its own parent
                row_sum = np.sum(cmi_row)
                if row_sum > 1e-12:
                    self.weights_[i, :] = cmi_row / row_sum
                else:
                    # Fallback to uniform distribution over other attributes
                    for j in range(D):
                        if i != j:
                            self.weights_[i, j] = 1.0 / (D - 1)
        else:
            self.weights_ = np.ones((1, 1), dtype=np.float64)

        self.is_fitted = True
        return self

    def _compute_log_likelihoods(self, X: np.ndarray) -> np.ndarray:
        """Computes unnormalized log joint probabilities log P(c) + sum_i log P(a_i | a_{hpi}, c).
        
        Returns:
            log_joint: array of shape (N, C)
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")

        X = np.asarray(X, dtype=np.int64)
        N, D = X.shape
        if D != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {D}")

        log_joint = np.zeros((N, self.n_classes_), dtype=np.float64)

        for c in range(self.n_classes_):
            # Prior: log P(C = c)
            log_prior = self.log_class_priors_[c]
            log_c = np.full(N, log_prior, dtype=np.float64)

            # Sum over each attribute's hidden parent probability
            for i in range(D):
                v_i = self.cardinalities_[i]
                # Clamp observed value to valid domain [0, V_i - 1]
                xi = np.clip(X[:, i], 0, v_i - 1)

                if D > 1:
                    # P(A_i = a_i | A_{hpi}, C = c) = sum_{j != i} W_{ij} * P(A_i = a_i | A_j = a_j, C = c)
                    prob_hpi = np.zeros(N, dtype=np.float64)
                    for j in range(D):
                        if i == j:
                            continue
                        w_ij = self.weights_[i, j]
                        if w_ij <= 0:
                            continue
                        v_j = self.cardinalities_[j]
                        xj = np.clip(X[:, j], 0, v_j - 1)
                        cond_table = self.cond_probs_[(i, j, c)]  # shape (V_i, V_j)
                        # Extract P(A_i = xi[k] | A_j = xj[k], C = c) for each sample k
                        p_vals = cond_table[xi, xj]
                        prob_hpi += w_ij * p_vals

                    # Avoid log(0) with machine epsilon
                    prob_hpi = np.maximum(prob_hpi, 1e-15)
                    log_c += np.log(prob_hpi)
                else:
                    # Single feature fallback (standard Naive Bayes)
                    p_i = self.univariate_probs_[(0, c)][xi]
                    log_c += np.log(np.maximum(p_i, 1e-15))

            log_joint[:, c] = log_c

        return log_joint

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts class labels for samples in X.
        
        Args:
            X: 2D array of discrete features (N, D).
            
        Returns:
            1D array of predicted class integers (N,).
        """
        log_joint = self._compute_log_likelihoods(X)
        return np.argmax(log_joint, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Computes normalized model scores (probabilities) using log-sum-exp.
        
        Academic note: In uncalibrated Bayesian models, these represent model scores
        rather than guaranteed frequentist confidence.
        
        Args:
            X: 2D array of discrete features (N, D).
            
        Returns:
            2D array of shape (N, C) where each row sums to 1.0.
        """
        log_joint = self._compute_log_likelihoods(X)
        # Log-sum-exp trick for numerical stability
        max_log = np.max(log_joint, axis=1, keepdims=True)
        exp_scores = np.exp(log_joint - max_log)
        sum_exp = np.sum(exp_scores, axis=1, keepdims=True)
        return exp_scores / sum_exp

    def explain(self, x: np.ndarray, feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Explains the prediction for a single instance x by decomposing the log-likelihood
        contributions of the hidden parents across all features.
        
        Args:
            x: 1D array of shape (D,) or 2D array of shape (1, D).
            feature_names: Optional list of human-readable feature names.
            
        Returns:
            Dictionary containing:
                - 'predicted_class': predicted class index
                - 'prior_log_score': log P(C = c*)
                - 'feature_log_contributions': dict mapping feature -> log P(a_i | a_hpi, c*)
                - 'total_log_score': unnormalized log-posterior score
                - 'normalized_score': softmax model score for the winning class
        """
        x_arr = np.asarray(x, dtype=np.int64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        elif x_arr.shape[0] != 1:
            raise ValueError("explain() accepts a single sample with shape (D,) or (1, D).")

        D = self.n_features_
        scores = self.predict_proba(x_arr)[0]
        c_star = int(np.argmax(scores))

        names = feature_names if feature_names else [f"Feature_{i}" for i in range(D)]
        prior_val = float(self.log_class_priors_[c_star])

        contributions: Dict[str, float] = {}
        for i in range(D):
            v_i = self.cardinalities_[i]
            xi = int(np.clip(x_arr[0, i], 0, v_i - 1))

            if D > 1:
                prob_hpi = 0.0
                for j in range(D):
                    if i == j:
                        continue
                    w_ij = self.weights_[i, j]
                    if w_ij <= 0:
                        continue
                    v_j = self.cardinalities_[j]
                    xj = int(np.clip(x_arr[0, j], 0, v_j - 1))
                    cond_val = float(self.cond_probs_[(i, j, c_star)][xi, xj])
                    prob_hpi += w_ij * cond_val
                prob_hpi = max(prob_hpi, 1e-15)
                contributions[names[i]] = float(np.log(prob_hpi))
            else:
                p_i = float(self.univariate_probs_[(0, c_star)][xi])
                contributions[names[i]] = float(np.log(max(p_i, 1e-15)))

        total_log = prior_val + sum(contributions.values())

        return {
            "predicted_class": c_star,
            "prior_log_score": prior_val,
            "feature_log_contributions": contributions,
            "total_log_score": total_log,
            "model_score": float(scores[c_star])
        }

    def save(self, filepath: str) -> None:
        """Serializes the fitted model state using joblib."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted model.")
        state = {
            "random_state": self.random_state,
            "n_features_": self.n_features_,
            "n_classes_": self.n_classes_,
            "classes_": self.classes_,
            "cardinalities_": self.cardinalities_,
            "class_priors_": self.class_priors_,
            "log_class_priors_": self.log_class_priors_,
            "cmi_matrix_": self.cmi_matrix_,
            "weights_": self.weights_,
            "cond_probs_": self.cond_probs_,
            "univariate_probs_": self.univariate_probs_,
            "is_fitted": self.is_fitted,
        }
        joblib.dump(state, filepath)

    @classmethod
    def load(cls, filepath: str) -> "HiddenNaiveBayes":
        """Loads a serialized Hidden Naive Bayes model from disk."""
        state = joblib.load(filepath)
        model = cls(random_state=state.get("random_state", 42))
        model.n_features_ = state["n_features_"]
        model.n_classes_ = state["n_classes_"]
        model.classes_ = state["classes_"]
        model.cardinalities_ = state["cardinalities_"]
        model.class_priors_ = state["class_priors_"]
        model.log_class_priors_ = state["log_class_priors_"]
        model.cmi_matrix_ = state["cmi_matrix_"]
        model.weights_ = state["weights_"]
        model.cond_probs_ = state["cond_probs_"]
        model.univariate_probs_ = state["univariate_probs_"]
        model.is_fitted = state["is_fitted"]
        return model
