# Clustering Metrics Reference

> **Status:** Implemented in Phase 4 (`metriva.evaluation.clustering`).

---

## 1. Internal vs. External Clustering Evaluation

MetrivaAI strictly separates **cluster assignments** (`adapter.predict(X_test)`) from optional **ground-truth labels** (`y_test`):

- **Internal Clustering Metrics (no `y_test` required):**
  - `silhouette` (Maximize) — Mean silhouette coefficient (`evaluation_options['silhouette_distance']`, default `"euclidean"`).
  - `calinski_harabasz` (Maximize) — Calinski-Harabasz variance ratio index.
  - `davies_bouldin` (Minimize) — Davies-Bouldin cluster similarity index.
- **External Clustering Metrics (separate path, optional `y_test` required):**
  - `adjusted_rand` (Maximize)
  - `normalized_mutual_info` (Maximize)
  - `homogeneity` (Maximize)
  - `completeness` (Maximize)
  - `v_measure` (Maximize)

If an external metric is requested with `y_test=None`, it is marked **undefined** with an explicit reason and warning rather than guessing or failing valid internal metrics.

---

## 2. Structural Validation Rules

- Internal clustering metrics require a **2D numeric** feature matrix `X_test`.
- Minimum sample count: `n_samples >= 3`.
- Cluster cardinality: `2 <= n_clusters < n_samples`. Invalid configurations (e.g., all samples assigned to 1 cluster or `n_clusters == n_samples`) raise an actionable `EvaluationError`.
- Classification and regression metrics are never permitted for `TaskType.CLUSTERING`.
