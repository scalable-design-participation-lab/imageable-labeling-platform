"""Cluster the load profiles with k-means and the dynamic time warping distance, as Ang, Berzolla and Reinhart did.

They used the tslearn package, where k-means with dynamic time warping averages each cluster with DTW barycenter
averaging (DBA): the center of a cluster is the profile that the members align to best, not the hour-by-hour mean.
"""

import numpy as np
import pandas as pd
from tslearn.clustering import TimeSeriesKMeans, silhouette_score

MAX_ITERATIONS = 50
MAX_BARYCENTER_ITERATIONS = 20


def cluster_load_profiles(profiles: pd.DataFrame, number_of_clusters: int, seed: int) -> TimeSeriesKMeans:
    model = TimeSeriesKMeans(
        n_clusters=number_of_clusters,
        metric="dtw",
        max_iter=MAX_ITERATIONS,
        max_iter_barycenter=MAX_BARYCENTER_ITERATIONS,
        random_state=seed,
        n_jobs=-1,
    )
    return model.fit(profiles.to_numpy()[:, :, np.newaxis])


def clustering_scores(profiles: pd.DataFrame, numbers_of_clusters: list[int], seed: int) -> pd.DataFrame:
    """Return, for every number of clusters, the error sum of squares and the mean silhouette score of the paper."""
    series = profiles.to_numpy()[:, :, np.newaxis]
    rows = []
    for number_of_clusters in numbers_of_clusters:
        model = cluster_load_profiles(profiles, number_of_clusters, seed)
        rows.append({
            "number_of_clusters": number_of_clusters,
            "sum_of_squared_errors": model.inertia_,
            "silhouette_score": silhouette_score(series, model.labels_, metric="dtw", n_jobs=-1),
        })
    return pd.DataFrame(rows).set_index("number_of_clusters")
