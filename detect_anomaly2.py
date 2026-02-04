import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class ClusterAnomalyDetector:
    def __init__(self, n_clusters=3, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.kmeans = None
        self.threshold = None

    def train(self, X_train):
        X_train = np.asarray(X_train, dtype=float)
        if X_train.ndim == 1:
            X_train = X_train.reshape(-1, 1)

        Xs = self.scaler.fit_transform(X_train)

        self.kmeans = KMeans(
            n_clusters=self.n_clusters, n_init=20, random_state=self.random_state
        )
        self.kmeans.fit(Xs)

        centers = self.kmeans.cluster_centers_
        dists = np.sqrt(((Xs[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))
        min_dist = dists.min(axis=1)

        # conservative threshold for high precision
        self.threshold = np.percentile(min_dist, 99)

    def predict(self, X_test):
        X_test = np.asarray(X_test, dtype=float)
        if X_test.ndim == 1:
            X_test = X_test.reshape(-1, 1)

        Xt = self.scaler.transform(X_test)
        centers = self.kmeans.cluster_centers_
        dists = np.sqrt(((Xt[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))
        min_dist = dists.min(axis=1)

        pred = np.ones(X_test.shape[0], dtype=int)
        pred[min_dist > self.threshold] = -1
        return pred
