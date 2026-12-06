# mzansi_anomaly_detection.py
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

class MzansiAnomalyDetector:
    def __init__(self, X_scaled):
        self.X = X_scaled
        
    def tune_dbscan_epsilon(self, k=5):
        """Computes k-nearest neighbor distances to plot the K-Distance graph."""
        # Fit NearestNeighbors
        nn = NearestNeighbors(n_neighbors=k)
        nn.fit(self.X)
        
        # kneighbors() returns (distances, indices). 
        # The last column (index -1) contains the distance to the k-th nearest neighbor.
        distances, indices = nn.kneighbors(self.X)
        k_distances = distances[:, -1]
        
        # Sort descending for the elbow plot
        sorted_distances = np.sort(k_distances)[::-1]
        return sorted_distances

    def detect_global_anomalies(self, contamination=0.05):
        """Uses Isolation Forest to flag extreme outliers (e.g., massive mobile money spikes)."""
        # Initialise and fit IsolationForest
        iso_forest = IsolationForest(contamination=contamination, random_state=42)
        iso_forest.fit(self.X)
        
        # Extract labels and anomaly scores (negative values are anomalies)
        labels = iso_forest.predict(self.X)
        scores = iso_forest.decision_function(self.X)
        
        return labels, scores

    def detect_local_anomalies(self, n_neighbors=20):
        """Uses Local Outlier Factor to find contextual anomalies in dense areas."""
        # Initialise LOF with novelty=False
        lof = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=False)
        
        # Fit and predict (fit_predict automatically calculates the scores internally)
        labels = lof.fit_predict(self.X)
        
        # Extract the negative outlier factor (lower means more anomalous)
        scores = lof.negative_outlier_factor_
        
        return labels, scores

    def calibrate_contamination(self, scores, target_fpr=0.05):
        """Adjusts the threshold based on a target false-positive rate."""
        # Sort the scores (ascending, since lower anomaly scores = more anomalous)
        sorted_scores = np.sort(scores)
        
        # Calculate the index corresponding to the target false-positive rate
        # (e.g., if 1000 samples and target_fpr=0.05, index = 50)
        cutoff_index = int(len(sorted_scores) * target_fpr)
        
        # The threshold is the score at this index
        # Any score below this threshold is considered an anomaly
        threshold = sorted_scores[cutoff_index]
        
        return threshold


def main():
    # 1. Load Dataset
    try:
        df = pd.read_csv('mzansi_customers.csv')
    except FileNotFoundError:
        print("Error: mzansi_customers.csv not found.")
        return

    # 2. Preprocessing (using the same features as Milestone 1)
    features = [
        'age',
        'income_zar',
        'stokvel_contribution_zar',
        'mobile_money_txns',
        'avg_txn_value_zar',
        'product_holdings'
    ]
    
    # Drop nulls and scale
    df = df.dropna(subset=features).reset_index(drop=True)
    X = df[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    detector = MzansiAnomalyDetector(X_scaled)

    print("=== 1. DBSCAN Epsilon Tuning (K-Distance) ===")
    k_dist = detector.tune_dbscan_epsilon(k=5)
    print(f"Top 5 K-Distances (descending): {np.round(k_dist[:5], 4)}")
    print(f"Suggested epsilon (approx. at elbow): {k_dist[int(len(k_dist)*0.05)]:.4f}\n")

    print("=== 2. Global Anomalies (Isolation Forest) ===")
    iso_labels, iso_scores = detector.detect_global_anomalies(contamination=0.05)
    iso_anomalies = np.sum(iso_labels == -1)
    print(f"Detected {iso_anomalies} global anomalies ({(iso_anomalies/len(df))*100:.1f}%)")
    print(f"Lowest 5 anomaly scores: {np.round(np.sort(iso_scores)[:5], 4)}\n")

    print("=== 3. Local Anomalies (LOF) ===")
    lof_labels, lof_scores = detector.detect_local_anomalies(n_neighbors=20)
    lof_anomalies = np.sum(lof_labels == -1)
    print(f"Detected {lof_anomalies} local anomalies ({(lof_anomalies/len(df))*100:.1f}%)")
    print(f"Lowest 5 LOF scores: {np.round(np.sort(lof_scores)[:5], 4)}\n")

    print("=== 4. Contamination Calibration (Isolation Forest) ===")
    target_fpr = 0.03 # 3% false positive rate
    cutoff = detector.calibrate_contamination(iso_scores, target_fpr=target_fpr)
    print(f"Target False Positive Rate: {target_fpr*100}%")
    print(f"Calculated Score Cutoff: {cutoff:.4f}")
    print(f"Any score <= {cutoff:.4f} is flagged as anomalous.")

    print("\nAnomaly detection pipeline executed successfully.")

if __name__ == "__main__":
    main()