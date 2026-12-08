"""
Density-Based Geospatial Hotspot & Store Cannibalization Analysis
Project 10 | Machine Learning Foundations | Unit 4

Run:
    pip install -r requirements.txt
    python main.py

Optional real dataset:
    Put olist_geolocation_dataset.csv in data/
    python main.py --data data/olist_geolocation_dataset.csv

The Olist geolocation file contains postal-code location coordinates, not individual
order GPS events or dark-store locations. When using it, this project treats
postal-code coordinates as geographic demand proxies and generates illustrative
store locations from detected hotspots. Clearly label these assumptions in any
academic presentation.
"""
import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

EARTH_RADIUS_KM = 6371.0088
RANDOM_STATE = 42


def haversine_matrix(coords_rad):
    """Pairwise Haversine distance matrix in radians."""
    lat = coords_rad[:, 0][:, None]
    lon = coords_rad[:, 1][:, None]
    dlat = lat - lat.T
    dlon = lon - lon.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin(dlon / 2.0) ** 2
    return 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def load_locations(csv_path=None, max_points=5000):
    """Load Olist-style geolocation data or create a reproducible demo dataset."""
    if csv_path and Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        required = {"geolocation_lat", "geolocation_lng"}
        if not required.issubset(df.columns):
            raise ValueError(f"CSV must contain columns: {sorted(required)}")
        df = df[["geolocation_lat", "geolocation_lng"]].dropna()
        df.columns = ["latitude", "longitude"]
        df = df[
            df.latitude.between(-90, 90) &
            df.longitude.between(-180, 180)
        ]
        # Olist has repeated coordinates by postal code; deduplicate and sample.
        df = df.drop_duplicates()
        if len(df) > max_points:
            df = df.sample(max_points, random_state=RANDOM_STATE)
        df["source"] = "Olist postal-code coordinate proxy"
        return df.reset_index(drop=True)

    # Reproducible illustrative urban delivery points around Sao Paulo.
    rng = np.random.default_rng(RANDOM_STATE)
    centers = [(-23.5505, -46.6333), (-23.5631, -46.6544),
               (-23.5858, -46.6370), (-23.5350, -46.6200)]
    # Replace the third illustrative center with a valid coordinate.
    centers[2] = (-23.5858, -46.6370)
    counts = [900, 700, 600, 450]
    chunks = []
    for (lat, lon), n in zip(centers, counts):
        chunks.append(pd.DataFrame({
            "latitude": rng.normal(lat, 0.012, n),
            "longitude": rng.normal(lon, 0.014, n)
        }))
    # Sparse fringe/noise points.
    chunks.append(pd.DataFrame({
        "latitude": rng.uniform(-23.66, -23.49, 180),
        "longitude": rng.uniform(-46.72, -46.56, 180)
    }))
    df = pd.concat(chunks, ignore_index=True)
    df["source"] = "Synthetic demonstration data"
    return df


def choose_store_locations(df, labels, n_stores=4):
    """Place illustrative stores at the largest DBSCAN cluster centroids."""
    valid = df.assign(cluster=labels)
    counts = valid[valid.cluster >= 0].cluster.value_counts()
    if len(counts) == 0:
        # Fallback: use quantile-based centers.
        return df[["latitude", "longitude"]].quantile([0.2, 0.4, 0.6, 0.8]).to_numpy()
    stores = []
    for cluster_id in counts.index[:n_stores]:
        part = valid[valid.cluster == cluster_id]
        stores.append([part.latitude.mean(), part.longitude.mean()])
    # If fewer than requested clusters, add quantile centers.
    quantiles = df[["latitude", "longitude"]].quantile([0.25, 0.5, 0.75]).to_numpy()
    for q in quantiles:
        if len(stores) >= n_stores:
            break
        stores.append(q.tolist())
    return np.asarray(stores[:n_stores])


def run_analysis(df, output_dir, eps_km=0.45, min_samples=12, n_components=4,
                 service_radius_km=2.0):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    coords_deg = df[["latitude", "longitude"]].to_numpy()
    coords_rad = np.radians(coords_deg)

    # DBSCAN with Haversine metric: eps must be expressed in radians.
    db = DBSCAN(eps=eps_km / EARTH_RADIUS_KM, min_samples=min_samples,
                metric="haversine", algorithm="ball_tree")
    db_labels = db.fit_predict(coords_rad)
    df = df.copy()
    df["dbscan_cluster"] = db_labels
    df["is_noise"] = db_labels == -1

    # GMM is fitted on standardized latitude/longitude for soft cluster membership.
    scaler = StandardScaler()
    coords_scaled = scaler.fit_transform(coords_deg)
    gmm = GaussianMixture(n_components=min(n_components, max(1, len(df)//10)),
                          covariance_type="full", random_state=RANDOM_STATE,
                          n_init=3)
    gmm.fit(coords_scaled)
    probabilities = gmm.predict_proba(coords_scaled)
    df["gmm_cluster"] = probabilities.argmax(axis=1)
    df["gmm_probability"] = probabilities.max(axis=1)

    stores = choose_store_locations(df, db_labels, n_stores=4)
    store_cols = [f"store_{i+1}_distance_km" for i in range(len(stores))]
    # Vectorized haversine distances from each order point to each store.
    distances = []
    for lat, lon in stores:
        store_rad = np.radians([lat, lon])
        dlat = coords_rad[:, 0] - store_rad[0]
        dlon = coords_rad[:, 1] - store_rad[1]
        a = np.sin(dlat/2)**2 + np.cos(coords_rad[:,0])*np.cos(store_rad[0])*np.sin(dlon/2)**2
        distances.append(2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a,0,1))))
    dist = np.column_stack(distances)
    for i, col in enumerate(store_cols):
        df[col] = dist[:, i]
    df["nearest_store"] = np.argmin(dist, axis=1) + 1
    df["stores_covering_point"] = (dist <= service_radius_km).sum(axis=1)
    df["overlap_flag"] = df["stores_covering_point"] >= 2
    df["outside_all_store_coverage"] = df["stores_covering_point"] == 0

    # Summary metrics.
    non_noise = db_labels >= 0
    n_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    sil = None
    if n_clusters >= 2 and non_noise.sum() > n_clusters:
        try:
            sample_idx = np.flatnonzero(non_noise)
            if len(sample_idx) > 2000:
                sample_idx = np.random.default_rng(RANDOM_STATE).choice(sample_idx, 2000, replace=False)
            sil = silhouette_score(coords_rad[sample_idx], db_labels[sample_idx],
                                   metric="haversine")
        except Exception:
            sil = None

    summary = {
        "number_of_points": int(len(df)),
        "dbscan_clusters_excluding_noise": int(n_clusters),
        "noise_points": int((db_labels == -1).sum()),
        "noise_percentage": round(float((db_labels == -1).mean() * 100), 2),
        "gmm_components": int(gmm.n_components),
        "mean_max_gmm_probability": round(float(df.gmm_probability.mean()), 4),
        "points_in_multiple_store_coverage": int(df.overlap_flag.sum()),
        "points_outside_all_store_coverage": int(df.outside_all_store_coverage.sum()),
        "service_radius_km": float(service_radius_km),
        "dbscan_silhouette_haversine": None if sil is None else round(float(sil), 4),
        "data_source": str(df.source.iloc[0]) if "source" in df else "Unknown"
    }
    pd.DataFrame([summary]).to_csv(output_dir / "summary_metrics.csv", index=False)
    df.to_csv(output_dir / "clustered_locations.csv", index=False)
    pd.DataFrame(stores, columns=["latitude", "longitude"]).assign(
        store_id=lambda x: ["Store " + str(i+1) for i in range(len(x))]
    ).to_csv(output_dir / "illustrative_store_locations.csv", index=False)

    # Static diagnostic plot.
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sc1 = axes[0].scatter(df.longitude, df.latitude, c=df.dbscan_cluster,
                          s=7, cmap="tab20", alpha=0.7)
    axes[0].set_title("DBSCAN geographic clusters (-1 = noise)")
    axes[0].set_xlabel("Longitude"); axes[0].set_ylabel("Latitude")
    axes[1].scatter(df.longitude, df.latitude, c=df.gmm_cluster,
                    s=7, cmap="tab20", alpha=0.7)
    axes[1].set_title("GMM soft-cluster assignments")
    axes[1].set_xlabel("Longitude"); axes[1].set_ylabel("Latitude")
    fig.tight_layout()
    fig.savefig(output_dir / "cluster_comparison.png", dpi=180)
    plt.close(fig)

    # Interactive Folium map.
    try:
        import folium
        from folium.plugins import HeatMap
        center = [float(df.latitude.mean()), float(df.longitude.mean())]
        fmap = folium.Map(
    location=center,
    zoom_start=12,
    control_scale=True,
    tiles="CartoDB positron"
)
        heat = df[["latitude", "longitude"]].values.tolist()
        HeatMap(heat, radius=10, blur=14, name="Demand density heatmap").add_to(fmap)
        colors = ["red", "blue", "green", "purple", "orange", "darkred",
                  "cadetblue", "darkgreen", "pink", "gray"]
        sample = df.sample(min(2500, len(df)), random_state=RANDOM_STATE)
        for _, row in sample.iterrows():
            color = "black" if row.dbscan_cluster == -1 else colors[int(row.dbscan_cluster) % len(colors)]
            folium.CircleMarker(
                [row.latitude, row.longitude], radius=3, color=color,
                fill=True, fill_opacity=0.65,
                popup=f"DBSCAN cluster: {row.dbscan_cluster}<br>"
                      f"GMM cluster: {row.gmm_cluster}<br>"
                      f"GMM confidence: {row.gmm_probability:.2f}<br>"
                      f"Stores covering point: {row.stores_covering_point}"
            ).add_to(fmap)
        for i, (lat, lon) in enumerate(stores):
            folium.Marker([lat, lon], tooltip=f"Illustrative Store {i+1}",
                          icon=folium.Icon(color="darkblue", icon="shopping-cart",
                                           prefix="fa")).add_to(fmap)
            folium.Circle([lat, lon], radius=service_radius_km*1000,
                          color="blue", fill=False, weight=1,
                          tooltip=f"Illustrative {service_radius_km} km coverage").add_to(fmap)
        folium.LayerControl().add_to(fmap)
        fmap.save(str(output_dir / "hotspot_store_analysis_map.html"))
    except ImportError:
        print("Folium not installed; interactive map skipped.")

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="Path to Olist geolocation CSV")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--eps-km", type=float, default=0.45)
    parser.add_argument("--min-samples", type=int, default=12)
    parser.add_argument("--gmm-components", type=int, default=4)
    parser.add_argument("--service-radius-km", type=float, default=2.0)
    args = parser.parse_args()
    df = load_locations(args.data)
    summary = run_analysis(df, args.output, args.eps_km, args.min_samples,
                           args.gmm_components, args.service_radius_km)
    print("\nPROJECT RESULTS")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"\nOutputs saved in: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
