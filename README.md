# Density-Based Geospatial Hotspot & Store Cannibalization Analysis

**Machine Learning Foundations – Project 10 (Unit 4)**

## 1. Problem statement
Analyze urban geographic demand points to discover natural high-density zones,
identify sparse/noise locations, and examine overlapping dark-store service areas.

## 2. Algorithms
- **DBSCAN:** density-based clustering using the Haversine distance metric.
- **Gaussian Mixture Model (GMM):** probabilistic/soft clustering; each point gets
  a probability distribution over geographic components.
- **Expectation-Maximization (EM):** iterative procedure used to estimate GMM
  parameters.
- **Haversine distance:** measures great-circle distance between latitude/longitude
  coordinates.

## 3. Dataset and important limitation
The course guide (pages 3 and 6) recommends Kaggle's Olist geolocation dataset
(`olist_geolocation_dataset.csv`) and mentions 1M+ latitude/longitude coordinates.
The geolocation file represents postal-code geographic coordinates; it does not
contain individual order GPS events or actual dark-store locations. Therefore:
- Real-data mode uses postal-code coordinates as a **demand-location proxy**.
- Store locations are generated illustratively from the largest detected clusters.
- The coverage/cannibalization results are a **demonstration**, not verified
  commercial store performance.

For a real business study, use actual order-level delivery coordinates and actual
dark-store coordinates, with timestamp/order volume fields where available.

## 4. Setup
Python 3.9+ recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

This runs a synthetic demonstration dataset, so the project can be tested immediately.

## 5. Run with Olist
1. Download `olist_geolocation_dataset.csv` from the Brazilian E-Commerce Public
   Dataset by Olist on Kaggle.
2. Put it in the project's `data/` folder.
3. Run:

```bash
python main.py --data data/olist_geolocation_dataset.csv
```

## 6. Outputs
- `outputs/clustered_locations.csv` – DBSCAN labels, GMM labels/probabilities,
  distances to stores, overlap and coverage flags.
- `outputs/summary_metrics.csv` – project metrics.
- `outputs/illustrative_store_locations.csv` – generated store coordinates.
- `outputs/cluster_comparison.png` – DBSCAN vs GMM plot.
- `outputs/hotspot_store_analysis_map.html` – interactive heatmap, clusters,
  illustrative stores and service-radius circles.

Open the HTML map in Chrome/Edge.

## 7. Main parameters
- `--eps-km 0.45`: DBSCAN neighborhood radius in kilometres.
- `--min-samples 12`: minimum points needed to form a dense region.
- `--gmm-components 4`: number of probabilistic geographic components.
- `--service-radius-km 2.0`: illustrative store service radius.

Example:
```bash
python main.py --eps-km 0.6 --min-samples 15 --gmm-components 5 --service-radius-km 2.5
```

## 8. Interpretation
- DBSCAN cluster `-1` means noise/fringe point, not automatically a bad location.
- A high-density DBSCAN cluster indicates a geographic concentration.
- GMM probability near 1 means stronger membership in its most likely component;
  lower maximum probability can indicate a boundary/overlap region.
- `stores_covering_point >= 2` marks overlapping service coverage, used here as a
  proxy for potential cannibalization.
- `stores_covering_point == 0` marks locations outside every illustrative service
  radius.

## 9. Suggested conclusion format
Discuss the number of DBSCAN clusters, noise percentage, GMM membership confidence,
overlap count, and uncovered count from `summary_metrics.csv`. Recommend moving or
adding stores only after validating the findings with actual store and order data.

## 10. Viva questions
1. What is unsupervised learning?
2. Why is DBSCAN called a density-based algorithm?
3. What do `eps` and `min_samples` mean?
4. Why is Haversine distance more appropriate than ordinary Euclidean distance
   for raw latitude/longitude?
5. What is a noise point in DBSCAN?
6. What is the difference between hard clustering and soft clustering?
7. What is a Gaussian Mixture Model?
8. What is the Expectation-Maximization algorithm?
9. What does a GMM membership probability represent?
10. What is store cannibalization?
11. How does overlapping service coverage suggest possible cannibalization?
12. Why must generated store locations be treated as assumptions?
13. What is the purpose of a heatmap?
14. How can `eps` affect the number of DBSCAN clusters?
15. What further data is needed for a real retail expansion decision?
