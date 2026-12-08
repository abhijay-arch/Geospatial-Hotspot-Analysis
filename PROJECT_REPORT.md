# PROJECT REPORT
## Density-Based Geospatial Hotspot & Store Cannibalization Analysis

**Course:** Machine Learning Foundations  
**Project:** 10 – Unsupervised Learning, Segmentation & Pattern Discovery  
**Industry context:** Quick-Commerce & Retail Expansion

### Abstract
This project applies density-based and probabilistic clustering to geographic
coordinates. DBSCAN discovers naturally dense geographic regions and identifies
sparse fringe points as noise. A Gaussian Mixture Model (GMM), estimated through
Expectation-Maximization (EM), provides probabilistic membership in geographic
zones. Illustrative store locations and service-radius circles are then used to
identify overlapping coverage areas and locations outside all service areas.

### 1. Introduction
Quick-commerce businesses need to understand where delivery demand is concentrated
and whether nearby dark stores serve overlapping areas. Clustering can reveal
geographic patterns without requiring predefined labels.

### 2. Objectives
1. Identify dense geographic hotspots.
2. Separate sparse/noise locations from dense zones.
3. Compare DBSCAN hard assignments with GMM probabilistic assignments.
4. Estimate coverage by illustrative store service radii.
5. Flag possible coverage overlap and uncovered fringe regions.

### 3. Dataset
The course handbook recommends the Olist geolocation dataset
(`olist_geolocation_dataset.csv`) from Kaggle. It contains latitude/longitude
coordinates associated with postal-code locations. These are not individual
order-level GPS coordinates. The project therefore treats them as geographic
demand proxies. If the dataset is unavailable, the code creates reproducible
synthetic demonstration points.

**Limitation:** The source dataset does not provide actual dark-store locations.
The program creates illustrative store coordinates from the largest DBSCAN
clusters. Thus, the cannibalization analysis demonstrates a method and must not
be interpreted as measured business cannibalization.

### 4. Methodology
**Step 1 – Data preparation:** Load latitude and longitude, remove missing and
invalid coordinates, deduplicate repeated coordinate pairs, and sample a
manageable number of points.

**Step 2 – DBSCAN:** Convert coordinates to radians and use the Haversine metric.
The epsilon radius is converted from kilometres to radians by dividing by the
Earth's mean radius. DBSCAN labels dense groups and marks noise as `-1`.

**Step 3 – GMM:** Standardize the coordinate features and fit a Gaussian Mixture
Model. The model returns a probability for each component. The largest
probability is used for a displayed component label, while the probability itself
retains uncertainty.

**Step 4 – Store coverage:** Generate illustrative store locations from the
largest DBSCAN cluster centroids. Calculate Haversine distance from every point
to each store. Count how many store service-radius circles cover each point.

**Step 5 – Evaluation and visualization:** Export summary metrics, a cluster
comparison plot, a CSV of point-level results, and an interactive Folium map.

### 5. Algorithms
**DBSCAN:** Uses `eps` (neighbourhood radius) and `min_samples` (minimum number
of neighbours) to identify dense regions. It does not require the number of
clusters in advance and can identify noise.

**GMM:** Models the data as a weighted combination of Gaussian distributions.
Unlike hard clustering, it provides membership probabilities for each component.

**EM:** Alternates between an expectation step (estimate component membership
responsibilities) and a maximization step (update model parameters) until
convergence.

**Haversine distance:** Calculates great-circle distance between two points on
a sphere, making it suitable for latitude/longitude coordinates.

### 6. Evaluation metrics and outputs
The code reports:
- Number of DBSCAN clusters (excluding noise)
- Number and percentage of noise points
- Mean maximum GMM membership probability
- Number of points covered by two or more illustrative stores
- Number of points outside all illustrative service radii
- Haversine silhouette score when it can be computed

The generated files are saved in the `outputs/` directory. Insert the actual
values from `summary_metrics.csv` and include `cluster_comparison.png` and the
interactive map in the final submitted report.

### 7. Expected observations
Dense clusters should appear as concentrated geographic regions. Noise points
should appear around sparse fringes or isolated locations. GMM may assign
boundary points partial membership across multiple components. Overlap flags
indicate geographic service-area overlap, while uncovered points indicate
locations outside all chosen service radii. Actual findings depend on the data
and parameter settings.

### 8. Business interpretation
A retailer could investigate whether overlapping store coverage is causing
duplicate operating costs or competing delivery catchments. Uncovered regions
could be assessed as potential expansion opportunities. These are screening
signals only: order volume, delivery time, road networks, capacity, costs, and
real store coordinates are required before making decisions.

### 9. Limitations and future scope
- Postal-code coordinates are only proxies for actual customer orders.
- Illustrative store locations are not real stores.
- Straight-line distance does not represent road travel time.
- Equal service radii simplify real delivery boundaries.
- Future work should use actual order GPS points, actual store coordinates,
  order counts, road-network travel times, delivery capacity, and time-based
  demand patterns.

### 10. Conclusion
The project demonstrates two complementary unsupervised learning approaches:
DBSCAN for density-based hotspot discovery and GMM for probabilistic geographic
zone membership. A distance-based coverage analysis then illustrates how
overlapping and uncovered service regions can be flagged. The approach is a
useful exploratory prototype, with business conclusions dependent on better
real-world order and store-location data.

### References
1. Machine Learning Foundations – Industry-Oriented Capstone Project Ideas &
   Public Dataset Directory, Project 10, pages 3 and 6.
2. Brazilian E-Commerce Public Dataset by Olist, Kaggle (geolocation dataset).
3. Scikit-learn documentation: DBSCAN and GaussianMixture.
4. Folium documentation for interactive geographic maps.
