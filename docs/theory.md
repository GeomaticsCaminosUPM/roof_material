# Theory & formulas

## Gram-Schmidt spectral sharpening

Implemented in `gram_schmidt.gram_schmidt_spectral_sharpening`. The goal is
to inject the orthophoto's spatial detail into the Sentinel-2 bands while
preserving Sentinel-2's spectral information -- not simple band
concatenation.

**1. Synthetic panchromatic band.** A low-resolution panchromatic band
\(P_{lo}\) is synthesized as the band-weighted mean of the (grid-resampled)
Sentinel-2 stack \(\mathbf{B} = (B_1, \dots, B_{11})\):

$$
P_{lo} = \frac{1}{n}\sum_{i=1}^{n} B_i
$$

**2. Radiometric matching.** The orthophoto's chosen high-resolution band
\(H\) (red/green/blue/luminance, red by default) is linearly matched to
\(P_{lo}\)'s value range, so the substitution in step 5 doesn't introduce a
radiometric jump:

$$
H' = \frac{H - \mu_H}{\sigma_H}\,\sigma_{P_{lo}} + \mu_{P_{lo}}
$$

**3. Forward Gram-Schmidt orthogonalization.** Treating \((P_{lo}, B_1,
\dots, B_n)\) as the input vector set, the classic Gram-Schmidt process
produces an orthogonal basis \((G_0, G_1, \dots, G_n)\) where \(G_0\) is
(proportional to) \(P_{lo}\) itself and each subsequent component is the
residual of a band after removing its projection onto all earlier
components:

$$
G_0 = P_{lo}, \qquad
G_k = B_k - \sum_{j=0}^{k-1} \frac{\langle B_k, G_j\rangle}{\langle G_j, G_j\rangle}\, G_j
$$

**4. Component substitution.** \(G_0\) (the pan-like component, carrying
only coarse spatial detail) is replaced by the radiometrically matched
high-resolution band \(H'\):

$$
G_0' = H'
$$

**5. Inverse transform.** Applying the inverse of the same orthogonal
transform to \((G_0', G_1, \dots, G_n)\) reconstructs a band stack
\(\mathbf{B}' = (B_1', \dots, B_n')\) at the orthophoto's fine resolution.
Because \(G_0\) carried the *shared low-frequency* structure across bands
and has been replaced by a fine-resolution version, every reconstructed
band \(B_i'\) inherits the finer spatial detail while its relative spectral
relationship to the other bands (encoded in \(G_1, \dots, G_n\)) is
preserved.

**6. NoData restoration.** Any pixel invalid in either the orthophoto or
Sentinel-2 in the fused stack is restored to NoData -- values used
internally to keep the linear algebra well-defined at masked pixels are
never allowed to leak into the classification.

```{admonition} What actually changed resolution, and what didn't
:class: note

The spatial *detail* in the output comes from the orthophoto (via
\(H'\) substituted for \(G_0\)). Sentinel-2 was never spatially
interpolated in a way that creates new spatial information -- its
bands were resampled onto a finer *grid*, but the residual components
\(G_1, \dots, G_n\) that encode spectral relationships came from the
original Sentinel-2 pixels, at Sentinel-2's real resolution.
```
### Fusion quality metrics

Computed in `quality.py`, before/after fusion, per band \(i\), where
\(x\) is the original (degraded-to-Sentinel-resolution) value and \(y\) is
the fused value at matching pixels:

- **Correlation**: Pearson correlation coefficient \(r_i\) between \(x\) and \(y\).
- **Mean / stddev difference**: \(\bar y - \bar x\), \(\sigma_y - \sigma_x\).
- **RMSE**: \(\sqrt{\frac{1}{N}\sum (y - x)^2}\).
- **Mean spectral angle** (radians), per pixel across the \(n\)-band vectors \(\mathbf{x}, \mathbf{y}\), averaged:

$$
\theta = \arccos\left(\frac{\mathbf{x}\cdot\mathbf{y}}{\|\mathbf{x}\|\,\|\mathbf{y}\|}\right)
$$

- **Percent valid pixels**: fraction of the AOI actually covered by both
  inputs (not NoData in either).

## K-means classification

`clustering.fit_kmeans` minimizes the standard K-means objective (within-
cluster sum of squared distances) over the standardized 11-band pixel
vectors \(\mathbf{x}_p\) restricted to the building mask, for \(k\) cluster
centroids \(\boldsymbol\mu_1, \dots, \boldsymbol\mu_k\):

$$
\underset{\boldsymbol\mu_1,\dots,\boldsymbol\mu_k}{\arg\min}
\sum_{c=1}^{k} \sum_{\mathbf{x}_p \in C_c} \lVert \mathbf{x}_p - \boldsymbol\mu_c \rVert^2
$$

fit via Lloyd's algorithm (`n_init` random restarts, `maximum_iterations`
cap), or `MiniBatchKMeans` above `maximum_training_pixels`. Everything is
seeded (`random_seed`) for reproducibility.

### Auto-selecting the cluster count

When `final_cluster_count` is `None`, `select_optimal_cluster_count` picks
the candidate count \(k \in \text{diagnostic\_cluster\_counts}\) (default
\(\{3,4,5\}\)) with the highest mean silhouette score. For a point
\(\mathbf{x}_p\) in cluster \(C_c\), with \(a(p)\) the mean distance to
other points in \(C_c\) and \(b(p)\) the mean distance to points in the
nearest other cluster:

$$
s(p) = \frac{b(p) - a(p)}{\max(a(p), b(p))}, \qquad
\bar s(k) = \frac{1}{N}\sum_p s(p)
$$

$$
k^* = \underset{k}{\arg\max}\ \bar s(k)
$$

computed on a sample when the pixel count is large, for tractability.

## Cluster ↔ material correspondence (Hungarian algorithm)

`cluster_mapping.py`'s reference-based mechanism builds a contingency table
\(T\) where \(T_{c,m}\) is the count of reference-building pixels whose
majority cluster is \(c\) and whose known material label is \(m\). Finding
the best one-to-one cluster→material assignment that maximizes total
agreement is a linear assignment problem, solved exactly by the Hungarian
algorithm (`scipy.optimize.linear_sum_assignment`) on the cost matrix
\(-T\) (negated, since the solver minimizes cost but agreement should be
maximized):

$$
\sigma^* = \underset{\sigma \in S_k}{\arg\max} \sum_{c=1}^{k} T_{c,\, \sigma(c)}
$$

where \(\sigma\) ranges over all bijections (permutations) from clusters to
materials, \(S_k\) the symmetric group on \(k\) elements. Agreement
percentage is then

$$
\text{agreement} = \frac{\sum_c T_{c,\sigma^*(c)}}{\sum_{c,m} T_{c,m}} \times 100\%
$$

reported alongside the contingency matrix itself, so an ambiguous
correspondence (low agreement, or near-tied off-diagonal counts) is visible
rather than hidden behind a single number.

## Zonal (per-building) statistics

`zonal_assignment.compute_building_statistics`, for each building \(b\)
with valid classified pixel set \(P_b\) (pixels inside the footprint, valid
in every input, cluster-classified):

$$
\text{majority\_cluster}(b) = \underset{c}{\arg\max}\ \bigl|\{p \in P_b : \text{cluster}(p) = c\}\bigr|
$$

$$
\text{majority\_fraction}(b) = \frac{\bigl|\{p \in P_b : \text{cluster}(p) = \text{majority\_cluster}(b)\}\bigr|}{|P_b|}
$$

Per-pixel distance to every centroid uses ordinary Euclidean distance in
the (standardized) 11-band space:

$$
d(\mathbf{x}_p, \boldsymbol\mu_c) = \lVert \mathbf{x}_p - \boldsymbol\mu_c \rVert_2
$$

with `roof_cluster_distance_mean` the mean distance of \(b\)'s pixels to their
assigned centroid, and `roof_cluster_distance_margin` the mean gap between each
pixel's nearest and second-nearest centroid distance -- a rough measure of
how cleanly separated the building's pixels are from an alternate cluster.

```{admonition} roof_majority_fraction is not a probability
:class: warning

K-means produces hard cluster assignments, not calibrated posterior
probabilities. `roof_majority_fraction` measures *spatial dominance* of the
majority class within a footprint -- how much of the roof agrees with
the winning cluster -- not confidence in a statistical sense. When it
falls below `minimum_majority_fraction` (default 0.5), the building
keeps its majority class but is flagged `low_dominance`/`mixed_roof`
rather than hiding the uncertainty.
```
