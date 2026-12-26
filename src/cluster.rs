//! Clustering by Euclidean distance, density or spectral embedding.
mod affinity;
pub use affinity::{AffinityClusters, AffinityPropagation, Preference};
mod agglomerative;
pub use agglomerative::{
    AgglomerativeClustering, AgglomerativeClusters, Dendrogram, FeatureAgglomeration,
    FeatureGroups, Linkage, TreeCut,
};
mod birch;
pub use birch::{Birch, BirchClusters};
mod bisect;
pub use bisect::{BisectingClusters, BisectingKMeans, BisectingNode, BisectingStrategy};
mod centroid;
#[doc(hidden)]
pub use centroid::DenseKMeansPrediction;
pub use centroid::{CentroidInit, Clusters, DenseKMeansInput, KMeans};
mod cut;
pub use crate::manifold::SpectralAffinity;
pub use cut::{AssignLabels, SpectralClustering, SpectralClusters};
mod density;
pub use density::{DBSCAN, DensityClusters, DensityPartition};
mod distance;
pub use distance::DistanceMetric;
pub(crate) use distance::{Distances, nearest_rows};
mod hdbscan;
pub use hdbscan::{ClusterCenters, ClusterSelection, HDBSCAN, HdbscanClusters};
mod mean_shift;
pub use mean_shift::{MeanShift, MeanShiftClusters, estimate_bandwidth, get_bin_seeds};
mod mini_batch;
pub use mini_batch::{MiniBatchClusters, MiniBatchKMeans};
mod optics;
pub use optics::{OPTICS, OpticsClusters, OpticsGraph, OpticsMethod, XiClusters};
mod spectral;
pub use spectral::{
    BiclusterNormalization, BiclusterOptions, Biclusters, SpectralBiclustering,
    SpectralCoclustering,
};

#[cfg(feature = "full")]
pub use ferrolearn_cluster as backend;
