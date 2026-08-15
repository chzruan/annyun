"""annyun: halo-model galaxy clustering, velocity moments, and streaming."""

__version__ = "0.2.0"

from .halo_model import HaloModel
from .hod import HOD, ZhengHOD
from .profiles import Profile, NFWProfile
from .result import ClusteringResult, MassResolutionSensitivity
from .velocity import (
    CallableGalaxyVelocityDispersions,
    CallableHaloPairMoments,
    CentralVelocityMoments,
    GaussianVelocityBias,
    GalaxyVelocityDispersionProvider,
    GalaxyVelocityDispersions,
    GalaxyVelocityMomentsResult,
    HaloPairMomentProvider,
    HaloPairMoments,
    LOSVelocityMoments,
    OrderedPairVelocityMoments,
    PairwiseVelocityMoments,
    RawVelocityMoments,
    TabulatedGalaxyVelocityDispersions,
    TabulatedHaloPairMoments,
    combine_moment_densities,
    central_to_raw_moments,
    project_los_moments,
    raw_to_central_moments,
)
from .velocity_pdf import (
    NIGParameters,
    gaussian_pdf,
    nig_parameters_from_los,
    nig_parameters_from_moments,
    nig_pdf,
)
from .streaming import (
    GalaxyStreamingModel,
    StreamingCorrelationResult,
    StreamingTruncationSensitivity,
)
from .binned import (
    BinnedClusteringResult,
    BinnedCoverage,
    BinnedErrorBudget,
    BinnedHODWeights,
    BinnedHaloInputs,
    BinnedHaloModel,
    BinnedHaloPairTables,
    CellStatus,
    CoarseningSensitivity,
    CumulativeMassFunction,
    LiuluGalaxyIngredients,
    MassBinning,
    PerBinVelocityDispersions,
    TabulatedCumulativeMassFunction,
)
from .haloemu_bundle import (
    HaloemuCumulativeMassFunction,
    build_binned_inputs_from_haloemu,
)
from .populate import populate_hod
from ._consistency import annyun_ingredients_from_halocat
from .cosmology import validate_flat_lcdm
from . import cosmology, concentration, kernels, ft, grids

__all__ = [
    "HaloModel",
    "HOD",
    "ZhengHOD",
    "Profile",
    "NFWProfile",
    "ClusteringResult",
    "MassResolutionSensitivity",
    "CallableGalaxyVelocityDispersions",
    "CallableHaloPairMoments",
    "CentralVelocityMoments",
    "GaussianVelocityBias",
    "GalaxyVelocityDispersionProvider",
    "GalaxyVelocityDispersions",
    "GalaxyVelocityMomentsResult",
    "HaloPairMomentProvider",
    "HaloPairMoments",
    "LOSVelocityMoments",
    "OrderedPairVelocityMoments",
    "PairwiseVelocityMoments",
    "RawVelocityMoments",
    "TabulatedGalaxyVelocityDispersions",
    "TabulatedHaloPairMoments",
    "combine_moment_densities",
    "central_to_raw_moments",
    "project_los_moments",
    "raw_to_central_moments",
    "NIGParameters",
    "gaussian_pdf",
    "nig_parameters_from_los",
    "nig_parameters_from_moments",
    "nig_pdf",
    "GalaxyStreamingModel",
    "StreamingCorrelationResult",
    "StreamingTruncationSensitivity",
    "BinnedClusteringResult",
    "BinnedCoverage",
    "BinnedErrorBudget",
    "BinnedHODWeights",
    "BinnedHaloInputs",
    "BinnedHaloModel",
    "BinnedHaloPairTables",
    "CellStatus",
    "CoarseningSensitivity",
    "CumulativeMassFunction",
    "LiuluGalaxyIngredients",
    "MassBinning",
    "PerBinVelocityDispersions",
    "TabulatedCumulativeMassFunction",
    "HaloemuCumulativeMassFunction",
    "build_binned_inputs_from_haloemu",
    "populate_hod",
    "annyun_ingredients_from_halocat",
    "cosmology",
    "concentration",
    "kernels",
    "ft",
    "grids",
    "validate_flat_lcdm",
]
