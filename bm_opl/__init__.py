"""BM-OPL: Bregman-Martingale Ontology-Projected Learning for System One Clinical Perception."""

from bm_opl.ontology.polytope import SWDOPolytope, build_swdo_polytope
from bm_opl.ontology.projection import SWDOBregmanProjector, bregman_divergence_phi_eta
from bm_opl.ontology.schema import SWDOOntology, load_ontology
from bm_opl.training.bmopl_loss import (
    decompose_choice_stopping_martingale,
    local_bregman_pu_loss,
    martingale_self_calibration_loss,
    ordinal_rps_bregman_loss,
)

__version__ = "0.1.0"
__all__ = [
    "SWDOOntology",
    "load_ontology",
    "SWDOPolytope",
    "build_swdo_polytope",
    "SWDOBregmanProjector",
    "bregman_divergence_phi_eta",
    "decompose_choice_stopping_martingale",
    "martingale_self_calibration_loss",
    "local_bregman_pu_loss",
    "ordinal_rps_bregman_loss",
]
