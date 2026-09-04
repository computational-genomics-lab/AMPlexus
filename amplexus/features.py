"""
amplexus.features
=================
Interpretable descriptor extraction for the PhysioExpert and TopoExpert branches.

These descriptors are computed directly from a peptide's primary sequence and do
not require any large pretrained model, which makes them fast, transparent, and
well suited as a complementary signal to the learned embeddings used elsewhere in
AMPlexus.

The physicochemical block draws on properties that wet-lab studies repeatedly tie
to antimicrobial behaviour (net positive charge, amphipathicity, hydrophobic
moment) while the topological block supplies cheap structural proxies that stand
in for the ColabFold-derived geometry used by the heavier TopoExpert variant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import peptides

# Canonical residues, fixed ordering so the composition vector is reproducible.
_RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
_RES_INDEX = {aa: i for i, aa in enumerate(_RESIDUES)}

# Kyte-Doolittle hydropathy, used for the windowed hydrophobic-moment proxy.
_KD = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4,
    "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5,
    "P": -1.6, "Q": -3.5, "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2,
    "W": -0.9, "Y": -1.3,
}

# Chou-Fasman alpha-helix propensity (Pa), the backbone of the TopoExpert proxy.
_HELIX_PROP = {
    "A": 1.42, "C": 0.70, "D": 1.01, "E": 1.51, "F": 1.13, "G": 0.57,
    "H": 1.00, "I": 1.08, "K": 1.16, "L": 1.21, "M": 1.45, "N": 0.67,
    "P": 0.57, "Q": 1.11, "R": 0.98, "S": 0.77, "T": 0.83, "V": 1.06,
    "W": 1.08, "Y": 0.69,
}

# Number of features each block emits. Exposed so model code can stay in sync.
PHYSIO_DIM = 33
TOPO_DIM = 8


def sanitize(seq: str) -> str:
    """Upper-case a sequence and strip anything outside the canonical alphabet."""
    return "".join(ch for ch in seq.upper() if ch in _RES_INDEX)


def _amino_acid_fractions(seq: str) -> np.ndarray:
    counts = np.zeros(len(_RESIDUES), dtype=np.float32)
    for ch in seq:
        counts[_RES_INDEX[ch]] += 1.0
    total = max(len(seq), 1)
    return counts / total


def _periodic_moment(seq: str, period_deg: float) -> float:
    """
    Generic helical-wheel moment: project Kyte-Doolittle values onto a circle that
    advances by ``period_deg`` per residue and take the resultant vector length.
    period_deg=100 recovers the classic alpha-helix hydrophobic moment; we also
    sample a beta-strand-like period for a second, orthogonal amphipathy cue.
    """
    if not seq:
        return 0.0
    rad = math.radians(period_deg)
    cos_sum = sum(_KD[ch] * math.cos(rad * i) for i, ch in enumerate(seq))
    sin_sum = sum(_KD[ch] * math.sin(rad * i) for i, ch in enumerate(seq))
    return math.hypot(cos_sum, sin_sum) / len(seq)


@dataclass
class DescriptorBundle:
    """Container holding the two interpretable feature blocks for one peptide."""

    physio: np.ndarray = field(default_factory=lambda: np.zeros(PHYSIO_DIM, np.float32))
    topo: np.ndarray = field(default_factory=lambda: np.zeros(TOPO_DIM, np.float32))


class DescriptorEngine:
    """
    Stateless-ish engine that turns a raw sequence into the PhysioExpert and
    TopoExpert input vectors. Kept as a class (rather than loose functions) so a
    future caller can cache the peptides.Peptide object or swap the helix model
    without changing the public surface.
    """

    def __init__(self, charge_ph: float = 7.4) -> None:
        self.charge_ph = charge_ph

    # -- physicochemical block -------------------------------------------------
    def _physio_vector(self, seq: str) -> np.ndarray:
        pep = peptides.Peptide(seq)
        frac = _amino_acid_fractions(seq)

        cationic = frac[_RES_INDEX["K"]] + frac[_RES_INDEX["R"]] + frac[_RES_INDEX["H"]]
        anionic = frac[_RES_INDEX["D"]] + frac[_RES_INDEX["E"]]
        aromatic = frac[_RES_INDEX["F"]] + frac[_RES_INDEX["W"]] + frac[_RES_INDEX["Y"]]

        scalar_block = np.array(
            [
                len(seq) / 50.0,                       # length, softly normalised
                pep.charge(pH=self.charge_ph) / 10.0,  # net charge
                pep.isoelectric_point() / 14.0,        # pI
                pep.hydrophobicity(scale="KyteDoolittle"),
                pep.instability_index() / 100.0,
                pep.aliphatic_index() / 100.0,
                pep.boman() / 5.0,                     # protein-binding potential
                self._mean_helix(seq),
                _periodic_moment(seq, 100.0),          # alpha amphipathy
                _periodic_moment(seq, 120.0),          # beta-ish amphipathy
                cationic,
                anionic,
                aromatic,
            ],
            dtype=np.float32,
        )
        # 13 scalars + 20 composition entries = 33 (PHYSIO_DIM)
        return np.concatenate([scalar_block, frac]).astype(np.float32)

    # -- topological / structural proxy block ----------------------------------
    def _mean_helix(self, seq: str) -> float:
        if not seq:
            return 0.0
        return float(np.mean([_HELIX_PROP[ch] for ch in seq]))

    def _topo_vector(self, seq: str) -> np.ndarray:
        if not seq:
            return np.zeros(TOPO_DIM, np.float32)
        helix = np.array([_HELIX_PROP[ch] for ch in seq], dtype=np.float32)
        kd = np.array([_KD[ch] for ch in seq], dtype=np.float32)

        # Longest run of residues with above-average helix propensity: a crude
        # stand-in for "is there one dominant helical segment".
        above = helix > 1.0
        longest_run, run = 0, 0
        for flag in above:
            run = run + 1 if flag else 0
            longest_run = max(longest_run, run)

        return np.array(
            [
                helix.mean(),
                helix.std(),
                above.mean(),                     # helical fraction
                longest_run / max(len(seq), 1),   # relative helix-segment length
                kd.mean(),
                kd.std(),
                float(np.mean(np.abs(np.diff(kd)))) if len(seq) > 1 else 0.0,  # roughness
                _periodic_moment(seq, 100.0),     # repeated here as a topo cue
            ],
            dtype=np.float32,
        )

    # -- public API ------------------------------------------------------------
    def encode(self, sequence: str) -> DescriptorBundle:
        seq = sanitize(sequence)
        if not seq:
            return DescriptorBundle()
        return DescriptorBundle(physio=self._physio_vector(seq), topo=self._topo_vector(seq))

    def encode_batch(self, sequences: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        bundles = [self.encode(s) for s in sequences]
        physio = np.stack([b.physio for b in bundles])
        topo = np.stack([b.topo for b in bundles])
        return physio, topo
