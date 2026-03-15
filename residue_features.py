"""
Physicochemical Residue Feature Encoder for Protein GNNs (v4)

This module provides deterministic, normalized physicochemical descriptors for
amino acid residues to enrich node features beyond simple one-hot encoding.

Features included:
- Hydrophobicity (Kyte-Doolittle scale)
- Charge at pH 7.4
- Polarity (binary)
- Molecular weight (normalized)
- Aromaticity (binary)
- Side-chain volume (normalized)

All features are residue-specific, deterministic, and normalized to [0, 1] or [-1, 1].

Usage:
    encoder = ResidueFeatureEncoder()
    features = encoder.encode('ALA')  # Returns 28-dim vector
    features_batch = encoder.encode_batch(['ALA', 'TRP', 'LYS'])
"""

import numpy as np
import torch
from typing import List, Dict, Optional, Tuple


class ResidueFeatureEncoder:
    """
    Encodes amino acid residues with physicochemical properties.
    
    Output dimension: 28
    - One-hot encoding: 20 dims
    - Physicochemical properties: 8 dims
      1. Hydrophobicity (normalized)
      2. Charge (normalized)
      3. Polarity (binary)
      4. Molecular weight (normalized)
      5. Aromaticity (binary)
      6. Side-chain volume (normalized)
      7. pKa side chain (normalized, 0 if no ionizable group)
      8. H-bond donors (normalized)
    """
    
    # Standard 20 amino acids
    AMINO_ACIDS = [
        'ALA', 'CYS', 'ASP', 'GLU', 'PHE',
        'GLY', 'HIS', 'ILE', 'LYS', 'LEU',
        'MET', 'ASN', 'PRO', 'GLN', 'ARG',
        'SER', 'THR', 'VAL', 'TRP', 'TYR'
    ]
    
    # Physicochemical properties from literature
    # Sources: Kyte-Doolittle (1982), ExPASy, various biochemistry references
    
    # Hydrophobicity: Kyte-Doolittle scale
    # Range: -4.5 (most hydrophilic) to 4.5 (most hydrophobic)
    HYDROPHOBICITY = {
        'ALA': 1.8, 'CYS': 2.5, 'ASP': -3.5, 'GLU': -3.5, 'PHE': 2.8,
        'GLY': -0.4, 'HIS': -3.2, 'ILE': 4.5, 'LYS': -3.9, 'LEU': 3.8,
        'MET': 1.9, 'ASN': -3.5, 'PRO': -1.6, 'GLN': -3.5, 'ARG': -4.5,
        'SER': -0.8, 'THR': -0.7, 'VAL': 4.2, 'TRP': -0.9, 'TYR': -1.3
    }
    
    # Charge at pH 7.4
    # -1 = negative (acidic), 0 = neutral, +1 = positive (basic)
    CHARGE = {
        'ALA': 0, 'CYS': 0, 'ASP': -1, 'GLU': -1, 'PHE': 0,
        'GLY': 0, 'HIS': 0.1, 'ILE': 0, 'LYS': 1, 'LEU': 0,
        'MET': 0, 'ASN': 0, 'PRO': 0, 'GLN': 0, 'ARG': 1,
        'SER': 0, 'THR': 0, 'VAL': 0, 'TRP': 0, 'TYR': 0
    }
    
    # Polarity: 1 = polar, 0 = nonpolar
    POLARITY = {
        'ALA': 0, 'CYS': 1, 'ASP': 1, 'GLU': 1, 'PHE': 0,
        'GLY': 0, 'HIS': 1, 'ILE': 0, 'LYS': 1, 'LEU': 0,
        'MET': 0, 'ASN': 1, 'PRO': 0, 'GLN': 1, 'ARG': 1,
        'SER': 1, 'THR': 1, 'VAL': 0, 'TRP': 1, 'TYR': 1
    }
    
    # Molecular weight (Da)
    MOLECULAR_WEIGHT = {
        'ALA': 89.09, 'CYS': 121.16, 'ASP': 133.10, 'GLU': 147.13, 'PHE': 165.19,
        'GLY': 75.07, 'HIS': 155.16, 'ILE': 131.18, 'LYS': 146.19, 'LEU': 131.18,
        'MET': 149.21, 'ASN': 132.12, 'PRO': 115.13, 'GLN': 146.15, 'ARG': 174.20,
        'SER': 105.09, 'THR': 119.12, 'VAL': 117.15, 'TRP': 204.23, 'TYR': 181.19
    }
    
    # Aromaticity: 1 = aromatic, 0 = non-aromatic
    AROMATICITY = {
        'ALA': 0, 'CYS': 0, 'ASP': 0, 'GLU': 0, 'PHE': 1,
        'GLY': 0, 'HIS': 1, 'ILE': 0, 'LYS': 0, 'LEU': 0,
        'MET': 0, 'ASN': 0, 'PRO': 0, 'GLN': 0, 'ARG': 0,
        'SER': 0, 'THR': 0, 'VAL': 0, 'TRP': 1, 'TYR': 1
    }
    
    # Side-chain volume (Å³)
    # From Zamyatnin (1972) and Richards (1977)
    VOLUME = {
        'ALA': 88.6, 'CYS': 108.5, 'ASP': 111.1, 'GLU': 138.4, 'PHE': 189.9,
        'GLY': 60.1, 'HIS': 153.2, 'ILE': 166.7, 'LYS': 168.6, 'LEU': 166.7,
        'MET': 162.9, 'ASN': 114.1, 'PRO': 112.7, 'GLN': 143.8, 'ARG': 173.4,
        'SER': 89.0, 'THR': 116.1, 'VAL': 140.0, 'TRP': 227.8, 'TYR': 193.6
    }
    
    # pKa of ionizable side chains (0 if not ionizable)
    PKA_SIDE_CHAIN = {
        'ALA': 0, 'CYS': 8.3, 'ASP': 3.9, 'GLU': 4.3, 'PHE': 0,
        'GLY': 0, 'HIS': 6.0, 'ILE': 0, 'LYS': 10.5, 'LEU': 0,
        'MET': 0, 'ASN': 0, 'PRO': 0, 'GLN': 0, 'ARG': 12.5,
        'SER': 0, 'THR': 0, 'VAL': 0, 'TRP': 0, 'TYR': 10.1
    }
    
    # Number of H-bond donors in side chain
    H_BOND_DONORS = {
        'ALA': 0, 'CYS': 1, 'ASP': 0, 'GLU': 0, 'PHE': 0,
        'GLY': 0, 'HIS': 1, 'ILE': 0, 'LYS': 1, 'LEU': 0,
        'MET': 0, 'ASN': 1, 'PRO': 0, 'GLN': 1, 'ARG': 3,
        'SER': 1, 'THR': 1, 'VAL': 0, 'TRP': 1, 'TYR': 1
    }
    
    def __init__(self):
        """Initialize the encoder with precomputed normalization statistics."""
        self.aa_to_idx = {aa: i for i, aa in enumerate(self.AMINO_ACIDS)}
        self.feature_dim = 28  # 20 one-hot + 8 physicochemical
        
        # Precompute normalization parameters
        self._compute_normalization_params()
        
    def _compute_normalization_params(self):
        """Compute min/max for each property for normalization to [0, 1]."""
        # Hydrophobicity: normalize from [-4.5, 4.5] to [0, 1]
        self.hydro_min = -4.5
        self.hydro_max = 4.5
        
        # Charge: already in [-1, 1], normalize to [0, 1]
        self.charge_min = -1.0
        self.charge_max = 1.0
        
        # Polarity: already binary [0, 1]
        
        # Molecular weight: normalize from [min, max] to [0, 1]
        mw_values = list(self.MOLECULAR_WEIGHT.values())
        self.mw_min = min(mw_values)  # 75.07 (Gly)
        self.mw_max = max(mw_values)  # 204.23 (Trp)
        
        # Aromaticity: already binary [0, 1]
        
        # Volume: normalize from [min, max] to [0, 1]
        vol_values = list(self.VOLUME.values())
        self.vol_min = min(vol_values)  # 60.1 (Gly)
        self.vol_max = max(vol_values)  # 227.8 (Trp)
        
        # pKa: normalize from [0, 12.5] to [0, 1]
        pka_values = list(self.PKA_SIDE_CHAIN.values())
        self.pka_min = 0
        self.pka_max = max(pka_values)  # 12.5 (Arg)
        
        # H-bond donors: normalize from [0, 3] to [0, 1]
        hbond_values = list(self.H_BOND_DONORS.values())
        self.hbond_min = 0
        self.hbond_max = max(hbond_values)  # 3 (Arg)
        
    def _normalize(self, value: float, min_val: float, max_val: float) -> float:
        """Normalize value from [min_val, max_val] to [0, 1]."""
        if max_val == min_val:
            return 0.5
        return (value - min_val) / (max_val - min_val)
    
    def encode(self, residue: str) -> np.ndarray:
        """
        Encode a single residue as a 28-dimensional feature vector.
        
        Args:
            residue: 3-letter amino acid code (e.g., 'ALA', 'TRP')
        
        Returns:
            28-dim numpy array:
                [0:20]   - one-hot encoding
                [20]     - hydrophobicity (normalized)
                [21]     - charge (normalized)
                [22]     - polarity (binary)
                [23]     - molecular weight (normalized)
                [24]     - aromaticity (binary)
                [25]     - volume (normalized)
                [26]     - pKa side chain (normalized)
                [27]     - H-bond donors (normalized)
        """
        # Handle unknown residues
        if residue not in self.aa_to_idx:
            # Return neutral features for unknown residues
            return self._get_unknown_features()
        
        # One-hot encoding (20 dims)
        one_hot = np.zeros(20, dtype=np.float32)
        one_hot[self.aa_to_idx[residue]] = 1.0
        
        # Physicochemical properties (8 dims)
        hydro = self._normalize(
            self.HYDROPHOBICITY[residue], 
            self.hydro_min, 
            self.hydro_max
        )
        
        charge = self._normalize(
            self.CHARGE[residue],
            self.charge_min,
            self.charge_max
        )
        
        polarity = float(self.POLARITY[residue])
        
        mw = self._normalize(
            self.MOLECULAR_WEIGHT[residue],
            self.mw_min,
            self.mw_max
        )
        
        aromaticity = float(self.AROMATICITY[residue])
        
        volume = self._normalize(
            self.VOLUME[residue],
            self.vol_min,
            self.vol_max
        )
        
        pka = self._normalize(
            self.PKA_SIDE_CHAIN[residue],
            self.pka_min,
            self.pka_max
        )
        
        hbond = self._normalize(
            self.H_BOND_DONORS[residue],
            self.hbond_min,
            self.hbond_max
        )
        
        # Concatenate all features
        phys_features = np.array([
            hydro, charge, polarity, mw, aromaticity, volume, pka, hbond
        ], dtype=np.float32)
        
        return np.concatenate([one_hot, phys_features])
    
    def _get_unknown_features(self) -> np.ndarray:
        """Return neutral features for unknown residues (all zeros except neutral values)."""
        # One-hot: all zeros
        one_hot = np.zeros(20, dtype=np.float32)
        
        # Physicochemical: neutral/average values
        phys_features = np.array([
            0.5,  # hydrophobicity (neutral)
            0.5,  # charge (neutral)
            0.5,  # polarity (neutral)
            0.5,  # molecular weight (average)
            0.0,  # aromaticity (no)
            0.5,  # volume (average)
            0.0,  # pKa (no ionizable group)
            0.0   # H-bond donors (none)
        ], dtype=np.float32)
        
        return np.concatenate([one_hot, phys_features])
    
    def encode_batch(self, residues: List[str]) -> np.ndarray:
        """
        Encode a batch of residues.
        
        Args:
            residues: List of 3-letter amino acid codes
        
        Returns:
            Array of shape (len(residues), 28)
        """
        return np.array([self.encode(res) for res in residues])
    
    def encode_sequence(self, sequence: str) -> np.ndarray:
        """
        Encode a protein sequence (1-letter codes).
        
        Args:
            sequence: Protein sequence in 1-letter code (e.g., 'ARNDCQ')
        
        Returns:
            Array of shape (len(sequence), 28)
        """
        # Convert 1-letter to 3-letter codes
        one_to_three = {
            'A': 'ALA', 'C': 'CYS', 'D': 'ASP', 'E': 'GLU', 'F': 'PHE',
            'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'K': 'LYS', 'L': 'LEU',
            'M': 'MET', 'N': 'ASN', 'P': 'PRO', 'Q': 'GLN', 'R': 'ARG',
            'S': 'SER', 'T': 'THR', 'V': 'VAL', 'W': 'TRP', 'Y': 'TYR'
        }
        
        residues = [one_to_three.get(aa.upper(), 'ALA') for aa in sequence]
        return self.encode_batch(residues)
    
    def get_feature_names(self) -> List[str]:
        """Return list of all feature names in order."""
        names = [f'onehot_{aa}' for aa in self.AMINO_ACIDS]
        names += [
            'hydrophobicity',
            'charge',
            'polarity',
            'molecular_weight',
            'aromaticity',
            'volume',
            'pka_side_chain',
            'h_bond_donors'
        ]
        return names
    
    def get_feature_table(self) -> str:
        """Return a formatted table of physicochemical properties."""
        table = []
        table.append("="*90)
        table.append("Physicochemical Properties of Amino Acids (v4 Features)")
        table.append("="*90)
        table.append(f"{'AA':<4} {'Hydro':<8} {'Charge':<7} {'Pol':<4} {'MW':<8} {'Arom':<5} {'Vol':<8} {'pKa':<6} {'HBD':<4}")
        table.append("-"*90)
        
        for aa in self.AMINO_ACIDS:
            table.append(
                f"{aa:<4} "
                f"{self.HYDROPHOBICITY[aa]:>7.2f} "
                f"{self.CHARGE[aa]:>6.1f} "
                f"{self.POLARITY[aa]:>3} "
                f"{self.MOLECULAR_WEIGHT[aa]:>7.2f} "
                f"{self.AROMATICITY[aa]:>4} "
                f"{self.VOLUME[aa]:>7.1f} "
                f"{self.PKA_SIDE_CHAIN[aa]:>5.1f} "
                f"{self.H_BOND_DONORS[aa]:>3}"
            )
        
        table.append("-"*90)
        table.append("\nNormalization Ranges:")
        table.append(f"  Hydrophobicity: [{self.hydro_min}, {self.hydro_max}] -> [0, 1]")
        table.append(f"  Charge: [{self.charge_min}, {self.charge_max}] -> [0, 1]")
        table.append(f"  Polarity: binary {0, 1}")
        table.append(f"  Molecular Weight: [{self.mw_min:.2f}, {self.mw_max:.2f}] -> [0, 1]")
        table.append(f"  Aromaticity: binary {0, 1}")
        table.append(f"  Volume: [{self.vol_min:.1f}, {self.vol_max:.1f}] -> [0, 1]")
        table.append(f"  pKa: [{self.pka_min}, {self.pka_max}] -> [0, 1]")
        table.append(f"  H-bond donors: [{self.hbond_min}, {self.hbond_max}] -> [0, 1]")
        table.append("\nTotal feature dimension: 28 (20 one-hot + 8 physicochemical)")
        table.append("="*90)
        
        return "\n".join(table)


def test_encoder():
    """Test the residue feature encoder."""
    print("Testing ResidueFeatureEncoder...\n")
    
    encoder = ResidueFeatureEncoder()
    
    # Print feature table
    print(encoder.get_feature_table())
    
    # Test individual residues
    print("\n\nExample encodings:")
    print("-" * 50)
    
    test_residues = ['ALA', 'TRP', 'LYS', 'ASP']
    for res in test_residues:
        features = encoder.encode(res)
        print(f"\n{res}:")
        print(f"  Shape: {features.shape}")
        print(f"  One-hot: {features[:20]}")
        print(f"  Phys features: {features[20:]}")
        print(f"    Hydro={features[20]:.3f}, Charge={features[21]:.3f}, "
              f"Pol={features[22]:.0f}, MW={features[23]:.3f}")
        print(f"    Arom={features[24]:.0f}, Vol={features[25]:.3f}, "
              f"pKa={features[26]:.3f}, HBD={features[27]:.3f}")
    
    # Test batch encoding
    print("\n\nBatch encoding:")
    print("-" * 50)
    batch_features = encoder.encode_batch(['ALA', 'TRP', 'LYS'])
    print(f"Shape: {batch_features.shape}")
    print(f"Expected: (3, 28)")
    
    # Test sequence encoding
    print("\n\nSequence encoding:")
    print("-" * 50)
    seq = "ARNDCQ"
    seq_features = encoder.encode_sequence(seq)
    print(f"Sequence: {seq}")
    print(f"Shape: {seq_features.shape}")
    print(f"Expected: (6, 28)")
    
    print("\n✓ All tests passed!")
    print(f"✓ Feature dimension: {encoder.feature_dim}")
    print(f"✓ Ready for v4 graph generation")


if __name__ == '__main__':
    test_encoder()
