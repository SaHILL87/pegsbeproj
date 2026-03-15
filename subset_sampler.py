"""
PDB Subset Sampler for Protein Function Prediction

Creates a representative subset of PDB files (not graphs) based on:
1. GO term coverage - ensures rare terms are represented
2. File size distribution - balanced mix of small/medium/large proteins
3. Target total size constraint (~1GB default)

This runs BEFORE graph conversion, so you only convert what you need.
"""

import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from tqdm import tqdm


class PDBSubsetSampler:
    """
    Sample a representative subset of PDB files based on GO annotations.
    
    Strategy:
    1. Parse annotations to get PDB-chain -> GO terms mapping
    2. Scan PDB directory to find available files
    3. Match PDB files to annotations (by PDB ID)
    4. Sample to maximize GO term coverage within size budget
    """
    
    def __init__(
        self,
        pdb_dir: str,
        annotation_file: str,
        output_dir: str,
        target_size_gb: float = 1.0,
        seed: int = 42
    ):
        """
        Initialize sampler.
        
        Args:
            pdb_dir: Directory containing PDB/CIF files
            annotation_file: Path to GO annotation TSV
            output_dir: Directory to save subset PDB files
            target_size_gb: Target total size in GB
            seed: Random seed for reproducibility
        """
        self.pdb_dir = Path(pdb_dir)
        self.annotation_file = Path(annotation_file)
        self.output_dir = Path(output_dir)
        self.target_size_bytes = int(target_size_gb * 1024**3)
        self.seed = seed
        
        random.seed(seed)
        
        # Will be populated
        self.annotations: Dict[str, Dict[str, List[str]]] = {}  # pdb_chain -> {mf, bp, cc}
        self.pdb_files: Dict[str, Path] = {}  # pdb_id -> file_path
        self.pdb_to_chains: Dict[str, List[str]] = {}  # pdb_id -> [chain1, chain2, ...]
        
    def parse_annotations(self):
        """Parse GO annotation file."""
        print(f"Parsing annotations from {self.annotation_file}")
        
        with open(self.annotation_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                parts = line.split('\t')
                if len(parts) < 4:
                    continue
                
                pdb_chain = parts[0]  # e.g., "1A2B-A"
                mf_terms = parts[1].split(',') if parts[1] else []
                bp_terms = parts[2].split(',') if parts[2] else []
                cc_terms = parts[3].split(',') if parts[3] else []
                
                # Filter empty strings
                mf_terms = [t.strip() for t in mf_terms if t.strip()]
                bp_terms = [t.strip() for t in bp_terms if t.strip()]
                cc_terms = [t.strip() for t in cc_terms if t.strip()]
                
                self.annotations[pdb_chain] = {
                    'mf': mf_terms,
                    'bp': bp_terms,
                    'cc': cc_terms
                }
                
                # Track which chains belong to which PDB
                pdb_id = pdb_chain.split('-')[0].upper()
                if pdb_id not in self.pdb_to_chains:
                    self.pdb_to_chains[pdb_id] = []
                self.pdb_to_chains[pdb_id].append(pdb_chain)
        
        print(f"  Found {len(self.annotations)} annotated chains")
        print(f"  From {len(self.pdb_to_chains)} unique PDB IDs")
    
    def scan_pdb_directory(self):
        """Scan PDB directory to find available files."""
        print(f"Scanning PDB directory: {self.pdb_dir}")
        
        extensions = ['.pdb', '.pdb.gz', '.ent', '.ent.gz', '.cif', '.cif.gz', '.mmcif', '.mmcif.gz']
        
        for ext in extensions:
            for pdb_file in self.pdb_dir.glob(f'**/*{ext}'):
                # Extract PDB ID from filename
                # Handles: 1abc.pdb, pdb1abc.ent, 1abc.cif, etc.
                name = pdb_file.stem
                if name.endswith('.pdb') or name.endswith('.ent') or name.endswith('.cif') or name.endswith('.mmcif'):
                    name = Path(name).stem  # Handle .pdb.gz -> .pdb -> stem
                
                # Remove 'pdb' prefix if present
                if name.lower().startswith('pdb'):
                    name = name[3:]
                
                pdb_id = name[:4].upper()
                
                # Only keep if we have annotations for this PDB
                if pdb_id in self.pdb_to_chains:
                    # Keep the first file found for each PDB ID
                    if pdb_id not in self.pdb_files:
                        self.pdb_files[pdb_id] = pdb_file
        
        print(f"  Found {len(self.pdb_files)} PDB files with annotations")
    
    def get_file_size(self, pdb_id: str) -> int:
        """Get file size in bytes."""
        if pdb_id in self.pdb_files:
            return self.pdb_files[pdb_id].stat().st_size
        return 0
    
    def get_all_go_terms(self, pdb_id: str) -> Set[str]:
        """Get all GO terms associated with a PDB ID (all chains)."""
        terms = set()
        for chain_id in self.pdb_to_chains.get(pdb_id, []):
            annot = self.annotations.get(chain_id, {})
            terms.update(annot.get('mf', []))
            terms.update(annot.get('bp', []))
            terms.update(annot.get('cc', []))
        return terms
    
    def compute_term_frequencies(self) -> Dict[str, int]:
        """Compute frequency of each GO term across all PDBs."""
        term_counts = defaultdict(int)
        
        for pdb_id in self.pdb_files:
            terms = self.get_all_go_terms(pdb_id)
            for term in terms:
                term_counts[term] += 1
        
        return dict(term_counts)
    
    def sample_subset(self) -> Tuple[List[str], Dict]:
        """
        Sample a representative subset of PDB IDs.
        
        Strategy:
        1. Phase 1: Greedily select PDBs that cover rare GO terms
        2. Phase 2: Fill remaining budget with stratified sampling by size
        
        Returns:
            Tuple of (selected_pdb_ids, statistics)
        """
        print("\nSampling representative subset...")
        
        # Compute term frequencies
        term_freq = self.compute_term_frequencies()
        total_terms = len(term_freq)
        
        # Sort terms by frequency (rare first)
        sorted_terms = sorted(term_freq.items(), key=lambda x: x[1])
        rare_terms = {t for t, c in sorted_terms if c <= 10}  # Terms appearing ≤10 times
        
        print(f"  Total unique GO terms: {total_terms}")
        print(f"  Rare terms (≤10 occurrences): {len(rare_terms)}")
        
        # Track selection
        selected_ids: List[str] = []
        selected_size = 0
        covered_terms: Set[str] = set()
        covered_rare: Set[str] = set()
        
        # Get file sizes
        pdb_sizes = {pid: self.get_file_size(pid) for pid in self.pdb_files}
        
        # Phase 1: Cover rare terms
        print("\n  Phase 1: Covering rare GO terms...")
        
        # Sort PDBs by number of rare terms they cover (descending)
        def rare_term_score(pid):
            terms = self.get_all_go_terms(pid)
            return len(terms & rare_terms - covered_rare)
        
        available_pdb_ids = list(self.pdb_files.keys())
        random.shuffle(available_pdb_ids)  # Randomize for ties
        
        for pdb_id in tqdm(sorted(available_pdb_ids, key=rare_term_score, reverse=True), 
                          desc="Rare term coverage"):
            if selected_size >= self.target_size_bytes * 0.7:  # Reserve 30% for phase 2
                break
            
            terms = self.get_all_go_terms(pdb_id)
            new_rare = terms & rare_terms - covered_rare
            
            if new_rare:  # Has uncovered rare terms
                file_size = pdb_sizes[pdb_id]
                
                if selected_size + file_size <= self.target_size_bytes:
                    selected_ids.append(pdb_id)
                    selected_size += file_size
                    covered_terms.update(terms)
                    covered_rare.update(new_rare)
        
        print(f"    Selected {len(selected_ids)} PDBs covering {len(covered_rare)}/{len(rare_terms)} rare terms")
        
        # Phase 2: Stratified fill by size
        print("\n  Phase 2: Stratified sampling by size...")
        
        remaining_ids = [pid for pid in available_pdb_ids if pid not in selected_ids]
        
        # Bin by file size
        size_bins = {'small': [], 'medium': [], 'large': []}
        for pid in remaining_ids:
            size = pdb_sizes[pid]
            if size < 50 * 1024:  # < 50KB
                size_bins['small'].append(pid)
            elif size < 200 * 1024:  # < 200KB
                size_bins['medium'].append(pid)
            else:
                size_bins['large'].append(pid)
        
        # Sample proportionally from each bin
        remaining_budget = self.target_size_bytes - selected_size
        
        for bin_name, bin_ids in size_bins.items():
            random.shuffle(bin_ids)
            bin_budget = remaining_budget // 3
            bin_size = 0
            
            for pid in bin_ids:
                file_size = pdb_sizes[pid]
                if bin_size + file_size <= bin_budget and selected_size + file_size <= self.target_size_bytes:
                    selected_ids.append(pid)
                    selected_size += file_size
                    bin_size += file_size
                    covered_terms.update(self.get_all_go_terms(pid))
        
        # Compute final statistics
        stats = {
            'num_selected': len(selected_ids),
            'total_size_bytes': selected_size,
            'total_size_gb': selected_size / (1024**3),
            'total_available': len(self.pdb_files),
            'go_terms_covered': len(covered_terms),
            'go_terms_total': total_terms,
            'term_coverage_pct': len(covered_terms) / total_terms * 100 if total_terms > 0 else 0,
            'rare_terms_covered': len(covered_rare),
            'rare_terms_total': len(rare_terms),
            'num_chains': sum(len(self.pdb_to_chains[pid]) for pid in selected_ids)
        }
        
        print(f"\n  Final selection:")
        print(f"    PDB files: {stats['num_selected']}")
        print(f"    Chains: {stats['num_chains']}")
        print(f"    Size: {stats['total_size_gb']:.2f} GB")
        print(f"    GO term coverage: {stats['term_coverage_pct']:.1f}%")
        
        return selected_ids, stats
    
    def create_subset(self, copy_files: bool = True) -> Dict:
        """
        Create the subset.
        
        Args:
            copy_files: If True, copy PDB files to output_dir.
                       If False, just create manifest (for use with symlinks or in-place processing)
        
        Returns:
            Manifest dictionary
        """
        # Parse and scan
        self.parse_annotations()
        self.scan_pdb_directory()
        
        if not self.pdb_files:
            raise ValueError(f"No PDB files with annotations found in {self.pdb_dir}")
        
        # Sample
        selected_ids, stats = self.sample_subset()
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Build manifest
        manifest = {
            'created': str(Path(__file__).name),
            'seed': self.seed,
            'source_dir': str(self.pdb_dir),
            'target_size_gb': self.target_size_bytes / (1024**3),
            'statistics': stats,
            'pdb_ids': selected_ids,
            'pdb_files': {},  # pdb_id -> relative path in output_dir
            'chain_annotations': {}  # pdb_chain -> {mf, bp, cc}
        }
        
        # Copy files and build chain annotations
        if copy_files:
            print(f"\nCopying {len(selected_ids)} PDB files to {self.output_dir}...")
            
            for pdb_id in tqdm(selected_ids, desc="Copying PDBs"):
                src_path = self.pdb_files[pdb_id]
                dst_name = f"{pdb_id}{src_path.suffix}"
                if src_path.suffix == '.gz':
                    dst_name = f"{pdb_id}{Path(src_path.stem).suffix}.gz"
                dst_path = self.output_dir / dst_name
                
                shutil.copy2(src_path, dst_path)
                manifest['pdb_files'][pdb_id] = dst_name
                
                # Add chain annotations
                for chain_id in self.pdb_to_chains.get(pdb_id, []):
                    if chain_id in self.annotations:
                        manifest['chain_annotations'][chain_id] = self.annotations[chain_id]
        else:
            # Just record paths without copying
            for pdb_id in selected_ids:
                manifest['pdb_files'][pdb_id] = str(self.pdb_files[pdb_id])
                for chain_id in self.pdb_to_chains.get(pdb_id, []):
                    if chain_id in self.annotations:
                        manifest['chain_annotations'][chain_id] = self.annotations[chain_id]
        
        # Save manifest
        manifest_path = self.output_dir / 'subset_manifest.json'
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        
        print(f"\nSubset created!")
        print(f"  Manifest: {manifest_path}")
        print(f"  PDB files: {len(selected_ids)}")
        print(f"  Chains: {stats['num_chains']}")
        
        return manifest


def create_pdb_subset(
    pdb_dir: str,
    annotation_file: str,
    output_dir: str,
    target_size_gb: float = 1.0,
    copy_files: bool = True,
    seed: int = 42
) -> Dict:
    """
    Convenience function to create a PDB subset.
    
    Args:
        pdb_dir: Directory containing PDB files
        annotation_file: Path to GO annotation TSV
        output_dir: Output directory for subset
        target_size_gb: Target size in GB
        copy_files: Whether to copy files (vs just manifest)
        seed: Random seed
        
    Returns:
        Manifest dictionary
    """
    sampler = PDBSubsetSampler(
        pdb_dir=pdb_dir,
        annotation_file=annotation_file,
        output_dir=output_dir,
        target_size_gb=target_size_gb,
        seed=seed
    )
    
    return sampler.create_subset(copy_files=copy_files)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Create representative PDB subset')
    parser.add_argument('--pdb-dir', type=str, default='pdbs',
                        help='Directory containing PDB files')
    parser.add_argument('--annotation-file', type=str,
                        default='annotations/nrPDB-GO_2019.06.18_annot.tsv',
                        help='GO annotation file')
    parser.add_argument('--output-dir', type=str, default='pdbs_subset',
                        help='Output directory for subset')
    parser.add_argument('--target-size', type=float, default=1.0,
                        help='Target size in GB')
    parser.add_argument('--no-copy', action='store_true',
                        help='Do not copy files, just create manifest')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    create_pdb_subset(
        pdb_dir=args.pdb_dir,
        annotation_file=args.annotation_file,
        output_dir=args.output_dir,
        target_size_gb=args.target_size,
        copy_files=not args.no_copy,
        seed=args.seed
    )
