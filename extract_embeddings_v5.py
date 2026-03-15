"""
ESM-2 Pretrained Residue Embedding Extractor for v5

Extracts frozen residue-level embeddings from ESM-2 and caches them to disk.
These embeddings replace the 20-dim one-hot amino acid features in v2.

Key Design Decisions:
1. Uses ESM-2 (esm2_t33_650M_UR50D) - 650M params, 1280-dim embeddings
2. Embeddings are FROZEN - no gradient flow through ESM
3. Extracted once and cached per PDB chain
4. Single linear projection to 128/256 dims (done in model, not here)

Memory Management:
- Processes one chain at a time
- Clears GPU cache between chains
- Saves embeddings as .pt files with same ID as graphs

Usage:
    python extract_embeddings_v5.py --pdb_dir pdbs --output_dir embeddings_v5 --device cuda
"""

import os
import gc
import json
import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from Bio.PDB import PDBParser, MMCIFParser
from Bio.PDB.Polypeptide import is_aa
from tqdm import tqdm

warnings.filterwarnings('ignore')


# =============================================================================
# Amino Acid Mapping
# =============================================================================

THREE_TO_ONE = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
}


def extract_sequence_from_chain(chain) -> Tuple[str, List[int]]:
    """
    Extract amino acid sequence from a BioPython chain.
    
    Returns:
        sequence: Single-letter amino acid sequence
        residue_indices: List of residue indices in the chain
    """
    sequence = []
    residue_indices = []
    
    for residue in chain:
        if not is_aa(residue, standard=True):
            continue
        
        # Check for Cα (same filter as graph generation)
        if 'CA' not in residue:
            continue
        
        resname = residue.get_resname()
        one_letter = THREE_TO_ONE.get(resname, 'X')
        
        if one_letter != 'X':  # Only standard amino acids
            sequence.append(one_letter)
            residue_indices.append(residue.get_id()[1])
    
    return ''.join(sequence), residue_indices


class ESM2Extractor:
    """
    ESM-2 embedding extractor with caching.
    
    Uses the esm2_t33_650M_UR50D model by default (good balance of quality/speed).
    Embeddings are 1280-dimensional per residue.
    """
    
    def __init__(
        self,
        model_name: str = "esm2_t33_650M_UR50D",
        device: str = "cuda",
        max_length: int = 1024,  # Truncate longer sequences
        half_precision: bool = True  # Use FP16 for memory efficiency
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.half_precision = half_precision and self.device.type == 'cuda'
        
        print(f"Loading ESM-2 model: {model_name}")
        print(f"Device: {self.device}")
        
        # Load ESM-2 model and alphabet
        try:
            import esm
            self.model, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        except ImportError:
            raise ImportError(
                "ESM package not found. Install with:\n"
                "pip install fair-esm"
            )
        
        self.batch_converter = self.alphabet.get_batch_converter()
        
        # Move to device and freeze
        self.model = self.model.to(self.device)
        self.model.eval()
        
        if self.half_precision:
            self.model = self.model.half()
        
        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Get embedding dimension
        self.embedding_dim = self.model.embed_dim  # 1280 for esm2_t33_650M
        print(f"Embedding dimension: {self.embedding_dim}")
        
        # Estimate memory
        if self.device.type == 'cuda':
            allocated = torch.cuda.memory_allocated(self.device) / (1024**3)
            print(f"GPU memory after loading: {allocated:.2f} GB")
    
    @torch.no_grad()
    def extract(self, sequence: str, graph_id: str = "") -> torch.Tensor:
        """
        Extract residue-level embeddings for a sequence.
        
        Args:
            sequence: Amino acid sequence (single-letter codes)
            graph_id: Identifier for logging
        
        Returns:
            embeddings: [seq_len, 1280] tensor of residue embeddings
        """
        # Truncate if too long
        original_len = len(sequence)
        if len(sequence) > self.max_length:
            sequence = sequence[:self.max_length]
            print(f"  [{graph_id}] Truncated {original_len} → {self.max_length}")
        
        # Prepare batch (ESM expects list of (name, sequence) tuples)
        data = [(graph_id, sequence)]
        batch_labels, batch_strs, batch_tokens = self.batch_converter(data)
        batch_tokens = batch_tokens.to(self.device)
        
        # Forward pass
        if self.half_precision:
            with torch.cuda.amp.autocast():
                results = self.model(batch_tokens, repr_layers=[33], return_contacts=False)
        else:
            results = self.model(batch_tokens, repr_layers=[33], return_contacts=False)
        
        # Extract embeddings from last layer
        # Shape: [1, seq_len+2, 1280] (+2 for BOS/EOS tokens)
        embeddings = results["representations"][33]
        
        # Remove BOS and EOS tokens: [1, seq_len+2, 1280] → [seq_len, 1280]
        embeddings = embeddings[0, 1:-1, :]  # Remove batch dim and special tokens
        
        # Convert to float32 for storage
        embeddings = embeddings.float().cpu()
        
        return embeddings
    
    def clear_cache(self):
        """Clear GPU memory cache."""
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()


def process_pdb_file(
    pdb_path: Path,
    extractor: ESM2Extractor,
    min_length: int = 10,
    max_length: int = 2000
) -> List[Dict]:
    """
    Process a PDB file and extract embeddings for each chain.
    
    Args:
        pdb_path: Path to PDB/CIF file
        extractor: ESM2Extractor instance
        min_length: Minimum sequence length
        max_length: Maximum sequence length
    
    Returns:
        List of dicts with 'graph_id', 'embeddings', 'sequence'
    """
    results = []
    
    try:
        pdb_id = pdb_path.stem.upper()
        
        # Choose parser
        if pdb_path.suffix.lower() == '.cif':
            parser = MMCIFParser(QUIET=True)
        else:
            parser = PDBParser(QUIET=True)
        
        structure = parser.get_structure(pdb_id, str(pdb_path))
        
        # Process each chain
        for model in structure:
            for chain in model:
                chain_id = chain.id
                if not chain_id or chain_id.strip() == '':
                    chain_id = 'A'
                
                # Extract sequence (same filtering as graph generation)
                sequence, residue_indices = extract_sequence_from_chain(chain)
                
                # Validate length
                if len(sequence) < min_length:
                    continue
                if len(sequence) > max_length:
                    continue
                
                # Generate graph ID (must match pdb_to_pyg_v2 format)
                graph_id = f"{pdb_id}-{chain_id}"
                
                # Extract embeddings
                embeddings = extractor.extract(sequence, graph_id)
                
                # Verify dimensions match
                if embeddings.shape[0] != len(sequence):
                    print(f"  [{graph_id}] Dimension mismatch: {embeddings.shape[0]} vs {len(sequence)}")
                    continue
                
                results.append({
                    'graph_id': graph_id,
                    'embeddings': embeddings,
                    'sequence': sequence,
                    'num_residues': len(sequence)
                })
            
            # Only process first model
            break
    
    except Exception as e:
        print(f"Error processing {pdb_path}: {e}")
    
    return results


def extract_all_embeddings(
    pdb_dir: str,
    output_dir: str,
    device: str = "cuda",
    min_length: int = 10,
    max_length: int = 2000,
    batch_save_size: int = 50,  # Save progress every N chains
    resume: bool = True
):
    """
    Extract ESM-2 embeddings for all PDB files.
    
    Saves embeddings as individual .pt files per chain (graph_id.pt).
    Also creates an index file for quick lookup.
    """
    pdb_dir = Path(pdb_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize extractor
    extractor = ESM2Extractor(device=device, max_length=max_length)
    
    # Find all PDB files
    pdb_files = []
    for ext in ['*.pdb', '*.PDB', '*.cif', '*.CIF', '*.ent']:
        pdb_files.extend(pdb_dir.glob(ext))
    pdb_files = list(set(pdb_files))
    
    print(f"\nFound {len(pdb_files)} PDB/CIF files")
    
    # Load progress
    index_file = output_dir / "embedding_index.json"
    if resume and index_file.exists():
        with open(index_file, 'r') as f:
            index = json.load(f)
        processed_pdbs = set(index.get('processed_pdbs', []))
        print(f"Resuming: {len(processed_pdbs)} PDB files already processed")
    else:
        index = {
            'processed_pdbs': [],
            'graph_ids': [],
            'embedding_dim': extractor.embedding_dim,
            'model': 'esm2_t33_650M_UR50D',
            'stats': {
                'total_chains': 0,
                'total_residues': 0,
                'skipped': 0
            }
        }
        processed_pdbs = set()
    
    # Filter unprocessed
    pdb_files_to_process = [f for f in pdb_files if f.stem.upper() not in processed_pdbs]
    print(f"Files to process: {len(pdb_files_to_process)}")
    
    # Process files
    chains_since_save = 0
    
    for pdb_path in tqdm(pdb_files_to_process, desc="Extracting embeddings"):
        try:
            results = process_pdb_file(
                pdb_path, extractor,
                min_length=min_length,
                max_length=max_length
            )
            
            for result in results:
                graph_id = result['graph_id']
                embeddings = result['embeddings']
                
                # Save embeddings
                embedding_file = output_dir / f"{graph_id}.pt"
                torch.save({
                    'embeddings': embeddings,
                    'sequence': result['sequence'],
                    'num_residues': result['num_residues'],
                    'graph_id': graph_id
                }, embedding_file)
                
                # Update index
                index['graph_ids'].append(graph_id)
                index['stats']['total_chains'] += 1
                index['stats']['total_residues'] += result['num_residues']
                chains_since_save += 1
            
            # Mark PDB as processed
            index['processed_pdbs'].append(pdb_path.stem.upper())
            processed_pdbs.add(pdb_path.stem.upper())
            
            # Periodic save and cache clear
            if chains_since_save >= batch_save_size:
                with open(index_file, 'w') as f:
                    json.dump(index, f, indent=2)
                extractor.clear_cache()
                chains_since_save = 0
        
        except Exception as e:
            print(f"\nError with {pdb_path}: {e}")
            index['stats']['skipped'] += 1
            extractor.clear_cache()
            continue
    
    # Final save
    with open(index_file, 'w') as f:
        json.dump(index, f, indent=2)
    
    print(f"\n{'='*60}")
    print("EMBEDDING EXTRACTION COMPLETE")
    print(f"{'='*60}")
    print(f"Total chains processed: {index['stats']['total_chains']}")
    print(f"Total residues: {index['stats']['total_residues']:,}")
    print(f"Embedding dimension: {index['embedding_dim']}")
    print(f"Skipped: {index['stats']['skipped']}")
    print(f"Saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Extract ESM-2 embeddings for v5")
    parser.add_argument('--pdb_dir', type=str, default='output/pdbs_subset',
                        help='Directory containing PDB files')
    parser.add_argument('--output_dir', type=str, default='output_v5/embeddings',
                        help='Output directory for embeddings')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    parser.add_argument('--min_length', type=int, default=10,
                        help='Minimum sequence length')
    parser.add_argument('--max_length', type=int, default=2000,
                        help='Maximum sequence length')
    parser.add_argument('--batch_save', type=int, default=50,
                        help='Save progress every N chains')
    parser.add_argument('--no_resume', action='store_true',
                        help='Start fresh, ignore previous progress')
    
    args = parser.parse_args()
    
    extract_all_embeddings(
        pdb_dir=args.pdb_dir,
        output_dir=args.output_dir,
        device=args.device,
        min_length=args.min_length,
        max_length=args.max_length,
        batch_save_size=args.batch_save,
        resume=not args.no_resume
    )


if __name__ == '__main__':
    main()
