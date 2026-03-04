"""
Base Dataset for Protein-GO Function Prediction

Provides:
  ProteinGODataset: loads pre-built PyG .pt graph files, attaches GO labels
  create_data_splits: split graph IDs into train/val/test
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch_geometric.data import Data


# ════════════════════════════════════════════════════════════════
#  Data Splits
# ════════════════════════════════════════════════════════════════

def create_data_splits(
    graph_ids: List[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Split graph IDs into train/val/test sets.
    
    Args:
        graph_ids: list of graph identifiers
        train_ratio, val_ratio, test_ratio: split ratios (should sum to ~1.0)
        seed: random seed for reproducibility
    
    Returns:
        (train_ids, val_ids, test_ids)
    """
    ids = list(graph_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    
    n = len(ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    
    train_ids = ids[:n_train]
    val_ids = ids[n_train:n_train + n_val]
    test_ids = ids[n_train + n_val:]
    
    return train_ids, val_ids, test_ids


def load_split_file(split_file: str) -> List[str]:
    """Load graph IDs from a split txt file (one ID per line)."""
    ids = []
    with open(split_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                ids.append(line)
    return ids


# ════════════════════════════════════════════════════════════════
#  Protein GO Dataset
# ════════════════════════════════════════════════════════════════

class ProteinGODataset:
    """
    Dataset that loads pre-built PyG graph files and attaches GO labels.
    
    Graphs are stored in batch files: batch_0000.pt, batch_0001.pt, ...
    Each batch file contains a list of Data objects.
    
    This class builds an index at init, then loads individual graphs on demand.
    """
    
    def __init__(
        self,
        graphs_dir: str,
        parser,   # GOAnnotationParser or MultiChainAnnotationParser
        graph_ids: Optional[List[str]] = None,
        max_nodes: int = 2000,
        max_edges: int = 60000,
    ):
        self.graphs_dir = Path(graphs_dir)
        self.parser = parser
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        
        # Build graph index: graph_id -> (batch_file, index_in_batch)
        self._graph_index: Dict[str, Tuple[str, int]] = {}
        self._build_index()
        
        # Mapping from request_id -> graph_index_id
        # Handles chain-level IDs ("1A2B-A") -> PDB-level IDs ("1A2B")
        self._id_to_graph_id: Dict[str, str] = {}
        
        # Filter to requested IDs that exist and have annotations
        if graph_ids is not None:
            self._valid_ids = []
            seen_pdb_ids = set()
            for gid in graph_ids:
                # Try exact match first
                if gid in self._graph_index:
                    if parser.has_annotation(gid):
                        self._id_to_graph_id[gid] = gid
                        self._valid_ids.append(gid)
                    continue
                
                # Try PDB-level ID (strip chain suffix: "1A2B-A" -> "1A2B")
                pdb_id = gid.split('-')[0] if '-' in gid else gid
                if pdb_id in self._graph_index and parser.has_annotation(gid):
                    if pdb_id not in seen_pdb_ids:
                        seen_pdb_ids.add(pdb_id)
                        self._id_to_graph_id[gid] = pdb_id
                        self._valid_ids.append(gid)
        else:
            self._valid_ids = [
                gid for gid in self._graph_index
                if parser.has_annotation(gid)
            ]
            for gid in self._valid_ids:
                self._id_to_graph_id[gid] = gid
        
        print(f"[Dataset] {len(self._valid_ids)} graphs "
              f"(from {len(self._graph_index)} available, "
              f"{len(graph_ids) if graph_ids else 'all'} requested)")
        
        # Cache for loaded batch files (LRU-style)
        self._cache: Dict[str, List[Data]] = {}
        self._cache_max = 5  # keep at most 5 batch files in memory
    
    @property
    def num_mf(self) -> int:
        return self.parser.num_mf
    
    @property
    def num_bp(self) -> int:
        return self.parser.num_bp
    
    @property
    def num_cc(self) -> int:
        return self.parser.num_cc
    
    def _build_index(self):
        """Build index from graph_id -> (batch_file, idx_in_batch)."""
        # Try graph_index.json first (instant load)
        index_file = self.graphs_dir / "graph_index.json"
        if index_file.exists():
            print(f"[Dataset] Loading graph index from {index_file.name}...")
            with open(index_file, 'r') as f:
                raw_index = json.load(f)
            for gid, info in raw_index.items():
                if isinstance(info, dict):
                    self._graph_index[gid] = (info['batch_file'], info['index'])
                elif isinstance(info, (list, tuple)):
                    self._graph_index[gid] = (info[0], info[1])
            if self._graph_index:
                print(f"[Dataset] Loaded {len(self._graph_index)} graph IDs (cached index)")
                return
        
        # Fallback: scan batch files with progress bar
        batch_files = sorted(self.graphs_dir.glob("batch_*.pt"))
        if not batch_files:
            # Try individual .pt files
            pt_files = sorted(self.graphs_dir.glob("*.pt"))
            if pt_files:
                try:
                    from tqdm import tqdm
                    pt_files = tqdm(pt_files, desc="Indexing .pt files", unit="file")
                except ImportError:
                    pass
            for pt_file in pt_files:
                try:
                    data = torch.load(pt_file, map_location='cpu', weights_only=False)
                    if isinstance(data, list):
                        for i, g in enumerate(data):
                            gid = getattr(g, 'graph_id', None) or pt_file.stem
                            self._graph_index[gid] = (str(pt_file), i)
                    elif isinstance(data, Data):
                        gid = getattr(data, 'graph_id', None) or pt_file.stem
                        self._graph_index[gid] = (str(pt_file), 0)
                except Exception:
                    continue
            self._save_index(index_file)
            return
        
        # Scan batch files with progress bar
        try:
            from tqdm import tqdm
            file_iter = tqdm(batch_files, desc="Indexing batch files", unit="batch")
        except ImportError:
            file_iter = batch_files
            print(f"[Dataset] Scanning {len(batch_files)} batch files (install tqdm for progress bar)...")
        
        for batch_file in file_iter:
            try:
                batch_data = torch.load(batch_file, map_location='cpu', weights_only=False)
                if isinstance(batch_data, list):
                    for i, g in enumerate(batch_data):
                        gid = getattr(g, 'graph_id', None)
                        if gid is not None:
                            self._graph_index[gid] = (str(batch_file), i)
                # DON'T cache during indexing — saves RAM
            except Exception:
                continue
        
        print(f"[Dataset] Indexed {len(self._graph_index)} graphs from "
              f"{len(batch_files)} batch files")
        
        # Save index for instant loading next time
        self._save_index(index_file)
    
    def _save_index(self, index_file):
        """Save graph index to JSON for fast loading on next run."""
        try:
            serializable = {
                gid: {'batch_file': bf, 'index': idx}
                for gid, (bf, idx) in self._graph_index.items()
            }
            with open(index_file, 'w') as f:
                json.dump(serializable, f)
            print(f"[Dataset] Saved graph index to {index_file.name} "
                  f"(next run will load instantly)")
        except Exception as e:
            print(f"[Dataset] Warning: could not save index: {e}")
    
    def _load_graph(self, graph_id: str) -> Optional[Data]:
        """Load a single graph by its ID."""
        if graph_id not in self._graph_index:
            return None
        
        batch_file, idx = self._graph_index[graph_id]
        
        # Check cache
        if batch_file in self._cache:
            batch_data = self._cache[batch_file]
        else:
            try:
                batch_data = torch.load(batch_file, map_location='cpu', weights_only=False)
                if isinstance(batch_data, Data):
                    batch_data = [batch_data]
                # Cache management
                if len(self._cache) >= self._cache_max:
                    oldest = next(iter(self._cache))
                    del self._cache[oldest]
                self._cache[batch_file] = batch_data
            except Exception as e:
                print(f"[Dataset] Failed to load {batch_file}: {e}")
                return None
        
        if idx < len(batch_data):
            return batch_data[idx]
        return None
    
    def __len__(self) -> int:
        return len(self._valid_ids)
    
    def __getitem__(self, idx: int) -> Optional[Data]:
        request_id = self._valid_ids[idx]
        graph_id = self._id_to_graph_id.get(request_id, request_id)
        data = self._load_graph(graph_id)
        
        if data is None:
            return None
        
        # Size filter
        num_nodes = data.x.size(0) if hasattr(data, 'x') and data.x is not None else 0
        num_edges = data.edge_index.size(1) if hasattr(data, 'edge_index') and data.edge_index is not None else 0
        
        if num_nodes > self.max_nodes or num_edges > self.max_edges:
            return None
        
        if num_nodes == 0:
            return None
        
        # Attach labels (use request_id for annotation lookup - supports chain IDs)
        mf, bp, cc = self.parser.get_labels(request_id)
        data.y_mf = mf
        data.y_bp = bp
        data.y_cc = cc
        data.graph_id = graph_id  # PDB-level ID for ESM2 lookup
        
        return data


if __name__ == '__main__':
    print("Dataset module loaded successfully.")
    print("Classes: ProteinGODataset, create_data_splits, load_split_file")
