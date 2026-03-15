"""
GO Annotations Analysis Script

Analyzes the nrPDB-GO annotation file to show:
- Total unique GO terms per ontology (MF, BP, CC)
- Data distribution across PDB chains
- Most common GO terms
"""

from collections import Counter
import os

def analyze_go_annotations(filepath):
    """Analyze GO annotations from the TSV file."""
    
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Parse header info (GO terms defined in the vocabulary)
    mf_terms = lines[1].strip().split('\t')
    bp_terms = lines[5].strip().split('\t')
    cc_terms = lines[9].strip().split('\t')

    print('=' * 70)
    print('GO TERMS ANNOTATION ANALYSIS')
    print('=' * 70)
    print(f'\n📊 Total Unique GO Terms in Vocabulary:')
    print(f'   ├── Molecular Function (MF): {len(mf_terms):,} terms')
    print(f'   ├── Biological Process (BP): {len(bp_terms):,} terms')
    print(f'   ├── Cellular Component (CC): {len(cc_terms):,} terms')
    print(f'   └── TOTAL: {len(mf_terms) + len(bp_terms) + len(cc_terms):,} terms')

    # Parse data rows (starting from line 13, index 13)
    data_lines = lines[13:]
    print(f'\n📁 Total annotated PDB chains: {len(data_lines):,}')

    # Count GO term occurrences per ontology
    mf_counts = Counter()
    bp_counts = Counter()
    cc_counts = Counter()

    chains_with_mf = 0
    chains_with_bp = 0  
    chains_with_cc = 0
    
    mf_per_chain = []
    bp_per_chain = []
    cc_per_chain = []

    for line in data_lines:
        parts = line.strip().split('\t')
        if len(parts) >= 4:
            mf = [t for t in parts[1].split(',') if t]
            bp = [t for t in parts[2].split(',') if t]
            cc = [t for t in parts[3].split(',') if t] if len(parts) > 3 else []
            
            if mf: 
                chains_with_mf += 1
                mf_counts.update(mf)
                mf_per_chain.append(len(mf))
            if bp: 
                chains_with_bp += 1
                bp_counts.update(bp)
                bp_per_chain.append(len(bp))
            if cc: 
                chains_with_cc += 1
                cc_counts.update(cc)
                cc_per_chain.append(len(cc))

    print(f'\n📈 Chains with annotations:')
    print(f'   ├── MF annotations: {chains_with_mf:,} ({100*chains_with_mf/len(data_lines):.1f}%)')
    print(f'   ├── BP annotations: {chains_with_bp:,} ({100*chains_with_bp/len(data_lines):.1f}%)')
    print(f'   └── CC annotations: {chains_with_cc:,} ({100*chains_with_cc/len(data_lines):.1f}%)')

    print(f'\n📊 Total GO term occurrences (with duplicates across chains):')
    print(f'   ├── MF: {sum(mf_counts.values()):,}')
    print(f'   ├── BP: {sum(bp_counts.values()):,}')
    print(f'   └── CC: {sum(cc_counts.values()):,}')

    print(f'\n🔢 Unique GO terms actually used in annotations:')
    print(f'   ├── MF: {len(mf_counts):,}')
    print(f'   ├── BP: {len(bp_counts):,}')
    print(f'   └── CC: {len(cc_counts):,}')

    # Average terms per chain
    print(f'\n📉 Average GO terms per annotated chain:')
    print(f'   ├── MF: {sum(mf_per_chain)/len(mf_per_chain):.1f} terms/chain')
    print(f'   ├── BP: {sum(bp_per_chain)/len(bp_per_chain):.1f} terms/chain')
    print(f'   └── CC: {sum(cc_per_chain)/len(cc_per_chain):.1f} terms/chain')

    print(f'\n🏆 Top 15 Most Common GO Terms:')
    
    print('\n── Molecular Function (MF) ──')
    for i, (term, count) in enumerate(mf_counts.most_common(15), 1):
        print(f'   {i:2}. {term}: {count:,} occurrences')

    print('\n── Biological Process (BP) ──')
    for i, (term, count) in enumerate(bp_counts.most_common(15), 1):
        print(f'   {i:2}. {term}: {count:,} occurrences')

    print('\n── Cellular Component (CC) ──')
    for i, (term, count) in enumerate(cc_counts.most_common(15), 1):
        print(f'   {i:2}. {term}: {count:,} occurrences')

    # Distribution of label counts
    print(f'\n📊 Label Count Distribution:')
    print(f'\n   MF labels per chain:')
    print(f'      Min: {min(mf_per_chain)}, Max: {max(mf_per_chain)}, Median: {sorted(mf_per_chain)[len(mf_per_chain)//2]}')
    
    print(f'\n   BP labels per chain:')
    print(f'      Min: {min(bp_per_chain)}, Max: {max(bp_per_chain)}, Median: {sorted(bp_per_chain)[len(bp_per_chain)//2]}')
    
    print(f'\n   CC labels per chain:')
    print(f'      Min: {min(cc_per_chain)}, Max: {max(cc_per_chain)}, Median: {sorted(cc_per_chain)[len(cc_per_chain)//2]}')

    print('\n' + '=' * 70)
    print('Analysis Complete!')
    print('=' * 70)


if __name__ == '__main__':
    # filepath = 'annotations/nrPDB-GO_2019.06.18_annot.tsv'
    filepath = 'annotations/nrSwiss-Model-GO_annot.tsv'
    
    if os.path.exists(filepath):
        analyze_go_annotations(filepath)
    else:
        print(f"Error: File not found at {filepath}")
        print("Please run this script from the be-project directory.")
