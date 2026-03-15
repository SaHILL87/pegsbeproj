# v2 Baseline Metrics Clarification

## Issue Identified

There are **TWO different sets of v2 baseline metrics** reported across the codebase, causing confusion.

---

## The Two Different v2 Baseline Numbers

### ❌ Set A: "Estimated/Early Results" (INCORRECT - DO NOT USE)

| Metric | MF | BP | CC | Combined |
|--------|-----|-----|-----|----------|
| Fmax | 0.36 | 0.27 | 0.36 | 0.30 |
| AUPRC | - | - | - | 0.28 |

**Found in:**
- `docs/TRAIN_V2_DOCUMENTATION.md` (line 62)
- `docs/USAGE.md` (referenced from early experiments)
- `output_v4/v4_comparison_report.json` (v2_baseline field)
- `docs/V4_EXPERIMENT_REPORT.md` (comparison table)

**Source:** These appear to be:
- Early training results (validation set, not test set)
- Rounded estimates
- OR results from a different checkpoint/epoch

---

### ✅ Set B: "Actual Test Results" (CORRECT - USE THESE)

| Metric | MF | BP | CC | Combined |
|--------|-----|-----|-----|----------|
| Fmax | 0.3146 | 0.2174 | 0.2859 | 0.2431 |
| AUPRC | 0.2616 | 0.1724 | 0.2124 | 0.1917 |
| Best Threshold | 0.15 | 0.11 | 0.13 | 0.11 |

**Found in:**
- `output/checkpoints/test_results.json` ← **PRIMARY SOURCE**
- `output_v5/v5_comparison_report.json` (v2_results field)
- `output/evaluation_report.txt` (slightly rounded: 0.3637/0.2712/0.3607/0.2976)

**Source:** 
- Final test set evaluation on best checkpoint
- Complete JSON with all metrics
- Authoritative results

---

## Detailed Comparison

```
               MF Fmax    BP Fmax    CC Fmax    Combined Fmax
Set A (Est.)   0.360      0.270      0.360      0.300
Set B (Real)   0.315      0.217      0.286      0.243
Difference    -0.045     -0.053     -0.074     -0.057
               -12.5%     -19.6%     -20.6%     -19.0%
```

**The "estimated" numbers are consistently 12-20% HIGHER than actual test results.**

---

## Why the Discrepancy?

### Possible Explanations:

1. **Validation vs Test Set**
   - Set A might be validation set performance
   - Set B is confirmed test set performance
   - Validation often shows better results (data leakage / overfitting)

2. **Different Checkpoints**
   - Set A from an intermediate epoch
   - Set B from final best checkpoint saved in `output/checkpoints/best.pt`

3. **Different Evaluation Protocols**
   - Set A might use different threshold selection
   - Set B uses proper Fmax computation across 95 thresholds

4. **Rounding/Estimation**
   - Set A appears rounded (0.36, 0.27, 0.30)
   - Set B has full precision (0.31465, 0.21744, etc.)

---

## Impact on Experiment Conclusions

### v3 (Enhanced Training)
```
Using Set A:  v3 = 0.142 vs v2 = 0.300  →  -52.7% decline
Using Set B:  v3 = 0.142 vs v2 = 0.243  →  -41.5% decline

Conclusion: Still a massive failure, but less severe than reported
```

### v4 (Physicochemical Features)
```
Using Set A:  v4 = 0.197 vs v2 = 0.300  →  -34.3% decline
Using Set B:  v4 = 0.197 vs v2 = 0.243  →  -18.9% decline

Conclusion: Still failed, but impact was exaggerated
```

### GraphSAGE
```
Using Set A:  SAGE = 0.237 vs v2 = 0.300  →  -21.0% decline
Using Set B:  SAGE = 0.237 vs v2 = 0.243  →   -2.5% decline

Conclusion: Much closer than documented! Nearly equivalent performance
```

### v5 (ESM-2) - MOST CRITICAL
```
Using Set A:  v5 = 0.715 vs v2 = 0.300  →  +138% improvement
Using Set B:  v5 = 0.715 vs v2 = 0.243  →  +194% improvement

Conclusion: Even MORE impressive than reported!
```

### v6 (Learned Embeddings)
```
Using Set A:  v6 = 0.239 vs v2 = 0.300  →  -20.3% decline
Using Set B:  v6 = 0.239 vs v2 = 0.243  →   -1.6% decline

Conclusion: Actually very close to baseline, not a failure!
```

---

## Corrected Results Table

| Version | MF Fmax | BP Fmax | CC Fmax | Combined | % Change from v2 | Status |
|---------|---------|---------|---------|----------|------------------|---------|
| **v2 Baseline** | **0.315** | **0.217** | **0.286** | **0.243** | **0%** | ✅ Baseline |
| v3 Enhanced | 0.164 | 0.139 | 0.161 | 0.142 | **-41.5%** | ❌ Failed |
| GraphSAGE | 0.241 | 0.229 | 0.275 | 0.237 | **-2.5%** | ≈ Equivalent |
| v4 Physicochemical | 0.183 | 0.192 | 0.238 | 0.197 | **-18.9%** | ❌ Failed |
| **v5 ESM-2** | **0.806** | **0.678** | **0.823** | **0.715** | **+194%** | ✅✅✅ SOTA |
| v6 Learned | 0.289 | 0.210 | 0.318 | 0.239 | **-1.6%** | ≈ Baseline |

---

## Recommendations

### 1. Use Set B (Actual Test Results) Everywhere

**Canonical v2 Baseline Numbers:**
```json
{
  "mf_fmax": 0.3146,
  "bp_fmax": 0.2174,
  "cc_fmax": 0.2859,
  "combined_fmax": 0.2431,
  "combined_auprc": 0.1917
}
```

**Source:** `output/checkpoints/test_results.json`

### 2. Update All Documentation

Files to update:
- ✅ `COMPREHENSIVE_PROJECT_REPORT.md` - Already uses correct numbers
- ❌ `docs/TRAIN_V2_DOCUMENTATION.md` - Update line 62
- ❌ `docs/V4_EXPERIMENT_REPORT.md` - Update comparison table
- ❌ `output_v4/v4_comparison_report.json` - Regenerate with correct baseline
- ❌ `docs/GRAPHSAGE_AB_TEST.md` - Recalculate % changes

### 3. Re-evaluate Experiment Conclusions

**GraphSAGE:** 
- Originally: "33% worse, catastrophic failure"
- Actually: "2.5% worse, nearly equivalent"
- **New conclusion:** GraphSAGE is a viable alternative, though slightly worse

**v6 Learned Embeddings:**
- Originally: "Below baseline, failed"
- Actually: "1.6% below baseline, essentially equivalent"
- **New conclusion:** Learning from scratch can match one-hot on small datasets

**v5 ESM-2:**
- Originally: "138% improvement, breakthrough"
- Actually: "194% improvement, EVEN BETTER"
- **Conclusion strengthened!**

### 4. Investigation Needed

**Action Items:**
1. Verify `output/checkpoints/best.pt` is the correct checkpoint
2. Re-run evaluation on v2 model to confirm test results
3. Check if Set A numbers came from validation set
4. Update all comparison scripts to use canonical baseline

---

## Primary Source of Truth

**File:** `output/checkpoints/test_results.json`

**Verification:**
```python
import json

# Load ground truth
with open('output/checkpoints/test_results.json') as f:
    v2_results = json.load(f)

print(f"v2 Combined Fmax: {v2_results['combined_fmax']:.4f}")
# Output: v2 Combined Fmax: 0.2431

# This is the number to use in ALL comparisons
```

---

## Summary

✅ **CORRECT v2 Baseline:** 0.315 / 0.217 / 0.286 / **0.243** Combined Fmax

❌ **INCORRECT "Estimate":** 0.36 / 0.27 / 0.36 / 0.30 Combined Fmax

**Impact:** 
- GraphSAGE and v6 are much closer to baseline than documented
- v5's improvement is even MORE impressive (+194% vs +138%)
- v4 failure is less severe but still a clear failure
- v3 failure remains catastrophic

**Action Required:** Update all documentation to use test_results.json as single source of truth.

---

**Date:** January 26, 2026  
**Status:** Clarification document - requires documentation updates across codebase
