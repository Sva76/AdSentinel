# Addendum 01 — the isotype inside the Body block

**Status: NOT an amendment.** The pre-registration v3.2
(`2c30d8dd43e20e01365f2e1075a2f664c3d965bd54c3c75a8470cc39e2707b9f`, frozen
2026-12-15T06:07:09Z) is unchanged and stays unchanged. This document records an
observation made **after** the freeze and **before** the full run, so that the record
shows when it was known. It changes no hypothesis, no endpoint, no decision rule and no
confirmatory test.

**Found:** 2026-12-15, between 06:11Z and 06:17Z, while reading the smoke-test output —
after the smoke test had fitted models on Tm1, and therefore too late to amend the frozen
protocol even if amending were desirable, which it is not.

---

## 1. The observation

The Body block is 9 columns: 6 physicochemical descriptors of VH and VL (lengths,
hydrophobic fractions, net charges) and a 3-column one-hot of `hc_subtype`
(IgG1 169, IgG4 46, IgG2 31). Out-of-fold Spearman, `Ridge(alpha=1.0)`, official
cluster-aware folds, one split, no seeds, no intervals:

| assay | isotype only | physicochemical only | full Body | full Body − isotype only |
|---|---|---|---|---|
| Tonset | 0.3894 | 0.0257 | 0.3919 | +0.0025 |
| Tm1 | 0.2586 | −0.1184 | 0.2591 | +0.0005 |
| Tm2 | 0.1813 | −0.0964 | 0.2641 | **+0.0828** |
| HIC | 0.0402 | 0.1869 | 0.2574 | **+0.2172** |
| PR_CHO | −0.1875 | −0.2670 | −0.1626 | +0.0249 |

## 2. What this does and does not say

**On Tonset and Tm1** the full Body block and the isotype alone agree to the third
decimal — differences of +0.0025 and +0.0005. On those two assays the six physicochemical
features add nothing detectable, and alone they are negative.

**On Tm2 this does not hold.** The residual is +0.0828, and Tm2 is a thermal assay. **On
HIC it does not hold at all** (+0.2172, where the physicochemical features carry the
signal and the isotype carries almost none).

An earlier draft of this note said the Body block's contribution on *the thermal assays*
is *entirely* the isotype. **That statement was wrong and is withdrawn.** It generalised
from Tonset and Tm1 to a third assay that contradicts it, in the same move the whole
protocol exists to prevent. The correct statement is the narrow one: on Tonset and Tm1 the
Body signal is indistinguishable from the isotype alone **in this single-split diagnostic**;
on Tm2 there is a residual that is not explained and not yet verified; on HIC the
decomposition runs the other way.

Every number above is one split of a Ridge, with no seeds, no intervals and no
multiplicity control. None of it is a result, and none of it may be quoted as one.

## 3. Consequence for reading C3

C3 is the confirmatory contrast Body ON vs OFF on Endpoint G. **Where C3 shows a Body
effect on Tonset or Tm1, it should be read as an isotype effect until shown otherwise** —
a statement about which constant-domain the molecule carries, not about its sequence
properties. On Tm2 and on the non-thermal assays no such reading is warranted on present
evidence.

This is a caveat on interpretation. It changes no decision rule, and C3's own outcome
category is determined exactly as section 0.2 of the frozen protocol specifies.

## 4. The exploratory analysis this licenses

The protocol's section 4 makes every non-confirmatory analysis exploratory, carrying
nominal intervals, no multiplicity correction and no confirmatory weight. A decomposition
of the Body block into **isotype-only**, **physicochemical-only** and **full Body**, across
all thirteen assays and all ten seeds, falls squarely inside that. It needs no amendment,
and it is reported as **post-hoc and declared after the freeze**, with this document's
timestamp beside it.

It is cheap: the Body block is 9 columns, so this is a Ridge-level analysis, not a grid
expansion. It adds no cell to the 15 and no seed to the 10.

## 5. What should have happened

This belongs in the protocol, not in an addendum. The Body block's composition is visible
in `src/adsentinel/features.py` at the commit the protocol cites, and the isotype's
predictive power on the thermal assays was measured earlier in this project
(Tonset +0.389, Tm1 +0.259, Tm2 +0.180). Both facts were available before the freeze and
were not connected. Recording the miss, with its time, is the only part of it that can
still be done properly.
