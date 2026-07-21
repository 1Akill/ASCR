# Step 7 — Articulate the Delta

Timestamp: 2026-07-14T14:39:05.480488+00:00

## Delta

> Unlike Ren et al.'s validation-loss meta-reweighting and Zhou et al.'s detector-guided synthesis of adversarial negatives, NTIS assigns each existing synthetic positive a cross-fitted two-coordinate influence vector at a locked FROC operating point and admits it only when lesion utility improves without increasing real-normal tail CVaR.

## Verdict

**Level 3 — Medium Overlap.** The closest mechanism is validation-gradient reweighting, while the closest problem/domain work generates or replays false-positive negatives. The combination is defensible only if the two-coordinate influence and its causal negative control are load-bearing; a generic weighted-ASCR implementation would be incremental.
