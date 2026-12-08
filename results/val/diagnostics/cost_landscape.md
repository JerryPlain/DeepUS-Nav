Cost against true distance to the patient's own L4 (42 val patients, 60 states each). Each cost standardised within a patient, so a value is in units of that patient's own spread; lower should mean closer.

| cost | 0-5 | 5-10 | 10-15 | 15-20 | 20-25 | 25-30 | 30-40 | 40-55 | 55-200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| appearance |      - | -0.53(18) | -0.21(23) | -0.42(32) | -0.31(35) | -0.22(36) | -0.35(42) | -0.14(42) | +0.16(42) |
| oracle_image |      - | -0.59(18) | -0.39(23) | -0.84(32) | -0.38(35) | -0.26(36) | -0.33(42) | -0.08(42) | +0.15(42) |
| retrieval |      - | -0.79(18) | -0.79(23) | -0.97(32) | -0.95(35) | -0.74(36) | -0.67(42) | -0.53(42) | +0.36(42) |

Within-patient Spearman between cost and true distance (median across patients):

  appearance     +0.26   (p10 -0.08, p90 +0.48, n=42)
  oracle_image   +0.20   (p10 -0.11, p90 +0.45, n=42)
  retrieval      +0.65   (p10 +0.25, p90 +0.81, n=42)
