# V4C Closed-loop Summary

## Direction correctness

- A0-only alpha < 0.5: 0/9
- A3-only alpha > 0.5: 0/9

## Mean alpha

- Mean alpha on A0-only samples: 0.681498
- Mean alpha on A3-only samples: 0.364653
- Mean alpha on Tail targets: 0.495035
- Mean alpha on Mid targets: 0.501972
- Mean alpha on Head targets: 0.515219

## Hit@20 delta vs Static Fusion, percentage points

- Tail: mean=0.024619 pp, positive=6/9, zero=2/9, negative=1/9
- Mid: mean=0.066292 pp, positive=9/9, zero=0/9, negative=0/9
- Head: mean=-0.098035 pp, positive=2/9, zero=0/9, negative=7/9
- A0-only: mean=-7.561103 pp, positive=0/9, zero=0/9, negative=9/9
- A3-only: mean=0.904309 pp, positive=4/9, zero=0/9, negative=5/9

## Mean change from V4B to V4C

- A0-only alpha: 0.169373
- A3-only alpha: -0.194857
- A0-only Hit@20 delta: -4.123359
- A3-only Hit@20 delta: -1.176592
- Head Hit@20 delta: -0.023608

## Decision

V4C does not yet repair the asymmetric routing reliably. Do not change multiple components at once; first inspect per-epoch A0dir/A3dir diagnostics, then increase direction_beta or A0-side weight.
Current mean A0-only delta is -7.561103 pp and A3-only delta is 0.904309 pp.
