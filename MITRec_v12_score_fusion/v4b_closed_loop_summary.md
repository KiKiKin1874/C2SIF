# V4B Closed-loop Summary

## Direction correctness

- A0-only alpha < 0.5: 3/9
- A3-only alpha > 0.5: 9/9

## Mean alpha

- Mean alpha on A0-only samples: 0.512125
- Mean alpha on A3-only samples: 0.559510
- Mean alpha on Tail targets: 0.498577
- Mean alpha on Mid targets: 0.507354
- Mean alpha on Head targets: 0.509940

## Hit@20 delta vs Static Fusion, percentage points

- Tail: mean=0.037377 pp, positive=6/9, zero=2/9, negative=1/9
- Mid: mean=0.069603 pp, positive=7/9, zero=0/9, negative=2/9
- Head: mean=-0.074427 pp, positive=1/9, zero=0/9, negative=8/9
- A0-only: mean=-3.437744 pp, positive=0/9, zero=0/9, negative=9/9
- A3-only: mean=2.080901 pp, positive=7/9, zero=0/9, negative=2/9

## Paper-safe conclusion

CAGate-V4B consistently assigns larger A3 weights on A3-only samples, showing that the complementary supervision helps the gate capture part of the A3-side complementary signal. However, the gate does not consistently assign smaller A3 weights on A0-only samples, and A0-only Hit@20 often decreases. Therefore, V4B should be described as a dynamic correction mechanism that is more effective for A3-side complementary candidates and Tail/Mid groups, rather than a fully symmetric expert selector.