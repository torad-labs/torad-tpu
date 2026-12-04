# Host KV reclaim: live buffers versus occupied slots

A cache slot was returned to the free list while the tier still owned its payload. This was reproduced under pressure in the real tier manager on CPU. It does **not** explain the whole production RSS trace: that trace ended before host-cache or physical-RAM pressure triggered reclaim.

## Equal-occupancy reproduction

Baseline: `3300688`. One fresh process per code version, six fill → pressure-evict → refill cycles within the same PID. Each fill ended with eight populated slots: four resident mirrors and four demoted, host-only pages. On eviction, the request was for eight pages. The virtual HBM limit was 64, deliberately above the number of retained pages during this finite experiment. There were no pins, snapshots, restore consumers or NVMe spills in this run.

Each global KV page included all four chips, INT8 K/V and scales, and DSpark, for **19,169,280 bytes**. The pool used NumPy on the Linux CPU build box, not TPU pinned memory. Weak references tracked the owning allocation for each of the eight arrays per page. The process also read tcmalloc's live-byte, heap-size and free-span counters and Linux RSS. The preload was Ubuntu's `libtcmalloc.so.4` (gperftools 2.15-3build1), not a claim that the production allocator has the same build or settings.

| At refill, MiB | Baseline: first → sixth | Fix: first → sixth |
|---|---:|---:|
| Charged host KV | 146.25 → 146.25 | 146.25 → 146.25 |
| Live KV backing arrays | 146.25 → 511.88 | 146.25 → 146.25 |
| Allocator live bytes, whole process | 188.75 → 554.39 | 188.74 → 188.74 |
| Process RSS | 314.03 → 679.19 | 312.91 → 313.50 |

Baseline added four uncharged pages on each pressure cycle. After the sixth eviction the counters showed zero slots, but 438.75 MiB of page data remained live. The fix evicted four host-only pages and kept the four sole restore copies charged: 73.125 MiB released and 73.125 MiB retained. RSS did not immediately fall on eviction; at the sixth eviction about 72.74 MiB was in allocator-free spans. [All 24 samples, in bytes](host-kv-reclaim-cycles.csv) · [reproduction script](host-kv-reclaim-probe.py).

## What changed

- The tier no longer moves a still-resident page's only restore data from a counted slot into an uncounted virtual HBM entry. Such a page stays charged and readable; it becomes evictable at demotion. Pinned or referenced KV pages stay protected.
- Physical RAM shortfalls must be met from released KV slots when available. Unlinking a snapshot can reduce this tier's budget, but does not pay down the physical shortfall: the prefix cache or a parked turn may still own it. No return value promises a drop in process RSS.
- The prefix cache captures the admitted snapshot under its lock and publishes that exact object after unlocking. The background writer also keeps it compact on an existing tier hit, a queued lookup and a late attachment; materialization is for restore or serialization. Before the fix, the prefix kept a 32,320-byte representation while the tier took a 345,344-byte original or freshly inflated copy. A pressure spill to NVMe restored the page and boundary after the RAM entry was gone.

## What production showed

On the observed replacement VM, 102.01 GiB of the final 160.36 GiB RSS corresponded to occupied host KV slots: 55.49 GiB in mirrors of pages still marked HBM-resident and 46.52 GiB in host-only pages. Host-only pages were already included. Prefix and tier snapshot indexes can overlap; summing them does not measure unique bytes. The provider suspended the VM, not an OOM. There is no same-PID production eviction/refill at comparable occupancy, so neither a TPU RSS plateau nor a production saving is established.

Nine related CPU suites (cache, restore, governor and permanent fast-path checks): **170 passed, 3 skipped, 3 failed**. The two snapshot compression-ratio assertions (3.10073 vs 3.5 and 0.99993 vs 1.25) and the radix snapshot-inflate event timeout also failed on untouched `3300688` with the same assertions. No TPU workload, deployment, cache setting change or new rental was used for this fix.
