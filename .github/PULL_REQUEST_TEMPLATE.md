## Summary

<!-- What changed and why? -->

## Verification

- [ ] `test_permanent_fast_path_invariants.py` passes locally
- [ ] Relevant CPU / Pallas interpret tests pass (`JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_max_isa=AVX"`)
- [ ] Cython compile check passes (if `models/inkling2_small/` or `scripts/build_binary.py` changed)
- [ ] Real-silicon TPU `v5p-8` check (`T=1.0, top_p=1.0`, if kernel or serving performance changed)

## Notes / Breaking Changes

<!-- Mention any CLI flag, checkpoint manifest, or API schema changes. -->
