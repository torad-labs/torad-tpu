"""One-off Linux CPU probe used for host-kv-reclaim-cycles.csv, not a serving benchmark.
From the checkout root with the project's Python and gperftools libtcmalloc.so.4:
    PYTHONPATH=. LD_PRELOAD=libtcmalloc.so.4 python reports/host-kv-reclaim-probe.py baseline
    PYTHONPATH=. LD_PRELOAD=libtcmalloc.so.4 python reports/host-kv-reclaim-probe.py fixed
Baseline loads the tier at 3300688; fixed loads the current tier. Each process runs all six cycles.
Stdout columns, in order, are those in host-kv-reclaim-cycles.csv.
"""
import ctypes, os, subprocess, sys, types, weakref
from pathlib import Path
import numpy as np
import ml_dtypes
mode = sys.argv[1]
if mode == "baseline":
    path = "models/inkling2_small/serving/tiered_kv_manager.py"
    m = types.ModuleType("baseline_tier")
    sys.modules[m.__name__] = m
    exec(compile(subprocess.check_output(["git", "show", "3300688:" + path]), path, "exec"), m.__dict__)
else:
    from models.inkling2_small.serving import tiered_kv_manager as m
assert "libtcmalloc.so" in Path("/proc/self/maps").read_text()
prop = ctypes.CDLL(None).MallocExtension_GetNumericProperty
prop.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
prop.restype = ctypes.c_int
def metric(key):
    value = ctypes.c_size_t()
    assert prop(key.encode(), ctypes.byref(value))
    return value.value
def allocs(layers):
    shape = (4, layers, 2, 1024)
    return (np.ones(shape+(128,),np.int8), np.ones(shape+(128,),np.int8),
            np.ones(shape,ml_dtypes.bfloat16), np.ones(shape,ml_dtypes.bfloat16))
fields = ("k","v","k_scales","v_scales","dspark_k","dspark_v","dspark_k_scales","dspark_v_scales")
owners = []
def track(page):
    sizes = []
    for key in fields:
        a = getattr(page,key)
        while isinstance(a.base,np.ndarray):
            a = a.base
        assert a.flags.owndata
        owners.append((a.nbytes,weakref.ref(a)))
        sizes.append(a.nbytes)
    return sum(sizes)
def sample(t,cycle,phase,reported=0):
    s = t.stats()
    rss = next(int(x.split()[1])*1024 for x in Path("/proc/self/status").read_text().splitlines() if x.startswith("VmRSS:"))
    nums = (s["host_slots_used"],s["host_only"],s["hbm_resident"],s["host_bytes_used"],
            sum(n for n,w in owners if w() is not None), reported, metric("generic.current_allocated_bytes"),
            metric("generic.heap_size"), metric("tcmalloc.pageheap_free_bytes"),
            metric("tcmalloc.pageheap_unmapped_bytes"),rss)
    print(",".join(map(str,(mode,os.getpid(),cycle,phase,*nums))),flush=True)
with m.TieredKVManagerV3(num_chips=4,page_size=1024,num_layers=8,num_kv_heads=2,head_dim=128,
                        max_hbm_pages=64,max_host_pages=8,include_dspark_global=True,
                        use_pinned_host=False) as tier:
    size=tier.host_pool.bytes_per_page
    assert size == 19169280
    src=m.KVPage(**dict(zip(fields,allocs(8)+allocs(1))))
    sequence=0
    for cycle in range(1,7):
        s=tier.stats()
        add_residents=4-(s["host_slots_used"]-s["host_only"])
        for i in range(8-s["host_slots_used"]):
            sequence+=1
            src.k.fill(sequence)
            h=sequence.to_bytes(32,"big")
            tier.insert_page(h,src)
            tier.mirror_page_async(h)
            tier.flush_d2h()
            if i>=add_residents:
                tier.demote_to_host(h)
            assert track(tier.get_page(h))==size
        s=tier.stats()
        assert (s["host_slots_used"],s["host_only"])==(8,4)
        sample(tier,cycle,"fill")
        reclaim=tier.evict_host_bytes(8*size)
        sample(tier,cycle,"evict",reclaim["bytes_freed"])
