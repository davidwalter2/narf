"""Compare default and contiguous recoil tensor fills in HistoBoost.

Run with setup.sh sourced and four CPUs. Each pair alternates the order.
The timer covers GetValue including copy-back, excluding booking. Synthetic
weights are dense. The first pair includes cold JIT costs.
"""

import ROOT, hist, numpy as np, time, gc

ROOT.ROOT.EnableImplicitMT(4)
import narf.histutils as hu


def trial(packed, n, bins):
    df = (
        ROOT.RDataFrame(n)
        .Define("x", f"int((rdfentry_*2654435761ULL % 1000000007ULL)%{bins})")
        .Define(
            "t",
            "Eigen::TensorFixedSize<double,Eigen::Sizes<1500>> t; for(int i=0;i<1500;++i)t(i)=1.+(i%101)*0.0001; return t;",
        )
    )
    axes = []
    cols = []
    stride = 1
    for j, d in enumerate([48, 32, 2, 3, 2, 2]):
        axes.append(hist.axis.Integer(0, d, flow=False))
        cols.append("x" + str(j))
        df = df.Define(cols[-1], f"int((x/{stride})%{d})")
        stride *= d
    r = hu._histo_boost(
        df,
        "bench",
        axes,
        cols + ["t"],
        storage=hist.storage.Double(),
        force_atomic=True,
        contiguous_tensor=packed,
    )
    t = time.perf_counter()
    h = r.GetValue()
    elapsed = time.perf_counter() - t
    v = h.view(flow=True)
    print(
        n,
        bins,
        "contiguous" if packed else "default",
        v.strides,
        round(elapsed, 4),
    )
    return v


a, b = False, True
for size in (36864,):
    for f, g in [(a, b), (b, a), (a, b), (b, a)]:
        u = trial(f, 250000, size)
        v = trial(g, 250000, size)
        assert np.array_equal(u, v)
        del u, v
        gc.collect()
