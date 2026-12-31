"""Compare direct and staged tensor fills, including materialization and flow bins."""

import gc
import time

import hist
import numpy as np
import ROOT

import narf  # noqa: F401

ROOT.ROOT.EnableImplicitMT(4)


def run(n, bins, width, kind, packed):
    df = ROOT.RDataFrame(n).Define(
        "x", f"int((rdfentry_*2654435761ULL % 1000000007ULL)%{bins})"
    )
    if kind == "sparse":
        expr = (
            "narf::SparseTensor<12,48,12,2> t;"
            "for(int i=0;i<12;++i) t(rdfentry_%48,i,rdfentry_%2)=1.0625; return t;"
        )
    else:
        expr = (
            f"Eigen::TensorFixedSize<double,Eigen::Sizes<{width}>> t;"
            f"for(int i=0;i<{width};++i) t(i)=1.+(i%61)*0.015625; return t;"
        )
    df = df.Define("t", expr)
    axes = [hist.axis.Integer(0, bins, flow=False)]
    storage = hist.storage.Weight() if kind == "weight" else hist.storage.Double()
    start = time.perf_counter()
    r = df.HistoBoost(
        "test", axes, ["x", "t"], storage=storage, contiguous_tensor=packed
    )
    assert ("_fill_buffer" in vars(r)) == packed
    booked = time.perf_counter()
    ROOT.RDF.RunGraphs([r])
    filled = time.perf_counter()
    v = r.GetValue().view(flow=True)
    done = time.perf_counter()
    return v, (booked - start, filled - booked, done - filled, done - start)


for width, kind, bins, n in [
    (2, "dense", 36864, 500000),
    (6, "dense", 36864, 500000),
    (60, "dense", 36864, 500000),
    (60, "dense", 36864, 3000),
    (60, "weight", 36864, 100000),
    (1500, "dense", 1024, 40000),
    (1500, "dense", 12000, 4000),
    (1500, "dense", 12000, 100000),
    (1152, "sparse", 12000, 200000),
]:
    samples = {False: [], True: []}
    for i in range(5):
        outputs = []
        for packed in (False, True) if i % 2 == 0 else (True, False):
            values, timings = run(n, bins, width, kind, packed)
            outputs.append(values)
            if i:
                samples[packed].append(timings)
        np.testing.assert_array_equal(*outputs)
        del outputs, values
        gc.collect()
    direct, staged = [np.median(samples[k], axis=0) for k in (False, True)]
    print(
        width,
        kind,
        bins,
        n,
        "direct",
        direct,
        "packed",
        staged,
        "ratio",
        direct[-1] / staged[-1],
    )
