"""Compare typed and inferred RDF Book, including deferred compilation."""

import sys
import time
import ROOT
import hist

ROOT.ROOT.EnableImplicitMT(4)
import narf.histutils as hu

if sys.argv[1] == "typed":
    import inspect

    src = inspect.getsource(hu._histo_boost).replace(
        "ROOT.narf.book_helper[type(df), type(helper)]",
        "ROOT.narf.book_helper[type(df), type(helper), *coltypes]",
    )
    namespace = vars(hu).copy()
    exec(src, namespace)
    book = namespace["_histo_boost"]
else:
    book = hu._histo_boost

df = ROOT.RDataFrame(10000).Define("x", "int(rdfentry_ % 20)")
axes = [hist.axis.Integer(0, 20)]
for n in range(20, 32):
    df = df.Define(
        f"t{n}",
        f"Eigen::TensorFixedSize<double,Eigen::Sizes<{n}>> t; t.setConstant(2.); return t;",
    )
for i in range(2):
    start = time.perf_counter()
    h = [
        book(df, f"h{n}", axes, ["x", f"t{n}"], storage=hist.storage.Double())
        for n in range(20, 32)
    ]
    booked = time.perf_counter()
    ROOT.RDF.RunGraphs(h)
    done = time.perf_counter()
    for r in h:
        assert (r.GetValue().values() == 1000.0).all()
    print(
        sys.argv[1],
        i,
        "booking",
        booked - start,
        "run",
        done - booked,
        "total",
        done - start,
    )
