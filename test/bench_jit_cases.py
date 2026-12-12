"""Price the first and repeated booking of one or many RDF column signatures."""

import inspect
import sys
import time

import hist
import ROOT
import narf.histutils as hu

ROOT.ROOT.EnableImplicitMT(4)
ROOT.gInterpreter.ProcessLine(
    "ROOT::Detail::RDF::RDFLogChannel().SetVerbosity(ROOT::ELogLevel::kInfo);"
)
mode = sys.argv[1]
book = hu._histo_boost
if mode == "typed":
    src = inspect.getsource(book).replace(
        "ROOT.narf.book_helper[type(df), type(helper)]",
        "ROOT.narf.book_helper[type(df), type(helper), *coltypes]",
    )
    assert "*coltypes]" in src
    ns = vars(hu).copy()
    exec(src, ns)
    book = ns["_histo_boost"]
else:
    assert mode == "inferred"

df = ROOT.RDataFrame(1000).Define("x", "int(rdfentry_%10)")
for n in range(20, 33):
    df = df.Define(
        f"t{n}",
        f"Eigen::TensorFixedSize<double,Eigen::Sizes<{n}>> t; t.setConstant(2.); return t;",
    )
# Remove the cost of jitting the input columns.
df.Count().GetValue()
for case, widths in [
    ("single", [20]),
    ("reuse", [20] * 150),
    ("unique", list(range(21, 33))),
]:
    for i in range(3):
        t0 = time.perf_counter()
        rr = [
            book(
                df,
                f"h{j}",
                [hist.axis.Integer(0, 10)],
                ["x", f"t{n}"],
                storage=hist.storage.Double(),
            )
            for j, n in enumerate(widths)
        ]
        t1 = time.perf_counter()
        ROOT.RDF.RunGraphs(rr)
        t2 = time.perf_counter()
        assert all((r.GetValue().values() == 200.0).all() for r in rr)
        print(
            "BENCH", mode, case, i, "book", t1 - t0, "run", t2 - t1, "combined", t2 - t0
        )
