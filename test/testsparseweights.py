"""Check repeated/overlapping and disjoint efficiency variations against Eigen."""

import time
import hist
import numpy as np
import ROOT
import narf

ROOT.ROOT.EnableImplicitMT(4)
assert ROOT.gInterpreter.Declare("""
template <class T> T varied(unsigned long long n) {
  T a,b;
  a.setConstant(1.);
  b.setConstant(1.);
  int eta = n % 48;
  for (int j=0; j<12; ++j) {
    a(eta,j,0) *= 1.+(j+1)*0.03125;
    b(eta,j,n%2) *= 1.-(j+1)*0.015625;
  }
  return (n%3 ? 2. : -1.) * a * b;
}
""")
for storage, atomic in [
    (hist.storage.Double(), True),
    (hist.storage.Weight(), True),
    (hist.storage.Double(), False),
]:
    out = []
    for typ in (
        "Eigen::TensorFixedSize<double,Eigen::Sizes<48,12,2>>",
        "narf::SparseTensor<24,48,12,2>",
    ):
        df = ROOT.RDataFrame(50000).Define("x", "int(rdfentry_%103)-1")
        df = df.Define("t", f"varied<{typ}>(rdfentry_)")
        result = df.HistoBoost(
            "weights",
            [hist.axis.Integer(0, 100)],
            ["x", "t"],
            storage=storage,
            force_atomic=atomic,
        )
        start = time.perf_counter()
        out.append(result.GetValue().view(flow=True))
        print(typ, storage, atomic, time.perf_counter() - start)
    np.testing.assert_array_equal(*out)
print("sparse weights OK")
