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

# Test a collection of weights and a scalar factor following the tensor.
# Integer axes exercise the atomic flat path, strings the Boost fallback.
df = (
    ROOT.RDataFrame(8)
    .Define("x", "ROOT::RVec<int>{0, 1}")
    .Define("label", 'std::string("both")')
    .Define("scale", "2.0")
    .Define(
        "weights",
        "narf::SparseTensor<2,16> a;"
        " a.setConstant(-0.25); a(15) = 3.; a(0) = 1.5; a(0) *= 2.;"
        " auto b = a; b(0) = -1.25; b(15) = -1.25;"
        " return ROOT::RVec<decltype(a)>{a, b};",
    )
)
flat = df.HistoBoost(
    "flat",
    [hist.axis.Integer(0, 2, flow=False)],
    ["x", "weights", "scale"],
    tensor_axes=[hist.axis.Integer(0, 16)],
    storage=hist.storage.Double(),
    force_atomic=True,
    contiguous_tensor=True,
)
assert not hasattr(flat, "_fill_buffer")  # Tensor flow bins prevent packing.
fallback = df.HistoBoost(
    "boost",
    [hist.axis.StrCategory(["both"])],
    ["label", "weights"],
    storage=hist.storage.Double(),
    force_atomic=True,
)
expected = np.full((2, 18), -4.0)
expected[:, [0, -1]] = 0.0
expected[0, [1, -2]] = 48.0
expected[1, [1, -2]] = -20.0
np.testing.assert_array_equal(flat.GetValue().values(flow=True), expected)
np.testing.assert_array_equal(
    fallback.GetValue().values()[0], expected[:, 1:-1].sum(axis=0) / 2
)
print("sparse weights OK")
