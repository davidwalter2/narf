"""An exception in the event loop has to reach python instead of being hidden by a
second run of the event loop (or by an incomplete result)."""

import ROOT

import narf

ROOT.gInterpreter.Declare(
    """
double narf_test_throw(ULong64_t entry) {
  if (entry == 5000) throw std::out_of_range("narf_test_throw");
  ++narf_test_calls();
  return entry;
}
""".replace(
        "double narf_test_throw",
        "std::atomic<int> &narf_test_calls() { static std::atomic<int> n{0}; return n; }\n"
        "double narf_test_throw",
        1,
    )
)

df = ROOT.RDataFrame(10000)
res = df.Define("x", "narf_test_throw(rdfentry_)").Sum("x")

try:
    ROOT.narf.RunGraphsWithProgressBar([df], 100, 300)
except Exception as e:
    assert "narf_test_throw" in str(e)
else:
    raise RuntimeError("the exception in the event loop was hidden")

# one pass only
assert ROOT.narf_test_calls().load() < 10000
print("ok")
