"""A failed ROOT loop must propagate its exception without a second pass."""

import tempfile
import unittest
from pathlib import Path

import ROOT

import narf


class EventLoopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ROOT.gInterpreter.Declare(
            """
            namespace narf_test {
                std::atomic<unsigned int> failures{0};
                unsigned int failure_count() { return failures.load(); }

                double weight(ULong64_t entry) {
                    if (entry == 5000) {
                        ++failures;
                        throw std::out_of_range("narf test failure");
                    }
                    return 1.;
                }
            }
            """
        )

    def test_progress_helpers(self):
        for nodes in (False, True):
            for fail in (False, True):
                with self.subTest(nodes=nodes, fail=fail):
                    df = ROOT.RDataFrame(10000)
                    if nodes:
                        # Match the explicit RNode vector in flow_training_snapshot.py.
                        source = df.Filter("rdfentry_ % 2 == 0")
                        graphs = ROOT.std.vector("ROOT::RDF::RNode")()
                        graphs.push_back(ROOT.RDF.AsRNode(source))
                        run = ROOT.narf.RunNodesWithProgressBar
                    else:
                        source = df
                        graphs = [df]
                        run = ROOT.narf.RunGraphsWithProgressBar

                    expr = "narf_test::weight(rdfentry_)" if fail else "1."
                    total = source.Define("weight", expr).Sum("weight")
                    if fail:
                        # Count the offending entry itself, independent of thread order.
                        before = ROOT.narf_test.failure_count()
                        with self.assertRaisesRegex(Exception, "narf test failure"):
                            run(graphs, 100, 300)
                        self.assertEqual(ROOT.narf_test.failure_count() - before, 1)
                    else:
                        run(graphs, 100, 300)
                        # GetValue would run an unexecuted graph and mask a regression.
                        self.assertTrue(total.IsReady())
                        self.assertEqual(total.GetValue(), 5000 if nodes else 10000)

    def test_missing_luminosity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "data.root")
            df = ROOT.RDataFrame(2).Define("run", "1u").Define("luminosityBlock", "2u")
            df.Snapshot("Events", path, ["run", "luminosityBlock"])
            csv = Path(tmp) / "lumi.csv"
            csv.write_text("# source\n#run:fill,ls,recorded(/fb)\n1:1,1:1,1.0\n")
            data = narf.Dataset("data", [path], is_data=True, lumi_csv=str(csv))

            def build(events, dataset):
                return [], (events.Sum("run"), events.Count())

            # The lumi helper marks even a failed lookup as seen. A retry
            # would silently yield zero instead of reporting the missing row.
            with self.assertRaisesRegex(RuntimeError, "luminosity loop") as exc:
                narf.build_and_run([data], build, lumi_tree="Events")
            self.assertIn("lumi not found", str(exc.exception.__cause__))

    def test_build_and_run(self):
        def build(df, dataset):
            expr = "narf_test::weight(rdfentry_)" if dataset.name == "bad" else "1."
            return [], (df.Define("weight", expr).Sum("weight"), df.Count())

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "events.root")
            ROOT.RDataFrame(10000).Define("x", "1").Snapshot("Events", path, ["x"])
            result = narf.build_and_run([narf.Dataset("good", [path])], build)
            self.assertEqual(result["good"]["event_count"], 10000)
            self.assertEqual(result["good"]["weight_sum"], 10000)

            before = ROOT.narf_test.failure_count()
            with self.assertRaisesRegex(RuntimeError, "event loop was interrupted") as exc:
                narf.build_and_run([narf.Dataset("bad", [path])], build)
            self.assertIn("narf test failure", str(exc.exception.__cause__))
            self.assertEqual(ROOT.narf_test.failure_count() - before, 1)


if __name__ == "__main__":
    unittest.main()
