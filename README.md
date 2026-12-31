# narf
narf is not an rdf framework

## Instructions:

Easiest way to get an appropriate build of ROOT and other dependencies is to use the singularity image:
```bash
singularity run /cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/bendavid/cmswmassdocker/wmassdevrolling\:latest
```

Setup the environment (just adds narf to PYTHONPATH)
```bash
source setup.sh
```

Run the example
```bash
python test.py
```

## ROOT event loops

Use `ROOT.narf.RunGraphsWithProgressBar` for data frames. For a vector of
`ROOT::RDF::RNode`, update calls to `ROOT.narf.RunNodesWithProgressBar`.
Separate entry points prevent PyROOT from trying another overload after a
C++ exception and processing a partially filled graph twice. Discard all
results if the event loop raises an exception.

## Tensor histogram fills

`HistoBoost` accepts one tensor weight column, optionally multiplied by
scalar weights. The flat fill path lets ROOT compile column types together
when the graph runs. Include the first event loop when timing graph setup.

For large dense variations such as recoil weights, pass
`contiguous_tensor=True` to stage the tensor elements together. Staging
applies to atomic flat fills of up to 512 MiB with no tensor-axis flow
bins. Other bookings use the ordinary layout. The first call to
`GetValue()` copies a staged result to the public histogram layout and
releases the temporary buffer. Allow room for both during that copy.

Use `narf::SparseTensor<Capacity, Dims...>` for a common weight with a few
varying elements. Set the baseline with `setConstant`, then assign absolute
weights by index. Capacity must cover the union of modified indices across
factors in a product. Invalid indices and capacity overflow raise exceptions.
The histogram still contains every variation. Weighted storage computes
each variation's own squared weight. This is independent of `SparseStorage`,
which stores sparse histogram bins and does not accept tensor weights.

Run `python3 test/testfillflat.py` and `python3 test/testsparseweights.py`
after sourcing `setup.sh` to compare the layouts and weights.
