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
