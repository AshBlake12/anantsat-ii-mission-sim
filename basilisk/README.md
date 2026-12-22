# basilisk/

The simulator. See the [top-level README](../README.md) for installing, running, the outputs,
faults and the flight-plan check, and [`docs/governing_equations.md`](../docs/governing_equations.md)
for the equations.

| file | what it is |
|---|---|
| `run.py` | command line: runs a scenario from `config/sim.cfg`, writes the outputs and the viewer file |
| `verify_flightplan.py` | checks a run against the PDR v2 flight plan |
| `requirements.txt` | Python packages (Basilisk 2.12.2, numpy) |
| `anant_bsk/` | the package; `anant_bsk/__init__.py` lists its modules in the order the data flows |
