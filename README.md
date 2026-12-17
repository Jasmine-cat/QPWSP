# QPWSP

Code for *Leak-Localization-Oriented Pressure Sensor Placement in Water Distribution Networks Using QUBO and Hydraulically Informed Graph Neural Optimization*. HIGNO uses attributed network graphs and a hydraulic-response QUBO to select pressure sensors. The selected layouts are evaluated by residual-dictionary matching.

Start with [Hanoi](#quick-start) to try the workflow. For an independent check of a manuscript example, use [CY-DMA](#reproduce-the-cy-dma-layout-evaluation) to reproduce the evaluation of the representative sensor layouts in Fig. 4.

## Quick start

Install the project with Python 3.10 or newer. You can also use `conda env create -f environment.yml`.

```sh
python -m pip install -e .
```

Save a compatible input as `data/networks/Hanoi.inp`. The [network inventory](data/benchmark_inputs.csv) gives the filenames, source collections and SHA-256 fingerprints of the benchmark input files. Collection links identify the source family. Use the fingerprint to check a particular download. The Minitown entry identifies the archived input by filename and checksum. Its upstream download location has not been verified.

```sh
python run.py prepare --nets Hanoi
python run.py assets --nets Hanoi
python run.py compare --nets Hanoi --budget 3 --cpu
python render_paper.py
```

The first three commands generate features and hydraulic assets locally, then fit and score one layout per optimizer with the example settings. `--cpu` selects CPU execution and requests one compute thread. The values in [the example profile](configs/base.yaml) are starter settings for new runs. Create a copy and pass `--config` for your own settings. Use fresh output directories when repeating a run. `python run.py --help` lists the available options.

## Additional workflows

```sh
python run.py objective --nets Hanoi --budget 3 --cpu
python run.py ablation --nets Hanoi --budget 3 --cpu
python run.py demand-shift --nets CY_DMA --layout examples/cy_dma_layout.csv --shifted-assets-dir path/to/shifted-assets
```

The objective command runs MVC and H-response with HIGNO and compares MVC, IT and H-response with deterministic forward selection. IT uses the nominal H responses over all candidate leak locations at the reference demand, binned separately for each sensor. The ablation command applies the component switches of V1–V9 to the chosen example settings.

The demand-shift command accepts one fixed layout and user-prepared nominal and shifted R/S files. To generate an illustrative shifted condition from a prepared network, add `--demand-multiplier 1.05` and choose a fresh shifted-assets directory. This changes background demands uniformly and reuses the nominal leak-demand levels. Use the same candidate junctions and leak-demand pairs and magnitudes in both files. Generate the shifted observations with a leak-free baseline for the shifted operating condition. The command evaluates the same shifted observations with both dictionaries on shared valid cases. The layout can be a generated NPZ or a CSV containing the node ID and binary selection for each candidate.

## Reproduce the CY-DMA layout evaluation

Put the benchmark file at `data/networks/CY_DMA.inp` (or pass it with `--inp`). Then run:

```sh
python run.py reproduce-cy-dma
```

The command checks the input fingerprint, generates the nominal evaluation assets in a temporary local directory, and scores the two Fig. 4 layouts. The four classical optimizers share one layout in that figure. For this case, the simulated leak increment is added to the junction's existing demand category. The command checks SR, MRR, TE and ETE against the [fixed-layout reference](examples/cy_dma_fig4_reference.json) over 540 cases and prints the results.

## Manuscript examples

- [CY-DMA layout](examples/cy_dma_layout.csv) provides the binary HIGNO layout shown in Fig. 4. [CY-DMA scores](examples/cy_dma_scores.json) give the reported network-level mean scores for HIGNO across runs.
- `python render_paper.py` renders Tables 3, S4 and S5 and redraws the weighted comparison in Fig. 3 from the displayed manuscript values. These files can be generated without hydraulic inputs.

The manuscript's timing comparison used a single CPU thread per run and a time allowance for each network based on the mean HIGNO runtime. The classical optimizers could use the remaining time for additional search. Table S5 presents the recorded best binary energies at three fractions of this allowance. For HIGNO, checkpoint records can include temporary top-K projections during the continuous stage. HIGNO selects its final deployment from the hard top-K stage. The quick-start comparison uses the example stopping rules.

See [CITATION.cff](CITATION.cff) for citation information.
