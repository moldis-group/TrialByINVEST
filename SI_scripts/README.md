# Heptazine: frozen and relaxed Skala examples

Python 3.11.18; CPU only. Use an existing Skala environment with the versions in requirements.txt (a version record, not a tested installation recipe).

The supplied geometry is unchanged from the original frozen calculation archive (C6N7H3). 

Set SKALA_ROOT to your installation and source activate_skala.sh. With internet access, cache the model once using `python -c 'from skala.functional import load_functional; load_functional("skala-1.1")'`. The original model was microsoft/skala-1.1, file skala-1.1-rev1.fun, revision 99b5ed87e5f69d9216e1f9e30148b922eaea1241. The loader uses the model name, not a pinned revision; verify the cached revision before comparing results. After caching, optionally export HF_HUB_OFFLINE=1.

Run `bash run.sh pbe`, `bash run.sh skala`, or `bash run.sh relaxed`. Set NTHREADS to match your allocated CPUs (default 4). Each log contains SCF iterations and final energies. No GPU or scheduler is required.

The frozen script uses only one SCF and evaluates all three frozen determinants with Skala. The relaxed script runs restricted S0 and separate unrestricted fixed-reference MOM calculations for M and T. Both reconstruct S1 = 2 M - T. A converged MOM calculation is not proof of state identity: inspect the printed spin and population diagnostics.

