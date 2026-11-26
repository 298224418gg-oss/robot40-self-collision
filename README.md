# Robot40 self-collision detection

Course project by Jinhong Wang. The study combines exploratory data analysis and binary classification. It examines Fourier positional encoding, validation-based decision thresholds, and matched MLP design comparisons.

## Data

The four `robot40_*.zip` archives contain the released Robot40 1M train, validation and test CSVs and the Robot40 2M test CSV used in the report. Each CSV is preserved byte-for-byte. The names 1M and 2M identify the source dataset variants. The 2M test split has 400,000 poses. The dataset manifest records the source download URLs and SHA-256 digests. The authors are Bartłomiej Kulecki and Dominik Belter. [Mendeley Data, DOI 10.17632/5xkxwbc6wr.1](https://data.mendeley.com/datasets/5xkxwbc6wr/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The associated paper is [Kulecki and Belter (2025)](https://doi.org/10.2478/fcds-2025-0015).

## Verify the reported results

```shell
python unpack_data.py
python verify_results.py
```

The first command restores the dataset CSVs and records from `saved_results.zip` to their working directories. The second command checks the headline counts and recomputes paired-seed MLP means and sample standard deviations from the saved runs. `results/threshold_study/` contains the RQ1 baseline table, the frozen RQ2 cutoffs and test confusion counts, and the joint-space error bins. The three follow-up result directories contain the model-selection and threshold-selection logs, protocols, per-seed results and checkpoints for RQ3.

## Re-evaluate or retrain

Use Python 3.12 and install `requirements.txt`. The saved checkpoints and logs support re-evaluation. Write outputs into a separate clone if you want to keep the saved experiment artifacts available for comparison.

```shell
python -m pip install -r requirements.txt
python run_threshold_study.py
python make_threshold_report.py
python evaluate_fnr_mlp.py
python evaluate_fnr_extended.py
python evaluate_mlp_capacity.py
```

For refits, the relevant training entry points are `python run_replication.py mlp`, `python run_replication.py classical`, `python train_fnr_mlp.py`, `python train_fnr_extended.py`, and `python train_fnr_extended.py --model MLP1`. Existing compatible artifacts may be reused by the runners. Full-data KNN and other fits can take substantial time. Only the 1M and 2M test data used by this report are packaged. The broader reproduction runner's other phases use extra source files.

The two test files had already supported earlier analyses in this project. The recorded cutoff and MLP selection procedures use the designated validation partitions. The results describe offline benchmark poses.
