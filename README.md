# Movie Recommendation System — EE 344
Aayush Sinha and Yash Pant

## Reproduce the final submission
Python 3.10+ is required. From this directory:

```sh
python -m pip install -r requirements.txt
python run_project.py --repo-url https://github.com/AayushAryamanSinha/EE344-Movie-Recommendation-System
```

Replace the URL if the actual public repository has a different name. The command uses the included MovieLens Latest Small data (or downloads it if missing), executes the notebook, saves numerical outputs and plots, and regenerates the five-page PDF report (11pt, one-inch margins). If downloading fails, manually download https://files.grouplens.org/datasets/movielens/ml-latest-small.zip and extract it into `data/` so `data/ml-latest-small/ratings.csv` and `movies.csv` exist. Do not submit the synthetic demonstration as MovieLens results.

## Results
The executed notebook uses the real MovieLens Latest Small dataset (100,836 ratings). Held-out RMSE: baseline 0.9698, collaborative filtering 0.8892, matrix factorization 0.8706. Validation selected four latent factors. The included data files are redistributed under the original GroupLens research license in `data/ml-latest-small/README.txt`; see Harper and Konstan (2015), doi:10.1145/2827872.

## Files
- `recommender.py`: movie-average baseline, user-based cosine collaborative filtering, regularized matrix factorization and genre-aware ranking.
- `experiment_template.ipynb`: clean notebook template; `experiments.ipynb`: executed notebook.
- `run_project.py`: end-to-end experiment and report pipeline.
- `make_report.py`: editable PDF report generator.
- `results/`: numerical outputs and figures from the most recent run.
- `report.pdf`: five-page report.

MovieLens is provided by GroupLens Research; the included ratings and movie metadata retain the original license. See https://grouplens.org/datasets/movielens/.
