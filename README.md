# Assistant or author? Bangladeshi students' use of ChatGPT in a two-wave, 111-country comparison

Analysis code for the article of the same title by **Siyam Ul Alam, Zannatul Ferdushie and Syeda Zakia Nayem** (Department of Educational Technology and Engineering, University of Frontier Technology, Bangladesh).

The study compares Bangladeshi university students with students in 110 other countries on how they use ChatGPT (support versus production) and what concerns them (relational versus epistemic), using a public global survey. The design is built to withstand two problems common in cross-national survey comparisons: differences in how groups use rating scales (response style) and indices built from items chosen after seeing the results (item choice). The main results are replicated on an independent earlier wave of the same survey.

> Status: manuscript under review. Citation details will be added on publication.

## What is in this repository

```
assistant-or-author/
├── notebook/
│   ├── analysis.ipynb      the full analysis, cell by cell
│   └── analysis.py         the same code as a plain Python script
├── data/
│   └── README.md           where to download the two survey files
├── outputs/
│   ├── numbers.tex         every number reported in the article (LaTeX macros)
│   ├── numbers.json        the same numbers in machine-readable form
│   ├── figures/            all figures (PDF and PNG; TikZ source for Figures 1–2)
│   └── tables/             all result tables (CSV)
├── requirements.txt
├── CITATION.cff
└── LICENSE                 MIT (code only)
```

Every number in the article is written by the notebook to `outputs/numbers.tex`, which the manuscript reads directly; no result is typed by hand.

## Data

The survey data were collected by Ravšelj, Aristovnik and colleagues and are not redistributed here. Download both files from Mendeley Data and place them in `data/` (see `data/README.md`):

- Second wave, 2024–2025 (main analysis): https://doi.org/10.17632/nv2343nwsb.1
- First wave, 2023–2024 (replication): https://doi.org/10.17632/ymg9nsn6kn.1 — save with **"wave1"** in the file name.

## How to run

```bash
pip install -r requirements.txt
cd notebook
OUT=../outputs python analysis.py          # or open analysis.ipynb and run all cells
```

A full run takes a few minutes on a laptop. On Kaggle, attach both data files as a dataset; the notebook finds them in `/kaggle/input` and writes outputs to `/kaggle/working`.

### Analysing another country

The analysis is written for any country in the survey. Change one line in Cell 1:

```python
FOCUS = "Bangladesh"
```

## Notebook structure

| Cell | Content |
|---|---|
| 1 | Setup |
| 2 | Load, clean, filter; World Bank income groups (July 2024) |
| 3 | Construct definitions (production/support tasks; relational/epistemic concerns) |
| 4 | Response style: acquiescence and extremity |
| 5 | Reliability, KMO/Bartlett, factor analysis, Tucker congruence |
| 6 | The two tilts: use and concern |
| 7 | Item-level profiles with Holm correction |
| 8 | Item-choice check: all 18,480 splits, 243-specification curve, leave-one-out |
| 9 | National versus income-level differences |
| 10 | Country ranking |
| 11 | Demographic controls |
| 12 | Respondents nested in countries: ICC, random-intercept models, country percentiles |
| 13 | Measurement invariance of the concern factors (multi-group CFA) |
| 14 | Replication in the first survey wave (2023–2024) |
| 15 | Independence of the two profiles; breadth and intensity |
| 16 | The two findings that response style produced |
| 17–18 | Outcome associations; predictors within Bangladesh |
| 19 | Sample description |
| 20–25 | Figures |
| 26 | Summary and `numbers.tex` |

## Citation

If you use this code, please cite the article (details on publication) and both datasets:

- Ravšelj, D., Aristovnik, A., Keržič, D., Tomaževič, N., Umek, L., et al. (2025). *Higher Education Students' Evolving Perceptions of ChatGPT: Global Survey Data from the Academic Year 2024–2025*. Mendeley Data. https://doi.org/10.17632/nv2343nwsb.1
- Ravšelj, D., Aristovnik, A., Keržič, D., Tomaževič, N., Umek, L., et al. (2024). *Higher Education Students' Early Perceptions of ChatGPT: Global Survey Data*. Mendeley Data. https://doi.org/10.17632/ymg9nsn6kn.1

## Contact

Siyam Ul Alam — 2002032@icte.uftb.ac.bd
