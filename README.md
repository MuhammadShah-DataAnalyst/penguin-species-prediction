# Penguin Species Prediction

A classification model that predicts a penguin's species (Adelie, Chinstrap or Gentoo) from its measurements, island and sex.

## Dataset
Palmer Penguins: 344 rows, 6 features, with a few missing values.

- Listed on Kaggle: https://www.kaggle.com/datasets/parulpandey/palmer-archipelago-antarctica-penguin-data
- The CSV in `data/` comes from the seaborn-data repository (https://github.com/mwaskom/seaborn-data), not from the Kaggle download. The two files may differ slightly.
- Original data: Palmer Station LTER / Dr. Kristen Gorman (CC0).

## Method
1. Check missing values and class balance
2. Stratified 80/20 train-test split
3. Fill missing values, scale numbers and one-hot encode text columns
4. Compare Logistic Regression and Random Forest with 5-fold cross-validation
5. Evaluate the better model on the test set

## Results
| Model | Cross-validation accuracy |
|---|---|
| **Logistic Regression** | **99.3%** |
| Random Forest | 98.2% |

On the test set, Logistic Regression classified all 69 penguins correctly. The test set is small and the species are well separated, so do not expect 100% on every new sample.

![Confusion matrix](results/confusion_matrix.png)

## Run it
```bash
pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

## Web app
Enter a penguin's measurements to see the predicted species, the confidence and simple reasons.

The project report is in `Penguin_Species_Report.docx`.
