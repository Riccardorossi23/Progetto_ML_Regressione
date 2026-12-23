# House Price Prediction

## 1. Panoramica del progetto

Questo progetto utilizza il Machine Learning per prevedere il prezzo di vendita delle case a partire dalle loro caratteristiche, come dimensioni, qualità, anno di costruzione e quartiere.

Copre un workflow di regressione completo: esplorazione dei dati, preprocessing, training dei modelli, valutazione, confronto e salvataggio del modello finale.

## 2. Obiettivo

È un problema di **regressione** supervisionata: il valore da prevedere è un numero continuo, cioè il prezzo di una casa.

Variabile target: `SalePrice`

## 3. Dataset

Il dataset, `train.csv`, descrive case situate ad Ames.

- 1.460 righe e 81 colonne
- 80 colonne di input (37 numeriche e 43 categoriche) e 1 target, `SalePrice`
- 19 colonne di input contengono missing values

Il significato di ogni feature è descritto in `data_description.txt`.

I file del dataset non sono inclusi in questo repository. Per eseguire il progetto, scaricali e inseriscili entrambi nella cartella `data/`.

Dataset source: [Kaggle - House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)

## 4. Tecnologie

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Google Colab

## 5. Workflow del progetto

```text
Dataset
→ EDA
→ Feature selection (X e y)
→ Missing values
→ Feature numeriche/categoriche
→ Preprocessing
→ Train/Test Split
→ Linear Regression
→ Random Forest
→ Valutazione
→ Confronto dei modelli
→ Pipeline finale
→ Salvataggio del modello
→ Caricamento del modello
```

Tutte le colonne tranne il target vengono usate come feature di input. I dati sono divisi in 80% training e 20% test, con `random_state=0`.

## 6. Preprocessing

- **Feature numeriche:** i missing values vengono sostituiti con la mediana.
- **Feature categoriche:** i missing values vengono sostituiti con il valore più frequente, poi le categorie vengono convertite in numeri con `OneHotEncoder`.
- **`ColumnTransformer`** applica la trasformazione corretta a ogni gruppo di colonne.
- **`Pipeline`** collega i passaggi, in modo che vengano eseguiti sempre nello stesso ordine.

Il preprocessing viene adattato (`fit`) solo sul training set e poi applicato al test set.

## 7. Modelli

### Baseline

`DummyRegressor(strategy="mean")` prevede sempre il prezzo medio del training set. È un punto di riferimento: un modello utile deve ottenere risultati migliori.

### Linear Regression

È il primo modello di regressione utilizzato nel progetto. Assume una relazione lineare tra le feature e il prezzo.

### Random Forest Regressor

È il secondo modello, usato per confrontare un approccio più complesso. Calcola la media delle previsioni di 100 alberi decisionali e può cogliere relazioni non lineari.

## 8. Metriche di valutazione

- **MAE** (Mean Absolute Error): la differenza media, in valore assoluto, tra prezzi reali e previsti. Valori più bassi sono migliori.
- **RMSE** (Root Mean Squared Error): simile al MAE, ma penalizza di più gli errori grandi. Valori più bassi sono migliori.
- **R²**: la quota di variazione dei prezzi spiegata dal modello. Valori più alti sono generalmente migliori.

## 9. Risultati

Risultati sul test set:

| Modello | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline | 57.046,68 | 83.103,34 | -0,0000 |
| Linear Regression | 20.732,12 | 45.279,42 | 0,7031 |
| Random Forest | 17.666,20 | 34.096,99 | 0,8316 |

## 10. Scelta del modello

La pipeline finale utilizza il **Random Forest Regressor**.

È stato scelto perché ha ottenuto il MAE e l'RMSE più bassi e l'R² più alto sul test set, superando sia la baseline sia la Linear Regression.

## 11. Pipeline finale

Il modello finale combina **Preprocessing + Modello** in un'unica `Pipeline` di Scikit-learn. Riceve in input le colonne originali, quindi i nuovi dati seguono lo stesso preprocessing dei dati di training.

## 12. Salvataggio e caricamento del modello

La pipeline addestrata viene salvata con `joblib.dump()` e ricaricata con `joblib.load()`, così può fare previsioni senza ripetere il training. Il notebook valuta sul test set anche il modello ricaricato.

## 13. Struttura del progetto

```text
house-price-prediction/
│
├── data/
│   ├── train.csv               (non incluso)
│   └── data_description.txt    (non incluso)
│
├── notebooks/
│   └── house_price_prediction.ipynb
│
├── models/
│   └── house_price_model.pkl   (generato da src/train.py)
│
├── src/
│   └── train.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 14. Come eseguire il progetto

Installa le dipendenze:

```bash
pip install -r requirements.txt
```

Inserisci i file del dataset in `data/` (vedi sezione 3), poi addestra la pipeline finale dalla cartella del progetto:

```bash
python src/train.py
```

Lo script mostra le metriche sul test set e salva il modello in `models/house_price_model.pkl`.

Per seguire l'analisi completa, [apri il notebook in Google Colab](https://colab.research.google.com/drive/1-7O2PjjEiEJFkQCEOr_PkIaZNfzij552?usp=sharing), carica `train.csv` nei file della sessione ed esegui tutte le celle. Lo stesso notebook è disponibile in `notebooks/house_price_prediction.ipynb`.

## 15. Sviluppi futuri

Questi sono possibili miglioramenti, non ancora implementati:

- Hyperparameter tuning
- Cross-validation
- Feature engineering
- Confronto con altri modelli
- Deployment

## 16. Autore

- Nome: `Rossi Riccardo`
- GitHub: [Riccardorossi23](https://github.com/Riccardorossi23)
