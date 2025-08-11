# Amazon ML Challenge - Best Price Predictor Model

This repository contains the solution for the **Amazon ML Challenge**, focusing on accurate product price prediction. The architecture combines large language model embeddings with gradient boosting for structured data.

Specifically, it uses a fine-tuned **BGE (BAAI General Embedding) Model** to encode product catalog text and a **LightGBM** regressor to predict log-transformed prices.

⚠️ **Note**: Large files (embeddings, fine-tuned models, datasets, and large notebooks) are hosted externally due to repository size limitations. Download them using the link below:

📥 **[Download Large Project Files](https://drive.google.com/drive/folders/1I0UB2gj_OoPMhZpe2aEw1D1MAm0fYHsa?usp=sharing)**

---

## 🏗️ Project Structure

Once the repository is cloned and the large files are extracted, your directory should look like this:

```text
BGE_LGBM_bestPricePredictor/
├── data/
│   ├── train_csv.csv
│   └── test_csv.csv
├── models/
│   └── fine_tuned_bge_log_price_model_3_epochs/
├── embeddings/
│   ├── embeddings_finetuned_train_3_epochs.npy
│   └── embeddings_finetuned_test_3_epochs.npy
├── notebooks/
│   └── Last working.ipynb
├── output/
│   └── submission.csv
└── requirements.txt
```

---

## 🛠️ Technology Stack & Dependencies

- **Data Processing**: `pandas`, `numpy`
- **Visualization**: `matplotlib`, `seaborn`, `wordcloud`
- **Text Embeddings (NLP)**: `sentence-transformers`, `torch`
- **Machine Learning**: `scikit-learn`, `lightgbm`

> Recommended: use a virtual environment (`venv` or `conda`) to manage dependencies.

---
