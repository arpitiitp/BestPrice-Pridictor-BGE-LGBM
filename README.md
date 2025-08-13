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

## 🚀 Setup and Installation

1. **Clone the repository:**
```bash
git clone https://github.com/arpitiitp/BestPrice-Pridictor-BGE-LGBM.git
cd BGE_LGBM_bestPricePredictor
```

2. **Install the required packages:**
```bash
pip install -r requirements.txt
```

3. **Download the large files** from the link above and place them in the appropriate folders:
   - CSVs → `data/`
   - Fine-tuned model → `models/`
   - Precomputed embeddings → `embeddings/`

---

## 📊 Usage & Execution

1. Open the Jupyter Notebook:
   ```bash
   jupyter notebook "notebooks/Last working.ipynb"
   ```
2. Run the cells sequentially. The notebook will process text, extract BGE embeddings, integrate tabular features, and train the LightGBM model.
3. Final predictions are saved to `output/submission.csv`.

---

## 🧠 Model Methodology

A hybrid approach combining NLP and tabular learning:

- **Text Features**: Dense vector embeddings from a fine-tuned BGE model encode product catalog text.
- **Structured Features**: Product metadata such as standardized units and item quantities.
- **Target Transformation**: Prices are log-transformed (`np.log1p(price)`) to handle right-skew, and the top 0.5% of outliers are removed before training.
- **Regressor**: A tuned LightGBM model predicts the log-transformed price, with predictions inverse-transformed for the final output.
