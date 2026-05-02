# 📊 Stack Overflow Developer Survey — Deep Dive

> A full end-to-end data analyst project: EDA, statistical testing, salary modeling, and an interactive Streamlit dashboard.

---

## 🗂️ Project Structure

```
so_survey_project/
├── data/
│   ├── download_data.py        ← Run this first to get the dataset
│   └── survey_results_public.csv  ← (after download)
├── src/
│   ├── clean.py                ← Data loading & cleaning pipeline
│   ├── eda.py                  ← EDA charts (all return Plotly figures)
│   ├── stats.py                ← Hypothesis tests (t-test, ANOVA, Pearson)
│   └── model.py                ← Salary prediction model + feature importance
├── notebooks/
│   └── analysis.ipynb          ← Full walkthrough notebook
├── dashboard/
│   └── app.py                  ← Streamlit multi-tab dashboard
├── outputs/                    ← Save charts / exports here
└── requirements.txt
```

---

## ⚡ Quick Start

### 1. Create virtual environment & install dependencies
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download the dataset
```bash
python data/download_data.py
```
> If auto-download fails, go to https://survey.stackoverflow.co/
> → Download the 2023 (or latest) CSV → Place in `data/`

### 3. Run the Streamlit dashboard
```bash
streamlit run dashboard/app.py
```
Opens at http://localhost:8501

### 4. Or explore in Jupyter
```bash
jupyter notebook notebooks/analysis.ipynb
```

---

## 🔬 What This Project Covers

### EDA
- Salary distribution (histogram + median line)
- Top 20 languages used & wanted
- Developer role breakdown
- Remote work breakdown
- Job satisfaction distribution
- AI tool adoption

### Statistical Tests
| Test | Question |
|------|----------|
| Welch's T-test | Do remote workers earn more than on-site? |
| One-way ANOVA | Does education level significantly affect salary? |
| Pearson Correlation | How strongly does experience predict salary? |

### Salary Prediction Model
- **Algorithm**: Gradient Boosting Regressor (CPU-only, no GPU needed)
- **Features**: experience, languages used, tools, education, country, remote work
- **Output**: R², MAE, 5-fold cross-validation score, feature importance chart

### Tech Trends
- Language popularity (used vs. want to learn)
- Top web frameworks
- Salary by language heatmap
- Education × Experience salary matrix

---

## 🧠 Key Insights to Look For

1. **Which languages pay the most?** (Rust, Go, Scala typically lead)
2. **Is the remote work salary premium real?** (T-test will tell you)
3. **Does a Master's actually pay more than a Bachelor's?** (ANOVA + violin plot)
4. **What features drive salary predictions most?** (Feature importance chart)
5. **How much does experience plateau?** (Experience bin bar chart)

---

## 📦 Dependencies (all CPU-friendly)

| Library | Use |
|---------|-----|
| pandas | Data wrangling |
| numpy | Numerical ops |
| scikit-learn | GBR model, preprocessing, CV |
| scipy | T-test, ANOVA, Pearson |
| plotly | Interactive charts |
| streamlit | Dashboard |
| seaborn / matplotlib | Static charts in notebook |

---

## 📁 Outputs

Save any charts or reports to the `outputs/` folder:
```python
fig.write_html("outputs/salary_by_country.html")
fig.write_image("outputs/salary_by_country.png")  # needs kaleido: pip install kaleido
```
