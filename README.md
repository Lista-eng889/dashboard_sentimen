# Dashboard Analisis Sentimen Opini Pajak Kendaraan

Dashboard Streamlit untuk hasil pelabelan lexicon V13, TF-IDF, dan perbandingan kernel SVM.
Data dibaca langsung dari `data/data_labeled_v13.csv` (tidak perlu upload file).

## Struktur folder
```
dashboard_sentimen/
├── app.py
├── requirements.txt
├── data/
│   └── data_labeled_v13.csv
└── .streamlit/
    └── config.toml
```

## Menjalankan lokal
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Upload seluruh isi folder ini ke repository GitHub (termasuk folder `data` dan `.streamlit`).
2. Buka share.streamlit.io, pilih repository tersebut.
3. Main file path: `app.py`.
4. Di Advanced settings, pilih Python 3.12 lalu Deploy.
