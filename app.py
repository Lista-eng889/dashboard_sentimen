"""
Dashboard Analisis Sentimen Pajak Kendaraan
Metode : TF-IDF + SVM (perbandingan kernel linear, rbf, poly, sigmoid)
Data   : data/data_labeled_v13.csv (hasil pelabelan lexicon V13)

Jalankan lokal : python -m streamlit run app.py
"""

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# ============================================================
# KONFIGURASI & TEMA (biru tua + emas)
# ============================================================
st.set_page_config(
    page_title="Dashboard Analisis Sentimen Pajak Kendaraan",
    layout="wide",
    initial_sidebar_state="expanded",
)

FILE_DATA = Path(__file__).parent / "data" / "data_labeled_v13.csv"
KOLOM_TEKS = "text_stemmed"
URUTAN_LABEL = ["Positif", "Negatif", "Netral"]
KERNELS = ["linear", "rbf", "poly", "sigmoid"]

NAVY = "#0F3F6E"
NAVY_TUA = "#0B2E52"
NAVY_KARTU = "#134A7C"
EMAS = "#D9A03F"
EMAS_TERANG = "#F0B35A"
TEKS = "#17324D"
TEKS_LEMBUT = "#5B7088"
GARIS = "#DCE5F0"
GRID = "#E8EDF4"

WARNA_SENTIMEN = {
    "Positif": "#2E8B7A",   # hijau teal
    "Negatif": "#C0615B",   # merah bata
    "Netral": "#D9A03F",    # emas
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Source+Sans+3:wght@400;600;700&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Source Sans 3', 'Segoe UI', sans-serif; }
h1, h2, h3, h4 { font-family: 'Playfair Display', Georgia, serif !important; color: %NAVY_TUA%; font-weight: 700; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1200px; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background: %NAVY%; }
[data-testid="stSidebar"] * { color: #FFFFFF; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    color: #FFFFFF !important; font-family: 'Playfair Display', Georgia, serif !important;
}
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.18); }
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-baseweb="base-input"] { background: #FFFFFF !important; border-radius: 8px; }
[data-testid="stSidebar"] [data-baseweb="select"] *,
[data-testid="stSidebar"] input { color: %NAVY_TUA% !important; }
[data-testid="stSidebar"] [data-testid="stNumberInput"] button { background: #E8EEF6 !important; }
[data-testid="stSidebar"] [data-testid="stNumberInput"] button * { color: %NAVY_TUA% !important; }

/* ---------- Banner ---------- */
.hero {
    background: %NAVY%; border-bottom: 4px solid %EMAS%; border-radius: 6px;
    padding: 38px 40px; margin-bottom: 1.4rem;
}
.hero .eyebrow { color: %EMAS_TERANG% !important; font-weight: 600; font-size: .95rem; margin-bottom: 10px; }
.hero .judul { color: #FFFFFF !important; font-family: 'Playfair Display', Georgia, serif;
    font-weight: 700; font-size: 2.3rem; line-height: 1.2; margin-bottom: 14px; }
.hero .deskripsi { color: #E4ECF5 !important; font-size: 1.02rem; max-width: 760px; line-height: 1.6; }

/* ---------- Menu sidebar ---------- */
[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 10px 14px; border-radius: 4px; border-left: 4px solid transparent;
    width: 100%; cursor: pointer;
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-size: 1.02rem; font-weight: 600; color: #DCE8F4; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,.08); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: rgba(255,255,255,.14); border-left-color: %EMAS%;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #FFFFFF; }

/* ---------- Kartu angka ---------- */
.kartu {
    background: %NAVY_KARTU%; border-left: 4px solid %EMAS%; border-radius: 4px;
    padding: 18px 22px; height: 100%; box-shadow: 0 2px 6px rgba(11,46,82,.12);
}
.kartu .label { color: #DCE8F4 !important; font-size: .92rem; font-weight: 600; }
.kartu .nilai { color: #FFFFFF !important; font-family: 'Playfair Display', Georgia, serif;
    font-size: 2.1rem; font-weight: 700; line-height: 1.3; }
.kartu .ket { color: %EMAS_TERANG% !important; font-size: .82rem; }

.panel { background: #F4F8FC; border: 1px solid %GARIS%; border-left: 4px solid %EMAS%;
    border-radius: 4px; padding: 14px 18px; margin-bottom: 1rem; color: %TEKS%; }
.hasil-label { border-radius: 6px; padding: 20px 22px; color: #FFFFFF !important;
    font-family: 'Playfair Display', Georgia, serif; font-size: 1.7rem; font-weight: 700;
    text-align: center; border-bottom: 4px solid rgba(0,0,0,.18); }

/* ---------- Tombol ---------- */
.stButton > button, .stDownloadButton > button {
    background: %NAVY% !important; color: #FFFFFF !important; border: none; border-radius: 6px;
    border-bottom: 3px solid %EMAS%; font-weight: 600; padding: .5rem 1.3rem;
}
.stButton > button:hover, .stDownloadButton > button:hover { background: %NAVY_TUA% !important; }
.stButton > button *, .stDownloadButton > button * { color: #FFFFFF !important; }
div[data-testid="stDataFrame"] { border: 1px solid %GARIS%; border-radius: 6px; }
</style>
"""
for kunci, nilai in {
    "%NAVY_TUA%": NAVY_TUA, "%NAVY_KARTU%": NAVY_KARTU, "%NAVY%": NAVY,
    "%EMAS_TERANG%": EMAS_TERANG, "%EMAS%": EMAS, "%TEKS_LEMBUT%": TEKS_LEMBUT,
    "%TEKS%": TEKS, "%GARIS%": GARIS,
}.items():
    CSS = CSS.replace(kunci, nilai)
st.markdown(CSS, unsafe_allow_html=True)


def kartu(label, nilai, ket=""):
    st.markdown(
        f'<div class="kartu"><div class="label">{label}</div>'
        f'<div class="nilai">{nilai}</div><div class="ket">{ket}</div></div>',
        unsafe_allow_html=True,
    )


def rapikan(fig, tinggi=380):
    fig.update_layout(
        height=tinggi,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEKS, size=13),
        margin=dict(l=10, r=10, t=50, b=10),
        title_font=dict(color=NAVY_TUA, size=16),
        legend=dict(orientation="h", y=-0.18),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=GARIS)
    fig.update_yaxes(gridcolor=GRID, linecolor=GARIS)
    return fig


# ============================================================
# DATA
# ============================================================
@st.cache_data(show_spinner=False)
def muat_data():
    df = pd.read_csv(FILE_DATA, encoding="utf-8-sig")
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
    df["tanggal"] = df["created_at"].dt.tz_localize(None)
    df["bulan"] = df["tanggal"].dt.to_period("M").dt.to_timestamp()
    df[KOLOM_TEKS] = df[KOLOM_TEKS].fillna("").astype(str)
    df["sentimen"] = df["sentimen"].fillna("Netral")
    df["jumlah_kata"] = df[KOLOM_TEKS].str.split().str.len()
    return df


# ============================================================
# TF-IDF + SVM (parameter diatur dari sidebar)
# ============================================================
@st.cache_resource(show_spinner=False)
def latih_model(max_fitur=5000, ngram_maks=1, ukuran_uji=0.2, seed=42):
    df = muat_data()
    data = df[df[KOLOM_TEKS].str.strip() != ""].copy()

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        data[KOLOM_TEKS], data["sentimen"],
        test_size=ukuran_uji, random_state=seed, stratify=data["sentimen"],
    )

    tfidf = TfidfVectorizer(max_features=max_fitur, ngram_range=(1, ngram_maks))
    X_train = tfidf.fit_transform(X_train_text)
    X_test = tfidf.transform(X_test_text)

    model, hasil, prediksi = {}, [], {}
    for kernel in KERNELS:
        m = SVC(kernel=kernel)
        m.fit(X_train, y_train)
        y_pred = m.predict(X_test)
        model[kernel] = m
        prediksi[kernel] = y_pred
        hasil.append({
            "Kernel": kernel,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        })

    hasil_df = pd.DataFrame(hasil)
    return dict(
        tfidf=tfidf, X_train=X_train, X_test=X_test,
        X_train_text=X_train_text, X_test_text=X_test_text,
        y_train=y_train, y_test=y_test,
        model=model, prediksi=prediksi, hasil=hasil_df,
        kernel_terbaik=hasil_df.loc[hasil_df["F1-Score"].idxmax(), "Kernel"],
        ukuran_uji=ukuran_uji, max_fitur=max_fitur, ngram_maks=ngram_maks,
    )


# ============================================================
# PREPROCESSING TEKS BARU
# ============================================================
NORM = {
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak",
    "enggak": "tidak", "ngga": "tidak", "engga": "tidak", "kagak": "tidak",
    "yg": "yang", "udh": "sudah", "udah": "sudah", "blm": "belum",
    "belom": "belum", "bgt": "banget", "kalo": "kalau", "klo": "kalau",
    "krn": "karena", "utk": "untuk", "dgn": "dengan", "dr": "dari",
    "tp": "tapi", "jd": "jadi", "org": "orang", "dpt": "dapat",
    "skrg": "sekarang", "brp": "berapa", "gmn": "bagaimana",
    "emg": "memang", "trs": "terus", "pake": "pakai", "sampe": "sampai",
    "cuman": "cuma", "doang": "saja", "naekin": "menaikkan",
    "dipake": "dipakai", "pjk": "pajak",
    "gw": "saya", "gue": "saya", "gua": "saya", "lu": "kamu", "lo": "kamu",
}
KATA_PENTING = {"tidak", "bukan", "jangan", "belum", "tanpa", "kurang", "sangat"}


@st.cache_resource(show_spinner=False)
def muat_sastrawi():
    try:
        from Sastrawi.Dictionary.ArrayDictionary import ArrayDictionary
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        from Sastrawi.StopWordRemover.StopWordRemover import StopWordRemover
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    except ImportError:
        return None, None

    stop_words = [w for w in StopWordRemoverFactory().get_stop_words() if w not in KATA_PENTING]
    return StopWordRemover(ArrayDictionary(stop_words)), StemmerFactory().create_stemmer()


def preprocessing(teks):
    teks = str(teks).lower().strip()
    teks = re.sub(r"https?://\S+|www\.\S+", "", teks)
    teks = re.sub(r"#\w+", "", teks)
    teks = re.sub(r"@\w+", "", teks)
    teks = re.sub(r"\brt\b", "", teks)
    teks = re.sub(r"[^a-z0-9\s]", "", teks)
    teks = re.sub(r"\d+", "", teks)
    teks = re.sub(r"\s+", " ", teks).strip()
    teks = " ".join(NORM.get(k, k) for k in teks.split())

    stopword_remover, stemmer = muat_sastrawi()
    if stopword_remover is not None:
        teks = stopword_remover.remove(teks)
        teks = " ".join(stemmer.stem(k) for k in teks.split())
    return teks


# ============================================================
# VISUAL
# ============================================================
def buat_wordcloud(teks):
    from matplotlib.colors import LinearSegmentedColormap
    from wordcloud import WordCloud

    cmap = LinearSegmentedColormap.from_list("navy", ["#5F8DBA", "#134A7C", "#0B2E52"])
    wc = WordCloud(width=1200, height=520, background_color="white", colormap=cmap,
                   max_words=100, prefer_horizontal=0.9).generate(teks)
    return wc.to_array()


def kata_teratas(seri_teks, n=15):
    hitung = Counter(k for t in seri_teks for k in t.split() if len(k) > 2)
    return pd.DataFrame(hitung.most_common(n), columns=["Kata", "Frekuensi"])


def plot_confusion(y_true, y_pred, labels, judul_plot):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig = px.imshow(
        cm, x=labels, y=labels, text_auto=True,
        color_continuous_scale=["#EEF3FA", "#8FB1D6", "#134A7C", "#0B2E52"],
        labels=dict(x="Label Prediksi", y="Label Sebenarnya", color="Jumlah"),
        title=judul_plot,
    )
    fig.update_traces(textfont=dict(size=16))
    return rapikan(fig, 420)


# ============================================================
# SIDEBAR (MENU NAVIGASI)
# ============================================================
MENU = ["Ringkasan Data", "Pelabelan Sentimen", "TF-IDF", "Model & Evaluasi", "Coba Prediksi"]

# Parameter tetap (sama dengan notebook)
MAX_FITUR, NGRAM_MAKS, UKURAN_UJI, SEED = 5000, 1, 0.2, 42


def sidebar_menu():
    with st.sidebar:
        st.markdown("## Menu")
        st.markdown("---")
        pilihan = st.radio("Navigasi", MENU, label_visibility="collapsed")
        st.markdown("---")
        st.caption("Opini Pajak Kendaraan")
    return pilihan


# ============================================================
# TAB
# ============================================================
def tab_ringkasan(df):
    total = len(df)
    kata_unik = len({k for t in df[KOLOM_TEKS] for k in t.split()})

    c = st.columns(3)
    with c[0]:
        kartu("Jumlah Data", f"{total:,}", f"{df['tanggal'].min():%b %Y} - {df['tanggal'].max():%b %Y}")
    with c[1]:
        kartu("Rata-rata Panjang Teks (kata)", f"{df['jumlah_kata'].mean():.1f}")
    with c[2]:
        kartu("Jumlah Kata Unik (approx.)", f"{kata_unik:,}")

    st.markdown("### Contoh Data")
    contoh = df[["tanggal", "full_text", KOLOM_TEKS, "sentimen"]].head(10).rename(columns={
        "tanggal": "Tanggal", "full_text": "Teks Asli",
        KOLOM_TEKS: "Teks Setelah Stemming", "sentimen": "Sentimen",
    })
    st.dataframe(contoh, hide_index=True)

    st.markdown("### Tren Jumlah Opini per Bulan")
    tren = df.groupby("bulan").size().reset_index(name="jumlah")
    fig = px.area(tren, x="bulan", y="jumlah", labels={"bulan": "Bulan", "jumlah": "Jumlah opini"})
    fig.update_traces(line_color=NAVY, fillcolor="rgba(19,74,124,.18)")
    st.plotly_chart(rapikan(fig, 320), use_container_width=True)


def tab_pelabelan(df):
    total = len(df)
    jumlah = df["sentimen"].value_counts()

    c = st.columns(3)
    for k, label in zip(c, URUTAN_LABEL):
        n = int(jumlah.get(label, 0))
        with k:
            kartu(f"Sentimen {label}", f"{n:,}", f"{n / total * 100:.1f}% dari total")

    st.write("")
    kiri, kanan = st.columns([1, 1.5])
    with kiri:
        fig = go.Figure(go.Pie(
            labels=URUTAN_LABEL, values=[int(jumlah.get(l, 0)) for l in URUTAN_LABEL],
            hole=0.58, sort=False,
            marker=dict(colors=[WARNA_SENTIMEN[l] for l in URUTAN_LABEL], line=dict(color="white", width=2)),
            textinfo="percent", textfont=dict(color="white", size=14),
        ))
        fig.update_layout(title="Distribusi Sentimen")
        st.plotly_chart(rapikan(fig, 360), use_container_width=True)
    with kanan:
        tren = df.groupby(["bulan", "sentimen"]).size().reset_index(name="jumlah")
        fig = px.bar(tren, x="bulan", y="jumlah", color="sentimen",
                     color_discrete_map=WARNA_SENTIMEN, category_orders={"sentimen": URUTAN_LABEL},
                     title="Tren Sentimen per Bulan",
                     labels={"bulan": "Bulan", "jumlah": "Jumlah", "sentimen": "Sentimen"})
        fig.update_layout(bargap=0.25)
        st.plotly_chart(rapikan(fig, 360), use_container_width=True)

    st.markdown("### WordCloud dan Kata Dominan")
    label = st.radio("Pilih sentimen", URUTAN_LABEL, horizontal=True)
    teks = df.loc[df["sentimen"] == label, KOLOM_TEKS]
    if teks.str.strip().eq("").all():
        st.info("Tidak ada data untuk sentimen ini.")
    else:
        kiri, kanan = st.columns([1.6, 1])
        with kiri:
            try:
                st.image(buat_wordcloud(" ".join(teks)))
            except ImportError:
                st.warning("Library wordcloud belum terpasang.")
        with kanan:
            top = kata_teratas(teks).sort_values("Frekuensi")
            fig = px.bar(top, x="Frekuensi", y="Kata", orientation="h", title="15 Kata Teratas")
            fig.update_traces(marker_color=WARNA_SENTIMEN[label])
            st.plotly_chart(rapikan(fig, 440), use_container_width=True)


def tab_tfidf(paket):
    n_latih, n_uji = paket["X_train"].shape[0], paket["X_test"].shape[0]
    persen_uji = round(paket["ukuran_uji"] * 100)

    c = st.columns(4)
    with c[0]:
        kartu("Data Latih", f"{n_latih:,}", f"{100 - persen_uji}%")
    with c[1]:
        kartu("Data Uji", f"{n_uji:,}", f"{persen_uji}%")
    with c[2]:
        kartu("Jumlah Fitur", f"{paket['X_train'].shape[1]:,}", f"maks. {paket['max_fitur']:,}")
    with c[3]:
        kartu("N-gram", f"1-{paket['ngram_maks']}", "rentang n-gram")

    st.write("")
    dist = pd.DataFrame({
        "Sentimen": URUTAN_LABEL * 2,
        "Data": ["Latih"] * 3 + ["Uji"] * 3,
        "Jumlah": [int((paket["y_train"] == l).sum()) for l in URUTAN_LABEL]
                  + [int((paket["y_test"] == l).sum()) for l in URUTAN_LABEL],
    })
    fig = px.bar(dist, x="Sentimen", y="Jumlah", color="Data", barmode="group",
                 color_discrete_map={"Latih": NAVY, "Uji": EMAS},
                 title="Sebaran Label pada Data Latih dan Uji")
    st.plotly_chart(rapikan(fig, 330), use_container_width=True)


def tab_evaluasi(paket):
    hasil, terbaik = paket["hasil"], paket["kernel_terbaik"]
    baris = hasil[hasil["Kernel"] == terbaik].iloc[0]
    metrik = ["Accuracy", "Precision", "Recall", "F1-Score"]

    c = st.columns(5)
    with c[0]:
        kartu("Kernel Terbaik", terbaik.upper(), "berdasarkan F1-Score")
    for k, nama in zip(c[1:], metrik):
        with k:
            kartu(nama, f"{baris[nama] * 100:.2f}%", f"kernel {terbaik}")

    st.write("")
    persen = hasil.copy()
    persen[metrik] = (persen[metrik] * 100).round(2)

    kiri, kanan = st.columns([1, 1.3])
    with kiri:
        st.markdown("### Perbandingan Kernel (%)")
        st.dataframe(
            persen.style.background_gradient(
                cmap="Blues", subset=metrik,
                vmin=persen[metrik].min().min() - 15, vmax=persen[metrik].max().max() + 5,
            ).format({m: "{:.2f}" for m in metrik}),
            hide_index=True,
        )
    with kanan:
        panjang = persen.melt(id_vars="Kernel", var_name="Metrik", value_name="Nilai (%)")
        fig = px.bar(panjang, x="Kernel", y="Nilai (%)", color="Metrik", barmode="group",
                     color_discrete_sequence=[NAVY_TUA, "#134A7C", "#6F9BC8", EMAS],
                     title="Perbandingan Metrik Antar Kernel")
        st.plotly_chart(rapikan(fig, 340), use_container_width=True)

    st.markdown("### Detail Kernel")
    kernel = st.selectbox("Pilih kernel", KERNELS, index=KERNELS.index(terbaik))
    y_test, y_pred = paket["y_test"], paket["prediksi"][kernel]
    labels = sorted(y_test.unique(), key=lambda x: URUTAN_LABEL.index(x) if x in URUTAN_LABEL else 99)

    kiri, kanan = st.columns(2)
    with kiri:
        st.plotly_chart(plot_confusion(y_test, y_pred, labels, f"Confusion Matrix - Kernel {kernel.upper()}"),
                        use_container_width=True)
    with kanan:
        st.markdown("#### Classification report")
        rep = pd.DataFrame(classification_report(y_test, y_pred, zero_division=0, output_dict=True)).T.round(3)
        rep["support"] = rep["support"].astype(int)
        st.dataframe(rep)


def tab_prediksi(paket):
    st.markdown("### Coba Prediksi Sentimen")
    kernel = st.selectbox("Kernel SVM", KERNELS, index=KERNELS.index(paket["kernel_terbaik"]),
                          key="kernel_prediksi")
    teks = st.text_area("Teks opini", height=140,
                        placeholder="Contoh: pelayanan bayar pajak kendaraan sekarang sudah mudah dan cepat")

    if st.button("Prediksi"):
        if not teks.strip():
            st.warning("Isi teks terlebih dahulu.")
            return
        if muat_sastrawi()[0] is None:
            st.warning("PySastrawi belum terpasang, stemming dilewati sehingga hasil bisa kurang akurat.")

        bersih = preprocessing(teks)
        if not bersih:
            st.warning("Teks kosong setelah preprocessing. Coba kalimat yang lebih panjang.")
            return

        label = paket["model"][kernel].predict(paket["tfidf"].transform([bersih]))[0]
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(f'<div class="hasil-label" style="background:{WARNA_SENTIMEN.get(label, NAVY)}">{label}</div>',
                        unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="panel"><b>Teks setelah preprocessing</b><br>{bersih}</div>',
                        unsafe_allow_html=True)


# ============================================================
# MAIN
# ============================================================
def main():
    if not FILE_DATA.exists():
        st.error(f"File data tidak ditemukan: {FILE_DATA}. Pastikan folder data/ ikut di-upload ke GitHub.")
        st.stop()

    menu = sidebar_menu()

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">Dashboard analisis sentimen</div>
            <div class="judul">Analisis Sentimen Opini Pajak Kendaraan</div>
            
        </div>
        """,
        unsafe_allow_html=True,
    )

    df = muat_data()

    if menu == "Ringkasan Data":
        tab_ringkasan(df)
    elif menu == "Pelabelan Sentimen":
        tab_pelabelan(df)
    else:
        with st.spinner("Melatih model SVM (hanya sekali saat pertama dibuka)..."):
            paket = latih_model(MAX_FITUR, NGRAM_MAKS, UKURAN_UJI, SEED)
        if menu == "TF-IDF":
            tab_tfidf(paket)
        elif menu == "Model & Evaluasi":
            tab_evaluasi(paket)
        else:
            tab_prediksi(paket)


main()