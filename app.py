
import streamlit as st
import pandas as pd
import numpy as np
import pickle

# 1. Konfigurasi Halaman

st.set_page_config(
    page_title="SPK K-Means UKM RPB",
    page_icon="📊",
    layout="wide"
)

# 2. Memuat Dataset

@st.cache_data
def load_data():
    df = pd.read_csv("dataset_rpb.csv")

    df["total_kepanitiaan"] = pd.to_numeric(
        df["total_kepanitiaan"], errors="coerce"
    )

    df["jumlah_kehadiran_kegiatan"] = pd.to_numeric(
        df["jumlah_kehadiran_kegiatan"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "total_kepanitiaan",
            "jumlah_kehadiran_kegiatan"
        ]
    ).copy()

    return df

# 3. Memuat Model K-Means

@st.cache_resource
def load_model():
    with open("model_kmeans.pkl", "rb") as file:
        model = pickle.load(file)

    return model

# 4. Proses Pengelompokkan Anggota

try:
    df = load_data()
    model = load_model()

    # Mengambil centroid akhir
    centroids = np.array(model["centroids"])

    # Atribut yang digunakan dalam K-Means
    fitur = [
        "total_kepanitiaan",
        "jumlah_kehadiran_kegiatan"
    ]

    # Mengambil data atribut anggota
    data_anggota = df[fitur].to_numpy(dtype=float)

    # Menghitung jarak Euclidean ke setiap centroid
    jarak = np.linalg.norm(
        data_anggota[:, np.newaxis, :] -
        centroids[np.newaxis, :, :],
        axis=2
    )

    # Menentukan cluster berdasarkan jarak terdekat
    df["cluster"] = np.argmin(jarak, axis=1) + 1

    # 5. Tampilan Aplikasinya

    st.title("📊 Sistem Pendukung Keputusan UKM RPB")

    st.subheader(
        "Pengelompokan Anggota Menggunakan Metode K-Means"
    )

    st.write(
        """
        Aplikasi ini digunakan untuk membantu melihat karakteristik
        anggota UKM Riset dan Pengabdian Berdampak (RPB)
        berdasarkan jumlah kepanitiaan dan jumlah kehadiran kegiatan.
        """
    )

    st.divider()

    # 6. Informasi Jumlah Anggota

    total_anggota = len(df)

    anggota_kurang_3 = len(
        df[df["total_kepanitiaan"] < 3]
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Anggota",
            total_anggota
        )

    with col2:
        st.metric(
            "Kepanitiaan Kurang dari 3",
            anggota_kurang_3
        )

    with col3:
        st.metric(
            "Jumlah Cluster",
            len(centroids)
        )

    st.divider()

    # 7. Filter Kategori Anggota

    st.subheader("📋 Data Anggota RPB")

    kategori_cluster = {
        "Cluster 1 - Keterlibatan Rendah": 1,
        "Cluster 2 - Keterlibatan Sedang": 2,
        "Cluster 3 - Keterlibatan Tinggi": 3
    }

    kategori = st.selectbox(
        "Pilih kategori anggota:",
        [
            "Semua Anggota",
            "Kepanitiaan Kurang dari 3",
            "Cluster 1 - Keterlibatan Rendah",
            "Cluster 2 - Keterlibatan Sedang",
            "Cluster 3 - Keterlibatan Tinggi"
        ]
    )

    hasil = df.copy()

    # Filter kepanitiaan kurang dari 3
    if kategori == "Kepanitiaan Kurang dari 3":

        hasil = hasil[
            hasil["total_kepanitiaan"] < 3
        ]

    # Filter berdasarkan cluster
    elif kategori in kategori_cluster:

        nomor_cluster = kategori_cluster[kategori]

        hasil = hasil[
            hasil["cluster"] == nomor_cluster
        ]

    # 8. Menampilkan Hasil Filter

    st.write(
        f"Jumlah anggota ditemukan: **{len(hasil)} orang**"
    )

    st.dataframe(
        hasil,
        use_container_width=True,
        hide_index=True
    )

    # 9. Rekapitulasi Hasil Klaster

    st.divider()

    st.subheader("📌 Rekapitulasi Hasil Clustering")

    jumlah_cluster = (
        df["cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    jumlah_cluster.columns = [
        "Cluster",
        "Jumlah Anggota"
    ]

    # Menambahkan keterangan cluster
    jumlah_cluster["Keterangan"] = (
        jumlah_cluster["Cluster"].map({
            1: "Keterlibatan Rendah",
            2: "Keterlibatan Sedang",
            3: "Keterlibatan Tinggi"
        })
    )

    st.dataframe(
        jumlah_cluster[
            ["Cluster", "Keterangan", "Jumlah Anggota"]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.success(
        "Data anggota dan hasil clustering berhasil ditampilkan."
    )

# 10. Penanganan Kesalahan

except FileNotFoundError:

    st.error(
        "File model_kmeans.pkl atau dataset_rpb.csv tidak ditemukan. "
        "Pastikan kedua file berada dalam folder yang sama dengan app.py."
    )

except KeyError as e:

    st.error(
        f"Kolom dataset atau komponen model tidak ditemukan: {e}"
    )

except Exception as e:

    st.error(
        f"Terjadi kesalahan saat menjalankan aplikasi: {e}"
    )
