import io
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import (
    BernoulliNB,
    CategoricalNB,
    GaussianNB,
    MultinomialNB,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    Binarizer,
)

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Naive Bayes Classifier",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Naive Bayes Classification Dashboard")
st.caption(
    "Aplikasi klasifikasi interaktif: unggah data, pilih target dan algoritma, "
    "latih model, evaluasi performa, lalu unduh hasil prediksi."
)


def make_one_hot_encoder():
    """Kompatibel dengan beberapa versi scikit-learn."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def build_preprocessor(model_name, numeric_columns, categorical_columns, n_bins):
    transformers = []

    if model_name == "Gaussian Naive Bayes":
        if numeric_columns:
            numeric_pipe = Pipeline(
                [("imputer", SimpleImputer(strategy="median"))]
            )
            transformers.append(("numeric", numeric_pipe, numeric_columns))
        if categorical_columns:
            categorical_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", make_one_hot_encoder()),
                ]
            )
            transformers.append(
                ("categorical", categorical_pipe, categorical_columns)
            )

    elif model_name == "Multinomial Naive Bayes":
        if numeric_columns:
            numeric_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scale", MinMaxScaler()),
                ]
            )
            transformers.append(("numeric", numeric_pipe, numeric_columns))
        if categorical_columns:
            categorical_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", make_one_hot_encoder()),
                ]
            )
            transformers.append(
                ("categorical", categorical_pipe, categorical_columns)
            )

    elif model_name == "Bernoulli Naive Bayes":
        if numeric_columns:
            numeric_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("binarize", Binarizer(threshold=0.5)),
                ]
            )
            transformers.append(("numeric", numeric_pipe, numeric_columns))
        if categorical_columns:
            categorical_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", make_one_hot_encoder()),
                ]
            )
            transformers.append(
                ("categorical", categorical_pipe, categorical_columns)
            )

    else:  # Categorical Naive Bayes
        all_columns = numeric_columns + categorical_columns
        if all_columns:
            categorical_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "ordinal",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                        ),
                    ),
                ]
            )
            transformers.append(("categorical", categorical_pipe, all_columns))

    if not transformers:
        raise ValueError("Tidak ditemukan kolom fitur yang dapat digunakan.")

    return ColumnTransformer(transformers, remainder="drop")


def build_model(model_name, alpha):
    if model_name == "Gaussian Naive Bayes":
        return GaussianNB()
    if model_name == "Multinomial Naive Bayes":
        return MultinomialNB(alpha=alpha)
    if model_name == "Bernoulli Naive Bayes":
        return BernoulliNB(alpha=alpha)
    return CategoricalNB(alpha=alpha)


def read_uploaded_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        # Coba beberapa encoding umum untuk file CSV.
        raw = uploaded_file.getvalue()
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(raw), encoding=encoding)
            except UnicodeDecodeError:
                continue
        return pd.read_csv(io.BytesIO(raw))
    return pd.read_excel(uploaded_file)


with st.sidebar:
    st.header("⚙️ Pengaturan")
    uploaded_file = st.file_uploader(
        "Upload dataset",
        type=["csv", "xlsx", "xls"],
        help="Dataset harus memiliki satu kolom target/kelas.",
    )
    st.divider()
    st.markdown("**Panduan singkat**")
    st.markdown(
        "1. Unggah dataset.\n"
        "2. Pilih kolom target.\n"
        "3. Pilih algoritma Naive Bayes.\n"
        "4. Atur pembagian data.\n"
        "5. Klik **Latih dan Evaluasi Model**."
    )

if uploaded_file is None:
    st.info("Silakan unggah dataset CSV atau Excel melalui sidebar untuk memulai.")
    st.subheader("Fitur aplikasi")
    c1, c2, c3 = st.columns(3)
    c1.metric("Algoritma", "4")
    c2.metric("Input", "CSV / Excel")
    c3.metric("Output", "Evaluasi & prediksi")
    st.markdown(
        """
        **Algoritma yang tersedia**
        - Gaussian Naive Bayes
        - Multinomial Naive Bayes
        - Bernoulli Naive Bayes
        - Categorical Naive Bayes

        Aplikasi akan melakukan imputasi missing value pada fitur secara otomatis.
        """
    )
    st.stop()

try:
    df = read_uploaded_file(uploaded_file)
except Exception as exc:
    st.error(f"Dataset gagal dibaca: {exc}")
    st.stop()

if df.empty:
    st.error("Dataset kosong.")
    st.stop()

# Rapikan nama kolom dan buang kolom duplikat.
df.columns = [str(col).strip() for col in df.columns]
df = df.loc[:, ~df.columns.duplicated()]

st.subheader("1. Eksplorasi Dataset")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Jumlah baris", f"{df.shape[0]:,}")
m2.metric("Jumlah kolom", f"{df.shape[1]:,}")
m3.metric("Missing value", f"{int(df.isna().sum().sum()):,}")
m4.metric("Data duplikat", f"{int(df.duplicated().sum()):,}")

with st.expander("Lihat preview dataset", expanded=True):
    st.dataframe(df.head(100), use_container_width=True)

with st.expander("Ringkasan missing value"):
    missing = df.isna().sum().rename("Jumlah Missing").to_frame()
    missing["Persentase (%)"] = (missing["Jumlah Missing"] / len(df) * 100).round(2)
    st.dataframe(missing, use_container_width=True)

st.subheader("2. Konfigurasi Pemodelan")

col_a, col_b, col_c = st.columns(3)
with col_a:
    target_column = st.selectbox("Pilih variabel target", options=list(df.columns))
with col_b:
    model_name = st.selectbox(
        "Pilih algoritma",
        [
            "Gaussian Naive Bayes",
            "Multinomial Naive Bayes",
            "Bernoulli Naive Bayes",
            "Categorical Naive Bayes",
        ],
    )
with col_c:
    test_size = st.slider(
        "Proporsi data testing (%)", min_value=10, max_value=40, value=20, step=5
    )

col_d, col_e = st.columns(2)
with col_d:
    random_state = st.number_input(
        "Random state", min_value=0, max_value=99999, value=42, step=1
    )
with col_e:
    alpha = st.number_input(
        "Alpha / Laplace smoothing",
        min_value=0.0,
        max_value=10.0,
        value=1.0,
        step=0.1,
        help="Digunakan oleh Multinomial, Bernoulli, dan Categorical Naive Bayes.",
    )

st.caption(
    "Catatan: Gaussian cocok untuk fitur numerik kontinu; Multinomial untuk fitur "
    "non-negatif/frekuensi; Bernoulli untuk fitur biner; Categorical untuk fitur "
    "kategorik. Transformasi fitur disesuaikan otomatis secara sederhana."
)

if st.button("🚀 Latih dan Evaluasi Model", type="primary", use_container_width=True):
    work = df.copy()
    work = work.dropna(subset=[target_column])

    if work[target_column].nunique() < 2:
        st.error("Variabel target harus memiliki minimal dua kelas.")
        st.stop()

    X = work.drop(columns=[target_column])
    y = work[target_column].astype(str)

    # Kolom yang seluruh nilainya kosong tidak dapat diimputasi.
    empty_columns = X.columns[X.isna().all()].tolist()
    if empty_columns:
        X = X.drop(columns=empty_columns)

    if X.shape[1] == 0:
        st.error("Tidak ada kolom fitur yang dapat digunakan.")
        st.stop()

    # Deteksi tipe kolom. Kolom numerik disimpan sebagai numerik.
    numeric_columns = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [c for c in X.columns if c not in numeric_columns]

    # Pastikan data kategorik konsisten sebagai string.
    for col in categorical_columns:
        X[col] = X[col].astype("object")

    class_counts = y.value_counts()
    stratify_value = y if class_counts.min() >= 2 else None

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size / 100,
            random_state=int(random_state),
            stratify=stratify_value,
        )

        preprocessor = build_preprocessor(
            model_name,
            numeric_columns,
            categorical_columns,
            n_bins=5,
        )
        classifier = build_model(model_name, alpha)
        pipeline = Pipeline(
            [("preprocessing", preprocessor), ("classifier", classifier)]
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        st.session_state["nb_model"] = pipeline
        st.session_state["nb_feature_columns"] = X.columns.tolist()
        st.session_state["nb_target"] = target_column
        st.session_state["nb_model_name"] = model_name
        st.session_state["nb_metrics"] = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
        }
        st.session_state["nb_predictions"] = pd.DataFrame(
            {
                "Aktual": y_test.reset_index(drop=True),
                "Prediksi": pd.Series(y_pred),
            }
        )
        st.session_state["nb_cm"] = confusion_matrix(
            y_test, y_pred, labels=pipeline.named_steps["classifier"].classes_
        )
        st.session_state["nb_labels"] = pipeline.named_steps["classifier"].classes_
        st.session_state["nb_report"] = classification_report(
            y_test, y_pred, zero_division=0
        )
        st.session_state["nb_test_index"] = X_test.index.tolist()
        st.session_state["nb_X_test"] = X_test.copy()
        st.success("Model berhasil dilatih dan dievaluasi.")

    except Exception as exc:
        st.error(f"Terjadi kesalahan saat pemodelan: {exc}")
        st.info(
            "Periksa kembali tipe data, jumlah data tiap kelas, dan kesesuaian "
            "algoritma dengan karakteristik fitur."
        )

if "nb_model" in st.session_state:
    st.divider()
    st.subheader("3. Hasil Evaluasi Model")

    metrics = st.session_state["nb_metrics"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy", f"{metrics['Accuracy'] * 100:.2f}%")
    k2.metric("Precision", f"{metrics['Precision'] * 100:.2f}%")
    k3.metric("Recall", f"{metrics['Recall'] * 100:.2f}%")
    k4.metric("F1-Score", f"{metrics['F1-Score'] * 100:.2f}%")

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("**Confusion Matrix**")
        fig, ax = plt.subplots(figsize=(7, 5))
        display = ConfusionMatrixDisplay(
            confusion_matrix=st.session_state["nb_cm"],
            display_labels=st.session_state["nb_labels"],
        )
        display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("**Classification Report**")
        st.code(st.session_state["nb_report"], language="text")

    st.subheader("4. Hasil Prediksi Data Testing")
    st.dataframe(st.session_state["nb_predictions"], use_container_width=True)

    csv_predictions = st.session_state["nb_predictions"].to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download hasil prediksi (CSV)",
        data=csv_predictions,
        file_name="hasil_prediksi_naive_bayes.csv",
        mime="text/csv",
    )

    st.subheader("5. Prediksi Data Baru")
    st.write("Masukkan nilai fitur untuk satu observasi baru.")
    model = st.session_state["nb_model"]
    feature_columns = st.session_state["nb_feature_columns"]

    with st.form("new_prediction_form"):
        input_values = {}
        input_columns = st.columns(2)
        for i, feature in enumerate(feature_columns):
            with input_columns[i % 2]:
                if feature in numeric_columns:
                    valid_values = pd.to_numeric(X[feature], errors="coerce").dropna()
                    default_value = float(valid_values.median()) if not valid_values.empty else 0.0
                    input_values[feature] = st.number_input(
                        feature, value=default_value, key=f"num_{feature}"
                    )
                else:
                    choices = sorted(X[feature].dropna().astype(str).unique().tolist())
                    if choices:
                        input_values[feature] = st.selectbox(
                            feature, choices, key=f"cat_{feature}"
                        )
                    else:
                        input_values[feature] = st.text_input(
                            feature, key=f"text_{feature}"
                        )

        submitted = st.form_submit_button("Prediksi kelas")
    if submitted:
        new_data = pd.DataFrame([input_values], columns=feature_columns)
        try:
            prediction = model.predict(new_data)[0]
            st.success(f"Hasil prediksi: **{prediction}**")
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(new_data)[0]
                probability_df = pd.DataFrame(
                    {
                        "Kelas": model.named_steps["classifier"].classes_,
                        "Probabilitas (%)": probabilities * 100,
                    }
                ).sort_values("Probabilitas (%)", ascending=False)
                st.dataframe(
                    probability_df.style.format({"Probabilitas (%)": "{:.2f}"}),
                    use_container_width=True,
                )
        except Exception as exc:
            st.error(f"Prediksi gagal: {exc}")

st.divider()
st.caption(
    "Naive Bayes Classifier | Dibangun dengan Streamlit dan scikit-learn. "
    "Evaluasi menggunakan data testing yang dipisahkan dari data training."
)
