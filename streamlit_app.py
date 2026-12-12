"""DiaPredict v1.0 — Streamlit Community Cloud deployment entry point.

Reuses the verified backend ModelService, Explainer (SHAP TreeExplainer),
Pydantic input validation, and research artifact loaders without retraining
or modifying the original Random Forest Tuned v1.0.0 pipeline (threshold 0.55).
"""
from __future__ import annotations

import base64
import io
import math
import sys
import uuid
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import streamlit as st
from fpdf import FPDF
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas.artifacts import Comparison, Dataset, Evaluation, Matrix, Metadata
from app.schemas.prediction import Input
from app.services.artifacts import DATASET, EVAL, ML, comparison, dataset_details, model_details, read
from app.services.explain import Explainer
from app.services.model import ModelService

# ---------------------------------------------------------------------------
# Constants & Bahasa Indonesia labels
# ---------------------------------------------------------------------------
DISCLAIMER = (
    "DiaPredict merupakan prototipe akademik sistem pendukung skrining diabetes. "
    "Hasil analisis bukan diagnosis medis dan tidak menggantikan pemeriksaan oleh tenaga kesehatan."
)
SHAP_NOTICE = (
    "Penjelasan SHAP menggambarkan bagaimana model menggunakan atribut input dalam menghasilkan prediksi. "
    "Penjelasan ini tidak membuktikan hubungan sebab-akibat dan tidak menggantikan interpretasi tenaga kesehatan."
)
FEATURE_ORDER = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
]
LABELS = {
    "gender": "Jenis kelamin",
    "age": "Usia (tahun)",
    "hypertension": "Hipertensi",
    "heart_disease": "Penyakit jantung",
    "smoking_history": "Riwayat merokok",
    "bmi": "IMT (kg/m²)",
    "HbA1c_level": "HbA1c (%)",
    "blood_glucose_level": "Glukosa darah (mg/dL)",
}
GENDER_MAP = {"Female": "Perempuan", "Male": "Laki-laki", "Other": "Lainnya"}
SMOKE_MAP = {
    "No Info": "Tidak ada informasi",
    "current": "Perokok aktif",
    "ever": "Pernah merokok",
    "former": "Mantan perokok",
    "never": "Tidak pernah merokok",
    "not current": "Tidak sedang merokok",
}
BIN_MAP = {0: "Tidak", 1: "Ya"}
MENU_ITEMS = [
    "Beranda",
    "Skrining Individu",
    "Skrining Massal",
    "Riwayat Skrining",
    "Laporan Skrining",
    "Performa Model",
    "Analisis Dataset",
    "Pemantauan Model",
    "Edukasi Diabetes",
    "Tentang Sistem",
]


def fmt_num(val: float | int, decimals: int = 0) -> str:
    s = f"{val:,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_pct(val: float) -> str:
    return fmt_num(val * 100.0, 2) + "%"


def fmt_input(key: str, value: Any) -> str:
    if key == "gender":
        return GENDER_MAP.get(str(value), str(value))
    if key == "smoking_history":
        return SMOKE_MAP.get(str(value), str(value))
    if key in ("hypertension", "heart_disease"):
        return BIN_MAP.get(int(value), str(value))
    return fmt_num(float(value), 2 if isinstance(value, float) and not float(value).is_integer() else 0)


# ---------------------------------------------------------------------------
# Cached single-instance model & explainer loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memverifikasi integritas & memuat model Random Forest Tuned...")
def load_services() -> tuple[ModelService, Explainer]:
    model_svc = ModelService()
    explainer_svc = Explainer(model_svc)
    return model_svc, explainer_svc


@st.cache_data(show_spinner=False)
def load_research_artifacts() -> dict[str, Any]:
    return {
        "metadata": read(ML / "model_metadata.json", Metadata).model_dump(),
        "evaluation": read(EVAL / "evaluation_metrics.json", Evaluation).model_dump(by_alias=True),
        "comparison": comparison().model_dump(by_alias=True),
        "matrix": read(EVAL / "confusion_matrix.json", Matrix).model_dump(),
        "dataset": read(DATASET / "dataset_statistics.json", Dataset).model_dump(),
        "model_details": model_details(EVAL).model_dump(),
    }


def init_session() -> None:
    defaults = {
        "history": [],
        "explanations": {},
        "total_rows": 0,
        "count_individual": 0,
        "count_batch": 0,
        "count_reports": 0,
        "last_individual_id": None,
        "last_batch_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


class HistoryFullError(RuntimeError):
    """The current session has reached its history limit."""


def record_screening(kind: str, inputs: list[dict[str, Any]], lines: list[int], results: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    sid = "SK-" + uuid.uuid4().hex[:12].upper()
    if len(st.session_state.history) >= 50:
        raise HistoryFullError
    positive = sum(1 for r in results if r["prediction"] == 1)
    snapshot = {
        "id": sid,
        "kind": kind,
        "time": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "model": "Random Forest Tuned",
        "model_version": meta["version"],
        "threshold": meta["threshold"],
        "inputs": inputs,
        "lines": lines,
        "results": results,
        "rows": len(inputs),
        "positive": positive,
        "negative": len(inputs) - positive,
        "warned": sum(1 for r in results if r.get("warnings")),
    }
    st.session_state.history.insert(0, snapshot)
    st.session_state.total_rows += len(inputs)
    if kind == "individual":
        st.session_state.count_individual += 1
    else:
        st.session_state.count_batch += 1
    return sid


def get_explanation(explainer_svc: Explainer, sid: str, line: int, row_dict: dict[str, Any]) -> dict[str, Any]:
    cache = st.session_state.explanations.setdefault(sid, {})
    if line in cache:
        return cache[line]
    parsed = Input.model_validate(row_dict)
    res = explainer_svc.explain(parsed)
    cache[line] = res
    return res


# ---------------------------------------------------------------------------
# Report generators (PDF via fpdf2, XLSX via openpyxl)
# ---------------------------------------------------------------------------
def build_pdf_bytes(snapshot: dict[str, Any], explanations: list[tuple[int, dict[str, Any]]]) -> bytes:
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(16, 45, 64)
    pdf.cell(0, 9, f"DiaPredict - Laporan Hasil Skrining {'Massal' if snapshot['kind'] == 'batch' else 'Individu'}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(71, 97, 115)
    pdf.cell(0, 6, f"ID Skrining: {snapshot['id']}  |  Waktu: {snapshot['time']}  |  Model: {snapshot['model']} v{snapshot['model_version']}  |  Ambang: {snapshot['threshold']:.2f}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_text_color(16, 45, 64)
    pdf.cell(0, 6, f"Jumlah data: {snapshot['rows']}  |  Terindikasi (Kelas 1): {snapshot['positive']}  |  Tidak terindikasi (Kelas 0): {snapshot['negative']}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(15, 118, 110)
    pdf.set_text_color(255, 255, 255)
    widths = [14, 18, 12, 16, 18, 22, 16, 14, 18, 14, 22]
    headers = ["Baris", "Gender", "Usia", "HT", "Jantung", "Merokok", "IMT", "HbA1c", "Glukosa", "Kelas", "Skor"]
    for w, h in zip(widths, headers):
        pdf.cell(w, 7, h, border=1, fill=True, align="C")
    pdf.ln()
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(16, 45, 64)
    for ln, inp, res in zip(snapshot["lines"], snapshot["inputs"], snapshot["results"]):
        vals = [
            str(ln), str(inp["gender"]), str(inp["age"]), str(inp["hypertension"]),
            str(inp["heart_disease"]), str(inp["smoking_history"]), f"{inp['bmi']:.2f}",
            f"{inp['HbA1c_level']:.1f}", str(inp["blood_glucose_level"]),
            str(res["prediction"]), f"{res['score']*100:.2f}%",
        ]
        for w, v in zip(widths, vals):
            pdf.cell(w, 6, v, border=1, align="C")
        pdf.ln()

    if explanations:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(16, 45, 64)
        pdf.cell(0, 8, "Penjelasan Model (SHAP TreeExplainer)", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(71, 97, 115)
        pdf.cell(0, 6, f"Cakupan: {len(explanations)} dari {snapshot['rows']} baris disertai penjelasan SHAP.", new_x="LMARGIN", new_y="NEXT")
        for ln, exp in explanations:
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(15, 118, 110)
            pdf.cell(0, 6, f"Baris sumber {ln} | Base value: {exp['base_value']:.6f} | Output: {exp['model_output']:.6f}", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 8.5)
            pdf.set_text_color(16, 45, 64)
            for c in exp["contributions"]:
                pdf.cell(0, 5, f"#{c['rank']} {c['feature']} ({c['input_value']}): {c['shap_value']:+.6f} [{c['direction']}]", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
        pdf.set_font("Helvetica", "I", 8.5)
        pdf.multi_cell(0, 5, SHAP_NOTICE)

    pdf.ln(5)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(71, 97, 115)
    pdf.multi_cell(0, 5, DISCLAIMER)
    return bytes(pdf.output())


def build_xlsx_bytes(snapshot: dict[str, Any], explanations: list[tuple[int, dict[str, Any]]]) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Ringkasan"
    ws.append(["DiaPredict", "Laporan Hasil Skrining"])
    for k, v in [
        ("ID Skrining", snapshot["id"]),
        ("Waktu", snapshot["time"]),
        ("Model", snapshot["model"]),
        ("Versi", snapshot["model_version"]),
        ("Ambang", float(snapshot["threshold"])),
        ("Jumlah data", int(snapshot["rows"])),
        ("Terindikasi (Kelas 1)", int(snapshot["positive"])),
        ("Tidak terindikasi (Kelas 0)", int(snapshot["negative"])),
    ]:
        ws.append([k, v])

    ws_data = wb.create_sheet("Hasil Skrining")
    ws_data.append(["Baris", *FEATURE_ORDER, "prediction", "score", "label", "warnings"])
    for ln, inp, res in zip(snapshot["lines"], snapshot["inputs"], snapshot["results"]):
        ws_data.append([
            int(ln),
            *[inp[k] for k in FEATURE_ORDER],
            int(res["prediction"]),
            float(res["score"]),
            str(res["label"]),
            " ".join(res.get("warnings", [])) or "Tidak ada",
        ])

    if explanations:
        ws_shap = wb.create_sheet("Penjelasan SHAP")
        ws_shap.append(["Baris", "Peringkat", "Atribut", "Nilai Input", "Nilai SHAP", "Nilai Absolut", "Arah", "Base Value", "Model Output", "Residual"])
        for ln, exp in explanations:
            for c in exp["contributions"]:
                ws_shap.append([
                    int(ln), int(c["rank"]), str(c["feature"]), c["input_value"],
                    float(c["shap_value"]), float(c["absolute_value"]), str(c["direction"]),
                    float(exp["base_value"]), float(exp["model_output"]), float(exp["additivity_residual"]),
                ])

    ws_safe = wb.create_sheet("Catatan Keselamatan")
    ws_safe.append(["Kategori", "Keterangan"])
    ws_safe.append(["Keselamatan", DISCLAIMER])
    if explanations:
        ws_safe.append(["Penjelasan SHAP", SHAP_NOTICE])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def render_explanation(exp: dict[str, Any]) -> None:
    st.markdown("#### Penjelasan Hasil Prediksi (SHAP TreeExplainer)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Kelas dijelaskan", "1 · Diabetes")
    c2.metric("Nilai dasar (Base)", fmt_num(exp["base_value"], 6))
    c3.metric("Keluaran model", fmt_num(exp["model_output"], 6))
    c4.metric("Residual", f"{exp['additivity_residual']:.2e}")

    df_exp = pd.DataFrame(exp["contributions"])
    st.markdown("**Faktor Dominan (3 Terbesar secara Absolut)**")
    for c in exp["contributions"][:3]:
        st.write(f"- **{c['label']}** ({fmt_input(c['feature'], c['input_value'])}): `{c['shap_value']:+.6f}` ({c['direction']})")

    chart_df = df_exp[["label", "shap_value"]].set_index("label")
    st.bar_chart(chart_df, horizontal=True, color="#0d9488")
    st.dataframe(
        df_exp[["rank", "label", "input_value", "shap_value", "direction"]].rename(
            columns={"rank": "Peringkat", "label": "Atribut", "input_value": "Nilai Input", "shap_value": "Nilai SHAP", "direction": "Arah"}
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(SHAP_NOTICE)


def render_feature_target(data: dict[str, Any]) -> None:
    """Display exported statistics directly. Axis limits only control drawing."""
    groups = data["numerical"]
    axes = {"age": 80, "bmi": 40, "HbA1c_level": 8, "blood_glucose_level": 240}
    classes = ("0", "1")

    def number(value: float) -> str:
        display = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return format(display, ",.2f").translate(str.maketrans(",.", ".,")).rstrip("0").rstrip(",")

    st.subheader("Feature vs Target (Diabetes 0 vs 1)")
    st.caption(
        "Sumber: feature_vs_target.json · Dataset asli setelah penghapusan duplikat. "
        "Perbandingan ini bersifat deskriptif dan tidak menunjukkan hubungan sebab-akibat."
    )
    if not all(key in groups.get(c, {}) for c in classes for key in axes):
        st.warning("Statistik numerik untuk kedua kelas belum lengkap.")
    else:
        st.markdown("#### Jumlah observasi per kelas")
        with st.container(key="target_counts"):
            for col, c in zip(st.columns(2), classes):
                col.metric(f"Diabetes {c}", fmt_num(groups[c]["age"]["count"]))
        st.markdown("#### Statistik numerik per kelas")
        st.caption("Mean = rata-rata · Median = nilai tengah · Std = simpangan baku")
        rows, charts = [], []
        for key, limit in axes.items():
            label = escape(LABELS[key])
            for stat in ("Mean", "Median", "Std"):
                heading = f'<th scope="rowgroup" rowspan="3">{label}</th>' if stat == "Mean" else ""
                cells = "".join(f'<td>{number(groups[c][key][stat.lower()])}</td>' for c in classes)
                rows.append(f'<tr>{heading}<th scope="row">{stat}</th>{cells}</tr>')
            bars = []
            for c in classes:
                mean = groups[c][key]["mean"]
                bars.append(
                    f'<div class="ft-bar"><span>Diabetes {c}</span>'
                    f'<progress aria-hidden="true" class="ft-c{c}" max="{limit}" value="{mean}"></progress>'
                    f'<strong>{number(mean)}</strong></div>'
                )
            charts.append(
                f'<section><b>{label}</b><small>0 – {limit}</small>{"".join(bars)}</section>'
            )
        st.html(
            '<div class="ft"><table aria-label="Statistik numerik per kelas"><thead><tr>'
            '<th>Fitur</th><th>Statistik</th><th>Diabetes 0</th><th>Diabetes 1</th>'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        )
        st.markdown("#### Perbandingan rata-rata (Mean)")
        st.caption("Bandingkan kedua batang dalam satu fitur. Setiap fitur memiliki satuan dan skala sendiri.")
        st.html(
            '<div class="ft-legend"><span class="ft-c0">Diabetes 0</span>'
            '<span class="ft-c1">Diabetes 1</span></div>'
            f'<div class="ft-grid">{"".join(charts)}</div>'
        )

    st.markdown("#### Proporsi positif per kategori")
    st.caption("Batang menunjukkan persentase observasi Diabetes 1 dalam setiap kategori pada skala 0–100%.")
    categories = data.get("categorical_positive_rate")
    if not categories:
        st.info("Data proporsi positif per kategori belum tersedia.")
        return
    tables = []
    for key, items in categories.items():
        rows = []
        for category, item in items.items():
            rate = item["positive_rate"]
            rows.append(
                f'<tr><th scope="row">{escape(fmt_input(key, category))}</th>'
                f'<td>{fmt_num(item["count"])}</td><td>{fmt_pct(rate)}'
                f'<progress aria-hidden="true" class="ft-c1" max="1" value="{rate}"></progress></td></tr>'
            )
        tables.append(
            f'<div class="ft"><table><caption>{escape(LABELS[key])}</caption>'
            '<thead><tr><th>Kategori</th><th>Observasi</th><th>Positif (%)</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
        )
    st.html(f'<div class="ft-grid">{"".join(tables)}</div>')


def presentation_assets() -> tuple[str, str, str]:
    """Only bundled assets enter the HTML templates, never session or upload data."""
    assets = ROOT / "assets"
    ui = assets / "streamlit"

    def embedded(path: Path) -> str:
        return base64.b64encode(path.read_bytes()).decode("ascii")

    font = embedded(ui / "plus-jakarta-sans-latin-wght-normal.woff2")
    css = (ui / "theme.css").read_text(encoding="utf-8").replace("__FONT__", font)
    css += (ui / "icons.css").read_text(encoding="utf-8")
    return css, embedded(assets / "logo/diapredict.svg"), embedded(assets / "illustrations/health.svg")


def main() -> None:
    st.set_page_config(page_title="DiaPredict v1.0", page_icon="🩺", layout="wide")
    css, logo, illustration = presentation_assets()
    theme = getattr(getattr(st.context, "theme", None), "type", "light")
    mode = "dark" if theme == "dark" else "light"
    st.markdown(f'<style>{css}</style><span hidden class="dp-{mode}"></span>', unsafe_allow_html=True)
    init_session()
    model_svc, explainer_svc = load_services()
    model_status = model_svc.status()
    shap_status = explainer_svc.status()
    artifacts = load_research_artifacts()
    ds_details = dataset_details(model_svc, DATASET).model_dump()

    with st.sidebar:
        st.markdown(
            f'<div class="dp-brand"><img alt="" width="44" src="data:image/svg+xml;base64,{logo}">'
            '<div>DiaPredict <small>v1.0</small><span>Skrining &amp; Analisis Diabetes</span></div></div>'
            '<div class="dp-label">Navigasi utama</div>', unsafe_allow_html=True,
        )
        page = st.radio("Navigasi Utama", MENU_ITEMS, label_visibility="collapsed")
        st.divider()
        st.markdown("**Prototipe Akademik**")
        st.caption(
            f"Model: {'Siap' if model_status['prediction_ready'] else 'Belum siap'} · "
            f"SHAP: {'Siap' if shap_status['explanation_ready'] else 'Belum siap'}"
        )

    st.info(DISCLAIMER, icon=":material/info:")

    # 1. BERANDA
    if page == "Beranda":
        st.markdown(
            '<section class="dp-hero"><div><b>Beranda · DiaPredict v1.0</b>'
            '<h1>Skrining dan analisis risiko diabetes</h1>'
            '<p>Random Forest Tuned v1.0.0 · Ambang 0,55</p><p>Bukan diagnosis medis.</p></div>'
            f'<img alt="" src="data:image/svg+xml;base64,{illustration}"></section>',
            unsafe_allow_html=True,
        )
        st.subheader("Aktivitas Sesi")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Data Dianalisis", fmt_num(st.session_state.total_rows))
        c2.metric("Skrining Individu", fmt_num(st.session_state.count_individual))
        c3.metric("Skrining Massal", fmt_num(st.session_state.count_batch))
        c4.metric("Laporan Dibuat", fmt_num(st.session_state.count_reports))
        st.subheader("Kesiapan Sistem")
        s1, s2, s3 = st.columns(3)
        s1.metric("Integritas Artefak", "Terverifikasi" if model_status.get("integrity_verified") else "Gagal")
        s2.metric("Inferensi Model", "Siap" if model_status["prediction_ready"] else "Tidak siap")
        s3.metric("SHAP TreeExplainer", "Siap" if shap_status["explanation_ready"] else "Tidak siap")

    # 2. SKRINING INDIVIDU
    elif page == "Skrining Individu":
        st.header("Skrining Individu")
        st.caption("Gunakan data sintetis tanpa identitas. Hasil tersimpan sementara selama sesi.")
        st.markdown(
            """<style>
            .stMain .stForm input::placeholder {
                color: var(--muted); opacity: .85; font-weight: 400;
            }
            </style>""",
            unsafe_allow_html=True,
        )
        manual_bmi = st.checkbox("Masukkan IMT langsung")
        with st.form("form_individu"):
            col1, col2 = st.columns(2)
            with col1:
                gender = st.selectbox("Jenis kelamin", ["Female", "Male", "Other"], index=None,
                                      placeholder="Pilih jenis kelamin", format_func=lambda x: GENDER_MAP[x])
                age = st.number_input("Usia (tahun)", min_value=0.01, max_value=125.0, value=None,
                                      placeholder="Contoh: 42", step=1.0)
                hypertension = st.selectbox("Hipertensi", [0, 1], index=None,
                                            placeholder="Pilih status hipertensi", format_func=lambda x: BIN_MAP[x])
                heart_disease = st.selectbox("Penyakit jantung", [0, 1], index=None,
                                             placeholder="Pilih status penyakit jantung", format_func=lambda x: BIN_MAP[x])
            with col2:
                smoking_history = st.selectbox("Riwayat merokok", list(SMOKE_MAP.keys()), index=None,
                                               placeholder="Pilih riwayat merokok", format_func=lambda x: SMOKE_MAP[x])
                if manual_bmi:
                    bmi = st.number_input("IMT (kg/m²)", min_value=1.0, max_value=200.0, value=None,
                                          placeholder="Contoh: 24", step=0.1)
                else:
                    weight = st.number_input("Berat badan (kg)", min_value=1.0, max_value=300.0, value=None,
                                             placeholder="Contoh: 65", step=0.5)
                    height = st.number_input("Tinggi badan (cm)", min_value=30.0, max_value=250.0, value=None,
                                             placeholder="Contoh: 165", step=0.5)
                hba1c = st.number_input("HbA1c (%)", min_value=0.1, max_value=100.0, value=None,
                                        placeholder="Contoh: 5,5", step=0.1)
                glucose = st.number_input("Glukosa darah (mg/dL)", min_value=1.0, max_value=2000.0, value=None,
                                          placeholder="Contoh: 100", step=1.0)
            submitted = st.form_submit_button("Jalankan Analisis", type="primary")

        if submitted:
            required = {
                "jenis kelamin": gender, "usia": age, "hipertensi": hypertension,
                "penyakit jantung": heart_disease, "riwayat merokok": smoking_history,
                "HbA1c": hba1c, "glukosa darah": glucose,
            }
            if manual_bmi:
                required["IMT"] = bmi
            else:
                required.update({"berat badan": weight, "tinggi badan": height})
            missing = [label for label, value in required.items() if value is None]
            if missing:
                st.error("Lengkapi kolom berikut sebelum menjalankan analisis: " + ", ".join(missing) + ".")
                return
            if not manual_bmi:
                bmi = weight / ((height / 100.0) ** 2)
            try:
                inp = Input(
                    gender=gender,
                    age=float(age),
                    hypertension=int(hypertension),
                    heart_disease=int(heart_disease),
                    smoking_history=smoking_history,
                    bmi=float(bmi),
                    HbA1c_level=float(hba1c),
                    blood_glucose_level=float(glucose),
                )
                results = model_svc.results([inp])
                sid = record_screening("individual", [inp.model_dump()], [1], results, artifacts["metadata"])
                st.session_state.last_individual_id = sid
            except HistoryFullError:
                st.error("Riwayat penuh (50 skrining). Hapus catatan atau akhiri sesi.")
            except ValidationError:
                st.error("Data skrining belum valid. Periksa isian dan satuan setiap kolom.")
            except Exception:
                st.error("Skrining individu gagal. Periksa status model dan coba lagi.")

        last_id = st.session_state.last_individual_id
        snap = next((s for s in st.session_state.history if s["id"] == last_id), None)
        if snap:
            res = snap["results"][0]
            st.success(f"**Kelas {res['prediction']}** — {res['label']}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Skor Model Kelas Diabetes", fmt_pct(res["score"]))
            c2.metric("Ambang Klasifikasi", fmt_num(snap["threshold"], 2))
            c3.metric("ID Skrining (Anonim)", snap["id"])
            st.progress(min(max(float(res["score"]), 0.0), 1.0))
            st.caption("Skor model bukan probabilitas klinis terkalibrasi.")
            if res.get("warnings"):
                st.warning(" ".join(res["warnings"]))

            cached_exp = st.session_state.explanations.get(snap["id"], {}).get(1)
            if cached_exp:
                render_explanation(cached_exp)
            elif st.button("Jelaskan Hasil Prediksi (SHAP)", disabled=not shap_status["explanation_ready"]):
                try:
                    with st.spinner("Menghitung penjelasan SHAP..."):
                        exp = get_explanation(explainer_svc, snap["id"], 1, snap["inputs"][0])
                    render_explanation(exp)
                except Exception:
                    st.error("Penjelasan SHAP belum tersedia. Hasil skrining tetap dapat digunakan.")

    # 3. SKRINING MASSAL
    elif page == "Skrining Massal":
        st.header("Skrining Massal (CSV)")
        template_bytes = (ROOT / "data/templates/template.csv").read_bytes()
        st.download_button("Unduh Template CSV", data=template_bytes, file_name="template.csv", mime="text/csv")
        uploaded = st.file_uploader("Unggah berkas CSV UTF-8 (1–100 baris, maks. 1 MB)", type=["csv"])
        if uploaded is not None:
            if uploaded.size > 1024 * 1024:
                st.error("Ukuran berkas melebihi batas 1 MB.")
            else:
                try:
                    df_csv = pd.read_csv(uploaded)
                    if list(df_csv.columns) != FEATURE_ORDER:
                        st.error(f"Urutan kolom harus persis: {', '.join(FEATURE_ORDER)}")
                    elif not (1 <= len(df_csv) <= 100):
                        st.error("Jumlah baris harus antara 1 sampai 100.")
                    else:
                        parsed_rows = [Input.model_validate(rec) for rec in df_csv.to_dict(orient="records")]
                        if st.button("Jalankan Analisis Massal", type="primary"):
                            results = model_svc.results(parsed_rows)
                            lines = list(range(2, len(parsed_rows) + 2))
                            sid = record_screening("batch", [r.model_dump() for r in parsed_rows], lines, results, artifacts["metadata"])
                            st.session_state.last_batch_id = sid
                except HistoryFullError:
                    st.error("Riwayat penuh (50 skrining). Hapus catatan atau akhiri sesi.")
                except ValidationError:
                    st.error("Seluruh batch ditolak. Periksa format dan nilai setiap baris sesuai templat.")
                except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
                    st.error("Berkas CSV tidak dapat dibaca. Pastikan format UTF-8 dan angka valid.")
                except Exception:
                    st.error("Skrining massal gagal. Periksa berkas dan status model, lalu coba lagi.")

        batch_snap = next((s for s in st.session_state.history if s["id"] == st.session_state.last_batch_id), None)
        if batch_snap:
            st.subheader(f"Hasil Batch {batch_snap['id']}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Data Dianalisis", fmt_num(batch_snap["rows"]))
            c2.metric("Terindikasi (Kelas 1)", fmt_num(batch_snap["positive"]))
            c3.metric("Tidak Terindikasi (Kelas 0)", fmt_num(batch_snap["negative"]))
            rows_tbl = [
                {"Baris": ln, "Kelas": r["prediction"], "Skor (%)": round(r["score"] * 100, 2), "Label": r["label"], **inp}
                for ln, inp, r in zip(batch_snap["lines"], batch_snap["inputs"], batch_snap["results"])
            ]
            st.dataframe(pd.DataFrame(rows_tbl), use_container_width=True, hide_index=True)

            chosen_line = st.selectbox("Pilih baris sumber untuk penjelasan SHAP (on-demand)", batch_snap["lines"])
            idx = batch_snap["lines"].index(chosen_line)
            if st.button("Jelaskan Baris Terpilih (SHAP)", disabled=not shap_status["explanation_ready"]):
                try:
                    with st.spinner("Menghitung SHAP..."):
                        exp = get_explanation(explainer_svc, batch_snap["id"], chosen_line, batch_snap["inputs"][idx])
                    render_explanation(exp)
                except Exception:
                    st.error("Penjelasan SHAP belum tersedia. Hasil skrining tetap dapat digunakan.")
            elif chosen_line in st.session_state.explanations.get(batch_snap["id"], {}):
                render_explanation(st.session_state.explanations[batch_snap["id"]][chosen_line])

    # 4. RIWAYAT SKRINING
    elif page == "Riwayat Skrining":
        st.header("Riwayat Skrining Sesi")
        if not st.session_state.history:
            st.info("Belum ada riwayat skrining pada sesi ini.")
        else:
            tbl = [
                {"ID": s["id"], "Waktu": s["time"], "Jenis": "Massal" if s["kind"] == "batch" else "Individu", "Baris": s["rows"], "Positif": s["positive"], "Negatif": s["negative"]}
                for s in st.session_state.history
            ]
            st.dataframe(pd.DataFrame(tbl), use_container_width=True, hide_index=True)
            del_id = st.selectbox("Pilih ID untuk dihapus", [s["id"] for s in st.session_state.history])
            c1, c2 = st.columns(2)
            if c1.button("Hapus Riwayat Terpilih"):
                st.session_state.history = [s for s in st.session_state.history if s["id"] != del_id]
                st.session_state.explanations.pop(del_id, None)
                st.rerun()
            if c2.button("Akhiri Sesi (Hapus Semua)"):
                for k in ("history", "explanations", "total_rows", "count_individual", "count_batch", "count_reports", "last_individual_id", "last_batch_id"):
                    del st.session_state[k]
                st.rerun()

    # 5. LAPORAN SKRINING
    elif page == "Laporan Skrining":
        st.header("Laporan Skrining (PDF & Excel)")
        if not st.session_state.history:
            st.info("Belum ada hasil skrining untuk diekspor.")
        else:
            src_id = st.selectbox("Pilih sumber skrining", [s["id"] for s in st.session_state.history])
            snap = next(s for s in st.session_state.history if s["id"] == src_id)
            avail_exps = sorted(st.session_state.explanations.get(src_id, {}).items())
            include_shap = st.checkbox("Sertakan Penjelasan Model (SHAP)", value=False, disabled=not avail_exps)
            chosen_exps = avail_exps if (include_shap and avail_exps) else []
            c1, c2 = st.columns(2)
            try:
                pdf_bytes = build_pdf_bytes(snap, chosen_exps)
                xlsx_bytes = build_xlsx_bytes(snap, chosen_exps)
            except Exception:
                st.error("Laporan belum dapat dibuat. Pilih kembali sumber skrining dan coba lagi.")
                return
            if c1.download_button("Unduh Laporan PDF", data=pdf_bytes, file_name=f"DiaPredict_{snap['id']}.pdf", mime="application/pdf"):
                st.session_state.count_reports += 1
            if c2.download_button("Unduh Laporan Excel (XLSX)", data=xlsx_bytes, file_name=f"DiaPredict_{snap['id']}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"):
                st.session_state.count_reports += 1

    # 6. PERFORMA MODEL
    elif page == "Performa Model":
        st.header("Performa Model — Random Forest Tuned v1.0.0")
        ev = artifacts["evaluation"]
        m = artifacts["matrix"]
        md = artifacts["model_details"]
        cols = st.columns(3)
        for i, (k, label) in enumerate([("Accuracy", "Akurasi"), ("Precision", "Presisi"), ("Recall", "Sensitivitas"), ("F1-Score", "F1-Score"), ("ROC-AUC", "ROC-AUC"), ("Average Precision", "Average Precision")]):
            cols[i % 3].metric(label, fmt_pct(ev[k]))
        st.subheader("Confusion Matrix (Data Pengujian: 19.230)")
        st.dataframe(pd.DataFrame([[m["TN"], m["FP"]], [m["FN"], m["TP"]]], index=["Aktual 0", "Aktual 1"], columns=["Prediksi 0", "Prediksi 1"]), use_container_width=True)
        st.warning(f"Sensitivitas {fmt_pct(ev['Recall'])}: {fmt_num(m['FN'])} dari {fmt_num(m['FN']+m['TP'])} kasus positif terlewat.")
        st.subheader("Perbandingan Algoritma (Validation Set)")
        st.dataframe(pd.DataFrame(md["algorithms"]), use_container_width=True, hide_index=True)
        st.subheader("Global SHAP (1.000 sampel stratified X_test)")
        gs = md["global_shap"]
        st.bar_chart(pd.DataFrame(gs["features"]).set_index("feature")["mean_absolute_shap"], horizontal=True, color="#0d9488")
        st.subheader("Feature Importance")
        st.dataframe(pd.DataFrame(md["feature_importance"]), use_container_width=True, hide_index=True)
        st.subheader("Overfitting Analysis (Train / Validation / Test)")
        st.dataframe(pd.DataFrame(md["overfitting"]), use_container_width=True, hide_index=True)

    # 7. ANALISIS DATASET
    elif page == "Analisis Dataset":
        st.header("Analisis Dataset Penelitian")
        ds = artifacts["dataset"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Data Awal", fmt_num(ds["total_original"]))
        c2.metric("Duplikat Dihapus", fmt_num(ds["duplicates_removed"]))
        c3.metric("Data Bersih", fmt_num(ds["total_cleaned"]))
        c4.metric("Split (Train/Val/Test)", f"{fmt_num(ds['train'])} / {fmt_num(ds['validation'])} / {fmt_num(ds['test'])}")
        st.subheader("Distribusi Kategorikal Lengkap (96.146 Observasi)")
        for col_name, group in ds_details["categorical_distributions"]["categories"].items():
            st.markdown(f"**{col_name}**")
            st.dataframe(pd.DataFrame([{"Kategori": k, "Jumlah": v, "Persentase (%)": round(group["percentages"][k], 2)} for k, v in group["counts"].items()]), use_container_width=True, hide_index=True)
        render_feature_target(ds_details["feature_vs_target"])
        st.subheader("Skor Mutual Information (MISelector.ranking_)")
        st.bar_chart(pd.DataFrame(ds_details["mutual_information"]).set_index("feature")["score"], horizontal=True, color="#0d9488")
        st.subheader("Matriks Korelasi Pearson (7×7)")
        corr = ds_details["correlation"]
        st.dataframe(pd.DataFrame(corr["matrix"], index=corr["features"], columns=corr["features"]), use_container_width=True)

    # 8. PEMANTAUAN MODEL
    elif page == "Pemantauan Model":
        with st.container(key="monitor_intro"):
            st.header("Pemantauan Model & Aktivitas Sesi")
            st.caption("Periksa kesiapan model dan SHAP, lalu bandingkan distribusi masukan sesi ini dengan dataset referensi.")
            s1, s2, s3, s4 = st.columns(4)
        s1.metric("Model & Versi", "RF Tuned v1.0.0")
        s2.metric("Ambang Klasifikasi", "0,55")
        s3.metric("Status Prediksi", "Siap" if model_status["prediction_ready"] else "Tidak siap")
        s4.metric("Status SHAP", "Siap" if shap_status["explanation_ready"] else "Tidak siap")

        st.subheader("Aktivitas & Distribusi Sesi")
        all_inputs = [inp for s in st.session_state.history for inp in s["inputs"]]
        all_preds = [r for s in st.session_state.history for r in s["results"]]
        if not all_inputs:
            st.markdown(
                """
                <div class="dp-empty">
                    <div class="dp-pulse" aria-hidden="true"></div>
                    <div>
                        <strong>Belum ada observasi skrining pada sesi ini</strong>
                        <p>Pilih <b>Skrining Individu</b> atau <b>Skrining Massal</b> di menu navigasi. Setelah skrining berhasil, jumlah observasi dan hasil per kelas akan muncul di sini.</p>
                        <p>Pemeriksaan <i>data drift</i> (PSI) tersedia mulai <b>10 observasi aktif</b> dengan 96.146 observasi sebagai referensi.</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            pos = sum(1 for r in all_preds if r["prediction"] == 1)
            a1, a2, a3 = st.columns(3)
            a1.metric("Observasi Aktif", fmt_num(len(all_inputs)))
            a2.metric("Prediksi Positif (Kelas 1)", fmt_num(pos))
            a3.metric("Prediksi Negatif (Kelas 0)", fmt_num(len(all_inputs) - pos))
            st.markdown("#### Pemeriksaan Data Drift (PSI)")
            if len(all_inputs) >= 10:
                rows_drift = []
                for col in ("age", "bmi", "HbA1c_level", "blood_glucose_level"):
                    bins = ds_details["distributions"][col]
                    desc = ds_details["descriptive"][col]
                    vals = [float(x[col]) for x in all_inputs]
                    counts = [0] * len(bins)
                    for v in vals:
                        idx = next((i for i, b in enumerate(bins) if (b["lower"] <= v <= b["upper"] if i == len(bins)-1 else b["lower"] <= v < b["upper"])), 0 if v < bins[0]["lower"] else len(bins)-1)
                        counts[idx] += 1
                    base_tot = sum(b["count"] for b in bins) or 1
                    psi = sum((max(counts[i]/len(vals), 1e-6) - max(bins[i]["count"]/base_tot, 1e-6)) * math.log(max(counts[i]/len(vals), 1e-6) / max(bins[i]["count"]/base_tot, 1e-6)) for i in range(len(bins)))
                    rows_drift.append({"Atribut": LABELS[col], "Mean Baseline": round(float(desc["mean"]), 2), "Mean Sesi": round(sum(vals)/len(vals), 2), "PSI": round(psi, 4)})
                st.caption("Rata-rata atribut pada dataset referensi dan sesi aktif, beserta nilai PSI.")
                st.dataframe(
                    pd.DataFrame(rows_drift), use_container_width=True, hide_index=True,
                    column_config={
                        "Atribut": st.column_config.TextColumn(width=150),
                        "Mean Baseline": st.column_config.NumberColumn("Referensi", width=76),
                        "Mean Sesi": st.column_config.NumberColumn("Sesi", width=56),
                        "PSI": st.column_config.NumberColumn(width=68),
                    },
                )
            else:
                st.info(f"Menunggu minimal 10 observasi sesi untuk menghitung PSI data drift (saat ini {len(all_inputs)} observasi).")

        st.warning(
            "**Batas interpretasi data drift**  \n"
            "Perubahan distribusi masukan saja tidak membuktikan penurunan akurasi model. "
            "Evaluasi akurasi memerlukan label diagnosis aktual (ground truth).",
            icon=":material/warning:",
        )

    # 9. EDUKASI DIABETES
    elif page == "Edukasi Diabetes":
        st.header("Pusat Edukasi Diabetes")
        st.caption("Materi edukasi umum, bukan rekomendasi medis individual.")
        for title, body in [
            ("Mengenal Diabetes", "Penyakit kronis ketika pankreas tidak menghasilkan cukup insulin atau tubuh tidak dapat menggunakannya secara efektif."),
            ("Jenis-Jenis Diabetes", "Meliputi Diabetes Tipe 1, Tipe 2, dan Gestasional."),
            ("Faktor Risiko", "Obesitas (IMT tinggi), kurang aktivitas fisik, hipertensi, riwayat merokok, usia, dan faktor genetik."),
            ("Gejala Diabetes", "Sering buang air kecil, haus berlebihan, mudah lapar, kelelahan, dan luka lambat sembuh."),
            ("Pemeriksaan HbA1c dan Glukosa Darah", "Menurut WHO, HbA1c ≥ 6,5% atau glukosa plasma puasa ≥ 126 mg/dL termasuk kriteria diagnostik yang dikonfirmasi tenaga medis."),
            ("Pola Makan Sehat", "Batasi gula tambahan dan lemak jenuh; perbanyak sayur, buah berserat, dan protein seimbang."),
            ("Aktivitas Fisik", "Anjuran aktivitas intensitas sedang minimal 150 menit per minggu."),
            ("Pencegahan Diabetes", "Terapkan perilaku CERDIK Kemenkes RI."),
            ("Mitos dan Fakta", "Hasil skrining negatif pada DiaPredict tidak menyingkirkan kemungkinan diabetes (sensitivitas 68,87%)."),
            ("Pertanyaan yang Sering Diajukan (FAQ)", "DiaPredict bukan alat diagnosis medis. Konsultasikan hasil dengan dokter atau fasilitas kesehatan."),
        ]:
            with st.expander(title):
                st.write(body)
        st.markdown(
            "**Referensi Resmi:**\n"
            "- [Kemenkes RI — PNPK DM Tipe 2 Dewasa 2026](https://jdih.kemkes.go.id/documents/keputusan-menteri-kesehatan-nomor-hk0107menkes3022026)\n"
            "- [PERKENI — Pedoman DM Tipe 2 2024](https://pbperkeni.or.id/unduhan)\n"
            "- [Kemenkes RI — Perilaku CERDIK](https://ayosehat.kemkes.go.id/perilaku-cerdik-dalam-mencegah-penyakit-tidak-menular)\n"
            "- [Ditjen Kesehatan Lanjutan — Edukasi Diabetesi](https://keslan.kemkes.go.id/view_artikel/3183/pentingnya-edukasi-pada-penderita-diabetes-diabetesi)\n"
            "- [Kemenkes RI — Deteksi Dini & Perawatan Diabetes](https://www.kemkes.go.id/id/pemerintah-perkuat-deteksi-dini-melalui-ckg-dan-layanan-perawatan-diabetes-di-indonesia)\n"
            "- [WHO — Diabetes Fact Sheet](https://www.who.int/news-room/fact-sheets/detail/diabetes)"
        )

    # 10. TENTANG SISTEM
    else:
        st.header("Tentang Sistem DiaPredict v1.0")
        st.write(
            "Prototipe akademik tahap Deployment CRISP-DM untuk skrining dan analisis risiko diabetes "
            "menggunakan **Random Forest Tuned v1.0.0** (ambang **0,55**) dengan **SHAP TreeExplainer**."
        )
        st.write("DiaPredict Academic menggunakan **Streamlit** untuk menjalankan skrining dan analisis secara lokal maupun di Streamlit Community Cloud.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        st.error("Halaman belum dapat ditampilkan. Coba lagi atau hubungi pengelola aplikasi.")
