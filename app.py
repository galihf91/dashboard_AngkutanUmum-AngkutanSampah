import streamlit as st
import pandas as pd
import folium
from streamlit_folium import folium_static
import requests
import hashlib
import json
import os
import math
import numpy as np
import plotly.express as px
from folium.plugins import BeautifyIcon
from folium.plugins import AntPath

# =====================
st.set_page_config(layout="wide")

# Cek Shapely
try:
    from shapely.geometry import shape, Point, LineString
    import itertools
    shapely_available = True
except ImportError:
    shapely_available = False
    st.warning("⚠️ Shapely tidak terinstal. Fitur analisis dampak angkot dan TPS tidak aktif. Install dengan: pip install shapely")

# CSS
st.markdown("""
<style>
    .stHorizontalBlock { gap: 0.2rem !important; }
    div[data-testid="column"] { padding: 0 !important; margin: 0 !important; }
    .stCheckbox label { font-size: 0.8rem !important; margin-bottom: 0 !important; padding: 2px 0 !important; }
    .stMarkdown { margin-bottom: 0 !important; }
    .stCheckbox { margin-bottom: -8px !important; }
    div[data-testid="column"] .stCheckbox { margin-bottom: -10px !important; }
</style>
""", unsafe_allow_html=True)

st.title("🚌🚛 Dashboard Terintegrasi Angkot & Persampahan Kab. Tangerang")
st.markdown("---")

# =========================
# 1. FUNGSI UTILITAS
# =========================
@st.cache_data
def load_angkot_data():
    df = pd.read_csv("rute_angkot_bersih.csv")
    df["urutan"] = pd.to_numeric(df["urutan"])
    return df

@st.cache_data
def load_geojson(file_path):
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            return json.load(f)
    else:
        st.warning(f"File GeoJSON tidak ditemukan: {file_path}")
        return None

@st.cache_data
def load_sampah_data(file_path):
    df = pd.read_excel(file_path)
    df.columns = df.columns.str.lower()
    if 'kecamatan' not in df.columns or 'produksi_sampah_ton' not in df.columns or 'tahun' not in df.columns:
        st.error("File sampah harus memiliki kolom: kecamatan, produksi_sampah_ton, tahun")
        return None
    df['kecamatan'] = df['kecamatan'].str.upper()
    return df

@st.cache_data
def load_macet_data(file_path):
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        required = ['nama_titik', 'kecamatan', 'latitude', 'longitude']
        if all(c in df.columns for c in required):
            return df
        else:
            st.warning("File titik kemacetan harus punya kolom: nama_titik, kecamatan, latitude, longitude")
    return None

@st.cache_data
def load_macet_lines(file_path):
    try:
        df = pd.read_excel(file_path)
        required = ['Nama Jalan', 'Koordinat Awal', 'Koordinat Akhir']
        if not all(col in df.columns for col in required):
            st.warning("File kemacetan harus memiliki kolom: Nama Jalan, Koordinat Awal, Koordinat Akhir")
            return None
        def parse_coord(coord_str):
            parts = str(coord_str).split(',')
            if len(parts) == 2:
                return float(parts[0].strip()), float(parts[1].strip())
            return None, None
        df['lat1'], df['lon1'] = zip(*df['Koordinat Awal'].apply(parse_coord))
        df['lat2'], df['lon2'] = zip(*df['Koordinat Akhir'].apply(parse_coord))
        df = df.dropna(subset=['lat1', 'lon1', 'lat2', 'lon2'])
        return df
    except Exception as e:
        st.error(f"Gagal membaca file kemacetan: {e}")
        return None

@st.cache_data
def get_route_cached(coords_tuple):
    coords = list(coords_tuple)
    if len(coords) < 2:
        return coords
    # Untuk segmen pendek (2 titik), langsung kirim kedua titik
    if len(coords) == 2:
        lat1, lon1 = coords[0]
        lat2, lon2 = coords[1]
        coord_str = f"{lon1},{lat1};{lon2},{lat2}"
    else:
        if len(coords) > 5:
            coords = [coords[0], coords[len(coords)//2], coords[-1]]
        coord_str = ";".join([f"{lon},{lat}" for lat, lon in coords])
    try:
        url = f"https://router.project-osrm.org/route/v1/driving/{coord_str}?overview=full&geometries=geojson"
        res = requests.get(url, timeout=10)
        res.raise_for_status()
        data = res.json()
        if data.get("routes") and len(data["routes"]) > 0:
            route = data["routes"][0]["geometry"]["coordinates"]
            return [(lat, lon) for lon, lat in route]
        else:
            return coords
    except Exception:
        return coords

def stable_color(kode):
    return "#" + hashlib.md5(kode.encode()).hexdigest()[:6]

def hitung_kebutuhan_truk(tonase_tahunan, kapasitas_truk, rit_per_hari):
    return math.ceil((tonase_tahunan / 365) / (kapasitas_truk * rit_per_hari))

def haversine(lat1, lon1, lat2, lon2):
    R = 6371000  # meter
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

def select_dispersed_points(points, n):
    if len(points) == 0:
        return []
    if n == 1:
        return [points[0]]
    selected = [points[0]]
    remaining = points[1:]
    while len(selected) < n and remaining:
        max_min_dist = -1
        best_idx = -1
        for i, p in enumerate(remaining):
            min_dist = min(np.linalg.norm(np.array(p) - np.array(s)) for s in selected)
            if min_dist > max_min_dist:
                max_min_dist = min_dist
                best_idx = i
        if best_idx >= 0:
            selected.append(remaining.pop(best_idx))
        else:
            break
    while len(selected) < n:
        selected.append(selected[-1])
    return selected

# =========================
# 2. LOAD DATA
# =========================
df_angkot = load_angkot_data()
rute_dict = {}
for kode, group in df_angkot.groupby("KODE_TRAYEK"):
    group = group.sort_values("urutan")
    coords = list(zip(group["lat"], group["lon"]))
    rute_dict[kode] = coords
all_trayek = sorted(list(rute_dict.keys()))

geojson_path = "batas_kecamatan_tangerang.geojson"
geojson_data = load_geojson(geojson_path)

sampah_path = "data_sampah_perkecamatan_19-24.xlsx"
df_sampah = load_sampah_data(sampah_path) if os.path.exists(sampah_path) else None

macet_path = "titik_kemacetan.csv"
df_macet = load_macet_data(macet_path) if os.path.exists(macet_path) else None

macet_lines_path = "data macet.xlsx"
df_macet_lines = load_macet_lines(macet_lines_path) if os.path.exists(macet_lines_path) else None

# =========================
# 3. SESSION STATE
# =========================
if "selected_trayek" not in st.session_state:
    st.session_state.selected_trayek = []
if "selected_kec_analysis" not in st.session_state:
    st.session_state.selected_kec_analysis = None
if "show_tps" not in st.session_state:
    st.session_state.show_tps = False
if "show_macet_points" not in st.session_state:
    st.session_state.show_macet_points = True
if "show_macet_lines" not in st.session_state:
    st.session_state.show_macet_lines = True

# =========================
# 4. SIDEBAR
# =========================
with st.sidebar:
    st.header("🗺️ Layer Peta")
    st.divider()
    
    if df_sampah is not None and geojson_data is not None:
        st.header("🔍 Fokus Kecamatan")
        kec_list = sorted(df_sampah['kecamatan'].unique())
        selected_kec = st.selectbox("Pilih kecamatan untuk fokus", ["-- Tidak --"] + kec_list, index=0)
        if selected_kec != "-- Tidak --":
            st.session_state.selected_kec_analysis = selected_kec
        else:
            st.session_state.selected_kec_analysis = None
        st.divider()
    
    st.header("🗑️ Data Sampah & Truk")
    if df_sampah is not None:
        tahun_list = sorted(df_sampah['tahun'].unique())
        selected_tahun = st.selectbox("Tahun analisis", tahun_list, index=len(tahun_list)-1)
        kapasitas_truk = st.number_input("Kapasitas truk besar (ton)", min_value=1.0, value=5.0, step=0.5)
        rit_per_hari = st.number_input("Ritase truk besar (per hari)", min_value=1, value=1, step=1)
        df_tahun = df_sampah[df_sampah['tahun'] == selected_tahun].copy()
        df_tahun['rata_per_hari_ton'] = df_tahun['produksi_sampah_ton'] / 365
        df_tahun['kebutuhan_truk'] = df_tahun['rata_per_hari_ton'].apply(lambda x: math.ceil(x / (kapasitas_truk * rit_per_hari)))
        if st.session_state.selected_kec_analysis is None:
            st.metric("🚛 Total Kebutuhan Truk per Hari", df_tahun['kebutuhan_truk'].sum())
        st.divider()
    else:
        st.error("File sampah tidak ditemukan.")
        selected_tahun = None
        kapasitas_truk, rit_per_hari = 5, 1
        df_tahun = None
    
    if shapely_available:
        st.header("🗑️ Optimalisasi TPS")
        kapasitas_truk_kecil = st.number_input("Kapasitas armada kecil (ton)", min_value=0.2, value=0.5, step=0.1)
        rit_kecil_per_hari = st.number_input("Rit armada kecil per hari", min_value=1, value=4, step=1)
        jumlah_tps_per_kec = st.slider("Jumlah TPS per kecamatan", min_value=1, max_value=10, value=2, step=1)
        st.session_state.update({
            'jumlah_tps_per_kec': jumlah_tps_per_kec,
            'kapasitas_truk_kecil': kapasitas_truk_kecil,
            'rit_kecil_per_hari': rit_kecil_per_hari
        })

# =========================
# 5. STATISTIK DAN ANALISIS (ISI DARI KODE ANDA YANG SUDAH BERFUNGSI)
# =========================
if df_sampah is not None and selected_tahun is not None:
    fokus_aktif = st.session_state.selected_kec_analysis is not None
    if fokus_aktif:
        # Mode kecamatan
        kec = st.session_state.selected_kec_analysis
        st.subheader(f"📊 Ringkasan Kecamatan {kec} - Tahun {selected_tahun}")
        df_kec_tahun = df_tahun[df_tahun['kecamatan'] == kec]
        if not df_kec_tahun.empty:
            prod_tahunan = df_kec_tahun['produksi_sampah_ton'].values[0]
            kebutuhan_truk = df_kec_tahun['kebutuhan_truk'].values[0]
            sampah_per_hari = prod_tahunan / 365
            col1, col2, col3 = st.columns(3)
            with col1: st.metric("🗑️ Produksi Tahunan", f"{prod_tahunan:,.0f} ton")
            with col2: st.metric("🚛 Kebutuhan Truk per Hari", f"{kebutuhan_truk} truk")
            with col3: st.metric("📦 Rata-rata per Hari", f"{sampah_per_hari:.1f} ton")
            # Prediksi kecamatan
            st.subheader(f"🔮 Prediksi Produksi Sampah {kec} 2025-2029")
            df_kec_hist = df_sampah[df_sampah['kecamatan'] == kec].sort_values('tahun', ascending=True)
            if len(df_kec_hist) >= 2:
                first_val = df_kec_hist.iloc[0]['produksi_sampah_ton']
                last_val = df_kec_hist.iloc[-1]['produksi_sampah_ton']
                first_year = df_kec_hist.iloc[0]['tahun']
                last_year = df_kec_hist.iloc[-1]['tahun']
                years_span = last_year - first_year
                cagr = (last_val / first_val) ** (1 / years_span) - 1 if first_val > 0 else 0.0
            else:
                cagr = 0.0
                last_val = df_kec_hist.iloc[-1]['produksi_sampah_ton']
                last_year = df_kec_hist.iloc[-1]['tahun']
            pred_years = [2025,2026,2027,2028,2029]
            pred_vals = [last_val * ((1 + cagr) ** (yr - last_year)) for yr in pred_years]
            pct_change = ((pred_vals[0] - last_val) / last_val) * 100
            delta_symbol = "▼" if pct_change < 0 else "▲"
            growth_label = "📈 Rata-rata pertumbuhan per tahun (CAGR)" if cagr >= 0 else "📉 Rata-rata penurunan per tahun (CAGR)"
            col1, col2 = st.columns(2)
            with col1: st.metric(f"Perubahan {last_year} → 2025", f"{pred_vals[0]:,.0f} ton", f"{delta_symbol} {abs(pct_change):.1f}%")
            with col2: st.metric(growth_label, f"{abs(cagr*100):.1f}%", "Berdasarkan data historis")
            st.caption(f"Prediksi 2025: {pred_vals[0]:,.0f} ton | 2029: {pred_vals[-1]:,.0f} ton")
            df_pred = pd.DataFrame({'tahun': pred_years, 'prediksi_tonase': pred_vals})
            fig = px.line(df_pred, x='tahun', y='prediksi_tonase', markers=True, title=f'Prediksi Produksi Sampah {kec} 2025-2029')
            fig.add_scatter(x=df_kec_hist['tahun'], y=df_kec_hist['produksi_sampah_ton'], mode='lines+markers', name='Aktual', line=dict(color='blue'))
            for i, yr in enumerate(pred_years):
                if i == 0: pct = ((pred_vals[i] - last_val) / last_val) * 100
                else: pct = ((pred_vals[i] - pred_vals[i-1]) / pred_vals[i-1]) * 100
                fig.add_annotation(x=yr, y=pred_vals[i], text=f"{pct:+.1f}%", showarrow=True, arrowhead=1, ax=0, ay=-20 if pct>=0 else 20, font=dict(color="green" if pct>=0 else "red", size=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning(f"Data untuk kecamatan {kec} tidak ditemukan.")
    else:
        # ========== MODE KABUPATEN (DEFAULT) ==========
        # 1. Grafik perbandingan produksi vs sampah tertangani
        st.subheader("📊 Perbandingan Produksi Sampah dengan Sampah Tertangani")
        sampah_tertangani_path = "data_sampah.xlsx"
        if os.path.exists(sampah_tertangani_path):
            df_sampah_tert = pd.read_excel(sampah_tertangani_path)
            df_sampah_tert.columns = df_sampah_tert.columns.str.upper()
            total_produksi = df_sampah.groupby('tahun')['produksi_sampah_ton'].sum().reset_index()
            total_produksi.columns = ['TAHUN', 'PRODUKSI']
            merged = pd.merge(total_produksi, df_sampah_tert, on='TAHUN', how='inner')
            merged['PERSEN_TERTANGANI'] = (merged['VOLUME SAMPAH YANG TERTANGANI'] / merged['PRODUKSI']) * 100
            
            fig_compare = px.line(merged, x='TAHUN', y=['PRODUKSI', 'VOLUME SAMPAH YANG TERTANGANI'],
                                  title='Produksi vs Sampah Tertangani (ton/tahun)',
                                  labels={'value':'Tonase', 'variable':'Jenis'},
                                  markers=True)
            fig_compare.update_layout(height=450)
            # Tambahkan anotasi persentase tertangani di atas garis produksi
            for i, row in merged.iterrows():
                fig_compare.add_annotation(x=row['TAHUN'], y=row['PRODUKSI'],
                                           text=f"Tertangani: {row['PERSEN_TERTANGANI']:.1f}%",
                                           showarrow=False, yshift=20, font=dict(size=9))
            st.plotly_chart(fig_compare, use_container_width=True)
            st.markdown("---")
        else:
            st.warning("File data_sampah.xlsx tidak ditemukan. Menampilkan grafik total produksi biasa.")
            # Fallback ke grafik total produksi lama
            total_per_tahun = df_sampah.groupby('tahun')['produksi_sampah_ton'].sum().reset_index().sort_values('tahun')
            fig_total = px.line(total_per_tahun, x='tahun', y='produksi_sampah_ton', title='Total Produksi Sampah Kabupaten Tangerang per Tahun', markers=True)
            fig_total.update_layout(height=400)
            st.plotly_chart(fig_total, use_container_width=True)
            st.markdown("---")
        
        # 2. Grafik batang per kecamatan (tahun terpilih)
        st.subheader(f"📊 Produksi Sampah Tahunan per Kecamatan - Tahun {selected_tahun}")
        df_prod = df_tahun.sort_values('produksi_sampah_ton', ascending=False)
        fig_bar = px.bar(df_prod, x='kecamatan', y='produksi_sampah_ton', title=f"Produksi Sampah {selected_tahun} (ton/tahun)", labels={'kecamatan':'Kecamatan', 'produksi_sampah_ton':'Tonase'}, color='produksi_sampah_ton', color_continuous_scale='Reds')
        fig_bar.update_layout(xaxis_tickangle=-45, height=500)
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown("---")
        
        # 3. Prediksi kabupaten (CAGR biasa)
        st.subheader("🔮 Prediksi Produksi Sampah Kabupaten Tangerang 2025-2029")
        total_per_tahun_pred = df_sampah.groupby('tahun')['produksi_sampah_ton'].sum().reset_index().sort_values('tahun', ascending=True)
        if len(total_per_tahun_pred) >= 2:
            first_val = total_per_tahun_pred.iloc[0]['produksi_sampah_ton']
            last_val = total_per_tahun_pred.iloc[-1]['produksi_sampah_ton']
            first_year = total_per_tahun_pred.iloc[0]['tahun']
            last_year = total_per_tahun_pred.iloc[-1]['tahun']
            years_span = last_year - first_year
            cagr = (last_val / first_val) ** (1 / years_span) - 1 if first_val > 0 else 0.0
        else:
            cagr = 0.0
            last_val = total_per_tahun_pred.iloc[-1]['produksi_sampah_ton']
            last_year = total_per_tahun_pred.iloc[-1]['tahun']
        pred_years = [2025,2026,2027,2028,2029]
        pred_totals = [last_val * ((1 + cagr) ** (yr - last_year)) for yr in pred_years]
        pct_change = ((pred_totals[0] - last_val) / last_val) * 100
        delta_symbol = "▼" if pct_change < 0 else "▲"
        growth_label = "📈 Rata-rata pertumbuhan per tahun (CAGR)" if cagr >= 0 else "📉 Rata-rata penurunan per tahun (CAGR)"
        col1, col2 = st.columns(2)
        with col1: st.metric(f"Perubahan {last_year} → 2025", f"{pred_totals[0]:,.0f} ton", f"{delta_symbol} {abs(pct_change):.1f}%")
        with col2: st.metric(growth_label, f"{abs(cagr*100):.1f}%", "Berdasarkan 2019-2024")
        st.caption(f"Prediksi 2025: {pred_totals[0]:,.0f} ton | 2029: {pred_totals[-1]:,.0f} ton")
        df_pred_kab = pd.DataFrame({'tahun': pred_years, 'prediksi_tonase': pred_totals})
        fig_pred = px.line(df_pred_kab, x='tahun', y='prediksi_tonase', markers=True, title='Prediksi Total Produksi Sampah Kabupaten Tangerang 2025-2029')
        fig_pred.add_scatter(x=total_per_tahun_pred['tahun'], y=total_per_tahun_pred['produksi_sampah_ton'], mode='lines+markers', name='Aktual', line=dict(color='blue'))
        for i, yr in enumerate(pred_years):
            if i == 0: pct = ((pred_totals[i] - last_val) / last_val) * 100
            else: pct = ((pred_totals[i] - pred_totals[i-1]) / pred_totals[i-1]) * 100
            fig_pred.add_annotation(x=yr, y=pred_totals[i], text=f"{pct:+.1f}%", showarrow=True, arrowhead=1, ax=0, ay=-20 if pct>=0 else 20, font=dict(color="green" if pct>=0 else "red", size=10))
        st.plotly_chart(fig_pred, use_container_width=True)
        with st.expander("Lihat tabel prediksi total kabupaten"):
            st.dataframe(df_pred_kab, use_container_width=True, hide_index=False)
        st.markdown("---")
        
        # 4. Tabel kebutuhan truk per kecamatan
        st.subheader("📊 Data Kebutuhan Truk per Kecamatan")
        df_display = df_tahun[['kecamatan', 'produksi_sampah_ton', 'rata_per_hari_ton', 'kebutuhan_truk']].sort_values('kebutuhan_truk', ascending=False)
        st.dataframe(df_display, use_container_width=True, hide_index=True)
        csv_data = df_display.to_csv(index=False)
        st.download_button("📥 Download Data (CSV)", csv_data, f"kebutuhan_truk_{selected_tahun}.csv", mime="text/csv")
        st.markdown("---")

# =========================
# 6. PETA DAN PILIHAN TRAYEK
# =========================
st.markdown("---")
st.subheader("🗺️ Peta Interaktif")

col_left, col_right = st.columns([1, 3])

with col_left:
    show_all_routes = st.checkbox("Tampilkan semua rute angkot", value=False, key="show_all_routes")
    
    with st.expander("📋 Pilih Trayek Angkot (manual)", expanded=False):
        if show_all_routes:
            cols_per_row = 2
            rows = [all_trayek[i:i+cols_per_row] for i in range(0, len(all_trayek), cols_per_row)]
            for row in rows:
                cols = st.columns(cols_per_row)
                for i, trayek in enumerate(row):
                    with cols[i]:
                        st.checkbox(trayek, value=True, disabled=True, key=f"chk_{trayek}_disabled")
            st.info("Semua trayek sedang ditampilkan. Nonaktifkan 'Tampilkan semua rute angkot' untuk memilih manual.")
        else:
            if 'selected_trayek' not in st.session_state:
                st.session_state.selected_trayek = []
            cols_per_row = 2
            rows = [all_trayek[i:i+cols_per_row] for i in range(0, len(all_trayek), cols_per_row)]
            for row in rows:
                cols = st.columns(cols_per_row)
                for i, trayek in enumerate(row):
                    with cols[i]:
                        checked = st.checkbox(trayek, value=(trayek in st.session_state.selected_trayek), key=f"chk_{trayek}")
                        if checked and trayek not in st.session_state.selected_trayek:
                            st.session_state.selected_trayek.append(trayek)
                        elif not checked and trayek in st.session_state.selected_trayek:
                            st.session_state.selected_trayek.remove(trayek)
    
    if shapely_available:
        if st.session_state.selected_kec_analysis is not None:
            tps_label = "🗑️ Tampilkan TPS di kecamatan ini"
        else:
            tps_label = "🗑️ Tampilkan TPS (semua kecamatan)"
        st.checkbox(tps_label, value=st.session_state.get('show_tps', False), key="show_tps")
    
    # Kontrol kemacetan
    if df_macet is not None:
        st.checkbox("📍 Tampilkan titik kemacetan", value=st.session_state.get('show_macet_points', True), key="show_macet_points")
    if df_macet_lines is not None:
        st.checkbox("🚦 Tampilkan garis kemacetan (AntPath)", value=st.session_state.get('show_macet_lines', True), key="show_macet_lines")
    
    if st.session_state.selected_kec_analysis is not None and shapely_available and geojson_data is not None:
        kec = st.session_state.selected_kec_analysis
        poly = None
        for feature in geojson_data['features']:
            props = feature['properties']
            nama = props.get('wadmkc') or props.get('KECAMATAN') or props.get('name')
            if nama and nama.upper() == kec.upper():
                poly = shape(feature['geometry'])
                break
        if poly:
            trayek_count = 0
            for kode, coords in rute_dict.items():
                for lat, lon in coords:
                    if poly.contains(Point(lon, lat)):
                        trayek_count += 1
                        break
            st.metric("🚌 Trayek Angkot Melewati", f"{trayek_count} trayek")

with col_right:
    analysis_mode = (st.session_state.selected_kec_analysis is not None and geojson_data is not None and shapely_available)
    m = folium.Map(location=[-6.2, 106.5], zoom_start=11)
    
    if analysis_mode:
        # ===== FOKUS KECAMATAN =====
        kec_name = st.session_state.selected_kec_analysis
        kec_feature = None
        for feature in geojson_data['features']:
            props = feature['properties']
            nama = props.get('wadmkc') or props.get('KECAMATAN') or props.get('name')
            if nama and nama.upper() == kec_name.upper():
                kec_feature = feature
                break
        if kec_feature is None:
            st.error(f"Kecamatan {kec_name} tidak ditemukan di GeoJSON.")
        else:
            poly = shape(kec_feature['geometry'])
            bounds = poly.bounds
            center_lat = (bounds[1] + bounds[3])/2
            center_lon = (bounds[0] + bounds[2])/2
            m = folium.Map(location=[center_lat, center_lon], zoom_start=13)
            
            def style_all(feature):
                props = feature['properties']
                nama = props.get('wadmkc') or props.get('KECAMATAN') or props.get('name')
                if nama and nama.upper() == kec_name.upper():
                    return {'color': 'blue', 'weight': 3, 'fillColor': 'lightblue', 'fillOpacity': 0.2}
                else:
                    return {'color': '#444', 'weight': 1, 'fillColor': '#222', 'fillOpacity': 0.6}
            folium.GeoJson(geojson_data, name="Wilayah", style_function=style_all,
                           tooltip=folium.GeoJsonTooltip(fields=['wadmkc'], aliases=['Kecamatan:'])).add_to(m)
            
            # Rute angkot
            if show_all_routes:
                trayek_in_kec = []
                for kode, coords in rute_dict.items():
                    for lat, lon in coords:
                        if poly.contains(Point(lon, lat)):
                            trayek_in_kec.append(kode)
                            break
                for kode in trayek_in_kec:
                    coords = rute_dict[kode]
                    if len(coords) >= 2:
                        route_coords = get_route_cached(tuple(coords))
                        folium.PolyLine(route_coords, color=stable_color(kode), weight=4, tooltip=f"Angkot {kode}").add_to(m)
                        folium.CircleMarker(location=coords[0], radius=2, color='green', fill=True, fill_color='green', popup=f"{kode} Start").add_to(m)
                        folium.CircleMarker(location=coords[-1], radius=2, color='red', fill=True, fill_color='red', popup=f"{kode} End").add_to(m)
                st.sidebar.success(f"Menampilkan {len(trayek_in_kec)} trayek yang melewati {kec_name}")
            else:
                selected_trayek = st.session_state.get('selected_trayek', [])
                trayek_in_kec = []
                for kode in selected_trayek:
                    coords = rute_dict.get(kode, [])
                    for lat, lon in coords:
                        if poly.contains(Point(lon, lat)):
                            trayek_in_kec.append(kode)
                            break
                for kode in trayek_in_kec:
                    coords = rute_dict[kode]
                    if len(coords) >= 2:
                        route_coords = get_route_cached(tuple(coords))
                        folium.PolyLine(route_coords, color=stable_color(kode), weight=4, tooltip=f"Angkot {kode}").add_to(m)
                        folium.CircleMarker(location=coords[0], radius=2, color='green', fill=True, fill_color='green', popup=f"{kode} Start").add_to(m)
                        folium.CircleMarker(location=coords[-1], radius=2, color='red', fill=True, fill_color='red', popup=f"{kode} End").add_to(m)
                st.sidebar.success(f"Menampilkan {len(trayek_in_kec)} trayek yang melewati {kec_name} (dari pilihan manual)")
            
            # TPS
            if st.session_state.get('show_tps', False) and shapely_available:
                jumlah_tps = st.session_state.get('jumlah_tps_per_kec', 2)
                if jumlah_tps == 1:
                    centroid = poly.centroid
                    tps_points = [(centroid.y, centroid.x)]
                else:
                    step_deg = jarak_antar / 111.0
                    minx, miny, maxx, maxy = poly.bounds
                    if (maxx - minx) < step_deg:
                        step_deg = (maxx - minx) / 5
                    if (maxy - miny) < step_deg:
                        step_deg = (maxy - miny) / 5
                    grid_lons = np.arange(minx, maxx, step_deg)
                    grid_lats = np.arange(miny, maxy, step_deg)
                    candidates = []
                    for lon in grid_lons:
                        for lat in grid_lats:
                            p = Point(lon, lat)
                            if poly.contains(p):
                                candidates.append((lat, lon))
                    if not candidates:
                        centroid = poly.centroid
                        candidates = [(centroid.y, centroid.x)]
                    tps_points = select_dispersed_points(candidates, jumlah_tps)
                for i, (lat, lon) in enumerate(tps_points):
                    icon = BeautifyIcon(icon='trash', prefix='fa', border_color='green', background_color='green', text_color='white', inner_icon_style='font-size: 10px;')
                    folium.Marker([lat, lon], icon=icon, popup=f"TPS {i+1}").add_to(m)
            
            # Titik kemacetan
            if st.session_state.get('show_macet_points', False) and df_macet is not None:
                for _, row in df_macet.iterrows():
                    folium.Marker([row['latitude'], row['longitude']], popup=row['nama_titik'],
                                  icon=folium.Icon(color='red', icon='exclamation-triangle', prefix='fa')).add_to(m)
            
            # GARIS KEMACETAN DENGAN ROUTING (diperbaiki)
            if st.session_state.get('show_macet_lines', False) and df_macet_lines is not None:
                for _, row in df_macet_lines.iterrows():
                    start = (row['lat1'], row['lon1'])
                    end = (row['lat2'], row['lon2'])
                    route_coords = get_route_cached((start, end))
                    AntPath(
                        locations=route_coords,
                        color='red',
                        weight=5,
                        opacity=0.8,
                        delay=400,
                        dash_array=[10, 20],
                        tooltip=row['Nama Jalan']
                    ).add_to(m)
    else:
        # ===== MODE BIASA (SEMUA KECAMATAN) =====
        show_tps = st.session_state.get('show_tps', False)
        selected_trayek = st.session_state.get('selected_trayek', [])
        
        # Pusat peta
        if show_all_routes and all_trayek:
            all_coords = []
            for kode in all_trayek:
                all_coords.extend(rute_dict.get(kode, []))
            if all_coords:
                center_lat = sum(lat for lat, lon in all_coords) / len(all_coords)
                center_lon = sum(lon for lat, lon in all_coords) / len(all_coords)
            else:
                center_lat, center_lon = -6.2, 106.5
        elif selected_trayek:
            all_coords = []
            for kode in selected_trayek:
                all_coords.extend(rute_dict.get(kode, []))
            if all_coords:
                center_lat = sum(lat for lat, lon in all_coords) / len(all_coords)
                center_lon = sum(lon for lat, lon in all_coords) / len(all_coords)
            else:
                center_lat, center_lon = -6.2, 106.5
        else:
            center_lat, center_lon = -6.2, 106.5
        
        m = folium.Map(location=[center_lat, center_lon], zoom_start=11)
        
        # Batas kecamatan abu-abu transparan
        def style_kec(feature):
            return {'color': '#3388ff', 'weight': 2, 'fillColor': '#444', 'fillOpacity': 0.3}
        folium.GeoJson(geojson_data, name="Batas Kecamatan", style_function=style_kec,
                       tooltip=folium.GeoJsonTooltip(fields=['wadmkc'], aliases=['Kecamatan:'])).add_to(m)
        
        # Rute angkot
        if show_all_routes:
            for kode, coords in rute_dict.items():
                if len(coords) >= 2:
                    route_coords = get_route_cached(tuple(coords))
                    folium.PolyLine(route_coords, color=stable_color(kode), weight=4, tooltip=f"Trayek {kode}").add_to(m)
                    folium.CircleMarker(location=coords[0], radius=2, color='green', fill=True, fill_color='green', popup=f"{kode} Start").add_to(m)
                    folium.CircleMarker(location=coords[-1], radius=2, color='red', fill=True, fill_color='red', popup=f"{kode} End").add_to(m)
        else:
            if selected_trayek:
                for kode in selected_trayek:
                    coords = rute_dict.get(kode, [])
                    if len(coords) >= 2:
                        route_coords = get_route_cached(tuple(coords))
                        folium.PolyLine(route_coords, color=stable_color(kode), weight=4, tooltip=f"Trayek {kode}").add_to(m)
                        folium.CircleMarker(location=coords[0], radius=2, color='green', fill=True, fill_color='green', popup=f"{kode} Start").add_to(m)
                        folium.CircleMarker(location=coords[-1], radius=2, color='red', fill=True, fill_color='red', popup=f"{kode} End").add_to(m)
            else:
                st.info("Pilih trayek di samping atau centang 'Tampilkan semua rute angkot'.")
        
        # TPS semua kecamatan (sebaran merata)
        if show_tps and shapely_available and geojson_data is not None:
            with st.spinner("Menghitung TPS untuk semua kecamatan..."):
                jumlah_tps_per_kec = st.session_state.get('jumlah_tps_per_kec', 2)
                
                # Kumpulkan semua kandidat TPS dari setiap kecamatan (grid 10x10)
                all_candidates = []  # list of (lat, lon, kecamatan)
                for feat in geojson_data['features']:
                    props = feat['properties']
                    nama = props.get('wadmkc') or props.get('KECAMATAN') or props.get('name')
                    if not nama:
                        continue
                    poly = shape(feat['geometry'])
                    
                    if jumlah_tps_per_kec == 1:
                        centroid = poly.centroid
                        candidates = [(centroid.y, centroid.x, nama)]
                    else:
                        # Grid 10x10 di dalam polygon
                        minx, miny, maxx, maxy = poly.bounds
                        x_vals = np.linspace(minx, maxx, 10)
                        y_vals = np.linspace(miny, maxy, 10)
                        candidates = []
                        for x in x_vals:
                            for y in y_vals:
                                p = Point(x, y)
                                if poly.contains(p):
                                    candidates.append((y, x, nama))
                        if not candidates:
                            centroid = poly.centroid
                            candidates = [(centroid.y, centroid.x, nama)]
                    all_candidates.extend(candidates)
                
                # Kelompokkan kandidat per kecamatan
                kec_candidates = {}
                for lat, lon, kec in all_candidates:
                    if kec not in kec_candidates:
                        kec_candidates[kec] = []
                    kec_candidates[kec].append((lat, lon))
                
                selected_points = []
                # Loop sebanyak jumlah_tps_per_kec
                for _ in range(jumlah_tps_per_kec):
                    for kec, candidates in kec_candidates.items():
                        if len([p for p in selected_points if p[2] == kec]) >= jumlah_tps_per_kec:
                            continue
                        if not candidates:
                            continue
                        best = None
                        max_min_dist = -1
                        for cand in candidates:
                            min_dist = float('inf')
                            for s in selected_points:
                                dist = haversine(cand[0], cand[1], s[0], s[1])
                                if dist < min_dist:
                                    min_dist = dist
                            if min_dist > max_min_dist:
                                max_min_dist = min_dist
                                best = cand
                        if best:
                            selected_points.append((best[0], best[1], kec))
                            kec_candidates[kec].remove(best)
                
                # Fallback: tambahkan centroid jika kurang
                for kec in kec_candidates:
                    if len([p for p in selected_points if p[2] == kec]) < jumlah_tps_per_kec:
                        for feat in geojson_data['features']:
                            props = feat['properties']
                            nama = props.get('wadmkc') or props.get('KECAMATAN') or props.get('name')
                            if nama == kec:
                                poly = shape(feat['geometry'])
                                centroid = poly.centroid
                                for _ in range(jumlah_tps_per_kec - len([p for p in selected_points if p[2] == kec])):
                                    selected_points.append((centroid.y, centroid.x, kec))
                                break
                
                # Gambar TPS
                for lat, lon, kec in selected_points:
                    icon = BeautifyIcon(icon='trash', prefix='fa', border_color='blue', background_color='blue', text_color='white', inner_icon_style='font-size: 10px;')
                    folium.Marker([lat, lon], icon=icon, popup=f"TPS {kec}").add_to(m)
        
        # Titik kemacetan
        if st.session_state.get('show_macet_points', False) and df_macet is not None:
            for _, row in df_macet.iterrows():
                folium.Marker([row['latitude'], row['longitude']], popup=row['nama_titik'],
                              icon=folium.Icon(color='red', icon='exclamation-triangle', prefix='fa')).add_to(m)
        
        # GARIS KEMACETAN DENGAN ROUTING (diperbaiki)
        if st.session_state.get('show_macet_lines', False) and df_macet_lines is not None:
            for _, row in df_macet_lines.iterrows():
                start = (row['lat1'], row['lon1'])
                end = (row['lat2'], row['lon2'])
                route_coords = get_route_cached((start, end))
                AntPath(
                    locations=route_coords,
                    color='red',
                    weight=5,
                    opacity=0.8,
                    delay=400,
                    dash_array=[10, 20],
                    tooltip=row['Nama Jalan']
                ).add_to(m)
    
    folium.LayerControl().add_to(m)
    folium_static(m, width=800, height=600)

# =========================
# 7. KECAMATAN DENGAN TRAYEK ANGKOT TERBANYAK (hanya mode default)
# =========================
if not fokus_aktif and shapely_available and geojson_data is not None:
    st.subheader("🚌 Kecamatan dengan Trayek Angkot Terbanyak")
    with st.spinner("Menghitung jumlah trayek per kecamatan..."):
        kec_polygons = {}
        for feat in geojson_data['features']:
            props = feat['properties']
            nama = props.get('wadmkc') or props.get('KECAMATAN') or props.get('name')
            if nama:
                kec_polygons[nama.upper()] = shape(feat['geometry'])
        trayek_count = {k: 0 for k in kec_polygons.keys()}
        for kode, coords in rute_dict.items():
            visited = set()
            for lat, lon in coords:
                p = Point(lon, lat)
                for kec, poly in kec_polygons.items():
                    if poly.contains(p):
                        visited.add(kec)
                        break
            for kec in visited:
                trayek_count[kec] += 1
        df_top = pd.DataFrame([{'Kecamatan': k, 'Jumlah Trayek': v} for k, v in trayek_count.items() if v > 0])
        if not df_top.empty:
            df_top = df_top.sort_values('Jumlah Trayek', ascending=False).reset_index(drop=True)
            col1, col2 = st.columns([2, 1])
            with col1:
                st.dataframe(df_top.head(10), use_container_width=True, hide_index=True)
            with col2:
                top_kec = df_top.iloc[0]['Kecamatan']
                top_jml = df_top.iloc[0]['Jumlah Trayek']
                st.metric("🏆 Kecamatan Terbanyak", f"{top_kec}", f"{top_jml} trayek")
                st.metric("📊 Rata-rata per Kecamatan", f"{df_top['Jumlah Trayek'].mean():.1f}")
        else:
            st.info("Tidak ada data trayek angkot yang melewati kecamatan.")

# =========================
# 8. USULAN TPS & ARMADA KECIL (FLEKSIBEL)
# =========================
if shapely_available and df_sampah is not None and geojson_data is not None:
    st.subheader("🗑️ Usulan TPS & Armada Kecil (Fleksibel)")
    jumlah_tps_per_kec = st.session_state.get('jumlah_tps_per_kec', 2)
    kapasitas_truk_kecil = st.session_state.get('kapasitas_truk_kecil', 0.5)
    rit_kecil_per_hari = st.session_state.get('rit_kecil_per_hari', 4)
    if st.session_state.selected_kec_analysis is not None:
        target_kec = [st.session_state.selected_kec_analysis]
        st.info(f"Analisis untuk kecamatan: **{st.session_state.selected_kec_analysis}**")
    else:
        target_kec = df_sampah['kecamatan'].unique()
        st.info("Menampilkan usulan untuk semua kecamatan (tampilkan 5 terbanyak)")
    kec_centroids = {}
    for feat in geojson_data['features']:
        props = feat['properties']
        nama = props.get('wadmkc') or props.get('KECAMATAN') or props.get('name')
        if nama:
            nama_upper = nama.strip().upper()
            poly = shape(feat['geometry'])
            centroid = poly.centroid
            kec_centroids[nama_upper] = (centroid.y, centroid.x)
    all_route_lines = []
    for coords in rute_dict.values():
        if len(coords) >= 2:
            all_route_lines.append(LineString([(lon, lat) for lat, lon in coords]))
    results = []
    for kec in target_kec:
        if kec not in df_tahun['kecamatan'].values:
            continue
        prod = df_tahun[df_tahun['kecamatan'] == kec]['produksi_sampah_ton'].values[0]
        sampah_per_hari = prod / 365
        poly = None
        for feat in geojson_data['features']:
            props = feat['properties']
            nama = props.get('wadmkc') or props.get('KECAMATAN') or props.get('name')
            if nama and nama.upper() == kec:
                poly = shape(feat['geometry'])
                break
        if poly is None:
            titik = kec_centroids.get(kec, (0,0))
            tps_points = [titik] * jumlah_tps_per_kec
        else:
            # Grid 10x10 (jumlah titik tetap)
            minx, miny, maxx, maxy = poly.bounds
            x_vals = np.linspace(minx, maxx, 10)
            y_vals = np.linspace(miny, maxy, 10)
            grid_lons = x_vals
            grid_lats = y_vals
            points = []
            for lon in grid_lons:
                for lat in grid_lats:
                    p = Point(lon, lat)
                    if not poly.contains(p):
                        continue
                    if all_route_lines:
                        min_dist = float('inf')
                        for line in all_route_lines:
                            d_m = line.distance(p) * 111000
                            if d_m < min_dist:
                                min_dist = d_m
                        # Tidak ada filter jarak min/max lagi
                        points.append((lat, lon))
                    else:
                        points.append((lat, lon))
            if not points:
                titik = kec_centroids.get(kec, (poly.centroid.y, poly.centroid.x))
                points = [titik]
            if len(points) >= jumlah_tps_per_kec:
                indices = np.linspace(0, len(points)-1, jumlah_tps_per_kec, dtype=int)
                tps_points = [points[i] for i in indices]
            else:
                titik = kec_centroids.get(kec, (poly.centroid.y, poly.centroid.x))
                tps_points = points + [titik] * (jumlah_tps_per_kec - len(points))
                tps_points = tps_points[:jumlah_tps_per_kec]
        jumlah_tps = len(tps_points)
        kapasitas_per_tps = sampah_per_hari / jumlah_tps if jumlah_tps > 0 else 0
        kap_armada_kecil = kapasitas_truk_kecil * rit_kecil_per_hari
        armada_kecil = math.ceil(sampah_per_hari / kap_armada_kecil) if kap_armada_kecil > 0 else 0
        results.append({
            'Kecamatan': kec,
            'Sampah/hari (ton)': round(sampah_per_hari, 1),
            'Jumlah TPS': jumlah_tps,
            'Kapasitas per TPS (ton/hari)': round(kapasitas_per_tps, 2),
            'Armada kecil (unit)': armada_kecil
        })
    if results:
        df_tps = pd.DataFrame(results).sort_values('Sampah/hari (ton)', ascending=False)
        st.dataframe(df_tps, use_container_width=True, hide_index=True)
        csv_tps = df_tps.to_csv(index=False)
        st.download_button("📥 Download Usulan TPS (CSV)", csv_tps, "usulan_tps_armada.csv", mime="text/csv")
    else:
        st.warning("Tidak ada kecamatan yang cocok.")

st.caption("Dashboard © 2025 - Terintegrasi Rute Angkot, Persampahan, dan Optimalisasi TPS Kab. Tangerang")