# app.py
import streamlit as st
import folium
from streamlit_folium import st_folium
from folium import plugins
import numpy as np
import pandas as pd
import requests
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from fpdf import FPDF
from io import BytesIO
import tempfile
import math
from datetime import datetime

# -----------------------------
# Page Config & Theming
# -----------------------------
st.set_page_config(page_title="Solar Mapping & Recommendation", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp {
  background-image: url('https://images.unsplash.com/photo-1509395176047-4a66953fd231?auto=format&fit=crop&w=1920&q=80');
  background-size: cover;
  background-attachment: fixed;
}
.block-container { backdrop-filter: blur(3px); background: rgba(255,255,255,0.9); border-radius: 16px; padding: 1.2rem 1.2rem; }
.big-title { font-size: 2.2rem; font-weight: 800; color: #1b3a2f; }
.slogan { font-size: 1.1rem; font-weight: 600; color: #d97706; margin-top: -10px; }
.metric-note { font-size: 0.85rem; color: #475569; }
.footer { text-align:center; color:#334155; padding: 16px 0; }
hr { border: 0; height: 1px; background: #e2e8f0; margin: 8px 0 16px 0; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-title">☀️ Solar Mapping & Recommendation System</div>', unsafe_allow_html=True)
st.markdown('<div class="slogan">Power your future with the Sun — clean, green, and smart.</div>', unsafe_allow_html=True)

# -----------------------------
# Sidebar: Scenario / Finance / Battery / Tariffs / Impact
# -----------------------------
st.sidebar.header("⚙️ Scenario")
panel_watt = st.sidebar.selectbox("Panel Wattage (W)", [350, 400, 450], index=1)
panel_eff = st.sidebar.slider("Panel Efficiency", 0.10, 0.23, 0.18, 0.01)
coverage = st.sidebar.slider("Rooftop Coverage", 0.40, 0.95, 0.80, 0.05)
tilt_deg = st.sidebar.slider("Panel Tilt (deg)", 0, 45, 20)
derate = st.sidebar.slider("System Derate (wires, temp, etc.)", 0.60, 0.90, 0.75, 0.01)
shading_pct = st.sidebar.slider("Shading Loss (%)", 0, 60, 10, 1)

st.sidebar.header("💸 PV Cost")
bos_cost_per_kw = st.sidebar.number_input("PV Installed Cost (₹/kW)", value=55000, min_value=10000, step=1000)
subsidy_pct = st.sidebar.slider("PV Subsidy % (informative)", 0, 60, 0, 5)

st.sidebar.header("🔋 Battery")
daily_load_kwh = st.sidebar.number_input("Daily Load (kWh/day)", value=12.0, min_value=0.0, step=0.5)
autonomy_days = st.sidebar.slider("Autonomy (days of backup)", 0.0, 3.0, 0.5, 0.5)
battery_dod = st.sidebar.slider("Usable DoD (%)", 50, 95, 80, 1)
battery_rte = st.sidebar.slider("Round-trip Efficiency (%)", 80, 98, 92, 1)
daytime_load_share = st.sidebar.slider("Daytime Load Share (%)", 20, 100, 50, 5)

st.sidebar.header("🧮 Battery Cost")
battery_cost_per_kwh = st.sidebar.number_input("Battery Cost (₹ per kWh, nameplate)", value=18000, step=500, min_value=0)
battery_inverter_adder = st.sidebar.number_input("Battery Inverter/BoS Adder (₹)", value=35000, step=500, min_value=0)

st.sidebar.header("⏱️ Tariff & Metering")
tou_enabled = st.sidebar.checkbox("Enable TOU (Peak/Off-peak) Tariff", value=True)
if tou_enabled:
    peak_rate = st.sidebar.number_input("Peak Rate (₹/kWh)", value=9.0, min_value=0.0, step=0.1)
    offpeak_rate = st.sidebar.number_input("Off-peak Rate (₹/kWh)", value=6.0, min_value=0.0, step=0.1)
    peak_load_share = st.sidebar.slider("Peak Share of Load (%)", 10, 80, 35, 1)
else:
    flat_rate = st.sidebar.number_input("Flat Tariff (₹/kWh)", value=7.0, min_value=0.0, step=0.1)
metering_model = st.sidebar.selectbox("Metering Model", ["Net Metering", "Net Billing", "Gross Metering"], index=0)
export_rate = st.sidebar.number_input("Export Credit (₹/kWh)", value=3.0, min_value=0.0, step=0.1,
                                      help="Used for Net Billing & Gross Metering")

st.sidebar.header("🌳 Impact")
grid_kg_co2_per_kwh = st.sidebar.number_input("Grid Emission Factor (kg CO₂/kWh)", value=0.82, min_value=0.0, step=0.01)
kg_co2_per_tree_year = st.sidebar.number_input("CO₂ absorbed per tree / year (kg)", value=21.0, min_value=1.0, step=1.0)

# -----------------------------
# Helper functions
# -----------------------------
def polygon_area_m2(coords):
    """Approximate polygon area in m² given lon/lat coords (outer ring)."""
    if not coords or len(coords) < 3:
        return 0.0
    xs = np.array([c[0] for c in coords])
    ys = np.array([c[1] for c in coords])
    lat_mean = np.mean(ys)
    lon_to_m = 111320 * math.cos(math.radians(lat_mean))
    lat_to_m = 110540
    xm = (xs - xs[0]) * lon_to_m
    ym = (ys - ys[0]) * lat_to_m
    area = 0.5 * abs(np.dot(xm, np.roll(ym, 1)) - np.dot(ym, np.roll(xm, 1)))
    return float(area)

def fetch_solar_ghi(lat, lon):
    """Return (ghi_avg, ghi_monthly_dict, source_label). NASA → PVGIS → fallback."""
    try:
        url = f"https://power.larc.nasa.gov/api/temporal/climatology/point?parameters=ALLSKY_SFC_SW_DWN&community=RE&longitude={lon}&latitude={lat}&format=JSON"
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        data = r.json()
        ghi_m = {k: float(v) for k, v in data["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"].items()}
        ghi_avg = float(np.mean(list(ghi_m.values())))
        return ghi_avg, ghi_m, "NASA POWER"
    except Exception:
        pass
    try:
        url = f"https://re.jrc.ec.europa.eu/api/DRcalc?lat={lat}&lon={lon}&outputformat=json"
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        data = r.json()
        monthly = data["outputs"]["monthly"]["fixed"]["E_d"]  # kWh/m² per month
        days = [31,28,31,30,31,30,31,31,30,31,30,31]
        ghi_m = {f"{i+1:02d}": float(monthly[i]/days[i]) for i in range(12)}
        ghi_avg = float(np.mean(list(ghi_m.values())))
        return ghi_avg, ghi_m, "PVGIS"
    except Exception:
        pass
    ghi_m = {f"{i:02d}": 5.0 for i in range(1,13)}
    return 5.0, ghi_m, "Fallback Avg (Typical 5.0)"

def tilt_loss_factor(tilt_deg, latitude):
    optimal = abs(latitude)
    return max(0.5, math.cos(math.radians(tilt_deg - optimal)))

def monthly_output_kwh(area_m2, ghi_monthly, panel_eff, coverage, tilt_deg, latitude, derate, shading_pct):
    """kWh per month from area & resource."""
    days_in_month = [31,28,31,30,31,30,31,31,30,31,30,31]
    active_area = area_m2 * coverage
    tilt_factor = tilt_loss_factor(tilt_deg, latitude)
    shading_factor = max(0.0, 1 - shading_pct/100.0)
    out = []
    for i, m in enumerate(range(1,13)):
        ghi = float(ghi_monthly.get(f"{m:02d}", 5.0))
        kwh = active_area * ghi * panel_eff * tilt_factor * days_in_month[i] * derate * shading_factor
        out.append(kwh)
    return out

def compute_layout(area_m2, coverage, panel_watt):
    """Panels that fit & system size."""
    panel_area = 1.9  # m² incl spacing
    usable = area_m2 * coverage
    panels = int(max(0, usable // panel_area))
    system_kw = round((panels * panel_watt) / 1000.0, 2)
    return panels, system_kw

def battery_right_size(daily_load_kwh, autonomy_days, battery_dod_pct):
    usable = daily_load_kwh * max(0.0, autonomy_days)
    nameplate = usable / (battery_dod_pct/100.0) if battery_dod_pct > 0 else usable
    return usable, nameplate

def self_consumption_estimate(annual_kwh, daily_load_kwh, daytime_share_pct, battery_kwh, battery_rte_pct):
    """Heuristic self-consumption with daily cycling."""
    days = 365
    daytime_share = daytime_share_pct / 100.0
    pv_daily = annual_kwh / days
    load_day = daily_load_kwh * daytime_share
    load_night = daily_load_kwh * (1 - daytime_share)

    pv_day_used = min(pv_daily, load_day)
    pv_excess = max(0.0, pv_daily - pv_day_used)

    rte = battery_rte_pct / 100.0
    batt_daily_discharge_cap = battery_kwh * rte  # assume 1 cycle/day if excess exists
    night_offset = min(load_night, pv_excess * rte, batt_daily_discharge_cap)

    self_used_daily = pv_day_used + night_offset
    self_used_kwh = self_used_daily * days
    export_kwh = max(0.0, annual_kwh - self_used_kwh)
    import_kwh = max(0.0, daily_load_kwh*days - self_used_kwh)
    ratio = self_used_kwh / annual_kwh if annual_kwh > 0 else 0.0
    return self_used_kwh, export_kwh, import_kwh, ratio

def blended_rate(tou_enabled, peak_rate, offpeak_rate, flat_rate, peak_share):
    if tou_enabled:
        return peak_rate*(peak_share/100.0) + offpeak_rate*(1 - peak_share/100.0)
    else:
        return flat_rate

def annual_bill_without_pv(kwh_year, tou_enabled, peak_rate, offpeak_rate, flat_rate, peak_share):
    if tou_enabled:
        return kwh_year * (peak_rate*(peak_share/100.0) + offpeak_rate*(1 - peak_share/100.0))
    else:
        return kwh_year * flat_rate

def annual_bill_with_pv(import_kwh, export_kwh, metering_model, tou_enabled, peak_rate, offpeak_rate, flat_rate, peak_share, export_rate):
    """Compute bill under metering scheme."""
    if metering_model == "Gross Metering":
        # All PV exported; full load imported
        # This function expects import/export already set appropriately by caller for gross.
        bill = annual_bill_without_pv(import_kwh, tou_enabled, peak_rate, offpeak_rate, flat_rate, peak_share)
        credit = export_kwh * export_rate
        return bill - credit

    if metering_model == "Net Billing":
        # Imports billed at tariff; exports credited at export_rate
        bill = annual_bill_without_pv(import_kwh, tou_enabled, peak_rate, offpeak_rate, flat_rate, peak_share)
        credit = export_kwh * export_rate
        return bill - credit

    # Net Metering
    # Offset import with export kWh 1:1 up to zero; price remaining net import at blended tariff
    net_import = max(0.0, import_kwh - export_kwh)
    return annual_bill_without_pv(net_import, tou_enabled, peak_rate, offpeak_rate, flat_rate, peak_share)

def nice_month_labels():
    return ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

def make_pdf_report(context):
    """Build a PDF report and return bytes."""
    months = nice_month_labels()
    # Monthly output chart
    fig, ax = plt.subplots(figsize=(8,3))
    ax.plot(months, context["monthly_kwh"], marker="o")
    ax.set_title("Monthly Solar Output (kWh)")
    ax.set_ylabel("kWh")
    ax.grid(True, alpha=0.3)
    tmp_chart = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    fig.savefig(tmp_chart.name, bbox_inches="tight", dpi=200)
    plt.close(fig)
    # PSH chart
    psh_vals = [context["ghi_monthly"][f"{i:02d}"] for i in range(1,13)]
    fig2, ax2 = plt.subplots(figsize=(8,3))
    ax2.bar(months, psh_vals)
    ax2.set_title("Monthly Solar Resource (PSH kWh/m²/day)")
    ax2.set_ylabel("kWh/m²/day")
    tmp_psh = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    fig2.savefig(tmp_psh.name, bbox_inches="tight", dpi=200)
    plt.close(fig2)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 8, "Solar Rooftop Analysis Report", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
    pdf.cell(0, 6, f"Location (approx): {context['lat']:.5f}, {context['lon']:.5f} | Data: {context['ghi_source']}", ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 6, "Key Metrics", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.multi_cell(0, 6,
        f"Rooftop Area: {context['area_m2']:.2f} m²   Coverage: {context['coverage']*100:.0f}%\n"
        f"Panels Fit: {context['panels_fit']}   Panel: {context['panel_watt']} W\n"
        f"System Capacity: {context['system_kw']:.2f} kW\n"
        f"Annual Solar Output: {context['annual_kwh']:.0f} kWh\n"
        f"Installed Cost (PV): ₹{context['install_cost_pv']:.0f}\n"
        f"Battery Nameplate: {context['battery_nameplate']:.1f} kWh  (Usable {context['battery_usable']:.1f} kWh)\n"
        f"Battery Cost: ₹{context['battery_cost_total']:.0f}\n"
        f"Annual Savings: ₹{context['annual_savings_total']:.0f}   Payback (PV+Batt): {context['payback_years_total']:.1f} years\n"
        f"Metering: {context['metering_model']}   Export Rate: ₹{context['export_rate']:.2f}/kWh\n"
        f"Tariff: {'TOU' if context['tou_enabled'] else 'Flat'}"
    )
    pdf.ln(2)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 6, "Environmental Impact", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.multi_cell(0, 6,
        f"CO₂ Offset: {context['co2_offset_kg']:.0f} kg/yr   (~{context['trees_equiv']:.0f} trees/yr)"
    )
    pdf.ln(2)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 6, "Charts", ln=True)
    pdf.image(tmp_chart.name, w=180)
    pdf.ln(2)
    pdf.image(tmp_psh.name, w=180)

    out = BytesIO()
    pdf.output(out)
    out.seek(0)
    return out

# -----------------------------
# Map & Polygon Input
# -----------------------------
st.header("📍 Mark Your Rooftop")
st.caption("Use the polygon tool on the map. Click the checkmark (Save) when done. You can edit or delete and redraw.")

default_center = [21.5, 78.9]  # India-ish center
m = folium.Map(location=default_center, zoom_start=5, control_scale=True)
draw = plugins.Draw(
    draw_options={
        "polyline": False, "circle": False, "rectangle": False,
        "marker": False, "circlemarker": False,
        "polygon": {"allowIntersection": False, "showArea": True}
    },
    edit_options={"edit": True}
)
draw.add_to(m)
map_state = st_folium(m, width=900, height=520)

polygon = None
lat = lon = None
if map_state and map_state.get("last_active_drawing"):
    try:
        geom = map_state["last_active_drawing"]["geometry"]
        if geom and geom["type"] == "Polygon":
            polygon = geom["coordinates"][0]  # [ [lon,lat], ... ]
    except Exception:
        polygon = None

# -----------------------------
# Compute if polygon available
# -----------------------------
if polygon and len(polygon) >= 3:
    # Area & centroid
    area_m2 = polygon_area_m2(polygon)
    lats = [p[1] for p in polygon]
    lons = [p[0] for p in polygon]
    lat, lon = float(np.mean(lats)), float(np.mean(lons))

    st.success(f"Rooftop boundary captured. Estimated area: **{area_m2:.1f} m²**")

    # Solar resource
    ghi_avg, ghi_monthly, ghi_source = fetch_solar_ghi(lat, lon)
    if ghi_source.startswith("Fallback"):
        st.warning("Could not fetch NASA/PVGIS data. Using typical average PSH of 5.0 kWh/m²/day.")

    # Monthly forecast
    monthly_kwh = monthly_output_kwh(
        area_m2=area_m2,
        ghi_monthly=ghi_monthly,
        panel_eff=panel_eff,
        coverage=coverage,
        tilt_deg=tilt_deg,
        latitude=lat,
        derate=derate,
        shading_pct=shading_pct
    )
    annual_kwh = float(np.sum(monthly_kwh))

    # Panels & system size
    panels_fit, system_kw = compute_layout(area_m2, coverage, panel_watt)

    # PV Finance
    gross_install_cost_pv = float(system_kw * bos_cost_per_kw)
    subsidy_value = gross_install_cost_pv * (subsidy_pct/100.0)
    install_cost_pv = gross_install_cost_pv - subsidy_value

    # Battery sizing & cost
    battery_usable_kwh, battery_nameplate_kwh = battery_right_size(daily_load_kwh, autonomy_days, battery_dod)
    battery_cost_total = battery_nameplate_kwh * battery_cost_per_kwh + battery_inverter_adder

    # Self-consumption
    self_used_kwh, export_kwh_base, import_kwh_base, sc_ratio = self_consumption_estimate(
        annual_kwh=annual_kwh,
        daily_load_kwh=daily_load_kwh,
        daytime_share_pct=daytime_load_share,
        battery_kwh=battery_usable_kwh,
        battery_rte_pct=battery_rte
    )

    # Tariff modeling
    blended = blended_rate(tou_enabled, peak_rate if tou_enabled else 0, offpeak_rate if tou_enabled else 0,
                           flat_rate if not tou_enabled else 0, peak_load_share if tou_enabled else 0)

    annual_load_kwh = daily_load_kwh * 365
    baseline_bill = annual_bill_without_pv(annual_load_kwh, tou_enabled,
                                           peak_rate if tou_enabled else 0,
                                           offpeak_rate if tou_enabled else 0,
                                           flat_rate if not tou_enabled else 0,
                                           peak_load_share if tou_enabled else 0)

    # Metering adjustments:
    if metering_model == "Gross Metering":
        import_kwh = annual_load_kwh  # all load from grid
        export_kwh = annual_kwh       # all PV exported
    else:
        import_kwh = import_kwh_base
        export_kwh = export_kwh_base

    bill_with_pv = annual_bill_with_pv(
        import_kwh=import_kwh,
        export_kwh=export_kwh,
        metering_model=metering_model,
        tou_enabled=tou_enabled,
        peak_rate=peak_rate if tou_enabled else 0,
        offpeak_rate=offpeak_rate if tou_enabled else 0,
        flat_rate=flat_rate if not tou_enabled else 0,
        peak_share=peak_load_share if tou_enabled else 0,
        export_rate=export_rate
    )

    annual_savings_pv_batt = baseline_bill - bill_with_pv
    total_capex = install_cost_pv + battery_cost_total
    payback_years_total = (total_capex / annual_savings_pv_batt) if annual_savings_pv_batt > 0 else float("inf")

    # For reference: PV-only savings and payback (battery removed)
    self_used_kwh_pv_only, export_kwh_pv_only, import_kwh_pv_only, _ = self_consumption_estimate(
        annual_kwh=annual_kwh, daily_load_kwh=daily_load_kwh,
        daytime_share_pct=daytime_load_share, battery_kwh=0.0, battery_rte_pct=battery_rte
    )
    if metering_model == "Gross Metering":
        import_kwh_pv_only = annual_load_kwh
        export_kwh_pv_only = annual_kwh
    bill_with_pv_only = annual_bill_with_pv(
        import_kwh=import_kwh_pv_only, export_kwh=export_kwh_pv_only, metering_model=metering_model,
        tou_enabled=tou_enabled, peak_rate=peak_rate if tou_enabled else 0,
        offpeak_rate=offpeak_rate if tou_enabled else 0, flat_rate=flat_rate if not tou_enabled else 0,
        peak_share=peak_load_share if tou_enabled else 0, export_rate=export_rate
    )
    annual_savings_pv_only = baseline_bill - bill_with_pv_only
    pv_only_payback = (install_cost_pv / annual_savings_pv_only) if annual_savings_pv_only > 0 else float("inf")

    # Incremental battery savings & payback
    incremental_batt_savings = annual_savings_pv_batt - annual_savings_pv_only
    batt_payback = (battery_cost_total / incremental_batt_savings) if incremental_batt_savings > 0 else float("inf")

    # Environmental impact (use self-used kWh as grid offset)
    co2_offset_kg = (self_used_kwh) * grid_kg_co2_per_kwh
    trees_equiv = co2_offset_kg / kg_co2_per_tree_year if kg_co2_per_tree_year > 0 else 0.0

    # KPI row
    st.markdown("### 📊 System Summary")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Panels Fit", panels_fit)
    k1.metric("Rooftop Area", f"{area_m2:.0f} m²")
    k2.metric("System Capacity", f"{system_kw:.2f} kW", help="(Panels × W) / 1000")
    k2.metric("Self-Consumption", f"{sc_ratio*100:.0f}%")
    k3.metric("Annual Output", f"{annual_kwh:,.0f} kWh")
    k3.metric("Savings / year", f"₹{annual_savings_pv_batt:,.0f}")
    k4.metric("PV Cost (net)", f"₹{install_cost_pv:,.0f}", help=f"After subsidy: ₹{subsidy_value:,.0f}")
    k4.metric("Payback (PV+Batt)", f"{payback_years_total:.1f} yrs")

    st.caption('<div class="metric-note">Estimates use simplified engineering assumptions and may vary with shading, structure, and utility rules.</div>', unsafe_allow_html=True)

    # Charts: Monthly energy + PSH
    st.markdown("### 📈 Forecasts")
    months = nice_month_labels()

    col_a, col_b = st.columns(2)
    with col_a:
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=months, y=monthly_kwh, mode='lines+markers', name="kWh"))
        fig1.update_layout(title="Monthly Solar Output (kWh)", xaxis_title="Month", yaxis_title="kWh", template="plotly_white")
        st.plotly_chart(fig1, use_container_width=True)

    with col_b:
        psh_vals = [float(ghi_monthly[f"{i:02d}"]) for i in range(1,13)]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=months, y=psh_vals, name="PSH"))
        fig2.update_layout(title=f"Monthly Solar Resource (PSH) — {ghi_source}", xaxis_title="Month", yaxis_title="kWh/m²/day", template="plotly_white")
        st.plotly_chart(fig2, use_container_width=True)

    # Interactive Panel Grid with hover tooltips
    st.markdown("### 🔆 Panel Layout (conceptual)")
    if panels_fit > 0:
        cols_guess = max(4, min(14, int(math.sqrt(panels_fit) * 1.3)))
        rows_guess = math.ceil(panels_fit / cols_guess)
        per_panel_annual = annual_kwh / panels_fit if panels_fit > 0 else 0

        grid_x, grid_y, texts = [], [], []
        idx = 0
        for r in range(rows_guess):
            for c in range(cols_guess):
                if idx >= panels_fit:
                    break
                grid_x.append(c)
                grid_y.append(-r)  # invert rows to look top-down
                texts.append(f"Panel #{idx+1}<br>{panel_watt} W<br>~{per_panel_annual:.1f} kWh/yr")
                idx += 1

        grid_fig = go.Figure(data=go.Scatter(
            x=grid_x, y=grid_y, mode="markers",
            marker=dict(size=26, symbol="square", line=dict(width=1)),
            hovertext=texts, hoverinfo="text"
        ))
        grid_fig.update_layout(
            title="Hover panels for per-panel energy",
            xaxis=dict(visible=False), yaxis=dict(visible=False),
            template="plotly_white", height=380
        )
        st.plotly_chart(grid_fig, use_container_width=True)
    else:
        st.info("Usable area too small for standard panels with spacing. Try increasing coverage or pick a larger roof.")

    # Battery summary box
    st.markdown("### 🔋 Battery & Tariff Impact")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Battery Nameplate", f"{battery_nameplate_kwh:.1f} kWh")
    b1.metric("Battery Usable", f"{battery_usable_kwh:.1f} kWh", help=f"DoD {battery_dod}%")
    b2.metric("Battery Cost", f"₹{battery_cost_total:,.0f}")
    b2.metric("Battery Payback", f"{batt_payback:.1f} yrs", help=f"Incremental savings: ₹{incremental_batt_savings:,.0f}/yr")
    b3.metric("Grid Import", f"{import_kwh:,.0f} kWh/yr")
    b3.metric("Solar Export", f"{export_kwh:,.0f} kWh/yr")
    b4.metric("Baseline Bill", f"₹{baseline_bill:,.0f}")
    b4.metric("Bill w/ PV+Batt", f"₹{bill_with_pv:,.0f}")

    # Impact
    st.markdown("### 🌳 Environmental Impact")
    i1, i2 = st.columns(2)
    i1.metric("CO₂ Offset", f"{co2_offset_kg:,.0f} kg/yr", help=f"{grid_kg_co2_per_kwh} kg/kWh grid factor")
    i2.metric("Trees Equivalent", f"{trees_equiv:,.0f} trees/yr", help=f"{kg_co2_per_tree_year} kg CO₂ per tree/year")

    # ---- PDF DOWNLOAD ----
    st.markdown("### 📄 Download Your Report")
    ctx = {
        "lat": lat, "lon": lon, "ghi_source": ghi_source,
        "area_m2": area_m2, "coverage": coverage, "panel_watt": panel_watt,
        "panels_fit": panels_fit, "system_kw": system_kw,
        "annual_kwh": annual_kwh,
        "install_cost_pv": install_cost_pv,
        "monthly_kwh": monthly_kwh,
        "ghi_monthly": {f"{i:02d}": float(ghi_monthly[f"{i:02d}"]) for i in range(1,13)},
        "battery_nameplate": battery_nameplate_kwh,
        "battery_usable": battery_usable_kwh,
        "battery_cost_total": battery_cost_total,
        "annual_savings_total": annual_savings_pv_batt,
        "payback_years_total": payback_years_total,
        "metering_model": metering_model,
        "export_rate": export_rate,
        "tou_enabled": tou_enabled,
        "co2_offset_kg": co2_offset_kg,
        "trees_equiv": trees_equiv
    }
    pdf_bytes = make_pdf_report(ctx)
    st.download_button(
        label="⬇️ Download PDF Report",
        data=pdf_bytes,
        file_name="solar_report.pdf",
        mime="application/pdf"
    )

else:
    st.info("Draw a rooftop polygon on the map to start the analysis.")

# -----------------------------
# Chatbot (simple FAQ helper)
# -----------------------------
st.markdown("---")
st.header("💬 Solar Assistant")
q = st.text_input("Ask a question (e.g., TOU, net metering vs gross, battery sizing, payback, maintenance):")
if q:
    ql = q.lower()
    if "tou" in ql or "time" in ql:
        st.write("⏱️ **TOU**: Charge the battery off solar and discharge during peak hours to offset expensive imports. Peak rate and peak-load share strongly affect savings.")
    elif "net" in ql and "meter" in ql:
        st.write("🔌 **Metering**: *Net Metering* nets imports and exports 1:1. *Net Billing* credits exports at a set ₹/kWh. *Gross* exports all PV and buys all load from grid.")
    elif "battery" in ql:
        st.write("🔋 **Battery**: Size by daily load × autonomy. Use DoD 80–90% and RTE 90–95% for lithium. Battery payback improves with high peak tariffs and low export credits.")
    elif "payback" in ql:
        st.write("📈 **Payback**: PV usually pays back faster than batteries. Combine higher self-consumption, TOU arbitrage, and good export terms to improve returns.")
    elif "maintenance" in ql or "clean" in ql:
        st.write("🧼 **Maintenance**: Clean every 2–4 weeks (dusty areas). Annual electrical/structural check recommended.")
    else:
        st.write("🌞 Solar cuts bills, boosts energy independence, and helps the planet. Ask about TOU, metering, battery, or payback to get specific tips.")

# -----------------------------
# Footer
# -----------------------------
st.markdown('<div class="footer">🌍 Made with ❤️ to bring clean energy within everyone’s reach.</div>', unsafe_allow_html=True)
