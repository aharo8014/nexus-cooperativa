import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score
import statsmodels.api as sm
import time

st.set_page_config(page_title="PHAROS | Nexus Clásico", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&family=Outfit:wght@400;700;900&display=swap');
.stApp { background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%); color: #0f172a; font-family: 'Inter', sans-serif; }
div[data-testid="stSidebar"] { background: rgba(255, 255, 255, 0.95) !important; border-right: 1px solid rgba(0,0,0,0.05); }
#MainMenu, footer { visibility: hidden; }
div[data-testid="stMetric"] { background: #ffffff; border: 1px solid rgba(0,0,0,0.05); border-radius: 12px; padding: 20px; box-shadow: 0 4px 15px rgba(0,0,0,0.03); transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1); }
div[data-testid="stMetric"]:hover { transform: translateY(-3px); border-color: rgba(79,70,229,0.3); box-shadow: 0 8px 25px rgba(79,70,229,0.1); }
div[data-testid="stMetricValue"] { color: #4f46e5 !important; font-family: 'Outfit', sans-serif !important; font-size: 2.5rem !important; font-weight: 900 !important; }
div[data-testid="stMetricLabel"] { color: #64748b !important; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; font-size: 0.85rem; }
.main-title { font-family: 'Outfit', sans-serif; font-size: 3.8rem; font-weight: 900; background: linear-gradient(90deg, #4f46e5, #ec4899); -webkit-background-clip: text; -webkit-text-fill-color: transparent; letter-spacing: -1px; margin-bottom: 0; padding-bottom: 0; }
.sub-title { font-size: 1.1rem; color: #64748b; margin-bottom: 30px; margin-top: -10px;}
.nav-header { font-family: 'Outfit', sans-serif; font-size: 1.2rem; color: #4f46e5; font-weight: 800; margin-top: 20px; letter-spacing: 2px;}
.streamlit-expanderHeader { background: #ffffff !important; color: #0f172a !important; border-radius: 8px !important; border: 1px solid rgba(0,0,0,0.05) !important; font-family: 'Outfit', sans-serif; box-shadow: 0 2px 4px rgba(0,0,0,0.02);}
.streamlit-expanderHeader:hover { color: #4f46e5 !important; border-color: rgba(79,70,229,0.3) !important; }
div[role="radiogroup"] label { font-family: 'Outfit', sans-serif; font-size: 1.1rem; font-weight: 600; padding: 10px; border-radius: 8px; transition: 0.2s; cursor: pointer; color: #475569; }
div[role="radiogroup"] label:hover { background: rgba(79,70,229,0.05); color: #4f46e5 !important; }
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data(): return pd.read_excel('https://docs.google.com/spreadsheets/d/1mgDS76mbR9moLdNRShISSTpZIniAFcyJ/export?format=xlsx', sheet_name='Sheet1')

if 'loaded' not in st.session_state:
    with st.spinner("Estableciendo conexión con el Nexus..."):
        time.sleep(1)
        df, st.session_state['loaded'] = load_data(), True
        st.toast("Conexión Segura Establecida", icon="⚡")
else: df = load_data()

textos = {
    "( PATRIMONIO + RESULTADOS ) / ACTIVOS INMOVILIZADOS": "Eficiencia en utilización de recursos, destinándolos a activos productivos.",
    "ACTIVOS IMPRODUCTIVOS NETOS / TOTAL ACTIVOS": "Menor indicador significa mayor eficiencia destinando recursos en activos productivos.",
    "ACTIVOS PRODUCTIVOS / TOTAL ACTIVOS": "Alta relación significa eficiencia colocación de créditos.",
    "ACTIVOS PRODUCTIVOS / PASIVOS CON COSTO": "Alta relación genera mejor eficiencia en colocación de recursos captados.",
    "MOROSIDAD DE LA CARTERA DE CREDITO PRODUCTIVO": "Dificultad en recuperar cartera productivo. Relación menor es mejor.",
    "MOROSIDAD DE LA CARTERA DE CONSUMO": "Dificultad en recuperar cartera de consumo. Relación menor es mejor.",
    "MOROSIDAD DE LA CARTERA DE CREDITO INMOBILIARIO": "Dificultad en recuperar cartera inmobiliaria. Relación menor es mejor.",
    "MOROSIDAD DE LA CARTERA DE MICROCREDITO": "Dificultad en recuperar cartera microcrédito. Relación menor es mejor.",
    "MOROSIDAD DE LA CARTERA DE VIVIENDA DE INTERES SOCIAL Y PUBLICO": "Dificultad en recuperar cartera vivienda social. Relación menor es mejor.",
    "MOROSIDAD DE LA CARTERA DE CREDITO EDUCATIVO": "Dificultad en recuperar cartera educativa. Relación menor es mejor.",
    "MOROSIDAD DE LA CARTERA TOTAL": "Dificultad general en recuperar la cartera. Relación menor es mejor.",
    "COBERTURA DE LA CARTERA DE CREDITO PRODUCTIVO": "Proporción cartera comercial cubierta por provisiones.",
    "COBERTURA DE LA CARTERA DE CREDITO CONSUMO": "Cobertura de consumo con problemas incobrabilidad.",
    "COBERTURA DE LA CARTERA DE CREDITO INMOBILIARIO": "Cobertura cartera inmobiliaria con problemas.",
    "COBERTURA DE LA CARTERA DE MICROCREDITO": "Cobertura cartera microcrédito.",
    "COBERTURA DE LA CARTERA DE VIVIENDA DE IINTERES PUBLICO": "Cobertura vivienda interés público.",
    "COBERTURA DE LA CARTERA DE CREDITO EDUCATIVO": "Cobertura cartera educativo.",
    "COBERTURA DE LA CARTERA PROBLEMÁTICA": "Suficiencia contingencia de la cartera que cae en mora.",
    "CARTERA BRUTA / (DEPOSITOS A LA VISTA + DEPOSITOS A PLAZO)": "Eficiencia en colocación préstamos vs depósitos.",
    "RENDIMIENTO DE LA CARTERA DE CREDITO PRODUCTIVO POR VENCER": "Ganancia respecto a intereses cobrados productivo.",
    "RENDIMIENTO DE LA CARTERA DE CREDITO CONSUMO": "Ganancia respecto a intereses cobrados consumo.",
    "RENDIMIENTO DE LA CARTERA DE CREDITO INMOBILIARIO POR VENCER": "Ganancia respecto a intereses inmobiliario.",
    "RENDIMIENTO DE LA CARTERA DE MICROCREDITO POR VENCER": "Ganancia respecto a intereses microcrédito.",
    "RENDIMIENTO DE LA CARTERA DE VIVIENDA DE IINTERES PUBLICO POR VENCER": "Ganancia respecto a intereses vivienda social.",
    "RENDIMIENTO DE LA CARTERA DE CREDITO EDUCATIVO POR VENCER": "Ganancia respecto a intereses educativo.",
    "CARTERAS DE CRÉDITOS  REFINANCIADAS": "Ganancia respecto a intereses refinanciada.",
    "CARTERAS DE CRÉDITOS  REESTRUCTURADAS": "Ganancia respecto a intereses reestructurada.",
    "CARTERA POR VENCER TOTAL": "Ganancia total otorgada eficientemente.",
    "CARTERA IMPRODUCTIVA DESCUBIERTA / (PATRIMONIO + RESULTADOS)": "Vulnerabilidad de no registrar ingresos esperados por riesgo incobrabilidad.",
    "CARTERA IMPRODUCTIVA / PATRIMONIO (DIC)": "Vulnerabilidad de resultados sin aliciente para patrimonio.",
    "FK = (PATRIMONIO + RESULTADOS - INGRESOS EXTRAORDINARIOS) / ACTIVOS TOTALES": "Eficiencia de patrimonio que no depende ingresos no propios.",
    "INDICE DE CAPITALIZACION NETO: FK / FI": "Mayor ganancia a pesar variabilidad activos riesgo.",
    "FI = 1 + (ACTIVOS IMPRODUCTIVOS / ACTIVOS TOTALES)": "Eficiencia de destinación recursos productivos."
}

with st.sidebar:
    st.markdown("<p style='font-family:Outfit; font-size:2.2rem; font-weight:900; color:#0f172a; margin-bottom:0;'>PHAROS <span style='color:#4f46e5'>NEXUS</span></p>", unsafe_allow_html=True)
    st.markdown("<p style='font-family:Inter; color:#64748b; font-size:0.85rem; margin-top:-10px; margin-bottom:30px;'>Corporate Intelligence Cloud</p>", unsafe_allow_html=True)
    opcion = st.radio("SECCIONES", ["📡 Centro de Mando", "🌐 Mapa Radial 360", "📊 Análisis Sectorial", "🌌 Dimensión 3D", "🧠 Motor Estadístico"], label_visibility="collapsed")
    
    st.markdown("<p class='nav-header'>PARÁMETROS DEL CLÚSTER</p>", unsafe_allow_html=True)
    coops = st.multiselect("🏦 Entidades", df["Cooperativa"].unique(), default=df["Cooperativa"].unique())
    f_min, f_max = df['Fecha'].min().to_pydatetime(), df['Fecha'].max().to_pydatetime()
    fechas = st.slider("📅 Temporalidad", min_value=f_min, max_value=f_max, value=(f_min, f_max), format="YYYY-MM")

df_filtered = df[(df["Cooperativa"].isin(coops)) & (df["Fecha"] >= pd.to_datetime(fechas[0])) & (df["Fecha"] <= pd.to_datetime(fechas[1]))]

if df_filtered.empty:
    st.error("⚠️ Sin datos en el cuadrante de telemetría seleccionado.")
    st.stop()

tpl = "plotly_white"
layout_upd = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter", color="#475569"), margin=dict(l=20,r=20,t=60,b=20), hoverlabel=dict(bgcolor="#ffffff", font_size=13, font_family="Inter", bordercolor="#4f46e5"), title_font=dict(family="Outfit", size=22, color="#0f172a"))

def p_line(df, ind, tit):
    fig = go.Figure()
    for c in df['Cooperativa'].unique():
        dfc = df[(df['Cooperativa'] == c) & (df['Indicador'] == ind)]
        fig.add_trace(go.Scatter(x=dfc['Fecha'], y=dfc['Valor'], mode='lines', name=c, line=dict(width=2)))
    fig.update_layout(title=tit, template=tpl, xaxis=dict(showgrid=False), yaxis=dict(gridcolor="rgba(0,0,0,0.05)"), **layout_upd)
    return fig

def p_sct(df, ind, tit, t='scatter'):
    fig = go.Figure()
    for c in df['Cooperativa'].unique():
        dfc = df[(df['Cooperativa'] == c) & (df['Indicador'] == ind)]
        if t == 'scatter': fig.add_trace(go.Scatter(x=dfc['Fecha'], y=dfc['Valor'], mode='markers', name=c, marker=dict(size=8, line=dict(width=1, color='white'))))
        else: fig.add_trace(go.Bar(x=dfc['Fecha'], y=dfc['Valor'], name=c, marker_line_width=0))
    fig.update_layout(title=tit, template=tpl, barmode='group', xaxis=dict(showgrid=False), yaxis=dict(gridcolor="rgba(0,0,0,0.05)"), **layout_upd)
    return fig

def render(inds, tipo='line'):
    for i in inds:
        if tipo == 'line': st.plotly_chart(p_line(df_filtered, i, i), use_container_width=True)
        else: st.plotly_chart(p_sct(df_filtered, i, i, tipo), use_container_width=True)
        if i in textos:
            with st.expander("👁️ DECIPHER LOGIC (Explicabilidad)"): st.write(textos[i])

st.markdown(f"<h1 class='main-title'>{opcion[2:].upper()}</h1>", unsafe_allow_html=True)

if opcion == "📡 Centro de Mando":
    st.markdown("<p class='sub-title'>Telemetría Global del Sector Financiero y Resumen Inteligente</p>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nodos Activos", len(coops))
    c2.metric("Paquetes de Datos", f"{len(df_filtered):,}")
    m_avg = df_filtered[df_filtered['Indicador'] == 'MOROSIDAD DE LA CARTERA TOTAL']['Valor'].mean()
    c3.metric("Riesgo Promedio (Moro)", f"{m_avg:.2f}%" if pd.notna(m_avg) else "N/A")
    c4.metric("Meses Analizados", len(df_filtered['Fecha'].unique()))
    
    st.markdown("### 🤖 Sintetizador de Inteligencia")
    if pd.notna(m_avg):
        estado = "Alto" if m_avg > 5 else ("Moderado" if m_avg > 3 else "Óptimo")
        color = "#ef4444" if estado=="Alto" else ("#f59e0b" if estado=="Moderado" else "#10b981")
        resumen = f"""El motor corporativo ha examinado **{len(coops)}** entidades operativas durante **{len(df_filtered['Fecha'].unique())}** periodos temporales (de {f_min.strftime('%b %Y')} a {f_max.strftime('%b %Y')}). 
        Las gráficas reflejan que la Morosidad Total promedia el **{m_avg:.2f}%**, clasificando el riesgo general del clúster seleccionado como <span style='color:{color}; font-weight:bold;'>riesgo {estado}</span>. Analiza los mapas radiales para determinar qué picos afectan al portafolio."""
        st.markdown(f"<div style='background:rgba(255,255,255,0.8); border: 1px solid rgba(0,0,0,0.05); border-left:4px solid {color}; padding:25px; border-radius:8px; margin-bottom:30px; font-size:1.05rem; line-height:1.6; color:#334155; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.02);'>{resumen}</div>", unsafe_allow_html=True)
        
    st.header("Dinámica de Operaciones Temporales")
    df_filtered['AñoMes'] = df_filtered['Fecha'].dt.to_period('M').astype(str)
    df_hm = df_filtered.groupby(['AñoMes', 'Cooperativa']).size().reset_index(name='Registros')
    fig_hm = px.imshow(df_hm.pivot_table(index='AñoMes', columns='Cooperativa', values='Registros', fill_value=0).T, aspect="auto", color_continuous_scale="Blues", title="Densidad de Flujo de Datos por Entidad")
    fig_hm.update_layout(template=tpl, **layout_upd)
    st.plotly_chart(fig_hm, use_container_width=True)

elif opcion == "🌐 Mapa Radial 360":
    st.markdown("<p class='sub-title'>Comparativa Extrema Multidimensional (Spider Chart Corporativo)</p>", unsafe_allow_html=True)
    st.info("💡 Evalúa el equilibrio competitivo: Distribución de Morosidad, Riesgo, Rendimiento y Activos Productivos simultáneamente en polígonos sobrepuestos.")
    
    r_inds = ["MOROSIDAD DE LA CARTERA TOTAL", "RENDIMIENTO DE LA CARTERA DE CREDITO PRODUCTIVO POR VENCER", "COBERTURA DE LA CARTERA PROBLEMÁTICA", "( PATRIMONIO + RESULTADOS ) / ACTIVOS INMOVILIZADOS", "ACTIVOS PRODUCTIVOS / TOTAL ACTIVOS"]
    df_rad = df_filtered[df_filtered['Indicador'].isin(r_inds)].groupby(['Cooperativa', 'Indicador'])['Valor'].mean().reset_index()
    
    if not df_rad.empty:
        fig_rad = go.Figure()
        for i, c in enumerate(df_rad['Cooperativa'].unique()):
            dc = df_rad[df_rad['Cooperativa'] == c]
            fig_rad.add_trace(go.Scatterpolar(r=dc['Valor'], theta=dc['Indicador'], fill='toself', name=c, line_color=px.colors.qualitative.Plotly[i%len(px.colors.qualitative.Plotly)]))
        fig_rad.update_layout(polar=dict(radialaxis=dict(visible=True, gridcolor="rgba(0,0,0,0.05)", color="#475569"), bgcolor="#ffffff", angularaxis=dict(gridcolor="rgba(0,0,0,0.05)")), showlegend=True, template=tpl, **layout_upd, height=750, title="Equilibrio Geométrico Dimensional")
        st.plotly_chart(fig_rad, use_container_width=True)

elif opcion == "📊 Análisis Sectorial":
    st.markdown("<p class='sub-title'>Telemetría Específica por Categorías</p>", unsafe_allow_html=True)
    st.subheader("Morosidad Categórica")
    render(["MOROSIDAD DE LA CARTERA TOTAL", "MOROSIDAD DE LA CARTERA DE CREDITO PRODUCTIVO", "MOROSIDAD DE LA CARTERA DE CONSUMO"], 'scatter')
    st.subheader("Balanza Financiera")
    render(["( PATRIMONIO + RESULTADOS ) / ACTIVOS INMOVILIZADOS", "ACTIVOS PRODUCTIVOS / PASIVOS CON COSTO"])
    st.subheader("Balanza de Coberturas")
    render(["COBERTURA DE LA CARTERA PROBLEMÁTICA", "COBERTURA DE LA CARTERA DE CREDITO PRODUCTIVO"], 'bar')
    st.subheader("Rendimientos")
    render(["CARTERA POR VENCER TOTAL", "RENDIMIENTO DE LA CARTERA DE CREDITO PRODUCTIVO POR VENCER"])

elif opcion == "🌌 Dimensión 3D":
    st.markdown("<p class='sub-title'>Intersección Espacial del Riesgo Integral</p>", unsafe_allow_html=True)
    v_3d = ["MOROSIDAD DE LA CARTERA TOTAL", "COBERTURA DE LA CARTERA PROBLEMÁTICA", "CARTERA POR VENCER TOTAL"]
    d_3d = df_filtered[df_filtered['Indicador'].isin(v_3d)].pivot_table(index=["Fecha", "Cooperativa"], columns="Indicador", values="Valor").reset_index().dropna()
    
    if not d_3d.empty and len(v_3d) == 3:
        fig_3d = px.scatter_3d(d_3d, x=v_3d[0], y=v_3d[1], z=v_3d[2], color='Cooperativa', size_max=18, title="Mapeo 3D Intergaláctico", color_discrete_sequence=px.colors.qualitative.Plotly)
        fig_3d.update_layout(template=tpl, paper_bgcolor="rgba(0,0,0,0)", scene=dict(xaxis=dict(backgroundcolor="#ffffff", gridcolor="rgba(0,0,0,0.05)"), yaxis=dict(backgroundcolor="#ffffff", gridcolor="rgba(0,0,0,0.05)"), zaxis=dict(backgroundcolor="#ffffff", gridcolor="rgba(0,0,0,0.05)")), margin=dict(l=0,r=0,b=0,t=60), height=850)
        st.plotly_chart(fig_3d, use_container_width=True)

elif opcion == "🧠 Motor Estadístico":
    st.markdown("<p class='sub-title'>Inteligencia Predictiva y Redes de Varianza</p>", unsafe_allow_html=True)
    vars_disp = df_filtered['Indicador'].unique()
    vs = st.multiselect("Parámetros Bayesianos (Variables Cuantitativas)", vars_disp, default=["MOROSIDAD DE LA CARTERA TOTAL", "COBERTURA DE LA CARTERA PROBLEMÁTICA", "CARTERA POR VENCER TOTAL"])
    
    df_pvt = df_filtered[df_filtered['Indicador'].isin(vs)].pivot_table(index=["Fecha", "Cooperativa"], columns="Indicador", values="Valor").reset_index()
    if not df_pvt.empty and len(vs) > 1:
        st.subheader("Malla de Correlación Spearman")
        f_sp = px.imshow(df_pvt[vs].corr(method='spearman'), aspect="auto", color_continuous_scale="Blues", title="Matriz de Interacción")
        f_sp.update_layout(template=tpl, **layout_upd)
        st.plotly_chart(f_sp, use_container_width=True)
        
        c1, c2 = st.columns(2)
        v_ind = c1.multiselect("V. Independientes (Eje X)", vs, default=vs[:-1] if len(vs)>1 else [])
        v_dep = c2.selectbox("V. Dependiente (Eje Y)", vs, index=len(vs)-1 if len(vs)>0 else 0)
        
        if v_ind and v_dep:
            d_m = df_pvt.dropna(subset=v_ind + [v_dep])
            X, y = d_m[v_ind], d_m[v_dep]
            mdl = sm.OLS(y, sm.add_constant(X)).fit()
            
            with st.expander("🧬 Log de Algoritmo de Regresión Lineal OLS", expanded=True):
                st.write(mdl.summary())
                yp = mdl.predict(sm.add_constant(X))
                f_reg = px.scatter(x=y, y=yp, labels={'x':'Traza Real', 'y':'Inferencia (Predicción)'}, title="Traza Real vs Inferencia")
                f_reg.add_shape(type='line', x0=min(y), y0=min(y), x1=max(y), y1=max(y), line=dict(color='#4f46e5', dash='dash'))
                f_reg.update_layout(template=tpl, **layout_upd)
                st.plotly_chart(f_reg, use_container_width=True)
            
            with st.expander("🌳 Forest Logic (Decision Tree)"):
                dt = DecisionTreeRegressor(random_state=42, max_depth=5).fit(X, y)
                st.write(f"**Coeficiente de Efectividad (R²):** {r2_score(y, dt.predict(X)):.4f}")
                st.dataframe(pd.DataFrame({'Variable Analizada': v_ind, 'Impacto Relativo': dt.feature_importances_}).sort_values('Impacto Relativo', ascending=False))
