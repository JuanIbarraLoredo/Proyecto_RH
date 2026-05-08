import streamlit as st
import pandas as pd
import joblib
import os
import json
import plotly.express as px
from streamlit_option_menu import option_menu

# ==========================================
# 1. CONFIGURACIÓN DE UI (Glassmorphism)
# ==========================================
st.set_page_config(page_title="Dashboard RRHH", layout="wide", initial_sidebar_state="collapsed")

estilo_avanzado = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
[data-testid="collapsedControl"] {display: none;}

.stApp { background: linear-gradient(135deg, #0d0d0d 0%, #1a1c23 100%); }

h1, h2 {
    background: -webkit-linear-gradient(45deg, #00c4cc, #005b9f);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800 !important;
    letter-spacing: -0.5px;
}
h3, h4 { color: #e0e0e0 !important; font-weight: 600 !important; }

div[data-testid="metric-container"] {
    background: rgba(30, 30, 30, 0.4);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(0, 196, 204, 0.2);
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
    transition: all 0.3s ease;
}
div[data-testid="metric-container"]:hover {
    transform: translateY(-5px);
    border: 1px solid rgba(0, 196, 204, 0.8);
    box-shadow: 0 10px 40px 0 rgba(0, 196, 204, 0.2);
}

.stTextArea textarea {
    background-color: rgba(20, 20, 20, 0.6) !important;
    color: #00c4cc !important;
    font-size: 16px !important;
    border-radius: 12px !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    padding: 15px !important;
}
.stTextArea textarea:focus {
    border: 1px solid #00c4cc !important;
    box-shadow: 0 0 15px rgba(0, 196, 204, 0.2) !important;
}

.stButton > button {
    background: linear-gradient(90deg, #005b9f 0%, #00c4cc 100%) !important;
    color: #ffffff !important;
    font-weight: bold !important;
    border-radius: 10px !important;
    border: none !important;
    padding: 12px 24px !important;
    transition: all 0.3s ease;
    text-transform: uppercase;
    letter-spacing: 1px;
}
.stButton > button:hover {
    filter: brightness(1.2);
    box-shadow: 0 0 20px rgba(0, 196, 204, 0.4) !important;
}
</style>
"""
st.markdown(estilo_avanzado, unsafe_allow_html=True)

# ==========================================
# 2. CARGA DE DEPENDENCIAS
# ==========================================
directorio_actual = os.path.dirname(os.path.abspath(__file__))
directorio_raiz = os.path.dirname(directorio_actual)
ruta_modelo = os.path.join(directorio_raiz, 'models', 'modelo_rh.pkl')
ruta_datos = os.path.join(directorio_raiz, 'data', 'Entrenamiento_RRHH.csv')
ruta_metricas = os.path.join(directorio_raiz, 'models', 'metricas.json')

@st.cache_resource
def cargar_modelo(): return joblib.load(ruta_modelo)

try:
    modelo = cargar_modelo()
except:
    st.stop()

try:
    df = pd.read_csv(ruta_datos)
except:
    st.stop()

# ==========================================
# 3. ENCABEZADO GLOBAL
# ==========================================
st.markdown(
    "<h1 style='text-align: center; font-size: 50px; margin-top: -30px;'>🧠 IA Predictiva para Buzón de Quejas</h1>",
    unsafe_allow_html=True)
st.markdown(
    "<p style='text-align: center; color: #888; font-size: 18px; margin-bottom: 30px;'>Procesamiento y Triaje Automático de Buzón Corporativo</p>",
    unsafe_allow_html=True)

# ==========================================
# 4. NAVEGACIÓN Y UTILIDADES
# ==========================================
selected = option_menu(
    menu_title=None,
    options=["Clasificador", "Riesgos", "Canales", "Frecuencia", "Métricas"],
    icons=["cpu", "shield-exclamation", "broadcast", "activity", "clipboard-data"],
    default_index=0,
    orientation="horizontal",
    styles={
        "container": {"padding": "0!important", "background": "rgba(20,20,20,0.8)", "backdrop-filter": "blur(10px)",
                      "border-radius": "12px", "margin-bottom": "25px", "border": "1px solid rgba(255,255,255,0.05)"},
        "icon": {"color": "#00c4cc", "font-size": "18px"},
        "nav-link": {"font-size": "15px", "text-align": "center", "margin": "0px", "color": "#a0aab2"},
        "nav-link-selected": {"background-color": "rgba(0, 196, 204, 0.1)", "color": "#00c4cc", "font-weight": "bold",
                              "border-bottom": "2px solid #00c4cc"},
    }
)

def aplicar_estilo_premium(fig):
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="sans-serif", color="#a0aab2", size=13),
        hoverlabel=dict(bgcolor="#1a1c23", font_size=14, bordercolor="#00c4cc"),
        margin=dict(t=30, b=30, l=30, r=30)
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(255,255,255,0.05)', zeroline=False)
    return fig

# ==========================================
# 5. RENDERIZADO DE VISTAS
# ==========================================
if selected == "Clasificador":
    if 'resultado_actual' not in st.session_state:
        st.session_state['resultado_actual'] = None

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        texto_usuario = st.text_area("", height=220,
                                     placeholder="Escriba el reporte del empleado aquí para su evaluación...")
        analizar_btn = st.button("Ejecutar Análisis Semántico", use_container_width=True)

    if analizar_btn and texto_usuario.strip() != "":
        try:
            probabilidades = modelo.predict_proba([texto_usuario])[0]
            clases = modelo.classes_

            df_probs = pd.DataFrame({'Clase': clases, 'Probabilidad': probabilidades})
            df_probs = df_probs.sort_values(by='Probabilidad', ascending=False)

            st.session_state['resultado_actual'] = {
                'prediccion': df_probs.iloc[0]['Clase'],
                'top_3': df_probs.head(3)
            }
        except AttributeError:
            st.error("🚨 Modelo incompatible. Ejecute el script de entrenamiento.")
            st.session_state['resultado_actual'] = None

    if texto_usuario.strip() == "":
        st.session_state['resultado_actual'] = None

    with col2:
        if st.session_state['resultado_actual'] is not None:
            prediccion = st.session_state['resultado_actual']['prediccion']
            df_probs = st.session_state['resultado_actual']['top_3']

            estilos = {
                "Alarma": {"c": "#ff4b4b", "i": "🚨", "p": "Crítica"},
                "Incertidumbre": {"c": "#ffa726", "i": "⚠️", "p": "Alta"},
                "Frustracion": {"c": "#ffca28", "i": "🔧", "p": "Media"},
                "Duda": {"c": "#29b6f6", "i": "📘", "p": "Baja"},
                "Satisfaccion": {"c": "#00e676", "i": "🌟", "p": "Mínima"},
                "Neutralidad": {"c": "#9e9e9e", "i": "📄", "p": "Rutina"}
            }
            info = estilos.get(prediccion, estilos["Neutralidad"])

            st.markdown(f"""
            <div style="background: rgba(20,20,20,0.8); border-left: 6px solid {info['c']}; padding: 25px; border-radius: 15px; box-shadow: 0 10px 30px rgba(0,0,0,0.5); backdrop-filter: blur(10px);">
                <p style="color: #888; text-transform: uppercase; letter-spacing: 1px; font-size: 12px; margin-bottom: 5px;">Decisión Principal</p>
                <h2 style="color: {info['c']} !important; margin-top: 0; font-size: 30px;">{info['i']} {prediccion}</h2>
                <hr style="border-color: rgba(255,255,255,0.05); margin: 15px 0;">
                <h4 style="color: #e0e0e0; font-weight: 400; margin-bottom: 0;">Prioridad: <span style="color: {info['c']}; font-weight: 800;">{info['p']}</span></h4>
            </div>
            """, unsafe_allow_html=True)

            barras_html = "<div style='margin-top: 15px; padding: 20px; background: rgba(30,30,30,0.4); border-radius: 15px; border: 1px solid rgba(255,255,255,0.05);'><p style='color: #a0aab2; font-size: 12px; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 15px;'>Desglose de Confianza</p>"
            for _, row in df_probs.iterrows():
                clase_nom = row['Clase']
                porcentaje = row['Probabilidad'] * 100
                color_barra = estilos.get(clase_nom, estilos["Neutralidad"])["c"]
                barras_html += f"<div style='margin-bottom: 12px;'><div style='display: flex; justify-content: space-between; margin-bottom: 5px;'><span style='color: #e0e0e0; font-size: 14px;'>{clase_nom}</span><span style='color: {color_barra}; font-size: 14px; font-weight: bold;'>{porcentaje:.1f}%</span></div><div style='background: rgba(0,0,0,0.5); width: 100%; height: 6px; border-radius: 4px; overflow: hidden;'><div style='background: {color_barra}; width: {porcentaje}%; height: 100%; border-radius: 4px;'></div></div></div>"
            barras_html += "</div>"
            st.markdown(barras_html, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div style="background: rgba(20,20,20,0.4); padding: 50px; border-radius: 15px; text-align: center; border: 1px dashed rgba(255,255,255,0.1);">
                <h3 style="color: #555 !important;">Motor en espera</h3>
                <p style="color: #444;">El algoritmo está listo para procesar la entrada de texto.</p>
            </div>
            """, unsafe_allow_html=True)

elif selected == "Riesgos":
    st.markdown("<h2>Distribución de Gravedad Operativa</h2>", unsafe_allow_html=True)
    st.divider()
    fig1 = px.histogram(df, x="Clase", color="Intensidad", color_discrete_sequence=px.colors.sequential.Sunsetdark,
                        barmode="group")
    fig1.update_traces(marker_line_width=1.5, marker_line_color='#1a1c23', opacity=0.9)
    st.plotly_chart(aplicar_estilo_premium(fig1), use_container_width=True)

elif selected == "Canales":
    st.markdown("<h2>Análisis de Infraestructura de Recepción</h2>", unsafe_allow_html=True)
    st.divider()
    col_izq, col_der = st.columns([1, 1])
    with col_izq:
        fig_pie = px.pie(df, names="Fuente", hole=0.55, color_discrete_sequence=px.colors.sequential.Teal)
        fig_pie.update_traces(textposition='outside', textinfo='percent+label',
                              marker=dict(line=dict(color='#1a1c23', width=2)))
        fig_pie.update_layout(showlegend=False)
        st.plotly_chart(aplicar_estilo_premium(fig_pie), use_container_width=True)
    with col_der:
        fig2 = px.histogram(df, x="Fuente", color="Clase", barmode="stack",
                            color_discrete_sequence=px.colors.qualitative.Pastel)
        fig2.update_traces(marker_line_width=1, marker_line_color='#1a1c23')
        fig2.update_layout(showlegend=False)
        st.plotly_chart(aplicar_estilo_premium(fig2), use_container_width=True)

elif selected == "Frecuencia":
    st.markdown("<h2>Matriz de Calor (Densidad Multivariada)</h2>", unsafe_allow_html=True)
    st.divider()
    fig_heat = px.density_heatmap(df, x="Fuente", y="Clase", text_auto=True, color_continuous_scale="Magma")
    st.plotly_chart(aplicar_estilo_premium(fig_heat), use_container_width=True)

elif selected == "Métricas":
    st.markdown("<h2>Rendimiento Analítico</h2>", unsafe_allow_html=True)
    st.divider()
    try:
        with open(ruta_metricas, 'r') as f:
            metricas = json.load(f)
            a_rutina, f_rutina = metricas["accuracy_rutina"], metricas["f1_rutina"]
            a_estres, f_estres = metricas["accuracy_estres"], metricas["f1_estres"]
    except:
        a_rutina, f_rutina, a_estres, f_estres = 0, 0, 0, 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy (Rutina)", f"{a_rutina}%")
    col2.metric("F1-Score (Rutina)", f"{f_rutina}%")
    col3.metric("Accuracy (Estrés)", f"{a_estres}%")
    col4.metric("F1-Score (Estrés)", f"{f_estres}%")

    st.markdown("<br><h4 style='color: #a0aab2;'>Desviación de Intensidad</h4>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Media General", f"{df['Intensidad'].mean():.2f}")
    c2.metric("Varianza", f"{df['Intensidad'].var():.2f}")
    c3.metric("Desv. Estándar", f"{df['Intensidad'].std():.2f}")
    st.divider()
    st.dataframe(df, use_container_width=True, height=200)

# ==========================================
# 6. FOOTER Y CRÉDITOS
# ==========================================
st.markdown("""
    <br><br><hr style='border-color: rgba(255,255,255,0.05);'>
    <div style='text-align: center; color: #666; font-size: 13px;'>
        <b>v2.0 | IA Predictiva para Buzón de Quejas</b><br>
        Desarrollado por: Recursos Humanos - Equipo 1
    </div>
""", unsafe_allow_html=True)