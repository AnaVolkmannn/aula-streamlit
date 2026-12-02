import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Dashboard Iris", page_icon="🌸", layout="wide")

@st.cache_data
def carregar_dados() -> pd.DataFrame:
    df = px.data.iris()
    df = df.drop(columns="species_id")
    df.columns = ["comp_sepala", "larg_sepala", "comp_petala", "larg_petala", "especie"]
    return df

df = carregar_dados()
medidas = ["comp_sepala", "larg_sepala", "comp_petala", "larg_petala"]
rotulos = {
    "comp_sepala": "Comprimento da sépala (cm)",
    "larg_sepala": "Largura da sépala (cm)",
    "comp_petala": "Comprimento da pétala (cm)",
    "larg_petala": "Largura da pétala (cm)",
}

st.sidebar.header("Filtros")

especies = st.sidebar.multiselect(
    "Espécies", options=df["especie"].unique(), default=df["especie"].unique()
)
faixa = st.sidebar.slider(
    "Comprimento da pétala (cm)",
    min_value=float(df["comp_petala"].min()),
    max_value=float(df["comp_petala"].max()),
    value=(float(df["comp_petala"].min()), float(df["comp_petala"].max())),
)

faixa_larg_sepala = st.sidebar.slider(
    "Largura da sépala (cm)",
    min_value=float(df["larg_sepala"].min()),
    max_value=float(df["larg_sepala"].max()),
    value=(float(df["larg_sepala"].min()), float(df["larg_sepala"].max())),
)

eixo_x = st.sidebar.selectbox("Eixo X (dispersão)", medidas, index=2, format_func=rotulos.get)
eixo_y = st.sidebar.selectbox("Eixo Y (dispersão)", medidas, index=3, format_func=rotulos.get)

filtrado = df[
    df["especie"].isin(especies)
    & df["comp_petala"].between(*faixa)
    & df["larg_sepala"].between(*faixa_larg_sepala) 
]

st.title("🌸 Dashboard Iris")
st.caption("150 flores de 3 espécies medidas por Ronald Fisher (1936).")

with st.expander("ℹ️ Sobre o dataset"):
    st.write(
        "O Iris tem 150 flores, 50 de cada espécie (setosa, versicolor e virginica), "
        "com 4 medidas em cm: comprimento e largura da sépala e da pétala."
    )

if filtrado.empty:
    st.warning("Nenhuma flor atende aos filtros. Ajuste a seleção na barra lateral.")
    st.stop() 

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Flores selecionadas", len(filtrado))
c2.metric("Espécies", filtrado["especie"].nunique())
c3.metric("Pétala média (cm)", f"{filtrado['comp_petala'].mean():.2f}")
c4.metric("Sépala média (cm)", f"{filtrado['comp_sepala'].mean():.2f}")
c5.metric("Largura média da pétala (cm)", f"{filtrado['larg_petala'].mean():.2f}") 


aba1, aba2, aba3, aba4 = st.tabs(
    ["📈 Visão geral", "📊 Distribuições", "📋 Dados", "🔵 Scatter nativo"]
)

with aba1:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Dispersão")
        fig = px.scatter(filtrado, x=eixo_x, y=eixo_y, color="especie", labels=rotulos)
        st.plotly_chart(fig)
    with col_b:
        st.subheader("Média das medidas por espécie")
        medias = filtrado.groupby("especie")[medidas].mean()
        st.bar_chart(medias.T, stack=False) 

with aba2:
    medida = st.selectbox("Medida", medidas, format_func=rotulos.get)
    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Histograma")
        st.plotly_chart(px.histogram(filtrado, x=medida, color="especie", barmode="overlay"))
    with col_d:
        st.subheader("Boxplot")
        st.plotly_chart(px.box(filtrado, x="especie", y=medida, color="especie"))

with aba3:
    st.dataframe(filtrado, hide_index=True)
    st.download_button(
        "⬇️ Baixar CSV filtrado",
        data=filtrado.to_csv(index=False),
        file_name="iris_filtrado.csv",
        mime="text/csv",
    )

with aba4:
    st.subheader("Dispersão com st.scatter_chart")
    st.scatter_chart(filtrado, x=eixo_x, y=eixo_y, color="especie")