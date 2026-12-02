import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier

# breast_cancer foi o mesmo dataset do scikit learn que eu usei na aula passada
st.set_page_config(page_title="Dashboard Câncer de Mama", page_icon="🎗️", layout="wide")

rotulos = {
    "mean radius": "Raio médio",
    "mean texture": "Textura média",
    "mean perimeter": "Perímetro médio",
    "mean area": "Área média",
    "mean smoothness": "Suavidade média",
    "mean compactness": "Compacidade média",
    "mean concavity": "Concavidade média",
    "mean concave points": "Pontos côncavos médios",
    "mean symmetry": "Simetria média",
    "mean fractal dimension": "Dimensão fractal média",
}
medidas = list(rotulos.keys())
cores = {"Maligno": "#d62728", "Benigno": "#2ca02c"}

@st.cache_data
def carregar_dados() -> pd.DataFrame:
    bruto = load_breast_cancer(as_frame=True)
    df = bruto.frame.copy()
    df["diagnostico"] = df["target"].map({0: "Maligno", 1: "Benigno"})
    return df.drop(columns="target")

@st.cache_data
def importancias(df: pd.DataFrame) -> pd.DataFrame:
    """Árvore de decisão da aula passada: quais variáveis mais pesam no diagnóstico?"""
    X = df.drop(columns="diagnostico")
    y = df["diagnostico"]
    arvore = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X, y)
    imp = pd.DataFrame({"variavel": X.columns, "importancia": arvore.feature_importances_})
    return imp[imp["importancia"] > 0].sort_values("importancia")

df = carregar_dados()

st.sidebar.header("Filtros")
diagnosticos = st.sidebar.multiselect(
    "Diagnóstico", options=df["diagnostico"].unique(), default=df["diagnostico"].unique()
)
faixa_raio = st.sidebar.slider(
    "Raio médio",
    min_value=float(df["mean radius"].min()),
    max_value=float(df["mean radius"].max()),
    value=(float(df["mean radius"].min()), float(df["mean radius"].max())),
)
faixa_textura = st.sidebar.slider(
    "Textura média",
    min_value=float(df["mean texture"].min()),
    max_value=float(df["mean texture"].max()),
    value=(float(df["mean texture"].min()), float(df["mean texture"].max())),
)
eixo_x = st.sidebar.selectbox("Eixo X (dispersão)", medidas, index=0, format_func=rotulos.get)
eixo_y = st.sidebar.selectbox("Eixo Y (dispersão)", medidas, index=1, format_func=rotulos.get)

filtrado = df[
    df["diagnostico"].isin(diagnosticos)
    & df["mean radius"].between(*faixa_raio)
    & df["mean texture"].between(*faixa_textura)
]

st.title("🎗️ Dashboard Câncer de Mama")
st.caption("569 tumores com medidas de núcleos celulares (Breast Cancer Wisconsin Diagnostic).")

with st.expander("ℹ️ Sobre o dataset"):
    st.write(
        "O dataset tem 569 amostras, com 30 variáveis numéricas calculadas a partir de imagens "
        "de células de tumores de mama. Cada amostra é classificada como **maligna** (212) "
        "ou **benigna** (357). Aqui mostramos as 10 medidas médias nos gráficos."
    )

if filtrado.empty:
    st.warning("Nenhum tumor atende aos filtros. Ajuste a seleção na barra lateral.")
    st.stop()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Amostras selecionadas", len(filtrado))
c2.metric("% malignos", f"{(filtrado['diagnostico'] == 'Maligno').mean() * 100:.1f}%")
c3.metric("Raio médio", f"{filtrado['mean radius'].mean():.2f}")
c4.metric("Área média", f"{filtrado['mean area'].mean():.1f}")
c5.metric("Textura média", f"{filtrado['mean texture'].mean():.2f}")

aba1, aba2, aba3, aba4, aba5 = st.tabs(
    ["📈 Visão geral", "📊 Distribuições", "🔬 Análises avançadas", "📋 Dados", "🔵 Scatter nativo"]
)

with aba1:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Dispersão")
        fig = px.scatter(
            filtrado, x=eixo_x, y=eixo_y, color="diagnostico",
            color_discrete_map=cores, labels=rotulos,
        )
        st.plotly_chart(fig)
    with col_b:
        st.subheader("Média das medidas por diagnóstico")
        norm = (filtrado[medidas] - df[medidas].min()) / (df[medidas].max() - df[medidas].min())
        medias = norm.groupby(filtrado["diagnostico"]).mean()
        st.bar_chart(medias.rename(columns=rotulos).T, stack=False)
        st.caption("Valores normalizados entre 0 e 1 para caber na mesma escala.")

with aba2:
    medida = st.selectbox("Medida", medidas, format_func=rotulos.get)
    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Histograma")
        st.plotly_chart(px.histogram(
            filtrado, x=medida, color="diagnostico", barmode="overlay",
            color_discrete_map=cores, labels=rotulos,
        ))
    with col_d:
        st.subheader("Boxplot")
        st.plotly_chart(px.box(
            filtrado, x="diagnostico", y=medida, color="diagnostico",
            color_discrete_map=cores, labels=rotulos,
        ))

# gráficos mais elaborados
with aba3:
    col_e, col_f = st.columns(2)
    with col_e:
        st.subheader("Correlação entre as medidas")
        corr = filtrado[medidas].corr().rename(index=rotulos, columns=rotulos)
        st.plotly_chart(px.imshow(
            corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f",
        ))
    with col_f:
        st.subheader("Violino por diagnóstico")
        medida_v = st.selectbox("Medida do violino", medidas, index=3, format_func=rotulos.get)
        st.plotly_chart(px.violin(
            filtrado, x="diagnostico", y=medida_v, color="diagnostico", box=True,
            color_discrete_map=cores, labels=rotulos,
        ))

    st.subheader("Matriz de dispersão")
    escolhidas = st.multiselect(
        "Medidas na matriz", medidas, default=medidas[:4], format_func=rotulos.get
    )
    if len(escolhidas) >= 2:
        st.plotly_chart(px.scatter_matrix(
            filtrado, dimensions=escolhidas, color="diagnostico",
            color_discrete_map=cores, labels=rotulos, height=650,
        ))
    else:
        st.info("Escolha pelo menos 2 medidas para a matriz.")

    st.subheader("Variáveis mais importantes na árvore de decisão")
    imp = importancias(df)  # treinada com todos os dados, não depende dos filtros
    st.plotly_chart(px.bar(imp, x="importancia", y="variavel", orientation="h"))
    st.caption("Árvore com max_depth=4 treinada nas 569 amostras.")

with aba4:
    st.dataframe(filtrado, hide_index=True)
    st.download_button(
        "⬇️ Baixar CSV filtrado",
        data=filtrado.to_csv(index=False),
        file_name="cancer_mama_filtrado.csv",
        mime="text/csv",
    )

with aba5:
    st.subheader("Dispersão com st.scatter_chart")
    st.scatter_chart(filtrado, x=eixo_x, y=eixo_y, color="diagnostico")