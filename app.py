"""
Analisador Universal de Dados — Demo Streamlit
Autor: Jesus Pasillas
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score, mean_absolute_error,
    accuracy_score, f1_score, confusion_matrix, classification_report
)
from sklearn.preprocessing import LabelEncoder
import io

# ============================================================
# CONFIGURAÇÃO
# ============================================================
st.set_page_config(
    page_title="Analisador Universal de Dados",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS customizado — estética editorial, fugir do default Streamlit
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Fraunces', serif;
    }
    h1, h2, h3, h4 {
        font-family: 'Fraunces', serif !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
    }
    h1 { font-size: 2.6rem !important; }
    .stMetric label { font-family: 'JetBrains Mono', monospace !important; font-size: 0.75rem !important; text-transform: uppercase; letter-spacing: 0.08em; }
    .stMetric [data-testid="stMetricValue"] { font-family: 'Fraunces', serif !important; font-weight: 600; }
    code, .stCode { font-family: 'JetBrains Mono', monospace !important; }
    .stTabs [data-baseweb="tab-list"] { gap: 2rem; }
    .stTabs [data-baseweb="tab"] { font-family: 'Fraunces', serif; font-size: 1.05rem; padding: 0.5rem 0; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }
    hr { border-color: #e5e1d8; margin: 2rem 0; }
    .accent { color: #b8410e; font-weight: 600; }
    .muted { color: #6b6457; font-size: 0.9rem; }
    [data-testid="stSidebar"] { background-color: #faf8f3; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================
col_t1, col_t2 = st.columns([3, 1])
with col_t1:
    st.markdown("# Analisador Universal de Dados")
    st.markdown(
        '<p class="muted">Suba um CSV — receba diagnóstico, visualizações e um modelo preditivo em segundos. '
        'Sem código. Sem configuração.</p>',
        unsafe_allow_html=True
    )
with col_t2:
    st.markdown(
        '<div style="text-align:right; padding-top:1rem;">'
        '<span class="muted">por</span><br>'
        '<strong style="font-family:Fraunces,serif; font-size:1.1rem;">Jesus Pasillas</strong><br>'
        '<span class="muted">Análise de Dados · ML</span>'
        '</div>',
        unsafe_allow_html=True
    )

st.markdown("---")

# ============================================================
# Leitor de CSV tolerante a encoding (utf-8, cp1252, latin-1)
# ============================================================
def read_csv_robusto(fonte):
    """Tenta abrir o CSV em múltiplos encodings e separadores comuns no Brasil."""
    ultimo_erro = None
    for enc in ('utf-8', 'utf-8-sig', 'cp1252', 'latin-1'):
        for sep in (',', ';', '\t'):
            try:
                if hasattr(fonte, 'seek'):
                    fonte.seek(0)
                df_tent = pd.read_csv(fonte, encoding=enc, sep=sep)
                # Se só detectou 1 coluna, provavelmente o separador está errado
                if len(df_tent.columns) > 1:
                    return df_tent
            except (UnicodeDecodeError, UnicodeError) as e:
                ultimo_erro = e
                break  # encoding errado, próximo encoding
            except Exception as e:
                ultimo_erro = e
                continue
    # Última tentativa: deixa pandas adivinhar (engine python)
    try:
        if hasattr(fonte, 'seek'):
            fonte.seek(0)
        return pd.read_csv(fonte, encoding='utf-8', sep=None, engine='python')
    except Exception:
        if ultimo_erro:
            raise ultimo_erro
        raise

# ============================================================
# SIDEBAR — UPLOAD
# ============================================================
with st.sidebar:
    st.markdown("### Fonte de dados")
    fonte = st.radio(
        "",
        ["Usar dataset de exemplo (vendas de varejo)", "Subir meu CSV"],
        label_visibility="collapsed"
    )

    df = None
    if fonte == "Usar dataset de exemplo (vendas de varejo)":
        try:
            df = read_csv_robusto('vendas_varejo.csv')
            st.success(f"Carregado: {len(df):,} linhas · {len(df.columns)} colunas")
        except FileNotFoundError:
            st.error("Arquivo de exemplo não encontrado.")
    else:
        arquivo = st.file_uploader("Selecione um CSV", type=['csv'])
        if arquivo:
            try:
                df = read_csv_robusto(arquivo)
                st.success(f"Carregado: {len(df):,} linhas · {len(df.columns)} colunas")
            except Exception as e:
                st.error(f"Erro ao ler CSV: {e}")

    st.markdown("---")
    st.markdown("### Sobre")
    st.markdown(
        '<p class="muted" style="font-size:0.85rem;">'
        'Esta ferramenta executa três coisas que normalmente custam horas de trabalho manual: '
        'inspeção exploratória, visualização interativa e modelagem preditiva automática. '
        'Construído em Python + Streamlit + scikit-learn.'
        '</p>',
        unsafe_allow_html=True
    )

if df is None:
    st.info("👈 Escolha uma fonte de dados na barra lateral para começar.")
    st.stop()

# ============================================================
# ABAS
# ============================================================
tab1, tab2, tab3 = st.tabs(["Diagnóstico", "Visualizações", "Modelo Preditivo"])

# ------------------------------------------------------------
# TAB 1 — DIAGNÓSTICO (EDA automático)
# ------------------------------------------------------------
with tab1:
    st.markdown("### Visão geral")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Linhas", f"{len(df):,}")
    c2.metric("Colunas", len(df.columns))
    n_falt = df.isnull().sum().sum()
    c3.metric("Valores faltantes", f"{n_falt:,}", f"{n_falt/df.size*100:.1f}%")
    n_dup = df.duplicated().sum()
    c4.metric("Linhas duplicadas", f"{n_dup:,}")

    st.markdown("### Amostra")
    st.dataframe(df.head(10), use_container_width=True)

    st.markdown("### Tipos de coluna e qualidade")

    tipos_resumo = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        n_unicos = df[col].nunique()
        n_null = df[col].isnull().sum()
        pct_null = n_null / len(df) * 100

        if pd.api.types.is_numeric_dtype(df[col]):
            tipo_amigo = "Numérico"
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            tipo_amigo = "Data/Hora"
        elif n_unicos < 20:
            tipo_amigo = "Categórico"
        else:
            tipo_amigo = "Texto"

        tipos_resumo.append({
            'Coluna': col,
            'Tipo': tipo_amigo,
            'Únicos': n_unicos,
            'Faltantes': n_null,
            '% Faltantes': f"{pct_null:.1f}%",
        })

    st.dataframe(pd.DataFrame(tipos_resumo), use_container_width=True, hide_index=True)

    # Estatísticas numéricas
    cols_num = df.select_dtypes(include=[np.number]).columns.tolist()
    if cols_num:
        st.markdown("### Estatísticas numéricas")
        st.dataframe(df[cols_num].describe().round(2), use_container_width=True)

    # Faltantes visualizados
    if n_falt > 0:
        st.markdown("### Valores faltantes por coluna")
        falt = df.isnull().sum()
        falt = falt[falt > 0].sort_values(ascending=True)
        fig = px.bar(
            x=falt.values, y=falt.index, orientation='h',
            labels={'x': 'Faltantes', 'y': ''},
            color_discrete_sequence=['#b8410e']
        )
        fig.update_layout(
            height=max(200, len(falt) * 40), showlegend=False,
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            font=dict(family='JetBrains Mono', size=12),
        )
        st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# TAB 2 — VISUALIZAÇÕES INTERATIVAS
# ------------------------------------------------------------
with tab2:
    st.markdown("### Explorar variáveis")

    cols_num = df.select_dtypes(include=[np.number]).columns.tolist()
    cols_cat = [c for c in df.columns
                if (not pd.api.types.is_numeric_dtype(df[c])) and df[c].nunique() < 30]

    if not cols_num and not cols_cat:
        st.warning("Nenhuma coluna analisável encontrada.")
    else:
        ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 1])
        with ctrl1:
            opcoes_grafico = []
            if cols_num: opcoes_grafico += ["Distribuição (histograma)", "Boxplot"]
            if cols_cat: opcoes_grafico += ["Frequência (barras)"]
            if cols_num and cols_cat: opcoes_grafico += ["Numérico por categoria"]
            if len(cols_num) >= 2: opcoes_grafico += ["Dispersão (2 variáveis)", "Correlação (heatmap)"]

            tipo_g = st.selectbox("Tipo de gráfico", opcoes_grafico)

        # Render
        if tipo_g == "Distribuição (histograma)":
            with ctrl2:
                col_sel = st.selectbox("Coluna numérica", cols_num)
            with ctrl3:
                bins = st.slider("Bins", 10, 100, 30)
            fig = px.histogram(df, x=col_sel, nbins=bins,
                               color_discrete_sequence=['#b8410e'])
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                              font=dict(family='JetBrains Mono', size=12))
            st.plotly_chart(fig, use_container_width=True)

        elif tipo_g == "Boxplot":
            with ctrl2:
                col_sel = st.selectbox("Coluna numérica", cols_num)
            with ctrl3:
                col_grupo = st.selectbox("Agrupar por (opcional)", [None] + cols_cat)
            fig = px.box(df, x=col_grupo, y=col_sel,
                         color=col_grupo, color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                              font=dict(family='JetBrains Mono', size=12))
            st.plotly_chart(fig, use_container_width=True)

        elif tipo_g == "Frequência (barras)":
            with ctrl2:
                col_sel = st.selectbox("Coluna categórica", cols_cat)
            counts = df[col_sel].value_counts().reset_index()
            counts.columns = [col_sel, 'frequência']
            fig = px.bar(counts, x=col_sel, y='frequência',
                         color_discrete_sequence=['#b8410e'])
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                              font=dict(family='JetBrains Mono', size=12))
            st.plotly_chart(fig, use_container_width=True)

        elif tipo_g == "Numérico por categoria":
            with ctrl2:
                col_n = st.selectbox("Variável numérica", cols_num)
            with ctrl3:
                col_c = st.selectbox("Variável categórica", cols_cat)
            agreg = df.groupby(col_c)[col_n].agg(['mean', 'sum', 'count']).reset_index()
            agreg.columns = [col_c, 'média', 'soma', 'contagem']
            fig = px.bar(agreg, x=col_c, y='soma',
                         color_discrete_sequence=['#5a7a52'])
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                              font=dict(family='JetBrains Mono', size=12))
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("**Resumo agregado:**")
            st.dataframe(agreg.round(2), use_container_width=True, hide_index=True)

        elif tipo_g == "Dispersão (2 variáveis)":
            with ctrl2:
                col_x = st.selectbox("Eixo X", cols_num)
            with ctrl3:
                col_y = st.selectbox("Eixo Y", [c for c in cols_num if c != col_x])
            cor_opt = st.selectbox("Colorir por (opcional)", [None] + cols_cat)
            fig = px.scatter(df, x=col_x, y=col_y, color=cor_opt,
                             color_discrete_sequence=px.colors.qualitative.Set2, opacity=0.7)
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                              font=dict(family='JetBrains Mono', size=12))
            st.plotly_chart(fig, use_container_width=True)

            # Correlação entre as 2
            corr = df[[col_x, col_y]].corr().iloc[0, 1]
            st.markdown(f"**Correlação de Pearson:** `{corr:.3f}` "
                        f"({'forte' if abs(corr) > 0.7 else 'moderada' if abs(corr) > 0.3 else 'fraca'})")

        elif tipo_g == "Correlação (heatmap)":
            corr = df[cols_num].corr()
            fig = px.imshow(corr, text_auto='.2f', aspect='auto',
                            color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                              font=dict(family='JetBrains Mono', size=11))
            st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# TAB 3 — MODELO PREDITIVO AUTOMÁTICO
# ------------------------------------------------------------
with tab3:
    st.markdown("### Modelo Preditivo Automático")
    st.markdown(
        '<p class="muted">Escolha o que deseja prever. O sistema identifica automaticamente '
        'se é regressão (número) ou classificação (categoria), trata os dados e treina um '
        'Random Forest.</p>',
        unsafe_allow_html=True
    )

    # Helper para detectar tipo de coluna de forma robusta (pandas 2.x e 3.x)
    def eh_numerico(serie):
        return pd.api.types.is_numeric_dtype(serie)

    def eh_alta_cardinalidade(serie, limite=50):
        return (not eh_numerico(serie)) and serie.nunique() > limite

    cols_validas = [c for c in df.columns if df[c].nunique() > 1 and df[c].nunique() < len(df)]
    if not cols_validas:
        st.warning("Nenhuma coluna adequada como alvo encontrada.")
    else:
        col_alvo = st.selectbox("Coluna alvo (o que prever)", cols_validas)

        # Decidir tipo
        is_num = eh_numerico(df[col_alvo])
        n_un = df[col_alvo].nunique()
        if is_num and n_un > 15:
            tipo_problema = 'regressao'
        else:
            tipo_problema = 'classificacao'

        st.markdown(f"**Tipo detectado:** `{tipo_problema}` "
                    f"({'prever número contínuo' if tipo_problema == 'regressao' else f'prever categoria entre {n_un} classes'})")

        # Features = todas menos alvo, excluindo strings de alta cardinalidade (id-like)
        features_validas = [
            c for c in df.columns
            if c != col_alvo and not eh_alta_cardinalidade(df[c])
        ]

        if not features_validas:
            st.error("Não há variáveis preditoras válidas.")
        elif st.button("Treinar modelo", type="primary"):
            with st.spinner("Treinando..."):
                df_m = df[features_validas + [col_alvo]].dropna(subset=[col_alvo]).copy()

                # Encoding: numéricos preenchem com mediana, não-numéricos viram LabelEncoder
                for col in df_m.columns:
                    if eh_numerico(df_m[col]):
                        df_m[col] = df_m[col].fillna(df_m[col].median())
                    else:
                        df_m[col] = df_m[col].astype(str).fillna('__missing__')
                        le = LabelEncoder()
                        df_m[col] = le.fit_transform(df_m[col])

                X = df_m[features_validas]
                y = df_m[col_alvo]

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.25, random_state=42
                )

                if tipo_problema == 'regressao':
                    modelo = RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1)
                else:
                    modelo = RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1)

                modelo.fit(X_train, y_train)
                pred = modelo.predict(X_test)

                st.success("Modelo treinado.")

                # Métricas
                st.markdown("#### Desempenho")
                if tipo_problema == 'regressao':
                    r2 = r2_score(y_test, pred)
                    mae = mean_absolute_error(y_test, pred)
                    m1, m2 = st.columns(2)
                    m1.metric("R² (qualidade do ajuste)", f"{r2:.3f}")
                    m2.metric("Erro médio absoluto", f"{mae:.2f}")

                    # Real vs Predito
                    fig = px.scatter(
                        x=y_test, y=pred,
                        labels={'x': 'Real', 'y': 'Predito'},
                        color_discrete_sequence=['#b8410e'], opacity=0.6
                    )
                    fig.add_trace(go.Scatter(
                        x=[y_test.min(), y_test.max()],
                        y=[y_test.min(), y_test.max()],
                        mode='lines', line=dict(color='#5a7a52', dash='dash'),
                        showlegend=False
                    ))
                    fig.update_layout(
                        title="Real vs Predito",
                        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                        font=dict(family='JetBrains Mono', size=12)
                    )
                    st.plotly_chart(fig, use_container_width=True)

                else:
                    acc = accuracy_score(y_test, pred)
                    f1 = f1_score(y_test, pred, average='weighted')
                    m1, m2 = st.columns(2)
                    m1.metric("Acurácia", f"{acc:.1%}")
                    m2.metric("F1-score (ponderado)", f"{f1:.3f}")

                    # Matriz de confusão
                    cm = confusion_matrix(y_test, pred)
                    fig = px.imshow(
                        cm, text_auto=True, aspect='auto',
                        color_continuous_scale='Oranges',
                        labels={'x': 'Predito', 'y': 'Real'},
                    )
                    fig.update_layout(
                        title="Matriz de Confusão",
                        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                        font=dict(family='JetBrains Mono', size=12)
                    )
                    st.plotly_chart(fig, use_container_width=True)

                # Feature importance
                st.markdown("#### Importância das variáveis")
                imp = pd.DataFrame({
                    'variável': features_validas,
                    'importância': modelo.feature_importances_
                }).sort_values('importância', ascending=True)

                fig = px.bar(
                    imp, x='importância', y='variável', orientation='h',
                    color_discrete_sequence=['#5a7a52']
                )
                fig.update_layout(
                    height=max(250, len(imp) * 35),
                    plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(family='JetBrains Mono', size=12)
                )
                st.plotly_chart(fig, use_container_width=True)

                st.markdown(
                    '<p class="muted" style="margin-top:1rem;">'
                    'Este é um modelo automático de baseline. Para projetos reais, '
                    'aplico engenharia de features específica do domínio, validação cruzada '
                    'e tuning de hiperparâmetros.'
                    '</p>',
                    unsafe_allow_html=True
                )

# ============================================================
# RODAPÉ
# ============================================================
st.markdown("---")
st.markdown(
    '<p class="muted" style="text-align:center; font-size:0.85rem;">'
    'Construído por <strong>Jesus Pasillas</strong> · Python · Streamlit · scikit-learn · Plotly<br>'
    'Para análises customizadas no seu negócio, encontre-me no 99Freelas.'
    '</p>',
    unsafe_allow_html=True
)
