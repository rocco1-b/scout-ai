import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
import warnings
import base64
import google.generativeai as genai
import textwrap
import os

# Import per LangChain e Strumenti
from langchain.agents import AgentType, initialize_agent, Tool
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader 
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

# --- 1. CONFIGURAZIONE INIZIALE E STILE AVANZATO ---
st.set_page_config(
    layout="wide", 
    page_title="ScoutAI Pro",
    page_icon="⚽"
)

def load_final_theme_css():
    palette = {
        "dark_purple": "#352154", "medium_purple": "#44328D", "hot_pink": "#D93F87",
        "light_cyan": "#68D8D8", "text_color_main": "#D1D1D1", "text_color_header": "#68D8D8",
    }
    
    st.markdown("""
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap" rel="stylesheet">
        <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">
    """, unsafe_allow_html=True)

    try:
        with open('sfondo_app.png', "rb") as f: img_bytes = f.read()
        encoded_img = base64.b64encode(img_bytes).decode()
        background_image_css = f'background-image: url("data:image/png;base64,{encoded_img}");'
    except FileNotFoundError:
        st.sidebar.warning("Sfondo non trovato. Uso un colore di default.")
        background_image_css = f"background: linear-gradient(135deg, {palette['dark_purple']} 0%, #0E1117 100%);"

    st.markdown(f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
            :root {{
                --hot-pink: {palette["hot_pink"]}; --light-cyan: {palette["light_cyan"]};
                --text-color: {palette["text_color_main"]}; --header-color: {palette["text_color_header"]};
                --font-family: 'Poppins', sans-serif;
            }}
            .stApp {{ {background_image_css} background-size: cover; background-attachment: fixed; }}
            [data-testid="stAppViewContainer"] > .main {{ background-color: transparent; }}
            [data-testid="stHeader"], [data-testid="stToolbar"] {{ background: transparent; }}
            html, body, [class*="st-"], [class*="css-"] {{ font-family: var(--font-family); color: var(--text-color) !important;}}
            h1, h2, h3 {{ color: var(--header-color) !important; text-shadow: 1px 1px 5px rgba(0,0,0,0.8); }}
            p, li, label, span, div {{ text-shadow: 1px 1px 3px rgba(0,0,0,0.7); }}
            .icon-header {{ display: flex; align-items: center; gap: 12px; color: var(--header-color); }}
            .icon-header i {{ color: var(--header-color); }}
            [data-testid="stSidebar"] > div:first-child {{
                background: rgba(26, 26, 40, 0.75); backdrop-filter: blur(10px);
                border-right: 1px solid rgba(255, 255, 255, 0.1);
            }}
            [data-testid="stTab"] {{ background-color: rgba(68, 50, 141, 0.35); border-radius: 10px 10px 0 0; }}
            [data-testid="stTab"][aria-selected="true"] {{ background-color: var(--hot-pink); color: white !important; }}
            [data-testid="stTab"][aria-selected="true"] p {{ color: white !important; }}
            [data-testid="stVerticalBlockBorderWrapper"] {{
                 background: rgba(26, 26, 40, 0.7); border: 1px solid rgba(255, 255, 255, 0.1);
                 border-radius: 15px; padding: 25px;
            }}
             [data-testid="chat-bubble"] {{
                 background-color: rgba(68, 50, 141, 0.7) !important;
                 border-radius: 15px; border: 1px solid rgba(255, 255, 255, 0.1);
             }}
            [data-baseweb="popover"] ul {{
                background-color: rgba(40, 40, 60, 0.9) !important;
                backdrop-filter: blur(5px);
            }}
            [data-testid="stChatInput"] textarea {{
                background-color: rgba(0, 0, 0, 0.3);
                color: #FFFFFF !important;
                border: 1px solid var(--medium-purple);
                border-radius: 10px;
            }}
            [data-testid="stChatInput"] textarea::placeholder {{ color: rgba(209, 209, 209, 0.7); }}
        </style>
    """, unsafe_allow_html=True)

def icon(text):
    return f'<i class="fa-solid {text}" style="margin-right: 8px;"></i>'

def icon_header(icon_name: str, title: str, header_level: int = 2):
    st.markdown(f"<h{header_level} class='icon-header'><i class='fa-solid {icon_name}'></i> {title}</h{header_level}>", unsafe_allow_html=True)

load_final_theme_css()

try:
    GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
    genai.configure(api_key=GOOGLE_API_KEY)
    GEMINI_AVAILABLE = True
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
except (FileNotFoundError, KeyError):
    GEMINI_AVAILABLE = False
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.cluster._kmeans")


# --- 2. FUNZIONI DI SUPPORTO E AGENTE AI ---
METRIC_DESCRIPTIONS = { 'Gls': 'Gol segnati', 'Ast': 'Assist', 'xG': 'Expected Goals', 'npxG': 'Non-Penalty xG', 'xAG': 'Expected Assisted Goals', 'PrgC': 'Progressioni Palla', 'PrgP': 'Passaggi Progressivi', 'PrgR': 'Ricezioni Progressive', 'Sh': 'Tiri Totali', 'SoT': 'Tiri in Porta', 'Cmp%': '% Passaggi Completati', 'Tkl': 'Contrasti Vinti', 'Int': 'Intercetti', 'Player': 'Giocatore', 'Pos': 'Ruolo', 'Squad': 'Squadra', 'Age': 'Età', 'Min': 'Minuti Giocati', 'RatingPersonalizzato': 'Rating Personalizzato', 'AgeBracket': "Fascia d'Età" }
PLAY_STYLES_BY_POSITION = { "DC": {"Difensore Costruttore": ['Cmp%_p90_pctile', 'PrgP_p90_pctile'], "Marcatore Puro": ['Tkl_p90_pctile', 'Int_p90_pctile']}, "TER": {"Terzino di Spinta": ['PrgC_p90_pctile', 'PrgP_p90_pctile'], "Terzino Bloccato": ['Tkl_p90_pctile']}, "CC": {"Mezzala Box-to-Box": ['PrgC_p90_pctile', 'Tkl_p90_pctile'], "Regista": ['Cmp%_p90_pctile', 'PrgP_p90_pctile']}, "ATT": {"Finalizzatore": ['Gls_p90_pctile', 'xG_p90_pctile', 'SoT_p90_pctile'], "Attaccante di Manovra": ['Ast_p90_pctile', 'PrgR_p90_pctile']} }
POS_TO_STYLE_KEY_MAP = { "CB": "DC", "LB": "TER", "RB": "TER", "CM": "CC", "ST": "ATT", "FW": "ATT" }
FUTURISTIC_PALETTE = ["#D93F87", "#68D8D8", "#7652AF", "#44328D", "#352154"]
def get_metric_description(metric_key):
    base_key = metric_key.replace('_pctile', '').replace('_p90', '')
    return METRIC_DESCRIPTIONS.get(base_key, base_key)
def create_radar_chart(players_data, categories, title):
    fig = go.Figure()
    for i, player in enumerate(players_data):
        fig.add_trace(go.Scatterpolar(r=player['values'], theta=[get_metric_description(m) for m in categories], fill='toself', name=player['name'], line=dict(color=FUTURISTIC_PALETTE[i % len(FUTURISTIC_PALETTE)]), fillcolor=FUTURISTIC_PALETTE[i % len(FUTURISTIC_PALETTE)], opacity=0.7))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100], linecolor="rgba(209, 209, 209, 0.4)", gridcolor="rgba(209, 209, 209, 0.2)")), showlegend=len(players_data) > 1, title=title, font_color="#D1D1D1", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig
@st.cache_data(show_spinner="Caricamento e pulizia dati...")
def load_and_clean_data(uploaded_file):
    if uploaded_file is None: return None
    try:
        df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
        df.dropna(subset=['Player'], inplace=True)
        for col in ['Age', 'Min']:
            if col in df.columns: df[col] = pd.to_numeric(df[col], errors='coerce')
        df.dropna(subset=['Min', 'Age'], inplace=True)
        df = df[df['Min'] > 90].reset_index(drop=True)
        if 'Pos' not in df.columns: df['Pos'] = 'N/D'
        df['Pos'] = df['Pos'].fillna('N/D').astype(str).str.split(',').str[0].str.strip()
        df['AgeBracket'] = pd.cut(df['Age'], bins=[0, 18, 22, 27, 32, 100], labels=["U18", "19-22", "23-27", "28-32", "33+"], right=False)
        return df
    except Exception as e:
        st.error(f"Errore nel caricamento del file: {e}")
        return None
@st.cache_data(show_spinner="Calcolo statistiche P90 e percentili...")
def process_data(df):
    df_processed = df.copy()
    numeric_cols = df_processed.select_dtypes(include=np.number).columns.drop(['Age', 'Min'], errors='ignore')
    for col in numeric_cols: df_processed[f'{col}_p90'] = (df_processed[col] / df_processed['Min']) * 90
    p90_cols = [col for col in df_processed.columns if '_p90' in col]
    for col in p90_cols: df_processed[f'{col}_pctile'] = df_processed[col].rank(pct=True) * 100
    return df_processed
@st.cache_resource(show_spinner="Eseguo clustering...") 
def perform_clustering_and_similarity(df, metrics):
    if not metrics or df.empty: return None, None
    data_for_clustering = df[metrics].fillna(0)
    if data_for_clustering.shape[0] < 2: return None, None
    scaler = StandardScaler(); scaled_data = scaler.fit_transform(data_for_clustering)
    df_scaled = pd.DataFrame(scaled_data, columns=metrics, index=df.index); df_scaled['Player'] = df['Player']
    pca = PCA(n_components=2, random_state=42); principal_components = pca.fit_transform(scaled_data)
    pca_df = pd.DataFrame(data=principal_components, columns=['PC1', 'PC2'], index=df.index)
    kmeans = KMeans(n_clusters=min(5, df.shape[0] - 1), random_state=42, n_init='auto')
    pca_df['Cluster'] = kmeans.fit_predict(scaled_data); pca_df['Player'] = df['Player']
    return pca_df, df_scaled
@st.cache_data
def find_most_similar_player(_selected_player_name, _df_scaled):
    if _df_scaled is None or _selected_player_name not in _df_scaled['Player'].values: return "Dati per similarità non pronti.", float('inf')
    features = _df_scaled.drop(columns=['Player'])
    player_index_list = _df_scaled[_df_scaled['Player'] == _selected_player_name].index
    if len(player_index_list) == 0: return f"Giocatore '{_selected_player_name}' non trovato.", float('inf')
    player_index = player_index_list[0]
    player_vector = features.loc[player_index].values.reshape(1, -1)
    other_players_df = _df_scaled.drop(index=player_index)
    if other_players_df.empty: return "Nessun altro giocatore per il confronto.", float('inf')
    other_players_vectors = other_players_df.drop(columns=['Player']).values
    distances = euclidean_distances(other_players_vectors, player_vector).flatten()
    most_similar_index = np.argmin(distances); min_distance = distances[most_similar_index]
    original_index = other_players_df.index[most_similar_index]
    most_similar_player_name = _df_scaled.loc[original_index, 'Player']
    return most_similar_player_name, min_distance
def predict_potential(player_name: str) -> str:
    if 'df_filtered' not in st.session_state or st.session_state.df_filtered.empty:
        return "Errore: Dati non disponibili per la predizione. Carica e filtra un file prima."
    player_data = st.session_state.df_filtered[st.session_state.df_filtered['Player'] == player_name]
    if player_data.empty:
        return f"Giocatore '{player_name}' non trovato nel dataset attuale."
    player_series = player_data.iloc[0]
    pos = player_series.get('Pos', 'N/D'); age = player_series.get('Age', 30)
    weights = {'ATT': [0.6, 0.3, 0.1], 'FW': [0.6, 0.3, 0.1], 'CC': [0.4, 0.4, 0.2], 'AM': [0.5, 0.4, 0.1], 'TER': [0.3, 0.4, 0.3], 'DC': [0.1, 0.3, 0.6]}
    pos_weights = weights.get(pos, [0.33, 0.33, 0.33])
    offensive_score = player_series.get('Gls_p90_pctile', 0); playmaking_score = player_series.get('PrgP_p90_pctile', 0); defensive_score = player_series.get('Tkl_p90_pctile', 0)
    weighted_score = (pos_weights[0] * offensive_score + pos_weights[1] * playmaking_score + pos_weights[2] * defensive_score)
    age_factor = max(1, (32 - age) / 7) 
    potential_score = min(100, weighted_score * age_factor)
    market_value = 1_000_000 + (potential_score**2 * 1000) * age_factor
    return (f"Analisi Potenziale per {player_name} (Età: {age}, Ruolo: {pos}):\n"
            f"- **Punteggio Potenziale Stimato:** {potential_score:.1f}/100\n"
            f"- **Valore di Mercato Futuro Stimato:** Circa {market_value/1_000_000:.1f} milioni di €\n"
            f"*Nota: Stima basata su un modello logico che considera performance, età e ruolo.*")
@st.cache_resource(show_spinner="Inizializzazione Agente AI...")
def get_multi_tool_agent(df):
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0, convert_system_message_to_human=True)
    tools = []
    pandas_agent = create_pandas_dataframe_agent(llm, df, verbose=True, allow_dangerous_code=True, handle_parsing_errors=True)
    tools.append(Tool( name="Analista_Dati_Statistici", func=pandas_agent.run, description="INDISPENSABILE per rispondere a domande quantitative, creare liste di giocatori basate su filtri statistici (età, ruolo, statistiche), fare classifiche e calcoli."))
    tools.append(Tool(name="Ricerca_Giocatore_Simile", func=find_most_similar_player, description="Usa questo strumento SOLO quando ti viene chiesto esplicitamente di trovare un giocatore 'simile a', 'un'alternativa per', o 'con un profilo simile a' un giocatore specifico. L'input deve essere solo il nome del giocatore di riferimento."))
    tools.append(Tool(name="Valutatore_di_Potenziale", func=predict_potential, description="Usa questo strumento quando l'utente chiede il 'potenziale', il 'valore di mercato futuro', o le 'prospettive di crescita' di un giocatore."))
    system_message = "Sei 'ScoutAI', un assistente di calcio di livello mondiale. Hai strumenti per analizzare dati, trovare giocatori simili, e predire il potenziale. Pensa attentamente a quale usare. Il tuo lavoro è un'indagine a più passaggi."
    agent_executor = initialize_agent(
        tools=tools, llm=llm, agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION, verbose=True,
        memory=st.session_state.get('memory', None), agent_kwargs={"system_message": system_message}, handle_parsing_errors=True
    )
    return agent_executor

# --- 3. INTERFACCIA UTENTE STREAMLIT ---
st.title("ScoutAI Pro")

# Inizializzazione
if "messages" not in st.session_state: st.session_state.messages = []
if "vector_store" not in st.session_state: st.session_state.vector_store = None
if 'df_filtered' not in st.session_state: st.session_state.df_filtered = None
if 'df_processed' not in st.session_state: st.session_state.df_processed = None
if 'selected_metrics' not in st.session_state: st.session_state.selected_metrics = []
if 'shortlist' not in st.session_state: st.session_state.shortlist = []

# --- Pannello di Controllo Permanente nella Sidebar ---
with st.sidebar:
    st.image("https://storage.googleapis.com/maker-media-experiment/legacy/images/c4a6bdfc-4573-45f8-8a0a-da5272a81387.png", use_column_width=True)
    st.markdown("---")
    
    with st.expander(f"{icon('fa-upload')} Caricamento Dati", expanded=True):
        uploaded_file = st.file_uploader("Carica file dati", type=["csv", "xlsx"], label_visibility="collapsed")
        if uploaded_file:
            df_original = load_and_clean_data(uploaded_file)
            if df_original is not None:
                st.session_state.df_processed = process_data(df_original)
                st.session_state.df_filtered = st.session_state.df_processed 
                st.success(f"Caricati {len(st.session_state.df_processed)} giocatori.")

    if st.session_state.df_processed is not None:
        df_to_filter = st.session_state.df_processed.copy()
        
        with st.expander(f"{icon('fa-filter')} Filtri Dati", expanded=True):
            min_minutes_filter = st.slider("Minuti giocati", int(df_to_filter['Min'].min()), int(df_to_filter['Min'].max()), int(df_to_filter['Min'].min()))
            position_filter = st.multiselect("Ruolo", sorted(df_to_filter['Pos'].unique()), default=sorted(df_to_filter['Pos'].unique()))
            unique_age_brackets = sorted(df_to_filter['AgeBracket'].unique().astype(str))
            age_bracket_filter = st.multiselect("Fascia d'Età", unique_age_brackets, default=unique_age_brackets)
            df_to_filter = df_to_filter[
                (df_to_filter['Min'] >= min_minutes_filter) &
                (df_to_filter['Pos'].isin(position_filter)) &
                (df_to_filter['AgeBracket'].isin(age_bracket_filter))
            ]
        
        with st.expander(f"{icon('fa-cogs')} Impostazioni Analisi", expanded=True):
            default_metrics = []
            if len(position_filter) == 1:
                pos = position_filter[0]
                style_key = POS_TO_STYLE_KEY_MAP.get(pos)
                if style_key and style_key in PLAY_STYLES_BY_POSITION:
                    style_options = ["-- Nessuno --"] + list(PLAY_STYLES_BY_POSITION[style_key].keys())
                    selected_style = st.selectbox(f"Scegli Stile per {pos}:", style_options)
                    if selected_style != "-- Nessuno --": default_metrics = PLAY_STYLES_BY_POSITION[style_key][selected_style]
            
            if not default_metrics: default_metrics = ['Gls_p90_pctile', 'Ast_p90_pctile']
            available_metrics = sorted([col for col in df_to_filter.columns if '_pctile' in col])
            st.session_state.selected_metrics = st.multiselect("Metriche per Grafici", available_metrics, default=[m for m in default_metrics if m in available_metrics])
        
        st.session_state.df_filtered = df_to_filter

    with st.expander(f"{icon('fa-book-open')} Memoria a Lungo Termine"):
        if GEMINI_AVAILABLE:
            uploaded_knowledge_file = st.file_uploader("Insegna da PDF", type=["pdf"])
            if st.button("Processa PDF"):
                if uploaded_knowledge_file:
                    with st.spinner("L'AI sta leggendo..."):
                        with open(uploaded_knowledge_file.name, "wb") as f: f.write(uploaded_knowledge_file.getbuffer())
                        loader = PyPDFLoader(uploaded_knowledge_file.name)
                        documents = loader.load(); os.remove(uploaded_knowledge_file.name)
                        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                        texts = text_splitter.split_documents(documents)
                        if st.session_state.vector_store: st.session_state.vector_store.add_documents(texts)
                        else: st.session_state.vector_store = FAISS.from_documents(texts, embeddings)
                        st.success("Documento memorizzato!")
            urls_to_learn = st.text_area("Insegna da Link Web (uno per riga)")
            if st.button("Processa Link"):
                if urls_to_learn:
                    with st.spinner("L'AI sta leggendo i link..."):
                        urls = [url.strip() for url in urls_to_learn.split('\n') if url.strip()]
                        loader = WebBaseLoader(urls)
                        documents = loader.load()
                        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                        texts = text_splitter.split_documents(documents)
                        if st.session_state.vector_store: st.session_state.vector_store.add_documents(texts)
                        else: st.session_state.vector_store = FAISS.from_documents(texts, embeddings)
                        st.success("Contenuti web memorizzati!")
        else:
            st.warning("Abilita le funzioni AI con una chiave Google API.")

# --- Area Principale con Tabs ---
if st.session_state.df_filtered is not None and not st.session_state.df_filtered.empty:
    
    tab1, tab2, tab3 = st.tabs(["Dashboard Analitica", "La Mia Shortlist", "ScoutAI Chatbot"])

    with tab1:
        icon_header("fa-chart-simple", "Dashboard Analitica", 2)
        df_for_display = st.session_state.df_filtered
        valid_metrics = st.session_state.get('selected_metrics', [])
        
        if valid_metrics:
            with st.container(border=True):
                pca_df, df_scaled = perform_clustering_and_similarity(df_for_display, valid_metrics)
                if df_scaled is not None: st.session_state.df_scaled_for_similarity = df_scaled

                if pca_df is not None:
                    icon_header("fa-users-viewfinder", "Mappa Giocatori (Cluster)", 3)
                    fig = px.scatter(pca_df, x='PC1', y='PC2', color='Cluster', hover_data=['Player'], color_discrete_sequence=FUTURISTIC_PALETTE)
                    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#D1D1D1")
                    st.plotly_chart(fig, use_container_width=True)
                    
                    player_list = [""] + sorted(pca_df['Player'].unique())
                    selected_player_for_card = st.selectbox("Seleziona un giocatore per la sua scheda:", player_list, key="player_card_selector")

                    if selected_player_for_card:
                        st.markdown("---")
                        player_name = selected_player_for_card
                        player_data = df_for_display[df_for_display['Player'] == player_name].iloc[0]
                        icon_header("fa-id-card", f"Scheda Personale: {player_name}", 3)
                        
                        if st.button(f"{icon('fa-star')} Aggiungi alla Shortlist", key=f"add_{player_name}"):
                            if player_name not in st.session_state.shortlist:
                                st.session_state.shortlist.append(player_name)
                                st.success(f"{player_name} aggiunto!")
                            else:
                                st.warning(f"{player_name} è già presente.")
                        
                        col1, col2 = st.columns([1, 2])
                        with col1:
                            st.markdown(f"**Squadra:** {player_data.get('Squad', 'N/D')}")
                            st.markdown(f"**Ruolo:** {player_data.get('Pos', 'N/D')}")
                            st.markdown(f"**Età:** {int(player_data.get('Age', 0))}")
                        with col2:
                            radar_metrics = st.session_state.get('selected_metrics', [])
                            fig_radar = create_radar_chart([{'name': player_name, 'values': player_data[radar_metrics].values.tolist()}], radar_metrics, "")
                            st.plotly_chart(fig_radar, use_container_width=True)
        else:
            st.info("Seleziona almeno una metrica nella sidebar per visualizzare l'analisi.")

    with tab2:
        icon_header("fa-star", "La Mia Shortlist", 2)
        if not st.session_state.shortlist:
            st.info("La tua shortlist è vuota. Aggiungi giocatori dalla Dashboard.")
        else:
            with st.container(border=True):
                st.write(f"Hai **{len(st.session_state.shortlist)}** giocatori nella tua shortlist.")
                shortlist_df = st.session_state.df_filtered[st.session_state.df_filtered['Player'].isin(st.session_state.shortlist)]
                st.dataframe(shortlist_df[['Player', 'Age', 'Pos', 'Squad'] + st.session_state.get('selected_metrics', [])])
                st.markdown("---")
                col1, col2 = st.columns(2)
                with col1:
                    @st.cache_data
                    def convert_df_to_csv(df): return df.to_csv(index=False).encode('utf-8')
                    csv = convert_df_to_csv(shortlist_df)
                    st.download_button(label="Esporta in CSV",data=csv,file_name='scoutai_shortlist.csv',mime='text/csv')
                with col2:
                    player_to_remove = st.selectbox("Rimuovi un giocatore", options=[""] + st.session_state.shortlist)
                    if st.button("Conferma Rimozione", type="primary"):
                        if player_to_remove:
                            st.session_state.shortlist.remove(player_to_remove)
                            st.success(f"{player_to_remove} rimosso.")
                            st.rerun()
    with tab3:
        icon_header("fa-comments", "Chat con ScoutAI", 2)
        if not GEMINI_AVAILABLE:
            st.error("Funzione Chatbot non disponibile.")
        elif st.session_state.df_filtered is None or st.session_state.df_filtered.empty:
            st.info("Filtra i dati nella sidebar prima di usare il chatbot.")
        else:
            agent_executor = get_multi_tool_agent(st.session_state.df_filtered)
            chat_container = st.container(height=500)
            with chat_container:
                for message in st.session_state.messages:
                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])
            if prompt := st.chat_input("Inizia la tua indagine..."):
                st.session_state.messages.append({"role": "user", "content": prompt})
                st.rerun()

            if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
                if len(st.session_state.messages) < 2 or st.session_state.messages[-2]["role"] == "user":
                     with st.chat_message("assistant"):
                        with st.spinner("ScoutAI sta lavorando per te..."):
                            chat_history = [HumanMessage(content=msg["content"]) if msg["role"] == "user" else AIMessage(content=msg["content"]) for msg in st.session_state.messages[:-1]]
                            response = agent_executor.run(input=st.session_state.messages[-1]["content"], chat_history=chat_history)
                            st.markdown(response, unsafe_allow_html=True)
                     st.session_state.messages.append({"role": "assistant", "content": response})
                     st.rerun()

else:
     st.info(f"Benvenuto in ScoutAI Pro! Per iniziare, carica un file di dati usando il pannello a sinistra.")