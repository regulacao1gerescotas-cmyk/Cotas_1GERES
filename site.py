import streamlit as st
import pandas as pd
import numpy as np
import unicodedata

# ---------------- UTILITÁRIOS ----------------
def normalize_text(s):
    """Normaliza strings: remove acentos, colapsa espaços e converte para lowercase."""
    if pd.isna(s):
        return ""
    s = str(s)
    s = " ".join(s.split())
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.strip().lower()

def normalizar_colunas(df):
    """Normaliza nomes de colunas do DataFrame (remove acentos e lower)."""
    df = df.copy()
    df.columns = [normalize_text(col) for col in df.columns]
    return df

def proportional_allocation(sizes, total):
    """
    Aloca 'total' inteiros proporcionalmente aos valores em 'sizes'.
    Garante que soma(alocação) == total, distribuindo restos pelos maiores
    restos fracionários.
    """
    sizes = np.array(sizes, dtype=float)
    if total <= 0 or sizes.sum() == 0:
        return [0] * len(sizes)
    raw = sizes / sizes.sum() * total
    floored = np.floor(raw).astype(int)
    remainder = int(total - floored.sum())
    if remainder > 0:
        frac = raw - floored
        order = np.argsort(-frac)  # índices por frac desc
        for i in range(remainder):
            floored[order[i]] += 1
    return floored.tolist()

# ---------------- LISTA DE UNIDADES (original, completa) ----------------
unidades_permitidas = [
    "COTEL CENTRO DE OBSERV. E TRIAG. PROF. EVERALDO LUNA",
    "UNIDADE BASICA DE SAUDE PRISIONAL PFAL - ABREU E LIMA",
    "UNIDADE BASICA DE SAUDE PRISIONAL PLL - RECIFE",  # <- NOVA UNIDADE
    "SECRETARIA MUNICIPAL DE SAUDE DE ABREU E LIMA",
    "SECRETARIA MUNICIPAL DE SAUDE DE ARACOIABA",
    "SECRETARIA MUNICIPAL DE SAUDE DO CABO DE SANTO AGOSTINHO",
    "SECRETARIA MUNICIPAL DE SAUDE DE CAMARAGIBE",
    "SECRETARIA MUNICIPAL DE SAUDE DE CHA DE ALEGRIA",
    "SECRETARIA MUNICIPAL DE SAUDE DE CHA GRANDE",
    "HOSPITAL SAO LUCAS - FERNANDO DE NORONHA",
    "SECRETARIA MUNICIPAL DE SAUDE DE GLORIA DO GOITA",
    "HOSPITAL DE CUSTODIA E TRATAMENTO PSIQUIATRICO - ITAMARACA",
    "SECRETARIA MUNICIPAL DE SAUDE DA ILHA DE ITAMARACA",
    "PENITENCIÁRIA AGRO - INDUSTRIAL SÃO JOÃO - PAISJ",
    "UNIDADE BASICA DE SAUDE PRISIONAL PAISJ - ILHA DE ITAMARACA",
    "PPBC-PENITENCIÁRIA PROF. BARRETO CAMPELO",
    "UNIDADE DE SAÚDE PRISIONAL/PRESIDIO DE IGARASSU-PE",
    "SECRETARIA MUNICIPAL DE SAUDE DE IGARASSU",
    "SECRETARIA MUNICIPAL DE SAUDE DO IPOJUCA",
    "SECRETARIA DE SAUDE DE ITAPISSUMA",
    "POLICLINICA CONEGO PEDRO DE SOUZA LEAO - JABOATAO",
    "POLICLINICA DA CRIANCA E DO ADOLESCENTE",
    "POLICLINICA JOSE CARNEIRO LINS - JABOATAO",
    "POLICLINICA LEOPOLDINA LEAO TENORIO - JABOATAO",
    "POLICLINICA MANOEL CALHEIROS CURADO IV - JABOATAO",
    "POLICLINICA MARIINHA MELO - JABOATAO",
    "UBS CAJUEIRO SECO",
    "SECRETARIA DE SAUDE DO JABOATAO DOS GUARARAPES",
    "SECRETARIA MUNICIPAL DE SAUDE DE MORENO",
    "CENTRO DE SAUDE JARDIM FRAGOSO - OLINDA",
    "CRO (CENTRO DE REABILITAÇÃO DE OLINDA)",
    "NUCLEO DE FISIOTERAPIA DE OURO PRETO - OLINDA",
    "POLICLINICA BARROS BARRETO - OLINDA",
    "POLICLINICA DA MULHER - OLINDA",
    "POLICLINICA DA PESSOA IDOSA - OLINDA",
    "POLICLINICA MARTAGAO GESTEIRA - OLINDA",
    "POLICLINICA OURO PRETO - OLINDA",
    "POLICLINICA PEIXINHOS - OLINDA",
    "POLICLINICA RIO DOCE - IV ETAPA - OLINDA",
    "POLICLINICA RIO DOCE II ETAPA - OLINDA",
    "POLICLINICA SAO BENEDITO - OLINDA",
    "SECRETARIA MUNICIPAL DE SAUDE DE OLINDA",
    "SECRETARIA MUNICIPAL DE SAUDE DE PAULISTA",
    "SECRETARIA MUNICIPAL DE SAUDE DE POMBOS",
    "US 166 POLICLINICA CENTRO - RECIFE",
    "US 376 POLICLINICA SALOMAO KELNER - RECIFE",
    "US 293 POLICLINICA DO PINA - RECIFE",
    "US 275 CEST RECIFE DR EDSON HATEN - RECIFE",
    "US 217 CENTRO MEDICO SEN JOSE ERMIRIO DE MORAES - RECIFE",
    "US 169 POLICLINICA AMAURY COUTINHO -CAMPINA BARRETO - RECIFE",
    "US 101 POLICLINICA PROF WALDEMAR DE OLIVEIRA - RECIFE",
    "US 128 POLICLINICA LESSA DE ANDRADE - RECIFE",
    "US 141 SECRETARIA MUNICIPAL DE SAUDE DO RECIFE",
    "US 144 POLICLINICA CLEMENTINO FRAGA - RECIFE",
    "US 153 POLICLINICA ARNALDO MARQUES - RECIFE",
    "US 159 POLICLINICA AGAMENON MAGALHAES - AFOGADOS - RECIFE",
    "US 160 POLICLINICA GOUVEIA DE BARROS - RECIFE",
    "US 162 POLICLINICA ALBERT SABIN - RECIFE",
    "US 163 UNIDADE PEDIATRICA HELENA MOURA - RECIFE",
    "CPFR - COLONIA PENAL FEMININA DO RECIFE - BOM PASTOR",
    "PRESIDIO ASP MARCELO FRANCISCO ARAUJO - PAMFA",
    "PRESIDIO FREI DAMIAO DE BOZZANO - PFDB - RECIFE",
    "PRESIDIO JUIZ ANTONIO LUIZ DE BARROS - PJALLB - RECIFE",
    "SECRETARIA MUNICIPAL DE SAUDE DE SAO LOURENCO DA MATA",
    "PVSA - PRESÍDIO DE VITORIA DE SANTO ANTAO",
    "SECRETARIA DE SAUDE DA VITORIA DE SANTO ANTAO"
]
# normalizados para comparação
unidades_permitidas_norm = set(normalize_text(u) for u in unidades_permitidas)

# ---------------- MAPEAMENTO AGRUPAMENTOS (ESTRUTURA CORRIGIDA) ----------------
mapa_agrupamento = {
    # GRUPO OLINDA
    "CENTRO DE SAUDE JARDIM FRAGOSO - OLINDA": "Olinda",
    "CRO (CENTRO DE REABILITAÇÃO DE OLINDA)": "Olinda",
    "NUCLEO DE FISIOTERAPIA DE OURO PRETO - OLINDA": "Olinda",
    "POLICLINICA BARROS BARRETO - OLINDA": "Olinda",
    "POLICLINICA DA MULHER - OLINDA": "Olinda",
    "POLICLINICA DA PESSOA IDOSA - OLINDA": "Olinda",
    "POLICLINICA MARTAGAO GESTEIRA - OLINDA": "Olinda",
    "POLICLINICA OURO PRETO - OLINDA": "Olinda",
    "POLICLINICA PEIXINHOS - OLINDA": "Olinda",
    "POLICLINICA RIO DOCE - IV ETAPA - OLINDA": "Olinda",
    "POLICLINICA RIO DOCE II ETAPA - OLINDA": "Olinda",
    "POLICLINICA SAO BENEDITO - OLINDA": "Olinda",
    "SECRETARIA MUNICIPAL DE SAUDE DE OLINDA": "Olinda",

    # GRUPO RECIFE
    "US 166 POLICLINICA CENTRO - RECIFE": "Recife",
    "US 376 POLICLINICA SALOMAO KELNER - RECIFE": "Recife",
    "US 293 POLICLINICA DO PINA - RECIFE": "Recife",
    "US 275 CEST RECIFE DR EDSON HATEN - RECIFE": "Recife",
    "US 217 CENTRO MEDICO SEN JOSE ERMIRIO DE MORAES - RECIFE": "Recife",
    "US 169 POLICLINICA AMAURY COUTINHO -CAMPINA BARRETO - RECIFE": "Recife",
    "US 101 POLICLINICA PROF WALDEMAR DE OLIVEIRA - RECIFE": "Recife",
    "US 128 POLICLINICA LESSA DE ANDRADE - RECIFE": "Recife",
    "US 141 SECRETARIA MUNICIPAL DE SAUDE DO RECIFE": "Recife",
    "US 144 POLICLINICA CLEMENTINO FRAGA - RECIFE": "Recife",
    "US 153 POLICLINICA ARNALDO MARQUES - RECIFE": "Recife",
    "US 159 POLICLINICA AGAMENON MAGALHAES - AFOGADOS - RECIFE": "Recife",
    "US 160 POLICLINICA GOUVEIA DE BARROS - RECIFE": "Recife",
    "US 162 POLICLINICA ALBERT SABIN - RECIFE": "Recife",
    "US 163 UNIDADE PEDIATRICA HELENA MOURA - RECIFE": "Recife",

    # GRUPO JABOATÃO
    "POLICLINICA CONEGO PEDRO DE SOUZA LEAO - JABOATAO": "Jaboatão dos Guararapes",
    "POLICLINICA DA CRIANCA E DO ADOLESCENTE": "Jaboatão dos Guararapes",
    "POLICLINICA JOSE CARNEIRO LINS - JABOATAO": "Jaboatão dos Guararapes",
    "POLICLINICA LEOPOLDINA LEAO TENORIO - JABOATAO": "Jaboatão dos Guararapes",
    "POLICLINICA MANOEL CALHEIROS CURADO IV - JABOATAO": "Jaboatão dos Guararapes",
    "POLICLINICA MARIINHA MELO - JABOATAO": "Jaboatão dos Guararapes",
    "UBS CAJUEIRO SECO": "Jaboatão dos Guararapes",
    "SECRETARIA DE SAUDE DO JABOATAO DOS GUARARAPES": "Jaboatão dos Guararapes",

    # UNIDADES INDIVIDUAIS (o nome da unidade é o seu próprio "grupo")
    "COTEL CENTRO DE OBSERV. E TRIAG. PROF. EVERALDO LUNA": "COTEL CENTRO DE OBSERV. E TRIAG. PROF. EVERALDO LUNA",
    "UNIDADE BASICA DE SAUDE PRISIONAL PFAL - ABREU E LIMA": "UNIDADE BASICA DE SAUDE PRISIONAL PFAL - ABREU E LIMA",
    "SECRETARIA MUNICIPAL DE SAUDE DE ABREU E LIMA": "SECRETARIA MUNICIPAL DE SAUDE DE ABREU E LIMA",
    "SECRETARIA MUNICIPAL DE SAUDE DE ARACOIABA": "SECRETARIA MUNICIPAL DE SAUDE DE ARACOIABA",
    "SECRETARIA MUNICIPAL DE SAUDE DO CABO DE SANTO AGOSTINHO": "SECRETARIA MUNICIPAL DE SAUDE DO CABO DE SANTO AGOSTINHO",
    "SECRETARIA MUNICIPAL DE SAUDE DE CAMARAGIBE": "SECRETARIA MUNICIPAL DE SAUDE DE CAMARAGIBE",
    "SECRETARIA MUNICIPAL DE SAUDE DE CHA DE ALEGRIA": "SECRETARIA MUNICIPAL DE SAUDE DE CHA DE ALEGRIA",
    "SECRETARIA MUNICIPAL DE SAUDE DE CHA GRANDE": "SECRETARIA MUNICIPAL DE SAUDE DE CHA GRANDE",
    "HOSPITAL SAO LUCAS - FERNANDO DE NORONHA": "HOSPITAL SAO LUCAS - FERNANDO DE NORONHA",
    "SECRETARIA MUNICIPAL DE SAUDE DE GLORIA DO GOITA": "SECRETARIA MUNICIPAL DE SAUDE DE GLORIA DO GOITA",
    "HOSPITAL DE CUSTODIA E TRATAMENTO PSIQUIATRICO - ITAMARACA": "HOSPITAL DE CUSTODIA E TRATAMENTO PSIQUIATRICO - ITAMARACA",
    "SECRETARIA MUNICIPAL DE SAUDE DA ILHA DE ITAMARACA": "SECRETARIA MUNICIPAL DE SAUDE DA ILHA DE ITAMARACA",
    "PENITENCIÁRIA AGRO - INDUSTRIAL SÃO JOÃO - PAISJ": "PENITENCIÁRIA AGRO - INDUSTRIAL SÃO JOÃO - PAISJ",
    "UNIDADE BASICA DE SAUDE PRISIONAL PAISJ - ILHA DE ITAMARACA": "UNIDADE BASICA DE SAUDE PRISIONAL PAISJ - ILHA DE ITAMARACA",
    "PPBC-PENITENCIÁRIA PROF. BARRETO CAMPELO": "PPBC-PENITENCIÁRIA PROF. BARRETO CAMPELO",
    "UNIDADE DE SAÚDE PRISIONAL/PRESIDIO DE IGARASSU-PE": "UNIDADE DE SAÚDE PRISIONAL/PRESIDIO DE IGARASSU-PE",
    "SECRETARIA MUNICIPAL DE SAUDE DE IGARASSU": "SECRETARIA MUNICIPAL DE SAUDE DE IGARASSU",
    "SECRETARIA MUNICIPAL DE SAUDE DO IPOJUCA": "SECRETARIA MUNICIPAL DE SAUDE DO IPOJUCA",
    "SECRETARIA DE SAUDE DE ITAPISSUMA": "SECRETARIA DE SAUDE DE ITAPISSUMA",
    "SECRETARIA MUNICIPAL DE SAUDE DE MORENO": "SECRETARIA MUNICIPAL DE SAUDE DE MORENO",
    "SECRETARIA MUNICIPAL DE SAUDE DE PAULISTA": "SECRETARIA MUNICIPAL DE SAUDE DE PAULISTA",
    "SECRETARIA MUNICIPAL DE SAUDE DE POMBOS": "SECRETARIA MUNICIPAL DE SAUDE DE POMBOS",
    "CPFR - COLONIA PENAL FEMININA DO RECIFE - BOM PASTOR": "CPFR - COLONIA PENAL FEMININA DO RECIFE - BOM PASTOR",
    "PRESIDIO ASP MARCELO FRANCISCO ARAUJO - PAMFA": "PRESIDIO ASP MARCELO FRANCISCO ARAUJO - PAMFA",
    "PRESIDIO FREI DAMIAO DE BOZZANO - PFDB - RECIFE": "PRESIDIO FREI DAMIAO DE BOZZANO - PFDB - RECIFE",
    "PRESIDIO JUIZ ANTONIO LUIZ DE BARROS - PJALLB - RECIFE": "PRESIDIO JUIZ ANTONIO LUIZ DE BARROS - PJALLB - RECIFE",
    "SECRETARIA MUNICIPAL DE SAUDE DE SAO LOURENCO DA MATA": "SECRETARIA MUNICIPAL DE SAUDE DE SAO LOURENCO DA MATA",
    "PVSA - PRESÍDIO DE VITORIA DE SANTO ANTAO": "PVSA - PRESÍDIO DE VITORIA DE SANTO ANTAO",
    "SECRETARIA DE SAUDE DA VITORIA DE SANTO ANTAO": "SECRETARIA DE SAUDE DA VITORIA DE SANTO ANTAO",
    "UNIDADE BASICA DE SAUDE PRISIONAL PLL - RECIFE": "UNIDADE BASICA DE SAUDE PRISIONAL PLL - RECIFE",
}
# normaliza chaves para lookup mais robusto
mapa_agrupamento_norm = {normalize_text(k): v for k, v in mapa_agrupamento.items()}

# ---------------- FUNÇÕES DE DISTRIBUIÇÃO (originais) ----------------
def organizar_dados_original(df):
    """Converte data, extrai mês e normaliza prioridade para ordenação."""
    df = df.copy()
    df['data da solicitacao'] = pd.to_datetime(df['data da solicitacao'], dayfirst=True, errors='coerce')
    df['mes'] = df['data da solicitacao'].dt.to_period('M')
    df['prioridade'] = df['prioridade'].astype(str).str.lower()
    prioridades = {"muito alta": 1, "alta": 2, "media": 3, "baixa": 4}
    df['prioridade_ord'] = df['prioridade'].map(prioridades).fillna(99).astype(int)
    return df

def distribuir_vagas(df, vagas_totais):
    """
    Distribuição simples: percorre linhas ordenadas e aloca 1 vaga por solicitação
    até esgotar vagas_totais. Retorna df (com coluna 'vaga alocada') e resumo por unidade.
    """
    df = df.copy()
    tamanho_fila = df['unidade solicitante'].value_counts().to_dict()
    df['fila unidade'] = df['unidade solicitante'].map(tamanho_fila)
    df = df.sort_values(by=['mes', 'prioridade_ord', 'fila unidade'], ascending=[True, True, False])
    
    unidades = df['unidade solicitante'].unique()
    vagas_por_unidade = {unidade: 0 for unidade in unidades}
    df['vaga alocada'] = False
    vagas = int(vagas_totais)
    
    for idx, row in df.iterrows():
        if vagas <= 0:
            break
        unidade = row['unidade solicitante']
        vagas_por_unidade[unidade] += 1
        df.at[idx, 'vaga alocada'] = True
        vagas -= 1
        
    resumo = pd.DataFrame([
        {"Unidade": unidade, "Vagas Alocadas": vagas_aloc, "Fila Total": tamanho_fila.get(unidade, 0)}
        for unidade, vagas_aloc in vagas_por_unidade.items()
    ])
    
    # Mapeia os valores True/False para Sim/Não antes de retornar o dataframe
    df['vaga alocada'] = df['vaga alocada'].map({True: 'Sim', False: 'Não'})
    
    return df, resumo

# ---------------- STREAMLIT UI ----------------
st.set_page_config(layout="wide")
st.title("Distribuição de Cotas - I GERES")

# -------- PARTE 1 (60%) --------
st.header("Distribuição Cotas - 60%")
base_calculo_60 = st.number_input("Insira o valor base para o cálculo de 60%", min_value=1, value=100, key="base_60")
vagas_60 = int(base_calculo_60 * 0.6)
st.info(f"Cotas a serem distribuídas nesta etapa: **{vagas_60}**")

uploaded_file = st.file_uploader("Carregue o CSV correspondente a distribuição de 60% das cotas", type=["csv"], key="dados_completos")

if uploaded_file is not None:
    df_parte1_base = pd.read_csv(uploaded_file)
    df_parte1_base = normalizar_colunas(df_parte1_base)

    # valida colunas
    required_cols_1 = {'unidade solicitante', 'data da solicitacao', 'prioridade'}
    if not required_cols_1.issubset(set(df_parte1_base.columns)):
        st.error("O arquivo não contém as colunas esperadas: 'Unidade solicitante', 'Data da solicitacao', 'Prioridade'.")
    else:
        # filtrar unidades permitidas
        df_parte1_base['unidade_norm'] = df_parte1_base['unidade solicitante'].apply(normalize_text)
        df_parte1_filtrado = df_parte1_base[df_parte1_base['unidade_norm'].isin(unidades_permitidas_norm)].copy()

        # organizar e distribuir (60%)
        df_parte1_organizado = organizar_dados_original(df_parte1_filtrado)
        df_parte1_result, resumo_parte1 = distribuir_vagas(df_parte1_organizado, vagas_60)

        st.subheader("Resumo vagas por Unidade Solicitante")
        st.dataframe(resumo_parte1.sort_values(by="Vagas Alocadas", ascending=False))

        st.subheader("Vagas alocadas por Solicitação")
        st.dataframe(df_parte1_result.head(200))

        # downloads Parte 1
        csv_resumo1 = resumo_parte1.to_csv(index=False).encode('utf-8')
        csv_dados1 = df_parte1_result.to_csv(index=False).encode('utf-8')

        st.download_button("Baixar Resumo 60%", data=csv_resumo1, file_name="resumo_vagas_60.csv", mime="text/csv")
        st.download_button("Baixar Dados com Vagas 60%", data=csv_dados1, file_name="dados_vagas_60.csv", mime="text/csv")

# -------- PARTE 2 (40%) --------
st.markdown("---")
st.header("Distribuição Cotas - 40%")
base_calculo_40 = st.number_input("Insira o valor base para o cálculo de 40%", min_value=1, value=100, key="base_40")

# Calcula o valor padrão de 40%
vagas_40 = int(base_calculo_40 * 0.4)

# Lógica inteligente: se as bases forem as mesmas, ajusta para garantir soma exata
if base_calculo_60 == base_calculo_40:
    vagas_40 = base_calculo_40 - vagas_60

# Exibe o número final de vagas para o usuário, sem a explicação do cálculo
st.info(f"Cotas a serem distribuídas nesta etapa: **{vagas_40}**")

uploaded_file_fila = st.file_uploader("Carregue o CSV correspondente a distribuição de 40% das cotas", type=["csv"], key="arquivo_fila")

if uploaded_file_fila is not None:
    df_fila = pd.read_csv(uploaded_file_fila)
    df_fila = normalizar_colunas(df_fila)

    # converter fila para numérico e preservar original
    if 'fila' not in df_fila.columns or 'unidade solicitante' not in df_fila.columns:
        st.error("O arquivo deve conter as colunas: 'Unidade solicitante' e 'Fila'.")
    else:
        df_fila = df_fila.copy()
        df_fila['fila'] = pd.to_numeric(df_fila['fila'], errors='coerce').fillna(0).astype(int)
        df_fila['unidade_original'] = df_fila['unidade solicitante']

        # 1) FILTRAR UNIDADES DE FORMA INDEPENDENTE
        # Este bloco agora usa apenas a lista 'unidades_permitidas_norm' e não depende da Parte 1.
        df_fila['unidade_norm'] = df_fila['unidade solicitante'].apply(normalize_text)
        antes = df_fila.shape[0]
        df_fila = df_fila[df_fila['unidade_norm'].isin(unidades_permitidas_norm)].copy()
        depois = df_fila.shape[0]
        st.write(f"Filtrado arquivo de fila por lista de unidades permitidas: {antes} -> {depois} linhas.")

        # 2) APLICAR AGRUPAMENTO
        df_fila['agrupamento'] = df_fila['unidade_norm'].map(mapa_agrupamento_norm)
        df_fila['agrupamento'] = df_fila['agrupamento'].fillna("SEM AGRUPAMENTO")

        # 3) Distribuir 40% entre agrupamentos
        df_grouped = df_fila.groupby('agrupamento', as_index=False)['fila'].sum().rename(columns={'fila': 'fila_total'})

        if df_grouped['fila_total'].sum() == 0:
            st.error("Soma das filas é 0 — não é possível distribuir as cotas (verifique a coluna 'Fila').")
        else:
            alloc_group = proportional_allocation(df_grouped['fila_total'].tolist(), int(vagas_40))
            df_grouped['vagas alocadas'] = alloc_group

            st.subheader("Resultado - Vagas por Agrupamento")
            st.dataframe(df_grouped.sort_values(by="vagas alocadas", ascending=False))

            # 4) Redistribuição dentro de cada agrupamento
            detalhes = []
            for _, row in df_grouped.iterrows():
                agrup = row['agrupamento']
                vagas_para_agrup = int(row['vagas alocadas'])
                subset = df_fila[df_fila['agrupamento'] == agrup].copy()
                fila_por_unidade = subset.groupby('unidade_original', as_index=False)['fila'].sum().rename(columns={'fila': 'fila_unidade'})
                if vagas_para_agrup <= 0:
                    fila_por_unidade['vagas_alocadas'] = 0
                else:
                    allocs = proportional_allocation(fila_por_unidade['fila_unidade'].tolist(), vagas_para_agrup)
                    fila_por_unidade['vagas_alocadas'] = allocs
                fila_por_unidade['agrupamento'] = agrup
                detalhes.append(fila_por_unidade[['agrupamento', 'unidade_original', 'fila_unidade', 'vagas_alocadas']])

            if len(detalhes) > 0:
                df_detalhado = pd.concat(detalhes, ignore_index=True)
                df_detalhado = df_detalhado.rename(columns={
                    'unidade_original': 'Unidade Solicitante',
                    'fila_unidade': 'Fila',
                    'vagas_alocadas': 'Vagas Alocadas'
                })
            else:
                df_detalhado = pd.DataFrame(columns=['agrupamento', 'Unidade Solicitante', 'Fila', 'Vagas Alocadas'])

            st.subheader("Distribuição por unidade solicitante")
            st.dataframe(df_detalhado.sort_values(by=["agrupamento", "Vagas Alocadas"], ascending=[True, False]))

            # 5) Consolidado
            df_consolidado = df_detalhado.groupby("Unidade Solicitante", as_index=False)[["Vagas Alocadas", "Fila"]].sum()
            st.subheader("Consolidado 40% das Cotas por unidade solicitante")
            st.dataframe(df_consolidado.sort_values(by="Vagas Alocadas", ascending=False))

            # 6) Downloads Parte 2
            csv_grouped = df_grouped.to_csv(index=False).encode('utf-8')
            csv_detalhado = df_detalhado.to_csv(index=False).encode('utf-8')
            csv_consolidado = df_consolidado.to_csv(index=False).encode('utf-8')

            st.download_button("Baixar Resumo por Agrupamento 40%", csv_grouped, "resumo_agrupamento_40.csv", "text/csv")
            st.download_button("Baixar Distribuição por Unidade 40%", csv_detalhado, "distribuicao_unidade_40.csv", "text/csv")
            st.download_button("Baixar Consolidado 40%", csv_consolidado, "consolidado_40.csv", "text/csv")