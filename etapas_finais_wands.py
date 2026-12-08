

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from node2vec import Node2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import roc_auc_score
from sklearn.manifold import TSNE


# 0. CAMINHOS E CONFIGURAÇÕES

ROOT = Path(__file__).resolve().parent

# O projeto anterior usou "Projeto WANDS/dataset".
# Se seus CSVs estiverem diretamente em "dataset", troque para:
# DATASET_DIR = ROOT / "dataset"
DATASET_DIR = ROOT / "Projeto WANDS" / "dataset"

# O grafo criado anteriormente foi salvo em Projeto WANDS/dataset.
# Se estiver em outra pasta, ajuste esta linha.
GRAPH_PATH = DATASET_DIR / "grafo_produtos.graphml"

RANDOM_STATE = 42
K = 10

print("Pasta de dados:", DATASET_DIR)

required_files = [
    DATASET_DIR / "product.csv",
    DATASET_DIR / "query.csv",
    DATASET_DIR / "label.csv",
    GRAPH_PATH,
    ]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {file_path}\n"
            "Confira DATASET_DIR no início do arquivo."
        )



# 1. CARREGAR OS DADOS


print("\n===== 1. CARREGAMENTO DOS DADOS =====")

products = pd.read_csv(DATASET_DIR / "product.csv", sep="\t")
queries = pd.read_csv(DATASET_DIR / "query.csv", sep="\t")
labels = pd.read_csv(DATASET_DIR / "label.csv", sep="\t")

products["product_id"] = products["product_id"].astype(int)
queries["query_id"] = queries["query_id"].astype(int)
labels["query_id"] = labels["query_id"].astype(int)
labels["product_id"] = labels["product_id"].astype(int)

# Texto para a representação textual.
# Não incluímos product_class no texto da consulta/produto para evitar
# usar diretamente a categoria como pista textual do próprio rótulo.
colunas_texto = [
    "product_name",
    "product_description",
    "product_features",
]

for coluna in colunas_texto:
    products[coluna] = products[coluna].fillna("").astype(str)

products["texto_modelo"] = (
        products["product_name"] + " " +
        products["product_description"] + " " +
        products["product_features"]
).str.strip()

print("Produtos:", len(products))
print("Consultas:", len(queries))
print("Rótulos:", len(labels))



# 2. REPRESENTAÇÃO TEXTUAL DOS PRODUTOS


print("\n===== 2. EMBEDDINGS TEXTUAIS TF-IDF + SVD =====")

vetorizador = TfidfVectorizer(
    stop_words="english",
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2
)

matriz_tfidf = vetorizador.fit_transform(products["texto_modelo"])

# SVD transforma a matriz TF-IDF esparsa em vetores densos de 128 dimensões.
# É uma alternativa mais leve ao Sentence-BERT para este experimento.
svd = TruncatedSVD(n_components=128, random_state=RANDOM_STATE)
matriz_texto = svd.fit_transform(matriz_tfidf)

print("Matriz TF-IDF:", matriz_tfidf.shape)
print("Embeddings textuais:", matriz_texto.shape)
print("Variância explicada pelo SVD:", round(svd.explained_variance_ratio_.sum(), 4))

# Salvar os vetores textuais para reutilização.
np.save(DATASET_DIR / "embeddings_texto_svd.npy", matriz_texto)

# Índice para localizar rapidamente cada product_id na matriz.
posicao_produto = {
    int(product_id): i
    for i, product_id in enumerate(products["product_id"])
}



# 3. PREPARAR A DIVISÃO TREINO/TESTE DOS RÓTULOS


print("\n===== 3. DIVISÃO TREINO/TESTE =====")

labels_validos = labels[
    labels["label"].isin(["Exact", "Partial", "Irrelevant"])
].copy()

# Dividir os julgamentos antes de inserir arestas consulta-produto.
# Assim, os rótulos do teste não entram no grafo usado para treinar Node2Vec.
train_labels = []
test_labels = []

for query_id, grupo in labels_validos.groupby("query_id"):
    # Em cada consulta, reservar 20% dos julgamentos para teste.
    # Consultas com poucos exemplos permanecem no treino e não entram na avaliação.
    if len(grupo) < 5:
        train_labels.append(grupo)
        continue

    treino_q = grupo.sample(
        frac=0.8,
        random_state=RANDOM_STATE
    )

    teste_q = grupo.drop(treino_q.index)

    # Só avaliamos consulta se o teste tiver positivos e negativos.
    classes_teste = set(teste_q["label"])
    tem_positivo = bool(classes_teste.intersection({"Exact", "Partial"}))
    tem_negativo = "Irrelevant" in classes_teste

    if tem_positivo and tem_negativo:
        train_labels.append(treino_q)
        test_labels.append(teste_q)
    else:
        train_labels.append(grupo)

train_labels = pd.concat(train_labels, ignore_index=True)
test_labels = (
    pd.concat(test_labels, ignore_index=True)
    if test_labels
    else pd.DataFrame(columns=labels_validos.columns)
)

print("Rótulos de treino:", len(train_labels))
print("Rótulos de teste:", len(test_labels))
print("Consultas com dados de teste:", test_labels["query_id"].nunique())

if test_labels.empty:
    raise ValueError("A divisão não produziu dados de teste. Verifique os rótulos.")



# 4. CONSTRUIR GRAFO HETEROGÊNEO PARA LINK PREDICTION


print("\n===== 4. GRAFO COM PRODUTOS E CONSULTAS =====")

# Reutiliza o grafo produto-produto já construído.
grafo_produtos = nx.read_graphml(GRAPH_PATH)

# Garante que IDs dos produtos sejam strings, como no GraphML.
grafo = nx.Graph()
grafo.add_nodes_from(grafo_produtos.nodes(data=True))
grafo.add_edges_from(grafo_produtos.edges(data=True))

# Adicionar nós de consulta e somente arestas positivas de TREINO.
# Exact recebe peso 2; Partial recebe peso 1.
for linha in train_labels.itertuples(index=False):
    if linha.label not in ("Exact", "Partial"):
        continue

    q_node = f"query_{int(linha.query_id)}"
    p_node = str(int(linha.product_id))

    if p_node not in grafo:
        continue

    texto_consulta = queries.loc[
        queries["query_id"] == int(linha.query_id), "query"
    ]

    texto_consulta = (
        str(texto_consulta.iloc[0])
        if not texto_consulta.empty else ""
    )

    grafo.add_node(
        q_node,
        tipo="consulta",
        texto=texto_consulta
    )

    peso = 2.0 if linha.label == "Exact" else 1.0
    grafo.add_edge(
        q_node,
        p_node,
        weight=peso,
        tipo="consulta-produto"
    )

print("Nós no grafo heterogêneo:", grafo.number_of_nodes())
print("Arestas no grafo heterogêneo:", grafo.number_of_edges())
print("Consultas conectadas:", sum(
    1 for node in grafo.nodes if str(node).startswith("query_")
))

# Guardar a estrutura para documentação e inspeção.
nx.write_graphml(
    grafo,
    DATASET_DIR / "grafo_heterogeneo_treino.graphml"
)



# 5. TREINAR NODE2VEC NO GRAFO DE TREINO


print("\n===== 5. TREINAMENTO NODE2VEC =====")

node2vec = Node2Vec(
    grafo,
    dimensions=64,
    walk_length=20,
    num_walks=10,
    workers=4,
    weight_key="weight",
    seed=RANDOM_STATE
)

modelo_node2vec = node2vec.fit(
    window=10,
    min_count=1,
    batch_words=4,
    seed=RANDOM_STATE
)

modelo_node2vec.save(
    str(DATASET_DIR / "modelo_node2vec_link_prediction.model")
)

# Vetores dos produtos, na ordem de products.
embeddings_produtos = np.vstack([
    modelo_node2vec.wv[str(int(pid))]
    for pid in products["product_id"]
])

print("Embeddings de produtos:", embeddings_produtos.shape)
print("Modelo salvo: modelo_node2vec_link_prediction.model")



# 6. PREPARAR VETORES DAS CONSULTAS


print("\n===== 6. VETORES DAS CONSULTAS =====")

mapa_consultas = (
    queries.set_index("query_id")["query"].fillna("").astype(str).to_dict()
)

# Para baseline textual e SVD.
matriz_consultas_tfidf = vetorizador.transform([
    mapa_consultas.get(int(qid), "")
    for qid in queries["query_id"]
])

matriz_consultas_svd = svd.transform(matriz_consultas_tfidf)

posicao_consulta = {
    int(query_id): i
    for i, query_id in enumerate(queries["query_id"])
}


# 7. AVALIAR LINK PREDICTION

print("\n===== 7. AVALIAÇÃO DE LINK PREDICTION =====")

def calcular_ndcg(relevancias, k=10):
    relevancias = np.asarray(relevancias, dtype=float)[:k]

    ganhos = (2 ** relevancias) - 1
    descontos = np.log2(np.arange(2, len(ganhos) + 2))
    dcg = np.sum(ganhos / descontos)

    ideais = np.sort(np.asarray(relevancias, dtype=float))[::-1]
    ganhos_ideais = (2 ** ideais[:k]) - 1
    descontos_ideais = np.log2(np.arange(2, len(ganhos_ideais) + 2))
    idcg = np.sum(ganhos_ideais / descontos_ideais)

    return float(dcg / idcg) if idcg > 0 else 0.0


def avaliar_ranking(grupo, coluna_pontuacao, k=10):
    ordenado = grupo.sort_values(coluna_pontuacao, ascending=False)

    relevancias = ordenado["relevancia"].to_numpy()
    top = relevancias[:k]

    quantidade_top = min(k, len(ordenado))
    relevantes_top = int(np.sum(top > 0))
    total_relevantes = int(np.sum(relevancias > 0))

    precisao = relevantes_top / quantidade_top if quantidade_top else 0.0
    recall = relevantes_top / total_relevantes if total_relevantes else 0.0
    ndcg = calcular_ndcg(relevancias, k)

    y_true = (grupo["relevancia"].to_numpy() > 0).astype(int)
    y_score = grupo[coluna_pontuacao].to_numpy()

    auc = (
        roc_auc_score(y_true, y_score)
        if len(np.unique(y_true)) == 2
        else np.nan
    )

    return precisao, recall, ndcg, auc


resultados_por_consulta = []

for query_id, grupo_original in test_labels.groupby("query_id"):

    query_id = int(query_id)

    if query_id not in posicao_consulta:
        continue

    grupo = grupo_original.copy()

    grupo["relevancia"] = grupo["label"].map({
        "Exact": 2,
        "Partial": 1,
        "Irrelevant": 0
    }).astype(float)

    # Remover IDs sem vetor.
    grupo = grupo[
        grupo["product_id"].isin(posicao_produto)
    ].copy()

    q_node = f"query_{query_id}"

    # Consultas sem embedding treinado não podem ser avaliadas pelo Node2Vec.
    if q_node not in modelo_node2vec.wv:
        continue

    # Pontuação Node2Vec: similaridade entre embedding da consulta e produto.
    vetor_q_node = modelo_node2vec.wv[q_node]

    posicoes = [
        posicao_produto[int(pid)]
        for pid in grupo["product_id"]
    ]

    vetores_candidatos_node = embeddings_produtos[posicoes]

    grupo["score_node2vec"] = cosine_similarity(
        vetor_q_node.reshape(1, -1),
        vetores_candidatos_node
    ).ravel()

    # Baseline TF-IDF.
    indice_q = posicao_consulta[query_id]
    vetor_q_tfidf = matriz_consultas_tfidf[indice_q]

    grupo["score_tfidf"] = [
        float(
            (
                    vetor_q_tfidf @ matriz_tfidf[
                posicao_produto[int(pid)]
            ].T
            ).toarray()[0, 0]
        )
        for pid in grupo["product_id"]
    ]

    # Representação textual densa SVD, usada como atributo textual.
    vetor_q_svd = matriz_consultas_svd[indice_q]
    vetores_texto_candidatos = matriz_texto[posicoes]

    grupo["score_texto_svd"] = cosine_similarity(
        vetor_q_svd.reshape(1, -1),
        vetores_texto_candidatos
    ).ravel()

    # Fusão por Reciprocal Rank Fusion (RRF), evitando somar escalas diferentes.
    ranking_node = (
        grupo["score_node2vec"].rank(method="first", ascending=False)
    )
    ranking_texto = (
        grupo["score_tfidf"].rank(method="first", ascending=False)
    )

    grupo["score_hibrido"] = (
            1.0 / (60 + ranking_node) +
            1.0 / (60 + ranking_texto)
    )

    registro = {"query_id": query_id}

    for metodo, coluna in [
        ("tfidf", "score_tfidf"),
        ("node2vec", "score_node2vec"),
        ("hibrido", "score_hibrido"),
    ]:
        precisao, recall, ndcg, auc = avaliar_ranking(
            grupo, coluna, K
        )

        registro[f"precision@{K}_{metodo}"] = precisao
        registro[f"recall@{K}_{metodo}"] = recall
        registro[f"ndcg@{K}_{metodo}"] = ndcg
        registro[f"auc_{metodo}"] = auc

    resultados_por_consulta.append(registro)

df_resultados = pd.DataFrame(resultados_por_consulta)

if df_resultados.empty:
    raise ValueError(
        "Nenhuma consulta pôde ser avaliada. Verifique os nós de consulta "
        "e os IDs dos produtos no grafo."
    )

df_resultados.to_csv(
    DATASET_DIR / "resultados_link_prediction_por_consulta.csv",
    index=False
)

# Resumo das médias.
resumo = []

for metodo in ["tfidf", "node2vec", "hibrido"]:
    resumo.append({
        "metodo": metodo,
        f"precision@{K}": df_resultados[f"precision@{K}_{metodo}"].mean(),
        f"recall@{K}": df_resultados[f"recall@{K}_{metodo}"].mean(),
        f"ndcg@{K}": df_resultados[f"ndcg@{K}_{metodo}"].mean(),
        "auc": df_resultados[f"auc_{metodo}"].mean(),
        "consultas_avaliadas": len(df_resultados)
    })

df_resumo = pd.DataFrame(resumo)

df_resumo.to_csv(
    DATASET_DIR / "comparacao_modelos.csv",
    index=False
)

print("\n===== COMPARAÇÃO DOS MÉTODOS =====")
print(df_resumo.to_string(index=False))



# 8. VISUALIZAÇÃO t-SNE DOS EMBEDDINGS NODE2VEC

print("\n===== 8. VISUALIZAÇÃO t-SNE =====")

# Amostrar para tornar o t-SNE viável em tempo e memória.
quantidade_amostra = min(3000, len(products))

amostra = products.sample(
    n=quantidade_amostra,
    random_state=RANDOM_STATE
).copy()

indices_amostra = [
    posicao_produto[int(pid)]
    for pid in amostra["product_id"]
]

vetores_amostra = embeddings_produtos[indices_amostra]

# Destacar as 10 classes mais frequentes; demais entram em "Outras".
top_classes = products["product_class"].value_counts().head(10).index

amostra["classe_visual"] = amostra["product_class"].where(
    amostra["product_class"].isin(top_classes),
    "Outras"
).fillna("Sem categoria")

tsne = TSNE(
    n_components=2,
    perplexity=30,
    init="pca",
    learning_rate="auto",
    max_iter=1000,
    random_state=RANDOM_STATE
)

coordenadas = tsne.fit_transform(vetores_amostra)

amostra["tsne_1"] = coordenadas[:, 0]
amostra["tsne_2"] = coordenadas[:, 1]

plt.figure(figsize=(13, 9))

for classe in amostra["classe_visual"].unique():
    parte = amostra[amostra["classe_visual"] == classe]
    plt.scatter(
        parte["tsne_1"],
        parte["tsne_2"],
        label=str(classe),
        alpha=0.65,
        s=14
    )

plt.title("Visualização t-SNE dos embeddings Node2Vec")
plt.xlabel("Dimensão t-SNE 1")
plt.ylabel("Dimensão t-SNE 2")
plt.legend(
    title="Categoria",
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=8
)
plt.tight_layout()

plt.savefig(
    DATASET_DIR / "tsne_node2vec.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

amostra[[
    "product_id", "product_name", "product_class", "tsne_1", "tsne_2"
]].to_csv(
    DATASET_DIR / "coordenadas_tsne_node2vec.csv",
    index=False
)

print("Imagem salva: tsne_node2vec.png")
print("Coordenadas salvas: coordenadas_tsne_node2vec.csv")



# 9. RESUMO DOS ARQUIVOS GERADOS

print("\n===== PROCESSO FINALIZADO =====")
print("Arquivos gerados:")
print("- embeddings_texto_svd.npy")
print("- grafo_heterogeneo_treino.graphml")
print("- modelo_node2vec_link_prediction.model")
print("- resultados_link_prediction_por_consulta.csv")
print("- comparacao_modelos.csv")
print("- tsne_node2vec.png")
print("- coordenadas_tsne_node2vec.csv")
