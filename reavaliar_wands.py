from pathlib import Path
import numpy as np
import pandas as pd

from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "Projeto WANDS" / "dataset"
K = 10
RANDOM_STATE = 42

print("Pasta de dados:", DATASET_DIR)

# 1. Verificar e carregar os arquivos
arquivos = [
    DATASET_DIR / "product.csv",
    DATASET_DIR / "query.csv",
    DATASET_DIR / "label.csv",
    DATASET_DIR / "modelo_node2vec_link_prediction.model",
    ]
for arquivo in arquivos:
    if not arquivo.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {arquivo}")

print("\n===== 1. CARREGAMENTO =====")
products = pd.read_csv(DATASET_DIR / "product.csv", sep="\t")
queries = pd.read_csv(DATASET_DIR / "query.csv", sep="\t")
labels = pd.read_csv(DATASET_DIR / "label.csv", sep="\t")

products["product_id"] = products["product_id"].astype(int)
queries["query_id"] = queries["query_id"].astype(int)
labels["query_id"] = labels["query_id"].astype(int)
labels["product_id"] = labels["product_id"].astype(int)

for col in ["product_name", "product_description", "product_features"]:
    products[col] = products[col].fillna("").astype(str)

products["texto_modelo"] = (
        products["product_name"] + " " +
        products["product_description"] + " " +
        products["product_features"]
).str.strip()

print("Produtos:", len(products))
print("Consultas:", len(queries))
print("Rótulos:", len(labels))

# 2. Recriar exatamente a divisão treino/teste do script original.
# A divisão é necessária para manter a mesma avaliação, mas não há novo treino.
print("\n===== 2. RECRIANDO A DIVISÃO TREINO/TESTE =====")
labels_validos = labels[
    labels["label"].isin(["Exact", "Partial", "Irrelevant"])
].copy()

train_labels = []
test_labels = []

for query_id, grupo in labels_validos.groupby("query_id"):
    if len(grupo) < 5:
        train_labels.append(grupo)
        continue

    treino_q = grupo.sample(frac=0.8, random_state=RANDOM_STATE)
    teste_q = grupo.drop(treino_q.index)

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
    if test_labels else pd.DataFrame(columns=labels_validos.columns)
)

print("Rótulos de treino:", len(train_labels))
print("Rótulos de teste:", len(test_labels))
print("Consultas no teste:", test_labels["query_id"].nunique())

# 3. Carregar Node2Vec já treinado
print("\n===== 3. CARREGANDO NODE2VEC EXISTENTE =====")
modelo = Word2Vec.load(
    str(DATASET_DIR / "modelo_node2vec_link_prediction.model")
)
print("Dimensões:", modelo.wv.vector_size)
print("Nós/vetores no modelo:", len(modelo.wv))

# 4. Recriar TF-IDF para calcular o baseline textual.
# É a mesma configuração usada no experimento original.
print("\n===== 4. PREPARANDO TF-IDF =====")
vetorizador = TfidfVectorizer(
    stop_words="english",
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2
)
matriz_tfidf = vetorizador.fit_transform(products["texto_modelo"])

posicao_produto = {
    int(pid): i for i, pid in enumerate(products["product_id"])
}
mapa_consultas = (
    queries.set_index("query_id")["query"].fillna("").astype(str).to_dict()
)
posicao_consulta = {
    int(qid): i for i, qid in enumerate(queries["query_id"])
}
matriz_consultas_tfidf = vetorizador.transform([
    mapa_consultas.get(int(qid), "")
    for qid in queries["query_id"]
])

# Vetores Node2Vec dos produtos na mesma ordem do DataFrame.
embeddings_produtos = np.vstack([
    modelo.wv[str(int(pid))]
    for pid in products["product_id"]
])

# 5. Métricas corretas
def calcular_ndcg(relevancias_rankeadas, relevancias_todas, k=10):
    """NDCG com ganhos graduados; IDCG usa TODOS os candidatos avaliados."""
    top = np.asarray(relevancias_rankeadas, dtype=float)[:k]
    ganhos = (2 ** top) - 1
    descontos = np.log2(np.arange(2, len(top) + 2))
    dcg = float(np.sum(ganhos / descontos))

    ideais = np.sort(
        np.asarray(relevancias_todas, dtype=float)
    )[::-1][:k]
    ganhos_ideais = (2 ** ideais) - 1
    descontos_ideais = np.log2(np.arange(2, len(ideais) + 2))
    idcg = float(np.sum(ganhos_ideais / descontos_ideais))

    return dcg / idcg if idcg > 0 else 0.0


def avaliar(grupo, coluna_score, k=10):
    ordenado = grupo.sort_values(coluna_score, ascending=False)
    relevancias_rankeadas = ordenado["relevancia"].to_numpy(dtype=float)
    relevancias_todas = grupo["relevancia"].to_numpy(dtype=float)

    top = relevancias_rankeadas[:k]
    quantidade_top = min(k, len(ordenado))
    relevantes_top = int(np.sum(top > 0))
    total_relevantes = int(np.sum(relevancias_todas > 0))

    precisao = relevantes_top / quantidade_top if quantidade_top else 0.0
    recall = relevantes_top / total_relevantes if total_relevantes else 0.0
    ndcg = calcular_ndcg(relevancias_rankeadas, relevancias_todas, k)

    y_true = (grupo["relevancia"].to_numpy() > 0).astype(int)
    y_score = grupo[coluna_score].to_numpy()
    auc = (
        roc_auc_score(y_true, y_score)
        if len(np.unique(y_true)) == 2 else np.nan
    )
    return precisao, recall, ndcg, auc


# 6. Recalcular ranking por consulta
print("\n===== 5. REAVALIAÇÃO =====")
resultados = []

for query_id, grupo_original in test_labels.groupby("query_id"):
    query_id = int(query_id)
    q_node = f"query_{query_id}"

    if query_id not in posicao_consulta or q_node not in modelo.wv:
        continue

    grupo = grupo_original.copy()
    grupo["relevancia"] = grupo["label"].map({
        "Exact": 2, "Partial": 1, "Irrelevant": 0
    }).astype(float)

    grupo = grupo[grupo["product_id"].isin(posicao_produto)].copy()
    if grupo.empty:
        continue

    indices = np.array([
        posicao_produto[int(pid)] for pid in grupo["product_id"]
    ], dtype=int)

    # Node2Vec: similaridade cosseno entre o nó da consulta e produtos julgados.
    vetor_q_node = modelo.wv[q_node].reshape(1, -1)
    grupo["score_node2vec"] = cosine_similarity(
        vetor_q_node, embeddings_produtos[indices]
    ).ravel()

    # TF-IDF: similaridade cosseno consulta-produto.
    indice_q = posicao_consulta[query_id]
    vetor_q_tfidf = matriz_consultas_tfidf[indice_q]
    grupo["score_tfidf"] = (
            matriz_tfidf[indices] @ vetor_q_tfidf.T
    ).toarray().ravel()

    # Híbrido: Reciprocal Rank Fusion.
    rank_node = grupo["score_node2vec"].rank(
        method="first", ascending=False
    )
    rank_texto = grupo["score_tfidf"].rank(
        method="first", ascending=False
    )
    grupo["score_hibrido"] = (
            1.0 / (60 + rank_node) + 1.0 / (60 + rank_texto)
    )

    registro = {"query_id": query_id}
    for metodo, coluna in [
        ("tfidf", "score_tfidf"),
        ("node2vec", "score_node2vec"),
        ("hibrido", "score_hibrido"),
    ]:
        p, r, n, a = avaliar(grupo, coluna, K)
        registro[f"precision@{K}_{metodo}"] = p
        registro[f"recall@{K}_{metodo}"] = r
        registro[f"ndcg@{K}_{metodo}"] = n
        registro[f"auc_{metodo}"] = a

    resultados.append(registro)

df_resultados = pd.DataFrame(resultados)
if df_resultados.empty:
    raise RuntimeError(
        "Nenhuma consulta foi avaliada. Confira os nós query_<id> no modelo."
    )

# Substituir os CSVs anteriores pelos valores recalculados corretamente.
arquivo_detalhado = DATASET_DIR / "resultados_link_prediction_por_consulta.csv"
df_resultados.to_csv(arquivo_detalhado, index=False)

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
arquivo_resumo = DATASET_DIR / "comparacao_modelos.csv"
df_resumo.to_csv(arquivo_resumo, index=False)

print("\n===== RESULTADOS CORRIGIDOS =====")
print(df_resumo.to_string(index=False))
print("\nConsultas efetivamente avaliadas:", len(df_resultados))
print("CSV detalhado atualizado:", arquivo_detalhado)
print("CSV de comparação atualizado:", arquivo_resumo)

print("\n===== FINALIZADO =====")
print("O Node2Vec NÃO foi treinado novamente.")
print("O NDCG foi recalculado usando todos os candidatos de teste como referência ideal.")
print("A avaliação continua restrita aos produtos julgados no conjunto WANDS.")
