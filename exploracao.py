import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import time
import numpy as np
import networkx as nx
from node2vec import Node2Vec
from sklearn.metrics.pairwise import cosine_similarity

inicio_programa = time.time()
# Carregando os arquivos do WANDS
products = pd.read_csv("dataset/product.csv", sep="\t")
queries = pd.read_csv("dataset/query.csv", sep="\t")
labels = pd.read_csv("dataset/label.csv", sep="\t")

# Verificando os dados
print("PRODUTOS:")
print(products.head())

print("\nCONSULTAS:")
print(queries.head())

print("\nRÓTULOS:")
print(labels.head())

# Verificando dimensões
print("\nDimensões dos arquivos:")
print("Produtos:", products.shape)
print("Consultas:", queries.shape)
print("Rótulos:", labels.shape)


# =====================================
# 1. TIPOS DE DADOS
# =====================================

print("\n===== TIPOS DE DADOS =====")

print("\nProdutos:")
print(products.dtypes)

print("\nConsultas:")
print(queries.dtypes)

print("\nRótulos:")
print(labels.dtypes)


# =====================================
# 2. VALORES AUSENTES
# =====================================

print("\n===== VALORES AUSENTES =====")

print("\nProdutos:")
print(products.isnull().sum())

print("\nConsultas:")
print(queries.isnull().sum())

print("\nRótulos:")
print(labels.isnull().sum())


# =====================================
# 3. DISTRIBUIÇÃO DOS RÓTULOS
# =====================================

print("\n===== DISTRIBUIÇÃO DOS RÓTULOS =====")

print(labels["label"].value_counts())

print("\nPercentual dos rótulos:")

print(
    labels["label"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# =====================================
# VERIFICACAO DAS RELACOES ENTRE ARQUIVOS
# =====================================

print("\n===== VERIFICACAO DE IDENTIFICADORES =====")

print("Produtos cadastrados:", products["product_id"].nunique())
print("Produtos nos rótulos:", labels["product_id"].nunique())

print("Consultas cadastradas:", queries["query_id"].nunique())
print("Consultas nos rótulos:", labels["query_id"].nunique())

# Produtos referenciados nos rótulos que não existem no arquivo de produtos
produtos_inexistentes = labels[
    ~labels["product_id"].isin(products["product_id"])
]

# Consultas referenciadas nos rótulos que não existem no arquivo de consultas
consultas_inexistentes = labels[
    ~labels["query_id"].isin(queries["query_id"])
]

print("\nRótulos com produtos inexistentes:", len(produtos_inexistentes))
print("Rótulos com consultas inexistentes:", len(consultas_inexistentes))


# =====================================
# DIAGNOSTICO DO ARQUIVO DE PRODUTOS
# =====================================

print("\n===== DIAGNOSTICO DOS PRODUTOS =====")

print("Quantidade de linhas:", len(products))

print("\nPrimeiros IDs:")
print(products["product_id"].head(10).tolist())

print("\nÚltimos IDs:")
print(products["product_id"].tail(10).tolist())

print("\nMenor ID:", products["product_id"].min())
print("Maior ID:", products["product_id"].max())

# Produtos presentes nos rótulos, mas ausentes no cadastro
ids_faltantes = (
    labels.loc[
        ~labels["product_id"].isin(products["product_id"]),
        "product_id"
    ]
    .drop_duplicates()
)

print("\nExemplos de IDs ausentes:")
print(ids_faltantes.head(20).tolist())

print("\nTotal de IDs ausentes:", len(ids_faltantes))

print("PRODUTOS CADASTRADOS:", products["product_id"].nunique())
print("PRODUTOS NOS RÓTULOS:", labels["product_id"].nunique())

print("CONSULTAS CADASTRADAS:", queries["query_id"].nunique())
print("CONSULTAS NOS RÓTULOS:", labels["query_id"].nunique())

produtos_inexistentes = labels[
    ~labels["product_id"].isin(products["product_id"])
]

consultas_inexistentes = labels[
    ~labels["query_id"].isin(queries["query_id"])
]

print("\nPRODUTOS INEXISTENTES:", len(produtos_inexistentes))
print("CONSULTAS INEXISTENTES:", len(consultas_inexistentes))


# ==========================================
# ANALISE DAS CATEGORIAS E TEXTOS DOS PRODUTOS
# ==========================================

print("\n===== CATEGORIAS DOS PRODUTOS =====")

print("Quantidade de categorias:")
print(products["product_class"].nunique())

print("\nCategorias mais frequentes:")
print(products["product_class"].value_counts().head(15))


print("\n===== PRODUTOS COM DESCRICOES =====")

print("Descrições vazias:")
print(products["product_description"].isna().sum())

print("\nExemplos de nomes e descrições:")

for indice, produto in products.head(5).iterrows():
    print("\nProduto:", produto["product_name"])
    print("Categoria:", produto["product_class"])
    print("Descrição:", produto["product_description"])


print("\n===== CARACTERISTICAS DOS PRODUTOS =====")

print("Exemplos de características:")

for indice, produto in products.head(5).iterrows():
    print("\nProduto:", produto["product_name"])
    print("Características:", produto["product_features"])



# ==========================================
# PREPARACAO DOS DADOS PARA O GRAFO
# ==========================================

# Substituir descricoes ausentes por texto vazio
products["product_description"] = (
    products["product_description"].fillna("")
)
inicio = time.time()
# Criar um texto reunindo as informacoes do produto
products["texto_completo"] = (
        products["product_name"].fillna("") + " " +
        products["product_class"].fillna("") + " " +
        products["product_description"] + " " +
        products["product_features"].fillna("")
)

# Remover espacos desnecessarios
products["texto_completo"] = (
    products["texto_completo"].str.strip()
)

print("\n===== PREPARACAO PARA O GRAFO =====")

print("Total de produtos:", len(products))

print(
    "Produtos com texto:",
    (products["texto_completo"].str.len() > 0).sum()
)

print("\nExemplo de texto preparado:")
print(products.loc[0, "texto_completo"][:1000])

print("Tempo da preparação dos textos:", round(time.time() - inicio, 2), "segundos")

# ==========================================
# PRIMEIRA VERSAO DO GRAFO PRODUTO-PRODUTO
# TF-IDF + SIMILARIDADE DE COSSENO
# ==========================================




# 1. Transformar os textos em vetores TF-IDF
vetorizador = TfidfVectorizer(
    stop_words="english",
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2
)
inicio = time.time()
matriz_tfidf = vetorizador.fit_transform( products["texto_completo"] )
print("Tempo da vetorização:", round(time.time() - inicio, 2), "segundos")

print("\n===== VETORIZACAO TF-IDF =====")
print("Quantidade de produtos:", matriz_tfidf.shape[0])
print("Quantidade de termos:", matriz_tfidf.shape[1])



print("\n===== AVALIACAO DA BUSCA DIRETA COM TF-IDF =====")

k = 10

# Transformar as consultas usando o mesmo vetorizador
matriz_consultas = vetorizador.transform(
    queries["query"].fillna("").astype(str)
)

# Calcular similaridade entre todas as consultas e todos os produtos
matriz_similaridade = matriz_consultas @ matriz_tfidf.T

# Relacionar cada ID de consulta à sua posição
consultas_posicao = {
    int(query_id): posicao
    for posicao, query_id in enumerate(queries["query_id"])
}

# Lista que armazenará os resultados
resultados_avaliacao = []

# Percorrer todas as consultas que possuem rótulos
for query_id, grupo in labels.groupby("query_id"):

    # Localizar a consulta
    posicao_query = consultas_posicao[int(query_id)]

    # Obter similaridades com todos os produtos
    pontuacoes = matriz_similaridade.getrow(
        posicao_query
    ).toarray().ravel()

    # Encontrar os 10 produtos mais semelhantes
    indices_top_k = np.argsort(pontuacoes)[::-1][:k]

    # Obter os IDs dos produtos encontrados
    ids_top_k = products.iloc[
        indices_top_k
    ]["product_id"].to_numpy()

    # Criar dicionário com os rótulos da consulta
    relevancia_por_produto = dict(
        zip(grupo["product_id"], grupo["label"])
    )

    # Converter os rótulos em valores numéricos
    mapa_relevancia = {
        "Exact": 2,
        "Partial": 1,
        "Irrelevant": 0
    }

    # Identificar a relevância dos 10 produtos encontrados
    relevancias_top_k = np.array([
        mapa_relevancia.get(
            relevancia_por_produto.get(int(produto_id), "Irrelevant"),
            0
        )
        for produto_id in ids_top_k
    ])

    # Precision@10
    precisao = np.sum(relevancias_top_k > 0) / k

    # Recall@10
    total_relevantes = grupo["label"].isin(
        ["Exact", "Partial"]
    ).sum()

    recall = (
        np.sum(relevancias_top_k > 0) / total_relevantes
        if total_relevantes > 0 else 0
    )

    # NDCG@10
    ganhos = (2 ** relevancias_top_k) - 1

    descontos = np.log2(
        np.arange(2, k + 2)
    )

    dcg = np.sum(ganhos / descontos)

    # Ranking ideal considerando os produtos avaliados no WANDS
    relevancias_ideais = np.sort(
        grupo["label"].map(mapa_relevancia).to_numpy()
    )[::-1][:k]

    ganhos_ideais = (2 ** relevancias_ideais) - 1

    descontos_ideais = np.log2(
        np.arange(2, len(ganhos_ideais) + 2)
    )

    idcg = np.sum(ganhos_ideais / descontos_ideais)

    ndcg = dcg / idcg if idcg > 0 else 0

    # Guardar os resultados desta consulta
    resultado = {
        "query_id": query_id,
        "precision@10": precisao,
        "recall@10": recall,
        "ndcg@10": ndcg
    }

    resultados_avaliacao.append(resultado)


# Criar tabela com os resultados
avaliacao = pd.DataFrame(resultados_avaliacao)

# Exibir resultados gerais
print("\n===== RESULTADOS GERAIS =====")

print("Consultas avaliadas:", len(avaliacao))

print(
    "Precision@10:",
    round(avaliacao["precision@10"].mean(), 4)
)

print(
    "Recall@10:",
    round(avaliacao["recall@10"].mean(), 4)
)

print(
    "NDCG@10:",
    round(avaliacao["ndcg@10"].mean(), 4)
)

# Salvar resultados
avaliacao.to_csv(
    "dataset/avaliacao_tfidf.csv",
    index=False
)

print("\nResultados salvos em dataset/avaliacao_tfidf.csv")



# 2. Encontrar os 5 produtos mais semelhantes
modelo = NearestNeighbors(
    n_neighbors=6,
    metric="cosine",
    algorithm="brute"
)

modelo.fit(matriz_tfidf)

inicio = time.time()

distancias, indices = modelo.kneighbors(matriz_tfidf)

print(
    "Tempo da busca dos vizinhos:",
    round(time.time() - inicio, 2),
    "segundos"
)

# 3. Criar as conexoes do grafo
inicio = time.time()
conexoes = []

for i in range(len(products)):

    produto_origem = products.iloc[i]

    for j in range(1, 6):

        indice_vizinho = indices[i][j]
        distancia = distancias[i][j]

        similaridade = 1 - distancia

        produto_destino = products.iloc[indice_vizinho]

        # Guardar somente conexoes com similaridade maior que 0.10
        if similaridade > 0.10:

            conexoes.append({
                "produto_origem": produto_origem["product_id"],
                "produto_destino": produto_destino["product_id"],
                "similaridade": similaridade
            })
print("Tempo da criação das conexões:", round(time.time() - inicio, 2), "segundos")
# 4. Transformar as conexoes em uma tabela
arestas = pd.DataFrame(conexoes)

print("\n===== RESULTADO DO GRAFO =====")

print("Quantidade de conexoes:", len(arestas))

print("\nPrimeiras conexoes:")
print(arestas.head(10))

# 5. Salvar as conexoes em CSV
arestas.to_csv("dataset/conexoes_produtos.csv",index=False)

# Criar um grafo não direcionado
grafo = nx.Graph()

# Adicionar todos os produtos como nós
for produto in products.itertuples(index=False):
    grafo.add_node(
        int(produto.product_id),
        nome=str(produto.product_name),
        categoria=str(produto.product_class),
        texto=str(produto.texto_completo)
    )

# Ler as conexões que já foram geradas
arestas = pd.read_csv("dataset/conexoes_produtos.csv")

# Adicionar as conexões ao grafo
for conexao in arestas.itertuples(index=False):
    origem = int(conexao.produto_origem)
    destino = int(conexao.produto_destino)
    peso = float(conexao.similaridade)

    # Se a conexão já existir, manter a maior similaridade
    if grafo.has_edge(origem, destino):
        grafo[origem][destino]["weight"] = max(
            grafo[origem][destino]["weight"],
            peso
        )
    else:
        grafo.add_edge(origem, destino, weight=peso)

# Exibir informações do grafo
print("\n===== GRAFO DE PRODUTOS =====")
print("Quantidade de nós:", grafo.number_of_nodes())
print("Quantidade de conexões:", grafo.number_of_edges())
print("Grafo direcionado:", grafo.is_directed())

# Salvar o grafo
nx.write_graphml(grafo, "dataset/grafo_produtos.graphml")

print("Grafo salvo com sucesso!")

print("\nArquivo conexoes_produtos.csv salvo!")

# Carregar as conexões já construídas
arestas = pd.read_csv("dataset/conexoes_produtos.csv")

print("Total de conexões carregadas:", len(arestas))
print(arestas.head())
# ==========================================
# VALIDACAO DAS CONEXOES DO GRAFO
# ==========================================

# Criar acesso aos produtos pelo ID
produtos_por_id = products.set_index("product_id")

print("\n===== PRODUTOS RELACIONADOS =====")

# Selecionar 15 conexoes com maior similaridade
melhores_conexoes = arestas.sort_values(
    by="similaridade",
    ascending=False
).head(15)

for _, conexao in melhores_conexoes.iterrows():

    origem = produtos_por_id.loc[
        conexao["produto_origem"]
    ]

    destino = produtos_por_id.loc[
        conexao["produto_destino"]
    ]

    print("\n--------------------------------")

    print("PRODUTO ORIGINAL:")
    print(origem["product_name"])
    print("Categoria:", origem["product_class"])

    print("\nPRODUTO RELACIONADO:")
    print(destino["product_name"])
    print("Categoria:", destino["product_class"])

    print(
        "\nSimilaridade:",
        round(conexao["similaridade"], 4)
    )


# ==========================================
# DISTRIBUICAO DAS SIMILARIDADES
# ==========================================

print("\n===== DISTRIBUICAO DAS SIMILARIDADES =====")

print(arestas["similaridade"].describe())

print("\nMenor similaridade:", arestas["similaridade"].min())
print("Maior similaridade:", arestas["similaridade"].max())
print("Similaridade media:", arestas["similaridade"].mean())

#alteração teste


# ==========================================
# ANALISE DE PRODUTOS COM SIMILARIDADE MEDIA
# ==========================================

print("\n===== PRODUTOS COM SIMILARIDADE INTERMEDIARIA =====")

# Seleciona conexoes com similaridade entre 0.30 e 0.60
conexoes_intermediarias = arestas[
    (arestas["similaridade"] >= 0.30) &
    (arestas["similaridade"] <= 0.60)
    ]

# Ordena pela similaridade, da maior para a menor
conexoes_intermediarias = conexoes_intermediarias.sort_values(
    by="similaridade",
    ascending=False
)

# Exibe os primeiros 20 resultados
produtos_por_id = products.set_index("product_id")

for _, conexao in conexoes_intermediarias.head(20).iterrows():

    origem = produtos_por_id.loc[conexao["produto_origem"]]
    destino = produtos_por_id.loc[conexao["produto_destino"]]

    print("\n--------------------------------")
    print("PRODUTO ORIGINAL:")
    print(origem["product_name"])
    print("Categoria:", origem["product_class"])

    print("\nPRODUTO RELACIONADO:")
    print(destino["product_name"])
    print("Categoria:", destino["product_class"])

    print("\nSimilaridade:", round(conexao["similaridade"], 4))

print("\n===== RESUMO =====")
print("Total de conexoes intermediarias:",
      len(conexoes_intermediarias))
#fim alteração teste


# ==========================================
# ANALISE DE PRODUTOS DE CATEGORIAS DIFERENTES
# ==========================================

print("\n===== PRODUTOS DE CATEGORIAS DIFERENTES =====")

# Recupera os dados dos produtos
produtos_por_id = products.set_index("product_id")

# Cria uma cópia das conexoes
analise = arestas.copy()

# Adiciona as categorias dos produtos
analise["categoria_origem"] = analise["produto_origem"].map(
    produtos_por_id["product_class"]
)

analise["categoria_destino"] = analise["produto_destino"].map(
    produtos_por_id["product_class"]
)

# Remove conexoes sem categoria identificada
analise = analise.dropna(
    subset=["categoria_origem", "categoria_destino"]
)

# Mantem somente produtos de categorias diferentes
categorias_diferentes = analise[
    analise["categoria_origem"] != analise["categoria_destino"]
    ].copy()

# Mantem a faixa de similaridade intermediaria
categorias_diferentes = categorias_diferentes[
    (categorias_diferentes["similaridade"] >= 0.30) &
    (categorias_diferentes["similaridade"] <= 0.60)
    ].copy()

# Evita mostrar a mesma conexao nos dois sentidos
categorias_diferentes["id_menor"] = categorias_diferentes[
    ["produto_origem", "produto_destino"]
].min(axis=1)

categorias_diferentes["id_maior"] = categorias_diferentes[
    ["produto_origem", "produto_destino"]
].max(axis=1)

categorias_diferentes = categorias_diferentes.drop_duplicates(
    subset=["id_menor", "id_maior"]
)

# Ordena pela similaridade
categorias_diferentes = categorias_diferentes.sort_values(
    by="similaridade",
    ascending=False
)

# Exibe os 20 primeiros resultados
for _, conexao in categorias_diferentes.head(20).iterrows():

    origem = produtos_por_id.loc[conexao["produto_origem"]]
    destino = produtos_por_id.loc[conexao["produto_destino"]]

    print("\n--------------------------------")
    print("PRODUTO ORIGINAL:")
    print(origem["product_name"])
    print("Categoria:", origem["product_class"])

    print("\nPRODUTO RELACIONADO:")
    print(destino["product_name"])
    print("Categoria:", destino["product_class"])

    print("\nSimilaridade:", round(conexao["similaridade"], 4))

print("\n===== RESUMO =====")
print("Conexoes entre categorias diferentes:",
      len(categorias_diferentes))
print("\n===== TEMPO TOTAL DE EXECUÇÃO =====")
print("Tempo total:", round(time.time() - inicio_programa, 2), "segundos")

print("\n===== EXEMPLO DE NÓ =====")

no_exemplo = list(grafo.nodes)[0]

print("ID:", no_exemplo)
print("Nome:", grafo.nodes[no_exemplo]["nome"])
print("Categoria:", grafo.nodes[no_exemplo]["categoria"])
print("Texto:", grafo.nodes[no_exemplo]["texto"][:300])

print("\n===== EXEMPLO DE CONEXÃO =====")

for origem, destino, dados in list(grafo.edges(data=True))[:5]:
    print(
        origem,
        "->",
        destino,
        "| Similaridade:",
        dados["weight"]
    )

# ==========================================
# ETAPA 3 - TREINAMENTO DO NODE2VEC
# ==========================================



print("\n===== TREINAMENTO NODE2VEC =====")

# 1. Carregar o grafo já construído
grafo = nx.read_graphml("dataset/grafo_produtos.graphml")

print("Nós carregados:", grafo.number_of_nodes())
print("Conexões carregadas:", grafo.number_of_edges())

# 2. Configurar o Node2Vec
node2vec = Node2Vec(
    grafo,
    dimensions=64,
    walk_length=20,
    num_walks=10,
    workers=4,
    weight_key="weight",
    seed=42
)

# 3. Treinar o modelo
modelo = node2vec.fit(
    window=10,
    min_count=1,
    batch_words=4,
    seed=42
)

print("\nTreinamento concluído!")

# 4. Extrair os embeddings dos produtos
ids_produtos = sorted(grafo.nodes, key=int)

embeddings = []

for produto_id in ids_produtos:
    vetor = modelo.wv[produto_id]

    embeddings.append({
        "product_id": int(produto_id),
        **{
            f"dim_{i+1}": float(valor)
            for i, valor in enumerate(vetor)
        }
    })

# 5. Transformar os embeddings em DataFrame
df_embeddings = pd.DataFrame(embeddings)

# 6. Salvar os resultados
df_embeddings.to_csv(
    "dataset/embeddings_node2vec.csv",
    index=False
)

# Salvar também o modelo treinado
modelo.save("dataset/modelo_node2vec.model")

# 7. Exibir informações
print("\n===== RESULTADOS NODE2VEC =====")
print("Produtos representados:", len(df_embeddings))
print("Dimensões por produto:", len(modelo.wv[ids_produtos[0]]))
print("Formato da tabela:", df_embeddings.shape)

print("\nExemplo de embedding:")
print(df_embeddings.head(1))

print("\nArquivos salvos:")
print("dataset/embeddings_node2vec.csv")
print("dataset/modelo_node2vec.model")


# ==========================================
# ETAPA 4 - AVALIACAO NODE2VEC
# ==========================================



print("\n===== AVALIACAO NODE2VEC =====")

# 1. Carregar consultas, rotulos e embeddings
queries = pd.read_csv("dataset/query.csv", sep="\t")
labels = pd.read_csv("dataset/label.csv", sep="\t")

df_embeddings = pd.read_csv(
    "dataset/embeddings_node2vec.csv"
)

# 2. Organizar os embeddings na mesma ordem dos produtos
embeddings_ordenados = (
    df_embeddings
    .set_index("product_id")
    .reindex(products["product_id"])
)

matriz_embeddings = embeddings_ordenados.to_numpy(dtype=float)

print("Formato dos embeddings:", matriz_embeddings.shape)

# 3. Converter as consultas para TF-IDF
matriz_consultas = vetorizador.transform(
    queries["query"].fillna("").astype(str)
)

# 4. Definir os parâmetros
k = 10
quantidade_sementes = 10

resultados_avaliacao = []

# 5. Avaliar cada consulta
for indice, consulta in queries.iterrows():

    query_id = consulta["query_id"]

    # Encontrar os 10 produtos iniciais pelo TF-IDF
    similaridades_textuais = (
            matriz_consultas[indice] @ matriz_tfidf.T
    ).toarray().ravel()

    indices_sementes = np.argsort(
        similaridades_textuais
    )[::-1][:quantidade_sementes]

    pesos_sementes = similaridades_textuais[indices_sementes]

    # Evitar divisão por zero
    if pesos_sementes.sum() == 0:
        continue

    # Construir o vetor da consulta usando os embeddings
    vetor_consulta = np.average(
        matriz_embeddings[indices_sementes],
        axis=0,
        weights=pesos_sementes
    )

    # Obter os produtos avaliados para essa consulta
    grupo = labels[labels["query_id"] == query_id].copy()

    # Converter rótulos em relevância numérica
    grupo["relevancia"] = grupo["label"].map({
        "Exact": 2,
        "Partial": 1,
        "Irrelevant": 0
    })

    grupo = grupo.dropna(subset=["relevancia"])

    if grupo.empty:
        continue

    # Obter os embeddings dos produtos avaliados
    ids_candidatos = grupo["product_id"].astype(int).to_numpy()

    posicoes_candidatos = (
        df_embeddings
        .set_index("product_id")
        .index.get_indexer(ids_candidatos)
    )

    # Calcular similaridade entre consulta e produtos candidatos
    vetores_candidatos = matriz_embeddings[posicoes_candidatos]

    pontuacoes = cosine_similarity(
        vetor_consulta.reshape(1, -1),
        vetores_candidatos
    ).ravel()

    grupo["pontuacao_node2vec"] = pontuacoes

    # Ordenar os candidatos
    grupo = grupo.sort_values(
        "pontuacao_node2vec",
        ascending=False
    )

    # Relevâncias dos 10 primeiros
    relevancias_top_k = grupo["relevancia"].to_numpy()[:k]

    # Precision@10
    relevantes_top_k = np.sum(relevancias_top_k > 0)
    precisao = relevantes_top_k / k

    # Recall@10
    total_relevantes = np.sum(grupo["relevancia"].to_numpy() > 0)

    recall = (
        relevantes_top_k / total_relevantes
        if total_relevantes > 0 else 0
    )

    # NDCG@10
    ganhos = (2 ** relevancias_top_k) - 1
    descontos = np.log2(np.arange(2, len(ganhos) + 2))

    dcg = np.sum(ganhos / descontos)

    relevancias_ideais = np.sort(
        grupo["relevancia"].to_numpy()
    )[::-1][:k]

    ganhos_ideais = (2 ** relevancias_ideais) - 1
    descontos_ideais = np.log2(
        np.arange(2, len(ganhos_ideais) + 2)
    )

    idcg = np.sum(ganhos_ideais / descontos_ideais)

    ndcg = dcg / idcg if idcg > 0 else 0

    # Guardar os resultados da consulta
    resultados_avaliacao.append({
        "query_id": query_id,
        "precision@10": precisao,
        "recall@10": recall,
        "ndcg@10": ndcg
    })

# 6. Organizar os resultados
df_avaliacao_node2vec = pd.DataFrame(
    resultados_avaliacao
)

# 7. Calcular médias
print("\n===== RESULTADOS DA AVALIACAO =====")

print(
    "Consultas avaliadas:",
    len(df_avaliacao_node2vec)
)

print(
    "Precision@10:",
    df_avaliacao_node2vec["precision@10"].mean()
)

print(
    "Recall@10:",
    df_avaliacao_node2vec["recall@10"].mean()
)

print(
    "NDCG@10:",
    df_avaliacao_node2vec["ndcg@10"].mean()
)

# 8. Salvar resultados
df_avaliacao_node2vec.to_csv(
    "dataset/avaliacao_node2vec.csv",
    index=False
)

print("\nResultados salvos em:")
print("dataset/avaliacao_node2vec.csv")

# ==========================================
# TESTAR CARREGAMENTO DO MODELO
# ==========================================

from gensim.models import Word2Vec

modelo_carregado = Word2Vec.load(
    "dataset/modelo_node2vec.model"
)

print("\n===== MODELO CARREGADO =====")
print("Dimensões:", modelo_carregado.wv.vector_size)
print("Quantidade de produtos:", len(modelo_carregado.wv))


# ==========================================
# VERIFICAR DIFERENCA ENTRE AS ORDENACOES
# ==========================================

print("\n===== VERIFICACAO DAS ORDENACOES =====")

# Selecionar a primeira consulta
consulta = queries.iloc[0]
query_id = consulta["query_id"]

# Recuperar os produtos avaliados
grupo = labels[labels["query_id"] == query_id].copy()

grupo["relevancia"] = grupo["label"].map({
    "Exact": 2,
    "Partial": 1,
    "Irrelevant": 0
})

# Ranking pelo TF-IDF
similaridades = (
        matriz_consultas[0] @ matriz_tfidf.T
).toarray().ravel()

grupo["pontuacao_tfidf"] = grupo["product_id"].map(
    dict(zip(products["product_id"], similaridades))
)

ranking_tfidf = grupo.sort_values(
    "pontuacao_tfidf", ascending=False
)["product_id"].astype(int).tolist()

# Ranking pelo Node2Vec
vetor_consulta = np.average(
    matriz_embeddings[
        np.argsort(similaridades)[::-1][:10]
    ],
    axis=0,
    weights=similaridades[
        np.argsort(similaridades)[::-1][:10]
    ]
)

posicoes = df_embeddings.set_index("product_id").index.get_indexer(
    grupo["product_id"].astype(int)
)

pontuacoes = cosine_similarity(
    vetor_consulta.reshape(1, -1),
    matriz_embeddings[posicoes]
).ravel()

grupo["pontuacao_node2vec"] = pontuacoes

ranking_node2vec = grupo.sort_values(
    "pontuacao_node2vec", ascending=False
)["product_id"].astype(int).tolist()

print("Consulta:", consulta["query"])
print("Ranking TF-IDF:", ranking_tfidf[:10])
print("Ranking Node2Vec:", ranking_node2vec[:10])

print(
    "Rankings idênticos:",
    ranking_tfidf[:10] == ranking_node2vec[:10]
)
# ==========================================
# TESTAR CARREGAMENTO DO MODELO
# ==========================================

from gensim.models import Word2Vec

modelo_carregado = Word2Vec.load(
    "dataset/modelo_node2vec.model"
)

print("\n===== MODELO CARREGADO =====")
print("Dimensões:", modelo_carregado.wv.vector_size)
print("Quantidade de produtos:", len(modelo_carregado.wv))