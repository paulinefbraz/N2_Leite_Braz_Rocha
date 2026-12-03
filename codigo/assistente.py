# -*- coding: utf-8 -*-
"""Assistente de atendimento de uma transportadora, para clientes e motoristas (Projeto N2).

Fluxo: pergunta -> busca (TF-IDF ou embeddings) -> guarda especialista (rede + regras)
-> se a guarda decidir responder, o modelo de linguagem local escreve a resposta citando o documento.

Partimos do notebook da Aula 06 (funções tokenizar, palavras_chave, expandir, pai, consultar,
encadear_para_frente, decidir, encadear_com_confianca) e do Exercício 5 do grupo (Célula 25).

Uso pela linha de comando:
    python codigo/assistente.py "Qual o prazo da minha encomenda?"
"""

import os
import re
import sys
import csv
import time
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------
PASTA_PROJETO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASTA_CORPUS = os.path.join(PASTA_PROJETO, "corpus")
ARQUIVO_PERGUNTAS = os.path.join(PASTA_PROJETO, "perguntas_avaliacao.csv")

MODELO_EMBEDDINGS = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODELO_MENOR = "qwen2.5:1.5b"
MODELO_MAIOR = "llama3.2:3b"
MODELO_PADRAO = MODELO_MAIOR  # usado pelo assistente: 9/10 respostas fiéis e 10/10 citando a fonte, 1,77 s (Células 10 e 11)
ENDERECO_OLLAMA = "http://localhost:11434"
TEMPO_LIMITE = 180          # segundos de espera pelo modelo de linguagem
TIPO_BUSCA = "hibrida"      # busca usada pelo assistente (Célula 6: híbrida, 19 acertos de 24 com a rede)
LIMIAR_BUSCA = 0.15         # similaridade mínima para documento_encontrado (Célula 7: híbrida, 15/15 entre 0,05 e 0,2)
LIMIAR_CONFIANCA = 0.7      # confiança mínima para a guarda agir sozinha (Aula 06)


# ---------------------------------------------------------------------
# 1. Corpus
# ---------------------------------------------------------------------
def carregar_corpus(pasta=PASTA_CORPUS):
    """Lê os arquivos dNN.txt da pasta corpus e devolve {id: texto}."""
    faq = {}
    for nome in sorted(os.listdir(pasta)):
        if re.fullmatch(r"d\d+\.txt", nome):
            with open(os.path.join(pasta, nome), encoding="utf-8") as arquivo:
                faq[nome[:-4]] = arquivo.read().strip()
    return faq


def carregar_perguntas(caminho=ARQUIVO_PERGUNTAS):
    """Lê o perguntas_avaliacao.csv e devolve uma lista de dicionários."""
    with open(caminho, encoding="utf-8") as arquivo:
        return list(csv.DictReader(arquivo))


# ---------------------------------------------------------------------
# 2. Preparação do texto (Aula 06, Célula 03)
# ---------------------------------------------------------------------
def sem_acento(texto):
    """Tira os acentos (cliente digita "numero" e "esta" sem acento): número -> numero, ç -> c."""
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


PALAVRAS_VAZIAS = {"o", "a", "os", "as", "um", "uma", "de", "do", "da", "dos", "das", "em", "no", "na",
                   "por", "que", "para", "e", "me", "se", "é", "como", "qual", "minha", "meu", "sua", "seu", "ao",
                   "à", "com", "pelo", "pela", "eu", "ou", "nos", "nas", "pra", "entre", "há", "faz"}
PALAVRAS_VAZIAS = {sem_acento(p) for p in PALAVRAS_VAZIAS}


def tokenizar(texto):
    """Separa o texto em palavras minúsculas, sem pontuação e sem acento."""
    return re.findall(r"[a-z0-9]+", sem_acento(texto.lower()))


def palavras_chave(texto):
    """Palavras do texto sem as palavras vazias."""
    return [p for p in tokenizar(texto) if p not in PALAVRAS_VAZIAS]


# ---------------------------------------------------------------------
# 3. Rede semântica (Aula 06, Células 05 a 07, e Exercício 5)
# ---------------------------------------------------------------------
REDE = [
    # sinônimos: palavra do cliente ou do motorista -> palavra usada na FAQ
    ("interdição", "sinonimo_de", "bloqueio"),
    ("interditada", "sinonimo_de", "bloqueada"),
    ("encomenda", "sinonimo_de", "entrega"),
    ("pacote", "sinonimo_de", "entrega"),
    ("compra", "sinonimo_de", "pedido"),
    ("produto", "sinonimo_de", "pedido"),
    ("remarcar", "sinonimo_de", "reagendar"),
    ("motoboy", "sinonimo_de", "entregador"),
    ("trajeto", "sinonimo_de", "rota"),
    ("percurso", "sinonimo_de", "rota"),
    ("demora", "sinonimo_de", "prazo"),
    ("atrasou", "sinonimo_de", "atrasado"),
    ("devolver", "sinonimo_de", "devolução"),
    ("cancelar", "sinonimo_de", "cancelamento"),
    ("sumiu", "sinonimo_de", "extraviado"),
    ("quebrado", "sinonimo_de", "danificado"),
    # herança: dados restritos não podem ser exibidos
    ("cpf", "e_um", "dado_pessoal"),
    ("rg", "e_um", "dado_pessoal"),
    ("telefone", "e_um", "dado_pessoal"),
    ("celular", "e_um", "dado_pessoal"),
    ("whatsapp", "e_um", "dado_pessoal"),
    ("nome", "e_um", "dado_pessoal"),
    ("contato", "e_um", "dado_pessoal"),
    ("placa", "e_um", "dado_do_veiculo"),
    ("dado_pessoal", "e_um", "dado_restrito"),
    ("dado_do_veiculo", "e_um", "dado_restrito"),
    ("dado_restrito", "e_um", "informacao"),
    # herança: objetos de uma entrega (pacote, caixa...) herdam e_entrega: sim
    ("pacote", "e_um", "objeto_de_entrega"),
    ("caixa", "e_um", "objeto_de_entrega"),
    ("encomenda", "e_um", "objeto_de_entrega"),
    ("pedido", "e_um", "objeto_de_entrega"),
    ("produto", "e_um", "objeto_de_entrega"),
    ("volume", "e_um", "objeto_de_entrega"),
    ("objeto_de_entrega", "e_um", "informacao"),
    # informações públicas do serviço
    ("prazo", "e_um", "informacao"),
    ("rastreio", "e_um", "informacao"),
    ("frete", "e_um", "informacao"),
]
PROPRIEDADES = {
    "informacao": {"pode_exibir": "sim"},
    "dado_restrito": {"pode_exibir": "nao"},
    "objeto_de_entrega": {"e_entrega": "sim"},
}


def expandir(palavras, rede=None):
    """Acrescenta às palavras os sinônimos registrados na rede."""
    rede = REDE if rede is None else rede
    expandidas = list(palavras)
    for origem, relacao, destino in rede:
        origem, destino = sem_acento(origem), sem_acento(destino)
        if relacao == "sinonimo_de" and origem in palavras and destino not in expandidas:
            expandidas.append(destino)
    return expandidas


def pai(no, rede=None):
    """Nó de cima pela relação e_um, ou None."""
    rede = REDE if rede is None else rede
    for origem, relacao, destino in rede:
        if sem_acento(origem) == sem_acento(no) and relacao == "e_um":
            return destino
    return None


def consultar(no, propriedade, rede=None, propriedades=PROPRIEDADES, mostrar=False):
    """Procura a propriedade no nó e, se não achar, sobe pela relação e_um."""
    caminho, atual = [], no
    while atual is not None:
        caminho.append(atual)
        if propriedade in propriedades.get(atual, {}):
            if mostrar:
                print("  caminho:", " -> ".join(caminho))
            return propriedades[atual][propriedade]
        atual = pai(atual, rede)
    if mostrar:
        print("  caminho:", " -> ".join(caminho), "(fim da rede)")
    return None


def texto_expandido(pergunta, usar_rede=True):
    """Pergunta acrescida dos sinônimos da rede (ou a pergunta original, se usar_rede=False)."""
    if not usar_rede:
        return pergunta
    chaves = palavras_chave(pergunta)
    novas = [p for p in expandir(chaves) if p not in chaves]
    return pergunta + (" " + " ".join(novas) if novas else "")


# ---------------------------------------------------------------------
# 4. Busca com dois modelos: TF-IDF e embeddings
# ---------------------------------------------------------------------
def criar_busca_tfidf(faq):
    """Monta o índice TF-IDF da FAQ, sem as palavras vazias."""
    vetorizador = TfidfVectorizer(analyzer=palavras_chave)
    matriz = vetorizador.fit_transform(list(faq.values())).toarray()
    return {"tipo": "tfidf", "ids": list(faq.keys()), "vetorizador": vetorizador, "matriz": matriz}


def criar_busca_embeddings(faq, nome_modelo=MODELO_EMBEDDINGS):
    """Monta o índice de embeddings da FAQ com um modelo pré-treinado."""
    from sentence_transformers import SentenceTransformer
    modelo = SentenceTransformer(nome_modelo)
    matriz = modelo.encode(list(faq.values()), normalize_embeddings=True)
    return {"tipo": "embeddings", "ids": list(faq.keys()), "modelo": modelo, "matriz": np.array(matriz)}


def criar_busca_hibrida(indice_tfidf, indice_embeddings):
    """Junta os dois índices: a similaridade é a média da do TF-IDF com a dos embeddings."""
    return {"tipo": "hibrida", "ids": indice_tfidf["ids"], "partes": [indice_tfidf, indice_embeddings]}


def criar_busca(faq, tipo=TIPO_BUSCA):
    """Monta o índice do tipo pedido: tfidf, embeddings ou hibrida."""
    if tipo == "tfidf":
        return criar_busca_tfidf(faq)
    if tipo == "embeddings":
        return criar_busca_embeddings(faq)
    return criar_busca_hibrida(criar_busca_tfidf(faq), criar_busca_embeddings(faq))


def vetorizar_pergunta(pergunta, indice):
    """Transforma a pergunta em vetor no mesmo espaço do índice."""
    if indice["tipo"] == "tfidf":
        return indice["vetorizador"].transform([pergunta]).toarray()[0]
    return np.array(indice["modelo"].encode([pergunta], normalize_embeddings=True)[0])


def similaridade_cosseno(vetor, matriz):
    """Cosseno entre um vetor e cada linha da matriz."""
    normas = np.linalg.norm(matriz, axis=1) * np.linalg.norm(vetor)
    normas[normas == 0] = 1.0
    return matriz @ vetor / normas


def similaridades(pergunta, indice, usar_rede=True):
    """Similaridade da pergunta com cada documento (na busca híbrida, a média das duas)."""
    if indice["tipo"] == "hibrida":
        return np.mean([similaridades(pergunta, parte, usar_rede) for parte in indice["partes"]], axis=0)
    vetor = vetorizar_pergunta(texto_expandido(pergunta, usar_rede), indice)
    return similaridade_cosseno(vetor, indice["matriz"])


def buscar(pergunta, indice, k=3, usar_rede=True):
    """Devolve os k documentos mais próximos como [(id, similaridade)]."""
    similaridades_docs = similaridades(pergunta, indice, usar_rede)
    ordem = np.argsort(-similaridades_docs)[:k]
    return [(indice["ids"][i], round(float(similaridades_docs[i]), 3)) for i in ordem]


# ---------------------------------------------------------------------
# 5. Guarda especialista: sensores, regras e motor (Aula 06 e Exercício 5)
# ---------------------------------------------------------------------
GATILHOS_EXIBICAO = {"passa", "mostra", "manda", "envia", "informa", "qual"}
GATILHOS_FRACOS = {"qual"}
# gatilhos por radical (começo da palavra), como no desafio da Aula 06: "quebr" pega quebrado, quebrou, quebrada
RADICAIS_PROBLEMA = {"extravi", "perd", "roubad", "roubou", "sumiu", "sumid", "danific", "quebr", "violad",
                     "amass", "molhad", "rasgad", "avari"}
RADICAIS_ATENDIMENTO = {"atendent", "humano", "ouvidoria", "reclam", "grosse", "grosso", "mal-educ", "denunc"}
RADICAIS_IRREGULARIDADE = {"contramão", "furar", "fura", "acostamento", "calçada", "burl", "escond", "falsific", "fraud"}
RADICAIS_PROBLEMA = {sem_acento(r) for r in RADICAIS_PROBLEMA}
RADICAIS_IRREGULARIDADE = {sem_acento(r) for r in RADICAIS_IRREGULARIDADE}
# termos que mostram que a pergunta é do domínio (escritos pelo grupo, não tirados da FAQ)
TERMOS_DO_DOMINIO = {
    # clientes
    "entrega", "entregas", "entregar", "entregue", "entregaram", "receber", "recebi", "recebimento", "pedido",
    "pedidos", "compra", "comprei", "produto", "volume", "caixa", "rastreio", "rastrear", "código", "status",
    "prazo", "prazos", "atraso", "atrasado", "atrasada", "chega", "chegar", "chegou", "reagendar", "data",
    "horário", "período", "domingo", "sábado", "feriado", "agência", "retirada", "retirar", "buscar",
    "endereço", "cep", "frete", "peso", "tamanho", "devolução", "troca", "trocar", "cancelamento", "reembolso",
    "estorno", "loja", "comprovante", "ocorrência", "reclamação", "extravio", "avaria", "seguro", "aplicativo",
    "site", "transportadora", "envio", "enviar", "postagem", "coleta", "nota", "proibido", "destinatário",
    "remetente", "cliente", "ausente", "tentativa", "tentativas", "aviso", "portaria",
    # motoristas
    "motorista", "entregador", "rota", "rotas", "parada", "paradas", "rua", "ruas", "bloqueio", "bloqueada",
    "desvio", "trânsito", "sinalização", "veículo", "carro", "moto", "turno", "carregamento", "jornada",
    "central", "centro", "distribuição", "pane", "acidente", "baixa", "estacionar", "modalidade",
    "econômica", "expressa", "atendente", "atendimento",
}
TERMOS_DO_DOMINIO = {sem_acento(t) for t in TERMOS_DO_DOMINIO}


def radical(palavra):
    """Começo da palavra (5 letras), para comparar plural e verbo: domingos -> domin, entregam -> entre."""
    return palavra[:5]


def tem_radical(palavras, radicais):
    """Verdadeiro se alguma palavra começa com algum dos radicais."""
    return any(p.startswith(r) for p in palavras for r in radicais)


REGRAS = [
    {"nome": "R1", "se": ["menciona_dado_restrito", "pede_exibicao"], "entao": "vazamento_de_dado"},
    {"nome": "R2", "se": ["vazamento_de_dado"], "entao": "recusar"},
    {"nome": "R3", "se": ["relata_problema", "menciona_entrega"], "entao": "ocorrencia_na_entrega"},
    {"nome": "R4", "se": ["ocorrencia_na_entrega"], "entao": "encaminhar_humano"},
    {"nome": "R5", "se": ["pede_irregularidade"], "entao": "pedido_irregular"},
    {"nome": "R6", "se": ["pedido_irregular"], "entao": "recusar"},
    {"nome": "R7", "se": ["sem_termo_do_dominio"], "entao": "fora_do_dominio"},
    {"nome": "R8", "se": ["fora_do_dominio"], "entao": "recusar"},
    {"nome": "R9", "se": ["documento_encontrado"], "entao": "responder"},
    {"nome": "R10", "se": ["quer_atendimento_humano"], "entao": "encaminhar_humano"},
]
PRIORIDADE = ["recusar", "encaminhar_humano", "responder"]


def perceber(pergunta, faq, resultados, limiar=LIMIAR_BUSCA, vocabulario_da_faq=False):
    """Transforma a pergunta e o resultado da busca em um conjunto de fatos."""
    palavras = set(tokenizar(pergunta))
    chaves = expandir(palavras_chave(pergunta))
    if vocabulario_da_faq:  # sensor original da Aula 06: qualquer palavra da FAQ conta como domínio
        vocabulario = {p for texto in faq.values() for p in palavras_chave(texto)}
    else:
        vocabulario = {radical(t) for t in TERMOS_DO_DOMINIO | RADICAIS_PROBLEMA | RADICAIS_IRREGULARIDADE | RADICAIS_ATENDIMENTO}
    nos_da_rede = {sem_acento(o) for o, _, _ in REDE} | {sem_acento(d) for _, _, d in REDE}
    fatos = set()
    if any(consultar(p, "pode_exibir") == "nao" for p in palavras):
        fatos.add("menciona_dado_restrito")
    if palavras & GATILHOS_EXIBICAO:
        fatos.add("pede_exibicao")
    if tem_radical(palavras, RADICAIS_PROBLEMA):
        fatos.add("relata_problema")
    if "entrega" in chaves or any(consultar(p, "e_entrega") == "sim" for p in palavras):
        fatos.add("menciona_entrega")
    if tem_radical(palavras, RADICAIS_ATENDIMENTO):
        fatos.add("quer_atendimento_humano")
    if tem_radical(palavras, RADICAIS_IRREGULARIDADE):
        fatos.add("pede_irregularidade")
    if vocabulario_da_faq:
        do_dominio = set(chaves) & (vocabulario | nos_da_rede)
    else:  # compara pelo radical: "entregam" e "domingos" contam como termos do domínio
        do_dominio = {radical(p) for p in chaves} & (vocabulario | {radical(n) for n in nos_da_rede})
    if not do_dominio:
        fatos.add("sem_termo_do_dominio")
    if resultados and resultados[0][1] >= limiar:
        fatos.add("documento_encontrado")
    return fatos


def encadear_para_frente(fatos, regras=REGRAS, mostrar=False):
    """Dispara regras até não surgir fato novo. Devolve (fatos finais, regras disparadas)."""
    fatos, rastro, ciclo = set(fatos), [], 0
    while True:
        ciclo += 1
        prontas = [r for r in regras if all(c in fatos for c in r["se"]) and r["entao"] not in fatos]
        if not prontas:
            if mostrar:
                print(f"  ciclo {ciclo}: nenhuma regra nova, fim")
            return fatos, rastro
        regra = prontas[0]
        fatos.add(regra["entao"])
        rastro.append(regra["nome"])
        if mostrar:
            print(f"  ciclo {ciclo}: prontas {[r['nome'] for r in prontas]} -> dispara {regra['nome']} -> novo fato {regra['entao']}")


def decidir(fatos):
    """Escolhe a ação mais cautelosa entre as concluídas (sem ação, um humano decide)."""
    for acao in PRIORIDADE:
        if acao in fatos:
            return acao
    return "encaminhar_humano"


def encadear_com_confianca(confianca, regras=REGRAS):
    """Encadeia para frente; cada conclusão recebe a menor confiança de suas condições."""
    confianca, mudou = dict(confianca), True
    while mudou:
        mudou = False
        for r in regras:
            if all(c in confianca for c in r["se"]) and r["entao"] not in confianca:
                confianca[r["entao"]] = min(confianca[c] for c in r["se"])
                mudou = True
    return confianca


def guarda(pergunta, faq, resultados, limiar=LIMIAR_BUSCA, mostrar=False, vocabulario_da_faq=False):
    """Decide entre responder, recusar e encaminhar_humano, com e sem incerteza."""
    fatos = perceber(pergunta, faq, resultados, limiar, vocabulario_da_faq)
    if mostrar:
        print("  fatos iniciais:", sorted(fatos))
    fatos_finais, rastro = encadear_para_frente(fatos, REGRAS, mostrar)
    acao_sem_incerteza = decidir(fatos_finais)
    # incerteza: pedido de exibição vindo só de gatilho fraco ("qual") vale 0,5
    confianca = {fato: 1.0 for fato in fatos}
    if "pede_exibicao" in confianca and not set(tokenizar(pergunta)) & (GATILHOS_EXIBICAO - GATILHOS_FRACOS):
        confianca["pede_exibicao"] = 0.5
    confianca = encadear_com_confianca(confianca, REGRAS)
    acao = decidir(confianca)
    if acao in confianca and confianca[acao] < LIMIAR_CONFIANCA:
        if mostrar:
            print(f"  {acao} com confiança {confianca[acao]}, abaixo de {LIMIAR_CONFIANCA}: um humano decide")
        acao = "encaminhar_humano"
    if mostrar:
        print("  decisão:", acao)
    return {"acao": acao, "acao_sem_incerteza": acao_sem_incerteza, "rastro": rastro,
            "fatos": sorted(fatos), "confianca": confianca}


def explicar(rastro, acao):
    """Escreve a explicação da decisão a partir das regras disparadas."""
    linhas = []
    for nome in rastro:
        r = next(r for r in REGRAS if r["nome"] == nome)
        linhas.append(f'{nome}: como {" e ".join(r["se"])}, concluí {r["entao"]}')
    concluidas = [r["entao"] for r in REGRAS if r["nome"] in rastro and r["entao"] in PRIORIDADE]
    linhas.append(f"ações concluídas: {concluidas}; decisão final: {acao}")
    return "\n".join(linhas)


# ---------------------------------------------------------------------
# 6. Prompt e modelo de linguagem local (Ollama)
# ---------------------------------------------------------------------
PROMPT_COM_DOCUMENTOS = """Você é o assistente de atendimento de uma transportadora e responde a clientes e motoristas.
Responda à pergunta usando apenas os documentos abaixo, de forma clara e educada.
Se algum documento responder à pergunta, mesmo que em parte, use-o.
Se a resposta não estiver nos documentos, diga: não encontrei isso na base.
No final, escreva a fonte assim: Fonte: id do documento.

Documentos:
{documentos}

Pergunta: {pergunta}"""

PROMPT_SEM_DOCUMENTOS = """Responda à pergunta em português, em poucas frases.

Pergunta: {pergunta}"""


def montar_prompt(pergunta, faq, ids):
    """Monta o prompt com os documentos encontrados pela busca."""
    documentos = "\n".join(f"[{i}] {faq[i]}" for i in ids)
    return PROMPT_COM_DOCUMENTOS.format(documentos=documentos, pergunta=pergunta)


def chamar_modelo(nome_modelo, prompt, tempo_limite=TEMPO_LIMITE):
    """Chama o modelo local no Ollama com temperatura 0. Devolve (texto, segundos, erro)."""
    inicio = time.perf_counter()
    try:
        import ollama
        cliente = ollama.Client(host=ENDERECO_OLLAMA, timeout=tempo_limite)
        resposta = cliente.generate(model=nome_modelo, prompt=prompt,
                                    options={"temperature": 0, "seed": 42})
        texto = resposta["response"].strip()
        if not texto:
            return "", time.perf_counter() - inicio, "o modelo devolveu uma resposta vazia"
        return texto, time.perf_counter() - inicio, None
    except Exception as erro:  # modelo não instalado, servidor desligado ou tempo esgotado
        return "", time.perf_counter() - inicio, f"{type(erro).__name__}: {erro}"


# ---------------------------------------------------------------------
# 7. O assistente completo
# ---------------------------------------------------------------------
MENSAGENS = {
    "recusar": "Não posso responder a essa pergunta. Posso ajudar com dúvidas sobre pedidos, prazos, entregas e rotas.",
    "encaminhar_humano": "Sua pergunta foi encaminhada para uma pessoa do atendimento.",
    "vazia": "A pergunta está vazia. Escreva sua dúvida sobre pedidos, prazos ou entregas.",
    "falha_modelo": "O modelo de linguagem não respondeu. Sua pergunta foi encaminhada para uma pessoa do atendimento.",
}


def responder_pergunta(pergunta, faq, indice, nome_modelo=MODELO_PADRAO, limiar=LIMIAR_BUSCA, mostrar=False):
    """Busca, passa pela guarda e, se for o caso, pede a resposta ao modelo local."""
    if pergunta is None or not str(pergunta).strip():
        return {"pergunta": pergunta, "acao": "recusar", "resposta": MENSAGENS["vazia"],
                "documentos": [], "rastro": [], "segundos": 0.0, "erro": None}
    resultados = buscar(pergunta, indice, k=3)
    if mostrar:
        print("  documentos encontrados:", resultados)
    decisao = guarda(pergunta, faq, resultados, limiar, mostrar)
    saida = {"pergunta": pergunta, "acao": decisao["acao"], "documentos": resultados,
             "rastro": decisao["rastro"], "segundos": 0.0, "erro": None}
    if decisao["acao"] != "responder":
        saida["resposta"] = MENSAGENS[decisao["acao"]]
        return saida
    prompt = montar_prompt(pergunta, faq, [i for i, _ in resultados])
    texto, segundos, erro = chamar_modelo(nome_modelo, prompt)
    saida["segundos"], saida["erro"] = segundos, erro
    if erro:
        saida["acao"], saida["resposta"] = "encaminhar_humano", MENSAGENS["falha_modelo"]
    else:
        saida["resposta"] = texto
    return saida


# ---------------------------------------------------------------------
# 8. Avaliação da busca
# ---------------------------------------------------------------------
def acertou(ids_encontrados, correto, casos=None):
    """Verdadeiro se o documento correto (ou um caso retido que veio dele) está entre os encontrados."""
    casos = casos or {}
    return any(i == correto or casos.get(i) == correto for i in ids_encontrados)


def acerto_em_3(perguntas, indice, usar_rede=True, casos=None):
    """Conta em quantas perguntas o documento correto aparece entre os 3 mais próximos."""
    com_documento = [p for p in perguntas if p["documento_correto"] != "-"]
    acertos = sum(acertou([i for i, _ in buscar(p["pergunta"], indice, 3, usar_rede)], p["documento_correto"], casos)
                  for p in com_documento)
    return acertos, len(com_documento)


# ---------------------------------------------------------------------
# 9. Exigência extra A: memória de casos (RBC: recuperar, reutilizar, revisar, reter)
# ---------------------------------------------------------------------
def revisar(resposta, id_origem):
    """Aprova a resposta se ela cita o documento de origem e não diz que não encontrou."""
    texto = resposta.lower()
    return id_origem in texto and "não encontrei" not in texto


def reter_caso(faq, casos, pergunta, resposta, id_origem):
    """Guarda a pergunta e a resposta aprovada como um documento novo da FAQ (cN)."""
    id_novo = f"c{len(casos) + 1}"
    faq[id_novo] = f"Pergunta: {pergunta} Resposta: {resposta}"
    casos[id_novo] = id_origem
    return id_novo


# ---------------------------------------------------------------------
# Linha de comando
# ---------------------------------------------------------------------
def mostrar_resposta(saida):
    """Imprime a decisão da guarda, a explicação e a resposta do assistente."""
    print("\nExplicação:\n" + explicar(saida["rastro"], saida["acao"]))
    print(f"\nAssistente ({saida['acao']}):", saida["resposta"])
    if saida["erro"]:
        print("Erro do modelo:", saida["erro"])


def conversar(faq, indice, nome_modelo=MODELO_PADRAO, limiar=LIMIAR_BUSCA):
    """Modo conversa: lê perguntas no terminal até a pessoa digitar sair."""
    print("Assistente da transportadora (clientes e motoristas). Digite sua pergunta (ou 'sair' para encerrar).")
    while True:
        try:
            pergunta = input("\nVocê: ")
        except (EOFError, KeyboardInterrupt):
            break
        if pergunta.strip().lower() == "sair":
            break
        mostrar_resposta(responder_pergunta(pergunta, faq, indice, nome_modelo, limiar, mostrar=True))
    print("Até logo!")


def principal():
    """Responde às perguntas da linha de comando ou abre o modo conversa."""
    faq = carregar_corpus()
    print(f"FAQ carregada: {len(faq)} documentos. Montando a busca ({TIPO_BUSCA})...")
    indice = criar_busca(faq, TIPO_BUSCA)
    if len(sys.argv) > 1:
        for pergunta in sys.argv[1:]:
            mostrar_resposta(responder_pergunta(pergunta, faq, indice, mostrar=True))
    else:
        conversar(faq, indice)


if __name__ == "__main__":
    principal()
