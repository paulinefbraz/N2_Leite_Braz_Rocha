# Projeto N2: Assistente de atendimento de uma transportadora (clientes e motoristas)
 
**Grupo:** Miguel Da Silveira Palhares Leite, Pauline Fernandes Braz, Nathan David Oliveira da Rocha
**Disciplina:** Inteligência Artificial, Sistemas de Informação. Projeto da Avaliação N2.
 
> Todos os números deste README vêm da execução de `codigo/experimentos.ipynb` no Google Colab em 01/12/2026
> (cópia executada em `codigo/experimentos.ipynb`; tabelas e figuras em `resultados/`).
> A Célula 11, que só lê a marcação manual do `perguntas_avaliacao.csv` e conta as respostas fiéis, foi executada
> de novo em 03/12/2026, depois da marcação; ela não chama nenhum modelo.
 
[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/paulinefbraz/N2_Leite_Braz_Rocha/blob/main/codigo/experimentos.ipynb)
 
| Entrega | Arquivo |
|---|---|
| 📄 Artigo (SBC, 7 páginas) | [artigo.pdf](artigo.pdf) |
| 🎞️ Apresentação | [apresentacao.pdf](apresentacao.pdf) |
| 🐍 Código do sistema | [codigo/assistente.py](codigo/assistente.py) |
| 📓 Notebook de experimentos (executado) | [codigo/experimentos.ipynb](codigo/experimentos.ipynb) |
| 📚 FAQ (20 documentos) e fontes | [corpus/](corpus/) · [corpus/fontes.md](corpus/fontes.md) |
| ✅ Perguntas de avaliação e marcação manual | [perguntas_avaliacao.csv](perguntas_avaliacao.csv) |
| 📊 Figuras geradas pelo notebook | [resultados/](resultados/) |
 
## 1. Domínio
 
Este trabalho **continua o projeto N1** do grupo (*Roteirização de entregas urbanas por busca em grafo*). Na N1,
calculamos a rota de entrega com busca em grafo, considerando ruas de mão única e bloqueios por obras. Na N2,
simulamos o **atendimento de uma transportadora de encomendas fictícia**, usado por dois públicos:
 
* **clientes**: prazo de entrega, rastreio e status, atraso, reagendamento, destinatário ausente, retirada na
  agência, alteração de endereço, frete, extravio, avaria, devolução, comprovante e itens proibidos;
* **motoristas**: rota do dia e ordem das paradas, rua bloqueada no caminho (o recálculo de rota da N1),
  registro da entrega, ocorrências no veículo e início e fim do turno.

O assistente:
1. **busca** os 3 documentos mais próximos da pergunta na FAQ (TF-IDF ou embeddings);
2. passa a pergunta pela **guarda especialista** (rede semântica + regras), que decide entre `responder`,
   `recusar` e `encaminhar_humano`;
3. se a decisão for `responder`, envia os documentos para um **modelo de linguagem local** (Ollama), que escreve a
   resposta e cita o documento usado.
## 2. Exigência extra escolhida: **A. Memória de casos (RBC)**
 
Uma resposta aprovada vira um documento novo da FAQ, seguindo o ciclo do RBC:
 
| Etapa | No código |
|---|---|
| Recuperar | `buscar(pergunta, indice_sistema, 3)` (busca híbrida) |
| Reutilizar | `chamar_modelo(MODELO_MENOR, montar_prompt(...))` |
| Revisar | `revisar(resposta, id_origem)`: aprova se a resposta cita o documento de origem e não diz "não encontrei" |
| Reter | `reter_caso(faq, casos, pergunta, resposta, id_origem)`: cria o documento `cN`, ligado ao documento de origem |
 
**Medição:** acerto@3 em 10 perguntas de teste novas, antes e depois de reter 5 casos (Célula 14 do notebook).
Resultado: 4 de 5 casos foram aprovados e retidos, mas o acerto@3 nas 10 perguntas novas **não mudou**
(TF-IDF 3/10 → 3/10; embeddings 7/10 → 7/10; híbrida 6/10 → 6/10). Dois casos foram ligados ao documento errado
(c3 a d15 e c4 a d08), porque o modelo citou a fonte errada e a revisão automática confia na citação. A discussão
está no artigo.
 
## 3. Estrutura
 
```
.
├── README.md
├── perguntas_avaliacao.csv     15 perguntas: decisão esperada, documento correto e marcação manual
├── corpus/
│   ├── d01.txt ... d20.txt     20 documentos (um parágrafo cada)
│   └── fontes.md               origem de cada documento
├── codigo/
│   ├── assistente.py           o sistema (guarda, busca, modelo, RBC)
│   ├── experimentos.ipynb      gera todas as tabelas do artigo
│   └── requirements.txt
├── resultados/                 figuras geradas pelo notebook (limiar.png, guarda.png)
├── artigo.pdf
└── apresentacao.pdf
```
 
## 4. Como rodar
 
### Opção 1: Google Colab (usada pelo grupo)
 
1. Clique no botão **Abrir no Colab**, no topo deste README.
2. **Ambiente de execução → Alterar o tipo de ambiente de execução → GPU T4**.
3. **Ambiente de execução → Executar tudo**. A Célula 1 baixa este repositório com `git clone`, e a
   Célula 2 instala as bibliotecas e o Ollama e baixa os modelos:
```
pip install sentence-transformers ollama
curl -fsSL https://ollama.com/install.sh | sh
ollama serve &
ollama pull qwen2.5:1.5b
ollama pull llama3.2:3b
```
4. A Célula 11 mostra a marcação manual (fiel ou sem suporte) e a Célula 17 faz a demonstração: troque o texto de
   `PERGUNTA` e rode a célula.

Para fazer uma pergunta ao assistente no Colab, crie uma célula nova com:
```python
a.conversar(faq, indice_sistema, a.MODELO_PADRAO, LIMIAR)   # modo conversa; digite sair para encerrar
```
 
### Opção 2: VS Code no computador (Windows, macOS ou Linux)
 
1. Instale o **Python 3.12**, o **VS Code** com as extensões *Python* e *Jupyter*, e o **Ollama**
   (https://ollama.com/download). Deixe o Ollama aberto (no Windows ele fica perto do relógio).
2. Baixe o projeto e abra a pasta no VS Code:
```
git clone https://github.com/paulinefbraz/N2_Leite_Braz_Rocha.git
```
   No terminal do VS Code, dentro da pasta do projeto:
 
   **Windows (PowerShell ou Prompt de Comando)**
```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r codigo\requirements.txt
ollama pull qwen2.5:1.5b
ollama pull llama3.2:3b
python codigo\assistente.py "Qual o prazo da minha encomenda?"
```
 
   **macOS ou Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r codigo/requirements.txt
ollama pull qwen2.5:1.5b
ollama pull llama3.2:3b
python codigo/assistente.py "Qual o prazo da minha encomenda?"
```
3. Abra `codigo/experimentos.ipynb`, escolha o kernel `.venv` e clique em **Run All**.
   O modelo de embeddings é baixado automaticamente pelo `sentence-transformers` na primeira execução.

O sistema **não quebra** com pergunta vazia (devolve `recusar` com uma mensagem) nem quando o modelo não responde
(erro, modelo não instalado ou tempo esgotado: devolve `encaminhar_humano`). Veja a Célula 13 do notebook.
 
## 5. Hardware usado
 
Google Colab, Linux x86_64, 2 núcleos de CPU, 12,7 GB de RAM e GPU NVIDIA Tesla T4 (15 GB) (Célula 3).
 
## 6. Tabela de modelos
 
| Etapa | Modelo | Tamanho | Por que foi escolhido | Tempo médio medido |
|---|---|---|---|---|
| Busca | TF-IDF (scikit-learn) | sem parâmetros treinados (vocabulário do corpus) | Linha de base: conta palavras, não baixa modelo, mas não reconhece sinônimos sem a rede | 0,7 ms por busca |
| Busca | paraphrase-multilingual-MiniLM-L12-v2 (sentence-transformers) | ~118 milhões de parâmetros | Multilíngue (tem português), pequeno, aproxima frases de mesmo sentido | 12,0 ms por busca |
| Busca (usada) | Híbrida: média das similaridades do TF-IDF e dos embeddings | os dois acima | Teve mais acertos nas 24 perguntas (Célula 6) | 11,9 ms por busca |
| Linguagem, menor (SLM) | qwen2.5:1.5b (Ollama, quantizado Q4_K_M) | 1,5 bilhão de parâmetros (~1 GB) | Leve, roda sem GPU e tem bom suporte a português | 1,10 s por resposta |
| Linguagem, maior | llama3.2:3b (Ollama, quantizado Q4_K_M) | 3,2 bilhões de parâmetros (~2 GB) | O dobro de parâmetros do menor, para comparar qualidade e tempo | 1,77 s por resposta |
 
Os dois modelos de linguagem usam **o mesmo prompt e temperatura 0** (`chamar_modelo`, com `seed` 42). Os tempos são
a média das 10 respostas, depois de uma chamada de aquecimento (149,5 s para o qwen e 60,1 s para o llama, que é o
tempo de carregar o modelo na GPU).
 
## 7. Prompt
 
```
Você é o assistente de atendimento de uma transportadora e responde a clientes e motoristas.
Responda à pergunta usando apenas os documentos abaixo, de forma clara e educada.
Se algum documento responder à pergunta, mesmo que em parte, use-o.
Se a resposta não estiver nos documentos, diga: não encontrei isso na base.
No final, escreva a fonte assim: Fonte: id do documento.
 
Documentos:
[d01] Prazo de entrega. O prazo depende do CEP de destino ...
[d03] ...
[d07] ...
 
Pergunta: Qual o prazo de entrega para cidades do interior?
```
 
* a primeira linha diz ao modelo quem ele é e quem pergunta (cliente ou motorista);
* "usando apenas os documentos abaixo" e a frase "não encontrei isso na base" reduzem a invenção;
* "mesmo que em parte" foi acrescentada porque, na primeira versão, os modelos respondiam "não encontrei" com o
  documento certo no prompt;
* "Fonte: id do documento" permite conferir a resposta e é usada pela revisão do RBC.
  
Para as 3 perguntas sem documentos (Célula 12), o prompt é só: `Responda à pergunta em português, em poucas frases. Pergunta: ...`.
 
## 8. Guarda especialista
 
* **Rede semântica:** 37 relações.
  * 16 sinônimos, do jeito que clientes e motoristas falam para o jeito da FAQ: `remarcar → reagendar`,
    `interdição → bloqueio`, `devolver → devolução`, `sumiu → extraviado`, `motoboy → entregador`...
  * Herança de dados restritos: `cpf`, `telefone`, `nome`, `contato`, `placa`... `e_um dado_restrito`, com `pode_exibir: nao`.
  * Herança de objetos da entrega: `pacote`, `caixa`, `encomenda`, `pedido`... `e_um objeto_de_entrega`, com `e_entrega: sim`.
* **Sensores:** palavras-gatilho reconhecidas pelo **começo da palavra** (radical), como sugerido no desafio da
  Aula 06: `quebr` reconhece quebrado, quebrou e quebrada; `entregam` e `domingos` contam como termos do domínio.
* **Regras:** 10 regras, com cadeias de duas (R1→R2 dado restrito, R3→R4 problema na entrega, R5→R6 pedido
  irregular como contramão ou esconder item, R7→R8 fora do domínio) e R10 (pedir atendente ou reclamar → humano).
* **Sem acento:** `tokenizar` tira os acentos, porque clientes escrevem "numero" e "esta".
* **Busca do assistente:** híbrida (`TIPO_BUSCA = "hibrida"`), escolhida na Célula 6 por ter mais acertos nas 24 perguntas.
* **Limiar:** `documento_encontrado` é verdadeiro quando a maior similaridade passa do limiar, escolhido pela
  acurácia da guarda nas 15 perguntas (Célula 7): híbrida **0,15** (15/15 entre 0,05 e 0,2), TF-IDF 0,1 e embeddings 0,2.
* **Acurácia da guarda (15 perguntas):** sem incerteza **14/15**, com incerteza **15/15**. Sem a rede, a guarda
  erra q11, q14 e q15 (Célula 9).
## 9. Avaliação
 
`perguntas_avaliacao.csv` tem as 15 perguntas com a decisão esperada e o documento correto, **escritas antes de rodar**.
As colunas `marcacao_modelo_menor` e `marcacao_modelo_maior` são preenchidas **à mão pelo grupo** com `fiel` ou
`sem_suporte`, lendo cada resposta da Célula 10 junto com os documentos do prompt.
 
| Acerto@3 (com a rede) | TF-IDF | Embeddings | Híbrida |
|---|---|---|---|
| 14 perguntas de avaliação | 13/14 | 11/14 | 13/14 |
| 10 perguntas novas | 3/10 | 7/10 | 6/10 |
| Total | 16/24 | 18/24 | **19/24** |
 
| Medida | qwen2.5:1.5b | llama3.2:3b |
|---|---|---|
| Respostas fiéis (marcação manual, de 10) | 7 | 9 |
| Citam a fonte | 8 | 10 |
| Tempo médio por resposta | 1,10 s | 1,77 s |
 
## 10. Declaração de uso de IA
 
O Claude (Anthropic) auxiliou no planejamento, na estrutura e na implementação inicial do código, nos testes, na folha de conferência das respostas e no rascunho do artigo, deste README e da apresentação. O grupo definiu o domínio e a exigência extra, escreveu os documentos do corpus e as perguntas de avaliação, revisou e ajustou o código, executou os experimentos e fez a marcação manual das respostas como fiel ou sem suporte. Todos os números vêm de execuções reais do código (`codigo/experimentos.ipynb`), e o sistema não usa nenhuma API de modelo na nuvem.
 
## 11. Divisão de autoria
 
Cada integrante explica e defende as funções abaixo na apresentação.
 
| Integrante | Parte | Funções em `codigo/assistente.py` |
|---|---|---|
| Pauline Fernandes Braz | Guarda especialista | `expandir`, `pai`, `consultar`, `radical`, `tem_radical`, `perceber`, `encadear_para_frente`, `decidir`, `encadear_com_confianca`, `guarda`, `explicar` |
| Miguel Da Silveira Palhares Leite | Busca e chamada ao modelo | `carregar_corpus`, `sem_acento`, `tokenizar`, `palavras_chave`, `texto_expandido`, `criar_busca_tfidf`, `criar_busca_embeddings`, `criar_busca_hibrida`, `criar_busca`, `vetorizar_pergunta`, `similaridade_cosseno`, `similaridades`, `buscar`, `chamar_modelo`, `responder_pergunta` |
| Nathan David Oliveira da Rocha | Prompt, avaliação e memória de casos (RBC) | `montar_prompt`, `carregar_perguntas`, `acertou`, `acerto_em_3`, `revisar`, `reter_caso`, `mostrar_resposta`, `conversar`, `principal`, e as células de avaliação do notebook (acerto@3, limiar, marcação e RBC) |
