# Meu voo vai atrasar?

Modelo de machine learning que estima, cerca de um dia antes, a chance de um voo doméstico no
Brasil sair com **mais de 30 minutos de atraso**. Usa 2,2 milhões de voos da ANAC e a previsão do
tempo do Open-Meteo. Tudo é gratuito, sem chave e sem cadastro.

**[Abrir o painel e consultar um voo](https://previsao-atraso-voos-gbcode98.streamlit.app)**
(se ele estiver dormindo, clique para acordar e espere um pouco)

![Painel com o risco de um voo, o risco por horário e o que pesou na previsão](docs/meu-voo.png)

## Resultado

Teste com 393 mil voos de maio a outubro de 2026, que o modelo não viu:

| Previsão | ROC AUC | Atrasos entre os 10% de maior risco |
|---|---|---|
| Mesma taxa para todos | – | 7,9% (a média) |
| Consulta ao histórico da mesma empresa, rota e horário | 0,636 | 14,9% |
| Regressão logística | 0,654 | 17,4% |
| **LightGBM (modelo final)** | **0,681** | **19,8%** |

- O ganho de ROC AUC sobre a consulta ao histórico fica entre 0,030 e 0,059 (intervalo de 95%, com
  sorteio por dia) e aparece nos seis meses. Olhando mais para trás, porém, há meses em que ele
  perde: veja [Monitoramento](#monitoramento).
- As probabilidades são confiáveis: no décimo de maior risco, a previsão média foi 19,5% e
  atrasaram 19,8%.
- **É um modelo útil, não uma bola de cristal.** Ele separa voos de risco baixo e alto, mas mesmo
  entre os de maior risco cerca de quatro em cada cinco não atrasam. Boa parte dos atrasos
  nasce no próprio dia (manutenção, tripulação, avião que chegou tarde) e ninguém sabe na véspera.

![Calibração do modelo e comparação mês a mês com o histórico](docs/confianca.png)

## O cuidado principal: só usar o que se sabia antes do voo

É fácil chegar a uma nota alta com informação que não existiria na hora de prever. Aqui, um voo do
mês M só enxerga:

| Informação | Até quando |
|---|---|
| Empresa, rota, horário, feriados | Estão na passagem e no calendário |
| Histórico de atrasos | Mês **M-2**, o último que a ANAC garantidamente já publicou |
| Tempo | A **previsão feita um dia antes** de cada hora, não o tempo que fez |

O teste repete o uso real: para prever cada mês, o modelo é treinado de novo só com o que já estava
publicado. As escolhas usaram só meses anteriores ao teste: os parâmetros, de janeiro a abril de 2026,
e os atributos novos, de abril de 2025 a abril de 2026.

Um teste automático protege essa regra: ele inverte todos os atrasos ainda não publicados e exige
que os atributos do voo não mudem.

### O que os experimentos mostraram

| Mudança | ROC AUC | Diferença para o modelo (IC de 95%) |
|---|---|---|
| Sem previsão do tempo | 0,662 | perde de 0,007 a 0,033 |
| Sem histórico de atrasos | 0,672 | perde de 0,006 a 0,013 |
| Com os atrasos de 8 a 2 dias antes | 0,683 | nenhuma clara (de -0,002 a +0,004) |

A previsão do tempo é o que mais ajuda, sobretudo nos voos que saem de São Paulo ou Campinas ou
chegam lá: o ROC AUC sobe de 0,656 para 0,681. Nos demais, sobe de 0,627 para 0,640.
E esperar a publicação da ANAC não custa desempenho: dados diários não melhorariam o modelo.

### O vendaval que o modelo não via

Dezembro de 2025 foi o pior mês do acompanhamento: 15,6% dos voos atrasaram, e a primeira versão do
modelo previu 8,3%. Olhando dia a dia, o problema estava concentrado: em 10 e 11 de dezembro,
**cerca de metade dos voos do país atrasou**. A previsão da véspera já mostrava rajadas de 91 km/h em
São Paulo no dia 10. O modelo só conhecia o vento na hora da partida e da chegada, nos aeroportos do
próprio voo. Um voo de Recife para Salvador não sabia do vendaval que estava parando a malha.

Até abril de 2026, os dois dias de maior rajada prevista em São Paulo (10 de dezembro e 22 de
setembro de 2025) estavam entre os quatro com mais atrasos. O pior de todos, 11 de dezembro, foi o
dia seguinte ao vendaval. Daí saíram sete atributos novos: a maior rajada das últimas 6 horas em São
Paulo, na origem e no destino; a rajada, a chuva e a instabilidade das últimas 24 horas em São Paulo;
e o mês do ano. O resultado nos meses de teste, que não participaram da escolha:

| Versão | ROC AUC | Atrasos entre os 10% de maior risco |
|---|---|---|
| Anterior | 0,675 | 18,9% |
| **Atual** | **0,681** | **19,8%** |

O ganho fica entre 0,003 e 0,010 (IC de 95%) e aparece nos seis meses.

Na validação, três ideias não trouxeram ganho a mais e ficaram de fora: treinar também com 2022 e 2023, usar
o tempo nas bases de cada empresa e dar mais peso aos meses recentes.

## Como rodar

Precisa de Python 3.12 ou mais novo.

```bash
git clone https://github.com/gbcode98/previsao-atraso-voos.git
cd previsao-atraso-voos
pip install -e ".[painel]"
voos painel
```

O modelo treinado está no repositório, então o painel abre sem baixar os dados. Pelo terminal
(siglas da ANAC e hora local da origem):

```bash
voos prever GLO SBFL SBGR 2027-01-15T18:30
```

### Como serviço (API)

```bash
docker build -t voos-api .
docker run -p 8000:8000 voos-api
```

Ou, sem Docker: `pip install -e ".[api]"` e `voos api`. A documentação interativa fica em
<http://localhost:8000/docs>. Para prever um voo, com a data entre hoje e 180 dias à frente:

```bash
curl -X POST http://localhost:8000/previsoes -H "Content-Type: application/json" \
  -d '{"empresa": "GLO", "origem": "SBFL", "destino": "SBGR", "partida": "2027-01-15T18:30:00"}'
```

```json
{
  "risco": 0.0827,
  "media_recente": 0.0788,
  "usou_previsao_do_tempo": false,
  "motivos": [
    {"grupo": "Aeroportos", "fator": 1.291},
    {"grupo": "Horário", "fator": 1.263},
    "..."
  ],
  "dados_ate": "2026-10"
}
```

Fator acima de 1 aumenta o risco, e abaixo de 1 diminui.

| Endereço | O que faz |
|---|---|
| `POST /previsoes` | Risco de um voo e o que pesou nele |
| `GET /rotas` | Rotas que podem ser consultadas, com filtro por empresa e origem |
| `GET /saude` | Diz se o serviço está de pé e até que mês vão os dados |

Se a data estiver longe demais para ter previsão do tempo, ou se o serviço de clima estiver fora do
ar, a API responde sem ela e avisa em `usou_previsao_do_tempo`. Painel, API e terminal usam
o mesmo código de previsão.

### Refazer tudo do zero

```bash
voos baixar      # cerca de 900 MB da ANAC e a previsão do tempo de 40 aeroportos
voos preparar    # limpa os voos e calcula os atributos
voos ajustar     # escolhe os parâmetros na validação
voos testar      # mede o modelo mês a mês
voos treinar     # treina o modelo final com todos os dados
voos reconstruir # refaz o acompanhamento dos meses passados
```

O download da previsão do tempo levou 12 minutos, porque respeita o limite do serviço gratuito. O
restante levou 13 minutos em um computador com 12 núcleos.

## Como funciona

```mermaid
flowchart LR
    A[ANAC<br/>voos previstos e realizados] --> C[DuckDB<br/>limpeza e atributos]
    B[Open-Meteo<br/>previsão da véspera] --> C
    C --> D[LightGBM<br/>ajuste, teste e treino]
    D --> E[modelos/]
    E --> F[Painel Streamlit]
    E --> G[API FastAPI]
    E --> H[voos prever]
```

| Arquivo | O que faz |
|---|---|
| `src/voos/fontes.py` | Baixa os dados, com novas tentativas e respeito ao limite de uso |
| `src/voos/limpeza.py` | Um registro por voo doméstico de passageiros realizado |
| `src/voos/atributos.py` | Os 39 atributos, com a mesma conta no treino e no uso |
| `src/voos/modelo.py` | LightGBM e as referências que ele precisa superar |
| `src/voos/avaliacao.py` | Ajuste, teste mês a mês, experimentos e intervalos |
| `src/voos/retreino.py` | Conferência do mês novo e comparação entre o modelo atual e o candidato |
| `src/voos/monitoramento.py` | O previsto contra o que aconteceu, mês a mês, e os alertas |
| `src/voos/previsao.py` | Risco de um voo futuro e o que pesou nele |
| `src/voos/api.py` | A API |
| `src/voos/painel/` | O painel |

## Retreino mensal

Quando a ANAC publica um mês novo, o GitHub Actions refaz o caminho inteiro sem ninguém pedir:

1. **Baixa tudo de novo**, porque a ANAC corrige meses antigos.
2. **Confere os dados.** Dias faltando, volume fora do normal ou falta de previsão do tempo param o
   processo antes do treino.
3. **Compara o modelo atual com um candidato** nos últimos 10 dias do mês novo, que nenhum dos dois
   viu. O modelo só é trocado se o candidato errar menos.
4. **Abre um PR** com a comparação e a decisão. Uma pessoa revisa e faz o merge, e o painel se
   atualiza.

Mesmo quando o modelo é mantido, o histórico de atrasos que ele consulta é atualizado. As decisões
ficam guardadas em `modelos/retreinos.json`, criado no primeiro retreino.

Para ensaiar sem esperar a ANAC, rode o workflow **Retreino mensal** com a opção *ensaio*: ele volta
o modelo um mês, trata o último mês como novo e mostra o relatório, sem abrir PR.

## Monitoramento

Um modelo publicado envelhece. A cada mês novo, a previsão é comparada com o que aconteceu, e o
resultado vai para o PR, para o painel (aba *Como ele está indo?*) e, se algo saiu do esperado, para
uma issue aberta automaticamente. Há dois alertas:

- o modelo **errou mais do que a consulta simples ao histórico**, e então não estaria valendo a pena;
- o **nível ficou errado**: previu 1,4 vez mais, ou menos, atrasos do que houve.

![Previsto e observado por mês, e a vantagem do modelo sobre o histórico](docs/acompanhamento.png)

Para ter com o que comparar, os 19 meses de abril de 2025 a outubro de 2026 foram reconstruídos,
cada um previsto por um modelo treinado só com o que já estava publicado. Isso mostrou o que o teste
de seis meses não mostrava:

- **O modelo ganha em 17 dos 19 meses.** Perde em agosto e, por muito pouco, em novembro de 2025. A
  primeira versão ganhava em 15.
- **O nível ainda escapa em meses atípicos.** Em dezembro de 2025 ele prevê 10,6% de atrasos, e houve
  15,6%. A primeira versão previa 8,3%.
- **O mês do ano ajuda, mas cobra um preço.** Com só um ou dois anos de cada mês no treino, ele
  exagerou em novembro de 2025: previu 10,1% porque o de 2024 tinha sido ruim, e houve 7,3%.

O vento e o mês do ano foram escolhidos olhando os meses até abril de 2026, e o limite de 1,4, todos
os 19. A prova deles são os próximos meses.

## Etapas

- [x] Modelo, teste mês a mês e painel local
- [x] **1. [Painel no ar](https://previsao-atraso-voos-gbcode98.streamlit.app)**: hospedagem gratuita, com link compartilhável para cada voo
- [x] **2. Retreino mensal**: o mês novo da ANAC entra sozinho, e o modelo só é trocado se melhorar
- [x] **3. Monitoramento**: o que foi previsto contra o que aconteceu, com aviso quando piorar
- [x] **4. API e Docker**: o modelo como serviço
- [ ] **5. Modelo melhor**: o vento e a época do ano já entraram; falta prever quanto o voo vai atrasar

## Limites

- **Cancelamentos ficam de fora.** O modelo responde "se o voo sair, sai atrasado?".
- Só entram voos domésticos com horário previsto no registro da ANAC.
- Os 40 maiores aeroportos têm previsão do tempo; nos demais, o modelo usa só o resto.
- O modelo foi treinado com a previsão de um dia antes. Para datas mais distantes a previsão do
  tempo erra mais, e o risco também. Depois de 14 dias, ele não usa o tempo.
- Em meses fora do padrão o nível geral escapa, como mostra o [monitoramento](#monitoramento).
- "O que pesou" mostra a conta do modelo, não a causa do atraso.

## Testes

```bash
pip install -e ".[painel,api,dev]"
pytest
```

Usam dados sintéticos no formato da ANAC, sem rede, e vão do CSV ao painel. No GitHub, um job
abre o painel com o modelo publicado no mesmo sistema da hospedagem, e outro constrói a imagem da
API e confere se o contêiner prevê o mesmo que o código.

## Fontes

- [Voo Regular Ativo (VRA)](https://www.gov.br/anac/pt-br/assuntos/dados-e-estatisticas/historico-de-voos)
  e lista de aeródromos públicos, da ANAC.
- [Open-Meteo](https://open-meteo.com/), dados sob licença CC BY 4.0, gratuito para uso não comercial.

O código está sob a licença MIT.
