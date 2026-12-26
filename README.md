# Meu voo vai atrasar?

[![CI](https://github.com/gbcode98/previsao-atraso-voos/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gbcode98/previsao-atraso-voos/actions/workflows/ci.yml)

Modelo de machine learning que estima, cerca de um dia antes, a chance de um voo doméstico no
Brasil sair com **mais de 30 minutos de atraso** e, se atrasar, a de passar de 1 e de 2 horas. Usa
2,2 milhões de voos da ANAC e a previsão do tempo do Open-Meteo. Tudo é gratuito, sem chave e sem
cadastro.

**[Abrir o painel e consultar um voo](https://previsao-atraso-voos-gbcode98.streamlit.app)**
(se ele estiver dormindo, clique para acordar e espere um pouco)

![Painel com o risco de um voo, o risco por horário e a chance de o atraso ser longo](docs/meu-voo.png)

"Baixo", "médio" e "alto" comparam o voo com a média recente do país: menos de 0,8 vez, até 1,5 vez e
daí para cima. No teste, atrasaram 4%, 9% e 18% dos voos de cada faixa.

## Resultado

Teste com 393 mil voos de maio a outubro de 2026, que o modelo não viu:

| Previsão | ROC AUC | Atrasos entre os 10% de maior risco |
|---|---|---|
| Mesma taxa para todos | – | 7,9% (a média) |
| Consulta ao histórico da mesma empresa, rota e horário | 0,636 | 14,9% |
| Regressão logística | 0,654 | 17,4% |
| **LightGBM (modelo final)** | **0,680** | **19,8%** |

ROC AUC é a chance de o modelo dar um risco maior ao voo que atrasou do que ao que não atrasou, num par
sorteado: 0,5 é acaso, e 1, acerto total.

- O ganho de ROC AUC sobre a consulta ao histórico fica entre 0,029 e 0,057 (intervalo de 95%, com
  sorteio por dia) e aparece nos seis meses. Olhando mais para trás, porém, há meses em que ele
  perde: veja [Monitoramento](#monitoramento).
- As probabilidades ficam perto do que acontece, um pouco abaixo: no décimo de maior risco, a previsão
  média foi 18,6% e atrasaram 19,8%.
- **É um modelo útil, não uma bola de cristal.** Ele separa voos de risco baixo e alto, mas mesmo
  entre os de maior risco cerca de quatro em cada cinco não atrasam. Boa parte dos atrasos
  nasce no próprio dia (manutenção, tripulação, avião que chegou tarde) e ninguém sabe na véspera.

![Calibração do modelo e comparação mês a mês com o histórico](docs/confianca.png)

### Se atrasar, será muito?

Prever os minutos quase não ganhava de responder sempre a mediana, então o modelo responde outra
pergunta: se o voo atrasar, qual a chance de passar de 1 hora e de 2 horas? Entre os 30.990 voos do
teste que atrasaram:

| | Passaram de 1 h | Passaram de 2 h |
|---|---|---|
| Todos os atrasados | 36,3% | 11,0% |
| Os 10% de maior chance, pela regressão logística | 49,7% | 21,7% |
| **Os 10% de maior chance, pelo LightGBM** | **53,3%** | **24,7%** |

Ele erra menos do que dizer sempre a média, e menos do que a regressão logística, nos seis meses. São
dois modelos em cadeia: um diz se o atraso passa de 1 hora, e o outro, se um que passou de 1 hora
chega a 2. Assim, a chance de 2 horas nunca sai maior que a de 1.

Um padrão que aparece nos dados: quem sai entre 5h e 7h raramente atrasa (3% dos voos), mas, quando
atrasa, mais da metade passa de 1 hora.

## O cuidado principal: só usar o que se sabia antes do voo

É fácil chegar a uma nota alta com informação que não existiria na hora de prever. Aqui, um voo do
mês M só enxerga:

| Informação | Até quando |
|---|---|
| Empresa, rota, horário, feriados | Estão na passagem e no calendário |
| Histórico de atrasos | Mês **M-2**, o último que a ANAC garantidamente já publicou |
| Tempo | A **previsão feita um dia antes** de cada hora, não o tempo que fez |

O teste repete o uso real: para prever cada mês, o modelo é treinado de novo só com o que já estava
publicado. As escolhas usaram só meses anteriores ao teste: os parâmetros, de janeiro a abril de 2026;
os atributos novos e os modelos do tamanho do atraso, de abril de 2025 a abril de 2026.

Um teste automático protege essa regra: ele inverte todos os atrasos ainda não publicados e exige
que os atributos do voo não mudem.

### O que os experimentos mostraram

| Mudança | ROC AUC | Diferença para o modelo (IC de 95%) |
|---|---|---|
| Sem previsão do tempo | 0,662 | perde de 0,005 a 0,032 |
| Sem histórico de atrasos | 0,671 | perde de 0,006 a 0,012 |
| Com os atrasos de 8 a 2 dias antes | 0,682 | nenhuma clara (de -0,002 a +0,005) |

A previsão do tempo é o que mais ajuda, sobretudo nos voos que saem de São Paulo ou Campinas ou
chegam lá: o ROC AUC sobe de 0,655 para 0,679. Nos demais, sobe de 0,627 para 0,639.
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
| **Atual** | **0,680** | **19,8%** |

O ganho fica entre 0,002 e 0,009 (IC de 95%). Aparece nos seis meses, mas em agosto é quase zero.

Na validação, três ideias não trouxeram ganho a mais e ficaram de fora: treinar também com 2022 e
2023, usar o tempo nas bases de cada empresa e dar mais peso aos meses recentes.

### Os cinco voos que ensinaram a coisa errada

Conferindo a previsão de um voo comum, para dali a três semanas, o modelo disse que, se atrasasse,
teria 65% de chance de passar de 1 hora. A média é 39%.

A causa: o download do tempo parava à meia-noite UTC, 21h em Brasília. Dos quase 2 milhões de voos do
treino, só os 148 da última noite estavam sem o tempo de São Paulo. Cinco deles atrasaram, quatro por
mais de 1 hora, e o modelo aprendeu que "sem previsão do tempo" quer dizer "atraso longo". É a situação
de toda data distante. O risco de atraso errava para o outro lado: sem o tempo, outubro de 2026 dava 6,7%
em média, contra 8,0% sem esses voos no treino.

As métricas não mostravam nada, porque no teste quase todo voo tem previsão do tempo. A correção:

- o download cobre também o dia seguinte ao fim do mês;
- 10% dos voos do treino ficam sem o tempo, de propósito, para o modelo aprender a responder sem ele;
- o teste mede também esse caso, e um teste automático refaz o defeito e exige que ele não volte.

O mesmo voo agora recebe 39%. Com data distante, o ROC AUC é 0,661, o mesmo nível de um modelo treinado
só para isso (0,662).

### Qual o melhor dia para voar?

O painel compara duas semanas de voos da mesma rota, dia por dia e hora por hora. Duas perguntas
precisavam de resposta antes: a previsão do tempo serve com tantos dias de antecedência? E seguir a
sugestão evita atrasos?

![Calendário com o risco em cada dia e hora das próximas duas semanas](docs/calendario.png)

**Até quando o tempo ajuda.** O modelo aprende com a previsão da véspera. Para medir o resto, os voos do
teste foram previstos com 49 previsões antigas, feitas de 1 a 14 dias antes, do mesmo modelo
de tempo que o painel recebe (ROC AUC):

| Dias antes do voo | Com a previsão do tempo | Sem ela |
|---|---|---|
| 1 a 3 | **0,674** | 0,660 |
| 4 a 7 | **0,670** | 0,661 |
| 8 a 10 | 0,662 | 0,661 |
| 11 a 14 | 0,653 | **0,661** |

De 11 dias em diante ela atrapalha: o modelo confia numa chuva que não vem. O painel e a API usavam
o tempo até 14 dias e agora param em 10. Pelo log loss, o ganho é claro até 3 dias e a perda, a partir de
11; no meio, o intervalo de 95% inclui o zero. O limite foi escolhido olhando estes mesmos meses.

**Se vale seguir a sugestão.** Cada previsão antiga faz o papel de alguém consultando as duas semanas
seguintes de uma rota:

| O que a pessoa troca | Atrasos escolhendo ao acaso | Atrasos na opção de menor risco |
|---|---|---|
| Só o dia | 8,0% | 6,6% |
| Só a hora, no mesmo dia | 8,9% | 4,8% |
| O dia e a hora | 7,9% | 4,4% |

Trocar a hora ajuda quase três vezes mais do que trocar o dia. As linhas partem de taxas diferentes
porque só entram rotas com opções para comparar: 7 dias, 4 horas ou 20 combinações.

## Como rodar

Precisa de Python 3.12 ou mais novo.

```bash
git clone https://github.com/gbcode98/previsao-atraso-voos.git
cd previsao-atraso-voos
pip install -e ".[painel]"
voos painel
```

O modelo treinado está no repositório, então o painel abre sem baixar os dados. Pelo terminal
(siglas ICAO, as mesmas da ANAC, e hora local da origem):

```bash
voos prever GLO SBFL SBGR 2027-05-14T18:30
```

### Como serviço (API)

```bash
docker build -t voos-api .
docker run -p 8000:8000 voos-api
```

Ou, sem Docker: `pip install -e ".[api]"` e `voos api`. A documentação interativa fica em
<http://localhost:8000/docs>. Para prever um voo (troque a data por uma entre hoje e 180 dias à frente):

```bash
curl -X POST http://localhost:8000/previsoes -H "Content-Type: application/json" \
  -d '{"empresa": "GLO", "origem": "SBFL", "destino": "SBGR", "partida": "2027-05-14T18:30:00"}'
```

A resposta, com o modelo de outubro de 2026:

```json
{
  "risco": 0.0888,
  "se_atrasar": {"mais_de_1h": 0.3875, "mais_de_2h": 0.1175},
  "media_recente": 0.0788,
  "usou_previsao_do_tempo": false,
  "motivos": [
    {"grupo": "Horário", "fator": 1.28},
    {"grupo": "Aeroportos", "fator": 1.201},
    "..."
  ],
  "dados_ate": "2026-10"
}
```

Fator acima de 1 aumenta o risco, e abaixo de 1 diminui. `se_atrasar` só vale para o caso de o voo
atrasar: não é a chance de qualquer voo passar de 1 ou 2 horas.

| Endereço | O que faz |
|---|---|
| `POST /previsoes` | Risco de um voo, o tamanho provável do atraso e o que pesou no risco |
| `GET /rotas` | Rotas que podem ser consultadas, com filtro por empresa e origem |
| `GET /saude` | Diz se o serviço está de pé e até que mês vão os dados |

Se a data estiver longe demais para ter previsão do tempo, ou se o serviço de clima estiver fora do
ar, a API responde sem ela e avisa em `usou_previsao_do_tempo`. Painel, API e terminal usam
o mesmo código de previsão.

### Refazer tudo do zero

```bash
voos baixar       # cerca de 900 MB da ANAC e a previsão do tempo de 40 aeroportos
voos preparar     # limpa os voos e calcula os atributos
voos ajustar      # escolhe os parâmetros na validação
voos testar       # mede o modelo mês a mês
voos antecedencia # mede o modelo de 1 a 14 dias antes do voo
voos treinar      # treina o modelo final com todos os dados
voos reconstruir  # refaz o acompanhamento dos meses passados
```

O download da previsão do tempo levou 12 minutos, porque respeita o limite do serviço gratuito. O
restante levou 13 minutos em um computador com 12 núcleos. O `antecedencia` baixa mais 49 previsões e leva
uns 7 minutos.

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
| `src/voos/tamanho.py` | Se atrasar, a chance de passar de 1 e de 2 horas |
| `src/voos/avaliacao.py` | Ajuste, teste mês a mês, experimentos e intervalos |
| `src/voos/antecedencia.py` | Até quantos dias antes o tempo ajuda, e se vale trocar o dia ou a hora |
| `src/voos/retreino.py` | Conferência do mês novo e comparação entre o modelo atual e o candidato |
| `src/voos/monitoramento.py` | O previsto contra o que aconteceu, mês a mês, e os alertas |
| `src/voos/previsao.py` | Risco e tamanho do atraso de um voo futuro, e o que pesou no risco |
| `src/voos/api.py` | A API |
| `src/voos/painel/` | O painel: a página, os gráficos, os cartões e as cores dos temas claro e escuro |

## Retreino mensal

Quando a ANAC publica um mês novo, o GitHub Actions refaz o caminho inteiro sem ninguém pedir:

1. **Baixa tudo de novo**, porque a ANAC corrige meses antigos.
2. **Confere os dados.** Dias faltando, volume fora do normal ou falta de previsão do tempo param o
   processo antes do treino.
3. **Compara o modelo atual com um candidato** nos últimos 10 dias do mês novo, que nenhum dos dois
   viu. O modelo só é trocado se o candidato errar menos. Quem decide é o modelo de risco; os do
   tamanho do atraso são trocados junto, e a comparação deles também vai no PR.
4. **Abre um PR** com a comparação e a decisão. Uma pessoa revisa e faz o merge, e o painel se
   atualiza. Ele percebe sozinho que os arquivos mudaram e recarrega o código e o modelo, sem precisar
   ser reiniciado.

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

- **O modelo ganha em 17 dos 19 meses.** Perde em agosto e, por muito pouco, em julho de 2025. A
  primeira versão ganhava em 15.
- **O nível ainda escapa em meses atípicos.** Em dezembro de 2025 ele prevê 10,9% de atrasos, e houve
  15,6%. A primeira versão previa 8,3%.
- **O mês do ano ajuda, mas cobra um preço.** Com só um ou dois anos de cada mês no treino, ele
  exagerou em novembro de 2025: previu 10,1% porque o de 2024 tinha sido ruim, e houve 7,3%.
- **O tamanho do atraso é mais estável.** Os dois modelos ganham de dizer sempre a média nos 19 meses.

O vento e o mês do ano foram escolhidos olhando os meses até abril de 2026, e o limite de 1,4, todos
os 19. A prova deles são os próximos meses.

## Etapas

- [x] Modelo, teste mês a mês e painel local
- [x] **1. [Painel no ar](https://previsao-atraso-voos-gbcode98.streamlit.app)**: hospedagem gratuita, com link compartilhável para cada voo
- [x] **2. Retreino mensal**: o mês novo da ANAC entra sozinho, e o modelo só é trocado se melhorar
- [x] **3. Monitoramento**: o que foi previsto contra o que aconteceu, com aviso quando piorar
- [x] **4. API e Docker**: o modelo como serviço
- [x] **5. Modelo melhor**: o vento, a época do ano e, se atrasar, a chance de passar de 1 e de 2 horas
- [x] **6. Painel novo**: a resposta em destaque, as siglas da passagem, tema escuro e versão para celular
- [x] **7. Melhor dia para voar**: duas semanas de voos lado a lado, e até quando a previsão do tempo ajuda

## Limites

- **Cancelamentos ficam de fora.** O modelo responde "se o voo sair, sai atrasado?".
- Só entram voos domésticos com horário previsto no registro da ANAC.
- Os 40 maiores aeroportos têm previsão do tempo; nos demais, o modelo usa só o resto.
- O modelo foi treinado com a previsão de um dia antes. Para datas mais distantes a previsão do
  tempo erra mais, e o risco também. Depois de 10 dias, ele não usa o tempo.
- O calendário mostra as horas em que a empresa voou a rota nos últimos três meses. Nem toda hora tem
  voo todo dia.
- O painel e a API vão até 180 dias à frente: depois disso, as rotas e o histórico já mudaram demais.
- O tamanho do atraso é uma chance entre os voos que atrasam, não uma previsão de minutos.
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

- [OurAirports](https://ourairports.com/data/), domínio público: as siglas da passagem (GRU, no lugar
  de SBGR).
- [B612](https://github.com/polarsys/b612), a fonte dos títulos, criada para as telas de cabine da
  Airbus. Licença SIL OFL 1.1.

O código está sob a licença MIT.
