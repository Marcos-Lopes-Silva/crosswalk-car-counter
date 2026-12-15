# crosswalk-car-counter

Conta quantos veículos cruzam uma faixa de pedestres e **quantos passam por cima de cada
listra branca**, usando um YOLO treinado para a câmera que detecta veículos **e as rodas deles**,
com rastreamento ByteTrack, API FastAPI e um dashboard web.

## Estrutura

```
configs/crosswalk.json   layout da faixa: polígono da faixa + um polígono por listra
configs/bytetrack.yaml   parâmetros do rastreador (inclui a margem de associação por classe)
data/                    vídeos de entrada (ignorado no git)
models/                  pesos .pt treinados (ignorado no git)
datasets/                dataset gerado para o treino (ignorado no git)
src/
  config.py              configurações via variáveis CCC_* / arquivo .env
  geometry.py            Zone / CrosswalkLayout (carrega e reescala o layout)
  ground.py              plano do chão a partir das listras; rodas do lado oposto à câmera
  detector.py            YOLO + ByteTrack -> Detection(track_id, classe, bbox, rodas)
  tracker.py             histórico dos tracks (classe estável, rodas ocultas, veículos parados)
  counter.py             regras de contagem (total, por classe, por listra)
  visualization.py       desenho das anotações no frame
  pipeline.py            thread: vídeo -> detecção -> contagem -> JPEG
  main.py                app FastAPI (API + stream MJPEG + dashboard)
  static/                dashboard (HTML/CSS/JS puro)
tools/
  calibrate.py           desenha o layout da faixa clicando sobre um frame
  build_dataset.py       gera o dataset de veículos e rodas a partir dos vídeos
  train.py               treina o modelo e salva em models/crosswalk_yolo.pt
tests/                   testes da lógica de contagem (não precisam do YOLO)
```

## Como funciona

### Detecção

Um único modelo YOLO, treinado com frames da própria câmera, detecta cinco classes:
`car`, `motorcycle`, `bus`, `truck` e `wheel`. Os veículos vão para o ByteTrack; cada roda é
associada ao veículo em cuja parte inferior ela está (quando há sobreposição, vence o veículo
cuja base está mais próxima da base da roda).

- O rastreador associa as caixas ampliadas em 60% de cada lado para motos (`class_buffers` em
  `configs/bytetrack.yaml`). A 7 fps uma moto anda quase o próprio tamanho entre dois frames e,
  sem isso, o track nunca era confirmado, principalmente nas motos que vêm no sentido contrário.
  Os demais veículos não usam margem, para não trocar o ID de carros que se cruzam.
- A caixa usada para as rodas e para a contagem é sempre a detectada no frame, não a prevista
  pelo rastreador.

- A classe de cada veículo é decidida por votação ao longo do track (ponderada pela confiança),
  o que evita que um caminhão vire "carro" por alguns frames.
- Se uma roda some (encoberta por outro veículo, por exemplo), a última posição relativa dela
  dentro da caixa do veículo é reaproveitada.
- Sem modelo treinado (ou com um modelo COCO), o sistema funciona com uma estimativa das rodas
  pela base da caixa.

### Rodas do lado oposto à câmera

A câmera só vê um lado do veículo. As listras são pintadas paralelas ao tráfego e igualmente
espaçadas, então os polígonos delas definem uma homografia da imagem para o plano do chão
(`src/ground.py`). Nesse plano, a roda escondida de cada eixo fica a uma bitola de distância da
roda visível, na direção transversal às listras, do lado mais longe da câmera. Essas rodas
aparecem como círculos laranja no vídeo e contam nas listras como as demais.

- Bitolas usadas: carro 1,55 m, caminhão 2,0 m, ônibus 2,1 m; motos não recebem roda estimada.
- `stripe_pitch_m` no `configs/crosswalk.json` é a distância entre os centros de duas listras
  vizinhas (1,0 m nesta faixa: listras de 0,40 m com vãos de 0,60 m, conferido pela proporção
  da tinta na imagem). Ajuste se recalibrar outra faixa.
- O mesmo plano descarta "rodas" que não estão no chão junto com as outras do veículo, como
  logotipos redondos em baús de caminhão.
- A estimativa só é feita perto da faixa, onde a homografia é confiável. Desative com
  `CCC_FAR_WHEELS=false`.

### Contagem

- **Ponto de contato:** centro da base de cada roda, um pouco acima da borda da caixa
  (`contact_lift`).
- **Por listra:** o trajeto de cada roda entre dois frames é ligado por um segmento; se o
  segmento passa pelo polígono de uma listra, o veículo conta naquela listra, no máximo uma vez
  por listra. Isso evita perder a passagem de veículos rápidos por cima de listras finas.
- **Total:** cada veículo conta uma vez quando uma roda entra na área da faixa (envoltória da
  faixa e de todas as listras).
- **Veículos parados:** se a base do veículo fica dentro de 20% da altura dele por
  `CCC_STATIONARY_SECONDS` segundos, ele é marcado como parado: sai do "em cena", não gera
  contagem e aparece em cinza no vídeo. Volta a contar quando se desloca de novo. Um track novo
  que surge no lugar de um veículo parado (depois de ser encoberto) já nasce parado.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # e ajuste CCC_VIDEO_SOURCE
```

Para GPU, instale o PyTorch com CUDA antes (https://pytorch.org) e use `CCC_DEVICE=0`.

| Variável                  | Padrão                     | Descrição                                   |
|---------------------------|----------------------------|---------------------------------------------|
| `CCC_VIDEO_SOURCE`        | `data/exemplo.mp4`         | arquivo, URL RTSP ou índice da webcam       |
| `CCC_MODEL_PATH`          | `models/crosswalk_yolo.pt` | cai para `yolo11n.pt` se o arquivo não existir |
| `CCC_CONF`                | `0.3`                      | confiança mínima dos veículos               |
| `CCC_WHEEL_CONF`          | `0.35`                     | confiança mínima das rodas                  |
| `CCC_IMGSZ`               | `960`                      | tamanho de entrada da rede                  |
| `CCC_STATIONARY_SECONDS`  | `3`                        | tempo sem se mover para considerar parado   |
| `CCC_TRACKER`             | `configs/bytetrack.yaml`   | configuração do rastreador                  |
| `CCC_FAR_WHEELS`          | `true`                     | estima as rodas do lado oposto à câmera     |
| `CCC_DEVICE`              | automático                 | `cpu`, `0`, ...                             |

## 1. Calibrar a faixa

```bash
python tools/calibrate.py --source data/seu_video.mp4
```

Clique os vértices da faixa inteira e tecle ENTER; depois desenhe cada listra (ENTER após
cada uma), na ordem em que quer numerá-las. `s` salva em `configs/crosswalk.json`.
Use o `z` para desfazer.

## 2. Treinar o modelo de veículos e rodas

O dataset é rotulado automaticamente a partir de vídeos da câmera:

1. um YOLO pequeno varre cada vídeo e escolhe frames com veículos em movimento, priorizando
   motos, ônibus e caminhões; o trecho final de cada vídeo fica para validação;
2. o `yolo11x` (COCO) rotula os veículos;
3. o OWLv2 (detector de vocabulário aberto) rotula as rodas, e só ficam as rodas que pertencem
   a algum veículo, pelas mesmas regras usadas em tempo de execução.

```bash
pip install -r requirements-train.txt
python tools/build_dataset.py --source data/teste.mp4 --frames 550
python tools/build_dataset.py --source data/outro_dia.mp4 data/noite.mp4 --frames 130
python tools/train.py
```

`--frames` é a cota por vídeo. Os arquivos de cada vídeo levam o nome dele como prefixo, então
dá para acrescentar vídeos novos a um dataset existente: os frames já rotulados são reaproveitados.

Em CPU cada época leva cerca de 9 minutos. Se o treino for interrompido, continue de onde
parou com `python tools/train.py --resume`. Evite `--cache ram` em máquinas com 16 GB ou menos.

Os resultados brutos dos professores ficam em `datasets/crosswalk/cache`; para testar outros
limiares sem rodar os modelos de novo use `python tools/build_dataset.py --relabel --wheel-conf 0.2`.
O melhor peso é copiado para `models/crosswalk_yolo.pt`, que o servidor usa automaticamente.

## 3. Rodar o servidor

```bash
uvicorn src.main:app --reload
```

- Dashboard: http://localhost:8000
- Docs da API: http://localhost:8000/docs

| Endpoint            | Descrição                                          |
|---------------------|----------------------------------------------------|
| `GET /api/counts`   | total, por classe, por listra, eventos recentes, FPS, veículos em movimento e parados |
| `GET /api/layout`   | polígonos em uso (já reescalados para o vídeo)     |
| `POST /api/reset`   | zera as contagens                                  |
| `GET /video_feed`   | stream MJPEG do vídeo anotado                      |
| `GET /health`       | status do pipeline                                 |

## Executável para Windows

```bash
pip install pyinstaller
python tools/build_exe.py
```

O resultado fica em `dist/CrosswalkCarCounter/`, uma pasta com o `.exe` e
`_internal/`. Distribua a pasta inteira. Ao lado do `.exe` ficam `configs/`,
`models/`, `data/` e `.env`, que podem ser editados sem recompilar. O
executável sobe o servidor e abre o dashboard no navegador. `CCC_PORT`,
`CCC_HOST` e `CCC_OPEN_BROWSER=false` alteram esse comportamento.

## Testes

```bash
pytest
```

## Próximos passos sugeridos

- Persistir as contagens (SQLite) com série temporal por hora.
- Separar sentido de travessia (usando a trilha do track).
- Revisar manualmente uma amostra dos rótulos automáticos para refinar o modelo.
