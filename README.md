# AutoSub Sync

Sincronizador automático de legendas para **Stremio** e **MPV**, **100% stateless (sem banco de dados e sem PyTorch)**.

Combina três módulos enxutos:

- **`core/`**: extrai áudio via `ffmpeg` (pipe PCM em memória, 16 kHz mono + passa-banda 300–3400 Hz), detecta fala humana com **Silero VAD em ONNX** (funciona em qualquer idioma: PT-BR, inglês, etc.), calcula o atraso por **correlação cruzada via FFT (`scipy`)** com detecção de *framerate drift* (`23.976 ↔ 25 fps`) e normaliza encoding (`Windows-1252` / `ISO-8859-1` → `UTF-8`).
- **`local_agent/`**: ponte em tempo real para **Stremio Desktop + MPV** via JSON IPC (`mpv`), com fallback automático de janela (`60s → 180s`), re-sync periódico para cortes de comercial/seeks, atalho de teclado (`F9`), botão web manual local (`http://127.0.0.1:8765`), além de CLI offline (`sync`) e monitor de pasta (`watch`).
- **`cloud_addon/`**: Addon Stremio **stateless** em **FastAPI** (sem banco, ONNX, SciPy ou FFmpeg no container), com CORS liberado, provedor zero-config (`opensubtitles-v3.strem.io`) + suporte opcional a **SubDL** e **OpenSubtitles REST v1**, *Fuzzy Release Matcher* e conversão UTF-8 em memória.

---

## Como funciona a sincronização

### Motor de áudio (`core/` + `local_agent/`)

```mermaid
flowchart LR
    A["Vídeo / Stream Stremio"] --> B["FFmpeg (PCM 16 kHz mono + 300–3400 Hz)"]
    B --> C["Silero VAD (ONNX)\nLinha do tempo de fala"]
    S["Legenda (.srt/.ass/.vtt)"] --> D["Normalização UTF-8 +\nLinha do tempo de falas"]
    C --> E["Correlação cruzada FFT (SciPy)"]
    D --> E
    E --> F["Offset (ms) + Scale (fps)\n+ Confiança (z-score)"]
    F --> G["MPV sub-delay ao vivo\nou .synced.srt em disco"]
```

1. **Extração leve de áudio:** o `ffmpeg` lê apenas a janela necessária (padrão `60s` perto do ponto atual de reprodução; em arquivos locais, amostragem dupla em ~10% e ~85% para detectar *framerate drift*).
2. **Detecção de fala (VAD):** o **Silero VAD** em ONNX gera uma série binária (fala vs. silêncio) a cada 10 ms — agnóstico de idioma.
3. **Alinhamento por FFT:** compara a linha do tempo de fala do áudio com a da legenda via correlação cruzada FFT e mede a confiança (*z-score*).
4. **Fallback automático:** se a janela de `60s` tiver confiança `< 3.5` (comum em cenas silenciosas ou sitcoms com risadas de fundo), o agente expande automaticamente para `180s` antes de decidir aplicar.
5. **Re-sync contínuo (cortes de comercial):** no modo `--watch`, o agente monitora o MPV e reavalia a cada `120s` (ou após *seek* > 30s), atualizando `sub-delay` suavemente apenas quando o desvio passar de `250ms`.

### PC (MPV ao vivo) vs. Smart TV / Stremio Web

| Recurso | PC (Stremio + MPV) | Smart TV / Web (Cloud Addon) |
| --- | :---: | :---: |
| Escolha da melhor release (*Fuzzy Release Matcher*) | Sim | Sim |
| Conversão automática para UTF-8 (acentos PT-BR) | Sim | Sim |
| Análise de áudio ao vivo (Silero VAD + FFT) | Sim | Não (TV não roda FFmpeg/VAD) |
| Re-sync automático em cortes de comercial + botão manual / `F9` | Sim | Não |

---

## Pré-requisitos

- **Python 3.11 – 3.13** (recomendado: 3.12 via `uv`)
- **FFmpeg** (`ffmpeg` e `ffprobe` no `PATH`) — necessário apenas para `core` / `local_agent`
- **MPV** (opcional, para sincronia ao vivo no desktop)

## Instalação

```bash
git clone https://github.com/philipecerqueira/autosub-sync.git
cd autosub-sync
cp .env.example .env

# Instala tudo (core + local_agent + cloud_addon + testes)
uv sync --python 3.12 --extra all
```

> Para rodar **somente o servidor do Addon na nuvem** (sem `onnxruntime`, `scipy` nem `ffmpeg`), basta `uv sync --extra cloud` ou usar o `Dockerfile` incluído.

---

## 1. Sincronia ao vivo no Stremio Desktop + MPV

Como o Stremio Desktop não repassa legendas de addons para players externos, o `autosub-sync mpv` consegue **baixar, anexar e sincronizar** a legenda automaticamente no MPV usando o stream local do Stremio (`http://127.0.0.1:11470/...`).

### Passo 1: Configurar o MPV com IPC e atalho manual

Adicione ao `~/.config/mpv/mpv.conf`:

```ini
input-ipc-server=/tmp/mpvsocket
cache=yes
demuxer-max-bytes=150MiB
```

Opcional — adicione ao `~/.config/mpv/input.conf` para disparar a sincronia manual com **1 tecla (`F9`)** direto no player:

```ini
F9 run "/caminho/para/autosub-sync/.venv/bin/autosub-sync" "mpv"
```

### Passo 2: Abrir o vídeo do Stremio no MPV

- **Player externo padrão:** no Stremio Desktop, inicie o vídeo e clique em **Assistir no Player Externo (MPV)**.
- **Dica para Stremio Flatpak (Linux):** clique no botão `...` no canto inferior direito do player → **Copy stream link** e abra no terminal:
  ```bash
  mpv "http://127.0.0.1:11470/SEU-HASH/0?"
  ```

### Passo 3: Sincronizar (automático + manual)

- **Baixar legenda pelo IMDb ID, anexar no MPV e sincronizar:**
  ```bash
  # Filme em PT-BR (ex: Matrix)
  uv run autosub-sync mpv --imdb tt0133093 --lang pob

  # Série em inglês (temporada 2, episódio 11)
  uv run autosub-sync mpv --imdb tt31589662:2:11 --media-type series --lang eng
  ```
- **Se você já carregou/arrastou um `.srt` no MPV:**
  ```bash
  uv run autosub-sync mpv
  ```
- **Modo contínuo + botão manual no navegador (recomendado para séries com cortes de comercial):**
  ```bash
  uv run autosub-sync mpv --watch
  ```
  Isso mantém o MPV sincronizado automaticamente a cada `120s` (ou após *seeks*), e abre uma página local minimalista em **`http://127.0.0.1:8765`** com o botão **"Sincronizar agora"** para ajuste manual com 1 clique.
  - Flags úteis: `--resync-interval 120` (`0` desativa re-sync periódico), `--ui-port 8765` (`0` desativa a página web), `--window 60` (expande para `180s` automaticamente se a confiança ficar baixa).

> Se houver apenas atraso fixo, o agente ajusta `sub-delay` ao vivo no MPV. Se detectar *framerate drift* (`scale != 1.0`), gera um `.srt` temporário reescalado e carrega via `sub-add`.

---

## 2. Addon no Stremio (Desktop, Web, TV e Celular)

O `cloud_addon` é **100% stateless** e já vem configurado com o provedor público `opensubtitles-v3.strem.io` — **não precisa de API Key nem banco de dados**.

### Rodar localmente

```bash
uv run autosub-sync serve --host 0.0.0.0 --port 8000
```

Verifique:
- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/manifest.json`

### Instalar no Stremio

- **Pela tela de configuração (recomendado — escolha até 3 idiomas em ordem de prioridade):**
  1. Abra `http://127.0.0.1:8000` (local) ou `https://SEU-DOMINIO` (nuvem) no navegador.
  2. Selecione até **3 idiomas** em ordem de prioridade (se não houver legenda no 1º, entra o 2º, depois o 3º).
  3. Clique em **Instalar no Stremio** (ou **Abrir no Stremio Web** / **Copiar URL do Manifest**).
- **Direto pelo link padrão:**
  - Cole `http://127.0.0.1:8000/manifest.json` (local) ou `https://SEU-DOMINIO/manifest.json` (nuvem/TV/Celular — exige HTTPS) em **Addons → + Add Addon** na sua conta Stremio (a instalação sincroniza automaticamente entre PC, TV e Celular).

> **Dica:** para trocar a ordem dos idiomas depois, clique em **Configure** no addon dentro do Stremio e instale a nova URL (caso o Stremio Desktop/TV mantenha o nome/configuração antiga em cache, remova a instalação anterior antes de reinstalar).

---

## 3. Uso Offline (CLI e Monitor de Pasta)

### Sincronizar um par de arquivos manualmente

```bash
uv run autosub-sync sync filme.mkv legenda.srt
# Gera legenda.synced.srt (UTF-8) usando amostragem dupla (~10% e ~85%)
```

> Na primeira execução com `--vad silero`, o modelo `silero_vad.onnx` (~2 MB) é baixado automaticamente para `~/.cache/autosub-sync/silero_vad.onnx`.

### Monitorar pasta de downloads

```bash
uv run autosub-sync watch ~/Downloads
```

Sempre que um par `filme.mkv` + `filme.srt` aparecer na pasta, o watcher gera `filme.synced.srt` automaticamente.

---

## 4. Privacidade e Dados

O **AutoSub Sync** foi projetado para operar **sem armazenar dados de usuários**:

- **Zero banco de dados:** não salvamos contas, histórico de reprodução, IPs, preferências pessoais ou arquivos de legenda em disco/banco no servidor.
- **Processamento 100% em memória temporária:** a busca, o ranqueamento (*Fuzzy Release Matcher*), a conversão UTF-8 e a sincronização acontecem **em tempo real** na memória durante a requisição e são descartados imediatamente ao finalizar.
- **Sincronia de áudio local:** no modo MPV/CLI, toda análise de áudio (FFmpeg + Silero VAD) roda exclusivamente na sua máquina — nenhum trecho de áudio é enviado para servidores externos.

---

## 5. Deploy em Container (Self-Host / Nuvem)

Como o `cloud_addon` é **stateless** (sem banco de dados) e o `Dockerfile` instala apenas `.[cloud]` (sem PyTorch, ONNX, SciPy ou FFmpeg), você pode hospedá-lo em qualquer ambiente compatível com containers HTTP/HTTPS (PaaS, VPS, Docker próprio ou provedor de nuvem de sua escolha):

```bash
docker build -t autosub-sync-addon .
docker run -p 8000:8000 \
  -e PORT=8000 \
  -e ADDON_PUBLIC_URL=https://seu-dominio.com \
  -e AUTOSUB_SIGNING_SECRET=troque-por-uma-chave-aleatoria \
  -e SUBTITLE_LANGUAGES=pob,por,eng \
  autosub-sync-addon
```

Variáveis de ambiente principais:
- `PORT`: porta HTTP escutada pelo servidor (padrão `8000`).
- `ADDON_PUBLIC_URL`: URL pública HTTPS usada nos links de download das legendas.
- `AUTOSUB_SIGNING_SECRET`: segredo fixo usado para assinar os links `/download/...` (recomendado definir um valor fixo em produção).
- `SUBTITLE_LANGUAGES`: idiomas preferidos separados por vírgula (padrão `pob,por,eng`).

---

## 6. Rodar os Testes

```bash
uv run pytest -v
```
