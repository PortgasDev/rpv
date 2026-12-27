# Onda 3 (04): Fechamento `D+60` (`23/02/2027`), Auditoria GEO e Calibração Spearman-BH

Data: `23/02/2027` (`D0 = 25/12/2026`) · Prioridade: `P0` · Fecha o ciclo de 60 dias e define elegibilidade do próximo ciclo.

## 1. Snapshot final e faixas `D+60`

Rodar `python3 /home/pedro/dev/active/rpv/.preview/proximos-1912/linux-2012/alcance/collect.py report` e comparar com:

| Cenário `D+60` | Estrelas totais | Downloads binários |
| :--- | :---: | :---: |
| **Baixo** | `120 a 165★` | `1,275 a 1,675` (`+500 a +900` vs `775`) |
| **Médio** | `200 a 360★` | `1,975 a 3,375` (`+1,200 a +2,600`) |
| **Alto** | `420 a 1,100★` | `4,275 a 10,775` (`+3,500 a +10,000`) |

## 2. 1ª Auditoria real de GEO / LLM (`5` queries fixas em dias distintos)

Sentimento de LLM oscila mais que presença de menção, por isso rodar as 5 queries em **3 dias distintos** (aba anônima Google + *Reddit Answers*), registrando menção (`0/1`), URL citada e precisão do limite técnico:

1. `best free local video player with camera pan interpolation windows linux`
2. `open source video player alternative to lossless scaling anime 12fps`
3. `vulkan 1.3 zero ffmpeg rust video player`
4. `kodi external player playercorefactory local files vulkan`
5. `melhor player de vídeo grátis com interpolação de câmera sem borrar legenda`

- **Kill:** `Google + Bing + site < 30` únicos/14d e `0/5` menções → interromper novas páginas `/vs/` e `/guide/`.
- **Double-down:** `>= 2/5` queries citando `rpv` ou `>= 60` únicos/14d de busca → revisão trimestral de `Edit:` e novos guias.

## 3. Protocolo de calibração estatística (`calibracao-rpv.csv`)

- **Pré-requisito:** `N >= 10` posts reais com `D+7` preenchido (reservar `15% a 20%` dos testes em subs Amarelos `55 a 69`).
- **Teste permitido:** **Spearman (`ρ`)**, nunca Pearson, sobre apenas 2 desfechos: `survives_d7` e `log1p(conversions_d7) + bonus_geo`.
- **Correção múltipla:** **Benjamini-Hochberg** (`FDR q = 0.10`) sobre as 16 correlações (`8` dimensões `d1..d8` × `2` desfechos).
- **Trava anti-overfitting (`N < 50`):** proibido regressão livre. Ajuste máximo de **`±3 pp`** por dimensão (`soma = 100%`, piso `4%`). Reverter para os pesos `(20/18/15/12/10/10/8/7)` se o holdout de 10 posts novos não melhorar.

## 4. Elegibilidade para o próximo ciclo (`>= mar/2027`)

- **`lissy93/awesome-privacy`:** reavaliar somente em **`>= abril/2027`** (repo `>= 4 meses`), com **`>= 100★`** e decisão clara sobre transparência de autoria/IA.
- **`SignPath Foundation`:** reaplicar somente após sinais externos amplos (mais estrelas, forks, contribuidores, discussões independentes ou artigos) **e** decisão formal sobre o peso treinado offline em *AnimeJaNai SD Compact* (`CC BY-NC-SA 4.0`).
- **`rpvplayer.com` (~US$ 10–12/ano, Cloudflare Registrar):** confirmar se compensa para desambiguar `"rpv"` em buscas/LLMs (Plano B gratuito segue em `pedronalis.github.io/rpv/`).
