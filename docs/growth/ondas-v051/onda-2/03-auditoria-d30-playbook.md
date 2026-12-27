# Onda 2 (03): Playbook da Auditoria Formal `D+30` (`24/01/2027`)

Data: `24/01/2027` (`D0 = 25/12/2026`) · Prioridade: `P0` · Decide Go/No-Go dos blocos `P1` (Flathub) e `P2` (`fev/2027+`).

## 1. Coleta de dados (4 fontes limpas, sem `.rss`/`.json` do Reddit)

1. **Snapshot GitHub:** ler `~/.cache/github-reach/pedronalis-rpv.jsonl` e rodar:
   ```bash
   python3 /home/pedro/dev/active/rpv/.preview/proximos-1912/linux-2012/alcance/collect.py report
   ```
   Registrar apenas `external_stars`, `bin_downloads` (filtrando `.zsync`/`.safetensors`/`.sig`/`SHA256SUMS`), `uniques` e `referrers`. **Nunca** usar `clones` como conversão.
2. **GSC e Bing Webmaster Tools:** medir **somente indexação e impressões** das páginas `/vs/` e `/guide/kodi-external-player.html` (auditoria GEO em LLMs fica apenas para `D+60`).
3. **Consoles oficiais:** YouTube Studio (views, retenção nos 30 s iniciais, cliques na descrição), Partner Center Microsoft Store (aquisições MSIX), Reddit Pro + aba anônima (`ACTIVE`/`FILTERED`/`REMOVED`).
4. **Discussion `#42`:** contar relatos reais fora da RTX 3080 Ti (Windows 11, AMD RADV/Adrenalin, Intel ANV) e a pergunta *"How did you find rpv?"*.

## 2. Faixas de referência `D+30` (`Δ★ = Únicos_GitHub × [12% a 22%]`)

Base `D0` (`25/12/2026`): `68★` brutas (`67` externas), `775` downloads binários, `245` únicos 14d (`20.4%`, IC Wilson 95%: `15.8% a 25.9%`).

| Cenário `D+30` | Estrelas totais | Downloads binários | Leitura prática |
| :--- | :---: | :---: | :--- |
| **Baixo** | `90 a 115★` (`+22 a +47`) | `1,025 a 1,225` (`+250 a +450`) | HN `< 25` pts, `0` criador YT, só cauda + 1 post Reddit. |
| **Médio** | `130 a 220★` (`+62 a +152`) | `1,325 a 1,975` (`+550 a +1,200`) | `~400 a 950` únicos vindos de YT 16:9 + MS Store + HN `40–100` pts + `17/01`. |
| **Alto** | `250 a 600★` (`+182 a +532`) | `2,275 a 5,275` (`+1,500 a +4,500`) | HN frontpage ou 1 criador médio/grande cobrindo `v1.0.0`. |

## 3. Gatilhos desacoplados (Kill / Double-Down)

| Frente | **KILL / PAUSA** | **DOUBLE-DOWN** |
| :--- | :--- | :--- |
| **Produto (global)** | `>= 2` relatos independentes de crash, perda de som WASAPI ou bug grave Win11/AMD/Intel → congela disparos até hotfix `v0.5.2`. | `>= 3` relatos limpos fora da RTX 3080 Ti na `#42` (com `>= 1` AMD ou Intel) → libera menção multi-GPU no README e outreach hardware/窓の杜. |
| **Conta Reddit** | Só remoção (`moderator`/`reddit`) ou queda de CQS congela fila (`+14 d` só comentários; 2ª remoção pós-retomada pausa 60 d). | Post pós-Reset `> 50` pts, `>= 85%` aprovação e `>= 15` cliques GitHub → mantém `<= 1/sem` até `r/linux_gaming` (`>= 03/02`). |
| **Hacker News** | Ensaio #1 `< 15` pts em 6 h → não repostar; aguardar `>= 30 d` antes de ensaio #2 (`zero-ffmpeg`). | `>= 100` pts no HN → monitorar GIGAZINE/newsletters e acelerar ensaio #2 em `fev/2027`. |
| **Outreach** | `0/8` respostas em 21 dias → encerrar cold outreach e focar 100% em produto (`v0.5.2`). | `>= 1` criador cobre ou pede build → suporte prioritário + 2ª onda de 5 criadores do mesmo perfil. |
| **X EN / JP (`P1`)** | Após 4–6 posts 16:9 zero-URL, mediana `< 500` imp. e `t.co < 25` únicos → manter X só para releases. | Qualquer post `> 15k` imp. ou `>= 30` únicos → dobrar para 2 vídeos 16:9/sem e avaliar 窓の杜 (se JP). |
| **GEO (`D+60`)** | Avaliar apenas em `23/02/2027` (`Google + Bing + site < 30` únicos/14d e `0/5` menções → parar novas `/vs/` e `/guide/`). | `>= 2/5` queries citando `rpv` ou `>= 60` únicos/14d → atualizar `Edit:` trimestral e expandir guias específicos. |
