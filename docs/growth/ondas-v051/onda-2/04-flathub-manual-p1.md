# Onda 2 (04): Guia Manual do Flathub (`P1`, `>= 24/01/2027`)

Data: `>= 24/01/2027` · Prioridade: **`P1`** (`~3 a 4 h` manuais do Pedro) · Porta obrigatória para Steam Deck (`Retro Game Corps`, `Steam Deck HQ`, `NerdNest`).

> **PROIBIÇÃO ABSOLUTA DE IA NO MANIFESTO:** o Flathub proíbe manifestos gerados ou assistidos por IA mesmo com disclosure (`docs.flathub.org/.../requirements`). O arquivo antigo `packaging/linux/flatpak/io.github.pedronalis.rpv.yml` foi removido de propósito e **não deve ser recriado por agente**.

Referência do repositório: [packaging/linux/flatpak/SUBMISSION-NOTES.md](../../../packaging/linux/flatpak/SUBMISSION-NOTES.md).

## Passo a passo 100% manual (Pedro escreve, testa e abre o PR sem agente)

1. Escrever `io.github.pedronalis.rpv.yml` manualmente do zero (ID `io.github.pedronalis.rpv`), seguindo a documentação oficial do Flathub.
2. Configurar compilação offline (`cargo-sources.json` gerado localmente via `flatpak-cargo-generator`), **sem** `--share=network` em tempo de build e com `auto-update=no` no build Flatpak (atualizações geridas exclusivamente pelo Flathub).
3. Referenciar o AppData `io.github.pedronalis.rpv.metainfo.xml` já revisado no repositório, garantindo `GPL-3.0-or-later`, screenshots reais e notas de player geral (41 formatos).
4. Rodar `flatpak-builder-lint` localmente sobre o manifesto e o build até `0` erros.
5. Abrir o PR manualmente no `flathub/flathub` e responder revisores 100% manualmente, sem ajuda de agente de IA.
6. Incluir **disclosure granular** no PR sobre o histórico upstream do `rpv`:
   - `1,191 / 1,940` commits (`61.4%`) em `origin/main` coautorados com Claude Code sob direção humana, validação Khronos Vulkan e revisão visual.
   - Manifesto Flatpak, `cargo-sources.json` e respostas da revisão: escritos 100% à mão pelo autor humano.
   - Pesos 2x de anime ajustados offline sobre *AnimeJaNai SD Compact* (`CC BY-NC-SA 4.0`) e *Real-ESRGAN animevideov3* (`BSD-3`); código/shaders `GPL-3.0-or-later`; `RIFE 4.26` `MIT`.

## Risco aceito

- Revisores do Flathub podem rejeitar discricionariamente por conta dos `61.4%` upstream; se rejeitarem, manter distribuição Linux via AppImage + `.zsync` assinado em Ed25519 (e avaliar AUR `-bin` com `GPL-3.0-or-later`).
