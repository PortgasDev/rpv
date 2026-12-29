# Revisão visual da interface (16 ajustes)

**Objetivo:** deixar cada tela do player com a mesma margem, a mesma grade e uma regra só para cada cor e cada aviso, seguindo os 16 desenhos.
**Aprovado por Pedro em 28/12/2026**, pela página de comparação: os 16, nenhum de fora. Base: `feat/restore2x-anime-v3` (`cd650f41`), o que está instalado.

## Contratos

- Desenhos e medidas: `docs/design/interface/mockups/revisao-visual/` (`rpv.js` tem as peças comuns, `telas/<nome>.js` uma tela cada, página de 2560×1440).
- Branco é o escolhido. Âmbar (`layout::AMBER`) é só o que foge do normal: selo de atenção, volume acima de 100 e recurso que o player rebaixou sozinho.
- Margem `EDGE` (96) em tudo. Botões da janela, selos e número do episódio na linha `HEADER_ROW` (103).
- Painéis: colunas em 96, 796 e 1536, opções em 436, 1180 e 1936, linhas `291 + 61·k`, fundo escurecido em .72.
- `Shape` com `SHAPE_SHADE` é a sombra sob a legenda (tipo 5 em `osd.wgsl`); `Shape::ring` é contorno por dentro da borda.
- Todo texto novo sai em pt, en, zh e ja.

## Etapas

- [x] 1. Itens 1 a 7, 14 e 15: legenda sobre a sombra, barra fixa, tempo do mouse, início, aviso único, botões e selos, cortina, contagem. Prova: `cargo test -p rpv --lib ui::` (10 s) e captura de cada tela no Hyprland isolado (~5 min).
- [x] 2. Itens 8, 9, 10, 11, 12 e 13: ajustes, faixas, atalhos, informações, âmbar, "Motion". Mesma prova.
- [x] 3. Item 16: estilos de legenda. Mesma prova.
- [x] 4. Fechamento: biblioteca inteira (~3 min), larguras do projeto, quatro idiomas, página de antes e depois. 🔍 (o item 1 mexe no motor de desenho)

- [x] 5. "corrija tudo" (Pedro, 28/12, sobre os pontos que o relato listou): painéis na mesma altura e botões na linha do desenho na meia janela, atalhos sem rolagem nela, nome inteiro no aviso de captura, aviso em uma linha sob o painel aberto, `Ctrl+O` para abrir arquivo. Prova: `cargo test --locked -p rpv --lib --bin rpv --test ui_scale` (~5 min) e captura das telas no Hyprland isolado (~5 min).

## Riscos

- O item 1 muda a ordem de desenho na placa: conferir legenda clara sobre a sombra, cortina, captura limpa e sumiço da barra com o vídeo pausado.
- Em português os textos são mais largos que no desenho (inglês): a grade cede para a coluna seguinte, nunca corta.

## Decisões

- Meia janela: a linha dos botões acompanha a do número do episódio.
- Faixas: o formato entra só quando o título ainda não o diz; as duas listas têm 928 de largura; se uma lista não cabe, as duas viram uma linha por faixa.
- Legenda secundária e legenda ativa têm o mesmo ponto branco; a secundária se distingue pelo selo "2" cheio.
- Informações: passo de 107, 140 e 173 entre etapas, conforme as linhas de cada uma; motivo por "qualidade de imagem desligada" continua âmbar, porque o usuário pediu movimento e não recebe.
- A tecla U percorre os quatro modos de movimento: a tela e o guia dizem "trocar modo", e não o "ligar / desligar" do desenho.
- Em 1280x720 lógicos e em inglês, "Keep window open at end" fica a 3 px do ponto da opção: não toca nem corta, sem ajuste.
- Captura usa `cargo build --release` (sem LTO); `--profile dist` só para a build a instalar.
- Meia janela (etapa 5): o que tem lugar fixo no topo sobe 16 unidades fora do formato largo, para o 61 do desenho; os quatro painéis partem de `Page::panel_top`. Janela larga não muda.
- Aviso com painel aberto (etapa 5): uma linha, na altura do aviso de ajuste não salvo. Na janela cheia o painel não perde altura nenhuma; nas menores a lista para acima da linha enquanto o aviso dura. Nome de captura que não cabe na coluna da direita fica fora da linha: inteiro passaria por cima da legenda, cortado diria pouco.
- Nome da captura (etapa 5): até três linhas, quebrado por palavra e depois por parte do nome; o que não cabe sai do meio, porque as capturas de um episódio só diferem no fim.
- Tecla O (etapa 5): `O` só fixa os controles; `Ctrl+O` abre arquivo em toda tela, inclusive sobre um painel.
- Atalhos (etapa 5): fora da janela larga cheia, colunas iguais entre as margens, três onde cabem, senão duas, senão uma; em 1262x700 duas passavam 5 px do fim.
