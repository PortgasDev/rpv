# Onda 3 (02): Post #4 Opcional (`r/brdev`, `10/02/2027`, PT-BR Técnico Puro)

Janela: `10/02/2027` · Prioridade: **`P1`** (opcional) · **Somente se o Post #3 (`r/linux_gaming`) estiver vivo `> 72 h` sem remoção.**

- **Regra 9 do `r/brdev`:** lançamento de produto é proibido; só cabe **discussão técnica pura**, sem link de download, sem pitch e sem chamada para estrelar.
- **Voz:** primeira pessoa direta do Pedro (`MYVOICE.md`), acentuação completa, zero travessão.
- **Acompanhamento:** aba anônima aos `5` e `30 min` + registro em `calibracao-rpv.csv`.

## Rascunho (`format=self`, `lang=pt`, `archetype=br`, `r/brdev`)

```text
# Benchmark quente de GPU me escondeu um pico de 5,3 ms no Wayland

Faz alguns meses que estou mexendo em um player de vídeo local em Rust com Vulkan 1.3 no Linux Wayland, rodando em monitor 1440p de 165 Hz. Nos testes de bancada, meu estágio de interpolação de câmera (RIFE-Canvas em compute shaders FP16) ficava em 2,13 ms por quadro em uma RTX 3080 Ti, bem abaixo do orçamento de 6,06 ms do monitor.

Só que no uso real o vídeo engasgava logo depois de cena parada ou de pular trecho. Quando pausei a fila de compute por 2 segundos, a placa desceu para clock de economia. No primeiro quadro do pan seguinte, o mesmo despacho saltou de 2,13 ms para 5,28 ms e levou uns 331 ms (66 quadros) para voltar ao normal.

O erro foi confiar só em média de loop quente. Tive que incluir no harness de teste uma pausa ociosa de 2 segundos seguida de janela mínima de 750 ms para medir a rampa real da placa fria, além de passar blocos pesados para cooperative matrices FP16 para o pico ainda caber abaixo do corte de 9 ms.

Para quem trabalha com compute ou gráficos no Linux, como vocês lidam com rampa de P-state em cargas com rajada curta na Mesa RADV (AMD) ou ANV (Intel)? Vocês seguram o clock alto ou fazem o orçamento direto pelo pior quadro frio?

Transparência sobre o repositório: uso Claude Code como coautor em parte dos commits (1.191 de 1.940, 61,4%) sob minha direção, testes e validação Vulkan, mas escrevi este relato para trocar experiência sobre medição de GPU.
```
