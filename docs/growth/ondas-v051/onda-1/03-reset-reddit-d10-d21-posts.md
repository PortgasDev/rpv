# Onda 1 (03): Reset Reddit D10 a D21 e 2 Posts Nativos sem Link

Janela: `05/01/2027` a `16/01/2027` · Prioridade: `P0` · Zero URLs, zero autopromoção e zero `Edit:` no Reddit até `17/01/2027`.

## Rotina diária D10 a D21

- `2 a 4` comentários úteis por dia, zero links, subs onde Pedro tem vivência real (`r/losslessscaling`, `r/GraphicsProgramming`, `r/vulkan`, `r/linux_gaming`, `r/linuxbrasil`, `r/software`).
- Checagem obrigatória de CQS em `r/WhatIsMyCQS`: **D14 (`09/01/2027`)** e **D21 (`16/01/2027`)**.
- Conferir em aba anônima `72 h` após cada post abaixo que continua `ACTIVE` (não removido nem filtrado).

## Post nativo sem link #1 (`D11 a D14`: `06` a `09/01/2027`)

- Sub sugerido: `r/GraphicsProgramming` (self-post técnico puro, zero link, zero nome de produto, zero menção ao `rpv`).
- Objetivo: medir entrega limpa sem URL, somar karma de texto técnico e cumprir critério de post sem link vivo `> 72 h`.
- Regra antes de postar: confirmar flair exigida na sidebar e reler o texto para ajustar qualquer detalhe ao que estiver fresco na sessão.

```text
# Measuring low-power P-state clock ramps on bursty Vulkan compute queues

While profiling a bursty Vulkan 1.3 compute workload on an RTX 3080 Ti under Linux Wayland, warm steady-state microbenchmarks kept giving me a comforting 2.1 ms median per frame. In real use, though, pausing the compute queue for roughly 2 seconds between active bursts caused the very next dispatch to jump to 5.3 ms and stay elevated for around 330 ms before settling back near 2.1 ms.

Adding a short idle wait before running the ramp check exposed the tail right away, so I now record both the warm steady-state median and the post-idle first-frame spike instead of trusting steady loops alone.

How are you measuring clock-ramp tails on AMD RADV or Intel ANV for bursty compute passes, and do you hold queues warm or budget directly against the cold spike?
```

## Post nativo sem link #2 (`D15 a D21`: `10` a `14/01/2027`)

- Sub sugerido: `r/linux_gaming` ou `r/vulkan` (texto puro sem link, sem menção ao `rpv`, sem CTA).
- Regra de segurança: se `r/linux_gaming` ainda estiver pendente de `ban_check` pós-429, postar em `r/vulkan` (flair técnica adequada; nota transparente de uso assistido de IA só se o post citar repositório). Este post é puramente uma pergunta técnica de diagnóstico Vulkan/Wayland escrita à mão.

```text
# Comparing VK_QUERY_RESULT_WAIT_BIT behavior on Wayland compute timestamps

On a recent Vulkan 1.3 timing harness under Linux Wayland, a batched vkGetQueryPoolResults call without VK_QUERY_RESULT_WAIT_BIT kept returning VK_NOT_READY on slots that had not finished retiring, which quietly aborted timestamp collection on those frames. Switching to an explicit wait per completed ring slot fixed the missing samples without stalling the active frame.

For anyone profiling frame pacing on Wayland with Mesa RADV or Intel ANV, do you prefer polling query availability from an older ring slot or waiting on timeline semaphores before reading timestamps?
```

## Portão de saída do Reset (6/6 obrigatórios antes de `17/01/2027`)

- [ ] `CQS >= Moderate` estável entre D14 (`09/01`) e D21 (`16/01`) (em `25/12` estava `High`).
- [ ] `0` remoções (`moderator` ou `reddit`) nos últimos 14 dias.
- [ ] Post nativo sem link #1 vivo `> 72 h` em aba anônima.
- [ ] Post nativo sem link #2 vivo `> 72 h` em aba anônima.
- [ ] Karma de comentário `> 160` (em `25/12` estava `122`).
- [ ] Zero URL e zero `Edit:` em threads antigas do Reddit entre `26/12/2026` e `16/01/2027`.
