# What a full card refuses must come back with the room

**Symptom (29/12):** "parece que ta dando graphical error na camera". Under Picture and Motion the I panel
said "graphics engine error" for the whole file. The kernel log has the driver refusing video memory at 10:53,
a minute before the player opened. Half an hour later a 3D rig and four transcriptions held 11.5 of the 12 GB.

**Cause:** two faults, one on top of the other.

1. `EngineReason::classify` knew neither `rpv_nn::Error::TooLarge` nor the plain text of `vk::Result`
   ("A device memory allocation has failed"), so a full card read as a broken engine.
2. A refusal for lack of memory was kept like a verdict on the file. `refused`, `slow`, `camera_rife_failed`,
   `paired_refused` and `QualityOff::Failed` never looked at the card again; only `no_room` had a timer, a blind
   30 s one that rebuilt the picture whether or not there was room.

**Fix:** `Gpu::retry_after_full_vram`, called once per drawn picture and looking at the card every 5 s, only
while something waits for memory. The treatment comes back first, then the networks, then Camera.

- What told its size (`TooLarge { needed }`) comes back when that size fits `free - neural::VRAM_HEADROOM`.
- What did not tell one (driver refusal, the picture itself, the whole treatment) waits for 512 MiB of room.
- One that fails again without telling a size waits for 128 MiB more room than that try had, or 5 min (a driver
  may not tell the free memory): every try stalls the picture.
- Each waits for its own room. One threshold shared by all did not work: what was still waiting raised it for what
  had come back, and its ceiling repeated a failed try every 30 s on a card with 2 GiB free.

**Rule:** out of memory is a wait, not a verdict. A new flag or list that can hold `OutOfMemory` has to be listed by
`NeuralState::waiting` and released by `NeuralState::retry_with_room`.

**Sizes (1080p source, 1440p window, `nvidia-smi`):** bare player 147 MiB, treatment +537, 2x network with its
picture +483, everything 1,141. Plans alone: Camera 80 MiB, `Restore1xAnime` 134, `Restore2xAnime` 285.

**Reproduce without filling the card:** `scripts/fake-full-vram.c`, a test-only Vulkan layer (usage in its header).
`echo "300 0"` before opening a 1080p anime with `interp=camera` and `image-neural=anime`, then `echo "-1 0"`.
Play it without `--duration` or `--log-timing`: scripted runs ignore `rpv.conf`. The layer prints the memory the
real card has too: a run where other programs filled it proves nothing.
