# Third-party notices

## Moshi MLX

The vendored `moshi_mlx/` runtime comes from Kyutai's `moshi-mlx` 0.3.0 distribution. It includes the language model, text state machine and pure MLX Mimi codec. Copyright © Kyutai. The sampling and KV cache modules include code copyright © 2023–2024 Apple Inc. The MIT permission notice accompanies the source. [Upstream release](https://pypi.org/project/moshi-mlx/0.3.0/) · [MIT license](moshi_mlx/LICENSE)

## Kyutai TTS 1.6B

Kyutai publishes the `kyutai/tts-1.6b-en_fr` checkpoint weights under Creative Commons Attribution 4.0 International. The application downloads the checkpoint and can quantize weights in memory for inference. [Kyutai model card](https://huggingface.co/kyutai/tts-1.6b-en_fr) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Kyutai voice embeddings

The runtime downloads Kyutai's precomputed embeddings for the recordings below. [Kyutai voice collection, sources and license information](https://huggingface.co/kyutai/tts-voices)

| Recordings | Attribution | License |
|---|---|---|
| `vctk/p333_023.wav` (default US female), `vctk/p300_023.wav` (calm US female), `vctk/p299_023.wav` (clear US female), `vctk/p244_023.wav` (British female), `vctk/p360_023.wav` (clear US male), `vctk/p254_023.wav` (British male) | CSTR VCTK Corpus, University of Edinburgh, by Junichi Yamagishi, Christophe Veaux and Kirsten MacDonald. [Dataset](https://doi.org/10.7488/ds/2645) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `voice-donations/Selfie_enhanced.wav` (natural US male), `voice-donations/Butter_enhanced.wav` (deep US male) | Selfie and Butter, Unmute Voice Donation Project. Kyutai credits ai-coustics for the enhanced versions. | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
