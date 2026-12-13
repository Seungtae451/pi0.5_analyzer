# paligemma_tokenizer.model

The PaliGemma (Gemma) SentencePiece tokenizer that openpi downloads on first use from
`gs://big_vision/paligemma_tokenizer.model`. It is kept here, unmodified, so that the analyzer works on servers that
cannot reach storage.googleapis.com: the open-loop worker uses this file when no other copy is found.

- sha256: `8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6` (4,264,023 bytes)
- Licence: Gemma Terms of Use, https://ai.google.dev/gemma/terms (see `NOTICE`). Using or redistributing this file
  means you agree to those terms, including the Gemma Prohibited Use Policy
  (https://ai.google.dev/gemma/prohibited_use_policy).
