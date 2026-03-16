# How to use this pack

1. Put these files into an empty repository.
2. Keep the relative paths, especially under `data/prompts/`.
3. Send `PROMPT_FOR_CODEX.md` to Codex.
4. Ask Codex to read and strictly follow:
   - `PROMPT_FOR_CODEX.md`
   - `AGENTS.md`
   - `PROJECT_STRUCTURE.md`
   - `README_SCAFFOLD.md`
   - `data/prompts/normal_prompts.txt`
   - `data/prompts/abnormal_prompts.txt`
5. Remind Codex that training must remain strictly normal-only on ShanghaiTech.

Suggested final instruction to Codex:

Please read and strictly follow the repository instructions and scaffolding files. Do not change the training setting. Training must use only normal ShanghaiTech videos. Abnormal text prompts are allowed only as text priors. No abnormal video supervision, no pseudo-abnormal generation, and no skeleton features.
