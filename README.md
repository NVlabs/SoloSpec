# SoloSpec project page

Open `index.html` directly in a browser. The page and animation use local assets and vanilla JavaScript. The files can also be served from a GitHub Pages directory or another static host.

## Preview and publish

The `project-page` branch of `NVlabs/SoloSpec` serves the static website from its root. For every website revision, update this branch. GitHub Pages deploys each push to the [public project page](https://nvlabs.github.io/SoloSpec/). Confirm the `github-pages` deployment and open the page signed out.

## Update project resources and releases

The five resource links under `id="resources"` in `index.html` each have an inline SVG and a single label. The Paper link serves `downloads/SoloSpec.pdf` directly. GitHub opens the SoloSpec repository, and Hugging Face opens the public SoloSpec Releases collection. The NVIDIA Model Optimizer button links to the [SoloSpec PR stack](https://github.com/NVIDIA/Model-Optimizer/pulls?q=is%3Apr+author%3Ah-guo18+head%3Ahaoguo%2Fsolospec) until the integration is ready. The [watcher](https://github.com/NVlabs/SoloSpec/actions/workflows/modelopt-guide.yml) checks every six hours and switches the button to the SoloSpec guide once the whole stack has merged and the guide is available on upstream `main`.

The Agent handoff chip opens the section below the Model zoo. Each topic links to a publicly readable Markdown file under `docs/` and to its GitHub source. Use the three guides on GitHub `main` as the source for these Markdown copies. For a relative Markdown link to an engine guide, keep the destination in the Pages copy pointed at the corresponding guide on GitHub. The serving README also links to the downloadable source ZIP, which includes licenses and attributions. Regenerate `downloads/SoloSpec-SGLang.zip` with `git archive --format=zip --prefix=SoloSpec/ <approved-serving-commit>` from the clean serving repository. The archive in this revision uses `aefcdc2cd9d6975a5f73144c8b0a7c23c59060d4`.

The Training recipe and source section link to the GitHub revision used for the released Qwen3.8-27B LiteTree walkthroughs. The full source ZIP includes LoRA continuation, head training, Fibonacci replay and SGLang serving. The archived ZIP at `downloads/SoloSpec.zip` and its static Git mirror at `source/` preserve the original Qwen3-8B training example. The archive at `downloads/SoloSpec-SGLang.zip` accompanies the original rank-512 serving guide.

The Model zoo in `index.html` has one row per base model. In each decoding-mode column, ✅ accompanies the LoRA parameter count for an evaluated adapter. A black ✖ marks a mode with no reported result. The Checkpoint column links to each available model card and shows **TBD** for the others. Record releases in the `news` array in `project.js`, newest first. Date checkpoint announcements from the public Hugging Face release commit and link their files to that immutable revision. After changing a script or stylesheet, update its `?v=` value in `index.html` to the first 12 hexadecimal digits of its SHA-256. GitHub Pages serves these tracked files directly.

## Resource artwork

GitHub, NVIDIA and Hugging Face icons use the respective [GitHub](https://brand.github.com/foundations/logo), [NVIDIA](https://www.nvidia.com/en-us/about-nvidia/legal-info/logo-brand-usage/) and [Hugging Face](https://huggingface.co/brand) brand artwork. The paper and handoff icons are original SVG illustrations.

## Figures and animation

- `animation.html` plays the three-stage, 15-second animation. A short token example connects the draft, causal verification, and committed output. The draft and verifier show their attention masks. The frozen and trainable markers refer to what changes during training.
- The Training recipe section in `index.html` describes on-policy sample generation, the verifier’s supervision, adapter placement, and rank compression for serving.
- Selecting a technique title expands its animation beneath the title. Select it again to collapse it. The five animations have separate scene files in `clips/`. Each defines its step titles, captions, and moving SVG elements. `techniques.js` supplies playback, scrubbing, keyboard controls, and reduced-motion behavior.
- `results.js` contains the reported benchmark values. The chart covers seven main targets. Each workload selector lists observations reported for the chosen target, metric, and GPU. Drafter-size labels distinguish adapter-only counts from counts that include LiteTree.
- Font licenses are in `assets/`.
