# SoloSpec project page

Open `index.html` directly in a browser. The page and animation use local assets and vanilla JavaScript. The files can also be served from a GitHub Pages directory or another static host.

## Preview and publish

The `project-page` branch of `NVlabs/SoloSpec` serves the static website from its root. For every website revision, update this branch. GitHub Pages automatically deploys each push to the [private project page](https://fluffy-adventure-2m5wwjr.pages.github.io/). Confirm that the `github-pages` deployment succeeded for the pushed commit. Reviewers sign in with a GitHub account that has read access to the repository.

## Update project resources and releases

Edit the five resource entries under `id="resources"` in `index.html`. Each entry includes its SVG artwork directly in the HTML. The project and PyTorch trainer share one GitHub link. For a pending entry use a span and a visible status. On release, change the outer span to an anchor with the verified URL and update its status text. The Model Optimizer entry links to its launcher on `main`. The Training recipe section links to the open SoloSpec stack and both tree-head recipes. After merge, update the PR status and link the recipes on `main`. The Hugging Face entry links to the official Qwen3.8-27B-SoloSpec model card.

The Agent handoff chip links to the release branch’s docs directory. The section below the Model zoo links to its benchmarking, SGLang, and vLLM guides. Switch the links to the default branch when the guides land there.

The Model zoo in `index.html` has one row per base model. In each decoding-mode column, ✅ accompanies the LoRA parameter count for an evaluated adapter. A black ✖ marks a mode with no reported result. The Checkpoint column links to each available model card and shows **TBD** for the others. Record releases in the `news` array in `project.js`, newest first.

## Resource artwork

GitHub, NVIDIA and Hugging Face icons use the respective [GitHub](https://brand.github.com/foundations/logo), [NVIDIA](https://www.nvidia.com/en-us/about-nvidia/legal-info/logo-brand-usage/) and [Hugging Face](https://huggingface.co/brand) brand artwork. The paper and handoff icons are original SVG illustrations.

## Figures and animation

- `animation.html` plays the three-stage, 15-second animation. A short token example connects the draft, causal verification, and committed output. The draft and verifier show their attention masks. The frozen and trainable markers refer to what changes during training.
- The Training recipe section in `index.html` describes on-policy sample generation, the verifier’s supervision, adapter placement, and rank compression for serving.
- Selecting a technique title expands its animation beneath the title. Select it again to collapse it. The five animations have separate scene files in `clips/`. Each defines its step titles, captions, and moving SVG elements. `techniques.js` supplies playback, scrubbing, keyboard controls, and reduced-motion behavior.
- `results.js` contains the reported benchmark values. The chart covers seven main targets. Each workload selector lists observations reported for the chosen target, metric, and GPU. Drafter-size labels distinguish adapter-only counts from counts that include LiteTree.
- Font licenses are in `assets/`.
