[中文](./README.md) · English

# 1. llama-tune-skill

`llama-tune` is an Agent Skill for tuning local GGUF inference: sweep benchmarks across parameter axes, run iterative combination search, verify with fixed-seed server measurements, cancel noise with alternating A/B runs, and deliver a tunable launch command plus an HTML report.

## 1.1. Quick install

- Official `skills` CLI (supports 52 agents)

```bash
npx -y skills add yezihack/llama-tune-skill --skill llama-tune
```

You can also paste this into your Agent:

```text
Please install this skill: https://github.com/yezihack/llama-tune-skill
Skill name: llama-tune
```

## 1.2. Usage

```sh
# Run directly; it will guide you through the setup
/llama-tune

# Specify a GGUF file
/llama-tune "d:\llama-tune\Qwen3.8-4B-Q8_0.gguf"
/llama-tune "/User/models/Qwen3.8-4B-Q8_0.gguf"
```

## 1.3. Requirements

- Skill: no extra Python dependencies; standard library only.
- Installer: Node.js 18+, no third-party dependencies; install it from [nodejs.org](https://nodejs.org/zh-cn/download) if needed.
- If the `llama` binary is missing, the scripts install it automatically for your platform.

## 1.4. License

MIT © 2026 虚极静笃. See [LICENSE](./LICENSE).
