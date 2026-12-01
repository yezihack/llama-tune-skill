# 1. llama-tune-skill

`llama-tune` 是一个用于本地 GGUF 推理调优的 Agent Skill：按参数轴扫 bench、迭代组合搜索、固定种子服务端验证、交替 A/B 排除噪声，并产出可调启动命令与 HTML 报告。

本仓库是技能分发项目，技能本体位于 `skills/llama-tune/`，可被标准 Agent Skills 工具直接发现；根目录附带一个零依赖安装器，补齐官方 `skills` CLI 尚未覆盖的国内 Agent 平台。

## 项目主页

GitHub Pages 站点入口位于仓库根目录的 `index.html`，介绍 Skill 的工作流、安装方式、支持平台，并提供 `docs/` 下两份实测报告的浏览入口：

- <https://yezihack.github.io/llama-tune-skill/>
- 报告 1：`docs/Qwen3.8-4B-Q8_0-report.html`
- 报告 2：`docs/Qwythos-9B-v2-MTP-Q8_0-report.html`

站点由 `.github/workflows/static.yml` 在推送到 `main` 分支时自动部署。

## 1.1. 快速安装

- 官方 `skills` CLI（推荐，覆盖 52 种 agent）

```bash
# 安装到当前工程，自动识别可用 agent
npx -y skills add yezihack/llama-tune-skill --skill llama-tune

# 指定平台和作用域
npx -y skills add https://github.com/yezihack/llama-tune-skill \
  --skill llama-tune -a claude-code -a codebuddy -a codex

# 用户级安装（跨工程）
npx -y skills add yezihack/llama-tune-skill --skill llama-tune -g

# 临时调用，不落盘
npx -y skills use "yezihack/llama-tune-skill" --skill llama-tune
```

也可以直接在你的 Agent 里粘贴：

```text
请安装这个 skill：https://github.com/yezihack/llama-tune-skill
技能名：llama-tune
```

## 1.2. 使用说明

```sh
# 直接调用、自动引导使用
/llama-tune

# 指定 gguf
/llama-tune "d:\llama-tune\Qwen3.8-4B-Q8_0.gguf"
/llama-tune "/User/models/Qwen3.8-4B-Q8_0.gguf"
```

## 1.3. 环境要求

- 技能本身：无额外 Python 依赖，仅使用 Python 标准库。
- 安装器：Node.js 18+，无第三方依赖。
- `llama` 二进制缺失时，脚本会按平台自动安装。
