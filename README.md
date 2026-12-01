中文 · [English](./README.en.md)

# 1. llama-tune-skill

`llama-tune` 是一个用于本地 GGUF 推理调优的 Agent Skill：按参数轴扫 bench、迭代组合搜索、固定种子服务端验证、交替 A/B 排除噪声，并产出可调启动命令与 HTML 报告。

## 1.1. 快速安装

- 官方 `skills` CLI（覆盖 52 种 agent）

```bash
npx -y skills add yezihack/llama-tune-skill --skill llama-tune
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
- 安装器：Node.js 18+，无第三方依赖；未安装可前往 [Node.js 下载页](https://nodejs.org/zh-cn/download)。
- `llama` 二进制缺失时，脚本会按平台自动安装。

## 1.4. License

MIT © 2026 虚极静笃。详见 [LICENSE](./LICENSE)。
