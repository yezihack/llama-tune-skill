# llama-tune-skill

`llama-tune` 是一个用于本地 GGUF 推理调优的 Agent Skill：按参数轴扫 bench、迭代组合搜索、固定种子服务端验证、交替 A/B 排除噪声，并产出可调启动命令与 HTML 报告。

本仓库是技能分发项目，技能本体位于 `skills/llama-tune/`，可被标准 Agent Skills 工具直接发现；根目录附带一个零依赖安装器，补齐官方 `skills` CLI 尚未覆盖的国内 Agent 平台。

## 仓库地址

仓库已更名为 `llama-tune-skill`：

- HTTPS：<https://github.com/yezihack/llama-tune-skill>
- SSH：`git@github.com:yezihack/llama-tune-skill.git`

```bash
git clone https://github.com/yezihack/llama-tune-skill.git
# 或
git clone git@github.com:yezihack/llama-tune-skill.git
```

下文中的 npm 包名 `@yezihack/llama-tune-skills` 与本地脚本名 `llama-tune-skills.mjs` 保持不变；从 GitHub 引用仓库时使用新的单数地址。

## 仓库结构

```text
llama-tune-skill/
├── package.json
├── README.md
├── bin/
│   └── llama-tune-skills.mjs
└── skills/
    └── llama-tune/
        ├── SKILL.md
        ├── references/
        ├── scripts/
        └── templates/
```

`skills/llama-tune/` 目录名与 `SKILL.md` 的 `name: llama-tune` 一致。手动安装时应复制这个目录，而不是复制整个仓库。

## 快速安装

### 方式一：官方 `skills` CLI（推荐，覆盖 79 种 agent）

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

### 方式二：本仓库安装器（额外支持 DeepSeek Harness / WorkBuddy）

官方 `skills` CLI 的 agent 列表目前没有 `dsh`、`workbuddy` 和 `workbuddy-ai`。本仓库安装器直接用 `skills/llama-tune/` 安装，不需要官方 CLI 支持。

```bash
# 从 GitHub 直接运行；安装到当前工程的多个平台
npx -y github:yezihack/llama-tune-skill add \
  -a claude-code,codex,codebuddy,dsh,workbuddy,workbuddy-ai

# 用户级安装到所有本机已检测到的平台（先预演）
npx -y github:yezihack/llama-tune-skill add --all -g --dry-run

# 本地仓库运行
node bin/llama-tune-skills.mjs add -a dsh,workbuddy --project ./my-project

# 查看所有平台 ID、检测状态和目标路径
node bin/llama-tune-skills.mjs list
```

发布到 npm 后也可使用：

```bash
npx -y @yezihack/llama-tune-skills add -a dsh,workbuddy,workbuddy-ai -g
```

## 支持的平台 ID

| ID | 平台 | 工程级目录 | 用户级目录 |
|---|---|---|---|
| `universal` | 通用 `.agents` | `.agents/skills/` | `~/.agents/skills/` |
| `claude-code` | Claude Code | `.claude/skills/` | `~/.claude/skills/` |
| `codex` | OpenAI Codex | `.agents/skills/` | `$CODEX_HOME/skills/` 或 `~/.codex/skills/` |
| `cursor` | Cursor | `.agents/skills/` | `~/.cursor/skills/` |
| `gemini-cli` | Gemini CLI | `.agents/skills/` | `~/.gemini/skills/` |
| `github-copilot` | GitHub Copilot | `.agents/skills/` | `~/.copilot/skills/` |
| `opencode` | OpenCode | `.agents/skills/` | `$XDG_CONFIG_HOME/opencode/skills/` |
| `cline` | Cline | `.agents/skills/` | `~/.agents/skills/` |
| `roo` | Roo Code | `.roo/skills/` | `~/.roo/skills/` |
| `windsurf` | Windsurf | `.windsurf/skills/` | `~/.codeium/windsurf/skills/` |
| `qwen-code` | Qwen Code | `.qwen/skills/` | `~/.qwen/skills/` |
| `lingma` | 灵码 Lingma | `.lingma/skills/` | `~/.lingma/skills/` |
| `kimi-code-cli` | Kimi Code CLI | `.agents/skills/` | `~/.agents/skills/` |
| `antigravity` | Antigravity | `.agents/skills/` | `~/.gemini/config/skills/` |
| `trae` | Trae | `.trae/skills/` | `~/.trae/skills/` |
| `continue` | Continue | `.continue/skills/` | `~/.continue/skills/` |
| `augment` | Augment | `.augment/skills/` | `~/.augment/skills/` |
| `goose` | Goose | `.goose/skills/` | `$XDG_CONFIG_HOME/goose/skills/` |
| `junie` | Junie | `.junie/skills/` | `~/.junie/skills/` |
| `codebuddy` | CodeBuddy | `.codebuddy/skills/` | `~/.codebuddy/skills/` |
| `dsh` | DeepSeek Harness | `.dsh/skills/` + `.agents/skills/` | `$DSH_HOME/skills/` 或 `~/.dsh/skills/` + `~/.agents/skills/` |
| `workbuddy` | WorkBuddy | `.workbuddy/skills/` + `.codebuddy/skills/` | `$WORKBUDDY_HOME/skills/` 或 `~/.workbuddy/skills/` + `~/.codebuddy/skills/` |
| `workbuddy-ai` | WorkBuddy AI | 同 `workbuddy` | 同 `workbuddy` |

别名：`deepseek` / `deepseek-harness` → `dsh`，`wb` → `workbuddy`，`wb-ai` → `workbuddy-ai`。

未列出的平台仍可用官方 CLI：`npx -y skills add yezihack/llama-tune-skill --skill llama-tune -a <agent-id>`。

## 安装器参数

```text
-a, --agent <names>   目标平台，逗号分隔或重复传入
    --all             安装到本机检测到的所有平台
-p, --project [dir]   工程级安装，默认当前目录
-g, --global          用户级安装（跨工程）
-s, --skill <name>    技能名，默认 llama-tune
    --link            软链接；Windows 使用 junction
    --copy            文件复制（默认）
-f, --force           覆盖已存在的同名技能目录
    --dry-run         只打印计划，不写入文件
-y, --yes             跳过确认（当前版本无交互提示）
    --json            list 输出 JSON
```

## 安装后

1. 重启或刷新对应 Agent 会话。
2. 用自然语言触发，例如：
   ```text
   帮我调优这个 GGUF 模型的 llama-server 参数，先扫 -ngl/-b/-ub/-t，再做组合搜索并输出报告。
   ```
3. `dsh` 会扫描 `.dsh/skills` 与 `.agents/skills`；WorkBuddy 需要重启后才会重新扫描技能目录。

## 环境要求

- 技能本身：无额外 Python 依赖，仅使用 Python 标准库。
- 安装器：Node.js 18+，无第三方依赖。
- `llama` 二进制缺失时，脚本会按平台自动安装。
