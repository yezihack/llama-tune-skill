#!/usr/bin/env node
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const VERSION = '0.1.0';
const HERE = path.dirname(fileURLToPath(import.meta.url));
const PACKAGE_ROOT = path.resolve(HERE, '..');
const SKILLS_DIR = path.join(PACKAGE_ROOT, 'skills');
const ROOT = findSkillDir();
const SKILL_FILE = path.join(ROOT, 'SKILL.md');
const SKILL_NAME = readSkillName();
const EXCLUDED_TOP_LEVEL = new Set([
  'bin',
  'node_modules',
  'package.json',
  'package-lock.json',
  'README.md',
  '.git',
]);

function readSkillName() {
  try {
    const text = fs.readFileSync(SKILL_FILE, 'utf8');
    const match = text.match(/^---\r?\n([\s\S]*?)\r?\n---/);
    const name = match?.[1].match(/^name:\s*([^\s#]+)/m)?.[1];
    return name || 'llama-tune';
  } catch {
    return 'llama-tune';
  }
}

function exists(target) {
  try {
    fs.accessSync(target);
    return true;
  } catch {
    return false;
  }
}

function findSkillDir() {
  const preferred = path.join(SKILLS_DIR, 'llama-tune');
  if (exists(path.join(preferred, 'SKILL.md'))) return preferred;
  if (exists(path.join(PACKAGE_ROOT, 'SKILL.md'))) return PACKAGE_ROOT;

  if (!exists(SKILLS_DIR)) {
    fail(`找不到 skills 目录: ${SKILLS_DIR}`);
  }

  const candidates = fs
    .readdirSync(SKILLS_DIR, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => path.join(SKILLS_DIR, entry.name))
    .filter((dir) => exists(path.join(dir, 'SKILL.md')));

  if (candidates.length) return candidates[0];
  fail(`找不到 SKILL.md，请检查 ${SKILLS_DIR}`);
}

function home(...parts) {
  return path.join(os.homedir(), ...parts);
}

function fromEnv(name, fallback) {
  const value = process.env[name]?.trim();
  return value ? path.resolve(value) : fallback;
}

function xdgHome() {
  return fromEnv('XDG_CONFIG_HOME', home('.config'));
}

const DSH_HOME = fromEnv('DSH_HOME', home('.dsh'));
const WORKBUDDY_HOME = fromEnv('WORKBUDDY_HOME', home('.workbuddy'));

const AGENTS = {
  universal: {
    display: 'Universal (.agents)',
    project: ['.agents/skills'],
    global: [home('.agents', 'skills')],
    detect: [home('.agents')],
  },
  'claude-code': {
    display: 'Claude Code',
    project: ['.claude/skills'],
    global: [home('.claude', 'skills')],
    detect: [home('.claude')],
  },
  codex: {
    display: 'OpenAI Codex',
    project: ['.agents/skills'],
    global: [path.join(fromEnv('CODEX_HOME', home('.codex')), 'skills')],
    detect: [fromEnv('CODEX_HOME', home('.codex'))],
  },
  cursor: {
    display: 'Cursor',
    project: ['.agents/skills'],
    global: [home('.cursor', 'skills')],
    detect: [home('.cursor')],
  },
  'gemini-cli': {
    display: 'Gemini CLI',
    project: ['.agents/skills'],
    global: [home('.gemini', 'skills')],
    detect: [home('.gemini')],
  },
  'github-copilot': {
    display: 'GitHub Copilot',
    project: ['.agents/skills'],
    global: [home('.copilot', 'skills')],
    detect: [home('.copilot')],
  },
  opencode: {
    display: 'OpenCode',
    project: ['.agents/skills'],
    global: [path.join(xdgHome(), 'opencode', 'skills')],
    detect: [path.join(xdgHome(), 'opencode')],
  },
  cline: {
    display: 'Cline',
    project: ['.agents/skills'],
    global: [home('.agents', 'skills')],
    detect: [home('.cline')],
  },
  roo: {
    display: 'Roo Code',
    project: ['.roo/skills'],
    global: [home('.roo', 'skills')],
    detect: [home('.roo')],
  },
  windsurf: {
    display: 'Windsurf',
    project: ['.windsurf/skills'],
    global: [home('.codeium', 'windsurf', 'skills')],
    detect: [home('.codeium', 'windsurf')],
  },
  'qwen-code': {
    display: 'Qwen Code',
    project: ['.qwen/skills'],
    global: [home('.qwen', 'skills')],
    detect: [home('.qwen')],
  },
  lingma: {
    display: 'Lingma',
    project: ['.lingma/skills'],
    global: [home('.lingma', 'skills')],
    detect: [home('.lingma')],
  },
  'kimi-code-cli': {
    display: 'Kimi Code CLI',
    project: ['.agents/skills'],
    global: [home('.agents', 'skills')],
    detect: [home('.kimi')],
  },
  antigravity: {
    display: 'Antigravity',
    project: ['.agents/skills'],
    global: [home('.gemini', 'config', 'skills')],
    detect: [home('.gemini', 'config')],
  },
  trae: {
    display: 'Trae',
    project: ['.trae/skills'],
    global: [home('.trae', 'skills')],
    detect: [home('.trae')],
  },
  continue: {
    display: 'Continue',
    project: ['.continue/skills'],
    global: [home('.continue', 'skills')],
    detect: [home('.continue')],
  },
  augment: {
    display: 'Augment',
    project: ['.augment/skills'],
    global: [home('.augment', 'skills')],
    detect: [home('.augment')],
  },
  goose: {
    display: 'Goose',
    project: ['.goose/skills'],
    global: [path.join(xdgHome(), 'goose', 'skills')],
    detect: [path.join(xdgHome(), 'goose')],
  },
  junie: {
    display: 'Junie',
    project: ['.junie/skills'],
    global: [home('.junie', 'skills')],
    detect: [home('.junie')],
  },
  codebuddy: {
    display: 'CodeBuddy',
    project: ['.codebuddy/skills'],
    global: [home('.codebuddy', 'skills')],
    detect: [home('.codebuddy')],
  },
  dsh: {
    display: 'DeepSeek Harness (dsh)',
    project: ['.dsh/skills', '.agents/skills'],
    global: [path.join(DSH_HOME, 'skills'), home('.agents', 'skills')],
    detect: [DSH_HOME, home('.agents')],
  },
  workbuddy: {
    display: 'WorkBuddy',
    project: ['.workbuddy/skills', '.codebuddy/skills'],
    global: [path.join(WORKBUDDY_HOME, 'skills'), home('.codebuddy', 'skills')],
    detect: [WORKBUDDY_HOME, home('.codebuddy')],
  },
  'workbuddy-ai': {
    display: 'WorkBuddy AI',
    project: ['.workbuddy/skills', '.codebuddy/skills'],
    global: [path.join(WORKBUDDY_HOME, 'skills'), home('.codebuddy', 'skills')],
    detect: [WORKBUDDY_HOME, home('.codebuddy')],
  },
};

const ALIASES = {
  agents: 'universal',
  'deepseek': 'dsh',
  'deepseek-harness': 'dsh',
  dshhome: 'dsh',
  wb: 'workbuddy',
  workbuddyai: 'workbuddy-ai',
  'wb-ai': 'workbuddy-ai',
};

function canonicalAgent(name) {
  const key = String(name).toLowerCase().trim();
  return ALIASES[key] || key;
}

function isDetected(key) {
  return (AGENTS[key].detect || []).some(exists);
}

function printHelp() {
  console.log(`llama-tune-skills v${VERSION}

用法:
  llama-tune-skills add [options]
  llama-tune-skills use [options]          # 等价于 add，并在结束后给出使用提示
  llama-tune-skills list [--json]
  llama-tune-skills agents                 # list 的别名

选项:
  -a, --agent <names>   目标平台，逗号分隔或重复传入，例如 claude-code,dsh,workbuddy
      --all             安装到本机检测到的所有平台
  -p, --project [dir]   工程级安装，默认当前目录；可指定目录
  -g, --global          用户级安装（跨工程可用）
  -s, --skill <name>    要安装的技能名，默认 ${SKILL_NAME}
      --link            使用软链接（Windows 下为 junction）
      --copy            使用文件复制（默认）
  -f, --force           覆盖已存在的同名技能目录
      --dry-run         只打印计划，不写入文件
  -y, --yes             跳过确认（当前版本无交互提示）
      --json            list 输出 JSON
  -h, --help            显示帮助
  -v, --version         显示版本

示例:
  llama-tune-skills add -a claude-code,codex,codebuddy,dsh,workbuddy,workbuddy-ai
  llama-tune-skills add --all -g --dry-run
  llama-tune-skills add -a dsh,workbuddy --project ./my-project
`);
}

function fail(message) {
  throw new Error(message);
}

function parseArgs(argv) {
  const opts = {
    command: null,
    agents: [],
    all: false,
    project: null,
    global: false,
    link: false,
    force: false,
    dryRun: false,
    yes: false,
    json: false,
    help: false,
    version: false,
    skill: null,
    source: null,
  };

  let i = 0;
  if (argv[0] && !argv[0].startsWith('-')) {
    opts.command = argv[0].toLowerCase();
    i += 1;
  }

  const take = (flag) => {
    const value = argv[i + 1];
    if (value === undefined || value.startsWith('-')) fail(`${flag} 缺少参数`);
    i += 1;
    return value;
  };

  for (; i < argv.length; i += 1) {
    const arg = argv[i];
    switch (arg) {
      case '-a':
      case '--agent':
        opts.agents.push(
          ...take(arg)
            .split(',')
            .map((item) => item.trim())
            .filter(Boolean),
        );
        break;
      case '--all':
        opts.all = true;
        break;
      case '-p':
      case '--project': {
        const next = argv[i + 1];
        if (next && !next.startsWith('-')) {
          opts.project = path.resolve(next);
          i += 1;
        } else {
          opts.project = process.cwd();
        }
        break;
      }
      case '-g':
      case '--global':
        opts.global = true;
        break;
      case '-s':
      case '--skill':
        opts.skill = take(arg);
        break;
      case '--link':
        opts.link = true;
        break;
      case '--copy':
        opts.link = false;
        break;
      case '-f':
      case '--force':
        opts.force = true;
        break;
      case '--dry-run':
        opts.dryRun = true;
        break;
      case '-y':
      case '--yes':
        opts.yes = true;
        break;
      case '--json':
        opts.json = true;
        break;
      case '-h':
      case '--help':
        opts.help = true;
        break;
      case '-v':
      case '--version':
        opts.version = true;
        break;
      default:
        if (arg.startsWith('-')) fail(`未知参数: ${arg}`);
        if (arg.includes('/') || arg.startsWith('http')) {
          opts.source = arg;
        } else {
          opts.agents.push(arg);
        }
    }
  }

  if (!opts.command) opts.command = 'help';
  if ((opts.command === 'add' || opts.command === 'use') && !opts.global && !opts.project) {
    opts.project = process.cwd();
  }
  return opts;
}

function validateOpts(opts) {
  if (opts.project && opts.global) fail('--project 和 --global 不能同时使用');
  if (opts.skill && opts.skill !== SKILL_NAME && opts.skill !== '*') {
    fail(`本包只包含技能 "${SKILL_NAME}"，不支持 --skill ${opts.skill}`);
  }
  if (!exists(SKILL_FILE)) fail(`找不到技能入口: ${SKILL_FILE}`);
}

function selectedAgents(opts) {
  let keys;
  if (opts.all) {
    keys = Object.keys(AGENTS).filter(isDetected);
    if (!keys.length) fail('未检测到任何已安装平台，请改用 --agent 明确指定');
  } else if (opts.agents.length) {
    keys = [...new Set(opts.agents.map(canonicalAgent))];
    const unknown = keys.filter((key) => !AGENTS[key]);
    if (unknown.length) {
      fail(`未知平台: ${unknown.join(', ')}。可运行 list 查看支持的 ID`);
    }
  } else {
    fail('缺少目标平台，请使用 --agent 或 --all；运行 help 查看用法');
  }
  return keys;
}

function targetDirs(key, opts) {
  const spec = AGENTS[key];
  if (opts.project) {
    return spec.project.map((relative) =>
      path.resolve(opts.project, ...relative.split('/')),
    );
  }
  return spec.global;
}

function copyFilter(source) {
  const relative = path.relative(ROOT, source);
  if (!relative) return true;
  const topLevel = relative.split(path.sep)[0];
  return !EXCLUDED_TOP_LEVEL.has(topLevel);
}

function isSameOrInside(child, parent) {
  const relative = path.relative(parent, child);
  if (!relative) return true;
  return !relative.startsWith('..') && !path.isAbsolute(relative);
}

function overlaps(a, b) {
  const normalizedA = path.resolve(a).toLowerCase();
  const normalizedB = path.resolve(b).toLowerCase();
  return (
    isSameOrInside(normalizedA, normalizedB) ||
    isSameOrInside(normalizedB, normalizedA)
  );
}

function copySkill(sourceDir, destDir, installDest) {
  const entries = fs.readdirSync(sourceDir, { withFileTypes: true }).filter((entry) => {
    const source = path.join(sourceDir, entry.name);
    return copyFilter(source) && !overlaps(source, installDest);
  });

  fs.mkdirSync(destDir, { recursive: true });
  for (const entry of entries) {
    const source = path.join(sourceDir, entry.name);
    const dest = path.join(destDir, entry.name);
    if (entry.isDirectory()) {
      copySkill(source, dest, installDest);
    } else {
      fs.copyFileSync(source, dest);
    }
  }
}

function install(opts) {
  validateOpts(opts);
  const keys = selectedAgents(opts);
  const destinations = [];

  for (const key of keys) {
    for (const dir of targetDirs(key, opts)) {
      const dest = path.join(dir, SKILL_NAME);
      const normalized = path.resolve(dest).toLowerCase();
      if (!destinations.some((item) => item.normalized === normalized)) {
        destinations.push({ key, dest, normalized });
      }
    }
  }

  const scope = opts.project ? 'project' : 'global';
  let changed = 0;
  let skipped = 0;

  console.log(`技能: ${SKILL_NAME}`);
  console.log(`来源: ${ROOT}`);
  console.log(`作用域: ${scope}`);
  if (opts.source) console.log(`源参数已忽略（本安装器始终安装随包技能）: ${opts.source}`);
  console.log('');

  for (const { key, dest } of destinations) {
    const alreadyExists = exists(dest);
    console.log(`[${key}] ${dest}${alreadyExists ? '  (已存在)' : ''}`);
    if (opts.dryRun) continue;

    if (alreadyExists && !opts.force) {
      skipped += 1;
      console.log('  跳过：如需覆盖请加 --force');
      continue;
    }

    fs.mkdirSync(path.dirname(dest), { recursive: true });
    if (alreadyExists) fs.rmSync(dest, { recursive: true, force: true });

    if (opts.link) {
      fs.symlinkSync(ROOT, dest, process.platform === 'win32' ? 'junction' : 'dir');
      console.log('  已链接');
    } else {
      copySkill(ROOT, dest, dest);
      console.log('  已复制');
    }
    changed += 1;
  }

  console.log('');
  if (opts.dryRun) {
    console.log(`预演完成：共 ${destinations.length} 个目标，未写入文件。`);
  } else {
    console.log(`完成：${changed} 个目标已安装，${skipped} 个目标已跳过。`);
  }
}

function printList(opts) {
  const rows = Object.keys(AGENTS).map((key) => {
    const spec = AGENTS[key];
    return {
      id: key,
      name: spec.display,
      detected: isDetected(key),
      project: spec.project,
      global: spec.global,
    };
  });

  if (opts.json) {
    console.log(JSON.stringify({ skill: SKILL_NAME, agents: rows }, null, 2));
    return;
  }

  console.log(`可安装技能: ${SKILL_NAME}`);
  console.log('平台 ID'.padEnd(22) + '名称'.padEnd(28) + '本机检测');
  for (const row of rows) {
    console.log(
      row.id.padEnd(22) + row.name.padEnd(28) + (row.detected ? '已检测到' : '-'),
    );
    console.log(`  project: ${row.project.join(', ')}`);
    console.log(`  global : ${row.global.join(', ')}`);
  }
  console.log('\n官方 skills CLI 未覆盖 dsh / workbuddy / workbuddy-ai，本安装器已补齐。');
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    printHelp();
    return;
  }
  if (opts.version) {
    console.log(VERSION);
    return;
  }
  if (opts.command === 'list' || opts.command === 'agents') {
    printList(opts);
    return;
  }
  if (opts.command === 'help') {
    printHelp();
    return;
  }
  if (opts.command === 'add' || opts.command === 'use') {
    install(opts);
    if (opts.command === 'use') {
      console.log('\n重启或刷新对应 Agent 会话后，用自然语言描述 llama.cpp 调优任务即可触发该技能。');
    }
    return;
  }
  fail(`未知命令: ${opts.command}。运行 help 查看用法`);
}

try {
  main();
} catch (error) {
  console.error(`错误: ${error.message}`);
  process.exitCode = 1;
}
