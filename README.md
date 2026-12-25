# Metaculus FutureEval Forecasting Bot (Stage 1 & Stage 2)

面向 Metaculus FutureEval 20 题分层基准集的可运行预测与离线评测工程：
- **阶段一**：最小全题型架构验证、防泄露隔离、CDF 标准化与容错解析。
- **阶段二**：严格时间截断的检索路由与证据包缓存、两阶段推理（盲估基率 `P0` -> 证据更新与口径核对）、多路采样/多模型均值集成与离线评分复盘。

## 目录结构

```text
.
├── futureeval_summer2026_20q.json   # 20 题基准集（8 binary / 5 numeric / 3 discrete / 4 multiple_choice）
├── .env.example                     # 环境变量模板
├── .gitignore                       # 已忽略 .env 与 runs/
├── pyproject.toml                   # Python 依赖配置
├── cache/
│   └── evidence_bundles/            # 固化缓存的 20 题防剧透证据包 (<post_id>.json)
├── src/
│   ├── config.py                    # 读取 .env、并发/超时、[0.03, 0.97] 截断与 ENSEMBLE_MODELS 配置
│   ├── sanitizer.py                 # 严格防泄露清洗器：剥离 resolution / actual_resolve_time / bot_aggregate_reference
│   ├── schemas.py                   # Pydantic 模型：SanitizedQuestion、EvidenceBundle、4 类题型预测与汇总
│   ├── cdf.py                       # _standardize_cdf(cdf)、分位数转 201 点 CDF 与校验
│   ├── llm_client.py                # OpenAI 兼容同步/异步客户端、重试（含 HTTP 200 包裹报错/限流）、JSON/正则容错解析
│   ├── retrieval.py                 # 正则+便宜模型领域/官方 URL 识别、时间安全检索路由、长文本压缩与证据包缓存
│   ├── forecaster.py                # MinimalForecaster（阶段一）与 TwoStageForecaster（阶段二两阶段推理+均值集成）
│   ├── evaluator.py                 # 离线评分器（唯一允许读取 resolution 与 bot_aggregate_reference 的模块）
│   ├── metaculus_adapter.py         # Metaculus API 接口壳子（默认 dry-run、私有评论 is_private=true、提交前查重）
│   ├── run_stage1.py                # 阶段一 20 题冒烟入口 -> runs/stage1_smoke/
│   └── run_stage2.py                # 阶段二 20 题检索+预测+评测入口 -> runs/stage2_eval/
└── tests/
    ├── test_stage1.py               # 阶段一单元测试与离线冒烟
    └── test_stage2.py               # 阶段二时间截断、缓存、两阶段集成与评分器测试
```

## 快速开始

### 1. 环境与依赖

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install pydantic httpx python-dotenv pytest
```

### 2. 配置 `.env`

```bash
cp .env.example .env
```

填入 `DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL`（可选配置 `ENSEMBLE_MODELS`、`ENSEMBLE_SAMPLES`、`ASKNEWS_CLIENT_ID`、`ASKNEWS_CLIENT_SECRET`）。

### 3. 运行阶段一（无检索冒烟）

```bash
.venv/bin/python -m src.run_stage1
```

输出到 `runs/stage1_smoke/predictions.jsonl` 与 `summary.json`。

### 4. 运行阶段二（时间截断检索 + 两阶段推理 + 自动离线评分）

```bash
.venv/bin/python -m src.run_stage2
```

常用参数：

```bash
# 指定采样路数（默认 2 路均值集成）与并发
.venv/bin/python -m src.run_stage2 --samples 2 --concurrency 6

# 强制刷新 cache/evidence_bundles/ 缓存（默认复用已锁定的证据包）
.venv/bin/python -m src.run_stage2 --refresh-cache

# 离线 Mock 全链路测试（不消耗 Token）
.venv/bin/python -m src.run_stage2 --mock --output-dir runs/stage2_mock
```

运行完成后自动产出：
- `cache/evidence_bundles/<post_id>.json`：20 题严格时间截断（`< scheduled_close_time`）的固化证据包。
- `runs/stage2_eval/predictions.jsonl` & `summary.json`：20 题预测记录（含 `stage1_base_rate`、集成成员与口径核对）。
- `runs/stage2_eval/score_report.json` & `score_report.md`：总分、分题型均分、与 `bot_aggregate_reference` 对比表以及最差 5 题扣分定位。

### 5. 对任意一次运行做独立离线评分（`--predictions-path`）

使用 `src.evaluator` 可以对阶段一、阶段二或阶段三任意一次生成的 `predictions.jsonl` 进行统一评分与复盘：

```bash
# 评分阶段二结果
.venv/bin/python -m src.evaluator \
  --predictions-path runs/stage2_eval/predictions.jsonl \
  --output-dir runs/stage2_eval

# 评分阶段一基线（用于对比阶段一 vs 阶段二收益）
.venv/bin/python -m src.evaluator \
  --predictions-path runs/stage1_smoke/predictions.jsonl \
  --output-dir runs/stage1_eval
```

可选参数：
- `--dataset`：指定基准集 JSON 路径（默认 `futureeval_summer2026_20q.json`）
- `--output-dir`：指定 `score_report.json` 与 `score_report.md` 输出目录（默认 `runs/stage2_eval`）
- `--evidence-dir`：指定证据包缓存目录，用于辅助判定“检索缺失”（默认 `cache/evidence_bundles`）

### 6. 运行阶段三（锁死证据包控制变量 A/B 实验）

在阶段二已固化 `cache/evidence_bundles/` 的前提下，一键跑完 `config/ab_experiments.json` 中的多组对照实验（`exp_a_cheap_single`、`exp_b_strong_single`、`exp_c_ensemble`、`exp_d_agent`），自动调用 `src/evaluator.py` 并生成 `runs/stage3_ab/ab_comparison.md` 与推荐生产配置 `config/prod.json`：

```bash
# 运行全部 4 组 A/B 实验
.venv/bin/python -m src.run_ab --concurrency 6

# 仅跑指定实验组
.venv/bin/python -m src.run_ab --experiments exp_a_cheap_single exp_b_strong_single exp_c_ensemble

# 单独重生成 A/B 对比表与 config/prod.json
.venv/bin/python -m src.compare_ab

# 模拟 Metaculus 练习区 (bot-testing-area, Project ID 32977) 完整 dry-run 提交流程
.venv/bin/python -m src.metaculus_adapter --tournament-slug bot-testing-area --project-id 32977
```

上线至 `bot-testing-area`（Project ID `32977`）及 12 月 28 日 MiniBench 的完整配置、GitHub Actions + `cron-job.org` 20 分钟定时触发与监控告警清单见 [LAUNCH_CHECKLIST.md](LAUNCH_CHECKLIST.md)。

### 7. 运行全部测试

```bash
.venv/bin/pytest -v
```
