# Metaculus FutureEval 上线前检查清单 (`LAUNCH_CHECKLIST`)

本清单用于将 Stage 3 A/B 胜出配置（[config/prod.json](config/prod.json)）安全切换至：
1. **练习区验证**：Metaculus `bot-testing-area`（Project ID：`32977`）
2. **正式比赛**：12 月 28 日 **MiniBench** 与 1 月 **春季主赛（Spring FutureEval）**

---

## 1. 生产配置与环境变量检查

### 1.1 必填 Secrets（本地 `.env` / GitHub Actions Secrets）

| 变量名 | 说明 | 练习区 (`32977`) | 正式赛 (MiniBench / 主赛) |
| --- | --- | --- | --- |
| `DEEPSEEK_API_KEY` | 模型推理 API Key | 必填 | 必填（确认余额与并发配额） |
| `DEEPSEEK_BASE_URL` | OpenAI 兼容端点（默认 `https://api.deepseek.com/v1`） | 必填 | 必填 |
| `DEEPSEEK_MODEL` | 便宜压缩/基线模型（如 `deepseek-flash`） | 必填 | 必填 |
| `STRONG_MODEL_1` | 主力强推理模型（如 `deepseek-v4-pro`） | 必填 | 必填 |
| `ENSEMBLE_MODELS` | 跨家族/多模型集成列表（逗号分隔，留空时读取 `config/prod.json`） | 可选 | 推荐填写 |
| `METACULUS_TOKEN` | Metaculus Bot 账号 API Token（非主号） | 必填 | 必填 |
| `METACULUS_PROJECT_ID` | 目标赛事 Project ID | `32977` | 切换为 MiniBench / 主赛 ID |
| `METACULUS_TOURNAMENT_SLUG` | 目标赛事 Slug | `bot-testing-area` | 切换为对应赛事 Slug |
| `ASKNEWS_CLIENT_ID` / `ASKNEWS_CLIENT_SECRET` | 实时新闻检索凭据（正式赛开题后启用） | 可选 | 强烈推荐 |
| `ALERT_WEBHOOK_URL` | Slack / 飞书 / 钉钉 / Discord 告警 Webhook | 可选 | 必填 |

### 1.2 上线前必做 Dry-Run 验收

在切真提交（`dry_run=False`）之前，必须先跑通端到端 dry-run 校验：

```bash
# 1. 跑全部单元测试（含防泄露、CDF 标准化、跨 50% 分歧收缩、沙箱计算）
.venv/bin/pytest -v

# 2. 模拟完整“拉题 -> 预测 -> 校验 -> 提交 Payload”链路（默认 bot-testing-area / Project ID 32977）
.venv/bin/python -m src.metaculus_adapter --tournament-slug bot-testing-area --project-id 32977
```

确认输出满足：
- [ ] `all_payloads_valid: true`
- [ ] `is_private_comment: true`（**严禁**公开评论泄露策略或违反赛事规则）
- [ ] `discrete` 题型按 `inbound_outcome_count + 1` 正确重采样并通过单调性与单 bin `<= 0.20` 校验
- [ ] 提交前查重 `skip_if_exists=True` 生效（避免同一题重复触发刷屏或扣费）
- [ ] 确认 `config/prod.json` 中 `max_tokens >= 16384`、`timeout_seconds >= 180`，强模型零截断、零超时

---

## 2. 练习区 (`bot-testing-area`, Project ID `32977`) 灰度切流步骤

1. 在 Metaculus 创建专用 Bot 账号并申请 Bot 标识，获取 `METACULUS_TOKEN`。
2. 先在练习区 `bot-testing-area`（Project ID `32977`）设置 `DRY_RUN=false` 手动触发一次 `workflow_dispatch`，核验：
   - [ ] 成功拉取练习区当前 Open 题目与管理员澄清评论（`fetch_admin_comments`）；
   - [ ] 预测与私有评论（`is_private=true`）在网页端可见且仅本人可见；
   - [ ] 紧接着重跑第二次，确认**所有已提交题目均被 `has_existing_forecast` 跳过（重复提交数为 0）**。
3. 连续观察练习区 24 小时定时触发无异常后，在 12 月 28 日前切换 `METACULUS_PROJECT_ID` / `METACULUS_TOURNAMENT_SLUG` 至 MiniBench（随后切换至 1 月春季主赛）。

---

## 3. GitHub Actions + `cron-job.org` 每 20 分钟 `workflow_dispatch` 触发配置

> **为何不用 GitHub 原生 `schedule`？** GitHub Actions 原生 `cron` 在高峰期常出现 15–60 分钟延迟甚至丢触发；而 MiniBench / FutureEval 部分题目开题窗口仅 3 小时，使用外部 `cron-job.org` 精准每 20 分钟调用 `workflow_dispatch` API 可确保高准点率与零漏题。

### 3.1 GitHub Actions Workflow 模板（`.github/workflows/metaculus_bot.yml`）

```yaml
name: Metaculus FutureEval Bot

on:
  workflow_dispatch:
    inputs:
      project_id:
        description: "Metaculus Project ID (32977 = bot-testing-area)"
        required: false
        default: "32977"
      tournament_slug:
        description: "Metaculus Tournament Slug"
        required: false
        default: "bot-testing-area"
      dry_run:
        description: "Dry run without submitting to Metaculus"
        required: false
        default: "true"

concurrency:
  group: metaculus-bot-${{ inputs.project_id || '32977' }}
  cancel-in-progress: false

jobs:
  forecast:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v4
      - name: Install dependencies
        run: |
          uv venv .venv --python 3.12
          uv pip install pydantic httpx python-dotenv
      - name: Run bot cycle
        env:
          DEEPSEEK_API_KEY: ${{ secrets.DEEPSEEK_API_KEY }}
          DEEPSEEK_BASE_URL: ${{ secrets.DEEPSEEK_BASE_URL }}
          DEEPSEEK_MODEL: ${{ secrets.DEEPSEEK_MODEL }}
          STRONG_MODEL_1: ${{ secrets.STRONG_MODEL_1 }}
          ENSEMBLE_MODELS: ${{ secrets.ENSEMBLE_MODELS }}
          METACULUS_TOKEN: ${{ secrets.METACULUS_TOKEN }}
          ASKNEWS_CLIENT_ID: ${{ secrets.ASKNEWS_CLIENT_ID }}
          ASKNEWS_CLIENT_SECRET: ${{ secrets.ASKNEWS_CLIENT_SECRET }}
          ALERT_WEBHOOK_URL: ${{ secrets.ALERT_WEBHOOK_URL }}
        run: |
          # 练习区/dry-run 验收入口（切真提交时替换为生产调度脚本）
          .venv/bin/python -m src.metaculus_adapter \
            --tournament-slug "${{ inputs.tournament_slug || 'bot-testing-area' }}" \
            --project-id "${{ inputs.project_id || '32977' }}"
```

### 3.2 `cron-job.org` 定时触发配置

1. 在 GitHub 生成一个 Fine-grained Personal Access Token（PAT），仅授予目标仓库的 **Actions: Read and write** 权限。
2. 登录 [cron-job.org](https://cron-job.org/) 创建 Cronjob：
   - **URL**：`https://api.github.com/repos/<OWNER>/<REPO>/actions/workflows/metaculus_bot.yml/dispatches`
   - **Schedule**：每 **20 分钟** 执行一次（`*/20 * * * *`）
   - **Request Method**：`POST`
   - **Request Headers**：
     - `Accept: application/vnd.github+json`
     - `Authorization: Bearer <GITHUB_FINE_GRAINED_PAT>`
     - `X-GitHub-Api-Version: 2022-11-28`
     - `Content-Type: application/json`
   - **Request Body**：
     ```json
     {
       "ref": "main",
       "inputs": {
         "project_id": "32977",
         "tournament_slug": "bot-testing-area",
         "dry_run": "false"
       }
     }
     ```
   - **期望返回码**：`204 No Content`（若返回 `401`/`403`/`422`，立即触发 cron-job.org 邮件失败通知）。
   - **Timeout**：设置为 `30s`，并开启连续失败 `>= 2` 次邮件告警。

---

## 4. 生产监控与“每日实际提交题数”告警要点

### 4.1 必监控核心指标

| 监控指标 | 告警阈值 | 风险与处理动作 |
| --- | --- | --- |
| **每日实际提交题数（`daily_submitted_count`）** | 比赛日连续 24h 为 `0`，或显著低于当日新开题数（`submitted < open_new_questions`） | **最高优先级（P0）**：排查 `cron-job.org` 停跑、PAT 过期、Metaculus API 变更或 `METACULUS_TOKEN` 失效 |
| **单轮失败/超时题数（`failed + llm_failed`）** | `> 0` | 检查 DeepSeek / 强模型余额、限流或超时设置，并在下一 20 分钟周期自动重试未提交题 |
| **`max_tokens` 截断次数（`truncation_count`）** | `> 0` | 检查提示词长度或将 `max_tokens` 维持在 `16384` 以上 |
| **CDF / 多选格式校验失败（`cdf_failed`）** | `> 0` | 立即检查 `_standardize_cdf` 与 `resample_cdf_for_metaculus` 日志，禁止带错提交 |
| **私有评论标志校验（`is_private != true`）** | 任何一次为 `false` | 熔断提交并检查 `metaculus_adapter.py` |
| **单日 API 费用估算（`daily_cost_usd`）** | 超过日预算阈值（例如 `$5/天`） | 防止死循环重复提交或异常重试刷爆额度 |

### 4.2 “每日实际提交题数”落地做法
1. 每次运行结束后，把结构化汇总行写入持久化日志（如 GitHub Actions Artifact 或外部轻量 KV / Webhook）：
   `{date_utc, project_id, open_fetched, skipped_duplicates, actually_submitted, failed, total_tokens, est_cost_usd}`。
2. 每日 UTC `00:05` 跑一次汇总告警任务（或在每天首次成功运行后汇总过去 24h）：
   - 推送日报到 `ALERT_WEBHOOK_URL`：**“过去 24h 新拉题 X 道，跳过重复 Y 道，实际成功提交 Z 道，失败 0 道，预估花费 $0.xx”**；
   - 若 **比赛期间 `actually_submitted == 0` 且 `open_fetched > 0`**，或 **过去 24h 无任何心跳记录**，立即发送高优红警，确保人工能在 3 小时关题窗口内介入。
