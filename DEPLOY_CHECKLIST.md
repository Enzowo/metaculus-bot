# Metaculus FutureEval Bot 云端全自动部署清单 (`DEPLOY_CHECKLIST.md`)

本指南用于将本项目部署到 **GitHub Actions + cron-job.org**（每 20 分钟自动巡检并提交新题，已答题自动幂等跳过）。

---

## 1. GitHub Repository Secrets 配置清单

打开 GitHub 仓库 → **Settings → Secrets and variables → Actions → New repository secret**，逐项添加以下密钥：

| Secret 名称 | 必填 | 说明 | 示例 / 默认值 |
| --- | :---: | --- | --- |
| `METACULUS_TOKEN` | **必填** | Metaculus Bot 账号 API Token（拉取开放题、管理员澄清评论、提交预测与私有评论） | 40 位字符 Token |
| `DEEPSEEK_API_KEY` | **必填** | DeepSeek / OpenAI 兼容推理接口密钥 | `sk-...` |
| `DEEPSEEK_BASE_URL` | 可选 | OpenAI 兼容网关地址（不填默认 `https://api.deepseek.com/v1`） | `https://api.deepseek.com/v1` |
| `DEEPSEEK_MODEL` | 可选 | 低成本摘要压缩模型（不填默认 `deepseek-flash`） | `deepseek-flash` |
| `STRONG_MODEL_1` | 可选 | 正式预测强模型（不填默认沿用 `config/prod.json` 中的 `deepseek-v4-pro`） | `deepseek-v4-pro` |
| `ENSEMBLE_MODELS` | 可选 | 跨家族集成模型逗号列表；留空时使用单强模型，填入后一键开启多模型均值集成 | `deepseek-v4-pro,anthropic/claude-3.7-sonnet` |
| `TAVILY_API_KEY` | **推荐** | Tavily 实时网页/新闻搜索 API Key（已自动屏蔽 `metaculus.com` 防 CP 泄漏） | `tvly-...` |
| `ASKNEWS_CLIENT_ID` | 可选 | AskNews OAuth2 Client ID（与 Tavily 同时配置时会并行抓取） | UUID 字符串 |
| `ASKNEWS_CLIENT_SECRET` | 可选 | AskNews OAuth2 Client Secret | Secret 字符串 |

> **安全红线**：
> - 严禁把 `.env` 提交到 Git 仓库（确认 `.gitignore` 包含 `.env`）。
> - 所有评论提交固定 `is_private=true`，且检索层已彻底禁止抓取 Metaculus 社区预测（CP）。

---

## 2. 创建用于触发 GitHub Actions 的 Fine-Grained PAT

打开 GitHub 右上角头像 → **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**：

1. **Repository access**：仅选择本 Bot 所在仓库（`Only select repositories`）。
2. **Repository permissions**：
   - **Actions**：`Read and write`（用于调用 `workflow_dispatch`）
   - 其余权限全部保持 `No access`（最小权限原则）。
3. 复制生成的 Token（形如 `github_pat_...`），供下一步 `cron-job.org` 使用。

---

## 3. `cron-job.org` 精确触发配置（每 20 分钟一次）

为什么用 `cron-job.org` 触发 `workflow_dispatch` 而不是 GitHub 原生 `schedule`？  
GitHub Actions 原生 `schedule` 在高峰期常延迟 15–60 分钟且容易漏触发；通过 `cron-job.org` 调 `workflow_dispatch` 可稳定准点触发，配合 workflow 中的 `concurrency.cancel-in-progress: false` 和代码内幂等防重，安全无重提。

登录 [cron-job.org](https://console.cron-job.org/) → **CREATE CRONJOB**，按以下参数精确填写：

### 基本设置
- **Title**：`Metaculus MiniBench Bot (every 20m)`
- **URL**：
  ```text
  https://api.github.com/repos/<OWNER>/<REPO>/actions/workflows/run_bot.yml/dispatches
  ```
  > 将 `<OWNER>` 和 `<REPO>` 替换为你的 GitHub 用户名/组织名和仓库名。
- **Execution schedule**：选择 **Custom** 或 **Every 20 minutes**（Cron 表达式：`*/20 * * * *`）。

### 高级请求设置（ADVANCED Tab）
- **Request method**：`POST`
- **Headers**（逐条添加以下 4 个请求头）：
  | Header Name | Header Value |
  | --- | --- |
  | `Accept` | `application/vnd.github+json` |
  | `Authorization` | `Bearer <你的_GITHUB_FINE_GRAINED_PAT>` |
  | `X-GitHub-Api-Version` | `2022-11-28` |
  | `Content-Type` | `application/json` |
  | `User-Agent` | `cron-job-org-metaculus-bot` |

- **Request body**（JSON 原文）：
  - **正式赛 MiniBench 触发体**：
    ```json
    {"ref":"main","inputs":{"tournament":"minibench","max_questions":"20","dry_run":"false","concurrency":"3"}}
    ```
  - **练习区干跑测试体（上线前建议先跑一次）**：
    ```json
    {"ref":"main","inputs":{"tournament":"bot-testing-area","max_questions":"4","dry_run":"true","concurrency":"3"}}
    ```

- **Request timeout**：`30` 秒（GitHub dispatch API 通常在 1 秒内返回）。
- **Expected HTTP status**：`204 No Content`（GitHub 收到 dispatch 后返回 `204` 即代表触发成功）。

---

## 4. 上线前验证与日常巡检

1. **手动验证 workflow**：在 GitHub 仓库 → **Actions → Metaculus FutureEval Live Bot → Run workflow**：
   - 先用 `tournament=bot-testing-area`、`max_questions=4`、`dry_run=true` 跑通一次；
   - 查看日志末尾确认 `RUN COUNTERS | scanned=... | already_forecasted=... | submitted_ok=... | failed=0`。
2. **开启 `cron-job.org`**：点击 **TEST RUN** 确认返回 `204 No Content`，随后启用每 20 分钟定时任务。
3. **审计产物**：每次运行都会自动上传 `runs/live_summary.json` 到 GitHub Actions Artifacts（保留 14 天），包含每题信源状态、`has_verified_live_evidence`、CDF 长度校验、耗时与提交回执。
4. **紧急暂停 / 切干跑**：如需临时停提交，只需在 `cron-job.org` 暂停任务，或把 Request body 中的 `"dry_run":"false"` 改为 `"dry_run":"true"`。
