# RSInfer 公开包仓库贡献指南

[English](CONTRIBUTING.md) | [简体中文](CONTRIBUTING_zh.md)

欢迎向 [RSInfer](https://github.com/open-agent-infra/RSInfer) 官方开源包目录贡献模型、硬件算子、状态单元、层实现、调度策略或可选特性！

## 信任分层与发布路径

RSInfer 包生态采用类似 Homebrew Core / Conda-forge 的**双层信任模型**：

1. **官方审校源（`open-agent-infra/rsinfer-packages`）**
   - 合入 `main` 后由 GitHub Actions 自动构建并发布为只读静态源 `https://open-agent-infra.github.io/rsinfer-packages`。
   - 外部贡献者通过 **Pull Request** 提交；`main` 分支受分支保护规则与必过 CI 门禁保护，禁止绕过审核直接推送。
   - **已发布版本严格不可变**：某个 `(name, version, variant)` 一旦发布，其压缩包和 SHA-256 永不覆盖；任何代码或配置改动都必须递增 `package.toml` 中的 `[package].version`。
2. **第三方自建源（开放、去中心化）**
   - 任何团队或个人都可以用 `rsinfer pkg build-static` 在自己的 GitHub Pages / 对象存储上托管静态源，或用 `rsinfer pkg serve-registry --auth-token ...` 运行带鉴权的 HTTP 源。
   - 使用方显式执行 `rsinfer pkg config add-registry <URL>` 挂载第三方源，或直接安装本地目录（`rsinfer pkg install ./my-pkg -w ./ws`）。

## 提 PR 前的检查清单

在提交 PR 前，请先对着裸核心 `RSInfer`（`master`）在本地完成验证：

1. **包目录规范** —— 将包放在 `packages/<category>/<name>/` 下，包含：
   - `package.toml`：合法的 SemVer 版本号（`[package].version`），以及准确的 `[compat]`、`[provides]`、`[requires]`、`[recommends]`、`[verify].pytest`。
   - `units/`：装配进 `<workspace>/engine/` 的单元源码（**严禁**覆盖 `engine/core/`、`engine/unit/` 或 `engine/framework.toml`）。
   - 可选 `recipe.py`（模型包 `category = "model"` 建议提供，用于接入 CLI 的 `serve`/`checkpoint` 配方）。
   - 自包含的 `tests/`，能在隔离工作区中通过 `rsinfer pkg verify -w ./ws --pytest` 运行。
2. **版本递增（不可变约束）** —— 修改已有包时，必须递增 `package.toml` 里的 `[package].version`（如 `0.1.0` → `0.1.1` 或 `0.2.0`）。在相同版本号下修改文件内容会被 CI 的不可变检查直接拦截。
3. **本地跑通验证**：
   ```sh
   # 在裸核心 RSInfer 仓库目录下执行：
   ./deploy/bin/rsinfer pkg install <your-pkg> -w /tmp/ws-test --registry /path/to/rsinfer-packages/packages --mode copy
   ./deploy/bin/rsinfer pkg verify -w /tmp/ws-test --pyright --pytest
   ```
4. **安全与合规要求**：
   - 运行时单元中禁止出现外联 HTTP 客户端（`urllib`、`http`、`requests`、`httpx`、`aiohttp`）或动态代码/进程执行（`eval`、`exec`、`__import__`、`os.system`、`os.popen`、`os.exec*`、`os.spawn*`）。
   - 包目录内禁止包含任何符号链接，禁止硬编码凭据、Token 或私钥；移植/适配第三方开源代码须保留原始 `LICENSE.*` 文件。

## 自动化 CI 门禁（`verify-packages`）

每个 PR 都会以最小只读权限（`contents: read`）自动触发 `.github/workflows/verify-pr.yml`，依次执行 5 道检查：

1. **清单与边界安全**：校验 `package.toml` 格式、禁止覆盖核心框架路径、禁止包内符号链接、重复变体检测与确定性打包。
2. **版本不可变校验**：同时对比 `origin/main` 与线上已发布的 `v1/index.json` 的摘要与完整归档 tar 内容（覆盖 `tests/`、`DESIGN.md`、`LICENSE*` 及文件权限），确保任何已发布版本未被篡改。
3. **静态安全与合规审计**：阻断高危运行时导入/调用及凭据/私钥模式；将低层原语（`subprocess`、`socket`、`ctypes`、`pickle`、`marshal`、`base64` 及动态 `import_module`）汇总到 GitHub Actions Job Step Summary 供人工审校重点核查。
4. **裸核心集成验证（100% 变体覆盖）**：将目录中全部包变体（模型、特性以及独立策略/算子/状态/层包）装配到 `RSInfer`（`master`）裸核心工作区并运行 `pkg verify --pyright --pytest`（Gate 0–3）。
5. **静态索引构建干跑**：验证整个包目录能干净打包生成 `v1/index.json`。
