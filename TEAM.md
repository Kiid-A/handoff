# 现场轮班与实验交接

7 人共用 3～4 个登录入口。群里只填 **成员代号、日期、上午/下午**，全天占两格。每格默认 3 人，确认第 4 个账号可用后再加人。超额时优先留给只有这段时间能到场的人。到场选空闲账号，不预绑人。**有账号不等于有卡**，卡号和计时窗口另向现场确认。

## 每班怎么做

在新终端加载现场统一配置后，以成员 `m01` 为例：

```bash
work m01
git fetch origin
```

- **本人换账号**：继续用同一个 `members/m01/project`。先看 `work` 打印的分支、未提交修改和提交人。不要让两个终端或 Agent 同时写这个副本。
- **换人接任务**：在自己的副本里读共享目录的 `tasks/p1-pair.md`。确认上班人已停止写入、当前工作区干净，再按下表操作。一次只让一人维护该任务分支。

| 场景（以 `task/p1-pair` 为例） | 在个人副本中执行 |
|---|---|
| 首次开任务 | `git switch -c task/p1-pair origin/main` |
| 首次接别人已推送的任务 | `git switch --track origin/task/p1-pair` |
| 自己已有该分支 | `git switch task/p1-pair && git merge --ff-only origin/task/p1-pair` |

接手时用 `git rev-parse HEAD` 核对交接提交。分支已分叉、提交不符或有未交接修改时先找上一位确认，不强制重置。由集成负责人审查测试后合入 `main`。

从 [README](README.md) 的 CPU 校验开始。每次换新 `runs/<任务>-<成员>-<序号>/`，不覆盖上次结果。只用本次分配的逻辑卡，同卡不并行计时。给 Codex 等工具提供[实验提示](AGENT_PROMPT.md)、本班任务、已脱敏的上班记录和本次卡号；只在自己的副本里操作。共享区不存个人登录凭据、完整会话或密钥，使用现场批准的认证方式。

## 离场前：让下一位能复现

1. 停止自己的交互任务，确认计时结束。记录仍由调度系统托管的作业和负责人。检查 `git status` 和差异，选择性提交代码。由成员本人确认后执行 `git push -u origin task/p1-pair`；Agent 不自动推送。记录已推送的提交号，推送失败就标明“未同步”。
2. `runs/` 不随 Git 同步。原始记录留在原目录；将允许共享且已脱敏的 `run.json`、`samples.csv`（若有）和[报告](REPORT.md)复制到共享根下全新的 `results/<运行编号>/`。接班人从自己的终端确认能读取。
3. 在共享根的 `tasks/<任务>.md` 追加一条记录，通知接班人。退出个人 AI 会话，关闭终端并释放登录账号。

```text
日期/班次、交出人 → 接手人：
任务、分支、已推送提交号：
完成到哪一步、失败阶段或未测项：
复现命令、输入、软件版本、阈值依据：
共享结果相对路径、仍在运行的作业：
下一步、需重新申请的资源：
```

## 首次布置（现场负责人做一次）

所有账号使用相同的工具链或批准的 Docker 镜像、相同的共享挂载路径。将 `TEAM_ROOT` 设为现场公共数据盘下团队目录的绝对路径。请管理员为参与轮用的账号配置团队组、目录组继承和默认 ACL，让新建文件在换号后仍可读写。共享区按团队互信管理，成员目录不提供隐私隔离。

在已有交接仓库根目录执行。先确认 `main` 包含要交付的版本，目标裸仓库尚不存在。裸仓库只收发提交，不在里面写代码。

```bash
: "${TEAM_ROOT:?先设置共享根目录}"
mkdir -p "$TEAM_ROOT"/{repos,members,tasks,results,bin}
git init --bare --shared=group -b main "$TEAM_ROOT/repos/project.git"
git push "$TEAM_ROOT/repos/project.git" main
cp tools/work.sh "$TEAM_ROOT/bin/work.sh"
```

由维护者保护 `bin/` 和脚本，普通成员只读。每个登录账号在 Bash 或 Zsh 启动配置中设置 `TEAM_ROOT`，再执行 `source "$TEAM_ROOT/bin/work.sh"`。`work` 是当前 Shell 的函数，不切换系统用户、不启动容器、不自动拉取或覆盖代码。

每名成员只初始化一次，先设置自己的 `MEMBER`、`COMMIT_NAME`、`COMMIT_EMAIL`，例如成员代号用 `m01` 到 `m07`。所有个人目录都在公共仓库之外。

```bash
p="${TEAM_ROOT:?}/members/${MEMBER:?}/project"
git clone --no-local "$TEAM_ROOT/repos/project.git" "$p"
git -C "$p" config --local user.name "${COMMIT_NAME:?}"
git -C "$p" config --local user.email "${COMMIT_EMAIL:?}"
work "$MEMBER"
```

启用前用两个账号试交接：甲在测试分支提交并推送；乙换号进入同一成员副本，检查提交身份和新文件读写，再用另一成员副本接收该分支，核对提交号和结果文件。若 Git 报所有权异常，请管理员核对仓库归属，只为已审核的具体仓库配置 `safe.directory`，不要全局信任所有目录。
