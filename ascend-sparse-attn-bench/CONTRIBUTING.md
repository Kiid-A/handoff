# 贡献与运行指南

选一个正式用例的长度和输入精度，例如：

```sh
python scripts/select_case.py text_fineweb_docwindow_32k --length 131072 --dtype fp16
```

输出是具体档位的元数据。可见元素的分母和各档结果见[分档表](docs/CASE_VARIANTS.md)；选择并集、交集或文档内坐标前，先看[组合规则实例](docs/MASK_COMPOSITION.md)。

## 在 GitHub 网页上贡献

1. **改说明**。打开对应的 README，点铅笔图标。写清样本来源、如何取得，以及它能检查哪个算子行为。
2. **交新用例**。在仓库首页点 **Add file → Upload files**，将准备好的 `metadata/<case_id>/` 目录连同其中的 `meta.json`、说明和掩码图一起拖入。上传前确认预览路径含用例 ID。大张量放团队附件库，JSON 中填地址和摘要。
3. **发起审阅**。点 **Commit changes**，选择创建新分支并发起 pull request。在 PR 的 **Files changed** 查看格式和图片，再看 **Checks** 的结果。
4. **更新索引**。用例表由元数据生成。增加用例时，可以把 AI 或维护者运行 `python scripts/validate_schema.py --write-index` 生成的 `metadata/README.md` 和仓库首页 README.md 一起上传到同一分支。如果检查提示“用例表已过期”，在该 PR 中请维护者补一次即可。


## 一分钟跑通

在仓库根目录用 Python 3.11 或更新版本执行：

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/validate_schema.py
python scripts/make_fixture.py
python datasets/build_moba_block_case.py
python datasets/build_svg_video_case.py
python datasets/extract_flashinfer_dsa.py  # 需联网拉取固定 commit 的上游 DSA 索引
python datasets/extract_flashinfer_gqa_paged.py  # 需联网拉取固定 commit 的上游 GQA 分页表
python scripts/validate_schema.py --require-payloads
python -m unittest discover -s tests
```

第一遍校验会跳过缺失附件（显示“附件未检查”）。接着生成离线附件（`make_fixture.py`、`build_moba_block_case.py`、`build_svg_video_case.py`）并联网拉取 FlashInfer 上游索引（`extract_flashinfer_dsa.py`、`extract_flashinfer_gqa_paged.py`），第二遍 `--require-payloads` 会核对全部索引内容、SHA-256 摘要与 `stats.visible_elements`。用例表中的 corpus_derived 表示从实际语料或线上 Trace 派生的输入。

## 提交新用例

1. 从规范里选一个最接近的范例，在 `metadata/<case_id>/meta.json` 填来源、形状和掩码。真实模型导出的附件交给团队存储，版本路径和摘要写入 JSON。
2. 运行 `python scripts/validate_schema.py --write-index`，检查生成的表。提交元数据、需要的生成脚本及用例表。
3. 首次克隆后执行 `git config core.hooksPath .githooks` 可启用本地推送检查。GitHub 上将 `metadata` 设为主分支必需的状态检查。检查覆盖提交历史，单文件上限为 5,000,000 字节。

给 AI 的任务可以直接写成：

> 阅读 AGENTS.md 和 SCHEMA_SPEC.md。根据给定的上游版本和测试入口提取一个用例，保留索引单位和坐标。说明哪些数据来自上游，哪些是合成的。更新汇总表，运行校验，报告一行可手算核对的结果及附件检查状态。

## 接算子

`scripts/cases.py` 提供 `load_case(case_id, require_payloads=True)`，返回元数据和原始索引数组。纯规则用例的数组为 None。小尺寸 FP32 参考见 `scripts/golden_ref.py`。性能测试分别记录规则或索引的生成时间、掩码就绪后的完整 attention 时间；后者包含读索引、KV 搬运、QK、softmax 和 PV。

## 取附件和看掩码

`python datasets/download_payloads.py text_dsa_selected_8` 会在本地重建并核对教学附件。NAS 使用 `--nas-root 挂载目录`，例如 nas://team/v1/a.npz 对应挂载目录下的 team/v1/a.npz。OBS 使用已配置访问权限的 obsutil。

`python scripts/visualize_mask.py text_reference_sinkwindow_8 --block 2 --out .cache/window.png` 会画出每个块的可见比例并列出 Full、Partial、Empty 数量。FP32 参考模块使用可选依赖 PyTorch，接算子前请在对应训练环境导入。

## 从干净目录验一次能不能用

在装有 CPU 版 PyTorch 和 requirements.txt 依赖的环境，克隆仓库后执行以下两行。第一行取回教学附件，第二行用固定种子生成 Q/K/V，按用例精度取整，再以 FP32 计算。程序逐行取出预先指定的 KV 位置核对 O 和 LSE，也会故意漏掉一个 sink，检查输出差异能否被检出。

```sh
python datasets/download_payloads.py text_dsa_selected_8
python scripts/replay_examples.py
```

收录上游样本时，请写清上游版本、原始用例入口、取数命令和预期结果，让另一位同事从空缓存复跑。用例表中的 synthetic 说明输入是合成的。生产形状和 950 算子结果需要对应的来源与实测记录。
