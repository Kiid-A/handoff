# 贡献规则

- 新建或修改用例前，阅读 SCHEMA_SPEC.md 和对应的样例。
- 来源写到具体版本和入口。生成的测试数据标 synthetic。
- 先检查索引的单位、坐标、head 共享和掩码极性，再写转换。
- 每个用例放在 metadata/<case_id>/meta.json。
- Git 只保存轻量元数据、文档和脚本。附件放在约定存储。
- 修改 metadata 后运行 python scripts/validate_schema.py --write-index，再运行 python scripts/validate_schema.py。
- 有附件的环境须加 --require-payloads。没有检查的附件如实标明。
- 修改规范时同步 schema.json、SCHEMA_SPEC.md、样例和相应测试。
