# The-Hand-of-the-Discussion-Group

## 项目说明

本仓库包含独立的冒险岛视觉识别与路线控制原型及长期项目记录。主要程序位于 [`prototype/`](prototype/)，运行环境和使用方法见 [`prototype/README.md`](prototype/README.md)。当前功能仍在开发中，角色定位、路线导航和攀爬尚未完成目标客户端验收。

参考资料、模型训练套件、运行日志和虚拟环境未纳入仓库。地图素材仅包含本项目整理后的全景、校准与平台数据。


---

## 同步到 GitHub（本项目专用）

本机 `git push` 到 github.com 会被网络阻断（300s 超时），因此改用 **GitHub REST Git Data API** 同步。

**首次使用**

1. 生成 token：https://github.com/settings/tokens/new → 勾选 **repo** → 生成；
2. 双击项目根目录的 **`同步到GitHub.cmd`**；
3. 按提示粘贴 token（输入不回显），脚本会验证并保存到 `.secrets/github_token`（已 gitignore，不会上传）。

**以后每次更新**

- 双击 `同步到GitHub.cmd`，或 `python tools/sync_github.py`；
- 只上传**变化的文件**（先本地算 git blob SHA 与远端树比对），一次提交包含新增/修改/删除；
- 想先看会改什么：`python tools/sync_github.py --dry-run`；
- 换 token：`python tools/sync_github.py --init-token`。

> token 可随时在 GitHub 设置里撤销；撤销后同步会提示重新输入。
