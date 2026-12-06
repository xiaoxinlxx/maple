# 无小地图实验程序：纯源码包

包含当前 GUI、定位后端适配、角色标定、单轮完整路线测试、受限按键服务、录像/失败报告，以及静态导入依赖的主程序和 WZ 解析代码。部分主程序模块由复用的标定对话框间接导入，因此一并保留。不是独立 EXE，不含 Python 解释器。

## 排除内容

不含模板图片、XFeat权重、缓存、日志、录像、历史结果、测试脚本或虚拟环境。地图与关联素材统一包含在 Map/ 文件夹下，保留程序所需层级；包括地图 IMG 和实际引用的全部 Obj IMG。此地图没有 Tile 条目，因此 Map/Tile/ 为空。仅保留必要的配置键，未打包原始完整配置。第三方源码许可证和来源信息保留。

## 使用

建议解压到单独目录。地图素材已完整附带；运行前仍需补齐角色模板（或重新标定）与XFeat权重：

- Map/：已包含101000000地图及其关联的全部静态场景素材，无需另行补齐该地图的Tile/Obj。
- assets/templates/：角色名牌、服饰/全身特征模板及 player_profile.json 等配套数据；也可在 GUI 重新标定角色。
- no_minimap_lab/calibration/：如果希望沿用实验程序的已有标定，自行复制其中的图片及配套配置。
- no_minimap_lab/third_party/xfeat/weights/xfeat.pt：XFeat 模型权重。可用 `python -m no_minimap_lab.install_xfeat` 下载固定版本的源码与权重；该操作需要网络，打包时没有执行。

Windows、Python 3.12。基础Python依赖见 requirements-source.txt；XFeat需另行安装适配显卡/CUDA的PyTorch，SIFT不需要XFeat权重。FFmpeg需另行安装并加入PATH，用于失败录像MP4导出。包内没有安装程序或这些外部二进制文件。

双击“启动无小地图定位.cmd”，或执行：

```powershell
python -m no_minimap_lab.run --map-id 101000000 --backend xfeat-cuda
```

默认打开同帧地标页。GUI顶部“⑤ 完整路线测试”：启动管理员按键服务后点击“完整测试一轮”。等价于：

```powershell
$trialOutput = "no_minimap_lab/output/retest_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m no_minimap_lab.coverage_trial --backend xfeat --rounds 1 --output $trialOutput
```

完整测试期间GUI预览暂停，报告完成后自动打开。F12为按键服务急停。首次启动需游戏处于对应地图。

本包进行了Python语法和主要入口导入检查；没有素材和权重时不能直接进行定位或游戏测试。文件清单及SHA256见 PACKAGE_MANIFEST.json。
