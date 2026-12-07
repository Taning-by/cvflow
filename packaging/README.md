# 打包成 Windows 安装程序

产物是**一个** `CVFlow-Setup-<版本>-x64.exe`，GPU 推理支持做成安装时可勾选的组件。

| 组件 | 体积（解压后） | 内容 |
|---|---|---|
| 主程序 | 约 **530 MB** | Python 运行时、PySide6 界面、OpenCV、onnxruntime 核心 |
| GPU 推理支持 | 约 **1.9 GB** | `onnxruntime_providers_cuda.dll`（325 MB）+ CUDA 12 / cuDNN 9 运行库（约 1.6 GB） |
| 示例方案 | 几 MB | 示例流程与图像，装到 `%ProgramData%\CVFlow\examples` |

安装程序本身经 LZMA2 压缩，完整版约 1 GB 上下，仅 CPU 约 200 MB。

## 为什么能这么切

onnxruntime 的 CUDA 后端是**单独一个 DLL**，运行时才去加载。不装它（以及 CUDA/cuDNN 运行库）时
软件照常启动，只是推理跑在 CPU 上，`cvflow gpu` 会说明"安装时没勾 GPU 组件"。
所以一套程序 + 一个可选组件就够了，不必出两个安装包。

## 构建

前置条件：

* 64 位 Python 3.10–3.13，并且**已经按 GPU 方式装好环境**（`.\install.ps1`）——
  安装包里的 CUDA/cuDNN 就是从这个环境里收走的
* [Inno Setup 6](https://jrsoftware.org/isdl.php)：`winget install JRSoftware.InnoSetup`
  （没装也能先跑，冻结那一步照常完成，到封装时才会提示；装完用 `-InstallerOnly`
  接着封装即可，**不必重新冻结**——那一步要十几分钟）

```powershell
.\packaging\build.ps1                    # 完整构建，产出 dist\CVFlow-Setup-1.1.7-x64.exe
.\packaging\build.ps1 -SkipGpu           # 只打基础部分（约 530 MB），CI 用这个验证链路
.\packaging\build.ps1 -TrimCudnn         # GPU 组件去掉 cudnn_adv64_9.dll（258 MB，RNN/注意力才用）
.\packaging\build.ps1 -FreezeOnly        # 只做 PyInstaller，不封安装包（调试打包问题）
.\packaging\build.ps1 -InstallerOnly     # 反过来：跳过冻结，把已有的 dist\CVFlow 直接封成安装包
.\packaging\build.ps1 -Clean             # 先清 build\ 和 dist\
```

构建完会打印两个组件各占多少，当场就能核对切分对不对。

### 提交 Bug 的发信邮箱

"帮助 → 提交 Bug"会通过 SMTP 把报告发到 `callme@tanxinji.com`。发信邮箱的账号和授权码
**不进仓库**：打包前把 `bug_report.example.json` 复制成 `packaging/bug_report.json` 并填好，
构建时会把它打进安装包（这个文件名已在 `.gitignore` 里）。没有这个文件也能打包，只是打出来的
程序只能把报告另存为 zip。

授权码打进安装包后，有心人是能从安装目录里翻出来的，所以**专门注册一个发信小号**来用，
别用你的主邮箱。源码运行时把同样的文件放到 `cvflow/bug_report.json`，或者用环境变量
`CVFLOW_BUG_REPORT_CONFIG` 指向它。

## 发布新版本（让装出去的软件提示更新）

软件启动几秒后会在后台读一个很小的**版本清单** `latest.json`，发现版本号比自己大就弹窗：
显示更新内容、带用户去下载页面，下完之后核对安装包并启动安装。没外网或连不上时安静跳过，不报错。

| 东西 | 放在哪 | 说明 |
|---|---|---|
| 清单 `latest.json` | GitHub 仓库的 `release-info` 分支 | 这个分支里只有它一个文件，和代码分支互不相干 |
| 安装包 | 夸克网盘 | 分享链接是要登录的网页，程序没法自己下，所以下载由用户在浏览器里完成 |

发一个版本三步：

```powershell
# 1. 打包（先确认 cvflow/__init__.py 里的版本号已经改了）
.\packaging\build.ps1

# 2. 把 dist\CVFlow-Setup-<版本>-x64.exe 传到夸克，生成分享链接，有效期选"永久"

# 3. 发布清单——跑完这一步，新版本就算上线了
python tools\publish_update.py --link https://pan.quark.cn/s/xxxx --code abcd `
    --notes "这一版改了什么" --installer dist\CVFlow-Setup-<版本>-x64.exe
```

* `--installer` 让清单带上文件大小和 SHA-256，用户下完之后软件据此核对"下回来的就是发布的那个文件"，
  对不上不会安装。不给也能发，只是核对不了。
* `--notes` 会原样显示在用户的弹窗里；长的话用 `--notes-file 说明.txt`。
* 先看一眼再发：加 `--dry-run` 只打印清单不推送。
* 链接失效了、说明写错了：用同一个版本号重跑一遍就是更新清单。
* 脚本不会动你当前的分支和工作区，推送走的就是平时 `git push` 的那条路。

第 3 步不想敲命令，可以用窗口版：双击 `tools\publish_gui.bat`（或 `.venv\Scripts\python tools\publish_gui.py`）。
把网盘"复制链接"得到的整段文字粘进去，链接和提取码自动拆开；点"浏览…"选安装包或者把 exe 拖进窗口
（拖到 `publish_gui.bat` 上也行），SHA-256 在后台自动算出来；`dist` 里已有这个版本的安装包时打开就选好了。
最下面是要发布的清单，核对后点"发布"，做的事和上面那条命令完全一样。只要校验值或清单文件、不发布：
SHA-256 旁边有"复制"，左下角有"另存清单…"。

用户那一头：弹窗里有"去夸克下载 / 选择已下载的安装包… / 稍后提醒 / 跳过这个版本"；
「帮助」菜单里有「检查更新…」和「启动时自动检查更新」的开关。

几件要知道的事：

* **已经装出去的旧版本（1.1.1 及以前）没有这个功能**，要手动装一次新版本，之后才会自动提示。
* 现场连不上 GitHub 就收不到提示（不会报错）。清单地址可以换：把 `update.example.json` 复制成
  `packaging/update.json` 改好再打包，或者装完后在安装目录里放一个 `update.json`；
  里面 `"enabled": false` 可以让某个包启动时不检查更新（内网客户）。
* 安装走的是普通安装向导，沿用上次的安装目录和组件选择。

## 安装后的样子

```
C:\Program Files\CVFlow\          程序（只读）
  CVFlow-GUI.exe                  界面，双击打开（桌面/开始菜单快捷方式指向它）
  cvflow.exe                      命令行：cvflow gpu / serve / run
  _internal\                       运行时、依赖、（勾了的话）CUDA/cuDNN
%ProgramData%\CVFlow\             数据（可写——Program Files 下用户改不了）
  solutions\  logs\  captures\  examples\
```

安装向导做的事：检查 64 位、Windows 10 以上；没检测到 NVIDIA 显卡时提醒别白勾 GPU 组件；
可选创建桌面快捷方式、关联 `.cvflow` 文件；装完可选立即跑一次 `cvflow gpu` 自检——
**现场当场就知道 CUDA 行不行**，不用等跑流程才发现。

静默安装（产线批量部署）：

```powershell
CVFlow-Setup-1.1.7-x64.exe /SILENT /DIR="C:\CVFlow"
CVFlow-Setup-1.1.7-x64.exe /SILENT /COMPONENTS="main,examples"    # 不要 GPU 组件
```

## 两个 exe 的名字不能只差大小写

Windows 文件名不区分大小写，`CVFlow.exe` 和 `cvflow.exe` 是同一个文件：PyInstaller 的
COLLECT 会把后写的覆盖先写的，最后目录里只剩一个 exe。症状是双击「界面」闪出一个 cmd
就退出——那其实是命令行程序。构建时会比对两个 exe 的哈希，撞名就直接报错。

## 已知限制

* **没有代码签名**：双击会看到 SmartScreen 警告（"Windows 已保护你的电脑"→ 更多信息 → 仍要运行）。
  要去掉只能买代码签名证书，然后在 build.ps1 里加一步 signtool。
* 卸载会保留 `%ProgramData%\CVFlow`（方案和存图在里面），需要的话手工删。
* GPU 组件装上之后，换一台没有 NVIDIA 显卡的机器仍然能启动，只是推理回到 CPU。
