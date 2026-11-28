# XGO-Duck现场部署记录

用户完成首次配网、旧应用检查与删除，随后授权助手通过Wi-Fi SSH在可见终端安装原厂全量包。用户负责实物支撑和卸力确认。记录按实测输出登记，训练保持暂停。[首次部署手册](../../../docs/runbooks/xgo_duck_first_deployment_and_vader4pro.md) · [实机验收表](../../../docs/runbooks/hardware_acceptance_checklist.md) · [本机安装包](../../../artifacts/packages/README.md)

## 已报告的现场状态

| 项目 | 当前记录 | 来源 |
| --- | --- | --- |
| 连接 | UNO Q已接有线连接 | 用户报告 |
| 局域网地址和端口 | UNO Q在`192.168.1.6`通过Wi-Fi SSH通信，重启后80与9527网页均返回HTTP 200 | [初始端口测试](02-tcp-probe.txt) · [重启后只读验收](10-control-after-reboot.json) |
| 套件与零点 | 官方套机已装配，机械零点待标定 | 用户报告 |
| 当前App、控制服务和舵机反馈 | XGO Duck AI官方全量包已安装，默认应用自启，15台舵机在线且报告卸力 | [安装日志](07-board-install.txt) · [重启后只读验收](10-control-after-reboot.json) |
| IMU反馈与标定 | IMU初始化反复失败，机械中位与IMU标定待执行 | [重启后只读验收](10-control-after-reboot.json) |

## 第1步　读现有控制服务

保持现有连接。支撑机身并给腿和头部留出空间。先读取状态，操作界面时先核对舵机扭矩状态，标定与动作留到后续步骤。

在电脑现有的PowerShell中运行。该命令读取状态并把输出追加到同日记录。

~~~powershell
Set-Location -LiteralPath 'C:\Users\atlas-win\Desktop\RL-Project\XGO-Duck'
$log = 'records\hardware\2026-11-22\01-control-status.txt'
Get-Date -Format o | Tee-Object -FilePath $log -Append
curl.exe --noproxy 192.168.1.6 --connect-timeout 3 --max-time 8 -fsS 'http://192.168.1.6:9527/api/status' 2>&1 |
    Tee-Object -FilePath $log -Append
"curl_exit_code=$LASTEXITCODE" | Tee-Object -FilePath $log -Append
~~~

也可以先在浏览器直接打开[UNO Q状态接口](http://192.168.1.6:9527/api/status)。如果返回JSON，记下`mode`、`enabled`、`servo_ids`在线数、`imu_ok`及`last_error`。部分版本字段名称不同，可看[官方控制台](http://192.168.1.6:9527/)顶部的应用版本、舵机在线数和IMU状态。发现`enabled=true`或控制台显示上力时，先扶稳机身，使用官方控制台的卸力按钮，确认卸力后再继续检查。[原厂控制台自检说明](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-guide-07)

| 看到的结果 | 接下来怎么做 |
| --- | --- |
| 返回状态，反馈刷新，舵机15/15且IMU在线 | 记录当前App构建和运行状态，复用已有程序，进入舵机身份与标定前检查。 |
| 返回状态，舵机不足15/15或IMU离线 | 记录缺失ID、IMU状态和报错。保持卸力，核对供电、插接、线束与板端日志，再确认标定条件。 |
| 超时、拒绝连接或404 | 记录错误原文，执行第2步的只读检查。 |

## 第2步　控制页打不开时检查联网与应用

用户在Windows PowerShell执行了第1步，原始输出为`curl: (28) Connection timed out after 3009 milliseconds`。先在Arduino App Lab打开已连接的UNO Q，在`Network Info`查看板端当前IP与联网状态。使用实际显示的地址进行下列端口检查。[首次探测输出](01-control-status.txt) · [官方联网与IP说明](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-guide-01)

~~~powershell
$duckIp = '192.168.1.6'
[pscustomobject]@{
    Time = (Get-Date -Format o)
    BoardIP = $duckIp
    SSH22 = (Test-NetConnection -ComputerName $duckIp -Port 22 -InformationLevel Quiet)
    XGO9527 = (Test-NetConnection -ComputerName $duckIp -Port 9527 -InformationLevel Quiet)
} | Format-List | Out-String | Tee-Object -FilePath 'records\hardware\2026-11-22\02-tcp-probe.txt' -Append
~~~

用户在`2026-11-22 13:12:03`（北京时间）从Windows测试`192.168.1.6`，`SSH22=True`、`XGO9527=False`，随后在第3步经SSH读取应用清单。其他场次中，若9527可达，重读第1步的`/api/status`。两个端口均无法连接时，先用App Lab核对板端地址及与电脑的局域网连通。[端口测试原始输出](02-tcp-probe.txt)

## 第3步　读取板端应用清单与运行状态

用户在`2026-11-22 13:16:05`（北京时间）以`arduino`登录`192.168.1.6`。`app list`列出`user:xgoduck_runtime_arduino-master`，显示名为`XGO Duck`。`app ps`只返回表头，这次查询时没有列出活动应用。构建检查见第4步。[板端应用清单原始输出](03-board-apps.txt)

在当前Windows PowerShell中执行。板端应用清单和状态输出保存到本目录。SSH使用UNO Q初次设置时配置的Linux密码，密码在终端输入。首次出现主机指纹提示时，先核对目标是自己的UNO Q，再确认连接。[Arduino UNO Q的SSH操作](https://docs.arduino.cc/tutorials/uno-q/ssh) · [XGO-Duck原厂应用检查](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-guide-04)

~~~powershell
$log = 'records\hardware\2026-11-22\03-board-apps.txt'
Get-Date -Format o | Tee-Object -FilePath $log -Append
ssh.exe -o ConnectTimeout=8 arduino@192.168.1.6 'echo INSTALLED_APPS && arduino-app-cli app list && echo APP_STATUS && arduino-app-cli app ps' |
    Tee-Object -FilePath $log -Append
"ssh_exit_code=$LASTEXITCODE" | Tee-Object -FilePath $log -Append
~~~

登记XGO-Duck相关应用的名称、ID和运行状态。如果较旧的CLI对`app ps`报`unknown command`，记录`app list`的输出和错误。遇到SSH登录问题，也可以在Arduino App Lab中选中已通过USB连接的UNO Q，点击底部板名旁的终端图标，在板端终端执行`arduino-app-cli app list`和`arduino-app-cli app ps`，复制输出备用。[Arduino应用清单与运行状态](https://docs.arduino.cc/software/app-lab/cli/cli)

| 应用检查结果 | 后续操作 |
| --- | --- |
| XGO-Duck应用正在运行 | 核对应用端口和启动日志，定位9527连接失败的位置。 |
| XGO-Duck应用已安装，运行清单为空 | 按第4步核对实际App版本和构建，再选复用或更新。 |
| 已安装应用中没有XGO-Duck | 核对套件类型、系统和存储空间，再选择原厂首装包。 |

## 第4步　核对板端构建和官方发布

用户在`2026-11-22 13:24:19`（北京时间）读回旧应用目录`/home/arduino/ArduinoApps/xgoduck_runtime_arduino-master`，显示名为`XGO Duck`，端口为9527，应用目录无`version.txt`。板端`app.yaml`与`python/rl_core.py`的SHA-256皆与固定的原厂基础运动版`b401d85`对应文件一致，SSH退出码为0。[板端文件指纹原始输出](04-board-build.txt)

2026-11-22核对，GitHub的最新正式发布为XGO Duck AI 0.3.6，当前`master`的`app.yaml`名称也为`XGO Duck AI`。板上应用显示名`XGO Duck`与较早基础运动版一致，`-master`来自应用ID，构建须根据板端文件确认。官方发布包覆盖15个舵机的统一中位标定，官方手册给出蓝牙手柄的验收步骤。[官方发布](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/releases/tag/v0.3.6) · [当前主分支提交](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/commit/6168aedfdba33c8fe57045f54bc46836c44a572c) · [官方蓝牙手柄说明](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-ai-gamepad)

本机全量ZIP的SHA-256为`da76986c0de9f1150103ee1e226ac663602c36947431ef22add971462cae99ed`，与GitHub最新发布附件的校验值一致。下列指纹分别从本机原厂全量包内嵌的`.ard`和固定提交的基础运动版ZIP读取，用于定位板端构建。单个文件匹配时，可继续核对余下文件与实际运行版本。[官方全量包校验值](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/releases/latest/download/xgoduck-ai-unoq-full.zip.sha256) · [本机安装包清单](../../../artifacts/packages/README.md)

| 参考构建 | `app.yaml`的SHA-256 | `python/rl_core.py`的SHA-256 |
| --- | --- | --- |
| XGO Duck AI 0.3.6原厂全量包 | `4f94a4006da058036d47441841c4d9e113b6a5fc074d3721d0a7023cf54545da` | `11aac0dfba063e9c7d4041e240d0de82ef0b67c2894ca23d3fb35d11416e6270` |
| 基础运动版`b401d85`源码包 | `929190b0481a4380501af6544f2cb1cca7e1534e4c1d5183994875b036e19d73` | `6710b0a7fd791cf5c4879f20f47df3771629dd0093158f2200a9964990aafa6c` |

原厂全量包内`build-manifest.json`的SHA-256为`cc3a04a45b37db3b3f4ace2f8e1cdb2f52c358445df9860347ac3f3cec29963a`。在现有Windows PowerShell中执行下列只读检查，结果追加到`04-board-build.txt`。对于`user:<名称>`，Arduino App CLI使用`~/ArduinoApps/<名称>`作为用户应用的标准目录。若目录报错，用`arduino-app-cli app details user:xgoduck_runtime_arduino-master`在板端核对实际路径。[Arduino App CLI应用目录](https://docs.arduino.cc/software/app-lab/cli/cli)

~~~powershell
$log = 'records\hardware\2026-11-22\04-board-build.txt'
$duckVersionCheck = @(
    'cd ~/ArduinoApps/xgoduck_runtime_arduino-master || exit 1'
    'pwd'
    'grep -E ''^(name|ports|version):'' app.yaml || exit 1'
    'if test -f version.txt; then head -n 1 version.txt; else echo VERSION_FILE_ABSENT; fi'
    'sha256sum app.yaml python/rl_core.py || exit 1'
    'if test -f build-manifest.json; then sha256sum build-manifest.json; fi'
) -join '; '
Get-Date -Format o | Tee-Object -FilePath $log -Append
ssh.exe -o ConnectTimeout=8 arduino@192.168.1.6 $duckVersionCheck |
    Tee-Object -FilePath $log -Append
"ssh_exit_code=$LASTEXITCODE" | Tee-Object -FilePath $log -Append
~~~

## 第5步　从零安装原厂全量包

用户决定从零部署，首次在App Lab删除旧应用受阻，随后报告重启UNO Q并成功删除。以已校验的XGO Duck AI 0.3.6全量包作为本次首装目标，在Windows现有PowerShell操作。重启后若IP有变化，用App Lab的`Network Info`显示的地址替换`$duckIp`。全量包适用于官方整套音视频配置，缺接的外设在回读时注明实际接线。[本机安装包清单](../../../artifacts/packages/README.md) · [官方套件配置](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-kit-editions) · [官方全量包安装](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-guide-04)

### 核验旧应用与板端条件

在当前Windows PowerShell运行。确认应用清单已无`user:xgoduck_runtime_arduino-master`，运行清单为空，系统为Debian 13、架构为`aarch64`、账号UID为1000。参考首装环境在传包前预留至少2.5GiB可用空间，分别检查家目录、解压位置和`/var/lib`所在分区。本次解压在家目录。`AI_TARGET_ABSENT`表示全量包的固定安装目录可用于全新安装。若显示`AI_TARGET_EXISTS`，先按官方说明核对该目录的安装收据与包内`.ard`的哈希。[系统和目标目录要求](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-guide-04)

~~~powershell
Set-Location -LiteralPath 'C:\Users\atlas-win\Desktop\RL-Project\XGO-Duck'
$duckIp = '192.168.1.6'
$duckLogin = "arduino@$duckIp"
$recordDir = 'records\hardware\2026-11-22'
$log = Join-Path $recordDir '05-install-preflight.txt'
$preflight = @(
    'set -e'
    'cat /etc/os-release'
    'uname -m'
    'id -u'
    'df -h ~ /var/lib'
    'echo INSTALLED_APPS'
    'arduino-app-cli app list'
    'echo ACTIVE_APPS'
    'arduino-app-cli app ps'
    'if test -e /var/lib/arduino-app-cli/releases/xgoduck-ai-0-3-6-unoq; then echo AI_TARGET_EXISTS; else echo AI_TARGET_ABSENT; fi'
) -join '; '
Get-Date -Format o | Tee-Object -FilePath $log -Append
ssh.exe -o ConnectTimeout=8 $duckLogin $preflight | Tee-Object -FilePath $log -Append
"preflight_exit_code=$LASTEXITCODE" | Tee-Object -FilePath $log -Append
~~~

### 上传全量包并登录

板端条件确认后，在同一个Windows PowerShell校验并上传本机ZIP与同版校验文件，随后进入UNO Q终端。

~~~powershell
$bundle = 'artifacts\packages\board\ai-unoq-0.3.6\xgoduck-ai-unoq-full.zip'
$expected = ((Get-Content -LiteralPath "$bundle.sha256" -Raw).Trim() -split '\s+')[0]
$actual = (Get-FileHash -LiteralPath $bundle -Algorithm SHA256).Hash
if ($actual -ine $expected) { throw '全量包SHA-256校验失败' }
"bundle_sha256=$actual" | Tee-Object -FilePath $log -Append
scp.exe $bundle "$bundle.sha256" "${duckLogin}:"
$copyExit = $LASTEXITCODE
"scp_exit_code=$copyExit" | Tee-Object -FilePath $log -Append
if ($copyExit -ne 0) { throw '复制到UNO Q失败' }
ssh.exe -o ConnectTimeout=8 $duckLogin
~~~

### 在UNO Q校验并安装

在SSH登录后的Linux提示符运行。全量ZIP的`INSTALL.txt`、`SHA256SUMS`和`install.sh`都在解压后的根目录。

~~~bash
cd "$HOME" &&
  sha256sum -c xgoduck-ai-unoq-full.zip.sha256 &&
  stage="$(mktemp -d "$HOME/xgoduck-ai-install.XXXXXX")" &&
  unzip -q xgoduck-ai-unoq-full.zip -d "$stage" &&
  cd "$stage" &&
  sha256sum -c --quiet SHA256SUMS &&
  cat INSTALL.txt
~~~

校验通过后扶稳或托住机身，给腿和头部留出活动空间，确认舵机处于卸力状态。在当前解压目录以`arduino`运行安装脚本，按提示输入板端`sudo`密码。全量包会配置2Mbps Router、上传配套STM32固件、设置开机自启并启动App。[官方首装流程](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-guide-04)

~~~bash
set -o pipefail
install_log="$HOME/xgoduck-first-install.log"
date -Is | tee -a "$install_log"
bash install.sh 2>&1 | tee -a "$install_log"
install_rc=$?
printf 'INSTALL_EXIT_CODE=%s\n' "$install_rc" | tee -a "$install_log"
~~~

### 保存安装日志并读取控制台

SSH终端输入`exit`返回Windows PowerShell，复制板端安装日志。看到`INSTALL_EXIT_CODE=0`后继续读取`/api/version`与`/api/status`。若安装返回其他值，保留`06-board-install.txt`与报错原文，再定位发生错误的阶段。

~~~powershell
scp.exe "${duckLogin}:xgoduck-first-install.log" (Join-Path $recordDir '06-board-install.txt')
$log = Join-Path $recordDir '07-first-control-readback.txt'
foreach ($api in 'version', 'status') {
    "$(Get-Date -Format o) /api/$api" | Tee-Object -FilePath $log -Append
    curl.exe --noproxy $duckIp --connect-timeout 3 --max-time 8 -fsS "http://${duckIp}:9527/api/$api" 2>&1 |
        Tee-Object -FilePath $log -Append
    "curl_${api}_exit_code=$LASTEXITCODE" | Tee-Object -FilePath $log -Append
}
~~~

本轮回读版本应为0.3.6。确认当前模式与卸力状态，按实际接线登记舵机在线数和IMU状态。若接有15台舵机，按需完成编号后核对15/15，再进入机械中位与IMU标定。首次启动完成后，按官方步骤在卸力状态核验重启和默认应用自启。[原厂安装和重启验收](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-guide-04) · [实机验收表](../../../docs/runbooks/hardware_acceptance_checklist.md)

### 可见终端实测

13:54的板端预检确认`atlas-duck`在`wlan0`使用`192.168.1.6`，运行Debian 13.2 ARM64，`arduino`的UID为1000。家目录和`/var/lib`所在分区分别有16G与2.9G可用空间。Arduino App CLI与daemon均为0.14.0。应用清单、运行清单和默认应用均为空，官方全量包固定目标目录也尚未创建。[板端安装前检查原文](05-install-preflight.txt)

核对了AI分支提交`d66192d`和官方正式发布。复用电脑上已校验的471,418,471字节全量ZIP，计划将语音区域与语言设为`cn`。用户确认机身架稳、舵机卸力后，14:00在单个可见项目终端启动本机校验与SCP传包。[官方发布](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/releases/tag/v0.3.6) · [官方AI分支安装说明](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/blob/d66192da270f61695df38e68640fb8e9e0fd894a/docs/deployment.md) · [传包与板端校验记录](06-board-transfer.txt)

14:03全量包安装、国内区域配置和应用启动均返回0。安装目录为`/var/lib/arduino-app-cli/releases/xgoduck-ai-0-3-6-unoq`，已设为默认应用。Arduino App CLI与daemon安装后均为0.14.1，Router实际命令行速率为2000000。两处网页首次GET均返回HTTP 200，`/api/version`返回0.3.6，区域及语言设置均为`cn`。[安装完整日志](07-board-install.txt) · [应用及服务回读](08-control-before-reboot.txt)

四次状态回读均报告推理模式`shadow`、卸力`enabled=false`和15台舵机在线。MCU序号由4158增至5378，IMU四次均为离线。ToF四次`fresh=true`且序号递增，有效区域均为0。语音状态为待绑定。用户再次确认机身支撑与卸力后进行一次正常重启，复查自启和硬件反馈。[重启前只读验收](08-control-before-reboot.json)

### 重启自启与硬件反馈

14:06发起一次正常重启，14:07复查。启动标识从`d740bdcc-f9ed-4568-85d1-1e7dc2ca4bed`变为`4ac67745-4462-4e27-80da-9444969f3261`。重启后默认应用已自动运行，两处网页均返回HTTP 200，版本仍为0.3.6，`cloud_region=cn`和`language=cn`均保留。随包`.ard`的目标为`unoq`，构建清单记录AI分支提交`d66192da270f61695df38e68640fb8e9e0fd894a`。[重启记录](09-board-reboot.txt) · [应用、服务及外设回读](10-control-after-reboot.txt)

重启后四次只读回报均为15/15台舵机在线、`shadow`模式、`enabled=false`。MCU反馈序号由2800增至3483，IMU采样序号保持为0，初始化尝试和错误数均由27增至34。ToF序号由131增至167，四次均为`ranging`、`fresh=true`、`valid_zones=0`。已枚举Depstech USB摄像头与麦克风、Generalplus USB音频设备。语音等待账号绑定。[重启后只读验收](10-control-after-reboot.json) · [USB设备枚举与应用日志](10-control-after-reboot.txt)

下一步保持机身支撑和舵机卸力。关电并断开电池与USB供电后，核对UNO Q与扩展板插接、扩展板供电及对应板卡版本的IMU连接。复电后连续读取`/api/status`，确认`imu_ok=true`且`mcu_runtime.imu_seq`递增。ToF在机身静止时用不透明平面在正前方复测，连续确认`valid_zones>0`和距离随物体位置变化。随后按官方顺序确认关节与舵机ID、统一标定15台舵机（含ID 30）、标定IMU、核验默认姿势，再做低速走停与手柄验收。[官方IMU排查](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-troubleshooting) · [官方ToF复测](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-ai-tof) · [首次部署和标定手册](../../../docs/runbooks/xgo_duck_first_deployment_and_vader4pro.md)

## 实测结果表

| 阶段 | 当前记录 | 证据 |
| --- | --- | --- |
| 控制台和局域网连通 | 80与9527首次和重启后均返回HTTP 200 | [首次只读验收](08-control-before-reboot.json) · [重启后只读验收](10-control-after-reboot.json) |
| 官方全量安装与自启 | 安装及配置退出码均为0，正常重启后默认应用自启 | [安装日志](07-board-install.txt) · [重启记录](09-board-reboot.txt) |
| 舵机、IMU与ToF反馈 | 舵机15/15在线。IMU初始化失败，ToF有效区域为0 | [重启后只读验收](10-control-after-reboot.json) |
| 机械中位与IMU标定 | 待操作 | 15个ID、保存提示、正侧面照片及IMU读数 |
| 原厂站姿与低速走停 | 待操作 | 托架站姿、地面方向、回中及卸力证据 |
| 飞智黑武士4Pro | 待操作 | 连接模式、三条摇杆轴、卸力、断联和重连 |
| 原厂回退 | 待核对 | 备份、对应哈希、回退后复测 |

截图、日志和视频放在本目录。下一轮回报扩展板丝印、IMU状态与采样序号、ToF有效区域数。账号绑定由用户在驾驶舱操作。
