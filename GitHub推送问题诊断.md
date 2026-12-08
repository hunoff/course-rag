# GitHub 推送问题诊断与解决

## 诊断结论

**是网络问题,不是 Git 配置问题。** 具体查证结果:

| 检查项 | 结果 |
|---|---|
| 直连 GitHub(不走代理) | ❌ 超时 |
| 沙箱代理(127.0.0.1:65137)转 GitHub | ❌ 502 CONNECT tunnel failed |
| 沙箱代理转百度 | ✅ HTTP 200(代理本身活着,但不放行 GitHub) |
| 扫描 30 个本地监听端口 | ❌ 无一能转发 GitHub |
| 代理软件进程(clash/v2ray/sing-box 等) | ❌ **没有在运行** |

**根因:你的电脑上没有任何代理工具在运行。** 沙箱那个 65137 端口是 WorkBuddy 自己的内部代理,只放行部分国内可直连的域名,GitHub 不在其中。

---

## 解决方案

### 第一步 · 开启你的代理工具

你机器上装了代理软件(Clash / Clash Verge / V2Ray / sing-box / Mihomo 等),只是没运行。**把它启动,并开启「系统代理」或「TUN 模式」**。

> 💡 **如果不确定装的是哪个**:看任务栏右下角的托盘图标,或者按 `Win` 搜索"clash"、"v2ray"、"VPN"、"代理"。

### 第二步 · 找到它的 HTTP 端口

启动后,常见端口:

| 软件 | 默认 HTTP 端口 | 默认混合端口 |
|---|---|---|
| Clash / Mihomo | 7890 | 7897 |
| Clash Verge | 7897 | 7890 |
| V2RayN | 10809 | 10808 |
| sing-box | 2080 | 2080 |
| Shadowsocks | 1080 | 1080 |

**或者更快的方式**:启动代理后,让它测一下 GitHub 通不通。命令行执行:

```cmd
curl -s -o /dev/null -w "HTTP %%{http_code}" --max-time 10 --proxy http://127.0.0.1:7890 https://github.com
```

返回 `200` 就说明端口对了。

### 第三步 · 给 Git 配置代理

```cmd
git config --global http.proxy http://127.0.0.1:7890
git config --global https.proxy http://127.0.0.1:7890
```

> 把 7890 换成你实际的端口。

### 第四步 · 验证并推送

```cmd
cd C:\rag-qa-system
git ls-remote origin
```

能列出远程分支说明通了,然后:

```cmd
git push -u origin master
```

---

## ⚠️ 已经帮你做过的事(不用重做)

- ✅ 远程地址已改成真实地址:`https://github.com/minxi/course-rag.git`
  (之前是占位符 `你的用户名`,所以报了 `remote origin already exists`)
- ✅ 分支名确认是 `master`
- ✅ 首次提交已完成:`3cf8559`,30 个文件,222K
- ✅ `.gitignore` 已配好(`models/` 4.3G、`\.env`、`.index/` 都不会被传)
- ✅ Git 全局代理已设为 65137(**端口不对,代理启动后要改成你的真实端口**)

---

## 如果你暂时不想开代理

有这几个替代方案:

### 方案 A · 用 Gitee / GitCode 等国内托管

国内平台访问快,而且它们支持绑定 GitHub 远程。面试官能否访问你的仓库另说,但**至少能展示代码**。

### 方案 B · 打包成压缩包,现场给面试官看

```cmd
cd C:\rag-qa-system
```
把 `rag-qa-system` 目录(排除 models/ 和 .index/)打成 zip,打印出来带上,或者存到手机。

> ⚠️ 但**这不如 GitHub 链接有说服力**。JD 明确要"附链接",HR 会点开看。

### 方案 C · 面试时用本地演示代替链接

启动服务,现场演示:
```cmd
run server
```
打开 http://127.0.0.1:8000/docs,当场问几个问题。**这比链接更直观**,但要有网络或提前准备好录屏。

> 💡 **保险做法**:三管齐下 —— 链接(给还没用过的面试官)、本地演示(给会追问的)、录屏(兜底)。

---

## 提醒:推完之后必查

- [ ] 仓库是 **Public**
- [ ] 搜索 `.env` **搜不到**
- [ ] 搜索 `models` **搜不到**(4.3G 没传上去)
- [ ] 浏览器打开仓库链接**能访问**
- [ ] GitHub 个人主页 **Pin 两个仓库** + Bio 填好
- [ ] 简历里的 `github.com/【待填】` **已替换**

---

## Retrade 项目同理

⚠️ 推送前务必检查 `application.yml` 里有没有数据库密码、JWT 密钥。**如果被提交了,推完立刻去平台重置那些密钥** —— 这是真泄露,不是形式问题。

Retrade 的 `.gitignore` 至少要有:
```
target/
node_modules/
.idea/
*.iml
*.log
application-local.yml
```
