# 传到 Gitee 的操作步骤

> 本地已经全部就绪:**2 次提交、30 个文件、无敏感文件、远程地址已配好**。
> 你只需要在 Gitee 建仓库 + 推送。

---

## 一、已在本地完成的事(不用重做)

- ✅ `git init` + 2 次提交(`3cf8559` 初始版本、`977cfc5` 文档改进)
- ✅ 分支 `master`
- ✅ `.gitignore` 配好:`models/`(4.3G)、`.env`、`.index/` 都已排除
- ✅ 远程地址已配:
  - `origin` → `https://github.com/minxi/course-rag.git`
  - `gitee` → `https://gitee.com/minxi/course-rag.git`
- ✅ 已清除 Git 全局代理,仓库级设为直连(因为 Gitee 直连可通)

---

## 二、建 Gitee 仓库(1 分钟)

1. 打开 https://gitee.com/new
2. **仓库名**:`course-rag`(全小写、无空格)
3. **路径**:`course-rag`(自动填)
4. **仓库描述**:
   ```
   基于 RAG 的文档问答系统:混合检索(向量+BM25+RRF)+ 三道防幻觉闸门 + 双层评测体系
   ```
5. **可见性**:选 **公开** ⚠️(私有的话面试官看不到)
6. ⚠️ **不要勾**"使用 Readme 文件初始化这个仓库" —— 本地已有,勾了会冲突
7. 点「创建」

> **Gitee 需要实名认证才能建公开仓库。** 如果提示实名,走一下认证(免费,几分钟)。

---

## 三、推送

```cmd
cd C:\rag-qa-system
git push -u gitee master
```

### 如果要求登录

Gitee 支持密码登录,但更推荐用私人令牌:

1. 打开 https://gitee.com/profile/personal_access_tokens
2. 「生成新令牌」→ 勾选 `projects`(仓库读写权限)
3. 生成后**立刻复制**(只显示一次)
4. 推送时用户名填你的 Gitee 用户名,密码处**粘贴令牌**

---

## 四、推完必做的 4 件事

### 1. 检查有没有泄露文件 ⚠️ 最重要

打开仓库,搜索框搜 `.env` —— **应该搜不到**。

我的 `.gitignore` 已经排除了,但你得**亲眼确认一次**。
如果搜得到,立刻:
```cmd
git rm --cached .env
git commit -m "chore: 移除误提交的密钥文件"
git push gitee master
```

### 2. 设置 Gitee 个人主页

打开 https://gitee.com/profile:
- **个人简介**:
  ```
  2028 届 · 软件工程 · AI 应用开发 / 后端开发 | Spring Boot + Python + RAG
  ```
- 把仓库设为「精选」/ 置顶

### 3. 更新简历链接

**Gitee 链接先填上,Gitee 能立刻访问:**
```
https://gitee.com/minxi/course-rag
```

⚠️ **但要注意**:Gitee 仓库名如果带 `/` 会被转成子路径,链接是
`https://gitee.com/minxi/course-rag` 而不是 `.../minxi/course-rag.git`。

> 💡 **更稳的做法**:GitHub 和 Gitee 两个都传,简历上写 GitHub(显得更专业),
> 面试时如果对方打不开,告诉他"Gitee 上有镜像"。这样既有优先选项,又有兜底。

### 4. 检查仓库首页

- [ ] 能看到 README 的**实测指标表**(这是最重要的一屏)
- [ ] 能看到 **30 个文件**,代码能点开
- [ ] 搜索 `.env` 搜不到
- [ ] 搜索 `models` 搜不到

---

## 五、Retrade 项目同样操作

```cmd
cd 你的retrade项目目录

git init
git add -A
git status              ← ⚠️ 一定要看!确认没有敏感文件
git commit -m "feat: C2C 二手交易平台"
git remote add gitee https://gitee.com/minxi/retrade.git
git push -u gitee master
```

### ⚠️ Retrade 的安全检查(必须做)

推送前确认 `application.yml` 里**没有**:
- 数据库密码
- Redis 密码
- JWT 密钥

如果 `.gitignore` 里没排除这些,要么加进去,要么把敏感值移到 `application-local.yml`。

**如果已经推上去了且包含真密码 → 立刻去数据库/Redis 改密码。** 这是真泄露。

`.gitignore` 至少要有:
```
target/
node_modules/
.idea/
*.iml
*.log
application-local.yml
```

---

## 六、备用:Gitee 仓库名被占用?

如果 `course-rag` 这个名字被别人占了(Gitee 全局唯一),换个名字即可:

```cmd
git remote set-url gitee https://gitee.com/minxi/course-rag-rag-system.git
git push -u gitee master
```

或者在 Gitee 建仓库时直接填别的名字。

---

## 七、排查

| 现象 | 原因 | 解决 |
|---|---|---|
| `remote origin already exists` | 远程已配置过 | 用 `git remote set-url` 改,不要重复 `add` |
| `could not read Username` | 需认证 | 用私人令牌当密码 |
| `403` | 权限不足 | 检查仓库归属和令牌权限 |
| `Everything up-to-date` 但仓库是空的 | 推错远程 | `git remote -v` 确认,推 `gitee` 而不是 `origin` |
| 推送超时 | 代理配置 | 仓库已设直连;若仍失败,先关掉系统代理再试 |
| 仓库页面中文文件名乱码 | 已改英文名 | 本次已处理 |

---

## 八、最终自查(推完)

- [ ] Gitee 仓库是**公开**
- [ ] 搜索 `.env` 搜不到
- [ ] 搜索 `models` 搜不到
- [ ] README 首页有实测指标表
- [ ] 个人主页简介已填,仓库已置顶
- [ ] 简历链接已填(Gitee 先上,GitHub 通了再换)
- [ ] Retrade 也传了,且没有泄露密钥
