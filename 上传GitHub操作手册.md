# 传 GitHub 操作手册

> 仓库已经初始化并提交好了(30 个文件,206K)。**你只需要做最后一步:在 GitHub 建仓库并推送。**

---

## 一、准备工作(2 分钟)

### 1. 注册/登录 GitHub

打开 https://github.com,用你的邮箱注册。

### 2. 配置 Git 用户身份(只需一次)

```bash
git config --global user.name "陈敏熙"
git config --global user.email "1042740975@qq.com"
```

> 如果你已经有 GitHub 账号,用**和账号绑定的那个邮箱**,否则推送时会报
> "Please tell me who you are" 或者贡献者不显示。

---

## 二、创建远程仓库(1 分钟)

1. 打开 https://github.com/new
2. **Repository name**:
   ```
   course-rag
   ```
   ⚠️ **别用中文名**,别用空格,别用 `CourseRAG`(大写开头在 URL 里不美观)
3. **Description**(选填但建议填,这是仓库列表页的展示文案):
   ```
   基于 RAG 的文档问答系统:混合检索(向量+BM25+RRF)+ 三道防幻觉闸门 + 双层评测体系
   ```
4. **Public**(必须选 Public —— 私有仓库面试官看不到)
5. ⚠️ **不要勾** "Add a README file"、"Add .gitignore"、"Choose a license"
   —— 因为你本地已经有了,勾了会冲突
6. 点 **Create repository**

---

## 三、推送(30 秒)

在项目目录执行:

```bash
cd C:\rag-qa-system

git remote add origin https://github.com/你的用户名/course-rag.git
git push -u origin master
```

> ⚠️ **分支名可能是 `main` 不是 `master`**。先看一眼:
> ```bash
> git branch
> ```
> 显示 `master` 就用 master,显示 `main` 就用 main。

### 如果推送时要求登录

GitHub 已经不支持密码推送了,要用 **Personal Access Token**:

1. 打开 https://github.com/settings/tokens
2. 点 **Generate new token (classic)**
3. Note 随便填(如 `course-rag`),勾选 `repo` 和 `workflow`,有效期设 30 天
4. 生成后**立刻复制那串 token**(只显示一次)
5. 推送时用户名填 GitHub 用户名,密码处**粘贴 token**

### 或者用 SSH(一次配好,以后不用再输)

```bash
# 1. 生成密钥
ssh-keygen -t ed25519 -C "你的邮箱"

# 2. 复制公钥
cat ~/.ssh/id_ed25519.pub

# 3. 粘贴到 GitHub
#    打开 https://github.com/settings/keys → New SSH key → 粘贴

# 4. 改用 SSH 地址推送
git remote add origin git@github.com:你的用户名/course-rag.git
git push -u origin master
```

---

## 四、推完之后必须做的 4 件事

### 1. 检查有没有把密钥传上去 ⚠️ 最重要

打开仓库,搜索 `.env`。**如果能看到 `.env` 文件,立刻删掉它**:

```bash
git rm --cached .env
git commit -m "chore: 移除误提交的密钥文件"
git push
```

> 我的 `.gitignore` 已经把 `.env` 排除了,正常情况下不会传上去。
> 但**你推完必须亲眼确认一次** —— 密钥泄露是要立刻去平台重置的。

### 2. 设置 GitHub 个人主页

打开 https://github.com/settings/profile:
- **Bio**:写一句,比如
  ```
  2028 届 · 软件工程 · AI 应用开发 / 后端开发 | Spring Boot + Python + RAG
  ```
- **Website**:留空
- **Location**:随意
- 把两个仓库 **Pinned** 到主页顶部

> 面试官点开你的 GitHub,第一眼看到的就是这一页。**两个仓库必须 pin。**

### 3. 给仓库加 Topics(可选但有好处)

仓库主页右侧 → 齿轮图标 → Topics 填:
```
rag
llm
retrieval-augmented-generation
fastapi
bm25
python
nlp
```

> 这些是 GitHub 的搜索关键词。HR 搜 "rag" 能搜到你。

### 4. 更新简历里的链接

把两处 `github.com/【待填】` 换成真实地址:
```
https://github.com/你的用户名/course-rag
```

---

## 五、Retrade 项目同理

Retrade 在你自己的目录,步骤一样:

```bash
cd 你的retrade项目目录

# 1. 检查 .gitignore 至少包含这些
#    target/  node_modules/  .idea/  *.iml  *.log  application-local.yml
#    ⚠️ 尤其要确认 application.yml 里的数据库密码没被提交

git init
git add -A
git status  # ← 一定要看一眼列表,确认没有敏感文件
git commit -m "feat: C2C 二手交易平台"
```

然后建仓库 `retrade`(或 `retrade-platform`),推送。

> ⚠️ **Retrade 的 `.gitignore` 一定要检查 `application.yml`**:
> 如果数据库密码、Redis 密码、JWT 密钥写在里面而且被提交了,
> **去平台重置那些密钥**。这是真实泄露,不是形式问题。

---

## 六、推送后自查清单

- [ ] 仓库是 **Public**(不是 Private)
- [ ] 搜索 `.env` **搜不到**
- [ ] 搜索 `models` **搜不到**(4.3G 没传上去)
- [ ] 搜索 `.index` **搜不到**
- [ ] README 首页能看到**实测指标表格**
- [ ] 仓库首页能看到 **30 个文件**,代码能点开
- [ ] GitHub 个人主页**置顶了两个仓库**,Bio 填好了
- [ ] 简历里的链接**已替换成真实地址**

---

## 七、如果 GitHub 打不开(国内网络)

- 传完后可能本地能开、面试现场打不开 → **提前在浏览器打开一次确认**
- 实在不行可以准备**录屏**(3-5 分钟走一遍核心功能),现场直接放视频

---

## 八、常见错误对照

| 报错 | 原因 | 解决 |
|---|---|---|
| `Please tell me who you are` | 没配 user.name/email | 见第一步 |
| `remote origin already exists` | 加过远程了 | `git remote set-url origin <新地址>` |
| `failed to push some refs` | 远程有东西本地没有 | `git pull origin master --allow-unrelated-histories` 后再 push |
| `could not read Username` | 需要认证 | 用 PAT 或 SSH,见第三步 |
| `refusing to merge unrelated histories` | 历史不一致 | 加 `--allow-unrelated-histories` |
| `Updates were rejected` | 远程有新提交 | 先 `git pull` 再 `git push` |
| 文件太大推送失败 | 没忽略 models/ | 确认 `.gitignore` 里有 `models/` |

---

## 附:一条龙命令(假设已建好远程仓库)

```bash
cd C:\rag-qa-system
git branch                                          # 确认分支名
git remote add origin https://github.com/用户名/course-rag.git
git push -u origin master                           # 分支名按上面看到的填
```
