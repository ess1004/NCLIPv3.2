# GitHub 上传完整操作流程

## 前置准备

### 1. 确保已安装 Git
```bash
git --version
```
如果未安装，从 https://git-scm.com/downloads 下载安装

### 2. 配置 Git 用户信息（首次使用需要）
```bash
git config --global user.name "你的用户名"
git config --global user.email "你的邮箱@example.com"
```

---

## 第一步：初始化本地 Git 仓库

### 1.1 进入项目目录
```bash
cd d:\Pythonfiles\autodl_test\NCLIPv3.2
```

### 1.2 初始化 Git 仓库
```bash
git init
```
这会在项目目录下创建一个隐藏的 `.git` 文件夹

---

## 第二步：创建 .gitignore 文件

### 2.1 创建 .gitignore 文件
在项目根目录创建 `.gitignore` 文件，排除不需要上传的文件：

```bash
# 在项目根目录创建 .gitignore 文件
touch .gitignore
```

### 2.2 编辑 .gitignore 内容
```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Jupyter Notebook
.ipynb_checkpoints

# PyTorch
*.pth
*.pt

# 数据集和模型文件（太大不上传）
Datasets/
Pretrains/
Outputs/
checkpoints/
*.pth
*.pt

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# 操作系统
.DS_Store
Thumbs.db

# 日志文件
*.log
logs/

# 临时文件
tmp/
temp/
*.tmp

# 测试数据
test_data/
test_images/
*.jpg
*.png
*.jpeg
*.gif
*.pdf

# 大文件
99_ckpt_tmp/
80_test_xray_data/
```

**注意**：根据你的实际需求调整 `.gitignore` 内容

---

## 第三步：添加文件到暂存区

### 3.1 查看当前状态
```bash
git status
```
这会显示哪些文件被修改、哪些文件未被跟踪

### 3.2 添加所有文件（排除 .gitignore 中的文件）
```bash
git add .
```

### 3.3 或者添加特定文件
```bash
git add README.md
git add CLIP_surgery/
git add utils/
```

### 3.4 查看暂存区状态
```bash
git status
```

---

## 第四步：提交更改

### 4.1 创建第一次提交
```bash
git commit -m "Initial commit: NCLIPv3.2 project"
```

### 4.2 查看提交历史
```bash
git log
```

---

## 第五步：在 GitHub 上创建仓库

### 5.1 登录 GitHub
访问 https://github.com 并登录

### 5.2 创建新仓库
1. 点击右上角的 "+" 号
2. 选择 "New repository"
3. 填写仓库信息：
   - **Repository name**: `NCLIPv3.2`
   - **Description**: `NCLIP: Anomaly Detection with CLIP`
   - **Public/Private**: 选择公开或私有
   - **不要勾选** "Initialize this repository with a README"（因为本地已有代码）
4. 点击 "Create repository"

### 5.3 记录仓库地址
创建后会显示仓库地址，例如：
```
https://github.com/你的用户名/NCLIPv3.2.git
```

---

## 第六步：关联远程仓库

### 6.1 添加远程仓库
```bash
git remote add origin https://github.com/你的用户名/NCLIPv3.2.git
```

### 6.2 验证远程仓库
```bash
git remote -v
```
应该显示：
```
origin  https://github.com/你的用户名/NCLIPv3.2.git (fetch)
origin  https://github.com/你的用户名/NCLIPv3.2.git (push)
```

---

## 第七步：推送代码到 GitHub

### 7.1 首次推送（设置上游分支）
```bash
git push -u origin master
```
或
```bash
git push -u origin main
```
（取决于你的默认分支名称）

### 7.2 后续推送
```bash
git push
```

---

## 第八步：后续维护流程

### 8.1 修改文件后
```bash
# 查看修改
git status

# 添加修改的文件
git add .

# 提交修改
git commit -m "描述你的修改"

# 推送到 GitHub
git push
```

### 8.2 查看提交历史
```bash
git log --oneline
```

### 8.3 撤销未提交的修改
```bash
# 撤销工作区的修改
git checkout -- 文件名

# 撤销暂存区的修改
git reset HEAD 文件名
```

---

## 常见问题与解决方案

### 问题1：推送时需要输入密码
**解决方案**：使用 SSH 或 Personal Access Token

#### 方法A：使用 SSH（推荐）
1. 生成 SSH 密钥：
   ```bash
   ssh-keygen -t ed25519 -C "你的邮箱@example.com"
   ```

2. 查看公钥：
   ```bash
   cat ~/.ssh/id_ed25519.pub
   ```

3. 添加到 GitHub：
   - 进入 GitHub Settings → SSH and GPG keys
   - 点击 "New SSH key"
   - 粘贴公钥内容

4. 修改远程仓库地址：
   ```bash
   git remote set-url origin git@github.com:你的用户名/NCLIPv3.2.git
   ```

#### 方法B：使用 Personal Access Token
1. 在 GitHub Settings → Developer settings → Personal access tokens 创建 token
2. 推送时使用 token 作为密码

### 问题2：文件太大无法推送
**解决方案**：使用 Git LFS 或删除大文件

```bash
# 安装 Git LFS
git lfs install

# 跟踪大文件
git lfs track "*.pth"
git lfs track "*.pt"

# 提交 .gitattributes
git add .gitattributes
git commit -m "Add Git LFS tracking"
```

### 问题3：推送被拒绝（远程有更新）
```bash
# 拉取远程更新
git pull origin master --rebase

# 推送
git push origin master
```

### 问题4：想要忽略已跟踪的文件
```bash
# 删除缓存
git rm -r --cached .

# 重新添加
git add .

# 提交
git commit -m "Update .gitignore"
```

---

## 推荐的项目结构

```
NCLIPv3.2/
├── CLIP_surgery/          # 核心代码
├── dataset/               # 数据集处理
├── utils/                 # 工具函数
├── smiyc_test/           # 测试代码
├── .gitignore            # Git 忽略文件
├── README.md             # 项目说明
├── requirements.txt      # 依赖列表
├── train.py              # 训练脚本
├── test.py               # 测试脚本
└── 11_benchtest.py       # 基准测试
```

---

## 创建 README.md

在项目根目录创建 `README.md` 文件，内容示例：

```markdown
# NCLIPv3.2

Anomaly Detection with CLIP

## 项目简介

本项目基于 CLIP 实现异常检测...

## 安装

\`\`\`bash
pip install -r requirements.txt
\`\`\`

## 使用方法

\`\`\`bash
bash train.sh
bash test.sh
\`\`\`

## 项目结构

\`\`\`
NCLIPv3.2/
├── CLIP_surgery/    # 核心模型
├── dataset/         # 数据处理
├── utils/           # 工具函数
└── ...
\`\`\`

## 许可证

MIT License

## 联系方式

你的邮箱@example.com
```

---

## 创建 requirements.txt

```bash
# 生成依赖列表
pip freeze > requirements.txt
```

或手动创建：
```txt
torch>=1.9.0
torchvision>=0.10.0
numpy>=1.19.0
Pillow>=8.0.0
opencv-python>=4.5.0
thop>=0.1.1
```

---

## 完整操作流程总结

```bash
# 1. 初始化
cd d:\Pythonfiles\autodl_test\NCLIPv3.2
git init

# 2. 创建 .gitignore
# (手动创建文件)

# 3. 添加文件
git add .

# 4. 提交
git commit -m "Initial commit"

# 5. 关联远程仓库
git remote add origin https://github.com/你的用户名/NCLIPv3.2.git

# 6. 推送
git push -u origin master
```

---

## 进阶操作

### 分支管理
```bash
# 创建新分支
git checkout -b feature/new-feature

# 切换分支
git checkout master

# 合并分支
git merge feature/new-feature

# 删除分支
git branch -d feature/new-feature
```

### 标签管理
```bash
# 创建标签
git tag v1.0.0

# 推送标签
git push origin v1.0.0

# 查看所有标签
git tag
```

---

## 注意事项

1. **不要上传敏感信息**：密码、API keys、个人信息等
2. **不要上传大文件**：数据集、模型权重等（使用 .gitignore 排除）
3. **定期提交**：保持提交历史清晰
4. **写好提交信息**：描述清楚每次修改的内容
5. **使用分支**：新功能开发在独立分支进行

---

## 参考资源

- [Git 官方文档](https://git-scm.com/doc)
- [GitHub 官方文档](https://docs.github.com)
- [Git 教程](https://www.runoob.com/git/git-tutorial.html)
