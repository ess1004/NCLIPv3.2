# GitHub 上传快速参考

## 🚀 快速开始（5分钟上传）

### 1. 初始化仓库
```bash
cd d:\Pythonfiles\autodl_test\NCLIPv3.2
git init
```

### 2. 创建 .gitignore（已为你准备好）
```bash
# 使用已创建的 .gitignore 文件
# 或手动创建，内容见 .gitignore 文件
```

### 3. 添加文件
```bash
git add .
```

### 4. 提交
```bash
git commit -m "Initial commit: NCLIPv3.2 project"
```

### 5. 在 GitHub 创建仓库
- 访问 https://github.com/new
- Repository name: `NCLIPv3.2`
- 不要勾选 "Initialize with README"
- 点击 "Create repository"

### 6. 关联并推送
```bash
git remote add origin https://github.com/你的用户名/NCLIPv3.2.git
git push -u origin master
```

---

## 📝 日常操作

### 修改代码后推送
```bash
git add .
git commit -m "描述你的修改"
git push
```

### 查看状态
```bash
git status              # 查看修改状态
git log --oneline      # 查看提交历史
git diff               # 查看具体修改
```

### 撤销修改
```bash
git checkout -- 文件名   # 撤销工作区修改
git reset HEAD 文件名    # 撤销暂存区修改
```

---

## 🔧 常见问题

### 推送需要密码？
使用 SSH 或 Personal Access Token：
```bash
# 方法1: SSH（推荐）
git remote set-url origin git@github.com:你的用户名/NCLIPv3.2.git

# 方法2: Token
# 推送时输入用户名和 token（不是密码）
```

### 文件太大？
确保 `.gitignore` 包含：
```
*.pth
*.pt
Datasets/
Pretrains/
Outputs/
```

### 推送被拒绝？
```bash
git pull origin master --rebase
git push origin master
```

---

## 📋 检查清单

上传前确认：
- [ ] 已创建 `.gitignore` 文件
- [ ] 已创建 `README.md` 文件
- [ ] 已创建 `requirements.txt` 文件
- [ ] 排除了敏感信息（密码、密钥等）
- [ ] 排除了大文件（模型、数据集等）
- [ ] 代码可以正常运行

---

## 🎯 推荐的项目文件

```
NCLIPv3.2/
├── .gitignore           ✅ 已创建
├── README.md            ⚠️  需要重命名 README_TEMPLATE.md
├── requirements.txt     ⚠️  需要重命名 requirements_template.txt
├── LICENSE              ❌ 需要创建
├── CLIP_surgery/        ✅ 核心代码
├── dataset/             ✅ 数据处理
├── utils/               ✅ 工具函数
├── train.py             ✅ 训练脚本
├── test.py              ✅ 测试脚本
└── 11_benchtest.py      ✅ 基准测试
```

---

## 💡 小贴士

1. **提交信息要清晰**
   ```bash
   git commit -m "Add: 新增 RealIAD 数据集支持"
   git commit -m "Fix: 修复 FLOPs 计算错误"
   git commit -m "Update: 更新 README 文档"
   ```

2. **定期提交**
   - 完成一个功能就提交一次
   - 不要积累太多修改

3. **使用分支**
   ```bash
   git checkout -b feature/new-feature
   # 开发新功能
   git checkout master
   git merge feature/new-feature
   ```

4. **备份重要文件**
   - 模型权重使用 Git LFS 或云存储
   - 数据集单独存储

---

## 🔗 有用的链接

- [Git 官方文档](https://git-scm.com/doc)
- [GitHub 指南](https://guides.github.com/)
- [Git 分支管理](https://learngitbranching.js.org/)

---

## 📞 需要帮助？

如果遇到问题：
1. 查看完整指南：`GITHUB_UPLOAD_GUIDE.md`
2. 检查 `.gitignore` 配置
3. 确认 GitHub 仓库权限
4. 搜索错误信息或提问

---

**记住**：第一次上传后，后续只需要 `git add .` → `git commit` → `git push` 三步即可！
