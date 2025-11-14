# 📤 GitHub上传完整指南

**目标**: 将项目上传到GitHub，展示论文的可复现性

---

## 🎯 上传前准备检查清单

### ✅ 必须完成的准备

- [ ] 已注册GitHub账号
- [ ] 已安装Git (https://git-scm.com/downloads)
- [ ] 检查所有文件都在"提交"文件夹中
- [ ] 确认没有敏感信息（个人信息、密码等）
- [ ] 结果文件已生成

### ⚠️ 需要决定的事项

- [ ] 是否上传训练好的模型文件（.pt文件，约2GB）
- [ ] 是否上传原始数据（CSV文件）
- [ ] Repository设为Public还是Private

---

## 📁 当前提交文件夹结构

```
提交/
├── README.md                          # 项目主页
├── requirements.txt                   # Python依赖
├── LICENSE                            # MIT许可证
├── .gitignore                         # Git忽略规则
├── train_stgcn_myanmar.py             # 主训练脚本
├── load_saved_model.py                # 模型加载示例
├── 数据/                              # 训练数据（4个CSV）
├── 参考代码/                          # STGCN实现（3个PY文件）
├── 结果/                              # 实验结果（3个文件）
├── 图表/                              # 图表生成脚本
└── 文档/                              # 详细文档
```

---

## 🚀 上传步骤（详细版）

### Step 1: 创建GitHub仓库

1. **登录GitHub**: https://github.com
2. **点击右上角 "+" → "New repository"**
3. **填写信息**:
   ```
   Repository name: Myanmar-Risk-STGCN
   Description: STGCN-based conflict risk prediction for China-Myanmar corridor
   Public/Private: 选择Public（展示学术成果）
   ✓ Add a README file: 不勾选（我们已经有了）
   ✓ Add .gitignore: 不勾选（我们已经有了）
   ✓ Choose a license: 不勾选（我们已经有LICENSE）
   ```
4. **点击 "Create repository"**

---

### Step 2: 在本地初始化Git

打开命令行（Anaconda Prompt或PowerShell），进入提交文件夹：

```bash
# 进入提交文件夹
cd "C:\Users\32715\Desktop\中缅经济走廊风险研判\数据操作\5模型训练\提交"

# 初始化Git仓库
git init

# 配置Git用户信息（首次使用需要）
git config user.name "Your Name"
git config user.email "your.email@example.com"
```

---

### Step 3: 添加文件到Git

```bash
# 查看当前文件状态
git status

# 添加所有文件
git add .

# 查看准备提交的文件
git status
```

**预期输出**:
```
Changes to be committed:
  new file:   README.md
  new file:   train_stgcn_myanmar.py
  new file:   数据/Vt_post_matrix.csv
  ...
```

---

### Step 4: 创建第一次提交

```bash
# 创建提交
git commit -m "Initial commit: STGCN risk prediction code and data"

# 查看提交历史
git log
```

---

### Step 5: 连接到GitHub远程仓库

```bash
# 添加远程仓库（替换为您的GitHub用户名）
git remote add origin https://github.com/您的用户名/Myanmar-Risk-STGCN.git

# 验证远程仓库
git remote -v
```

---

### Step 6: 推送到GitHub

```bash
# 首次推送（创建main分支）
git branch -M main
git push -u origin main
```

**可能需要输入GitHub用户名和密码/token**

---

### Step 7: 验证上传成功

1. 打开浏览器访问: `https://github.com/您的用户名/Myanmar-Risk-STGCN`
2. 确认所有文件都已上传
3. README.md应该自动显示在主页

---

## 🔐 GitHub身份验证

### 如果需要Token认证

GitHub现在要求使用Personal Access Token而非密码。

#### 创建Token:

1. GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
2. Generate new token
3. 勾选 `repo` 权限
4. 复制生成的token（只显示一次！）

#### 使用Token:

```bash
# 推送时输入：
Username: 您的GitHub用户名
Password: 粘贴您的token（不是密码）
```

---

## 📊 选择性上传大文件

### 如果模型文件太大（>100MB）

GitHub有文件大小限制（100MB），模型文件可能超过。

#### 方案A: 使用Git LFS（推荐）

```bash
# 安装Git LFS
git lfs install

# 跟踪大文件
git lfs track "结果模型/*.pt"

# 添加.gitattributes
git add .gitattributes

# 正常提交和推送
git add 结果模型/
git commit -m "Add trained models"
git push
```

#### 方案B: 不上传模型文件

在 `.gitignore` 中添加:
```
结果模型/*.pt
```

然后在README中说明:
> "训练好的模型文件较大（~2GB），未包含在仓库中。请运行训练脚本生成模型。"

---

## 🎨 美化GitHub主页

### 添加徽章（Badges）

在README.md顶部已添加:
```markdown
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
```

### 添加截图

将主要图表截图放到README中:

```markdown
## 主要结果

### 实验1：模型架构对比

![架构对比](图表/图1_实验1架构对比.png)

### 实验2：情报时效性验证

![时效性对比](图表/图3_实验2情报时效性对比.png)
```

---

## 📝 README.md优化建议

### 添加论文链接（论文发表后）

```markdown
## 📄 相关论文

- **论文标题**: [基于时空图卷积网络的中缅经济走廊冲突风险预测]
- **作者**: [您的名字]
- **发表于**: [期刊/会议名称], 2024
- **论文链接**: [DOI或arXiv链接]
- **PDF下载**: [链接]
```

### 添加演示（可选）

如果有在线demo或Jupyter notebook:

```markdown
## 🎮 在线演示

- [Jupyter Notebook Demo](demos/demo.ipynb)
- [Colab演示](https://colab.research.google.com/...)
```

---

## 🔄 后续更新流程

### 更新代码后

```bash
# 查看修改
git status

# 添加修改
git add 修改的文件

# 提交
git commit -m "Update: 描述修改内容"

# 推送
git push
```

### 常用commit消息

```bash
git commit -m "Fix: 修复训练脚本bug"
git commit -m "Add: 添加新的图表"
git commit -m "Update: 更新README文档"
git commit -m "Refactor: 重构数据加载代码"
```

---

## 🌟 提升项目可见度

### 1. 完善README

- ✓ 添加项目截图
- ✓ 添加使用示例
- ✓ 添加性能对比表
- ✓ 添加论文链接

### 2. 添加Topics标签

在GitHub仓库页面添加topics:
```
deep-learning, pytorch, risk-prediction, conflict-analysis, 
spatiotemporal, graph-neural-network, myanmar, stgcn
```

### 3. 创建Release

标记重要版本:
```bash
# 创建标签
git tag -a v1.0 -m "Initial release for paper"

# 推送标签
git push origin v1.0
```

### 4. 添加Citation文件

创建 `CITATION.cff`:
```yaml
cff-version: 1.2.0
title: "STGCN-Based Risk Prediction for China-Myanmar Corridor"
authors:
  - family-names: "您的姓"
    given-names: "您的名"
date-released: 2024-11-14
```

---

## 📊 建议的仓库组织

### 分支策略

```
main          # 稳定版本（论文提交版本）
├── dev       # 开发分支（实验新功能）
└── paper     # 论文最终版本（冻结）
```

### 创建paper分支

```bash
# 创建并切换到paper分支
git checkout -b paper

# 推送paper分支
git push -u origin paper
```

在论文提交时，将paper分支冻结，保证可复现性。

---

## ✅ 上传完成检查

上传后，在GitHub页面检查:

- [ ] README.md正常显示
- [ ] 所有文件夹结构正确
- [ ] 图片正常加载（如果有）
- [ ] LICENSE文件存在
- [ ] requirements.txt可以下载
- [ ] 文档链接都可以点击

---

## 🎯 论文中如何引用GitHub

### 在论文"代码可用性"部分

```
代码可用性声明：

本研究的完整代码、数据和实验结果已公开于GitHub仓库：
https://github.com/[您的用户名]/Myanmar-Risk-STGCN

该仓库包含：
- 完整的训练代码（train_stgcn_myanmar.py）
- 训练数据（ACLED数据，2021-2024）
- 空间关系图（融合矩阵）
- 实验结果（all_results.xlsx）
- 详细文档和复现指南

所有实验结果可以通过运行 `python train_stgcn_myanmar.py` 完全复现。
```

### 在论文脚注

```
[1] 项目代码和数据: https://github.com/[您的用户名]/Myanmar-Risk-STGCN
```

---

## 🏆 学术诚信优势

公开代码和数据的好处:

1. **增强可信度**: 审稿人可以验证结果
2. **提高引用**: 其他研究者更容易使用您的方法
3. **学术规范**: 符合开放科学（Open Science）原则
4. **答辩优势**: 展示技术实力
5. **求职加分**: GitHub项目是能力证明

---

## 📧 上传完成后

### 通知导师

发邮件给导师:
```
尊敬的X老师，

我已将论文的代码和数据上传至GitHub:
https://github.com/[您的用户名]/Myanmar-Risk-STGCN

仓库包含完整的训练代码、数据和结果，所有实验结果都可以复现。
请您审阅，如有需要修改的地方请告知。

此致
[您的名字]
```

### 更新论文

在论文中添加GitHub链接（见上文）。

### 分享成果

- 在学术社交媒体分享（ResearchGate等）
- 在相关论坛分享
- 在领英展示

---

## ⚠️ 重要注意事项

### 1. 数据版权

确认ACLED数据使用符合其条款:
- ✓ 学术研究使用一般允许
- ✓ 需要引用原始来源
- ✓ 不能用于商业用途

### 2. 敏感信息检查

上传前检查是否包含:
- ✗ 个人身份信息
- ✗ 邮箱/电话（除非公开）
- ✗ API密钥
- ✗ 密码

### 3. 文件大小

GitHub单文件限制:
- 警告: 50MB
- 最大: 100MB
- Git LFS: 最大2GB（需要付费）

检查大文件:
```bash
# 查找大于50MB的文件
Get-ChildItem -Recurse | Where-Object {$_.Length -gt 50MB} | Select-Object Name, Length
```

---

## 🎨 可选优化

### 添加项目网站（GitHub Pages）

创建 `docs/` 文件夹，放入HTML文档，GitHub会自动生成网站。

### 添加CI/CD（自动测试）

创建 `.github/workflows/test.yml`:
```yaml
name: Test

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Set up Python
        uses: actions/setup-python@v2
        with:
          python-version: 3.8
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      - name: Run tests
        run: |
          python -m pytest tests/
```

---

## 📌 快速命令总结

```bash
# 1. 进入提交文件夹
cd "C:\Users\32715\Desktop\中缅经济走廊风险研判\数据操作\5模型训练\提交"

# 2. 初始化Git
git init
git config user.name "Your Name"
git config user.email "your@email.com"

# 3. 添加文件
git add .
git commit -m "Initial commit: STGCN risk prediction for Myanmar"

# 4. 连接GitHub
git remote add origin https://github.com/您的用户名/Myanmar-Risk-STGCN.git

# 5. 推送
git branch -M main
git push -u origin main
```

---

## 🎯 推荐的Repository设置

### Public vs Private

**推荐选Public** (公开)，因为:
- ✅ 展示学术成果
- ✅ 增加论文可信度
- ✅ 方便审稿人检查
- ✅ 有利于学术交流

**选Private** (私有)如果:
- 论文尚未发表（担心被抄袭）
- 导师要求保密
- 数据有敏感性

**建议**: 论文提交后改为Public

---

## 📝 维护建议

### 论文审稿阶段

```
创建paper-submission分支并冻结:
git checkout -b paper-submission
git push -u origin paper-submission
```

在README中说明:
> "paper-submission分支对应论文提交版本，保证结果完全可复现。"

### 论文接收后

1. 更新README添加论文DOI
2. 创建v1.0 Release
3. 写Changelog说明版本
4. 在论文中更新GitHub链接

---

## 🌐 其他代码托管平台

### 如果GitHub不可用

#### Gitee（国内替代）

- 网址: https://gitee.com/
- 优点: 国内访问快
- 缺点: 国际知名度低

上传步骤类似，只需将GitHub替换为Gitee。

#### GitLab

- 网址: https://gitlab.com/
- 优点: 免费Private仓库无限制
- 上传步骤类似

---

## 📧 常见问题

### Q1: push被拒绝（rejected）

**原因**: 远程仓库有更新

**解决**:
```bash
git pull origin main --allow-unrelated-histories
git push origin main
```

### Q2: 文件太大无法推送

**解决**:
```bash
# 使用Git LFS
git lfs install
git lfs track "结果模型/*.pt"
git add .gitattributes
git commit -m "Track large files with LFS"
git push
```

### Q3: 想撤销某个提交

**解决**:
```bash
# 撤销最后一次提交（保留修改）
git reset --soft HEAD~1

# 撤销最后一次提交（删除修改）
git reset --hard HEAD~1
```

---

## ✅ 上传完成后的最终检查

- [ ] GitHub页面可以正常访问
- [ ] README.md格式正常显示
- [ ] 代码文件完整
- [ ] 数据文件完整
- [ ] 文档可以阅读
- [ ] License文件存在
- [ ] 项目描述清晰
- [ ] Topics标签已添加

---

## 🎉 完成！

恭喜！您的项目已经成功上传到GitHub。

### 下一步

1. 在论文中引用GitHub链接
2. 向导师展示
3. 在学术社交媒体分享
4. 在论文答辩中展示

---

**GitHub地址示例**:
```
https://github.com/[您的用户名]/Myanmar-Risk-STGCN
```

记得将实际链接添加到论文和简历中！

---

**祝您学术成果获得广泛认可！** 🌟📊

