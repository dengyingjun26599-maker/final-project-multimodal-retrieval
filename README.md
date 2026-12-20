# 拾图 · NumPy 多模态图文检索

输入英文找图片，上传图片查找图库已有的英文说明。默认使用课程十对样本，网页右上角可切换到 30 对自建样本，无需重启。运行时只使用本机 CPU，无需 API 密钥。

## 运行前准备

仓库包含 NumPy 模型实现、FastAPI 服务、网页和 30 张自建图库照片。另需从课程 P4 学生包复制以下两项到 app.py 旁：

- `openclip.npz` 完整图文模型权重，请勿使用项目一的纯图像权重。
- `demo_data/` 完整目录，包括十张课程图片、cases.json 和教师检查所需的 reference.npz。

Windows 用户准备好文件后可以双击 start.cmd，首次运行会安装依赖并建库。看到 Application startup complete 后打开 http://127.0.0.1:8000 。按 Ctrl+C 关闭。推荐使用 Python 3.14。PowerShell 手动复现命令如下。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -B test.py --check
& $py -B gallery.py
& $py -B -m uvicorn app:app --host 127.0.0.1 --port 8000
```

1. 点击 a panda 或输入英文后按回车。Top 可改为任意正整数，超过图库条数时展示全部。点击卡片查看原图和原文，Esc 关闭。
2. 切到图片找文，选择 demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg，确认预览后检索。支持 JPEG、PNG、WebP，最多 10 MiB、2400 万像素、长宽比不超过 40。上传内容不写入图库。
3. 结果按余弦相似度降序，同分按原行序。柱图按原始行号排列，深蓝色为第一名。分数可为负值，不表示概率。

![文字找图](evidence/custom-text.png)
![图片找文](evidence/custom-image.png)

## 自建与切换图库

点击右上角的「课程图库 10」或「自建图库 30」。切换后保留查询输入，清空旧排名和柱图，点击检索即可在新图库重查。点击图片可查看英文全文。每个网页独立选择图库。

自建图库由 30 张 [Unsplash](https://unsplash.com/license) 照片组成，动物、美食、交通、建筑与空间、日常用品各 6 张。英文描述按画面逐条编写。图片、描述、类别和原始下载链接见 [配对清单](custom/gallery.json)。照片已保存在本地。试试 a red fox、a pizza 或 black headphones。

![自建图库](evidence/custom.png)

仅在修改素材、说明或权重后才需停止服务并重建对应索引。直接运行 gallery.py 会同时重建两个库。

```powershell
& $py -B gallery.py custom/gallery.json
& $py -B gallery.py demo_data/cases.json
```

自建图库使用 gallery-custom.npz，课程图库使用 gallery.npz。若使用其他清单路径，将更新自建索引。可在项目内新建目录，放入配对图片与如下 UTF-8 JSON，路径相对清单，图片须在项目内。将清单路径传给 gallery.py。

```json
{"gallery":[{"image":"car.jpg","text":"A red car.","url":"local"}]}
```

gallery.npz 将记录 JSON 与 img_feature、text_feature 两组 [N,512] 矩阵保存在一起，整库写完再替换旧文件。记录含从 1 开始的 id、img、text、来源和 SHA-256。启动时校验图片摘要、行序和单位向量。仅使用可信本地索引。学生包的 data.csv 仅含元数据，运行本项目无需复制。教师 reference.npz 只用于检查。

## 实现与调试

- 项目一提交版 image_encoder.py 解决最初的分块缺失。图像 [B,3,224,224] 转成 49 个 patch，加入 CLS 后为 [B,50,768]。保留 P4 的 helpers、预处理、检查脚本及完整微调权重。
- 随后遇到文本塔第 2 步未实现。在 text_encoder.py 中对 [B,77,512] 运行 12 层因果注意力，取首个 EOT 49407，右乘投影。输入过长按课程 BPE 截至 77 个位置。两塔输出 [B,512] 单位向量。
- clip.py 计算 I @ T.T。在成对批次上按学习到的温度缩放，对两个方向分别减行最大值求稳定交叉熵，取均值。检索直接使用未缩放的点积。
- app.py 启动一次加载模型和索引。GET /gallery 返回清单，GET 请求查询参数和 POST 表单均支持 collection=demo 或 custom（默认 demo），GET /photo/8 返回原图。POST /search 以表单传 q 或 image 二选一，k 默认 5。返回 results、全库 scores、Base64 PNG chart 和服务端耗时 ms。Matplotlib 使用 Agg。static/ 提供响应式页面。接口说明见 /docs。
- 服务针对本机单用户演示，推理与绘图串行。课程数据与权重不随仓库分发。

## 本机验收

Python 3.14、NumPy 2.5.5、Pillow 13.0.0、FastAPI 0.168.3、Uvicorn 0.58.0、python-multipart 0.0.37、Matplotlib 3.11.2。停止服务后可以运行以下独立检查。

```powershell
& $py -B test.py --text "a panda"
& $py -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
& $py -m pip install httpx
& $py -B verify.py
```

教师 FP32 参考通过，损失约 0.000012922。文搜图和图搜文各 5/5，仅适用于精选案例。浏览器实测 a panda 前三行为 08、05、07，最高 0.713279。上传第 08 行前三行为 08、02、10，最高 0.811886。两个方向比较的文本分别为短查询和完整图注加标题。

verify.py 使用临时索引检查两个方向、异常输入、超大 K、负分图、稳定同分排序及更换图库后的逐行特征对齐。自建图库 a red fox 首位为 03（0.7679），上传 03 原图同样返回 03（0.7814）。详见 [课程日志](evidence/check.txt)、[集成日志](evidence/verify.txt) 与 evidence/ 中的截图和独立分数图。
