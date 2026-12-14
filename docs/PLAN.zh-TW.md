# sfm-from-scratch-cpp

輸入一組照片，輸出相機位姿與稀疏點雲。幾何與最佳化全部用 C++17 自己寫，OpenCV 只用來讀圖和抽 SIFT。

優先度 P1，第一波（2026-12-14 – 2027-01-10），約 50 人時，本機即可。總覽見 `cv-portfolio-roadmap`。

## 要證明什麼

多視角幾何與非線性最佳化的基本功，以及寫得出乾淨、有測試的 C++。這是 3D reconstruction、SLAM、mapping、localization 職缺面試一定會問的底層。

## 範圍

1. SO(3)／SE(3) 與相機模型（建在 Eigen 上的小函式庫）
2. 兩視角幾何：normalized 8-point、RANSAC、essential 分解與 cheirality 檢查
3. 三角化（DLT 加非線性 refine）、PnP（P3P 加 RANSAC）
4. Bundle adjustment：Levenberg–Marquardt、解析 Jacobian、Schur complement、Huber loss
5. Incremental pipeline：初始 pair 選擇、註冊新影像、local／global BA、outlier 過濾
6. 輸出 COLMAP 格式，可直接餵 gsplat 訓練 3DGS

不做：dense MVS、loop closure、自己的 feature extractor。5-point 演算法與 LO-RANSAC 是 stretch。

## 成果

- BA 正確性：解析 Jacobian 對數值微分的誤差；BAL dataset 上對 Ceres 比最終 cost 與時間
- 整條 pipeline：ETH3D high-res 場景的 pose AUC@5°／10°，對 COLMAP 的差距
- 下游：用這裡的位姿訓練 3DGS 的 PSNR，對用 COLMAP 位姿的差距
- Demo：自己用手機拍一個場景，稀疏點雲與相機軌跡的旋轉 GIF

## 怎麼部署

- CLI：`sfm reconstruct <images> -o <model>`
- pybind11 Python binding
- Dockerfile
- GitHub Actions：Linux 與 macOS 的 build 與測試

## 里程碑

- [x] M1 數學底層與兩視角：SO(3)／SE(3)、相機模型、8-point、RANSAC、essential 分解、三角化；用合成場景做單元測試
- [x] M2 PnP 與 BA：P3P 加 RANSAC、LM 加 Schur complement、Jacobian 數值檢查、BAL 對 Ceres
- [x] M3 Incremental pipeline、COLMAP 格式輸出、ETH3D 評測
- [x] M4 CLI、Python binding、Docker、CI、手機場景 demo、英文 README 與數字表

## 資料與算力

- ETH3D high-res multi-view、BAL（都可公開下載）、自己拍的手機場景
- 本機 M3 即可；3DGS demo 借用 gsplat，需要 GPU 約 1–2 小時

## 相依套件

CMake、Eigen、OpenCV、pybind11、Catch2。Ceres 與 COLMAP 只當對照組。

## 做完要能白板講

- Epipolar constraint 的推導，essential 與 fundamental matrix 的差別
- 退化情況：純旋轉、平面場景
- Gauge freedom 是什麼、BA 裡怎麼處理
- Schur complement 為什麼讓 BA 變快
- Robust loss 的作用
- Incremental 與 global SfM 的取捨

## 和其他 repo 的關係

輸出的 COLMAP 格式模型可以當 `gaussian-splatting-from-scratch` 的輸入，也被 `feedforward-3d-zoom` 用來估相鄰影格的縮放比，並為手機變焦序列產生 pseudo-GT（每張影像各自一組內參的 BA）。
