# Policy Gradient Recommender

[English](README.md) · **繁體中文** · [日本語](README.ja.md)

推薦系統要為每位使用者選出十個不重複的項目，能否縮短訓練時間，又維持相近的推薦品質？這個專案用 PyTorch 建立模擬推薦環境，將每次推薦視為一個獨立的情境式決策（contextual bandit），並比較兩種排序抽樣方法與兩種策略梯度估計方式。

**節省最多時間的是改變抽樣方式。** 保留精確的 Plackett–Luce（PL）損失函數，改用 Gumbel-top-k 抽樣後，訓練時間中位數從 **5.08 秒降至 1.87 秒**，每份清單的平均獎勵仍接近 4.58。進一步採用近似損失函數後，訓練時間再縮短 0.15 秒，平均獎勵則降至 2.86。

![五個隨機種子的訓練時間中位數與平均獎勵。逐項抽樣搭配精確 PL 為 4.567，Gumbel-top-k 搭配精確 PL 為 4.585，搭配 SwR 則為 2.858。](docs/assets/controlled.svg)

[五個種子的對照實驗](docs/experiments/controlled/README.md) · [原始 15 組實驗](docs/experiments/README.md) · [數學推導](docs/methods.md) · [快速開始](#快速開始)

## 如何從推薦清單中學習

雙塔模型分別學習使用者與項目的嵌入向量，再以兩個向量的內積計算分數。模擬環境會為每個入選項目回傳帶有雜訊的評分。排序策略的目標是讓整份清單的**預期評分總和**最大化。

給定相同的分數，以下兩種方法抽出的清單服從相同的機率分布。**逐項抽樣**每次選出一個項目，將它從候選清單移除後再抽下一個。**Gumbel-top-k** 則一次為所有分數加入隨機雜訊，再取出分數最高的 k 個項目。兩者都能避免重複推薦。

![選出 A 後，下一個選到 B 的機率從 30% 升至 75%。精確 PL 使用更新後的機率，SwR 則沿用原本的 30%。](docs/assets/ranking.svg)

在這個例子中，兩種抽樣方法依序選出 A、B 的機率都是 **0.45**。採用放回抽樣近似法（SwR）時，損失函數沿用原始機率，因此取對數前的乘積為 **0.18**。這種簡化通常會讓梯度估計產生偏差。[批次計算精確 PL 的實作](pl.py) 只需要計算一次所有項目的分數，就能求出各個位置的條件機率。

## 哪些因素影響結果？

- **抽樣方式。** 從 256 個項目中選出 10 個，固定模型分數、只計算抽樣耗時時，逐項抽樣花費的時間是 Gumbel-top-k 的 7.33 倍。加入模型評分與參數更新後，在相同的精確損失函數下，完成 1,000 次更新的時間比降至 **2.72 倍**。
- **梯度近似。** 固定使用 Gumbel-top-k 後，五個隨機種子下的 SwR 最終獎勵都低於精確 PL。逐一比較相同種子的結果，降幅介於 1.55 至 1.88。
- **單項推薦。** 讓 REINFORCE 和評分迴歸都測試相同的三個學習率後，兩者的優劣會隨學習率改變。學習率為 0.01 時，REINFORCE 領先。迴歸模型在學習率為 1.0 時取得最高平均獎勵 **7.184**，REINFORCE 的最佳結果則是學習率為 0.1 時的 **3.772**。

對照實驗使用模擬評分，並固定參數更新次數。清單中的每個位置權重相同，因此只改變順序不會影響整份清單的預期獎勵。[原始實驗](docs/experiments/README.md) 也探討了清單長度與候選項目數量的影響。由於兩次實驗使用的 CPU 和訓練流程不同，耗時應在各自的實驗內比較。

## 快速開始

在 macOS 或 Linux 上使用 Python 3.12，從專案根目錄執行以下指令。模擬環境會自行產生資料，使用 CPU 即可執行。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python visualize.py --alg PL --sampler gumbel --k 4 --steps 10 \
  --n-users 20 --n-items 30 --batch-size 8 --lr 0.01 --seed 0 \
  --no-show --save-dir figures/quickstart
```

開啟 `figures/quickstart/`，即可查看獎勵與損失曲線、使用者對各項目的模型分數，以及各項目入選的頻率。

## 重現實驗

每次執行請指定新的輸出目錄。第一行執行五個隨機種子的對照實驗，第二行執行原始的 15 組設定。

```bash
python ablation.py --output results/ablation
python experiments.py --output results/seed0
```

將輸出的 `summary.csv` 分別與[對照實驗結果](docs/experiments/controlled/summary.csv)及[原始結果](docs/experiments/seed0/summary.csv)比對。執行 `python test.py` 和 `python -m unittest discover -p 'test_*.py'` 即可執行測試。

## 實作與致謝

本專案延伸自康乃爾大學 CS 4789/5789 的第一次程式作業。課程提供模擬環境、模型骨架，以及視覺化與測試工具。我主要負責[單項推薦策略與損失函數](pg.py)、[排序抽樣與梯度估計](pl.py)及原始實驗。[後續對照實驗](ablation.py)進一步區分了抽樣方式、損失函數近似及學習率各自的影響。
