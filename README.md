# Sub4

**Run Qwen4-35B-A3B on a Windows laptop with 8 GB of RAM and no dedicated GPU.**

Sub4 は、35B の MoE モデル [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) を、**RAM 8GB・内蔵 GPU だけの Windows PC** で動かす推論エンジンです。
24 GiB のモデルをメモリに載せきらず、必要なエキスパートだけを SSD から読みながら計算します。

| 実測（Core i5-1235U / 内蔵 GPU Iris Xe / RAM 8GB / NVMe SSD） | |
|---|---|
| メモリ使用量 | 最大 **4.2 GiB**（上限 4.5 GiB。うち GPU 用 1.7 GiB。内蔵 GPU なので同じ RAM の中にある） |
| 生成速度 | **約 4.2 tok/s**（6 問 × 64 トークンを 2 回、中央値。範囲は 2.4〜5.8） |
| 元の BF16 モデルとの差 | PPL **+1.3%**、次の単語の第 1 候補の一致率 **87.0%** |
| モデルファイル | 24.1 GiB（`.sub4` 形式、1 ファイル） |

- クライアントは単一の exe（C++20 / Vulkan 1.3 / AVX2）。実行に Python、CUDA、Vulkan SDK は不要
- ダウンロードから起動まで 1 コマンド（`sub4 run`）
- ブラウザーのチャット画面。速度、メモリ、キャッシュの当たり率、SSD の読み込み量をその場で表示
- OpenAI 互換 API（`tools` / `tool_choice` とストリーミングに対応）
- メモリの上限（VRAM 3.5 GiB / RAM 4.5 GiB）をプログラム自身が強制する

> **速度の数字は内蔵 GPU + RAM 8GB の PC 1 台のものです。** 専用 GPU での動作はまだ確認していません。

## 使い方

必要なもの: Windows 10/11 x64、AVX2 対応 CPU、Vulkan 1.3 対応 GPU（内蔵可）、NVMe SSD の空き 27 GiB 以上。

[Releases](https://github.com/ppkk12/sub4/releases) の `sub4-win-x64.zip` を展開し、そのフォルダで実行します。自分で[ビルド](#ビルド)しても同じです。

```powershell
.\sub4.exe run ppkk12/sub4
```

`model.sub4`（約 24 GiB）と `tokenizer.json` を Hugging Face から取得し、終わるとチャット画面 http://127.0.0.1:8080 を開きます。

- 途中で止めても、同じコマンドで続きから再開します。受け取った内容は SHA-256 で確かめます。
- 保存先は `sub4.exe` の隣の `models` です。`--dir D:\models` で変えられます。`--chat` を付けると、画面の代わりに端末で対話します。
- exe には署名がないので、初回に Windows の警告が出ることがあります。Releases に書いた SHA-256 と照らし合わせてください。
- **速くするコツ:** 起動前に他のアプリを閉じること。空きメモリがそのままキャッシュになります。
- **空きの少ないディスクに置くと、ファイルが細かく分かれて何倍も遅くなることがあります。** そのときは `sub4 run` が警告を出します。

取得したあとは、直接起動することもできます。

```powershell
.\sub4.exe serve models\model.sub4 --port 8080
```
```powershell
.\sub4.exe chat models\model.sub4
```

API の例:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType "application/json" -Body '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

`GET /v1/models` と `GET /status`（tok/s とメモリ使用量）もあります。待ち受けは 127.0.0.1 だけです。

### エージェントから使う

OpenAI 互換の接続先として、ベース URL に `http://127.0.0.1:8080/v1`、モデル名に `sub4`、API キーに適当な文字列を設定します。
`tools`、`tool_choice`（`auto` / `none` / `required` / 関数の指定）、`parallel_tool_calls` が使えます。

長い指示を送るエージェントでは、最初の応答まで時間がかかります。入力の処理は毎秒 5〜6 トークンほどなので、1 万トークンなら約 30 分です。
会話の続きは、増えた分だけを計算します。

## 他のプロジェクトとの比較

2026-12-17 時点で各プロジェクトが公表している値です。**品質の数字は測定に使った文章が違うので、列どうしで優劣は比べられません。**

| | **Sub4** | [Loyal 6GB](https://huggingface.co/LoyalAI/loyal-6gb) | [Strata](https://github.com/Niko1221/Strata) |
|---|---|---|---|
| モデル | Qwen4-35B-A3B（35B MoE） | Qwen3.8-27B（27B） | Qwen4-35B-A3B（35B MoE） |
| ねらう環境 | 内蔵 GPU + RAM 8GB の Windows | 重み全体が載る GPU / メモリ | VRAM 6 GiB 以上の GPU、または 16 GiB の Mac |
| ファイル | 25.9 GB | 6.16 GB | [11.5 / 22.6 / 28.1 GB](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) + 参照表 11.5 GB〜 |
| 必要な VRAM | 実測 1.7 GiB（上限 3.5 GiB） | 記載なし（重みだけで 6.16 GB） | 最低 6 GiB |
| 必要な RAM | 実測で最大 4.2 GiB（上の 1.7 GiB を含む。上限 4.5 GiB） | 記載なし | 記載なし（Mac は 16 GiB） |
| 元モデルとの差 | PPL +1.3%、KL 0.136、第 1 候補一致 87.0% | PPL・KL の記載なし（ベンチマークの得点を公表） | 第 1 候補一致 89.3 / 96.8 / 97.6%、KL 0.213 / 0.027 / 0.013 |
| 速度 | 約 4.2 tok/s（内蔵 GPU、RAM 8GB） | 記載なし | 113〜146 tok/s（RX 9070 XT 16GB）など |
| 量子化 | 4 / 3 / 2bit の混合 + Hadamard 回転 + GPTQ、一部 8bit | 3 値（TQ1_0）+ 回転 | エキスパートごとの混合（Compact は平均 2.13bit） |
| メモリに載らない分 | SSD から直接読む（Direct I/O + 頻度キャッシュ） | 対象外（全体を載せる） | VRAM のキャッシュと CPU で分担 |
| `tools`（関数呼び出し） | あり | あり | 記載あり（Claude Code などのツールとの接続） |
| チャット画面 | あり（ブラウザー） | あり（llama-server の画面） | あり（デスクトップアプリ） |
| 実行環境 | 単一 exe | パッチを当てた llama.cpp | 専用エンジン |

**選び方の目安:** VRAM が 6 GiB 以上あるなら、Strata のほうがずっと速い見込みです。Sub4 は、そのどちらも載らない PC のためのものです。

## ベンチマーク

### 速度とメモリ（llama.cpp との比較）

同じ PC で、同じ 6 問に温度 0 で 64 トークンずつ答えさせました。各 2 回で、値は 6 問の中央値です（`bench/compare_llamacpp.py speed`）。

| | 速度 | ワーキングセットの最大 |
|---|---|---|
| Sub4（既定の設定） | 4.0 / 4.3 tok/s | 2.3 / 4.1 GiB |
| llama.cpp b13435 + `UD-IQ2_XXS`（CPU。試した設定で最速） | 2.6 / 2.3 tok/s | 4.7〜4.8 GiB |

**約 1.7 倍です。** 2 つは別の日に測り、モデルの形式も大きさも違います。GGUF のファイルがディスク上でどれだけ断片化していたかは調べていません。
断片化は読み込みを遅くするので、条件をそろえると差は変わる可能性があります。

### 品質

較正に使っていない英語・日本語・コード 48 文章（各 1,024 トークン）を、元の BF16 モデルと同じ条件で採点しました。
PyTorch に同じ量子化済みの重みを入れて測った値です。短い事実質問は 48 問で、元のモデルは 48 問とも正解しました。

| | PPL の増加 | KL | 第 1 候補の一致率 | 事実質問 |
|---|---|---|---|---|
| Sub4（今のパック） | +1.3% | 0.136 | 87.0% | 46〜47 / 48（2 回測定） |
| 以前のパック（誤差補正なし） | +4.8% | 0.181 | 84.8% | 46 / 48 |

エンジン自身の出力を、同じモデルの GGUF と比べた値です（11 文章、各文章の後半）。文章が違うので、上の表とは比べられません。

| | KL | 第 1 候補の一致率 |
|---|---|---|
| Sub4（今のパック、24.1 GiB） | 0.153 | 86.2% |
| llama.cpp + `UD-IQ2_XXS`（21.8 GiB） | 0.259 | 82.3% |

### RAM を増やすとどうなるか（推定）

8GB の行以外は**推定**です。実際の生成で記録したエキスパートの使われ方 4,800 トークン分を、キャッシュの模擬実行にかけました。
速度は以前の版の採点モードで測った値が基準で、上の 6 問の測定とは条件が違います。模擬実行の SSD 読み込み量は、実測できた 500 / 900 / 1,300 MiB の 9 点と 4% 以内で一致しています。

| キャッシュ | 想定する PC | SSD 読み / トークン | 速度 |
|---|---|---|---|
| 128 MiB | 8GB、空きメモリがほぼない | 365 MiB | 約 3 tok/s（実測 2.7〜2.9） |
| 900 MiB | **8GB、他のアプリを閉じた状態** | 161 MiB（実測 146） | 約 4.5 tok/s（**実測 4.7〜4.8**） |
| 2.2 GiB | 今の版の上限（RAM 4.5 GiB 制限）。16GB / 32GB の PC でもここまで | 72 MiB | 約 5.5 tok/s |
| 7 GiB | 16GB、上限を外した場合 | 10 MiB | 約 6.6 tok/s |
| 10.6 GiB | 32GB、上限を外した場合（全エキスパートが載る） | ほぼ 0 | 約 6.8 tok/s |

- 前提は同じ CPU・内蔵 GPU・SSD です。1 トークンの時間 = SSD 以外 148 ms + SSD 読み 1 MiB あたり 0.45 ms、で計算しました。
  SSD 以外の時間は測定のたびに 141〜198 ms と動いたので、推定には 2 割ほどの幅があります。
- **RAM を増やすだけでは約 7 tok/s で頭打ちです。** そこから先は CPU と GPU の計算時間が決めます。
- 模擬実行は 400 トークンごとに話題が変わる、厳しめの条件です。

### エキスパートの枝刈り（オプション、既定はオフ）

以前のパック（誤差補正なし）で測った値です。6 文章 × 400 トークン、キャッシュ 900 MiB 固定。品質の差は「枝刈りなしの Sub4」との比較です（PPL の誤差は ±1 ポイント程度）。

| 設定 | 速度（中央値） | 速度の比 | SSD 読み | PPL | 第 1 候補の一致率 |
|---|---|---|---|---|---|
| なし（既定） | 4.68 tok/s | 1.00 | 146 MiB | — | — |
| `--cache-bias 0.08` | 4.83 | 1.04 | 128 MiB | +0.3% | 93.0% |
| `--top-p-expert 0.92` | 4.92 | 1.04 | 135 MiB | +1.4% | 93.2% |
| `--top-p-expert 0.92 --cache-bias 0.08` | 5.07 | 1.08 | 122 MiB | +1.3% | 92.7% |
| `--top-p-expert 0.88` | 5.17 | 1.10 | 118 MiB | +2.3% | 91.6% |
| `--top-p-expert 0.88 --cache-bias 0.08` | 5.25 | 1.11 | 114 MiB | +2.2% | 91.5% |

5 tok/s は超えますが 6 tok/s には届かず、どの設定でも第 1 候補の 7〜9% が変わります。
試すなら `--top-p-expert 0.92 --cache-bias 0.08` が無難です。`--cache-bias` は、その時のキャッシュの中身によって出力が変わります。

## しくみ

1. **重要度で決める混合ビット量子化:** 1,000 件のプロンプトで 10,240 個のエキスパートの重要度を測り、上位 10% を 4bit、中位 30% を 3bit、残りを約 2.2bit にします。重みには Hadamard 回転を掛け、さらに GPTQ で丸めの誤差を補正します。
2. **SSD からの直接読み:** OS のファイルキャッシュと `mmap` を使わず、自前の小さなキャッシュで管理します。8GB の PC でページングを起こさないためです。
3. **1 層先読み:** 次の層で確実に使うエキスパートだけを、計算の裏で先に読みます。
4. **CPU と GPU の分担:** Attention などは Vulkan、エキスパートは AVX2。専用 GPU では、よく使うエキスパートを VRAM に置く設計です（未検証）。
5. **Prompt Lookup:** 会話の中の繰り返しを推測し、まとめて検証します。出力は変わりません。

形式と実測の詳細は [CLAUDE.md](CLAUDE.md)（設計書）にあります。

## ビルド

Visual Studio 2022 Build Tools（「C++ によるデスクトップ開発」。CMake と Ninja を含む）、Git、PowerShell 7 が要ります。Vulkan のヘッダと glslang は自動で取得します。

```powershell
pwsh -File engine/build.ps1 -NoTest
```

`engine/build/sub4.exe` ができます（i5-1235U で約 2 分）。フォルダのパスが 80 文字を超えるときは `%TEMP%\sub4b-…` に作り、場所を最初に表示します。

テストも実行するには `-NoTest` を外します。Python 3.10 以上と numpy が要ります。PyTorch との照合まで行うには、先に `packer/setup_ref_env.ps1` を実行します。GPU や参照環境がないテストはスキップされます。

```powershell
python -m unittest discover -s packer/tests
```

## モデルを自分で作る（Modal）

[Modal](https://modal.com) のアカウントが要り、**利用料がかかります**（H200 を使う計測と誤差補正、16 コアの CPU で 15 分ほどの量子化）。元モデルは約 114 GB ですが、手元にはダウンロードしません。

```powershell
pip install modal numpy
modal setup
```

1. エキスパートの重要度を測る（H200）:
   ```powershell
   modal run packer/modal_calibrate.py --model-id Qwen/Qwen4-35B-A3B --n-prompts 1000 --out calib.npz
   ```
2. 量子化して `.sub4` を作る（CPU）:
   ```powershell
   modal run packer/modal_calibrate.py --skip-calibrate --out calib.npz --sub4-name model-v3.sub4 --pack-args="--jobs 16 --verbose"
   ```
3. GPTQ で丸めの誤差を補正し、同じ大きさのパックに書き直す（H200 で 1 時間以上）:
   ```powershell
   modal run packer/compare_quality.py --emit g_dense --out quality
   modal run packer/compare_quality.py::patch --emit g_dense --base model-v3.sub4 --out model-v2.sub4
   ```
4. 全チャンクの CRC と、元の重みとの誤差を確かめる:
   ```powershell
   modal run packer/modal_calibrate.py::verify --out-name model-v2.sub4
   ```
5. CRC を確かめながらダウンロードし、トークナイザを隣に置く:
   ```powershell
   mkdir models
   python packer/fetch_sub4.py models/model.sub4
   hf download Qwen/Qwen4-35B-A3B tokenizer-compat/tokenizer.json --local-dir hf
   copy hf\tokenizer-compat\tokenizer.json models\
   ```

品質の比較は `packer/compare_quality.py` で再現できます。

## 制限

- 動作を確認したのは Core i5-1235U / Iris Xe の PC 1 台だけです。**VRAM 4GB の専用 GPU を含め、専用 GPU では未確認です。**
- 量子化の劣化が残っています。日本語に余分な語が混じることがあり、事実の間違いもあります（例: 富士山の標高を 3,003 m と答えた）。
- 画像入力と `n > 1` には未対応です。同時に計算するのは 1 会話です。
- MTP による推測デコードは未実装です。
- RAM の上限は、8GB の PC で 4.5 GiB です。RAM が多い PC では自動で広げますが、16GB 以上の PC ではまだ確かめていません。

## ライセンス

Sub4 のコードは [Apache License 2.0](LICENSE) で公開しています。

配布する `model.sub4` と `tokenizer.json` は [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)（Apache-2.0）を変換したもので、元モデルのライセンスに従います。
