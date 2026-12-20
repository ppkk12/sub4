# Sub4 — 4GB VRAM / 8GB RAM の Windows PC で 35B MoE を動かす推論エンジン

Sub4 は、一般向け Windows PC（VRAM 4GB / RAM 8GB）1 台で、
Qwen4-35B-A3B（35B MoE + 20.5B N-gram PLE + 2B MTP、40 層、256 experts、active 8）を
実用的な速度で動かすための OSS 推論エンジン。
オフライン側（Python / Modal H200）でモデルを `.sub4` 形式に変換し、
クライアント側（C++20 / Vulkan 1.3 / AVX2 の単一 exe）で実行する。

> モデル構造の具体値（hidden 次元、expert の中間次元、PLE の次元とキー方式など）は
> **HF の `config.json` と safetensors のテンソル名から読む**。コードに決め打ちしない。
> テンソル名の対応は `packer/tensor_map.py` の正規表現で差し替えられるようにしてある。

---

## 1. ハードウェア制約（絶対厳守）

### 1.1 VRAM 上限: `<= 3,584 MiB`（3.5 GiB）

| 用途 | 予算 |
|---|---|
| Ping-Pong 2 層 Attention / Shared Expert バッファ | 約 300 MiB |
| Q4_0 KV キャッシュ (32K) + GDN State + MTP ドラフト層 (0.38 GB) | 約 500 MiB |
| ホット・エキスパート常駐キャッシュ（LFU + 固定ピン留め） | 約 2,300 MiB |
| Vulkan 計算スクラッチ領域 | 約 400 MiB |
| **合計** | **約 3,500 MiB（上限 3,584 MiB）** |

- Windows の Shared GPU Memory（WDDM のシステムメモリへのフォールバック）に勝手に逃がすことは禁止。
- 確保は `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` のヒープだけから行い、
  `VK_EXT_memory_budget` の `heapBudget` / `heapUsage` を確保の前後で監視して、
  Sub4 自身の確保合計が 3,584 MiB を超えたら **assert で止める**（`engine/src/vk/vk_context.*` の `VramBudget`）。
- 内蔵 GPU（Intel Iris Xe など）は DEVICE_LOCAL ヒープ自体がシステム RAM 上にある。
  この場合 VRAM 予算は RAM 予算と二重計上になるので、起動時に `VkPhysicalDeviceType` を見て警告を出す。
  OS の `heapBudget` はほかのアプリの都合で縮むので、内蔵 GPU で超えたときは 1 回だけ警告して続ける
  （逃げる先も同じシステム RAM のため）。単体 GPU では止める。3,584 MiB の上限はどちらでも止める。

### 1.2 システム RAM 上限（8GB-PC モード）: `<= 4,608 MiB`（4.5 GiB）

- 11.5GB の PLE テーブルとコールド・エキスパートに **OS の `mmap`（`CreateFileMapping` / `MapViewOfFile`）を使うことは禁止**。
  8GB 環境ではページキャッシュ（スタンバイリスト）が膨らんでシステム全体がスワップし始めるため。
- 代わりに Win32 Direct I/O（`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`）+ IOCP と、
  `VirtualAlloc` で取った 4KB アラインの**固定サイズの自前リングバッファ**で読む（`engine/src/io/direct_io.*`）。
- バッファ・オフセット・読み出し長はすべてセクタサイズ（最低 4096）の倍数にそろえる。
- RAM 上限はテストハーネスで Windows Job Object の `JOB_OBJECT_LIMIT_PROCESS_MEMORY` を掛けて検証する。

### 1.3 クライアント側ランタイム

- Python 不要の単一 Windows x64 ネイティブ実行ファイル。
- C++20 / MSVC / CMake（+ Ninja）/ Vulkan 1.3 / AVX2。
- Vulkan のヘッダとシェーダーコンパイラ（glslang）は CMake の FetchContent で GitHub（KhronosGroup）から取得する。
  Vulkan SDK のインストールは不要。ローダーは `vulkan-1.dll` を実行時に読み込む（`engine/src/vk/vk_loader.*`）。

---

## 2. ディレクトリ構成

```
LICENSE                   Apache License 2.0
bench/                    他のエンジンとの比較（compare_llamacpp.py: 速度・メモリ・PPL）
hub/                      Hugging Face 用のモデルカード（MODEL_CARD.md）とアップロード（upload.ps1）
README.md                 公開用の説明（比較表、ベンチマーク、ビルドと再現手順）
CLAUDE.md                 この設計書
packer/                   オフライン変換（Python、クライアントには同梱しない）
  sub4_format.py          .sub4 バイナリ形式の定義（ヘッダ・チャンク表・量子化型）
  quants.py               量子化の実装（Q4_0 / Q3_0 / IQ2_P / TQ1_8）と逆量子化
  safetensors_np.py       torch 不要の safetensors 読み込み（BF16 対応）
  tensor_map.py           HF テンソル名 → Sub4 の役割（expert / router / PLE / MTP ...）の対応
  calib_stats.py          キャリブレーション統計（頻度・imatrix・PLE キー頻度）の集計と保存
  modal_calibrate.py      Modal H200 上で BF16 モデルに約 1,000 プロンプトを通して統計を取る
  compare_quality.py      H200 上で元の BF16 と量子化の各案を同じ文章で採点する（パック不要）
  pack_sub4.py            統計に応じて Mixed-Bit 量子化し、単一の .sub4 に書き出す
  ref_logits.py           PyTorch（transformers）で参照ロジットを作る
  make_unicode_tables.py  文字分類表（unicode_tables.h）を HF tokenizers から作る
  make_tokenizer_refs.py  トークナイザとチャット形式の ctest 用参照 ID を作る
  make_engine_refs.py     ctest 用のモデル・パック・参照ロジット一式を作る
  setup_ref_env.ps1       参照用の隔離 venv（transformers 5.27.1）を作る
  fetch_sub4.py           Modal Volume から .sub4 を安全にダウンロードする（容量確保・CRC 検証）
  make_skeleton.py        索引と config だけから、中身がゼロの実寸 .sub4（スパースファイル）を作る
  make_tiny_model.py      テスト用の小さな合成 MoE モデル（safetensors）を作る
  gptq.py                 GPTQ（LDLQ）の誤差補正。形式ごとの尺度の決め方は compare_quality.py と同じ
  tests/                  packer の単体テスト（pytest 不要、python -m unittest）
engine/                   クライアント側（C++20 / Vulkan）
  CMakeLists.txt
  include/sub4/           公開ヘッダ（sub4_format.h は packer/sub4_format.py と同じ定義）
  src/io/                 Direct I/O・リングバッファ・PLE ルックアップ、Hugging Face からの取得（hub）
  src/vk/                 Vulkan ローダー・コンテキスト・VRAM 予算監視
  src/format/             .sub4 リーダー
  src/cpu/                AVX2 の GEMV（全量子化型）と GPU 用レイアウトへの変換
  src/model/              config の解釈、forward 本体（engine）、Hybrid Split-MoE（split_moe）、生成ループ（generate）、
                          Prompt Lookup、会話の続きだけを計算する ChatSession
  src/text/               トークナイザ（tokenizer.json を直接読む）、チャット形式、関数呼び出しの解析（tool_calls）
  src/server/             OpenAI 互換 HTTP サーバー（Winsock、127.0.0.1 のみ）
  web/index.html          チャット画面（1 ファイル。ビルド時に cmake/embed.cmake で exe に埋め込む）
  package.ps1             配布用の sub4-win-x64.zip を作る
  src/util/               JSON、スレッドプール
  shaders/                GLSL 計算シェーダー（ビルド時に SPIR-V へ変換して exe に埋め込む）
  tests/                  単体テストとベンチマーク
```

---

## 3. `.sub4` ファイル形式（v3。エンジンは v2 も読める）

正本は `packer/sub4_format.py` と `engine/include/sub4/sub4_format.h`。両方を必ず同時に変更する。
整数はすべてリトルエンディアン。すべてのチャンクの開始位置は 4096 バイト境界。

```
offset 0      FileHeader (4096 B 固定、末尾は 0 埋め)
offset 4096   ChunkTable: ChunkEntry (64 B) × chunk_count
              → 4096 境界まで 0 埋め
              Meta JSON (UTF-8): モデル config、テンソル一覧、PLE ホット索引の位置、量子化の割り当て
              → 4096 境界まで 0 埋め
              チャンク本体（各 4096 境界）…
```

- `FileHeader`: magic `"SUB4"`, version, alignment(4096), file_bytes, chunk_table の位置と件数,
  meta の位置と長さ, n_layers / n_experts / n_active / hidden / vocab / ple 関連の要約, header の CRC32。
- `ChunkEntry`: kind（DENSE / EXPERT / ROUTER / PLE_HOT / PLE_HOT_INDEX / PLE_COLD / MTP / NORM / EMBED ...）、
  qtype、flags（PIN_VRAM / PIN_RAM / DIRECT_IO / PRUNED / HADAMARD）、layer、expert、tensor_id、
  offset、bytes（4096 に切り上げた長さ）、raw_bytes、rows、cols、CRC32。
- PLE の配置:
  - `PLE_COLD`: 全キーの行をキー順に並べた本体。Direct I/O で行ごとに読む（行は 4096 境界に揃えず詰めて置き、
    読み出し時に行を含むセクタ範囲を読む）。
  - `PLE_HOT`: キャリブレーションで頻出した上位キー（既定 500 MB 分）の行のコピー。エキスパートのキャッシュを圧迫しないときだけ
    RAM に置く（`EngineOptions::ple_hot`。8GB 機では置かず、`PLE_COLD` から読む）。
  - `PLE_HOT_INDEX`: ホット行のキー（昇順の uint32 配列）。二分探索でスロット番号を引く。

### 量子化型（`qtype`）

| 名前 | bpw | ブロック | 用途 |
|---|---|---|---|
| F32 / F16 / BF16 | 32 / 16 / 16 | — | ノルム・ルーター・小さいテンソル |
| U32 / I64 | 32 / 64 | — | 生の整数配列（U32 は PLE ホット索引、I64 は PLE のハッシュ係数など。量子化しない）。I64 は v2 で追加 |
| Q8_0 | 8.5 | 32 値: fp16 scale + 符号付き 32 B | hyper-connection、Attention、shared expert、PLE の射影。v3 で追加 |
| Q4_0 | 4.5 | 32 値: fp16 scale + 16 B（ggml 互換） | ホット・重要層のエキスパート（上位 10%）、MTP、Attention |
| Q3_0 | 3.5 | 32 値: fp16 scale + 12 B（3bit 符号付き） | 中位 30% のエキスパート |
| IQ2_P | 2.19 | 256 値: 2bit コード 64 B + 4bit サブスケール ×8 + fp16 scale、テンソルごとに 4 値パレット | 中位/低頻度の代替、GPU 融合 GEMV の対象 |
| TQ1_8 | 1.81 | 256 値: 3 値（-1/0/+1）を 1 バイトに 5 個詰めて 52 B + サブスケール + fp16 scale | v2 の低頻度 60% のエキスパート（v3 の既定では使わない） |

IQ2_P は GPU で読みやすいよう、チャンク内を SoA（構造体の配列でなく配列の構造体）で置く:
`[palette: f32×4][codes: u32 × rows×cols/16][subscales: u32 × blocks][d: f16 × blocks（u32 境界まで 0 埋め）]`。
1 行の値の数（cols）は 256 の倍数でなければならない（そうでなければ Q4_0 に落とす）。
パレットは「最大絶対値 / 127」の整数倍にそろえて書く（CPU の整数カーネルが誤差なしで使えるように）。

`HADAMARD` フラグ（v3、エキスパートのみ）: 重み W の代わりに W·H（H は正規直交の Walsh-Hadamard 行列）を量子化して置く。
エンジンは入力 x に H を掛けてから積を取る（CPU は `cpu::hadamard`、GPU は `fwd/hadamard.comp`）。幅は 2 のべき乗に限る。

---

## 4. コア最適化（Phase 1〜3 で段階的に実装）

1. **Modal H200 オフライン重要度計測 + Mixed-Bit パッカー（`packer/`）**
   - `modal_calibrate.py`: H200 上で BF16 モデルに約 1,000 件のキャリブレーションプロンプト（Code + EN + JA）を通し、
     10,240 エキスパート（40 層 × 256）の活性化頻度・ゲート重みの合計・重要度（入力二乗和 = imatrix）と、
     上位 5% の頻出 PLE キーを計測する。
   - `pack_sub4.py`: 重要度で段階量子化（上位 10% → Q4_0、中位 30% → Q3_0、低頻度 60% → IQ2_P。`--mid-qtype` / `--cold-qtype` で変更可）。
     PLE を「RAM ピン留め用ホット 500MB」と「4KB アラインの Direct I/O 用コールド領域」に分ける。
     `--prune-dead-experts` で一度も選ばれなかったエキスパートを PRUNED として本体を書かない。
2. **2 層 Ping-Pong 非同期パイプライン**: 40 層の共通部（Attention / GDN / Shared Expert）は VRAM に常駐させず、
   「計算中の Layer N」と「先読み中の Layer N+1」の 2 スロットだけを持つ。Transfer Queue（`VK_QUEUE_TRANSFER_BIT` 専用キュー）と
   Compute Queue をタイムラインセマフォでつなぎ、転送と計算を重ねる。
3. **1 層先読みルーター + Hybrid GPU/CPU Split-MoE**:
   - Layer N-1 の隠れ状態で Layer N のルーターを投機実行し、必要になりそうなエキスパートを先に DMA する。
   - 累積確率しきい値（例 0.85）で Top-K を動的に枝刈りし、VRAM にあるエキスパートを少し優遇するバイアスを掛ける。
   - VRAM にあるエキスパートは GPU、ないものは PCIe 転送せず RAM 上で CPU の AVX2 スレッドが並列計算し、
     数 KB の出力ベクトルだけを GPU に返して合流する。
4. **Vulkan Subgroup 融合 2bit GEMV（`engine/shaders/fused_iq2_gemv.comp`）**: IQ2_P の 2bit コードをレジスタ上で展開した直後に
   積和し、`subgroupAdd` で 1 パスで行の内積を完結させる。1 subgroup = 1 行。サブグループサイズ（8/16/32/64）には依存しない。
5. **MTP (0.38GB) + Prompt Lookup のツリー型投機的デコード**: 4〜6 トークン先をツリーで推測し、
   1 回のエキスパート読み込みでまとめて検証して、メモリ帯域のコストを分け合う。

---

## 5. ロードマップ

### Phase 1（基盤と単体検証）— 実装済み
- [x] この設計書
- [x] `.sub4` 形式の定義（Python / C++ 両方）と量子化 4 種
- [x] `packer/modal_calibrate.py`、`packer/pack_sub4.py`（合成モデルでの往復テスト付き）
- [x] `engine/` の CMake 雛形（Vulkan-Headers / glslang を FetchContent）
- [x] `direct_io`: `FILE_FLAG_NO_BUFFERING` + IOCP の非同期ランダムリードによる PLE ルックアップのベンチと、
      Job Object（`JOB_OBJECT_LIMIT_PROCESS_MEMORY`）で RAM 上限を検証するハーネス
- [x] `fused_iq2_gemv.comp` とテストランナー: FP32 リファレンスとの `max_abs_err` 比較、実測 GB/s、VRAM 予算の監視
- [x] `.sub4` の C++ リーダーと、Python が書いたファイルを C++ で読む往復テスト

#### Phase 1 の実測（2026-12-15）
以下「測定 PC」は、Core i5-1235U / Intel Iris Xe（内蔵 GPU）/ RAM 8GB / 256GB NVMe SSD のノート PC 1 台を指す。

- Direct I/O PLE ルックアップ（1 GiB の表、行 5,760 B、qd 64、32 行ずつ）:
  全部コールド 13,400 行/s（p50 1.1 ms, p99 2.5 ms）、Zipf + ホット 5% を RAM に置くと 98,000 行/s（RAM ヒット 86%）。
  プロセスのピーク commit 60 MiB（上限 4,608 MiB を Job Object で強制）。I/O リング本体は 0.75 MiB。
- `fused_iq2_gemv`: 16384×8192 で 4.1 ms（8.9 GB/s、2.19 bpw）、同じ形の FP32 GEMV（53 GB/s）より 2.44 倍速い。
  誤差は FP64 リファレンスに対して max_abs_err 5e-7 程度（subgroup 8/16/32 すべて）。
  **まだメモリ帯域律速ではない**（演算・ロード命令律速）。Phase 2 で詰める。
- iGPU では DEVICE_LOCAL ヒープ = システム RAM。VRAM 予算と RAM 予算の両方に計上されることに注意。

#### 実モデルの構造（2026-12-15 に HF `Qwen/Qwen4-35B-A3B` の config とテンソル名で確認）
- `Qwen4MoeForConditionalGeneration`（ビジョン塔 27 ブロック付き）。transformers 5.27.1 以上で標準実装あり（remote code 不要）。
  BF16 合計 113.6 GB / 33 シャード。tokenizer はルートが tiktoken の remote code なので `tokenizer-compat/` の tokenizer.json を使う。
- テキスト部: hidden 2048、40 層 = linear_attention（GDN）30 + full_attention 10（4 層ごと、QSA indexer 付きスパース注意）。
  GQA 16 / KV 2 ヘッド、head_dim 256。hyper-connection（`hc_count` 4 本の残差ストリーム）を各層の attn / mlp に持つ。
- MoE: 256 experts、active 8、expert 中間 512、shared expert 1 個（中間 512、sigmoid ゲート）。
  expert は層ごとに 3 次元の融合テンソル `mlp.experts.gate_up_proj` / `mlp.experts.down_proj`（`.weight` 接尾辞なし）。
- PLE: **層 1 の 1 か所だけ**（`layers.1.ple`）。2〜3-gram をハッシュした 16 ヘッド × 約 1,000 万行 = 160,003,584 行 × 128 次元
  （BF16 で 1 行 256 B、表全体 41 GB）。ディスク上は `ngram_embedding.shard_0..127.weight` の 128 分割。
  キー = ハッシュ後の行番号で、1 トークンにつき 16 キーを引く。
- MTP: 1 層（full attention + MoE）、`mtp.*`。
- packer はこの構造に対応済み（2026-12-15）: `model.language_model.` 接頭辞、全層の融合 expert（gate_up の前半が gate）、
  層番号のないノルム・hyper-connection にも `layers.N.` から層を付ける、N 次元テンソルは `rows = prod(shape[:-1])`、
  `cols = shape[-1]` の行列の積み重ねとして保存、PLE の `shard_K` は行方向に連結して 1 枚の表にする、
  整数テンソルは I64 でそのまま保存、ビジョン塔（`model.visual.*`）は SKIP（meta の `skipped` に名前だけ残す）。
  `make_tiny_model.py --layout qwen4` が同じ構造の小さなモデルを作り、`TestPackQwen4Layout` で確かめている。

#### キャリブレーション実測（2026-12-15, Modal H200, `packer/modal_calibrate.py`）
- 1,000 プロンプト（コード 40%: codeparrot/github-code-clean、英 30% / 日 30%: Wikipedia）、最大 2,048 トークン、計 748,890 トークン。
  ロード 52 秒（Volume キャッシュ後）+ 計測 約 2 分。統計ファイル `calib.npz` 86 MiB。
- 一度も選ばれなかったエキスパートは 3 / 10,240 だけ（L10 E8, L11 E193, L21 E164）。100 回未満も 37 個。
  → `--prune-dead-experts` で削れる量はほぼない。
- ルーティングは平たい: 上位 10% のエキスパートで全ルーティングの 35%、上位 40% で 74%。層ごとの正規化エントロピー 0.89〜0.95。
  2,300 MiB のホットキャッシュ（Q4_0 で約 1,300 個 = 13%）の当たり率は、静的な割り当てだと 40% 前後の見込み。
  CPU 側の Split-MoE と先読みの重要度が設計時の想定より高い。
- 重要度（ゲート重み × 層の寄与）の上位 10% と頻度の上位 10% の重なりは 65%。
- PLE: 1,198 万回の参照で 595 万個の異なる行。上位 10 万行で 29%、100 万行で 55%、400 万行で 84% をカバー。
  500 MB のホット枠（Q4_0 で約 700 万行）は計測データ上は 100% になるが、**これは同じデータでの数字**で、
  未知の文章での当たり率は別データで測り直す必要がある。

#### 実モデルのパック（2026-12-15, Modal CPU 16 コア, `modal_calibrate.py --skip-calibrate`）
- `/vol/out/model.sub4`（Volume `sub4-store`）: **22.86 GiB / 31,648 チャンク**、所要 15 分（量子化 13 分 + Volume へのコピー 70 秒）。
  既定の設定（上位 10% Q4_0 / 中位 30% Q3_0 / 下位 60% TQ1_8、dense と PLE は Q4_0、刈り込みなし）。
- 内訳: expert 9.7 GiB（Q4_0 1,728 MiB = 1,024 個をすべて PIN_VRAM、Q3_0 4,032 MiB、TQ1_8 4,176 MiB）、
  PLE コールド 10.7 GiB（1.6 億行 × 72 B）+ ホット 408 MiB（595 万行）+ 索引 23 MiB、
  Attention / GDN / hyper-connection 0.9 GiB、embed と lm_head 各 273 MiB、MTP 461 MiB、ルーター 80 MiB（F32）。
- `modal run packer/modal_calibrate.py::verify` の結果: 全チャンクの CRC 一致、I64 の 3 テンソルが完全一致、
  PLE のシャード境界の行とホット行のコピーが正しい。BF16 元データとの相対 RMSE は
  Q4_0 0.09 / Q3_0 0.18 / **TQ1_8 0.43〜0.45**（下位 60% の expert）、PLE 0.08、dense 0.09〜0.10。
  モデル全体の精度（ロジット比較）はまだ測っていない（Phase 2 の項目）。TQ1_8 の誤差が大きいので、
  精度が足りなければ下位を IQ2_P にする（`--cold-qtype iq2_p`）比較が最初の候補。

### Phase 2（1 トークンを通す）— 実ファイルで動作済み、速度はディスク律速
- [x] Q4_0 / Q3_0 / IQ2_P / TQ1_8 / F32 の GPU GEMV（`shaders/fwd/gemm.comp`）と AVX2 GEMV（`src/cpu/`）。
      TQ1_8 は GPU に載せるとき、損失なしで IQ2_P の形に詰め直す
- [x] GDN、QSA スパース注意、Q4_0 KV キャッシュ、hyper-connection、PLE（ホット RAM / コールド Direct I/O）、CPU の lm_head
- [x] 2 層 Ping-Pong（`vk/vram_pool.*` の `PingPong`。タイムラインセマフォ、専用転送キューがあれば使う）と VRAM 予算の assert
- [x] Hybrid Split-MoE（`model/split_moe.*`）: 固定ピン + LFU は GPU、ミスは CPU。RAM 側も固定スロットの LFU（`io/expert_cache.*`）
- [x] 1 層先読みルーター（N-1 の隠れ状態で N のルーターを投機実行して先に読む）
- [x] PyTorch とのロジット照合とマルチターン生成（ctest）
- [x] 実ファイル `model.sub4` での実行（下記「実ファイルでの実測」）
- [x] GPU forward の高速化（下記「GPU forward の高速化」）: 実寸の骨組みで GPU 時間 763 → 64 ms / トークン
- [x] CPU エキスパートの高速化（下記「CPU エキスパートの高速化」）: MoE 約 59 → 44 ms / トークン
- [ ] `fused_iq2_gemv` の高速化: 1 レーンが 256 値ブロック単位で uvec4 読み込み、パレット展開のビットプレーン化、
      subgroup サイズ別の自動選択。目標は帯域律速（iGPU で 40 GB/s 以上）
- [ ] Direct I/O: 隣接キーの読み出しをまとめる、PLE の `fetch` を非同期にする
- [ ] 単体 GPU（専用 VRAM、専用転送キューあり）での動作確認。Vulkan validation layer での同期の確認

#### Phase 2 の検証結果（2026-12-15, 測定 PC）
- 比較対象は transformers 5.27.1 の `Qwen4MoeForCausalLM`（FP32、CPU）。モデルは乱数の重みの合成モデル。
  量子化パックの参照は「同じ逆量子化済みの重み」を PyTorch に入れたもの。つまり量子化による品質低下は測っていない。
- 全位置のロジットの max_abs_err（標準偏差は約 1.9）: F32 パック対元のチェックポイント 1.5e-5、既定パック 8.3e-6、IQ2_P 1.1e-5、
  実モデルと同じテンソル幅（3 層）8.0e-6、2,222 トークンの会話 1.8e-5。貪欲生成のトークンはすべて一致。
- Q4_0 KV では、丸めの境界から 1.2e-6 の位置にあった key 1 個が 1 段ずれ、実寸幅のモデルで max_abs_err 1.5e-3 になる
  （その 1 個をそろえると 2.9e-5 に下がることを確認）。このため Q4_0 KV のテストの許容値は 5e-3、FP32 KV は 1e-4。
- 参照側の topk は同点の順序が未定義なので、`ref_logits.py` は「番号の小さい方を優先」に固定している（エンジンと同じ）。
- 実寸の骨組み（`make_skeleton.py`、重みはゼロ、40 層 / 31,648 チャンク / 32K コンテキスト）を既定値で実行:
  VRAM 2,422 MiB、プロセス commit 4,375 MiB、高速化前は 1.33 tok/s（GPU 待ち 639 ms、MoE 91 ms、lm_head 14 ms）。
  重みがゼロなのでルーティングの当たり率は実モデルと無関係。tok/s も実測の代わりにはならない。
- 内蔵 GPU では VRAM も RAM 予算を消費するので、エキスパート用の VRAM と RAM キャッシュを残り枠に合わせて自動で縮める
  （上の実行では VRAM 1,056 MiB + RAM 約 1,060 MiB）。単体 GPU では 2,300 MiB のまま。

#### GPU forward の高速化（2026-12-15, Iris Xe, 実寸の骨組み）
`sub4 gen ... --profile` でカーネルごとの GPU 時間が出る（操作ごとにバリアを挟むので、通常実行より少し遅い）。
| 状態 | GPU 時間 / トークン | 生成速度 |
|---|---|---|
| 変更前 | 763 ms（約 93% が `gemm`） | 1.33 tok/s |
| 変更後、短い文脈 | 64 ms | 約 7 tok/s |
| 変更後、2,300 トークン時点 | 78 ms（`attn` 23 ms が最大） | 6.2 tok/s |

効いた順に:
1. **共有メモリ（shared）に x を写さない。** 最大の 32 KB を確保していたため、同時に走れるワークグループ数が絞られていた。
   SSBO から直接読むと `8192x2048` の Q4_0 が 4.49 → 0.26 ms（約 36 GB/s）。
2. **1 レーンが抱える値を減らす。** 32 値単位（vec4×8）だと subgroup 32 でレジスタがあふれる。今は 4〜16 値単位。
   `gdn` も状態 1 列（128 値）をレジスタに持たず、走査を融合してメモリ上で更新する。
3. **ワークグループ数の上限（64）を外す。** 1 ワークグループが 1 回で済む行数だけを持つ。
4. **行が少ない行列（1,024 行以下）は、ワークグループ全体で列を分担する**（`gemm.comp` の team mode）。
5. **内蔵 GPU では Ping-Pong のコピーをやめ、ステージング領域を直接読む**（約 40 ms 分）。単体 GPU では従来の 2 スロット。
   `--ping-pong` で強制でき、`logits_*` は Ping-Pong、`logits_direct_weights` は直接読みを検証する。

新しいカーネルを書くときも、大きな `shared` 配列と、レーンごとの大きなローカル配列は避けること。

#### CPU エキスパートの高速化（2026-12-15, i5-1235U = P コア 2 + E コア 8, 実寸の骨組み）
同じバイナリで `--cpu-float`（旧カーネル）と既定（int16）を、12 秒の休みを挟んで交互に 4 回ずつ測った中央値:
| | MoE | lm_head | 生成速度 |
|---|---|---|---|
| float カーネル | 59 ms（54〜65） | 16 ms | 6.3 tok/s |
| int16 カーネル | 44 ms（42〜49） | 11 ms | 7.5 tok/s（6.8〜8.9） |

- `cpu::gemv16`: x を 256 値ごとのスケールで int16 に丸め、Q4_0 / Q3_0 / TQ1_8 のコードと `vpmaddwd` で直接掛ける。
  1 スレッドで 1.8〜2.1 倍。TQ1_8 は 3 進の桁を 16bit の乗算 2 回で取り出す（表引きなし）。lm_head にも使う。
- ルーターは、全値が BF16 で表せるときだけ RAM 上で BF16 に詰める（損失なし）。今の層と次の層の分を 1 回の並列処理で計算する。
- gate/up → 活性化 → down は `ThreadPool::parallel_phases` で、起動と終了待ちを 1 回にまとめた。
- **積和はほぼ天井。** RAM 上の重みを層単位で回すと全スレッドで約 40 GMAC/s（`test_kernels KERNELS.bin --cold`）で、
  この骨組みの計算量なら約 24 ms が下限。実測は 28〜31 ms。
- **精度:** ロジットの最大誤差は 1e-5 台から 3e-4 台に増える（Q4_0 KV の 1.5e-3 より小さい）。
  ただし丸めで僅差の選択が入れ替わると、その位置だけ大きく動く。2,222 トークンの会話では 1 か所
  （スパース注意のグループ選択、点差 8.3e-6、中央値は 0.044）が逆転し、最大誤差が 0.33 になった。参照側でその 1 か所を
  入れ替えると全位置で 4.0e-4 以内に収まるので、原因はこれだけ。生成トークンは変わらなかった。
  厳密な照合（1e-4）は `--cpu-float` で行い、本番設定は `logits_*_int16` と `logits_*_kvq4` で確かめる。
- 待機スレッドの空回りを長くすると、CPU と GPU が電力枠を取り合って逆に遅くなる。速度の比較は休みを挟んで交互に測ること。

#### 実ファイルでの実測（2026-12-15, 測定 PC。他のアプリを開いたまま）
- **出力は正しい。** 英語・Python・日本語の続き書きとチャット形式の 4 件で、貪欲生成 40 トークンが意味の通る文になった
  （「日本で一番高い山は」→「富士山」など）。PyTorch の実モデルとのロジット比較と、量子化による品質低下の測定はまだ。
- **速度は 0.6〜0.8 tok/s**（上の 4 件）。無作為なトークン ID の測定では 1.1〜2.2 tok/s。骨組みの 7.5 tok/s は
  ディスク読みがほぼゼロの数字なので、実速度の目安にはならない。
- 律速はエキスパートの SSD 読み: 1 トークンあたり 150〜300 回、175〜350 MiB。測定 PC の SSD（空き容量がほぼない状態）は
  エキスパート大の読みで約 500〜660 MiB/s。Split-MoE の計算、GPU、lm_head は合わせて 200 ms 以下。
- **物理メモリが足りないと、キャッシュを増やすほど遅くなる。** 以前の既定（VRAM 1,114 + RAM 1,162 MiB、空き物理メモリを見ない）は
  0.26〜0.5 tok/s。Windows のページングが SSD を埋め、エキスパート 1 回の読みが 3 ms から 50〜90 ms に延びていた
  （別プロセスからの読みも同じだけ遅くなることで確認）。今は起動時の空き物理メモリから `EngineOptions::free_ram`
  （当時の既定 1,024 MiB、今は 512。`--free-ram-mib`）を残す大きさに自動で縮める。1,536 / 1,024 / 0 の差は測定のばらつき以下。
- 原因ではなかったもの: ファイルの断片化（エキスパートは中央値 1 断片）、SSD の省電力、CPU 負荷、先読みの有無、
  重みの `VirtualLock`（ページフォールトは 1/15 に減ったが速度は同じ）。
- 他のプロセスのメモリを定期的に解放する常駐ツール（メモリ最適化ソフト）は、エンジンの重みも追い出して測定のばらつきの一因になる。
  測定のときは止めておくこと。

#### SSD 読みの削減（2026-12-15, 測定 PC、実ファイル）
キャリブレーションに使っていない文章（英・日・コード、入力 48 + 生成 32 トークン）を、新旧交互に 2 周（各 6 回）測った結果:
| | 生成速度（中央値） | 範囲 | SSD 読み / トークン |
|---|---|---|---|
| 変更前 | 2.7 tok/s | 2.0〜3.0 | 156 MiB |
| 変更後 | 3.8 tok/s | 3.3〜4.4 | 78 MiB |

空きメモリが少ないときの差はもっと大きい（同じ英語の文で 0.82 → 3.19 tok/s、各 1 回）。絶対値は空きメモリ次第で数倍動くので、
比較は必ず新旧を交互に測ること。ピークは VRAM 1,294 MiB、commit 3,272 MiB。
方式は `--trace` で記録した 2,400 トークン分のルーティングを使い、机上で比べて選んだ（数字は 650 MiB のキャッシュでの読み / トークン）:
- **RAM はまずエキスパートに使う。** PLE のホット表と索引（431 MiB）をやめて Direct I/O で引く（1 トークン 16 行、3〜5 ms）。
  内蔵 GPU では VRAM 側の固定ピンもやめ、全部を入れ替わる RAM キャッシュにする。単体 GPU は従来どおり 2,300 MiB。
- **可変サイズのキャッシュ**（`io/expert_cache.*`）: 以前は全枠が最大の Q4_0（1.69 MiB）で、0.68 MiB の TQ1_8 では 6 割が無駄だった。
  小さな単位に区切り、合計スコアが最小の連続区間を追い出す。192 → 173 MiB。
- **頻度は 8 トークンで半減**（以前は 512）: 173 → 157 MiB。LRU 169、キャリブレーションの頻度を使う固定配置 175 は、どちらも劣る。
- **先読みは確信のあるものだけ**（9 位とのロジット差 0.5 超）: 的中率 61% → 93%。全部を先読みすると総量は逆に増える。
- 未来を知る理論上の最適でも 95 MiB。ここから大きく減らすには、メモリを増やすか、出力が変わる手段（Top-K の枝刈りなど）が要る。
- SSD は 1 MiB 単位・4 並列で約 720 MiB/s が上限。細かく分けて並列にすると遅くなる。
- `--free-ram-mib 512` は読みが 52 MiB に減るが、ページングが再発して速度は同じで最低値が悪化（2.6 tok/s）。当時の既定は 1,024（適応制御が入った今は 512）。

**再現性:** CPU エキスパートの出力は、読み込めた順でなくルーティング順に足す。以前はディスクの速さで和の最下位ビットが変わり、
int16 の丸めがそれを約 6e-4 のロジット差に増幅して、生成トークンまで変わることがあった。今は内蔵 GPU の既定構成なら
キャッシュの大きさや先読みを変えてもビット単位で同じ（`moe_repro_*`）。単体 GPU では GPU と CPU の分担が時間で変わるので保証しない。

#### 投機的デコード（2026-12-16, 測定 PC、実ファイル）
Prompt Lookup（`model/prompt_lookup.h`）: 直前 6 トークンが会話の中に前にもあれば、その続きを最大 3 トークン推測し、1 ステップで検証する。
- **1 ステップのトークンを 1 つ増やすと約 0.5 ステップ分の時間がかかる**（T=2 で 1.5 倍、T=4 で 2.7 倍）。エキスパート計算、SSD 読み、
  lm_head がトークン数に比例するため。普通の GPU 推論と違って、外れた推測は高くつく。だから一致は長く、推測は短くしている。
- 実測（200 トークン、新旧交互に 3 周、中央値の比）: 写しの多い文章 1.05 / 1.23 倍、普通の会話 0.97 / 0.95 倍（推測はほぼ出ず、差はばらつきの範囲）。
- **出力は通常の生成と同じ**（実ファイル 24 回、ctest でも全モデル）。外れた分は `Engine::rewind` で戻す。GDN の状態は保存した更新量から
  `gdn_replay.comp` で作り直し、1 トークンずつ計算した場合とビット単位で一致する。サンプリングでも乱数の順序を保つので同じ。
- ツリー型は見送り: 同時に検証するトークンが増えるほど不利なため。MTP は未実装（transformers の `MtpLayerHC` が参照になる）。
  1 トークンの推測が得になるには、MTP 自体の計算時間を除いても的中率が約 5 割を超える必要がある。

#### 動的 Top-K とキャッシュ優遇バイアス（2026-12-16, 測定 PC、実ファイル）
`--top-p-expert P`（`--min-experts`、既定 4）と `--cache-bias B`。**どちらも既定はオフ**（出力が変わるため）。
較正に使っていない英・日・コード計 6 文章 × 300 トークンを、同じトークン列・同じキャッシュ（900 MiB）・1 トークンずつで比べた（`sub4 score --batch 1`）:
| 設定 | 速度（組ごとの比の中央値） | SSD 読み / トークン | PPL | KL | 先頭一致 |
|---|---|---|---|---|---|
| 既定（Top-8） | 1.00（5.06 tok/s） | 133 MiB | — | — | — |
| top-p 0.88 | 1.11 | 106 MiB | +0.8% | 0.058 | 91.3% |
| top-p 0.8 | 1.21 | 88 MiB | +3.5% | 0.103 | 88.6% |
| top-p 0.7 | 1.32 | 69 MiB | +4.7% | 0.167 | 85.6% |
| bias 0.1 | 1.09 | 110 MiB | +0.6% | 0.043 | 92.3% |
| top-p 0.8 + bias 0.1 | 1.21 | 84 MiB | +3.5% | 0.103 | 88.5% |

- しきい値は上位 8 個の中での累積。256 個全体の softmax は平たすぎて 0.88 に届かない。
- **残した重みを再正規化してはいけない。** 0.88 で PPL の悪化が +0.8% から +5.7% に増える（同じ 6 文章 × 400 トークン）。
- 8 位と 9 位のロジット差は中央値 0.027。バイアス 0.015 で入れ替わるのは約 1%、SSD 読みの削減は机上で 4〜6%。
  バイアスを使うと、結果がキャッシュの状態（= ディスクの速さ）に左右される。
- **PPL の差が小さくても文章は崩れうる。** チャット 4 問（各 1 回、temperature 0）で、0.88 はフィボナッチ関数の範囲を 1 つ間違え、
  0.8 は「84÷12 = 7 あまり 4」、0.7 は計算が破綻した。
- **枝刈りなしでも崩れがある**: 日本語に「葉绿色的な part」が混じり、2 トークンで書く「 ÷」の 2 つ目を出さない。
  原因は量子化（下記「元モデルとの品質比較」）。なお量子化だけでも 1 問ずつの答えは揺れ、枝刈りなしの PyTorch でも
  フィボナッチの範囲を間違えた例がある。上の 0.88 の間違いを枝刈りのせいとは断定できない。

#### 元モデルとの品質比較（2026-12-16, Modal H200, `packer/compare_quality.py`）
較正に使っていない英・日・コード 48 文章 × 1,024 トークンを、元の BF16 と、量子化して戻した重みで採点した。ΔNLL は元モデルとの差。
同じ BF16 でもバッチの大きさを変えるだけで KL 0.016 出るので、それが測定の下限。

| 構成（dense = エキスパート以外） | ΔNLL | PPL | KL | 先頭一致 |
|---|---|---|---|---|
| **今のパック** | +0.160 | +17% | 0.340 | 79.4% |
| エキスパートだけ量子化 | +0.084 | +8.7% | 0.233 | 83.8% |
| うち下位 60% の TQ1_8 だけ | +0.063 | +6.5% | 0.184 | 85.9% |
| うち中位 Q3_0 だけ / 上位 Q4_0 だけ | +0.013 / +0.005 | | 0.071 / 0.036 | |
| dense と PLE だけ Q4_0 | +0.069 | +7.2% | 0.147 | 85.7% |
| 下位を IQ2_P に（ほかは今のまま） | +0.117 | +12% | 0.276 | 81.1% |
| 全エキスパート Q4_0（dense も Q4_0） | +0.077 | +8.0% | 0.176 | 84.5% |
| dense 8bit、エキスパートは今のまま | +0.086 | +9.0% | 0.237 | 83.6% |
| **dense 8bit + 下位 IQ2_P + Hadamard 回転** | +0.031 | +3.1% | 0.153 | 86.7% |
| dense 8bit + 下位 Q3_0 | +0.021 | +2.1% | 0.102 | 88.8% |

- **エンジンの計算は正しい。** 手元の 12 文章（4,788 トークン）で、元モデルとの差はエンジン +0.145、同じ重みの PyTorch +0.152。
  両者の間の KL は 0.031（先頭一致 93%）で、下限の 2 倍ほど。
- **「÷」の 2 つ目のトークンが抜けるのは TQ1_8 が主因。** 下位だけ TQ1_8 にすると NLL が 0.001 → 0.27。IQ2_P なら 0.01 以下。
- **dense の Q4_0 も同じくらい悪い。** 1 種類だけ Q4_0 にしたときの ΔNLL: hyper-connection 0.023、GDN 0.018、Attention 0.012、
  lm_head 0.010、shared expert 0.007、PLE の表 0.004、embed 0.001。重みの量に対する害は hyper-connection が最大（0.34 G 個）、
  GDN は 1.01 G 個で最も場所を取る。
- 形式を変えずに量子化の探索だけを良くする（スケール探索 + imatrix）と +0.160 → +0.132。入力側の Hadamard 回転を下位に足すと +0.117。
  dense の Q4_0 も探索 + 回転で +0.069 → +0.043。回転にはエンジン側の FWHT が要る。
- IQ2_P は TQ1_8 より 1 回のルーティングあたり 3% 大きいだけ（1.256 → 1.295 MiB）。下位 Q3_0 は 14% 増。
- dense を全部 8bit にすると約 1.5 GiB 増え、その分エキスパートのキャッシュが減って遅くなる。速度への影響は未測定。

#### CPU エキスパートと SSD 読みの重ね合わせ（2026-12-16）
- 積和（gate+up、down）は 1 トークン 25〜29 ms で、天井の約 23 ms にほぼ届いている。**AVX-VNNI + int8 も試したが、全スレッドでは
  int16 と同じ速さだった**（Q4_0 約 50、Q3_0 約 47、TQ1_8 約 41 GMAC/s）ので入れていない。
- 残りの 17〜20 ms は読み出しの依頼と待ち合わせ。今は RAM にある分をすぐ計算し始め、その裏で 1 スレッドが読み出しを依頼し、届いた順に計算する。
  依頼は今の層の不足分が先、次の層の先読みが後（以前は逆）。キャッシュを固定した 6 組で中央値 1.06 倍（0.98〜1.10）、出力は同一。
- **速度の比較では必ず `--ram-experts-mib 900 --free-ram-mib 400` のようにキャッシュを固定すること。** 自動だと、その時の空きメモリで
  154〜1,836 MiB まで変わり、それだけで速度が 2 倍近く動く。

#### トークナイザ・チャット・サーバー（2026-12-16）
- `tokenizer.json`（HF の `tokenizer-compat/`）を `model.sub4` と同じフォルダに置く（または `--tokenizer`）。`.sub4` への埋め込みは未実装。
  HF tokenizers と 11,302 文（51.5 万トークン）、チャットテンプレートと 10 会話で、ID が完全一致。
  利用者の文章に書かれた `<|im_end|>` などは、制御トークンにならず普通の文字として扱う。
- `sub4 chat`: 対話。`sub4 serve`: `POST /v1/chat/completions`（通常 / ストリーム）、`GET /v1/models`、`GET /status`（tok/s、VRAM、RAM）。
  会話の続きなら新しい分だけを計算する。同時に計算するのは 1 会話。画像と `n > 1` は未対応で 400 を返す（`tools` は下記 v1.0 で対応）。
- 待ち受けは 127.0.0.1 のみ。Web ページから使われないよう、`Host` と `Content-Type: application/json` を確かめ、CORS は許可しない。
- 実機での確認は `python engine/tests/check_server.py <sub4.exe> models/model.sub4`（ctest には入れていない）。

#### 再パック v3（2026-12-16）
レシピ（`pack_sub4.py` の既定）: エキスパートは上位 10% Q4_0 / 中位 30% Q3_0 / 下位 60% IQ2_P で全部 Hadamard 回転、
hyper-connection・Attention・shared expert・PLE の射影は Q8_0、GDN・embed・lm_head はスケール探索つき Q4_0。
パック前に H200 で測った品質（上の表と同じ 48 文章、BF16 との差）:
| 構成 | ΔNLL | PPL | KL | 先頭一致 |
|---|---|---|---|---|
| 前のパック（v2） | +0.160 | +17% | 0.340 | 79.4% |
| 下位だけ回転 | +0.052 | +5.3% | 0.186 | 84.4% |
| **全エキスパートを回転（採用）** | +0.047 | +4.8% | 0.181 | 84.8% |
| 採用案 + GDN も 8bit | +0.029 | +3.0% | 0.159 | 85.7% |
| 採用案 + GDN と lm_head も 8bit | +0.024 | +2.4% | 0.148 | 86.8% |

実機（測定 PC、手元の 12 文章 4,788 トークン。キャッシュ 900 MiB 固定は 6 文章 × 300 トークンの中央値）:
| | ΔNLL（対 BF16） | 先頭一致 | 速度 | SSD 読み / トークン | CPU エキスパート |
|---|---|---|---|---|---|
| v2 | +0.145 | 80.1% | 5.16 tok/s | 133 MiB | 48 ms |
| v3 | +0.052 | 84.4% | 4.80 tok/s | 146 MiB | 56 ms |

- v3 は約 7% 遅い（同じ文章どうしの比は 0.91〜0.95）。ディスクに両方を置けず、新旧は交互でなく別の時間帯に測った。
  キャッシュ自動では 5.38 → 4.71 tok/s だが、空きメモリの差でキャッシュも 1,271 → 856 MiB と違い、形式だけの差ではない。
- 同じ重みの PyTorch との差は ΔNLL +0.005、KL 0.027。`check_server.py` は PASS（VRAM 1,732 MiB、RAM 3,052 MiB）。
- チャット 4 問（各 1 回）で「÷」の抜けとフィボナッチの間違いは出なかった。日本語に余分な語が混じる崩れはまだある
  （「糖（ぶどう糖）つの「でんぷん」」）。
- GDN の 8bit 化は常駐メモリが約 0.5 GiB 増え、エキスパートのキャッシュを削るので見送った。
- Volume の `out/model-v3.sub4`: 24.13 GiB、31,648 チャンク。`::verify` で全 CRC 一致。相対 RMSE は Q4_0 0.08 / Q3_0 0.16 / IQ2_P 0.34。
- Q4_0 KV の ctest の許容値は 5e-3 → 2e-2 に広げた。失敗した 2 件は、丸めの境界から 1e-5 以内にある値 1 個が
  1 段ずれただけで説明できることを確かめてある（その 1 個をそろえると 1.1e-2 → 2e-5、6.7e-3 → 5e-4）。

#### v3 での枝刈りの再比較と RAM 容量別の見積もり（2026-12-17）
6 文章 × 400 トークン、1 トークンずつ、キャッシュ 900 MiB、設定の順を文章ごとに入れ替えて測った。基準は枝刈りなしの v3。
| 設定 | 速度（比の中央値、範囲） | SSD 読み / トークン | ΔNLL（標準誤差 約 0.01） | KL | 先頭一致 |
|---|---|---|---|---|---|
| 既定 | 4.68 tok/s | 146 MiB | — | — | — |
| bias 0.08 | 1.04（1.01〜1.06） | 128 MiB | +0.003 | 0.036 | 93.0% |
| top-p 0.92 | 1.04（0.96〜1.06） | 135 MiB | +0.014 | 0.033 | 93.2% |
| top-p 0.92 + bias 0.08 | 1.08（1.03〜1.12） | 122 MiB | +0.013 | 0.040 | 92.7% |
| top-p 0.88 | 1.10（1.08〜1.11） | 118 MiB | +0.023 | 0.047 | 91.6% |
| top-p 0.88 + bias 0.08 | 1.11（1.06〜1.17） | 114 MiB | +0.022 | 0.048 | 91.5% |

- 中央値が 6 tok/s に届く設定はなく、どれも第 1 候補の 7〜9% が変わる。**既定はオフのまま。**
- RAM 容量別: `--trace` の記録（12 文章 4,800 トークン）でキャッシュの方策を模擬した。実測 9 点（500 / 900 / 1,300 MiB）との差は 4% 以内。
  後半 2,400 トークンの SSD 読みは 128 MiB で 365、900 で 161、2,200 で 72、4,096 で 30、7,168 で 9.5、全部載ると 0.2 MiB / トークン。
- SSD 待ちは 1 MiB あたり約 0.45 ms、それ以外は約 148 ms（測定により 141〜198 ms）。**RAM だけ増やしても約 7 tok/s で頭打ち。**
- RAM 上限 4,608 MiB のため、キャッシュは最大でも約 2.2 GiB（推定 5.5 tok/s）。16GB 以上の PC で使い切るには上限を可変にする必要がある。
- 空きメモリが少ないと既定では 128 MiB まで縮み、実測 2.7〜2.9 tok/s。

#### v2: GPTQ 誤差補正と dense の精度（2026-12-18, Modal H200, `compare_quality.py --only gptq`）
`packer/gptq.py`: 列を 1 本ずつ量子化し、丸めの誤差を入力の共分散 H（= Σ x xᵀ）の逆行列で未量子化の列へ送る（GPTQ / LDLQ）。
形式もサイズも変わらない。H はキャリブレーション文 128 × 2,048 トークンで H200 上で測る。エキスパートはルーティングの重みの 2 乗で重みづけし、
4 層ずつ（17 GiB）、前の層を量子化した状態で次の層を測る。dense の nn.Linear 485 個の H は 26.6 GiB で、RAM に置く。
所要は約 50 分（エキスパートの GPTQ 28 分）。IQ2_P は 4 値の粗い格子で誤差の送りが増幅するので、減衰を 0.1 にする（0.01 では丸めより悪い）。
48 文章 × 1,024 トークン、BF16 との差（同じ BF16 でバッチだけ変えると KL 0.016、先頭一致 95.5% が下限）:
| 構成 | 増えるサイズ | ΔNLL | PPL | KL | 先頭一致 | 富士山（温度 0） |
|---|---|---|---|---|---|---|
| v3 と同じ（mix_all_h） | — | +0.045 | +4.6% | 0.180 | 84.8% | 3,776 m |
| エキスパートに GPTQ | 0 | +0.033 | +3.4% | 0.156 | 85.8% | 3,776 m |
| + GDN と lm_head も GPTQ（Q4_0 のまま） | 0 | **+0.016** | **+1.6%** | 0.137 | 87.2% | 3,003 m |
| + lm_head Q6 相当 / Q8_0 | +121 / +242 MiB | +0.016 / +0.015 | +1.6 / +1.5% | 0.133 / 0.132 | 87.7% | — / 3,003 m |
| + GDN と lm_head を Q8_0 | +0.7 GiB | +0.016 | +1.7% | 0.126 | 88.0% | 3,776 m |
| dense を全部 Q8_0（上限の目安） | +0.9 GiB | +0.015 | +1.5% | 0.124 | 88.1% | — |

- **PPL の目標（+2.5% 以下）はサイズを増やさずに届く**（GPTQ をエキスパート・GDN・lm_head に）。
- **先頭一致 89% には dense では届かない。** dense を全部 8bit にしても 88.1%。残りはエキスパート側（下位 60% の 2.2bit）。
  以前の「dense 8bit + 下位 Q3_0」（GPTQ なし）が 88.8% だったので、下位の一部を 3bit に戻す案が次の候補（SSD 読みが増える）。
- 富士山の質問は 1 問・各 1 回で、正誤が構成ごとに入れ替わる。事実の崩れは事実質問の集合で率として測る必要がある。
- 参考（測った文章が違うので直接は比べられない）: Unsloth の UD-IQ2_XXS（23.4 GB）は KLD 0.19 / 先頭一致 84.0%、UD-Q2_K_XL（27.7 GB）は 0.093 / 89.0%。
- まだパックには入れていない。`pack_sub4.py` が GPTQ の符号を書くには H200 での H の測定が要る。エンジンの変更は不要。

#### v2 パック（2026-12-18）
- 構成は「エキスパート + GDN + lm_head に GPTQ」（`g_dense`）。形式もサイズも v3 と同じ（24.13 GiB）で、`SUB4_VERSION` は 3 のまま。
  Volume の `out/model-v2.sub4`。`::verify` で 31,648 チャンクの CRC が一致し、手元の `models/model.sub4` もこれ（Hugging Face はまだ v1）。
- 作り方: `modal run packer/compare_quality.py --emit g_dense ...` で符号を Volume に書き、`::patch --emit g_dense --base model-v3.sub4 --out model-v2.sub4`。
- 48 文章では ΔNLL +0.013（PPL +1.3%）、KL 0.136、先頭一致 87.0%。手元の 12 文章（後半 199 位置）では PPL +3.0%（v1 は +5.4%）で、文章により差がある。
- 短い事実質問 48 問: BF16 48、v2 47、8bit 案（`g_gdn8_head8`）47、v1 46。8bit 案は先頭一致 88.1% だが常駐が 0.7 GiB 増えるので見送った。89% には未達。

#### v2: llama.cpp との比較（2026-12-18〜19、測定 PC）
llama.cpp b13435（Vulkan 版）+ `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ2_XXS（21.8 GiB）。同じ 6 問を温度 0 で 64 トークン、各 2 回の中央値（`bench/compare_llamacpp.py speed`）:
| | 速度 | ワーキングセットの最大 | 空き物理メモリの最小 |
|---|---|---|---|
| llama.cpp、CPU（試した中で最速） | 2.60 / 2.27 tok/s | 4.7〜4.8 GiB | 約 0.2 GiB |
| Sub4 v2、空き 512 MiB を残す（既定） | 4.22 / 4.47 tok/s | 2.9〜3.5 GiB | 0.2〜0.5 GiB |
| Sub4 v2、空き 1,024 MiB を残す | 3.98 / 3.94 tok/s | 3.0 GiB | 0.9 GiB |

- 同じ v2 パック・同じ時間帯で、エンジンだけを公開版 v1 と比べると 2.60 → 4.44 tok/s（1.7 倍、6 問の中央値、各 1 回）。
- **約 1.8 倍。目標の 2 倍（約 4.9 tok/s）には届いていない。** 2 つのエンジンは別の時間帯に測った（両方を同時にはディスクに置けない）。
- llama.cpp の設定: 全層 GPU（`-ngl 99 --n-cpu-moe 99`）は VRAM 不足で起動せず、`-ngl 20` は 1.9〜2.1 tok/s、スレッド数 6 / 10 は差なし。
  `--moe-cache-fit` は結果が取れておらず、速いかどうかは分からない。MTP も未測定。
- **PPL で GGUF と比べてはいけない。** GGUF の PPL は BF16 より 7〜8% 良く出る。1 トークンずつ（`-ub 1`）でも同じで、確率の付け方が平たい
  （第 1 候補の平均確率 0.698、BF16 は 0.739）ため、大きく外す位置の損失が減るから。次の単語の的中率は BF16 より低い（64.1% 対 64.9%）。
  元モデルとの近さで比べる。トークンの切り方が違った 1 文章を除く 11 文章: v2 は KL 0.153 / 先頭一致 86.2%、v1 は 0.203 / 83.9%、GGUF は 0.259 / 82.3%。
- `-ub 64` では、後ろのトークンを変えると同じまとまりの中の前の予測が動く（`-ub 1` では動かない）。採点スクリプトは常に `-ub 1`。

#### v2: 速度とメモリの適応（2026-12-19、測定 PC）
- `--mem-profile auto|8|16|32`: RAM 10 GiB 以下は 4,608 MiB のまま、それより多い PC では「全体 − max(4 GiB, 1/4)」まで使う。単体 GPU では VRAM 上限も
  ヒープの予算 − 512 MiB に広げる。**16GB 以上の PC と単体 GPU は手元になく、未測定。**
- キャッシュは 4 ステップごとに、空き物理メモリを見て伸び縮みする（`io::adapt_cache`）。`--ram-experts-mib` を指定すると固定。
  「空き区画がゼロ」を満杯の条件にすると、大きさの違うエキスパートのすき間のせいで永久に広がらない（128 MiB のまま 1.60 tok/s、直して 3.48）。
- **待つ間も 1 スレッドは起こしておく。** GPU 待ち（`Stream::wait`、最大 5 ms）で 1.09 倍、SSD 待ち（`ExpertCache::reap`、最大 10 ms）でさらに 1.17 倍
  （各 6 組の中央値、出力は同一）。眠ると、その後に起こす CPU エキスパートまで遅くなる（67 → 44 ms / トークン）。1 コアが回り続けるので電力は増えるはず（未測定）。
- PLE の行は層 0 の計算と並行して読む（待ち時間は 3〜5 → 約 0.4 ms）。
- 効果がなかったもの: 先読みのしきい値（0.5 / 0.25 / 0.1 / 0 / なし。増やすと読みだけ増える）、`--lock-ram 1`（差はばらつきの範囲、既定はオフ）、
  入れ替え方 8 通り（机上、900 / 1,400 / 2,000 MiB とも今の方式が最良）。
- エキスパートの GPU への一括送信は実装済み（`SplitMoe::run`。固定ピンと LFU の分）。内蔵 GPU で RAM のエキスパートも GPU に回す案は、
  CPU の計算 41 ms が約 23 ms になる見積もりで、得は最大 18 ms、そこから並べ替えの時間が引かれる。机上の値で、実装はしていない。

#### モデルファイルの断片化（2026-12-19、測定 PC）
- **手元の v2 パックは 379,848 個の断片に分かれている**（空きの少ないディスクへダウンロードしたため。v1 は 1 エキスパートにつきほぼ 1 断片だった）。
  64 MiB の順読みの速度は断片の多さに対応する: 1 MiB あたり 0〜1 個の場所で約 1,000 MiB/s、40〜77 個の場所で 95〜230 MiB/s。
  ファイル全体からの 1 MiB ランダム読みは 292〜381 MiB/s、断片の少ない先頭 2 GiB の中だけなら約 840 MiB/s。
- このファイルでの内訳（3 文章 × 48 トークン、キャッシュ自動、空きメモリが少ない状態）: 340〜395 ms / トークンのうち SSD 待ち 227〜277 ms、
  GPU 約 53 ms、CPU エキスパートの計算 約 29 ms（gate+up 約 20、down 約 7）、lm_head 約 9 ms、ルーティング 約 6 ms。
  SSD 待ちは 1 MiB あたり約 1.5〜1.9 ms で、v1 のときの約 0.45 ms の 3〜4 倍。
- CPU エキスパートの計算をわざと 2 倍・3 倍にしても、1 トークンの時間は 625 / 638 / 597 ms で差が出ない（キャッシュ 128 MiB、各 4 回）。
  SSD 待ちに隠れるため。GPU との分担や融合カーネルの効果は、断片化を直してから測ること。
- 空き領域も断片化していて（5 GiB の確保が 11,313 断片、最大 5 MiB）、ファイルを書き直すだけでは直らない。
  速度を測る前に `fsutil file queryExtents <ファイル> csv` の行数を確かめること。比較に使った GGUF の断片の数は調べていない。

#### v1.0: `tools`・チャット画面・`sub4 run`（2026-12-19）
- **`tools`**（`text/tool_calls.*`）: 形式は公式の `encoding_qwen4.py` / `qwen4_detector.py` に合わせた。断片ごとに別々にトークン化するので、
  1 本の文字列にまとめると ID が変わる。引数はスキーマの型で読み、合わなければ文字列のまま返す。途中で切れた呼び出しは、本文としてそのまま返す。
  `tool_choice` の `required` / 関数名は、`<tool_call>\n<function` までをモデルの代わりに書いて強制する（思考があるときは `</think>` の後）。
  `Json` はキーの順序と数値の書き方を保ち、`dump()` は Python の `json.dumps(ensure_ascii=False)` と同じ文字列になる。
  実モデルで、呼び出し → 結果 → 回答、ストリーム、`required`、関数の指定、`none` を確認（`check_server.py`）。OpenAI の Python SDK や Cline などの実物では未確認。
- 入力の処理は毎秒 5〜6 トークン（断片化したファイルで測定）。長い指示を送るエージェントは最初の応答が遅い。接続が切れないよう、ストリームでは 5 秒ごとにコメント行を送る。
- **チャット画面**（`GET /`）: 外部への通信なし（CSP で自分のサーバーだけに制限）。モデルの出力はテキストノードとしてだけ置く。
  `/status` に `now_tok_s`、`cache_hit_pct`、`ssd_mib_s`（直近 3 秒ほど）を足した。
- **`sub4 run OWNER/REPO`**（`io/hub.*`）: WinHTTP で取得し、HF が公開する SHA-256 と照合する（チャンクごとの CRC は、これまでどおりエンジンが読むときに確かめる）。
  最初のコミットに固定し、256 MiB ごとに進み具合を記録して再開する。容量は先に全部確保し、NTFS 圧縮はそのファイルだけ外す。
  2 MiB に 1 個より多い断片に分かれていたら警告する。`ctest` の `hub_download` が、切断・強制終了・破損・圧縮フォルダを手元の偽サーバーで確かめる。

#### v1.0: 高速化 3 案の計測（2026-12-19、採用なし）
SSD の影響を除くため、実寸の骨組み（v2 パックの形、読み出しゼロ、RAM のキャッシュ 600 MiB）で測った。SSD 以外の時間は約 89 ms / トークン
（GPU 待ち 50、MoE 27、lm_head 7）で、SSD 待ちがなければ約 11 tok/s。
| 案 | 結果 |
|---|---|
| 内蔵 GPU にもエキスパートを分担（0 / 55 / 96%） | 11.2 / 11.5 / 10.2 tok/s（各 2 回）。最良でも +3% |
| gate/up と SiLU の融合（CPU） | MoE の中央値 26.7 → 27.3 ms（交互に 5 組）。差なし |
| GPU のエキスパートを 1 回でまとめて送る | 実装済み。内蔵 GPU の既定では GPU のエキスパートがないので関係しない |
- 分担の +3% は、全部がすでに GPU 側に載っていて入れ替えがない場合の値。実際には RAM を分け合う分だけキャッシュの当たりが減るので採らない。
- 骨組みのルーティングは毎回同じ 8 個になる。計算量は実モデルと同じでも、キャッシュの当たり方は別物。

#### v1.0: 下位エキスパートの一部を 3bit に戻す案（2026-12-19、Modal H200、採用なし）
下位 60% のエキスパートを、選んだ層だけ IQ2_P から Q3_0（どちらも Hadamard + GPTQ）に替えた。v2 パックの構成が基準。
48 文章 × 1,024 トークン（`compare_quality.py --edge`。ΔNLL の標準誤差は 0.003〜0.004）と短い事実質問 48 問:
| 3bit にした層 | 増えるサイズ（見積もり） | PPL | KL | 先頭一致 | 事実質問 |
|---|---|---|---|---|---|
| なし（v2） | — | +1.4% | 0.136 | 87.1% | 46 |
| 最初の 3 層 + 最後の 3 層 | 約 0.5 GiB | +0.8% | 0.129 | 87.4% | 48 |
| 最初の 6 層 / 最後の 6 層 | 約 0.5 GiB | +1.4 / +0.9% | 0.134 / 0.125 | 87.2 / 87.5% | 46 / 47 |
| KL の減りが大きい 6 / 7 / 13 層 | 約 0.5 / 0.5 / 1.0 GiB | +1.1 / +1.2 / +1.0% | 0.123 / 0.122 / 0.111 | 87.5 / 87.5 / 87.9% | 47 / 47 / 47 |
| 重要度の大きい 6 層 | 約 0.5 GiB | +0.9% | 0.125 | 87.6% | 48 |
| 全層 | 約 3 GiB | +0.5% | 0.095 | 88.8% | 48 |

- **全層を 3bit にしても先頭一致 89% に届かない。** 6 層では +0.3〜0.5 ポイント。基準（89% 以上かつ PPL +1.0% 以下）を満たす案はなく、v1.0 は v2 パックのまま。
- 事実質問の 1〜2 問の差はばらつきの範囲（v2 と同じ構成が、前回 47、今回 46）。端の層が特に効くとも言えない。

#### v1.0: 断片化を直したあとの実測（2026-12-20、測定 PC）
- `defrag C: /X /U /V` を 2 時間半ほど動かすと、24 GiB のファイルを置いたときの断片の見込みは 25.6 万 → 4.4 万個に減った。取得した v2 パックは **15,058 個**（以前は 379,848）。
- 1 MiB のランダム読みは 292〜381 → 約 650 MiB/s。SSD 待ちは 1 MiB あたり 1.5〜1.9 → 約 0.83 ms。1 MiB 単位の上限は 4 並列で約 760 MiB/s。
- 1 トークンの内訳（キャッシュ 900 MiB 固定、2 文章 × 48 トークン）: 4.60 / 4.88 tok/s。SSD 待ち 98〜107 ms（115〜129 MiB）、GPU 待ち 52、MoE の残り 43〜45、lm_head 8。
- 6 問 × 64 トークン（既定 / 900 MiB 固定を交互に 2 回ずつ）: 中央値 4.0・4.3 / 4.2・4.0 tok/s。**断片化していたときの 4.22 / 4.47 から速くなっていない**（空きメモリが違い、新旧を交互には測れていない）。
  llama.cpp の 2.60 / 2.27 に対して約 1.7 倍で、目標の 5.3 tok/s と 2 倍には届かない。GPU・CPU の計算をゼロにしても SSD の読みだけで約 160 ms かかり、読む量を減らさない限り大きくは伸びない。
- ctest を 4 並列で動かすと、OS が示す GPU メモリの予算（`heapBudget`）が約 1 GiB まで縮み、`logits_*` の 6 件が `assert_vram_budget` で止まった。1 件ずつなら全部通る。
  使う人の PC でも同じことが起きうるので、内蔵 GPU では警告だけにした。直したあとは 4 並列で 32 件とも通る
  （実際に予算を超えたテストが 8 件あり、ロジットの照合も合格）。`fused_iq2_gemv` が、予算を小さく見せかけて両方の動作を確かめる。

### Phase 3（速度）
- [x] エキスパートの SSD 読みを減らす（下記「SSD 読みの削減」）: 156 → 78 MiB / トークン
- [x] Prompt Lookup による投機的デコード、状態の巻き戻し
- [x] 動的 Top-K 枝刈り、キャッシュ優遇バイアス（既定はオフ）
- [x] トークナイザ・チャット形式・`sub4 chat` / `sub4 serve`（OpenAI 互換）
- [x] 実モデルの品質: BF16 の元モデルと比べ、量子化の劣化を測る（PPL +17%）
- [x] 再パック v3: 下位 60% を IQ2_P、全エキスパートを Hadamard 回転、一部の dense を 8bit（上記「再パック v3」）
- [ ] 残りの時間（キャッシュ 900 MiB で約 200 ms / トークン）: GPU 約 60、SSD 待ち約 65、CPU エキスパート約 50、ほかは lm_head など
- [x] 適応メモリ制御、待ち方の改善（上記「v2: 速度とメモリの適応」）
- [ ] llama.cpp の 2 倍（今は約 1.8 倍）
- [ ] MTP による推測
- [x] `tools` 対応、チャット画面、`sub4 run`（上記「v1.0」）
- [ ] `.sub4` へのトークナイザの埋め込み
- [ ] 8GB 実機での tok/s・VRAM/RAM 実測の継続ベンチ

---

## 6. ビルドとテスト

```powershell
# packer（Python 3.10+、numpy のみ。Modal 実行時は modal も必要）
python -m unittest discover -s packer/tests -v

# engine（VS2022 BuildTools の CMake/Ninja を使う。Developer 環境を読み込んでから）
cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build
ctest --test-dir engine/build --output-on-failure
```

`engine/build.ps1` が vcvars64 の読み込みからテスト実行までをまとめて行う。
ソースのパスが長い（80 文字超）と MSVC のオブジェクトパス上限（250 文字）に当たるため、
そのときビルドディレクトリは自動で `%TEMP%\sub4b-<パスのハッシュ>` になる（`-BuildDir` で指定も可）。

ctest の中身:
| テスト | 内容 |
|---|---|
| `direct_io_ple_bench` | Job Object の強制テスト（128 MiB 上限の子プロセス）→ 自分を 4,608 MiB 上限の Job に入れて PLE ランダム読みベンチ、全行の内容検証 |
| `make_python_fixtures` | packer で tiny.sub4 と IQ2_P の GEMV 期待値を作る（Python がなければ以下 2 つと一緒にスキップ） |
| `sub4_reader_python_roundtrip` | Python が書いた .sub4 を C++ で読む: CRC32、刈り込み、PLE ホット/コールド |
| `fused_iq2_gemv` | GPU カーネル vs FP64 リファレンス（全 subgroup サイズ）、GB/s、VRAM 予算の拒否テスト。GPU がなければ SKIP(77) |
| `fused_iq2_gemv_python_fixture` | packer/quants.py で量子化した行列を GPU で計算し numpy の結果と比較 |
| `kernels_all_qtypes` | 全量子化型の CPU / GPU GEMV vs FP64 リファレンス、KV の Q4_0 量子化器が quants.py とビット一致 |
| `make_engine_refs` | 合成モデルと PyTorch の参照ロジットを作る（torch + transformers 5.27.1 以上がなければ SKIP） |
| `logits_*` | エンジンの全位置のロジットとマルチターン貪欲生成を PyTorch と比較。バッチの区切りを変えた再実行、巻き戻し、投機あり / なしの一致も確認 |
| `split_moe_tight_budgets` | 極小の VRAM / RAM 予算で、ピン / LFU / RAM / ディスクの全経路と追い出しを通す |
| `moe_repro_*` | キャッシュの大きさを変えて（`resized` は実行中にも変えて）2 回実行し、全ロジットがビット単位で一致 |
| `hub_download` | `sub4 run` のダウンロードを、手元の偽サーバーで確かめる（再開、破損、圧縮フォルダなど） |
| `make_tokenizer_refs` / `tokenizer_vs_hf` | トークナイザ、チャット形式（`tools` を含む）を HF と比較し、関数呼び出しの解析を全部の区切り方で確かめる（`models/tokenizer.json` と `chat_template.jinja` がなければ SKIP） |
| `logits_top_p` | 動的 Top-K を、同じ枝刈りを入れた PyTorch と比較 |
| `logits_negative_control` | 別の重みの参照と比べて FAIL になることを確かめる |

`logits_*` には参照用の venv が要る。一度だけ `./packer/setup_ref_env.ps1 <ビルドディレクトリ>` を実行してから configure し直す。

### 公開（GitHub と Hugging Face）
- リポジトリは GitHub・Hugging Face とも `ppkk12/sub4`。README とモデルカードでは `sub4 run ppkk12/sub4` として案内している。
- Hugging Face へは `hub/upload.ps1` で上げる（`model.sub4`、`tokenizer.json`、`LICENSE`、`hub/MODEL_CARD.md` から作る README）。
  先に `hf auth login`（書き込み権限のトークン）。`-DryRun` でアップロード以外を確かめられる。中断したら同じコマンドで再開する。
  ```powershell
  ./hub/upload.ps1 -Repo ppkk12/sub4 -GitHub https://github.com/ppkk12/sub4 -DryRun
  ./hub/upload.ps1 -Repo ppkk12/sub4 -GitHub https://github.com/ppkk12/sub4
  ```
- ファイルは `hub/stage/` にハードリンクで並べるので、`models/` と同じドライブで実行する（24 GiB の複製はしない）。

### 実ファイルの実行
空き容量が 27 GiB 以上ある NVMe で:
```powershell
mkdir models; compact /u models
python packer/fetch_sub4.py models/model.sub4
sub4.exe chat models/model.sub4
sub4.exe serve models/model.sub4 --port 8080
sub4.exe gen models/model.sub4 --prompt "日本で一番高い山は" -n 32
```
NTFS 圧縮が有効なフォルダには置かないこと。圧縮しにくいデータを書く間、ファイルの 2 倍の容量を使い、途中でディスクが埋まる（実測）。
`fetch_sub4.py` は圧縮フォルダを拒否し、容量を先に確保し、全チャンクの CRC を確かめながら先頭から順に書く。
`chat` / `serve` / `--prompt` には `models/tokenizer.json` も要る。初回は CRC を確かめるので `--no-crc` は付けない。

---

## 7. 作業ルール

- 予算（VRAM 3,584 MiB / RAM 4,608 MiB）に触れる変更をしたら、必ず該当テストで実測値を確認する。
  （8GB 機の値。RAM が 10 GiB を超える PC では `ram_budget_for` が上限を広げる）
- `mmap` / `MapViewOfFile` / バッファ付き `ReadFile` を大きなデータ（PLE・エキスパート）に使わない。
- `.sub4` の形式を変えたら `SUB4_VERSION` を上げ、Python と C++ の両方とテストを更新する。
- シェーダーはサブグループサイズを決め打ちしない（`gl_SubgroupSize` / `gl_NumSubgroups` を使う）。
- テストは GPU がない環境では Vulkan テストを SKIP（終了コード 77）にする。失敗と区別すること。
- 画像ファイルを Read ツールで開かない（グローバルルール）。
