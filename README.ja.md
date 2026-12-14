![Neural Weight Lab — 重みを一つ編集して、回答の変化を確かめる。](docs/images/banner.svg)

[English](README.md) · [한국어](README.ko.md) · **日本語** · [简体中文](README.zh-CN.md) · [Español](README.es.md)

[![検証](https://github.com/DAWNCR0W/neural-weight-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/DAWNCR0W/neural-weight-lab/actions/workflows/ci.yml)
[クイックスタート](#クイックスタート) · [モデル](#モデルを用意する) · [量子化](#量子化した重みを変換する) · [AIとMCP](#aiアシスタントを使う) · [研究](#仕組み) · [詳しいリファレンス](docs/workbench-reference.md)

# Neural Weight Lab

画面上部の言語メニューで、日本語、英語、韓国語、簡体字中国語、スペイン語を選べます。初回はブラウザーの設定言語を使い、その後は選択した言語を記憶します。画面表示とAIアシスタントは5言語に対応し、入力したプロンプトやトークンのデータはそのまま保持します。

**次の単語を変えるのは、どの重みでしょうか。** 文を選び、予測されたトークンをクリックして、重みに新しい値を試してみましょう。Weight Studioはモデルをもう一度実行し、新しい回答と、ほかのプロンプトへの影響を表示します。効果を測定した変更を1件適用したり、元に戻したり、別のチェックポイントとして書き出したりできます。元の重みはそのまま保存されます。

![重みを見つけ、0.50を入力し、生成文を比較して、一つの変更を適用してから元に戻すChromeの操作録画](docs/images/weight-studio.gif)

*ローカルのワークベンチで録画したデモです。小さな文字単位のモデルを使い、モデルが見慣れた入力への回答を意図的に4から6に変えています。既知の入力を使った1件の編集例です。*

## クイックスタート

Python 3.11または3.12で新しい仮想環境を作成してください。ここで紹介する開発版の機能を使うには、取得したリポジトリーのディレクトリーで次のコマンドを実行します。

```sh
git clone https://github.com/DAWNCR0W/neural-weight-lab.git
cd neural-weight-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[research,hub,quant,mcp]"
nwl serve
```

Windows PowerShellでは `.venv\Scripts\Activate.ps1` で仮想環境を有効にします。画面はPythonパッケージに含まれており、別途フロントエンドをビルドしたり、サービスのキーを用意したりする必要はありません。

1. [127.0.0.1:8765](http://127.0.0.1:8765/) を開いて **デモを試す** をクリックします。初回に小さなモデルをローカルで学習し、最初の測定結果を表示します。
2. スライダーを動かすか、**試す値** に `0.50` を入力します。最も確率が高いトークンと、その確率を確認してください。**生成文を比較** では変更前後の続きを生成して見比べられます。
3. 適用前に **ほかの入力への影響** を確認してください。**重みを1件適用** すると現在のセッションに反映されます。**この編集を元に戻す** で直前の値に戻し、変更を保存するには **エクスポート** を使います。

調べたいテンソルが決まっている場合は、**重み** でセルを選択し、**Studioで試す** をクリックします。広い範囲を調べる場合は、**実験 → Weight Atlas** を使います。保存されている全座標を索引化し、推定値と有限変化に対する介入結果を区別して表示できます。途中まで進んだ分析も再開できます。[Studioの操作ガイド](docs/why-edit-this-weight.md) · [AtlasとCLI](docs/workbench-reference.md#map-every-weight)

## 実際のモデルを使った例

Qwen2.5-1.5Bで `model.layers.27.mlp.down_proj.weight[752, 6305]` をゼロにすると、選択した韓国語のあいさつのトークンの確率が **73.94%から55.35%** に下がりました。そのトークンは引き続き1位で、生成文に違いが現れたのは3番目のトークンでした。[この実験を再現する](docs/why-edit-this-weight.md#run-the-qwen-example-locally)

![Qwen2.5-1.5Bの実行画面。内部の重み一つを選び、効果の実測値と比較用のプロンプトを表示](docs/images/weight-studio-ja.png)

もう一つの実験では、[Qwen2.5-0.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) をFP16に変換して使いました。重み `lm_head.weight[20, 85]` を `-0.0244598388671875` から `0.1771240234375` に変え、数字の `5` を対象にしました。

| 入力 | 変更前の1位 | 再実行時の1位 | 5の確率の変化 |
| --- | --- | --- | --- |
| What is 2+2? | 4 | 5 | +51.32パーセントポイント |
| What is 3+3? | 6 | 6 | +0.16パーセントポイント |

編集を適用すると最初の入力に対して `5` が生成され、元に戻すと `4` に戻りました。対照用の入力では、確率分布が変化しても回答は同じでした。これらの結果は、所定の形式で入力した2つのプロンプトに対するものです。[実際の入力、モデルのハッシュ、確率、適用と取り消しの記録](docs/evidence/qwen-gguf-studio.json)

## モデルを用意する

**モデルライブラリー → 検索とダウンロード** で、Hugging Faceのモデルを検索できます。固定したコミット、選択したファイル、アクセス要件、ディスク使用量を確認できます。転送中は進捗の確認やキャンセルもできます。**この端末上のモデル** ではローカルのチェックポイントを開けます。ライブラリーで管理しているダウンロードは、ごみ箱への移動と復元にも対応します。リポジトリーが認証を求めるときだけ、読み取り権限のトークンを使ってください。[Hubの設定とプライバシー](docs/hub.md)

<details>
<summary>Chromeでモデルライブラリーを開いた画面</summary>

![ワークベンチで実際にHugging Faceを検索した画面](docs/images/model-library-ja.png)

</details>

単一ファイルと分割ファイルの両方のSafeTensorsを閲覧できます。実行するには、単独で動作する対応テキストモデル、そのトークナイザー、十分なメモリーが必要です。**要件を確認** ではメタデータを事前に確認できます。**実行チェック** では実際に順伝播を行います。ランタイムはインストール済みのモデル実装を使い、チェックポイントに付属するリモートコードの実行は無効にしています。

実行できるモデルの既定の上限は、ファイルに記録された値 **1億個** です。この上限を超えるファイルも閲覧できます。端末に十分な余裕があれば、上限値を指定して再起動してください。以下は、先ほどのQwen 1.5Bを実行できる設定例です。

```sh
nwl serve --models-dir models --device cpu --execution-dtype reference --max-runtime-parameters 1600000000 --memory-budget-mb 15000
```

メモリー予算の確認対象は、サイズを把握できるバッファーです。活性値、一時的なコピー、OSが使う分のメモリーも残しておいてください。CUDAとMPSには、それぞれに対応したローカルのPyTorch環境が必要です。[デバイスと精度のガイド](docs/model-compatibility.md)

**Transformersの70種類のアーキテクチャー** に対して、小規模なCPU実行用テストモデルを用意しています。GPT-2、Llama、Qwen、Gemma、Mistral、DeepSeek、BLOOM、OLMo、Mambaなどが含まれます。テストでは、スコアの計算、文章生成、単一の重みの編集と取り消しを確認します。内部の候補検索や出力を求める数式は、個々のモデルの構造によって異なります。フルサイズの学習済みチェックポイントには、追加の要件がある場合があります。[モデル系統別の対応表](docs/model-families.md) · [MoEエキスパートの操作ガイド](docs/expert-workbench.md)

## 量子化した重みを変換する

**モデル変換** を開きます。形式と必要なディスク容量を確認し、FP16かFP32を選んで、新しいSafeTensorsフォルダーを開きます。変換では、保存されている量子化コードとスケールから値を復元します。量子化で失われた元の値は復元できません。変換後の編集と測定には、その変換済みコピーを使います。

| 入力形式 | 対応する形式と機能 |
| --- | --- |
| [GGUF](docs/gguf.md) | Q4_K、Q5_K、Q8_0、IQ4_NLなど、対応するエンコードを使ったリトルエンディアンの単一v2/v3ファイル。対応するLlama、Qwen2、Qwen3の形式は実行にも対応します。ほかのデコード可能な形式も閲覧できます。 |
| [AWQ、GPTQ、MLX](docs/packed-import.md) | AutoAWQ GEMMの4ビット、GPTQ v1/v2の2/3/4/8ビット、MLXのアフィングループ形式 |
| [スケール付きの形式](docs/scaled-import.md) | 対応するFP8 E4M3/E5M2、FBGEMM FP8、compressed-tensorsの8ビット重み、bitsandbytesのINT8、NF4、FP4の形式 |

変換には、パッキング方式とスケールを示す正確なメタデータが必要です。未対応の形式はプレビューに表示されます。密なテンソルに展開すると、ダウンロード元のファイルよりも大幅に容量が増えることがあります。[変換APIと制限](docs/conversions.md)

## AIアシスタントを使う

**Studio内** の **AIで実験を設計** を使うと、調べたいことを編集可能なプロンプトにできます。モデルの確認後は **AIで結果を解説** を使って確率の変化を読み解けます。OpenAI、Anthropic、Gemini、またはローカルのOpenAI互換エンドポイントを選択できます。送信前に、送信先とJSONの内容を確認できます。解説のリクエストには既定で測定値が含まれます。クラウドへのリクエストには料金がかかる場合があります。モデルの測定はローカルのランタイムが行います。[プロバイダーとキーの扱い](docs/ai-assistant.md)

**別のAIホストから利用する場合** は、ワークベンチを起動したまま [標準入出力のMCPサーバー](docs/mcp.md) を設定します。必要に応じて `.venv/bin/nwl-mcp` の絶対パスを指定してください。既定のツールで閲覧、予測、一時的な試行ができます。`--allow-edits` を明示的に指定すると、検証済みのプレビューを適用し、自分で行った変更を取り消せます。プロンプト、モデルデータ、結果を預けられる信頼済みのホストだけを接続してください。

```json
{
  "mcpServers": {
    "neural-weight-lab": {
      "command": "nwl-mcp",
      "args": ["--port", "8765"]
    }
  }
}
```

Codexの場合は、[skills/neural-weight-lab](skills/neural-weight-lab/SKILL.md) を `~/.codex/skills/` にコピーします。たとえば「$neural-weight-lab を使って、この回答が変わる重みを探してください。3つの値を比較し、2つの対照用プロンプトでも試してください。モデルは変更せずに進めてください」と依頼できます。

## 仕組み

線形の出力層では、トークン `t` のロジットに `W[t,j] × h[j]` が加わります。その層への入力が一定なら、重み `w` を `v` に置き換えたときのロジットの変化は `(v − w) × h[j]` です。Studioはこの関係を使い、確率の曲線を直接更新できます。丸め、共有埋め込み、モデル内部の非線形な経路も結果に影響します。Studioは編集を適用する前に、保存対象の値でモデル全体を実行して確認し、試行後は元の値に戻します。編集はセッションとモデルのリビジョンにひも付きます。

- [Gevaら](https://aclanthology.org/2022.emnlp-main.3/) は、フィードフォワード層の出力と語彙に現れる変化の関係を示しました。ワークベンチでは、重みの座標に、その座標に入る値と観測されたトークンの変化を対応付けます。
- [ROME](https://rome.baulab.info/)、[CounterFact+](https://aclanthology.org/2023.findings-acl.733/)、[Haseら](https://arxiv.org/abs/2301.04213) の研究を踏まえ、編集案を言い換えや無関係のプロンプトでも試します。対象との関連が強い重みでも、編集箇所として適していない場合があります。
- 操作設計では [Distill](https://distill.pub/2018/building-blocks/)、[LIT](https://pair-code.github.io/lit/documentation/ui_guide.html)、[Neuronpedia](https://docs.neuronpedia.org/) を参考にしました。一つの重みが複数の振る舞いに影響することがあり、実測される役割は入力によって異なります。

実装にはFastAPI、PyTorch、Transformers、SafeTensors、NumPy、ブラウザーのJavaScriptを使用しています。[手法と関連論文](docs/methods-and-papers.md) に、数式、対応する実装箇所、評価の限界、対応形式の資料を掲載しています。[ワークベンチのリファレンス](docs/workbench-reference.md) には、CLIの詳細、実験手順、検証履歴、オプションのアダプターをまとめています。

[開発への参加](CONTRIBUTING.md) · [セキュリティー](SECURITY.md) · [変更履歴](CHANGELOG.md) · [ライセンス](LICENSE)
