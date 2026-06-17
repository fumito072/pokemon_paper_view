# 方策勾配アルゴリズムにおける無効行動マスキングの精査

**A Closer Look at Invalid Action Masking in Policy Gradient Algorithms**

Shengyi Huang, Santiago Ontañón
College of Computing & Informatics, Drexel University, Philadelphia, PA 19104
{sh3397, so367}@drexel.edu
（※ Santiago Ontañón は現在 Google に所属）

arXiv:2006.14171v3 [cs.LG] 31 May 2022

> **訳注**: 本ファイルは Shengyi Huang・Santiago Ontañón による論文「A Closer Look at Invalid Action Masking in Policy Gradient Algorithms」の全文日本語訳です。専門用語・理論・重要トピックの解説は別ファイル `Invalid_Action_Masking_解説_専門用語と重要トピック.md` にまとめてあります。固有名詞・ライブラリ名・ゲーム名・指標名・参考文献は原則として原語のまま残しています。数式は LaTeX 記法で表記しています。本文中の「invalid action masking（無効行動マスキング）」「invalid action penalty（無効行動ペナルティ）」など、論文の鍵となる用語は初出時に原語を併記し、以降は文脈に応じて訳語と原語を使い分けています。

---

## 目次

1. 要旨（Abstract）
2. はじめに（Introduction）
3. 背景（Background）
4. 無効行動マスキング（Invalid Action Masking）
   - マスキングが依然として有効な方策勾配を生むこと（命題1の証明）
5. 実験設定（Experimental Setup）
   - 評価環境（µRTS）
   - 訓練アルゴリズム
   - 無効行動への対処戦略（4種類）
   - 評価指標
6. 評価結果（Evaluation Results）
7. 関連研究（Related Work）
8. 結論（Conclusions）
9. 付録（Appendices）
   - 訓練アルゴリズム PPO の詳細
   - マルチディスクリート行動の生成
   - コードレベルの最適化
   - µRTS 環境設定の追加詳細
   - 再現性（ハイパーパラメータ・ネットワーク構成）

---

## 要旨（Abstract）

近年、深層強化学習（Deep Reinforcement Learning; DRL）アルゴリズムは、多くの困難な戦略ゲームにおいて最先端の性能を達成してきた。これらのゲームは複雑なルールを持つため、学習された方策（policy）が予測する**全離散行動分布（full discrete action distribution）** からサンプリングされた行動は、ゲームのルールに照らして無効（invalid）であることが多い（例: 壁に向かって歩く）。方策勾配（policy gradient）アルゴリズムにおいてこの問題に対処する通常のアプローチは、無効な行動を「マスクアウト（mask out）」し、有効な行動の集合のみからサンプリングするというものである。しかし、この処理が持つ含意はこれまで十分に調査されてこなかった。本論文では、(1) このような慣行に対する理論的正当化を示し、(2) 無効行動の空間が大きくなるにつれてその重要性が増すことを実証的に示し、さらに (3) マスキングを用いて訓練したエージェントから訓練後にマスキングを取り除くといった、異なる行動マスキング方式（action masking regimes）を評価することで、さらなる知見を提供する。

---

## はじめに（Introduction）

深層強化学習（DRL）アルゴリズムは、リアルタイムストラテジー（Real-time Strategy; RTS）ゲーム（Vinyals et al. 2017; Vinyals et al. 2019）や、マルチプレイヤーオンラインバトルアリーナ（Multiplayer Online Battle Arena; MOBA）ゲーム（Berner et al. 2019; Ye et al. 2020）といった困難なドメインにおいて、最先端のゲームプレイエージェントを生み出してきた。これらのゲームは複雑なルールを持つため、異なる状態における**有効な離散行動空間（valid discrete action spaces）** は通常それぞれ異なるサイズを持つ。すなわち、ある状態では有効な行動が5個であり、別の状態では有効な行動が7個である、といった具合である。これらのゲームを、単一の行動集合を持つ標準的な強化学習問題として定式化するために、先行研究はこれらの離散行動空間を、すべての状態の利用可能な行動を含む**全離散行動空間（full discrete action space）** へと統合している（Vinyals et al. 2017; Berner et al. 2019; Ye et al. 2020）。このような全離散行動空間は DRL アルゴリズムの適用を容易にするものの、一つの問題は、この全離散行動空間からサンプリングされた行動が、一部のゲーム状態では無効になり得る点である。そして、その行動は破棄しなければならない。

さらに事態を悪化させることに、一部のゲームは極めて大きな全離散行動空間を持ち、サンプリングされた行動は典型的には無効となる。一例として、Dota 2 の全離散行動空間のサイズは 1,837,080 にのぼり（Berner et al. 2019）、サンプリングされた行動が「アイテムを買う」であった場合、これは一部のゲーム状態では有効であるが、十分なゴールドがないときには無効になる。全離散行動空間において無効な行動を繰り返しサンプリングするのを避けるため、近年の研究は方策勾配アルゴリズムを、**無効行動マスキング（invalid action masking）** として知られる技法と組み合わせて適用している。これは無効な行動を「マスクアウト」し、有効な行動のみからサンプリングするものである（Vinyals et al. 2017; Berner et al. 2019; Ye et al. 2020）。しかし、我々の知る限り、無効行動マスキングの理論的基盤は研究されておらず、その実証的な効果も十分に調査されていない。本論文では、ゲームの文脈における無効行動マスキングを精査し、無効行動マスキングが生み出す勾配が**有効な方策勾配（valid policy gradient）** に対応することを指摘する。さらに興味深いことに、無効行動マスキングは実は、行動確率分布の計算の過程で**状態依存の微分可能関数（state-dependent differentiable function）** を適用しているものと見なせることを示す。

### 図1: µRTS のスクリーンショット

正方形のユニットは「base（基地、薄い灰色。worker を生産できる）」「barrack（兵舎、濃い灰色。軍事ユニットを生産できる）」「resource mine（資源鉱山、緑色。worker がここから資源を採取してより多くのユニットを生産できる）」であり、円形のユニットは「worker（小さく、濃い灰色）」と軍事ユニット（大きく、黄色または水色）である。右側に示されているのは、資源採取のためにエージェントを訓練するのに用いた 10×10 のマップである。エージェントは左上のユニットを制御でき、左下のユニットは静止したままである。

続いて、本論文では無効行動マスキングと**無効行動ペナルティ（invalid action penalty）** の性能を比較する実験を設計する。無効行動ペナルティは、無効な行動に対して負の報酬を与えることで、エージェントが無効な行動を一切実行しないことによって報酬を最大化することを学習する、という一般的なアプローチである。我々は、無効行動の空間が大きくなると、無効行動マスキングはうまくスケールし、エージェントが目的のタスクを解けるようになるのに対し、無効行動ペナルティはごく最初の報酬を探索することすら困難になることを実証的に示す。

次に、我々は2つの問いに答える実験を設計する。(1) マスクを用いてエージェントを訓練した後で、無効行動マスクを取り除くと何が起こるか？ (2) 無効行動マスキングを「素朴（naive）」に実装する、すなわち、マスクされた行動確率分布から行動をサンプリングしつつ、マスクされていない行動確率分布を用いて方策勾配を更新する場合、エージェントの性能はどうなるか？ 最後に、再現性の目的のために、我々はソースコードを GitHub で公開した[^1]。

[^1]: https://github.com/vwxyzjn/invalid-action-masking

---

## 背景（Background）

本論文では、エージェントを訓練するために方策勾配法（policy gradient methods）を用いる。マルコフ決定過程（Markov Decision Process; MDP）における強化学習問題を、$(S, A, P, \rho_0, r, \gamma, T)$ と表記して考える。ここで $S$ は状態空間、$A$ は離散行動空間、$P : S \times A \times S \to [0, 1]$ は状態遷移確率、$\rho_0 : S \to [0, 1]$ は初期状態分布、$r : S \times A \to \mathbb{R}$ は報酬関数、$\gamma$ は割引率（discount factor）、$T$ は最大エピソード長である。パラメータベクトル $\theta$ によってパラメータ化された確率的方策（stochastic policy）$\pi_\theta : S \times A \to [0, 1]$ は、状態が与えられたときに行動に対して確率値を割り当てる。目標は、方策の期待割引リターン（expected discounted return）を最大化することである:

$$
J = \mathbb{E}_\tau \left[ \sum_{t=0}^{T-1} \gamma^t r_t \right]
$$

ここで $\tau$ は軌跡（trajectory）$(s_0, a_0, r_0, \dots, s_{T-1}, a_{T-1}, r_{T-1})$ であり、

$$
s_0 \sim \rho_0, \quad s_t \sim P(\cdot | s_{t-1}, a_{t-1}), \quad a_t \sim \pi_\theta(\cdot | s_t), \quad r_t = r(s_t, a_t)
$$

方策勾配アルゴリズムの中核となる考え方は、期待割引リターンの方策パラメータ $\theta$ に関する**方策勾配（policy gradient）** $\nabla_\theta J$ を得ることである。したがって勾配上昇（gradient ascent）$\theta = \theta + \nabla_\theta J$ を行うことで、期待割引報酬が最大化される。初期の研究は、目的関数 $J$ に対して以下の方策勾配の推定量を提案している（Sutton and Barto 2018）:

$$
\nabla_\theta J = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t | s_t) G_t \right], \quad G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k}
$$

---

## 無効行動マスキング（Invalid Action Masking）

無効行動マスキングは、大規模な離散行動空間において無効な行動を繰り返し生成するのを避けるために実装される、一般的な技法である（Vinyals et al. 2017; Berner et al. 2019; Ye et al. 2020）。我々の知る限り、無効行動マスキングの実装について詳細に記述した文献は存在しない。既存研究（Vinyals et al. 2017; Berner et al. 2019）は無効行動マスキングを補助的な細部として扱っているように見え、通常はわずか数文で記述するにとどまっている。さらに、それが方策勾配アルゴリズムでなぜ機能するのかを説明する理論的正当化を提供する文献も存在しない。本節では、無効行動マスキングがどのように実装されるかを検証し、それが実際に有効な方策勾配の更新（Sutton et al. 2000）に対応することを証明する。さらに興味深いことに、それが行動確率分布の計算の過程で**状態依存の微分可能関数**を適用することによって機能することを示す。

まず、方策勾配アルゴリズムを通じて離散行動が典型的にどのように生成されるかを見てみよう。ほとんどの方策勾配アルゴリズムは、方策を表現するためにニューラルネットワークを用いる。これは通常、正規化されていないスコア（**logits**）を出力し、それを **softmax** 演算（または同等の演算）を用いて行動確率分布へと変換する。これが本論文の残りの部分で仮定する枠組みである。

説明のために、行動集合 $A = \{a_0, a_1, a_2, a_3\}$ と状態集合 $S = \{s_0, s_1\}$ を持つ MDP を考える。この MDP は、初期状態 $s_0$ で行動が取られた直後に終端状態 $s_1$ に到達し、報酬は常に $+1$ であるとする。さらに、$\theta = [l_0, l_1, l_2, l_3] = [1.0, 1.0, 1.0, 1.0]$ によってパラメータ化された方策 $\pi_\theta$ を考える。この例のために、$\theta$ をそのまま出力 logits として生成するものとする。すると $s_0$ において以下が成り立つ:

$$
\begin{aligned}
\pi_\theta(\cdot | s_0) &= [\pi_\theta(a_0|s_0), \pi_\theta(a_1|s_0), \pi_\theta(a_2|s_0), \pi_\theta(a_3|s_0)] \\
&= \mathrm{softmax}([l_0, l_1, l_2, l_3]) \tag{1} \\
&= [0.25, 0.25, 0.25, 0.25],
\end{aligned}
$$

ここで

$$
\pi_\theta(a_i | s_0) = \frac{\exp(l_i)}{\sum_j \exp(l_j)}
$$

この時点で、通常の方策勾配アルゴリズムは $\pi_\theta(\cdot | s_0)$ から行動をサンプリングする。$\pi_\theta(\cdot | s_0)$ から $a_0$ がサンプリングされたとすると、方策勾配は以下のように計算できる:

$$
\begin{aligned}
g_{\text{policy}} &= \mathbb{E}_\tau \left[ \nabla_\theta \sum_{t=0}^{T-1} \log \pi_\theta(a_t | s_t) G_t \right] \\
&= \nabla_\theta \log \pi_\theta(a_0 | s_0) G_0 \\
&= [0.75, -0.25, -0.25, -0.25]
\end{aligned}
$$

ここで、softmax の対数勾配は次のように与えられる:

$$
(\nabla_\theta \log \mathrm{softmax}(\theta)_j)_i =
\begin{cases}
1 - \dfrac{\exp(l_j)}{\sum_j \exp(l_j)} & \text{if } i = j \\[2mm]
-\dfrac{\exp(l_j)}{\sum_j \exp(l_j)} & \text{otherwise}
\end{cases}
$$

ここで、$a_2$ が状態 $s_0$ において無効であり、有効な行動は $a_0, a_1, a_3$ のみであると仮定する。無効行動マスキングは、無効な行動に対応する logits を「マスクアウト」することで、無効な行動のサンプリングを回避する手助けをする。これは通常、マスクされる行動の logits を、大きな負の数 $M$（例: $M = -1 \times 10^8$）で置き換えることによって達成される。このマスキング処理を $\mathrm{mask} : \mathbb{R} \to \mathbb{R}$ で表記すると、再正規化された確率分布（re-normalized probability distribution）$\pi'_\theta(\cdot | s_0)$ を以下のように計算できる:

$$
\begin{aligned}
\pi'_\theta(\cdot | s_0) &= \mathrm{softmax}(\mathrm{mask}([l_0, l_1, l_2, l_3])) \tag{2} \\
&= \mathrm{softmax}([l_0, l_1, M, l_3]) \tag{3} \\
&= [\pi'_\theta(a_0|s_0), \pi'_\theta(a_1|s_0), \epsilon, \pi'_\theta(a_3|s_0)] \tag{4} \\
&= [0.33, 0.33, 0.0000, 0.33]
\end{aligned}
$$

ここで $\epsilon$ は、マスクされた無効行動の結果としての確率であり、小さな数になるはずである。$M$ が十分に負になるよう選ばれていれば、マスクされた無効行動 $a_2$ を選ぶ確率は実質的にゼロになる。エピソードを終えた後、方策は以下の勾配に従って更新される。我々はこれを**無効行動方策勾配（invalid action policy gradient）** と呼ぶ:

$$
\begin{aligned}
g_{\text{invalid action policy}} &= \mathbb{E}_\tau \left[ \nabla_\theta \sum_{t=0}^{T-1} \log \pi'_\theta(a_t | s_t) G_t \right] \tag{5} \\
&= \nabla_\theta \log \pi'_\theta(a_0 | s_0) G_0 \tag{6} \\
&= [0.67, -0.33, 0.0000, -0.33]
\end{aligned}
$$

この例は、無効行動マスキングが単に「確率分布を再正規化する」以上のことを行っているように見える点を浮き彫りにしている。実際には、それは無効行動の logits に対応する勾配をゼロにしているのである。

### マスキングは依然として有効な方策勾配を生む（Masking Still Produces a Valid Policy Gradient）

行動の選択過程は、$\pi_\theta$ にとって外部にあるように見えるマスク計算の処理によって影響を受ける。したがって、方策勾配定理（policy gradient theorem; Sutton et al. 2000）がどのように適用されるのか疑問に思うのは自然なことである。実のところ、我々の分析は、無効行動マスキングの処理が $\pi'_\theta$ の計算のために適用される**状態依存の微分可能関数**と見なせること、したがって $g_{\text{invalid action policy}}$ が $\pi'_\theta$ に対する方策勾配の更新と見なせることを示している。

**命題1（Proposition 1）.** $g_{\text{invalid action policy}}$ は方策 $\pi'_\theta$ の方策勾配である。

**証明.** 任意の $s \in S$ を考え、無効行動マスキングの処理を、状態 $s$ が与えられたときに方策 $\pi_\theta$ が出力する logits $l(s)$ に適用される微分可能関数 $\mathrm{mask}$ と見なす。すると次が成り立つ:

$$
\pi'_\theta(\cdot | s) = \mathrm{softmax}(\mathrm{mask}(l(s)))
$$

$$
\mathrm{mask}(l(s))_i =
\begin{cases}
l_i & \text{if } a_i \text{ is valid in } s \\
M & \text{otherwise}
\end{cases}
$$

明らかに、$\mathrm{mask}$ は logits の各要素に対して、恒等関数（identity function）であるか定数関数（constant function）であるかのいずれかである。これら2種類の関数はともに微分可能であるから、$\pi'_\theta$ はそのパラメータ $\theta$ に関して微分可能である。すなわち、$\dfrac{\partial \pi'_\theta(a|s)}{\partial \theta}$ がすべての $a \in A, s \in S$ について存在し、これは方策勾配定理（Sutton et al. 2000）の仮定を満たす。したがって、$g_{\text{invalid action policy}}$ は方策 $\pi'_\theta$ の方策勾配である。$\quad\blacksquare$

なお、$\mathrm{mask}$ は区分線形関数（piece-wise linear function）ではない。$\mathrm{mask}$ をプロットすると、状態 $s$ に応じて、恒等関数であるか定数関数であるかのいずれかであり、$-\infty$ から $+\infty$ までを動く。それゆえ我々は $\mathrm{mask}$ を**状態依存の微分可能関数**と呼ぶ。すなわち、ベクトル $x$ と、これらの状態において利用可能な無効行動の数が異なる2つの状態 $s, s'$ が与えられたとき、$\mathrm{mask}(s, x) \neq \mathrm{mask}(s', x)$ となる。

---

## 実験設定（Experimental Setup）

本論文の残りの部分では、無効行動マスキングの実用上の含意を示す一連の実証的結果を提供する。

### 表1: 観測特徴量と行動コンポーネント

**観測特徴量（Observation Features）**

| 特徴量 | プレーン数 | 説明 |
|---|---|---|
| Hit Points（ヒットポイント） | 5 | 0, 1, 2, 3, ≥4 |
| Resources（資源） | 5 | 0, 1, 2, 3, ≥4 |
| Owner（所有者） | 3 | player 1, -, player 2 |
| Unit Types（ユニット種別） | 8 | -, resource, base, barrack, worker, light, heavy, ranged |
| Current Action（現在の行動） | 6 | -, move, harvest, return, produce, attack |

**行動コンポーネント（Action Components）**

| 行動コンポーネント | 範囲（Range） | 説明 |
|---|---|---|
| Source Unit（行動主体ユニット） | $[0, h \times w - 1]$ | 行動を実行するために選択されたユニットの位置 |
| Action Type（行動種別） | $[0, 5]$ | NOOP, move, harvest, return, produce, attack |
| Move Parameter（移動パラメータ） | $[0, 3]$ | north, east, south, west |
| Harvest Parameter（採取パラメータ） | $[0, 3]$ | north, east, south, west |
| Return Parameter（返却パラメータ） | $[0, 3]$ | north, east, south, west |
| Produce Direction Parameter（生産方向パラメータ） | $[0, 3]$ | north, east, south, west |
| Produce Type Parameter（生産種別パラメータ） | $[0, 6]$ | resource, base, barrack, worker, light, heavy, ranged |
| Attack Target Unit（攻撃対象ユニット） | $[0, h \times w - 1]$ | 攻撃される対象ユニットの位置 |

### 評価環境（Evaluation Environment）

我々はテストベッドとして **µRTS**[^2] を用いる。これはミニマルな RTS ゲームでありながら、AI の観点から RTS ゲームを困難にしている中核的特徴 ── 同時的かつ持続的な行動（simultaneous and durative actions）、大きな分岐因子（large branching factors）、リアルタイムの意思決定 ── を保持している。ゲームのスクリーンショットは図1に示されている。µRTS は、その行動空間が組み合わせ的に増大し、それに伴って DRL エージェントが生成し得る無効行動の数も増大するため、我々の実験にとって完璧なテストベッドである。以下に、実験のための環境の技術的な詳細を示す。

[^2]: https://github.com/santiontanon/microrts

- **観測空間（Observation Space）**: サイズ $h \times w$ のマップが与えられたとき、観測は形状 $(h, w, n_f)$ のテンソルである。ここで $n_f$ は二値の値を持つ特徴プレーン（feature planes）の数である。本論文で用いる観測空間は、表1に示すように27個の特徴プレーンを用いており、µRTS における先行研究（Stanescu et al. 2016; Yang and Ontañón 2018; Huang and Ontañón 2019）と類似している。特徴プレーンは、複数のワンホットエンコード（one-hot encoded）された特徴を連結したものと考えることができる。例えば、ヒットポイントが1で、資源を運んでおらず、所有者が Player 1 で、現在いかなる行動も実行していない worker がいる場合、ワンホットエンコーディング特徴は次のようになる:

$$
[0, 1, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]
$$

  このような worker のマップ上の位置における各特徴プレーンの27個の値は、したがって上記の配列を連結したものになる。

- **行動空間（Action Space）**: サイズ $h \times w$ のマップが与えられたとき、行動は表1で指定された離散値からなる8次元ベクトルである。この行動空間は、Hausknecht らによる行動空間の定式化（Hausknecht and Stone 2016）と類似した設計になっている。行動ベクトルの第1コンポーネントは行動を発令する対象となるマップ上のユニットを表し、第2コンポーネントは行動種別を表し、残りのコンポーネントは異なる行動種別が取り得る異なるパラメータを表す。どの行動種別が選択されるかに応じて、ゲームエンジンは対応するパラメータを用いて行動を実行する。

- **報酬（Rewards）**: 我々は、マップ左上のユニットを制御する Player 1 のために、できるだけ速く資源を採取するという単純なタスクにおいてエージェントを評価している。worker が資源を採取したとき $+1$ の報酬が与えられ、worker がその資源を基地（base）へ返却したときにさらに $+1$ が与えられる。

- **終了条件（Termination Condition）**: 最大ゲーム長を200タイムステップとするが、マップ上のすべての資源が先に採取された場合は、ゲームがそれより早く終了することもある。

無効行動の空間は、より大きなマップでは著しく大きくなる点に注意されたい。これは、Source Unit と Attack Target Unit の選択に対応する、行動空間の第1および最後の離散値の範囲が、マップのサイズに比例して線形に増大するためである。具体的に説明すると、我々の実験では、通常 Source Unit として選択可能なユニットは2個（base と worker）のみである。より多くのユニットや建物を生産して選択可能にすることも可能だが、生産行動は報酬に貢献しないため、エージェントによって一般に学習されない。$4 \times 4$ および $24 \times 24$ のマップにおいて、Source Unit の範囲はそれぞれ $4 \times 4 = 16$ および $24 \times 24 = 576$ である点に注意されたい。有効な Source Unit をランダムに選択する確率は、$4 \times 4$ マップでは $2/16 = 0.125$、$24 \times 24$ マップでは $2/576 = 0.0034$ となる。このような行動空間を用いることで、無効行動マスキングのスケーラビリティを検証できる。

### 訓練アルゴリズム（Training Algorithm）

我々は、エージェントを訓練するための DRL アルゴリズムとして **Proximal Policy Optimization（PPO）**（Schulman et al. 2017）を用いる。

### 無効行動への対処戦略（Strategies to Handle Invalid Actions）

無効行動マスキングの実証的な重要性を検証するため、無効行動に対処する以下の4つの戦略を比較する。

1. **無効行動ペナルティ（Invalid action penalty）**: エージェントが無効な行動を発令するたびに、ゲーム環境は現在のタイムステップで生成された報酬に、非正の報酬 $r_{\text{invalid}} \leq 0$ を加える。この技法は先行研究（Dietterich 2000）における標準的なものである。我々は、負の報酬の異なるスケールの効果を調べるため、$r_{\text{invalid}} \in \{0, -0.01, -0.1, -1\}$ をそれぞれ実験する。

2. **無効行動マスキング（Invalid action masking）**: 各タイムステップ $t$ において、エージェントは Source Unit と Attack Target Unit の特徴に対するマスクを受け取り、有効なユニットのみが選択・標的化できるようにする。なお、我々の実験では、エージェントが現在の行動種別に対して不正確なパラメータを依然として選択し得るため、無効な行動が依然としてサンプリングされ得る点に注意されたい。Source Unit と Attack Target Unit に対するマスクだけで既に行動空間が著しく縮小されるため、簡潔さのために、特徴完備（feature-complete）な無効行動マスクは提供しなかった。

3. **素朴な無効行動マスキング（Naive invalid action masking）**: 各タイムステップ $t$ において、エージェントは無効行動マスキングで述べたのと同じ Source Unit と Attack Target Unit に対するマスクを受け取る。行動は依然として式(4)で計算される再正規化確率に従ってサンプリングされ、無効な行動がサンプリングされないことが保証されるが、勾配は式(1)で計算される確率に従って更新される。この実装を「素朴な無効行動マスキング」と呼ぶのは、その勾配が無効行動に対応する logits の勾配をゼロで置き換えないためである。

4. **マスキング除去（Masking removed）**: 各タイムステップ $t$ において、エージェントは無効行動マスキングで述べたのと同じ Source Unit と Attack Target Unit に対するマスクを受け取り、無効行動マスキングのもとで訓練されたエージェントと同じ方法で訓練される。しかし、その後、マスクを提供せずにエージェントを評価する。言い換えれば、このシナリオでは、マスクを用いて訓練するが、その後マスクなしで実行すると何が起こるかを評価する。

我々は、サイズ $4 \times 4$、$10 \times 10$、$16 \times 16$、$24 \times 24$ のマップにおいてエージェントの性能を評価する。すべてのマップは各プレイヤーごとに1つの base と1つの worker を持ち、各 worker は資源の近くに配置されている。

### 評価指標（Evaluation Metrics）

我々は実験においてエージェントの性能を測定するために以下の指標を用いた。

- $r_{\text{episode}}$: 直近10エピソードにわたる平均エピソードリターン。
- $a_{\text{null}}$: 直近10エピソードにわたって、有効でない Source Unit を選択した行動の平均回数。
- $a_{\text{busy}}$: 直近10エピソードにわたって、既に他の行動を実行中で「ビジー（busy）」な Source Unit を選択した行動の平均回数。
- $a_{\text{owner}}$: 直近10エピソードにわたって、Player 1 に属さない Source Unit を選択した行動の平均回数。
- $t_{\text{solve}}$: エージェントの直近10エピソードの移動平均エピソードリターンが40を超えるまでにかかる、全訓練タイムステップに対する割合（パーセンテージ）。
- $t_{\text{first}}$: エージェントが最初の正の報酬を受け取るまでにかかる、全訓練タイムステップに対する割合（パーセンテージ）。

### 図2 / 図3 の説明

最初の2つの図（図2のa, b、図3の1行目）はタイムステップにわたるエピソードリターンを示し、残りの2つの図（図2のc, d、図3の2行目）はタイムステップにわたる PPO の目標方策（target policy）と現在の方策（current policy）の間の Kullback–Leibler（KL）ダイバージェンスを示す。網掛け領域は4つのランダムシードにわたるデータの標準偏差1個分を表す。曲線は可読性のため重み0.9で指数平滑化されている。

凡例（実験条件）:
- Invalid action masking（無効行動マスキング）
- Masking removed（マスキング除去）
- Naive invalid action masking（素朴な無効行動マスキング）
- Invalid action penalty, $r_{\text{invalid}} = 0$
- Invalid action penalty, $r_{\text{invalid}} = -0.01$
- Invalid action penalty, $r_{\text{invalid}} = -0.1$
- Invalid action penalty, $r_{\text{invalid}} = -1$

---

## 評価結果（Evaluation Results）

結果は図2、図3、および表2に報告する。ここでは重要な観察事項のリストを提示する。

### 表2: 4つのランダムシードにわたって平均化した結果

記号「-」は「該当なし（not applicable）」を意味する。$r_{\text{episode}}$ は高いほど良く、$a_{\text{null}}, a_{\text{busy}}, a_{\text{owner}}, t_{\text{solve}}, t_{\text{first}}$ は低いほど良い。

| 戦略 | Map size | $r_{\text{invalid}}$ | $r_{\text{episode}}$ | $a_{\text{null}}$ | $a_{\text{busy}}$ | $a_{\text{owner}}$ | $t_{\text{solve}}$ | $t_{\text{first}}$ |
|---|---|---|---|---|---|---|---|---|
| Invalid action penalty | 4×4 | -1.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | 0.53% |
| | 4×4 | -0.10 | 30.00 | 0.02 | 0.00 | 0.00 | 50.94% | 0.52% |
| | 4×4 | -0.01 | 40.00 | 0.02 | 0.00 | 0.00 | 14.32% | 0.51% |
| | 4×4 | 0.00 | 30.25 | 2.17 | 0.22 | 2.70 | 36.00% | 0.60% |
| | 10×10 | -1.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | 3.43% |
| | 10×10 | -0.10 | 0.00 | 0.00 | 0.00 | 0.00 | - | 2.18% |
| | 10×10 | -0.01 | 0.50 | 0.00 | 0.00 | 0.00 | - | 1.57% |
| | 10×10 | 0.00 | 0.25 | 90.10 | 0.00 | 102.95 | - | 3.41% |
| | 16×16 | -1.00 | 0.25 | 0.00 | 0.00 | 0.00 | - | 0.44% |
| | 16×16 | -0.10 | 0.75 | 0.00 | 0.00 | 0.00 | - | 0.44% |
| | 16×16 | -0.01 | 1.00 | 0.02 | 0.00 | 0.00 | - | 0.44% |
| | 16×16 | 0.00 | 1.00 | 184.68 | 0.00 | 2.53 | - | 0.40% |
| | 24×24 | -1.00 | 0.00 | 49.72 | 0.00 | 0.02 | - | 1.40% |
| | 24×24 | -0.10 | 0.25 | 0.00 | 0.00 | 0.00 | - | 1.40% |
| | 24×24 | -0.01 | 0.50 | 0.00 | 0.00 | 0.00 | - | 1.92% |
| | 24×24 | 0.00 | 0.50 | 197.68 | 0.00 | 0.90 | - | 1.83% |
| Invalid action masking | 04×04 | - | 40.00 | - | - | - | 8.67% | 0.07% |
| | 10×10 | - | 40.00 | - | - | - | 11.13% | 0.05% |
| | 16×16 | - | 40.00 | - | - | - | 11.47% | 0.08% |
| | 24×24 | - | 40.00 | - | - | - | 18.38% | 0.07% |
| Masking removed | 04×04 | - | 33.53 | 63.57 | 0.00 | 17.57 | 76.42% | - |
| | 10×10 | - | 25.93 | 128.76 | 0.00 | 7.75 | 94.15% | - |
| | 16×16 | - | 17.32 | 165.12 | 0.00 | 0.52 | - | - |
| | 24×24 | - | 17.37 | 150.06 | 0.00 | 0.94 | - | - |
| Naive invalid action masking | 4×4 | - | 59.61 | - | - | - | 11.74% | 0.07% |
| | 10×10 | - | 40.00 | - | - | - | 13.97% | 0.05% |
| | 16×16 | - | 40.00 | - | - | - | 30.59% | 0.10% |
| | 24×24 | - | 38.50 | - | - | - | 49.14% | 0.07% |

### 主要な観察事項

**無効行動マスキングはうまくスケールする（Invalid action masking scales well）。** 無効行動マスキングは、無効行動の数が増えてもうまくスケールすることが示されている。$t_{\text{solve}}$ はおおよそ12%であり、異なるマップサイズ間でも非常に類似している。加えて、無効行動マスキングの $t_{\text{first}}$ は、全実験中で最も低い（全タイムステップの約 $0.05$–$0.08$% しかかからない）だけでなく、異なるマップサイズに対しても一貫している。これは、エージェントがマップサイズによらず最初の報酬を非常に素早く見つけられたことを意味する。

**無効行動ペナルティはスケールしない（Invalid action penalty does not scale）。** 無効行動ペナルティは $4 \times 4$ マップでは良好な結果を達成できるが、より大きなマップにはスケールしない。無効行動の空間が大きくなると、ごく最初の報酬を見つけることすら困難になることがある。例えば、$10 \times 10$ マップにおいて、$r_{\text{invalid}} = -0.01$ で訓練されたエージェントは最初の報酬を発見するだけで全訓練時間の3.43%を費やしたのに対し、無効行動マスキングで訓練されたエージェントはすべてのマップでおおよそ0.06%しかかからなかった。加えて、ハイパーパラメータ $r_{\text{invalid}}$ はチューニングが難しいことがある。負の $r_{\text{invalid}}$ を設定することはエージェントが無効な行動を一切実行しないよう促した（例: これらのエージェントでは $a_{\text{null}}, a_{\text{busy}}, a_{\text{owner}}$ が通常ゼロに非常に近い）ものの、$r_{\text{invalid}} = -1$ を設定すると、エージェントの探索を阻害するという逆効果があるように見え、その結果、マップ全体を通じて一貫して最悪の性能を達成した。

**素朴な無効行動マスキングでは KL ダイバージェンスが爆発する（KL divergence explodes for naive invalid action masking）。** 表2によれば、素朴な無効行動マスキングの $r_{\text{episode}}$ は、ほぼすべてのマップで最良である。$4 \times 4$ マップでは、素朴な無効行動マスキングで訓練されたエージェントは、追加の資源を採取するためにマップの反対側まで移動することさえ学習する。しかし、素朴な無効行動マスキングには2つの主要な問題がある。1) 図3の2行目に示すように、素朴な無効行動マスキングに対する PPO の目標方策と現在の方策の間の平均 Kullback–Leibler（KL）ダイバージェンス（Kullback and Leibler 1951）は、他のいかなる実験よりも著しく高い。方策更新の間に方策がこれほど劇的に変化するため、より困難なタスクを扱う際に素朴な無効行動マスキングの性能が損なわれる可能性がある。2) 表2に示すように、素朴な無効行動マスキングの $t_{\text{solve}}$ はより不安定で、マップサイズに敏感である。例えば $24 \times 24$ マップでは、素朴な無効行動マスキングで訓練されたエージェントは収束するまでに全訓練時間の49.14%を要する。これに対し、無効行動マスキングで訓練されたエージェントは、すべてのマップで一貫して $t_{\text{solve}} \approx 12\%$ を示す。

**マスキング除去でも、ある程度は振る舞える（Masking removed still behaves to some extent）。** 図3d に示すように、マスキング除去は、ある程度までは依然としてうまく動作できる。マップサイズが大きくなるにつれてその性能は低下し、最も顕著には無効な Source Unit を選択することによって、より多くの無効な行動を実行し始める。それでもなお、その性能は、無効行動マスキングを使わずに評価されているにもかかわらず、無効行動ペナルティで訓練されたエージェントの性能より著しく良い。これは、無効行動マスキングで訓練されたエージェントが、無効行動マスキングをもはや提供できない場合でも、ある程度までは有用な振る舞いを生成できることを示している。

---

## 関連研究（Related Work）

無効行動に対処するための他のアプローチも存在してきた。Dulac-Arnold, Evans ら(Dulac-Arnold et al. 2015) は、離散行動空間を連続行動空間に埋め込み、最近傍法（nearest-neighbor methods）を用いて最も近い有効な行動を特定することを提案している。自然言語を伴うゲームの分野では、行動集合を縮小するために**行動除去ネットワーク（Action Elimination Network; AEN）**（Zahavy et al. 2018）を訓練することを提案する研究もある。

無効な行動の実行を避ける目的は、おそらく探索の効率（exploration efficiency）を高めることにある。やや関連性の低い一部の研究は、全離散行動空間をより単純な行動空間へ縮小することによって、この目的を達成している。Kanervisto ら(Kanervisto, Scheller, and Hautamäki 2020) は、この種の研究を「**行動空間整形（action space shaping）**」と呼んでおり、これは典型的には、1) 行動の除去（例: Minecraft の RL 環境は「sneak（しゃがむ）」のような有用でない行動を除去する(Johnson et al. 2016)）、および 2) 連続行動空間の離散化（例: 有名な CartPole-v0 環境はカートに加える連続的な力を離散化する(Brockman et al. 2016)）を含む。うまく整形された行動空間はエージェントが効率的に探索し有用な方策を学習する助けとなり得るものの、行動空間整形はチューニングが難しい可能性があり、時には目的のタスクを解く助けにならず有害でさえあることが示されている(Dulac-Arnold et al. 2015)。

最後に、Kanervisto ら(Kanervisto, Scheller, and Hautamäki 2020) および Ye ら(Ye et al. 2020) は、無効行動マスキングがエージェントの性能にとって重要であり得ることを示すアブレーション研究（ablation studies）を提供しているが、彼らは本論文で扱われている、無効行動の空間が大きくなるにつれての無効行動マスキングの実証的効果については研究していない。

---

## 結論（Conclusions）

本論文では、方策勾配アルゴリズムにおいて無効な行動の実行を避けるために一般的に実装される技法である、無効行動マスキングという技法を検証した。我々の研究は次のことを示している。

1. 無効行動マスキングが生み出す勾配は、有効な方策勾配である。
2. それは、行動確率分布の計算の過程で状態依存の微分可能関数を適用することによって機能する。
3. 無効行動マスキングは、無効行動の空間が大きくなるにつれて実証的にうまくスケールする。これに対し、無効な行動が発令されたときに負の報酬を与えるという一般的な技法はスケールせず、我々の環境では時に最初の報酬を見つけることすら困難になる。
4. 無効行動マスキングで訓練されたエージェントは、マスキングを除去しても依然として有用な振る舞いを生成できた。

本論文で実証された無効行動マスキングの明確な有効性を踏まえ、我々は、コミュニティがこの技法を実務でより広く採用することから恩恵を受けると考えている。無効行動マスキングはエージェントがより効率的に学習することを可能にし、我々は最終的に、それが大規模で複雑な離散行動空間を持つゲームへの DRL の応用研究を加速することを期待している。

---

## 付録（Appendices）

### 訓練アルゴリズム Proximal Policy Optimization の詳細

エージェントの訓練に用いる DRL アルゴリズムは、利用可能な最先端アルゴリズムの一つである Proximal Policy Optimization（PPO）（Schulman et al. 2017）である。我々の PPO 実装には、原論文で詳述されていないため説明を要する2つの重要な詳細がある。1つ目の詳細は、gym-microrts（Huang and Ontañón 2019）の OpenAI Gym 環境（Brockman et al. 2016）で定義される **MultiDiscrete 行動空間**において行動をどのように生成するかに関するものであり、2つ目の詳細は、性能を向上させるために利用される様々な**コードレベルの最適化（code-level optimizations）** に関するものである。Engstrom, Ilyas ら(Engstrom et al. 2020) が指摘するように、こうしたコードレベルの最適化は PPO の性能にとって決定的に重要であり得る。

### マルチディスクリート行動の生成（Multi Discrete Action Generation）

µRTS で行動 $a_t$ を実行するには、表1に従い、Source Unit、Action Type、およびそれに対応する行動パラメータを選択しなければならない。したがって合計で、$hw \times 6 \times 4 \times 4 \times 4 \times 4 \times 6 \times hw = 9216(hw)^2$ 個の可能な離散行動（無効なものを含む）が存在し、これはマップサイズを大きくするにつれて指数関数的に増大する。もし PPO をこの離散行動空間に直接適用すると、$9216(hw)^2$ 個の可能な行動に対する分布を生成するのは計算量的に高コストになる。この組み合わせ的な行動空間を単純化するため、openai/baselines（Dhariwal et al. 2017）ライブラリは、この離散行動が、より小さな独立した離散行動から構成されると考えるアイデアを提案している。すなわち、$a_t$ は次のより小さな行動から構成される:

$$
a_t^{\text{Source Unit}}, a_t^{\text{Action Type}}, a_t^{\text{Move Parameter}}, a_t^{\text{Harvest Parameter}}, a_t^{\text{Return Parameter}}, a_t^{\text{Produce Direction Parameter}}, a_t^{\text{Produce Type Parameter}}, a_t^{\text{Attack Target Unit}}
$$

そして方策勾配は次のように更新される（簡潔さのため PPO のクリッピングを考慮しない）:

$$
\begin{aligned}
\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t | s_t) G_t
&= \sum_{t=0}^{T-1} \nabla_\theta \left( \sum_{d \in D} \log \pi_\theta(a_t^d | s_t) \right) G_t \\
&= \sum_{t=0}^{T-1} \nabla_\theta \log \left( \prod_{d \in D} \pi_\theta(a_t^d | s_t) \right) G_t
\end{aligned}
$$

$$
D = \{\text{Source Unit, Action Type, Move Parameter, Harvest Parameter, Return Parameter,} \\ \text{Produce Direction Parameter, Produce Type Parameter, Attack Target Unit}\}
$$

実装上は、範囲 $[0, x-1]$ の各行動コンポーネントについて、対応する形状 $x$ の logits が生成され、これを**行動コンポーネント logits（Action Component logits）** と呼ぶ。各 $a_t^d$ はこの行動コンポーネント logits からサンプリングされる。このアイデアにより、アルゴリズムは $hw + 6 + 4 + 4 + 4 + 4 + 6 + hw = 2hw + 36$ 個の logits を生成するだけでよくなり、これは $9216(hw)^2$ よりも著しく少ない。我々の知る限り、この大規模なマルチディスクリート行動空間を扱うアプローチに言及しているのは Kanervisto ら(Kanervisto, Scheller, and Hautamäki 2020) のみである。

### コードレベルの最適化（Code-level Optimizations）

本実験で利用したコードレベルの最適化のリストを以下に示す。各最適化について、それを実装している openai/baselines（Dhariwal et al. 2017）のファイルへ読者を導く脚注を原論文では付している。

1. **アドバンテージの正規化（Normalization of Advantages）**: GAE に基づいてアドバンテージを計算した後、アドバンテージベクトルはその平均を引き、標準偏差で割ることで正規化される。
2. **観測の正規化（Normalization of Observation）**: 観測は PPO エージェントに入力する前に前処理される。生の観測は、その移動平均（running mean）を引き、その分散で割ることで正規化され、その後、通常 $[-10, 10]$ の範囲にクリップされる。
3. **報酬のスケーリング（Rewards Scaling）**: 同様に、報酬は割引リターンの移動分散（running variance）で割ることで前処理され、その後、通常 $[-10, 10]$ の範囲にクリップされる。
4. **価値関数損失のクリッピング（Value Function Loss Clipping）**: openai/baselines の PPO 実装は、PPO のクリップ済み代理目的（clipped surrogate objective）に類似した方法で価値関数損失をクリップする:

$$
V_{\text{loss}} = \max \left[ \left( V_{\theta_t} - V_{\text{targ}} \right)^2, \left( V_{\theta_{t-1}} + \mathrm{clip}\left( V_{\theta_t} - V_{\theta_{t-1}}, -\varepsilon, \varepsilon \right) \right)^2 \right]
$$

  ここで $V_{\text{targ}}$ は、$V_{\theta_{t-1}}$ に General Advantage Estimation（Schulman et al. 2016）で計算されたアドバンテージ $A$ を加えることで計算される。

5. **Adam 学習率のアニーリング（Adam Learning Rate Annealing）**: Adam（Kingma and Ba 2015）オプティマイザの学習率は、エージェントが訓練されたタイムステップ数が増えるにつれて減衰するよう設定される。
6. **ミニバッチ更新（Mini-batch updates）**: openai/baselines の PPO 実装は、open/spinningup のようにバッチデータ全体を用いるのではなく、ミニバッチを用いて勾配を計算し方策を更新する。ただしミニバッチのサンプリング方式は、各遷移（transition）が一度だけサンプリングされること、およびサンプリングされたすべての遷移が実際にネットワーク更新に用いられることを依然として保証する。
7. **グローバル勾配クリッピング（Global Gradient Clipping）**: エポック内の各更新イテレーションについて、方策ネットワークと価値ネットワークの勾配は、「グローバル $\ell_2$ ノルム」（すなわち、全パラメータの勾配を連結したものののノルム）が0.5を超えないようにクリップされる。
8. **重みの直交初期化（Orthogonal Initialization of weights）**: 全結合層の重みとバイアスは、異なるスケーリングを伴う直交初期化スキームを用いる。ただし我々の実験では、歴史的な理由により、常にスケーリング1を用いている。

### µRTS 環境設定の追加詳細

µRTS における各行動は、その行動が完了するまでに、ティック（ticks）で測られるゲーム内部時間をいくらか要する。gym-microrts（Huang and Ontañón 2019）は、harvest 行動、return 行動、move 行動の実行時間を10ゲームティックに設定している。ある行動が特定のユニットに発令されると、そのユニットは「busy」なユニットと見なされ、現在の行動が終了するまでいかなる行動も実行できなくなる。DRL アルゴリズムが「busy」なユニットに対して繰り返し行動を発令するのを防ぐため、gym-microrts は9フレームのフレームスキップ（frame skipping）を行うことを許容している。これにより、エージェントの観点からは、現在の観測に対して harvest 行動、return 行動、または move 行動を実行すると、それらの行動が次の観測では完了していることになる。このようなフレームスキップは、我々のすべての実験で用いられている。

### 再現性（Reproducibility）

研究が再現可能であることは重要である。表4にハイパーパラメータのリスト、表5にニューラルネットワーク構成のリストを提示する。加えて、我々は実験を再現するためのソースコードを GitHub で提供している。

### 表3: 特徴マップとその説明

| 特徴量 | プレーン数 | 説明 |
|---|---|---|
| Hit Points | 5 | 0, 1, 2, 3, ≥4 |
| Resources | 5 | 0, 1, 2, 3, ≥4 |
| Owner | 3 | player 1, -, player 2 |
| Unit Types | 8 | -, resource, base, barrack, worker, light, heavy, ranged |
| Current Action | 6 | -, move, harvest, return, produce, attack |

### 表4: 実験パラメータとその値

| パラメータ名 | 値 |
|---|---|
| Total Time steps（総タイムステップ数） | 500,000 time steps |
| $\gamma$（割引率） | 0.99 |
| $\lambda$（GAE 用） | 0.97 |
| $\varepsilon$（PPO のクリッピング係数） | 0.2 |
| $\eta$（エントロピー正則化係数） | 0.01 |
| $\omega$（勾配ノルム閾値） | 0.5 |
| $K$（エポックあたりの PPO 更新イテレーション数） | 10 |
| $\alpha_\pi$（方策の学習率） | 0.0003 |
| $\alpha_v$（価値関数の学習率） | 0.0003 |

### 表5: ニューラルネットワーク構成

表記を説明するため、$24 \times 24$ マップで用いた構成の詳細を例として示す。ニューラルネットワークへの入力は形状 $(24, 24, 27)$ のテンソルである。第1隠れ層は、16個の $3 \times 3$ フィルタをストライド1で入力テンソルに畳み込み（convolve）、続いて $2 \times 2$ の最大プーリング層（max pooling layer; Ranzato et al. 2007）を適用し、整流非線形性（rectifier nonlinearity; Nair and Hinton 2010）を適用する。第2隠れ層も同様に、32個の $2 \times 2$ フィルタをストライド1で畳み込み、続いて $2 \times 2$ の最大プーリング層を適用し、整流非線形性を適用する。最後の隠れ層は128個の整流ユニットからなる全結合線形層である。出力層は $2hw + 36 = 1188$ 個の出力を持つ全結合線形層である。

**4 × 4 マップ**
```
Conv2d(27, 16, kernel size=2)
MaxPool2d(1)
ReLU()
Flatten()
Linear(144, 128)
ReLU()
Linear(128, 68)
```

**10 × 10 マップ**
```
Conv2d(27, 16, kernel size=3)
MaxPool2d(1)
ReLU()
Conv2d(16, 32, kernel size=3)
MaxPool2d(1)
ReLU()
Flatten()
Linear(1152, 128)
ReLU()
Linear(128, 236)
```

**16 × 16 マップ**
```
Conv2d(27, 16, kernel size=3)
MaxPool2d(1)
ReLU()
Conv2d(16, 32, kernel size=3)
MaxPool2d(1)
ReLU()
Flatten()
Linear(4608, 128)
ReLU()
Linear(128, 548)
```

**24 × 24 マップ**
```
Conv2d(27, 16, kernel size=3, stride=1)
MaxPool2d(2)
ReLU()
Conv2d(16, 32, kernel size=2, stride=1)
MaxPool2d(2)
ReLU()
Flatten()
Linear(800, 128)
ReLU()
Linear(128, 1188)
```

---

## 参考文献（References）

- Berner, C.; et al. 2019. Dota 2 with large scale deep reinforcement learning. ArXiv preprint abs/1912.06680.
- Brockman, G.; et al. 2016. OpenAI Gym. ArXiv preprint abs/1606.01540.
- Dhariwal, P.; et al. 2017. OpenAI Baselines. https://github.com/openai/baselines.
- Dietterich, T. G. 2000. Hierarchical reinforcement learning with the MAXQ value function decomposition. Journal of Artificial Intelligence Research 13:227–303.
- Dulac-Arnold, G.; et al. 2015. Deep reinforcement learning in large discrete action spaces. ArXiv preprint abs/1512.07679.
- Engstrom, L.; et al. 2020. Implementation matters in deep RL: A case study on PPO and TRPO. ICLR 2020.
- Hausknecht, M. J.; and Stone, P. 2016. Deep reinforcement learning in parameterized action space. ICLR 2016.
- Huang, S.; and Ontañón, S. 2019. Comparing observation and action representations for deep reinforcement learning in µRTS.
- Johnson, M.; et al. 2016. The Malmo platform for artificial intelligence experimentation. IJCAI 2016, 4246–4247.
- Kanervisto, A.; Scheller, C.; and Hautamäki, V. 2020. Action space shaping in deep reinforcement learning. ArXiv preprint abs/2004.00980.
- Kingma, D. P.; and Ba, J. 2015. Adam: A method for stochastic optimization. ICLR 2015.
- Kullback, S.; and Leibler, R. A. 1951. On information and sufficiency. The Annals of Mathematical Statistics 22(1):79–86.
- Nair, V.; and Hinton, G. E. 2010. Rectified linear units improve restricted Boltzmann machines. ICML 2010, 807–814.
- Ranzato, M.; et al. 2007. Unsupervised learning of invariant feature hierarchies with applications to object recognition. CVPR 2007, 1–8.
- Schulman, J.; et al. 2016. High-dimensional continuous control using generalized advantage estimation. ICLR 2016.
- Schulman, J.; et al. 2017. Proximal policy optimization algorithms. ArXiv preprint abs/1707.06347.
- Stanescu, M.; et al. 2016. Evaluating real-time strategy game states using convolutional neural networks.
- Sutton, R. S.; and Barto, A. G. 2018. Reinforcement Learning: An Introduction. MIT Press.
- Sutton, R. S.; et al. 2000. Policy gradient methods for reinforcement learning with function approximation. NeurIPS, 1057–1063.
- Vinyals, O.; et al. 2017. StarCraft II: A new challenge for reinforcement learning. ArXiv preprint abs/1708.04782.
- Vinyals, O.; et al. 2019. Grandmaster level in StarCraft II using multi-agent reinforcement learning. Nature 575(7782):350–354.
- Yang, Z.; and Ontañón, S. 2018. Learning map-independent evaluation functions for real-time strategy games. IEEE CIG 2018, 1–7.
- Ye, D.; et al. 2020. Mastering complex control in MOBA games with deep reinforcement learning. AAAI 2020, 6672–6679.
- Zahavy, T.; et al. 2018. Learn what not to learn: Action elimination with deep reinforcement learning. NeurIPS 2018, 3566–3577.
