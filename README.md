# pokemon_paper_view

カードゲーム / ポケモン関連の AI・強化学習の論文を、**日本語で読み解けるように**まとめたコレクションです。論文ごとにフォルダを分け、各フォルダに以下の3点を格納しています。

- 原論文の PDF
- `*_日本語訳.md` … 本文の忠実な日本語全訳（数式・表も再現）
- `*_解説_専門用語と重要トピック.md` … 3分サマリ・核心的貢献・重要トピック詳説・専門用語集・よくある誤解 など

## 収録論文

| フォルダ | 論文 | 概要 |
|---|---|---|
| [`ccg-drafting-rl/`](./ccg-drafting-rl) | Drafting in Collectible Card Games via Reinforcement Learning（Vieira, UFMG 2020, 修士論文） | CCGのアリーナ・ドラフトを $(k,n)$-draft の MDP として定式化し、PPO＋自己対戦で学習。最単純な状態表現が最良という反直感的知見 |
| [`rl-env-generation/`](./rl-env-generation) | Automatic Generation of High-Performance RL Environments（Karten et al., Princeton 2026） | RL環境の高性能実装(JAX/Rust)をLLMで自動生成。3層検証＋ポリシー転移でsim-to-simギャップ無しを保証。PokeJAX/TCGJax |
| [`ptcg-bench-llm/`](./ptcg-bench-llm) | PTCG-Bench: Can LLM Agents Master Pokémon Trading Card Game?（Hua et al., 浙江大学） | ポケカでLLMエージェントを「意思決定性能」と「経験による自己進化」の2軸で評価。自己進化はまだ困難 |
| [`evo-deckbuilding/`](./evo-deckbuilding) | Evolutionary Approach to CCG Arena Deckbuilding using Active Genes（Kowalski & Miernik, ヴロツワフ大） | デッキ構築の進化計算に「active gene」概念を導入し、忘却を防ぎつつ世代特化更新 |
| [`invalid-action-masking/`](./invalid-action-masking) | A Closer Look at Invalid Action Masking in Policy Gradient Algorithms（Huang & Ontañón, Drexel大） | 戦略ゲームRLの「無効行動マスキング」が正しい方策勾配になることを証明し、効果を実証 |
| [`big2-self-play-rl/`](./big2-self-play-rl) | Self-Play RL under Imperfect Information in Big 2（Patwa） | 4人不完全情報カードゲーム Big 2 で自己対戦RLを統制比較。PPO優位・エントロピー正則化・current-policy self-playの有効性 |

> 日本語訳・解説は学習用の補助資料です。正確な内容は各原論文（PDF）を参照してください。
