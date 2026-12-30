*This project has been created as part of the 42 curriculum by msumiji*

# Algorithm
1. functions_definition.json を読み込む。
2. function_calling_tests.json から質問文を取得する。
3. 質問文と関数定義をLLMに渡す。
4. LLMが関数定義に合う形式で回答を出力
5. LLMの回答をjson形式に変換。
6. JSONファイルに保存する

関数の説明
create_prompt
質問文と関数定義を受け取り、LLMに渡す質問文を戻り値として返す。

is_valid_json_token(token_id: int, input_ids: list, model: Small_LLM_Model) -> bool:
- token_id：追加するかどうかを判定したいトークンのID
- input_ids：これまでに生成されたトークンIDのリスト
- model：トークンIDを文字列に変換するためのモデル

uv run python -m src.baka
