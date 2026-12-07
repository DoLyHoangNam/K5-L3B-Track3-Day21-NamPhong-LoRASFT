# Kết quả bước 3

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| base-tool-zero | tool | zero | 0.20 | 0.15 | 1.00 | 946 | 8776 | live |
| base-tool-few | tool | few | 0.38 | 0.35 | 1.00 | 1917 | 10407 | live |
| base-sql-few | sql | few | 0.27 | 0.15 | 0.63 | 471 | 1894 | live |
| adapted-tool-zero | tool | zero | 0.97 | 0.95 | 1.00 | 1030 | 3024 | live |
| adapted-sql-few | sql | few | 0.25 | 0.10 | 0.75 | 471 | 2035 | live |

```json
{
 "trained_contract": "tool",
 "best_base_prompt": "few",
 "k": 3,
 "pass_k": {
  "base_best": 0.35,
  "adapted": 0.95
 },
 "tokens_per_solved": {
  "base_best": 10407,
  "adapted": 3024
 },
 "regression": {
  "contract": "sql",
  "base": 0.15,
  "adapted": 0.1,
  "delta": -0.05
 }
}
```
