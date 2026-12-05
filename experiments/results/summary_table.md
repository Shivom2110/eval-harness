| experiment | model | prompt | dataset | accuracy | correct | invalid | avg_latency_ms | runtime_s | result | recall_billing | recall_technical | recall_account | recall_shipping | recall_other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_mock_golden | mock (normal) | - | golden | 0.967 | 29/30 | 0 | 0 | 0.0 | PASS | 1.000 | 1.000 | 1.000 | 1.000 | 0.833 |
| B_mock_broken_billing | mock (broken-billing) | - | golden | 0.767 | 23/30 | 0 | 0 | 0.0 | FAIL | 0.000 | 1.000 | 1.000 | 1.000 | 0.833 |
| C_llama_golden_v1 | llama3.2:3b | v1 | golden | 0.900 | 27/30 | 0 | 915 | 27.5 | PASS | 0.667 | 1.000 | 1.000 | 1.000 | 0.833 |
| D2_llama_golden_v2 | llama3.2:3b | v2 | golden | 0.933 | 28/30 | 0 | 1021 | 30.7 | PASS | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 |
| D_llama_golden_v3 | llama3.2:3b | v3 | golden | 0.867 | 26/30 | 0 | 982 | 29.5 | PASS | 0.667 | 1.000 | 0.833 | 1.000 | 0.833 |
| E1_llama_golden_degraded_no_definitions | llama3.2:3b | degraded-no-definitions | golden | 0.567 | 17/30 | 0 | 1328 | 39.9 | FAIL | 0.667 | 1.000 | 0.167 | 1.000 | 0.000 |
| E1_qwen_golden_degraded_no_definitions | qwen2.5:3b | degraded-no-definitions | golden | 0.700 | 21/30 | 0 | 1094 | 32.8 | FAIL | 1.000 | 0.833 | 0.833 | 0.833 | 0.000 |
| E2_llama_golden_degraded_swapped | llama3.2:3b | degraded-swapped | golden | 0.233 | 7/30 | 0 | 1202 | 36.1 | FAIL | 0.500 | 0.167 | 0.167 | 0.167 | 0.167 |
| F_qwen_golden_v1 | qwen2.5:3b | v1 | golden | 0.967 | 29/30 | 0 | 899 | 27.0 | PASS | 1.000 | 1.000 | 0.833 | 1.000 | 1.000 |
| F_qwen_golden_v3 | qwen2.5:3b | v3 | golden | 0.933 | 28/30 | 0 | 812 | 24.4 | PASS | 1.000 | 1.000 | 1.000 | 0.667 | 1.000 |
| H_llama_test_v1 | llama3.2:3b | v1 | expanded-test | 0.933 | 56/60 | 0 | 980 | 58.8 | PASS | 0.917 | 1.000 | 0.917 | 1.000 | 0.833 |
| H_llama_test_v3 | llama3.2:3b | v3 | expanded-test | 0.917 | 55/60 | 0 | 996 | 59.7 | PASS | 0.917 | 1.000 | 0.833 | 1.000 | 0.833 |
| H_mock_test | mock (normal) | - | expanded-test | 0.633 | 38/60 | 0 | 0 | 0.0 | FAIL | 0.833 | 0.083 | 0.583 | 0.750 | 0.917 |
| H_qwen_test_v1 | qwen2.5:3b | v1 | expanded-test | 0.850 | 51/60 | 0 | 792 | 47.5 | PASS | 1.000 | 0.917 | 1.000 | 0.583 | 0.750 |
| H_qwen_test_v3 | qwen2.5:3b | v3 | expanded-test | 0.850 | 51/60 | 0 | 763 | 45.8 | PASS | 1.000 | 0.917 | 1.000 | 0.417 | 0.917 |
| R_llama_golden_v3_rerun | llama3.2:3b | v3 | golden | 0.867 | 26/30 | 0 | 1175 | 35.3 | PASS | 0.667 | 1.000 | 0.833 | 1.000 | 0.833 |
| dev_llama_v1 | llama3.2:3b | v1 | expanded-dev | 0.950 | 38/40 | 0 | 1142 | 45.7 | PASS | 0.875 | 1.000 | 1.000 | 1.000 | 0.875 |
| dev_llama_v2 | llama3.2:3b | v2 | expanded-dev | 0.975 | 39/40 | 0 | 853 | 34.1 | PASS | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 |
| dev_llama_v2b | llama3.2:3b | v2b | expanded-dev | 1.000 | 40/40 | 0 | 1076 | 43.1 | PASS | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| dev_llama_v3 | llama3.2:3b | v3 | expanded-dev | 0.975 | 39/40 | 0 | 1370 | 54.9 | PASS | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 |
| dev_qwen_v1 | qwen2.5:3b | v1 | expanded-dev | 0.900 | 36/40 | 0 | 969 | 38.8 | PASS | 0.875 | 0.875 | 1.000 | 0.750 | 1.000 |
| dev_qwen_v2 | qwen2.5:3b | v2 | expanded-dev | 0.775 | 31/40 | 0 | 1031 | 41.2 | FAIL | 1.000 | 0.875 | 1.000 | 0.000 | 1.000 |
| dev_qwen_v2b | qwen2.5:3b | v2b | expanded-dev | 0.825 | 33/40 | 0 | 1131 | 45.3 | PASS | 1.000 | 1.000 | 1.000 | 0.125 | 1.000 |
| dev_qwen_v3 | qwen2.5:3b | v3 | expanded-dev | 0.925 | 37/40 | 0 | 969 | 38.8 | PASS | 1.000 | 0.875 | 1.000 | 0.750 | 1.000 |
