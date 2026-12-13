# Mini-project report outline

1. **Title page** — AI-Powered Business Analytics Platform; team and guide details.
2. **Abstract** — problem, proposed pipeline, models and dashboard.
3. **Introduction** — customer churn, business impact and motivation.
4. **Problem statement and objectives** — identify churn risk and present business insights.
5. **Literature survey** — summarise the base paper and related work; clearly distinguish directly relevant churn papers from adjacent domains.
6. **Existing system and limitations** — individual models, class imbalance, limited integration/insights.
7. **Proposed methodology** — data acquisition, cleaning, EDA, FT-Transformer, XGBoost, OOF stacking and dashboard.
8. **System architecture** — data → preprocessing → EDA → base models → OOF meta-model → evaluation → dashboard.
9. **Implementation** — environment, modules, data schema and important code components.
10. **Experimental setup** — dataset source, train/test split, cross-validation, random seed and threshold.
11. **Results and discussion** — table of metrics, confusion matrices, errors, model comparison and caveats.
12. **Conclusion** — what the working system demonstrates.
13. **Limitations and future work** — generalization, drift, calibration, explainability, recommendations.
14. **References** — cite the base paper, dataset and software documentation.

## Results table template

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| FT-Transformer | Fill from `results/metrics.json` | | | | | |
| XGBoost | | | | | | |
| Stacking Ensemble | | | | | | |

Do not fill this table with invented values. Copy results only after a successful run and note if synthetic fallback data was used.
